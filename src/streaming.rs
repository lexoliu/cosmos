//! Keeps the world populated around the player.
//!
//! Before this, the world was a fixed box: the spawn area was generated once
//! during loading and nothing ever added to it or took anything away. Walk far
//! enough in any direction and the terrain simply stopped — and, once the
//! player had a body that falls, walking off the edge meant falling forever.
//!
//! Generation is far too slow to do on the frame thread — a chunk samples
//! several noise fields across 32 768 voxels — so requests go to the rayon pool
//! and finished chunks come back over a channel to be inserted between frames.
//! Out-of-range storage-dirty chunks are flushed to compressed persistence
//! before eviction and their backing buffers return to `ChunkPool`, so modified
//! and simulated chunks never pin unbounded RAM.

use std::collections::VecDeque;
use std::sync::Arc;

use cosmos_core::biome::BiomeRegistry;
use cosmos_core::coord::{ChunkCoord, LocalPos};
use cosmos_core::poi::PoiRegistry;
use cosmos_net::ChunkDataPacket;
use cosmos_planet::{GameWorld, PlanetDef, SpawnArea, VegetationRegistry, generate_chunk};
use cosmos_storage::{ChunkRecord, DirtyChunk, StorageDatabase};
use cosmos_voxel::{
    ChunkData, ChunkPersistenceSink, ChunkPool, decode_block_entities, encode_block_entities,
};
use rustc_hash::{FxHashMap, FxHashSet};

/// Chunks generating at once. Enough to keep every core busy without letting
/// the ready queue outrun what a frame can insert.
const MAX_IN_FLIGHT: usize = 32;
/// Chunks inserted per frame. Each insertion dirties a chunk, and the scene
/// buffer is re-packed once per frame for however many landed, so this bounds
/// how much of a frame streaming can take.
const MAX_INSERTS_PER_FRAME: usize = 8;
/// Extra reach, in chunks, before an out-of-range chunk is dropped. Without a
/// margin a player pacing back and forth across a chunk boundary would make
/// the same chunk unload and regenerate over and over.
const EVICTION_MARGIN_CHUNKS: i32 = 2;

/// Everything a worker needs to generate a chunk. Shared rather than cloned
/// per task: the registries are read-only once loaded.
#[derive(Debug)]
struct GeneratorContext {
    planet: PlanetDef,
    biomes: BiomeRegistry,
    vegetation: VegetationRegistry,
    pois: PoiRegistry,
}

impl GeneratorContext {
    fn generate(&self, coord: ChunkCoord) -> ChunkData {
        generate_chunk(
            &self.planet,
            &self.biomes,
            &self.vegetation,
            &self.pois,
            coord,
        )
    }
}

/// Compressed snapshot of an evicted storage-dirty chunk, retaining voxels,
/// extension data, sparse latent heat remainders, and sparse block entities.
#[derive(Debug, Clone)]
struct PersistedChunkPayload {
    packet: ChunkDataPacket,
    latent_heat_j: Vec<(LocalPos, f32)>,
    block_entities_bytes: Vec<u8>,
}

/// Persistence sink used by [`ChunkStreamer`] to flush storage-dirty chunks
/// before eviction and restore them when the player re-enters their region.
#[derive(Debug, Default)]
struct StreamerPersistence {
    chunks: FxHashMap<ChunkCoord, PersistedChunkPayload>,
    storage: Option<Arc<StorageDatabase>>,
}

impl StreamerPersistence {
    fn with_storage(storage: Arc<StorageDatabase>) -> Self {
        Self {
            chunks: FxHashMap::default(),
            storage: Some(storage),
        }
    }

    fn load_chunk(&self, coord: ChunkCoord, pool: &mut ChunkPool) -> Option<ChunkData> {
        let payload = self.chunks.get(&coord)?;
        let decoded = payload
            .packet
            .decode_chunk()
            .expect("decode persisted streaming chunk");
        let mut material = pool.acquire_material();
        material.copy_from_slice(decoded.material.as_slice());
        let latent_heat_j = (!payload.latent_heat_j.is_empty())
            .then(|| payload.latent_heat_j.iter().copied().collect());
        let block_entities = (!payload.block_entities_bytes.is_empty()).then(|| {
            Box::new(
                decode_block_entities(&payload.block_entities_bytes)
                    .expect("decode persisted chunk block entities"),
            )
        });
        Some(ChunkData::from_parts_full(
            coord,
            material,
            decoded.ext,
            latent_heat_j,
            block_entities,
        ))
    }

    fn len(&self) -> usize {
        self.chunks.len()
    }
}

impl ChunkPersistenceSink for StreamerPersistence {
    type Error = anyhow::Error;

    fn flush_chunk(&mut self, chunk: &ChunkData) -> Result<(), Self::Error> {
        let packet = ChunkDataPacket::encode_chunk(chunk)?;
        if let Some(storage) = &self.storage {
            storage.write_chunk_batch(&[DirtyChunk {
                record: ChunkRecord {
                    coord: chunk.coord(),
                    compressed_chunk: packet.compressed_bytes.clone(),
                },
            }])?;
        }
        let payload = PersistedChunkPayload {
            packet,
            latent_heat_j: chunk.latent_heat_entries(),
            block_entities_bytes: chunk.block_entities().map_or_default(encode_block_entities),
        };
        self.chunks.insert(chunk.coord(), payload);
        Ok(())
    }
}

/// Streams chunks in and out around a moving centre.
#[derive(Debug)]
pub struct ChunkStreamer {
    context: Arc<GeneratorContext>,
    ready_tx: flume::Sender<ChunkData>,
    ready_rx: flume::Receiver<ChunkData>,
    in_flight: FxHashSet<ChunkCoord>,
    /// Coordinates still to request, nearest first. Built when the centre
    /// moves and drained as generation slots free up, rather than rebuilt and
    /// re-sorted every frame.
    pending: VecDeque<ChunkCoord>,
    area: SpawnArea,
    /// Chunk the desired set was last computed around. Requests are only
    /// recomputed when the player crosses into a different chunk.
    centre: Option<ChunkCoord>,
    /// Compressed backing store for flushed storage-dirty chunks evicted from RAM.
    persistence: StreamerPersistence,
}

impl ChunkStreamer {
    /// A streamer for `planet`, keeping `area` loaded around whatever centre
    /// it is updated with.
    #[must_use]
    pub fn new(
        planet: PlanetDef,
        biomes: BiomeRegistry,
        vegetation: VegetationRegistry,
        pois: PoiRegistry,
        area: SpawnArea,
    ) -> Self {
        Self::build(
            planet,
            biomes,
            vegetation,
            pois,
            area,
            StreamerPersistence::default(),
        )
    }

    /// A streamer backed by a `redb` [`StorageDatabase`] so evicted
    /// storage-dirty chunks flush directly to durable storage.
    #[must_use]
    pub fn with_storage(
        planet: PlanetDef,
        biomes: BiomeRegistry,
        vegetation: VegetationRegistry,
        pois: PoiRegistry,
        area: SpawnArea,
        storage: Arc<StorageDatabase>,
    ) -> Self {
        Self::build(
            planet,
            biomes,
            vegetation,
            pois,
            area,
            StreamerPersistence::with_storage(storage),
        )
    }

    fn build(
        planet: PlanetDef,
        biomes: BiomeRegistry,
        vegetation: VegetationRegistry,
        pois: PoiRegistry,
        area: SpawnArea,
        persistence: StreamerPersistence,
    ) -> Self {
        // Unbounded: a worker must never block on the frame thread draining the
        // queue, and `MAX_IN_FLIGHT` already caps how much can be outstanding.
        let (ready_tx, ready_rx) = flume::unbounded();
        Self {
            context: Arc::new(GeneratorContext {
                planet,
                biomes,
                vegetation,
                pois,
            }),
            ready_tx,
            ready_rx,
            in_flight: FxHashSet::default(),
            pending: VecDeque::new(),
            area,
            centre: None,
            persistence,
        }
    }

    /// Number of evicted storage-dirty chunks currently persisted in the backing store.
    #[must_use]
    pub fn persisted_chunk_count(&self) -> usize {
        self.persistence.len()
    }

    /// Change how far the world is kept loaded. Takes effect on the next
    /// update.
    pub fn set_area(&mut self, area: SpawnArea) {
        if self.area == area {
            return;
        }
        self.area = area;
        // Force the desired set to be recomputed against the new reach.
        self.centre = None;
        self.pending.clear();
    }

    /// Insert whatever finished, then request and evict around `centre`.
    ///
    /// Returns whether the resident set changed, so the caller can skip a
    /// scene re-pack when nothing did.
    pub fn update(&mut self, world: &mut GameWorld, centre: ChunkCoord) -> bool {
        let moved = self.centre != Some(centre);
        if moved {
            self.centre = Some(centre);
        }
        let inserted = self.collect_ready(world, centre);
        // Requests and eviction only need revisiting when the player crossed a
        // chunk boundary, or when a slot freed up for a chunk still missing.
        let evicted = if moved {
            self.pending = self.wanted_queue(world, centre);
            self.evict(world, centre)
        } else {
            false
        };
        let restored = self.dispatch_pending(world);
        inserted || evicted || restored
    }

    fn collect_ready(&mut self, world: &mut GameWorld, centre: ChunkCoord) -> bool {
        let horizontal = self.area.horizontal_radius();
        let vertical = self.area.vertical_radius();
        let mut inserted = false;
        for _ in 0..MAX_INSERTS_PER_FRAME {
            let Ok(chunk) = self.ready_rx.try_recv() else {
                break;
            };
            let coord = chunk.coord();
            self.in_flight.remove(&coord);
            // The player can walk out of range while a chunk is generating.
            // Return its backing buffer to ChunkPool rather than pinning it.
            if !within(coord, centre, horizontal, vertical) {
                world.voxels_mut().recycle_chunk(chunk);
                continue;
            }
            // A chunk that arrived after the player edited or re-entered the
            // area must not clobber what is already there.
            if world.voxels().get_chunk(coord).is_some() {
                world.voxels_mut().recycle_chunk(chunk);
                continue;
            }
            world.insert_generated_chunk(chunk);
            inserted = true;
        }
        inserted
    }

    /// Everything missing around `centre`, nearest first, so the ground under
    /// the player exists before the horizon does.
    fn wanted_queue(&self, world: &GameWorld, centre: ChunkCoord) -> VecDeque<ChunkCoord> {
        let mut wanted = self
            .wanted_coords(centre)
            .into_iter()
            .filter(|coord| world.voxels().get_chunk(*coord).is_none())
            .filter(|coord| !self.in_flight.contains(coord))
            .collect::<Vec<_>>();
        wanted.sort_by_key(|coord| squared_chunk_distance(*coord, centre));
        wanted.into()
    }

    /// Restore persisted chunks immediately and start as many queued terrain
    /// generation tasks as there are free slots.
    fn dispatch_pending(&mut self, world: &mut GameWorld) -> bool {
        let mut restored_any = false;
        while self.in_flight.len() < MAX_IN_FLIGHT {
            let Some(coord) = self.pending.pop_front() else {
                return restored_any;
            };
            if world.voxels().get_chunk(coord).is_some() || self.in_flight.contains(&coord) {
                continue;
            }
            if let Some(restored) = self
                .persistence
                .load_chunk(coord, world.voxels_mut().pool_mut())
            {
                world.insert_generated_chunk(restored);
                restored_any = true;
                continue;
            }
            self.in_flight.insert(coord);
            let context = Arc::clone(&self.context);
            let ready = self.ready_tx.clone();
            rayon::spawn(move || {
                // The receiver is dropped when the session ends; a chunk
                // finishing after that is simply discarded.
                let _ = ready.send(context.generate(coord));
            });
        }
        restored_any
    }

    fn evict(&mut self, world: &mut GameWorld, centre: ChunkCoord) -> bool {
        let horizontal = self.area.horizontal_radius() + EVICTION_MARGIN_CHUNKS;
        let vertical = self.area.vertical_radius() + EVICTION_MARGIN_CHUNKS;
        let report = world
            .voxels_mut()
            .evict_chunks_where(
                |coord| !within(coord, centre, horizontal, vertical),
                &mut self.persistence,
            )
            .expect("flush dirty chunks before eviction");
        report.evicted_chunks > 0
    }

    fn wanted_coords(&self, centre: ChunkCoord) -> Vec<ChunkCoord> {
        let horizontal = self.area.horizontal_radius();
        let vertical = self.area.vertical_radius();
        let mut coords = Vec::with_capacity(self.area.chunk_count());
        for dz in -horizontal..=horizontal {
            for dy in -vertical..=vertical {
                for dx in -horizontal..=horizontal {
                    coords.push(ChunkCoord {
                        x: centre.x + dx,
                        y: centre.y + dy,
                        z: centre.z + dz,
                    });
                }
            }
        }
        coords
    }
}

fn within(coord: ChunkCoord, centre: ChunkCoord, horizontal: i32, vertical: i32) -> bool {
    (coord.x - centre.x).abs() <= horizontal
        && (coord.z - centre.z).abs() <= horizontal
        && (coord.y - centre.y).abs() <= vertical
}

fn squared_chunk_distance(coord: ChunkCoord, centre: ChunkCoord) -> i64 {
    let dx = i64::from(coord.x - centre.x);
    let dy = i64::from(coord.y - centre.y);
    let dz = i64::from(coord.z - centre.z);
    dx * dx + dy * dy + dz * dz
}

#[cfg(test)]
mod tests {
    use super::{EVICTION_MARGIN_CHUNKS, squared_chunk_distance, within};
    use cosmos_core::coord::ChunkCoord;

    const ORIGIN: ChunkCoord = ChunkCoord { x: 0, y: 0, z: 0 };

    #[test]
    fn the_wanted_box_is_wider_than_it_is_tall() {
        assert!(within(ChunkCoord { x: 6, y: 0, z: 0 }, ORIGIN, 6, 2));
        assert!(!within(ChunkCoord { x: 7, y: 0, z: 0 }, ORIGIN, 6, 2));
        assert!(within(ChunkCoord { x: 0, y: 2, z: 0 }, ORIGIN, 6, 2));
        assert!(!within(ChunkCoord { x: 0, y: 3, z: 0 }, ORIGIN, 6, 2));
    }

    /// The margin is what stops a player pacing across a chunk boundary from
    /// unloading and regenerating the same chunk over and over.
    #[test]
    fn the_eviction_margin_is_wider_than_the_load_radius() {
        let load = 6;
        let evict = load + EVICTION_MARGIN_CHUNKS;
        let edge = ChunkCoord {
            x: load,
            y: 0,
            z: 0,
        };
        // One chunk of player movement must not put a just-loaded chunk
        // outside the eviction range.
        let moved = ChunkCoord { x: 1, y: 0, z: 0 };
        assert!(within(edge, moved, evict, evict));
    }

    #[test]
    fn distance_orders_nearest_first() {
        let mut coords = [
            ChunkCoord { x: 5, y: 0, z: 0 },
            ChunkCoord { x: 1, y: 0, z: 0 },
            ChunkCoord { x: 3, y: 0, z: 0 },
        ];
        coords.sort_by_key(|coord| squared_chunk_distance(*coord, ORIGIN));
        assert_eq!(coords[0], ChunkCoord { x: 1, y: 0, z: 0 });
        assert_eq!(coords[2], ChunkCoord { x: 5, y: 0, z: 0 });
    }
}
