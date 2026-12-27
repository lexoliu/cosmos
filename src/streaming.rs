//! Keeps the world populated around the player across an entire multi-planet solar system.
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
//!
//! When configured with a full solar system (`Vec<PlanetDef>`), chunks are
//! automatically generated for whichever planet's surface/atmosphere envelope
//! overlaps that `ChunkCoord`, while deep interplanetary space fast-paths to
//! vacuum chunks without touching terrain noise.

use std::collections::VecDeque;
use std::sync::Arc;

use cosmos_core::biome::BiomeRegistry;
use cosmos_core::coord::{CHUNK_SIZE_I64, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::poi::PoiRegistry;
use cosmos_core::voxel::Voxel;
use cosmos_net::ChunkDataPacket;
use cosmos_physics::GRAVITATIONAL_CONSTANT;
use cosmos_planet::generator::DEEP_SPACE_TEMP_K;
use cosmos_planet::{
    GameWorld, PlanetDef, PlanetKind, SpawnArea, VegetationRegistry, generate_chunk,
};
use cosmos_storage::{DirtyChunk, StorageDatabase};
use cosmos_voxel::{
    ChunkData, ChunkPersistenceSink, ChunkPool, decode_block_entities, encode_block_entities,
};
use glam::{DVec3, Vec3};
use rustc_hash::{FxHashMap, FxHashSet};

/// Chunks inserted per frame. Each insertion dirties a chunk, and the scene
/// buffer is re-packed once per frame for however many landed, so this bounds
/// how much of a frame streaming can take.
const MAX_INSERTS_PER_FRAME: usize = 8;
/// Extra reach, in chunks, before an out-of-range chunk is dropped. Without a
/// margin a player pacing back and forth across a chunk boundary would make
/// the same chunk unload and regenerate over and over.
const EVICTION_MARGIN_CHUNKS: i32 = 2;
/// Clearance above an airless body's peak terrain noise (`m`) before the player
/// is classified as in deep space.
const AIRLESS_SPACE_MARGIN_M: f64 = 64.0;
/// Maximum altitude above a planet's peak terrain noise (`m`) that still counts
/// as standing/landed on a second planet.
const ON_PLANET_SURFACE_MARGIN_M: f64 = 128.0;
/// Maximum altitude above a planet's mean surface (`m`) where the vertical streaming
/// window stays anchored to the surface below the player (keeping ground chunks loaded
/// during high-altitude Creative flight or launch ascent).
const SURFACE_ANCHOR_MAX_ALTITUDE_M: f64 = 1024.0;
/// Half-height (in chunks) of the surface-anchored vertical band kept resident beneath
/// the player (`surface_chunk_y - 2 ..= surface_chunk_y + 2`).
const SURFACE_ANCHOR_HALF_BAND_CHUNKS: i32 = 2;
/// Minimum altitude AGL (`m`) at which the currently dominant host planet also emits
/// a distant-planet impostor sphere so flying high never shows an empty void below.
const HOST_IMPOSTOR_MIN_ALTITUDE_M: f64 = 200.0;
/// Radial inset (`m`) applied to the host planet's impostor sphere while inside its
/// atmosphere so the sphere never Z-fights with resident surface voxel chunks.
const HOST_IMPOSTOR_RADIUS_INSET_M: f64 = 8.0;

/// Skybox/impostor descriptor for a distant planet visible from `viewer_pos`.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanetImpostor {
    /// Unique planetary identifier from `assets/planets.toml`.
    pub name: String,
    /// Archetype classification (`Starter`, `Desert`, `Frozen`, `Volcanic`, etc.).
    pub planet_kind: PlanetKind,
    /// World-space center of the planet in SI metres.
    pub center_world: DVec3,
    /// Unit direction vector from the viewer toward the planet center.
    pub direction: Vec3,
    /// Distance from the viewer to the planet center in metres.
    pub distance_m: f64,
    /// Mean solid surface radius in metres.
    pub radius_m: f64,
    /// Outer atmosphere radius in metres (`radius_m` if airless).
    pub atmosphere_radius_m: f64,
    /// Apparent angular radius in radians (`asin(clamp(radius / distance, 0, 1))`).
    pub angular_radius_rad: f32,
    /// Whether the planet has a visible atmospheric rim.
    pub has_atmosphere: bool,
    /// Representative linear RGB surface tint in `[0, 1]`.
    pub surface_color: [f32; 3],
    /// Representative linear RGB atmosphere rim tint in `[0, 1]`.
    pub atmosphere_color: [f32; 3],
}

/// Everything a worker needs to generate a chunk across any planet in the solar system.
/// Shared rather than cloned per task: the registries are read-only once loaded.
#[derive(Debug)]
struct GeneratorContext {
    planets: Vec<PlanetDef>,
    biomes: BiomeRegistry,
    vegetation: VegetationRegistry,
    pois: PoiRegistry,
}

impl GeneratorContext {
    fn generate(&self, coord: ChunkCoord) -> ChunkData {
        select_overlapping_planet(&self.planets, coord).map_or_else(
            || {
                // Interplanetary vacuum fast path: avoid initializing any noise or biome structures.
                let mut chunk = ChunkData::new(coord);
                chunk.fill_voxel(Voxel::VACUUM.with_temperature_kelvin(DEEP_SPACE_TEMP_K));
                chunk
            },
            |planet| generate_chunk(planet, &self.biomes, &self.vegetation, &self.pois, coord),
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
            let record = cosmos_storage::encode_chunk_bundle(chunk, None)?;
            storage.write_chunk_batch(&[DirtyChunk { record }])?;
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

/// Streams chunks in and out around a moving centre across one or many planets.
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
    /// A streamer for a single `planet`, keeping `area` loaded around whatever centre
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
            vec![planet],
            biomes,
            vegetation,
            pois,
            area,
            StreamerPersistence::default(),
        )
    }

    /// A streamer backed by a `redb` [`StorageDatabase`] for a single `planet`, so evicted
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
            vec![planet],
            biomes,
            vegetation,
            pois,
            area,
            StreamerPersistence::with_storage(storage),
        )
    }

    /// A multi-planet solar-system streamer covering all `planets` loaded from `assets/planets.toml`.
    ///
    /// # Panics
    ///
    /// Panics if `planets` is empty.
    #[must_use]
    pub fn new_solar_system(
        planets: Vec<PlanetDef>,
        biomes: BiomeRegistry,
        vegetation: VegetationRegistry,
        pois: PoiRegistry,
        area: SpawnArea,
    ) -> Self {
        Self::build(
            planets,
            biomes,
            vegetation,
            pois,
            area,
            StreamerPersistence::default(),
        )
    }

    /// A multi-planet solar-system streamer backed by a durable `redb` [`StorageDatabase`].
    ///
    /// # Panics
    ///
    /// Panics if `planets` is empty.
    #[must_use]
    pub fn solar_system_with_storage(
        planets: Vec<PlanetDef>,
        biomes: BiomeRegistry,
        vegetation: VegetationRegistry,
        pois: PoiRegistry,
        area: SpawnArea,
        storage: Arc<StorageDatabase>,
    ) -> Self {
        Self::build(
            planets,
            biomes,
            vegetation,
            pois,
            area,
            StreamerPersistence::with_storage(storage),
        )
    }

    fn build(
        planets: Vec<PlanetDef>,
        biomes: BiomeRegistry,
        vegetation: VegetationRegistry,
        pois: PoiRegistry,
        area: SpawnArea,
        persistence: StreamerPersistence,
    ) -> Self {
        assert!(
            !planets.is_empty(),
            "ChunkStreamer requires at least one planet"
        );
        // Each request owns one slot until its result is drained. Limit
        // outstanding work to a frame of arrivals, including completed jobs.
        let (ready_tx, ready_rx) = flume::bounded(MAX_INSERTS_PER_FRAME);
        Self {
            context: Arc::new(GeneratorContext {
                planets,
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

    /// Returns all planets managed by this streamer.
    #[must_use]
    pub fn planets(&self) -> &[PlanetDef] {
        &self.context.planets
    }

    /// Returns the dominant gravitational planet at `pos` (selecting the planet
    /// exerting the strongest gravitational pull `G · M / r²`, prioritizing any planet
    /// whose surface/atmosphere envelope contains `pos`).
    #[must_use]
    pub fn dominant_planet(&self, pos: WorldPos) -> &PlanetDef {
        dominant_planet_for_pos(&self.context.planets, world_pos_to_dvec3(pos))
    }

    /// Continuous-coordinate variant of [`Self::dominant_planet`].
    #[must_use]
    pub fn dominant_planet_dvec3(&self, pos: DVec3) -> &PlanetDef {
        dominant_planet_for_pos(&self.context.planets, pos)
    }

    /// Radial altitude above the dominant planet's mean surface radius in SI metres.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn altitude_above_surface(&self, pos: WorldPos) -> f64 {
        let planet = self.dominant_planet(pos);
        let dist = (world_pos_to_dvec3(pos) - world_pos_to_dvec3(planet.center)).length();
        dist - planet.radius as f64
    }

    /// Returns `true` when `pos` lies outside the atmosphere / near-surface envelope
    /// of its dominant planet (interplanetary or orbital space).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn is_in_space(&self, pos: WorldPos) -> bool {
        let planet = self.dominant_planet(pos);
        let altitude = (world_pos_to_dvec3(pos) - world_pos_to_dvec3(planet.center)).length()
            - planet.radius as f64;
        if planet.has_atmosphere {
            altitude > planet.atmosphere_height as f64
        } else {
            altitude > f64::from(planet.noise_params.amplitude) + AIRLESS_SPACE_MARGIN_M
        }
    }

    /// Returns `true` when `pos` is near or on the surface of a planet other than `starter_name`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn is_on_second_planet(&self, pos: WorldPos, starter_name: &str) -> bool {
        let planet = self.dominant_planet(pos);
        if planet.name == starter_name {
            return false;
        }
        let altitude = (world_pos_to_dvec3(pos) - world_pos_to_dvec3(planet.center)).length()
            - planet.radius as f64;
        altitude <= f64::from(planet.noise_params.amplitude) + ON_PLANET_SURFACE_MARGIN_M
    }

    /// Computes skybox/impostor descriptors for every planet whose live voxel envelope
    /// does not currently enclose `viewer_pos`, sorted farthest-to-nearest for back-to-front rendering.
    #[must_use]
    pub fn distant_planet_impostors(&self, viewer_pos: DVec3) -> Vec<PlanetImpostor> {
        compute_distant_planet_impostors(&self.context.planets, viewer_pos)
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
        let restored = self.dispatch_pending(world, MAX_INSERTS_PER_FRAME - inserted);
        inserted > 0 || evicted || restored
    }

    fn collect_ready(&mut self, world: &mut GameWorld, centre: ChunkCoord) -> usize {
        let horizontal = self.area.horizontal_radius();
        let vertical = self.area.vertical_radius();
        let surface_anchor = self.surface_anchor_chunk(centre);
        let mut inserted = 0;
        for _ in 0..MAX_INSERTS_PER_FRAME {
            let Ok(chunk) = self.ready_rx.try_recv() else {
                break;
            };
            let coord = chunk.coord();
            self.in_flight.remove(&coord);
            // The player can walk out of range while a chunk is generating.
            // Return its backing buffer to ChunkPool rather than pinning it.
            if !within_streaming_window(coord, centre, surface_anchor, horizontal, vertical, 0) {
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
            inserted += 1;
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

    /// Share the insertion budget with new terrain, preserving distance
    /// order when returning to a region with a large number of edits.
    fn dispatch_pending(&mut self, world: &mut GameWorld, mut remaining: usize) -> bool {
        let mut restored_any = false;
        while self.in_flight.len() < MAX_INSERTS_PER_FRAME {
            let Some(coord) = self.pending.pop_front() else {
                return restored_any;
            };
            if world.voxels().get_chunk(coord).is_some() || self.in_flight.contains(&coord) {
                continue;
            }
            if remaining == 0 && self.persistence.chunks.contains_key(&coord) {
                self.pending.push_front(coord);
                break;
            }
            if let Some(restored) = self
                .persistence
                .load_chunk(coord, world.voxels_mut().pool_mut())
            {
                world.insert_generated_chunk(restored);
                remaining -= 1;
                restored_any = true;
                continue;
            }
            self.in_flight.insert(coord);
            let context = Arc::clone(&self.context);
            let ready = self.ready_tx.clone();
            rayon::spawn(move || {
                // The receiver is dropped when the session ends; a chunk
                // finishing after that is simply discarded.
                if let Err(flume::TrySendError::Full(_)) = ready.try_send(context.generate(coord)) {
                    debug_assert!(false, "every pending chunk has a reserved slot");
                    tracing::error!(?coord, "generated chunk lost its reserved slot");
                }
            });
        }
        restored_any
    }

    fn evict(&mut self, world: &mut GameWorld, centre: ChunkCoord) -> bool {
        let horizontal = self.area.horizontal_radius();
        let vertical = self.area.vertical_radius();
        let surface_anchor = self.surface_anchor_chunk(centre);
        let report = world
            .voxels_mut()
            .evict_chunks_where(
                |coord| {
                    !within_streaming_window(
                        coord,
                        centre,
                        surface_anchor,
                        horizontal,
                        vertical,
                        EVICTION_MARGIN_CHUNKS,
                    )
                },
                &mut self.persistence,
            )
            .expect("flush dirty chunks before eviction");
        report.evicted_chunks > 0
    }

    /// Computes the surface anchor chunk radially beneath `centre` on the dominant planet
    /// whenever the viewer is within [`SURFACE_ANCHOR_MAX_ALTITUDE_M`] (`1024 m`) AGL.
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn surface_anchor_chunk(&self, centre: ChunkCoord) -> Option<ChunkCoord> {
        let centre_world = chunk_center_dvec3(centre);
        let planet = dominant_planet_for_pos(&self.context.planets, centre_world);
        let planet_center = world_pos_to_dvec3(planet.center);
        let offset = centre_world - planet_center;
        let dist = offset.length();
        let radius = planet.radius.max(1) as f64;
        let altitude_agl = dist - radius;
        if !(-128.0..=SURFACE_ANCHOR_MAX_ALTITUDE_M).contains(&altitude_agl) {
            return None;
        }
        let radial_dir = if dist > 1e-6 { offset / dist } else { DVec3::Y };
        let surface_point = planet_center + radial_dir * radius;
        let surface_wp = WorldPos {
            x: surface_point.x.floor() as i64,
            y: surface_point.y.floor() as i64,
            z: surface_point.z.floor() as i64,
        };
        let (surface_chunk, _) = surface_wp.to_chunk_and_local();
        Some(surface_chunk)
    }

    /// Returns whether `coord` should remain resident (not evicted) around `centre`,
    /// accounting for both the player's local box and any active surface-anchored band.
    #[must_use]
    pub fn should_keep_loaded(&self, coord: ChunkCoord, centre: ChunkCoord) -> bool {
        let horizontal = self.area.horizontal_radius();
        let vertical = self.area.vertical_radius();
        let surface_anchor = self.surface_anchor_chunk(centre);
        within_streaming_window(
            coord,
            centre,
            surface_anchor,
            horizontal,
            vertical,
            EVICTION_MARGIN_CHUNKS,
        )
    }

    fn wanted_coords(&self, centre: ChunkCoord) -> Vec<ChunkCoord> {
        let horizontal = self.area.horizontal_radius();
        let vertical = self.area.vertical_radius();
        let surface_anchor = self.surface_anchor_chunk(centre);
        let mut coords = Vec::with_capacity(self.area.chunk_count());
        let mut seen = FxHashSet::default();
        for dz in -horizontal..=horizontal {
            for dy in -vertical..=vertical {
                for dx in -horizontal..=horizontal {
                    let c = ChunkCoord {
                        x: centre.x + dx,
                        y: centre.y + dy,
                        z: centre.z + dz,
                    };
                    if seen.insert(c) {
                        coords.push(c);
                    }
                }
            }
        }
        if let Some(surface) = surface_anchor {
            for dz in -horizontal..=horizontal {
                for dy in -SURFACE_ANCHOR_HALF_BAND_CHUNKS..=SURFACE_ANCHOR_HALF_BAND_CHUNKS {
                    for dx in -horizontal..=horizontal {
                        let c = ChunkCoord {
                            x: surface.x + dx,
                            y: surface.y + dy,
                            z: surface.z + dz,
                        };
                        if seen.insert(c) {
                            coords.push(c);
                        }
                    }
                }
            }
        }
        coords
    }
}

/// Computes distant planet impostors for all planets visible from `viewer_pos`,
/// sorted farthest-first for painter's-order rendering.
///
/// The viewer's current host planet is omitted near ground level (`altitude <= 200 m`),
/// and emitted with an 8 m radial inset whenever the viewer ascends above `200 m` AGL
/// inside its atmosphere so flying high or launching to orbit always shows the curved
/// planet beneath without Z-fighting resident voxel chunks.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn compute_distant_planet_impostors(
    planets: &[PlanetDef],
    viewer_pos: DVec3,
) -> Vec<PlanetImpostor> {
    let mut impostors = Vec::with_capacity(planets.len());
    for planet in planets {
        let center_world = world_pos_to_dvec3(planet.center);
        let delta = center_world - viewer_pos;
        let distance_m = delta.length();
        let raw_radius_m = planet.radius.max(1) as f64;
        let atmosphere_radius_m = planet.outer_atmosphere_radius().max(1) as f64;
        let exclusion_radius = atmosphere_radius_m.max(raw_radius_m + AIRLESS_SPACE_MARGIN_M);
        let altitude_agl = distance_m - raw_radius_m;
        if distance_m <= 1e-3 {
            continue;
        }
        let radius_m = if distance_m <= exclusion_radius {
            if altitude_agl <= HOST_IMPOSTOR_MIN_ALTITUDE_M {
                continue;
            }
            (raw_radius_m - HOST_IMPOSTOR_RADIUS_INSET_M).max(1.0)
        } else {
            raw_radius_m
        };
        let direction = (delta / distance_m).as_vec3();
        let angular_radius_rad = (radius_m / distance_m).clamp(0.0, 1.0).asin() as f32;
        let (surface_color, atmosphere_color) = planet_impostor_palette(planet.planet_kind);
        impostors.push(PlanetImpostor {
            name: planet.name.clone(),
            planet_kind: planet.planet_kind,
            center_world,
            direction,
            distance_m,
            radius_m,
            atmosphere_radius_m,
            angular_radius_rad,
            has_atmosphere: planet.has_atmosphere,
            surface_color,
            atmosphere_color,
        });
    }
    impostors.sort_by(|a, b| b.distance_m.total_cmp(&a.distance_m));
    impostors
}

/// Selects the dominant gravitational planet for `pos` from a non-empty `planets` slice.
#[allow(clippy::cast_precision_loss)]
fn dominant_planet_for_pos(planets: &[PlanetDef], pos: DVec3) -> &PlanetDef {
    let mut best_idx = 0usize;
    let mut best_inside = false;
    let mut best_gravity = -1.0_f64;
    let mut best_surface_alt = f64::INFINITY;

    for (idx, planet) in planets.iter().enumerate() {
        let center = world_pos_to_dvec3(planet.center);
        let dist_sq = (pos - center).length_squared();
        let dist = dist_sq.sqrt();
        let envelope = planet_envelope_radius(planet);
        let inside = dist <= envelope;
        let surface_alt = dist - planet.radius as f64;
        let gravity = if dist_sq < 1.0 {
            f64::INFINITY
        } else {
            GRAVITATIONAL_CONSTANT * planet.mass_kg / dist_sq
        };

        let better = match (inside, best_inside) {
            (true, false) => true,
            (false, true) => false,
            _ => {
                gravity > best_gravity
                    || ((gravity - best_gravity).abs() <= 1e-12 && surface_alt < best_surface_alt)
            }
        };

        if better {
            best_idx = idx;
            best_inside = inside;
            best_gravity = gravity;
            best_surface_alt = surface_alt;
        }
    }

    &planets[best_idx]
}

/// Selects the planet whose terrain/sea/atmosphere envelope overlaps `coord`, if any.
#[allow(clippy::cast_precision_loss)]
fn select_overlapping_planet(planets: &[PlanetDef], coord: ChunkCoord) -> Option<&PlanetDef> {
    let min_x = i64::from(coord.x) * CHUNK_SIZE_I64;
    let min_y = i64::from(coord.y) * CHUNK_SIZE_I64;
    let min_z = i64::from(coord.z) * CHUNK_SIZE_I64;
    let max_x = min_x + CHUNK_SIZE_I64 - 1;
    let max_y = min_y + CHUNK_SIZE_I64 - 1;
    let max_z = min_z + CHUNK_SIZE_I64 - 1;

    let mut best: Option<(&PlanetDef, f64)> = None;
    for planet in planets {
        let cx = (planet.center.x.clamp(min_x, max_x) - planet.center.x) as f64;
        let cy = (planet.center.y.clamp(min_y, max_y) - planet.center.y) as f64;
        let cz = (planet.center.z.clamp(min_z, max_z) - planet.center.z) as f64;
        let min_dist_sq = cx.mul_add(cx, cy.mul_add(cy, cz * cz));
        let bound = planet_envelope_radius(planet);
        if min_dist_sq < bound * bound {
            let surface_clearance = min_dist_sq.sqrt() - planet.radius as f64;
            match best {
                None => best = Some((planet, surface_clearance)),
                Some((_, best_clearance)) if surface_clearance < best_clearance => {
                    best = Some((planet, surface_clearance));
                }
                _ => {}
            }
        }
    }
    best.map(|(planet, _)| planet)
}

#[allow(clippy::cast_precision_loss)]
fn planet_envelope_radius(planet: &PlanetDef) -> f64 {
    let max_terrain_r = planet.radius as f64 + f64::from(planet.noise_params.amplitude) + 2.0;
    let max_sea_r = planet.sea_level.map_or(0.0, |sea| sea as f64);
    let max_atmo_r = if planet.has_atmosphere {
        (planet.radius + planet.atmosphere_height) as f64
    } else {
        0.0
    };
    max_terrain_r.max(max_sea_r).max(max_atmo_r)
}

#[allow(clippy::cast_precision_loss)]
const fn world_pos_to_dvec3(pos: WorldPos) -> DVec3 {
    DVec3::new(pos.x as f64, pos.y as f64, pos.z as f64)
}

const fn planet_impostor_palette(kind: PlanetKind) -> ([f32; 3], [f32; 3]) {
    match kind {
        PlanetKind::Starter => ([0.24, 0.52, 0.34], [0.35, 0.62, 0.95]),
        PlanetKind::Desert => ([0.78, 0.52, 0.28], [0.92, 0.68, 0.42]),
        PlanetKind::Frozen => ([0.72, 0.84, 0.94], [0.58, 0.78, 0.96]),
        PlanetKind::Volcanic => ([0.42, 0.16, 0.10], [0.90, 0.36, 0.14]),
        PlanetKind::Radiation => ([0.46, 0.64, 0.24], [0.54, 0.88, 0.30]),
        PlanetKind::GasGiant => ([0.76, 0.64, 0.48], [0.84, 0.72, 0.52]),
        PlanetKind::AsteroidBelt => ([0.44, 0.43, 0.42], [0.0, 0.0, 0.0]),
    }
}

#[allow(clippy::cast_precision_loss)]
fn chunk_center_dvec3(coord: ChunkCoord) -> DVec3 {
    let half = (CHUNK_SIZE_I64 as f64) * 0.5;
    DVec3::new(
        (i64::from(coord.x) * CHUNK_SIZE_I64) as f64 + half,
        (i64::from(coord.y) * CHUNK_SIZE_I64) as f64 + half,
        (i64::from(coord.z) * CHUNK_SIZE_I64) as f64 + half,
    )
}

const fn within_streaming_window(
    coord: ChunkCoord,
    centre: ChunkCoord,
    surface_anchor: Option<ChunkCoord>,
    horizontal: i32,
    vertical: i32,
    margin: i32,
) -> bool {
    if within(coord, centre, horizontal + margin, vertical + margin) {
        return true;
    }
    if let Some(surface) = surface_anchor {
        return within(
            coord,
            surface,
            horizontal + margin,
            SURFACE_ANCHOR_HALF_BAND_CHUNKS + margin,
        );
    }
    false
}

const fn within(coord: ChunkCoord, centre: ChunkCoord, horizontal: i32, vertical: i32) -> bool {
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
    use super::{
        ChunkStreamer, EVICTION_MARGIN_CHUNKS, select_overlapping_planet, squared_chunk_distance,
        within,
    };
    use cosmos_core::biome::BiomeRegistry;
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::poi::PoiRegistry;
    use cosmos_planet::{SpawnArea, VegetationRegistry};
    use glam::DVec3;

    const ORIGIN: ChunkCoord = ChunkCoord { x: 0, y: 0, z: 0 };

    fn build_solar_system_streamer() -> ChunkStreamer {
        let biomes = BiomeRegistry::from_toml_str(include_str!("../assets/biomes.toml"))
            .expect("load biomes");
        let vegetation =
            VegetationRegistry::from_toml_str(include_str!("../assets/vegetation.toml"))
                .expect("load vegetation");
        let pois =
            PoiRegistry::from_toml_str(include_str!("../assets/pois.toml")).expect("load pois");
        let planet_reg = cosmos_compiled_assets::planets();
        let planets = planet_reg.iter().cloned().collect();
        ChunkStreamer::new_solar_system(planets, biomes, vegetation, pois, SpawnArea::new(2, 1))
    }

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

    #[test]
    fn solar_system_dominant_planet_altitude_space_and_second_planet_queries() {
        let streamer = build_solar_system_streamer();
        assert!(streamer.planets().len() >= 5);

        // Standing on Terra surface (r = 5000).
        let terra_surface = WorldPos {
            x: 0,
            y: 5005,
            z: 0,
        };
        assert_eq!(streamer.dominant_planet(terra_surface).name, "start");
        assert!((streamer.altitude_above_surface(terra_surface) - 5.0).abs() < 1e-6);
        assert!(!streamer.is_in_space(terra_surface));
        assert!(!streamer.is_on_second_planet(terra_surface, "start"));

        // Above Terra atmosphere (r = 14000, AGL = 9000 > 8000).
        let terra_orbit = WorldPos {
            x: 0,
            y: 14_000,
            z: 0,
        };
        assert_eq!(streamer.dominant_planet(terra_orbit).name, "start");
        assert!(streamer.is_in_space(terra_orbit));
        assert!(!streamer.is_on_second_planet(terra_orbit, "start"));

        // Interplanetary deep space halfway between Terra and Desert.
        let deep_space = WorldPos {
            x: 30_000,
            y: 0,
            z: 0,
        };
        assert!(streamer.is_in_space(deep_space));
        assert!(!streamer.is_on_second_planet(deep_space, "start"));

        // Approaching Desert in space outside its 11 200 m outer atmosphere (desert dominant).
        let desert_approach = WorldPos {
            x: 48_000,
            y: 0,
            z: 0,
        };
        assert_eq!(streamer.dominant_planet(desert_approach).name, "desert");
        assert!(streamer.is_in_space(desert_approach));
        assert!(!streamer.is_on_second_planet(desert_approach, "start"));

        // Landed on Desert surface (center = 60000, radius = 4300).
        let desert_surface = WorldPos {
            x: 60_000,
            y: 4305,
            z: 0,
        };
        assert_eq!(streamer.dominant_planet(desert_surface).name, "desert");
        assert!((streamer.altitude_above_surface(desert_surface) - 5.0).abs() < 1e-6);
        assert!(!streamer.is_in_space(desert_surface));
        assert!(streamer.is_on_second_planet(desert_surface, "start"));

        // Frozen world at (-60000, 4705, 0).
        let frozen_surface = WorldPos {
            x: -60_000,
            y: 4705,
            z: 0,
        };
        assert_eq!(streamer.dominant_planet(frozen_surface).name, "frozen");
        assert!(streamer.is_on_second_planet(frozen_surface, "start"));
    }

    #[test]
    fn multi_planet_chunk_selection_generates_vacuum_in_deep_space_and_terrain_on_second_planet() {
        let streamer = build_solar_system_streamer();

        // Interplanetary deep space chunk: no overlapping planet -> instant vacuum chunk.
        let (space_chunk_coord, _) = WorldPos {
            x: 30_000,
            y: 0,
            z: 0,
        }
        .to_chunk_and_local();
        assert!(select_overlapping_planet(streamer.planets(), space_chunk_coord).is_none());
        let space_chunk = streamer.context.generate(space_chunk_coord);
        assert!(
            space_chunk.material.iter().all(|&m| m == 0),
            "deep space chunk must contain no solid terrain"
        );

        // Desert planet surface chunk: selects `desert` and produces solid terrain!
        let (desert_chunk_coord, _) = WorldPos {
            x: 60_000,
            y: 4290,
            z: 0,
        }
        .to_chunk_and_local();
        let selected = select_overlapping_planet(streamer.planets(), desert_chunk_coord)
            .expect("desert surface chunk must overlap desert planet");
        assert_eq!(selected.name, "desert");
        let desert_chunk = streamer.context.generate(desert_chunk_coord);
        assert!(
            desert_chunk.material.iter().any(|&m| m != 0),
            "desert surface chunk must contain generated solid terrain"
        );
    }

    #[test]
    fn distant_planet_impostors_excludes_host_planet_and_sorts_farthest_first() {
        let streamer = build_solar_system_streamer();

        // Standing on Terra: Terra is excluded (live voxels), all other planets appear in sky.
        let terra_impostors = streamer.distant_planet_impostors(DVec3::new(0.0, 5005.0, 0.0));
        assert!(terra_impostors.iter().all(|imp| imp.name != "start"));
        assert_eq!(terra_impostors.len(), streamer.planets().len() - 1);
        for pair in terra_impostors.windows(2) {
            assert!(
                pair[0].distance_m >= pair[1].distance_m,
                "impostors must be sorted farthest-first for back-to-front rendering"
            );
        }
        let desert_imp = terra_impostors
            .iter()
            .find(|imp| imp.name == "desert")
            .expect("desert must be visible from Terra");
        assert!(desert_imp.angular_radius_rad > 0.05);
        assert!(desert_imp.direction.x > 0.99);

        // In deep interplanetary space: every planet in the solar system is an impostor.
        let space_impostors = streamer.distant_planet_impostors(DVec3::new(30_000.0, 0.0, 0.0));
        assert_eq!(space_impostors.len(), streamer.planets().len());

        // Flying high above Terra (> 200 m AGL): Terra itself is emitted with an 8 m inset
        // so the curved planet stays visible beneath the player without Z-fighting voxels.
        let high_flight_impostors = streamer.distant_planet_impostors(DVec3::new(0.0, 5350.0, 0.0));
        let host_imp = high_flight_impostors
            .iter()
            .find(|imp| imp.name == "start")
            .expect("host planet impostor must appear when flying > 200 m AGL");
        assert!((host_imp.radius_m - (5000.0 - 8.0)).abs() < 1e-6);
        assert!(host_imp.direction.y < -0.99);
    }

    #[test]
    fn high_altitude_flight_up_to_800m_keeps_surface_chunks_loaded_and_not_evicted() {
        let streamer = build_solar_system_streamer();
        let (surface_chunk, _) = WorldPos {
            x: 0,
            y: 5000,
            z: 0,
        }
        .to_chunk_and_local();

        for altitude_agl in [300_i64, 800_i64] {
            let (player_chunk, _) = WorldPos {
                x: 0,
                y: 5000 + altitude_agl,
                z: 0,
            }
            .to_chunk_and_local();
            let anchor = streamer
                .surface_anchor_chunk(player_chunk)
                .expect("surface anchor must be active within 1024 m AGL");
            assert_eq!(anchor, surface_chunk);

            let wanted = streamer.wanted_coords(player_chunk);
            for dy in -2..=2 {
                let ground = ChunkCoord {
                    x: surface_chunk.x,
                    y: surface_chunk.y + dy,
                    z: surface_chunk.z,
                };
                assert!(
                    wanted.contains(&ground),
                    "surface chunk {ground:?} must remain requested at {altitude_agl} m AGL"
                );
                assert!(
                    streamer.should_keep_loaded(ground, player_chunk),
                    "surface chunk {ground:?} must not be evicted at {altitude_agl} m AGL"
                );
            }
        }
    }
}
