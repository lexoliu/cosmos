use cosmos_compiled_assets as compiled_assets;
use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::material::Phase;
use cosmos_core::voxel::MaterialId;
use cosmos_engine::RenderSnapshot;
use cosmos_render::{
    ArenaFlushStats, ChunkRebuildInput, ComputePresenter, InteractionProbe, PartialRebuildStats,
    S64, S64Lod, SceneArena, rebuild_chunks_parallel,
};
use cosmos_voxel::{ChunkData, L1_DIRTY_ALL, VoxelWorld};
use rustc_hash::{FxHashMap, FxHashSet};

use cosmos::falling_blocks::{FallingBlockRenderer, FallingBlockSnapshot};

use crate::creature_render::CreatureDynamicRenderer;
use crate::ingame::{CreatureRenderSnapshot, InteractionProbeResult, InteractionTarget};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PendingGpuOp {
    Upsert,
    Remove,
}

#[derive(Debug)]
pub struct RenderBridge {
    resident: FxHashMap<ChunkCoord, S64>,
    arena: SceneArena,
    pending_gpu_ops: FxHashMap<ChunkCoord, PendingGpuOp>,
    presenter_synced: bool,
    generation: u64,
    last_rebuild_stats: PartialRebuildStats,
    liquid_materials: Vec<bool>,
    hidden_creature_positions: FxHashSet<WorldPos>,
    hidden_creature_indices: FxHashMap<ChunkCoord, Vec<usize>>,
    creatures: CreatureDynamicRenderer,
    #[allow(dead_code, reason = "called by Wave 2 runtime integration")]
    falling_blocks: FallingBlockRenderer,
}

fn build_liquid_material_table() -> Vec<bool> {
    let materials = compiled_assets::materials();
    let mut table = vec![false; materials.len()];
    for (id, slot) in table.iter_mut().enumerate() {
        let Ok(mat_id) = MaterialId::try_from(id) else {
            break;
        };
        if let Some(def) = materials.get(mat_id) {
            *slot = def.phase_at_293k == Phase::Liquid;
        }
    }
    table
}

fn is_liquid_material(table: &[bool], material: MaterialId) -> bool {
    table.get(usize::from(material)).copied().unwrap_or(false)
}

enum RenderMaterialBuf<'a> {
    Borrowed(&'a [MaterialId; CHUNK_VOLUME]),
    Owned(Box<[MaterialId; CHUNK_VOLUME]>),
}

impl RenderMaterialBuf<'_> {
    fn as_array(&self) -> &[MaterialId; CHUNK_VOLUME] {
        match self {
            Self::Borrowed(buf) => buf,
            Self::Owned(buf) => buf,
        }
    }
}

/// Merge open liquid fluid cells (`material == 0`, `fluid_level > 0`, liquid phase)
/// into the rendered S64 material array while keeping gases transparent (`0`) and
/// masking any static `1x1x1` creature occupancy markers replaced by dynamic bodies.
/// Returns a zero-copy borrow when the chunk contains neither visible fluid nor masked markers.
fn effective_render_materials<'a>(
    chunk: &'a ChunkData,
    liquid_materials: &[bool],
    hidden_indices: Option<&[usize]>,
) -> RenderMaterialBuf<'a> {
    let has_hidden = hidden_indices.is_some_and(|indices| !indices.is_empty());
    let first_visible_fluid = chunk.ext.as_deref().and_then(|ext| {
        (0..CHUNK_VOLUME).find(|&i| {
            ext.fluid_level[i] > 0
                && chunk.material[i] == 0
                && is_liquid_material(liquid_materials, ext.fluid_type[i])
        })
    });
    if first_visible_fluid.is_none() && !has_hidden {
        return RenderMaterialBuf::Borrowed(&chunk.material);
    }
    let mut merged = chunk.material.clone();
    if let (Some(start_idx), Some(ext)) = (first_visible_fluid, chunk.ext.as_deref()) {
        for i in start_idx..CHUNK_VOLUME {
            if ext.fluid_level[i] > 0
                && merged[i] == 0
                && is_liquid_material(liquid_materials, ext.fluid_type[i])
            {
                merged[i] = ext.fluid_type[i];
            }
        }
    }
    if let Some(indices) = hidden_indices {
        for &idx in indices {
            if idx < CHUNK_VOLUME {
                merged[idx] = 0;
            }
        }
    }
    RenderMaterialBuf::Owned(merged)
}

impl Default for RenderBridge {
    fn default() -> Self {
        Self::new()
    }
}

fn decode_direction(face: u32) -> Direction {
    match face {
        0 => Direction::PosX,
        1 => Direction::NegX,
        2 => Direction::PosY,
        3 => Direction::NegY,
        4 => Direction::PosZ,
        5 => Direction::NegZ,
        _ => panic!("interaction probe returned invalid face {face}"),
    }
}

impl RenderBridge {
    #[must_use]
    pub fn new() -> Self {
        Self {
            resident: FxHashMap::default(),
            arena: SceneArena::default(),
            pending_gpu_ops: FxHashMap::default(),
            presenter_synced: false,
            generation: 0,
            last_rebuild_stats: PartialRebuildStats::default(),
            liquid_materials: build_liquid_material_table(),
            hidden_creature_positions: FxHashSet::default(),
            hidden_creature_indices: FxHashMap::default(),
            creatures: CreatureDynamicRenderer::new(),
            falling_blocks: FallingBlockRenderer::new(),
        }
    }

    /// Incrementally rebuild only the dirty `4x4x4` L1 subtrees reported by
    /// `VoxelWorld::take_render_dirty` across `rayon` workers and update the
    /// persistent scene arena in place.
    ///
    /// Returns whether any resident chunk was added, updated, or removed.
    pub fn sync_world(&mut self, world: &mut VoxelWorld) -> bool {
        let dirty = world.take_render_dirty();
        if dirty.is_empty() {
            return false;
        }

        let mut removed = Vec::new();
        let mut prepared: Vec<(ChunkCoord, [u64; 8], RenderMaterialBuf<'_>)> =
            Vec::with_capacity(dirty.len());
        for (coord, dirty_mask) in dirty {
            match world.get_chunk(coord) {
                Some(chunk) => {
                    prepared.push((
                        coord,
                        dirty_mask,
                        effective_render_materials(
                            chunk,
                            &self.liquid_materials,
                            self.hidden_creature_indices.get(&coord).map(Vec::as_slice),
                        ),
                    ));
                }
                // Dirtied and then gone: the chunk unloaded, so it must leave
                // the resident set or it would keep rendering as a ghost.
                None => removed.push(coord),
            }
        }
        let inputs: Vec<ChunkRebuildInput<'_>> = prepared
            .iter()
            .map(|(coord, dirty_mask, material)| ChunkRebuildInput {
                coord: *coord,
                existing: self.resident.get(coord),
                material: material.as_array(),
                dirty_mask: *dirty_mask,
                target_lod: S64Lod::L2,
            })
            .collect();

        let rebuilt = if inputs.is_empty() {
            Vec::new()
        } else {
            rebuild_chunks_parallel(&inputs)
        };

        let mut changed = false;
        let mut stats = PartialRebuildStats::default();

        for coord in removed {
            if self.resident.remove(&coord).is_some() {
                self.arena.remove_chunk(coord);
                self.pending_gpu_ops.insert(coord, PendingGpuOp::Remove);
                changed = true;
            }
        }

        for result in rebuilt {
            stats.rebuilt_leaves += result.stats.rebuilt_leaves;
            stats.reused_leaves += result.stats.reused_leaves;
            stats.reused_octants += result.stats.reused_octants;
            self.arena
                .upsert_chunk(result.coord, &result.s64)
                .expect("scene arena exceeded GPU voxel budget");
            self.resident.insert(result.coord, result.s64);
            self.pending_gpu_ops
                .insert(result.coord, PendingGpuOp::Upsert);
            changed = true;
        }

        self.last_rebuild_stats = stats;
        if changed {
            self.generation += 1;
        }
        changed
    }

    /// Consumes an immutable copy-on-write [`RenderSnapshot`] published by `cosmos-engine`
    /// over its bounded `flume` snapshot channel, rebuilding only dirty `4x4x4` L1 leaves
    /// without ever locking or mutating `VoxelWorld`.
    pub fn apply_render_snapshot(&mut self, snapshot: &RenderSnapshot) -> bool {
        if snapshot.dirty_chunks.is_empty() && snapshot.unloaded_chunks.is_empty() {
            return false;
        }

        let prepared: Vec<(ChunkCoord, [u64; 8], RenderMaterialBuf<'_>)> = snapshot
            .dirty_chunks
            .iter()
            .map(|entry| {
                (
                    entry.coord,
                    entry.l1_dirty_mask,
                    effective_render_materials(
                        &entry.data,
                        &self.liquid_materials,
                        self.hidden_creature_indices
                            .get(&entry.coord)
                            .map(Vec::as_slice),
                    ),
                )
            })
            .collect();
        let inputs: Vec<ChunkRebuildInput<'_>> = prepared
            .iter()
            .map(|(coord, dirty_mask, material)| ChunkRebuildInput {
                coord: *coord,
                existing: self.resident.get(coord),
                material: material.as_array(),
                dirty_mask: *dirty_mask,
                target_lod: S64Lod::L2,
            })
            .collect();

        let rebuilt = if inputs.is_empty() {
            Vec::new()
        } else {
            rebuild_chunks_parallel(&inputs)
        };

        let mut changed = false;
        let mut stats = PartialRebuildStats::default();

        for &coord in snapshot.unloaded_chunks.iter() {
            if self.resident.remove(&coord).is_some() {
                self.arena.remove_chunk(coord);
                self.pending_gpu_ops.insert(coord, PendingGpuOp::Remove);
                changed = true;
            }
        }

        for result in rebuilt {
            stats.rebuilt_leaves += result.stats.rebuilt_leaves;
            stats.reused_leaves += result.stats.reused_leaves;
            stats.reused_octants += result.stats.reused_octants;
            self.arena
                .upsert_chunk(result.coord, &result.s64)
                .expect("scene arena exceeded GPU voxel budget");
            self.resident.insert(result.coord, result.s64);
            self.pending_gpu_ops
                .insert(result.coord, PendingGpuOp::Upsert);
            changed = true;
        }

        self.last_rebuild_stats = stats;
        if changed {
            self.generation += 1;
        }
        changed
    }

    /// Stream pending chunk upserts and removals into `presenter`'s persistent
    /// [`GpuSceneArena`](cosmos_render::GpuSceneArena) and flush only dirty byte
    /// ranges to the GPU.
    pub fn flush_to_presenter(
        &mut self,
        presenter: &mut ComputePresenter,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> ArenaFlushStats {
        if self.presenter_synced {
            for (coord, op) in self.pending_gpu_ops.drain() {
                match op {
                    PendingGpuOp::Upsert => {
                        if let Some(s64) = self.resident.get(&coord) {
                            presenter
                                .upsert_chunk_s64(coord, s64)
                                .expect("presenter scene arena exceeded GPU voxel budget");
                        }
                    }
                    PendingGpuOp::Remove => {
                        presenter.remove_chunk_s64(coord);
                    }
                }
            }
        } else {
            presenter.scene_arena_mut().clear();
            for (&coord, s64) in &self.resident {
                presenter
                    .upsert_chunk_s64(coord, s64)
                    .expect("presenter scene arena exceeded GPU voxel budget");
            }
            self.pending_gpu_ops.clear();
            self.presenter_synced = true;
        }
        presenter.flush_scene_arena(device, queue)
    }

    /// Synchronizes live creature snapshots into sculpted multi-voxel GPU dynamic bodies
    /// while hiding their legacy `1x1x1` static occupancy markers from the terrain S64.
    pub fn sync_creatures(
        &mut self,
        snapshots: &[CreatureRenderSnapshot],
        world: &VoxelWorld,
        presenter: &mut ComputePresenter,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dt_seconds: f32,
    ) {
        let mut next_positions: FxHashSet<WorldPos> = FxHashSet::default();
        for snap in snapshots {
            next_positions.insert(snap.position);
        }

        if next_positions != self.hidden_creature_positions {
            let mut affected_chunks: FxHashSet<ChunkCoord> = FxHashSet::default();
            for pos in self
                .hidden_creature_positions
                .symmetric_difference(&next_positions)
            {
                affected_chunks.insert(pos.to_chunk_and_local().0);
            }
            self.hidden_creature_positions = next_positions;
            self.hidden_creature_indices.clear();
            for &pos in &self.hidden_creature_positions {
                let (coord, local) = pos.to_chunk_and_local();
                self.hidden_creature_indices
                    .entry(coord)
                    .or_default()
                    .push(local.to_index());
            }
            let mut prepared: Vec<(ChunkCoord, RenderMaterialBuf<'_>)> = Vec::new();
            for coord in affected_chunks {
                if let Some(chunk) = world.get_chunk(coord) {
                    prepared.push((
                        coord,
                        effective_render_materials(
                            chunk,
                            &self.liquid_materials,
                            self.hidden_creature_indices.get(&coord).map(Vec::as_slice),
                        ),
                    ));
                }
            }
            if !prepared.is_empty() {
                let inputs: Vec<ChunkRebuildInput<'_>> = prepared
                    .iter()
                    .map(|(coord, material)| ChunkRebuildInput {
                        coord: *coord,
                        existing: self.resident.get(coord),
                        material: material.as_array(),
                        dirty_mask: L1_DIRTY_ALL,
                        target_lod: S64Lod::L2,
                    })
                    .collect();
                for result in rebuild_chunks_parallel(&inputs) {
                    self.arena
                        .upsert_chunk(result.coord, &result.s64)
                        .expect("scene arena exceeded GPU voxel budget");
                    self.resident.insert(result.coord, result.s64);
                    self.pending_gpu_ops
                        .insert(result.coord, PendingGpuOp::Upsert);
                }
                self.generation += 1;
            }
        }

        self.creatures
            .sync_to_presenter(snapshots, dt_seconds, presenter, device, queue);
    }

    /// Removes all creature dynamic bodies and clears marker masks when exiting a session.
    pub fn clear_creatures(
        &mut self,
        presenter: &mut ComputePresenter,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        self.hidden_creature_positions.clear();
        self.hidden_creature_indices.clear();
        self.creatures.clear(presenter, device, queue);
    }

    /// Synchronizes airborne falling granular blocks into `1x1x1` GPU dynamic bodies
    /// at their continuous SI world positions.
    #[allow(dead_code, reason = "called by Wave 2 runtime integration")]
    pub fn sync_falling_blocks(
        &mut self,
        presenter: &mut ComputePresenter,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entities: &[FallingBlockSnapshot],
    ) {
        self.falling_blocks
            .sync_to_presenter(entities, presenter, device, queue);
    }

    /// Removes all falling-block dynamic bodies when exiting an active session.
    #[allow(dead_code, reason = "called by Wave 2 runtime integration")]
    pub fn clear_falling_blocks(
        &mut self,
        presenter: &mut ComputePresenter,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        self.falling_blocks.clear(presenter, device, queue);
    }

    /// Mark the presenter's GPU scene arena out of sync (e.g. after clearing it
    /// when leaving an active session) so the next [`Self::flush_to_presenter`]
    /// re-seeds all resident chunks.
    pub const fn mark_presenter_unsynced(&mut self) {
        self.presenter_synced = false;
    }

    /// Partial S64 rebuild statistics collected during the latest [`Self::sync_world`].
    #[cfg(test)]
    #[must_use]
    pub const fn last_rebuild_stats(&self) -> PartialRebuildStats {
        self.last_rebuild_stats
    }

    /// Identifies the current contents of the scene arena. Every change bumps
    /// it, so a consumer that remembers the last value it flushed can skip
    /// redundant work when the world is idle.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    #[must_use]
    pub fn uploaded_chunk_count(&self) -> usize {
        self.resident.len()
    }

    #[must_use]
    pub fn uploaded_word_count(&self) -> usize {
        self.arena.words().len()
    }

    #[must_use]
    pub fn payload_words(&self) -> &[u32] {
        self.arena.words()
    }

    #[must_use]
    #[allow(clippy::unused_self)]
    pub fn decode_probe(&self, probe: InteractionProbe) -> InteractionProbeResult {
        if probe.has_hit == 0 {
            return InteractionProbeResult { hit: None };
        }
        let material =
            MaterialId::try_from(probe.material).expect("interaction material overflowed u16");
        InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: WorldPos {
                    x: i64::from(probe.hit_x),
                    y: i64::from(probe.hit_y),
                    z: i64::from(probe.hit_z),
                },
                place: WorldPos {
                    x: i64::from(probe.place_x),
                    y: i64::from(probe.place_y),
                    z: i64::from(probe.place_z),
                },
                face: decode_direction(probe.face),
                material,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::voxel::Voxel;
    use cosmos_render::SceneView;
    use cosmos_voxel::{ChunkData, VoxelWorld};

    use super::RenderBridge;

    #[test]
    fn sync_world_rebuilds_only_dirty_l1_leaf_and_removes_unloaded_chunks() {
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let mut chunk = ChunkData::new(coord);
        chunk.material.fill(2);
        world.insert_chunk(chunk);

        let mut bridge = RenderBridge::new();
        assert!(bridge.sync_world(&mut world));
        assert_eq!(bridge.uploaded_chunk_count(), 1);
        assert_eq!(bridge.generation(), 1);
        assert_eq!(
            SceneView::new(bridge.payload_words())
                .sample([5, 5, 5])
                .material,
            2
        );

        // No further edits -> no-op sync.
        assert!(!bridge.sync_world(&mut world));
        assert_eq!(bridge.generation(), 1);

        // Single-voxel edit marks exactly one 4x4x4 L1 leaf dirty.
        world.set_voxel(WorldPos { x: 5, y: 5, z: 5 }, Voxel::solid(9));
        assert!(bridge.sync_world(&mut world));
        assert_eq!(bridge.generation(), 2);
        assert_eq!(bridge.last_rebuild_stats().rebuilt_leaves, 1);
        assert_eq!(bridge.last_rebuild_stats().reused_octants, 7);
        assert_eq!(
            SceneView::new(bridge.payload_words())
                .sample([5, 5, 5])
                .material,
            9
        );
        assert_eq!(
            SceneView::new(bridge.payload_words())
                .sample([20, 20, 20])
                .material,
            2
        );

        // Removing the chunk clears it from the scene arena on the next sync.
        let _ = world.remove_chunk(coord);
        assert!(bridge.sync_world(&mut world));
        assert_eq!(bridge.uploaded_chunk_count(), 0);
        assert!(
            !SceneView::new(bridge.payload_words())
                .sample([5, 5, 5])
                .is_solid()
        );
    }

    #[test]
    fn apply_render_snapshot_rebuilds_only_dirty_leaves_from_cow_engine_snapshot() {
        use cosmos_engine::{EngineCommand, EngineConfig, EngineRuntime, SimulationStages};

        let mut config = EngineConfig::headless_manual(0xBEEF);
        config.simulation.stages = SimulationStages::NONE;
        let (handle, consumers) = EngineRuntime::spawn(config).expect("spawn cosmos-engine");

        let pos = WorldPos { x: 5, y: 5, z: 5 };
        handle
            .send(EngineCommand::SetVoxel {
                actor: None,
                pos,
                voxel: Voxel::solid(9),
            })
            .expect("set voxel");
        let _ = handle.step_once().expect("step tick 1");
        let snap1 = consumers.render_rx.recv().expect("render snapshot 1");

        let mut bridge = RenderBridge::new();
        assert!(bridge.apply_render_snapshot(&snap1));
        assert_eq!(bridge.uploaded_chunk_count(), 1);
        assert_eq!(
            SceneView::new(bridge.payload_words())
                .sample([5, 5, 5])
                .material,
            9
        );

        // Idle tick produces no dirty chunks -> apply_render_snapshot is a no-op.
        let _ = handle.step_once().expect("step tick 2");
        let snap2 = consumers.render_rx.recv().expect("render snapshot 2");
        assert!(!bridge.apply_render_snapshot(&snap2));

        // Evicting the chunk removes it from the scene arena via snapshot.unloaded_chunks.
        handle
            .send(EngineCommand::EvictChunk {
                coord: ChunkCoord { x: 0, y: 0, z: 0 },
            })
            .expect("evict chunk");
        let _ = handle.step_once().expect("step tick 3");
        let snap3 = consumers.render_rx.recv().expect("render snapshot 3");
        assert!(bridge.apply_render_snapshot(&snap3));
        assert_eq!(bridge.uploaded_chunk_count(), 0);

        handle.shutdown().expect("shutdown engine");
    }

    #[test]
    fn liquid_fluids_surface_in_s64_while_gases_stay_transparent() {
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let mut chunk = ChunkData::new(coord);
        // Open air (gas, id 1) stays invisible (0); ocean water (liquid, id 5) renders.
        chunk.set(
            cosmos_core::coord::LocalPos::new(2, 2, 2),
            Voxel::new(0, 1, 255, 293.0, 101_325.0),
        );
        chunk.set(
            cosmos_core::coord::LocalPos::new(4, 4, 4),
            Voxel::new(0, 5, 255, 293.0, 101_325.0),
        );
        world.insert_chunk(chunk);

        let mut bridge = RenderBridge::new();
        assert!(bridge.sync_world(&mut world));
        let view = SceneView::new(bridge.payload_words());
        assert_eq!(view.sample([2, 2, 2]).material, 0);
        assert_eq!(view.sample([4, 4, 4]).material, 5);
    }
}
