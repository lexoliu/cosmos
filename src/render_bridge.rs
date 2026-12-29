use cosmos_compiled_assets as compiled_assets;
use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::material::Phase;
use cosmos_core::voxel::MaterialId;
use cosmos_engine::RenderSnapshot;
use cosmos_render::material_gpu::LiquidLayers;
use cosmos_render::{
    ArenaFlushStats, ChunkRebuildInput, ComputePresenter, InteractionProbe, MaterialGpu,
    PartialRebuildStats, S64, S64Lod, SceneArena, rebuild_chunks_parallel,
};
use cosmos_voxel::{ChunkData, VoxelWorld};
use rustc_hash::{FxHashMap, FxHashSet};

use cosmos::falling_blocks::FallingBlockRenderer;
use cosmos_core::terrain::FallingBody;

use crate::creature_render::CreatureDynamicRenderer;
use crate::ingame::{
    CreatureRenderSnapshot, InGameSession, InteractionProbeResult, InteractionTarget,
};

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
    phases: RenderPhases,
    hidden_creature_positions: FxHashSet<WorldPos>,
    hidden_creature_indices: FxHashMap<ChunkCoord, Vec<usize>>,
    snapshots: Vec<CreatureRenderSnapshot>,
    creatures: CreatureDynamicRenderer,
    #[allow(dead_code, reason = "called by Wave 2 runtime integration")]
    falling_blocks: FallingBlockRenderer,
}

// Phase changes retain the species ID in the simulation. Resolve the
// solid or liquid optical material only when building the render snapshot.
#[derive(Debug)]
struct RenderPhases {
    palette: Vec<MaterialGpu>,
    liquids: Vec<Option<LiquidLayers>>,
    water: MaterialId,
    ice: MaterialId,
}

impl RenderPhases {
    fn new() -> Self {
        let materials = compiled_assets::materials();
        let water = materials.id_of("water").expect("registered water");
        let ice = materials.solid_form(water);
        let mut palette = crate::creature_render::client_palette(&materials);
        let mut liquids = vec![None; materials.len()];
        for (id, _, def) in materials.iter() {
            if def.phase_at_293k == Phase::Liquid {
                liquids[usize::from(id)] = Some(LiquidLayers::append(&mut palette, id));
            }
        }
        for species in [ice, materials.id_of("snow").expect("registered snow")] {
            liquids[usize::from(species)] = liquids[usize::from(water)];
        }
        Self {
            palette,
            liquids,
            water,
            ice,
        }
    }

    fn liquid(&self, material: MaterialId) -> Option<LiquidLayers> {
        self.liquids[usize::from(material)]
    }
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
    phases: &RenderPhases,
    hidden_indices: Option<&[usize]>,
) -> RenderMaterialBuf<'a> {
    let has_hidden = hidden_indices.is_some_and(|indices| !indices.is_empty());
    let frozen = chunk.material.contains(&phases.water);
    // Air, vacuum and solid interiors usually have one fluid species.
    // In that case a single ID comparison protects the whole slab from
    // a per-cell phase lookup, even if temperature and density vary.
    let fluids = chunk.ext.as_deref().filter(|ext| {
        phases.liquid(ext.fluid_type[0]).is_some()
            || ext.fluid_type[1..] != ext.fluid_type[..CHUNK_VOLUME - 1]
    });
    // Occupancy markers may hide water in the only wet cell in a chunk.
    // Search for the first visible liquid only on the zero-copy path.
    let start_idx = if has_hidden || frozen {
        0
    } else if let Some(first) = fluids.and_then(|ext| {
        (0..CHUNK_VOLUME).find(|&i| {
            ext.fluid_level[i] > 0
                && chunk.material[i] == 0
                && phases.liquid(ext.fluid_type[i]).is_some()
        })
    }) {
        first
    } else {
        return RenderMaterialBuf::Borrowed(&chunk.material);
    };
    let mut merged = chunk.material.clone();
    if frozen {
        for mat in &mut *merged {
            if *mat == phases.water {
                *mat = phases.ice;
            }
        }
    }
    if let Some(indices) = hidden_indices {
        for &idx in indices {
            merged[idx] = 0;
        }
    }
    if let Some(ext) = fluids {
        for i in start_idx..CHUNK_VOLUME {
            if merged[i] == 0
                && ext.fluid_level[i] > 0
                && let Some(liquid) = phases.liquid(ext.fluid_type[i])
            {
                merged[i] = liquid.material(ext.fluid_level[i]);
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
            phases: RenderPhases::new(),
            hidden_creature_positions: FxHashSet::default(),
            hidden_creature_indices: FxHashMap::default(),
            snapshots: Vec::new(),
            creatures: CreatureDynamicRenderer::new(),
            falling_blocks: FallingBlockRenderer::new(),
        }
    }

    #[must_use]
    pub fn material_palette(&self) -> &[MaterialGpu] {
        &self.phases.palette
    }

    /// Mask actor occupancy before rebuilding terrain, so a step never uploads a marker
    /// and then removes it in a second rebuild of the same chunk.
    pub fn sync_session(&mut self, session: &mut InGameSession) {
        self.snapshots = session.creature_render_snapshots();
        self.sync_masks(session.world_mut().voxels_mut());
    }

    fn sync_masks(&mut self, world: &mut VoxelWorld) {
        let next: FxHashSet<_> = self
            .snapshots
            .iter()
            .filter(|s| s.cover_albedo.is_none())
            .map(|s| s.position)
            .collect();
        if next != self.hidden_creature_positions {
            for pos in self.hidden_creature_positions.symmetric_difference(&next) {
                let (coord, local) = pos.to_chunk_and_local();
                world.mark_render_dirty(coord, local);
            }
            self.hidden_creature_positions = next;
            self.hidden_creature_indices.clear();
            for pos in &self.hidden_creature_positions {
                let (coord, local) = pos.to_chunk_and_local();
                self.hidden_creature_indices
                    .entry(coord)
                    .or_default()
                    .push(local.to_index());
            }
        }
        self.sync_world(world);
    }

    /// Incrementally rebuild only the dirty `4x4x4` L1 subtrees reported by
    /// `VoxelWorld::take_render_dirty` and update the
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
                            &self.phases,
                            self.hidden_creature_indices.get(&coord).map(Vec::as_slice),
                        ),
                    ));
                }
                // Dirtied and then gone: the chunk unloaded, so it must leave
                // the resident set or it would keep rendering as a ghost.
                None => removed.push(coord),
            }
        }
        self.apply_dirty(&prepared, removed)
    }

    fn apply_dirty(
        &mut self,
        prepared: &[(ChunkCoord, [u64; 8], RenderMaterialBuf<'_>)],
        removed: impl IntoIterator<Item = ChunkCoord>,
    ) -> bool {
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
            if self.resident.get(&result.coord) == Some(&result.s64) {
                continue;
            }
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
                        &self.phases,
                        self.hidden_creature_indices
                            .get(&entry.coord)
                            .map(Vec::as_slice),
                    ),
                )
            })
            .collect();
        self.apply_dirty(&prepared, snapshot.unloaded_chunks.iter().copied())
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

    /// Interpolate joints and refresh motion vectors between simulation ticks.
    pub fn sync_creatures(&mut self, presenter: &mut ComputePresenter, dt_seconds: f32) {
        self.creatures.sync_to_presenter(
            &self.snapshots,
            dt_seconds,
            presenter,
            crate::creature_render::Terrain {
                scene: self.arena.view(),
                palette: &self.phases.palette,
                water: self.phases.water,
            },
        );
    }

    /// Removes all creature dynamic bodies and clears marker masks when exiting a session.
    pub fn clear_creatures(&mut self, presenter: &mut ComputePresenter) {
        self.snapshots.clear();
        self.hidden_creature_positions.clear();
        self.hidden_creature_indices.clear();
        self.creatures.clear(presenter);
    }

    /// Present the latest fixed-step poses without touching authoritative motion.
    pub fn sync_falling_blocks(
        &mut self,
        presenter: &mut ComputePresenter,
        entities: &[FallingBody],
        phase: f64,
    ) {
        self.falling_blocks.sync_to_sink(entities, phase, presenter);
    }

    /// Removes all falling-block dynamic bodies when exiting an active session.
    pub fn clear_falling_blocks(&mut self, presenter: &mut ComputePresenter) {
        self.falling_blocks.clear(presenter);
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

    pub fn apply_probe(&self, session: &mut InGameSession, probe: InteractionProbe) {
        if let Some((target, contact)) = self.decode_probe(probe) {
            session.apply_probe_at(InteractionProbeResult { hit: Some(target) }, contact);
        } else {
            session.apply_probe(InteractionProbeResult { hit: None });
        }
    }

    fn decode_probe(&self, probe: InteractionProbe) -> Option<(InteractionTarget, [f32; 3])> {
        if probe.has_hit == 0 {
            return None;
        }
        let contact = WorldPos {
            x: i64::from(probe.hit_x),
            y: i64::from(probe.hit_y),
            z: i64::from(probe.hit_z),
        };
        let face = decode_direction(probe.face);
        // A moving limb is not a terrain voxel. Resolve the body against the
        // latest visible population and keep its actual contact for occlusion.
        let (hit, offset) = if let Some(body) = probe.dynamic_body_id() {
            let id = crate::creature_render::part_owner(body)?;
            let actor = self
                .snapshots
                .iter()
                .find(|actor| actor.id == id && actor.cover_albedo.is_none())?;
            let point = cosmos_engine::player_sim::relative_position_m(
                contact,
                glam::Vec3::from_array(probe.hit_offset),
                actor.position,
            );
            (actor.position, point.as_vec3().to_array())
        } else if self.hidden_creature_positions.contains(&contact) {
            // A stale terrain readback must never turn into a hit on a moving animal.
            return None;
        } else {
            (contact, probe.hit_offset)
        };
        let target = InteractionTarget {
            hit,
            place: face.surface_offset(hit, 0, 1, 0),
            face,
            material: MaterialId::try_from(probe.material)
                .expect("interaction material overflowed u16"),
        };
        Some((target, offset))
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
    fn pick_follows_the_owner_of_a_moving_part_and_discards_retired_bodies() {
        use cosmos_core::direction::Direction;
        use cosmos_render::InteractionProbe;
        let mut bridge = RenderBridge::new();
        let position = WorldPos {
            x: 31,
            y: 1500,
            z: -32,
        };
        bridge
            .snapshots
            .push(crate::ingame::CreatureRenderSnapshot {
                id: 4,
                species_name: "boar".into(),
                position,
                facing: Direction::PosX,
                needs: cosmos_engine::fauna::CreatureNeeds::default(),
                cover_albedo: None,
            });
        let probe = |body: u64| InteractionProbe {
            has_hit: 2,
            body_words: [
                u32::try_from(body & u64::from(u32::MAX)).unwrap(),
                u32::try_from(body >> 32).unwrap(),
            ],
            hit_x: 32,
            hit_y: 1501,
            hit_z: -32,
            hit_offset: [0.25, 0.125, 0.75],
            face: 4,
            material: 1,
            ..InteractionProbe::empty()
        };
        for part in [0, 1, 10] {
            let (hit, point) = bridge
                .decode_probe(probe(crate::creature_render::part_body_id(4, part)))
                .unwrap();
            assert_eq!(hit.hit, position);
            assert_eq!(hit.place, WorldPos { z: -31, ..position });
            assert!(
                glam::Vec3::from_array(point)
                    .abs_diff_eq(glam::Vec3::new(1.25, 1.125, 0.75), f32::EPSILON)
            );
        }
        assert!(
            bridge
                .decode_probe(probe(cosmos::falling_blocks::FALLING_BLOCK_BODY_ID_OFFSET))
                .is_none()
        );
        assert!(
            bridge
                .decode_probe(probe(cosmos::ship_render::SHIP_BODY_ID_OFFSET))
                .is_none()
        );
        bridge.hidden_creature_positions.insert(position);
        assert!(
            bridge
                .decode_probe(InteractionProbe {
                    has_hit: 1,
                    hit_x: 31,
                    hit_y: 1500,
                    hit_z: -32,
                    ..probe(0)
                })
                .is_none()
        );
        bridge.snapshots[0].cover_albedo = Some([0.4, 0.3, 0.2]);
        assert!(
            bridge
                .decode_probe(probe(crate::creature_render::part_body_id(4, 1)))
                .is_none()
        );
        bridge.snapshots.clear();
        assert!(
            bridge
                .decode_probe(probe(crate::creature_render::part_body_id(4, 1)))
                .is_none()
        );
    }

    #[test]
    fn crossing_a_chunk_boundary_hides_markers_and_keeps_simultaneous_edits() {
        let mut world = VoxelWorld::new();
        for x in 0..=1 {
            world.insert_chunk(ChunkData::new(ChunkCoord { x, y: 0, z: 0 }));
        }
        let old = WorldPos { x: 31, y: 1, z: 0 };
        let new = WorldPos { x: 32, ..old };
        let ground = WorldPos { y: 0, ..new };
        world.set_voxel(old, Voxel::solid(32));
        world.set_voxel(ground, Voxel::solid(2));
        let mut bridge = RenderBridge::new();
        bridge
            .snapshots
            .push(crate::ingame::CreatureRenderSnapshot {
                id: 1,
                species_name: "wolf".into(),
                position: old,
                facing: cosmos_core::direction::Direction::PosX,
                needs: cosmos_engine::fauna::CreatureNeeds::default(),
                cover_albedo: None,
            });
        bridge.sync_masks(&mut world);
        let generation = bridge.generation();
        bridge.snapshots[0].position = new;
        world.set_voxel(old, Voxel::VACUUM);
        world.set_voxel(new, Voxel::solid(32));
        bridge.sync_masks(&mut world);
        assert_eq!(bridge.last_rebuild_stats().rebuilt_leaves, 2);
        assert_eq!(
            bridge.generation(),
            generation,
            "occupancy alone never reuploads terrain"
        );
        bridge.snapshots[0].position = old;
        world.set_voxel(new, Voxel::VACUUM);
        world.set_voxel(old, Voxel::solid(32));
        world.set_voxel(ground, Voxel::VACUUM);
        bridge.sync_masks(&mut world);
        assert_eq!(bridge.generation(), generation + 1);
        let view = SceneView::new(bridge.payload_words());
        for p in [[31, 1, 0], [32, 1, 0], [32, 0, 0]] {
            assert_eq!(view.sample(p).material, 0);
        }
        bridge.snapshots[0].cover_albedo = Some([0.4, 0.3, 0.2]);
        world.set_voxel(old, Voxel::solid(2));
        bridge.sync_masks(&mut world);
        assert_eq!(
            SceneView::new(bridge.payload_words())
                .sample([31, 1, 0])
                .material,
            2
        );
    }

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
    fn liquid_level_changes_rebuild_one_leaf_and_keep_the_species() {
        let pos = WorldPos { x: 12, y: 16, z: 4 };
        let mut world = VoxelWorld::new();
        let mut bridge = RenderBridge::new();
        let water = bridge.phases.water;
        for level in [190, 41, u8::MAX, 0] {
            world.set_voxel(pos, Voxel::VACUUM.with_fluid(water, level));
            assert!(bridge.sync_world(&mut world));
            if level != 190 {
                assert_eq!(bridge.last_rebuild_stats.rebuilt_leaves, 1);
            }
            let terrain = crate::creature_render::Terrain {
                scene: SceneView::new(bridge.payload_words()),
                palette: bridge.material_palette(),
                water,
            };
            let fill = cosmos_core::voxel::decode_liquid_fraction(level);
            assert!((terrain.water_level_m(pos) - fill).abs() < f64::from(f32::EPSILON));
            let id = terrain.scene.sample([12, 16, 4]).material;
            match level {
                0 => assert_eq!(id, 0),
                u8::MAX => assert_eq!(id, water),
                _ => {
                    let data = bridge.material_palette()[usize::from(id)].subsurface_color_pad;
                    assert_eq!(data[0], f32::from(water));
                    assert!((fill + f64::from(data[3])).abs() < f64::from(f32::EPSILON));
                }
            }
        }
        world.set_voxel_non_visual(pos, Voxel::VACUUM.with_fluid(1, 97));
        assert!(!bridge.sync_world(&mut world));
    }

    #[test]
    fn a_single_water_cell_at_the_end_of_an_atmosphere_chunk_is_visible() {
        let phases = super::RenderPhases::new();
        let air = cosmos_compiled_assets::materials().id_of("air").unwrap();
        let mut chunk = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
        chunk.fill_voxel(Voxel::VACUUM.with_fluid(air, u8::MAX));
        assert!(matches!(
            super::effective_render_materials(&chunk, &phases, None),
            super::RenderMaterialBuf::Borrowed(_)
        ));
        let last = cosmos_core::coord::LocalPos::new(31, 31, 31);
        chunk.set_fluid(last, phases.water, 127);
        let mixed = super::effective_render_materials(&chunk, &phases, None);
        assert_eq!(
            mixed.as_array()[last.to_index()],
            phases.liquid(phases.water).unwrap().material(127)
        );
        assert_eq!(mixed.as_array()[0], 0);
    }

    #[test]
    fn a_wading_creature_does_not_leave_a_dry_hole_in_the_liquid() {
        let phases = super::RenderPhases::new();
        let water = phases.water;
        let layers = phases.liquid(water).unwrap();
        let marker = cosmos_compiled_assets::materials().id_of("flesh").unwrap();
        let local = cosmos_core::coord::LocalPos::new(8, 3, 0);
        let index = local.to_index();
        let mut chunk = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
        for level in [128, u8::MAX, 0] {
            chunk.set(local, Voxel::solid(marker).with_fluid(water, level));
            let rendered = super::effective_render_materials(&chunk, &phases, Some(&[index]));
            let expected = if level == 0 {
                0
            } else {
                layers.material(level)
            };
            assert_eq!(rendered.as_array()[index], expected);
            assert_eq!(chunk.material[index], marker);
        }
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
        chunk.set(
            cosmos_core::coord::LocalPos::new(5, 4, 4),
            Voxel::new(5, 0, 0, 255.0, 101_325.0),
        );
        chunk.set(
            cosmos_core::coord::LocalPos::new(6, 4, 4),
            Voxel::new(0, 16, 255, 295.0, 101_325.0),
        );
        world.insert_chunk(chunk);

        let mut bridge = RenderBridge::new();
        assert!(bridge.sync_world(&mut world));
        let view = SceneView::new(bridge.payload_words());
        assert_eq!(view.sample([5, 4, 4]).material, 16);
        assert_eq!(view.sample([6, 4, 4]).material, 5);
        assert_eq!(view.sample([2, 2, 2]).material, 0);
        assert_eq!(view.sample([4, 4, 4]).material, 5);
    }
}
