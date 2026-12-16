//! Continuous SI-gravity falling granular block physics and GPU dynamic-body animation.
//!
//! When a block supporting granular materials (`sand`, `gravel`, `snow`, `ash`, `dirt`, or any
//! `MaterialDef` with `granular = true`) is removed, unsupported granular columns above it detach
//! from [`VoxelWorld`] into continuous-position [`FallingBlockEntity`] bodies accelerated by local
//! SI gravity. While airborne, [`FallingBlockRenderer`] renders each block as a cached `1x1x1`
//! [`S64`] dynamic body via [`ComputePresenter`] using descriptor-only transform updates so it
//! moves smoothly at 60+ FPS with full PBR shading and shadows before settling back into
//! [`VoxelWorld`].

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::voxel::{MaterialId, VACUUM_MATERIAL_ID, Voxel};
use cosmos_render::{
    ComputePresenter, DYNAMIC_BODY_DEFAULT_FLAGS, DynamicBodyTransform, S64, S64Builder,
};
use cosmos_voxel::VoxelWorld;
use rustc_hash::{FxHashMap, FxHashSet};

/// Dynamic body ID namespace offset (`"FALL" << 32`) reserved for falling granular blocks so IDs
/// never collide with `CREATURE_BODY_ID_OFFSET` (`1_000_000`) or `SHIP_BODY_ID_OFFSET`.
pub const FALLING_BLOCK_BODY_ID_OFFSET: u64 = 0x4641_4C4C_0000_0000;

/// Maximum per-step integration delta (`s`) to prevent tunneling on frame-time spikes.
pub const FALLING_BLOCK_MAX_DT_SECONDS: f64 = 0.05;

/// Terminal free-fall speed in SI `m/s`.
pub const FALLING_BLOCK_TERMINAL_VELOCITY_M_S: f64 = 48.0;

/// Returns the GPU dynamic-body identifier corresponding to falling-block `entity_id`.
#[must_use]
pub const fn falling_block_body_id(entity_id: u64) -> u64 {
    FALLING_BLOCK_BODY_ID_OFFSET.wrapping_add(entity_id)
}

/// Active airborne granular block simulated under continuous SI gravity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FallingBlockEntity {
    /// Unique entity identifier assigned on detachment.
    pub id: u64,
    /// Granular solid material identifier.
    pub material: MaterialId,
    /// Integer X column coordinate in SI metres.
    pub x: i64,
    /// Integer Z column coordinate in SI metres.
    pub z: i64,
    /// Continuous bottom-face Y coordinate in SI metres.
    pub y_pos: f64,
    /// Vertical velocity along `+Y` in SI `m/s` (negative while falling).
    pub y_vel: f64,
    /// Original voxel coordinate from which this block detached.
    pub origin_voxel: WorldPos,
    /// Downward gravitational acceleration magnitude in SI `m/s²`.
    pub gravity_m_s2: f64,
}

impl FallingBlockEntity {
    /// Converts this entity into a lightweight render snapshot for `RenderBridge::sync_falling_blocks`.
    #[must_use]
    pub fn snapshot(&self) -> FallingBlockSnapshot {
        FallingBlockSnapshot::from(self)
    }
}

/// Lightweight render snapshot of one airborne falling granular block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FallingBlockSnapshot {
    /// Unique entity identifier matching [`FallingBlockEntity::id`].
    pub id: u64,
    /// Granular solid material identifier.
    pub material: MaterialId,
    /// Continuous world-space origin `[x, y_pos, z]` in SI metres.
    pub position_m: [f64; 3],
}

impl From<&FallingBlockEntity> for FallingBlockSnapshot {
    fn from(entity: &FallingBlockEntity) -> Self {
        #[expect(
            clippy::cast_precision_loss,
            reason = "local world voxel coordinates fit comfortably within f64 mantissa"
        )]
        let position_m = [entity.x as f64, entity.y_pos, entity.z as f64];
        Self {
            id: entity.id,
            material: entity.material,
            position_m,
        }
    }
}

/// Summary counters returned by [`FallingBlockSystem::step`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FallingStepStats {
    /// Number of falling blocks remaining airborne after this step.
    pub active_count: usize,
    /// Number of falling blocks that settled back into `VoxelWorld` during this step.
    pub landed_count: usize,
}

/// Continuous SI-gravity simulation state for airborne falling granular blocks.
#[derive(Debug, Default)]
pub struct FallingBlockSystem {
    entities: Vec<FallingBlockEntity>,
    next_id: u64,
}

impl FallingBlockSystem {
    /// Creates an empty [`FallingBlockSystem`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the slice of currently airborne falling granular blocks.
    #[must_use]
    pub fn entities(&self) -> &[FallingBlockEntity] {
        &self.entities
    }

    /// Returns `true` when no falling granular blocks are currently airborne.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    /// Returns the number of currently airborne falling granular blocks.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.entities.len()
    }

    /// Collects render snapshots for all currently airborne falling blocks.
    #[must_use]
    pub fn snapshots(&self) -> Vec<FallingBlockSnapshot> {
        self.entities
            .iter()
            .map(FallingBlockSnapshot::from)
            .collect()
    }

    /// Discards all tracked airborne falling blocks without writing them back to `VoxelWorld`.
    pub fn clear(&mut self) {
        self.entities.clear();
    }

    /// Scans upward along `+Y` above `removed_pos` while voxels are `def.granular` and detaches
    /// them from `world` into airborne [`FallingBlockEntity`] instances starting at `y_vel = 0.0`.
    ///
    /// Returns the number of detached blocks spawned.
    pub fn spawn_column_above(
        &mut self,
        world: &mut VoxelWorld,
        materials: &MaterialRegistry,
        removed_pos: WorldPos,
        gravity_m_s2: f64,
    ) -> usize {
        if !gravity_m_s2.is_finite() || gravity_m_s2 <= 0.0 {
            return 0;
        }
        if has_support(world.get_voxel(removed_pos), materials) {
            return 0;
        }

        let mut spawned = 0usize;
        let mut y = removed_pos.y;
        while let Some(next_y) = y.checked_add(1) {
            y = next_y;
            let pos = WorldPos {
                x: removed_pos.x,
                y,
                z: removed_pos.z,
            };
            let voxel = world.get_voxel(pos);
            if !is_granular_voxel(voxel, materials) {
                break;
            }

            let _ = world.set_voxel(pos, Voxel::VACUUM);
            self.next_id = self.next_id.wrapping_add(1);
            #[expect(
                clippy::cast_precision_loss,
                reason = "local world voxel coordinates fit comfortably within f64 mantissa"
            )]
            let y_pos = pos.y as f64;
            self.entities.push(FallingBlockEntity {
                id: self.next_id,
                material: voxel.material,
                x: pos.x,
                z: pos.z,
                y_pos,
                y_vel: 0.0,
                origin_voxel: pos,
                gravity_m_s2,
            });
            spawned += 1;
        }

        spawned
    }

    /// Scans a cubic neighborhood `(center - radius)..=(center + radius)` bottom-to-top for
    /// unsupported granular blocks exposed by nearby terrain edits and detaches their columns.
    ///
    /// Returns the total number of detached blocks spawned.
    pub fn scan_unsupported_near(
        &mut self,
        world: &mut VoxelWorld,
        materials: &MaterialRegistry,
        center: WorldPos,
        radius: i64,
        gravity_m_s2: f64,
    ) -> usize {
        if !gravity_m_s2.is_finite() || gravity_m_s2 <= 0.0 || radius < 0 {
            return 0;
        }

        let min_x = center.x.saturating_sub(radius);
        let max_x = center.x.saturating_add(radius);
        let min_y = center.y.saturating_sub(radius);
        let max_y = center.y.saturating_add(radius);
        let min_z = center.z.saturating_sub(radius);
        let max_z = center.z.saturating_add(radius);

        let mut spawned = 0usize;
        for x in min_x..=max_x {
            for z in min_z..=max_z {
                for y in min_y..=max_y {
                    let Some(below_y) = y.checked_sub(1) else {
                        continue;
                    };
                    let pos = WorldPos { x, y, z };
                    if !is_granular_voxel(world.get_voxel(pos), materials) {
                        continue;
                    }
                    let below = WorldPos { x, y: below_y, z };
                    if !has_support(world.get_voxel(below), materials) {
                        spawned += self.spawn_column_above(world, materials, below, gravity_m_s2);
                    }
                }
            }
        }

        spawned
    }

    /// Advances all airborne falling blocks by `dt_seconds` (clamped to `<= 0.05 s`), settles
    /// blocks that reach solid or liquid support into `world` as `Voxel::solid(material)`, and
    /// prevents stacked blocks in the same column from overlapping.
    pub fn step(
        &mut self,
        world: &mut VoxelWorld,
        materials: &MaterialRegistry,
        dt_seconds: f32,
    ) -> FallingStepStats {
        if self.entities.is_empty() || !dt_seconds.is_finite() || dt_seconds <= 0.0 {
            return FallingStepStats {
                active_count: self.entities.len(),
                landed_count: 0,
            };
        }

        let dt = f64::from(dt_seconds).clamp(0.0, FALLING_BLOCK_MAX_DT_SECONDS);

        // Process lowest `y_pos` first so stacked blocks settle sequentially onto freshly landed
        // blocks in the same `(x, z)` column without overlapping.
        self.entities
            .sort_unstable_by(|a, b| a.y_pos.total_cmp(&b.y_pos).then_with(|| a.id.cmp(&b.id)));

        let mut survivors = Vec::with_capacity(self.entities.len());
        let mut column_airborne_top: FxHashMap<(i64, i64), (f64, f64)> = FxHashMap::default();
        let mut landed_count = 0usize;

        for mut entity in self.entities.drain(..) {
            let g = if entity.gravity_m_s2.is_finite() && entity.gravity_m_s2 > 0.0 {
                entity.gravity_m_s2
            } else {
                0.0
            };
            entity.y_vel = g
                .mul_add(-dt, entity.y_vel)
                .max(-FALLING_BLOCK_TERMINAL_VELOCITY_M_S);

            let prev_y = entity.y_pos;
            let mut next_y = entity.y_vel.mul_add(dt, prev_y);

            if let Some(&(below_y, below_vel)) = column_airborne_top.get(&(entity.x, entity.z))
                && next_y < below_y + 1.0
            {
                next_y = below_y + 1.0;
                entity.y_vel = entity.y_vel.max(below_vel);
            }

            if let Some(landing_y) =
                find_landing_y(world, materials, entity.x, entity.z, prev_y, next_y)
            {
                let landing_pos = WorldPos {
                    x: entity.x,
                    y: landing_y,
                    z: entity.z,
                };
                let _ = world.set_voxel(landing_pos, Voxel::solid(entity.material));
                landed_count += 1;
            } else {
                entity.y_pos = next_y;
                column_airborne_top.insert((entity.x, entity.z), (entity.y_pos, entity.y_vel));
                survivors.push(entity);
            }
        }

        self.entities = survivors;
        FallingStepStats {
            active_count: self.entities.len(),
            landed_count,
        }
    }
}

fn is_granular_voxel(voxel: Voxel, materials: &MaterialRegistry) -> bool {
    voxel.material != VACUUM_MATERIAL_ID
        && materials
            .get(voxel.material)
            .is_some_and(|def| def.granular)
}

fn has_support(voxel: Voxel, materials: &MaterialRegistry) -> bool {
    if voxel.material != VACUUM_MATERIAL_ID {
        return materials
            .get(voxel.material)
            .is_none_or(|def| !matches!(def.phase_at_293k, Phase::Gas | Phase::Plasma));
    }
    voxel.fluid_level > 0
        && voxel.fluid_type != VACUUM_MATERIAL_ID
        && materials
            .get(voxel.fluid_type)
            .is_some_and(|def| def.phase_at_293k == Phase::Liquid)
}

fn find_landing_y(
    world: &VoxelWorld,
    materials: &MaterialRegistry,
    x: i64,
    z: i64,
    prev_y: f64,
    next_y: f64,
) -> Option<i64> {
    if next_y > prev_y {
        return None;
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "world voxel Y coordinates are within i64 range"
    )]
    let start_y = prev_y.floor() as i64;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "world voxel Y coordinates are within i64 range"
    )]
    let mut end_y = next_y.floor() as i64;

    // When `next_y` lands flush on an integer boundary after moving downward, also check the
    // voxel immediately underneath that boundary so the block rests immediately without hovering.
    if next_y < prev_y && (next_y - next_y.floor()).abs() < 1e-12 {
        end_y = end_y.saturating_sub(1);
    }

    for check_y in (end_y..=start_y).rev() {
        let pos = WorldPos { x, y: check_y, z };
        if has_support(world.get_voxel(pos), materials) {
            let mut landing_y = check_y.saturating_add(1);
            for _ in 0..64 {
                let candidate = WorldPos { x, y: landing_y, z };
                if !has_support(world.get_voxel(candidate), materials) {
                    return Some(landing_y);
                }
                landing_y = landing_y.saturating_add(1);
            }
            return Some(check_y.saturating_add(1));
        }
    }

    None
}

/// Builds a `1x1x1` [`S64`] dynamic-body tree containing `material` at local `(0, 0, 0)` using
/// a reusable [`S64Builder`].
#[expect(
    clippy::missing_panics_doc,
    reason = "vec![0; CHUNK_VOLUME] always has length CHUNK_VOLUME"
)]
pub fn build_single_voxel_s64_with(builder: &mut S64Builder, material: MaterialId) -> S64 {
    let mut grid: Box<[MaterialId; CHUNK_VOLUME]> = vec![0 as MaterialId; CHUNK_VOLUME]
        .into_boxed_slice()
        .try_into()
        .expect("CHUNK_VOLUME length");
    grid[LocalPos::new(0, 0, 0).to_index()] = material;
    builder.build_for_chunk_material(&grid)
}

/// Builds a `1x1x1` [`S64`] dynamic-body tree containing `material` at local `(0, 0, 0)`.
#[must_use]
pub fn build_single_voxel_s64(material: MaterialId) -> S64 {
    let mut builder = S64Builder::new();
    build_single_voxel_s64_with(&mut builder, material)
}

/// Constructs the unit-scale, identity-rotation [`DynamicBodyTransform`] for a falling block at
/// continuous world coordinates `position_m = [x, y_pos, z]`.
#[must_use]
pub const fn falling_block_transform(position_m: [f64; 3]) -> DynamicBodyTransform {
    DynamicBodyTransform::from_translation(position_m)
}

/// Manages cached `1x1x1` [`S64`] templates per [`MaterialId`] and synchronizes airborne falling
/// granular blocks into [`ComputePresenter`]'s GPU dynamic-body pipeline.
#[derive(Debug, Default)]
pub struct FallingBlockRenderer {
    s64_cache: FxHashMap<MaterialId, S64>,
    active: FxHashMap<u64, MaterialId>,
    builder: S64Builder,
}

impl FallingBlockRenderer {
    /// Creates an empty [`FallingBlockRenderer`] with no cached S64 templates or active bodies.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of unique [`MaterialId`] `1x1x1` [`S64`] templates currently cached.
    #[must_use]
    pub fn cached_material_count(&self) -> usize {
        self.s64_cache.len()
    }

    /// Returns the number of falling-block dynamic bodies currently registered with the presenter.
    #[must_use]
    pub fn active_body_count(&self) -> usize {
        self.active.len()
    }

    /// Returns the cached `1x1x1` [`S64`] template for `material`, building and caching it on first
    /// lookup.
    pub fn cached_s64(&mut self, material: MaterialId) -> &S64 {
        let builder = &mut self.builder;
        self.s64_cache
            .entry(material)
            .or_insert_with(|| build_single_voxel_s64_with(builder, material))
    }

    /// Synchronizes live falling-block snapshots into `presenter`'s dynamic-body scene and flushes
    /// updated GPU descriptors and BVH buffers.
    pub fn sync_to_presenter(
        &mut self,
        entities: &[FallingBlockSnapshot],
        presenter: &mut ComputePresenter,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        if entities.is_empty() && self.active.is_empty() {
            return;
        }

        let mut seen: FxHashSet<u64> = FxHashSet::default();
        for snap in entities {
            seen.insert(snap.id);
            let body_id = falling_block_body_id(snap.id);
            let transform = falling_block_transform(snap.position_m);

            let same_material = self.active.get(&snap.id).copied() == Some(snap.material);
            let transform_updated = same_material
                && presenter
                    .set_dynamic_body_transform(body_id, transform)
                    .is_ok();

            if !transform_updated {
                let s64 = self.cached_s64(snap.material).clone();
                let _ = presenter.upsert_dynamic_body_s64(
                    body_id,
                    transform,
                    DYNAMIC_BODY_DEFAULT_FLAGS,
                    [(ChunkCoord { x: 0, y: 0, z: 0 }, s64)],
                );
                self.active.insert(snap.id, snap.material);
            }
        }

        let stale: Vec<u64> = self
            .active
            .keys()
            .copied()
            .filter(|id| !seen.contains(id))
            .collect();
        for id in stale {
            self.active.remove(&id);
            let _ = presenter.remove_dynamic_body(falling_block_body_id(id));
        }

        let _ = presenter.flush_dynamic_bodies(device, queue);
    }

    /// Removes all falling-block dynamic bodies from `presenter` (for example when exiting a
    /// game session).
    pub fn clear(
        &mut self,
        presenter: &mut ComputePresenter,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        if self.active.is_empty() {
            return;
        }
        for id in self.active.drain().map(|(id, _)| id) {
            let _ = presenter.remove_dynamic_body(falling_block_body_id(id));
        }
        let _ = presenter.flush_dynamic_bodies(device, queue);
    }
}

#[cfg(test)]
mod tests {
    use cosmos_compiled_assets as compiled_assets;
    use cosmos_core::coord::{ChunkCoord, LocalPos, WorldPos};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::voxel::{AIR_MATERIAL_ID, VACUUM_MATERIAL_ID, Voxel};
    use cosmos_render::{DYNAMIC_BODY_DEFAULT_FLAGS, DYNAMIC_BODY_FLAG_ACTIVE, DynamicBodyScene};
    use cosmos_voxel::VoxelWorld;

    use super::{
        FALLING_BLOCK_BODY_ID_OFFSET, FALLING_BLOCK_TERMINAL_VELOCITY_M_S, FallingBlockRenderer,
        FallingBlockSystem, build_single_voxel_s64, falling_block_body_id, falling_block_transform,
    };

    fn materials() -> MaterialRegistry {
        compiled_assets::materials()
    }

    #[test]
    fn breaking_block_under_three_sand_blocks_detaches_entire_column() {
        let mats = materials();
        let stone = mats.id_of("stone").expect("stone material");
        let sand = mats.id_of("sand").expect("sand material");

        let mut world = VoxelWorld::new();
        let x = 4;
        let z = 7;
        // Solid floor at y = 0, support block at y = 1, 3 sand blocks at y = 2, 3, 4, stone cap at y = 5.
        let _ = world.set_voxel(WorldPos { x, y: 0, z }, Voxel::solid(stone));
        let _ = world.set_voxel(WorldPos { x, y: 1, z }, Voxel::solid(stone));
        for y in 2..=4 {
            let _ = world.set_voxel(WorldPos { x, y, z }, Voxel::solid(sand));
        }
        let _ = world.set_voxel(WorldPos { x, y: 5, z }, Voxel::solid(stone));

        // Break the supporting block at y = 1.
        let removed_pos = WorldPos { x, y: 1, z };
        let _ = world.set_voxel(removed_pos, Voxel::VACUUM);

        let mut system = FallingBlockSystem::new();
        let spawned = system.spawn_column_above(&mut world, &mats, removed_pos, 9.81);
        assert_eq!(spawned, 3);
        assert_eq!(system.len(), 3);

        // All 3 sand blocks were detached from VoxelWorld while the non-granular stone cap stayed put.
        for y in 2..=4 {
            assert_eq!(
                world.get_voxel(WorldPos { x, y, z }).material,
                VACUUM_MATERIAL_ID
            );
        }
        assert_eq!(world.get_voxel(WorldPos { x, y: 5, z }).material, stone);

        // Verify exact initial positions and zero initial velocity.
        let ys: Vec<f64> = system.entities().iter().map(|e| e.y_pos).collect();
        assert_eq!(ys, vec![2.0, 3.0, 4.0]);
        assert!(system.entities().iter().all(|e| e.y_vel == 0.0));
        assert!(system.entities().iter().all(|e| e.material == sand));
    }

    #[test]
    fn three_sand_blocks_accelerate_smoothly_at_60hz_and_stack_cleanly() {
        let mats = materials();
        let stone = mats.id_of("stone").expect("stone material");
        let sand = mats.id_of("sand").expect("sand material");

        let mut world = VoxelWorld::new();
        let x = 8;
        let z = 8;
        let y_bottom = 1;
        let _ = world.set_voxel(WorldPos { x, y: 0, z }, Voxel::solid(stone));
        // Air column at y = 1 (broken block), sand at y = 2, 3, 4.
        let _ = world.set_voxel(
            WorldPos { x, y: y_bottom, z },
            Voxel::VACUUM.with_fluid(AIR_MATERIAL_ID, 255),
        );
        for y in 2..=4 {
            let _ = world.set_voxel(WorldPos { x, y, z }, Voxel::solid(sand));
        }

        let mut system = FallingBlockSystem::new();
        let spawned =
            system.spawn_column_above(&mut world, &mats, WorldPos { x, y: y_bottom, z }, 9.81);
        assert_eq!(spawned, 3);

        let dt = 1.0_f32 / 60.0;
        let mut lowest_y_trace = vec![system.entities()[0].y_pos];
        let mut frames = 0usize;
        let mut total_landed = 0usize;

        while !system.is_empty() && frames < 120 {
            let stats = system.step(&mut world, &mats, dt);
            frames += 1;
            total_landed += stats.landed_count;
            if let Some(lowest) = system.entities().first() {
                lowest_y_trace.push(lowest.y_pos);
            }
        }

        // At 60 Hz under 9.81 m/s^2, a 1 m drop takes ~27 frames (never instant teleport).
        assert_eq!(frames, 27);
        assert_eq!(total_landed, 3);
        assert!(system.is_empty());

        // Intermediate y_pos values must be strictly monotonically decreasing and fractional.
        assert_eq!(lowest_y_trace.len(), 27); // initial 2.0 + 26 airborne intermediate frames
        for pair in lowest_y_trace.windows(2) {
            assert!(
                pair[1] < pair[0],
                "y_pos must strictly decrease: {} -> {}",
                pair[0],
                pair[1]
            );
        }
        assert!(
            lowest_y_trace[1..].iter().all(|y| y.fract() != 0.0),
            "intermediate frames must hold smooth fractional y_pos values"
        );

        // All 3 blocks must stack cleanly at y_bottom, y_bottom + 1, y_bottom + 2, and vacate y = 4.
        assert_eq!(world.get_voxel(WorldPos { x, y: 0, z }).material, stone);
        assert_eq!(
            world.get_voxel(WorldPos { x, y: y_bottom, z }).material,
            sand
        );
        assert_eq!(
            world
                .get_voxel(WorldPos {
                    x,
                    y: y_bottom + 1,
                    z
                })
                .material,
            sand
        );
        assert_eq!(
            world
                .get_voxel(WorldPos {
                    x,
                    y: y_bottom + 2,
                    z
                })
                .material,
            sand
        );
        assert_eq!(
            world.get_voxel(WorldPos { x, y: 4, z }).material,
            VACUUM_MATERIAL_ID
        );
    }

    #[test]
    fn dt_clamping_terminal_velocity_and_scan_unsupported_near_work_across_granular_materials() {
        let mats = materials();
        let stone = mats.id_of("stone").expect("stone material");
        let gravel = mats.id_of("gravel").expect("gravel material");
        let snow = mats.id_of("snow").expect("snow material");

        let mut world = VoxelWorld::new();
        let _ = world.set_voxel(WorldPos { x: 2, y: 0, z: 2 }, Voxel::solid(stone));
        let _ = world.set_voxel(WorldPos { x: 2, y: 3, z: 2 }, Voxel::solid(gravel));
        let _ = world.set_voxel(WorldPos { x: 2, y: 4, z: 2 }, Voxel::solid(snow));

        let mut system = FallingBlockSystem::new();
        let spawned =
            system.scan_unsupported_near(&mut world, &mats, WorldPos { x: 2, y: 3, z: 2 }, 2, 9.81);
        assert_eq!(spawned, 2);

        // Even with a huge dt (10.0 s), step clamps dt to 0.05 s so the blocks do not tunnel.
        let stats = system.step(&mut world, &mats, 10.0);
        assert_eq!(stats.landed_count, 0);
        assert_eq!(stats.active_count, 2);

        // Check terminal velocity clamping after sustained fall without floor.
        let mut freefall = FallingBlockSystem::new();
        let mut void_world = VoxelWorld::new();
        let _ = void_world.set_voxel(WorldPos { x: 0, y: 500, z: 0 }, Voxel::solid(gravel));
        assert_eq!(
            freefall.spawn_column_above(
                &mut void_world,
                &mats,
                WorldPos { x: 0, y: 499, z: 0 },
                9.81,
            ),
            1
        );
        for _ in 0..200 {
            let _ = freefall.step(&mut void_world, &mats, 0.05);
        }
        assert_eq!(
            freefall.entities()[0].y_vel,
            -FALLING_BLOCK_TERMINAL_VELOCITY_M_S
        );
    }

    #[test]
    fn single_voxel_s64_builder_and_dynamic_body_transform_align_and_raycast() {
        let mats = materials();
        let sand = mats.id_of("sand").expect("sand material");

        let s64 = build_single_voxel_s64(sand);
        assert_eq!(s64.query(LocalPos::new(0, 0, 0)), sand);
        assert_eq!(s64.query(LocalPos::new(1, 0, 0)), 0);
        assert_eq!(s64.query(LocalPos::new(0, 1, 0)), 0);
        assert_eq!(s64.query(LocalPos::new(0, 0, 1)), 0);

        let mut renderer = FallingBlockRenderer::new();
        let cached1 = renderer.cached_s64(sand).clone();
        let cached2 = renderer.cached_s64(sand).clone();
        assert_eq!(cached1, cached2);
        assert_eq!(renderer.cached_material_count(), 1);

        let body_id = falling_block_body_id(1);
        assert_eq!(body_id, FALLING_BLOCK_BODY_ID_OFFSET + 1);
        assert!(body_id > 1_000_000);

        let pos_m = [10.0, 5.375, -3.0];
        let transform = falling_block_transform(pos_m);
        assert_eq!(transform.position_m, pos_m);
        assert_eq!(transform.rotation, [0.0, 0.0, 0.0, 1.0]);
        assert!((transform.voxel_scale - 1.0).abs() < f32::EPSILON);

        let mut scene = DynamicBodyScene::default();
        scene
            .upsert_body_s64(
                body_id,
                transform,
                DYNAMIC_BODY_DEFAULT_FLAGS,
                [(ChunkCoord { x: 0, y: 0, z: 0 }, cached1)],
            )
            .expect("upsert falling block S64");
        scene.prepare_for_camera([0, 0, 0], [0.0, 0.0, 0.0]);

        let view = scene.cpu_view();
        let hit = view
            .trace_ray_rel(
                [10.5, 8.0, -2.5],
                [0.0, -1.0, 0.0],
                10.0,
                DYNAMIC_BODY_FLAG_ACTIVE,
            )
            .expect("ray aimed at falling sand block should hit");
        assert_eq!(hit.material, sand);
        // Top face of a 1x1x1 voxel whose bottom is at y = 5.375 is at y = 6.375 (t = 8.0 - 6.375).
        assert!(
            (hit.distance - 1.625).abs() < 1e-4,
            "unexpected hit distance {}",
            hit.distance
        );
    }
}
