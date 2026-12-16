//! Dynamic GPU renderer bridge for mobile voxel ships (`cosmos_physics::VoxelBody`).
//!
//! Converts `VoxelBody` chunk storage into cached `S64` trees in `ComputePresenter`'s
//! dynamic-body pipeline so per-frame flight motion updates only rigid transforms
//! (`DynamicBodyTransform`) with zero S64 rebuilds.

use std::hash::Hasher;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord};
use cosmos_physics::VoxelBody;
use cosmos_render::{
    ComputePresenter, DYNAMIC_BODY_DEFAULT_FLAGS, DynamicBodyError, DynamicBodyScene,
    DynamicBodyTransform, S64, S64Builder,
};
use glam::DQuat;
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};

/// Dynamic body ID namespace offset so ship IDs never collide with creature IDs
/// (`CREATURE_BODY_ID_OFFSET = 1_000_000`).
pub const SHIP_BODY_ID_OFFSET: u64 = 0x5348_4950_0000_0000;

/// Maps a [`VoxelBody::id`] into the ship dynamic-body ID namespace.
#[must_use]
pub const fn ship_dynamic_body_id(body_id: u64) -> u64 {
    SHIP_BODY_ID_OFFSET.wrapping_add(body_id)
}

/// Computes the world-space [`DynamicBodyTransform`] placing `body`'s body-local
/// voxel frame (`1 voxel = 1.0 m`) at its current rigid-body pose.
///
/// `VoxelBody` rotates about `world_center_of_mass()`, whereas `DynamicBodyTransform`
/// rotates about body-local `(0, 0, 0)`, so `position_m` is `world_com - q * center_of_mass`.
#[must_use]
pub fn ship_transform(body: &VoxelBody) -> DynamicBodyTransform {
    let q = if body.rotation.is_finite() && body.rotation.length_squared() > 1e-12 {
        body.rotation.normalize()
    } else {
        DQuat::IDENTITY
    };
    let world_com = body.world_center_of_mass();
    let local_origin_world = world_com - q * body.center_of_mass;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "unit quaternion components in [-1, 1] fit in f32 without range loss"
    )]
    let rot_f32 = [q.x as f32, q.y as f32, q.z as f32, q.w as f32];
    DynamicBodyTransform::new(local_origin_world.to_array(), rot_f32)
}

/// Builds deterministic [`S64`] trees for every non-empty chunk of `body`.
pub fn build_ship_s64_chunks(builder: &mut S64Builder, body: &VoxelBody) -> Vec<(ChunkCoord, S64)> {
    let mut coords: Vec<ChunkCoord> = body.chunks.keys().copied().collect();
    coords.sort_unstable_by_key(|c| (c.z, c.y, c.x));

    let mut out = Vec::with_capacity(coords.len());
    for coord in coords {
        let Some(chunk) = body.chunks.get(&coord) else {
            continue;
        };
        if chunk.material.iter().all(|&m| m == 0) {
            continue;
        }
        let s64 = builder.build_for_chunk_material(&chunk.material);
        out.push((coord, s64));
    }
    out
}

/// Lightweight deterministic fingerprint of a [`VoxelBody`]'s solid voxel layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShipGeometrySignature {
    /// Number of non-empty chunks in the ship body.
    pub chunk_count: usize,
    /// Total solid (`material != 0`) voxel count across all chunks.
    pub solid_voxel_count: usize,
    /// Deterministic 64-bit hash over sorted chunk coordinates and voxel materials.
    pub content_hash: u64,
}

impl ShipGeometrySignature {
    /// Computes the geometry fingerprint for `body` without allocating S64 trees.
    #[must_use]
    pub fn of(body: &VoxelBody) -> Self {
        let mut coords: Vec<ChunkCoord> = body.chunks.keys().copied().collect();
        coords.sort_unstable_by_key(|c| (c.z, c.y, c.x));

        let mut hasher = FxHasher::default();
        let mut chunk_count = 0usize;
        let mut solid_voxel_count = 0usize;

        for coord in coords {
            let Some(chunk) = body.chunks.get(&coord) else {
                continue;
            };
            let chunk_solid = chunk.material.iter().filter(|&&m| m != 0).count();
            if chunk_solid == 0 {
                continue;
            }
            chunk_count += 1;
            solid_voxel_count += chunk_solid;

            hasher.write_i32(coord.x);
            hasher.write_i32(coord.y);
            hasher.write_i32(coord.z);
            debug_assert_eq!(CHUNK_VOLUME % 4, 0);
            for quad in chunk.material.as_chunks::<4>().0 {
                let packed = u64::from(quad[0])
                    | (u64::from(quad[1]) << 16)
                    | (u64::from(quad[2]) << 32)
                    | (u64::from(quad[3]) << 48);
                hasher.write_u64(packed);
            }
        }

        Self {
            chunk_count,
            solid_voxel_count,
            content_hash: hasher.finish(),
        }
    }
}

/// Per-sync statistics emitted by [`ShipRenderBridge`] for diagnostics and testing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShipSyncStats {
    /// Number of active rendered ships after the sync pass.
    pub active_ships: usize,
    /// Number of ships whose `S64` voxel trees were rebuilt and uploaded this pass.
    pub s64_rebuilds: usize,
    /// Number of ships updated via descriptor-only transform writes (zero `S64` work).
    pub transform_only_updates: usize,
    /// Number of despawned, re-anchored, or empty ships removed this pass.
    pub removed_ships: usize,
}

/// Minimal sink interface allowing [`ShipRenderBridge`] to sync identically into
/// [`ComputePresenter`] in production and [`DynamicBodyScene`] in headless unit tests.
pub trait DynamicBodySink {
    /// Insert or replace a dynamic body's S64 chunks and rigid transform.
    ///
    /// # Errors
    ///
    /// Propagates [`DynamicBodyError`] if the dynamic body or S64 arena budget is exceeded.
    fn upsert_dynamic_body_s64(
        &mut self,
        id: u64,
        transform: DynamicBodyTransform,
        flags: u32,
        chunks: Vec<(ChunkCoord, S64)>,
    ) -> Result<(), DynamicBodyError>;

    /// Update only a registered dynamic body's rigid transform without touching S64 payloads.
    ///
    /// # Errors
    ///
    /// Returns [`DynamicBodyError::UnknownBody`] if `id` is not registered.
    fn set_dynamic_body_transform(
        &mut self,
        id: u64,
        transform: DynamicBodyTransform,
    ) -> Result<(), DynamicBodyError>;

    /// Remove dynamic body `id` from the scene, returning `true` if it existed.
    fn remove_dynamic_body(&mut self, id: u64) -> bool;
}

impl DynamicBodySink for ComputePresenter {
    fn upsert_dynamic_body_s64(
        &mut self,
        id: u64,
        transform: DynamicBodyTransform,
        flags: u32,
        chunks: Vec<(ChunkCoord, S64)>,
    ) -> Result<(), DynamicBodyError> {
        Self::upsert_dynamic_body_s64(self, id, transform, flags, chunks)
    }

    fn set_dynamic_body_transform(
        &mut self,
        id: u64,
        transform: DynamicBodyTransform,
    ) -> Result<(), DynamicBodyError> {
        Self::set_dynamic_body_transform(self, id, transform)
    }

    fn remove_dynamic_body(&mut self, id: u64) -> bool {
        Self::remove_dynamic_body(self, id)
    }
}

impl DynamicBodySink for DynamicBodyScene {
    fn upsert_dynamic_body_s64(
        &mut self,
        id: u64,
        transform: DynamicBodyTransform,
        flags: u32,
        chunks: Vec<(ChunkCoord, S64)>,
    ) -> Result<(), DynamicBodyError> {
        self.upsert_body_s64(id, transform, flags, chunks)
    }

    fn set_dynamic_body_transform(
        &mut self,
        id: u64,
        transform: DynamicBodyTransform,
    ) -> Result<(), DynamicBodyError> {
        self.set_body_transform(id, transform)
    }

    fn remove_dynamic_body(&mut self, id: u64) -> bool {
        self.remove_body(id)
    }
}

/// Synchronizes active [`VoxelBody`] ships into `ComputePresenter`'s GPU dynamic-body pipeline,
/// caching S64 geometry per `(body_id, geometry_signature)` so flight frames only update transforms.
#[derive(Debug, Default)]
pub struct ShipRenderBridge {
    builder: S64Builder,
    cached: FxHashMap<u64, ShipGeometrySignature>,
    last_stats: ShipSyncStats,
}

impl ShipRenderBridge {
    /// Creates an empty [`ShipRenderBridge`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Statistics from the most recent sync pass.
    #[must_use]
    pub const fn last_stats(&self) -> ShipSyncStats {
        self.last_stats
    }

    /// Number of ships currently tracked in the render cache.
    #[must_use]
    pub fn cached_ship_count(&self) -> usize {
        self.cached.len()
    }

    /// Synchronizes `ships` into `presenter` and flushes updated dynamic-body buffers to the GPU.
    pub fn sync_ships(
        &mut self,
        presenter: &mut ComputePresenter,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ships: &[&VoxelBody],
    ) {
        self.sync_ships_to_sink(presenter, ships);
        let _ = presenter.flush_dynamic_bodies(device, queue);
    }

    /// Synchronizes `ships` into any [`DynamicBodySink`] without flushing GPU buffers.
    pub fn sync_ships_to_sink<S: DynamicBodySink>(
        &mut self,
        sink: &mut S,
        ships: &[&VoxelBody],
    ) -> ShipSyncStats {
        let mut seen: FxHashSet<u64> = FxHashSet::default();
        let mut stats = ShipSyncStats::default();

        for &body in ships {
            if !seen.insert(body.id) {
                continue;
            }
            let dynamic_id = ship_dynamic_body_id(body.id);
            let signature = ShipGeometrySignature::of(body);

            if signature.solid_voxel_count == 0 {
                if self.cached.remove(&body.id).is_some() {
                    let _ = sink.remove_dynamic_body(dynamic_id);
                    stats.removed_ships += 1;
                }
                continue;
            }

            let transform = ship_transform(body);
            if self.cached.get(&body.id) == Some(&signature)
                && sink
                    .set_dynamic_body_transform(dynamic_id, transform)
                    .is_ok()
            {
                stats.transform_only_updates += 1;
                stats.active_ships += 1;
                continue;
            }

            let chunks = build_ship_s64_chunks(&mut self.builder, body);
            if chunks.is_empty() {
                if self.cached.remove(&body.id).is_some() {
                    let _ = sink.remove_dynamic_body(dynamic_id);
                    stats.removed_ships += 1;
                }
                continue;
            }

            if sink
                .upsert_dynamic_body_s64(dynamic_id, transform, DYNAMIC_BODY_DEFAULT_FLAGS, chunks)
                .is_ok()
            {
                self.cached.insert(body.id, signature);
                stats.s64_rebuilds += 1;
                stats.active_ships += 1;
            }
        }

        let stale: Vec<u64> = self
            .cached
            .keys()
            .copied()
            .filter(|id| !seen.contains(id))
            .collect();
        for id in stale {
            self.cached.remove(&id);
            let _ = sink.remove_dynamic_body(ship_dynamic_body_id(id));
            stats.removed_ships += 1;
        }

        self.last_stats = stats;
        stats
    }

    /// Removes all tracked ship dynamic bodies from `presenter` and clears the cache.
    pub fn clear(
        &mut self,
        presenter: &mut ComputePresenter,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        if self.cached.is_empty() {
            return;
        }
        self.clear_from_sink(presenter);
        let _ = presenter.flush_dynamic_bodies(device, queue);
    }

    /// Removes all tracked ship dynamic bodies from a [`DynamicBodySink`] and clears the cache.
    pub fn clear_from_sink<S: DynamicBodySink>(&mut self, sink: &mut S) {
        for id in self.cached.drain().map(|(id, _)| id) {
            let _ = sink.remove_dynamic_body(ship_dynamic_body_id(id));
        }
        self.last_stats = ShipSyncStats::default();
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use cosmos_core::coord::{ChunkCoord, LocalPos};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_physics::VoxelBody;
    use cosmos_render::{DYNAMIC_BODY_FLAG_ACTIVE, DynamicBodyScene, S64Builder, quat_rotate};
    use cosmos_voxel::ChunkData;
    use glam::{DQuat, DVec3};

    use super::{
        SHIP_BODY_ID_OFFSET, ShipGeometrySignature, ShipRenderBridge, ShipSyncStats,
        build_ship_s64_chunks, ship_dynamic_body_id, ship_transform,
    };

    fn test_materials() -> MaterialRegistry {
        cosmos_compiled_assets::materials()
    }

    fn make_ship_body(id: u64, voxels: &[(ChunkCoord, LocalPos, u16)]) -> VoxelBody {
        let mut body = VoxelBody::new(id);
        for &(coord, local, mat) in voxels {
            let chunk = body
                .chunks
                .entry(coord)
                .or_insert_with(|| ChunkData::new(coord));
            chunk.set_material(local, mat);
        }
        body.recompute_mass_properties(&test_materials());
        body
    }

    #[test]
    fn ship_body_id_offset_is_distinct_from_creatures() {
        assert_eq!(SHIP_BODY_ID_OFFSET, 0x5348_4950_0000_0000);
        assert_ne!(ship_dynamic_body_id(1), 1_000_001);
        assert_eq!(ship_dynamic_body_id(42), SHIP_BODY_ID_OFFSET + 42);
    }

    #[test]
    fn builds_s64_trees_for_single_and_multi_chunk_ships() {
        let voxels = [
            (ChunkCoord { x: 0, y: 0, z: 0 }, LocalPos::new(1, 2, 3), 2),
            (ChunkCoord { x: 0, y: 0, z: 0 }, LocalPos::new(2, 2, 3), 2),
            (ChunkCoord { x: -1, y: 0, z: 1 }, LocalPos::new(30, 4, 5), 6),
        ];
        let ship = make_ship_body(7, &voxels);

        let mut builder = S64Builder::new();
        let chunks = build_ship_s64_chunks(&mut builder, &ship);
        assert_eq!(chunks.len(), 2);
        assert!(chunks.iter().all(|(_, s64)| s64.data.len() > 2));
        assert_eq!(chunks[0].0, ChunkCoord { x: 0, y: 0, z: 0 });
        assert_eq!(chunks[1].0, ChunkCoord { x: -1, y: 0, z: 1 });
    }

    #[test]
    fn transform_matches_voxel_body_local_to_world_under_translation_and_rotation() {
        let voxels = [
            (ChunkCoord { x: 0, y: 0, z: 0 }, LocalPos::new(0, 0, 0), 2),
            (ChunkCoord { x: 0, y: 0, z: 0 }, LocalPos::new(4, 2, 1), 2),
            (ChunkCoord { x: 0, y: 0, z: 0 }, LocalPos::new(2, 3, 5), 6),
        ];
        let mut ship = make_ship_body(3, &voxels);
        ship.set_world_center_of_mass(DVec3::new(1250.5, 420.25, -890.75));
        ship.rotation = DQuat::from_axis_angle(DVec3::new(0.3, 0.9, -0.2).normalize(), FRAC_PI_2);

        let xform = ship_transform(&ship);
        assert!((xform.voxel_scale - 1.0).abs() < 1e-6);

        for local_pt in [
            DVec3::new(0.5, 0.5, 0.5),
            DVec3::new(4.5, 2.5, 1.5),
            ship.center_of_mass,
        ] {
            let expected = ship.local_to_world(local_pt);
            #[expect(clippy::cast_possible_truncation)]
            let local_f32 = [local_pt.x as f32, local_pt.y as f32, local_pt.z as f32];
            let rotated = quat_rotate(xform.rotation, local_f32);
            let actual = DVec3::new(
                xform.position_m[0] + f64::from(rotated[0]),
                xform.position_m[1] + f64::from(rotated[1]),
                xform.position_m[2] + f64::from(rotated[2]),
            );
            assert!(
                (expected - actual).length() < 1e-4,
                "expected {expected:?}, got {actual:?}"
            );
        }
    }

    #[test]
    fn bridge_caches_s64_across_flight_frames_rebuilds_on_edit_and_removes_despawned() {
        let mut scene = DynamicBodyScene::default();
        let mut bridge = ShipRenderBridge::new();

        let mut ship = make_ship_body(
            11,
            &[
                (ChunkCoord { x: 0, y: 0, z: 0 }, LocalPos::new(2, 1, 2), 2),
                (ChunkCoord { x: 0, y: 0, z: 0 }, LocalPos::new(3, 1, 2), 6),
            ],
        );

        // Frame 1: initial upload builds S64 and registers dynamic body.
        let s1 = bridge.sync_ships_to_sink(&mut scene, &[&ship]);
        assert_eq!(
            s1,
            ShipSyncStats {
                active_ships: 1,
                s64_rebuilds: 1,
                transform_only_updates: 0,
                removed_ships: 0,
            }
        );
        assert_eq!(bridge.cached_ship_count(), 1);
        assert!(scene.body_transform(ship_dynamic_body_id(11)).is_some());

        // Frame 2: moving and rotating the ship updates ONLY DynamicBodyTransform (zero S64 rebuild).
        ship.position += DVec3::new(12.5, 3.0, -4.0);
        ship.rotation = DQuat::from_rotation_y(0.75);
        let s2 = bridge.sync_ships_to_sink(&mut scene, &[&ship]);
        assert_eq!(
            s2,
            ShipSyncStats {
                active_ships: 1,
                s64_rebuilds: 0,
                transform_only_updates: 1,
                removed_ships: 0,
            }
        );
        let gpu_xform = scene
            .body_transform(ship_dynamic_body_id(11))
            .expect("ship transform should remain registered");
        let expected_xform = ship_transform(&ship);
        assert_eq!(gpu_xform.position_m, expected_xform.position_m);

        // Frame 3: editing a voxel changes the geometry signature and triggers an S64 rebuild.
        let sig_before = ShipGeometrySignature::of(&ship);
        ship.chunks
            .get_mut(&ChunkCoord { x: 0, y: 0, z: 0 })
            .expect("chunk exists")
            .set_material(LocalPos::new(4, 1, 2), 2);
        let sig_after = ShipGeometrySignature::of(&ship);
        assert_ne!(sig_before, sig_after);

        let s3 = bridge.sync_ships_to_sink(&mut scene, &[&ship]);
        assert_eq!(
            s3,
            ShipSyncStats {
                active_ships: 1,
                s64_rebuilds: 1,
                transform_only_updates: 0,
                removed_ships: 0,
            }
        );

        // Frame 4: despawn / re-anchor removes the dynamic body and evicts cache.
        let s4 = bridge.sync_ships_to_sink(&mut scene, &[]);
        assert_eq!(
            s4,
            ShipSyncStats {
                active_ships: 0,
                s64_rebuilds: 0,
                transform_only_updates: 0,
                removed_ships: 1,
            }
        );
        assert_eq!(bridge.cached_ship_count(), 0);
        assert!(scene.body_transform(ship_dynamic_body_id(11)).is_none());
    }

    #[test]
    fn cpu_ray_hits_synced_ship_voxel_at_rotated_world_pose() {
        let mut scene = DynamicBodyScene::default();
        let mut bridge = ShipRenderBridge::new();

        let mut ship = make_ship_body(
            21,
            &[(ChunkCoord { x: 0, y: 0, z: 0 }, LocalPos::new(0, 0, 0), 2)],
        );
        ship.set_world_center_of_mass(DVec3::new(0.0, 0.0, -10.0));
        bridge.sync_ships_to_sink(&mut scene, &[&ship]);
        assert!(scene.prepare_for_camera([0, 0, 0], [0.0, 0.0, 0.0]));

        let view = scene.cpu_view();
        let hit = view
            .trace_ray_rel(
                [0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                100.0,
                DYNAMIC_BODY_FLAG_ACTIVE,
            )
            .expect("ray should hit synced ship voxel");
        assert_eq!(hit.material, 2);
        assert_eq!(hit.body_id_low, 21);
    }
}
