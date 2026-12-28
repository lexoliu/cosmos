//! Read-only presentation of falling terrain, interpolated between fixed ticks.

use std::sync::Arc;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_core::terrain::{FallingBody, TerrainCell};
use cosmos_core::voxel::MaterialId;
use cosmos_physics::VoxelBody;
use cosmos_render::{DYNAMIC_BODY_DEFAULT_FLAGS, DynamicBodyTransform, S64, S64Builder};
use glam::DVec3;
use rustc_hash::FxHashMap;

use crate::ship_render::{DynamicBodySink, build_ship_s64_chunks};

/// Dynamic body ID namespace offset (`"FALL" << 32`) reserved for falling terrain so IDs
/// never collide with `CREATURE_BODY_ID_OFFSET` (`1_000_000`) or `SHIP_BODY_ID_OFFSET`.
pub const FALLING_BLOCK_BODY_ID_OFFSET: u64 = 0x4641_4C4C_0000_0000;

/// Returns the GPU dynamic-body identifier corresponding to falling-block `entity_id`.
#[must_use]
pub const fn falling_block_body_id(entity_id: u64) -> u64 {
    FALLING_BLOCK_BODY_ID_OFFSET.wrapping_add(entity_id)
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
/// continuous world coordinates in metres.
#[must_use]
pub const fn falling_block_transform(position_m: [f64; 3]) -> DynamicBodyTransform {
    DynamicBodyTransform::from_translation(position_m)
}

/// Cache unit grains by material and multi-cell shapes by shared geometry.
#[derive(Debug, Default)]
pub struct FallingBlockRenderer {
    s64_cache: FxHashMap<MaterialId, S64>,
    active: FxHashMap<u64, Arc<[TerrainCell]>>,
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

    /// Stage the engine's interpolated poses. Only new shapes need a payload upload.
    pub fn sync_to_sink(
        &mut self,
        bodies: &[FallingBody],
        phase: f64,
        sink: &mut impl DynamicBodySink,
    ) -> usize {
        // Release retired slots before admitting new shapes in the same tick.
        self.active.retain(|&id, _| {
            let live = bodies.binary_search_by_key(&id, |b| b.pose.id).is_ok();
            if !live {
                sink.remove_dynamic_body(falling_block_body_id(id));
            }
            live
        });
        let mut uploads = 0;
        for body in bodies {
            let pose = body.pose;
            let id = falling_block_body_id(pose.id);
            let origin = DVec3::from_array(pose.previous_position_m)
                .lerp(DVec3::from_array(pose.position_m), phase);
            let transform = DynamicBodyTransform {
                terrain_origin: Some(body.origin),
                ..falling_block_transform(origin.to_array())
            };
            if self
                .active
                .get(&pose.id)
                .is_some_and(|cells| Arc::ptr_eq(cells, &body.cells))
                && sink.set_dynamic_body_transform(id, transform).is_ok()
            {
                continue;
            }

            let chunks = if let [cell] = body.cells.as_ref() {
                vec![(
                    ChunkCoord { x: 0, y: 0, z: 0 },
                    self.cached_s64(cell.voxel.material).clone(),
                )]
            } else {
                let hull = VoxelBody::from_terrain_cells(pose.id, &body.cells);
                build_ship_s64_chunks(&mut self.builder, &hull)
            };
            if let Err(error) =
                sink.upsert_dynamic_body_s64(id, transform, DYNAMIC_BODY_DEFAULT_FLAGS, chunks)
            {
                debug_assert!(false, "falling terrain {id} upload failed: {error}");
                tracing::error!(id, %error, "falling terrain upload failed");
                continue;
            }
            self.active.insert(pose.id, Arc::clone(&body.cells));
            uploads += 1;
        }
        uploads
    }

    /// Release all moving terrain when leaving a session.
    pub fn clear(&mut self, sink: &mut impl DynamicBodySink) {
        self.sync_to_sink(&[], 0.0, sink);
    }
}

#[cfg(test)]
mod tests {
    use cosmos_compiled_assets::materials;
    use cosmos_core::coord::{CHUNK_SIZE_I64, ChunkCoord, LocalPos, WorldPos};
    use cosmos_core::terrain::{FallingBody, FallingPose, TerrainCell};
    use cosmos_core::voxel::Voxel;
    use cosmos_render::{DYNAMIC_BODY_DEFAULT_FLAGS, DYNAMIC_BODY_FLAG_ACTIVE, DynamicBodyScene};

    use super::{
        FALLING_BLOCK_BODY_ID_OFFSET, FallingBlockRenderer, build_single_voxel_s64,
        falling_block_body_id, falling_block_transform,
    };

    #[test]
    fn a_cross_chunk_shape_interpolates_without_rebuilding_and_retires_atomically() {
        let mats = materials();
        let wood = mats.id_of("wood").unwrap();
        let leaf = mats.id_of("leaves").unwrap();
        let cell = |x, mat| TerrainCell {
            pos: WorldPos { x, y: 0, z: 0 },
            voxel: Voxel::solid(mat),
            latent_heat_j: 0.0,
            placed: false,
        };
        let cells: Vec<_> = (0..=CHUNK_SIZE_I64)
            .map(|x| cell(x, if x == CHUNK_SIZE_I64 { leaf } else { wood }))
            .collect();
        let bodies = [FallingBody {
            origin: WorldPos { x: 4, y: 6, z: 0 },
            cells: cells.into(),
            center_of_mass_m: [16.5, 0.5, 0.5],
            pose: FallingPose {
                id: 1,
                previous_position_m: [4., 6., 0.],
                position_m: [3., 6., 0.],
                velocity_m_s: [-20., 0., 0.],
            },
        }];
        let mut renderer = FallingBlockRenderer::new();
        let mut scene = DynamicBodyScene::default();
        assert_eq!(renderer.sync_to_sink(&bodies, 0., &mut scene), 1);
        assert_eq!(renderer.sync_to_sink(&bodies, 0.25, &mut scene), 0);
        let transform = scene.body_transform(falling_block_body_id(1)).unwrap();
        assert_eq!(transform.terrain_origin, Some(bodies[0].origin));
        scene.prepare_for_camera([0; 3], [0.; 3]);
        let cast = |scene: &DynamicBodyScene, x| {
            scene.cpu_view().trace_ray_rel(
                [x, 6.5, 0.5],
                [-1., 0., 0.],
                50.,
                DYNAMIC_BODY_FLAG_ACTIVE,
            )
        };
        let tip = cast(&scene, 40.).unwrap();
        assert_eq!(tip.material, leaf);
        assert!((tip.distance - 3.25).abs() < 1e-4);
        assert_eq!(cast(&scene, 35.5).unwrap().material, wood);
        let mut fresh_scene = DynamicBodyScene::default();
        assert_eq!(renderer.sync_to_sink(&bodies, 0.5, &mut fresh_scene), 1);
        renderer.sync_to_sink(&[], 1., &mut fresh_scene);
        fresh_scene.prepare_for_camera([0; 3], [0.; 3]);
        assert!(cast(&fresh_scene, 40.).is_none());
        assert_eq!(renderer.active_body_count(), 0);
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
