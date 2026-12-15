use cosmos::actors::ActorId;
use cosmos_compiled_assets as compiled_assets;
use cosmos_core::coord::{CHUNK_SIZE, CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_core::creature::CreatureRegistry;
use cosmos_core::direction::Direction;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::MaterialId;
use cosmos_render::{
    ComputePresenter, DYNAMIC_BODY_DEFAULT_FLAGS, DynamicBodyTransform, S64, S64Builder,
    quat_from_axis_angle,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::ingame::CreatureRenderSnapshot;

/// Dynamic body ID namespace offset so creature IDs never collide with future ship/debris IDs.
const CREATURE_BODY_ID_OFFSET: u64 = 1_000_000;

/// Cached multi-voxel model template for one creature species.
#[derive(Debug, Clone)]
struct SpeciesVoxelModel {
    s64: S64,
    voxel_scale: f32,
    /// Local-space horizontal center `[cx, cz]` in local voxels so rotations pivot around the body center.
    local_pivot_xz: [f32; 2],
}

/// Per-creature smoothed visual interpolation state for fluid 60-120 FPS locomotion.
#[derive(Debug, Clone)]
struct VisualCreatureState {
    species_name: String,
    pos_m: [f64; 3],
    yaw_rad: f32,
    walk_phase: f32,
}

/// Manages sculpted multi-voxel creature models and synchronizes them with `ComputePresenter`'s
/// GPU dynamic-body pipeline.
#[derive(Debug)]
pub struct CreatureDynamicRenderer {
    models: FxHashMap<String, SpeciesVoxelModel>,
    active: FxHashMap<ActorId, VisualCreatureState>,
    creatures_registry: CreatureRegistry,
    materials: MaterialRegistry,
}

impl Default for CreatureDynamicRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl CreatureDynamicRenderer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            models: FxHashMap::default(),
            active: FxHashMap::default(),
            creatures_registry: compiled_assets::creatures(),
            materials: compiled_assets::materials(),
        }
    }

    /// Synchronizes live creature snapshots into `presenter`'s dynamic body scene and flushes
    /// updated GPU descriptors + BVH buffers.
    pub fn sync_to_presenter(
        &mut self,
        snapshots: &[CreatureRenderSnapshot],
        dt_seconds: f32,
        presenter: &mut ComputePresenter,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        let mut seen: FxHashSet<ActorId> = FxHashSet::default();
        let dt = dt_seconds.clamp(0.0, 0.1);
        let pos_alpha = f64::from(1.0 - (-dt * 8.5).exp());
        let yaw_alpha = 1.0 - (-dt * 10.0).exp();

        for snap in snapshots {
            seen.insert(snap.id);
            let body_id = CREATURE_BODY_ID_OFFSET + snap.id;
            let model = self.model_for_species(&snap.species_name).clone();
            #[expect(
                clippy::cast_precision_loss,
                reason = "local world coordinates near player fit comfortably in f64"
            )]
            let target_pos = [
                snap.position.x as f64 + 0.5,
                snap.position.y as f64,
                snap.position.z as f64 + 0.5,
            ];
            let target_yaw = direction_to_yaw(snap.facing);

            let (transform, needs_upsert) = if let Some(state) = self.active.get_mut(&snap.id) {
                let species_changed = state.species_name != snap.species_name;
                if species_changed {
                    state.species_name.clone_from(&snap.species_name);
                }
                let dx = target_pos[0] - state.pos_m[0];
                let dy = target_pos[1] - state.pos_m[1];
                let dz = target_pos[2] - state.pos_m[2];
                let dist_sq = dz.mul_add(dz, dy.mul_add(dy, dx * dx));
                if dist_sq > 64.0 {
                    // Teleport / large correction: snap cleanly.
                    state.pos_m = target_pos;
                    state.yaw_rad = target_yaw;
                } else {
                    state.pos_m[0] = dx.mul_add(pos_alpha, state.pos_m[0]);
                    state.pos_m[1] = dy.mul_add(pos_alpha, state.pos_m[1]);
                    state.pos_m[2] = dz.mul_add(pos_alpha, state.pos_m[2]);
                    let horiz_sq = dz.mul_add(dz, dx * dx);
                    let desired_yaw = if horiz_sq > 1e-4 {
                        #[expect(clippy::cast_possible_truncation)]
                        (dx as f32).atan2(dz as f32)
                    } else {
                        target_yaw
                    };
                    let delta_yaw = shortest_angle_delta(state.yaw_rad, desired_yaw);
                    state.yaw_rad = delta_yaw.mul_add(yaw_alpha, state.yaw_rad);
                    if horiz_sq > 1e-4 {
                        #[expect(clippy::cast_possible_truncation)]
                        let speed = horiz_sq.sqrt() as f32;
                        state.walk_phase = dt.mul_add(speed.mul_add(4.0, 6.0), state.walk_phase)
                            % std::f32::consts::TAU;
                    }
                }
                let bob_m = if dist_sq > 1e-4 {
                    f64::from(state.walk_phase.sin().abs() * 0.055)
                } else {
                    0.0
                };
                (
                    creature_transform(state.pos_m, bob_m, state.yaw_rad, &model),
                    species_changed,
                )
            } else {
                let state = VisualCreatureState {
                    species_name: snap.species_name.clone(),
                    pos_m: target_pos,
                    yaw_rad: target_yaw,
                    walk_phase: 0.0,
                };
                let transform = creature_transform(state.pos_m, 0.0, state.yaw_rad, &model);
                self.active.insert(snap.id, state);
                (transform, true)
            };

            if needs_upsert
                || presenter
                    .set_dynamic_body_transform(body_id, transform)
                    .is_err()
            {
                let _ = presenter.upsert_dynamic_body_s64(
                    body_id,
                    transform,
                    DYNAMIC_BODY_DEFAULT_FLAGS,
                    [(ChunkCoord { x: 0, y: 0, z: 0 }, model.s64)],
                );
            }
        }

        let stale: Vec<ActorId> = self
            .active
            .keys()
            .copied()
            .filter(|id| !seen.contains(id))
            .collect();
        for id in stale {
            self.active.remove(&id);
            let _ = presenter.remove_dynamic_body(CREATURE_BODY_ID_OFFSET + id);
        }

        let _ = presenter.flush_dynamic_bodies(device, queue);
    }

    /// Removes all creature dynamic bodies from `presenter` (e.g. when returning to the menu).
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
            let _ = presenter.remove_dynamic_body(CREATURE_BODY_ID_OFFSET + id);
        }
        let _ = presenter.flush_dynamic_bodies(device, queue);
    }

    fn model_for_species(&mut self, species_name: &str) -> &SpeciesVoxelModel {
        if !self.models.contains_key(species_name) {
            let built =
                build_species_model(species_name, &self.creatures_registry, &self.materials);
            self.models.insert(species_name.to_owned(), built);
        }
        self.models
            .get(species_name)
            .expect("species model inserted above")
    }
}

fn creature_transform(
    world_center_base: [f64; 3],
    bob_m: f64,
    yaw_rad: f32,
    model: &SpeciesVoxelModel,
) -> DynamicBodyTransform {
    let rotation = quat_from_axis_angle([0.0, 1.0, 0.0], yaw_rad);
    // Offset local origin so the sculpted model rotates around its horizontal center `[cx, cz]`.
    let (sin_y, cos_y) = yaw_rad.sin_cos();
    let px = f64::from(model.local_pivot_xz[0] * model.voxel_scale);
    let pz = f64::from(model.local_pivot_xz[1] * model.voxel_scale);
    let rotated_offset_x = f64::mul_add(pz, f64::from(sin_y), px * f64::from(cos_y));
    let rotated_offset_z = f64::mul_add(pz, f64::from(cos_y), -px * f64::from(sin_y));
    DynamicBodyTransform::new(
        [
            world_center_base[0] - rotated_offset_x,
            world_center_base[1] + bob_m,
            world_center_base[2] - rotated_offset_z,
        ],
        rotation,
    )
    .with_scale(model.voxel_scale)
}

const fn direction_to_yaw(direction: Direction) -> f32 {
    match direction {
        Direction::PosZ | Direction::PosY | Direction::NegY => 0.0,
        Direction::NegZ => std::f32::consts::PI,
        Direction::PosX => std::f32::consts::FRAC_PI_2,
        Direction::NegX => -std::f32::consts::FRAC_PI_2,
    }
}

fn shortest_angle_delta(from: f32, to: f32) -> f32 {
    let tau = std::f32::consts::TAU;
    let mut delta = (to - from) % tau;
    if delta > std::f32::consts::PI {
        delta -= tau;
    } else if delta < -std::f32::consts::PI {
        delta += tau;
    }
    delta
}

/// Sculpted multi-voxel animal palette resolved from `assets/materials.toml`.
struct CreaturePalette {
    stone: MaterialId,
    dirt: MaterialId,
    wood: MaterialId,
    snow: MaterialId,
    sand: MaterialId,
    ash: MaterialId,
    coal: MaterialId,
    bone: MaterialId,
    chitin: MaterialId,
    flesh: MaterialId,
}

impl CreaturePalette {
    fn from_registry(materials: &MaterialRegistry) -> Self {
        let id = |name: &str, fallback: MaterialId| materials.id_of(name).unwrap_or(fallback);
        Self {
            stone: id("stone", 2),
            dirt: id("dirt", 3),
            wood: id("wood", 6),
            snow: id("snow", 17),
            sand: id("sand", 20),
            ash: id("ash", 25),
            coal: id("coal", 26),
            bone: id("bone", 33),
            chitin: id("chitin", 34),
            flesh: id("flesh", 32),
        }
    }
}

fn fill_box(
    grid: &mut [MaterialId; CHUNK_VOLUME],
    min: [u8; 3],
    max_incl: [u8; 3],
    mat: MaterialId,
) {
    #[expect(clippy::cast_possible_truncation)]
    let limit = (CHUNK_SIZE - 1) as u8;
    for z in min[2]..=max_incl[2].min(limit) {
        for y in min[1]..=max_incl[1].min(limit) {
            for x in min[0]..=max_incl[0].min(limit) {
                let idx = LocalPos::new(x, y, z).to_index();
                grid[idx] = mat;
            }
        }
    }
}

fn build_species_model(
    species_name: &str,
    creatures: &CreatureRegistry,
    materials: &MaterialRegistry,
) -> SpeciesVoxelModel {
    let pal = CreaturePalette::from_registry(materials);
    let mut grid: Box<[MaterialId; CHUNK_VOLUME]> = vec![0 as MaterialId; CHUNK_VOLUME]
        .into_boxed_slice()
        .try_into()
        .expect("CHUNK_VOLUME len");

    let (voxel_scale, pivot_xz) = match species_name {
        "wolf" => {
            sculpt_wolf(&mut grid, &pal);
            (0.10, [5.0, 9.0])
        }
        "boar" => {
            sculpt_boar(&mut grid, &pal);
            (0.10, [6.0, 9.5])
        }
        "ice_bear" => {
            sculpt_ice_bear(&mut grid, &pal);
            (0.11, [7.0, 10.5])
        }
        "sand_worm" => {
            sculpt_sand_worm(&mut grid, &pal);
            (0.12, [5.0, 11.0])
        }
        _ => {
            let (scale, pivot) = sculpt_from_body_plan(&mut grid, species_name, creatures, &pal);
            (scale, pivot)
        }
    };

    let mut builder = S64Builder::new();
    let s64 = builder.build_for_chunk_material(&grid);
    SpeciesVoxelModel {
        s64,
        voxel_scale,
        local_pivot_xz: pivot_xz,
    }
}

/// Timber wolf facing `+Z` (`10 x 10 x 18` local voxels @ `0.10 m`).
fn sculpt_wolf(grid: &mut [MaterialId; CHUNK_VOLUME], pal: &CreaturePalette) {
    // Four slender legs + dark paws.
    for (lx, lz) in [(2, 4), (7, 4), (2, 11), (7, 11)] {
        fill_box(grid, [lx, 0, lz], [lx + 1, 0, lz + 1], pal.coal);
        fill_box(grid, [lx, 1, lz], [lx + 1, 3, lz + 1], pal.stone);
    }
    // Streamlined wolf torso with pale underbelly and darker dorsal coat.
    fill_box(grid, [2, 3, 4], [7, 4, 12], pal.ash);
    fill_box(grid, [2, 5, 4], [7, 6, 13], pal.stone);
    fill_box(grid, [3, 7, 5], [6, 7, 12], pal.wood);
    // Neck & proud wolf head.
    fill_box(grid, [3, 6, 12], [6, 8, 15], pal.stone);
    fill_box(grid, [3, 6, 15], [6, 7, 17], pal.ash);
    // Pointed ears.
    fill_box(grid, [3, 9, 13], [3, 10, 14], pal.wood);
    fill_box(grid, [6, 9, 13], [6, 10, 14], pal.wood);
    // Eyes, dark nose, and white fangs.
    fill_box(grid, [3, 8, 15], [3, 8, 15], pal.coal);
    fill_box(grid, [6, 8, 15], [6, 8, 15], pal.coal);
    fill_box(grid, [4, 7, 17], [5, 7, 17], pal.coal);
    fill_box(grid, [4, 6, 17], [5, 6, 17], pal.bone);
    // Bushy wolf tail angled out behind.
    fill_box(grid, [4, 5, 2], [5, 6, 3], pal.stone);
    fill_box(grid, [4, 4, 0], [5, 5, 1], pal.ash);
}

/// Wild forest boar facing `+Z` (`12 x 10 x 19` local voxels @ `0.10 m`).
fn sculpt_boar(grid: &mut [MaterialId; CHUNK_VOLUME], pal: &CreaturePalette) {
    // Four sturdy legs + dark hooves.
    for (lx, lz) in [(2, 5), (8, 5), (2, 12), (8, 12)] {
        fill_box(grid, [lx, 0, lz], [lx + 1, 0, lz + 1], pal.coal);
        fill_box(grid, [lx, 1, lz], [lx + 1, 2, lz + 1], pal.wood);
    }
    // Wide barrel torso with bristled ridge along the spine.
    fill_box(grid, [2, 3, 4], [9, 6, 14], pal.dirt);
    fill_box(grid, [3, 7, 5], [8, 7, 13], pal.wood);
    fill_box(grid, [5, 8, 6], [6, 8, 13], pal.coal);
    // Sloped head & flat foraging snout.
    fill_box(grid, [3, 3, 14], [8, 6, 17], pal.dirt);
    fill_box(grid, [4, 3, 18], [7, 4, 18], pal.flesh);
    // Eyes & twin upward-curving ivory tusks.
    fill_box(grid, [3, 5, 16], [3, 5, 16], pal.coal);
    fill_box(grid, [8, 5, 16], [8, 5, 16], pal.coal);
    fill_box(grid, [3, 3, 17], [3, 5, 18], pal.bone);
    fill_box(grid, [8, 3, 17], [8, 5, 18], pal.bone);
    // Short curled tail.
    fill_box(grid, [5, 5, 3], [6, 6, 3], pal.wood);
    fill_box(grid, [5, 6, 2], [6, 6, 2], pal.dirt);
}

/// Arctic polar bear facing `+Z` (`14 x 13 x 21` local voxels @ `0.11 m`).
fn sculpt_ice_bear(grid: &mut [MaterialId; CHUNK_VOLUME], pal: &CreaturePalette) {
    // Four thick legs with dark claws.
    for (lx, lz) in [(2, 4), (9, 4), (2, 13), (9, 13)] {
        fill_box(grid, [lx, 0, lz], [lx + 2, 0, lz + 2], pal.bone);
        fill_box(grid, [lx, 1, lz], [lx + 2, 4, lz + 2], pal.snow);
    }
    // Heavy polar bear torso & shoulders.
    fill_box(grid, [2, 4, 4], [11, 9, 15], pal.snow);
    fill_box(grid, [3, 10, 6], [10, 10, 14], pal.snow);
    // Broad head, muzzle, rounded ears, eyes, and black nose.
    fill_box(grid, [4, 6, 15], [9, 10, 19], pal.snow);
    fill_box(grid, [5, 6, 20], [8, 8, 21], pal.bone);
    fill_box(grid, [4, 11, 16], [5, 11, 17], pal.snow);
    fill_box(grid, [8, 11, 16], [9, 11, 17], pal.snow);
    fill_box(grid, [4, 9, 19], [4, 9, 19], pal.coal);
    fill_box(grid, [9, 9, 19], [9, 9, 19], pal.coal);
    fill_box(grid, [6, 8, 21], [7, 8, 21], pal.coal);
    // Stubby tail.
    fill_box(grid, [6, 7, 2], [7, 8, 3], pal.snow);
}

/// Segmented desert sand worm facing `+Z` (`10 x 10 x 22` local voxels @ `0.12 m`).
fn sculpt_sand_worm(grid: &mut [MaterialId; CHUNK_VOLUME], pal: &CreaturePalette) {
    for seg in 0..5u8 {
        let z0 = seg * 4 + 1;
        let mat = if seg.is_multiple_of(2) {
            pal.chitin
        } else {
            pal.sand
        };
        let inset = u8::from(seg == 0);
        fill_box(
            grid,
            [2 + inset, 1 + inset, z0],
            [7 - inset, 6 - inset, z0 + 3],
            mat,
        );
    }
    // Armored maw ringed with white fangs.
    fill_box(grid, [3, 2, 21], [6, 5, 22], pal.coal);
    for (fx, fy) in [(2, 2), (7, 2), (2, 5), (7, 5), (4, 1), (5, 6)] {
        fill_box(grid, [fx, fy, 21], [fx, fy, 22], pal.bone);
    }
}

fn sculpt_from_body_plan(
    grid: &mut [MaterialId; CHUNK_VOLUME],
    species_name: &str,
    creatures: &CreatureRegistry,
    pal: &CreaturePalette,
) -> (f32, [f32; 2]) {
    if let Some(def) = creatures.iter().find(|c| c.name == species_name) {
        for part in &def.body_plan.parts {
            let mat = match part.name.as_str() {
                "head" => pal.wood,
                "legs" | "front_legs" => pal.coal,
                "jaws" | "tusks" | "claws" | "maw" => pal.bone,
                _ => pal.dirt,
            };
            fill_box(grid, part.region.min, part.region.max, mat);
        }
        let cx = f32::from(def.body_plan.size[0]) * 0.5;
        let cz = f32::from(def.body_plan.size[2]) * 0.5;
        (0.10, [cx, cz])
    } else {
        sculpt_wolf(grid, pal);
        (0.10, [5.0, 9.0])
    }
}

#[cfg(test)]
mod tests {
    use super::CreatureDynamicRenderer;

    #[test]
    fn all_registered_creatures_build_non_empty_multi_voxel_models() {
        let mut renderer = CreatureDynamicRenderer::new();
        for species in ["wolf", "boar", "ice_bear", "sand_worm"] {
            let model = renderer.model_for_species(species);
            assert!(
                model.s64.data.len() > 2,
                "species {species} must generate a non-empty multi-voxel S64 model"
            );
            assert!(model.voxel_scale > 0.05 && model.voxel_scale < 0.25);
        }
    }
}
