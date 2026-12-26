use cosmos::actors::ActorId;
use cosmos_compiled_assets as compiled_assets;
use cosmos_core::coord::{CHUNK_SIZE, CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_core::creature::CreatureRegistry;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::MaterialId;
use cosmos_render::{
    ComputePresenter, DYNAMIC_BODY_DEFAULT_FLAGS, DynamicBodyTransform, MaterialGpu, S64,
    S64Builder, build_material_palette,
};
use glam::{DVec3, Quat, Vec3};
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;

use crate::ingame::CreatureRenderSnapshot;

/// Dynamic body ID namespace offset so creature IDs never collide with future ship/debris IDs.
const CREATURE_BODY_ID_OFFSET: u64 = 1_000_000;

/// Cached multi-voxel model template for one creature species.
#[derive(Debug, Clone)]
struct SpeciesVoxelModel {
    parts: Vec<BodyPart>,
    voxel_scale: f32,
    /// Local-space horizontal center `[cx, cz]` in local voxels so rotations pivot around the body center.
    local_pivot_xz: [f32; 2],
}

#[derive(Debug, Clone)]
struct BodyPart {
    s64: S64,
    pivot: Vec3,
    swing: f32,
    wave: f32,
}

impl BodyPart {
    fn transform(
        &self,
        root: DynamicBodyTransform,
        phase: f32,
        motion: f32,
    ) -> DynamicBodyTransform {
        let rotation = Quat::from_array(root.rotation);
        let joint = Quat::from_rotation_x(self.swing * phase.sin() * motion);
        let pivot = self.pivot * root.voxel_scale;
        let mut offset = pivot - joint * pivot;
        if self.wave != 0.0 {
            offset.x = ((phase - self.wave).sin() * motion).mul_add(root.voxel_scale, offset.x);
        }
        let pos = DVec3::from_array(root.position_m) + (rotation * offset).as_dvec3();
        DynamicBodyTransform::new(pos.to_array(), (rotation * joint).to_array())
            .with_scale(root.voxel_scale)
    }
}

// Reserve a contiguous range for a torso and up to four limbs or tail segments.
const PARTS_PER_ACTOR: u64 = 5;

fn remove_parts(presenter: &mut ComputePresenter, id: ActorId) {
    for index in 0..PARTS_PER_ACTOR {
        let _ =
            presenter.remove_dynamic_body(CREATURE_BODY_ID_OFFSET + id * PARTS_PER_ACTOR + index);
    }
}

/// Per-creature smoothed visual interpolation state for fluid 60-120 FPS locomotion.
#[derive(Debug, Clone)]
struct VisualCreatureState {
    species_name: String,
    pos_m: [f64; 3],
    yaw_rad: f32,
    walk_phase: f32,
    motion: f32,
}

/// Manages sculpted multi-voxel creature models and synchronizes them with `ComputePresenter`'s
/// GPU dynamic-body pipeline.
#[derive(Debug)]
pub struct CreatureDynamicRenderer {
    models: FxHashMap<String, Arc<SpeciesVoxelModel>>,
    active: FxHashMap<ActorId, VisualCreatureState>,
    creatures_registry: CreatureRegistry,
    palette: CreaturePalette,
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
            palette: {
                let materials = compiled_assets::materials();
                CreaturePalette::build(&materials, |_| {})
            },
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
            let model = Arc::clone(self.model_for_species(&snap.species_name));
            let center = presenter.atmosphere_config().planet_center_m;
            let pos = snap.position;
            #[expect(
                clippy::cast_precision_loss,
                reason = "positions inside the active planetary frame fit in f64 metres"
            )]
            let (base, relative) = (
                DVec3::new(pos.x as f64, pos.y as f64, pos.z as f64),
                DVec3::new(
                    (pos.x - center[0]) as f64,
                    (pos.y - center[1]) as f64,
                    (pos.z - center[2]) as f64,
                ),
            );
            let up = (relative + 0.5).normalize().as_vec3();
            let frame = Quat::from_rotation_arc(Vec3::Y, up);
            let target = base + 0.5 - up.as_dvec3() * 0.5;
            let (x, y, z) = snap.facing.offset();
            let facing = frame.inverse() * glam::IVec3::new(x, y, z).as_vec3();
            let yaw = facing.x.atan2(facing.z);
            if self
                .active
                .get(&snap.id)
                .is_some_and(|old| old.species_name != snap.species_name)
            {
                remove_parts(presenter, snap.id);
                self.active.remove(&snap.id);
            }
            let state = self
                .active
                .entry(snap.id)
                .or_insert_with(|| VisualCreatureState {
                    species_name: snap.species_name.clone(),
                    pos_m: target.to_array(),
                    yaw_rad: yaw,
                    walk_phase: 0.0,
                    motion: 0.0,
                });
            let delta = target - DVec3::from_array(state.pos_m);
            if delta.length_squared() > 64.0 {
                state.pos_m = target.to_array();
                state.yaw_rad = yaw;
                state.motion = 0.0;
            } else {
                let step = delta * pos_alpha;
                state.pos_m = (DVec3::from_array(state.pos_m) + step).to_array();
                let local = frame.inverse() * step.as_vec3();
                let distance = local.x.hypot(local.z);
                let heading = if distance > 1e-4 {
                    local.x.atan2(local.z)
                } else {
                    yaw
                };
                state.yaw_rad =
                    shortest_angle_delta(state.yaw_rad, heading).mul_add(yaw_alpha, state.yaw_rad);
                // One stride spans roughly a body length.
                let stride = model.local_pivot_xz[1] * 2.0 * model.voxel_scale;
                state.walk_phase = (state.walk_phase + std::f32::consts::TAU * distance / stride)
                    % std::f32::consts::TAU;
                let weight = (distance / (dt.max(1e-5) * stride)).min(1.0);
                state.motion = (weight - state.motion).mul_add(yaw_alpha, state.motion);
            }
            let rotation = frame * Quat::from_rotation_y(state.yaw_rad);
            let pivot = Vec3::new(model.local_pivot_xz[0], 0.0, model.local_pivot_xz[1])
                * model.voxel_scale;
            let root_pos = DVec3::from_array(state.pos_m) - (rotation * pivot).as_dvec3();
            let root = DynamicBodyTransform::new(root_pos.to_array(), rotation.to_array())
                .with_scale(model.voxel_scale);
            for (index, part) in (0_u64..).zip(&model.parts) {
                let body_id = CREATURE_BODY_ID_OFFSET + snap.id * PARTS_PER_ACTOR + index;
                let transform = part.transform(root, state.walk_phase, state.motion);
                if presenter
                    .set_dynamic_body_transform(body_id, transform)
                    .is_err()
                    && let Err(error) = presenter.upsert_dynamic_body_s64(
                        body_id,
                        transform,
                        DYNAMIC_BODY_DEFAULT_FLAGS,
                        [(ChunkCoord { x: 0, y: 0, z: 0 }, part.s64.clone())],
                    )
                {
                    tracing::error!(?error, body_id, "could not upload creature part");
                }
            }
        }

        self.remove_absent(&seen, presenter);
        let _ = presenter.flush_dynamic_bodies(device, queue);
    }

    fn remove_absent(&mut self, seen: &FxHashSet<ActorId>, presenter: &mut ComputePresenter) {
        self.active.retain(|id, _| {
            let present = seen.contains(id);
            if !present {
                remove_parts(presenter, *id);
            }
            present
        });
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
            remove_parts(presenter, id);
        }
        let _ = presenter.flush_dynamic_bodies(device, queue);
    }

    fn model_for_species(&mut self, species_name: &str) -> &Arc<SpeciesVoxelModel> {
        if !self.models.contains_key(species_name) {
            let built = build_species_model(species_name, &self.creatures_registry, self.palette);
            self.models.insert(species_name.to_owned(), Arc::new(built));
        }
        self.models
            .get(species_name)
            .expect("species model inserted above")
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

// Render-only colours follow the world material range. They never enter
// terrain, inventory, collision data or save files.
#[derive(Debug, Clone, Copy)]
struct CreaturePalette {
    gray: MaterialId,
    umber: MaterialId,
    russet: MaterialId,
    white: MaterialId,
    scales: MaterialId,
    cream: MaterialId,
    horn: MaterialId,
    bone: MaterialId,
    chitin: MaterialId,
    flesh: MaterialId,
}

pub fn client_palette(materials: &MaterialRegistry) -> Vec<MaterialGpu> {
    let mut palette = build_material_palette(materials);
    CreaturePalette::build(materials, |coat| palette.push(coat));
    palette
}

impl CreaturePalette {
    fn build(materials: &MaterialRegistry, mut emit: impl FnMut(MaterialGpu)) -> Self {
        let mut next = materials.len();
        let id = |name: &str| materials.id_of(name).expect("registered animal tissue");
        let mut coat = |color: [f32; 3], roughness: f32, class: f32| {
            let index =
                MaterialId::try_from(next).expect("animal palette exceeds material capacity");
            let [r, g, b] = color;
            next += 1;
            emit(MaterialGpu {
                albedo_roughness: [r, g, b, roughness],
                // Keratin refractive index in visible light.
                metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.55],
                absorption_subsurface: [0.0; 4],
                subsurface_color_pad: [r, g, b, class],
            });
            index
        };
        // Procedural class 14 is oriented coat fibre, 12 is organic shell.
        Self {
            gray: coat([0.19, 0.172, 0.15], 0.81, 14.0),
            umber: coat([0.08, 0.045, 0.024], 0.84, 14.0),
            russet: coat([0.16, 0.086, 0.042], 0.75, 14.0),
            white: coat([0.79, 0.74, 0.61], 0.82, 14.0),
            cream: coat([0.46, 0.385, 0.28], 0.84, 14.0),
            horn: coat([0.024, 0.019, 0.013], 0.34, 12.0),
            scales: id("scale"),
            bone: id("bone"),
            chitin: id("chitin"),
            flesh: id("flesh"),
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
    pal: CreaturePalette,
) -> SpeciesVoxelModel {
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
    let mut parts = Vec::new();
    let leg_height = match species_name {
        "wolf" => 3,
        "boar" => 2,
        "ice_bear" => 4,
        _ => 0,
    };
    let worm = species_name == "sand_worm";
    if leg_height > 0 || worm {
        for index in 0_u8..4 {
            let mut limb = vec![0; CHUNK_VOLUME];
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::ZERO;
            for (i, material) in grid.iter_mut().enumerate() {
                if *material == 0 {
                    continue;
                }
                let pos = LocalPos::from_index(i);
                let x = f32::from(pos.x);
                let z = f32::from(pos.z);
                if worm {
                    if !(1..=16).contains(&pos.z) || (pos.z - 1) / 4 != index {
                        continue;
                    }
                } else if pos.y >= leg_height
                    || u8::from(x >= pivot_xz[0]) + 2 * u8::from(z >= pivot_xz[1]) != index
                {
                    continue;
                }
                limb[i] = std::mem::take(material);
                let pt = Vec3::new(x, f32::from(pos.y), z);
                min = min.min(pt);
                max = max.max(pt + 1.0);
            }
            let mut pivot = (min + max) * 0.5;
            pivot.y = max.y;
            // Opposite limbs move together during a trot.
            let side = if index == 0 || index == 3 { 1.0 } else { -1.0 };
            parts.push(BodyPart {
                s64: builder
                    .build_for_chunk_material(limb.as_slice().try_into().expect("chunk volume")),
                pivot,
                swing: if worm { 0.0 } else { 0.6 * side },
                wave: if worm {
                    f32::from(4 - index) * 0.8
                } else {
                    0.0
                },
            });
        }
    }
    parts.insert(
        0,
        BodyPart {
            s64: builder.build_for_chunk_material(&grid),
            pivot: Vec3::ZERO,
            swing: 0.0,
            wave: 0.0,
        },
    );
    SpeciesVoxelModel {
        parts,
        voxel_scale,
        local_pivot_xz: pivot_xz,
    }
}

/// Timber wolf facing `+Z` (`10 x 10 x 18` local voxels @ `0.10 m`).
fn sculpt_wolf(grid: &mut [MaterialId; CHUNK_VOLUME], pal: &CreaturePalette) {
    // Four slender legs + dark paws.
    for (lx, lz) in [(2, 4), (7, 4), (2, 11), (7, 11)] {
        fill_box(grid, [lx, 0, lz], [lx + 1, 0, lz + 1], pal.horn);
        fill_box(grid, [lx, 1, lz], [lx + 1, 3, lz + 1], pal.gray);
    }
    // Streamlined wolf torso with pale underbelly and darker dorsal coat.
    fill_box(grid, [2, 3, 4], [7, 4, 12], pal.cream);
    fill_box(grid, [2, 5, 4], [7, 6, 13], pal.gray);
    fill_box(grid, [3, 7, 5], [6, 7, 12], pal.russet);
    // Neck & proud wolf head.
    fill_box(grid, [3, 6, 12], [6, 8, 15], pal.gray);
    fill_box(grid, [3, 6, 15], [6, 7, 17], pal.cream);
    // Pointed ears.
    fill_box(grid, [3, 9, 13], [3, 10, 14], pal.russet);
    fill_box(grid, [6, 9, 13], [6, 10, 14], pal.russet);
    // Eyes, dark nose, and white fangs.
    fill_box(grid, [3, 8, 15], [3, 8, 15], pal.horn);
    fill_box(grid, [6, 8, 15], [6, 8, 15], pal.horn);
    fill_box(grid, [4, 7, 17], [5, 7, 17], pal.horn);
    fill_box(grid, [4, 6, 17], [5, 6, 17], pal.bone);
    // Bushy wolf tail angled out behind.
    fill_box(grid, [4, 5, 2], [5, 6, 3], pal.gray);
    fill_box(grid, [4, 4, 0], [5, 5, 1], pal.cream);
}

/// Wild forest boar facing `+Z` (`12 x 10 x 19` local voxels @ `0.10 m`).
fn sculpt_boar(grid: &mut [MaterialId; CHUNK_VOLUME], pal: &CreaturePalette) {
    // Four sturdy legs + dark hooves.
    for (lx, lz) in [(2, 5), (8, 5), (2, 12), (8, 12)] {
        fill_box(grid, [lx, 0, lz], [lx + 1, 0, lz + 1], pal.horn);
        fill_box(grid, [lx, 1, lz], [lx + 1, 2, lz + 1], pal.russet);
    }
    // Wide barrel torso with bristled ridge along the spine.
    fill_box(grid, [2, 3, 4], [9, 6, 14], pal.umber);
    fill_box(grid, [3, 7, 5], [8, 7, 13], pal.russet);
    fill_box(grid, [5, 8, 6], [6, 8, 13], pal.horn);
    // Sloped head & flat foraging snout.
    fill_box(grid, [3, 3, 14], [8, 6, 17], pal.umber);
    fill_box(grid, [4, 3, 18], [7, 4, 18], pal.flesh);
    // Eyes & twin upward-curving ivory tusks.
    fill_box(grid, [3, 5, 16], [3, 5, 16], pal.horn);
    fill_box(grid, [8, 5, 16], [8, 5, 16], pal.horn);
    fill_box(grid, [3, 3, 17], [3, 5, 18], pal.bone);
    fill_box(grid, [8, 3, 17], [8, 5, 18], pal.bone);
    // Short curled tail.
    fill_box(grid, [5, 5, 3], [6, 6, 3], pal.russet);
    fill_box(grid, [5, 6, 2], [6, 6, 2], pal.umber);
}

/// Arctic polar bear facing `+Z` (`14 x 13 x 21` local voxels @ `0.11 m`).
fn sculpt_ice_bear(grid: &mut [MaterialId; CHUNK_VOLUME], pal: &CreaturePalette) {
    // Four thick legs with dark claws.
    for (lx, lz) in [(2, 4), (9, 4), (2, 13), (9, 13)] {
        fill_box(grid, [lx, 0, lz], [lx + 2, 0, lz + 2], pal.bone);
        fill_box(grid, [lx, 1, lz], [lx + 2, 4, lz + 2], pal.white);
    }
    // Heavy polar bear torso & shoulders.
    fill_box(grid, [2, 4, 4], [11, 9, 15], pal.white);
    fill_box(grid, [3, 10, 6], [10, 10, 14], pal.white);
    // Broad head, muzzle, rounded ears, eyes, and black nose.
    fill_box(grid, [4, 6, 15], [9, 10, 19], pal.white);
    fill_box(grid, [5, 6, 20], [8, 8, 21], pal.bone);
    fill_box(grid, [4, 11, 16], [5, 11, 17], pal.white);
    fill_box(grid, [8, 11, 16], [9, 11, 17], pal.white);
    fill_box(grid, [4, 9, 19], [4, 9, 19], pal.horn);
    fill_box(grid, [9, 9, 19], [9, 9, 19], pal.horn);
    fill_box(grid, [6, 8, 21], [7, 8, 21], pal.horn);
    // Stubby tail.
    fill_box(grid, [6, 7, 2], [7, 8, 3], pal.white);
}

/// Segmented desert sand worm facing `+Z` (`10 x 10 x 22` local voxels @ `0.12 m`).
fn sculpt_sand_worm(grid: &mut [MaterialId; CHUNK_VOLUME], pal: &CreaturePalette) {
    for seg in 0..5u8 {
        let z0 = seg * 4 + 1;
        let mat = if seg.is_multiple_of(2) {
            pal.chitin
        } else {
            pal.scales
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
    fill_box(grid, [3, 2, 21], [6, 5, 22], pal.horn);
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
                "head" => pal.russet,
                "legs" | "front_legs" => pal.horn,
                "jaws" | "tusks" | "claws" | "maw" => pal.bone,
                _ => pal.umber,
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
                model.parts.len() == 5
                    && model
                        .parts
                        .iter()
                        .all(|part| part.s64.data.len() > 2 && part.pivot.is_finite()),
                "species {species} must generate a non-empty multi-voxel S64 model"
            );
            let root = cosmos_render::DynamicBodyTransform::default().with_scale(model.voxel_scale);
            for part in &model.parts[1..] {
                assert_eq!(part.transform(root, 1.0, 0.0), root);
                let moved = part.transform(root, 1.0, 1.0);
                assert_ne!(moved, root);
                if part.swing != 0.0 {
                    let pivot = part.pivot * model.voxel_scale;
                    let joint = glam::DVec3::from_array(moved.position_m).as_vec3()
                        + glam::Quat::from_array(moved.rotation) * pivot;
                    assert!(joint.distance(pivot) < 1e-5);
                }
            }
            assert!(model.voxel_scale > 0.05 && model.voxel_scale < 0.25);
        }
    }
}
