mod burrow;
mod footing;
mod gait;
mod sculpt;

use burrow::{Burrow, ring};
pub use footing::Terrain;
use footing::{Flight, Frame, Goal};
use gait::{Gait, Leg};

use cosmos::actors::ActorId;
use cosmos_compiled_assets as compiled_assets;
use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::creature::{BodyVariation, CreatureRegistry};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::MaterialId;
use cosmos_engine::fauna::{CreatureNeeds, CreatureVariationInstance};
use cosmos_render::{
    ComputePresenter, DYNAMIC_BODY_DEFAULT_FLAGS, DynamicBodyTransform, MaterialGpu, S64,
    build_material_palette,
};
use glam::{DVec3, Quat, Vec3};
use rustc_hash::{FxHashMap, FxHashSet};
use sculpt::build_species_model;
use std::f32::consts::TAU;
use std::sync::Arc;

use crate::ingame::CreatureRenderSnapshot;

/// Dynamic body ID namespace offset so creature IDs never collide with future ship/debris IDs.
const CREATURE_BODY_ID_OFFSET: u64 = 1_000_000;

/// Torso, head, tail, four upper and four lower limbs. The five worm
/// segments occupy the first slots in the same actor namespace.
const PARTS_PER_ACTOR: u64 = 3 + 2 * 4;

#[derive(Debug)]
struct SpeciesVoxelModel {
    parts: Vec<BodyPart>,
    legs: Vec<Leg>,
    voxel_scale: f32,
    speed_m_s: f32,
    leap_clearance_m: f64,
    can_swim: bool,
    centre: Vec3,
    stride: f32,
    breath_hz: f32,
    tail_swing: f32,
    variation: BodyVariation,
}

impl SpeciesVoxelModel {
    fn posed<'a>(
        &'a self,
        root: DynamicBodyTransform,
        posture: &'a Posture,
    ) -> impl Iterator<Item = (&'a S64, DynamicBodyTransform)> {
        self.parts
            .iter()
            .map(move |part| (&part.s64, part.transform(root, posture)))
            .chain(self.legs.iter().flat_map(move |leg| {
                let [upper, lower] = leg.pose(root, posture);
                [(&leg.upper, upper), (&leg.lower, lower)]
            }))
    }
}

struct Posture {
    burrow: Burrow,
    gait: Gait,
    tuck: f32,
    paddling: f32,
    compression: f32,
    stride: f32,
    phase: f32,
    motion: f32,
    breath: f32,
    needs: CreatureNeeds,
    tail_swing: f32,
}

impl Posture {
    fn heave(&self) -> Vec3 {
        // In model voxels, lower the torso at mid-stance.
        let bounce = self.motion * self.gait.weight_transfer(self.phase);
        Vec3::Y
            * 0.24f32.mul_add(
                -self.needs.fatigue,
                0.12f32.mul_add(self.breath.sin(), bounce - self.compression),
            )
    }
}

type Joint = fn(&BodyPart, &Posture) -> (Quat, Vec3);

#[derive(Debug)]
struct BodyPart {
    s64: S64,
    pivot: Vec3,
    phase_offset: f32,
    joint: Joint,
}

fn joint_transform(
    root: DynamicBodyTransform,
    pivot: Vec3,
    joint: Quat,
    translation: Vec3,
) -> DynamicBodyTransform {
    let rotation = Quat::from_array(root.rotation);
    let offset = (pivot - joint * pivot + translation) * root.voxel_scale;
    let pos = DVec3::from_array(root.position_m) + (rotation * offset).as_dvec3();
    DynamicBodyTransform::new(pos.to_array(), (rotation * joint).to_array())
        .with_scale(root.voxel_scale)
}

impl BodyPart {
    fn transform(&self, root: DynamicBodyTransform, posture: &Posture) -> DynamicBodyTransform {
        let (joint, translation) = (self.joint)(self, posture);
        joint_transform(root, self.pivot, joint, translation)
    }
}

fn torso(_: &BodyPart, p: &Posture) -> (Quat, Vec3) {
    // Transfer the animal's weight towards its supporting feet.
    let roll = (TAU * p.phase).sin() * p.motion.max(p.paddling) * 0.035;
    (Quat::from_rotation_z(roll), p.heave())
}

fn head(_: &BodyPart, p: &Posture) -> (Quat, Vec3) {
    let watch = p.needs.fear;
    let sniff = (1.0 - watch) * p.needs.hunger * (1.0 - p.motion) * (1.0 - p.paddling);
    let search = (p.breath * 0.57).sin() * (1.0 - p.motion) * watch.mul_add(0.12, 0.14);
    // Positive local pitch lowers the muzzle. Alert animals lift it to scan.
    let pitch = sniff.mul_add(
        0.12f32.mul_add((p.breath * 2.0).sin(), 0.42),
        0.17f32.mul_add(
            -watch,
            0.18f32.mul_add(p.needs.fatigue, 0.035 * p.breath.sin()),
        ),
    );
    (
        // Keep the muzzle clear of the surface while propelling the body.
        Quat::from_rotation_y(search)
            * Quat::from_rotation_x((-0.22 - pitch).mul_add(p.paddling, pitch)),
        p.heave(),
    )
}

fn tail(_: &BodyPart, p: &Posture) -> (Quat, Vec3) {
    let sway = p.tail_swing
        * p.motion
            .mul_add((TAU * p.phase).sin(), 0.4 * (p.breath * 1.3).sin());
    let lift = p.tail_swing * p.needs.fear.mul_add(-0.6, p.motion);
    (
        Quat::from_rotation_y(sway) * Quat::from_rotation_x(lift),
        p.heave(),
    )
}

pub const fn part_body_id(id: ActorId, index: u64) -> u64 {
    CREATURE_BODY_ID_OFFSET + id * PARTS_PER_ACTOR + index
}

pub fn part_owner(body: u64) -> Option<ActorId> {
    // Ship and falling-block bodies occupy separate high-word namespaces.
    (CREATURE_BODY_ID_OFFSET..cosmos::falling_blocks::FALLING_BLOCK_BODY_ID_OFFSET)
        .contains(&body)
        .then(|| (body - CREATURE_BODY_ID_OFFSET) / PARTS_PER_ACTOR)
}

fn remove_parts(presenter: &mut ComputePresenter, id: ActorId) {
    for index in 0..PARTS_PER_ACTOR {
        let _ = presenter.remove_dynamic_body(part_body_id(id, index));
    }
}

/// Interpolated in SI metres. Phase advances in strides, independent of refresh rate.
#[derive(Debug, Clone)]
struct VisualCreatureState {
    species_name: String,
    pos_m: DVec3,
    lead_m: DVec3,
    flight: Flight,
    paddling: f32,
    burrow: Burrow,
    speed_m_s: f32,
    rotation: Quat,
    walk_phase: f32,
    breath: f32,
    motion: f32,
    variation: CreatureVariationInstance,
    needs: CreatureNeeds,
}

impl VisualCreatureState {
    fn new(
        snap: &CreatureRenderSnapshot,
        target: DVec3,
        rotation: Quat,
        model: &SpeciesVoxelModel,
    ) -> Self {
        // Use the stable replicated actor id, so re-entering view cannot reroll the coat.
        let variation =
            CreatureVariationInstance::for_actor(snap.id, &snap.species_name, model.variation);
        let phase = f32::from(variation.seed_hash.to_le_bytes()[0]) / 256.0;
        Self {
            species_name: snap.species_name.clone(),
            pos_m: target,
            lead_m: target,
            flight: Flight::default(),
            paddling: 0.0,
            burrow: Burrow::new(snap.cover_albedo),
            speed_m_s: 0.0,
            rotation,
            walk_phase: phase,
            breath: phase * TAU,
            motion: 0.0,
            variation,
            needs: snap.needs,
        }
    }

    fn advance(
        &mut self,
        snap: &CreatureRenderSnapshot,
        goal: Goal,
        model: &SpeciesVoxelModel,
        frame: &Frame<impl Fn([i64; 3]) -> bool>,
    ) -> (DynamicBodyTransform, Posture) {
        let Goal {
            position: target,
            rotation,
            ..
        } = goal;
        let dt = frame.dt;
        let scale = model.voxel_scale * self.variation.size_scale;
        let delta = target - self.pos_m;
        // A discontinuity larger than eight steps is a teleport, not a stride.
        if delta.length_squared() > 64.0 {
            self.pos_m = target;
            self.lead_m = target;
            self.flight = Flight::default();
            self.paddling = 0.0;
            self.speed_m_s = 0.0;
            self.rotation = rotation;
            self.motion = 0.0;
        } else if dt > 0.0 {
            let step = self.travel(model, goal, frame);
            self.pos_m += step;
            let tangent = step.reject_from_normalized(goal.normal).as_vec3();
            let heading = if tangent.length_squared() > 1e-7 {
                surface_rotation(rotation * Vec3::Y, tangent.normalize())
            } else {
                rotation
            };
            let alpha = 1.0 - (-dt * 10.0).exp();
            self.rotation = self.rotation.slerp(heading, alpha).normalize();
            let speed = tangent.length() / dt;
            self.speed_m_s = (speed - self.speed_m_s).mul_add(alpha, self.speed_m_s);
            let travel = tangent.length() / (model.stride * scale);
            // Tread water even at rest. One recovery and one power stroke
            // per pendulum cycle, accelerating with actual forward travel.
            let cycle = if self.paddling > 0.0 {
                let hip = model.legs[0].hip.y * scale;
                let tread = dt * (frame.gravity_m_s2 / hip).sqrt() / TAU;
                (tread - travel).max(0.0).mul_add(self.paddling, travel)
            } else {
                travel
            };
            self.walk_phase = (self.walk_phase + cycle).fract();
            self.motion = ((travel / dt).min(1.0) - self.motion).mul_add(alpha, self.motion);
            self.needs.hunger =
                (snap.needs.hunger - self.needs.hunger).mul_add(alpha, self.needs.hunger);
            self.needs.fear = (snap.needs.fear - self.needs.fear).mul_add(alpha, self.needs.fear);
            self.needs.fatigue =
                (snap.needs.fatigue - self.needs.fatigue).mul_add(alpha, self.needs.fatigue);
        }
        // Breathing quickens during exertion and slows with larger body size.
        let rate =
            model.breath_hz * (1.0 + self.motion + self.needs.fear) / self.variation.size_scale;
        self.breath = (TAU * rate).mul_add(dt, self.breath) % TAU;
        // Transport the entire skeleton together. Tuck and buoyancy track
        // the loss of support, so the body levels out as the paws lift and
        // follows the plane again by the time the first pad touches down.
        let free = self.flight.tuck.max(self.paddling);
        let pose = if free > 0.0 {
            let level = Quat::from_rotation_arc(self.rotation * Vec3::Y, goal.up);
            (Quat::IDENTITY.slerp(level, free) * self.rotation).normalize()
        } else {
            self.rotation
        };
        let origin = self.pos_m - (pose * (model.centre * scale)).as_dvec3();
        (
            DynamicBodyTransform::new(origin.to_array(), pose.to_array()).with_scale(scale),
            Posture {
                burrow: self.burrow,
                gait: model.legs.first().map_or_else(Gait::default, |leg| {
                    Gait::at_speed(self.speed_m_s, frame.gravity_m_s2, leg.hip.y * scale)
                }),
                stride: model.stride,
                phase: self.walk_phase,
                motion: self.motion * (1.0 - self.flight.tuck),
                tuck: self.flight.tuck,
                paddling: self.paddling,
                compression: self.flight.compression_m / scale,
                breath: self.breath,
                needs: self.needs,
                tail_swing: model.tail_swing,
            },
        )
    }

    fn flags(&self) -> u32 {
        // The top three flag bytes are signed-normalized RGB coat variation.
        #[expect(
            clippy::cast_possible_truncation,
            reason = "unit colour channels encoded as signed normalized bytes"
        )]
        let [r, g, b] = self
            .variation
            .color_jitter_rgb
            .map(|v| (v * 127.0).round() as i8);
        DYNAMIC_BODY_DEFAULT_FLAGS
            | u32::from_le_bytes([0, r.cast_unsigned(), g.cast_unsigned(), b.cast_unsigned()])
    }
}

fn surface_frame(
    snap: &CreatureRenderSnapshot,
    center: [i64; 3],
    model: &SpeciesVoxelModel,
) -> Goal {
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

    let vertical = cosmos_core::direction::Direction::radial_up(
        WorldPos {
            x: center[0],
            y: center[1],
            z: center[2],
        },
        pos,
    );
    // Enter through the intact face above the sediment. Burrow
    // articulation handles depth, independently of horizontal travel.
    let (x, y, z) = vertical.offset();
    let normal = glam::IVec3::new(x, y, z).as_dvec3();
    let side = if snap.cover_albedo.is_some() {
        0.5
    } else {
        -0.5
    };
    let position = base + 0.5 + side * normal;
    let facing = if snap.facing == vertical || snap.facing == vertical.opposite() {
        vertical.surface_direction(cosmos_core::direction::Direction::PosZ)
    } else {
        snap.facing
    };
    let (x, y, z) = facing.offset();
    // The gait solver plants the lowest edge of each voxel pad at local
    // height zero. The radial tangent would cut across the supporting block.
    let stance = if model.legs.is_empty() {
        up
    } else {
        normal.as_vec3()
    };
    let rotation = surface_rotation(stance, glam::IVec3::new(x, y, z).as_vec3());
    Goal {
        position,
        normal,
        up,
        rotation,
    }
}

fn surface_rotation(up: Vec3, forward: Vec3) -> Quat {
    let right = up.cross(forward).normalize();
    Quat::from_mat3(&glam::Mat3::from_cols(right, up, right.cross(up))).normalize()
}

/// Manages sculpted multi-voxel creature models and synchronizes them with `ComputePresenter`'s
/// GPU dynamic-body pipeline.
#[derive(Debug)]
pub struct CreatureDynamicRenderer {
    models: FxHashMap<String, Arc<SpeciesVoxelModel>>,
    active: FxHashMap<ActorId, VisualCreatureState>,
    creatures_registry: CreatureRegistry,
    palette: CreaturePalette,
    supports: Vec<bool>,
}

impl Default for CreatureDynamicRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl CreatureDynamicRenderer {
    #[must_use]
    pub fn new() -> Self {
        let materials = compiled_assets::materials();
        let mut supports = vec![false; materials.len()];
        for (id, _, material) in materials.iter() {
            supports[usize::from(id)] =
                material.phase_at_293k == cosmos_core::material::Phase::Solid;
        }
        Self {
            models: FxHashMap::default(),
            active: FxHashMap::default(),
            creatures_registry: compiled_assets::creatures(),
            palette: CreaturePalette::build(&materials, |_| {}),
            supports,
        }
    }

    /// Stage joint transforms for the presenter's next view update.
    pub fn sync_to_presenter(
        &mut self,
        snapshots: &[CreatureRenderSnapshot],
        dt_seconds: f32,
        presenter: &mut ComputePresenter,
        terrain: Terrain<'_>,
    ) {
        let mut seen: FxHashSet<ActorId> = FxHashSet::default();
        let dt = dt_seconds.clamp(0.0, 0.1);
        let atmosphere = presenter.atmosphere_config();
        for snap in snapshots {
            seen.insert(snap.id);
            let model = Arc::clone(self.model_for_species(&snap.species_name));
            let goal = surface_frame(snap, atmosphere.planet_center_m, &model);
            let Goal {
                position: target,
                rotation,
                ..
            } = goal;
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
                .or_insert_with(|| VisualCreatureState::new(snap, target, rotation, &model));
            let teleported = state.pos_m.distance_squared(target) > 64.0;
            let was_concealed = state.burrow.concealed();
            if teleported {
                state.burrow = Burrow::new(snap.cover_albedo);
            } else if snap.cover_albedo.is_some() || state.burrow != Burrow::default() {
                let stride = model.stride * model.voxel_scale * state.variation.size_scale;
                if let Some(color) = state
                    .burrow
                    .advance(snap.cover_albedo, dt * model.speed_m_s / stride)
                {
                    let [a, b, c, d, ..] = state.variation.seed_hash.to_le_bytes();
                    presenter.queue_particle_emitter(burrow::eject_sand(
                        target,
                        goal.up,
                        color,
                        u32::from_le_bytes([a, b, c, d]),
                    ));
                }
            }
            let frame = Frame {
                dt,
                gravity_m_s2: atmosphere.surface_gravity_m_s2,
                water_m: if model.can_swim {
                    terrain.water_level_m(snap.position)
                } else {
                    0.0
                },
                // Private palette entries beyond the registry are liquid
                // fill levels or dynamic tissue, never solid terrain.
                solid: |p| {
                    self.supports
                        .get(usize::from(terrain.scene.sample(p).material))
                        .copied()
                        .unwrap_or(false)
                },
            };
            let (root, posture) = state.advance(snap, goal, &model, &frame);
            if state.burrow.concealed() {
                if !was_concealed {
                    remove_parts(presenter, snap.id);
                }
                continue;
            }
            for (index, (geometry, transform)) in (0_u64..).zip(model.posed(root, &posture)) {
                let body_id = part_body_id(snap.id, index);
                let update = if teleported {
                    presenter.set_dynamic_body_transforms(body_id, transform, transform)
                } else {
                    presenter.set_dynamic_body_transform(body_id, transform)
                };
                if update.is_err()
                    && let Err(error) = presenter.upsert_dynamic_body_s64(
                        body_id,
                        transform,
                        state.flags(),
                        [(ChunkCoord { x: 0, y: 0, z: 0 }, geometry.clone())],
                    )
                {
                    tracing::error!(?error, body_id, "could not upload creature part");
                }
            }
        }

        self.remove_absent(&seen, presenter);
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
    pub fn clear(&mut self, presenter: &mut ComputePresenter) {
        if self.active.is_empty() {
            return;
        }
        for id in self.active.drain().map(|(id, _)| id) {
            remove_parts(presenter, id);
        }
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

// Render-only colours follow the world material range. They never enter
// terrain, inventory, collision data or save files.
#[derive(Debug, Clone, Copy)]
struct CreaturePalette {
    eye: MaterialId,
    nose: MaterialId,
    snout: MaterialId,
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
        // Shared surface tags in common/material.wgsl.
        const ORGANIC: u8 = 12;
        const COAT: u8 = 14;
        const WET_TISSUE: u8 = 19;
        let mut next = materials.len();
        let id = |name: &str| materials.id_of(name).expect("registered animal tissue");
        let mut coat = |color: [f32; 3], roughness: f32, class: u8| {
            let index =
                MaterialId::try_from(next).expect("animal palette exceeds material capacity");
            let [r, g, b] = color;
            next += 1;
            emit(MaterialGpu {
                albedo_roughness: [r, g, b, roughness],
                // The aqueous film on the eye and snout has a lower
                // refractive index than the dry keratin of hair and horn.
                metallic_emission_opacity_ior: [
                    0.0,
                    0.0,
                    1.0,
                    if class == WET_TISSUE { 1.336 } else { 1.55 },
                ],
                absorption_subsurface: [0.0; 4],
                subsurface_color_pad: [r, g, b, f32::from(class)],
            });
            index
        };
        Self {
            // Moist mucosa and cornea retain a tighter specular lobe than dry keratin.
            eye: coat([0.011, 0.006, 0.003], 0.12, WET_TISSUE),
            nose: coat([0.015, 0.010, 0.007], 0.27, WET_TISSUE),
            snout: coat([0.21, 0.088, 0.065], 0.42, WET_TISSUE),
            gray: coat([0.19, 0.172, 0.15], 0.81, COAT),
            umber: coat([0.08, 0.045, 0.024], 0.84, COAT),
            russet: coat([0.16, 0.086, 0.042], 0.75, COAT),
            white: coat([0.79, 0.74, 0.61], 0.82, COAT),
            cream: coat([0.46, 0.385, 0.28], 0.84, COAT),
            horn: coat([0.024, 0.019, 0.013], 0.34, ORGANIC),
            scales: id("scale"),
            bone: id("bone"),
            chitin: id("chitin"),
            flesh: id("flesh"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cosmos_core::direction::Direction;

    fn posture(model: &SpeciesVoxelModel, phase: f32) -> Posture {
        Posture {
            burrow: Burrow::default(),
            gait: Gait::at_speed(1.0, 1.0, 1.0),
            stride: model.stride,
            phase,
            motion: 1.0,
            tuck: 0.0,
            paddling: 0.0,
            compression: 0.0,
            breath: 1.0,
            needs: CreatureNeeds::default(),
            tail_swing: model.tail_swing,
        }
    }

    #[test]
    fn joint_and_pad_stay_connected_across_the_full_gait() {
        let mut renderer = CreatureDynamicRenderer::new();
        for name in ["wolf", "boar", "ice_bear", "sand_worm"] {
            let model = renderer.model_for_species(name);
            let root = DynamicBodyTransform::default().with_scale(model.voxel_scale);
            let expected = if name == "sand_worm" { 5 } else { 11 };
            let p = posture(model, 0.0);
            assert_eq!(model.posed(root, &p).count(), expected);
            for (geometry, pose) in model.posed(root, &p) {
                assert!(geometry.data.len() > 2);
                assert!(Quat::from_array(pose.rotation).is_normalized());
            }
            for speed in [0.0, 0.45, 0.7, 1.0, 1.5, 2.0] {
                let mut min_support = 4;
                let mut max_support = 0;
                for i in 0_u8..128 {
                    let mut p = posture(model, f32::from(i) / 128.0);
                    p.gait = Gait::at_speed(speed, 1.0, 1.0);
                    p.motion = if speed == 0.0 { 0.0 } else { 1.0 };
                    let mut grounded = 0;
                    for leg in &model.legs {
                        let [upper, lower] = leg.pose(root, &p);
                        let point = |body: DynamicBodyTransform, local: Vec3| {
                            let q = Quat::from_array(body.rotation);
                            assert!(q.is_normalized());
                            DVec3::from_array(body.position_m)
                                + (q * local * model.voxel_scale).as_dvec3()
                        };
                        assert!(point(upper, leg.knee).distance(point(lower, leg.knee)) < 1e-5);
                        assert!((Quat::from_array(lower.rotation) * Vec3::Y).y > 0.0);
                        let minimum = leg
                            .sole
                            .iter()
                            .flat_map(|&(z, y)| {
                                [z, z + 1.0]
                                    .map(|edge| point(lower, Vec3::new(leg.paw.x, y, edge)).y)
                            })
                            .fold(f64::INFINITY, f64::min);
                        assert!(minimum >= -1e-5, "{name} pierced ground by {} m", -minimum);
                        grounded += usize::from(minimum.abs() < 1e-5);
                    }
                    min_support = min_support.min(grounded);
                    max_support = max_support.max(grounded);
                }
                if !model.legs.is_empty() {
                    if speed == 0.0 {
                        assert_eq!(min_support, 4);
                    } else if speed <= 1.0 {
                        assert!(min_support >= 2);
                        assert!(max_support >= if speed < 0.5 { 3 } else { 2 });
                    } else if speed >= 2.0 {
                        assert_eq!(min_support, 0, "running should include suspension");
                        assert_eq!(max_support, 2);
                    }
                }
            }
        }
    }

    #[test]
    fn chitin_plates_stay_connected_during_entry_and_emergence() {
        let mut renderer = CreatureDynamicRenderer::new();
        let model = renderer.model_for_species("sand_worm");
        let mut p = posture(model, 0.0);
        p.motion = 0.0;
        for cover in [Some([0.4, 0.2, 0.1]), None] {
            for _ in 0..60 {
                let _ = p.burrow.advance(cover, 1.0 / 60.0);
                let mut previous = None;
                for plate in &model.parts {
                    let (rotation, translation) = ring(plate, &p);
                    let centre = plate.pivot + translation;
                    if let Some(last) = previous {
                        // At most one model voxel of separation error at a hinge.
                        assert!((centre.distance(last) - burrow::SPACING).abs() < 1.0);
                    }
                    if p.burrow.concealed() {
                        assert!(centre.y + burrow::HEAD_RADIUS < 0.0);
                    }
                    assert!(rotation.is_normalized());
                    previous = Some(centre);
                }
            }
            assert_eq!(p.burrow.concealed(), cover.is_some());
        }
    }

    #[test]
    fn gait_follows_local_gravity_and_compresses_at_mid_stance() {
        let earth = Gait::at_speed(1.0, 9.806_65, 0.5);
        let moon = Gait::at_speed(1.0, 1.62, 0.5);
        for gait in [earth, moon] {
            assert!(gait.weight_transfer(0.0) > gait.weight_transfer(0.25));
        }
        assert!(moon.weight_transfer(0.0) > earth.weight_transfer(0.0));
    }

    #[test]
    fn supporting_paw_remains_stationary_as_the_hips_advance() {
        let mut renderer = CreatureDynamicRenderer::new();
        for name in ["wolf", "boar", "ice_bear"] {
            let model = renderer.model_for_species(name);
            let leg = &model.legs[0];
            let pad = |phase| {
                let mut root = DynamicBodyTransform::default().with_scale(model.voxel_scale);
                root.position_m[2] = f64::from(phase * model.stride * model.voxel_scale);
                let [_, lower] = leg.pose(root, &posture(model, phase));
                lower.position_m[2]
                    + f64::from((Quat::from_array(lower.rotation) * leg.paw).z * model.voxel_scale)
            };
            for i in 1_u8..=32 {
                assert!((pad(f32::from(i) / 64.0) - pad(0.0)).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn watchful_and_hungry_postures_move_the_head_independently() {
        let mut renderer = CreatureDynamicRenderer::new();
        for species in ["wolf", "boar", "ice_bear"] {
            let model = renderer.model_for_species(species);
            let mut p = posture(model, 0.0);
            p.motion = 0.0;
            p.needs.hunger = 1.0;
            let root = DynamicBodyTransform::default().with_scale(model.voxel_scale);
            let direction = |p: &Posture| {
                Quat::from_array(model.parts[1].transform(root, p).rotation) * Vec3::Z
            };
            let low = direction(&p);
            let paw = model.legs[0].pose(root, &p);
            p.needs.fear = 1.0;
            let high = direction(&p);
            assert!(high.y > low.y + 0.4);
            assert_eq!(model.legs[0].pose(root, &p), paw);
            let torso = model.parts[0].transform(root, &p);
            let tail = model.parts[2].transform(root, &p);
            p.breath += 1.5;
            assert_ne!(torso, model.parts[0].transform(root, &p));
            assert_ne!(tail, model.parts[2].transform(root, &p));
        }
    }

    #[test]
    fn actor_identity_and_distance_drive_pose_across_frame_rates() {
        let mut renderer = CreatureDynamicRenderer::new();
        let model = renderer.model_for_species("wolf");
        let snap = CreatureRenderSnapshot {
            id: 17,
            cover_albedo: None,
            species_name: "wolf".into(),
            facing: Direction::PosZ,
            position: WorldPos {
                x: 0,
                y: 5000,
                z: 0,
            },
            needs: CreatureNeeds::default(),
        };
        let initial = |snap: &CreatureRenderSnapshot| {
            VisualCreatureState::new(snap, DVec3::ZERO, Quat::IDENTITY, model)
        };
        let mut other = snap.clone();
        other.id += 1;
        assert_ne!(initial(&snap).variation, initial(&other).variation);
        let goal = |position| Goal {
            position,
            rotation: Quat::IDENTITY,
            up: Vec3::Y,
            normal: DVec3::Y,
        };
        let frame = |dt| Frame {
            dt,
            gravity_m_s2: 9.806_65,
            water_m: 0.0,
            solid: |_: [i64; 3]| false,
        };
        let walk = |hz: u16| {
            let mut state = initial(&snap);
            for _ in 0..hz {
                let _ = state.advance(&snap, goal(DVec3::Z), model, &frame(1.0 / f32::from(hz)));
            }
            state
        };
        let slow = walk(30);
        let mut fast = walk(120);
        assert_eq!(slow.variation, fast.variation);
        assert!((slow.walk_phase - fast.walk_phase).abs() < 1e-5);
        assert!(slow.pos_m.distance(fast.pos_m) < 1e-6);
        assert!(slow.motion < 0.02 && fast.motion < 0.02);
        let breath = fast.breath;
        let _ = fast.advance(&snap, goal(DVec3::Z), model, &frame(0.0));
        assert_eq!(fast.breath.to_bits(), breath.to_bits());
        let destination = DVec3::X * 50.0;
        let (_, stopped) = fast.advance(&snap, goal(destination), model, &frame(1.0 / 60.0));
        assert_eq!(fast.pos_m, destination);
        assert_eq!(fast.lead_m, destination);
        assert_eq!(stopped.motion.to_bits(), 0_f32.to_bits());
        let _ = fast.advance(&snap, goal(destination), model, &frame(1.0 / 60.0));
        assert_eq!(fast.pos_m, destination);
        for dir in Direction::all() {
            let vector = |d: Direction| {
                let (x, y, z) = d.offset();
                glam::IVec3::new(x, y, z).as_vec3()
            };
            let up = vector(dir);
            let q = surface_rotation(up, vector(dir.surface_direction(Direction::PosZ)));
            assert!((q * Vec3::Y).distance(up) < 1e-5);
        }
    }
}
