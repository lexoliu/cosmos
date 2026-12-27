//! Creature perception, homeostatic needs, and target-armour melee mitigation.
//!
//! Covers S64/3D DDA FOV sight rays, `sound_absorption`-attenuated hearing, wind/rain-modulated
//! scent trails, photophobia light estimation, thermal comfort, and survival needs (`specs/04b`).

use std::collections::VecDeque;

use bitcode::{Decode, Encode};
use cosmos_core::coord::WorldPos;
use cosmos_core::creature::CreatureSenses;
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_voxel::VoxelWorld;
use glam::{DVec3, Vec3};
use serde::{Deserialize, Serialize};

use crate::fauna::pathfinding::PlanetaryFrame;

/// Minimum perceived acoustic signal intensity required to detect a sound event.
pub const HEARING_AUDIBILITY_THRESHOLD: f32 = 0.08;

/// Maximum number of retained scent samples per tracked emitter.
pub const MAX_SCENT_SAMPLES_PER_SOURCE: usize = 64;

/// Maximum distance (in metres) scanned radially upward when estimating sky illumination.
const SKY_LIGHT_RAY_MAX_STEPS: i64 = 32;

/// Local search radius (in metres) for nearby emissive voxels (torches, campfires, lava).
const EMISSIVE_SCAN_RADIUS: i64 = 6;

/// Result of an FOV + multi-ray voxel sight check.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SightResult {
    /// `true` if the target is within range, inside the FOV cone, and at least one ray hits.
    pub visible: bool,
    /// `true` if the target lies within `sight_fov` around the creature's facing direction.
    pub in_fov: bool,
    /// Fraction of cast rays (centre + jittered offsets) that reached the target unobstructed.
    pub visibility_fraction: f32,
    /// Euclidean distance from observer head to target in metres.
    pub distance_m: f32,
    /// First solid blocking voxel encountered on the centre ray, if occluded.
    pub obstructed_at: Option<WorldPos>,
}

/// Converts a `sight_fov` field into its half-angle in radians.
///
/// Values greater than `TAU` (such as `110.0` in `assets/creatures.toml`) are interpreted as
/// degrees; values in `0..=TAU` are interpreted as radians (`specs/04b` SI unit).
#[must_use]
pub fn sight_fov_half_angle_rad(sight_fov: f32) -> f32 {
    if sight_fov <= 0.0 {
        return 0.0;
    }
    if sight_fov > std::f32::consts::TAU {
        (sight_fov.clamp(0.0, 360.0) * 0.5).to_radians()
    } else {
        sight_fov.clamp(0.0, std::f32::consts::TAU) * 0.5
    }
}

/// An eye in the local voxel grid, including its displacement from the voxel centre.
#[derive(Clone, Copy, Debug)]
pub(super) struct EyePoint {
    pub voxel: WorldPos,
    pub offset: Vec3,
}

impl EyePoint {
    pub const fn centre(voxel: WorldPos) -> Self {
        Self {
            voxel,
            offset: Vec3::ZERO,
        }
    }

    pub fn from_pose(pose: cosmos_core::actor::ActorPose, frame: &PlanetaryFrame) -> Self {
        let up = frame.radial_up_direction(pose.position);
        let (x, y, z) = up.offset();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "whole metres above the foot voxel"
        )]
        let height = pose.eye_height.floor() as i64;
        Self {
            voxel: up.surface_offset(pose.position, 0, height, 0),
            offset: glam::IVec3::new(x, y, z).as_vec3() * (pose.eye_height.fract() - 0.5),
        }
    }
}

/// Evaluates whether a creature at `observer_head` facing `facing` can see `target_pos` using
/// effective range, FOV cone gating, and CPU 3D DDA voxel ray casting (centre + 4 jittered rays).
#[must_use]
pub fn evaluate_sight(
    observer_head: WorldPos,
    facing: Vec3,
    target_pos: WorldPos,
    senses: &CreatureSenses,
    perception_multiplier: f32,
    world: &VoxelWorld,
    materials: &MaterialRegistry,
) -> SightResult {
    evaluate_sight_from(
        EyePoint::centre(observer_head),
        facing,
        target_pos,
        senses,
        perception_multiplier,
        world,
        materials,
    )
}

pub(super) fn evaluate_sight_from(
    eye: EyePoint,
    facing: Vec3,
    target_pos: WorldPos,
    senses: &CreatureSenses,
    perception_multiplier: f32,
    world: &VoxelWorld,
    materials: &MaterialRegistry,
) -> SightResult {
    let observer_head = eye.voxel;
    let effective_range = (senses.sight_range * perception_multiplier.clamp(0.0, 1.0)).max(0.0);
    #[allow(clippy::cast_precision_loss)]
    let delta = Vec3::new(
        (target_pos.x - observer_head.x) as f32,
        (target_pos.y - observer_head.y) as f32,
        (target_pos.z - observer_head.z) as f32,
    ) - eye.offset;
    let distance_m = delta.length();

    if effective_range <= 0.0 || distance_m > effective_range {
        return SightResult {
            visible: false,
            in_fov: false,
            visibility_fraction: 0.0,
            distance_m,
            obstructed_at: None,
        };
    }

    if distance_m < 1e-4 {
        return SightResult {
            visible: true,
            in_fov: true,
            visibility_fraction: 1.0,
            distance_m: 0.0,
            obstructed_at: None,
        };
    }

    let facing_norm = facing.normalize_or_zero();
    let dir_norm = delta / distance_m;
    let half_fov = sight_fov_half_angle_rad(senses.sight_fov);
    let in_fov = if facing_norm.length_squared() < 1e-4 {
        true
    } else {
        facing_norm.dot(dir_norm) >= half_fov.cos() - 1e-4
    };

    if !in_fov {
        return SightResult {
            visible: false,
            in_fov: false,
            visibility_fraction: 0.0,
            distance_m,
            obstructed_at: None,
        };
    }

    #[allow(clippy::cast_precision_loss)]
    let origin = DVec3::new(
        observer_head.x as f64 + 0.5,
        observer_head.y as f64 + 0.5,
        observer_head.z as f64 + 0.5,
    ) + eye.offset.as_dvec3();
    #[allow(clippy::cast_precision_loss)]
    let target_center = DVec3::new(
        target_pos.x as f64 + 0.5,
        target_pos.y as f64 + 0.5,
        target_pos.z as f64 + 0.5,
    );

    // Sample a 0.4 m target disc perpendicular to the sightline on every hemisphere.
    let (right, up) = dir_norm.as_dvec3().normalize().any_orthonormal_pair();
    let offsets = [DVec3::ZERO, right * 0.4, right * -0.4, up * 0.4, up * -0.4];

    let mut clear_rays = 0_u32;
    let mut centre_obstruction = None;

    for (idx, offset) in offsets.into_iter().enumerate() {
        let hit = raycast_first_opaque_voxel(
            origin,
            target_center + offset,
            observer_head,
            target_pos,
            world,
            materials,
        );
        if hit.is_none() {
            clear_rays += 1;
        } else if idx == 0 {
            centre_obstruction = hit;
        }
    }

    #[allow(clippy::cast_precision_loss)]
    let visibility_fraction = clear_rays as f32 / offsets.len() as f32;

    SightResult {
        visible: clear_rays > 0,
        in_fov: true,
        visibility_fraction,
        distance_m,
        obstructed_at: centre_obstruction,
    }
}

/// 3D Amanatides-Woo DDA voxel traversal returning the first opaque solid voxel between
/// `start` and `end`, ignoring the exact `start_voxel` and `target_voxel`.
fn raycast_first_opaque_voxel(
    start: DVec3,
    end: DVec3,
    start_voxel: WorldPos,
    target_voxel: WorldPos,
    world: &VoxelWorld,
    materials: &MaterialRegistry,
) -> Option<WorldPos> {
    let dir = end - start;
    let total_dist = dir.length();
    if total_dist <= 1e-6 {
        return None;
    }
    let ray_dir = dir / total_dist;

    #[allow(clippy::cast_possible_truncation)]
    let mut vx = start.x.floor() as i64;
    #[allow(clippy::cast_possible_truncation)]
    let mut vy = start.y.floor() as i64;
    #[allow(clippy::cast_possible_truncation)]
    let mut vz = start.z.floor() as i64;

    let (step_x, mut t_max_x, t_delta_x) = dda_axis(start.x, ray_dir.x, vx);
    let (step_y, mut t_max_y, t_delta_y) = dda_axis(start.y, ray_dir.y, vy);
    let (step_z, mut t_max_z, t_delta_z) = dda_axis(start.z, ray_dir.z, vz);

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let max_steps = (total_dist.ceil() as usize)
        .saturating_mul(3)
        .saturating_add(4);
    for _ in 0..max_steps {
        let cur = WorldPos {
            x: vx,
            y: vy,
            z: vz,
        };
        if cur == target_voxel {
            return None;
        }
        if cur != start_voxel {
            let v = world.get_voxel(cur);
            if v.material != 0
                && materials
                    .get(v.material)
                    .is_some_and(|m| m.optical.opacity >= 0.5)
            {
                return Some(cur);
            }
        }

        let next_t = t_max_x.min(t_max_y).min(t_max_z);
        if next_t > total_dist {
            break;
        }
        if t_max_x <= t_max_y && t_max_x <= t_max_z {
            vx += step_x;
            t_max_x += t_delta_x;
        } else if t_max_y <= t_max_z {
            vy += step_y;
            t_max_y += t_delta_y;
        } else {
            vz += step_z;
            t_max_z += t_delta_z;
        }
    }

    None
}

fn dda_axis(origin: f64, dir: f64, voxel: i64) -> (i64, f64, f64) {
    #[allow(clippy::cast_precision_loss)]
    let vf = voxel as f64;
    if dir > 1e-9 {
        let next_boundary = vf + 1.0;
        (1, (next_boundary - origin) / dir, 1.0 / dir)
    } else if dir < -1e-9 {
        (-1, (vf - origin) / dir, -1.0 / dir)
    } else {
        (0, f64::INFINITY, f64::INFINITY)
    }
}

/// Classification of sound events heard by creatures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub enum SoundEventKind {
    /// Player or creature footsteps.
    Footstep,
    /// Block breaking / mining impact.
    BlockBreak,
    /// Explosion or firearm detonation.
    Explosion,
    /// Creature vocalization (growl, howl, alarm call).
    Vocalization,
    /// Subsurface burrowing vibration.
    BurrowVibration,
}

/// World-space acoustic stimulus evaluated by creature hearing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoundEvent {
    /// Origin voxel of the sound source.
    pub origin: WorldPos,
    /// Maximum unattenuated propagation range in metres.
    pub base_range_m: f32,
    /// Source loudness multiplier (`1.0` = standard footstep, `> 1.0` = loud impact/explosion).
    pub intensity: f32,
    /// Identifier of the emitting entity (player or creature id).
    pub source_id: u64,
    /// Sound category.
    pub kind: SoundEventKind,
}

/// Result of evaluating acoustic perception with intervening wall `sound_absorption`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HearingResult {
    /// `true` if perceived intensity meets or exceeds [`HEARING_AUDIBILITY_THRESHOLD`].
    pub heard: bool,
    /// Perceived intensity after distance falloff and solid-voxel acoustic attenuation (`0..=1+`).
    pub perceived_intensity: f32,
    /// Multiplicative acoustic transmittance through intervening solid voxels (`0.0..=1.0`).
    pub wall_transmittance: f32,
    /// Number of solid voxels intersected between source and listener.
    pub solid_voxels_crossed: usize,
    /// Euclidean distance in metres.
    pub distance_m: f32,
}

/// Evaluates whether a creature at `listener_head` hears `event`, attenuating signal through
/// every intervening solid voxel using [`cosmos_core::material::MaterialDef::sound_absorption`].
#[must_use]
pub fn evaluate_hearing(
    listener_head: WorldPos,
    event: &SoundEvent,
    senses: &CreatureSenses,
    perception_multiplier: f32,
    world: &VoxelWorld,
    materials: &MaterialRegistry,
) -> HearingResult {
    let creature_range = (senses.hearing_range * perception_multiplier.clamp(0.0, 1.0)).max(0.0);
    let effective_range = if event.base_range_m > 0.0 {
        creature_range.min(event.base_range_m)
    } else {
        creature_range
    };

    #[allow(clippy::cast_precision_loss)]
    let dx = (event.origin.x - listener_head.x) as f32;
    #[allow(clippy::cast_precision_loss)]
    let dy = (event.origin.y - listener_head.y) as f32;
    #[allow(clippy::cast_precision_loss)]
    let dz = (event.origin.z - listener_head.z) as f32;
    let distance_m = dz.mul_add(dz, dy.mul_add(dy, dx * dx)).sqrt();

    if effective_range <= 0.0 || distance_m > effective_range {
        return HearingResult {
            heard: false,
            perceived_intensity: 0.0,
            wall_transmittance: 1.0,
            solid_voxels_crossed: 0,
            distance_m,
        };
    }

    let (wall_transmittance, solid_voxels_crossed) =
        compute_acoustic_wall_transmittance(listener_head, event.origin, world, materials);

    let distance_falloff = (1.0 - distance_m / effective_range).clamp(0.0, 1.0);
    let perceived_intensity = distance_falloff * event.intensity.max(0.0) * wall_transmittance;

    HearingResult {
        heard: perceived_intensity >= HEARING_AUDIBILITY_THRESHOLD,
        perceived_intensity,
        wall_transmittance,
        solid_voxels_crossed,
        distance_m,
    }
}

/// Traces a 3D DDA line from `a` to `b` and returns `(transmittance, solid_voxels_crossed)`
/// using each solid voxel's mean `sound_absorption`.
#[must_use]
pub fn compute_acoustic_wall_transmittance(
    a: WorldPos,
    b: WorldPos,
    world: &VoxelWorld,
    materials: &MaterialRegistry,
) -> (f32, usize) {
    if a == b {
        return (1.0, 0);
    }
    #[allow(clippy::cast_precision_loss)]
    let start = DVec3::new(a.x as f64 + 0.5, a.y as f64 + 0.5, a.z as f64 + 0.5);
    #[allow(clippy::cast_precision_loss)]
    let end = DVec3::new(b.x as f64 + 0.5, b.y as f64 + 0.5, b.z as f64 + 0.5);
    let delta = end - start;
    let total_dist = delta.length();
    if total_dist <= 1e-6 {
        return (1.0, 0);
    }
    let dir = delta / total_dist;

    #[allow(clippy::cast_possible_truncation)]
    let mut vx = start.x.floor() as i64;
    #[allow(clippy::cast_possible_truncation)]
    let mut vy = start.y.floor() as i64;
    #[allow(clippy::cast_possible_truncation)]
    let mut vz = start.z.floor() as i64;

    let (step_x, mut t_max_x, t_delta_x) = dda_axis(start.x, dir.x, vx);
    let (step_y, mut t_max_y, t_delta_y) = dda_axis(start.y, dir.y, vy);
    let (step_z, mut t_max_z, t_delta_z) = dda_axis(start.z, dir.z, vz);

    let mut transmittance = 1.0_f32;
    let mut solids = 0_usize;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let max_steps = (total_dist.ceil() as usize)
        .saturating_mul(3)
        .saturating_add(4);

    for _ in 0..max_steps {
        let cur = WorldPos {
            x: vx,
            y: vy,
            z: vz,
        };
        if cur == b {
            break;
        }
        if cur != a {
            let v = world.get_voxel(cur);
            if v.material != 0
                && let Some(mdef) = materials.get(v.material)
                && mdef.phase_at_293k == Phase::Solid
            {
                solids += 1;
                let mean_abs = (mdef.sound_absorption[0]
                    + mdef.sound_absorption[1]
                    + mdef.sound_absorption[2])
                    / 3.0;
                // Solid barrier transmission loss plus material-specific acoustic absorption.
                let loss = mean_abs.clamp(0.0, 1.0).mul_add(1.2, 0.35).clamp(0.0, 0.95);
                transmittance *= 1.0 - loss;
            }
        }

        let next_t = t_max_x.min(t_max_y).min(t_max_z);
        if next_t > total_dist {
            break;
        }
        if t_max_x <= t_max_y && t_max_x <= t_max_z {
            vx += step_x;
            t_max_x += t_delta_x;
        } else if t_max_y <= t_max_z {
            vy += step_y;
            t_max_y += t_delta_y;
        } else {
            vz += step_z;
            t_max_z += t_delta_z;
        }
    }

    (transmittance.clamp(0.0, 1.0), solids)
}

/// Single decaying point in a target's scent trail.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct ScentSample {
    /// World voxel where the scent was deposited.
    pub pos: WorldPos,
    /// Remaining scent strength (`0.0..=1.0`).
    pub strength: f32,
    /// Authoritative tick when deposited.
    pub created_tick: u64,
    /// Entity ID (player or prey) that left the scent.
    pub source_id: u64,
}

/// Atmospheric conditions affecting scent trail decay and wind-biased smell range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScentEnvironment {
    /// Wind velocity vector in `m/s`.
    pub wind_velocity_mps: Vec3,
    /// Precipitation intensity in `0.0..=1.0` (`0.0` = dry, `1.0` = heavy rain).
    pub rain_intensity: f32,
}

impl Default for ScentEnvironment {
    fn default() -> Self {
        Self {
            wind_velocity_mps: Vec3::ZERO,
            rain_intensity: 0.0,
        }
    }
}

/// Sparse decaying scent trail store (`VecDeque<ScentSample>`).
#[derive(Debug, Default, Clone)]
pub struct ScentTrailStore {
    samples: VecDeque<ScentSample>,
    max_samples: usize,
}

impl ScentTrailStore {
    /// Creates an empty scent trail store.
    #[must_use]
    pub fn new(max_samples: usize) -> Self {
        Self {
            samples: VecDeque::new(),
            max_samples: max_samples.max(1),
        }
    }

    /// Deposits a fresh scent marker at `pos` for `source_id`.
    pub fn deposit(&mut self, source_id: u64, pos: WorldPos, tick: u64) {
        if self.samples.len() >= self.max_samples {
            self.samples.pop_front();
        }
        self.samples.push_back(ScentSample {
            pos,
            strength: 1.0,
            created_tick: tick,
            source_id,
        });
    }

    /// Advances scent decay by one tick; rain accelerates decay proportionally (`specs/04b`).
    pub fn step_decay(&mut self, base_decay_per_tick: f32, env: ScentEnvironment) {
        let rain_multiplier = env.rain_intensity.clamp(0.0, 1.0).mul_add(4.0, 1.0);
        let delta = base_decay_per_tick.max(0.0) * rain_multiplier;
        for sample in &mut self.samples {
            sample.strength = (sample.strength - delta).max(0.0);
        }
        while self.samples.front().is_some_and(|s| s.strength <= 1e-4) {
            self.samples.pop_front();
        }
        self.samples.retain(|s| s.strength > 1e-4);
    }

    /// Returns read-only view of active scent samples.
    #[must_use]
    pub const fn samples(&self) -> &VecDeque<ScentSample> {
        &self.samples
    }
}

/// Result of evaluating olfactory detection along active scent trails.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmellResult {
    /// `true` if any active scent sample is detected within wind-biased range.
    pub detected: bool,
    /// Strongest detected scent sample, if any.
    pub strongest_sample: Option<ScentSample>,
    /// Effective scent strength at the creature's position.
    pub perceived_strength: f32,
}

/// Evaluates smell detection against `trails`, applying wind directional bias (downwind extends
/// smell range; upwind contracts it).
#[must_use]
pub fn evaluate_smell(
    creature_head: WorldPos,
    senses: &CreatureSenses,
    perception_multiplier: f32,
    trails: &ScentTrailStore,
    env: ScentEnvironment,
) -> SmellResult {
    let base_range = (senses.smell_range * perception_multiplier.clamp(0.0, 1.0)).max(0.0);
    if base_range <= 0.0 || trails.samples.is_empty() {
        return SmellResult {
            detected: false,
            strongest_sample: None,
            perceived_strength: 0.0,
        };
    }

    let wind_speed = env.wind_velocity_mps.length();
    let wind_dir = if wind_speed > 1e-4 {
        env.wind_velocity_mps / wind_speed
    } else {
        Vec3::ZERO
    };
    let wind_strength = (wind_speed / 15.0).clamp(0.0, 1.0);

    let mut best_sample = None;
    let mut best_score = 0.0_f32;

    for &sample in &trails.samples {
        #[allow(clippy::cast_precision_loss)]
        let from_scent_to_creature = Vec3::new(
            (creature_head.x - sample.pos.x) as f32,
            (creature_head.y - sample.pos.y) as f32,
            (creature_head.z - sample.pos.z) as f32,
        );
        let dist = from_scent_to_creature.length();

        // Downwind (wind blowing from scent -> creature) boosts effective range up to 1.6x;
        // upwind reduces it down to 0.4x.
        let wind_alignment = if dist > 1e-4 && wind_strength > 0.0 {
            wind_dir.dot(from_scent_to_creature / dist)
        } else {
            0.0
        };
        let wind_factor = (0.6 * wind_strength)
            .mul_add(wind_alignment, 1.0)
            .clamp(0.4, 1.6);
        let effective_range = base_range * wind_factor * sample.strength.clamp(0.0, 1.0);

        if dist <= effective_range && effective_range > 1e-4 {
            let score = sample.strength * (1.0 - dist / effective_range).max(0.01);
            if score > best_score {
                best_score = score;
                best_sample = Some(sample);
            }
        }
    }

    SmellResult {
        detected: best_sample.is_some(),
        strongest_sample: best_sample,
        perceived_strength: best_score,
    }
}

/// Estimates light level in `0.0..=1.0` at `pos` via radial `+r_hat` sky transmittance ray
/// plus nearby emissive voxel radiance (`specs/04b`).
#[must_use]
pub fn estimate_light_level(
    pos: WorldPos,
    ambient_sky_light: f32,
    world: &VoxelWorld,
    materials: &MaterialRegistry,
    frame: &PlanetaryFrame,
) -> f32 {
    let up = frame.radial_up_direction(pos);
    let (ux, uy, uz) = up.offset();
    let mut transmittance = 1.0_f32;
    let mut cur = pos;
    for _ in 0..SKY_LIGHT_RAY_MAX_STEPS {
        cur = WorldPos {
            x: cur.x + i64::from(ux),
            y: cur.y + i64::from(uy),
            z: cur.z + i64::from(uz),
        };
        let v = world.get_voxel(cur);
        if v.material != 0
            && let Some(mdef) = materials.get(v.material)
        {
            transmittance *= (1.0 - mdef.optical.opacity.clamp(0.0, 1.0)).max(0.0);
            if transmittance <= 0.01 {
                transmittance = 0.0;
                break;
            }
        }
    }
    let sky_light = ambient_sky_light.clamp(0.0, 1.0) * transmittance;

    // Scan local neighborhood for emissive voxels (torches, campfires, magma, bioluminescence).
    let mut emissive_light = 0.0_f32;
    for dz in -EMISSIVE_SCAN_RADIUS..=EMISSIVE_SCAN_RADIUS {
        for dy in -EMISSIVE_SCAN_RADIUS..=EMISSIVE_SCAN_RADIUS {
            for dx in -EMISSIVE_SCAN_RADIUS..=EMISSIVE_SCAN_RADIUS {
                let sample_pos = WorldPos {
                    x: pos.x + dx,
                    y: pos.y + dy,
                    z: pos.z + dz,
                };
                let v = world.get_voxel(sample_pos);
                if v.material != 0
                    && let Some(mdef) = materials.get(v.material)
                    && mdef.optical.emission > 0.0
                {
                    #[allow(clippy::cast_precision_loss)]
                    let dist_sq = (dx * dx + dy * dy + dz * dz) as f32;
                    let contrib = mdef.optical.emission / dist_sq.mul_add(0.5, 1.0);
                    if contrib > emissive_light {
                        emissive_light = contrib;
                    }
                }
            }
        }
    }

    (sky_light + emissive_light).clamp(0.0, 1.0)
}

/// Evaluates whether a photophobic creature is repelled by illumination at `pos`.
#[must_use]
pub fn is_photophobic_discomfort(light_level: f32, senses: &CreatureSenses) -> bool {
    let sens = senses.light_sensitivity.clamp(0.0, 1.0);
    if sens <= 0.05 {
        return false;
    }
    let tolerance_threshold = sens.mul_add(-0.85, 1.0).clamp(0.05, 1.0);
    light_level > tolerance_threshold
}

/// Thermal comfort classification in SI kelvin against `CreatureSenses::temperature_preference`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ThermalComfort {
    /// Temperature is inside `[min_k, max_k]`.
    InRange {
        /// Local voxel temperature in kelvin.
        temperature_k: f32,
    },
    /// Temperature is below the creature's preferred minimum.
    TooCold {
        /// Local voxel temperature in kelvin.
        temperature_k: f32,
        /// Kelvin below minimum preference.
        deficit_k: f32,
    },
    /// Temperature is above the creature's preferred maximum.
    TooHot {
        /// Local voxel temperature in kelvin.
        temperature_k: f32,
        /// Kelvin above maximum preference.
        excess_k: f32,
    },
}

/// Evaluates thermal comfort at `pos` using SI kelvin voxel temperatures.
#[must_use]
pub fn evaluate_thermal_comfort(
    pos: WorldPos,
    senses: &CreatureSenses,
    world: &VoxelWorld,
) -> ThermalComfort {
    let temp_k = world.get_voxel(pos).temperature_kelvin();
    let min_k = senses.temperature_preference[0].min(senses.temperature_preference[1]);
    let max_k = senses.temperature_preference[0].max(senses.temperature_preference[1]);
    if temp_k < min_k {
        ThermalComfort::TooCold {
            temperature_k: temp_k,
            deficit_k: min_k - temp_k,
        }
    } else if temp_k > max_k {
        ThermalComfort::TooHot {
            temperature_k: temp_k,
            excess_k: temp_k - max_k,
        }
    } else {
        ThermalComfort::InRange {
            temperature_k: temp_k,
        }
    }
}

/// Homeostatic survival needs driving emergent food-chain AI (`specs/04b`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct CreatureNeeds {
    /// `0.0` = satiated, `1.0` = starving.
    pub hunger: f32,
    /// `0.0` = hydrated, `1.0` = dehydrated.
    pub thirst: f32,
    /// `0.0` = calm, `1.0` = panicked.
    pub fear: f32,
    /// `0.0` = rested, `1.0` = exhausted.
    pub fatigue: f32,
}

impl Default for CreatureNeeds {
    fn default() -> Self {
        Self {
            hunger: 0.2,
            thirst: 0.2,
            fear: 0.0,
            fatigue: 0.1,
        }
    }
}

/// Per-tick species need evolution rates (at 20 Hz, `dt = 0.05 s`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeedsDecayRates {
    /// Hunger increase per second.
    pub hunger_per_sec: f32,
    /// Thirst increase per second.
    pub thirst_per_sec: f32,
    /// Natural fear calm-down per second when unthreatened.
    pub fear_recovery_per_sec: f32,
    /// Fatigue increase per second while active.
    pub fatigue_per_sec: f32,
}

impl Default for NeedsDecayRates {
    fn default() -> Self {
        Self {
            hunger_per_sec: 0.002,
            thirst_per_sec: 0.0025,
            fear_recovery_per_sec: 0.05,
            fatigue_per_sec: 0.0015,
        }
    }
}

impl CreatureNeeds {
    /// Advances needs deterministically over `dt_seconds`.
    pub fn step(&mut self, rates: NeedsDecayRates, dt_seconds: f32, threat_detected: bool) {
        let dt = dt_seconds.max(0.0);
        self.hunger = rates
            .hunger_per_sec
            .mul_add(dt, self.hunger)
            .clamp(0.0, 1.0);
        self.thirst = rates
            .thirst_per_sec
            .mul_add(dt, self.thirst)
            .clamp(0.0, 1.0);
        self.fatigue = rates
            .fatigue_per_sec
            .mul_add(dt, self.fatigue)
            .clamp(0.0, 1.0);
        if threat_detected {
            self.fear = 0.25_f32.mul_add(dt, self.fear).clamp(0.0, 1.0);
        } else {
            self.fear = (-rates.fear_recovery_per_sec)
                .mul_add(dt, self.fear)
                .clamp(0.0, 1.0);
        }
    }

    /// Reduces hunger when consuming vegetation (herbivore) or killed prey (carnivore).
    pub fn feed(&mut self, nutrition: f32) {
        self.hunger = (self.hunger - nutrition.max(0.0)).clamp(0.0, 1.0);
    }

    /// Reduces thirst when drinking liquid water.
    pub fn hydrate(&mut self, amount: f32) {
        self.thirst = (self.thirst - amount.max(0.0)).clamp(0.0, 1.0);
    }

    /// Reduces fatigue when resting or sleeping.
    pub fn rest(&mut self, amount: f32) {
        self.fatigue = (self.fatigue - amount.max(0.0)).clamp(0.0, 1.0);
    }
}

/// Computes melee damage mitigated strictly against the **target's** armour (never the
/// attacker's own armour), scaled by the attacker's surviving attack body-part capability.
///
/// Target armour is clamped to `[0.0, 0.9]` so heavy armour reduces incoming damage by at most
/// 90% without producing negative or zero-bypass anomalies.
#[must_use]
pub fn compute_melee_damage(
    base_damage: f32,
    attacker_attack_multiplier: f32,
    target_armor: f32,
) -> f32 {
    let raw = base_damage.max(0.0) * attacker_attack_multiplier.clamp(0.0, 2.0);
    let mitigation = 1.0 - target_armor.clamp(0.0, 0.9);
    (raw * mitigation).max(0.0)
}

/// Computes ranged attack damage mitigated against the **target's** armour.
#[must_use]
pub fn compute_ranged_damage(
    base_damage: f32,
    attacker_attack_multiplier: f32,
    target_armor: f32,
) -> f32 {
    compute_melee_damage(base_damage, attacker_attack_multiplier, target_armor)
}
