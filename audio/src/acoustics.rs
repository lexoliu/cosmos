//! S64 hierarchical acoustic voxel index and 3D DDA ray tracer.
//!
//! Mirrors the renderer's 3-level S64 hierarchy (`2x2x2` root -> `4x4x4` branch ->
//! `4x4x4` leaf) while evaluating acoustic material properties (`sound_absorption`,
//! acoustic impedance `rho * c`) and vacuum gaps.

use cosmos_core::coord::{CHUNK_SIZE, CHUNK_SIZE_I64, CHUNK_VOLUME, LocalPos, WorldPos};
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::voxel::MaterialId;
use cosmos_voxel::chunk::ChunkData;
use glam::{DVec3, I64Vec3, Vec3};

use crate::budget::AudioBudgetController;
use crate::voxel_props::{
    AcousticWorldView, STANDARD_AIR_DENSITY_KG_M3, extract_acoustic_materials,
    material_density_kg_m3,
};

const ROOT_AXIS_SPLIT: usize = 2;
const ROOT_CHILDREN: usize = ROOT_AXIS_SPLIT * ROOT_AXIS_SPLIT * ROOT_AXIS_SPLIT;
const LEAF_AXIS: usize = 4;
const LEAF_VOLUME: usize = LEAF_AXIS * LEAF_AXIS * LEAF_AXIS;
const MIXED_LEAF_WORDS: usize = LEAF_VOLUME / 4;
const UNIFORM_LEAF_FLAG: u64 = 1u64 << 63;
const HEADER_ROOT_MASK_BITS: u32 = 8;
const HEADER_BRANCH_COUNT_BITS: u32 = 24;
const HEADER_LEAF_COUNT_BITS: u32 = 24;
const HEADER_BRANCH_COUNT_SHIFT: u32 = HEADER_ROOT_MASK_BITS;
const HEADER_LEAF_COUNT_SHIFT: u32 = HEADER_BRANCH_COUNT_SHIFT + HEADER_BRANCH_COUNT_BITS;
const HEADER_ROOT_MASK_MASK: u64 = (1u64 << HEADER_ROOT_MASK_BITS) - 1;
const HEADER_BRANCH_COUNT_MASK: u64 = (1u64 << HEADER_BRANCH_COUNT_BITS) - 1;
const HEADER_LEAF_COUNT_MASK: u64 = (1u64 << HEADER_LEAF_COUNT_BITS) - 1;
const ROOT_CHILD_AXIS: usize = 16;
const ROOT_CHILD_LEAF_AXIS: usize = ROOT_CHILD_AXIS / LEAF_AXIS;

/// Standard air acoustic impedance (`1.225 kg/m^3 * 343 m/s`).
const AIR_IMPEDANCE: f32 = STANDARD_AIR_DENSITY_KG_M3 * 343.0;

/// Frequency band scaling factors `[low, mid, high]` for internal wall attenuation.
const BAND_ATTENUATION_SCALE: [f32; 3] = [0.55, 1.0, 2.25];

/// Maximum ray length in metres for acoustic occlusion and early reflections.
pub const MAX_ACOUSTIC_RAY_DISTANCE_M: f64 = 128.0;

/// Compressed 3-level S64 acoustic voxel hierarchy for a single `32x32x32` chunk.
///
/// Material ID `0` denotes non-occluding gas/vacuum; non-zero IDs identify
/// solid or liquid acoustic barriers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcousticS64 {
    data: Box<[u64]>,
}

impl AcousticS64 {
    /// Creates an `AcousticS64` from packed S64 words.
    #[must_use]
    pub const fn new(data: Box<[u64]>) -> Self {
        Self { data }
    }

    /// Returns true if the entire chunk contains no solid/liquid acoustic barriers.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data
            .first()
            .is_none_or(|&h| (h & HEADER_ROOT_MASK_MASK) == 0)
    }

    /// Returns true if the `16x16x16` octant containing `local` is empty.
    #[must_use]
    pub fn is_root_empty(&self, local: LocalPos) -> bool {
        let layout = S64Layout::parse(&self.data);
        let root_index = root_child_index(local);
        (layout.root_mask & (1u8 << root_index)) == 0
    }

    /// Returns true if the `4x4x4` leaf containing `local` is empty.
    #[must_use]
    pub fn is_leaf_empty(&self, local: LocalPos) -> bool {
        let layout = S64Layout::parse(&self.data);
        let root_index = root_child_index(local);
        if (layout.root_mask & (1u8 << root_index)) == 0 {
            return true;
        }
        let branch_rank = rank_bits(u64::from(layout.root_mask), root_index);
        let branch = layout.branch(branch_rank);
        let leaf_index = branch_leaf_index(local);
        (branch.mask & (1u64 << leaf_index)) == 0
    }

    /// Queries the acoustic barrier `MaterialId` at `local` (`0` if open gas/vacuum).
    #[must_use]
    pub fn query(&self, local: LocalPos) -> MaterialId {
        let layout = S64Layout::parse(&self.data);
        let root_index = root_child_index(local);
        if layout.root_mask & (1u8 << root_index) == 0 {
            return 0;
        }

        let branch_rank = rank_bits(u64::from(layout.root_mask), root_index);
        let branch = layout.branch(branch_rank);
        let leaf_index = branch_leaf_index(local);
        if branch.mask & (1u64 << leaf_index) == 0 {
            return 0;
        }

        let leaf_rank = rank_bits(branch.mask, leaf_index);
        layout.leaf_material(branch.leaf_base + leaf_rank, local)
    }

    /// Returns the packed S64 words.
    #[must_use]
    pub const fn words(&self) -> &[u64] {
        &self.data
    }
}

/// Reusable scratch builder for constructing `AcousticS64` trees.
#[derive(Debug, Default)]
pub struct AcousticS64Builder {
    buffer: Vec<u64>,
    branches: Vec<BranchRecord>,
    leaves: Vec<LeafDescriptor>,
    payload: Vec<u64>,
}

impl AcousticS64Builder {
    /// Creates a new builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds an `AcousticS64` directly from a `ChunkData` and `MaterialRegistry`.
    pub fn build_for_chunk(
        &mut self,
        chunk: &ChunkData,
        materials: &MaterialRegistry,
    ) -> AcousticS64 {
        let acoustic_materials = extract_acoustic_materials(chunk, materials);
        self.build_for_chunk_material(&acoustic_materials)
    }

    /// Builds an `AcousticS64` from a pre-extracted `32^3` acoustic material array.
    ///
    /// # Panics
    ///
    /// Panics if branch or payload counts overflow `u64` (unreachable for a 32³ chunk).
    pub fn build_for_chunk_material(
        &mut self,
        material: &[MaterialId; CHUNK_VOLUME],
    ) -> AcousticS64 {
        self.branches.clear();
        self.leaves.clear();
        self.payload.clear();

        let mut root_mask = 0u8;
        for root_index in 0..ROOT_CHILDREN {
            let branch = build_branch(material, root_index);
            if branch.mask == 0 {
                continue;
            }
            root_mask |= 1u8 << root_index;
            self.branches.push(BranchRecord {
                mask: branch.mask,
                leaf_base: self.leaves.len(),
            });
            for leaf in branch.leaves {
                match leaf {
                    LeafBuild::Uniform { material } => {
                        self.leaves.push(LeafDescriptor::Uniform { material });
                    }
                    LeafBuild::Mixed { materials } => {
                        let payload_offset = self.payload.len();
                        self.payload.extend(pack_materials(&materials));
                        self.leaves.push(LeafDescriptor::Mixed { payload_offset });
                    }
                }
            }
        }

        self.buffer.clear();
        self.buffer
            .reserve(1 + self.branches.len() * 2 + self.leaves.len() + self.payload.len());
        self.buffer.push(pack_header(
            root_mask,
            self.branches.len(),
            self.leaves.len(),
        ));
        for branch in &self.branches {
            self.buffer.push(branch.mask);
            self.buffer
                .push(u64::try_from(branch.leaf_base).expect("branch leaf base overflowed u64"));
        }
        for leaf in &self.leaves {
            self.buffer.push(match leaf {
                LeafDescriptor::Uniform { material } => UNIFORM_LEAF_FLAG | u64::from(*material),
                LeafDescriptor::Mixed { payload_offset } => {
                    u64::try_from(*payload_offset).expect("leaf payload offset overflowed u64")
                }
            });
        }
        self.buffer.extend_from_slice(&self.payload);
        AcousticS64::new(self.buffer.clone().into_boxed_slice())
    }
}

/// A single reflected path contributing to early reflections.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EarlyReflection {
    /// Propagation delay in seconds relative to source emission.
    pub delay_seconds: f32,
    /// Linear amplitude gain (`0.0..=1.0`).
    pub gain: f32,
    /// Unit direction vector from listener toward the reflection point.
    pub direction: Vec3,
}

/// Output of multi-ray S64 acoustic tracing for one sound source.
#[derive(Debug, Clone, PartialEq)]
pub struct AcousticTraceResult {
    /// Linear amplitude transmission per frequency band `[low, mid, high]` (`0.0..=1.0`).
    pub band_transmission: [f32; 3],
    /// Scalar combined transmission gain (`0.0..=1.0`).
    pub direct_gain: f32,
    /// Occlusion factor (`0.0` = unobstructed, `1.0` = fully blocked).
    pub occlusion_factor: f32,
    /// Number of solid/liquid voxels traversed along the direct ray.
    pub occluded_voxels: u32,
    /// Effective low-pass cutoff frequency in Hz (`20_000.0` when unobstructed).
    pub low_pass_cutoff_hz: f32,
    /// True if any segment of the direct path crossed vacuum (`P_local == 0`).
    pub blocked_by_vacuum: bool,
    /// Early reflections discovered by reflected rays.
    pub early_reflections: Vec<EarlyReflection>,
    /// Number of rays cast for this trace.
    pub rays_cast: u32,
}

impl Default for AcousticTraceResult {
    fn default() -> Self {
        Self {
            band_transmission: [1.0, 1.0, 1.0],
            direct_gain: 1.0,
            occlusion_factor: 0.0,
            occluded_voxels: 0,
            low_pass_cutoff_hz: 20_000.0,
            blocked_by_vacuum: false,
            early_reflections: Vec::new(),
            rays_cast: 0,
        }
    }
}

/// Parameters for [`AcousticRayTracer::trace_source`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcousticTraceRequest {
    /// World-space emitter origin in SI metres.
    pub source_pos: DVec3,
    /// World-space listener origin in SI metres.
    pub listener_pos: DVec3,
    /// Local medium speed of sound in m/s (`0.0` in vacuum).
    pub sound_speed_mps: f32,
    /// Desired number of rays (1 direct + `N - 1` reflection rays).
    pub requested_rays: u8,
}

/// Multi-ray S64 DDA acoustic ray tracer.
#[derive(Debug, Default)]
pub struct AcousticRayTracer {
    max_distance_m: f64,
    reflection_capture_radius_m: f64,
}

impl AcousticRayTracer {
    /// Creates an acoustic ray tracer with default range and reflection capture radius.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_distance_m: MAX_ACOUSTIC_RAY_DISTANCE_M,
            reflection_capture_radius_m: 6.0,
        }
    }

    /// Traces a direct ray and early-reflection hemisphere rays from `source_pos` to `listener_pos`.
    ///
    /// Consumes rays from `budget` so total per-frame ray work never exceeds the frame budget.
    pub fn trace_source(
        &self,
        world: &impl AcousticWorldView,
        materials: &MaterialRegistry,
        request: AcousticTraceRequest,
        budget: Option<&mut AudioBudgetController>,
    ) -> AcousticTraceResult {
        if request.sound_speed_mps <= 0.0 {
            return AcousticTraceResult {
                band_transmission: [0.0; 3],
                direct_gain: 0.0,
                occlusion_factor: 1.0,
                occluded_voxels: 0,
                low_pass_cutoff_hz: 0.0,
                blocked_by_vacuum: true,
                early_reflections: Vec::new(),
                rays_cast: 0,
            };
        }

        let requested = request.requested_rays.max(1);
        let allowed_rays = budget.map_or(requested, |ctrl| ctrl.try_consume_rays(requested));
        if allowed_rays == 0 {
            return AcousticTraceResult::default();
        }

        let delta = request.listener_pos - request.source_pos;
        let distance = delta.length();
        if distance <= 1e-4 {
            return AcousticTraceResult {
                rays_cast: 1,
                ..AcousticTraceResult::default()
            };
        }

        let direct = trace_segment_dda(
            world,
            materials,
            request.source_pos,
            delta / distance,
            distance,
        );
        if direct.blocked_by_vacuum {
            return AcousticTraceResult {
                band_transmission: [0.0; 3],
                direct_gain: 0.0,
                occlusion_factor: 1.0,
                occluded_voxels: direct.solid_voxels,
                low_pass_cutoff_hz: 0.0,
                blocked_by_vacuum: true,
                early_reflections: Vec::new(),
                rays_cast: 1,
            };
        }

        let reflection_rays = allowed_rays.saturating_sub(1);
        let early_reflections =
            self.trace_early_reflections(world, materials, request, reflection_rays);
        let rays_cast = 1 + u32::from(reflection_rays);

        combine_trace_result(direct, early_reflections, rays_cast)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn trace_early_reflections(
        &self,
        world: &impl AcousticWorldView,
        materials: &MaterialRegistry,
        request: AcousticTraceRequest,
        reflection_rays: u8,
    ) -> Vec<EarlyReflection> {
        let mut early_reflections = Vec::new();
        for ray_idx in 0..reflection_rays {
            let ray_dir =
                fibonacci_sphere_direction(usize::from(ray_idx), usize::from(reflection_rays));
            let Some(hit) = cast_first_bounce_dda(
                world,
                materials,
                request.source_pos,
                ray_dir,
                self.max_distance_m * 0.5,
            ) else {
                continue;
            };
            let to_listener = request.listener_pos - hit.hit_pos;
            let bounce_dist = to_listener.length();
            if bounce_dist <= 1e-3 || bounce_dist > self.max_distance_m {
                continue;
            }
            let bounce_dir = to_listener / bounce_dist;
            if bounce_dir.dot(hit.normal) <= 0.0 {
                continue;
            }
            let leg2 = trace_segment_dda(
                world,
                materials,
                hit.hit_pos + hit.normal * 0.05,
                bounce_dir,
                bounce_dist,
            );
            if leg2.blocked_by_vacuum {
                continue;
            }
            let total_path_m = hit.distance_m + bounce_dist;
            let reflected_gain =
                average_band(hit.reflected_band) * average_band(leg2.band_transmission);
            let distance_factor = 1.0 / (1.0 + total_path_m as f32);
            let capture_scale =
                if leg2.solid_voxels == 0 || bounce_dist <= self.reflection_capture_radius_m {
                    1.0
                } else {
                    0.5
                };
            let final_gain = (reflected_gain * distance_factor * 2.0).min(1.0) * capture_scale;
            if final_gain > 0.002 {
                early_reflections.push(EarlyReflection {
                    delay_seconds: (total_path_m as f32) / request.sound_speed_mps,
                    gain: final_gain,
                    direction: (-bounce_dir).as_vec3(),
                });
            }
        }
        early_reflections
    }
}

fn combine_trace_result(
    direct: SegmentTrace,
    early_reflections: Vec<EarlyReflection>,
    rays_cast: u32,
) -> AcousticTraceResult {
    let direct_scalar = average_band(direct.band_transmission);
    let reflection_boost: f32 = early_reflections
        .iter()
        .take(4)
        .map(|r| r.gain * 0.25)
        .sum::<f32>()
        .min(0.35);

    let effective_band = [
        reflection_boost
            .mul_add(0.6, direct.band_transmission[0])
            .min(1.0),
        reflection_boost
            .mul_add(0.4, direct.band_transmission[1])
            .min(1.0),
        reflection_boost
            .mul_add(0.2, direct.band_transmission[2])
            .min(1.0),
    ];

    let occlusion_factor = (1.0 - direct_scalar).clamp(0.0, 1.0);
    let low_pass_cutoff_hz = if direct.solid_voxels == 0 {
        20_000.0
    } else {
        let hf_ratio = (effective_band[2] / effective_band[0].max(1e-4)).clamp(0.02, 1.0);
        let exp_voxels = i32::try_from(direct.solid_voxels.min(16)).unwrap_or(16);
        let voxel_cutoff = 20_000.0 * 0.55_f32.powi(exp_voxels);
        (voxel_cutoff * 0.5_f32.mul_add(hf_ratio, 0.5)).clamp(250.0, 20_000.0)
    };

    AcousticTraceResult {
        band_transmission: effective_band,
        direct_gain: average_band(effective_band),
        occlusion_factor,
        occluded_voxels: direct.solid_voxels,
        low_pass_cutoff_hz,
        blocked_by_vacuum: false,
        early_reflections,
        rays_cast,
    }
}

#[derive(Debug, Clone, Copy)]
struct SegmentTrace {
    band_transmission: [f32; 3],
    solid_voxels: u32,
    blocked_by_vacuum: bool,
}

#[derive(Debug, Clone, Copy)]
struct BounceHit {
    hit_pos: DVec3,
    normal: DVec3,
    distance_m: f64,
    reflected_band: [f32; 3],
}

struct DdaRayState {
    origin: DVec3,
    dir: DVec3,
    voxel: I64Vec3,
    step: I64Vec3,
    inv_dir: DVec3,
    t_max: DVec3,
    t_delta: DVec3,
    t: f64,
    last_normal: DVec3,
}

impl DdaRayState {
    fn new(origin: DVec3, dir: DVec3) -> Self {
        let voxel = origin.floor().as_i64vec3();
        let step = I64Vec3::new(
            if dir.x >= 0.0 { 1 } else { -1 },
            if dir.y >= 0.0 { 1 } else { -1 },
            if dir.z >= 0.0 { 1 } else { -1 },
        );
        let inv_dir = DVec3::new(
            if dir.x.abs() > 1e-12 {
                1.0 / dir.x
            } else {
                f64::INFINITY
            },
            if dir.y.abs() > 1e-12 {
                1.0 / dir.y
            } else {
                f64::INFINITY
            },
            if dir.z.abs() > 1e-12 {
                1.0 / dir.z
            } else {
                f64::INFINITY
            },
        );
        let t_max = DVec3::new(
            axis_t_max(origin.x, voxel.x, dir.x, inv_dir.x),
            axis_t_max(origin.y, voxel.y, dir.y, inv_dir.y),
            axis_t_max(origin.z, voxel.z, dir.z, inv_dir.z),
        );
        let t_delta = DVec3::new(inv_dir.x.abs(), inv_dir.y.abs(), inv_dir.z.abs());
        Self {
            origin,
            dir,
            voxel,
            step,
            inv_dir,
            t_max,
            t_delta,
            t: 0.0,
            last_normal: -dir,
        }
    }

    fn query_cell(
        &self,
        world: &impl AcousticWorldView,
        materials: &MaterialRegistry,
    ) -> Option<(MaterialId, usize)> {
        let pos = WorldPos {
            x: self.voxel.x,
            y: self.voxel.y,
            z: self.voxel.z,
        };
        let (chunk_coord, local_pos) = pos.to_chunk_and_local();

        let (cell_material, skip_stride) = if let Some(s64) = world.acoustic_s64(chunk_coord) {
            if s64.is_empty() {
                (0, CHUNK_SIZE)
            } else if s64.is_root_empty(local_pos) {
                (0, ROOT_CHILD_AXIS)
            } else if s64.is_leaf_empty(local_pos) {
                (0, LEAF_AXIS)
            } else {
                (s64.query(local_pos), 1)
            }
        } else {
            let sample = world.sample_voxel(pos, materials);
            if sample.is_vacuum {
                return None;
            }
            (sample.acoustic_material(materials).unwrap_or(0), 1)
        };

        if cell_material == 0 && skip_stride > 1 && world.sample_voxel(pos, materials).is_vacuum {
            return None;
        }
        Some((cell_material, skip_stride))
    }

    fn advance_one_voxel(&mut self, next_t: f64) {
        self.t = next_t;
        if self.t_max.x <= self.t_max.y && self.t_max.x <= self.t_max.z {
            self.voxel.x += self.step.x;
            self.t_max.x += self.t_delta.x;
            self.last_normal = DVec3::new(if self.step.x > 0 { -1.0 } else { 1.0 }, 0.0, 0.0);
        } else if self.t_max.y <= self.t_max.z {
            self.voxel.y += self.step.y;
            self.t_max.y += self.t_delta.y;
            self.last_normal = DVec3::new(0.0, if self.step.y > 0 { -1.0 } else { 1.0 }, 0.0);
        } else {
            self.voxel.z += self.step.z;
            self.t_max.z += self.t_delta.z;
            self.last_normal = DVec3::new(0.0, 0.0, if self.step.z > 0 { -1.0 } else { 1.0 });
        }
    }

    fn try_skip_empty(&mut self, max_dist: f64, stride: usize) -> bool {
        let skipped = advance_over_empty_cell(
            self.origin,
            self.dir,
            self.inv_dir,
            self.t,
            max_dist,
            self.voxel,
            stride,
        );
        if skipped.0 > self.t {
            self.t = skipped.0;
            self.voxel = skipped.1;
            self.last_normal = skipped.2;
            self.t_max = DVec3::new(
                axis_t_max(self.origin.x, self.voxel.x, self.dir.x, self.inv_dir.x),
                axis_t_max(self.origin.y, self.voxel.y, self.dir.y, self.inv_dir.y),
                axis_t_max(self.origin.z, self.voxel.z, self.dir.z, self.inv_dir.z),
            );
            return true;
        }
        false
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn dda_step_cap(max_dist: f64, hard_cap: usize) -> usize {
    let approx = (max_dist.max(0.0).ceil() as usize).saturating_mul(3);
    approx.clamp(8, hard_cap)
}

/// Steps a ray via 3D DDA using S64 octant/leaf skipping when traversing open air.
#[allow(clippy::cast_possible_truncation)]
fn trace_segment_dda(
    world: &impl AcousticWorldView,
    materials: &MaterialRegistry,
    origin: DVec3,
    dir: DVec3,
    max_dist: f64,
) -> SegmentTrace {
    let mut dda = DdaRayState::new(origin, dir);
    let mut band_transmission = [1.0_f32; 3];
    let mut solid_voxels = 0u32;
    let mut prev_material: MaterialId = 0;

    for _ in 0..dda_step_cap(max_dist, 2048) {
        if dda.t >= max_dist {
            break;
        }
        let Some((cell_material, skip_stride)) = dda.query_cell(world, materials) else {
            return SegmentTrace {
                band_transmission: [0.0; 3],
                solid_voxels,
                blocked_by_vacuum: true,
            };
        };

        let next_t = dda.t_max.x.min(dda.t_max.y).min(dda.t_max.z).min(max_dist);
        let dt = (next_t - dda.t).max(0.0);

        if cell_material != 0 {
            solid_voxels += 1;
            apply_voxel_attenuation(
                materials,
                cell_material,
                prev_material,
                dt as f32,
                &mut band_transmission,
            );
            if average_band(band_transmission) < 1e-4 {
                band_transmission = [0.0; 3];
                break;
            }
        }
        prev_material = cell_material;

        if cell_material == 0 && skip_stride > 1 && dda.try_skip_empty(max_dist, skip_stride) {
            continue;
        }
        dda.advance_one_voxel(next_t);
    }

    SegmentTrace {
        band_transmission,
        solid_voxels,
        blocked_by_vacuum: false,
    }
}

fn apply_voxel_attenuation(
    materials: &MaterialRegistry,
    cell_material: MaterialId,
    prev_material: MaterialId,
    dt_m: f32,
    band_transmission: &mut [f32; 3],
) {
    let Some(def) = materials.get(cell_material) else {
        return;
    };
    let z_curr = acoustic_impedance(def);
    let z_prev = materials
        .get(prev_material)
        .filter(|p| p.phase_at_293k != Phase::Gas)
        .map_or(AIR_IMPEDANCE, acoustic_impedance);

    let interface_tx = if prev_material == cell_material {
        1.0
    } else {
        impedance_transmission_amp(z_prev, z_curr)
    };

    for band in 0..3 {
        let alpha = def.sound_absorption[band].clamp(0.0, 0.99);
        let surface_tx = (1.0 - alpha).sqrt();
        let internal_atten = (-BAND_ATTENUATION_SCALE[band] * (0.35 + alpha) * dt_m).exp();
        band_transmission[band] *= interface_tx * surface_tx * internal_atten;
    }
}

fn cast_first_bounce_dda(
    world: &impl AcousticWorldView,
    materials: &MaterialRegistry,
    origin: DVec3,
    dir: DVec3,
    max_dist: f64,
) -> Option<BounceHit> {
    let mut dda = DdaRayState::new(origin, dir);
    for step_idx in 0..dda_step_cap(max_dist, 512) {
        if dda.t >= max_dist {
            break;
        }
        let (cell_material, skip_stride) = dda.query_cell(world, materials)?;
        if cell_material != 0 && step_idx > 0 {
            let def = materials.get(cell_material)?;
            let z_wall = acoustic_impedance(def);
            let r_imp = ((z_wall - AIR_IMPEDANCE) / (z_wall + AIR_IMPEDANCE)).abs();
            let reflected_band = [
                (1.0 - def.sound_absorption[0].clamp(0.0, 1.0)) * r_imp,
                (1.0 - def.sound_absorption[1].clamp(0.0, 1.0)) * r_imp,
                (1.0 - def.sound_absorption[2].clamp(0.0, 1.0)) * r_imp,
            ];
            return Some(BounceHit {
                hit_pos: origin + dir * dda.t,
                normal: dda.last_normal,
                distance_m: dda.t,
                reflected_band,
            });
        }
        if cell_material == 0 && skip_stride > 1 && dda.try_skip_empty(max_dist, skip_stride) {
            continue;
        }
        let next_t = dda.t_max.x.min(dda.t_max.y).min(dda.t_max.z);
        dda.advance_one_voxel(next_t);
    }
    None
}

fn advance_over_empty_cell(
    origin: DVec3,
    dir: DVec3,
    inv_dir: DVec3,
    current_t: f64,
    max_dist: f64,
    voxel: glam::I64Vec3,
    stride: usize,
) -> (f64, glam::I64Vec3, DVec3) {
    let stride_i64 = i64::try_from(stride).unwrap_or(CHUNK_SIZE_I64);
    let cell_min = glam::I64Vec3::new(
        voxel.x.div_euclid(stride_i64) * stride_i64,
        voxel.y.div_euclid(stride_i64) * stride_i64,
        voxel.z.div_euclid(stride_i64) * stride_i64,
    );
    let cell_max = cell_min + glam::I64Vec3::splat(stride_i64);

    let tx = axis_exit_t(origin.x, dir.x, inv_dir.x, cell_min.x, cell_max.x);
    let ty = axis_exit_t(origin.y, dir.y, inv_dir.y, cell_min.y, cell_max.y);
    let tz = axis_exit_t(origin.z, dir.z, inv_dir.z, cell_min.z, cell_max.z);

    let mut exit_t = tx.min(ty).min(tz).min(max_dist);
    if !exit_t.is_finite() || exit_t <= current_t {
        return (current_t, voxel, -dir);
    }
    exit_t += 1e-6;
    let next_pos = (origin + dir * exit_t).floor().as_i64vec3();
    let normal = if tx <= ty && tx <= tz {
        DVec3::new(if dir.x >= 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0)
    } else if ty <= tz {
        DVec3::new(0.0, if dir.y >= 0.0 { -1.0 } else { 1.0 }, 0.0)
    } else {
        DVec3::new(0.0, 0.0, if dir.z >= 0.0 { -1.0 } else { 1.0 })
    };
    (exit_t, next_pos, normal)
}

#[allow(clippy::cast_precision_loss)]
fn axis_exit_t(origin: f64, dir: f64, inv_dir: f64, min_bound: i64, max_bound: i64) -> f64 {
    if dir > 1e-12 {
        (max_bound as f64 - origin) * inv_dir
    } else if dir < -1e-12 {
        (min_bound as f64 - origin) * inv_dir
    } else {
        f64::INFINITY
    }
}

#[allow(clippy::cast_precision_loss)]
fn axis_t_max(origin: f64, voxel: i64, dir: f64, inv_dir: f64) -> f64 {
    if dir > 1e-12 {
        ((voxel + 1) as f64 - origin) * inv_dir
    } else if dir < -1e-12 {
        (voxel as f64 - origin) * inv_dir
    } else {
        f64::INFINITY
    }
}

fn acoustic_impedance(def: &cosmos_core::material::MaterialDef) -> f32 {
    let density = material_density_kg_m3(def).max(0.01);
    let speed = def.sound_speed.max(1.0);
    density * speed
}

fn impedance_transmission_amp(z1: f32, z2: f32) -> f32 {
    let sum = (z1 + z2).max(1e-6);
    let energy_tx = (4.0 * z1 * z2) / (sum * sum);
    energy_tx.sqrt().clamp(0.005, 1.0)
}

fn average_band(band: [f32; 3]) -> f32 {
    (band[0] + band[1] + band[2]) / 3.0
}

#[allow(clippy::cast_precision_loss)]
fn fibonacci_sphere_direction(index: usize, count: usize) -> DVec3 {
    let n = count.max(1) as f64;
    let i = index as f64 + 0.5;
    let phi = (1.0 - 2.0 * i / n).clamp(-1.0, 1.0).acos();
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let theta = golden_angle * i;
    let sin_phi = phi.sin();
    DVec3::new(sin_phi * theta.cos(), phi.cos(), sin_phi * theta.sin()).normalize()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BranchRecord {
    mask: u64,
    leaf_base: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BuiltBranch {
    mask: u64,
    leaves: Vec<LeafBuild>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeafDescriptor {
    Uniform { material: MaterialId },
    Mixed { payload_offset: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LeafBuild {
    Uniform {
        material: MaterialId,
    },
    Mixed {
        materials: [MaterialId; LEAF_VOLUME],
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct S64Layout<'a> {
    root_mask: u8,
    branch_count: usize,
    leaf_count: usize,
    words: &'a [u64],
}

impl<'a> S64Layout<'a> {
    fn parse(words: &'a [u64]) -> Self {
        let header = *words.first().expect("s64 data must contain a header");
        let branch_count =
            unpack_header_field(header, HEADER_BRANCH_COUNT_SHIFT, HEADER_BRANCH_COUNT_MASK);
        let leaf_count =
            unpack_header_field(header, HEADER_LEAF_COUNT_SHIFT, HEADER_LEAF_COUNT_MASK);
        let minimum_words = 1 + branch_count * 2 + leaf_count;
        assert!(
            words.len() >= minimum_words,
            "s64 data shorter than declared header sections"
        );
        Self {
            root_mask: (header & HEADER_ROOT_MASK_MASK) as u8,
            branch_count,
            leaf_count,
            words,
        }
    }

    fn branch(self, index: usize) -> BranchRecord {
        assert!(index < self.branch_count, "branch index out of bounds");
        let word_index = 1 + index * 2;
        BranchRecord {
            mask: self.words[word_index],
            leaf_base: usize::try_from(self.words[word_index + 1])
                .expect("branch leaf base overflowed usize"),
        }
    }

    fn leaf_material(self, index: usize, local: LocalPos) -> MaterialId {
        assert!(index < self.leaf_count, "leaf index out of bounds");
        let descriptor_index = 1 + self.branch_count * 2 + index;
        let descriptor = self.words[descriptor_index];
        if descriptor & UNIFORM_LEAF_FLAG != 0 {
            return (descriptor & 0xFFFF) as MaterialId;
        }

        let payload_index = self.payload_base()
            + usize::try_from(descriptor).expect("mixed leaf payload offset overflowed usize");
        let voxel_index = leaf_voxel_index(local);
        let word = self.words[payload_index + voxel_index / 4];
        let shift = (voxel_index % 4) * 16;
        ((word >> shift) & 0xFFFF) as MaterialId
    }

    const fn payload_base(self) -> usize {
        1 + self.branch_count * 2 + self.leaf_count
    }
}

fn build_branch(material: &[MaterialId; CHUNK_VOLUME], root_index: usize) -> BuiltBranch {
    let root_base = root_child_base(root_index);
    let mut mask = 0u64;
    let mut leaves = Vec::new();
    for leaf_index in 0..LEAF_VOLUME {
        let leaf_materials = sample_leaf(material, root_base, leaf_index);
        if leaf_materials.iter().all(|&mat| mat == 0) {
            continue;
        }
        mask |= 1u64 << leaf_index;
        if let Some(uniform) = uniform_material(&leaf_materials) {
            leaves.push(LeafBuild::Uniform { material: uniform });
        } else {
            leaves.push(LeafBuild::Mixed {
                materials: leaf_materials,
            });
        }
    }
    BuiltBranch { mask, leaves }
}

fn sample_leaf(
    material: &[MaterialId; CHUNK_VOLUME],
    root_base: [usize; 3],
    leaf_index: usize,
) -> [MaterialId; LEAF_VOLUME] {
    let leaf_base = [
        root_base[0] + (leaf_index % ROOT_CHILD_LEAF_AXIS) * LEAF_AXIS,
        root_base[1] + ((leaf_index / ROOT_CHILD_LEAF_AXIS) % ROOT_CHILD_LEAF_AXIS) * LEAF_AXIS,
        root_base[2] + (leaf_index / (ROOT_CHILD_LEAF_AXIS * ROOT_CHILD_LEAF_AXIS)) * LEAF_AXIS,
    ];
    let mut leaf_materials = [0; LEAF_VOLUME];
    for z in 0..LEAF_AXIS {
        for y in 0..LEAF_AXIS {
            for x in 0..LEAF_AXIS {
                let index = x + y * LEAF_AXIS + z * LEAF_AXIS * LEAF_AXIS;
                let local = LocalPos::new(
                    u8::try_from(leaf_base[0] + x).expect("leaf x overflowed u8"),
                    u8::try_from(leaf_base[1] + y).expect("leaf y overflowed u8"),
                    u8::try_from(leaf_base[2] + z).expect("leaf z overflowed u8"),
                );
                leaf_materials[index] = material[local.to_index()];
            }
        }
    }
    leaf_materials
}

const fn root_child_base(root_index: usize) -> [usize; 3] {
    [
        (root_index % ROOT_AXIS_SPLIT) * ROOT_CHILD_AXIS,
        ((root_index / ROOT_AXIS_SPLIT) % ROOT_AXIS_SPLIT) * ROOT_CHILD_AXIS,
        (root_index / (ROOT_AXIS_SPLIT * ROOT_AXIS_SPLIT)) * ROOT_CHILD_AXIS,
    ]
}

const fn root_child_index(local: LocalPos) -> usize {
    (local.x as usize / ROOT_CHILD_AXIS)
        + (local.y as usize / ROOT_CHILD_AXIS) * ROOT_AXIS_SPLIT
        + (local.z as usize / ROOT_CHILD_AXIS) * ROOT_AXIS_SPLIT * ROOT_AXIS_SPLIT
}

const fn branch_leaf_index(local: LocalPos) -> usize {
    ((local.x as usize % ROOT_CHILD_AXIS) / LEAF_AXIS)
        + (((local.y as usize % ROOT_CHILD_AXIS) / LEAF_AXIS) * ROOT_CHILD_LEAF_AXIS)
        + (((local.z as usize % ROOT_CHILD_AXIS) / LEAF_AXIS)
            * ROOT_CHILD_LEAF_AXIS
            * ROOT_CHILD_LEAF_AXIS)
}

const fn leaf_voxel_index(local: LocalPos) -> usize {
    (local.x as usize % LEAF_AXIS)
        + ((local.y as usize % LEAF_AXIS) * LEAF_AXIS)
        + ((local.z as usize % LEAF_AXIS) * LEAF_AXIS * LEAF_AXIS)
}

const fn rank_bits(mask: u64, child_index: usize) -> usize {
    let prefix_mask = if child_index == 0 {
        0
    } else {
        (1u64 << child_index) - 1
    };
    (mask & prefix_mask).count_ones() as usize
}

fn uniform_material(materials: &[MaterialId; LEAF_VOLUME]) -> Option<MaterialId> {
    let candidate = materials[0];
    materials
        .iter()
        .all(|&material| material == candidate)
        .then_some(candidate)
}

fn pack_materials(materials: &[MaterialId; LEAF_VOLUME]) -> [u64; MIXED_LEAF_WORDS] {
    let mut words = [0u64; MIXED_LEAF_WORDS];
    for (index, material) in materials.iter().copied().enumerate() {
        let word_index = index / 4;
        let shift = (index % 4) * 16;
        words[word_index] |= u64::from(material) << shift;
    }
    words
}

fn pack_header(root_mask: u8, branch_count: usize, leaf_count: usize) -> u64 {
    u64::from(root_mask)
        | (u64::try_from(branch_count).expect("branch count overflowed u64")
            << HEADER_BRANCH_COUNT_SHIFT)
        | (u64::try_from(leaf_count).expect("leaf count overflowed u64") << HEADER_LEAF_COUNT_SHIFT)
}

fn unpack_header_field(header: u64, shift: u32, mask: u64) -> usize {
    usize::try_from((header >> shift) & mask).expect("header field overflowed usize")
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{CHUNK_SIZE, LocalPos, WorldPos};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::world::VoxelWorld;
    use glam::DVec3;

    use crate::voxel_props::VoxelWorldAcousticView;

    use super::{AcousticRayTracer, AcousticS64Builder, AcousticTraceRequest};

    fn test_materials() -> MaterialRegistry {
        MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials")
    }

    fn air_voxel() -> Voxel {
        Voxel {
            material: 0,
            fluid_type: 0,
            fluid_level: 0,
            temperature: 293,
            pressure: 101,
        }
    }

    #[test]
    fn acoustic_s64_matches_chunk_voxels() {
        let mut builder = AcousticS64Builder::new();
        let mut material: Box<[u16; cosmos_core::coord::CHUNK_VOLUME]> =
            vec![0u16; cosmos_core::coord::CHUNK_VOLUME]
                .into_boxed_slice()
                .try_into()
                .expect("CHUNK_VOLUME len");
        let a = LocalPos::new(1, 2, 3);
        let b = LocalPos::new(19, 25, 30);
        material[a.to_index()] = 1;
        material[b.to_index()] = 3;

        let s64 = builder.build_for_chunk_material(&material);
        assert_eq!(s64.query(a), 1);
        assert_eq!(s64.query(b), 3);
        assert_eq!(s64.query(LocalPos::new(0, 0, 0)), 0);
        assert!(!s64.is_empty());
        assert!(s64.is_root_empty(LocalPos::new(0, 20, 0)));
    }

    #[test]
    fn wall_occlusion_attenuates_and_low_passes_sound() {
        let materials = test_materials();
        let stone = materials.id_of("stone").expect("stone");
        let mut world = VoxelWorld::new();
        for x in 0..i64::try_from(CHUNK_SIZE).expect("CHUNK_SIZE fits i64") {
            for y in 0..10 {
                for z in 0..10 {
                    world.set_voxel(WorldPos { x, y, z }, air_voxel());
                }
            }
        }
        // Build a solid stone wall at x = 6 across the room.
        for y in 0..10 {
            for z in 0..10 {
                world.set_voxel(
                    WorldPos { x: 6, y, z },
                    Voxel {
                        material: stone,
                        ..air_voxel()
                    },
                );
            }
        }

        let view = VoxelWorldAcousticView::new(&world, &materials);
        let tracer = AcousticRayTracer::new();

        let clear = tracer.trace_source(
            &view,
            &materials,
            AcousticTraceRequest {
                source_pos: DVec3::new(2.5, 4.5, 4.5),
                listener_pos: DVec3::new(5.5, 4.5, 4.5),
                sound_speed_mps: 343.0,
                requested_rays: 16,
            },
            None,
        );
        let occluded = tracer.trace_source(
            &view,
            &materials,
            AcousticTraceRequest {
                source_pos: DVec3::new(2.5, 4.5, 4.5),
                listener_pos: DVec3::new(8.5, 4.5, 4.5),
                sound_speed_mps: 343.0,
                requested_rays: 16,
            },
            None,
        );

        assert_eq!(clear.occluded_voxels, 0);
        assert!(clear.direct_gain > 0.9);
        assert!(occluded.occluded_voxels >= 1);
        assert!(occluded.direct_gain < clear.direct_gain * 0.25);
        assert!(occluded.occlusion_factor > 0.5);
        assert!(occluded.low_pass_cutoff_hz < 12_000.0);
        assert!(occluded.band_transmission[2] <= occluded.band_transmission[0]);
    }
}
