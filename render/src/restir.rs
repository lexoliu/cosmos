//! GPU emissive voxel light table, Walker power-weighted alias sampling table,
//! and `ReSTIR` DI / `ReSTIR` GI parameter & reservoir layouts.
//!
//! Active emissive voxels (lava, lamps, torches, bioluminescent fungi, etc.) are
//! extracted directly from resident L2 [`S64`] chunks into a single GPU storage
//! buffer alongside the primary directional sun/celestial light descriptor.
//!
//! Buffer layout of the unified GPU light table (16-byte aligned throughout):
//! - Bytes `0..80`: [`LightTableHeader`] (directional sun descriptor, emissive
//!   light count, total emissive power, world-space emissive AABB, and monotonic
//!   generation counter).
//! - Bytes `80..`: `max(emissive_count, 1)` entries of [`EmissiveLightGpu`],
//!   each carrying its world-space centre, luminous power, HDR radiance,
//!   half-extent, exposed 6-face bitmask, and O(1) Walker alias table entry.

mod emitters;

use bytemuck::{Pod, Zeroable, bytes_of, cast_slice};
use cosmos_core::coord::{CHUNK_SIZE, ChunkCoord, LocalPos};
use cosmos_core::voxel::MaterialId;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::material_gpu::MaterialGpu;
use crate::s64::{S64, S64Lod};
use crate::scene::SceneView;

/// Direct solar irradiance matching `common/restir.wgsl` and `shade.wgsl`.
pub const SUN_RADIANCE: [f32; 3] = [10.8, 9.8, 8.2];

/// Angular radius of the solar disc in radians (~0.53 deg diameter).
pub const SUN_ANGULAR_RADIUS_RAD: f32 = 0.00465;

/// Hard upper bound on resident GPU emissive voxel lights (`16 384 * 48 B = 768 KiB`).
pub const MAX_GPU_EMISSIVE_LIGHTS: usize = 16_384;

/// Default initial candidate count drawn per pixel in `ReSTIR` DI pass 0.
pub const DEFAULT_DI_INITIAL_CANDIDATES: u32 = 16;

/// Default temporal reservoir M-clamp for `ReSTIR` DI.
pub const DEFAULT_DI_MAX_TEMPORAL_M: u32 = 20;

/// Default temporal reservoir M-clamp for `ReSTIR` GI.
pub const DEFAULT_GI_MAX_TEMPORAL_M: u32 = 16;

/// Exposed `+X` face flag for [`EmissiveLightGpu::face_mask`].
pub const FACE_POS_X: u32 = 1 << 0;
/// Exposed `-X` face flag for [`EmissiveLightGpu::face_mask`].
pub const FACE_NEG_X: u32 = 1 << 1;
/// Exposed `+Y` face flag for [`EmissiveLightGpu::face_mask`].
pub const FACE_POS_Y: u32 = 1 << 2;
/// Exposed `-Y` face flag for [`EmissiveLightGpu::face_mask`].
pub const FACE_NEG_Y: u32 = 1 << 3;
/// Exposed `+Z` face flag for [`EmissiveLightGpu::face_mask`].
pub const FACE_POS_Z: u32 = 1 << 4;
/// Exposed `-Z` face flag for [`EmissiveLightGpu::face_mask`].
pub const FACE_NEG_Z: u32 = 1 << 5;
/// Bitmask with all six voxel faces marked exposed.
pub const FACE_ALL: u32 = 0x3F;

/// Rec. 709 relative luminance for power-weighted light importance sampling.
#[must_use]
pub fn luminance(rgb: [f32; 3]) -> f32 {
    0.0722_f32
        .mul_add(rgb[2], 0.7152_f32.mul_add(rgb[1], 0.2126 * rgb[0]))
        .max(0.0)
}

/// Daylight attenuation matching `sun_strength()` in `common/camera.wgsl`.
#[must_use]
pub fn sun_strength_for_dir(sun_dir: [f32; 3]) -> f32 {
    let len = sun_dir[2]
        .mul_add(
            sun_dir[2],
            sun_dir[1].mul_add(sun_dir[1], sun_dir[0] * sun_dir[0]),
        )
        .sqrt();
    if len <= 1e-6 {
        return 0.0;
    }
    daylight(sun_dir[1] / len)
}

const fn daylight(elevation: f32) -> f32 {
    elevation.mul_add(1.4, 0.05).clamp(0.0, 1.0)
}

/// Normalize a 3D vector with a safe zenith fallback for degenerate inputs.
#[must_use]
pub(crate) fn normalize_dir(v: [f32; 3]) -> [f32; 3] {
    let len = v[2].mul_add(v[2], v[1].mul_add(v[1], v[0] * v[0])).sqrt();
    if len <= 1e-6 {
        [0.0, 1.0, 0.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

/// Return true if a palette material emits non-trivial radiance.
#[must_use]
pub fn is_emissive_material(mat: &MaterialGpu) -> bool {
    luminance(emitted_radiance(mat)) > 1e-6
}

fn emitted_radiance(mat: &MaterialGpu) -> [f32; 3] {
    let emission = mat.metallic_emission_opacity_ior[1];
    if emission <= 1e-6 {
        return [0.0; 3];
    }
    let [r, g, b, _] = mat.albedo_roughness;
    [r * emission, g * emission, b * emission]
}

/// Header at the start of the unified GPU light table storage buffer (80 bytes).
/// Mirrors the leading fields of `LightTable` in `assets/shaders/common/restir.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct LightTableHeader {
    /// Number of active emissive voxel lights following this header.
    pub emissive_count: u32,
    /// Sum of luminous power across all active emissive lights.
    pub total_emissive_power: f32,
    /// `1` when the directional sun/celestial light is active, `0` otherwise.
    pub directional_count: u32,
    /// Monotonic generation incremented whenever the emissive list changes.
    pub generation: u32,
    /// `xyz` = unit direction toward sun, `w` = solar disc angular radius (rad).
    pub sun_dir_radius: [f32; 4],
    /// `rgb` = `SUN_RADIANCE * sun_strength`, `w` = scalar solar power.
    pub sun_radiance_power: [f32; 4],
    /// `xyz` = world-space AABB min across all active emissive lights,
    /// `w` = max single-light radiant flux (`lum * area_scale * exposed_faces`).
    pub emissive_aabb_min_max_flux: [f32; 4],
    /// `xyz` = world-space AABB max across all active emissive lights, `w` = 0.
    pub emissive_aabb_max_pad: [f32; 4],
}

impl LightTableHeader {
    /// Build the light-table header from the current sun direction and emissive
    /// table summary.
    #[must_use]
    pub fn for_sun(
        sun_dir: [f32; 3],
        emissive_count: u32,
        total_emissive_power: f32,
        generation: u32,
    ) -> Self {
        Self::for_sun_with_bounds(
            sun_dir,
            emissive_count,
            total_emissive_power,
            generation,
            [-1.0e9, -1.0e9, -1.0e9, 1.0e9],
            [1.0e9, 1.0e9, 1.0e9, 0.0],
        )
    }

    /// Build the light-table header including tight world-space bounds over
    /// active emissive lights for exact shader-side half-space and range culling.
    #[must_use]
    pub fn for_sun_with_bounds(
        sun_dir: [f32; 3],
        emissive_count: u32,
        total_emissive_power: f32,
        generation: u32,
        emissive_aabb_min_max_flux: [f32; 4],
        emissive_aabb_max_pad: [f32; 4],
    ) -> Self {
        Self::for_irradiance(
            sun_dir,
            emissive_count,
            total_emissive_power,
            generation,
            emissive_aabb_min_max_flux,
            emissive_aabb_max_pad,
            SUN_RADIANCE.map(|v| v * sun_strength_for_dir(sun_dir)),
        )
    }

    fn for_irradiance(
        sun_dir: [f32; 3],
        emissive_count: u32,
        total_emissive_power: f32,
        generation: u32,
        emissive_aabb_min_max_flux: [f32; 4],
        emissive_aabb_max_pad: [f32; 4],
        rad: [f32; 3],
    ) -> Self {
        let dir = normalize_dir(sun_dir);
        let power = luminance(rad);
        Self {
            emissive_count,
            total_emissive_power,
            directional_count: u32::from(power > 1e-6),
            generation,
            sun_dir_radius: [dir[0], dir[1], dir[2], SUN_ANGULAR_RADIUS_RAD],
            sun_radiance_power: [rad[0], rad[1], rad[2], power],
            emissive_aabb_min_max_flux,
            emissive_aabb_max_pad,
        }
    }
}

/// One emissive voxel (or uniform `4x4x4` emissive leaf cluster) in the GPU
/// light table (48 bytes, 16-byte aligned).
/// Mirrors `EmissiveLight` in `assets/shaders/common/restir.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct EmissiveLightGpu {
    /// `xyz` = world-space centre in metres, `w` = luminous power weight.
    pub pos_power: [f32; 4],
    /// `rgb` = emitted HDR radiance (`albedo * emission`), `w` = half-extent in
    /// metres (`0.5` for a 1 m voxel, `2.0` for a uniform `4x4x4` leaf cluster).
    pub radiance_half_extent: [f32; 4],
    /// Walker's Alias Method probability threshold in `[0, 1]`.
    pub alias_prob: f32,
    /// Walker's Alias Method alternate light index.
    pub alias_index: u32,
    /// 6-bit bitmask of exposed faces (`+X, -X, +Y, -Y, +Z, -Z`).
    pub face_mask: u32,
    /// Single-face emitting area in square metres (`1.0` for 1 m voxel, `16.0`
    /// for a `4x4x4` cluster face).
    pub area_scale: f32,
}

impl EmissiveLightGpu {
    /// Sentinel zero-power entry kept when a scene has zero emissive voxels so
    /// the WGSL runtime-sized storage array always meets minimum binding size.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            pos_power: [0.0; 4],
            radiance_half_extent: [0.0; 4],
            alias_prob: 1.0,
            alias_index: 0,
            face_mask: 0,
            area_scale: 0.0,
        }
    }
}

/// Uniform parameters for `restir_di.wgsl` and `gi.wgsl` passes (32 bytes).
/// Mirrors `RestirParams` in `assets/shaders/common/restir.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct RestirParams {
    /// `0` = initial sampling + temporal reuse, `1` = spatial reuse + resolve.
    pub mode: u32,
    /// Spatial neighbour tap count (`3` Standard, `5` High per spec 05).
    pub spatial_taps: u32,
    /// Allocated row stride in pixels for DRS-safe reservoir indexing.
    pub reservoir_stride: u32,
    /// `1` when the light table generation changed since the previous frame.
    pub light_table_changed: u32,
    /// Maximum temporal M-clamp.
    pub max_temporal_m: u32,
    /// Initial RIS candidate count drawn per pixel (DI pass 0).
    pub initial_candidates: u32,
    /// `1` when the light table exceeded [`MAX_GPU_EMISSIVE_LIGHTS`] and dropped
    /// lower-power emitters (enables bounce-hit emission fallback in GI).
    pub light_table_truncated: u32,
    /// Explicit 16-byte alignment padding matching `_pad0` in WGSL.
    pub pad0: u32,
}

/// Per-pixel `ReSTIR` DI reservoir stored in GPU storage buffers (16 bytes).
/// Mirrors `DiReservoir` in `assets/shaders/common/restir.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct DiReservoirGpu {
    /// Selected light index in `light_table.lights`, or `u32::MAX` if empty.
    pub light_index: u32,
    /// Unbiased contribution weight `W`.
    pub weight: f32,
    /// Clamped accumulated candidate count `M`.
    pub m: u32,
    /// Target PDF `p_hat` at this pixel's surface.
    pub target_pdf: f32,
}

/// Per-half-res-pixel `ReSTIR` GI reservoir stored in GPU storage buffers (48 bytes).
/// Mirrors `GiReservoir` in `assets/shaders/common/restir.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GiReservoirGpu {
    /// `xyz` = secondary hit world pos (surface) or ray direction (sky); `w` = sample kind.
    pub sample_pos_kind: [f32; 4],
    /// `xyz` = secondary hit normal (surface) or `-ray_dir` (sky); `w` = sample count `M`.
    pub sample_normal_m: [f32; 4],
    /// `rgb` = outgoing radiance at secondary hit; `w` = unbiased contribution weight `W`.
    pub radiance_w: [f32; 4],
}

/// Raw extracted emissive voxel record retained per chunk before palette power
/// evaluation and global alias-table construction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawEmissiveVoxel {
    /// World-space emitter centre in metres.
    pub world_center: [f32; 3],
    /// Source material id from the chunk S64 tree.
    pub material_id: MaterialId,
    /// 6-bit bitmask of exposed faces (`+X, -X, +Y, -Y, +Z, -Z`).
    pub face_mask: u32,
    /// Half-extent in metres (`0.5` for a 1 m voxel, `2.0` for a `4x4x4` cluster).
    pub half_extent: f32,
    /// Single-face area in square metres (`1.0` for a 1 m voxel, `16.0` for `4x4x4`).
    pub area_scale: f32,
}

fn is_transparent_for_light(mat: MaterialId, palette: &[MaterialGpu]) -> bool {
    if mat == 0 {
        return true;
    }
    palette
        .get(usize::from(mat))
        .is_none_or(|entry| entry.metallic_emission_opacity_ior[2] < 0.99)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "CHUNK_SIZE is 32, so CHUNK_SIZE - 1 = 31 always fits in u8"
)]
fn exposed_face_mask_for_voxel(s64: &S64, local: LocalPos, palette: &[MaterialGpu]) -> u32 {
    let x = local.x;
    let y = local.y;
    let z = local.z;
    let max = (CHUNK_SIZE - 1) as u8;
    let mut mask = 0u32;

    if x == max || is_transparent_for_light(s64.query(LocalPos::new(x + 1, y, z)), palette) {
        mask |= FACE_POS_X;
    }
    if x == 0 || is_transparent_for_light(s64.query(LocalPos::new(x - 1, y, z)), palette) {
        mask |= FACE_NEG_X;
    }
    if y == max || is_transparent_for_light(s64.query(LocalPos::new(x, y + 1, z)), palette) {
        mask |= FACE_POS_Y;
    }
    if y == 0 || is_transparent_for_light(s64.query(LocalPos::new(x, y - 1, z)), palette) {
        mask |= FACE_NEG_Y;
    }
    if z == max || is_transparent_for_light(s64.query(LocalPos::new(x, y, z + 1)), palette) {
        mask |= FACE_POS_Z;
    }
    if z == 0 || is_transparent_for_light(s64.query(LocalPos::new(x, y, z - 1)), palette) {
        mask |= FACE_NEG_Z;
    }
    mask
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "CHUNK_SIZE is 32, which always fits in u8"
)]
fn exposed_face_mask_for_uniform_leaf(s64: &S64, origin: [u8; 3], palette: &[MaterialGpu]) -> u32 {
    let [ox, oy, oz] = origin;
    let axis = CHUNK_SIZE as u8;
    let mut mask = 0u32;

    if ox + 4 >= axis {
        mask |= FACE_POS_X;
    } else {
        'px: for dy in 0..4u8 {
            for dz in 0..4u8 {
                if is_transparent_for_light(
                    s64.query(LocalPos::new(ox + 4, oy + dy, oz + dz)),
                    palette,
                ) {
                    mask |= FACE_POS_X;
                    break 'px;
                }
            }
        }
    }
    if ox == 0 {
        mask |= FACE_NEG_X;
    } else {
        'nx: for dy in 0..4u8 {
            for dz in 0..4u8 {
                if is_transparent_for_light(
                    s64.query(LocalPos::new(ox - 1, oy + dy, oz + dz)),
                    palette,
                ) {
                    mask |= FACE_NEG_X;
                    break 'nx;
                }
            }
        }
    }
    if oy + 4 >= axis {
        mask |= FACE_POS_Y;
    } else {
        'py: for dx in 0..4u8 {
            for dz in 0..4u8 {
                if is_transparent_for_light(
                    s64.query(LocalPos::new(ox + dx, oy + 4, oz + dz)),
                    palette,
                ) {
                    mask |= FACE_POS_Y;
                    break 'py;
                }
            }
        }
    }
    if oy == 0 {
        mask |= FACE_NEG_Y;
    } else {
        'ny: for dx in 0..4u8 {
            for dz in 0..4u8 {
                if is_transparent_for_light(
                    s64.query(LocalPos::new(ox + dx, oy - 1, oz + dz)),
                    palette,
                ) {
                    mask |= FACE_NEG_Y;
                    break 'ny;
                }
            }
        }
    }
    if oz + 4 >= axis {
        mask |= FACE_POS_Z;
    } else {
        'pz: for dx in 0..4u8 {
            for dy in 0..4u8 {
                if is_transparent_for_light(
                    s64.query(LocalPos::new(ox + dx, oy + dy, oz + 4)),
                    palette,
                ) {
                    mask |= FACE_POS_Z;
                    break 'pz;
                }
            }
        }
    }
    if oz == 0 {
        mask |= FACE_NEG_Z;
    } else {
        'nz: for dx in 0..4u8 {
            for dy in 0..4u8 {
                if is_transparent_for_light(
                    s64.query(LocalPos::new(ox + dx, oy + dy, oz - 1)),
                    palette,
                ) {
                    mask |= FACE_NEG_Z;
                    break 'nz;
                }
            }
        }
    }
    mask
}

/// Extract all exposed emissive voxels (and clustered uniform `4x4x4` emissive
/// leaves) from a single L2 [`S64`] chunk.
#[must_use]
pub fn extract_chunk_emissives(
    coord: ChunkCoord,
    s64: &S64,
    palette: &[MaterialGpu],
) -> Vec<RawEmissiveVoxel> {
    if s64.lod_level() != S64Lod::L2 || !palette.iter().any(is_emissive_material) {
        return Vec::new();
    }
    chunk_lighting(coord, s64, palette).emitters
}

#[derive(Default)]
struct ChunkLighting {
    emitters: Vec<RawEmissiveVoxel>,
    surfaces: TerrainSurfaces<bool>,
}

// Short paths through sheets stay in the tile. A full 4 m crystal leaf
// signals connected terrain with potentially long, divergent paths.
// Only full-detail leaves establish depth. All LODs can shade a surface.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "CHUNK_SIZE is 32 and resident L2 chunk coordinates sit within +/-256 m of camera"
)]
fn chunk_lighting(coord: ChunkCoord, s64: &S64, palette: &[MaterialGpu]) -> ChunkLighting {
    if s64.lod_level() != S64Lod::L2 {
        let any = |matches: fn(&MaterialGpu) -> bool| {
            s64.any_dominant_material(|id| palette.get(usize::from(id)).is_some_and(matches))
        };
        return ChunkLighting {
            surfaces: TerrainSurfaces {
                crystals: any(MaterialGpu::is_transparent_crystal),
                bulk_crystals: false,
                turf: any(MaterialGpu::is_grass_turf),
                subcells: any(MaterialGpu::has_subcell_geometry),
            },
            ..ChunkLighting::default()
        };
    }
    let chunk_axis = CHUNK_SIZE as i32;
    let base_x = coord.x * chunk_axis;
    let base_y = coord.y * chunk_axis;
    let base_z = coord.z * chunk_axis;
    let mut lighting = ChunkLighting::default();

    s64.visit_l2_occupied(|local, mat, is_uniform| {
        let Some(entry) = palette.get(usize::from(mat)) else {
            return;
        };
        if entry.is_transparent_crystal() {
            lighting.surfaces.crystals = true;
            lighting.surfaces.bulk_crystals |= is_uniform;
        }
        lighting.surfaces.turf |= entry.is_grass_turf();
        lighting.surfaces.subcells |= entry.has_subcell_geometry();
        if !is_emissive_material(entry) {
            return;
        }
        if is_uniform {
            let leaf_origin = [local.x, local.y, local.z];
            let face_mask = exposed_face_mask_for_uniform_leaf(s64, leaf_origin, palette);
            if face_mask == 0 {
                return;
            }
            lighting.emitters.push(RawEmissiveVoxel {
                world_center: [
                    (base_x + i32::from(leaf_origin[0])) as f32 + 2.0,
                    (base_y + i32::from(leaf_origin[1])) as f32 + 2.0,
                    (base_z + i32::from(leaf_origin[2])) as f32 + 2.0,
                ],
                material_id: mat,
                face_mask,
                half_extent: 2.0,
                area_scale: 16.0,
            });
        } else {
            let face_mask = exposed_face_mask_for_voxel(s64, local, palette);
            if face_mask == 0 {
                return;
            }
            lighting.emitters.push(RawEmissiveVoxel {
                world_center: [
                    (base_x + i32::from(local.x)) as f32 + 0.5,
                    (base_y + i32::from(local.y)) as f32 + 0.5,
                    (base_z + i32::from(local.z)) as f32 + 0.5,
                ],
                material_id: mat,
                face_mask,
                half_extent: 0.5,
                area_scale: 1.0,
            });
        }
    });

    lighting
}

#[derive(Debug, Default)]
struct TerrainSurfaces<T = FxHashSet<ChunkCoord>> {
    crystals: T,
    bulk_crystals: T,
    turf: T,
    subcells: T,
}

impl TerrainSurfaces {
    fn update(&mut self, coord: ChunkCoord, chunk: &ChunkLighting) {
        for (set, present) in [
            (&mut self.crystals, chunk.surfaces.crystals),
            (&mut self.bulk_crystals, chunk.surfaces.bulk_crystals),
            (&mut self.turf, chunk.surfaces.turf),
            (&mut self.subcells, chunk.surfaces.subcells),
        ] {
            if present {
                set.insert(coord);
            } else {
                set.remove(&coord);
            }
        }
    }

    fn remove(&mut self, coord: ChunkCoord) {
        self.update(coord, &ChunkLighting::default());
    }
}

/// Extract emissive voxels across every resident chunk in a packed `scene_words`
/// slice (used when the legacy upload path or a late palette upload runs).
#[must_use]
pub fn extract_scene_words_emissives(
    scene_words: &[u32],
    palette: &[MaterialGpu],
) -> FxHashMap<ChunkCoord, Vec<RawEmissiveVoxel>> {
    if !palette.iter().any(is_emissive_material) {
        return FxHashMap::default();
    }
    scene_lighting(scene_words, palette, |_, _| {})
}

fn scene_lighting(
    scene_words: &[u32],
    palette: &[MaterialGpu],
    mut inspect: impl FnMut(ChunkCoord, &ChunkLighting),
) -> FxHashMap<ChunkCoord, Vec<RawEmissiveVoxel>> {
    let mut map = FxHashMap::default();
    if scene_words.is_empty()
        || !palette.iter().any(|entry| {
            is_emissive_material(entry)
                || entry.is_transparent_crystal()
                || entry.has_subcell_geometry()
        })
    {
        return map;
    }
    let view = SceneView::new(scene_words);
    view.for_each_chunk(|coord, offset| {
        let s64 = view.extract_chunk_s64(offset);
        let lighting = chunk_lighting(coord, &s64, palette);
        inspect(coord, &lighting);
        if !lighting.emitters.is_empty() {
            map.insert(coord, lighting.emitters);
        }
    });
    map
}

/// Populate `alias_prob` and `alias_index` in-place using Walker's O(N) Alias
/// Method so the GPU can draw power-weighted candidates in O(1) time.
///
/// Returns the total luminous power across `lights`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "light table length is bounded by MAX_GPU_EMISSIVE_LIGHTS (16 384), exact in f64 and u32"
)]
pub fn build_alias_table(lights: &mut [EmissiveLightGpu]) -> f32 {
    let n = lights.len();
    if n == 0 {
        return 0.0;
    }
    let total_power: f64 = lights
        .iter()
        .map(|l| f64::from(l.pos_power[3].max(0.0)))
        .sum();
    if total_power <= 0.0 {
        for (i, light) in lights.iter_mut().enumerate() {
            light.alias_prob = 1.0;
            light.alias_index = i as u32;
        }
        return 0.0;
    }

    let mut scaled: Vec<f64> = Vec::with_capacity(n);
    let mut small: Vec<usize> = Vec::with_capacity(n);
    let mut large: Vec<usize> = Vec::with_capacity(n);
    let scale = (n as f64) / total_power;

    for (i, light) in lights.iter().enumerate() {
        let p = f64::from(light.pos_power[3].max(0.0)) * scale;
        scaled.push(p);
        if p < 1.0 {
            small.push(i);
        } else {
            large.push(i);
        }
    }

    // Check both stacks before consuming either. A lone survivor still
    // needs its alias reset when the caller reuses a previous table.
    while let (Some(&s), Some(&l)) = (small.last(), large.last()) {
        small.pop();
        large.pop();
        lights[s].alias_prob = scaled[s].clamp(0.0, 1.0) as f32;
        lights[s].alias_index = l as u32;
        scaled[l] = (scaled[l] + scaled[s]) - 1.0;
        if scaled[l] < 1.0 {
            small.push(l);
        } else {
            large.push(l);
        }
    }

    for i in large.into_iter().chain(small) {
        lights[i].alias_prob = 1.0;
        lights[i].alias_index = i as u32;
    }

    total_power as f32
}

/// Sample one index from a built alias table given uniform `u in [0, 1)`.
/// Mirrors `sample_emissive_light` in `assets/shaders/common/restir.wgsl`.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "clamped u in [0, 1) times bounded light count produces a non-negative in-range index"
)]
pub fn sample_alias_table(lights: &[EmissiveLightGpu], u: f32) -> Option<usize> {
    if lights.is_empty() {
        return None;
    }
    let count = lights.len();
    let scaled = u.clamp(0.0, 0.999_999_94) * (count as f32);
    let idx = (scaled.floor() as usize).min(count - 1);
    let frac = scaled - (idx as f32);
    if frac < lights[idx].alias_prob {
        Some(idx)
    } else {
        Some((lights[idx].alias_index as usize).min(count - 1))
    }
}

/// Persistent GPU light table managing active emissive voxel lights alongside
/// the directional sun/celestial light descriptor.
#[derive(Debug)]
pub struct GpuLightTable {
    sources: emitters::Emitters,
    terrain: TerrainSurfaces,
    packed_lights: Vec<EmissiveLightGpu>,
    total_emissive_power: f32,
    emissive_aabb_min_max_flux: [f32; 4],
    emissive_aabb_max_pad: [f32; 4],
    truncated: bool,
    generation: u32,
    last_uploaded_header: Option<LightTableHeader>,
    buffer: wgpu::Buffer,
    buffer_capacity_lights: usize,
}

impl GpuLightTable {
    /// Allocate an empty GPU light table buffer with initial capacity for at
    /// least `initial_capacity` emissive lights.
    #[must_use]
    pub fn new(device: &wgpu::Device, initial_capacity: usize) -> Self {
        let cap = initial_capacity.max(64);
        let buffer = Self::create_buffer(device, cap);
        Self {
            sources: emitters::Emitters::default(),
            terrain: TerrainSurfaces::default(),
            packed_lights: Vec::new(),
            total_emissive_power: 0.0,
            emissive_aabb_min_max_flux: [0.0; 4],
            emissive_aabb_max_pad: [0.0; 4],
            truncated: false,
            generation: 1,
            last_uploaded_header: None,
            buffer,
            buffer_capacity_lights: cap,
        }
    }

    fn create_buffer(device: &wgpu::Device, capacity_lights: usize) -> wgpu::Buffer {
        let header_bytes = std::mem::size_of::<LightTableHeader>();
        let entries_bytes = capacity_lights.max(1) * std::mem::size_of::<EmissiveLightGpu>();
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("restir gpu light table"),
            size: (header_bytes + entries_bytes) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Update extracted emissive voxels for a single chunk.
    pub fn upsert_chunk(&mut self, coord: ChunkCoord, s64: &S64, palette: &[MaterialGpu]) {
        let lighting = chunk_lighting(coord, s64, palette);
        self.terrain.update(coord, &lighting);
        self.sources
            .replace_chunk(coord, lighting.emitters, palette);
    }

    /// Remove all emissive voxels belonging to the chunk.
    pub fn remove_chunk(&mut self, coord: ChunkCoord) {
        self.terrain.remove(coord);
        self.sources.remove_chunk(coord);
    }

    /// Replace all chunk emissive records by scanning packed scene words.
    pub fn rebuild_from_scene_words(&mut self, scene_words: &[u32], palette: &[MaterialGpu]) {
        self.terrain = TerrainSurfaces::default();
        let lights = scene_lighting(scene_words, palette, |coord, lighting| {
            self.terrain.update(coord, lighting);
        });
        self.sources.replace_scene(lights, palette);
    }

    pub(crate) fn has_turf(&self) -> bool {
        !self.terrain.turf.is_empty()
    }

    pub(crate) fn has_subcells(&self) -> bool {
        !self.terrain.subcells.is_empty()
    }

    pub(crate) fn has_bulk_crystals(&self) -> bool {
        !self.terrain.bulk_crystals.is_empty()
    }

    pub(crate) fn has_crystals(&self) -> bool {
        !self.terrain.crystals.is_empty()
    }

    /// Rebuild and upload the GPU light table buffer if dirty, and refresh the
    /// directional sun header. Returns `true` if the emissive light list
    /// generation changed since the previous frame (signalling temporal DI
    /// reservoirs to drop stale light indices).
    pub fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        palette: &[MaterialGpu],
        sun_dir: [f32; 3],
    ) -> bool {
        self.sync_local(
            device,
            queue,
            palette,
            sun_dir,
            SUN_RADIANCE.map(|v| v * sun_strength_for_dir(sun_dir)),
        )
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "packed_lights is truncated to MAX_GPU_EMISSIVE_LIGHTS (16 384), fitting in u32"
    )]
    pub(crate) fn sync_local(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        palette: &[MaterialGpu],
        sun_dir: [f32; 3],
        solar: [f32; 3],
    ) -> bool {
        let changed = self.sources.update(palette, &mut self.packed_lights)
            || self.last_uploaded_header.is_none();
        self.truncated = self.sources.truncated();
        if changed {
            self.rebuild_sampling_distribution();
            self.generation = self.generation.wrapping_add(1).max(1);

            let required_lights = self.packed_lights.len().max(1);
            if required_lights > self.buffer_capacity_lights {
                let next_cap = required_lights
                    .next_power_of_two()
                    .min(MAX_GPU_EMISSIVE_LIGHTS);
                self.buffer = Self::create_buffer(device, next_cap.max(required_lights));
                self.buffer_capacity_lights = next_cap.max(required_lights);
            }

            let entries_offset = std::mem::size_of::<LightTableHeader>() as u64;
            let sentinel = [EmissiveLightGpu::empty()];
            let entries = if self.packed_lights.is_empty() {
                &sentinel[..]
            } else {
                &self.packed_lights
            };
            queue.write_buffer(&self.buffer, entries_offset, cast_slice(entries));
        }

        let header = LightTableHeader::for_irradiance(
            sun_dir,
            self.packed_lights.len() as u32,
            self.total_emissive_power,
            self.generation,
            self.emissive_aabb_min_max_flux,
            self.emissive_aabb_max_pad,
            solar,
        );
        if self.last_uploaded_header != Some(header) {
            queue.write_buffer(&self.buffer, 0, bytes_of(&header));
            self.last_uploaded_header = Some(header);
        }
        changed
    }

    fn rebuild_sampling_distribution(&mut self) {
        self.total_emissive_power = build_alias_table(&mut self.packed_lights);
        if self.packed_lights.is_empty() {
            self.emissive_aabb_min_max_flux = [0.0; 4];
            self.emissive_aabb_max_pad = [0.0; 4];
        } else {
            let mut bmin = [f32::INFINITY; 3];
            let mut bmax = [f32::NEG_INFINITY; 3];
            let mut max_flux = 0.0_f32;
            for light in &self.packed_lights {
                let half = light.radiance_half_extent[3];
                for axis in 0..3 {
                    bmin[axis] = bmin[axis].min(light.pos_power[axis] - half);
                    bmax[axis] = bmax[axis].max(light.pos_power[axis] + half);
                }
                max_flux = max_flux.max(light.pos_power[3]);
            }
            self.emissive_aabb_min_max_flux = [bmin[0], bmin[1], bmin[2], max_flux];
            self.emissive_aabb_max_pad = [bmax[0], bmax[1], bmax[2], 0.0];
        }
    }

    /// Underlying GPU storage buffer (`LightTableHeader` followed by `EmissiveLightGpu` entries).
    #[must_use]
    pub const fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Number of active emissive voxel lights currently packed for GPU sampling.
    #[must_use]
    pub const fn emissive_count(&self) -> usize {
        self.packed_lights.len()
    }

    /// Total luminous power across all packed emissive voxel lights.
    #[must_use]
    pub const fn total_emissive_power(&self) -> f32 {
        self.total_emissive_power
    }

    /// True if the scene exceeded [`MAX_GPU_EMISSIVE_LIGHTS`] and dropped lower-power emitters.
    #[must_use]
    pub const fn is_truncated(&self) -> bool {
        self.truncated
    }

    /// Monotonic generation counter incremented whenever the packed light list changes.
    #[must_use]
    pub const fn generation(&self) -> u32 {
        self.generation
    }

    /// Read-only slice of the packed GPU emissive light entries.
    #[must_use]
    pub fn packed_lights(&self) -> &[EmissiveLightGpu] {
        &self.packed_lights
    }

    /// Returns `true` if at least one emissive light exists whose bounding box
    /// lies within `max_distance_m` of `camera_world_m`.
    #[must_use]
    pub fn has_emissives_within(&self, camera_world_m: [f32; 3], max_distance_m: f32) -> bool {
        if self.packed_lights.is_empty() {
            return false;
        }
        let max_flux = self.emissive_aabb_min_max_flux[3];
        if max_flux <= 1e-6 {
            return false;
        }
        let reach = (max_flux / 0.005).sqrt().min(max_distance_m) + 12.0;
        let mut dist_sq = 0.0_f32;
        for axis in 0..3 {
            let clamped = camera_world_m[axis].clamp(
                self.emissive_aabb_min_max_flux[axis],
                self.emissive_aabb_max_pad[axis],
            );
            let d = camera_world_m[axis] - clamped;
            dist_sq = d.mul_add(d, dist_sq);
        }
        dist_sq <= reach * reach
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};

    use super::{
        DiReservoirGpu, EmissiveLightGpu, FACE_ALL, FACE_NEG_Y, GiReservoirGpu, LightTableHeader,
        RestirParams, build_alias_table, extract_chunk_emissives, sample_alias_table,
    };
    use crate::material_gpu::MaterialGpu;
    use crate::s64::S64Builder;

    fn test_palette() -> Vec<MaterialGpu> {
        vec![
            MaterialGpu::empty(),
            // 1: stone (non-emissive)
            MaterialGpu {
                albedo_roughness: [0.5, 0.5, 0.5, 0.9],
                metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
                absorption_subsurface: [0.0; 4],
                subsurface_color_pad: [0.0; 4],
            },
            // 2: warm lamp (emissive)
            MaterialGpu {
                albedo_roughness: [1.0, 0.7, 0.3, 0.5],
                metallic_emission_opacity_ior: [0.0, 10.0, 1.0, 1.5],
                absorption_subsurface: [0.0; 4],
                subsurface_color_pad: [0.0; 4],
            },
            // 3: dim bioluminescent fungus (emissive)
            MaterialGpu {
                albedo_roughness: [0.2, 0.9, 0.7, 0.7],
                metallic_emission_opacity_ior: [0.0, 1.5, 1.0, 1.5],
                absorption_subsurface: [0.0; 4],
                subsurface_color_pad: [0.0; 4],
            },
        ]
    }

    #[test]
    fn subcell_materials_survive_rebuild_and_single_voxel_edits() {
        use super::{TerrainSurfaces, chunk_lighting, scene_lighting};
        use crate::arena::SceneArena;
        let coord = ChunkCoord { x: -1, y: 0, z: 3 };
        let mut cells: Box<[u16; CHUNK_VOLUME]> =
            vec![1; CHUNK_VOLUME].into_boxed_slice().try_into().unwrap();
        let mut builder = S64Builder::new();
        let mut arena = SceneArena::default();
        let mut palette = [MaterialGpu::empty(); 3];
        let mut terrain = TerrainSurfaces::default();
        let solid = builder.build_for_chunk_material(&cells);
        cells[CHUNK_VOLUME - 1] = 2;
        let detail = builder.build_for_chunk_material(&cells);
        arena.upsert_chunk(coord, &detail).unwrap();
        // Partial liquid, broad leaves, turf and needles. None of
        // these needs an emissive or crystalline entry in the palette.
        for class in [-0.5, 1.0, 3.0, 17.0] {
            palette[2].subsurface_color_pad[3] = class;
            scene_lighting(arena.words(), &palette, |p, lighting| {
                terrain.update(p, lighting);
            });
            assert!(terrain.subcells.contains(&coord));
            terrain.update(coord, &chunk_lighting(coord, &solid, &palette));
            assert!(terrain.subcells.is_empty());
        }
    }

    #[test]
    fn terrain_surfaces_follow_edits_and_coarse_replacements() {
        use super::{TerrainSurfaces, chunk_lighting};
        use crate::material_gpu::{MATERIAL_FLAG_CRYSTAL_ICE, MATERIAL_FLAG_GRASS_TURF};

        let mut palette = [MaterialGpu::empty(); 3];
        palette[1].subsurface_color_pad[3] = MATERIAL_FLAG_CRYSTAL_ICE;
        palette[1].metallic_emission_opacity_ior[2] = 0.45;
        palette[2].subsurface_color_pad[3] = MATERIAL_FLAG_GRASS_TURF;
        let coord = ChunkCoord { x: 0, y: 0, z: -1 };
        let second = ChunkCoord { x: 1, ..coord };
        let mut builder = S64Builder::new();
        let mut terrain = TerrainSurfaces::default();
        let cells = std::array::from_fn(|i| if LocalPos::from_index(i).x < 16 { 1 } else { 2 });
        let solid = builder.build_for_chunk_material(&cells);
        terrain.update(coord, &chunk_lighting(coord, &solid, &palette));
        assert!(terrain.bulk_crystals.contains(&coord));
        for lod in [solid.to_l1(), solid.to_l0()] {
            terrain.update(coord, &chunk_lighting(coord, &lod, &palette));
            assert!(terrain.crystals.contains(&coord));
            assert!(terrain.turf.contains(&coord));
            assert!(terrain.subcells.contains(&coord));
            assert!(terrain.bulk_crystals.is_empty());
        }
        terrain.update(second, &chunk_lighting(second, &solid, &palette));
        let pane = std::array::from_fn(|i| u16::from(LocalPos::from_index(i).z == 0));
        let sheet = builder.build_for_chunk_material(&pane);
        terrain.update(coord, &chunk_lighting(coord, &sheet, &palette));
        assert!(!terrain.turf.contains(&coord));
        assert!(terrain.bulk_crystals.contains(&second));
        terrain.remove(second);
        assert!(terrain.bulk_crystals.is_empty());
        assert!(terrain.turf.is_empty());
        assert!(terrain.subcells.is_empty());
        assert!(terrain.crystals.contains(&coord));
        palette[1].metallic_emission_opacity_ior[2] = 1.0;
        terrain.update(coord, &chunk_lighting(coord, &sheet, &palette));
        assert!(terrain.crystals.is_empty());
    }

    #[test]
    fn sunlight_tracks_the_local_horizon_on_both_hemispheres() {
        let air = crate::PlanetAtmosphereConfig::earth_like().to_gpu([0; 3], [0.0; 3]);
        let light = |up: [f32; 3]| {
            super::LightTableHeader::for_irradiance(
                [1.0, 0.0, 0.0],
                0,
                0.0,
                0,
                [0.0; 4],
                [0.0; 4],
                air.sunlight(up[0]),
            )
        };
        let noon = light([1.0, 0.0, 0.0]);
        let midnight = light([-1.0, 0.0, 0.0]);
        assert_eq!(noon.directional_count, 1);
        for (actual, expected) in noon.sun_radiance_power.iter().zip(super::SUN_RADIANCE) {
            assert!((actual - expected).abs() < 0.05 * expected);
        }
        assert_eq!(midnight.directional_count, 0);
        assert_eq!(midnight.sun_radiance_power, [0.0; 4]);
    }

    #[test]
    fn gpu_structs_match_wgsl_alignment_and_sizes() {
        assert_eq!(std::mem::size_of::<LightTableHeader>(), 80);
        assert_eq!(std::mem::size_of::<EmissiveLightGpu>(), 48);
        assert_eq!(std::mem::size_of::<RestirParams>(), 32);
        assert_eq!(std::mem::size_of::<DiReservoirGpu>(), 16);
        assert_eq!(std::mem::size_of::<GiReservoirGpu>(), 48);
    }

    #[test]
    fn extract_emissives_culls_buried_voxels_and_tracks_exposed_faces() {
        let palette = test_palette();
        let mut builder = S64Builder::new();
        let mut voxels: Box<[u16; CHUNK_VOLUME]> = vec![0u16; CHUNK_VOLUME]
            .into_boxed_slice()
            .try_into()
            .expect("chunk volume matches");

        // 1. Free-floating emissive block at (10, 10, 10) -> all 6 faces exposed.
        voxels[LocalPos::new(10, 10, 10).to_index()] = 2;

        // 2. Completely buried emissive block at (20, 20, 20) surrounded by stone -> culled!
        for dz in 19..=21u8 {
            for dy in 19..=21u8 {
                for dx in 19..=21u8 {
                    voxels[LocalPos::new(dx, dy, dz).to_index()] = 1;
                }
            }
        }
        voxels[LocalPos::new(20, 20, 20).to_index()] = 2;

        // 3. Ceiling lamp at (5, 14, 5) surrounded on 5 sides by stone, open only on -Y.
        for dz in 4..=6u8 {
            for dx in 4..=6u8 {
                voxels[LocalPos::new(dx, 14, dz).to_index()] = 1;
                voxels[LocalPos::new(dx, 15, dz).to_index()] = 1;
            }
        }
        voxels[LocalPos::new(5, 14, 5).to_index()] = 2;

        let s64 = builder.build_for_chunk_material(&voxels);
        let lights = extract_chunk_emissives(ChunkCoord { x: 0, y: 0, z: -1 }, &s64, &palette);
        assert_eq!(
            lights.len(),
            2,
            "buried emissive voxel must be culled, keeping only floating + ceiling lamp"
        );

        let floating = lights
            .iter()
            .find(|l| (l.world_center[0] - 10.5).abs() < 1e-4)
            .expect("floating lamp extracted");
        assert_eq!(floating.face_mask, FACE_ALL);
        assert_eq!(floating.world_center, [10.5, 10.5, -21.5]);

        let ceiling = lights
            .iter()
            .find(|l| (l.world_center[0] - 5.5).abs() < 1e-4)
            .expect("ceiling lamp extracted");
        assert_eq!(ceiling.face_mask, FACE_NEG_Y);
    }

    fn voxel_center(index: u16) -> [f32; 3] {
        let local = LocalPos::from_index(usize::from(index));
        [local.x, local.y, local.z].map(|c| f32::from(c) + 0.5)
    }

    #[test]
    fn overflow_keeps_the_brightest_lights_in_deterministic_order() {
        use super::{MAX_GPU_EMISSIVE_LIGHTS, RawEmissiveVoxel, emitters::Emitters};
        // Equal-power layers in reverse spatial order. The cutoff
        // intersects a layer, so all three position components matter.
        let palette = test_palette();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let sources: Vec<_> = (0..u16::try_from(MAX_GPU_EMISSIVE_LIGHTS * 2).unwrap())
            .rev()
            .map(|i| RawEmissiveVoxel {
                world_center: voxel_center(i),
                material_id: 2,
                face_mask: (1 << (1 + i % 5)) - 1,
                half_extent: 0.5,
                area_scale: 1.0,
            })
            .collect();
        let mut expected = sources.clone();
        expected.sort_by(|a, b| {
            b.face_mask
                .count_ones()
                .cmp(&a.face_mask.count_ones())
                .then_with(|| a.world_center.partial_cmp(&b.world_center).unwrap())
        });
        let mut catalog = Emitters::default();
        let mut lights = Vec::new();
        catalog.replace_chunk(coord, sources, &palette);
        assert!(catalog.update(&palette, &mut lights));
        assert!(catalog.truncated());
        assert_eq!(lights.len(), MAX_GPU_EMISSIVE_LIGHTS);
        for (light, raw) in lights.iter().zip(&expected) {
            assert_eq!(light.pos_power[..3], raw.world_center);
            assert_eq!(light.face_mask, raw.face_mask);
        }

        build_alias_table(&mut lights);
        let original = lights.clone();
        let next = ChunkCoord { x: 1, ..coord };
        let mut newcomer = RawEmissiveVoxel {
            world_center: [32.5, 0.5, 0.5],
            material_id: 3,
            face_mask: 1,
            ..expected[0]
        };
        catalog.replace_chunk(next, vec![newcomer], &palette);
        assert!(!catalog.update(&palette, &mut lights));
        assert_eq!(lights, original);
        newcomer.material_id = 2;
        newcomer.face_mask = FACE_ALL;
        catalog.replace_chunk(next, vec![newcomer], &palette);
        assert!(catalog.update(&palette, &mut lights));
        assert_eq!(lights[0].pos_power[..3], newcomer.world_center);
        catalog.remove_chunk(next);
        assert!(catalog.update(&palette, &mut lights));
        build_alias_table(&mut lights);
        assert_eq!(lights, original);
        // Below the cap the original S64 order is used.
        expected.truncate(MAX_GPU_EMISSIVE_LIGHTS);
        expected.reverse();
        catalog.replace_chunk(coord, expected.clone(), &palette);
        assert!(catalog.update(&palette, &mut lights));
        assert!(!catalog.truncated());
        assert!(
            lights
                .iter()
                .zip(&expected)
                .all(|(l, r)| l.pos_power[..3] == r.world_center)
        );

        build_alias_table(&mut lights);
        let traversal = lights.clone();
        newcomer.material_id = 3;
        newcomer.face_mask = 1;
        catalog.replace_chunk(next, vec![newcomer], &palette);
        assert!(catalog.update(&palette, &mut lights));
        assert!(catalog.truncated());
        build_alias_table(&mut lights);
        assert_eq!(lights, original);
        catalog.remove_chunk(next);
        assert!(catalog.update(&palette, &mut lights));
        assert!(!catalog.truncated());
        build_alias_table(&mut lights);
        assert_eq!(lights, traversal);
    }

    #[test]
    fn distinct_sources_survive_coincident_world_coordinates_and_chunk_eviction() {
        use super::{
            FACE_NEG_X, FACE_POS_X, MAX_GPU_EMISSIVE_LIGHTS, RawEmissiveVoxel, emitters::Emitters,
        };
        let palette = test_palette();
        let mut catalog = Emitters::default();
        let mut lights = Vec::new();
        let a = ChunkCoord {
            x: 1 << 23,
            y: 0,
            z: 0,
        };
        let b = ChunkCoord { x: a.x + 1, ..a };
        let raw = RawEmissiveVoxel {
            world_center: [268_435_488.0, 0.5, 0.5],
            material_id: 2,
            face_mask: FACE_ALL,
            half_extent: 0.5,
            area_scale: 1.0,
        };
        // Force the ranked path. Both distant lights outrank the dim layer
        // despite sharing their rounded centre and radiant power.
        let origin = ChunkCoord { x: 0, ..a };
        let dim = (0..u16::try_from(MAX_GPU_EMISSIVE_LIGHTS).unwrap())
            .map(|i| RawEmissiveVoxel {
                world_center: voxel_center(i),
                material_id: 3,
                ..raw
            })
            .collect();
        catalog.replace_chunk(origin, dim, &palette);
        catalog.replace_chunk(
            b,
            vec![RawEmissiveVoxel {
                face_mask: FACE_NEG_X,
                ..raw
            }],
            &palette,
        );
        catalog.replace_chunk(
            a,
            vec![RawEmissiveVoxel {
                face_mask: FACE_POS_X,
                ..raw
            }],
            &palette,
        );
        assert!(catalog.update(&palette, &mut lights));
        assert_eq!(lights[0].face_mask, FACE_POS_X);
        assert_eq!(lights[1].face_mask, FACE_NEG_X);
        catalog.remove_chunk(a);
        assert!(catalog.update(&palette, &mut lights));
        assert!(catalog.truncated());
        assert_eq!(lights[0].face_mask, FACE_NEG_X);
        assert_eq!(lights[1].face_mask, FACE_ALL);
        catalog.remove_chunk(b);
        assert!(catalog.update(&palette, &mut lights));
        assert!(!catalog.truncated());
        assert_eq!(lights.len(), MAX_GPU_EMISSIVE_LIGHTS);
        catalog.remove_chunk(origin);
        assert!(catalog.update(&palette, &mut lights));
        assert_eq!(lights, [] as [EmissiveLightGpu; 0]);
    }

    #[test]
    fn rebuilding_the_alias_table_resets_the_last_unpaired_entry() {
        let mut lights = [EmissiveLightGpu::empty(); 2];
        lights[0].pos_power[3] = 3.0;
        lights[1].pos_power[3] = 1.0;
        build_alias_table(&mut lights);
        lights[0].pos_power[3] = 1.0;
        build_alias_table(&mut lights);
        assert_eq!(sample_alias_table(&lights, 0.125), Some(0));
        assert_eq!(sample_alias_table(&lights, 0.875), Some(1));
    }

    #[test]
    fn walker_alias_table_matches_exact_power_distribution() {
        const SAMPLES: u32 = 100_000;
        let powers = [1.0f32, 3.0, 12.0, 0.5, 7.5, 25.0, 2.0, 9.0];
        let mut lights: Vec<EmissiveLightGpu> = powers
            .iter()
            .enumerate()
            .map(|(i, &p)| EmissiveLightGpu {
                pos_power: [
                    f32::from(u16::try_from(i).expect("small index")),
                    0.0,
                    0.0,
                    p,
                ],
                radiance_half_extent: [1.0, 1.0, 1.0, 0.5],
                alias_prob: 1.0,
                alias_index: 0,
                face_mask: FACE_ALL,
                area_scale: 1.0,
            })
            .collect();

        let total = build_alias_table(&mut lights);
        assert!((total - 60.0).abs() < 1e-4);

        // Stratified uniform sweep over [0, 1) integrates exact alias probabilities.
        let mut counts = vec![0u32; powers.len()];
        for i in 0..SAMPLES {
            let u = (f64::from(i) + 0.5) / f64::from(SAMPLES);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "unit-interval stratified sample fits in f32"
            )]
            let idx = sample_alias_table(&lights, u as f32).expect("valid index");
            counts[idx] += 1;
        }
        for (i, &p) in powers.iter().enumerate() {
            let expected = f64::from(p) / f64::from(total);
            let observed = f64::from(counts[i]) / f64::from(SAMPLES);
            assert!(
                (observed - expected).abs() < 2e-3,
                "light {i}: expected prob {expected:.4}, observed {observed:.4}"
            );
        }
    }
}
