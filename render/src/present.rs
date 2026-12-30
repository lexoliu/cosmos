//! Compute-only render graph, zero-allocation DRS texture pool, STBN sampling,
//! temporal-spatial denoising, `ComputeTAAU`, and headless frame readback.

mod bindings;
mod crystal;
#[cfg(all(target_os = "macos", feature = "metalfx"))]
#[allow(unsafe_code)]
mod metalfx;

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable, cast_slice};
use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::voxel::MaterialId;
use wgpu::util::DeviceExt as _;

use crate::arena::{ArenaError, ArenaFlushStats, GpuSceneArena};
use crate::atmosphere::{AtmosphereSystem, PlanetAtmosphereConfig, WeatherTexel};
use crate::drs::{
    BodyMotionRegion, DrsFrameControl, FrameTimestampSpan, GpuFrameTimer, halton_jitter,
    sharpen_for_scale,
};
use crate::dynamic_bodies::{
    DynamicBodyError, DynamicBodyFlushStats, DynamicBodyTransform, GpuDynamicBodyManager,
};
use crate::impostor::PlanetImpostorGpu;
use crate::kulla_conty::KullaContyLut;
use crate::material_gpu::MaterialGpu;
use crate::particles::{ParticleEmitterRequest, ParticleSystem};
use crate::platform::UpscalerBackend;
use crate::probe::{InteractionProbe, ProbeReadback};
use crate::reference::{
    LinearHdrImage, ReferenceCamera, ReferenceConfig, ReferenceRenderer, ReferenceScreenshot,
};
use crate::restir::{
    DEFAULT_DI_INITIAL_CANDIDATES, DEFAULT_DI_MAX_TEMPORAL_M, DEFAULT_GI_MAX_TEMPORAL_M,
    DiReservoirGpu, GiReservoirGpu, GpuLightTable, RestirParams,
};
use crate::s64::S64;
use crate::shader::{resolve_for_features, sources};
use crate::stbn::StbnTexture;
use crate::upscale::{ComputeTAAU, TemporalUpscaleInputs, TemporalUpscaler};
use crate::{DynamicResolutionController, GpuContext, QualityTier, RenderScale};
pub(crate) use bindings::HistoryBindings;
use crystal::CrystalPipelines;

/// A linear HDR frame needs no display transform. Copies also work on
/// drawables that lack storage-write support.
struct LinearTarget<'a> {
    frame: &'a wgpu::Texture,
    timer: &'a mut GpuFrameTimer,
}

impl LinearTarget<'_> {
    fn can_copy(&self) -> bool {
        self.frame.usage().contains(wgpu::TextureUsages::COPY_DST)
    }

    fn copy_from(&self, encoder: &mut wgpu::CommandEncoder, source: &wgpu::TextureView) {
        encoder.copy_texture_to_texture(
            source.texture().as_image_copy(),
            self.frame.as_image_copy(),
            self.frame.size(),
        );
    }
}

trait PresentUpscaler: TemporalUpscaler {
    /// Return true when the frame no longer needs a display resolve.
    fn reconstruct(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &TemporalUpscaleInputs<'_>,
        target: Option<LinearTarget<'_>>,
    ) -> bool;
}

impl PresentUpscaler for ComputeTAAU {
    fn reconstruct(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &TemporalUpscaleInputs<'_>,
        target: Option<LinearTarget<'_>>,
    ) -> bool {
        // Keep the history for reprojection even when the output is linear.
        let Some(target) = target.filter(LinearTarget::can_copy) else {
            self.encode(device, queue, encoder, inputs);
            return false;
        };
        self.encode_timed(device, queue, encoder, inputs, target.timer.end_writes());
        target.copy_from(encoder, self.output_view());
        true
    }
}

/// Minimum allowed vertical camera field of view in degrees.
pub const MIN_CAMERA_FOV_DEGREES: f32 = 60.0;
/// Maximum allowed vertical camera field of view in degrees.
pub const MAX_CAMERA_FOV_DEGREES: f32 = 120.0;
/// Default vertical camera field of view in degrees (~108.9 deg).
pub const DEFAULT_CAMERA_FOV_DEGREES: f32 = (2.0_f32 * 0.95).to_degrees();

const IN_GAME_PRESET: u32 = 1;
const LARGE_VOXEL_PRESET: u32 = 2;

const fn is_scene_preset(preset: u32) -> bool {
    preset == IN_GAME_PRESET || preset == LARGE_VOXEL_PRESET
}

/// Iterations the a-trous filter is allocated for. The highest tier's count --
/// buffers are made once at this size so a quality change is a uniform write
/// rather than an allocation.
const MAX_DENOISE_PASSES: u32 = QualityTier::HIGH.denoise_passes;
/// Maximum bloom pyramid depth allocated once in the fixed DRS texture pool
/// (`4` used on Standard, `6` on High per Spec 05).
const MAX_BLOOM_MIPS: usize = 6;
const DEFAULT_WATER_MATERIAL_ID: u32 = 5;
// One path per lane, plus a second bank when diagonal sampling is enabled.
const INTERFACE_PATH_SLOTS: [f64; 2] = [32.0, 64.0];
const DEFAULT_DELTA_TIME_S: f32 = 1.0 / 60.0;
const EXPOSURE_HISTOGRAM_BINS: usize = 64;

/// Mirrors `Params` in `assets/shaders/common/types.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct Params {
    width: u32,
    height: u32,
    preset: u32,
    frame_index: u32,
    exposure: f32,
    shadow_taps: u32,
    water_pair_fraction: f32,
    motion_stride_words: u32,
    camera_x: i32,
    camera_y: i32,
    camera_z: i32,
    history_valid: u32,
    /// Sub-voxel eye offset from the voxel above. Kept separate from the
    /// integer part so precision does not decay with distance from the origin.
    camera_frac_x: f32,
    camera_frac_y: f32,
    camera_frac_z: f32,
    reflection_bounces: u32,
    camera_right: [f32; 3],
    camera_fov_degrees: f32,
    camera_forward: [f32; 3],
    delta_time_s: f32,
    sun_dir_x: f32,
    sun_dir_y: f32,
    sun_dir_z: f32,
    time_s: f32,
    jitter_x: f32,
    jitter_y: f32,
    prev_jitter_x: f32,
    prev_jitter_y: f32,
    prev_camera_x: i32,
    prev_camera_y: i32,
    prev_camera_z: i32,
    prev_width: u32,
    prev_camera_frac_x: f32,
    prev_camera_frac_y: f32,
    prev_camera_frac_z: f32,
    prev_height: u32,
    prev_camera_right: [f32; 3],
    prev_camera_fov_degrees: f32,
    prev_camera_forward: [f32; 3],
    cloud_steps: u32,
    water_material_id: u32,
    wind_x: f32,
    wind_z: f32,
    wind_strength: f32,
    target_voxel_x: i32,
    target_voxel_y: i32,
    target_voxel_z: i32,
    scene_flags: u32,
    local_up: [f32; 3],
    wind_y: f32,
    camera_voxel_from_center: [f32; 3],
    radial_frame: u32,
    solar: [f32; 3],
    first_liquid_layer: u32,
    sky_filter: [f32; 3],
    surface_gravity_m_s2: f32,
    turf: [f32; 4],
    sky_plane: [f32; 4],
}

impl Params {
    // Shared with common/types.wgsl.
    const SELECTION: u32 = 1;
    const DYNAMIC_BODIES: u32 = 2;
    const SUBMERGED: u32 = 4;
    const LIGHTING_HISTORY: u32 = 8;
    const INTERLEAVED_ROWS: u32 = 16;
    const WIDE_INTERFACE: u32 = 32;
    const MIN_LIGHT_SAMPLES: u32 = 64;
    const SURFACE_MAP: u32 = 128;
    const NEAR_FIELD: u32 = 256;
    const NO_TURF: u32 = 512;
    const COMPACT: u32 = 1024;

    pub(crate) fn for_reference(
        width: u32,
        height: u32,
        camera: &ReferenceCamera,
        exposure: f32,
    ) -> Self {
        let (right, forward) =
            crate::reference::camera_axes(camera.frame, camera.yaw_radians, camera.pitch_radians);
        Self {
            width,
            height,
            preset: IN_GAME_PRESET,
            frame_index: 0,
            exposure,
            shadow_taps: 1,
            water_pair_fraction: 0.0,
            motion_stride_words: 0,
            camera_x: camera.origin[0],
            camera_y: camera.origin[1],
            camera_z: camera.origin[2],
            history_valid: 0,
            camera_frac_x: camera.offset[0],
            camera_frac_y: camera.offset[1],
            camera_frac_z: camera.offset[2],
            reflection_bounces: QualityTier::HIGH.reflection_bounces,
            camera_right: right,
            camera_forward: forward,
            camera_fov_degrees: camera.fov_degrees,
            delta_time_s: DEFAULT_DELTA_TIME_S,
            sun_dir_x: camera.sun_direction[0],
            sun_dir_y: camera.sun_direction[1],
            sun_dir_z: camera.sun_direction[2],
            time_s: 0.0,
            jitter_x: 0.0,
            jitter_y: 0.0,
            prev_jitter_x: 0.0,
            prev_jitter_y: 0.0,
            prev_camera_x: camera.origin[0],
            prev_camera_y: camera.origin[1],
            prev_camera_z: camera.origin[2],
            prev_width: width,
            prev_camera_frac_x: camera.offset[0],
            prev_camera_frac_y: camera.offset[1],
            prev_camera_frac_z: camera.offset[2],
            prev_height: height,
            prev_camera_right: right,
            prev_camera_forward: forward,
            prev_camera_fov_degrees: camera.fov_degrees,
            cloud_steps: QualityTier::HIGH.cloud_steps,
            water_material_id: DEFAULT_WATER_MATERIAL_ID,
            wind_x: 0.0,
            wind_z: 0.0,
            wind_strength: 0.0,
            target_voxel_x: 0,
            target_voxel_y: 0,
            target_voxel_z: 0,
            // Bit 0 = selection outline (off in reference), bit 1 = allow dynamic bodies.
            scene_flags: Self::DYNAMIC_BODIES,
            local_up: [0.0, 1.0, 0.0],
            wind_y: 0.0,
            camera_voxel_from_center: [0.0; 3],
            radial_frame: 0,
            solar: crate::restir::SUN_RADIANCE
                .map(|v| v * crate::restir::sun_strength_for_dir(camera.sun_direction)),
            // Standalone reference scenes accept an external palette.
            // Only index zero is known to be empty without reading it.
            first_liquid_layer: 1,
            sky_filter: [1.0; 3],
            turf: crate::PlanetSurfaceSample::TURF,
            sky_plane: [0.0; 4],
            surface_gravity_m_s2: PlanetAtmosphereConfig::earth_like().surface_gravity_m_s2,
        }
    }
}

/// Inputs that determine the active bloom pyramid and the energy
/// carried by its first level.
#[derive(Debug, Clone, Copy, PartialEq)]
struct BloomSettings {
    extent: (u32, u32),
    scale: RenderScale,
    levels: usize,
    exposure: f32,
}

/// Mirrors `DenoiseParams` in `assets/shaders/denoise.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DenoiseParams {
    stride: i32,
    /// `0` = temporal reprojection + disocclusion clamp, `1` = à-trous spatial.
    mode: u32,
    _pad0: u32,
    _pad1: u32,
}

impl DenoiseParams {
    const fn temporal() -> Self {
        Self {
            stride: 0,
            mode: 0,
            _pad0: 0,
            _pad1: 0,
        }
    }

    /// Spatial à-trous stride for iteration `pass` (`1, 2, 4, 8, 16`).
    const fn for_pass(pass: u32) -> Self {
        Self {
            stride: 1 << pass,
            mode: 1,
            _pad0: 0,
            _pad1: 0,
        }
    }
}

/// Both passes over an adjacent pair use the same active subrectangles.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BloomMipParams {
    larger: [u32; 2],
    smaller: [u32; 2],
    weight: f32,
    exposure: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
struct UpscaleParams {
    render_width: u32,
    render_height: u32,
    output_width: u32,
    output_height: u32,
    output_bytes_per_row: u32,
    map_to_sdr: u32,
    _padding: [u32; 2],
}

#[derive(Debug)]
struct ResolvePipeline {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    output_binding: u32,
}

impl ResolvePipeline {
    fn new(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        entry: &str,
        output: wgpu::BindGroupLayoutEntry,
    ) -> Self {
        let output_binding = output.binding;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("presentation resolve"),
            entries: &[
                texture_entry(0, wgpu::TextureSampleType::Float { filterable: false }),
                uniform_buffer_entry(1),
                output,
            ],
        });
        let pipeline = make_pipeline_entry(device, "presentation resolve", &layout, shader, entry);
        Self {
            layout,
            pipeline,
            output_binding,
        }
    }
}

/// Tightly packed 8-bit sRGB RGB frame read back from an 8-bit presenter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresentedRgbFrame {
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Interleaved RGB bytes (`width * height * 3`).
    pub rgb: Vec<u8>,
}

/// Raw surface-format output buffer read back from the present upscale pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresentedSurfaceBytes {
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Bytes per pixel (4 for 8-bit sRGB, 8 for `Rgba16Float`).
    pub bytes_per_pixel: u32,
    /// Padded row stride in bytes aligned to `COPY_BYTES_PER_ROW_ALIGNMENT`.
    pub bytes_per_row: u32,
    /// Raw surface bytes (`bytes_per_row * height`).
    pub bytes: Vec<u8>,
}

/// Linear scRGB HDR frame decoded from an `Rgba16Float` surface readback.
#[derive(Debug, Clone, PartialEq)]
pub struct PresentedHdrFrame {
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Decoded linear scRGB RGBA float pixels (`width * height`).
    pub rgba: Vec<[f32; 4]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FormatKind {
    Bgra8Srgb,
    Rgba8Srgb,
    Rgba16Float,
}

impl FormatKind {
    fn from_surface_format(format: wgpu::TextureFormat) -> Self {
        match format {
            wgpu::TextureFormat::Rgba16Float => Self::Rgba16Float,
            wgpu::TextureFormat::Bgra8UnormSrgb => Self::Bgra8Srgb,
            wgpu::TextureFormat::Rgba8UnormSrgb => Self::Rgba8Srgb,
            other => panic!("unsupported surface format for compute presenter: {other:?}"),
        }
    }

    const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Bgra8Srgb | Self::Rgba8Srgb => 4,
            Self::Rgba16Float => 8,
        }
    }

    const fn render_texture_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Bgra8Srgb | Self::Rgba8Srgb => wgpu::TextureFormat::Rgba8Unorm,
            Self::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
        }
    }
}

#[derive(Default)]
struct FrameDiagnostics<'a> {
    profiler: Option<&'a mut PassTimestampRecorder>,
    lighting: Option<LightingReadback<'a>>,
}

// The GPU copy has to precede the water and atmosphere passes, which
// reuse the opaque attachment. Cloning a wgpu handle retains the texture.
struct LightingReadback<'a> {
    source: wgpu::Texture,
    target: wgpu::TexelCopyBufferInfo<'a>,
    extent: wgpu::Extent3d,
}

impl LightingReadback<'_> {
    fn encode(self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_texture_to_buffer(self.source.as_image_copy(), self.target, self.extent);
    }
}

/// Per-pass GPU timestamp recorder used only by [`ComputePresenter::profile_pass_timings`].
struct PassTimestampRecorder {
    query_set: wgpu::QuerySet,
    labels: Vec<String>,
}

impl PassTimestampRecorder {
    const MAX_PASSES: u32 = 64;

    fn new(device: &wgpu::Device) -> Self {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("cosmos pass profiler queries"),
            ty: wgpu::QueryType::Timestamp,
            count: Self::MAX_PASSES * 2,
        });
        Self {
            query_set,
            labels: Vec::with_capacity(Self::MAX_PASSES as usize),
        }
    }

    fn next_writes(&mut self, label: &str) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let pass_idx = u32::try_from(self.labels.len()).ok()?;
        if pass_idx >= Self::MAX_PASSES {
            return None;
        }
        self.labels.push(label.to_owned());
        let base = pass_idx * 2;
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(base),
            end_of_pass_write_index: Some(base + 1),
        })
    }

    fn finish_and_read(
        self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut encoder: wgpu::CommandEncoder,
    ) -> Vec<(String, f32)> {
        let count = u32::try_from(self.labels.len()).unwrap_or(0) * 2;
        if count == 0 {
            return Vec::new();
        }
        let bytes = u64::from(count) * 8;
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cosmos pass profiler resolve"),
            size: bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cosmos pass profiler readback"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.resolve_query_set(&self.query_set, 0..count, &resolve, 0);
        encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, bytes);
        queue.submit(Some(encoder.finish()));

        let (tx, rx) = flume::bounded(1);
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll pass profiler");
        rx.recv()
            .expect("pass profiler channel")
            .expect("pass profiler map");

        let period_ns = f64::from(queue.get_timestamp_period());
        let view = readback.slice(..).get_mapped_range();
        let ticks: &[u64] = bytemuck::cast_slice(&view);
        let mut out = Vec::with_capacity(self.labels.len());
        for (i, label) in self.labels.into_iter().enumerate() {
            let dt = ticks[i * 2 + 1].saturating_sub(ticks[i * 2]);
            #[expect(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            let ms = ((dt as f64 * period_ns) / 1_000_000.0) as f32;
            out.push((label, ms));
        }
        drop(view);
        readback.unmap();
        out
    }
}

// Adjacent dispatches share one encoder pass. Leave boundaries between
// independent ray workloads so the driver can schedule them concurrently.
// The profiler measures a single dispatch or a dependent sequence as a unit.
trait GraphEncoder {
    fn batch<'a>(
        &'a mut self,
        encoder: &'a mut wgpu::CommandEncoder,
        label: &str,
    ) -> impl GraphPass + 'a;
}

struct Batched;

impl GraphEncoder for Batched {
    fn batch<'a>(
        &'a mut self,
        encoder: &'a mut wgpu::CommandEncoder,
        label: &str,
    ) -> impl GraphPass + 'a {
        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        })
    }
}

impl GraphEncoder for PassTimestampRecorder {
    fn batch<'a>(
        &'a mut self,
        encoder: &'a mut wgpu::CommandEncoder,
        _label: &str,
    ) -> impl GraphPass + 'a {
        ProfiledPass {
            encoder,
            recorder: self,
        }
    }
}

trait GraphPass {
    fn sequence(&mut self, label: &str, encode: impl FnOnce(&mut wgpu::ComputePass<'_>));

    fn dispatch(
        &mut self,
        label: &str,
        pipeline: &wgpu::ComputePipeline,
        bindings: &wgpu::BindGroup,
        groups: (u32, u32),
    ) {
        self.sequence(label, |pass| {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bindings, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        });
    }

    fn tiles(
        &mut self,
        label: &str,
        pipeline: &wgpu::ComputePipeline,
        bindings: &wgpu::BindGroup,
        extent: (u32, u32),
    ) {
        self.dispatch(
            label,
            pipeline,
            bindings,
            (extent.0.div_ceil(8), extent.1.div_ceil(8)),
        );
    }
}

impl GraphPass for wgpu::ComputePass<'_> {
    fn sequence(&mut self, _label: &str, encode: impl FnOnce(&mut wgpu::ComputePass<'_>)) {
        encode(self);
    }
}

struct ProfiledPass<'a> {
    encoder: &'a mut wgpu::CommandEncoder,
    recorder: &'a mut PassTimestampRecorder,
}

impl GraphPass for ProfiledPass<'_> {
    fn sequence(&mut self, label: &str, encode: impl FnOnce(&mut wgpu::ComputePass<'_>)) {
        encode(
            &mut self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: self.recorder.next_writes(label),
                }),
        );
    }
}

/// Active DRS sub-viewport dimensions derived from `(render_width, render_height)`.
#[derive(Debug, Clone, Copy)]
struct ActiveSubExtents {
    full: (u32, u32),
    half: (u32, u32),
    quarter: (u32, u32),
    bloom_mips: [(u32, u32); MAX_BLOOM_MIPS],
}

impl ActiveSubExtents {
    fn from_render(render_width: u32, render_height: u32) -> Self {
        let w = render_width.max(1);
        let h = render_height.max(1);
        let half = ((w / 2).max(1), (h / 2).max(1));
        let mut bloom_mips = [(1, 1); MAX_BLOOM_MIPS];
        bloom_mips[0] = half;
        for i in 1..MAX_BLOOM_MIPS {
            bloom_mips[i] = (
                (bloom_mips[i - 1].0 / 2).max(1),
                (bloom_mips[i - 1].1 / 2).max(1),
            );
        }
        Self {
            full: (w, h),
            half,
            quarter: bloom_mips[1],
            bloom_mips,
        }
    }
}

/// Fixed render-graph texture pool pre-allocated once at maximum dimensions.
///
/// DRS adjustments up to native resolution dispatch over active sub-viewports
/// inside these textures without destroying or reallocating any GPU texture.
#[derive(Debug)]
struct GraphTextures {
    // A new pool must touch the lighting resources before the first
    // transition to air, even when the saved camera starts underwater.
    lighting_pending: bool,
    bindings: bindings::GraphBindings,
    allocated_width: u32,
    allocated_height: u32,
    /// Ping-pong current/previous `position_depth` (`rgba32float`).
    pos_depth_views: [wgpu::TextureView; 2],
    /// Ping-pong current/previous `normal_material` (`rgba32uint`).
    normal_material_views: [wgpu::TextureView; 2],
    /// Packed `rg16float` (`pack2x16float`) motion vector staging buffer copied
    /// via DMA into `motion` each frame so `raymarch.wgsl` stays core WGSL.
    motion_pack: wgpu::Buffer,
    motion_bytes_per_row: u32,
    /// Genuine `Rg16Float` screen-space motion vector attachment.
    motion: wgpu::Texture,
    motion_view: wgpu::TextureView,
    shadow_mask_view: wgpu::TextureView,
    di_out: wgpu::Texture,
    di_out_view: wgpu::TextureView,
    /// Ping-pong per-32x32-tile active emissive mask (`r32uint` texture) cleared
    /// before `restir_di_temporal`, read from previous frame by `restir_di_temporal`,
    /// and checked from current frame by `restir_di_spatial`.
    di_active_tiles: [wgpu::Texture; 2],
    di_active_tiles_views: [wgpu::TextureView; 2],
    di_active_tiles_zero: wgpu::Buffer,
    di_active_tiles_bytes_per_row: u32,
    di_active_tiles_dims: (u32, u32),
    // Persist temporal samples. Spatial reuse resolves straight to radiance
    // so that neighbouring samples never feed back into the next frame.
    di_reservoirs: [wgpu::Buffer; 2],
    gi_reservoirs: [wgpu::Buffer; 2],
    hdr_scratch_view: wgpu::TextureView,
    hdr_scene_view: wgpu::TextureView,
    underwater_light: wgpu::Buffer,
    bloom_down_views: [wgpu::TextureView; MAX_BLOOM_MIPS],
    bloom_up_views: [wgpu::TextureView; MAX_BLOOM_MIPS - 1],
    gi_view: wgpu::TextureView,
    /// Ping-pong temporally accumulated GI (`rgba16float`, alpha = sample count).
    gi_history_views: [wgpu::TextureView; 2],
    /// Spatially denoised GI read by `shade.wgsl`.
    gi_denoised_view: wgpu::TextureView,
    reflect_view: wgpu::TextureView,
    /// Ping-pong temporally accumulated reflections (`rgba16float`).
    reflect_history_views: [wgpu::TextureView; 2],
    /// Spatially denoised reflections read by `shade.wgsl`.
    reflect_denoised_view: wgpu::TextureView,
    /// Ping-pong packed half-resolution `(normal.xyz, depth)` (`rgba16float`) shared
    /// by `gi_temporal`, `gi_spatial`, `denoise`, and `shade` (4x less G-buffer bandwidth).
    half_nd_views: [wgpu::TextureView; 2],
    /// Cached procedural `(albedo * 0.5, roughness)` (`rgba8unorm`) written by
    /// `restir_di_spatial` so `shade.wgsl` skips duplicate procedural evaluation.
    surface_cache_view: wgpu::TextureView,
    /// Half-resolution subsurface scattering radiance (`rgba16float`) read by `shade.wgsl`.
    sss_view: wgpu::TextureView,
    vol_view: wgpu::TextureView,
    _pos_depth: [wgpu::Texture; 2],
    _normal_material: [wgpu::Texture; 2],
    _half_nd: [wgpu::Texture; 2],
    _surface_cache: wgpu::Texture,
    _shadow_mask: wgpu::Texture,
    hdr_scratch: wgpu::Texture,
    hdr_scene: wgpu::Texture,
    _bloom_down: [wgpu::Texture; MAX_BLOOM_MIPS],
    bloom_up: [wgpu::Texture; MAX_BLOOM_MIPS - 1],
    gi: wgpu::Texture,
    _gi_history: [wgpu::Texture; 2],
    gi_denoised: wgpu::Texture,
    reflect: wgpu::Texture,
    _reflect_history: [wgpu::Texture; 2],
    reflect_denoised: wgpu::Texture,
    sss: wgpu::Texture,
    vol: wgpu::Texture,
}

impl GraphTextures {
    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "explicit fixed-pool ping-pong texture declarations mirror the compute graph"
    )]
    fn new(device: &wgpu::Device, max_width: u32, max_height: u32) -> Self {
        let width = max_width.max(1);
        let height = max_height.max(1);
        let storage_sampled = wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST;
        let make = |label: &str, format: wgpu::TextureFormat, w: u32, h: u32| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w.max(1),
                    height: h.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: storage_sampled,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (pd_a, pd_a_view) = make(
            "graph pos_depth a",
            wgpu::TextureFormat::Rgba32Float,
            width,
            height,
        );
        let (pd_b, pd_b_view) = make(
            "graph pos_depth b",
            wgpu::TextureFormat::Rgba32Float,
            width,
            height,
        );
        let (nm_a, nm_a_view) = make(
            "graph normal_material a",
            wgpu::TextureFormat::Rgba32Uint,
            width,
            height,
        );
        let (nm_b, nm_b_view) = make(
            "graph normal_material b",
            wgpu::TextureFormat::Rgba32Uint,
            width,
            height,
        );

        let motion_bytes_per_row = align_to(width * 4, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let motion_pack = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("graph motion pack"),
            size: u64::from(motion_bytes_per_row) * u64::from(height),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let motion = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("graph motion rg16float"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let motion_view = motion.create_view(&wgpu::TextureViewDescriptor::default());

        let (shadow_mask, shadow_mask_view) = make(
            "graph shadow_mask",
            wgpu::TextureFormat::Rgba16Float,
            width,
            height,
        );
        let (di_out, di_out_view) = make(
            "graph restir di_out",
            wgpu::TextureFormat::Rgba16Float,
            width,
            height,
        );
        let di_tiles_w = width.div_ceil(32).max(1);
        let di_tiles_h = height.div_ceil(32).max(1);
        let (di_active_tiles_a, di_active_tiles_a_view) = make(
            "graph restir_di active tiles a",
            wgpu::TextureFormat::R32Uint,
            di_tiles_w,
            di_tiles_h,
        );
        let (di_active_tiles_b, di_active_tiles_b_view) = make(
            "graph restir_di active tiles b",
            wgpu::TextureFormat::R32Uint,
            di_tiles_w,
            di_tiles_h,
        );
        let di_active_tiles_bytes_per_row =
            align_to(di_tiles_w * 4, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let di_active_tiles_zero = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("graph restir_di active tiles zero"),
            size: u64::from(di_active_tiles_bytes_per_row) * u64::from(di_tiles_h),
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let di_res_bytes = (u64::from(width) * u64::from(height)).max(1)
            * std::mem::size_of::<DiReservoirGpu>() as u64;
        let make_res_buf = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let di_reservoirs = [
            make_res_buf("graph di reservoirs a", di_res_bytes),
            make_res_buf("graph di reservoirs b", di_res_bytes),
        ];
        let (hdr_scratch, hdr_scratch_view) = make(
            "graph hdr_scratch",
            wgpu::TextureFormat::Rgba16Float,
            width,
            height,
        );
        let (hdr_scene, hdr_scene_view) = make(
            "graph hdr_scene",
            wgpu::TextureFormat::Rgba16Float,
            width,
            height,
        );
        let mip0_w = (width / 2).max(1);
        let mip0_h = (height / 2).max(1);
        let gi_res_bytes = (u64::from(mip0_w) * u64::from(mip0_h)).max(1)
            * std::mem::size_of::<GiReservoirGpu>() as u64;
        let gi_reservoirs = [
            make_res_buf("graph gi reservoirs a", gi_res_bytes),
            make_res_buf("graph gi reservoirs b", gi_res_bytes),
        ];
        let mut mip_dims = [(1u32, 1u32); MAX_BLOOM_MIPS];
        mip_dims[0] = (mip0_w, mip0_h);
        for i in 1..MAX_BLOOM_MIPS {
            mip_dims[i] = (
                (mip_dims[i - 1].0 / 2).max(1),
                (mip_dims[i - 1].1 / 2).max(1),
            );
        }
        let bloom_down_pairs: [(wgpu::Texture, wgpu::TextureView); MAX_BLOOM_MIPS] =
            std::array::from_fn(|i| {
                make(
                    &format!("graph bloom_mip{i}"),
                    wgpu::TextureFormat::Rgba16Float,
                    mip_dims[i].0,
                    mip_dims[i].1,
                )
            });
        let bloom_up_pairs: [(wgpu::Texture, wgpu::TextureView); MAX_BLOOM_MIPS - 1] =
            std::array::from_fn(|i| {
                make(
                    &format!("graph bloom_up{i}"),
                    wgpu::TextureFormat::Rgba16Float,
                    mip_dims[i].0,
                    mip_dims[i].1,
                )
            });
        let mut down_iter = bloom_down_pairs.into_iter();
        let mut bloom_down_tex = Vec::with_capacity(MAX_BLOOM_MIPS);
        let mut bloom_down_views_vec = Vec::with_capacity(MAX_BLOOM_MIPS);
        for (tex, view) in &mut down_iter {
            bloom_down_tex.push(tex);
            bloom_down_views_vec.push(view);
        }
        let bloom_down: [wgpu::Texture; MAX_BLOOM_MIPS] =
            bloom_down_tex.try_into().expect("bloom down textures len");
        let bloom_down_views: [wgpu::TextureView; MAX_BLOOM_MIPS] = bloom_down_views_vec
            .try_into()
            .expect("bloom down views len");

        let mut up_iter = bloom_up_pairs.into_iter();
        let mut bloom_up_tex = Vec::with_capacity(MAX_BLOOM_MIPS - 1);
        let mut bloom_up_views_vec = Vec::with_capacity(MAX_BLOOM_MIPS - 1);
        for (tex, view) in &mut up_iter {
            bloom_up_tex.push(tex);
            bloom_up_views_vec.push(view);
        }
        let bloom_up: [wgpu::Texture; MAX_BLOOM_MIPS - 1] =
            bloom_up_tex.try_into().expect("bloom up textures len");
        let bloom_up_views: [wgpu::TextureView; MAX_BLOOM_MIPS - 1] =
            bloom_up_views_vec.try_into().expect("bloom up views len");
        let (gi, gi_view) = make("graph gi", wgpu::TextureFormat::Rgba16Float, mip0_w, mip0_h);
        let (gi_hist_a, gi_hist_a_view) = make(
            "graph gi history a",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (gi_hist_b, gi_hist_b_view) = make(
            "graph gi history b",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (gi_denoised, gi_denoised_view) = make(
            "graph gi denoised",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (reflect_tex, reflect_view) = make(
            "graph reflect",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (reflect_hist_a, reflect_hist_a_view) = make(
            "graph reflect history a",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (reflect_hist_b, reflect_hist_b_view) = make(
            "graph reflect history b",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (reflect_denoised, reflect_denoised_view) = make(
            "graph reflect denoised",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (half_nd_a, half_nd_a_view) = make(
            "graph half normal depth a",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (half_nd_b, half_nd_b_view) = make(
            "graph half normal depth b",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (surface_cache, surface_cache_view) = make(
            "graph surface cache",
            wgpu::TextureFormat::Rg32Uint,
            width,
            height,
        );
        let (sss, sss_view) = make(
            "graph sss",
            wgpu::TextureFormat::Rgba16Float,
            mip0_w,
            mip0_h,
        );
        let (vol, vol_view) = make(
            "graph volumetric",
            wgpu::TextureFormat::Rgba16Float,
            (mip0_w / 2).max(1),
            (mip0_h / 2).max(1),
        );
        Self {
            bindings: bindings::GraphBindings::default(),
            lighting_pending: true,
            allocated_width: width,
            allocated_height: height,
            pos_depth_views: [pd_a_view, pd_b_view],
            normal_material_views: [nm_a_view, nm_b_view],
            motion_pack,
            motion_bytes_per_row,
            motion,
            motion_view,
            shadow_mask_view,
            di_out,
            di_out_view,
            di_active_tiles: [di_active_tiles_a, di_active_tiles_b],
            di_active_tiles_views: [di_active_tiles_a_view, di_active_tiles_b_view],
            di_active_tiles_zero,
            di_active_tiles_bytes_per_row,
            di_active_tiles_dims: (di_tiles_w, di_tiles_h),
            di_reservoirs,
            gi_reservoirs,
            hdr_scratch_view,
            hdr_scene_view,
            underwater_light: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("light reaching the submerged eye"),
                // WaterLightAccess contains two 16-byte aligned RGB vectors.
                size: size_of::<[[f32; 4]; 2]>() as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            bloom_down_views,
            bloom_up_views,
            gi_view,
            gi_history_views: [gi_hist_a_view, gi_hist_b_view],
            gi_denoised_view,
            reflect_view,
            reflect_history_views: [reflect_hist_a_view, reflect_hist_b_view],
            reflect_denoised_view,
            half_nd_views: [half_nd_a_view, half_nd_b_view],
            surface_cache_view,
            sss_view,
            vol_view,
            _pos_depth: [pd_a, pd_b],
            _normal_material: [nm_a, nm_b],
            _half_nd: [half_nd_a, half_nd_b],
            _surface_cache: surface_cache,
            _shadow_mask: shadow_mask,
            hdr_scratch,
            hdr_scene,
            _bloom_down: bloom_down,
            bloom_up,
            gi,
            _gi_history: [gi_hist_a, gi_hist_b],
            gi_denoised,
            reflect: reflect_tex,
            _reflect_history: [reflect_hist_a, reflect_hist_b],
            reflect_denoised,
            sss,
            vol,
        }
    }
}

#[derive(Debug)]
struct GraphPipelines {
    interaction_probe: wgpu::ComputePipeline,
    raymarch: [[wgpu::ComputePipeline; 2]; TERRAIN_VARIANTS.len()],
    raymarch_layout: wgpu::BindGroupLayout,
    shadow: wgpu::ComputePipeline,
    shadow_1tap: wgpu::ComputePipeline,
    shadow_layout: wgpu::BindGroupLayout,
    restir_di_temporal: wgpu::ComputePipeline,
    restir_di_temporal_layout: wgpu::BindGroupLayout,
    restir_di_spatial: wgpu::ComputePipeline,
    restir_di_spatial_layout: wgpu::BindGroupLayout,
    shade: wgpu::ComputePipeline,
    shade_layout: wgpu::BindGroupLayout,
    gi_temporal: wgpu::ComputePipeline,
    gi_temporal_reproject: wgpu::ComputePipeline,
    gi_temporal_layout: wgpu::BindGroupLayout,
    gi_spatial: wgpu::ComputePipeline,
    gi_spatial_layout: wgpu::BindGroupLayout,
    denoise_temporal: wgpu::ComputePipeline,
    denoise_spatial: wgpu::ComputePipeline,
    denoise_layout: wgpu::BindGroupLayout,
    reflect: wgpu::ComputePipeline,
    reflect_shader: wgpu::ShaderModule,
    reflect_layout: wgpu::BindGroupLayout,
    sss: wgpu::ComputePipeline,
    sss_layout: wgpu::BindGroupLayout,
    water: [[wgpu::ComputePipeline; 2]; 2],
    water_shader: wgpu::ShaderModule,
    crystal: Option<CrystalPipelines>,
    underwater_light: wgpu::ComputePipeline,
    water_layout: wgpu::BindGroupLayout,
    volumetric: wgpu::ComputePipeline,
    volumetric_layout: wgpu::BindGroupLayout,
    atmosphere: wgpu::ComputePipeline,
    atmosphere_layout: wgpu::BindGroupLayout,
    clouds: wgpu::ComputePipeline,
    cloud_light: wgpu::ComputePipeline,
    clouds_layout: wgpu::BindGroupLayout,
    bloom_extract: wgpu::ComputePipeline,
    bloom_extract_layout: wgpu::BindGroupLayout,
    bloom_downsample: wgpu::ComputePipeline,
    bloom_downsample_layout: wgpu::BindGroupLayout,
    bloom_upsample: wgpu::ComputePipeline,
    bloom_upsample_layout: wgpu::BindGroupLayout,
    exposure_histogram: wgpu::ComputePipeline,
    exposure_histogram_layout: wgpu::BindGroupLayout,
    exposure: wgpu::ComputePipeline,
    exposure_layout: wgpu::BindGroupLayout,
    composite: wgpu::ComputePipeline,
    composite_layout: wgpu::BindGroupLayout,
}

impl GraphPipelines {
    #[expect(
        clippy::too_many_lines,
        reason = "explicit bind-group layouts mirror WGSL shader bindings"
    )]
    fn new(device: &wgpu::Device, format_kind: FormatKind) -> Self {
        let (composite_label, composite_src) = match format_kind {
            FormatKind::Bgra8Srgb | FormatKind::Rgba8Srgb => {
                ("composite.wgsl", sources::COMPOSITE_WGSL)
            }
            FormatKind::Rgba16Float => ("composite_rgba16f.wgsl", sources::COMPOSITE_RGBA16F_WGSL),
        };
        // Expand each binding and its source together. The indexed
        // parallel iterator returns modules in declaration order.
        macro_rules! modules {
            ($($binding:ident => $input:expr,)+) => {
                let [$($binding),+] = make_modules(device, [$($input),+]);
            };
        }
        modules! {
            raymarch_shader => ("raymarch.wgsl", sources::RAYMARCH_WGSL),
            shadow_shader => ("shadow.wgsl", sources::SHADOW_WGSL),
            restir_di_shader => ("restir_di.wgsl", sources::RESTIR_DI_WGSL),
            shade_shader => ("shade.wgsl", sources::SHADE_WGSL),
            gi_shader => ("gi.wgsl", sources::GI_WGSL),
            denoise_shader => ("denoise.wgsl", sources::DENOISE_WGSL),
            reflect_shader => ("reflect.wgsl", sources::REFLECT_WGSL),
            sss_shader => ("sss.wgsl", sources::SSS_WGSL),
            water_shader => ("water.wgsl", sources::WATER_WGSL),
            volumetric_shader => ("volumetric.wgsl", sources::VOLUMETRIC_WGSL),
            atmosphere_shader => ("atmosphere.wgsl", sources::ATMOSPHERE_WGSL),
            clouds_shader => ("clouds.wgsl", sources::CLOUDS_WGSL),
            bloom_extract_shader => ("bloom.wgsl", sources::BLOOM_WGSL),
            bloom_downsample_shader => ("bloom_downsample.wgsl", sources::BLOOM_DOWNSAMPLE_WGSL),
            bloom_upsample_shader => ("bloom_upsample.wgsl", sources::BLOOM_UPSAMPLE_WGSL),
            exposure_shader => ("exposure.wgsl", sources::EXPOSURE_WGSL),
            composite_shader => (composite_label, composite_src),
        }

        let raymarch_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph raymarch bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                storage_buffer_entry(2, false),
                storage_texture_entry(3, wgpu::TextureFormat::Rgba32Float),
                storage_texture_entry(4, wgpu::TextureFormat::Rgba32Uint),
                storage_buffer_entry(5, false),
                storage_buffer_entry(6, true),
                storage_buffer_entry(15, true),
                storage_buffer_entry(16, true),
                storage_buffer_entry(17, true),
                storage_buffer_entry(18, true),
            ],
        });
        let interaction_probe = make_pipeline_entry(
            device,
            "graph interaction probe",
            &raymarch_layout,
            &raymarch_shader,
            "update_interaction_probe",
        );
        let raymarch = TERRAIN_VARIANTS.map(|constants| {
            make_medium_pipelines(
                device,
                "graph raymarch",
                &raymarch_layout,
                &raymarch_shader,
                constants,
            )
        });

        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph shadow bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(3, wgpu::TextureSampleType::Uint),
                storage_texture_entry(4, wgpu::TextureFormat::Rgba16Float),
                storage_texture_entry(5, wgpu::TextureFormat::Rgba16Float),
                uniform_buffer_entry(6),
                sampler_entry(8),
                texture_entry(21, wgpu::TextureSampleType::Float { filterable: true }),
                texture_3d_entry(14),
                storage_buffer_entry(15, true),
                storage_buffer_entry(16, true),
                storage_buffer_entry(17, true),
                storage_buffer_entry(18, true),
            ],
        });
        let shadow = make_pipeline(device, "graph shadow", &shadow_layout, &shadow_shader);
        let shadow_1tap = make_pipeline_entry(
            device,
            "graph shadow_1tap",
            &shadow_layout,
            &shadow_shader,
            "main_1tap",
        );

        let restir_di_temporal_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("graph restir_di temporal bgl"),
                entries: &[
                    uniform_buffer_entry(0),
                    storage_buffer_entry(1, true),
                    texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(3, wgpu::TextureSampleType::Uint),
                    texture_entry(4, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(5, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(6, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(7, wgpu::TextureSampleType::Uint),
                    uniform_buffer_entry(8),
                    storage_buffer_entry(9, true),
                    storage_buffer_entry(10, false),
                    storage_texture_entry(12, wgpu::TextureFormat::R32Uint),
                    storage_buffer_entry(13, true),
                    texture_3d_entry(14),
                    storage_buffer_entry(15, true),
                    texture_cube_entry(22),
                    sampler_entry(23),
                    storage_buffer_entry(16, true),
                    storage_buffer_entry(17, true),
                    storage_buffer_entry(18, true),
                    texture_entry(20, wgpu::TextureSampleType::Uint),
                ],
            });
        let restir_di_temporal = make_pipeline_entry(
            device,
            "graph restir_di_temporal",
            &restir_di_temporal_layout,
            &restir_di_shader,
            "main_temporal",
        );

        let restir_di_spatial_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("graph restir_di spatial bgl"),
                entries: &[
                    uniform_buffer_entry(0),
                    storage_buffer_entry(1, true),
                    texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(3, wgpu::TextureSampleType::Uint),
                    texture_entry(4, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(5, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(6, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(7, wgpu::TextureSampleType::Uint),
                    uniform_buffer_entry(8),
                    storage_buffer_entry(9, true),
                    storage_texture_entry(11, wgpu::TextureFormat::Rgba16Float),
                    storage_buffer_entry(13, true),
                    texture_3d_entry(14),
                    storage_buffer_entry(15, true),
                    texture_cube_entry(22),
                    sampler_entry(23),
                    storage_buffer_entry(16, true),
                    storage_buffer_entry(17, true),
                    storage_buffer_entry(18, true),
                    storage_texture_entry(19, wgpu::TextureFormat::Rg32Uint),
                    texture_entry(20, wgpu::TextureSampleType::Uint),
                ],
            });
        let restir_di_spatial = make_pipeline_entry(
            device,
            "graph restir_di_spatial",
            &restir_di_spatial_layout,
            &restir_di_shader,
            "main_spatial",
        );

        let denoise_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph denoise bgl"),
            entries: &[
                uniform_buffer_entry(0),
                texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(3, wgpu::TextureSampleType::Uint),
                storage_texture_entry(4, wgpu::TextureFormat::Rgba16Float),
                uniform_buffer_entry(5),
                texture_entry(6, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(7, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(8, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(9, wgpu::TextureSampleType::Uint),
                texture_entry(10, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(11, wgpu::TextureSampleType::Float { filterable: false }),
            ],
        });
        let denoise_temporal = make_pipeline_entry(
            device,
            "graph denoise_temporal",
            &denoise_layout,
            &denoise_shader,
            "main_temporal",
        );
        let denoise_spatial = make_pipeline_entry(
            device,
            "graph denoise_spatial",
            &denoise_layout,
            &denoise_shader,
            "main_spatial",
        );

        let shade_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph shade bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(3, wgpu::TextureSampleType::Uint),
                texture_entry(4, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(5, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(6, wgpu::TextureSampleType::Float { filterable: false }),
                storage_texture_entry(7, wgpu::TextureFormat::Rgba16Float),
                texture_entry(8, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(9, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(10, wgpu::TextureSampleType::Uint),
                texture_entry(11, wgpu::TextureSampleType::Float { filterable: false }),
                storage_buffer_entry(15, true),
                storage_buffer_entry(16, true),
                storage_buffer_entry(17, true),
                storage_buffer_entry(18, true),
            ],
        });
        let shade = make_pipeline(device, "graph shade", &shade_layout, &shade_shader);

        let gi_temporal_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("graph gi temporal bgl"),
                entries: &[
                    uniform_buffer_entry(0),
                    storage_buffer_entry(1, true),
                    texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(3, wgpu::TextureSampleType::Uint),
                    storage_texture_entry(4, wgpu::TextureFormat::Rgba16Float),
                    texture_entry(5, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(6, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(7, wgpu::TextureSampleType::Uint),
                    uniform_buffer_entry(8),
                    storage_buffer_entry(9, true),
                    storage_buffer_entry(10, false),
                    storage_texture_entry(11, wgpu::TextureFormat::Rgba16Float),
                    texture_entry(12, wgpu::TextureSampleType::Float { filterable: false }),
                    storage_buffer_entry(13, true),
                    texture_3d_entry(14),
                    uniform_buffer_entry(19),
                    sampler_entry(20),
                    texture_entry(21, wgpu::TextureSampleType::Float { filterable: true }),
                    storage_buffer_entry(15, true),
                    texture_cube_entry(22),
                    storage_buffer_entry(16, true),
                    storage_buffer_entry(17, true),
                    storage_buffer_entry(18, true),
                ],
            });
        let gi_temporal = make_pipeline_with_constants(
            device,
            "graph gi_temporal",
            &[&gi_temporal_layout],
            &gi_shader,
            "main_temporal",
            &[("CACHE_MIXED_LEAVES", 1.0)],
        );
        let gi_temporal_reproject = make_pipeline_entry(
            device,
            "graph gi_temporal_reproject",
            &gi_temporal_layout,
            &gi_shader,
            "main_temporal_reproject",
        );

        let gi_spatial_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph gi spatial bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(3, wgpu::TextureSampleType::Uint),
                storage_texture_entry(4, wgpu::TextureFormat::Rgba16Float),
                texture_entry(5, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(6, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(7, wgpu::TextureSampleType::Uint),
                uniform_buffer_entry(8),
                storage_buffer_entry(9, true),
                texture_entry(12, wgpu::TextureSampleType::Float { filterable: false }),
                storage_buffer_entry(13, true),
                texture_3d_entry(14),
                uniform_buffer_entry(19),
                sampler_entry(20),
                texture_entry(21, wgpu::TextureSampleType::Float { filterable: true }),
                storage_buffer_entry(15, true),
                storage_buffer_entry(16, true),
                storage_buffer_entry(17, true),
                storage_buffer_entry(18, true),
            ],
        });
        let gi_spatial = make_pipeline_with_constants(
            device,
            "graph gi_spatial",
            &[&gi_spatial_layout],
            &gi_shader,
            "main_spatial",
            &[("CACHE_MIXED_LEAVES", 1.0)],
        );

        let reflect_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph reflect bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(3, wgpu::TextureSampleType::Uint),
                storage_texture_entry(4, wgpu::TextureFormat::Rgba16Float),
                texture_entry(5, wgpu::TextureSampleType::Uint),
                uniform_buffer_entry(6),
                sampler_entry(8),
                texture_entry(21, wgpu::TextureSampleType::Float { filterable: true }),
                texture_3d_entry(14),
                storage_buffer_entry(15, true),
                texture_cube_entry(22),
                storage_buffer_entry(16, true),
                storage_buffer_entry(17, true),
                storage_buffer_entry(18, true),
                texture_entry(19, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(20, wgpu::TextureSampleType::Float { filterable: false }),
            ],
        });
        let reflect = make_pipeline(device, "graph reflect", &reflect_layout, &reflect_shader);

        let sss_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph sss bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(3, wgpu::TextureSampleType::Uint),
                storage_texture_entry(4, wgpu::TextureFormat::Rgba16Float),
                texture_entry(5, wgpu::TextureSampleType::Float { filterable: false }),
                uniform_buffer_entry(19),
                sampler_entry(20),
                texture_entry(21, wgpu::TextureSampleType::Float { filterable: true }),
                storage_buffer_entry(15, true),
                storage_buffer_entry(16, true),
                storage_buffer_entry(17, true),
                storage_buffer_entry(18, true),
            ],
        });
        let sss = make_pipeline(device, "graph sss", &sss_layout, &sss_shader);

        let water_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph water bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(3, wgpu::TextureSampleType::Uint),
                storage_texture_entry(5, wgpu::TextureFormat::Rgba16Float),
                uniform_buffer_entry(6),
                texture_entry(7, wgpu::TextureSampleType::Float { filterable: true }),
                sampler_entry(8),
                texture_entry(9, wgpu::TextureSampleType::Uint),
                storage_buffer_entry(10, false),
                texture_entry(11, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(12, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(21, wgpu::TextureSampleType::Float { filterable: true }),
                storage_buffer_entry(15, true),
                texture_cube_entry(22),
                storage_buffer_entry(16, true),
                storage_buffer_entry(17, true),
                storage_buffer_entry(18, true),
            ],
        });
        // A water tile has 32 pixel groups. Specialize the shared
        // array to the number of path pairs the tile can actually use.
        let water = INTERFACE_PATH_SLOTS.map(|slots| {
            make_medium_pipelines(
                device,
                "graph water",
                &water_layout,
                &water_shader,
                &[("PATH_SLOTS", slots)],
            )
        });
        let underwater_light = make_pipeline_entry(
            device,
            "graph underwater light",
            &water_layout,
            &water_shader,
            "underwater_light",
        );
        let volumetric_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph volumetric bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(1, true),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                storage_texture_entry(3, wgpu::TextureFormat::Rgba16Float),
                uniform_buffer_entry(4),
                texture_entry(5, wgpu::TextureSampleType::Float { filterable: true }),
                sampler_entry(6),
                texture_entry(21, wgpu::TextureSampleType::Float { filterable: true }),
                texture_3d_entry(14),
                storage_buffer_entry(15, true),
                storage_buffer_entry(16, true),
                storage_buffer_entry(17, true),
                storage_buffer_entry(18, true),
            ],
        });
        let volumetric = make_pipeline(
            device,
            "graph volumetric",
            &volumetric_layout,
            &volumetric_shader,
        );

        let atmosphere_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph atmosphere bgl"),
            entries: &[
                uniform_buffer_entry(0),
                texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                storage_texture_entry(3, wgpu::TextureFormat::Rgba16Float),
                storage_buffer_entry(4, true),
                uniform_buffer_entry(5),
                texture_entry(6, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(7, wgpu::TextureSampleType::Float { filterable: true }),
                texture_3d_filterable_entry(8),
                texture_cube_entry(9),
                sampler_entry(10),
                texture_cube_entry(11),
                texture_3d_filterable_entry(12),
                storage_buffer_entry(15, true),
                texture_cube_entry(22),
                texture_entry(19, wgpu::TextureSampleType::Uint),
                texture_entry(21, wgpu::TextureSampleType::Float { filterable: true }),
            ],
        });
        let atmosphere = make_pipeline(
            device,
            "graph atmosphere",
            &atmosphere_layout,
            &atmosphere_shader,
        );

        let clouds_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph clouds bgl"),
            entries: &[
                uniform_buffer_entry(0),
                texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                storage_texture_entry(3, wgpu::TextureFormat::Rgba16Float),
                uniform_buffer_entry(4),
                texture_entry(5, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(6, wgpu::TextureSampleType::Float { filterable: true }),
                texture_3d_filterable_entry(7),
                texture_3d_filterable_entry(8),
                sampler_entry(9),
                sampler_entry(10),
                texture_entry(11, wgpu::TextureSampleType::Float { filterable: true }),
                texture_3d_entry(14),
            ],
        });
        let clouds = make_pipeline(device, "graph clouds", &clouds_layout, &clouds_shader);
        let cloud_light = make_pipeline_entry(
            device,
            "graph cloud light",
            &clouds_layout,
            &clouds_shader,
            "cloud_light",
        );

        let bloom_extract_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("graph bloom_extract bgl"),
                entries: &[
                    uniform_buffer_entry(0),
                    texture_entry(1, wgpu::TextureSampleType::Float { filterable: true }),
                    storage_texture_entry(2, wgpu::TextureFormat::Rgba16Float),
                    storage_buffer_entry(3, true),
                    sampler_entry(4),
                ],
            });
        let bloom_extract = make_pipeline(
            device,
            "graph bloom_extract",
            &bloom_extract_layout,
            &bloom_extract_shader,
        );

        let bloom_downsample_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("graph bloom_downsample bgl"),
                entries: &[
                    texture_entry(0, wgpu::TextureSampleType::Float { filterable: true }),
                    storage_texture_entry(1, wgpu::TextureFormat::Rgba16Float),
                    uniform_buffer_entry(2),
                    sampler_entry(3),
                ],
            });
        let bloom_downsample = make_pipeline(
            device,
            "graph bloom_downsample",
            &bloom_downsample_layout,
            &bloom_downsample_shader,
        );

        let bloom_upsample_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("graph bloom_upsample bgl"),
                entries: &[
                    texture_entry(0, wgpu::TextureSampleType::Float { filterable: true }),
                    texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                    storage_texture_entry(2, wgpu::TextureFormat::Rgba16Float),
                    uniform_buffer_entry(3),
                    sampler_entry(4),
                ],
            });
        let bloom_upsample = make_pipeline(
            device,
            "graph bloom_upsample",
            &bloom_upsample_layout,
            &bloom_upsample_shader,
        );

        let exposure_histogram_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("graph exposure histogram bgl"),
                entries: &[
                    uniform_buffer_entry(0),
                    texture_entry(1, wgpu::TextureSampleType::Float { filterable: true }),
                    storage_buffer_entry(3, false),
                    sampler_entry(4),
                ],
            });
        let exposure_histogram = make_pipeline_entry(
            device,
            "graph exposure histogram",
            &exposure_histogram_layout,
            &exposure_shader,
            "histogram_main",
        );

        let exposure_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph exposure bgl"),
            entries: &[
                uniform_buffer_entry(0),
                storage_buffer_entry(2, false),
                storage_buffer_entry(3, false),
            ],
        });
        let exposure = make_pipeline(device, "graph exposure", &exposure_layout, &exposure_shader);

        let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph composite bgl"),
            entries: &[
                uniform_buffer_entry(0),
                texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(3, wgpu::TextureSampleType::Float { filterable: true }),
                storage_buffer_entry(4, true),
                storage_texture_entry(5, format_kind.render_texture_format()),
                texture_entry(6, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(7, wgpu::TextureSampleType::Uint),
                sampler_entry(8),
            ],
        });
        let composite = make_pipeline(
            device,
            "graph composite",
            &composite_layout,
            &composite_shader,
        );

        Self {
            interaction_probe,
            raymarch,
            raymarch_layout,
            shadow,
            shadow_1tap,
            shadow_layout,
            restir_di_temporal,
            restir_di_temporal_layout,
            restir_di_spatial,
            restir_di_spatial_layout,
            shade,
            shade_layout,
            gi_temporal,
            gi_temporal_reproject,
            gi_temporal_layout,
            gi_spatial,
            gi_spatial_layout,
            denoise_temporal,
            denoise_spatial,
            denoise_layout,
            reflect,
            reflect_shader,
            reflect_layout,
            sss,
            sss_layout,
            water,
            water_shader,
            crystal: None,
            underwater_light,
            water_layout,
            volumetric,
            volumetric_layout,
            atmosphere,
            atmosphere_layout,
            clouds,
            cloud_light,
            clouds_layout,
            bloom_extract,
            bloom_extract_layout,
            bloom_downsample,
            bloom_downsample_layout,
            bloom_upsample,
            bloom_upsample_layout,
            exposure_histogram,
            exposure_histogram_layout,
            exposure,
            exposure_layout,
            composite,
            composite_layout,
        }
    }
}

fn make_modules<const N: usize>(
    device: &wgpu::Device,
    inputs: [(&str, &str); N],
) -> [wgpu::ShaderModule; N] {
    use rayon::prelude::*;
    inputs
        .into_par_iter()
        .map(|(name, source)| make_shader(device, name, source))
        .collect::<Vec<_>>()
        .try_into()
        .expect("one module per shader source")
}

/// Build a shader module from an embedded source, expanding its includes.
fn make_shader(device: &wgpu::Device, label: &str, src: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Owned(resolve_for_features(src, device.features()))),
    })
}

fn make_pipeline(
    device: &wgpu::Device,
    label: &str,
    bg_layout: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
) -> wgpu::ComputePipeline {
    make_pipeline_entry(device, label, bg_layout, shader, "main")
}

// The camera and crystal paths share the same residency and material
// inventory. See ComputePresenter::terrain_variant for the selection.
const TERRAIN_VARIANTS: [&[(&str, f64)]; 3] = [
    &[],
    &[("COMPACT_INDEX", 1.0)],
    &[("COMPACT_INDEX", 1.0), ("WHOLE_VOXELS", 1.0)],
];

// Each view is wholly in air or water. Specialize before GPU code
// generation so the other medium's ray traversal cannot raise the
// register requirement of every invocation.
fn make_medium_pipelines(
    device: &wgpu::Device,
    label: &str,
    bg_layout: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    overrides: &[(&str, f64)],
) -> [wgpu::ComputePipeline; 2] {
    [0.0, 1.0].map(|submerged| {
        let constants = [overrides, &[("SUBMERGED", submerged)]].concat();
        make_pipeline_with_constants(device, label, &[bg_layout], shader, "main", &constants)
    })
}

fn make_pipeline_entry(
    device: &wgpu::Device,
    label: &str,
    bg_layout: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    make_pipeline_with_constants(device, label, &[bg_layout], shader, entry_point, &[])
}

fn make_pipeline_with_constants(
    device: &wgpu::Device,
    label: &str,
    bind_group_layouts: &[&wgpu::BindGroupLayout],
    shader: &wgpu::ShaderModule,
    entry_point: &str,
    constants: &[(&str, f64)],
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts,
        push_constant_ranges: &[],
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: shader,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants,
            ..Default::default()
        },
        cache: None,
    })
}

const fn uniform_buffer_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

const fn storage_buffer_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

const fn storage_texture_entry(
    binding: u32,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

pub(crate) const fn texture_entry(
    binding: u32,
    sample_type: wgpu::TextureSampleType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

const fn texture_3d_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

pub(crate) const fn texture_3d_filterable_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

pub(crate) const fn texture_cube_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::Cube,
            multisampled: false,
        },
        count: None,
    }
}

const fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

/// Compute-only 3D scene presenter with zero-allocation DRS, STBN blue noise,
/// temporal-spatial denoising, `ComputeTAAU`, and GPU timestamp timing.
#[derive(Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "presenter tracks distinct frame-state flags (history, TAAU, reset, external arena mutation)"
)]
pub struct ComputePresenter {
    format_kind: FormatKind,

    overlay_pipeline: wgpu::ComputePipeline,
    overlay_bind_group_layout: wgpu::BindGroupLayout,
    overlay_params: wgpu::Buffer,
    denoise_temporal_params: wgpu::Buffer,
    denoise_strides: Vec<wgpu::Buffer>,
    /// Pre-allocated `ReSTIR` DI pass uniforms `[mode_0_temporal, mode_1_spatial]`.
    restir_di_params: [wgpu::Buffer; 2],
    last_restir_params: Option<[RestirParams; 2]>,
    /// Pre-allocated `ReSTIR` GI pass uniforms `[mode_0_temporal, mode_1_spatial]`.
    restir_gi_params: [wgpu::Buffer; 2],
    /// Pre-allocated bloom mip sub-viewport parameter uniforms:
    /// downsample `0->1 .. 4->5` and upsample `5->4 .. 1->0`.
    bloom_params: [wgpu::Buffer; MAX_BLOOM_MIPS],

    graph_pipelines: GraphPipelines,
    graph_textures: GraphTextures,
    atmosphere: AtmosphereSystem,
    particles: ParticleSystem,
    stbn: StbnTexture,
    kulla_conty: KullaContyLut,
    upscaler: Box<dyn PresentUpscaler>,
    gpu_timer: GpuFrameTimer,

    packed_resolve: ResolvePipeline,
    surface_resolve: Option<ResolvePipeline>,
    upscale_params: wgpu::Buffer,

    scene_arena: GpuSceneArena,
    scene_lights_dirty: bool,
    // A changed emitter or occluder invalidates incident radiance, but
    // depth, motion vectors and temporal reconstruction can still be valid.
    lighting_changed: bool,
    ice_sky_dirty: bool,
    legacy_scene_words: Option<wgpu::Buffer>,
    dynamic_bodies: GpuDynamicBodyManager,
    cached_legacy_scene_words: Option<Vec<u32>>,
    light_table: GpuLightTable,
    cached_palette: Vec<MaterialGpu>,
    first_liquid_layer: u32,
    planet_impostors: wgpu::Buffer,
    body_motions: wgpu::Buffer,
    material_palette: wgpu::Buffer,
    probe: wgpu::Buffer,
    probe_readback: ProbeReadback,
    exposure_state: wgpu::Buffer,
    exposure_histogram: wgpu::Buffer,
    render_target: wgpu::Texture,
    render_target_view: wgpu::TextureView,
    /// Packed output of [`Self::encode_compute_only`] and [`Self::encode_and_present`]
    /// to `COPY_DST` textures. Direct presentation leaves this buffer untouched.
    pub out: wgpu::Buffer,
    output_bytes_per_row: u32,
    output_width: u32,
    output_height: u32,
    render_width: u32,
    render_height: u32,
    prev_render_width: u32,
    prev_render_height: u32,
    render_scale: RenderScale,
    quality: QualityTier,
    preset: u32,
    frame_index: u32,
    camera_origin: [i32; 3],
    camera_offset: [f32; 3],
    camera_frame: [f32; 4],
    camera_angles: [f32; 2],
    camera_fov_degrees: f32,
    prev_camera_origin: [i32; 3],
    prev_camera_offset: [f32; 3],
    prev_camera_axes: ([f32; 3], [f32; 3]),
    prev_camera_fov_degrees: f32,
    prev_jitter: [f32; 2],
    history_index: usize,
    history_valid: bool,
    temporal_upscaling_enabled: bool,
    hdr_output: bool,
    sharpen_strength: f32,
    sampling_budget_scale: f32,
    pending_history_reset: bool,
    graph_texture_allocations: u64,
    sun_dir: [f32; 3],
    exposure: f32,
    delta_time_s: f32,
    time_s: f32,
    water_material_id: u32,
    submerged: bool,
    target_voxel: Option<[i32; 3]>,
    atmosphere_configured_explicitly: bool,
    last_frame_has_particles: bool,
    last_bloom_settings: Option<BloomSettings>,
    last_upscale_params: Option<UpscaleParams>,
}

const fn align_to(value: u32, alignment: u32) -> u32 {
    let rem = value % alignment;
    if rem == 0 {
        value
    } else {
        value + (alignment - rem)
    }
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "surface extents fit in 24-bit f32 mantissa and render scale is positive"
)]
fn scaled_dimension(dimension: u32, render_scale: RenderScale) -> u32 {
    let pixels = dimension as f32 * render_scale.get();
    // Never round below a threefold reconstruction backend’s input limit.
    if render_scale.get() < RenderScale::MIN {
        pixels.ceil() as u32
    } else {
        (pixels.round() as u32).max(1)
    }
}

fn create_output_buffer(
    device: &wgpu::Device,
    format_kind: FormatKind,
    width: u32,
    height: u32,
) -> (wgpu::Buffer, u32) {
    let bytes_per_row = align_to(
        width * format_kind.bytes_per_pixel(),
        wgpu::COPY_BYTES_PER_ROW_ALIGNMENT,
    );
    let out_size = u64::from(bytes_per_row) * u64::from(height);
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("present out"),
        size: out_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    (out, bytes_per_row)
}

fn create_render_target(
    device: &wgpu::Device,
    format_kind: FormatKind,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let render_target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("present render target"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: format_kind.render_texture_format(),
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let render_target_view = render_target.create_view(&wgpu::TextureViewDescriptor::default());
    (render_target, render_target_view)
}

impl ComputePresenter {
    /// Allocate pipelines, pre-allocated max-resolution graph textures, STBN
    /// 3D blue noise, `ComputeTAAU`, and optional GPU timestamp queries.
    ///
    /// # Panics
    ///
    /// Panics if `format` is not one of `Bgra8UnormSrgb`, `Rgba8UnormSrgb`, or
    /// `Rgba16Float`.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        Self::with_upscaler(device, format, width, height, UpscalerBackend::ComputeTAAU)
    }

    /// Prefer the requested temporal backend when available on this device.
    /// See [`Self::upscaler_backend`] for the effective selection.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs all fixed-pool GPU buffers, pipelines, and presenter state once at startup"
    )]
    pub fn with_upscaler(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        preferred: UpscalerBackend,
    ) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let format_kind = FormatKind::from_surface_format(format);
        let render_scale = RenderScale::full();
        let render_width = scaled_dimension(width, render_scale);
        let render_height = scaled_dimension(height, render_scale);

        let (overlay_label, overlay_src) = match format_kind {
            FormatKind::Bgra8Srgb | FormatKind::Rgba8Srgb => {
                ("present_bgra8.wgsl", sources::PRESENT_BGRA8_WGSL)
            }
            FormatKind::Rgba16Float => ("present_rgba16f.wgsl", sources::PRESENT_RGBA16F_WGSL),
        };
        let overlay_shader = make_shader(device, overlay_label, overlay_src);
        let overlay_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("overlay bgl"),
                entries: &[
                    storage_texture_entry(0, format_kind.render_texture_format()),
                    uniform_buffer_entry(1),
                ],
            });
        let overlay_pipeline = make_pipeline(
            device,
            "overlay pipeline",
            &overlay_bind_group_layout,
            &overlay_shader,
        );

        let graph_pipelines = GraphPipelines::new(device, format_kind);
        let graph_textures = GraphTextures::new(device, width, height);
        let atmosphere = AtmosphereSystem::new(device);
        let particles = ParticleSystem::new(device, width, height);
        let stbn = StbnTexture::new(device);
        let kulla_conty = KullaContyLut::new(device);

        let gpu_timer = GpuFrameTimer::new(device);

        let (upscale_shader_label, upscale_shader_src) = match format_kind {
            FormatKind::Bgra8Srgb => (
                "present_upscale_bgra8.wgsl",
                sources::PRESENT_UPSCALE_BGRA8_WGSL,
            ),
            FormatKind::Rgba8Srgb => (
                "present_upscale_rgba8.wgsl",
                sources::PRESENT_UPSCALE_RGBA8_WGSL,
            ),
            FormatKind::Rgba16Float => (
                "present_upscale_rgba16f.wgsl",
                sources::PRESENT_UPSCALE_RGBA16F_WGSL,
            ),
        };
        let upscale_shader = make_shader(device, upscale_shader_label, upscale_shader_src);

        let packed_resolve = ResolvePipeline::new(
            device,
            &upscale_shader,
            "main",
            storage_buffer_entry(2, false),
        );
        let surface_resolve = (format_kind == FormatKind::Rgba16Float).then(|| {
            ResolvePipeline::new(
                device,
                &upscale_shader,
                "present",
                storage_texture_entry(3, wgpu::TextureFormat::Rgba16Float),
            )
        });

        let (out, output_bytes_per_row) = create_output_buffer(device, format_kind, width, height);
        let (render_target, render_target_view) =
            create_render_target(device, format_kind, width, height);

        let overlay_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let upscaler: Box<dyn PresentUpscaler> = {
            let portable =
                || Box::new(ComputeTAAU::new(device, width, height)) as Box<dyn PresentUpscaler>;
            match preferred {
                #[cfg(all(target_os = "macos", feature = "metalfx"))]
                UpscalerBackend::MetalFx => metalfx::MetalFx::new(
                    device,
                    width,
                    height,
                    matches!(format_kind, FormatKind::Rgba16Float),
                    &overlay_params,
                )
                .map_or_else(portable, |native| {
                    Box::new(native) as Box<dyn PresentUpscaler>
                }),
                _ => portable(),
            }
        };
        let denoise_temporal_params =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("graph denoise temporal"),
                contents: bytemuck::bytes_of(&DenoiseParams::temporal()),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let denoise_strides = (0..MAX_DENOISE_PASSES)
            .map(|pass| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("graph denoise stride"),
                    contents: bytemuck::bytes_of(&DenoiseParams::for_pass(pass)),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            })
            .collect::<Vec<_>>();

        let di_params_buffers = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("graph restir_di params {i}")),
                size: std::mem::size_of::<RestirParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let gi_params_buffers = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("graph restir_gi params {i}")),
                size: std::mem::size_of::<RestirParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        let bloom_params = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("graph bloom params {i}")),
                size: std::mem::size_of::<BloomMipParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        let upscale_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present upscale params"),
            size: std::mem::size_of::<UpscaleParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let scene_arena = GpuSceneArena::new(device);
        let legacy_scene_words = None;
        let dynamic_bodies = GpuDynamicBodyManager::new(device);
        let light_table = GpuLightTable::new(device, 128);
        let cached_palette = vec![MaterialGpu::empty()];
        let planet_impostors = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("present planet impostors"),
            contents: bytemuck::bytes_of(&PlanetImpostorGpu::empty()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let body_motions = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("present body motions"),
            contents: bytemuck::bytes_of(&BodyMotionRegion::empty()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let material_palette = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present material palette"),
            size: std::mem::size_of::<MaterialGpu>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let probe_size = std::mem::size_of::<InteractionProbe>() as u64;
        let probe = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present interaction probe"),
            size: probe_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let probe_readback = ProbeReadback::new(device);

        let exposure_state = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("graph exposure state"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        {
            let mut view = exposure_state.slice(..).get_mapped_range_mut();
            let initial_lum: f32 = 0.18;
            let initial: [f32; 4] = [1.0, initial_lum.log2(), initial_lum, 0.0];
            view.copy_from_slice(bytemuck::cast_slice(&initial));
        }
        exposure_state.unmap();

        let exposure_histogram = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("graph exposure histogram 64 bins"),
            size: (EXPOSURE_HISTOGRAM_BINS * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let default_origin = [0, 0, 0];
        let default_offset = [0.5, 1.62, 0.5];
        let default_angles = [0.0, 0.0];

        Self {
            format_kind,
            overlay_pipeline,
            overlay_bind_group_layout,
            overlay_params,
            denoise_temporal_params,
            denoise_strides,
            restir_di_params: di_params_buffers,
            last_restir_params: None,
            restir_gi_params: gi_params_buffers,
            bloom_params,
            graph_pipelines,
            graph_textures,
            atmosphere,
            particles,
            stbn,
            kulla_conty,
            upscaler,
            gpu_timer,
            packed_resolve,
            surface_resolve,
            upscale_params,
            scene_arena,
            scene_lights_dirty: false,
            lighting_changed: false,
            ice_sky_dirty: false,
            legacy_scene_words,
            dynamic_bodies,
            cached_legacy_scene_words: None,
            light_table,
            cached_palette,
            planet_impostors,
            body_motions,
            material_palette,
            probe,
            probe_readback,
            exposure_state,
            exposure_histogram,
            render_target,
            render_target_view,
            out,
            output_bytes_per_row,
            output_width: width,
            output_height: height,
            render_width,
            render_height,
            prev_render_width: render_width,
            prev_render_height: render_height,
            render_scale,
            quality: QualityTier::default(),
            preset: 0,
            frame_index: 0,
            camera_origin: default_origin,
            camera_offset: default_offset,
            camera_frame: [0.0, 0.0, 0.0, 1.0],
            camera_angles: default_angles,
            camera_fov_degrees: DEFAULT_CAMERA_FOV_DEGREES,
            prev_camera_origin: default_origin,
            prev_camera_offset: default_offset,
            prev_camera_axes: ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
            prev_camera_fov_degrees: DEFAULT_CAMERA_FOV_DEGREES,
            prev_jitter: [0.0, 0.0],
            history_index: 0,
            history_valid: false,
            temporal_upscaling_enabled: true,
            hdr_output: true,
            sharpen_strength: sharpen_for_scale(render_scale),
            sampling_budget_scale: 1.0,
            pending_history_reset: false,
            graph_texture_allocations: 1,
            sun_dir: [0.45, 0.80, 0.35],
            exposure: 1.0,
            delta_time_s: DEFAULT_DELTA_TIME_S,
            time_s: 0.0,
            first_liquid_layer: u32::MAX,
            water_material_id: DEFAULT_WATER_MATERIAL_ID,
            submerged: false,
            target_voxel: None,
            atmosphere_configured_explicitly: false,
            last_frame_has_particles: false,
            last_bloom_settings: None,
            last_upscale_params: None,
        }
    }

    fn should_use_taau(&self, preset: u32) -> bool {
        is_scene_preset(preset)
            && self.temporal_upscaling_enabled
            && self.render_scale.get() <= 1.0 + f32::EPSILON
    }

    fn current_jitter(&self, preset: u32) -> [f32; 2] {
        if self.should_use_taau(preset) {
            halton_jitter(self.frame_index, self.render_scale)
        } else {
            [0.0, 0.0]
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn effective_shadow_taps(&self) -> u32 {
        ((self.quality.shadow_taps as f32 * self.sampling_budget_scale).round() as u32)
            .clamp(1, self.quality.shadow_taps.max(1))
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn effective_denoise_passes(&self) -> u32 {
        ((self.quality.denoise_passes as f32 * self.sampling_budget_scale).round() as u32)
            .clamp(1, MAX_DENOISE_PASSES)
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn effective_cloud_steps(&self) -> u32 {
        ((self.quality.cloud_steps as f32 * self.sampling_budget_scale).round() as u32)
            .clamp(16, self.quality.cloud_steps.max(16))
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "subtract integer planet coordinates before converting camera-relative metres"
    )]
    fn camera_voxel_from_center(&self) -> [f32; 3] {
        let center = self.atmosphere.config().planet_center_m;
        std::array::from_fn(|i| (i64::from(self.camera_origin[i]) - center[i]) as f32)
    }

    fn local_up(&self) -> [f32; 3] {
        let voxel = self.camera_voxel_from_center();
        let relative: [f32; 3] = std::array::from_fn(|i| voxel[i] + self.camera_offset[i]);
        let distance = relative[0].hypot(relative[1]).hypot(relative[2]);
        if !self.atmosphere_configured_explicitly || distance == 0.0 {
            return [0.0, 1.0, 0.0];
        }
        relative.map(|v| v / distance)
    }

    /// Keep path tracing and interactive transport at the same instant, including
    /// moving cutouts in primary, shadow and indirect rays.
    pub(crate) fn scene_params(&self, width: u32, height: u32, exposure: f32) -> Params {
        let atmosphere = self.atmosphere.config();
        let [wind_x, wind_y, wind_z] = if atmosphere.has_atmosphere {
            atmosphere.wind_velocity_m_s
        } else {
            [0.0; 3]
        };
        // The leaf displacement field is calibrated for a 6 m/s breeze.
        let speed = wind_x.hypot(wind_y).hypot(wind_z);
        let local_up = self.local_up();
        let dir = crate::restir::normalize_dir(self.sun_dir);
        let elevation = dir[0].mul_add(
            local_up[0],
            dir[1].mul_add(local_up[1], dir[2] * local_up[2]),
        );
        let air = atmosphere.to_gpu(self.camera_origin, self.camera_offset);
        Params {
            solar: air.sunlight(elevation),
            scene_flags: (u32::from(self.dynamic_bodies.active_body_count() > 0)
                * Params::DYNAMIC_BODIES)
                | (u32::from(self.atmosphere.has_surface_map()) * Params::SURFACE_MAP),
            sky_filter: air.sky_filter(),
            surface_gravity_m_s2: atmosphere.surface_gravity_m_s2,
            time_s: self.time_s,
            water_material_id: self.water_material_id,
            first_liquid_layer: self.first_liquid_layer,
            wind_x,
            wind_y,
            wind_z,
            wind_strength: (speed / 6.0).min(2.0),
            local_up,
            camera_voxel_from_center: self.camera_voxel_from_center(),
            radial_frame: u32::from(self.atmosphere_configured_explicitly),
            ..Params::for_reference(width, height, &self.reference_camera(), exposure)
        }
    }

    const fn water_pair_fraction(&self) -> f32 {
        if self.quality.reflection_bounces > 1 {
            self.sampling_budget_scale.mul_add(2.0, -1.0)
        } else {
            0.0
        }
    }

    const fn reuse_lighting(&self) -> bool {
        self.history_valid && !self.pending_history_reset && !self.lighting_changed
    }

    const fn interleaved_rows(&self) -> bool {
        // Halfway from full sampling to the floor, refresh one cell per
        // 2×2 group. Reprojection needs a complete group on the GI grid.
        self.reuse_lighting()
            && self.sampling_budget_scale
                <= f32::midpoint(1.0, DynamicResolutionController::MIN_SAMPLING)
            && self.render_width >= 4
            && self.render_height >= 4
    }

    const fn minimum_light_samples(&self) -> bool {
        // A row of the staggered grid needs four half-resolution columns.
        self.interleaved_rows()
            && self.sampling_budget_scale <= DynamicResolutionController::MIN_SAMPLING
            && self.render_width >= 8
    }

    const fn wide_interface(&self) -> bool {
        self.sampling_budget_scale <= DynamicResolutionController::MIN_SAMPLING
            && self.quality.reflection_bounces > 1
    }

    fn build_params(&self) -> Params {
        let jitter = self.current_jitter(self.preset);
        let scene = self.scene_params(self.render_width, self.render_height, self.exposure);
        Params {
            preset: self.preset,
            sky_plane: if self.legacy_scene_words.is_none() {
                self.scene_arena.arena().sky_plane(self.camera_origin)
            } else {
                [0.0; 4]
            },
            frame_index: self.frame_index,
            shadow_taps: self.effective_shadow_taps(),
            // Retain one ray pair per group. Spread the remainder
            // across tiles so recovering a little headroom cannot double the
            // cost of all surface and submerged transport at once.
            water_pair_fraction: self.water_pair_fraction(),
            motion_stride_words: self.graph_textures.motion_bytes_per_row / 4,
            history_valid: u32::from(self.history_valid && !self.pending_history_reset),
            reflection_bounces: self.quality.reflection_bounces.max(1),
            delta_time_s: self.delta_time_s,
            jitter_x: jitter[0],
            jitter_y: jitter[1],
            prev_jitter_x: self.prev_jitter[0],
            prev_jitter_y: self.prev_jitter[1],
            prev_camera_x: self.prev_camera_origin[0],
            prev_camera_y: self.prev_camera_origin[1],
            prev_camera_z: self.prev_camera_origin[2],
            prev_width: self.prev_render_width,
            prev_camera_frac_x: self.prev_camera_offset[0],
            prev_camera_frac_y: self.prev_camera_offset[1],
            prev_camera_frac_z: self.prev_camera_offset[2],
            prev_height: self.prev_render_height,
            prev_camera_right: self.prev_camera_axes.0,
            prev_camera_forward: self.prev_camera_axes.1,
            prev_camera_fov_degrees: self.prev_camera_fov_degrees,
            cloud_steps: self.effective_cloud_steps(),
            target_voxel_x: self.target_voxel.map_or(0, |v| v[0]),
            target_voxel_y: self.target_voxel.map_or(0, |v| v[1]),
            target_voxel_z: self.target_voxel.map_or(0, |v| v[2]),
            scene_flags: scene.scene_flags
                | (u32::from(!self.scene_lights_dirty && !self.light_table.has_turf())
                    * Params::NO_TURF)
                | self.terrain_index_flag()
                | (u32::from(self.target_voxel.is_some()) * Params::SELECTION)
                | (u32::from(self.submerged) * Params::SUBMERGED)
                | (u32::from(self.reuse_lighting()) * Params::LIGHTING_HISTORY)
                | (u32::from(self.interleaved_rows()) * Params::INTERLEAVED_ROWS)
                | (u32::from(self.wide_interface()) * Params::WIDE_INTERFACE)
                | (u32::from(self.minimum_light_samples()) * Params::MIN_LIGHT_SAMPLES),
            ..scene
        }
    }

    fn write_overlay_params(&self, queue: &wgpu::Queue) -> Params {
        let params = self.build_params();
        queue.write_buffer(&self.overlay_params, 0, bytemuck::bytes_of(&params));
        params
    }

    fn write_bloom_mip_params(&mut self, queue: &wgpu::Queue, extents: ActiveSubExtents) {
        // The lens spreads 85% as much energy into each successive
        // octave. A reduction in resolution skips -log2(scale) octaves.
        // Normalize the sum so a change in tier cannot amplify a source.
        const SCATTER: f32 = 0.85;
        let levels = (self.quality.bloom_mips as usize).clamp(2, MAX_BLOOM_MIPS);
        let settings = BloomSettings {
            extent: extents.full,
            scale: self.render_scale,
            levels,
            exposure: self.exposure,
        };
        if self.last_bloom_settings == Some(settings) {
            return;
        }
        self.last_bloom_settings = Some(settings);
        let total = (0..levels).fold(0.0_f32, |sum, _| sum.mul_add(SCATTER, 1.0));
        let extract = BloomMipParams {
            larger: extents.full.into(),
            smaller: extents.half.into(),
            weight: SCATTER.powf(-self.render_scale.get().log2()) / total,
            exposure: self.exposure,
        };
        queue.write_buffer(&self.bloom_params[0], 0, bytemuck::bytes_of(&extract));
        for (buffer, pair) in self.bloom_params[1..levels]
            .iter()
            .zip(extents.bloom_mips.windows(2))
        {
            let mip = BloomMipParams {
                larger: pair[0].into(),
                smaller: pair[1].into(),
                weight: SCATTER,
                exposure: self.exposure,
            };
            queue.write_buffer(buffer, 0, bytemuck::bytes_of(&mip));
        }
    }

    fn write_upscale_params(&mut self, queue: &wgpu::Queue, taau_active: bool) {
        let (src_width, src_height) = if taau_active {
            (self.output_width, self.output_height)
        } else {
            (self.render_width, self.render_height)
        };
        let params = UpscaleParams {
            render_width: src_width,
            render_height: src_height,
            output_width: self.output_width,
            output_height: self.output_height,
            output_bytes_per_row: self.output_bytes_per_row,
            map_to_sdr: u32::from(!self.hdr_output && is_scene_preset(self.preset)),
            _padding: [0; 2],
        };
        if self.last_upscale_params != Some(params) {
            self.last_upscale_params = Some(params);
            queue.write_buffer(&self.upscale_params, 0, bytemuck::bytes_of(&params));
        }
    }

    /// Reallocate fixed max-resolution render targets when the OS window
    /// resizes. Never called by DRS `RenderScale` adjustments within the supported range.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if !self.upscaler.resize(device, width, height) {
            tracing::warn!(
                width,
                height,
                "Reconstruction size unsupported, switching to ComputeTAAU"
            );
            self.upscaler = Box::new(ComputeTAAU::new(device, width, height));
            self.render_scale = RenderScale::clamp(self.render_scale.get());
        }
        self.output_width = width;
        self.output_height = height;
        self.render_width = scaled_dimension(width, self.render_scale);
        self.render_height = scaled_dimension(height, self.render_scale);
        let alloc_w = width.max(self.render_width);
        let alloc_h = height.max(self.render_height);
        (self.out, self.output_bytes_per_row) =
            create_output_buffer(device, self.format_kind, width, height);
        (self.render_target, self.render_target_view) =
            create_render_target(device, self.format_kind, alloc_w, alloc_h);
        self.graph_textures = GraphTextures::new(device, alloc_w, alloc_h);
        self.particles.resize(device, alloc_w, alloc_h);
        self.graph_texture_allocations += 1;

        self.history_valid = false;
        self.pending_history_reset = true;
        self.prev_render_width = self.render_width;
        self.prev_render_height = self.render_height;
    }

    /// Set the sampling budget the graph runs at.
    pub const fn set_quality(&mut self, quality: QualityTier) {
        self.quality = quality;
    }

    /// Current sampling quality tier.
    #[must_use]
    pub const fn quality(&self) -> QualityTier {
        self.quality
    }

    /// Set a fixed scale with the full sampling budget of the selected tier.
    pub fn set_render_scale(&mut self, device: &wgpu::Device, render_scale: RenderScale) {
        self.apply_render_scale(device, render_scale, 1.0);
    }

    // DRS adjusts the active sub-viewport without reallocating the texture pool.
    fn apply_render_scale(
        &mut self,
        device: &wgpu::Device,
        render_scale: RenderScale,
        sampling_budget: f32,
    ) {
        // Feedback can lag several frames. A query for a different pixel
        // area or sample count cannot size the next correction.
        if self.render_scale == render_scale
            && self.sampling_budget_scale.to_bits() == sampling_budget.to_bits()
        {
            return;
        }
        self.gpu_timer.require_fresh_drs_sample();
        self.sampling_budget_scale = sampling_budget;
        if self.render_scale == render_scale {
            return;
        }
        self.render_scale = render_scale;
        self.render_width = scaled_dimension(self.output_width, render_scale);
        self.render_height = scaled_dimension(self.output_height, render_scale);
        self.sharpen_strength = sharpen_for_scale(render_scale);

        // MetalFX requires input textures matching its descriptor. Restore
        // output-sized targets once when leaving supersampling.
        let restore_native_size = self.upscaler.backend() == UpscalerBackend::MetalFx
            && render_scale.get() <= 1.0
            && self.allocated_extent() != (self.output_width, self.output_height);
        if restore_native_size
            || self.render_width > self.graph_textures.allocated_width
            || self.render_height > self.graph_textures.allocated_height
        {
            let alloc_w = self.output_width.max(self.render_width);
            let alloc_h = self.output_height.max(self.render_height);
            (self.render_target, self.render_target_view) =
                create_render_target(device, self.format_kind, alloc_w, alloc_h);
            self.graph_textures = GraphTextures::new(device, alloc_w, alloc_h);
            self.particles.resize(device, alloc_w, alloc_h);
            self.graph_texture_allocations += 1;
            self.history_valid = false;
            self.upscaler.reset_history();
        }
    }

    /// Select the display range on floating-point surfaces. Apply the
    /// display transform after temporal reconstruction so toggling HDR
    /// preserves linear history. Eight-bit surfaces always use `AgX`.
    pub const fn set_hdr_output(&mut self, enabled: bool) {
        if self.hdr_output != enabled {
            self.gpu_timer.require_fresh_drs_sample();
            self.hdr_output = enabled;
        }
    }

    /// Enable or disable temporal upscaling (`ComputeTAAU`). Enabled by default
    /// for in-game frames at `render_scale <= 1.0`.
    pub fn set_temporal_upscaling_enabled(&mut self, enabled: bool) {
        if self.temporal_upscaling_enabled != enabled {
            self.temporal_upscaling_enabled = enabled;
            self.gpu_timer.require_fresh_drs_sample();
            self.upscaler.reset_history();
        }
    }

    /// Reset accumulated temporal history in both the denoiser and upscaler
    /// (e.g., on camera teleport or scene cut).
    pub fn reset_temporal_history(&mut self) {
        self.history_valid = false;
        self.pending_history_reset = true;
        self.upscaler.reset_history();
    }

    /// Active temporal upscaler backend behind the [`TemporalUpscaler`] trait.
    #[must_use]
    pub fn upscaler_backend(&self) -> UpscalerBackend {
        self.upscaler.backend()
    }

    /// Current active internal DRS sub-viewport `(width, height)`.
    #[must_use]
    pub const fn render_extent(&self) -> (u32, u32) {
        (self.render_width, self.render_height)
    }

    /// Pre-allocated fixed texture pool backing dimensions `(width, height)`.
    #[must_use]
    pub const fn allocated_extent(&self) -> (u32, u32) {
        (
            self.graph_textures.allocated_width,
            self.graph_textures.allocated_height,
        )
    }

    /// Number of times the graph texture pool was allocated (`1` initially;
    /// stays constant across all DRS adjustments up to native resolution).
    #[must_use]
    pub const fn graph_texture_allocations(&self) -> u64 {
        self.graph_texture_allocations
    }

    /// Total texture pool allocations across both the render graph and the
    /// temporal upscaler (`2` initially; stays constant across all DRS steps).
    #[must_use]
    pub fn total_texture_allocations(&self) -> u64 {
        self.graph_texture_allocations + self.upscaler.texture_allocation_count()
    }

    /// True if the active device supports hardware `wgpu::QueryType::Timestamp`.
    #[must_use]
    pub const fn supports_gpu_timestamps(&self) -> bool {
        self.gpu_timer.is_supported()
    }

    /// Poll completed hardware GPU frame timestamps without blocking.
    pub fn poll_gpu_frame_ms(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f32> {
        self.gpu_timer.poll_gpu_frame_ms(device, queue)
    }

    /// Wait for any in-flight GPU timestamp queries and return the latest GPU
    /// frame duration in milliseconds.
    pub fn wait_gpu_frame_ms(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f32> {
        self.gpu_timer.wait_gpu_frame_ms(device, queue)
    }

    /// Most recently collected GPU frame duration in milliseconds, if available.
    #[must_use]
    pub const fn last_gpu_frame_ms(&self) -> Option<f32> {
        self.gpu_timer.latest_gpu_ms()
    }

    /// Poll hardware GPU timestamps (falling back to `cpu_fallback_ms` only
    /// when `TIMESTAMP_QUERY` is unsupported), advance `controller`, and apply
    /// the resulting DRS scale with zero texture allocations.
    pub fn update_drs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        controller: &mut DynamicResolutionController,
        cpu_fallback_ms: f32,
    ) -> DrsFrameControl {
        let minimum = if self.temporal_upscaling_enabled {
            self.upscaler.minimum_scale()
        } else {
            RenderScale::MIN
        };
        controller.set_reconstruction_limit(minimum);
        // CPU time belongs to the last submitted preset. GPU measurements
        // can arrive out of order, so their eligibility follows the submission.
        let sample = self.gpu_timer.take_drs_sample(device, queue);
        let cpu_sample = !self.gpu_timer.is_supported() && is_scene_preset(self.preset);
        let control = if sample.is_some() || cpu_sample {
            controller.update_from_gpu_or_cpu_ms(sample, cpu_fallback_ms, self.frame_index)
        } else {
            controller.frame_control(self.frame_index, false)
        };
        self.apply_render_scale(device, control.render_scale, control.sampling_budget_scale);
        self.sharpen_strength = control.sharpen_strength;
        if control.reset_history {
            self.reset_temporal_history();
        }
        control
    }

    /// Advance the frame counter the STBN sampling passes and Halton jitter use.
    pub const fn set_frame_index(&mut self, frame_index: u32) {
        self.frame_index = frame_index;
    }

    /// Sub-voxel eye offset, in voxels, from the origin set by
    /// [`Self::set_camera_origin`]. Each component must be finite.
    ///
    /// # Panics
    ///
    /// Panics if any coordinate component is NaN or infinite.
    pub fn set_camera_offset(&mut self, x: f32, y: f32, z: f32) {
        assert!(
            x.is_finite() && y.is_finite() && z.is_finite(),
            "camera offset must be finite, got ({x}, {y}, {z})"
        );
        self.camera_offset = [x, y, z];
    }

    /// Set the local frame in which yaw and pitch are measured.
    ///
    /// The identity rotation is a level world-space camera. Surface cameras
    /// pass the XYZW rotation transported along the player's radial motion.
    pub fn set_camera_frame(&mut self, frame: [f32; 4]) {
        self.camera_frame = crate::dynamic_bodies::quat_normalize(frame);
    }

    /// Set the integer voxel origin of the camera.
    pub const fn set_camera_origin(&mut self, x: i32, y: i32, z: i32) {
        self.camera_origin = [x, y, z];
    }

    /// Set the targeted world voxel for the depth-occluded 3D selection hairline
    /// outline, or `None` to hide the selection outline.
    pub const fn set_target_voxel(&mut self, voxel: Option<[i32; 3]>) {
        self.target_voxel = voxel;
    }

    /// Set camera yaw and pitch in radians.
    pub const fn set_camera_angles(&mut self, yaw_radians: f32, pitch_radians: f32) {
        self.camera_angles = [yaw_radians, pitch_radians];
    }

    /// Set the vertical camera field of view in degrees.
    ///
    /// # Panics
    ///
    /// Panics if `camera_fov_degrees` is outside `MIN_CAMERA_FOV_DEGREES..=MAX_CAMERA_FOV_DEGREES`.
    pub fn set_camera_fov_degrees(&mut self, camera_fov_degrees: f32) {
        assert!(
            (MIN_CAMERA_FOV_DEGREES..=MAX_CAMERA_FOV_DEGREES).contains(&camera_fov_degrees),
            "camera fov {camera_fov_degrees} is outside {MIN_CAMERA_FOV_DEGREES}..={MAX_CAMERA_FOV_DEGREES}",
        );
        self.camera_fov_degrees = camera_fov_degrees;
    }

    /// Set the directional sun vector in world space.
    pub const fn set_sun_direction(&mut self, x: f32, y: f32, z: f32) {
        self.sun_dir = [x, y, z];
    }

    /// Set the manual exposure multiplier applied on top of eye adaptation.
    ///
    /// # Panics
    ///
    /// Panics if `exposure <= 0.0`.
    pub fn set_exposure(&mut self, exposure: f32) {
        assert!(exposure > 0.0, "exposure must be positive");
        self.exposure = exposure;
    }

    /// Set the frame delta time in seconds for dt-scaled pupil adaptation and
    /// GPU compute particle simulation.
    ///
    /// # Panics
    ///
    /// Panics if `delta_time_s` is not finite or negative. Zero freezes the simulation.
    pub fn set_delta_time_s(&mut self, delta_time_s: f32) {
        assert!(
            delta_time_s >= 0.0 && delta_time_s.is_finite(),
            "delta_time_s must be finite and nonnegative, got {delta_time_s}"
        );
        self.delta_time_s = delta_time_s;
    }

    /// Set the accumulated simulation time in seconds for radial Gerstner wave
    /// motion, cloud wind advection, and star scintillation.
    ///
    /// # Panics
    ///
    /// Panics if `time_s` is not finite.
    pub fn set_time_s(&mut self, time_s: f32) {
        assert!(time_s.is_finite(), "time_s must be finite, got {time_s}");
        self.atmosphere.advect_clouds(time_s - self.time_s);
        self.time_s = time_s;
    }

    /// Configure the active planet's Bruneton/Hillaire atmosphere parameters.
    /// Triggers LUT regeneration on GPU when physical scattering/scale parameters change.
    pub fn set_atmosphere(&mut self, config: PlanetAtmosphereConfig) {
        self.ice_sky_dirty |= !self.atmosphere_configured_explicitly
            || self.atmosphere.config().planet_center_m != config.planet_center_m;
        if !self.atmosphere.config().lut_parameters_equal(&config) {
            self.pending_history_reset = true;
        }
        self.atmosphere_configured_explicitly = true;
        self.atmosphere.set_config(config);
    }

    /// Supply albedo and relief beyond the active voxel scene. Upload once
    /// after configuring the planet and again when switching worlds.
    pub fn upload_planet_surface(
        &mut self,
        queue: &wgpu::Queue,
        surface: &crate::PlanetSurfaceMap,
    ) {
        self.atmosphere.upload_surface(queue, surface);
        self.pending_history_reset = true;
    }

    /// Refresh terrain and canopy outside loaded chunks without replacing
    /// the whole planet. Call after configuring the target planet.
    pub fn upload_surface_region(
        &mut self,
        queue: &wgpu::Queue,
        region: &crate::PlanetSurfaceRegion,
    ) {
        self.atmosphere.upload_region(queue, region);
    }

    /// Current planetary atmosphere configuration.
    #[must_use]
    pub const fn atmosphere_config(&self) -> PlanetAtmosphereConfig {
        self.atmosphere.config()
    }

    pub(crate) const fn atmosphere_system(&self) -> &AtmosphereSystem {
        &self.atmosphere
    }

    /// Set the deterministic seed for the 1024x1024x6 starfield cubemap.
    pub fn set_starfield_seed(&mut self, queue: &wgpu::Queue, seed: u32) {
        self.atmosphere.set_starfield_seed(queue, seed);
    }

    /// Upload a CPU-authoritative weather cloud-water field for volumetric clouds.
    pub fn upload_weather_map(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        texels: &[WeatherTexel],
    ) {
        self.atmosphere
            .upload_weather_map(device, queue, width, height, texels);
    }

    /// Update the active wind velocity (m/s) driving Gerstner waves, clouds, and particles.
    pub fn set_wind_velocity(&mut self, wind_m_s: [f32; 3]) {
        let mut cfg = self.atmosphere.config();
        cfg.wind_velocity_m_s = wind_m_s;
        self.atmosphere.set_config(cfg);
    }

    /// Set the material id treated as liquid water (default `5` matching `assets/materials.toml`).
    pub const fn set_water_material_id(&mut self, material_id: u32) {
        self.ice_sky_dirty |= self.water_material_id != material_id;
        self.water_material_id = material_id;
    }

    /// Queue a GPU particle emitter command for the next frame.
    pub fn queue_particle_emitter(&mut self, request: ParticleEmitterRequest) {
        self.particles.queue_emitter(request);
    }

    /// Clear all active particles and restore the 100,000-slot free-list stack.
    pub fn clear_particles(&mut self, queue: &wgpu::Queue) {
        self.particles.clear_all(queue);
    }

    /// Reset persisted eye-adaptation pupil state to a known linear exposure value.
    pub fn reset_exposure(&self, queue: &wgpu::Queue, exposure_value: f32) {
        let clamped = exposure_value.clamp(0.08, 12.0);
        let avg_lum = (0.18 / clamped).max(0.0005);
        let state: [f32; 4] = [clamped, avg_lum.log2(), avg_lum, 0.0];
        queue.write_buffer(&self.exposure_state, 0, bytemuck::cast_slice(&state));
    }

    fn active_scene_buffer(&self) -> &wgpu::Buffer {
        self.legacy_scene_words
            .as_ref()
            .unwrap_or_else(|| self.scene_arena.buffer())
    }

    /// Borrow the active Kulla-Conty 32×32 `R16Float` multi-scattering LUT.
    #[must_use]
    pub const fn kulla_conty_lut(&self) -> &KullaContyLut {
        &self.kulla_conty
    }

    /// Replace the active Kulla-Conty LUT (used by furnace tests to compare
    /// energy-compensated reflections against an all-ones identity LUT).
    pub fn set_kulla_conty_lut(&mut self, lut: KullaContyLut) {
        self.kulla_conty = lut;
        self.reset_temporal_history();
    }

    /// Borrow the persistent GPU scene arena.
    #[must_use]
    pub const fn scene_arena(&self) -> &GpuSceneArena {
        &self.scene_arena
    }

    fn use_scene_arena(&mut self) {
        if self.legacy_scene_words.take().is_some() {
            self.cached_legacy_scene_words = None;
            self.scene_lights_dirty = true;
            self.lighting_changed = true;
        }
    }

    fn refresh_scene_lights(&mut self) {
        if std::mem::take(&mut self.scene_lights_dirty) {
            let words = self
                .cached_legacy_scene_words
                .as_deref()
                .unwrap_or_else(|| self.scene_arena.arena().words());
            self.light_table
                .rebuild_from_scene_words(words, &self.cached_palette);
        }
    }

    /// Mutably borrow the persistent GPU scene arena.
    pub fn scene_arena_mut(&mut self) -> &mut GpuSceneArena {
        self.use_scene_arena();
        self.scene_lights_dirty = true;
        self.lighting_changed = true;
        &mut self.scene_arena
    }

    /// Insert or update a single chunk's S64 payload in the persistent scene
    /// arena. Call [`Self::flush_scene_arena`] to stream dirty ranges to GPU.
    ///
    /// # Errors
    ///
    /// Returns [`ArenaError`] if inserting the chunk exceeds the GPU voxel budget.
    pub fn upsert_chunk_s64(&mut self, coord: ChunkCoord, s64: &S64) -> Result<(), ArenaError> {
        self.use_scene_arena();
        // Streaming a new distant chunk leaves existing samples valid.
        // Replacing resident terrain can change a secondary hit even if
        // the primary and the list of emissive voxels stay identical.
        let replaced = self.scene_arena.arena().chunk_lod(coord).is_some();
        self.scene_arena.upsert_chunk(coord, s64)?;
        self.ice_sky_dirty = true;
        self.lighting_changed |= replaced;
        // An external arena edit already requires one complete scan at flush
        // or render time. This includes the initial bulk load after clear().
        if !self.scene_lights_dirty {
            self.light_table
                .upsert_chunk(coord, s64, &self.cached_palette);
        }
        Ok(())
    }

    /// Remove a chunk from the persistent scene arena.
    pub fn remove_chunk_s64(&mut self, coord: ChunkCoord) -> bool {
        self.use_scene_arena();
        if !self.scene_lights_dirty {
            self.light_table.remove_chunk(coord);
        }
        let removed = self.scene_arena.remove_chunk(coord);
        self.lighting_changed |= removed;
        removed
    }

    /// Stream pending dirty ranges in the persistent GPU arena without
    /// blocking the render loop on previous submissions.
    pub fn flush_scene_arena(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> ArenaFlushStats {
        self.use_scene_arena();
        self.refresh_scene_lights();
        self.scene_arena.flush(device, queue)
    }

    /// Borrow the GPU dynamic `VoxelBody` manager.
    #[must_use]
    pub const fn dynamic_bodies(&self) -> &GpuDynamicBodyManager {
        &self.dynamic_bodies
    }

    /// Mutably borrow the GPU dynamic `VoxelBody` manager.
    pub const fn dynamic_bodies_mut(&mut self) -> &mut GpuDynamicBodyManager {
        &mut self.dynamic_bodies
    }

    /// Insert or replace a dynamic `VoxelBody`'s chunks in the dedicated
    /// dynamic S64 arena (never mutating the static world `SceneArena`).
    ///
    /// # Errors
    ///
    /// Returns an error if the dynamic S64 arena budget or body capacity is exceeded.
    pub fn upsert_dynamic_body_chunks<'a>(
        &mut self,
        id: u64,
        transform: DynamicBodyTransform,
        flags: u32,
        chunks: impl IntoIterator<Item = (ChunkCoord, &'a [MaterialId; CHUNK_VOLUME])>,
    ) -> Result<(), DynamicBodyError> {
        self.dynamic_bodies
            .scene_mut()
            .upsert_body_chunks(id, transform, flags, chunks)
    }

    /// Insert or replace a dynamic `VoxelBody` using pre-built [`S64`] chunks.
    ///
    /// # Errors
    ///
    /// Returns an error if the dynamic S64 arena budget or body capacity is exceeded.
    pub fn upsert_dynamic_body_s64(
        &mut self,
        id: u64,
        transform: DynamicBodyTransform,
        flags: u32,
        chunks: impl IntoIterator<Item = (ChunkCoord, S64)>,
    ) -> Result<(), DynamicBodyError> {
        self.dynamic_bodies
            .scene_mut()
            .upsert_body_s64(id, transform, flags, chunks)
    }

    /// Incrementally update a single chunk of an existing dynamic `VoxelBody`.
    ///
    /// # Errors
    ///
    /// Returns an error if `id` is unknown or the dynamic S64 arena budget is exceeded.
    pub fn upsert_dynamic_body_chunk_materials(
        &mut self,
        id: u64,
        coord: ChunkCoord,
        materials: &[MaterialId; CHUNK_VOLUME],
    ) -> Result<(), DynamicBodyError> {
        self.dynamic_bodies
            .scene_mut()
            .upsert_body_chunk_materials(id, coord, materials)
    }

    /// Update ONLY the rigid transform of dynamic body `id` (descriptor-only;
    /// zero S64 rebuild and zero voxel payload upload).
    ///
    /// # Errors
    ///
    /// Returns [`DynamicBodyError::UnknownBody`] if `id` is not registered.
    pub fn set_dynamic_body_transform(
        &mut self,
        id: u64,
        transform: DynamicBodyTransform,
    ) -> Result<(), DynamicBodyError> {
        self.dynamic_bodies
            .scene_mut()
            .set_body_transform(id, transform)
    }

    /// Update current and explicit previous-frame transforms of dynamic body `id`.
    ///
    /// # Errors
    ///
    /// Returns [`DynamicBodyError::UnknownBody`] if `id` is not registered.
    pub fn set_dynamic_body_transforms(
        &mut self,
        id: u64,
        current: DynamicBodyTransform,
        previous: DynamicBodyTransform,
    ) -> Result<(), DynamicBodyError> {
        self.dynamic_bodies
            .scene_mut()
            .set_body_transforms(id, current, previous)
    }

    /// Update active / shadow flags of dynamic body `id` without touching S64.
    ///
    /// # Errors
    ///
    /// Returns [`DynamicBodyError::UnknownBody`] if `id` is not registered.
    pub fn set_dynamic_body_flags(&mut self, id: u64, flags: u32) -> Result<(), DynamicBodyError> {
        self.dynamic_bodies.scene_mut().set_body_flags(id, flags)
    }

    /// Remove dynamic body `id` from the dynamic scene and recycle its S64 blocks.
    pub fn remove_dynamic_body(&mut self, id: u64) -> bool {
        self.dynamic_bodies.scene_mut().remove_body(id)
    }

    fn camera_origin_i64(&self) -> [i64; 3] {
        [
            i64::from(self.camera_origin[0]),
            i64::from(self.camera_origin[1]),
            i64::from(self.camera_origin[2]),
        ]
    }

    /// Flush dirty dynamic S64 ranges and camera-relative body descriptors + BVH
    /// to GPU storage buffers.
    pub fn flush_dynamic_bodies(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> DynamicBodyFlushStats {
        let cam_origin = self.camera_origin_i64();
        let cam_offset = self.camera_offset;
        self.dynamic_bodies
            .flush(device, queue, cam_origin, cam_offset)
    }

    /// Number of active emissive voxel lights currently indexed for `ReSTIR` DI/GI.
    #[must_use]
    pub const fn emissive_light_count(&self) -> usize {
        self.light_table.emissive_count()
    }
    /// Upload analytic spherical planet impostors rendered beyond 4 km.
    pub fn upload_planet_impostors(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        impostors: &[PlanetImpostorGpu],
    ) {
        let fallback = [PlanetImpostorGpu::empty()];
        let data = if impostors.is_empty() {
            &fallback[..]
        } else {
            impostors
        };
        let size = std::mem::size_of_val(data) as u64;
        if self.planet_impostors.size() != size {
            self.planet_impostors = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("present planet impostors"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(&self.planet_impostors, 0, cast_slice(data));
    }

    /// Upload active dynamic `VoxelBody` motion regions so hits inside moving
    /// bodies emit body-relative `rg16float` screen-space motion vectors.
    pub fn upload_body_motions(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        regions: &[BodyMotionRegion],
    ) {
        let fallback = [BodyMotionRegion::empty()];
        let data = if regions.is_empty() {
            &fallback[..]
        } else {
            regions
        };
        let size = std::mem::size_of_val(data) as u64;
        if self.body_motions.size() != size {
            self.body_motions = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("present body motions"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(&self.body_motions, 0, cast_slice(data));
    }

    /// Upload a legacy flat packed scene word slice (used by tests and benchmarks).
    ///
    /// # Panics
    ///
    /// Panics if the legacy scene buffer allocation fails internally.
    pub fn upload_scene_words(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene_words: &[u32],
    ) {
        let data = crate::scene::shader_words(scene_words);
        let size = std::mem::size_of_val(data) as u64;
        let recreate = self
            .legacy_scene_words
            .as_ref()
            .is_none_or(|buf| buf.size() != size);
        if recreate {
            self.legacy_scene_words = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("present scene words"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        queue.write_buffer(
            self.legacy_scene_words
                .as_ref()
                .expect("legacy scene buffer created above"),
            0,
            cast_slice(data),
        );
        self.cached_legacy_scene_words = Some(scene_words.to_vec());
        self.scene_lights_dirty = true;
        self.lighting_changed = true;
    }

    /// Upload the material palette. The registry is fixed for a session, so
    /// the client calls this once at startup rather than per frame.
    ///
    /// # Panics
    ///
    /// Panics if `palette` is empty.
    pub fn upload_material_palette(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        palette: &[MaterialGpu],
    ) {
        assert!(
            !palette.is_empty(),
            "material palette must have at least the empty material"
        );
        let size = std::mem::size_of_val(palette) as u64;
        if self.material_palette.size() != size {
            self.material_palette = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("present material palette"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(&self.material_palette, 0, cast_slice(palette));
        self.first_liquid_layer = palette
            .iter()
            .position(|entry| entry.subsurface_color_pad[3] < 0.0)
            .map_or(u32::MAX, |index| {
                u32::try_from(index).expect("material palette exceeds GPU address space")
            });
        // Compile at palette load, before any pane can enter view. A
        // palette without a transmissive solid never needs this traversal.
        let graph = &mut self.graph_pipelines;
        if palette.iter().any(MaterialGpu::is_transparent_crystal) {
            if graph.crystal.is_none() {
                graph.crystal = Some(CrystalPipelines::new(device, &self.overlay_params, graph));
            }
        } else {
            graph.crystal = None;
        }
        self.cached_palette = palette.to_vec();
        self.lighting_changed = true;
        // Changes to opacity or emission can expose previously hidden sources.
        self.scene_lights_dirty |=
            self.cached_legacy_scene_words.is_some() || !self.scene_arena.arena().is_empty();
    }

    fn dispatch_render_xy(&self, cpass: &mut wgpu::ComputePass<'_>) {
        cpass.dispatch_workgroups(
            self.render_width.div_ceil(8),
            self.render_height.div_ceil(8),
            1,
        );
    }

    fn encode_overlay(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        begin_timestamp: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let overlay_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("overlay bg"),
            layout: &self.overlay_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.render_target_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.overlay_params.as_entire_binding(),
                },
            ],
        });
        let timestamp_writes =
            begin_timestamp.map(|(query_set, idx)| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(idx),
                end_of_pass_write_index: None,
            });
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("overlay"),
            timestamp_writes,
        });
        cpass.set_pipeline(&self.overlay_pipeline);
        cpass.set_bind_group(0, &overlay_bg, &[]);
        self.dispatch_render_xy(&mut cpass);
    }

    fn encode_upscale(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        source_view: &wgpu::TextureView,
        surface: Option<&wgpu::TextureView>,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let (resolve, output) = self.surface_resolve.as_ref().zip(surface).map_or_else(
            || (&self.packed_resolve, self.out.as_entire_binding()),
            |(resolve, view)| (resolve, wgpu::BindingResource::TextureView(view)),
        );
        let upscale_bg = bindings::bind(
            device,
            "present upscale bg",
            &resolve.layout,
            [
                (0, wgpu::BindingResource::TextureView(source_view)),
                (1, self.upscale_params.as_entire_binding()),
                (resolve.output_binding, output),
            ],
        );
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("present upscale compute"),
            timestamp_writes,
        });
        cpass.set_pipeline(&resolve.pipeline);
        cpass.set_bind_group(0, &upscale_bg, &[]);
        cpass.dispatch_workgroups(
            self.output_width.div_ceil(8),
            self.output_height.div_ceil(8),
            1,
        );
    }

    /// Classify the eye once for the whole graph. The offset includes the
    /// player's height, so the camera origin can be several cells away.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "bounded sub-voxel offset and eye height"
    )]
    fn eye_in_water(&self) -> bool {
        let Ok(water) = MaterialId::try_from(self.water_material_id) else {
            return false;
        };
        if water == 0
            || self
                .cached_palette
                .get(usize::from(water))
                .is_some_and(|m| m.metallic_emission_opacity_ior[2] >= 0.95)
        {
            return false;
        }
        let scene = self
            .cached_legacy_scene_words
            .as_deref()
            .map_or_else(|| self.scene_arena.arena().view(), crate::SceneView::new);
        let [x, y, z] = std::array::from_fn(|i| {
            i64::from(self.camera_origin[i]) + self.camera_offset[i].floor() as i64
        });
        let height = scene
            .sample([x, y, z])
            .liquid_height_m(&self.cached_palette, water);
        if height == 0.0 || height >= 1.0 {
            return height > 0.0;
        }
        let up = if self.atmosphere_configured_explicitly {
            let [cx, cy, cz] = self.atmosphere.config().planet_center_m;
            Direction::radial_up(
                WorldPos {
                    x: cx,
                    y: cy,
                    z: cz,
                },
                WorldPos { x, y, z },
            )
        } else {
            // Standalone views use the default frame, as in voxel_radial.
            Direction::PosY
        };
        let [frac_x, frac_y, frac_z] = self.camera_offset.map(|d| d - d.floor());
        let fill_at_eye = match up {
            Direction::PosX => frac_x,
            Direction::NegX => 1.0 - frac_x,
            Direction::PosY => frac_y,
            Direction::NegY => 1.0 - frac_y,
            Direction::PosZ => frac_z,
            Direction::NegZ => 1.0 - frac_z,
        };
        fill_at_eye < height
    }

    fn sync_view(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let submerged = self.eye_in_water();
        if self.submerged != submerged {
            self.submerged = submerged;
            // The two media use different lighting passes. Earlier queries
            // cannot predict the cost of the graph about to be submitted.
            self.gpu_timer.require_fresh_drs_sample();
            self.reset_temporal_history();
        }
        self.sync_view_bodies(device, queue);
    }

    fn sync_view_bodies(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.legacy_scene_words.is_none() {
            self.scene_arena
                .sync_index(self.camera_origin, self.local_up(), device, queue);
        }
        if self
            .dynamic_bodies
            .has_pending_updates(self.camera_origin_i64(), self.camera_offset)
        {
            self.flush_dynamic_bodies(device, queue);
        }
    }

    fn terrain_index_flag(&self) -> u32 {
        if self.legacy_scene_words.is_some() {
            0
        } else if self.scene_arena.has_compact_index() {
            Params::COMPACT
        } else {
            u32::from(self.scene_arena.has_index()) * Params::NEAR_FIELD
        }
    }

    fn terrain_variant(&self) -> usize {
        if self.terrain_index_flag() != Params::COMPACT {
            return 0;
        }
        // A severed canopy carries its terrain origin into the dynamic
        // BVH. Animals use their own surfaces in all variants.
        1 + usize::from(
            !self.scene_lights_dirty
                && !self.light_table.has_subcells()
                && self
                    .dynamic_bodies
                    .scene()
                    .descriptors()
                    .iter()
                    .all(|b| b.payload_meta[3] == 0),
        )
    }

    fn encode_raymarch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
        extent: Option<[u32; 2]>,
    ) {
        let bindings = self.graph_textures.bindings.scene[self.history_index]
            .as_ref()
            .expect("prepared scene bindings");
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("raymarch"),
            timestamp_writes,
        });
        // The unjittered interaction ray crosses whole voxels. Keep
        // its traversal out of the kernel that shades every pixel.
        pass.set_pipeline(&self.graph_pipelines.interaction_probe);
        pass.set_bind_group(0, &bindings.raymarch, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        if let Some([width, height]) = extent {
            pass.set_pipeline(
                &self.graph_pipelines.raymarch[self.terrain_variant()][usize::from(self.submerged)],
            );
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
    }

    fn clear_probe(&self, queue: &wgpu::Queue) {
        queue.write_buffer(
            &self.probe,
            0,
            bytemuck::bytes_of(&InteractionProbe::empty()),
        );
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "per-frame camera translation delta between adjacent frames is small and exact in f32"
    )]
    fn camera_delta_from_prev(&self) -> [f32; 3] {
        [
            (self.camera_origin[0] - self.prev_camera_origin[0]) as f32
                + (self.camera_offset[0] - self.prev_camera_offset[0]),
            (self.camera_origin[1] - self.prev_camera_origin[1]) as f32
                + (self.camera_offset[1] - self.prev_camera_offset[1]),
            (self.camera_origin[2] - self.prev_camera_origin[2]) as f32
                + (self.camera_offset[2] - self.prev_camera_offset[2]),
        ]
    }

    fn sync_restir_uniforms(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        solar: [f32; 3],
    ) {
        self.refresh_scene_lights();
        let light_table_changed =
            self.light_table
                .sync_local(device, queue, &self.cached_palette, self.sun_dir, solar);
        let reduced = self.minimum_light_samples();
        let spatial_taps = if self.quality.shadow_taps >= 8 && !reduced {
            5
        } else {
            3
        };
        let truncated = u32::from(self.light_table.is_truncated());
        let changed_u32 = u32::from(light_table_changed);
        let di_stride = self.graph_textures.allocated_width;
        let gi_stride = (self.graph_textures.allocated_width / 2).max(1);
        // The sun itself lives in the table. Only changes to the reservoir
        // layout, light set or sample count require new parameters.
        let di = RestirParams {
            mode: 0,
            spatial_taps,
            reservoir_stride: di_stride,
            light_table_changed: changed_u32,
            max_temporal_m: DEFAULT_DI_MAX_TEMPORAL_M,
            // Halve the four steady-state candidates at the sampling floor.
            initial_candidates: if reduced {
                2
            } else {
                DEFAULT_DI_INITIAL_CANDIDATES
            },
            light_table_truncated: truncated,
            pad0: 0,
        };
        let gi = RestirParams {
            reservoir_stride: gi_stride,
            max_temporal_m: DEFAULT_GI_MAX_TEMPORAL_M,
            initial_candidates: 1,
            ..di
        };
        if self.last_restir_params == Some([di, gi]) {
            return;
        }
        self.last_restir_params = Some([di, gi]);
        for mode in 0..2u32 {
            for (buffers, params) in [(&self.restir_di_params, di), (&self.restir_gi_params, gi)] {
                queue.write_buffer(
                    &buffers[mode as usize],
                    0,
                    bytemuck::bytes_of(&RestirParams { mode, ..params }),
                );
            }
        }
    }

    /// Encode all compute graph, temporal upscaling, and surface-packing passes
    /// into `encoder`. Native `MetalFX` submits the preceding commands on
    /// `queue` and replaces the encoder. Submit the remaining commands as usual.
    pub fn encode_compute_only(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        preset: u32,
    ) {
        self.encode_frame(
            device,
            queue,
            encoder,
            preset,
            None,
            FrameDiagnostics::default(),
        );
    }

    fn reconstruct(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        curr_jitter: [f32; 2],
        target: Option<&wgpu::Texture>,
    ) -> bool {
        let curr_hist = self.history_index;
        let prev_hist = 1 - curr_hist;
        let cam_delta = self.camera_delta_from_prev();
        let inputs = TemporalUpscaleInputs {
            color: &self.render_target_view,
            pos_depth: &self.graph_textures.pos_depth_views[curr_hist],
            prev_pos_depth: &self.graph_textures.pos_depth_views[prev_hist],
            motion: &self.graph_textures.motion_view,
            normal_material: &self.graph_textures.normal_material_views[curr_hist],
            prev_normal_material: &self.graph_textures.normal_material_views[prev_hist],
            exposure: &self.exposure_state,
            render_extent: (self.render_width, self.render_height),
            prev_render_extent: (self.prev_render_width, self.prev_render_height),
            output_extent: (self.output_width, self.output_height),
            jitter_offset: curr_jitter,
            camera_delta: cam_delta,
            sharpen_strength: self.sharpen_strength,
            reactive_weight: 0.0,
            history_valid: self.history_valid,
            reset_history: self.pending_history_reset,
            is_hdr: matches!(self.format_kind, FormatKind::Rgba16Float),
        };
        self.upscaler.reconstruct(
            device,
            queue,
            encoder,
            &inputs,
            target
                .filter(|_| self.hdr_output)
                .map(|frame| LinearTarget {
                    frame,
                    timer: &mut self.gpu_timer,
                }),
        )
    }

    fn encode_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        preset: u32,
        target: Option<&wgpu::Texture>,
        diagnostics: FrameDiagnostics<'_>,
    ) {
        // Upload the 128x128x64 STBN 3D texture and 32x32 R16Float Kulla-Conty
        // multi-scattering LUT once on first frame.
        self.stbn.encode_upload_if_pending(encoder);
        self.kulla_conty.encode_upload_if_pending(encoder);

        self.preset = preset;
        if is_scene_preset(preset) {
            self.sync_view(device, queue);
        }
        let taau_active = self.should_use_taau(preset);
        let curr_jitter = self.current_jitter(preset);
        let view_params = self.write_overlay_params(queue);
        self.write_upscale_params(queue, taau_active);

        // Changes to emissive chunks must reach the light table as they
        // stream in. Deferring them until the eye surfaces stalls that frame.
        if is_scene_preset(preset) {
            self.sync_restir_uniforms(device, queue, view_params.solar);
        }

        let ts_span = if diagnostics.profiler.is_none() {
            self.gpu_timer.begin_frame()
        } else {
            None
        };
        let mut presented = false;
        if is_scene_preset(preset) {
            self.encode_game_graph_with_ts(
                device,
                queue,
                encoder,
                ts_span,
                &view_params,
                diagnostics,
            );

            if taau_active {
                presented = self.reconstruct(device, queue, encoder, curr_jitter, target);
            }
        } else {
            self.clear_probe(queue);
            let begin_ts = ts_span
                .and_then(|span| self.gpu_timer.query_set().map(|qs| (qs, span.begin_index)));
            self.encode_overlay(device, encoder, begin_ts);
            self.gpu_timer.require_fresh_drs_sample();
            self.history_valid = false;
            self.upscaler.reset_history();
        }

        if !presented {
            let source = if taau_active {
                self.upscaler.output_view()
            } else {
                &self.render_target_view
            };
            let surface = target.map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));
            let writes = ts_span.and_then(|_| self.gpu_timer.end_writes());
            self.encode_upscale(device, encoder, source, surface.as_ref(), writes);
        }

        if !cfg!(target_os = "macos")
            && let Some(span) = ts_span
        {
            self.gpu_timer.resolve_and_copy(encoder, span);
        }

        // Commit current camera & ping-pong index for next frame's reprojection.
        if is_scene_preset(preset) {
            self.prev_camera_origin = self.camera_origin;
            self.prev_camera_offset = self.camera_offset;
            self.prev_camera_axes = (view_params.camera_right, view_params.camera_forward);
            self.prev_camera_fov_degrees = self.camera_fov_degrees;
            self.prev_jitter = curr_jitter;
            self.prev_render_width = self.render_width;
            self.prev_render_height = self.render_height;
            self.history_valid = true;
            self.pending_history_reset = false;
            self.graph_textures.lighting_pending = false;
            self.lighting_changed = false;
            self.history_index = 1 - self.history_index;
        }
    }

    #[expect(clippy::float_cmp, reason = "reuse requires the same camera transform")]
    fn prepare_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &Params,
    ) -> ActiveSubExtents {
        // Terrain and palette changes invalidate the corner integrals.
        // Moving bodies, clouds and the direct beam are evaluated live.
        if let Some(crystal) = &mut self.graph_pipelines.crystal {
            crystal.prepare(
                device,
                encoder,
                self.lighting_changed || self.ice_sky_dirty,
                self.light_table.has_crystals(),
            );
            self.ice_sky_dirty = false;
        }
        let extents = ActiveSubExtents::from_render(self.render_width, self.render_height);
        self.write_bloom_mip_params(queue, extents);
        self.atmosphere.write_frame_params(
            queue,
            self.camera_origin,
            self.camera_offset,
            !self.atmosphere_configured_explicitly,
        );
        // A skipped update must still leave the volume in the coordinate
        // frame that the following frame will use for reprojection.
        let update_froxels = !self.submerged
            && (view.history_valid == 0
                || view.frame_index.is_multiple_of(2)
                || self.camera_origin != self.prev_camera_origin
                || self.camera_offset != self.prev_camera_offset
                || (view.camera_right, view.camera_forward) != self.prev_camera_axes
                || view.camera_fov_degrees != view.prev_camera_fov_degrees
                || view.width * view.prev_height != view.height * view.prev_width);
        self.atmosphere.encode_prepare_cadenced(
            device,
            encoder,
            &self.overlay_params,
            update_froxels,
        );

        self.prepare_scene_bindings(device);
        extents
    }

    fn encode_game_graph_with_ts(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ts_span: Option<FrameTimestampSpan>,
        view: &Params,
        mut diagnostics: FrameDiagnostics<'_>,
    ) {
        let extents = self.prepare_scene(device, queue, encoder, view);
        let begin_ts =
            ts_span.and_then(|span| self.gpu_timer.query_set().map(|qs| (qs, span.begin_index)));
        self.encode_scene_and_env_passes(
            encoder,
            extents,
            begin_ts,
            diagnostics.profiler.as_deref_mut(),
            diagnostics.lighting,
        );

        // Particle emit -> S64/radial-gravity/wind update -> 16x16 tile bin ->
        // depth-sorted HDR composite from the scene into the scratch image.
        let curr_hist = self.history_index;
        let scene_buffer = self
            .legacy_scene_words
            .as_ref()
            .unwrap_or_else(|| self.scene_arena.buffer());
        let particles_rendered = self.particles.encode_passes(
            device,
            queue,
            encoder,
            &self.overlay_params,
            scene_buffer,
            &self.material_palette,
            &self.atmosphere,
            &self.graph_textures.pos_depth_views[curr_hist],
            &self.graph_textures.hdr_scene_view,
            &self.graph_textures.hdr_scratch_view,
            extents.full,
            self.delta_time_s,
        );
        self.last_frame_has_particles = particles_rendered;

        self.encode_post_passes(
            device,
            encoder,
            extents,
            particles_rendered,
            diagnostics.profiler,
        );
    }

    /// Execute one full in-game compute frame and return per-pass hardware GPU
    /// durations in milliseconds (requires `wgpu::Features::TIMESTAMP_QUERY`).
    pub fn profile_pass_timings(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        preset: u32,
    ) -> Vec<(String, f32)> {
        if !is_scene_preset(preset) || !device.features().contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            return Vec::new();
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cosmos pass profile encoder"),
        });
        let mut recorder = PassTimestampRecorder::new(device);
        self.encode_frame(
            device,
            queue,
            &mut encoder,
            preset,
            None,
            FrameDiagnostics {
                profiler: Some(&mut recorder),
                lighting: None,
            },
        );
        recorder.finish_and_read(device, queue, encoder)
    }

    fn encode_scene_and_env_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        extents: ActiveSubExtents,
        begin_timestamp: Option<(&wgpu::QuerySet, u32)>,
        mut profiler: Option<&mut PassTimestampRecorder>,
        lighting: Option<LightingReadback<'_>>,
    ) {
        let curr_hist = self.history_index;
        {
            let timestamp_writes = profiler.as_deref_mut().map_or_else(
                || {
                    begin_timestamp.map(|(query_set, idx)| wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(idx),
                        end_of_pass_write_index: None,
                    })
                },
                |prof| prof.next_writes("raymarch"),
            );
            self.encode_raymarch(
                encoder,
                timestamp_writes,
                Some([self.render_width, self.render_height]),
            );
        }

        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &self.graph_textures.motion_pack,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.graph_textures.motion_bytes_per_row),
                    rows_per_image: Some(self.graph_textures.allocated_height),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.graph_textures.motion,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.render_width,
                height: self.render_height,
                depth_or_array_layers: 1,
            },
        );

        let (di_tiles_w, di_tiles_h) = self.graph_textures.di_active_tiles_dims;
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &self.graph_textures.di_active_tiles_zero,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.graph_textures.di_active_tiles_bytes_per_row),
                    rows_per_image: Some(di_tiles_h),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.graph_textures.di_active_tiles[curr_hist],
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: di_tiles_w,
                height: di_tiles_h,
                depth_or_array_layers: 1,
            },
        );

        if let Some(recorder) = profiler {
            self.dispatch_scene(encoder, recorder, extents, lighting);
        } else {
            self.dispatch_scene(encoder, &mut Batched, extents, lighting);
        }
    }

    fn dispatch_scene<G: GraphEncoder>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        graph: &mut G,
        extents: ActiveSubExtents,
        lighting: Option<LightingReadback<'_>>,
    ) {
        let bindings = self.graph_textures.bindings.scene[self.history_index]
            .as_ref()
            .expect("prepared scene bindings");
        let shade_air =
            lighting.is_some() || !self.submerged || self.graph_textures.lighting_pending;
        let path_bank = usize::from(self.water_pair_fraction() > 0.0);
        // Four rows of 2×3 groups cover twelve pixels instead of eight.
        // Keep 2×2 groups for the underwater bed and dispersive exit rays.
        let quads = (extents.full.0.div_ceil(2), extents.full.1);
        let interface_tiles = if self.wide_interface() {
            (quads.0, (quads.1 * 2).div_ceil(3))
        } else {
            quads
        };
        let water = |graph: &mut G, encoder: &mut wgpu::CommandEncoder| {
            let pipeline = &self.graph_pipelines.water[path_bank][usize::from(self.submerged)];
            graph.batch(encoder, "water").tiles(
                "water",
                pipeline,
                &bindings.water,
                if self.submerged {
                    quads
                } else {
                    interface_tiles
                },
            );
        };
        if self.atmosphere.has_clouds() {
            graph.batch(encoder, "cloud lighting").tiles(
                "cloud_light",
                &self.graph_pipelines.cloud_light,
                &bindings.cloud_light,
                (
                    crate::atmosphere::CLOUD_LIGHT_SIZE,
                    crate::atmosphere::CLOUD_LIGHT_SIZE,
                ),
            );
        }

        // The air-side water rays need only the G-buffer and cloud light.
        // Underwater, both the bed and ice need the material cache written
        // by the spatial direct-light pass.
        if !self.submerged {
            water(graph, encoder);
        }
        {
            let mut pass = graph.batch(encoder, "direct lighting");
            self.dispatch_direct(&mut pass, bindings, extents, shade_air);
            if self.submerged {
                pass.tiles(
                    "underwater_light",
                    &self.graph_pipelines.underwater_light,
                    &bindings.water,
                    (1, 1),
                );
            }
        }
        if self.submerged {
            water(graph, encoder);
        }
        // Only connected terrain volumes form crystal boundaries. A
        // crystal in a moving body uses the regular surface shader.
        if self.light_table.has_crystals()
            && let Some(pipelines) = &self.graph_pipelines.crystal
        {
            pipelines.trace(
                &mut graph.batch(encoder, "ice and glass"),
                self,
                &bindings.water,
                interface_tiles,
            );
        }
        let denoise_passes = self.effective_denoise_passes() as usize;
        self.dispatch_indirect(
            &mut graph.batch(encoder, "indirect lighting and reflections"),
            bindings,
            extents,
            denoise_passes,
            shade_air,
        );
        let mut pass = graph.batch(encoder, "shade and atmosphere");
        pass.tiles(
            "shade",
            &self.graph_pipelines.shade,
            &bindings.shade[denoise_passes % 2],
            extents.full,
        );
        if let Some(copy) = lighting {
            // Capture linear surface radiance before the air and clouds
            // reuse the same pair of HDR textures.
            drop(pass);
            copy.encode(encoder);
            pass = graph.batch(encoder, "atmosphere after lighting readback");
        }
        self.dispatch_atmosphere(&mut pass, bindings, extents);
    }

    fn dispatch_atmosphere(
        &self,
        pass: &mut impl GraphPass,
        bindings: &bindings::SceneBindings,
        extents: ActiveSubExtents,
    ) {
        // Air and clouds ping-pong back to the same HDR image. A
        // submerged ray integrates its own medium all the way to the eye.
        if !self.submerged {
            pass.tiles(
                "atmosphere",
                &self.graph_pipelines.atmosphere,
                &bindings.atmosphere[self.atmosphere.froxel_index()],
                extents.full,
            );
            pass.tiles(
                "clouds",
                &self.graph_pipelines.clouds,
                &bindings.clouds,
                extents.full,
            );
        }
        pass.tiles(
            "volumetric",
            &self.graph_pipelines.volumetric,
            &bindings.volumetric,
            extents.quarter,
        );
    }

    fn dispatch_direct(
        &self,
        pass: &mut impl GraphPass,
        bindings: &bindings::SceneBindings,
        extents: ActiveSubExtents,
        shade_air: bool,
    ) {
        let reuse_history = self.history_valid && !self.pending_history_reset;
        // The primary bed still receives direct light from emissive blocks.
        // Sunlight through the surface uses a refracted ray in the water pass.
        if shade_air {
            let shadow_pipeline = if reuse_history {
                &self.graph_pipelines.shadow_1tap
            } else {
                &self.graph_pipelines.shadow
            };
            pass.tiles("shadow", shadow_pipeline, &bindings.shadow, extents.full);
        }
        // The submerged shade pass has no air-side sun term. Reuse
        // its shadow mask and the still-unwritten scene target for
        // the sun and sky reaching the underside of the ice.
        if self.submerged
            && self.wide_interface()
            && self.light_table.has_crystals()
            && let Some(crystal) = &self.graph_pipelines.crystal
        {
            pass.tiles(
                "crystal_lighting",
                &crystal.lighting,
                &bindings.shadow,
                (extents.full.0.div_ceil(2), extents.full.1.div_ceil(3)),
            );
        }
        #[expect(clippy::cast_precision_loss)]
        let cam_world_m = [
            self.camera_origin[0] as f32 + self.camera_offset[0],
            self.camera_origin[1] as f32 + self.camera_offset[1],
            self.camera_origin[2] as f32 + self.camera_offset[2],
        ];
        if self.light_table.has_emissives_within(cam_world_m, 96.0) {
            pass.tiles(
                "restir_di_temporal",
                &self.graph_pipelines.restir_di_temporal,
                &bindings.restir_di_temporal,
                extents.full,
            );
        }
        pass.tiles(
            "restir_di_spatial",
            &self.graph_pipelines.restir_di_spatial,
            &bindings.restir_di_spatial,
            extents.full,
        );
    }

    fn dispatch_indirect(
        &self,
        pass: &mut impl GraphPass,
        bindings: &bindings::SceneBindings,
        extents: ActiveSubExtents,
        denoise_passes: usize,
        shade_air: bool,
    ) {
        let pairs = (extents.half.0.div_ceil(2), extents.half.1);
        let (label, trace_extent) = if self.minimum_light_samples() {
            (
                "gi_temporal_staggered",
                (pairs.0.div_ceil(2), pairs.1.div_ceil(2)),
            )
        } else if self.interleaved_rows() {
            ("gi_temporal_quarter", (pairs.0, pairs.1.div_ceil(2)))
        } else if self.reuse_lighting() {
            ("gi_temporal_checker", pairs)
        } else {
            ("gi_temporal", extents.half)
        };
        pass.tiles(
            label,
            &self.graph_pipelines.gi_temporal,
            &bindings.gi_temporal_res,
            trace_extent,
        );
        if self.reuse_lighting() {
            pass.tiles(
                "gi_temporal_reproject",
                &self.graph_pipelines.gi_temporal_reproject,
                &bindings.gi_temporal_res,
                pairs,
            );
        }
        pass.tiles(
            "gi_spatial",
            &self.graph_pipelines.gi_spatial,
            &bindings.gi_spatial_res,
            extents.half,
        );
        pass.tiles(
            "denoise_gi_temporal",
            &self.graph_pipelines.denoise_temporal,
            &bindings.gi_temporal,
            extents.half,
        );
        for bg in &bindings.gi_spatial[..denoise_passes] {
            pass.tiles(
                "denoise_gi_spatial",
                &self.graph_pipelines.denoise_spatial,
                bg,
                extents.half,
            );
        }
        if shade_air {
            if self.light_table.has_crystals()
                && let Some(crystal) = &self.graph_pipelines.crystal
            {
                crystal.reflect(pass, self, bindings, extents.half);
            } else {
                pass.tiles(
                    "reflect",
                    &self.graph_pipelines.reflect,
                    &bindings.reflect,
                    extents.half,
                );
            }
            pass.tiles(
                "denoise_reflect_temporal",
                &self.graph_pipelines.denoise_temporal,
                &bindings.reflect_temporal,
                extents.half,
            );
            pass.tiles(
                "denoise_reflect_spatial",
                &self.graph_pipelines.denoise_spatial,
                &bindings.reflect_spatial,
                extents.half,
            );
            pass.tiles(
                "sss",
                &self.graph_pipelines.sss,
                &bindings.sss,
                extents.half,
            );
        }
    }

    fn encode_post_passes(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        extents: ActiveSubExtents,
        particles_rendered: bool,
        profiler: Option<&mut PassTimestampRecorder>,
    ) {
        self.prepare_post_bindings(device, particles_rendered);
        let bindings = self.graph_textures.bindings.post[self.history_index]
            [usize::from(particles_rendered)]
        .as_ref()
        .expect("prepared post bindings");
        if self.delta_time_s > 0.0 {
            encoder.clear_buffer(&self.exposure_histogram, 0, None);
        }
        let label = "exposure, bloom and composite";
        if let Some(recorder) = profiler {
            self.dispatch_post(&mut recorder.batch(encoder, label), bindings, extents);
        } else {
            self.dispatch_post(&mut Batched.batch(encoder, label), bindings, extents);
        }
    }

    fn dispatch_post(
        &self,
        pass: &mut impl GraphPass,
        bindings: &bindings::PostBindings,
        extents: ActiveSubExtents,
    ) {
        // The histogram covers 32x32 pixels per group, adaptation uses one group.
        if self.delta_time_s > 0.0 {
            pass.dispatch(
                "exposure_histogram",
                &self.graph_pipelines.exposure_histogram,
                &bindings.exposure_hist,
                (extents.full.0.div_ceil(32), extents.full.1.div_ceil(32)),
            );
            pass.dispatch(
                "exposure_adapt",
                &self.graph_pipelines.exposure,
                &bindings.exposure,
                (1, 1),
            );
        }
        // Tier-scaled 4/6-mip 13-tap bloom pyramid (`Standard = 4`, `High = 6`).
        let bloom_mips = bindings.down.len() + 1;
        pass.tiles(
            "bloom_extract",
            &self.graph_pipelines.bloom_extract,
            &bindings.bloom_extract,
            extents.bloom_mips[0],
        );

        for level in 0..(bloom_mips - 1) {
            pass.tiles(
                "bloom_downsample",
                &self.graph_pipelines.bloom_downsample,
                &bindings.down[level],
                extents.bloom_mips[level + 1],
            );
        }

        for level in (0..(bloom_mips - 1)).rev() {
            pass.tiles(
                "bloom_upsample",
                &self.graph_pipelines.bloom_upsample,
                &bindings.up[level],
                extents.bloom_mips[level],
            );
        }

        // Final HDR/LDR composite.
        pass.tiles(
            "composite",
            &self.graph_pipelines.composite,
            &bindings.composite,
            extents.full,
        );
    }

    /// Resolve the graph and submit non-blocking probe and timing readbacks.
    ///
    /// A `COPY_DST` frame receives a copy of [`Self::out`]. An RGBA16F frame
    /// with `STORAGE_BINDING` in place of `COPY_DST` is written directly.
    pub fn encode_and_present(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &wgpu::Texture,
        preset: u32,
    ) {
        let storage = self.surface_resolve.is_some()
            && !frame.usage().contains(wgpu::TextureUsages::COPY_DST)
            && frame.usage().contains(wgpu::TextureUsages::STORAGE_BINDING);
        self.submit_frame(device, queue, frame, preset, storage);
    }

    fn present_window(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &wgpu::Texture,
        preset: u32,
    ) {
        let linear = self.hdr_output
            && self.format_kind == FormatKind::Rgba16Float
            && self.should_use_taau(preset);
        self.submit_frame(device, queue, frame, preset, linear);
    }

    fn submit_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &wgpu::Texture,
        preset: u32,
        bypass_packing: bool,
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("present encoder"),
        });
        self.encode_frame(
            device,
            queue,
            &mut encoder,
            preset,
            bypass_packing.then_some(frame),
            FrameDiagnostics::default(),
        );
        if !bypass_packing {
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.out,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(self.output_bytes_per_row),
                        rows_per_image: Some(self.output_height),
                    },
                },
                frame.as_image_copy(),
                wgpu::Extent3d {
                    width: self.output_width,
                    height: self.output_height,
                    depth_or_array_layers: 1,
                },
            );
        }
        self.submit_with_probe(queue, encoder);
        self.gpu_timer.submitted(queue);
    }

    fn submit_with_probe(
        &mut self,
        queue: &wgpu::Queue,
        mut encoder: wgpu::CommandEncoder,
    ) -> wgpu::SubmissionIndex {
        self.probe_readback.encode(&mut encoder, &self.probe);
        let submission = queue.submit(Some(encoder.finish()));
        self.probe_readback.start_mapping();
        submission
    }

    /// Submit the unjittered crosshair ray without advancing the frame history.
    ///
    /// For headless scene checks. Poll the returned submission and use
    /// [`Self::collect_interaction_probe`] to read the result. Interactive
    /// frames already include this dispatch in their primary visibility pass.
    pub fn submit_interaction_probe(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> wgpu::SubmissionIndex {
        self.sync_view_bodies(device, queue);
        self.write_overlay_params(queue);
        self.prepare_scene_bindings(device);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("interaction probe"),
        });
        self.encode_raymarch(&mut encoder, None, None);
        self.submit_with_probe(queue, encoder)
    }
}

const fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32 & 1) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let shift = frac.leading_zeros() - 21;
            let norm_exp = 127 - 14 - shift;
            let norm_frac = (frac << shift) & 0x03FF;
            sign | (norm_exp << 23) | (norm_frac << 13)
        }
    } else if exp == 0x1F {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        let norm_exp = exp + (127 - 15);
        sign | (norm_exp << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

impl ComputePresenter {
    /// Execute the compute pipeline and read back the raw surface-formatted
    /// bytes produced by the present upscale pass.
    ///
    /// # Panics
    ///
    /// Panics if GPU buffer mapping fails or the internal callback mutex is
    /// poisoned.
    pub fn render_to_surface_bytes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        preset: u32,
    ) -> PresentedSurfaceBytes {
        let out_size = u64::from(self.output_bytes_per_row) * u64::from(self.output_height);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("present surface readback"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("present readback encoder"),
        });
        self.encode_compute_only(device, queue, &mut encoder, preset);
        encoder.copy_buffer_to_buffer(&self.out, 0, &readback, 0, out_size);
        queue.submit(Some(encoder.finish()));
        self.gpu_timer.submitted(queue);

        let bytes = map_read_buffer_blocking(device, &readback, <[u8]>::to_vec);
        PresentedSurfaceBytes {
            width: self.output_width,
            height: self.output_height,
            bytes_per_pixel: self.format_kind.bytes_per_pixel(),
            bytes_per_row: self.output_bytes_per_row,
            bytes,
        }
    }

    /// Execute an in-game frame and read back the active `Rg16Float` motion
    /// vector attachment decoded to `[f32; 2]` per pixel `(prev_uv - curr_uv)`.
    pub fn render_and_readback_motion(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 2]>) {
        let w = self.render_width;
        let h = self.render_height;
        let bpr = align_to(w * 4, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let size = u64::from(bpr) * u64::from(h);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("motion readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("motion readback encoder"),
        });
        self.encode_compute_only(device, queue, &mut encoder, IN_GAME_PRESET);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.graph_textures.motion,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        self.gpu_timer.submitted(queue);

        let vectors = read_half_pixels(device, &readback, w, h, bpr, std::convert::identity);
        (w, h, vectors)
    }

    /// Execute an in-game frame and read back the active half-resolution
    /// temporally+spatially denoised GI texture (`Rgba16Float`) decoded to
    /// `[f32; 4]` per half-res pixel.
    pub fn render_and_readback_gi_denoised(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let half_w = (self.render_width / 2).max(1);
        let half_h = (self.render_height / 2).max(1);
        let even = self.effective_denoise_passes().is_multiple_of(2);
        self.render_and_readback_rgba16f_texture(
            device,
            queue,
            half_w,
            half_h,
            "gi denoised readback",
            |t| if even { &t.gi } else { &t.gi_denoised },
        )
    }

    fn render_and_readback_rgba16f_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        label: &str,
        select_tex: impl FnOnce(&GraphTextures) -> &wgpu::Texture,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let bpr = align_to(width * 8, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let size = u64::from(bpr) * u64::from(height);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        let copy = LightingReadback {
            source: select_tex(&self.graph_textures).clone(),
            target: wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(height),
                },
            },
            extent: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        };
        self.encode_frame(
            device,
            queue,
            &mut encoder,
            IN_GAME_PRESET,
            None,
            FrameDiagnostics {
                profiler: None,
                lighting: Some(copy),
            },
        );
        queue.submit(Some(encoder.finish()));
        self.gpu_timer.submitted(queue);

        let rgba = read_half_pixels(
            device,
            &readback,
            width,
            height,
            bpr,
            std::convert::identity,
        );
        (width, height, rgba)
    }

    /// Execute an in-game frame and read back the half-resolution raw GGX
    /// reflection output (`Rgba16Float`) before temporal-spatial denoising.
    pub fn render_and_readback_reflect_raw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let half_w = (self.render_width / 2).max(1);
        let half_h = (self.render_height / 2).max(1);
        self.render_and_readback_rgba16f_texture(
            device,
            queue,
            half_w,
            half_h,
            "reflect raw readback",
            |t| &t.reflect,
        )
    }

    /// Execute an in-game frame and read back the half-resolution denoised GGX
    /// reflection texture (`Rgba16Float`).
    pub fn render_and_readback_reflect_denoised(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let half_w = (self.render_width / 2).max(1);
        let half_h = (self.render_height / 2).max(1);
        self.render_and_readback_rgba16f_texture(
            device,
            queue,
            half_w,
            half_h,
            "reflect denoised readback",
            |t| &t.reflect_denoised,
        )
    }

    /// Execute an in-game frame and read back the half-resolution subsurface
    /// scattering radiance texture (`Rgba16Float`) from `sss.wgsl`.
    pub fn render_and_readback_sss(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let (half_w, half_h) =
            ActiveSubExtents::from_render(self.render_width, self.render_height).half;
        self.render_and_readback_rgba16f_texture(
            device,
            queue,
            half_w,
            half_h,
            "sss readback",
            |t| &t.sss,
        )
    }

    /// Execute an in-game frame and read back the pre-atmosphere linear HDR
    /// shaded radiance texture (`Rgba16Float`) emitted by `shade.wgsl`.
    pub fn render_and_readback_hdr_shaded(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let w = self.render_width;
        let h = self.render_height;
        self.render_and_readback_rgba16f_texture(device, queue, w, h, "hdr shaded readback", |t| {
            &t.hdr_scene
        })
    }

    /// Execute an in-game frame and read back the pre-post-process linear HDR
    /// radiance buffer (output of `shade.wgsl` before atmosphere/bloom/
    /// exposure/tonemapping) for physical transport verification against the
    /// path-traced reference.
    pub fn render_and_readback_hdr_lit(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        self.render_and_readback_hdr_shaded(device, queue)
    }

    /// Execute an in-game frame and read back the full-resolution `ReSTIR` DI
    /// direct illumination buffer (`di_out`, linear HDR radiance).
    pub fn render_and_readback_di(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let w = self.render_width;
        let h = self.render_height;
        self.render_and_readback_rgba16f_texture(device, queue, w, h, "restir_di readback", |t| {
            &t.di_out
        })
    }

    /// Execute the compute pipeline and decode the 8-bit surface buffer into
    /// tightly packed RGB bytes.
    ///
    /// # Panics
    ///
    /// Panics if this presenter was not created with an 8-bit sRGB surface
    /// format (`Bgra8UnormSrgb` or `Rgba8UnormSrgb`).
    pub fn render_to_rgb(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        preset: u32,
    ) -> PresentedRgbFrame {
        assert!(
            matches!(
                self.format_kind,
                FormatKind::Bgra8Srgb | FormatKind::Rgba8Srgb
            ),
            "rgb capture requires an 8-bit sRGB presenter"
        );
        let raw = self.render_to_surface_bytes(device, queue, preset);
        let mut rgb = Vec::with_capacity((raw.width * raw.height * 3) as usize);
        for y in 0..raw.height {
            let row_start = (y * raw.bytes_per_row) as usize;
            let row = &raw.bytes[row_start..row_start + (raw.width * 4) as usize];
            match self.format_kind {
                FormatKind::Bgra8Srgb => {
                    for px in row.as_chunks::<4>().0 {
                        rgb.extend_from_slice(&[px[2], px[1], px[0]]);
                    }
                }
                FormatKind::Rgba8Srgb => {
                    for px in row.as_chunks::<4>().0 {
                        rgb.extend_from_slice(&[px[0], px[1], px[2]]);
                    }
                }
                FormatKind::Rgba16Float => unreachable!("guarded by assertion above"),
            }
        }

        PresentedRgbFrame {
            width: raw.width,
            height: raw.height,
            rgb,
        }
    }

    /// Execute the HDR compute pipeline and decode linear scRGB `Rgba16Float`
    /// surface output into `[f32; 4]` pixels.
    ///
    /// # Panics
    ///
    /// Panics if this presenter was not created with `Rgba16Float`.
    pub fn render_to_hdr_f32(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        preset: u32,
    ) -> PresentedHdrFrame {
        assert!(
            matches!(self.format_kind, FormatKind::Rgba16Float),
            "hdr capture requires an Rgba16Float presenter"
        );
        let raw = self.render_to_surface_bytes(device, queue, preset);
        let mut rgba = Vec::with_capacity((raw.width * raw.height) as usize);
        for y in 0..raw.height {
            let row_start = (y * raw.bytes_per_row) as usize;
            let row = &raw.bytes[row_start..row_start + (raw.width * 8) as usize];
            for px in row.as_chunks::<8>().0 {
                let r = f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
                let g = f16_to_f32(u16::from_le_bytes([px[2], px[3]]));
                let b = f16_to_f32(u16::from_le_bytes([px[4], px[5]]));
                let a = f16_to_f32(u16::from_le_bytes([px[6], px[7]]));
                rgba.push([r, g, b, a]);
            }
        }
        PresentedHdrFrame {
            width: raw.width,
            height: raw.height,
            rgba,
        }
    }

    /// Snapshot the current camera and sun state for [`ReferenceRenderer`].
    #[must_use]
    pub const fn reference_camera(&self) -> ReferenceCamera {
        ReferenceCamera {
            origin: self.camera_origin,
            offset: self.camera_offset,
            frame: self.camera_frame,
            yaw_radians: self.camera_angles[0],
            pitch_radians: self.camera_angles[1],
            fov_degrees: self.camera_fov_degrees,
            sun_direction: self.sun_dir,
        }
    }

    /// Active GPU scene storage buffer (either legacy packed words or persistent arena).
    #[must_use]
    pub fn scene_storage_buffer(&self) -> &wgpu::Buffer {
        self.active_scene_buffer()
    }

    /// Uploaded GPU material palette storage buffer.
    #[must_use]
    pub const fn material_palette_buffer(&self) -> &wgpu::Buffer {
        &self.material_palette
    }

    /// Uploaded GPU planet impostors storage buffer.
    #[must_use]
    pub const fn planet_impostors_buffer(&self) -> &wgpu::Buffer {
        &self.planet_impostors
    }

    /// Output swapchain dimensions `(width, height)`.
    #[must_use]
    pub const fn output_dimensions(&self) -> (u32, u32) {
        (self.output_width, self.output_height)
    }

    /// Internal render dimensions `(width, height)` after `RenderScale`.
    #[must_use]
    pub const fn render_dimensions(&self) -> (u32, u32) {
        (self.render_width, self.render_height)
    }

    /// Execute the real-time compute graph and read back the pre-post-processing
    /// linear-HDR radiance buffer (directly after shading and
    /// atmosphere, before bloom, eye adaptation, tone mapping, and upscaling).
    ///
    /// # Panics
    ///
    /// Panics if `preset` is not a voxel scene preset or if GPU buffer mapping fails.
    pub fn render_to_linear_hdr(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        preset: u32,
    ) -> LinearHdrImage {
        assert!(
            is_scene_preset(preset),
            "linear-HDR radiance capture requires a voxel scene preset (got {preset})"
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("linear hdr readback encoder"),
        });
        self.encode_compute_only(device, queue, &mut encoder, preset);
        let final_hdr_tex = if self.last_frame_has_particles {
            &self.graph_textures.hdr_scratch
        } else {
            &self.graph_textures.hdr_scene
        };
        let pixels = readback_rgba16f_texture(
            device,
            queue,
            encoder,
            final_hdr_tex,
            self.render_width,
            self.render_height,
            |px| {
                let [r, g, b, _] = decode_scene(px);
                [r, g, b]
            },
        );
        self.gpu_timer.submitted(queue);
        LinearHdrImage::new(self.render_width, self.render_height, pixels)
    }

    /// Execute the real-time compute graph and read back the half-resolution
    /// bloom pyramid output (`bloom_up0`) for dedicated post-processing assertions.
    ///
    /// # Panics
    ///
    /// Panics if `preset` is not a voxel scene preset or if GPU buffer mapping fails.
    pub fn render_and_read_bloom(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        preset: u32,
    ) -> LinearHdrImage {
        assert!(
            is_scene_preset(preset),
            "bloom readback requires a voxel scene preset (got {preset})"
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bloom readback encoder"),
        });
        self.encode_compute_only(device, queue, &mut encoder, preset);
        let (bw, bh) =
            ActiveSubExtents::from_render(self.render_width, self.render_height).bloom_mips[0];
        let pixels = readback_rgba16f_texture(
            device,
            queue,
            encoder,
            &self.graph_textures.bloom_up[0],
            bw,
            bh,
            |[r, g, b, _]| [r, g, b],
        );
        self.gpu_timer.submitted(queue);
        LinearHdrImage::new(bw, bh, pixels)
    }

    /// Read back the current persisted eye-adaptation exposure multiplier.
    ///
    /// # Panics
    ///
    /// Panics if GPU staging buffer mapping fails.
    #[must_use]
    pub fn read_exposure_state(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> f32 {
        self.readback_exposure_state(device, queue)[0]
    }

    /// Reset the persisted eye-adaptation state (useful for deterministic step
    /// response tests and camera teleports).
    ///
    /// # Panics
    ///
    /// Panics if `value` is not finite and strictly positive.
    pub fn reset_exposure_state(&self, queue: &wgpu::Queue, value: f32) {
        assert!(
            value.is_finite() && value > 0.0,
            "exposure state must be positive and finite"
        );
        let avg_lum = (0.18 / value).max(0.0005);
        let data: [f32; 4] = [value, avg_lum.log2(), avg_lum, 0.0];
        queue.write_buffer(&self.exposure_state, 0, cast_slice(&data));
    }

    /// Capture a high-quality path-traced reference frame of the currently
    /// loaded scene, camera, material palette, and planet impostors (used by
    /// Screenshot Mode and reference validation).
    ///
    /// # Errors
    ///
    /// Returns an error if the reference image could not be fully accumulated or read.
    pub fn capture_reference_screenshot(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: &ReferenceConfig,
    ) -> Result<ReferenceScreenshot, crate::reference::ReferenceError> {
        let renderer = ReferenceRenderer::new(device);
        let export = ReferenceConfig {
            exposure: config.exposure * self.exposure,
            ..*config
        };
        renderer.render_presenter(device, queue, self, &export, Some(&self.exposure_state))
    }

    /// The freshest interaction probe the GPU has handed back, without waiting
    /// for the frame in flight. See [`ProbeReadback`] for why this never blocks.
    pub fn collect_interaction_probe(&mut self, device: &wgpu::Device) -> InteractionProbe {
        self.probe_readback.poll(device)
    }

    /// Drop the retained target when leaving a session, so the next one does
    /// not start out pointing at a voxel from the previous world.
    pub const fn forget_interaction_probe(&mut self) {
        self.probe_readback.reset_latest();
    }

    /// Execute an in-game frame and read back the pre-composite linear HDR
    /// buffer (`Rgba16Float`) decoded to `[f32; 4]` per render pixel.
    pub fn render_and_readback_hdr_buffer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let w = self.render_width;
        let h = self.render_height;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hdr buffer readback encoder"),
        });
        self.encode_compute_only(device, queue, &mut encoder, IN_GAME_PRESET);
        let final_hdr_tex = if self.last_frame_has_particles {
            &self.graph_textures.hdr_scratch
        } else {
            &self.graph_textures.hdr_scene
        };
        let rgba =
            readback_rgba16f_texture(device, queue, encoder, final_hdr_tex, w, h, decode_scene);
        self.gpu_timer.submitted(queue);
        (w, h, rgba)
    }

    /// Execute an in-game frame and read back the quarter-resolution volumetric
    /// light-shaft buffer (`Rgba16Float`) decoded to `[f32; 4]`.
    pub fn render_and_readback_volumetric(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let (quarter_w, quarter_h) =
            ActiveSubExtents::from_render(self.render_width, self.render_height).quarter;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("volumetric readback encoder"),
        });
        self.encode_compute_only(device, queue, &mut encoder, IN_GAME_PRESET);
        let rgba = readback_rgba16f_texture(
            device,
            queue,
            encoder,
            &self.graph_textures.vol,
            quarter_w,
            quarter_h,
            std::convert::identity,
        );
        self.gpu_timer.submitted(queue);
        (quarter_w, quarter_h, rgba)
    }

    /// Execute an in-game frame and read back the final upsampled bloom pyramid
    /// mip 0 (`Rgba16Float`) decoded to `[f32; 4]`.
    pub fn render_and_readback_bloom(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let half_w = (self.render_width / 2).max(1);
        let half_h = (self.render_height / 2).max(1);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bloom readback encoder"),
        });
        self.encode_compute_only(device, queue, &mut encoder, IN_GAME_PRESET);
        let rgba = readback_rgba16f_texture(
            device,
            queue,
            encoder,
            &self.graph_textures.bloom_up[0],
            half_w,
            half_h,
            std::convert::identity,
        );
        self.gpu_timer.submitted(queue);
        (half_w, half_h, rgba)
    }

    /// Read back the persisted eye-adaptation state `[exposure, adapted_log_lum, avg_lum, 0]`.
    #[must_use]
    pub fn readback_exposure_state(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> [f32; 4] {
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("exposure state readback"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("exposure state readback encoder"),
        });
        encoder.copy_buffer_to_buffer(&self.exposure_state, 0, &readback, 0, 16);
        queue.submit(Some(encoder.finish()));
        map_read_buffer_blocking(device, &readback, bytemuck::pod_read_unaligned)
    }

    /// Read back the GPU particle free-list counters `(free_count, alive_count)`.
    #[must_use]
    pub fn readback_particle_counters(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (i32, u32) {
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particle counters readback"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("particle counters readback encoder"),
        });
        encoder.copy_buffer_to_buffer(self.particles.counters_buffer(), 0, &readback, 0, 16);
        queue.submit(Some(encoder.finish()));
        map_read_buffer_blocking(device, &readback, |bytes| {
            let free_count = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let alive_count = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            (free_count, alive_count)
        })
    }

    /// Read back the precomputed 256x64 Bruneton transmittance LUT (`Rgba16Float`).
    #[must_use]
    pub fn readback_transmittance_lut(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Vec<[f32; 4]> {
        let encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("transmittance lut readback encoder"),
        });
        readback_rgba16f_texture(
            device,
            queue,
            encoder,
            self.atmosphere.transmittance_texture(),
            crate::atmosphere::TRANSMITTANCE_LUT_WIDTH,
            crate::atmosphere::TRANSMITTANCE_LUT_HEIGHT,
            std::convert::identity,
        )
    }
}

// Undo pack_scene in common/radiance.wgsl before comparing live
// radiance with the floating-point path tracer.
fn decode_scene([r, g, b, a]: [f32; 4]) -> [f32; 4] {
    if a > 1.0 {
        let excess = (a - 1.0) * 65_504.0;
        let factor = 1.0 + excess / crate::reference::luminance([r, g, b]);
        [r * factor, g * factor, b * factor, 1.0]
    } else {
        [r, g, b, 1.0]
    }
}

fn readback_rgba16f_texture<T>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut encoder: wgpu::CommandEncoder,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    decode: impl Fn([f32; 4]) -> T,
) -> Vec<T> {
    let bpr = align_to(width * 8, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let size = u64::from(bpr) * u64::from(height);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rgba16f texture readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));

    read_half_pixels(device, &readback, width, height, bpr, decode)
}

fn read_half_pixels<const CHANNELS: usize, T>(
    device: &wgpu::Device,
    readback: &wgpu::Buffer,
    width: u32,
    height: u32,
    bytes_per_row: u32,
    decode: impl Fn([f32; CHANNELS]) -> T,
) -> Vec<T> {
    map_read_buffer_blocking(device, readback, |bytes| {
        let mut pixels = Vec::with_capacity((width * height) as usize);
        for row in bytes.chunks_exact(bytes_per_row as usize) {
            for pixel in row.chunks_exact(CHANNELS * 2).take(width as usize) {
                pixels.push(decode(std::array::from_fn(|i| {
                    f16_to_f32(u16::from_le_bytes([pixel[i * 2], pixel[i * 2 + 1]]))
                })));
            }
        }
        pixels
    })
}

fn map_read_buffer_blocking<T>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    read: impl FnOnce(&[u8]) -> T,
) -> T {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Read, move |result| {
        tx.send(result).expect("readback receiver dropped");
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("readback poll failed");
    rx.try_recv()
        .expect("buffer readback callback did not run")
        .expect("buffer readback failed");
    let result = read(&slice.get_mapped_range());
    buffer.unmap();
    result
}

impl GpuContext {
    /// Render the compute graph into `frame` and return the latest interaction probe.
    pub fn render_compute_to_surface(
        &mut self,
        frame: &wgpu::SurfaceTexture,
        preset: u32,
    ) -> InteractionProbe {
        self.presenter
            .present_window(&self.device, &self.queue, &frame.texture, preset);
        self.presenter.collect_interaction_probe(&self.device)
    }

    /// Acquire the next swapchain frame, render the compute graph, and present it.
    pub fn present_compute(&mut self, preset: u32) -> Option<InteractionProbe> {
        let frame = self.acquire_surface_frame()?;
        let probe = self.render_compute_to_surface(&frame, preset);
        frame.present();
        Some(probe)
    }
    /// Render the active world through the built-in `REFERENCE_MODE` compute
    /// path tracer for pause-menu Screenshot Mode.
    ///
    /// # Errors
    ///
    /// Returns an error if the reference image could not be fully accumulated or read.
    pub fn capture_reference_screenshot(
        &self,
        config: &ReferenceConfig,
    ) -> Result<ReferenceScreenshot, crate::reference::ReferenceError> {
        self.presenter
            .capture_reference_screenshot(&self.device, &self.queue, config)
    }

    /// Poll hardware GPU timestamps and update DRS with zero texture allocations.
    pub fn update_drs(
        &mut self,
        controller: &mut DynamicResolutionController,
        cpu_fallback_ms: f32,
    ) -> DrsFrameControl {
        self.presenter
            .update_drs(&self.device, &self.queue, controller, cpu_fallback_ms)
    }
}
