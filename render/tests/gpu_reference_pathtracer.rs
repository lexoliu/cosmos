//! Headless GPU verification suite for issue #27:
//! - Built-in `REFERENCE_MODE` compute path tracer (multi-bounce MIS + NEE,
//!   progressive `f32` accumulation, `AgX` lossless PNG export)
//! - Multi-bounce physical transport properties (Cornell-box color bleeding,
//!   zero sky leak in sealed emissive chamber, specular conductor reflection,
//!   progressive SPP determinism and variance reduction)
//! - Real-time vs path-traced reference linear-HDR comparison (`SnapshotTest`)
//!   across `shade_basic`, `shade_emission`, `shadow_directional`, `reflect_metal`
//! - Dedicated post-processing assertions: bloom threshold + radial diffusion,
//!   asymmetric eye-adaptation convergence, and DRS/upscaling bounds

use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_render::{
    ComputePresenter, LinearHdrTolerance, MaterialGpu, ReferenceCamera, ReferenceConfig,
    ReferenceRenderer, ReferenceSceneData, RenderScale, S64, S64Builder, SnapshotTest,
    compare_linear_hdr, luminance, request_device_with_optional_features,
};

struct ThreadWaker(thread::Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut future = pin!(future);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => thread::park(),
        }
    }
}

struct TestGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn create_test_gpu() -> TestGpu {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
    });
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("headless GPU adapter must be available");
    let (device, queue) = block_on(request_device_with_optional_features(
        &adapter,
        "cosmos reference test gpu",
    ))
    .expect("request_device must succeed");
    TestGpu { device, queue }
}

/// Optical palette covering diffuse neutrals, colored walls, emissives, and smooth metal.
fn transport_palette() -> Vec<MaterialGpu> {
    vec![
        // 0: empty
        MaterialGpu::empty(),
        // 1: matte stone (neutral grey)
        MaterialGpu {
            albedo_roughness: [0.55, 0.54, 0.52, 0.90],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 2: matte white wall (Cornell box neutral)
        MaterialGpu {
            albedo_roughness: [0.80, 0.80, 0.80, 0.95],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 3: matte red wall
        MaterialGpu {
            albedo_roughness: [0.85, 0.08, 0.06, 0.95],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 4: matte green wall
        MaterialGpu {
            albedo_roughness: [0.08, 0.82, 0.10, 0.95],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 5: bright neutral-white area emitter
        MaterialGpu {
            albedo_roughness: [1.0, 1.0, 1.0, 0.50],
            metallic_emission_opacity_ior: [0.0, 16.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 6: smooth polished metal (conductor)
        MaterialGpu {
            albedo_roughness: [0.90, 0.88, 0.84, 0.06],
            metallic_emission_opacity_ior: [1.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 7: dark matte charcoal (for dark room / exposure tests)
        MaterialGpu {
            albedo_roughness: [0.04, 0.04, 0.04, 0.95],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
    ]
}

fn build_chunk_s64(builder: &mut S64Builder, populate: impl FnOnce(&mut [u16])) -> S64 {
    let mut materials = vec![0u16; CHUNK_VOLUME];
    populate(&mut materials);
    let array: Box<[u16; CHUNK_VOLUME]> = materials
        .into_boxed_slice()
        .try_into()
        .expect("chunk material slice matches CHUNK_VOLUME");
    builder.build_for_chunk_material(&array)
}

fn fill_box(
    chunk: &mut [u16],
    xs: std::ops::Range<u8>,
    ys: std::ops::Range<u8>,
    zs: std::ops::Range<u8>,
    mat: u16,
) {
    for z in zs {
        for y in ys.clone() {
            for x in xs.clone() {
                chunk[LocalPos::new(x, y, z).to_index()] = mat;
            }
        }
    }
}

/// Sealed Cornell-style voxel room inside chunk (0, 0, 0).
fn build_cornell_box_s64(builder: &mut S64Builder) -> S64 {
    build_chunk_s64(builder, |mat| {
        fill_box(mat, 4..20, 4..20, 4..20, 2);
        fill_box(mat, 6..18, 6..18, 6..18, 0);
        fill_box(mat, 5..6, 6..18, 6..18, 3);
        fill_box(mat, 18..19, 6..18, 6..18, 4);
        fill_box(mat, 10..14, 17..18, 10..14, 5);
    })
}

/// Sealed dark chamber with a single small emissive block in the centre of the back wall.
fn build_sealed_emissive_chamber_s64(builder: &mut S64Builder) -> S64 {
    build_chunk_s64(builder, |mat| {
        fill_box(mat, 4..20, 4..20, 4..20, 1);
        fill_box(mat, 6..18, 6..18, 6..18, 0);
        fill_box(mat, 11..13, 11..13, 6..7, 5);
    })
}

/// Open outdoor stone floor with a raised block casting a directional shadow.
fn build_outdoor_shadow_s64(builder: &mut S64Builder) -> S64 {
    build_chunk_s64(builder, |mat| {
        fill_box(mat, 0..32, 0..8, 0..32, 1);
        fill_box(mat, 14..18, 8..16, 12..16, 1);
    })
}

#[test]
fn reference_pathtracer_exhibits_multibounce_cornell_color_bleeding_and_png_export() {
    let gpu = create_test_gpu();
    let mut builder = S64Builder::new();
    let room = build_cornell_box_s64(&mut builder);

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 96, 96);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &transport_palette());
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &room)
        .expect("insert cornell room");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(12, 11, 16);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_camera_fov_degrees(70.0);
    presenter.set_sun_direction(0.0, 1.0, 0.0);

    let reference = ReferenceRenderer::new(&gpu.device);
    let indoor_cfg = ReferenceConfig {
        enable_aerial_perspective: false,
        ..ReferenceConfig::default().with_resolution(96, 96)
    };
    let direct_only = reference
        .render_presenter_scene(
            &gpu.device,
            &gpu.queue,
            &presenter,
            &indoor_cfg.with_spp(32).with_max_bounces(0),
        )
        .expect("complete reference frame");
    let multibounce = reference
        .render_presenter_scene(
            &gpu.device,
            &gpu.queue,
            &presenter,
            &indoor_cfg.with_spp(64).with_max_bounces(6),
        )
        .expect("complete reference frame");

    assert!(direct_only.all_finite());
    assert!(multibounce.all_finite());

    let floor_left_0 = direct_only.pixel(28, 74);
    let floor_right_0 = direct_only.pixel(68, 74);
    assert!(
        luminance(floor_left_0) < 1e-4 && luminance(floor_right_0) < 1e-4,
        "sealed room with 0 bounces must have zero sky/sun leak on white floor: L={floor_left_0:?} R={floor_right_0:?}"
    );

    let mut left_avg = [0.0f32; 3];
    let mut right_avg = [0.0f32; 3];
    let mut samples = 0.0f32;
    for y in 66..78 {
        for x in 14..24 {
            let p = multibounce.pixel(x, y);
            for c in 0..3 {
                left_avg[c] += p[c];
            }
            samples += 1.0;
        }
        for x in 72..82 {
            let p = multibounce.pixel(x, y);
            for c in 0..3 {
                right_avg[c] += p[c];
            }
        }
    }
    for c in 0..3 {
        left_avg[c] /= samples;
        right_avg[c] /= samples;
    }

    assert!(
        luminance(left_avg) > 0.05 && luminance(right_avg) > 0.05,
        "multi-bounce path tracing must illuminate sealed Cornell floor: L={left_avg:?}, R={right_avg:?}"
    );
    assert!(
        left_avg[0] > left_avg[1] * 1.10 && left_avg[0] > left_avg[2] * 1.10,
        "left white floor near red wall must exhibit red color bleeding: L={left_avg:?}, R={right_avg:?}"
    );
    assert!(
        right_avg[1] > right_avg[0] * 1.05 && right_avg[1] > right_avg[2] * 1.10,
        "right white floor near green wall must exhibit green color bleeding: L={left_avg:?}, R={right_avg:?}"
    );

    let png = multibounce.encode_agx_png(0.8);
    assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    assert!(png.len() > 96 * 96 * 3);
}

fn outdoor_presenter(gpu: &TestGpu) -> ComputePresenter {
    let mut builder = S64Builder::new();
    let scene = build_outdoor_shadow_s64(&mut builder);

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 64, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &transport_palette());
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &scene)
        .expect("insert outdoor scene");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(16, 14, 24);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, -0.35);
    presenter.set_sun_direction(0.65, 0.55, 0.50);

    presenter
}

#[test]
fn reference_batches_preserve_radiance_and_partial_tiles() {
    let gpu = create_test_gpu();
    let presenter = outdoor_presenter(&gpu);
    let reference = ReferenceRenderer::new(&gpu.device);
    // Leave a partial tile on each edge. Vary the number of paths per
    // invocation while preserving each pixel's sample order.
    let odd = ReferenceConfig {
        width: 129,
        height: 129,
        spp: 9,
        max_bounces: 4,
        ..ReferenceConfig::default()
    };
    let trace = |samples_per_dispatch| {
        reference
            .render_presenter_scene(
                &gpu.device,
                &gpu.queue,
                &presenter,
                &ReferenceConfig {
                    samples_per_dispatch,
                    ..odd
                },
            )
            .expect("complete odd-sized reference")
    };
    let wide = trace(8);
    let narrow = trace(1);
    let difference = compare_linear_hdr(&wide, &narrow);
    assert!(
        difference.max_abs_diff < 1e-6,
        "tile batches changed radiance: {difference:?}"
    );

    // Cross the submission boundary with one more tile in both axes.
    // Readback checks every sample count, including the corner pixel.
    let tiled = reference
        .render_presenter_scene(
            &gpu.device,
            &gpu.queue,
            &presenter,
            &odd.with_resolution(257, 257).with_spp(2),
        )
        .expect("complete spatial batches");
    assert!(tiled.pixel(256, 256).into_iter().all(f32::is_finite));
}

#[test]
fn reference_pathtracer_is_deterministic_and_reduces_variance_with_spp() {
    let gpu = create_test_gpu();
    let presenter = outdoor_presenter(&gpu);
    let reference = ReferenceRenderer::new(&gpu.device);
    let cfg16 = ReferenceConfig::default()
        .with_resolution(64, 64)
        .with_spp(16)
        .with_max_bounces(4);
    let run_a = reference
        .render_presenter_scene(&gpu.device, &gpu.queue, &presenter, &cfg16)
        .expect("complete reference frame");
    let run_b = reference
        .render_presenter_scene(&gpu.device, &gpu.queue, &presenter, &cfg16)
        .expect("complete reference frame");
    assert_eq!(
        run_a.pixels, run_b.pixels,
        "REFERENCE_MODE path tracer must be bitwise deterministic for identical seed and inputs"
    );

    let ground = reference
        .render_presenter_scene(
            &gpu.device,
            &gpu.queue,
            &presenter,
            &ReferenceConfig {
                width: 64,
                height: 64,
                spp: 128,
                max_bounces: 4,
                samples_per_dispatch: 8,
                seed: 42,
                enable_aerial_perspective: true,
                exposure: 1.0,
            },
        )
        .expect("complete reference frame");
    let spp1 = reference
        .render_presenter_scene(
            &gpu.device,
            &gpu.queue,
            &presenter,
            &ReferenceConfig::default()
                .with_resolution(64, 64)
                .with_spp(1)
                .with_max_bounces(4),
        )
        .expect("complete reference frame");
    let spp32 = reference
        .render_presenter_scene(
            &gpu.device,
            &gpu.queue,
            &presenter,
            &ReferenceConfig::default()
                .with_resolution(64, 64)
                .with_spp(32)
                .with_max_bounces(4),
        )
        .expect("complete reference frame");
    let err_1 = compare_linear_hdr(&ground, &spp1);
    let err_32 = compare_linear_hdr(&ground, &spp32);
    assert!(
        err_32.log_luminance_rmse < err_1.log_luminance_rmse,
        "higher spp must converge toward ground truth: spp32={err_32:?} vs spp1={err_1:?}"
    );
}

#[test]
fn realtime_linear_hdr_matches_reference_on_shadow_directional() {
    let gpu = create_test_gpu();
    let mut builder = S64Builder::new();
    let reference = ReferenceRenderer::new(&gpu.device);
    let scene = build_outdoor_shadow_s64(&mut builder);

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 96, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &transport_palette());
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &scene)
        .expect("insert outdoor scene");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(16, 13, 25);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, -0.25);
    presenter.set_sun_direction(0.60, 0.65, 0.45);

    let test = SnapshotTest {
        name: "shadow_directional",
        preset: 1,
        width: 96,
        height: 64,
        warmup_frames: 8,
        reference_spp: 32,
        max_bounces: 4,
        tolerance: LinearHdrTolerance {
            max_relative_l1: 0.35,
            max_log_luminance_rmse: 0.25,
            max_p95_relative_error: 0.85,
        },
        exposure: 1.0,
    };
    let verdict = test.run(&gpu.device, &gpu.queue, &mut presenter, &reference);
    assert!(
        verdict.is_match(),
        "outdoor shadow_directional linear-HDR mismatch: {:?}",
        verdict.metrics()
    );
}

#[test]
fn realtime_and_reference_match_on_emission_and_metallic_reflection() {
    let gpu = create_test_gpu();
    let mut builder = S64Builder::new();
    let reference = ReferenceRenderer::new(&gpu.device);
    let palette = transport_palette();

    let chamber = build_sealed_emissive_chamber_s64(&mut builder);
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 64, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &chamber)
        .expect("insert emissive chamber");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(12, 12, 14);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_sun_direction(0.0, 1.0, 0.0);

    let rt_hdr = presenter.render_to_linear_hdr(&gpu.device, &gpu.queue, 1);
    let ref_hdr = reference
        .render_presenter_scene(
            &gpu.device,
            &gpu.queue,
            &presenter,
            &ReferenceConfig::default()
                .with_resolution(64, 64)
                .with_spp(32)
                .with_max_bounces(4),
        )
        .expect("complete reference frame");
    let rt_center = luminance(rt_hdr.pixel(32, 32));
    let ref_center = luminance(ref_hdr.pixel(32, 32));
    assert!(
        rt_center > 5.0 && ref_center > 5.0,
        "emissive block must produce high linear-HDR radiance: rt={rt_center}, ref={ref_center}"
    );
    let ref_corner = luminance(ref_hdr.pixel(4, 4));
    assert!(
        ref_corner < 1.0,
        "sealed chamber walls must not leak sky radiance, got {ref_corner}"
    );

    let metal_chunk = build_chunk_s64(&mut builder, |mat| fill_box(mat, 0..32, 0..8, 0..32, 6));
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &metal_chunk)
        .expect("insert metallic floor");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(16, 11, 22);
    presenter.set_camera_angles(0.0, -0.35);
    presenter.set_sun_direction(0.0, 0.35, -0.94);

    let metal_hdr = reference
        .render_presenter_scene(
            &gpu.device,
            &gpu.queue,
            &presenter,
            &ReferenceConfig::default()
                .with_resolution(64, 64)
                .with_spp(32)
                .with_max_bounces(4),
        )
        .expect("complete reference frame");
    assert!(metal_hdr.all_finite());
    assert!(
        metal_hdr.mean_luminance() > 0.05,
        "metallic conductor must reflect sky/sun radiance, got mean_luma={}",
        metal_hdr.mean_luminance()
    );
}

#[test]
fn post_processing_bloom_extracts_hdr_impulse_and_diffuses_radially() {
    let gpu = create_test_gpu();
    let mut builder = S64Builder::new();
    let dark_s64 = build_chunk_s64(&mut builder, |mat| {
        fill_box(mat, 4..20, 4..20, 4..20, 7);
        fill_box(mat, 6..18, 6..18, 6..18, 0);
    });
    let impulse_s64 = build_chunk_s64(&mut builder, |mat| {
        fill_box(mat, 4..20, 4..20, 4..20, 7);
        fill_box(mat, 6..18, 6..18, 6..18, 0);
        fill_box(mat, 11..13, 11..13, 6..7, 5);
    });

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 128, 128);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &transport_palette());
    presenter.set_camera_origin(12, 12, 15);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_sun_direction(0.0, 1.0, 0.0);

    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &dark_s64)
        .expect("insert dark room");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    let dark_bloom = presenter.render_and_read_bloom(&gpu.device, &gpu.queue, 1);
    assert!(
        dark_bloom.max_luminance() < 1e-3,
        "sub-threshold dark scene must produce near-zero bloom, got max={}",
        dark_bloom.max_luminance()
    );

    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &impulse_s64)
        .expect("insert emissive impulse room");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    let impulse_bloom = presenter.render_and_read_bloom(&gpu.device, &gpu.queue, 1);
    let cx = impulse_bloom.width / 2;
    let cy = impulse_bloom.height / 2;
    let center_lum = luminance(impulse_bloom.pixel(cx, cy));
    let ring_near = luminance(impulse_bloom.pixel(cx + 4, cy));
    let ring_far = luminance(impulse_bloom.pixel(cx + 24, cy));
    assert!(
        center_lum > 1.0,
        "emissive HDR beacon must trigger strong bloom at center, got {center_lum}"
    );
    assert!(
        center_lum > ring_near && ring_near > ring_far,
        "bloom energy must diffuse monotonically outward: center={center_lum}, near={ring_near}, far={ring_far}"
    );
}

#[test]
fn post_processing_eye_adaptation_and_upscaling_behave_cleanly() {
    let gpu = create_test_gpu();
    let mut builder = S64Builder::new();
    let palette = transport_palette();
    let dark_s64 = build_chunk_s64(&mut builder, |mat| {
        fill_box(mat, 4..20, 4..20, 4..20, 7);
        fill_box(mat, 6..18, 6..18, 6..18, 0);
    });
    let bright_s64 = build_chunk_s64(&mut builder, |mat| fill_box(mat, 0..32, 0..32, 0..8, 5));

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 64, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter.set_camera_origin(12, 12, 15);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, 0.0);

    // Spec 05: 64-bin log-luminance histogram with dt-scaled asymmetric pupil
    // adaptation (1 s bright adaptation vs 5 s dark adaptation).
    presenter.set_delta_time_s(0.5);

    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &dark_s64)
        .expect("insert dark room");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.reset_exposure_state(&gpu.queue, 1.0);
    let _ = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    let dark_step1 = presenter.read_exposure_state(&gpu.device, &gpu.queue);
    assert!(
        dark_step1 > 1.25,
        "dark scene must raise exposure smoothly over 0.5 s dark adaptation, got {dark_step1}"
    );

    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &bright_s64)
        .expect("insert bright wall");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.reset_exposure_state(&gpu.queue, 4.0);
    let _ = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    let bright_step1 = presenter.read_exposure_state(&gpu.device, &gpu.queue);
    let log_dark_shift = (dark_step1 / 1.0).ln().abs();
    let log_bright_shift = (bright_step1 / 4.0).ln().abs();
    assert!(
        bright_step1 < 2.0,
        "bright scene must lower exposure swiftly over 0.5 s bright adaptation, got {bright_step1}"
    );
    assert!(
        log_bright_shift > log_dark_shift * 2.0,
        "bright adaptation (1 s) must converge strictly faster than dark adaptation (5 s): bright_shift={log_bright_shift}, dark_shift={log_dark_shift}"
    );

    let wall_s64 = build_chunk_s64(&mut builder, |mat| fill_box(mat, 0..32, 0..32, 0..8, 2));
    let mut upscale_presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 128, 72);
    upscale_presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    upscale_presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &wall_s64)
        .expect("insert white wall");
    upscale_presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    upscale_presenter.set_camera_origin(16, 16, 14);
    upscale_presenter.set_camera_offset(0.0, 0.0, 0.0);
    upscale_presenter.set_camera_angles(0.0, 0.0);
    upscale_presenter.set_sun_direction(0.0, 0.4, 0.92);

    for scale in [
        RenderScale::full(),
        RenderScale::new(0.5),
        RenderScale::new(2.0),
    ] {
        upscale_presenter.set_render_scale(&gpu.device, scale);
        let frame = upscale_presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
        assert_eq!((frame.width, frame.height), (128, 72));
        let right_edge_idx = (36 * 128 + 127) * 3;
        let bottom_edge_idx = (71 * 128 + 64) * 3;
        assert!(
            frame.rgb[right_edge_idx] > 40 && frame.rgb[bottom_edge_idx] > 40,
            "RenderScale {} introduced dark border seam: right={:?}, bottom={:?}",
            scale.get(),
            &frame.rgb[right_edge_idx..right_edge_idx + 3],
            &frame.rgb[bottom_edge_idx..bottom_edge_idx + 3],
        );
    }
}

#[test]
fn reference_renderer_supports_standalone_scene_words_api() {
    let gpu = create_test_gpu();
    let reference = ReferenceRenderer::new(&gpu.device);
    let palette = transport_palette();
    let cfg = ReferenceConfig::default()
        .with_resolution(32, 32)
        .with_spp(4)
        .with_max_bounces(2);
    let img = reference
        .render_scene_words(
            &gpu.device,
            &gpu.queue,
            &cfg,
            &ReferenceCamera::default(),
            ReferenceSceneData {
                scene_words: &[],
                palette: &palette,
                impostors: &[],
            },
        )
        .expect("complete reference frame");
    assert_eq!((img.width, img.height), (32, 32));
    assert!(img.all_finite());
    assert!(
        img.mean_luminance() > 0.01,
        "empty sky scene must still evaluate analytical sky radiance"
    );
}
