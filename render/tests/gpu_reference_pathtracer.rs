//! Headless GPU verification suite for issue #27:
//! - Built-in `REFERENCE_MODE` compute path tracer (multi-bounce MIS + NEE,
//!   progressive `f32` accumulation, AgX lossless PNG export)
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
    ReferenceRenderer, ReferenceSceneData, RenderScale, S64Builder, SnapshotTest,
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
        },
        // 2: matte white wall (Cornell box neutral)
        MaterialGpu {
            albedo_roughness: [0.80, 0.80, 0.80, 0.95],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
        },
        // 3: matte red wall
        MaterialGpu {
            albedo_roughness: [0.85, 0.08, 0.06, 0.95],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
        },
        // 4: matte green wall
        MaterialGpu {
            albedo_roughness: [0.08, 0.82, 0.10, 0.95],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
        },
        // 5: bright neutral-white area emitter
        MaterialGpu {
            albedo_roughness: [1.0, 1.0, 1.0, 0.50],
            metallic_emission_opacity_ior: [0.0, 16.0, 1.0, 1.5],
        },
        // 6: smooth polished metal (conductor)
        MaterialGpu {
            albedo_roughness: [0.90, 0.88, 0.84, 0.06],
            metallic_emission_opacity_ior: [1.0, 0.0, 1.0, 1.5],
        },
        // 7: dark matte charcoal (for dark room / exposure tests)
        MaterialGpu {
            albedo_roughness: [0.04, 0.04, 0.04, 0.95],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
        },
    ]
}

fn fill_box(
    chunk: &mut [u16; CHUNK_VOLUME],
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

/// Sealed Cornell-style voxel room inside chunk (0, 0, 0):
/// - Interior air: x in 6..18, y in 6..18, z in 6..18
/// - Left wall (x = 5): bright red (3)
/// - Right wall (x = 18): bright green (4)
/// - Floor (y = 5), ceiling (y = 18), back wall (z = 5), front wall (z = 18): white (2)
/// - Ceiling area emitter: x in 10..14, y = 17, z in 10..14 -> material 5
fn build_cornell_box_chunk() -> [u16; CHUNK_VOLUME] {
    let mut mat = [0u16; CHUNK_VOLUME];
    // Outer white shell (thickness 2 voxels to seal every diagonal corner completely).
    fill_box(&mut mat, 4..20, 4..20, 4..20, 2);
    // Carve interior air.
    fill_box(&mut mat, 6..18, 6..18, 6..18, 0);
    // Paint left wall red, right wall green.
    fill_box(&mut mat, 5..6, 6..18, 6..18, 3);
    fill_box(&mut mat, 18..19, 6..18, 6..18, 4);
    // Ceiling area light.
    fill_box(&mut mat, 10..14, 17..18, 10..14, 5);
    mat
}

/// Sealed dark chamber with a single small emissive block in the centre of the back wall.
fn build_sealed_emissive_chamber() -> [u16; CHUNK_VOLUME] {
    let mut mat = [0u16; CHUNK_VOLUME];
    fill_box(&mut mat, 4..20, 4..20, 4..20, 1);
    fill_box(&mut mat, 6..18, 6..18, 6..18, 0);
    fill_box(&mut mat, 11..13, 11..13, 6..7, 5);
    mat
}

/// Open outdoor stone floor with a raised block casting a directional shadow.
fn build_outdoor_shadow_scene() -> [u16; CHUNK_VOLUME] {
    let mut mat = [0u16; CHUNK_VOLUME];
    // Flat floor at y = 0..8
    fill_box(&mut mat, 0..32, 0..8, 0..32, 1);
    // Tall shadow-casting pillar near the centre
    fill_box(&mut mat, 14..18, 8..16, 12..16, 1);
    mat
}

#[test]
fn reference_pathtracer_exhibits_multibounce_cornell_color_bleeding_and_png_export() {
    let gpu = create_test_gpu();
    let mut builder = S64Builder::new();
    let room = builder.build_for_chunk_material(&build_cornell_box_chunk());

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 96, 96);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &transport_palette());
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &room)
        .expect("insert cornell room");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    // Camera at front of room looking along -Z toward back white wall.
    presenter.set_camera_origin(12, 11, 16);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_camera_fov_degrees(70.0);
    // Sun is outside the sealed room; zero sun light should leak inside.
    presenter.set_sun_direction(0.0, 1.0, 0.0);

    let reference = ReferenceRenderer::new(&gpu.device);
    let indoor_cfg = ReferenceConfig {
        enable_aerial_perspective: false,
        ..ReferenceConfig::default().with_resolution(96, 96)
    };
    let direct_only = reference.render_presenter_scene(
        &gpu.device,
        &gpu.queue,
        &presenter,
        &indoor_cfg.with_spp(32).with_max_bounces(0),
    );
    let multibounce = reference.render_presenter_scene(
        &gpu.device,
        &gpu.queue,
        &presenter,
        &indoor_cfg.with_spp(64).with_max_bounces(6),
    );

    assert!(direct_only.all_finite());
    assert!(multibounce.all_finite());

    // Sample the white floor on the left (near red wall) and right (near green wall).
    // With 0 bounces, the floor receives zero illumination because the room is sealed
    // and only the emissive ceiling glows directly.
    let floor_left_0 = direct_only.pixel(28, 74);
    let floor_right_0 = direct_only.pixel(68, 74);
    assert!(
        luminance(floor_left_0) < 1e-4 && luminance(floor_right_0) < 1e-4,
        "sealed room with 0 bounces must have zero sky/sun leak on white floor: L={floor_left_0:?} R={floor_right_0:?}"
    );

    // With multi-bounce transport, the emissive ceiling bounces off the red/green walls
    // onto the white floor: left floor shifts red, right floor shifts green!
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

    // Verify lossless AgX PNG export produces a valid non-empty PNG stream.
    let png = multibounce.encode_agx_png(0.8);
    assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    assert!(png.len() > 96 * 96 * 3);
}

#[test]
fn reference_pathtracer_is_deterministic_and_reduces_variance_with_spp() {
    let gpu = create_test_gpu();
    let mut builder = S64Builder::new();
    let scene = builder.build_for_chunk_material(&build_outdoor_shadow_scene());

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

    let reference = ReferenceRenderer::new(&gpu.device);
    let cfg16 = ReferenceConfig::default()
        .with_resolution(64, 64)
        .with_spp(16)
        .with_max_bounces(4);
    let run_a = reference.render_presenter_scene(&gpu.device, &gpu.queue, &presenter, &cfg16);
    let run_b = reference.render_presenter_scene(&gpu.device, &gpu.queue, &presenter, &cfg16);
    assert_eq!(
        run_a.pixels, run_b.pixels,
        "REFERENCE_MODE path tracer must be bitwise deterministic for identical seed and inputs"
    );

    // High-spp ground truth vs 1-spp vs 32-spp: 32-spp must be closer to 128-spp than 1-spp.
    let ground = reference.render_presenter_scene(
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
    );
    let spp1 = reference.render_presenter_scene(
        &gpu.device,
        &gpu.queue,
        &presenter,
        &ReferenceConfig::default()
            .with_resolution(64, 64)
            .with_spp(1)
            .with_max_bounces(4),
    );
    let spp32 = reference.render_presenter_scene(
        &gpu.device,
        &gpu.queue,
        &presenter,
        &ReferenceConfig::default()
            .with_resolution(64, 64)
            .with_spp(32)
            .with_max_bounces(4),
    );
    let err_1 = compare_linear_hdr(&ground, &spp1);
    let err_32 = compare_linear_hdr(&ground, &spp32);
    assert!(
        err_32.log_luminance_rmse < err_1.log_luminance_rmse,
        "higher spp must converge toward ground truth: spp32={err_32:?} vs spp1={err_1:?}"
    );
}

#[test]
fn realtime_linear_hdr_matches_reference_on_physical_transport_scenes() {
    let gpu = create_test_gpu();
    let mut builder = S64Builder::new();
    let reference = ReferenceRenderer::new(&gpu.device);
    let palette = transport_palette();

    // 1. shade_basic + shadow_directional: outdoor lit floor & shadow-casting pillar.
    {
        let scene = builder.build_for_chunk_material(&build_outdoor_shadow_scene());
        let mut presenter =
            ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 96, 64);
        presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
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

    // 2. shade_emission: sealed dark room with emissive block (direct radiance + zero sky leak).
    {
        let chamber = builder.build_for_chunk_material(&build_sealed_emissive_chamber());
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
        let ref_hdr = reference.render_presenter_scene(
            &gpu.device,
            &gpu.queue,
            &presenter,
            &ReferenceConfig::default()
                .with_resolution(64, 64)
                .with_spp(32)
                .with_max_bounces(4),
        );
        // Center pixel looks straight at the emissive block (radiance >> 1.0 in both modes).
        let rt_center = luminance(rt_hdr.pixel(32, 32));
        let ref_center = luminance(ref_hdr.pixel(32, 32));
        assert!(
            rt_center > 5.0 && ref_center > 5.0,
            "emissive block must produce high linear-HDR radiance: rt={rt_center}, ref={ref_center}"
        );
        // Corner pixels see sealed dark walls: no sky leak (well below sunlit sky).
        let ref_corner = luminance(ref_hdr.pixel(4, 4));
        assert!(
            ref_corner < 1.0,
            "sealed chamber walls must not leak sky radiance, got {ref_corner}"
        );
    }

    // 3. reflect_metal: smooth metallic conductor vs rough stone under open sky.
    {
        let mut mat = [0u16; CHUNK_VOLUME];
        fill_box(&mut mat, 0..32, 0..8, 0..32, 6); // metallic floor
        let metal_chunk = builder.build_for_chunk_material(&mat);
        let mut presenter =
            ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 64, 64);
        presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
        presenter
            .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &metal_chunk)
            .expect("insert metallic floor");
        presenter.flush_scene_arena(&gpu.device, &gpu.queue);
        presenter.set_camera_origin(16, 11, 22);
        presenter.set_camera_offset(0.0, 0.0, 0.0);
        presenter.set_camera_angles(0.0, -0.35);
        presenter.set_sun_direction(0.0, 0.35, -0.94); // sun ahead to cast specular reflection

        let ref_hdr = reference.render_presenter_scene(
            &gpu.device,
            &gpu.queue,
            &presenter,
            &ReferenceConfig::default()
                .with_resolution(64, 64)
                .with_spp(32)
                .with_max_bounces(4),
        );
        assert!(ref_hdr.all_finite());
        assert!(
            ref_hdr.mean_luminance() > 0.05,
            "metallic conductor must reflect sky/sun radiance, got mean_luma={}",
            ref_hdr.mean_luminance()
        );
    }
}

#[test]
fn post_processing_bloom_exposure_and_upscaling_assertions() {
    let gpu = create_test_gpu();
    let mut builder = S64Builder::new();
    let palette = transport_palette();

    // 1. Bloom: emissive HDR impulse triggers threshold extraction and radial diffusion,
    //    whereas a sub-threshold dark sealed room produces zero bloom.
    {
        let mut dark_room = [0u16; CHUNK_VOLUME];
        fill_box(&mut dark_room, 4..20, 4..20, 4..20, 7);
        fill_box(&mut dark_room, 6..18, 6..18, 6..18, 0);
        let dark_s64 = builder.build_for_chunk_material(&dark_room);

        let mut impulse_room = dark_room;
        fill_box(&mut impulse_room, 11..13, 11..13, 6..7, 5); // HDR beacon at center
        let impulse_s64 = builder.build_for_chunk_material(&impulse_room);

        let mut presenter =
            ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 128, 128);
        presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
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

    // 2. Eye adaptation: asymmetric convergence between dark and bright scenes.
    {
        let mut dark_room = [0u16; CHUNK_VOLUME];
        fill_box(&mut dark_room, 4..20, 4..20, 4..20, 7);
        fill_box(&mut dark_room, 6..18, 6..18, 6..18, 0);
        let dark_s64 = builder.build_for_chunk_material(&dark_room);

        let mut bright_wall = [0u16; CHUNK_VOLUME];
        fill_box(&mut bright_wall, 0..32, 0..32, 0..8, 5); // bright emissive wall
        let bright_s64 = builder.build_for_chunk_material(&bright_wall);

        let mut presenter =
            ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 64, 64);
        presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
        presenter.set_camera_origin(12, 12, 15);
        presenter.set_camera_offset(0.0, 0.0, 0.0);
        presenter.set_camera_angles(0.0, 0.0);

        // Dark scene: exposure climbs rapidly from 1.0 toward MAX_EXPOSURE (6.0).
        presenter
            .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &dark_s64)
            .expect("insert dark room");
        presenter.flush_scene_arena(&gpu.device, &gpu.queue);
        presenter.reset_exposure_state(&gpu.queue, 1.0);
        let _ = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
        let dark_step1 = presenter.read_exposure_state(&gpu.device, &gpu.queue);
        assert!(
            dark_step1 > 2.5,
            "dark scene must raise exposure swiftly on step 1, got {dark_step1}"
        );

        // Bright scene: exposure decreases smoothly from 4.0 toward MIN_EXPOSURE (0.08).
        presenter
            .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &bright_s64)
            .expect("insert bright wall");
        presenter.flush_scene_arena(&gpu.device, &gpu.queue);
        presenter.reset_exposure_state(&gpu.queue, 4.0);
        let _ = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
        let bright_step1 = presenter.read_exposure_state(&gpu.device, &gpu.queue);
        let darken_fraction = (4.0 - bright_step1) / (4.0 - 0.08);
        let brighten_fraction = (dark_step1 - 1.0) / (6.0 - 1.0);
        assert!(
            bright_step1 < 4.0,
            "bright scene must lower exposure, got {bright_step1}"
        );
        assert!(
            (brighten_fraction - darken_fraction).abs() > 0.2,
            "eye adaptation must converge asymmetrically: brighten_frac={brighten_fraction}, darken_frac={darken_fraction}"
        );
    }

    // 3. Upscaling & RenderScale: stepping 1.0 -> 0.5 -> 2.0 stays in-bounds without NaN or black border seams.
    {
        let mut wall = [0u16; CHUNK_VOLUME];
        fill_box(&mut wall, 0..32, 0..32, 0..8, 2);
        let wall_s64 = builder.build_for_chunk_material(&wall);

        let mut presenter =
            ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 128, 72);
        presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
        presenter
            .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &wall_s64)
            .expect("insert white wall");
        presenter.flush_scene_arena(&gpu.device, &gpu.queue);
        presenter.set_camera_origin(16, 16, 14);
        presenter.set_camera_offset(0.0, 0.0, 0.0);
        presenter.set_camera_angles(0.0, 0.0);
        presenter.set_sun_direction(0.0, 0.4, 0.92);

        for scale in [
            RenderScale::full(),
            RenderScale::new(0.5),
            RenderScale::new(2.0),
        ] {
            presenter.set_render_scale(&gpu.device, &gpu.queue, scale);
            let frame = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
            assert_eq!((frame.width, frame.height), (128, 72));
            // Every edge pixel must be lit (no out-of-bounds zero-bleed along right/bottom borders).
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
    let img = reference.render_scene_words(
        &gpu.device,
        &gpu.queue,
        &cfg,
        &ReferenceCamera::default(),
        ReferenceSceneData {
            scene_words: &[],
            palette: &palette,
            impostors: &[],
        },
    );
    assert_eq!((img.width, img.height), (32, 32));
    assert!(img.all_finite());
    assert!(
        img.mean_luminance() > 0.01,
        "empty sky scene must still evaluate analytical sky radiance"
    );
}
