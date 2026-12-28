//! Headless `wgpu` GPU verification tests for issue #28 on Tesla T4:
//! - Zero GPU texture allocations across repeated DRS scale steps (`0.5 -> 1.0 -> 0.65`)
//! - Hardware `wgpu::QueryType::Timestamp` readout driving `DynamicResolutionController`
//!   plus clean CPU fallback when `TIMESTAMP_QUERY` is absent
//! - `rg16float` camera-relative and dynamic-body motion vectors with Halton sub-pixel jitter
//! - 128x128x64 STBN + temporal-spatial denoiser convergence on 1-spp GI
//! - `ComputeTAAU` (`TemporalUpscaler`) DRS convergence without disocclusion ghosting

use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_render::{
    BodyMotionRegion, ComputePresenter, DynamicResolutionController, MaterialGpu,
    PlatformCapabilities, PresentedSurfaceBytes, RenderScale, S64Builder, TimingSource,
    UpscalerBackend, optional_device_features, request_device_with_optional_features,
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
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn request_test_adapter() -> wgpu::Adapter {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
    });
    block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("headless GPU adapter must be available")
}

fn create_test_gpu_with_optional_features() -> TestGpu {
    let adapter = request_test_adapter();
    let (device, queue) = block_on(request_device_with_optional_features(
        &adapter,
        "cosmos #28 test gpu",
    ))
    .expect("request_device_with_optional_features must succeed");
    TestGpu {
        adapter,
        device,
        queue,
    }
}

fn create_test_gpu_without_timestamps() -> TestGpu {
    let adapter = request_test_adapter();
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("cosmos #28 test gpu no timestamps"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::default(),
    }))
    .expect("request_device with empty features must succeed");
    TestGpu {
        adapter,
        device,
        queue,
    }
}

fn test_palette() -> Vec<MaterialGpu> {
    vec![
        MaterialGpu::empty(),
        // 1: bright red matte
        MaterialGpu {
            albedo_roughness: [0.95, 0.06, 0.06, 0.88],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 2: bright green matte
        MaterialGpu {
            albedo_roughness: [0.06, 0.95, 0.06, 0.88],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 3: bright blue matte
        MaterialGpu {
            albedo_roughness: [0.06, 0.14, 0.95, 0.88],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 4: neutral grey diffuse (ideal for measuring indirect GI colour bleed)
        MaterialGpu {
            albedo_roughness: [0.85, 0.85, 0.85, 0.92],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
    ]
}

fn solid_chunk(material: u16) -> Box<[u16; CHUNK_VOLUME]> {
    vec![material; CHUNK_VOLUME]
        .into_boxed_slice()
        .try_into()
        .expect("chunk length matches CHUNK_VOLUME")
}

fn rgb_at(frame: &cosmos_render::PresentedRgbFrame, x: u32, y: u32) -> [u8; 3] {
    let idx = ((y * frame.width + x) * 3) as usize;
    [frame.rgb[idx], frame.rgb[idx + 1], frame.rgb[idx + 2]]
}

fn surface_pixels(gpu: &TestGpu, image: &wgpu::Texture) -> PresentedSurfaceBytes {
    let (d, q) = (&gpu.device, &gpu.queue);
    // RGBA16F is eight bytes per texel. Include row padding for the copy.
    let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let stride = (image.width() * 8).next_multiple_of(alignment);
    let readback = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("HDR surface test readback"),
        size: u64::from(stride) * u64::from(image.height()),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = d.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
        image.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                bytes_per_row: Some(stride),
                ..Default::default()
            },
        },
        image.size(),
    );
    q.submit([encoder.finish()]);
    let slice = readback.slice(..);
    let (tx, rx) = flume::bounded(1);
    slice.map_async(wgpu::MapMode::Read, move |r| tx.try_send(r).unwrap());
    // Rendering has already completed when we sample the frame timer.
    d.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: Some(std::time::Duration::from_secs(30)),
    })
    .expect("finish the surface copy");
    rx.try_recv().unwrap().expect("map the surface copy");
    PresentedSurfaceBytes {
        width: image.width(),
        height: image.height(),
        bytes_per_pixel: 8,
        bytes_per_row: stride,
        bytes: slice.get_mapped_range().to_vec(),
    }
}

fn half_channels(image: &PresentedSurfaceBytes) -> impl Iterator<Item = u16> + '_ {
    assert_eq!(image.bytes_per_pixel, 8);
    assert_eq!(
        image.bytes.len(),
        (image.bytes_per_row * image.height) as usize
    );
    image
        .bytes
        .chunks_exact(image.bytes_per_row as usize)
        .flat_map(|row| row[..image.width as usize * 8].as_chunks::<2>().0)
        .copied()
        .map(u16::from_le_bytes)
}

fn compare_surface(
    gpu: &TestGpu,
    p: &mut ComputePresenter,
    image: &wgpu::Texture,
    scale: RenderScale,
    hdr: bool,
) {
    let (d, q) = (&gpu.device, &gpu.queue);
    let backend = p.upscaler_backend();
    let prepare = |p: &mut ComputePresenter| {
        p.set_render_scale(d, scale);
        p.set_hdr_output(hdr);
        p.reset_exposure_state(q, 1.0);
        p.reset_temporal_history();
        p.set_frame_index(0);
        p.set_camera_offset(0.25, 0.5, 0.5);
        p.encode_and_present(d, q, image, 1);
        p.set_camera_offset(0.5, 0.5, 0.5);
        p.set_frame_index(1);
    };
    // Consume the previous readback's sample before checking interactive frames.
    let mut drs = DynamicResolutionController::new(16.67, scale);
    let _ = p.wait_gpu_frame_ms(d, q);
    p.update_drs(d, q, &mut drs, 16.67);
    prepare(p);
    p.encode_and_present(d, q, image, 1);
    let elapsed = p.wait_gpu_frame_ms(d, q);
    let mut drs = DynamicResolutionController::new(16.67, scale);
    let control = p.update_drs(d, q, &mut drs, 16.67);
    assert_eq!(
        control.timing_source == TimingSource::GpuTimestamp,
        p.supports_gpu_timestamps()
    );
    assert_eq!(
        elapsed.is_some_and(|ms| ms > 0.0),
        p.supports_gpu_timestamps()
    );
    let actual = surface_pixels(gpu, image);
    let hit = p.collect_interaction_probe(d);
    assert_eq!((hit.has_hit, hit.material, hit.hit_z), (1, 2, -1));

    prepare(p);
    let packed = p.render_to_surface_bytes(d, q, 1);
    assert_eq!((actual.width, actual.height), (packed.width, packed.height));
    // Positive binary16 red above 0x3c00 exceeds SDR white.
    assert_eq!(
        half_channels(&actual)
            .step_by(4)
            .any(|red| red > 0x3c00 && red < 0x7c00),
        hdr
    );
    for (i, (a, b)) in half_channels(&actual)
        .zip(half_channels(&packed))
        .enumerate()
    {
        assert!(
            a & 0x7c00 != 0x7c00 && b & 0x7c00 != 0x7c00 && a.abs_diff(b) <= 1,
            "channel {i} at {scale:?} {backend:?} hdr={hdr}: {a:x} vs {b:x}"
        );
    }
}

#[test]
fn a_reconstructed_hdr_surface_matches_the_packed_readback() {
    let gpu = create_test_gpu_with_optional_features();
    let (d, q) = (&gpu.device, &gpu.queue);
    // Odd dimensions exercise both the last pixel and padded readback rows.
    let (width, height) = (193, 109);
    let format = wgpu::TextureFormat::Rgba16Float;
    let target = |usage| {
        d.create_texture(&wgpu::TextureDescriptor {
            label: Some("HDR presentation surface"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: usage | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    // With no COPY_DST the first target must exercise the texture dispatch.
    let storage = wgpu::TextureUsages::STORAGE_BINDING;
    let image = target(storage);
    let both = target(storage | wgpu::TextureUsages::COPY_DST);

    let mut palette = test_palette();
    // Place an orange emitter beside the darker green wall.
    palette[1].metallic_emission_opacity_ior[1] = 8.0;
    let mut blocks = solid_chunk(2);
    for y in 0..32 {
        for x in 0..16 {
            blocks[LocalPos::new(x, y, 31).to_index()] = 1;
        }
    }
    let wall = S64Builder::new().build_for_chunk_material(&blocks);
    for backend in [
        UpscalerBackend::ComputeTAAU,
        #[cfg(all(target_os = "macos", feature = "metalfx"))]
        UpscalerBackend::MetalFx,
    ] {
        let mut p = ComputePresenter::with_upscaler(d, format, width, height, backend);
        if p.upscaler_backend() != backend {
            assert_ne!(
                PlatformCapabilities::detect(&gpu.adapter, d.features()).upscaler,
                backend
            );
            continue;
        }
        p.upload_material_palette(d, q, &palette);
        p.upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &wall)
            .unwrap();
        p.flush_scene_arena(d, q);
        p.set_camera_origin(16, 16, 5);
        p.set_camera_angles(0.0, 0.0);
        p.set_temporal_upscaling_enabled(true);
        p.set_delta_time_s(0.0);
        let allocs = p.total_texture_allocations();
        for (scale, hdr) in [(0.5, true), (1.0, false), (1.0, true)] {
            compare_surface(&gpu, &mut p, &image, RenderScale::new(scale), hdr);
        }
        assert_eq!(p.total_texture_allocations(), allocs);
        compare_surface(&gpu, &mut p, &both, RenderScale::new(0.5), true);
        p.set_temporal_upscaling_enabled(false);
        compare_surface(&gpu, &mut p, &image, RenderScale::new(0.75), true);
    }
}

#[test]
fn zero_allocation_drs_across_repeated_scale_steps_and_sub_viewports() {
    let gpu = create_test_gpu_with_optional_features();
    let palette = test_palette();
    let mut builder = S64Builder::new();

    // Floor + wall split so top pixels see sky and bottom/centre pixels see the red wall.
    let mut wall_voxels = solid_chunk(0);
    for z in 0..32u8 {
        for x in 0..32u8 {
            for y in 0..16u8 {
                wall_voxels[LocalPos::new(x, y, z).to_index()] = 1;
            }
        }
    }
    let wall_s64 = builder.build_for_chunk_material(&wall_voxels);

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 128, 72);
    assert_eq!(presenter.upscaler_backend(), UpscalerBackend::ComputeTAAU);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &wall_s64)
        .expect("insert wall chunk");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(16, 15, 4);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_sun_direction(0.0, 0.6, 0.8);
    presenter.set_exposure(1.0);

    let initial_allocs = presenter.total_texture_allocations();
    assert_eq!(presenter.allocated_extent(), (128, 72));

    let scales = [0.5f32, 1.0, 0.65, 0.85, 0.5, 0.72, 1.0, 0.65];
    for (frame_idx, &scale) in scales.iter().enumerate() {
        presenter.set_frame_index(u32::try_from(frame_idx).expect("frame_idx fits u32"));
        presenter.set_render_scale(&gpu.device, RenderScale::new(scale));
        let (rw, rh) = presenter.render_extent();
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "scaled test dimensions are positive integers <= 128"
        )]
        let (expected_w, expected_h) = (
            ((128.0 * scale).round() as u32).max(1),
            ((72.0 * scale).round() as u32).max(1),
        );
        assert_eq!((rw, rh), (expected_w, expected_h));

        let rgb = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
        assert_eq!((rgb.width, rgb.height), (128, 72));

        // Lower-centre sees red wall; top sees blue sky (proves sub-viewport
        // bounds match across every DRS scale with no stale border bleed).
        let wall_px = rgb_at(&rgb, 64, 54);
        let sky_px = rgb_at(&rgb, 64, 6);
        assert!(
            wall_px[0] > wall_px[2].saturating_add(40),
            "scale {scale}: wall pixel should remain red, got {wall_px:?}"
        );
        assert!(
            sky_px[2] >= sky_px[0],
            "scale {scale}: sky pixel should remain bluish, got {sky_px:?}"
        );
    }

    // Zero GPU texture allocations across every single DRS transition.
    assert_eq!(
        presenter.total_texture_allocations(),
        initial_allocs,
        "DRS scale transitions must perform zero GPU texture allocations"
    );
    assert_eq!(presenter.allocated_extent(), (128, 72));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies both hardware TIMESTAMP_QUERY DRS and no-timestamp CPU fallback end to end"
)]
fn gpu_timestamp_queries_drive_drs_with_clean_cpu_fallback() {
    fn menu_timing_is_not_scene_load(gpu: &TestGpu, presenter: &mut ComputePresenter) {
        let mut control = DynamicResolutionController::with_initial_scale(
            1000.0 / 60.0,
            RenderScale::full(),
            RenderScale::new(0.5),
        );
        let original = control;
        for preset in [3, 5, 4] {
            let _ = presenter.render_to_rgb(&gpu.device, &gpu.queue, preset);
            let diagnostic = presenter.wait_gpu_frame_ms(&gpu.device, &gpu.queue);
            assert_eq!(diagnostic.is_some(), presenter.supports_gpu_timestamps());
            presenter.update_drs(&gpu.device, &gpu.queue, &mut control, 100.0);
            assert_eq!(control, original);
        }
        presenter.set_render_scale(&gpu.device, RenderScale::full());
    }

    // 1. Hardware/driver timestamp path (discrete/integrated GPU or software Vulkan).
    let gpu = create_test_gpu_with_optional_features();
    let negotiated = optional_device_features(&gpu.adapter);
    let caps = PlatformCapabilities::detect(&gpu.adapter, gpu.device.features());
    assert_eq!(
        caps.timestamp_query,
        gpu.device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
    );

    // Hardware GPUs finish 128x72 faster than DRS's 0.5 ms dead-band, while
    // CPU software adapters (lavapipe) take ~1 s/frame at 640x360. Size the
    // test viewport per adapter class so both exceed the dead-band quickly.
    let is_cpu_adapter = gpu.adapter.get_info().device_type == wgpu::DeviceType::Cpu;
    let (width, height) = if is_cpu_adapter {
        (128, 72)
    } else {
        (640, 360)
    };
    let max_expected_ms = if is_cpu_adapter { 10_000.0 } else { 500.0 };

    let mut presenter = ComputePresenter::new(
        &gpu.device,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        width,
        height,
    );
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &test_palette());
    let mut builder = S64Builder::new();
    let wall = builder.build_for_chunk_material(&solid_chunk(1));
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &wall)
        .expect("insert wall");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(16, 16, 4);

    if negotiated.contains(wgpu::Features::TIMESTAMP_QUERY) {
        assert!(
            presenter.supports_gpu_timestamps(),
            "adapter exposes TIMESTAMP_QUERY so GpuFrameTimer must be active"
        );
        let allocs_before = presenter.total_texture_allocations();

        menu_timing_is_not_scene_load(&gpu, &mut presenter);
        let mut controller = DynamicResolutionController::new(0.001, RenderScale::full());
        let pending = presenter.update_drs(&gpu.device, &gpu.queue, &mut controller, 60.0);
        assert_eq!(pending.render_scale, RenderScale::full());

        // Cold submission can include deferred shader compilation. Its
        // timestamp must still fit within the measured submission and readback
        // interval. Apply the steady-state limit to the next complete frame.
        let started = std::time::Instant::now();
        let _ = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
        let cold_ms = presenter
            .wait_gpu_frame_ms(&gpu.device, &gpu.queue)
            .expect("first frame must produce a timestamp");
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        assert!(
            cold_ms > 0.0 && f64::from(cold_ms) <= elapsed_ms,
            "first GPU frame took {cold_ms} ms inside a {elapsed_ms} ms interval"
        );
        presenter.set_frame_index(1);
        let _ = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
        let gpu_ms = presenter
            .wait_gpu_frame_ms(&gpu.device, &gpu.queue)
            .expect("GPU timestamp query must return elapsed milliseconds");
        assert!(
            gpu_ms.is_finite() && gpu_ms > 0.0 && gpu_ms < max_expected_ms,
            "unexpected GPU frame duration from TIMESTAMP_QUERY: {gpu_ms} ms (limit {max_expected_ms} ms)"
        );

        // Drive DynamicResolutionController with a deliberately ultra-tight target
        // budget (0.001 ms) so real GPU timestamps consistently exceed target and
        // smoothly lower internal resolution without allocating any textures.
        let first = presenter.update_drs(&gpu.device, &gpu.queue, &mut controller, 60.0);
        assert_eq!(first.timing_source, TimingSource::GpuTimestamp);
        let timing = controller.smoothed_frame_ms();
        presenter.set_frame_index(2);
        let idle = presenter.update_drs(&gpu.device, &gpu.queue, &mut controller, 60.0);
        assert_eq!(idle.render_scale, first.render_scale);
        assert_eq!(controller.smoothed_frame_ms().to_bits(), timing.to_bits());
        assert_ne!(
            idle.jitter_offset.map(f32::to_bits),
            first.jitter_offset.map(f32::to_bits)
        );
        assert!(!idle.reset_history);
        for f in 2..=26u32 {
            presenter.set_frame_index(f);
            let _ = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
            let _ = presenter.wait_gpu_frame_ms(&gpu.device, &gpu.queue);
            let control = presenter.update_drs(&gpu.device, &gpu.queue, &mut controller, 16.6);
            assert_eq!(control.timing_source, TimingSource::GpuTimestamp);
        }
        assert!(
            controller.render_scale().get() < RenderScale::full().get(),
            "real GPU timestamps above tight budget must lower DRS render scale (got {})",
            controller.render_scale().get()
        );
        assert_eq!(
            presenter.total_texture_allocations(),
            allocs_before,
            "timestamp-driven DRS adjustments must perform zero GPU texture allocations"
        );
    }

    // 2. Fallback path when adapter/device lacks TIMESTAMP_QUERY.
    let gpu_no_ts = create_test_gpu_without_timestamps();
    assert!(
        !gpu_no_ts
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
    );
    let mut fallback_presenter = ComputePresenter::new(
        &gpu_no_ts.device,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        96,
        54,
    );
    assert!(!fallback_presenter.supports_gpu_timestamps());
    fallback_presenter.upload_material_palette(
        &gpu_no_ts.device,
        &gpu_no_ts.queue,
        &test_palette(),
    );
    let allocs_before = fallback_presenter.total_texture_allocations();

    menu_timing_is_not_scene_load(&gpu_no_ts, &mut fallback_presenter);
    let mut fallback_ctrl = DynamicResolutionController::new(16.6, RenderScale::full());
    for f in 0..30u32 {
        fallback_presenter.set_frame_index(f);
        let _ = fallback_presenter.render_to_rgb(&gpu_no_ts.device, &gpu_no_ts.queue, 1);
        assert_eq!(
            fallback_presenter.wait_gpu_frame_ms(&gpu_no_ts.device, &gpu_no_ts.queue),
            None
        );
        let control = fallback_presenter.update_drs(
            &gpu_no_ts.device,
            &gpu_no_ts.queue,
            &mut fallback_ctrl,
            35.0,
        );
        assert_eq!(control.timing_source, TimingSource::CpuFallback);
    }
    assert!(fallback_ctrl.render_scale().get() < RenderScale::full().get());
    assert_eq!(
        fallback_presenter.total_texture_allocations(),
        allocs_before,
        "CPU-fallback DRS adjustments must also perform zero texture allocations"
    );
}

#[test]
fn rg16float_camera_and_body_motion_vectors_match_projection() {
    let gpu = create_test_gpu_with_optional_features();
    let palette = test_palette();
    let mut builder = S64Builder::new();
    let wall = builder.build_for_chunk_material(&solid_chunk(1));

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 64, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &wall)
        .expect("insert wall");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(16, 16, 4);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_sun_direction(0.0, 0.6, 0.8);

    // Frame 0 primes previous camera state.
    presenter.set_frame_index(0);
    let _ = presenter.render_and_readback_motion(&gpu.device, &gpu.queue);

    // Frame 1: static camera + static scene WITH Halton sub-pixel jitter active.
    // Motion vectors must cancel jitter and read exact (0, 0).
    presenter.set_frame_index(1);
    let (w, h, static_mv) = presenter.render_and_readback_motion(&gpu.device, &gpu.queue);
    assert_eq!((w, h), (64, 64));
    let center_static = static_mv[(32 * w + 32) as usize];
    assert!(
        center_static[0].abs() < 1e-3 && center_static[1].abs() < 1e-3,
        "static camera/scene must emit ~0 motion vector despite sub-pixel jitter, got {center_static:?}"
    );

    // Frame 2: translate camera +1.0 m along +X (right). The wall shifts left on
    // screen, so `prev_uv.x > curr_uv.x` => `motion.x > 0`.
    presenter.set_frame_index(2);
    presenter.set_camera_origin(17, 16, 4);
    let (_, _, pan_mv) = presenter.render_and_readback_motion(&gpu.device, &gpu.queue);
    let center_pan = pan_mv[(32 * w + 32) as usize];
    assert!(
        center_pan[0] > 0.04 && center_pan[1].abs() < 0.01,
        "camera +X translation must emit positive horizontal motion vector, got {center_pan:?}"
    );

    // Frame 3: hold camera static, attach a dynamic VoxelBody displacement of
    // +1.5 m along +X to the wall region. The body moved right, so its previous
    // position was to the left (`prev_uv.x < curr_uv.x` => `motion.x < 0`).
    presenter.set_frame_index(3);
    let body = BodyMotionRegion::active(1, [-1.0, -1.0, -33.0], [33.0, 33.0, 1.0], [1.5, 0.0, 0.0]);
    presenter.upload_body_motions(&gpu.device, &gpu.queue, &[body]);
    let (_, _, body_mv) = presenter.render_and_readback_motion(&gpu.device, &gpu.queue);
    let center_body = body_mv[(32 * w + 32) as usize];
    assert!(
        center_body[0] < -0.05 && center_body[1].abs() < 0.01,
        "dynamic body +X displacement must emit negative horizontal motion vector, got {center_body:?}"
    );

    // Jump and strafe across two voxel seams at once. The signed offsets
    // must cancel the whole-voxel change in both directions, even with an
    // eye offset greater than one metre and a different jitter each frame.
    presenter.upload_body_motions(&gpu.device, &gpu.queue, &[]);
    presenter.set_camera_fov_degrees(90.0);
    presenter.set_camera_origin(16, 15, 4);
    presenter.set_camera_offset(0.98, 2.60, 0.5);
    presenter.set_frame_index(4);
    let _ = presenter.render_and_readback_motion(&gpu.device, &gpu.queue);
    for (frame, x, y, fx, fy, sign) in [(5, 17, 16, 0.02, 1.64, 1.0), (6, 16, 15, 0.98, 2.60, -1.0)]
    {
        presenter.set_camera_origin(x, y, 4);
        presenter.set_camera_offset(fx, fy, 0.5);
        presenter.set_frame_index(frame);
        let (_, _, motion) = presenter.render_and_readback_motion(&gpu.device, &gpu.queue);
        let centre = motion[(32 * w + 32) as usize];
        // At a 90-degree field of view, the wall at z=0 spans 2 * 4.5 m.
        let shift = sign * 0.04 / 9.0;
        assert!(
            (centre[0] - shift).abs() < 1e-4 && (centre[1] + shift).abs() < 1e-4,
            "frame {frame} motion {centre:?}, expected [{shift}, {}]",
            -shift
        );
    }
}

#[test]
fn stbn_temporal_spatial_denoiser_converges_1spp_gi() {
    let gpu = create_test_gpu_with_optional_features();
    let palette = test_palette();
    let mut builder = S64Builder::new();

    // Build an open-top corner room inside chunk (0, 0, -1):
    // - Neutral grey floor (y = 8) that the camera views directly
    // - Bright red left wall (x <= 12) and sky above so 1-spp hemisphere GI rays
    //   sample a mix of bright blue sky and red wall bounce -> genuine 1-spp noise!
    let mut room = solid_chunk(0);
    for z in 0..32u8 {
        for x in 0..32u8 {
            room[LocalPos::new(x, 8, z).to_index()] = 4; // neutral grey floor
            if x <= 12 {
                for y in 9..24u8 {
                    room[LocalPos::new(x, y, z).to_index()] = 1; // tall red wall
                }
            }
            if z <= 10 {
                for y in 9..20u8 {
                    room[LocalPos::new(x, y, z).to_index()] = 2; // distant green back wall
                }
            }
        }
    }
    let room_s64 = builder.build_for_chunk_material(&room);

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 64, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &room_s64)
        .expect("insert room chunk");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    // Look downward into the grey floor next to the red & green walls.
    presenter.set_camera_origin(18, 15, -4);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(-0.25, -0.55);
    presenter.set_sun_direction(0.3, 0.9, 0.2);

    let mut prev_gi: Option<Vec<[f32; 4]>> = None;
    let mut early_delta = 0.0f32;
    let mut late_delta = 0.0f32;

    for frame in 0..18u32 {
        presenter.set_frame_index(frame);
        let (hw, hh, gi) = presenter.render_and_readback_gi_denoised(&gpu.device, &gpu.queue);
        assert_eq!((hw, hh), (32, 32));
        assert!(gi.iter().all(|px| px.iter().all(|c| c.is_finite())));

        if let Some(prev) = &prev_gi {
            // Compute RGB RMSE across the lower-centre floor patch.
            let mut sq_err = 0.0f32;
            let mut n = 0.0f32;
            for y in 16..28u32 {
                for x in 8..24u32 {
                    let idx = (y * hw + x) as usize;
                    for c in 0..3 {
                        let d = gi[idx][c] - prev[idx][c];
                        sq_err = d.mul_add(d, sq_err);
                    }
                    n += 3.0;
                }
            }
            let rmse = (sq_err / n).sqrt();
            if frame == 1 {
                early_delta = rmse;
            } else if frame == 17 {
                late_delta = rmse;
            }
        }
        prev_gi = Some(gi);
    }

    assert!(
        late_delta < early_delta.mul_add(0.55, 1e-4),
        "temporal-spatial denoiser must converge 1-spp GI over time: early_rmse={early_delta:.5}, late_rmse={late_delta:.5}"
    );
}

#[test]
fn compute_taau_rebinds_replaced_inputs_at_the_same_extent() {
    use cosmos_render::{ComputeTAAU, TemporalUpscaleInputs, TemporalUpscaler};
    use wgpu::TextureFormat::{Rg16Float, Rgba16Float, Rgba32Float, Rgba32Uint};

    let gpu = create_test_gpu_without_timestamps();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut taau = ComputeTAAU::new(d, 16, 16);
    let view = |format| {
        d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 16,
                height: 16,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
    };
    let make_exposure = || {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ExposureState"),
            size: u64::try_from(size_of::<[f32; 4]>()).unwrap(),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    };
    let depth = view(Rgba32Float);
    let normal = view(Rgba32Uint);
    let motion = view(Rg16Float);
    let mut render_pair = |color: &wgpu::TextureView, exposure: &wgpu::Buffer| {
        for _ in 0..2 {
            let inputs = TemporalUpscaleInputs {
                color,
                pos_depth: &depth,
                prev_pos_depth: &depth,
                motion: &motion,
                normal_material: &normal,
                prev_normal_material: &normal,
                exposure,
                render_extent: (8, 8),
                prev_render_extent: (8, 8),
                output_extent: (16, 16),
                jitter_offset: [0.0; 2],
                camera_delta: [0.0; 3],
                sharpen_strength: 0.0,
                reactive_weight: 0.0,
                history_valid: true,
                reset_history: false,
                is_hdr: true,
            };
            let mut encoder = d.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            taau.encode(d, q, &mut encoder, &inputs);
            q.submit([encoder.finish()]);
        }
    };

    // Populate both history slots. Destroy each input in turn so submitting
    // even one stale bind group is a validation error.
    let color = view(Rgba16Float);
    let exposure = make_exposure();
    render_pair(&color, &exposure);
    color.texture().destroy();
    let replacement = view(Rgba16Float);
    render_pair(&replacement, &exposure);
    exposure.destroy();
    render_pair(&replacement, &make_exposure());
    assert_eq!(taau.texture_allocation_count(), 1);
}

#[test]
fn compute_taau_converges_drs_and_prevents_disocclusion_ghosting() {
    let gpu = create_test_gpu_with_optional_features();
    let palette = test_palette();
    let mut builder = S64Builder::new();

    // Background: solid bright BLUE wall at chunk (0, 0, -2) (world z = -33..-64).
    let blue_wall = builder.build_for_chunk_material(&solid_chunk(3));
    // Foreground occluder: narrow bright RED pillar at x in 14..18, z in 24..28 of chunk (0, 0, -1).
    let mut pillar = solid_chunk(0);
    for y in 0..32u8 {
        for z in 24..28u8 {
            for x in 14..18u8 {
                pillar[LocalPos::new(x, y, z).to_index()] = 1;
            }
        }
    }
    let red_pillar = builder.build_for_chunk_material(&pillar);

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 128, 72);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -2 }, &blue_wall)
        .expect("insert blue background");
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &red_pillar)
        .expect("insert red foreground pillar");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);

    // Run at 0.5x DRS (64x36 internal -> 128x72 ComputeTAAU output).
    presenter.set_render_scale(&gpu.device, RenderScale::new(0.5));
    let allocs_before = presenter.total_texture_allocations();

    // Camera directly in front of the red pillar (x = 16, z = 4) looking along -Z.
    presenter.set_camera_origin(16, 16, 4);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_sun_direction(0.0, 0.5, 0.86);
    presenter.set_exposure(1.0);

    // Accumulate 10 frames so ComputeTAAU history at the centre is heavily locked
    // onto the bright RED foreground pillar.
    let mut settled_red = None;
    for frame in 0..10u32 {
        presenter.set_frame_index(frame);
        settled_red = Some(presenter.render_to_rgb(&gpu.device, &gpu.queue, 1));
    }
    let before = settled_red.expect("rendered frame");
    let center_before = rgb_at(&before, 64, 36);
    assert!(
        center_before[0] > center_before[2].saturating_add(60),
        "before camera move, centre must be locked onto red pillar, got {center_before:?}"
    );

    // Strafe camera right by 6 metres (x = 22) so the red pillar moves off-centre
    // and instantaneously disoccludes the bright BLUE background wall behind it!
    presenter.set_frame_index(10);
    presenter.set_camera_origin(22, 16, 4);
    let after = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    let center_after = rgb_at(&after, 64, 36);
    assert!(
        center_after[2] > center_after[0].saturating_add(50),
        "disoccluded centre must immediately show clean blue background with zero red ghosting, got {center_after:?}"
    );
    assert_eq!(
        presenter.total_texture_allocations(),
        allocs_before,
        "ComputeTAAU accumulation and disocclusion must allocate zero textures"
    );
}

#[cfg(all(target_os = "macos", feature = "metalfx"))]
fn assert_metalfx_registration(gpu: &TestGpu, presenter: &mut ComputePresenter) {
    // An odd number of output pixels per tile makes the two edge directions
    // cross different subpixel phases. Compare against an unjittered native view.
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut voxels = solid_chunk(1);
    for y in 0..32u8 {
        for x in 0..32u8 {
            voxels[LocalPos::new(x, y, 31).to_index()] = 1 + u16::from((x ^ y) & 1);
        }
    }
    let wall = S64Builder::new().build_for_chunk_material(&voxels);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &wall)
        .unwrap();
    presenter.flush_scene_arena(d, q);
    presenter.set_camera_origin(16, 16, 15);
    presenter.set_camera_angles(0.0, 0.0);
    // The wall is 15.5 m away. Project 9 output pixels per metre.
    let half_fov = (108.0_f32 / (9.0 * 15.5)).atan();
    presenter.set_camera_fov_degrees(2.0 * half_fov.to_degrees());
    presenter.set_camera_offset(0.0, 0.0, 0.5);
    presenter.set_temporal_upscaling_enabled(false);
    presenter.set_frame_index(0);
    let native = presenter.render_to_rgb(d, q, 1);
    let contrast = |[r, g, _]: [u8; 3]| i32::from(r) - i32::from(g);
    assert!(contrast(rgb_at(&native, 196, 104)) > 30);
    assert!(contrast(rgb_at(&native, 196, 113)) < -30);
    presenter.set_temporal_upscaling_enabled(true);
    let scale = RenderScale::new(0.5);
    presenter.set_render_scale(d, scale);
    presenter.reset_temporal_history();

    let mut registered = 0u64;
    let mut displaced = [0u64; 2];
    let phases = cosmos_render::jitter_phase_count(scale);
    for index in 0..phases {
        // Translate by one output pixel on both axes per frame.
        let shift = u16::try_from(index).unwrap();
        let delta = f32::from(shift % 9) / 9.0;
        let origin = 16 + i32::from(shift / 9);
        presenter.set_camera_origin(origin, origin, 15);
        presenter.set_camera_offset(delta, delta, 0.5);
        presenter.set_frame_index(index + 1);
        let frame = presenter.render_to_rgb(d, q, 1);
        if index < phases / 2 {
            continue;
        }
        // Measure red-green contrast against the known motion, excluding
        // the silhouette. Wrong projection jitter blurs the moving edges.
        let error = |dx: u32, dy: u32| {
            let mut total = 0;
            for y in 40..native.height - 40 {
                for x in 90..native.width - 90 {
                    let expected = contrast(rgb_at(&native, x, y));
                    let actual = contrast(rgb_at(&frame, x - index + dx - 1, y + index + dy - 1));
                    total += u64::from(expected.abs_diff(actual));
                }
            }
            total
        };
        registered += error(1, 1);
        displaced[0] += error(0, 1).min(error(2, 1));
        displaced[1] += error(1, 0).min(error(1, 2));
    }
    // Require a 15% registration margin on each axis. At 2x on M2 Max
    // the correct sign gives 26–32%, the opposite sign gives just 5–8%.
    for neighbor in displaced {
        assert!(
            100 * registered < 85 * neighbor,
            "moving grid lost registration: centered={registered}, displaced={displaced:?}"
        );
    }
    presenter.set_render_scale(d, RenderScale::full());
}

#[cfg(all(target_os = "macos", feature = "metalfx"))]
#[test]
fn metalfx_reconstructs_current_surface_across_scale_resize_and_camera_cut() {
    let gpu = create_test_gpu_without_timestamps();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut presenter = ComputePresenter::with_upscaler(
        d,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        384,
        216,
        UpscalerBackend::MetalFx,
    );
    if presenter.upscaler_backend() == UpscalerBackend::ComputeTAAU {
        assert!(
            !objc2::available!(macos = 14.0)
                || PlatformCapabilities::detect(&gpu.adapter, d.features()).upscaler
                    != UpscalerBackend::MetalFx,
            "expected MetalFX on a supported Apple GPU"
        );
        return;
    }
    presenter.upload_material_palette(d, q, &test_palette());
    presenter.set_sun_direction(0.0, 0.5, 0.86);
    assert_metalfx_registration(&gpu, &mut presenter);
    presenter.set_camera_fov_degrees(cosmos_render::DEFAULT_CAMERA_FOV_DEGREES);
    presenter.set_camera_origin(16, 16, 4);
    let mut builder = S64Builder::new();
    let mut controller = DynamicResolutionController::new(16.67, RenderScale::full());
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    for material in [1, 2, 1] {
        let wall = builder.build_for_chunk_material(&solid_chunk(material));
        presenter
            .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &wall)
            .unwrap();
        presenter.flush_scene_arena(d, q);
        presenter.reset_temporal_history();
        let allocations = presenter.total_texture_allocations();
        for i in 0..20 {
            presenter.set_frame_index(i);
            presenter.update_drs(d, q, &mut controller, 40.0);
            let frame = presenter.render_to_rgb(d, q, 1);
            let rgb = rgb_at(&frame, frame.width / 2, frame.height / 2);
            assert!(
                rgb[usize::from(material - 1)] > rgb[usize::from(2 - material)],
                "wrong wall {material} on frame {i}: {rgb:?}"
            );
            assert_eq!(presenter.total_texture_allocations(), allocations);
        }
        assert!(controller.render_scale().get() <= 0.5);
        if material == 1 {
            presenter.resize(d, 481, 271);
            presenter.set_render_scale(d, RenderScale::new(1.5));
            presenter.set_render_scale(d, controller.render_scale());
            let (w, h) = presenter.render_extent();
            assert!(w * 3 >= 481 && h * 3 >= 271);
        }
    }
}
