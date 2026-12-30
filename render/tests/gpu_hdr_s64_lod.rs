//! Headless `wgpu` GPU verification tests for issue #26:
//! - Optional `SHADER_F16` / `MAPPABLE_PRIMARY_BUFFERS` negotiation
//! - `Bgra8UnormSrgb`, `Rgba8UnormSrgb`, and `Rgba16Float` presentation paths
//!   (accurate channel byte order and linear scRGB HDR headroom > 1.0)
//! - 512-bit partial S64 rebuilds + incremental ring-buffer / UMA arena uploads
//! - 4 km shaded L2/L1/L0 horizon + > 4 km spherical planet impostors within budget

use std::future::Future;
use std::pin::pin;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::task::{Context, Poll, Wake, Waker};
use std::thread;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_render::{
    BufferUploadPath, ComputePresenter, GPU_VOXEL_BUDGET_BYTES, GpuSceneArena, L1_DIRTY_EMPTY,
    LodBandConfig, MaterialGpu, PlanetImpostorDesc, PlanetImpostorGpu, PlatformCapabilities,
    S64Builder, S64Lod, SceneArena, l1_mark_dirty, optional_device_features,
    request_device_with_optional_features,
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

fn shared_gpu_optional() -> MutexGuard<'static, TestGpu> {
    static GPU: OnceLock<Mutex<TestGpu>> = OnceLock::new();
    GPU.get_or_init(|| {
        let adapter = request_test_adapter();
        let (device, queue) = block_on(request_device_with_optional_features(
            &adapter,
            "cosmos test gpu",
        ))
        .expect("request_device_with_optional_features must succeed");
        Mutex::new(TestGpu {
            adapter,
            device,
            queue,
        })
    })
    .lock()
    .expect("shared test GPU mutex poisoned")
}

fn shared_gpu_empty() -> MutexGuard<'static, TestGpu> {
    static GPU: OnceLock<Mutex<TestGpu>> = OnceLock::new();
    GPU.get_or_init(|| {
        let adapter = request_test_adapter();
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("cosmos test gpu empty features"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::default(),
        }))
        .expect("request_device with empty features must succeed");
        Mutex::new(TestGpu {
            adapter,
            device,
            queue,
        })
    })
    .lock()
    .expect("shared empty-feature test GPU mutex poisoned")
}

fn test_palette() -> Vec<MaterialGpu> {
    vec![
        // 0: empty
        MaterialGpu::empty(),
        // 1: bright red matte
        MaterialGpu {
            albedo_roughness: [0.95, 0.05, 0.05, 0.9],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 2: bright green matte
        MaterialGpu {
            albedo_roughness: [0.05, 0.95, 0.05, 0.9],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 3: bright blue matte
        MaterialGpu {
            albedo_roughness: [0.05, 0.15, 0.95, 0.9],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 4: high-emission HDR beacon (orange-red radiance far above 1.0)
        MaterialGpu {
            albedo_roughness: [1.0, 0.45, 0.10, 0.4],
            metallic_emission_opacity_ior: [0.0, 14.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
    ]
}

fn solid_wall_chunk(material: u16) -> Box<[u16; CHUNK_VOLUME]> {
    vec![material; CHUNK_VOLUME]
        .into_boxed_slice()
        .try_into()
        .expect("chunk volume matches")
}

fn make_horizon_presenter(gpu: &TestGpu, palette: &[MaterialGpu]) -> ComputePresenter {
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 64, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, palette);
    presenter.set_camera_origin(16, 16, 16);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_sun_direction(0.0, 0.55, 0.84);
    presenter.set_exposure(1.0);
    presenter
}

#[test]
fn optional_feature_negotiation_and_rgba16f_without_shader_f16() {
    let (negotiated, device_features, caps) = {
        let gpu_opt = shared_gpu_optional();
        let negotiated = optional_device_features(&gpu_opt.adapter);
        let device_features = gpu_opt.device.features();
        let caps = PlatformCapabilities::detect(&gpu_opt.adapter, device_features);
        drop(gpu_opt);
        (negotiated, device_features, caps)
    };
    assert!(
        device_features.contains(negotiated),
        "device must enable every negotiated optional feature"
    );
    assert_eq!(
        caps.shader_f16,
        device_features.contains(wgpu::Features::SHADER_F16)
    );
    assert_eq!(
        caps.mappable_primary_buffers,
        device_features.contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
    );
    assert_eq!(
        caps.upload_path,
        if caps.mappable_primary_buffers {
            BufferUploadPath::SharedMappablePrimary
        } else {
            BufferUploadPath::StagingWriteBuffer
        }
    );

    // Even on a device with ZERO optional features (no SHADER_F16), creating an
    // Rgba16Float presenter must succeed (regression test for removed `enable f16;`).
    let (empty_features, hdr) = {
        let gpu_empty = shared_gpu_empty();
        let empty_features = gpu_empty.device.features();
        let mut presenter =
            ComputePresenter::new(&gpu_empty.device, wgpu::TextureFormat::Rgba16Float, 32, 32);
        presenter.upload_material_palette(&gpu_empty.device, &gpu_empty.queue, &test_palette());
        let hdr = presenter.render_to_hdr_f32(&gpu_empty.device, &gpu_empty.queue, 1);
        drop(gpu_empty);
        (empty_features, hdr)
    };
    assert!(!empty_features.contains(wgpu::Features::SHADER_F16));
    assert_eq!(hdr.rgba.len(), 32 * 32);
    assert!(hdr.rgba.iter().all(|px| px.iter().all(|c| c.is_finite())));
}

#[test]
fn bgra8_and_rgba8_surface_pipelines_preserve_channel_ordering() {
    let palette = test_palette();
    let mut builder = S64Builder::new();
    let red_wall = builder.build_for_chunk_material(&solid_wall_chunk(1));
    let wall_coord = ChunkCoord { x: 0, y: 0, z: -1 };

    let (bgra_raw, rgba_raw, bgra_rgb, rgba_rgb) = {
        let gpu = shared_gpu_optional();
        let setup = |format: wgpu::TextureFormat| {
            let mut presenter = ComputePresenter::new(&gpu.device, format, 64, 64);
            presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
            presenter
                .upsert_chunk_s64(wall_coord, &red_wall)
                .expect("insert red wall");
            presenter.flush_scene_arena(&gpu.device, &gpu.queue);
            presenter.set_camera_origin(16, 16, 4);
            presenter.set_camera_offset(0.5, 0.5, 0.5);
            presenter.set_camera_angles(0.0, 0.0); // looking along -Z directly at wall_coord
            presenter.set_sun_direction(0.0, 0.6, 0.8); // illuminating +Z face of wall
            presenter.set_exposure(1.0);
            presenter
        };

        let mut bgra_presenter = setup(wgpu::TextureFormat::Bgra8UnormSrgb);
        let mut rgba_presenter = setup(wgpu::TextureFormat::Rgba8UnormSrgb);

        let bgra_raw = bgra_presenter.render_to_surface_bytes(&gpu.device, &gpu.queue, 1);
        let rgba_raw = rgba_presenter.render_to_surface_bytes(&gpu.device, &gpu.queue, 1);
        let bgra_rgb = bgra_presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
        let rgba_rgb = rgba_presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
        drop(gpu);
        (bgra_raw, rgba_raw, bgra_rgb, rgba_rgb)
    };

    let cx = 32usize;
    let cy = 32usize;
    let bgra_idx = cy * bgra_raw.bytes_per_row as usize + cx * 4;
    let rgba_idx = cy * rgba_raw.bytes_per_row as usize + cx * 4;
    let bgra_px = &bgra_raw.bytes[bgra_idx..bgra_idx + 4];
    let rgba_px = &rgba_raw.bytes[rgba_idx..rgba_idx + 4];

    // BGRA8 stores [B, G, R, A], so for a bright red surface byte[2] >> byte[0].
    assert!(
        bgra_px[2] > bgra_px[0].saturating_add(60),
        "BGRA8 red surface must have R (byte 2) >> B (byte 0), got {bgra_px:?}"
    );
    // RGBA8 stores [R, G, B, A], so for a bright red surface byte[0] >> byte[2].
    assert!(
        rgba_px[0] > rgba_px[2].saturating_add(60),
        "RGBA8 red surface must have R (byte 0) >> B (byte 2), got {rgba_px:?}"
    );
    // Exact byte-swapped channel parity between BGRA8 and RGBA8 surfaces.
    assert_eq!(bgra_px[0], rgba_px[2], "B channel mismatch");
    assert_eq!(bgra_px[1], rgba_px[1], "G channel mismatch");
    assert_eq!(bgra_px[2], rgba_px[0], "R channel mismatch");
    assert_eq!(bgra_px[3], rgba_px[3], "A channel mismatch");

    // Decoded RGB frames must agree identically across both swapchain formats.
    assert_eq!(bgra_rgb.rgb, rgba_rgb.rgb);
}

#[test]
fn rgba16float_outputs_linear_scrgb_hdr_headroom_above_one() {
    let palette = test_palette();
    let mut builder = S64Builder::new();
    let emissive_wall = builder.build_for_chunk_material(&solid_wall_chunk(4));
    let wall_coord = ChunkCoord { x: 0, y: 0, z: -1 };

    let (frame, sdr, restored) = {
        let gpu = shared_gpu_empty();
        let mut hdr_presenter =
            ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 64, 64);
        hdr_presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
        hdr_presenter
            .upsert_chunk_s64(wall_coord, &emissive_wall)
            .expect("insert emissive wall");
        hdr_presenter.flush_scene_arena(&gpu.device, &gpu.queue);
        hdr_presenter.set_camera_origin(16, 16, 4);
        hdr_presenter.set_camera_offset(0.5, 0.5, 0.5);
        hdr_presenter.set_camera_angles(0.0, 0.0);
        hdr_presenter.set_sun_direction(0.0, 0.6, 0.8);
        hdr_presenter.set_exposure(1.0);
        let allocations = hdr_presenter.total_texture_allocations();
        let render = |p: &mut ComputePresenter| p.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
        let frame = render(&mut hdr_presenter);
        hdr_presenter.set_hdr_output(false);
        let sdr = render(&mut hdr_presenter);
        hdr_presenter.set_hdr_output(true);
        let restored = render(&mut hdr_presenter);
        drop(gpu);
        assert_eq!(hdr_presenter.total_texture_allocations(), allocations);
        (frame, sdr, restored)
    };
    let middle = 32 * 64 + 32;
    let center = frame.rgba[middle];
    assert!(
        sdr.rgba
            .iter()
            .all(|c| c[..3].iter().all(|v| (0.0..=1.0).contains(v)))
    );
    assert!(sdr.rgba[middle][0] > sdr.rgba[middle][2]);
    assert!(restored.rgba[middle][0] > 2.0);
    assert!(
        center[0] > 2.0,
        "Rgba16Float must preserve linear scRGB HDR headroom > 1.0 (no LDR AgX clamp), got {center:?}"
    );
    assert!(
        center[0] > center[1] && center[1] > center[2],
        "emissive orange-red chromaticity must survive in linear scRGB, got {center:?}"
    );
    assert!((center[3] - 1.0).abs() < 1e-2);
}

#[test]
fn partial_s64_rebuild_and_incremental_arena_upload_updates_rendered_pixel() {
    let palette = test_palette();
    let mut builder = S64Builder::new();

    // Populate 16 chunks so the scene arena is non-trivial.
    let target_coord = ChunkCoord { x: 0, y: 0, z: -1 };
    let mut target_materials = solid_wall_chunk(1); // bright red
    // Make the front-facing leaf mixed from the start so a single-voxel edit
    // preserves size class and updates in place with zero hash mutation.
    target_materials[LocalPos::new(16, 16, 31).to_index()] = 1;
    target_materials[LocalPos::new(19, 19, 31).to_index()] = 3;
    let initial_s64 = builder.build_for_chunk_material(&target_materials);
    let filler = builder.build_for_chunk_material(&solid_wall_chunk(3));

    // Edit ONLY the single voxel (16, 16, 31) from red (1) to green (2).
    let edit_local = LocalPos::new(16, 16, 31);
    target_materials[edit_local.to_index()] = 2;
    let mut dirty = L1_DIRTY_EMPTY;
    l1_mark_dirty(&mut dirty, edit_local);
    let (updated_s64, rebuild_stats) =
        builder.rebuild_partial_with_stats(Some(&initial_s64), &target_materials, &dirty);
    assert_eq!(rebuild_stats.rebuilt_leaves, 1);
    assert_eq!(rebuild_stats.reused_octants, 7);

    let (init_flush, before, edit_flush, after, ring_stats) = {
        let gpu = shared_gpu_optional();
        let mut presenter =
            ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 64, 64);
        presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
        presenter
            .upsert_chunk_s64(target_coord, &initial_s64)
            .expect("insert target chunk");
        for x in 1..16i32 {
            presenter
                .upsert_chunk_s64(ChunkCoord { x, y: 0, z: -1 }, &filler)
                .expect("insert filler chunk");
        }
        let init_flush = presenter.flush_scene_arena(&gpu.device, &gpu.queue);

        // Camera looks straight at local voxel (16, 16, 31) of chunk (0, 0, -1),
        // which is world voxel (16, 16, -1).
        presenter.set_camera_origin(16, 16, 1);
        presenter.set_camera_offset(0.5, 0.5, 0.5);
        presenter.set_camera_angles(0.0, 0.0);
        presenter.set_sun_direction(0.0, 0.5, 0.85);
        let before = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);

        presenter
            .upsert_chunk_s64(target_coord, &updated_s64)
            .expect("update target chunk");
        let edit_flush = presenter.flush_scene_arena(&gpu.device, &gpu.queue);
        let after = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);

        // Also explicitly verify the staging ring-buffer path even if the host GPU
        // defaulted to UMA zero-copy.
        let mut ring_arena = GpuSceneArena::with_config(
            &gpu.device,
            SceneArena::new(32, 1024, GPU_VOXEL_BUDGET_BYTES),
            BufferUploadPath::StagingWriteBuffer,
            8 * 1024, // Exercise small staging allocations.
        );
        ring_arena
            .upsert_chunk(target_coord, &initial_s64)
            .expect("ring insert");
        let _ = ring_arena.flush(&gpu.device, &gpu.queue);
        ring_arena
            .upsert_chunk(target_coord, &updated_s64)
            .expect("ring update");
        let ring_stats = ring_arena.flush(&gpu.device, &gpu.queue);
        drop(gpu);
        (init_flush, before, edit_flush, after, ring_stats)
    };

    assert!(init_flush.full_resync);
    let center_before = &before.rgb[(32 * 64 + 32) * 3..(32 * 64 + 32) * 3 + 3];
    assert!(
        center_before[0] > center_before[1].saturating_add(50),
        "before edit, centre voxel must be red, got {center_before:?}"
    );
    assert!(
        !edit_flush.full_resync,
        "single-voxel edit must upload incrementally, not resync entire arena"
    );
    assert!(
        edit_flush.dirty_bytes_uploaded > 0
            && edit_flush.dirty_bytes_uploaded < edit_flush.arena_bytes / 4,
        "incremental upload ({} B) should be a small fraction of arena ({} B)",
        edit_flush.dirty_bytes_uploaded,
        edit_flush.arena_bytes
    );
    let center_after = &after.rgb[(32 * 64 + 32) * 3..(32 * 64 + 32) * 3 + 3];
    assert!(
        center_after[1] > center_after[0].saturating_add(50),
        "after partial S64 rebuild + incremental upload, centre voxel must be green, got {center_after:?}"
    );
    assert_eq!(ring_stats.upload_path, BufferUploadPath::StagingWriteBuffer);
    assert!(!ring_stats.full_resync);
    assert_eq!(ring_stats.dirty_bytes_uploaded, updated_s64.byte_len());
}

#[test]
fn near_pages_match_tree_traversal_after_wrapping_and_eviction() {
    let gpu = shared_gpu_optional();
    // Exercise both the compact branch table and the wrapping window.
    for (near, distant) in [(S64Lod::L2, S64Lod::L2), (S64Lod::L1, S64Lod::L0)] {
        compare_indexed_walls(&gpu, near, distant);
    }
}

fn compare_indexed_walls(gpu: &TestGpu, near: S64Lod, distant: S64Lod) {
    let mut builder = S64Builder::new();
    // The two walls alias in the wrapping window. A third wall is
    // visible through the hole and lies outside that window.
    let west = ChunkCoord { x: -2, y: 0, z: -1 };
    let east = ChunkCoord { x: 2, ..west };
    let far = ChunkCoord { z: -4, ..west };
    let mut material = solid_wall_chunk(1);
    for x in 14..18 {
        for y in 14..18 {
            for z in 0..32 {
                material[LocalPos::new(x, y, z).to_index()] = 0;
            }
        }
    }
    let red = builder.build_for_chunk_material(&material);
    let green = builder.build_for_chunk_lod(&solid_wall_chunk(2), near);
    let blue = builder.build_for_chunk_lod(&solid_wall_chunk(3), distant);
    let palette = test_palette();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut indexed = make_horizon_presenter(gpu, &palette);
    let mut tree = make_horizon_presenter(gpu, &palette);
    for (coord, wall) in [(west, &red), (east, &green), (far, &blue)] {
        indexed.upsert_chunk_s64(coord, wall).unwrap();
    }
    for (step, x) in [-48, 80, -48, -48, -48, -48].into_iter().enumerate() {
        if step == 3 {
            // Close just the entrance to the hole, keeping the mixed leaf.
            material[LocalPos::new(16, 16, 31).to_index()] = 1;
            indexed
                .upsert_chunk_s64(west, &builder.build_for_chunk_material(&material))
                .unwrap();
        } else if step == 4 {
            assert!(indexed.remove_chunk_s64(west));
        } else if step == 5 {
            indexed.upsert_chunk_s64(west, &green).unwrap();
        }
        indexed.flush_scene_arena(d, q);
        tree.upload_scene_words(d, q, indexed.scene_arena().arena().words());
        for view in [&mut indexed, &mut tree] {
            view.set_camera_origin(x, 16, 6);
            view.set_camera_offset(0.5, 0.5, 0.5);
            view.reset_temporal_history();
        }
        let actual = indexed.render_to_linear_hdr(d, q, 1);
        let expected = tree.render_to_linear_hdr(d, q, 1);
        assert!(expected.all_finite() && actual.all_finite());
        // The centre sees blue through the hole, green in the wrapped
        // page and red when a single voxel closes the opening.
        let centre = actual.pixels[32 * 64 + 32];
        let dominant = [2, 1, 2, 0, 2, 1][step];
        assert!(
            (0..3).all(|i| i == dominant || centre[dominant] > centre[i]),
            "step {step}: {centre:?}"
        );
        for (pixel, (a, b)) in actual.pixels.iter().zip(&expected.pixels).enumerate() {
            for channel in 0..3 {
                // One half-precision unit at the reference radiance.
                let tolerance = b[channel].max(1.0) / 1024.0;
                assert!(
                    (a[channel] - b[channel]).abs() <= tolerance,
                    "step {step}, pixel {pixel}: {a:?} vs {b:?}"
                );
            }
        }
    }
}

#[test]
fn growing_an_active_scene_keeps_old_edited_and_new_chunks_visible() {
    let mut builder = S64Builder::new();
    let [red, green, blue] =
        [1, 2, 3].map(|m| builder.build_for_chunk_material(&solid_wall_chunk(m)));
    let block = red.data.len().next_power_of_two();
    let coord = |x| ChunkCoord { x, y: 0, z: -1 };

    let gpu = shared_gpu_optional();
    let (d, q) = (&gpu.device, &gpu.queue);
    let mut presenter = ComputePresenter::new(d, wgpu::TextureFormat::Rgba8UnormSrgb, 64, 64);
    presenter.upload_material_palette(d, q, &test_palette());
    presenter.set_camera_offset(0.5, 0.5, 0.5);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_sun_direction(0.0, 0.5, 0.85);

    for path in [
        BufferUploadPath::SharedMappablePrimary,
        BufferUploadPath::StagingWriteBuffer,
    ] {
        // Exactly two size-class blocks fit. The third grows both index
        // and payload, after queuing an edit to an existing chunk.
        let mut arena = SceneArena::new(4, 2 * block, GPU_VOXEL_BUDGET_BYTES);
        arena.upsert_chunk(coord(0), &red).unwrap();
        arena.upsert_chunk(coord(1), &red).unwrap();
        *presenter.scene_arena_mut() = GpuSceneArena::with_config(d, arena, path, red.byte_len());
        let first = presenter.flush_scene_arena(d, q);
        assert_eq!(first.dirty_bytes_uploaded, 0);
        presenter.upsert_chunk_s64(coord(1), &green).unwrap();
        presenter.upsert_chunk_s64(coord(2), &blue).unwrap();
        let grown = presenter.flush_scene_arena(d, q);
        assert!(grown.arena_bytes > first.arena_bytes);
        assert!(!grown.full_resync);
        assert!(grown.dirty_bytes_uploaded < red.byte_len() + green.byte_len() + blue.byte_len());
        for (x, channel) in [(0, 0), (1, 1), (2, 2)] {
            presenter.set_camera_origin(16 + x * 32, 16, 1);
            let frame = presenter.render_to_rgb(d, q, 1);
            let center = &frame.rgb[(32 * 64 + 32) * 3..(32 * 64 + 32) * 3 + 3];
            for other in 0..3 {
                if channel != other {
                    assert!(
                        center[channel] > center[other].saturating_add(50),
                        "{path:?} x={x} {center:?}"
                    );
                }
            }
        }
    }
    drop(gpu);
}

#[test]
fn four_km_shaded_lod_horizon_and_planet_impostors_render_within_budget() {
    let palette = test_palette();
    let config = LodBandConfig::default();
    let mut builder = S64Builder::new();
    let l0_red = builder.build_for_chunk_lod(&solid_wall_chunk(1), S64Lod::L0);
    let l1_green = builder.build_for_chunk_lod(&solid_wall_chunk(2), S64Lod::L1);
    let l2_blue = builder.build_for_chunk_lod(&solid_wall_chunk(3), S64Lod::L2);
    assert_eq!(l0_red.byte_len(), 24);

    let behind_l2 = ChunkCoord { x: 0, y: 0, z: 3 };
    let behind_l1 = ChunkCoord { x: 0, y: 0, z: 20 };
    let impostor = PlanetImpostorGpu::from_desc(
        &PlanetImpostorDesc {
            center_m: [16, 16, -20_000],
            radius_m: 5_000.0,
            albedo: [0.95, 0.55, 0.15],
            atmosphere_height_m: 450.0,
            atmosphere_tint: [0.35, 0.65, 1.0],
            atmosphere_intensity: 0.9,
        },
        [16, 16, 16],
        [0.0, 0.0, 0.0],
    );

    let (sky_hdr, evicted, flush, l0_hdr, l1_hdr, planet_hdr) = {
        let gpu = shared_gpu_optional();
        let mut sky_presenter = make_horizon_presenter(&gpu, &palette);
        let sky_hdr = sky_presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);

        // 1. Distant L0 mountain wall at z = -100 (~3.2 km) + behind-camera L2/L1 chunks.
        let mut lod_presenter = make_horizon_presenter(&gpu, &palette);
        for dx in -2..=2i32 {
            for dy in -2..=2i32 {
                let coord = ChunkCoord {
                    x: dx,
                    y: dy,
                    z: -100,
                };
                assert_eq!(
                    config.lod_for_chunk([16.0, 16.0, 16.0], coord),
                    Some(S64Lod::L0)
                );
                lod_presenter
                    .upsert_chunk_s64(coord, &l0_red)
                    .expect("insert L0 chunk");
            }
        }
        lod_presenter
            .upsert_chunk_s64(behind_l2, &l2_blue)
            .expect("insert behind L2");
        lod_presenter
            .upsert_chunk_s64(behind_l1, &l1_green)
            .expect("insert behind L1");
        let evicted = lod_presenter
            .scene_arena_mut()
            .evict_outside_sphere([16.0, 16.0, 16.0], &config);
        let flush = lod_presenter.flush_scene_arena(&gpu.device, &gpu.queue);
        let l0_hdr = lod_presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);

        // 2. Turn 180 deg (+Z) to face L1 green wall at z = 20 (640 m).
        lod_presenter.remove_chunk_s64(behind_l2);
        for dx in -1..=1i32 {
            for dy in -1..=1i32 {
                lod_presenter
                    .upsert_chunk_s64(
                        ChunkCoord {
                            x: dx,
                            y: dy,
                            z: 20,
                        },
                        &l1_green,
                    )
                    .expect("insert L1 wall");
            }
        }
        lod_presenter.flush_scene_arena(&gpu.device, &gpu.queue);
        lod_presenter.set_camera_angles(std::f32::consts::PI, 0.0);
        lod_presenter.set_sun_direction(0.0, 0.55, -0.84);
        let l1_hdr = lod_presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);

        // 3. Spherical planet impostor (> 4 km) at 20 km along -Z with radius 5 km.
        let mut planet_presenter = make_horizon_presenter(&gpu, &palette);
        planet_presenter.upload_planet_impostors(&gpu.device, &gpu.queue, &[impostor]);
        let planet_hdr = planet_presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
        drop(gpu);
        (sky_hdr, evicted, flush, l0_hdr, l1_hdr, planet_hdr)
    };

    assert!(evicted.is_empty(), "3.2 km & behind-camera stay resident");
    assert!(flush.arena_bytes < GPU_VOXEL_BUDGET_BYTES);
    assert_eq!(flush.lod_counts.l0, 25);
    assert_eq!(flush.lod_counts.l1, 1);
    assert_eq!(flush.lod_counts.l2, 1);

    let sky_center = sky_hdr.rgba[32 * 64 + 32];
    let l0_center = l0_hdr.rgba[32 * 64 + 32];
    assert!(
        l0_center[0] > sky_center[0] + 0.15,
        "3.2 km L0 red mountain should shade visibly above sky: l0={l0_center:?}, sky={sky_center:?}"
    );
    let l1_center = l1_hdr.rgba[32 * 64 + 32];
    assert!(
        l1_center[1] > l1_center[0] * 1.5 && l1_center[1] > l1_center[2] * 1.5,
        "640 m L1 green terrain must shade with dominant green material, got {l1_center:?}"
    );
    let planet_center = planet_hdr.rgba[32 * 64 + 32];
    assert!(
        planet_center[0] > sky_center[0] + 0.3,
        "20 km spherical planet impostor must render over sky: planet={planet_center:?}, sky={sky_center:?}"
    );
}
