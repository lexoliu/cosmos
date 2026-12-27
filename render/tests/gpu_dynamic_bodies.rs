//! Headless `wgpu` GPU verification tests for issue #32:
//! - Rotated dynamic `VoxelBody` compute ray-tracing with accurate world normals
//!   and shading without mutating the static `VoxelWorld` (`SceneArena`)
//! - Dynamic bodies casting real directional shadows onto static terrain
//! - Dynamic bodies receiving shadows from static terrain and other dynamic bodies
//! - Accurate depth occlusion both in front of and behind static terrain
//! - Descriptor-only transform/rotation updates (zero S64 rebuilds / uploads)
//!   plus incremental single-chunk voxel edits and body-relative motion vectors
//! - Multi-chunk dynamic `VoxelBody` traversal and reflection visibility

use std::f32::consts::FRAC_PI_4;
use std::future::Future;
use std::pin::pin;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::task::{Context, Poll, Wake, Waker};
use std::thread;

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_render::{
    ComputePresenter, DYNAMIC_BODY_DEFAULT_FLAGS, DYNAMIC_BODY_FLAG_ACTIVE,
    DYNAMIC_BODY_FLAG_RECEIVE_SHADOWS, DynamicBodyTransform, MaterialGpu, ReferenceConfig,
    ReferenceRenderer, S64Builder, luminance as rgb_luminance, quat_from_axis_angle, quat_rotate,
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

fn create_test_gpu() -> MutexGuard<'static, TestGpu> {
    static GPU: OnceLock<Mutex<TestGpu>> = OnceLock::new();
    GPU.get_or_init(|| {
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
            "cosmos dynamic bodies test gpu",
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
        // 4: bright white matte (ideal for shadow contrast)
        MaterialGpu {
            albedo_roughness: [0.92, 0.92, 0.92, 0.92],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 5: bright emissive red beacon (high radiance for reflection tests)
        MaterialGpu {
            albedo_roughness: [1.0, 0.08, 0.05, 0.4],
            metallic_emission_opacity_ior: [0.0, 10.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        // 6: smooth metallic mirror
        MaterialGpu {
            albedo_roughness: [0.95, 0.95, 0.95, 0.04],
            metallic_emission_opacity_ior: [1.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
    ]
}

fn box_chunk(
    x0: u8,
    x1: u8,
    y0: u8,
    y1: u8,
    z0: u8,
    z1: u8,
    material: u16,
) -> Box<[u16; CHUNK_VOLUME]> {
    let mut materials: Box<[u16; CHUNK_VOLUME]> = vec![0u16; CHUNK_VOLUME]
        .into_boxed_slice()
        .try_into()
        .expect("chunk material slice matches CHUNK_VOLUME");
    for z in z0..z1 {
        for y in y0..y1 {
            for x in x0..x1 {
                materials[LocalPos::new(x, y, z).to_index()] = material;
            }
        }
    }
    materials
}

fn luminance(px: [f32; 4]) -> f32 {
    0.2126_f32.mul_add(px[0], 0.7152_f32.mul_add(px[1], 0.0722 * px[2]))
}

fn centered_transform(
    center_world: [f64; 3],
    local_center: [f32; 3],
    rot: [f32; 4],
) -> DynamicBodyTransform {
    let offset = quat_rotate(rot, local_center);
    DynamicBodyTransform::new(
        [
            center_world[0] - f64::from(offset[0]),
            center_world[1] - f64::from(offset[1]),
            center_world[2] - f64::from(offset[2]),
        ],
        rot,
    )
}

#[test]
fn coat_grain_turns_with_the_flank() {
    let gpu = create_test_gpu();
    let mut palette = test_palette();
    // Same keratin, roughness and surface class as the grey coat.
    palette[1] = MaterialGpu {
        albedo_roughness: [0.19, 0.172, 0.15, 0.81],
        metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.55],
        absorption_subsurface: [0.0; 4],
        subsurface_color_pad: [0.19, 0.172, 0.15, 14.0],
    };
    let mut p = ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 256, 160);
    p.set_temporal_upscaling_enabled(false);
    p.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    p.set_camera_origin(0, 0, 0);
    p.set_camera_offset(0.0, 0.0, 0.0);
    p.set_camera_angles(0.0, 0.0);
    p.set_camera_fov_degrees(60.0);
    p.set_sun_direction(0.0, 0.25, 1.0);
    let flank = box_chunk(0, 4, 0, 16, 0, 30, 1);
    // A 1.5 m by 0.8 m patch with the visible side 60 cm from the eye.
    let frames = [1.0, -1.0].map(|sign| {
        let turn = quat_from_axis_angle([0.0, 1.0, 0.0], sign * std::f32::consts::FRAC_PI_2);
        let pose = centered_transform([0.0, 0.0, -0.7], [0.1, 0.4, 0.75], turn).with_scale(0.05);
        p.upsert_dynamic_body_chunks(
            1,
            pose,
            DYNAMIC_BODY_DEFAULT_FLAGS,
            [(ChunkCoord { x: 0, y: 0, z: 0 }, &*flank)],
        )
        .expect("insert flank");
        p.flush_dynamic_bodies(&gpu.device, &gpu.queue);
        p.reset_temporal_history();
        (sign, p.render_and_readback_di(&gpu.device, &gpu.queue))
    });
    drop(gpu);
    for (sign, (width, _, image)) in frames {
        // Hair slopes down towards the tail roughly one pixel for two.
        // Compare equal-length diagonals so that a fixed axial pattern
        // cannot pass in either orientation.
        let mut along = 0.0;
        let mut across = 0.0;
        for y in 24..136 {
            for x in 32..224 {
                let i = y * width as usize + x;
                let centre = luminance(image[i]);
                let row = i + 3 * width as usize;
                let left = (luminance(image[row - 6]) - centre).abs();
                let right = (luminance(image[row + 6]) - centre).abs();
                let (a, b) = if sign > 0.0 {
                    (left, right)
                } else {
                    (right, left)
                };
                along += a;
                across += b;
            }
        }
        assert!(
            along > 0.0 && along < 0.85 * across,
            "turn {sign}, along {along}, across {across}"
        );
    }
}

#[test]
fn rotated_voxel_body_renders_accurate_orientation_and_normals_without_mutating_voxel_world() {
    let gpu = create_test_gpu();
    let palette = test_palette();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 96, 96);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter.set_camera_origin(0, 0, 0);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, 0.0); // looking along -Z
    // Strong sun from +X (right) and slightly above/front so a +45 deg Y-rotated
    // cube's right face (+Z local -> (+0.707, 0, +0.707) world) catches direct sun
    // while its left face (-X local -> (-0.707, 0, +0.707) world) faces away from sun.
    presenter.set_sun_direction(0.92, 0.32, 0.22);
    presenter.set_exposure(1.0);

    // Static VoxelWorld stays completely empty throughout this test!
    assert_eq!(presenter.scene_arena().arena().len(), 0);

    let cube = box_chunk(0, 6, 0, 6, 0, 6, 1); // 6x6x6 bright red matte cube
    let rot_zero = [0.0, 0.0, 0.0, 1.0];
    let rot_45 = quat_from_axis_angle([0.0, 1.0, 0.0], FRAC_PI_4);

    // 1. Axis-aligned baseline: both left and right sides of the +Z face have
    //    identical world normal (0, 0, +1) -> symmetric radiance.
    presenter
        .upsert_dynamic_body_chunks(
            1,
            centered_transform([0.0, 0.0, -10.0], [3.0, 3.0, 3.0], rot_zero),
            DYNAMIC_BODY_DEFAULT_FLAGS,
            [(ChunkCoord { x: 0, y: 0, z: 0 }, &*cube)],
        )
        .expect("insert cube");
    presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);
    assert_eq!(
        presenter.scene_arena().arena().len(),
        0,
        "dynamic bodies must never mutate static VoxelWorld"
    );

    let aligned = presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
    let patch_avg_rgba = |frame: &cosmos_render::PresentedHdrFrame,
                          x0: usize,
                          x1: usize,
                          y0: usize,
                          y1: usize|
     -> [f32; 4] {
        let mut sum = [0.0f32; 4];
        let mut count = 0.0f32;
        for y in y0..y1 {
            for x in x0..x1 {
                let p = frame.rgba[y * frame.width as usize + x];
                for c in 0..4 {
                    sum[c] += p[c];
                }
                count += 1.0;
            }
        }
        [
            sum[0] / count,
            sum[1] / count,
            sum[2] / count,
            sum[3] / count,
        ]
    };
    // Average across multi-pixel patches on the left and right halves of the
    // +Z face to smooth out per-texel procedural normal/albedo noise and 1-spp
    // GI jitter across GPU and CPU (`lavapipe`) drivers.
    let aligned_left = patch_avg_rgba(&aligned, 34, 45, 42, 54);
    let aligned_right = patch_avg_rgba(&aligned, 51, 62, 42, 54);
    let aligned_ratio = aligned_right[0] / aligned_left[0].max(1e-4);
    assert!(
        aligned_left[0] > aligned_left[2] * 2.5 && aligned_right[0] > aligned_right[2] * 2.5,
        "axis-aligned red cube must render red: left={aligned_left:?}, right={aligned_right:?}"
    );
    assert!(
        (0.65..=1.55).contains(&aligned_ratio),
        "axis-aligned front face should shade roughly symmetrically: left={aligned_left:?}, right={aligned_right:?}, ratio={aligned_ratio}"
    );

    // 2. Rotate 45 deg around Y via descriptor-only transform update.
    presenter
        .set_dynamic_body_transform(
            1,
            centered_transform([0.0, 0.0, -10.0], [3.0, 3.0, 3.0], rot_45),
        )
        .expect("rotate cube");
    let rot_stats = presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);
    assert_eq!(rot_stats.s64_rebuilds, 0);
    assert_eq!(rot_stats.s64_dirty_bytes_uploaded, 0);

    let rotated = presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
    drop(gpu);
    let rot_left = patch_avg_rgba(&rotated, 36, 44, 44, 52);
    let rot_right = patch_avg_rgba(&rotated, 52, 60, 44, 52);
    assert!(
        rot_left[0] > rot_left[2] * 2.0 && rot_right[0] > rot_right[2] * 2.0,
        "rotated cube must render red on both visible faces: left={rot_left:?}, right={rot_right:?}"
    );
    assert!(
        rot_right[0] > rot_left[0] * 4.0,
        "45 deg rotated right face (+0.707, 0, +0.707) must be much brighter than left face (-0.707, 0, +0.707) under +X sun: left={rot_left:?}, right={rot_right:?}"
    );

    // 3. Verify corner pixels outside the rotated cube remain sky (blue-dominant)
    //    and static VoxelWorld is still untouched.
    let sky_corner = rotated.rgba[4 * 96 + 4];
    assert!(
        sky_corner[2] > sky_corner[0],
        "background pixel must remain sky, got {sky_corner:?}"
    );
    assert_eq!(presenter.scene_arena().arena().len(), 0);
}

#[test]
fn dynamic_body_casts_directional_shadow_onto_static_terrain_and_shadow_tracks_motion() {
    let gpu = create_test_gpu();
    let palette = test_palette();
    let mut builder = S64Builder::new();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 96, 96);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);

    // Static bright white terrain floor at world y = 0..4, x = 0..32, z = -32..0.
    let floor_s64 = builder.build_for_chunk_material(&box_chunk(0, 32, 0, 4, 0, 32, 4));
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &floor_s64)
        .expect("insert static floor");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);

    // Camera at (16, 8, -2) pitched downward looking at floor around (16, 4, -14).
    presenter.set_camera_origin(16, 8, -2);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, -0.32); // pitch down ~18 deg -> hits floor at z ~ -14
    presenter.set_sun_direction(0.0, 0.99, 0.14); // nearly straight overhead
    presenter.set_exposure(1.0);

    // Baseline: unshadowed static floor.
    let baseline = presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
    let center_px = 48 * 96 + 48;
    let right_px = 48 * 96 + 76;
    let base_center_lum = luminance(baseline.rgba[center_px]);
    let base_right_lum = luminance(baseline.rgba[right_px]);
    assert!(
        base_center_lum > 1.0 && base_right_lum > 1.0,
        "sunlit white floor should be bright: center={base_center_lum}, right={base_right_lum}"
    );

    // Place a rotated 6x2x6 dynamic blocker hovering at y = 14..16 directly above
    // the centre floor patch (outside the camera's downward line of sight!).
    let blocker = box_chunk(0, 6, 0, 2, 0, 6, 1);
    let rot = quat_from_axis_angle([0.0, 1.0, 0.0], 0.5);
    presenter
        .upsert_dynamic_body_chunks(
            10,
            centered_transform([16.0, 16.0, -13.0], [3.0, 1.0, 3.0], rot),
            DYNAMIC_BODY_DEFAULT_FLAGS,
            [(ChunkCoord { x: 0, y: 0, z: 0 }, &*blocker)],
        )
        .expect("insert overhead dynamic blocker");
    presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);

    let shadowed = presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
    let shadow_center_lum = luminance(shadowed.rgba[center_px]);
    let shadow_right_lum = luminance(shadowed.rgba[right_px]);
    assert!(
        shadow_center_lum < base_center_lum * 0.45,
        "dynamic body must cast a real shadow onto static floor: lit={base_center_lum}, shadowed={shadow_center_lum}"
    );
    assert!(
        shadow_right_lum > base_right_lum * 0.8,
        "unoccluded floor to the right must remain lit: base={base_right_lum}, now={shadow_right_lum}"
    );

    // Move the dynamic blocker sideways over the right floor patch (descriptor-only!).
    presenter
        .set_dynamic_body_transform(
            10,
            centered_transform([24.0, 16.0, -13.0], [3.0, 1.0, 3.0], rot),
        )
        .expect("move blocker");
    let move_stats = presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);
    assert_eq!(move_stats.s64_rebuilds, 0);
    assert_eq!(move_stats.s64_dirty_bytes_uploaded, 0);

    let shifted = presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
    drop(gpu);
    let shifted_center_lum = luminance(shifted.rgba[center_px]);
    let shifted_right_lum = luminance(shifted.rgba[right_px]);
    assert!(
        shifted_center_lum > base_center_lum * 0.8,
        "centre floor must become lit again after blocker moves away: base={base_center_lum}, now={shifted_center_lum}"
    );
    assert!(
        shifted_right_lum < base_right_lum * 0.45,
        "right floor must now be shadowed by moved blocker: base={base_right_lum}, now={shifted_right_lum}"
    );
}

#[test]
fn moving_body_blocks_skylight_and_releases_the_contact_patch() {
    let gpu = create_test_gpu();
    let (device, queue) = (&gpu.device, &gpu.queue);
    let mut palette = test_palette();
    palette[1].albedo_roughness = [0.03, 0.03, 0.03, 0.9];
    let mut presenter = ComputePresenter::new(device, wgpu::TextureFormat::Rgba16Float, 96, 64);
    presenter.upload_material_palette(device, queue, &palette);
    presenter.set_temporal_upscaling_enabled(false);
    let mut builder = S64Builder::new();
    let floor = builder.build_for_chunk_material(&box_chunk(0, 32, 0, 4, 0, 32, 4));
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &floor)
        .unwrap();
    presenter.flush_scene_arena(device, queue);

    // View the floor through a 20 cm gap. Grazing sunlight enters from +X
    // under the body in both poses, so only indirect visibility changes.
    presenter.set_camera_origin(16, 4, -12);
    presenter.set_camera_offset(0.0, 0.16, 0.0);
    presenter.set_camera_angles(0.0, -0.16);
    presenter.set_sun_direction(1.0, 0.025, 0.0);
    let pose =
        |x| DynamicBodyTransform::new([x, 4.20, -13.625], [0.0, 0.0, 0.0, 1.0]).with_scale(0.125);
    presenter
        .upsert_dynamic_body_chunks(
            1,
            pose(18.0),
            DYNAMIC_BODY_DEFAULT_FLAGS,
            [(
                ChunkCoord { x: 0, y: 0, z: 0 },
                &*box_chunk(0, 10, 0, 2, 0, 10, 1),
            )],
        )
        .unwrap();
    let mut frame = 0;
    let mut patch = |x| {
        presenter.set_dynamic_body_transform(1, pose(x)).unwrap();
        let mut sum = 0.0;
        // Average four frames over the middle 12x4 pixels, allowing the
        // temporal denoiser to settle after each descriptor-only movement.
        for i in 0..12 {
            presenter.set_frame_index(frame);
            frame += 1;
            let (width, _, pixels) = presenter.render_and_readback_hdr_shaded(device, queue);
            if i >= 8 {
                for y in 30..34 {
                    for col in 42..54 {
                        sum += luminance(pixels[(y * width + col) as usize]);
                    }
                }
            }
        }
        sum / (4.0 * 12.0 * 4.0)
    };
    let open = patch(18.0);
    let covered = patch(15.375);
    let clear = patch(18.0);
    drop(gpu);
    assert!(
        open > 0.0 && covered < open * 0.8,
        "open={open} under body={covered} clear={clear}"
    );
    assert!(
        clear > open * 0.8,
        "contact shadow stayed after the body left: {open} -> {covered} -> {clear}"
    );
}

#[test]
fn dynamic_body_receives_shadows_from_static_terrain_and_other_dynamic_bodies() {
    let gpu = create_test_gpu();
    let palette = test_palette();
    let mut builder = S64Builder::new();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 64, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);

    presenter.set_camera_origin(16, 4, 0);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, 0.0); // looking along -Z
    // Sun coming from straight behind-above (+Z, +Y) so the +Z face of body A is lit.
    presenter.set_sun_direction(0.0, 0.72, 0.69);
    presenter.set_exposure(1.0);

    // Dynamic body A: white matte 6x6x2 slab centred at (16, 4, -10).
    let slab = box_chunk(0, 6, 0, 6, 0, 2, 4);
    presenter
        .upsert_dynamic_body_chunks(
            1,
            centered_transform([16.0, 4.0, -10.0], [3.0, 3.0, 1.0], [0.0, 0.0, 0.0, 1.0]),
            DYNAMIC_BODY_DEFAULT_FLAGS,
            [(ChunkCoord { x: 0, y: 0, z: 0 }, &*slab)],
        )
        .expect("insert receiver body");
    presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);

    let center_px = 32 * 64 + 32;
    let lit_lum =
        luminance(presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1).rgba[center_px]);
    assert!(
        lit_lum > 1.0,
        "sunlit white dynamic body must be bright, got {lit_lum}"
    );

    // 1. Cast shadow onto dynamic body A from STATIC terrain placed overhead along the sun ray
    //    at world y = 12..16, z = -4..2 (chunk (0, 0, -1) y=12..16, z=26..32, x=8..24).
    let roof_s64 = builder.build_for_chunk_material(&box_chunk(8, 24, 12, 16, 24, 32, 1));
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &roof_s64)
        .expect("insert static shadow caster");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);

    let static_shadowed_lum =
        luminance(presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1).rgba[center_px]);
    assert!(
        static_shadowed_lum < lit_lum * 0.45,
        "dynamic body must receive shadows from static terrain: lit={lit_lum}, shadowed={static_shadowed_lum}"
    );

    // Remove static caster and verify body A is bright again.
    presenter.remove_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 });
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    let restored_lum =
        luminance(presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1).rgba[center_px]);
    assert!(
        restored_lum > lit_lum * 0.85,
        "removing static caster must restore illumination: lit={lit_lum}, restored={restored_lum}"
    );

    // 2. Cast shadow onto dynamic body A from a SECOND rotated dynamic body B.
    let caster = box_chunk(0, 8, 0, 2, 0, 8, 2);
    let rot_b = quat_from_axis_angle([0.0, 1.0, 0.0], FRAC_PI_4);
    presenter
        .upsert_dynamic_body_chunks(
            2,
            centered_transform([16.0, 11.0, -3.0], [4.0, 1.0, 4.0], rot_b),
            DYNAMIC_BODY_DEFAULT_FLAGS,
            [(ChunkCoord { x: 0, y: 0, z: 0 }, &*caster)],
        )
        .expect("insert dynamic shadow caster B");
    presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);

    let dyn_shadowed_lum =
        luminance(presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1).rgba[center_px]);
    assert!(
        dyn_shadowed_lum < lit_lum * 0.45,
        "dynamic body A must receive shadows from dynamic body B: lit={lit_lum}, shadowed={dyn_shadowed_lum}"
    );

    // 3. Clearing CAST_SHADOWS on body B immediately restores light on body A.
    presenter
        .set_dynamic_body_flags(
            2,
            DYNAMIC_BODY_FLAG_ACTIVE | DYNAMIC_BODY_FLAG_RECEIVE_SHADOWS,
        )
        .expect("disable cast shadows on B");
    presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);
    let no_cast_lum =
        luminance(presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1).rgba[center_px]);
    drop(gpu);
    assert!(
        no_cast_lum > lit_lum * 0.85,
        "disabling CAST_SHADOWS on B must remove its shadow: lit={lit_lum}, now={no_cast_lum}"
    );
}

#[test]
fn dynamic_body_depth_occlusion_in_front_of_and_behind_static_terrain() {
    let gpu = create_test_gpu();
    let palette = test_palette();
    let mut builder = S64Builder::new();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 64, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);

    // Static bright BLUE wall occupying z = -32..-12 (local z = 0..20 of chunk (0, 0, -1)).
    // Front face of the static wall sits at world z = -12.0.
    let wall_s64 = builder.build_for_chunk_material(&box_chunk(0, 32, 0, 32, 0, 20, 3));
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &wall_s64)
        .expect("insert static blue wall");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);

    presenter.set_camera_origin(16, 16, 0);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, 0.0); // looking along -Z
    presenter.set_sun_direction(0.0, 0.4, 0.92);
    presenter.set_exposure(1.0);

    // Dynamic RED body A in FRONT of the static wall (at z = -7, left of centre).
    let red_box = box_chunk(0, 4, 0, 4, 0, 4, 1);
    presenter
        .upsert_dynamic_body_chunks(
            1,
            centered_transform([13.5, 16.0, -7.0], [2.0, 2.0, 2.0], [0.0, 0.0, 0.0, 1.0]),
            DYNAMIC_BODY_DEFAULT_FLAGS,
            [(ChunkCoord { x: 0, y: 0, z: 0 }, &*red_box)],
        )
        .expect("insert front red body");

    // Dynamic GREEN body B BEHIND the static wall (at z = -16, right of centre).
    let green_box = box_chunk(0, 4, 0, 4, 0, 4, 2);
    presenter
        .upsert_dynamic_body_chunks(
            2,
            centered_transform([18.5, 16.0, -16.0], [2.0, 2.0, 2.0], [0.0, 0.0, 0.0, 1.0]),
            DYNAMIC_BODY_DEFAULT_FLAGS,
            [(ChunkCoord { x: 0, y: 0, z: 0 }, &*green_box)],
        )
        .expect("insert back green body");
    presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);

    let frame1 = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    let px = |frame: &cosmos_render::PresentedRgbFrame, x: usize, y: usize| -> [u8; 3] {
        let i = (y * frame.width as usize + x) * 3;
        [frame.rgb[i], frame.rgb[i + 1], frame.rgb[i + 2]]
    };

    let left_px = px(&frame1, 20, 32); // looks at x ~ 13.5 (red body A in front of wall)
    let right_px = px(&frame1, 44, 32); // looks at x ~ 18.5 (green body B hidden behind blue wall)
    assert!(
        left_px[0] > left_px[2].saturating_add(50),
        "dynamic red body in front of static wall must occlude wall: got {left_px:?}"
    );
    assert!(
        right_px[2] > right_px[1].saturating_add(40),
        "static blue wall must occlude dynamic green body behind it: got {right_px:?}"
    );

    // Move green body B IN FRONT of the static wall (z = -7) -> must now occlude the wall!
    presenter
        .set_dynamic_body_transform(
            2,
            centered_transform([18.5, 16.0, -7.0], [2.0, 2.0, 2.0], [0.0, 0.0, 0.0, 1.0]),
        )
        .expect("move green body forward");
    presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);

    let frame2 = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    drop(gpu);
    let right_px_after = px(&frame2, 44, 32);
    assert!(
        right_px_after[1] > right_px_after[2].saturating_add(50),
        "moved green body in front of static wall must now be visible: got {right_px_after:?}"
    );
}

#[test]
fn moving_and_rotating_dynamic_body_updates_via_descriptor_only_upload_and_incremental_edit() {
    let gpu = create_test_gpu();
    let palette = test_palette();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 64, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);

    presenter.set_camera_origin(0, 0, 0);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_sun_direction(0.0, 0.5, 0.86);
    presenter.set_exposure(1.0);

    let green_cube = box_chunk(0, 4, 0, 4, 0, 4, 2);
    let pos_left = centered_transform([-4.5, 0.0, -10.0], [2.0, 2.0, 2.0], [0.0, 0.0, 0.0, 1.0]);
    presenter
        .upsert_dynamic_body_chunks(
            77,
            pos_left,
            DYNAMIC_BODY_DEFAULT_FLAGS,
            [(ChunkCoord { x: 0, y: 0, z: 0 }, &*green_cube)],
        )
        .expect("insert green cube");
    let init_stats = presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);
    assert_eq!(init_stats.s64_rebuilds, 1);
    assert!(init_stats.s64_dirty_bytes_uploaded > 0);
    assert!(init_stats.descriptor_bytes_uploaded > 0);

    let px = |frame: &cosmos_render::PresentedRgbFrame, x: usize, y: usize| -> [u8; 3] {
        let i = (y * frame.width as usize + x) * 3;
        [frame.rgb[i], frame.rgb[i + 1], frame.rgb[i + 2]]
    };

    let frame1 = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    let f1_left = px(&frame1, 20, 32);
    let f1_right = px(&frame1, 44, 32);
    assert!(
        f1_left[1] > f1_left[0].saturating_add(50),
        "frame 1 left must show green dynamic body: {f1_left:?}"
    );
    assert!(
        f1_right[2] > f1_right[1],
        "frame 1 right must show sky: {f1_right:?}"
    );

    // Move body from left to right AND rotate 30 deg: MUST be descriptor-only upload!
    let rot_moved = quat_from_axis_angle([0.0, 1.0, 0.0], 0.52);
    let pos_right = centered_transform([4.5, 0.0, -10.0], [2.0, 2.0, 2.0], rot_moved);
    presenter
        .set_dynamic_body_transform(77, pos_right)
        .expect("move and rotate body");
    let move_stats = presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);
    assert_eq!(
        move_stats.s64_rebuilds, 0,
        "moving/rotating body must not rebuild S64"
    );
    assert_eq!(
        move_stats.s64_dirty_bytes_uploaded, 0,
        "moving/rotating body must upload zero S64 payload bytes"
    );
    assert!(!move_stats.s64_full_resync);
    assert!(move_stats.descriptor_bytes_uploaded > 0);
    assert!(move_stats.bvh_bytes_uploaded > 0);

    // Verify previous-frame transform recorded for body-relative motion vectors.
    let gpu_desc = presenter.dynamic_bodies().scene().descriptors()[0];
    let center_disp = gpu_desc.world_displacement([4.5, 0.0, -10.0]);
    assert!(
        (center_disp[0] - 9.0).abs() < 1e-2
            && center_disp[1].abs() < 1e-2
            && center_disp[2].abs() < 1e-2,
        "body-relative motion vector must match exact (+9, 0, 0) m displacement, got {center_disp:?}"
    );

    let frame2 = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    let f2_left = px(&frame2, 20, 32);
    let f2_right = px(&frame2, 44, 32);
    assert!(
        f2_left[2] > f2_left[1],
        "frame 2 left must now show sky after body moved away: {f2_left:?}"
    );
    assert!(
        f2_right[1] > f2_right[0].saturating_add(50),
        "frame 2 right must now show moved green body: {f2_right:?}"
    );

    // Now mutate voxels of the body (green -> red): triggers incremental S64 rebuild only.
    let red_cube = box_chunk(0, 4, 0, 4, 0, 4, 1);
    presenter
        .upsert_dynamic_body_chunk_materials(77, ChunkCoord { x: 0, y: 0, z: 0 }, &red_cube)
        .expect("incremental voxel edit");
    let edit_stats = presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);
    assert_eq!(edit_stats.s64_rebuilds, 1);
    assert!(edit_stats.s64_dirty_bytes_uploaded > 0);
    assert!(!edit_stats.s64_full_resync);

    let frame3 = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    drop(gpu);
    let f3_right = px(&frame3, 44, 32);
    assert!(
        f3_right[0] > f3_right[1].saturating_add(50),
        "frame 3 right must now show red body after incremental voxel edit: {f3_right:?}"
    );
}

#[test]
fn multi_chunk_dynamic_body_and_mirror_reflection_render_accurately() {
    let gpu = create_test_gpu();
    let palette = test_palette();
    let mut builder = S64Builder::new();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 96, 96);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);

    // Static metallic mirror floor at y = 0..2, x = 0..32, z = -32..0.
    let mirror_floor = builder.build_for_chunk_material(&box_chunk(0, 32, 0, 2, 0, 32, 6));
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &mirror_floor)
        .expect("insert mirror floor");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);

    // Camera at (16, 4, 0) looking slightly downward toward the mirror floor and
    // straight ahead at a multi-chunk dynamic ship hovering above the mirror.
    presenter.set_camera_origin(16, 4, 0);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, -0.05);
    presenter.set_sun_direction(0.0, 0.6, 0.8);
    presenter.set_exposure(1.0);

    // Baseline mirror floor reflection with NO dynamic body (reflects sky).
    let sky_refl = presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
    let mirror_px = 76 * 96 + 40; // lower-left mirror floor pixel reflecting upward toward left hull
    let base_mirror_r = sky_refl.rgba[mirror_px][0];

    // Multi-chunk dynamic body spanning chunks (0,0,0) (emissive red) and (1,0,0) (bright green)
    // across the local x = 32 chunk seam, placed at world (16, 5, -10).
    let left_hull = box_chunk(27, 32, 0, 5, 0, 4, 5); // emissive red in chunk (0,0,0)
    let right_hull = box_chunk(0, 5, 0, 5, 0, 4, 2); // bright green in chunk (1,0,0)
    presenter
        .upsert_dynamic_body_chunks(
            500,
            centered_transform([16.0, 5.5, -10.0], [32.0, 2.5, 2.0], [0.0, 0.0, 0.0, 1.0]),
            DYNAMIC_BODY_DEFAULT_FLAGS,
            [
                (ChunkCoord { x: 0, y: 0, z: 0 }, &*left_hull),
                (ChunkCoord { x: 1, y: 0, z: 0 }, &*right_hull),
            ],
        )
        .expect("insert multi-chunk dynamic ship");
    presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);

    let frame = presenter.render_to_hdr_f32(&gpu.device, &gpu.queue, 1);
    drop(gpu);
    let left_hull_px = frame.rgba[38 * 96 + 38];
    let right_hull_px = frame.rgba[38 * 96 + 58];
    let reflected_px = frame.rgba[mirror_px];

    assert!(
        left_hull_px[0] > 3.0 && left_hull_px[0] > left_hull_px[1] * 4.0,
        "chunk 0 of multi-chunk body must render emissive red: {left_hull_px:?}"
    );
    assert!(
        right_hull_px[1] > right_hull_px[0] * 2.5 && right_hull_px[1] > right_hull_px[2] * 2.5,
        "chunk 1 of multi-chunk body must render bright green: {right_hull_px:?}"
    );
    assert!(
        reflected_px[0] > base_mirror_r + 0.5,
        "static mirror floor must reflect emissive red dynamic body: base_r={base_mirror_r}, refl={reflected_px:?}"
    );
}

#[test]
fn rg16float_motion_vectors_track_translated_and_rotated_dynamic_voxel_body() {
    let gpu = create_test_gpu();
    let palette = test_palette();
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba8UnormSrgb, 64, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);

    presenter.set_camera_origin(0, 0, 0);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, 0.0);
    presenter.set_sun_direction(0.0, 0.5, 0.86);
    presenter.set_exposure(1.0);

    let cube = box_chunk(0, 6, 0, 6, 0, 6, 1);
    let t0 = centered_transform([0.0, 0.0, -10.0], [3.0, 3.0, 3.0], [0.0, 0.0, 0.0, 1.0]);
    presenter
        .upsert_dynamic_body_chunks(
            88,
            t0,
            DYNAMIC_BODY_DEFAULT_FLAGS,
            [(ChunkCoord { x: 0, y: 0, z: 0 }, &*cube)],
        )
        .expect("insert dynamic body");
    presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);

    // Frame 0 primes previous camera/body history.
    presenter.set_frame_index(0);
    let _ = presenter.render_and_readback_motion(&gpu.device, &gpu.queue);

    // Frame 1: stationary camera and body must emit ~0 motion despite Halton jitter.
    presenter.set_frame_index(1);
    let (w, h, static_mv) = presenter.render_and_readback_motion(&gpu.device, &gpu.queue);
    assert_eq!((w, h), (64, 64));
    let center_static = static_mv[(32 * w + 32) as usize];
    assert!(
        center_static[0].abs() < 1e-3 && center_static[1].abs() < 1e-3,
        "stationary dynamic body must emit ~0 motion vector, got {center_static:?}"
    );

    // Frame 2: translate body +1.5 m along +X and rotate slightly around Y
    // (descriptor-only upload). Previous position of the hit point lies to the
    // left on screen (`prev_uv.x < curr_uv.x` => `motion.x < 0`).
    presenter.set_frame_index(2);
    let rot1 = quat_from_axis_angle([0.0, 1.0, 0.0], 0.15);
    let t1 = centered_transform([1.5, 0.0, -10.0], [3.0, 3.0, 3.0], rot1);
    presenter
        .set_dynamic_body_transform(88, t1)
        .expect("translate and rotate body");
    let stats = presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);
    assert_eq!(stats.s64_rebuilds, 0);
    assert_eq!(stats.s64_dirty_bytes_uploaded, 0);

    let (_, _, moved_mv) = presenter.render_and_readback_motion(&gpu.device, &gpu.queue);
    drop(gpu);
    let center_moved = moved_mv[(32 * w + 32) as usize];
    assert!(
        center_moved[0] < -0.04 && center_moved[1].abs() < 0.02,
        "translated+rotated dynamic body must emit accurate negative horizontal rg16float motion vector, got {center_moved:?}"
    );
}

#[test]
fn reference_pathtracer_renders_rotated_dynamic_voxel_body_with_normals_and_shadows() {
    let gpu = create_test_gpu();
    let is_cpu = gpu.adapter.get_info().device_type == wgpu::DeviceType::Cpu;
    let spp = if is_cpu { 8 } else { 32 };
    let palette = test_palette();
    let mut builder = S64Builder::new();
    let reference = ReferenceRenderer::new(&gpu.device);

    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Rgba16Float, 64, 64);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);

    // Static bright white terrain floor at world y = 0..4, x = 0..32, z = -32..0.
    let floor_s64 = builder.build_for_chunk_material(&box_chunk(0, 32, 0, 4, 0, 32, 4));
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: -1 }, &floor_s64)
        .expect("insert static floor");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);

    // 45 deg Y-rotated red dynamic cube resting right above the floor at (16, 7.0, -10).
    let cube = box_chunk(0, 6, 0, 6, 0, 6, 1);
    let rot_45 = quat_from_axis_angle([0.0, 1.0, 0.0], FRAC_PI_4);
    presenter
        .upsert_dynamic_body_chunks(
            99,
            centered_transform([16.0, 7.0, -10.0], [3.0, 3.0, 3.0], rot_45),
            DYNAMIC_BODY_DEFAULT_FLAGS,
            [(ChunkCoord { x: 0, y: 0, z: 0 }, &*cube)],
        )
        .expect("insert rotated dynamic body");

    presenter.set_camera_origin(16, 11, -1);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, -0.42);
    // Strong sun from +X and above so the cube's +Z rotated face (+0.707, 0, +0.707)
    // is sunlit, its -X rotated face (-0.707, 0, +0.707) is shaded, and the cube
    // casts a large, unobstructed directional shadow across the visible white floor
    // to its -X side.
    presenter.set_sun_direction(0.72, 0.68, 0.14);
    presenter.set_exposure(1.0);
    presenter.flush_dynamic_bodies(&gpu.device, &gpu.queue);

    let cfg = ReferenceConfig {
        width: 64,
        height: 64,
        spp,
        max_bounces: 2,
        samples_per_dispatch: spp.min(8),
        seed: 7,
        enable_aerial_perspective: true,
        exposure: 1.0,
    };
    let ref_img = reference
        .render_presenter_scene(&gpu.device, &gpu.queue, &presenter, &cfg)
        .expect("complete reference frame");
    drop(gpu);
    assert!(ref_img.all_finite());

    let patch_avg_rgb = |x0: u32, x1: u32, y0: u32, y1: u32| -> [f32; 3] {
        let mut sum = [0.0f32; 3];
        let mut count = 0.0f32;
        for y in y0..y1 {
            for x in x0..x1 {
                let p = ref_img.pixel(x, y);
                sum[0] += p[0];
                sum[1] += p[1];
                sum[2] += p[2];
                count += 1.0;
            }
        }
        [sum[0] / count, sum[1] / count, sum[2] / count]
    };

    // Left rotated face vs right rotated face on the dynamic cube in REFERENCE_MODE.
    let left_face = patch_avg_rgb(24, 29, 30, 36);
    let right_face = patch_avg_rgb(33, 39, 30, 36);
    assert!(
        right_face[0] > right_face[2] * 2.0 && left_face[0] > left_face[2] * 1.5,
        "REFERENCE_MODE must render rotated dynamic body red on both faces: L={left_face:?}, R={right_face:?}"
    );
    assert!(
        right_face[0] > left_face[0] * 2.5,
        "REFERENCE_MODE rotated right face must be brighter than left face under +X sun: L={left_face:?}, R={right_face:?}"
    );

    // Shadow cast onto the static white floor to the -X side (x=16..22, y=36..41)
    // vs sunlit white floor on the +X side (x=46..54, y=36..41). Averaging a patch
    // keeps variance negligible even at 8 spp on CPU (`lavapipe`).
    let shadowed_floor = rgb_luminance(patch_avg_rgb(16, 22, 36, 41));
    let lit_floor = rgb_luminance(patch_avg_rgb(46, 54, 36, 41));
    assert!(
        shadowed_floor < lit_floor * 0.40 && (lit_floor - shadowed_floor) > 1.0,
        "REFERENCE_MODE dynamic body must cast directional shadow onto static floor: shadowed={shadowed_floor}, lit={lit_floor}"
    );
}
