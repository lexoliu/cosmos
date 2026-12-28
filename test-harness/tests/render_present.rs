//! Cross-platform linear-HDR golden comparison and presentation integration tests.

use cosmos_core::behavior::BehaviorTreeRegistry;
use cosmos_core::biome::BiomeRegistry;
use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::creature::CreatureRegistry;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::poi::PoiRegistry;
use cosmos_planet::{GameWorld, PlanetRegistry, SpawnArea, VegetationRegistry};
use cosmos_render::{
    ChunkGpuManager, ChunkUpload, ComputePresenter, DEFAULT_CAMERA_FOV_DEGREES,
    MAX_CAMERA_FOV_DEGREES, MIN_CAMERA_FOV_DEGREES, MaterialGpu, QualityTier, RenderScale,
    S64Builder, SCENE_HEADER_WORDS, build_material_palette, pack_scene_words,
};
use cosmos_test_harness::headless_gpu::HeadlessGpu;
use cosmos_test_harness::jpeg::FrameRequest;
use cosmos_test_harness::preset::ScenePreset;
use cosmos_test_harness::reference::{
    LinearHdrTolerance, ReferenceRenderer, SnapshotTest, SnapshotVerdict, luminance,
};

fn camera_on_surface(world: &GameWorld, column: WorldPos) -> WorldPos {
    const SEARCH_RANGE: i64 = 64;
    const STAND_HEIGHT: i64 = 2;

    for offset in (-SEARCH_RANGE..=SEARCH_RANGE).rev() {
        let probe = WorldPos {
            y: column.y + offset,
            ..column
        };
        if world.voxels().get_voxel(probe).material != 0 {
            return WorldPos {
                y: probe.y + STAND_HEIGHT,
                ..column
            };
        }
    }
    panic!("no ground within {SEARCH_RANGE} voxels of the spawn column at {column:?}");
}

fn setup_world_presenter(
    gpu: &HeadlessGpu,
    width: u32,
    height: u32,
    spawn_area: SpawnArea,
) -> ComputePresenter {
    let materials = MaterialRegistry::from_toml_str(include_str!("../../assets/materials.toml"))
        .expect("parse materials.toml");
    let planets =
        PlanetRegistry::from_toml_str(include_str!("../../assets/planets.toml"), &materials)
            .expect("parse planets.toml");
    let biomes = BiomeRegistry::from_toml_str(include_str!("../../assets/biomes.toml"))
        .expect("parse biomes.toml");
    let vegetation =
        VegetationRegistry::from_toml_str(include_str!("../../assets/vegetation.toml"))
            .expect("parse vegetation.toml");
    let pois = PoiRegistry::from_toml_str(include_str!("../../assets/pois.toml"))
        .expect("parse pois.toml");
    let creatures = CreatureRegistry::from_toml_str(include_str!("../../assets/creatures.toml"))
        .expect("parse creatures.toml");
    let behaviors =
        BehaviorTreeRegistry::from_toml_str(include_str!("../../assets/behavior_trees.toml"))
            .expect("parse behavior_trees.toml");

    let active_planet = planets.get_by_name("start").expect("start planet").clone();
    let mut world = GameWorld::new(planets, biomes, vegetation, pois, creatures, behaviors);
    world.prewarm_spawn_area(&active_planet, spawn_area);
    let camera_origin = camera_on_surface(
        &world,
        active_planet.spawn_point.expect("start planet spawn point"),
    );

    let mut builder = S64Builder::new();
    let mut chunk_gpu = ChunkGpuManager::new();
    chunk_gpu.apply_uploads(
        world
            .voxels()
            .iter_chunks()
            .map(|(coord, chunk)| ChunkUpload {
                coord: *coord,
                s64_data: builder.build_for_chunk_material(&chunk.material).data,
            }),
    );
    let scene_words = pack_scene_words(&chunk_gpu);
    assert!(
        !chunk_gpu.is_empty() && scene_words.len() > SCENE_HEADER_WORDS,
        "world-backed scene must be populated"
    );

    let mut presenter = ComputePresenter::new(
        &gpu.device,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        width,
        height,
    );
    presenter.set_render_scale(&gpu.device, RenderScale::full());
    presenter.set_quality(QualityTier::HIGH);
    presenter.set_camera_origin(
        i32::try_from(camera_origin.x).expect("camera x overflowed i32"),
        i32::try_from(camera_origin.y).expect("camera y overflowed i32"),
        i32::try_from(camera_origin.z).expect("camera z overflowed i32"),
    );
    presenter.set_camera_angles(0.35, -0.18);
    presenter.set_sun_direction(0.45, 0.80, 0.35);
    presenter.set_camera_fov_degrees(DEFAULT_CAMERA_FOV_DEGREES);
    presenter.upload_scene_words(&gpu.device, &gpu.queue, &scene_words);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &build_material_palette(&materials));
    presenter
}

/// Cross-platform linear-HDR golden regression replacing the macOS-only lossy
/// JPEG self-capture test: warms up the real-time pipeline on `FirstVoxel` and
/// compares pre-post-processing linear-HDR radiance against the built-in
/// `REFERENCE_MODE` path tracer on both Linux Vulkan/`lavapipe` and macOS Metal.
#[test]
fn first_voxel_linear_hdr_matches_pathtraced_reference() {
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let gpu = rt.block_on(HeadlessGpu::new()).expect("headless gpu");
    let mut presenter = setup_world_presenter(&gpu, 128, 72, SpawnArea::new(1, 2));
    let reference = ReferenceRenderer::new(&gpu.device);

    let test = SnapshotTest {
        name: "first_voxel",
        preset: ScenePreset::FirstVoxel.as_u32(),
        width: 128,
        height: 72,
        warmup_frames: 8,
        reference_spp: 24,
        max_bounces: 4,
        tolerance: LinearHdrTolerance {
            max_relative_l1: 0.40,
            max_log_luminance_rmse: 0.30,
            max_p95_relative_error: 0.95,
        },
        exposure: 1.0,
    };
    let verdict = test.run(&gpu.device, &gpu.queue, &mut presenter, &reference);
    assert!(
        verdict.is_match(),
        "FirstVoxel real-time linear-HDR diverged from path-traced reference: {:?}",
        verdict.metrics()
    );

    // Verify AgX lossless PNG export from the reference renderer.
    let SnapshotVerdict::Match { reference_hdr, .. } = verdict else {
        unreachable!("guarded by assert above");
    };
    let png = reference_hdr.encode_agx_png(1.0);
    assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    assert!(reference_hdr.mean_luminance() > 0.05);
}

/// Regression test for `ScenePreset::LargeVoxel` (`preset = 2`), which
/// previously fell through to `encode_overlay` and rendered a blank menu
/// gradient instead of voxels. Verifies cross-platform linear-HDR parity with
/// the path-traced reference and confirms non-gradient voxel rendering.
#[test]
fn large_voxel_preset_renders_voxels_and_matches_pathtraced_reference() {
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let gpu = rt.block_on(HeadlessGpu::new()).expect("headless gpu");
    let mut presenter = setup_world_presenter(&gpu, 128, 72, SpawnArea::new(2, 2));
    let reference = ReferenceRenderer::new(&gpu.device);

    let clear_rgb = presenter.render_to_rgb(&gpu.device, &gpu.queue, ScenePreset::Clear.as_u32());
    let large_rgb =
        presenter.render_to_rgb(&gpu.device, &gpu.queue, ScenePreset::LargeVoxel.as_u32());
    assert_ne!(
        clear_rgb.rgb, large_rgb.rgb,
        "ScenePreset::LargeVoxel must render the voxel world, not a blank backdrop"
    );

    // Check horizontal pixel variation across a middle row (a menu gradient is
    // horizontally uniform, whereas lit 3D voxel terrain varies across X).
    let mid_y = 48usize;
    let row_start = mid_y * 128 * 3;
    let first_px = &large_rgb.rgb[row_start..row_start + 3];
    let has_horizontal_variation = (1..128usize).any(|x| {
        let px = &large_rgb.rgb[row_start + x * 3..row_start + x * 3 + 3];
        px != first_px
    });
    assert!(
        has_horizontal_variation,
        "ScenePreset::LargeVoxel produced a horizontally flat gradient instead of voxels"
    );

    let test = SnapshotTest {
        name: "large_voxel",
        preset: ScenePreset::LargeVoxel.as_u32(),
        width: 128,
        height: 72,
        warmup_frames: 8,
        reference_spp: 24,
        max_bounces: 4,
        tolerance: LinearHdrTolerance {
            max_relative_l1: 0.40,
            max_log_luminance_rmse: 0.30,
            max_p95_relative_error: 0.95,
        },
        exposure: 1.0,
    };
    let verdict = test.run(&gpu.device, &gpu.queue, &mut presenter, &reference);
    assert!(
        verdict.is_match(),
        "LargeVoxel real-time linear-HDR diverged from path-traced reference: {:?}",
        verdict.metrics()
    );
}

/// Dedicated post-processing assertion for bloom threshold extraction and eye
/// adaptation, decoupled from physical light transport (spec 10).
#[test]
fn post_processing_bloom_and_eye_adaptation_behave_physically() {
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let gpu = rt.block_on(HeadlessGpu::new()).expect("headless gpu");

    let palette = vec![
        MaterialGpu::empty(),
        MaterialGpu {
            albedo_roughness: [0.05, 0.05, 0.05, 0.95],
            metallic_emission_opacity_ior: [0.0, 0.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
        MaterialGpu {
            albedo_roughness: [1.0, 0.9, 0.7, 0.4],
            metallic_emission_opacity_ior: [0.0, 15.0, 1.0, 1.5],
            absorption_subsurface: [0.0; 4],
            subsurface_color_pad: [0.0; 4],
        },
    ];

    let mut chunk_vec = vec![0u16; CHUNK_VOLUME];
    for z in 4u8..20 {
        for y in 4u8..20 {
            for x in 4u8..20 {
                chunk_vec[LocalPos::new(x, y, z).to_index()] = 1;
            }
        }
    }
    for z in 6u8..18 {
        for y in 6u8..18 {
            for x in 6u8..18 {
                chunk_vec[LocalPos::new(x, y, z).to_index()] = 0;
            }
        }
    }
    // Emissive HDR impulse in the center of the back wall.
    for y in 11u8..13 {
        for x in 11u8..13 {
            chunk_vec[LocalPos::new(x, y, 6).to_index()] = 2;
        }
    }
    let chunk: Box<[u16; CHUNK_VOLUME]> = chunk_vec
        .into_boxed_slice()
        .try_into()
        .expect("chunk length matches CHUNK_VOLUME");

    let mut builder = S64Builder::new();
    let s64 = builder.build_for_chunk_material(&chunk);
    let mut presenter =
        ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Bgra8UnormSrgb, 128, 128);
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &palette);
    presenter
        .upsert_chunk_s64(ChunkCoord { x: 0, y: 0, z: 0 }, &s64)
        .expect("insert chamber");
    presenter.flush_scene_arena(&gpu.device, &gpu.queue);
    presenter.set_camera_origin(12, 12, 15);
    presenter.set_camera_offset(0.0, 0.0, 0.0);
    presenter.set_camera_angles(0.0, 0.0);

    let bloom = presenter.render_and_read_bloom(&gpu.device, &gpu.queue, 1);
    let cx = bloom.width / 2;
    let cy = bloom.height / 2;
    let center = luminance(bloom.pixel(cx, cy));
    let halo = luminance(bloom.pixel(cx + 4, cy));
    let edge = luminance(bloom.pixel(cx + 24, cy));
    assert!(
        center > halo && halo > edge && center > 1.0,
        "bloom must extract HDR impulse and diffuse radially: center={center}, halo={halo}, edge={edge}"
    );

    presenter.reset_exposure_state(&gpu.queue, 0.25);
    let _ = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    let adapted_1 = presenter.read_exposure_state(&gpu.device, &gpu.queue);
    for _ in 0..8 {
        let _ = presenter.render_to_rgb(&gpu.device, &gpu.queue, 1);
    }
    let adapted_9 = presenter.read_exposure_state(&gpu.device, &gpu.queue);
    assert!(
        adapted_1 > 0.25 && adapted_9 > adapted_1,
        "eye adaptation must converge monotonically toward target exposure: 0.25 -> {adapted_1} -> {adapted_9}"
    );
}

#[test]
fn first_voxel_changes_when_camera_fov_changes() {
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let narrow = rt
        .block_on(cosmos_test_harness::jpeg::render_present_shader_to_frame(
            FrameRequest {
                width: 320,
                height: 180,
                preset: ScenePreset::FirstVoxel,
                camera_fov_degrees: MIN_CAMERA_FOV_DEGREES,
                ..FrameRequest::default()
            },
        ))
        .expect("render narrow fov");
    let wide = rt
        .block_on(cosmos_test_harness::jpeg::render_present_shader_to_frame(
            FrameRequest {
                width: 320,
                height: 180,
                preset: ScenePreset::FirstVoxel,
                camera_fov_degrees: MAX_CAMERA_FOV_DEGREES,
                ..FrameRequest::default()
            },
        ))
        .expect("render wide fov");

    assert_ne!(narrow.rgb, wide.rgb);
}

#[test]
fn first_voxel_changes_when_render_scale_changes() {
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let low = rt
        .block_on(cosmos_test_harness::jpeg::render_present_shader_to_frame(
            FrameRequest {
                width: 320,
                height: 180,
                preset: ScenePreset::FirstVoxel,
                camera_fov_degrees: MIN_CAMERA_FOV_DEGREES,
                render_scale: RenderScale::new(0.5),
                ..FrameRequest::default()
            },
        ))
        .expect("render low scale");
    let full = rt
        .block_on(cosmos_test_harness::jpeg::render_present_shader_to_frame(
            FrameRequest {
                width: 320,
                height: 180,
                preset: ScenePreset::FirstVoxel,
                camera_fov_degrees: MIN_CAMERA_FOV_DEGREES,
                ..FrameRequest::default()
            },
        ))
        .expect("render full scale");

    assert_ne!(low.rgb, full.rgb);
}

/// Counts of pixels whose horizontal neighbour differs by a large step versus
/// a small one, along the silhouette rows of a frame.
///
/// A voxel silhouette rendered at one sample per pixel is a staircase: every
/// boundary pixel jumps the full contrast of the edge. Resolving several
/// samples into each output pixel replaces some of those jumps with partial
/// coverage, so hard steps fall and intermediate values rise. Both have to
/// move for the claim to hold -- a merely blurrier image would raise the
/// intermediates without lowering anything.
fn edge_step_profile(frame: &cosmos_render::PresentedRgbFrame) -> (usize, usize) {
    const HARD_STEP: i32 = 96;
    const SOFT_STEP: i32 = 8;

    let mut hard = 0;
    let mut soft = 0;
    for y in 0..frame.height as usize {
        for x in 1..frame.width as usize {
            let index = (y * frame.width as usize + x) * 3;
            let previous = index - 3;
            let delta = (0..3)
                .map(|channel| {
                    i32::from(frame.rgb[index + channel]) - i32::from(frame.rgb[previous + channel])
                })
                .map(i32::abs)
                .max()
                .expect("three channels");
            if delta >= HARD_STEP {
                hard += 1;
            } else if delta >= SOFT_STEP {
                soft += 1;
            }
        }
    }
    (hard, soft)
}

/// Supersampling is the only anti-aliasing this renderer has -- there is no
/// temporal reprojection to resolve from -- so a render scale above 1.0 has to
/// actually average the extra samples. It is easy to regress into a bilinear
/// tap, which picks two of the samples and throws the rest away, leaving the
/// staircase exactly where it was while costing four times the pixels.
#[test]
fn supersampling_resolves_edges_that_native_rendering_leaves_hard() {
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let render = |scale| {
        rt.block_on(cosmos_test_harness::jpeg::render_present_shader_to_frame(
            FrameRequest {
                width: 640,
                height: 360,
                preset: ScenePreset::FirstVoxel,
                render_scale: scale,
                ..FrameRequest::default()
            },
        ))
        .expect("render frame")
    };

    let (native_hard, native_soft) = edge_step_profile(&render(RenderScale::full()));
    let (super_hard, super_soft) = edge_step_profile(&render(RenderScale::new(RenderScale::MAX)));
    assert!(
        super_hard < native_hard,
        "supersampling left as many hard edge steps as native ({super_hard} vs {native_hard}): \
         the present pass is picking samples rather than averaging them"
    );
    assert!(
        super_soft > native_soft,
        "supersampling produced no extra partial-coverage pixels ({super_soft} vs {native_soft})"
    );
}

/// Spec 05's tier is a sampling budget, so it has to change the samples the
/// graph takes. The setting existed for the whole life of the project and
/// drove nothing -- a radio button that changed a saved value and no pixel --
/// which is a failure no golden image would ever catch, because both tiers
/// produced the identical frame.
#[test]
fn the_quality_tier_changes_the_frame_it_produces() {
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let render = |quality| {
        rt.block_on(cosmos_test_harness::jpeg::render_present_shader_to_frame(
            FrameRequest {
                quality,
                ..FrameRequest::default()
            },
        ))
        .expect("render frame")
    };

    let standard = render(QualityTier::STANDARD);
    let high = render(QualityTier::HIGH);
    assert_eq!(standard.rgb.len(), high.rgb.len());
    assert_ne!(
        standard.rgb, high.rgb,
        "both tiers rendered the same pixels, so the setting reaches nothing"
    );
}

/// Shadows used to be one ray toward the sun's centre, so every edge was a
/// hard 0/1 step. Sampling the disc gives partial visibility along the
/// penumbra -- values that are neither fully lit nor fully shadowed. Counting
/// them is the difference between a soft shadow and a binary one.
#[test]
fn soft_shadows_produce_a_penumbra_a_single_ray_cannot() {
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let render = |shadow_taps| {
        rt.block_on(cosmos_test_harness::jpeg::render_present_shader_to_frame(
            FrameRequest {
                quality: QualityTier {
                    shadow_taps,
                    ..QualityTier::HIGH
                },
                ..FrameRequest::default().with_low_sun()
            },
        ))
        .expect("render frame")
    };

    let single_ray = render(1);
    let disc_sampled = render(QualityTier::HIGH.shadow_taps);
    assert_ne!(
        single_ray.rgb, disc_sampled.rgb,
        "sampling the sun's disc produced the same frame as a single centre ray"
    );
}
