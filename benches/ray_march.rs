//! Criterion benchmarks for headless single-frame ray-march presentation.

use cosmos_core::behavior::BehaviorTreeRegistry;
use cosmos_core::biome::BiomeRegistry;
use cosmos_core::coord::WorldPos;
use cosmos_core::creature::CreatureRegistry;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::poi::PoiRegistry;
use cosmos_planet::VegetationRegistry;
use cosmos_planet::{GameWorld, PlanetRegistry, SpawnArea};
use cosmos_render::{
    ChunkGpuManager, ChunkUpload, ComputePresenter, DEFAULT_CAMERA_FOV_DEGREES, RenderScale,
    S64Builder, SCENE_HEADER_WORDS, build_material_palette, pack_scene_words,
};
use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;

/// Locate the standing eye position above the topmost solid voxel in `column`
/// so the benchmark camera never spawns underground inside terrain.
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

struct RenderBenchmarkContext {
    gpu: cosmos_test_harness::headless_gpu::HeadlessGpu,
    presenter: ComputePresenter,
    preset: u32,
}

impl RenderBenchmarkContext {
    fn new() -> Self {
        let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
        runtime.block_on(async move {
            let gpu = cosmos_test_harness::headless_gpu::HeadlessGpu::new()
                .await
                .expect("create headless gpu");

            let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/materials.toml"
            )))
            .expect("parse materials.toml");
            let planets = PlanetRegistry::from_toml_str(
                include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/planets.toml")),
                &materials,
            )
            .expect("parse planets.toml");
            let biomes = BiomeRegistry::from_toml_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/biomes.toml"
            )))
            .expect("parse biomes.toml");
            let vegetation = VegetationRegistry::from_toml_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/vegetation.toml"
            )))
            .expect("parse vegetation.toml");
            let pois = PoiRegistry::from_toml_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/pois.toml"
            )))
            .expect("parse pois.toml");
            let creatures = CreatureRegistry::from_toml_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/creatures.toml"
            )))
            .expect("parse creatures.toml");
            let behaviors = BehaviorTreeRegistry::from_toml_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/behavior_trees.toml"
            )))
            .expect("parse behavior_trees.toml");
            let active_planet = planets.get_by_name("start").expect("start planet").clone();
            let mut world = GameWorld::new(planets, biomes, vegetation, pois, creatures, behaviors);
            world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 2));
            let spawn = active_planet.spawn_point.expect("start planet spawn point");
            let camera_origin = camera_on_surface(&world, spawn);

            // Must go through the real packer: the shader reads a hash-indexed
            // layout, and an open-coded copy here silently benchmarked an
            // unreadable scene (every ray missed) rather than the voxel world.
            let mut builder = S64Builder::new();
            let mut chunk_gpu = ChunkGpuManager::new();
            chunk_gpu.apply_uploads(world.voxels().iter_chunks().map(|(coord, chunk)| {
                ChunkUpload {
                    coord: *coord,
                    s64_data: builder.build_for_chunk_material(&chunk.material).data,
                }
            }));
            let scene_words = pack_scene_words(&chunk_gpu);
            assert!(
                !chunk_gpu.is_empty() && scene_words.len() > SCENE_HEADER_WORDS,
                "ray-march benchmark needs a populated scene to be meaningful"
            );

            let mut presenter =
                ComputePresenter::new(&gpu.device, wgpu::TextureFormat::Bgra8UnormSrgb, 640, 360);
            presenter.set_render_scale(&gpu.device, RenderScale::full());
            presenter.set_frame_index(0);
            presenter.set_camera_origin(
                i32::try_from(camera_origin.x).expect("camera x overflowed i32"),
                i32::try_from(camera_origin.y).expect("camera y overflowed i32"),
                i32::try_from(camera_origin.z).expect("camera z overflowed i32"),
            );
            presenter.set_camera_angles(0.35, -0.18);
            presenter.set_camera_fov_degrees(DEFAULT_CAMERA_FOV_DEGREES);
            presenter.upload_scene_words(&gpu.device, &gpu.queue, &scene_words);
            presenter.upload_material_palette(
                &gpu.device,
                &gpu.queue,
                &build_material_palette(&materials),
            );

            let preset = cosmos_test_harness::preset::ScenePreset::FirstVoxel.as_u32();
            // Confirm the benchmark view sees lit voxel terrain rather than underground rock or a zero palette.
            let warmup = presenter.render_to_linear_hdr(&gpu.device, &gpu.queue, preset);
            assert!(
                warmup.all_finite() && warmup.mean_luminance() > 0.05,
                "ray-march benchmark camera must observe lit voxel terrain (mean_luma={})",
                warmup.mean_luminance()
            );

            Self {
                gpu,
                presenter,
                preset,
            }
        })
    }
}

fn bench_ray_march(c: &mut Criterion) {
    let mut group = c.benchmark_group("ray_march");
    let mut context = RenderBenchmarkContext::new();
    group.bench_function("present_first_voxel_rgb_640x360", |b| {
        b.iter(|| {
            black_box(context.presenter.render_to_rgb(
                &context.gpu.device,
                &context.gpu.queue,
                context.preset,
            ));
        });
    });
    group.finish();
}

criterion_group!(benches, bench_ray_march);
criterion_main!(benches);
