use std::path::Path;

use anyhow::Context;

use crate::headless_gpu::HeadlessGpu;
use crate::preset::ScenePreset;
use cosmos_core::behavior::BehaviorTreeRegistry;
use cosmos_core::biome::BiomeRegistry;
use cosmos_core::coord::WorldPos;
use cosmos_core::creature::CreatureRegistry;
use cosmos_core::poi::PoiRegistry;
use cosmos_planet::VegetationRegistry;
use cosmos_planet::{GameWorld, PlanetRegistry, SpawnArea};
use cosmos_render::{
    ChunkGpuManager, ChunkUpload, ComputePresenter, DEFAULT_CAMERA_FOV_DEGREES, PresentedRgbFrame,
    RenderScale, S64Builder, SCENE_HEADER_WORDS, build_material_palette, pack_scene_words,
};

/// Frames rendered before capture so eye adaptation reaches steady state.
/// The exposure pass moves 40% of the way to its target per frame when
/// brightening and 6% when darkening, so darkening is what sets this count.
const ADAPTATION_SETTLE_FRAMES: usize = 64;

/// The standing position above the topmost solid voxel in `column`.
fn camera_on_surface(world: &GameWorld, column: WorldPos) -> WorldPos {
    /// How far above and below the declared spawn to look for ground.
    const SEARCH_RANGE: i64 = 64;
    /// Eye clearance above the surface, in voxels.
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

pub async fn render_present_shader_to_frame(
    width: u32,
    height: u32,
    preset: ScenePreset,
    camera_fov_degrees: f32,
    render_scale: RenderScale,
) -> anyhow::Result<PresentedRgbFrame> {
    let gpu = HeadlessGpu::new().await?;

    let planets = PlanetRegistry::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../assets/planets.toml"
    )))
    .expect("parse planets.toml");
    let biomes = BiomeRegistry::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../assets/biomes.toml"
    )))
    .expect("parse biomes.toml");
    let vegetation = VegetationRegistry::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../assets/vegetation.toml"
    )))
    .expect("parse vegetation.toml");
    let pois = PoiRegistry::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../assets/pois.toml"
    )))
    .expect("parse pois.toml");
    let creatures = CreatureRegistry::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../assets/creatures.toml"
    )))
    .expect("parse creatures.toml");
    let behaviors = BehaviorTreeRegistry::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../assets/behavior_trees.toml"
    )))
    .expect("parse behavior_trees.toml");
    let materials = cosmos_core::material::MaterialRegistry::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../assets/materials.toml"
    )))
    .expect("parse materials.toml");
    let active_planet = planets.get_by_name("start").expect("start planet").clone();
    let mut world = GameWorld::new(planets, biomes, vegetation, pois, creatures, behaviors);
    world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 2));
    // Stand the camera on the ground rather than at the planet's declared
    // spawn altitude. That altitude is fixed while the terrain under it moves
    // with the noise, so depending on the seed it lands inside rock or well
    // above it — and a golden image of the inside of a rock proves nothing.
    let camera_origin = camera_on_surface(
        &world,
        active_planet.spawn_point.expect("start planet spawn point"),
    );

    // The scene must be packed by the same code the client uses. This harness
    // used to open-code a flat `[count, (x, y, z, offset, len).., payload]`
    // array, which the shader stopped understanding when the layout became
    // hash-indexed: it reads word 1 as the hash capacity, and word 1 here was
    // the first chunk's X coordinate. Every ray missed, so the golden images
    // that gate the whole renderer were pictures of an empty world.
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
    anyhow::ensure!(
        !chunk_gpu.is_empty() && scene_words.len() > SCENE_HEADER_WORDS,
        "golden-image scene is empty; the render would not be measuring anything"
    );

    let mut presenter = ComputePresenter::new(
        &gpu.device,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        width,
        height,
    );
    presenter.set_render_scale(&gpu.device, &gpu.queue, render_scale);
    presenter.set_frame_index(0);
    presenter.set_camera_origin(
        i32::try_from(camera_origin.x).expect("camera x overflowed i32"),
        i32::try_from(camera_origin.y).expect("camera y overflowed i32"),
        i32::try_from(camera_origin.z).expect("camera z overflowed i32"),
    );
    presenter.set_camera_angles(0.35, -0.18);
    presenter.set_camera_fov_degrees(camera_fov_degrees);
    presenter.upload_scene_words(&gpu.device, &gpu.queue, &scene_words);
    // Without this every material shades with an all-zero palette entry, so the
    // whole world is pure black and the only thing left in frame is
    // atmospheric haze. Nothing uploaded it before, in the harness or the
    // client.
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &build_material_palette(&materials));

    // Eye adaptation is temporal: the exposure buffer lerps toward the target
    // by a fraction each frame. A single-frame capture is therefore a picture
    // of a transient, and its brightness depends on how far one lerp happens to
    // get — useless as a regression baseline. Settle first, then capture.
    for _ in 0..ADAPTATION_SETTLE_FRAMES {
        let _ = presenter.render_to_rgb(&gpu.device, &gpu.queue, preset.as_u32());
    }
    Ok(presenter.render_to_rgb(&gpu.device, &gpu.queue, preset.as_u32()))
}

pub async fn render_present_shader_to_jpeg(
    out_path: impl AsRef<Path>,
    width: u32,
    height: u32,
    preset: ScenePreset,
) -> anyhow::Result<()> {
    let frame = render_present_shader_to_frame(
        width,
        height,
        preset,
        DEFAULT_CAMERA_FOV_DEGREES,
        RenderScale::full(),
    )
    .await?;
    write_rgb_jpeg(out_path, &frame)
}

/// Write a presented frame out as a JPEG.
pub fn write_rgb_jpeg(out_path: impl AsRef<Path>, frame: &PresentedRgbFrame) -> anyhow::Result<()> {
    let file = std::fs::File::create(out_path.as_ref()).context("create jpeg file")?;
    let mut encoder = image::codecs::jpeg::JpegEncoder::new(file);
    encoder
        .encode(
            &frame.rgb,
            frame.width,
            frame.height,
            image::ColorType::Rgb8.into(),
        )
        .context("encode jpeg")?;
    Ok(())
}
