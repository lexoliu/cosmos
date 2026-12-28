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
    QualityTier, RenderScale, S64Builder, SCENE_HEADER_WORDS, build_material_palette,
    pack_scene_words,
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

/// What to render.
///
/// These arrived as five positional parameters, which is a shape that invites
/// a caller to transpose two of them silently -- `width` and `height` are both
/// `u32`, and a golden test that renders 360x640 fails in a way that looks
/// like a rendering bug. Named fields, and a `Default` that is the golden
/// baseline, so a test states only what it is varying.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameRequest {
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Scene preset to render.
    pub preset: ScenePreset,
    /// Vertical camera field of view in degrees.
    pub camera_fov_degrees: f32,
    /// Internal render resolution scale factor.
    pub render_scale: RenderScale,
    /// Compute renderer quality tier.
    pub quality: QualityTier,
    /// Where the sun is. Worth varying: with the sun high over a small loaded
    /// region almost nothing is in shadow, so a frame rendered that way cannot
    /// tell a soft shadow from a hard one.
    pub sun_direction: [f32; 3],
}

impl Default for FrameRequest {
    fn default() -> Self {
        Self {
            width: 640,
            height: 360,
            preset: ScenePreset::FirstVoxel,
            camera_fov_degrees: DEFAULT_CAMERA_FOV_DEGREES,
            render_scale: RenderScale::full(),
            quality: QualityTier::default(),
            sun_direction: [0.45, 0.80, 0.35],
        }
    }
}

impl FrameRequest {
    /// The sun low over the horizon, so terrain throws shadows long enough to
    /// land inside the loaded region instead of running off the edge of it.
    #[must_use]
    pub const fn with_low_sun(self) -> Self {
        Self {
            sun_direction: [0.82, 0.16, 0.55],
            ..self
        }
    }
}

/// Renders a headless scene frame using the compute presenter.
///
/// # Errors
///
/// Returns an error if GPU initialization fails or the generated scene is empty.
///
/// # Panics
///
/// Panics if embedded `assets/*.toml` files fail to parse, no start planet
/// spawn point is present, no ground is near spawn, or the spawn coordinate
/// overflows `i32`.
pub async fn render_present_shader_to_frame(
    request: FrameRequest,
) -> anyhow::Result<PresentedRgbFrame> {
    let FrameRequest {
        width,
        height,
        preset,
        camera_fov_degrees,
        render_scale,
        quality,
        sun_direction,
    } = request;
    let gpu = HeadlessGpu::new().await?;

    let materials = cosmos_core::material::MaterialRegistry::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../assets/materials.toml"
    )))
    .expect("parse materials.toml");
    let planets = PlanetRegistry::from_toml_str(
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )),
        &materials,
    )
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
    presenter.set_render_scale(&gpu.device, render_scale);
    presenter.set_quality(quality);
    presenter.set_frame_index(0);
    presenter.set_camera_origin(
        i32::try_from(camera_origin.x).expect("camera x overflowed i32"),
        i32::try_from(camera_origin.y).expect("camera y overflowed i32"),
        i32::try_from(camera_origin.z).expect("camera z overflowed i32"),
    );
    presenter.set_camera_angles(0.35, -0.18);
    presenter.set_sun_direction(sun_direction[0], sun_direction[1], sun_direction[2]);
    presenter.set_camera_fov_degrees(camera_fov_degrees);
    presenter.upload_scene_words(&gpu.device, &gpu.queue, &scene_words);
    // Without this every material shades with an all-zero palette entry, so the
    // whole world is pure black and the only thing left in frame is
    // atmospheric haze. Nothing uploaded it before, in the harness or the
    // client.
    presenter.upload_material_palette(&gpu.device, &gpu.queue, &build_material_palette(&materials));

    settle_exposure(&gpu, &mut presenter, preset.as_u32());
    Ok(presenter.render_to_rgb(&gpu.device, &gpu.queue, preset.as_u32()))
}

fn settle_exposure(gpu: &HeadlessGpu, presenter: &mut ComputePresenter, preset: u32) {
    for _ in 0..ADAPTATION_SETTLE_FRAMES {
        // Submit each frame so the next uniform update follows its consumer.
        // Only the final image needs a copy and a CPU wait.
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("settle exposure"),
            });
        presenter.encode_compute_only(&gpu.device, &gpu.queue, &mut encoder, preset);
        gpu.queue.submit([encoder.finish()]);
    }
}

/// Renders the default [`FrameRequest`] for `preset` and writes a JPEG to `out_path`.
///
/// # Errors
///
/// Returns an error if GPU rendering or JPEG encoding fails.
pub async fn render_present_shader_to_jpeg(
    out_path: impl AsRef<Path>,
    width: u32,
    height: u32,
    preset: ScenePreset,
) -> anyhow::Result<()> {
    let frame = render_present_shader_to_frame(FrameRequest {
        width,
        height,
        preset,
        ..FrameRequest::default()
    })
    .await?;
    write_rgb_jpeg(out_path, &frame)
}

/// Write a presented frame out as a JPEG.
///
/// # Errors
///
/// Returns an error if creating the output file or encoding the JPEG fails.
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
