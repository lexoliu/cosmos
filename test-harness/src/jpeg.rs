use std::path::Path;

use anyhow::Context;

use crate::headless_gpu::HeadlessGpu;
use crate::preset::ScenePreset;
use cosmos_core::behavior::BehaviorTreeRegistry;
use cosmos_core::biome::BiomeRegistry;
use cosmos_core::creature::CreatureRegistry;
use cosmos_core::poi::PoiRegistry;
use cosmos_planet::VegetationRegistry;
use cosmos_planet::{GameWorld, PlanetRegistry};
use cosmos_render::{ComputePresenter, S64Builder};

fn align_to(value: u32, alignment: u32) -> u32 {
    let rem = value % alignment;
    if rem == 0 {
        value
    } else {
        value + (alignment - rem)
    }
}

pub async fn render_present_shader_to_jpeg(
    out_path: impl AsRef<Path>,
    width: u32,
    height: u32,
    preset: ScenePreset,
) -> anyhow::Result<()> {
    let gpu = HeadlessGpu::new().await?;
    let bytes_per_row = align_to(width * 4, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let out_size = u64::from(bytes_per_row) * u64::from(height);

    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("present readback"),
        size: out_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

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
    let active_planet = planets.get_by_name("start").expect("start planet").clone();
    let mut world = GameWorld::new(planets, biomes, vegetation, pois, creatures, behaviors);
    world.prewarm_spawn_area(&active_planet, 1);
    let camera_origin = active_planet.spawn_point.expect("start planet spawn point");

    let mut builder = S64Builder::new();
    let mut payload = Vec::new();
    let chunks = world.voxels().iter_chunks().collect::<Vec<_>>();
    let mut scene_words = Vec::with_capacity(1 + chunks.len() * 5 + chunks.len() * 1024);
    scene_words.push(u32::try_from(chunks.len()).expect("chunk count overflowed u32"));
    for (coord, chunk) in chunks {
        let s64 = builder.build_for_chunk_material(&chunk.material);
        scene_words.push(coord.x as u32);
        scene_words.push(coord.y as u32);
        scene_words.push(coord.z as u32);
        scene_words.push(u32::try_from(payload.len()).expect("payload offset overflowed u32"));
        scene_words.push(u32::try_from(s64.data.len() * 2).expect("payload length overflowed u32"));
        for word in s64.data.iter() {
            payload.push(*word as u32);
            payload.push((word >> 32) as u32);
        }
    }
    scene_words.extend(payload);

    let mut presenter = ComputePresenter::new(
        &gpu.device,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        width,
        height,
    );
    presenter.set_overlay_state(0, 0, 1);
    presenter.set_camera_origin(
        i32::try_from(camera_origin.x).expect("camera x overflowed i32"),
        i32::try_from(camera_origin.y).expect("camera y overflowed i32"),
        i32::try_from(camera_origin.z).expect("camera z overflowed i32"),
    );
    presenter.set_camera_angles(0.35, -0.18);
    presenter.upload_scene_words(&gpu.device, &gpu.queue, &scene_words);

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("present test encoder"),
        });
    presenter.encode_compute_only(&gpu.device, &gpu.queue, &mut encoder, preset.as_u32());
    encoder.copy_buffer_to_buffer(&presenter.out, 0, &readback, 0, out_size);
    gpu.queue.submit(Some(encoder.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = tokio::sync::oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    gpu.device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    })?;
    rx.await.context("map_async dropped")??;

    let data = slice.get_mapped_range();
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        let row_start = (y * bytes_per_row) as usize;
        let row = &data[row_start..row_start + (width * 4) as usize];
        for px in row.chunks_exact(4) {
            let b = px[0];
            let g = px[1];
            let r = px[2];
            rgb.extend_from_slice(&[r, g, b]);
        }
    }

    drop(data);
    readback.unmap();

    let file = std::fs::File::create(out_path.as_ref()).context("create jpeg file")?;
    let mut encoder = image::codecs::jpeg::JpegEncoder::new(file);
    encoder
        .encode(&rgb, width, height, image::ColorType::Rgb8.into())
        .context("encode jpeg")?;
    Ok(())
}
