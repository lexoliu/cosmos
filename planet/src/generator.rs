use cosmos_core::coord::{ChunkCoord, LocalPos};
use cosmos_voxel::ChunkData;
use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};

use crate::planet::{CaveParams, NoiseParams, PlanetDef};

pub fn generate_chunk(planet: &PlanetDef, coord: ChunkCoord) -> ChunkData {
    let mut chunk = ChunkData::new(coord);
    let terrain_noise = build_noise(planet.seed, planet.noise_params);
    let cave_noise = build_cave_noise(planet.seed.wrapping_add(17), planet.cave_params);

    for index in 0..cosmos_core::coord::CHUNK_VOLUME {
        let local = LocalPos::from_index(index);
        let world = coord.to_world_pos(local);

        let dx = world.x - planet.center.x;
        let dy = world.y - planet.center.y;
        let dz = world.z - planet.center.z;
        let dist2 = dx * dx + dy * dy + dz * dz;
        let dist = (dist2 as f64).sqrt();
        let radius = planet.radius as f64;
        let height_offset = f64::from(terrain_noise.get_noise_3d(
            world.x as f32,
            world.y as f32,
            world.z as f32,
        )) * f64::from(planet.noise_params.amplitude);
        let surface_radius = radius + height_offset;
        let subsurface_radius = (surface_radius - 5.0).max(0.0);
        let core_radius = radius * 0.3;
        let depth_below_surface = (surface_radius - dist).floor() as i64;
        let cave_value = cave_noise.get_noise_3d(world.x as f32, world.y as f32, world.z as f32);
        let carve_cave = depth_below_surface >= planet.cave_params.min_depth
            && depth_below_surface <= planet.cave_params.max_depth
            && cave_value >= planet.cave_params.threshold;

        let material = if carve_cave {
            0
        } else if dist <= core_radius {
            planet.core_material
        } else if dist <= subsurface_radius {
            planet.subsurface_material
        } else if dist <= surface_radius {
            planet.surface_material
        } else if let Some(sea_level) = planet.sea_level {
            if world.y <= sea_level && dist <= radius + 12.0 {
                planet.sea_material
            } else {
                0
            }
        } else {
            0
        };

        if material != 0 {
            let mut voxel = chunk.get(local);
            voxel.material = material;
            chunk.set(local, voxel);
        }
    }

    chunk
}

fn build_noise(seed: u64, params: NoiseParams) -> FastNoiseLite {
    let mut noise = FastNoiseLite::with_seed(i32::try_from(seed).unwrap_or(i32::MAX));
    noise.set_noise_type(Some(NoiseType::OpenSimplex2));
    noise.set_frequency(Some(params.frequency));
    noise.set_fractal_type(Some(FractalType::FBm));
    noise.set_fractal_octaves(Some(i32::from(params.octaves)));
    noise.set_fractal_lacunarity(Some(params.lacunarity));
    noise.set_fractal_gain(Some(params.gain));
    noise
}

fn build_cave_noise(seed: u64, params: CaveParams) -> FastNoiseLite {
    let mut noise = FastNoiseLite::with_seed(i32::try_from(seed).unwrap_or(i32::MAX));
    noise.set_noise_type(Some(NoiseType::Cellular));
    noise.set_frequency(Some(params.frequency));
    noise.set_domain_warp_amp(Some(params.warp_amplitude));
    noise
}

pub fn generate_chunks<'a>(
    planet: &'a PlanetDef,
    coords: impl IntoIterator<Item = ChunkCoord> + 'a,
) -> impl Iterator<Item = ChunkData> + 'a {
    coords
        .into_iter()
        .map(move |coord| generate_chunk(planet, coord))
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::ChunkCoord;

    use crate::{PlanetRegistry, generate_chunk, generate_chunks};

    #[test]
    fn generation_is_deterministic_for_same_chunk() {
        let registry = PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("parse planets.toml");
        let planet = registry.get_by_name("start").expect("start planet");
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let a = generate_chunk(planet, coord);
        let b = generate_chunk(planet, coord);
        assert_eq!(a, b);
    }

    #[test]
    fn batch_generation_count_matches_input() {
        let registry = PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("parse planets.toml");
        let planet = registry.get_by_name("start").expect("start planet");
        let coords = vec![
            ChunkCoord { x: 0, y: 0, z: 0 },
            ChunkCoord { x: 1, y: 0, z: 0 },
            ChunkCoord { x: 0, y: 1, z: 0 },
        ];
        let generated = generate_chunks(planet, coords).collect::<Vec<_>>();
        assert_eq!(generated.len(), 3);
    }

    #[test]
    fn neighboring_chunks_are_not_identical_after_noise() {
        let registry = PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("parse planets.toml");
        let planet = registry.get_by_name("start").expect("start planet");
        let a = generate_chunk(planet, ChunkCoord { x: 0, y: 7, z: 0 });
        let b = generate_chunk(planet, ChunkCoord { x: 1, y: 7, z: 0 });
        assert_ne!(a.material[..], b.material[..]);
    }

    #[test]
    fn cave_generation_carves_air_below_surface() {
        let registry = PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("parse planets.toml");
        let planet = registry.get_by_name("start").expect("start planet");
        let mut carved_air = 0usize;
        for y in -2..=6 {
            for z in -2..=2 {
                for x in -2..=2 {
                    let chunk = generate_chunk(planet, ChunkCoord { x, y, z });
                    carved_air += chunk.material.iter().filter(|&&material| material == 0).count();
                }
            }
        }
        assert!(carved_air > 0, "expected underground caves to carve air pockets");
    }
}
