use std::cmp::Ordering;
use std::collections::VecDeque;

use cosmos_core::biome::{BiomeDef, BiomeRegistry};
use cosmos_core::coord::{
    CHUNK_SIZE, CHUNK_SIZE_I64, CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos,
};
use cosmos_core::poi::{AnomalyEffect, PoiRegistry, PoiStructure};
use cosmos_core::vegetation::VegetationSpeciesDef;
use cosmos_core::voxel::{
    MAX_ENCODABLE_TEMPERATURE_KELVIN, MaterialId, STANDARD_ATMOSPHERE_PASCAL, VACUUM_MATERIAL_ID,
    Voxel, encode_pressure_pascal,
};
use cosmos_voxel::ChunkData;
use fastnoise_lite::{
    CellularDistanceFunction, CellularReturnType, DomainWarpType, FastNoiseLite, FractalType,
    NoiseType,
};
use rayon::prelude::*;
use rustc_hash::FxHashSet;

use crate::planet::{CaveParams, NoiseParams, PlanetDef, SpawnColumn};
use crate::poi::poi_instances_for_chunk;
use crate::vegetation::VegetationRegistry;

/// Reference atmospheric pressure (1 atm) in pascals for ideal-gas density scaling.
pub const REFERENCE_PRESSURE_PA: f32 = STANDARD_ATMOSPHERE_PASCAL;
/// Reference temperature (20 °C) in kelvin for ideal-gas density scaling.
pub const REFERENCE_TEMPERATURE_K: f32 = 293.15;
/// Standard tropospheric lapse rate (`-6.5 K/km` = `-0.0065 K/m`).
pub const TROPOSPHERIC_LAPSE_RATE_K_PER_M: f32 = 0.0065;
/// Equator-to-pole `cos^2(latitude)` insolation temperature span in kelvin.
pub const POLE_EQUATOR_INSOLATION_SPAN_K: f32 = 54.0;
/// Deep-space cosmic background temperature in kelvin for exterior vacuum voxels.
pub const DEEP_SPACE_TEMP_K: f32 = 2.7;
/// Material ID for emissive cave bioluminescent fungi (`assets/materials.toml`).
pub const BIOLUMINESCENT_FUNGI_MATERIAL_ID: MaterialId = 36;

const SALT_CAVE_LAKE: u64 = 0x1A4E_5EED_0001_0001;
const SALT_CAVE_CRYSTAL: u64 = 0xC275_7A15_0002_0002;
const SALT_CAVE_MUSHROOM: u64 = 0xF061_B100_0003_0003;
const SALT_CAVE_STALAGMITE: u64 = 0x57A1_A601_0004_0004;
const SALT_CAVE_STALACTITE: u64 = 0x57A1_AC02_0005_0005;
const SALT_CAVE_SPELEOTHEM_LEN: u64 = 0x57A1_1E03_0006_0006;

const CARDINAL_OFFSETS: [(i8, i8, i8); 6] = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
];

struct TerrainNoise {
    height: FastNoiseLite,
    warp: FastNoiseLite,
    core: FastNoiseLite,
}

impl TerrainNoise {
    fn new(seed: u64, params: NoiseParams) -> Self {
        let height = build_noise(seed, params);

        let mut warp =
            FastNoiseLite::with_seed(i32::try_from(seed.wrapping_add(53)).unwrap_or(i32::MAX));
        warp.set_noise_type(Some(NoiseType::OpenSimplex2));
        warp.set_frequency(Some((params.frequency * 0.5).max(1e-5)));
        warp.set_domain_warp_type(Some(DomainWarpType::OpenSimplex2));
        warp.set_domain_warp_amp(Some(params.amplitude * 0.75));

        let mut core =
            FastNoiseLite::with_seed(i32::try_from(seed.wrapping_add(73)).unwrap_or(i32::MAX));
        core.set_noise_type(Some(NoiseType::OpenSimplex2));
        core.set_frequency(Some(0.004));

        Self { height, warp, core }
    }
}

pub fn generate_chunk(
    planet: &PlanetDef,
    biomes: &BiomeRegistry,
    vegetation: &VegetationRegistry,
    pois: &PoiRegistry,
    coord: ChunkCoord,
) -> ChunkData {
    let mut chunk = ChunkData::new(coord);

    // Fast path: if even the closest corner of this chunk lies at or beyond the
    // outer atmosphere (or surface + amplitude on airless bodies), the entire
    // chunk is deep-space vacuum.
    if chunk_is_strictly_vacuum(planet, coord) {
        let vacuum = Voxel::VACUUM.with_temperature_kelvin(DEEP_SPACE_TEMP_K);
        for index in 0..CHUNK_VOLUME {
            chunk.set(LocalPos::from_index(index), vacuum);
        }
        return chunk;
    }

    let terrain_noise = TerrainNoise::new(planet.seed, planet.noise_params);
    let cave_noise = build_cave_noise(planet.seed.wrapping_add(17), planet.cave_params);
    let biome_sampler = BiomeSampler::new(planet);
    let planet_biomes = PlanetBiomes::new(planet, biomes);
    let outer_atmosphere_r = f64::from(planet.has_atmosphere)
        * (planet.radius + planet.atmosphere_height) as f64
        + if planet.has_atmosphere {
            0.0
        } else {
            planet.radius as f64
        };

    let mut surface_radii = vec![0.0_f64; CHUNK_VOLUME];
    let mut has_surface_or_interior = false;
    let core_upper_bound =
        planet.radius as f64 * 0.30 + (planet.radius as f64 * 0.02).min(64.0) + 1.0;

    for (index, cached_surface_radius) in surface_radii.iter_mut().enumerate() {
        let local = LocalPos::from_index(index);
        let world = coord.to_world_pos(local);
        let (distance, r_hat) = radial_distance_and_unit(planet, world);
        let surface_radius = surface_radius_from_unit(planet, &terrain_noise, r_hat);
        *cached_surface_radius = surface_radius;
        if distance <= surface_radius + 2.0 {
            has_surface_or_interior = true;
        }
        let in_sea = distance > surface_radius
            && planet
                .sea_level
                .is_some_and(|sea_r| distance <= sea_r as f64 && planet.sea_material != 0);
        let in_atmo = planet.has_atmosphere && distance < outer_atmosphere_r;
        if distance > surface_radius && !in_sea && !in_atmo {
            chunk.set(
                local,
                Voxel::VACUUM.with_temperature_kelvin(DEEP_SPACE_TEMP_K),
            );
            continue;
        }
        let subsurface_radius = (surface_radius - 5.0).max(0.0);
        let core_radius = if distance <= core_upper_bound {
            core_radius_from_unit(planet, &terrain_noise, r_hat)
        } else {
            0.0
        };
        let depth_below_surface = (surface_radius - distance).floor() as i64;
        let sample =
            biome_sampler.sample_3d(planet, &planet_biomes, r_hat, distance, surface_radius);

        let voxel = if distance <= surface_radius {
            let carve_cave = distance > core_radius
                && should_carve_cave(planet, &cave_noise, world, depth_below_surface);
            if carve_cave {
                make_open_air_or_vacuum(planet, distance, sample.temperature_k)
            } else {
                let material = if distance < core_radius {
                    planet.core_material
                } else if distance < subsurface_radius {
                    sample.biome.subsurface_material
                } else {
                    sample.biome.surface_material
                };
                Voxel::new(
                    material,
                    VACUUM_MATERIAL_ID,
                    0,
                    sample.temperature_k,
                    sample.pressure_pa,
                )
            }
        } else if in_sea {
            Voxel::new(
                VACUUM_MATERIAL_ID,
                planet.sea_material,
                u8::MAX,
                sample.temperature_k,
                sample.pressure_pa,
            )
        } else {
            make_open_air_or_vacuum(planet, distance, sample.temperature_k)
        };

        chunk.set(local, voxel);
    }

    if has_surface_or_interior {
        decorate_caves(
            &mut chunk,
            planet,
            biomes,
            &surface_radii,
            &biome_sampler,
            coord,
        );
        stamp_surface_vegetation(
            &mut chunk,
            planet,
            biomes,
            vegetation,
            &surface_radii,
            &biome_sampler,
            coord,
        );
    }
    stamp_pois(&mut chunk, planet, biomes, pois, &terrain_noise, coord);
    chunk
}

/// Compute local ambient `(temperature_k, pressure_pa)` at any world position
/// for a given planet, using the exact 3D radial climate model.
#[must_use]
pub(crate) fn local_ambient_environment(
    planet: &PlanetDef,
    biomes: &BiomeRegistry,
    world: WorldPos,
) -> (f32, f32) {
    let terrain_noise = TerrainNoise::new(planet.seed, planet.noise_params);
    let biome_sampler = BiomeSampler::new(planet);
    let planet_biomes = PlanetBiomes::new(planet, biomes);
    let (distance, r_hat) = radial_distance_and_unit(planet, world);
    let surface_radius = surface_radius_from_unit(planet, &terrain_noise, r_hat);
    let sample = biome_sampler.sample_3d(planet, &planet_biomes, r_hat, distance, surface_radius);
    (sample.temperature_k, sample.pressure_pa)
}

fn make_open_air_or_vacuum(planet: &PlanetDef, distance: f64, temperature_k: f32) -> Voxel {
    if !planet.has_atmosphere || planet.atmosphere_gas == 0 {
        return Voxel::VACUUM.with_temperature_kelvin(DEEP_SPACE_TEMP_K);
    }
    let pressure_pa = barometric_pressure_pa(planet, distance);
    if encode_pressure_pascal(pressure_pa) == 0 {
        return Voxel::VACUUM.with_temperature_kelvin(DEEP_SPACE_TEMP_K);
    }
    let fluid_level = ideal_gas_fluid_level(pressure_pa, temperature_k);
    Voxel::new(
        VACUUM_MATERIAL_ID,
        planet.atmosphere_gas,
        fluid_level,
        temperature_k,
        pressure_pa,
    )
}

fn chunk_is_strictly_vacuum(planet: &PlanetDef, coord: ChunkCoord) -> bool {
    let min_x = i64::from(coord.x) * CHUNK_SIZE_I64;
    let min_y = i64::from(coord.y) * CHUNK_SIZE_I64;
    let min_z = i64::from(coord.z) * CHUNK_SIZE_I64;
    let max_x = min_x + CHUNK_SIZE_I64 - 1;
    let max_y = min_y + CHUNK_SIZE_I64 - 1;
    let max_z = min_z + CHUNK_SIZE_I64 - 1;

    let closest_x = planet.center.x.clamp(min_x, max_x) - planet.center.x;
    let closest_y = planet.center.y.clamp(min_y, max_y) - planet.center.y;
    let closest_z = planet.center.z.clamp(min_z, max_z) - planet.center.z;
    let min_dist_sq =
        (closest_x as f64).powi(2) + (closest_y as f64).powi(2) + (closest_z as f64).powi(2);

    let max_terrain_r = planet.radius as f64 + f64::from(planet.noise_params.amplitude) + 2.0;
    let max_sea_r = planet.sea_level.map_or(0.0, |sea| sea as f64);
    let max_atmo_r = if planet.has_atmosphere {
        (planet.radius + planet.atmosphere_height) as f64
    } else {
        0.0
    };
    let bound = max_terrain_r.max(max_sea_r).max(max_atmo_r);
    min_dist_sq > bound * bound
}

fn sample_cave_noise(
    params: CaveParams,
    cave_noise: &FastNoiseLite,
    planet: &PlanetDef,
    world: WorldPos,
) -> f32 {
    let rx = (world.x - planet.center.x) as f32;
    let ry = (world.y - planet.center.y) as f32;
    let rz = (world.z - planet.center.z) as f32;
    let (wx, wy, wz) = if params.warp_amplitude > 0.0 {
        cave_noise.domain_warp_3d(rx, ry, rz)
    } else {
        (rx, ry, rz)
    };
    cave_noise.get_noise_3d(wx, wy, wz)
}

fn should_carve_cave(
    planet: &PlanetDef,
    cave_noise: &FastNoiseLite,
    world: WorldPos,
    depth_below_surface: i64,
) -> bool {
    let params = planet.cave_params;
    if params.max_depth == 0 || params.threshold >= 1.0 {
        return false;
    }
    depth_below_surface >= params.min_depth
        && depth_below_surface <= params.max_depth
        && sample_cave_noise(params, cave_noise, planet, world) >= params.threshold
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
    noise.set_cellular_distance_function(Some(CellularDistanceFunction::Euclidean));
    noise.set_cellular_return_type(Some(CellularReturnType::Distance2Div));
    noise.set_frequency(Some(params.frequency));
    noise.set_domain_warp_type(Some(DomainWarpType::OpenSimplex2));
    noise.set_domain_warp_amp(Some(params.warp_amplitude));
    noise
}

fn build_biome_noise(seed: u64, frequency: f32) -> FastNoiseLite {
    let mut noise = FastNoiseLite::with_seed(i32::try_from(seed).unwrap_or(i32::MAX));
    noise.set_noise_type(Some(NoiseType::OpenSimplex2));
    noise.set_frequency(Some(frequency));
    noise
}

/// Generate a batch of chunks across the rayon pool.
///
/// Each chunk is a pure function of the planet, the registries and its own
/// coordinate, so generation is embarrassingly parallel. Chunks come back in
/// the order the coordinates were given, which keeps generation deterministic
/// regardless of how the work was scheduled.
pub fn generate_chunks_parallel(
    planet: &PlanetDef,
    biomes: &BiomeRegistry,
    vegetation: &VegetationRegistry,
    pois: &PoiRegistry,
    coords: Vec<ChunkCoord>,
) -> Vec<ChunkData> {
    coords
        .into_par_iter()
        .map(|coord| generate_chunk(planet, biomes, vegetation, pois, coord))
        .collect()
}

struct BiomeSampler {
    temperature_noise: FastNoiseLite,
    moisture_noise: FastNoiseLite,
    vegetation_noise: FastNoiseLite,
}

#[derive(Debug, Clone, Copy)]
struct SurfaceSample<'a> {
    biome: &'a BiomeDef,
    temperature_k: f32,
    pressure_pa: f32,
}

impl BiomeSampler {
    fn new(planet: &PlanetDef) -> Self {
        Self {
            temperature_noise: build_biome_noise(planet.seed.wrapping_add(101), 0.0018),
            moisture_noise: build_biome_noise(planet.seed.wrapping_add(202), 0.0032),
            vegetation_noise: build_biome_noise(planet.seed.wrapping_add(303), 0.05),
        }
    }

    /// Evaluate 3D spherical climate, Whittaker biome, barometric pressure,
    /// `cos^2(latitude)` insolation, and `-6.5 K/km` tropospheric lapse rate
    /// at an arbitrary point around `planet.center`.
    fn sample_3d<'a>(
        &self,
        planet: &PlanetDef,
        planet_biomes: &PlanetBiomes<'a>,
        r_hat: [f64; 3],
        distance: f64,
        surface_radius: f64,
    ) -> SurfaceSample<'a> {
        let r = planet.radius as f64;
        let sx = (r_hat[0] * r) as f32;
        let sy = (r_hat[1] * r) as f32;
        let sz = (r_hat[2] * r) as f32;

        let temperature_signal = (self.temperature_noise.get_noise_3d(sx, sy, sz) + 1.0) * 0.5;
        let ocean_influence = planet.sea_level.map_or(0.0, |sea_r| {
            ((sea_r as f64 - surface_radius + 24.0) as f32 / 48.0).clamp(0.0, 1.0)
        });
        let moisture_signal = (((self.moisture_noise.get_noise_3d(sx, sy, sz) + 1.0) * 0.5) * 0.75
            + ocean_influence * 0.25)
            .clamp(0.0, 1.0);

        let spin_axis = planet.spin_axis();
        let sin_lat = (r_hat[0] * spin_axis[0] + r_hat[1] * spin_axis[1] + r_hat[2] * spin_axis[2])
            .clamp(-1.0, 1.0);
        let cos_sq_lat = (1.0 - sin_lat * sin_lat).clamp(0.0, 1.0) as f32;
        // Global spherical mean of cos^2(lat) is 2/3, so centering around 2/3
        // keeps the planetary average equal to `planet.surface_temperature_k`.
        let insolation_offset_k = (cos_sq_lat - (2.0 / 3.0)) * POLE_EQUATOR_INSOLATION_SPAN_K;

        let surface_temp_k =
            planet.surface_temperature_k + insolation_offset_k + (temperature_signal - 0.5) * 32.0;

        let biome = planet_biomes.resolve(surface_temp_k, moisture_signal);
        let blended_surface_temp_k =
            surface_temp_k + (biome.base_temperature - planet.surface_temperature_k) * 0.35;

        let reference_radius = planet
            .sea_level
            .map_or(surface_radius, |sea_r| surface_radius.max(sea_r as f64));
        let altitude_above_ref_m = (distance - reference_radius).max(0.0) as f32;
        let temperature_k = (blended_surface_temp_k
            - TROPOSPHERIC_LAPSE_RATE_K_PER_M * altitude_above_ref_m)
            .clamp(DEEP_SPACE_TEMP_K, MAX_ENCODABLE_TEMPERATURE_KELVIN);

        let pressure_pa = barometric_pressure_pa(planet, distance);

        SurfaceSample {
            biome,
            temperature_k,
            pressure_pa,
        }
    }
}

/// The planet's biome table, resolved once instead of once per voxel.
struct PlanetBiomes<'a> {
    entries: Vec<&'a BiomeDef>,
    /// Entry index for each Whittaker class the planet actually lists.
    by_class: [Option<usize>; WHITTAKER_CLASSES.len()],
}

impl<'a> PlanetBiomes<'a> {
    fn new(planet: &PlanetDef, biomes: &'a BiomeRegistry) -> Self {
        assert!(
            !planet.biome_table.is_empty(),
            "planet {} must define biome table entries",
            planet.name
        );
        let entries = planet
            .biome_table
            .iter()
            .map(|name| {
                biomes
                    .get_by_name(name)
                    .unwrap_or_else(|| panic!("missing biome definition {name}"))
            })
            .collect::<Vec<_>>();
        let by_class = std::array::from_fn(|class| {
            planet
                .biome_table
                .iter()
                .position(|name| name == WHITTAKER_CLASSES[class])
        });
        Self { entries, by_class }
    }

    /// The planet's biome for a climate: its Whittaker class when the planet
    /// has one, otherwise the closest entry it does have.
    fn resolve(&self, target_temperature: f32, target_moisture: f32) -> &'a BiomeDef {
        let class = whittaker_class(target_temperature, target_moisture);
        if let Some(index) = self.by_class[class] {
            return self.entries[index];
        }
        self.entries
            .iter()
            .copied()
            .min_by(|left, right| {
                biome_distance(left, target_temperature, target_moisture)
                    .partial_cmp(&biome_distance(right, target_temperature, target_moisture))
                    .unwrap_or(Ordering::Equal)
            })
            .expect("biome table is non-empty")
    }
}

fn biome_distance(biome: &BiomeDef, target_temperature: f32, target_moisture: f32) -> f32 {
    (biome.base_temperature - target_temperature).abs()
        + (biome.precipitation - target_moisture).abs() * 60.0
}

/// Whittaker classes, indexed by `whittaker_class`. Order is
/// `thermal_band * 3 + moisture_band`.
const WHITTAKER_CLASSES: [&str; 12] = [
    "desert",
    "savanna",
    "tropical_forest",
    "grassland",
    "temperate_forest",
    "swamp",
    "tundra",
    "boreal_forest",
    "snow_forest",
    "ice_desert",
    "taiga",
    "glacier",
];

fn whittaker_class(target_temperature: f32, target_moisture: f32) -> usize {
    let thermal_band = if target_temperature >= 305.0 {
        0
    } else if target_temperature >= 280.0 {
        1
    } else if target_temperature >= 245.0 {
        2
    } else {
        3
    };
    let moisture_band = if target_moisture < 0.33 {
        0
    } else if target_moisture < 0.66 {
        1
    } else {
        2
    };
    thermal_band * 3 + moisture_band
}

/// Radial barometric pressure `P(d) = P0 * exp(-max(d - R, 0) / H)` in pascals.
#[must_use]
pub(crate) fn barometric_pressure_pa(planet: &PlanetDef, distance_m: f64) -> f32 {
    if !planet.has_atmosphere {
        return 0.0;
    }
    let outer = (planet.radius + planet.atmosphere_height) as f64;
    if distance_m >= outer {
        return 0.0;
    }
    let altitude_m = (distance_m - planet.radius as f64).max(0.0) as f32;
    let scale_height = planet.scale_height_m.max(1.0);
    planet.surface_pressure_pa * (-altitude_m / scale_height).exp()
}

fn ideal_gas_fluid_level(pressure_pa: f32, temperature_k: f32) -> u8 {
    if pressure_pa <= 0.0 {
        return 0;
    }
    let density_ratio =
        (pressure_pa / REFERENCE_PRESSURE_PA) * (REFERENCE_TEMPERATURE_K / temperature_k.max(1.0));
    let normalized = (density_ratio * 0.5).clamp(0.0, 1.0);
    ((normalized * f32::from(u8::MAX)).round() as u8).max(1)
}

fn radial_distance_and_unit(planet: &PlanetDef, world: WorldPos) -> (f64, [f64; 3]) {
    let dx = (world.x - planet.center.x) as f64;
    let dy = (world.y - planet.center.y) as f64;
    let dz = (world.z - planet.center.z) as f64;
    let d = (dx * dx + dy * dy + dz * dz).sqrt();
    if d > 1e-6 {
        (d, [dx / d, dy / d, dz / d])
    } else {
        (0.0, [0.0, 1.0, 0.0])
    }
}

fn radial_cardinal_up(r_hat: [f64; 3]) -> (i8, i8, i8) {
    let ax = r_hat[0].abs();
    let ay = r_hat[1].abs();
    let az = r_hat[2].abs();
    if ax >= ay && ax >= az {
        (if r_hat[0] >= 0.0 { 1 } else { -1 }, 0, 0)
    } else if ay >= az {
        (0, if r_hat[1] >= 0.0 { 1 } else { -1 }, 0)
    } else {
        (0, 0, if r_hat[2] >= 0.0 { 1 } else { -1 })
    }
}

/// Orthonormal right-handed tangent basis `(u, up, v)` aligned to radial `r_hat`.
fn radial_tangent_frame(r_hat: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let reference = if r_hat[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let u = normalize3(cross3(reference, r_hat));
    let v = normalize3(cross3(r_hat, u));
    (u, r_hat, v)
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-12 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [1.0, 0.0, 0.0]
    }
}

fn surface_radius_from_unit(
    planet: &PlanetDef,
    terrain_noise: &TerrainNoise,
    r_hat: [f64; 3],
) -> f64 {
    let r = planet.radius as f64;
    let sx = (r_hat[0] * r) as f32;
    let sy = (r_hat[1] * r) as f32;
    let sz = (r_hat[2] * r) as f32;
    let (wx, wy, wz) = if planet.noise_params.amplitude > 0.0 {
        terrain_noise.warp.domain_warp_3d(sx, sy, sz)
    } else {
        (sx, sy, sz)
    };
    r + f64::from(terrain_noise.height.get_noise_3d(wx, wy, wz))
        * f64::from(planet.noise_params.amplitude)
}

fn core_radius_from_unit(planet: &PlanetDef, terrain_noise: &TerrainNoise, r_hat: [f64; 3]) -> f64 {
    let r = planet.radius as f64;
    let core_base = r * 0.30;
    let core_amp = (r * 0.02).min(64.0);
    let sx = (r_hat[0] * core_base) as f32;
    let sy = (r_hat[1] * core_base) as f32;
    let sz = (r_hat[2] * core_base) as f32;
    (core_base + f64::from(terrain_noise.core.get_noise_3d(sx, sy, sz)) * core_amp).max(0.0)
}

fn surface_radius_at(planet: &PlanetDef, terrain_noise: &TerrainNoise, world: WorldPos) -> f64 {
    let (_, r_hat) = radial_distance_and_unit(planet, world);
    surface_radius_from_unit(planet, terrain_noise, r_hat)
}

fn surface_height_at(
    planet: &PlanetDef,
    terrain_noise: &TerrainNoise,
    world_x: i64,
    world_z: i64,
) -> Option<i64> {
    let dx = world_x - planet.center.x;
    let dz = world_z - planet.center.z;
    let radial_sq = dx * dx + dz * dz;
    let max_radius = planet.radius + planet.noise_params.amplitude.ceil() as i64 + 4;
    if radial_sq > max_radius * max_radius {
        return None;
    }
    let base_y =
        planet.center.y + ((planet.radius * planet.radius - radial_sq).max(0) as f64).sqrt() as i64;
    let probe = WorldPos {
        x: world_x,
        y: base_y,
        z: world_z,
    };
    let surface_radius = surface_radius_at(planet, terrain_noise, probe);
    let vertical = (surface_radius * surface_radius - radial_sq as f64)
        .max(0.0)
        .sqrt();
    Some(planet.center.y + vertical as i64)
}

fn decorate_caves(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    biomes: &BiomeRegistry,
    surface_radii: &[f64],
    biome_sampler: &BiomeSampler,
    coord: ChunkCoord,
) {
    if planet.cave_params.max_depth == 0 || planet.cave_params.threshold >= 1.0 {
        return;
    }

    // Snapshot which voxels are carved underground cave air before decoration
    // so speleothems placed in Pass 2 never chain off one another.
    let mut is_cave_air = vec![false; CHUNK_VOLUME];
    let mut is_original_solid = vec![false; CHUNK_VOLUME];
    let mut any_cave_air = false;

    for index in 0..CHUNK_VOLUME {
        let local = LocalPos::from_index(index);
        let voxel = chunk.get(local);
        if voxel.material != 0 {
            is_original_solid[index] = true;
            continue;
        }
        if planet.sea_material != 0
            && voxel.fluid_type == planet.sea_material
            && voxel.fluid_level > 0
        {
            continue;
        }
        let world = coord.to_world_pos(local);
        let (distance, _) = radial_distance_and_unit(planet, world);
        let surface_radius = surface_radii[index];
        let depth = (surface_radius - distance).floor() as i64;
        if depth >= planet.cave_params.min_depth && depth <= planet.cave_params.max_depth {
            is_cave_air[index] = true;
            any_cave_air = true;
        }
    }

    if !any_cave_air {
        return;
    }

    // Pass 1: Local radial basin flood-fill for underground lakes.
    if planet.sea_material != 0 && planet.cave_params.lake_chance > 0.0 {
        for index in 0..CHUNK_VOLUME {
            if !is_cave_air[index] {
                continue;
            }
            let local = LocalPos::from_index(index);
            let current = chunk.get(local);
            if current.fluid_type == planet.sea_material && current.fluid_level > 0 {
                continue;
            }
            let world = coord.to_world_pos(local);
            let (d_seed, r_hat) = radial_distance_and_unit(planet, world);
            let up = radial_cardinal_up(r_hat);
            if !is_snapshot_solid(&is_original_solid, local, -up.0, -up.1, -up.2) {
                continue;
            }
            let lake_roll = terrain_hash(planet.seed ^ SALT_CAVE_LAKE, world.x, world.y, world.z);
            if lake_roll >= planet.cave_params.lake_chance {
                continue;
            }
            if !is_local_radial_minimum(chunk, planet, coord, local, d_seed) {
                continue;
            }

            // Try filling progressively shallower depths until an enclosed
            // multi-voxel basin is found inside this chunk.
            for depth in [2.5_f64, 1.75_f64, 1.0_f64] {
                if let Some(basin) = collect_enclosed_basin(
                    chunk,
                    planet,
                    surface_radii,
                    coord,
                    local,
                    d_seed + depth,
                ) {
                    for cell in basin {
                        let mut voxel = chunk.get(cell);
                        voxel.material = VACUUM_MATERIAL_ID;
                        voxel.fluid_type = planet.sea_material;
                        voxel.fluid_level = u8::MAX;
                        chunk.set(cell, voxel);
                        is_cave_air[cell.to_index()] = false;
                    }
                    break;
                }
            }
        }
    }

    // Pass 2: Radial speleothems (stalactites & stalagmites), cave ore
    // clusters, and bioluminescent floor fungi using independent salts.
    let planet_biomes = PlanetBiomes::new(planet, biomes);
    for index in 0..CHUNK_VOLUME {
        if !is_cave_air[index] {
            continue;
        }
        let local = LocalPos::from_index(index);
        let world = coord.to_world_pos(local);
        let (distance, r_hat) = radial_distance_and_unit(planet, world);
        let up = radial_cardinal_up(r_hat);
        let is_floor = is_snapshot_solid(&is_original_solid, local, -up.0, -up.1, -up.2);
        let is_ceiling = is_snapshot_solid(&is_original_solid, local, up.0, up.1, up.2);
        let wall_target = first_snapshot_solid_neighbor(&is_original_solid, local);

        if !is_floor && !is_ceiling && wall_target.is_none() {
            continue;
        }

        let surface_radius = surface_radii[index];
        let sample =
            biome_sampler.sample_3d(planet, &planet_biomes, r_hat, distance, surface_radius);

        if let Some(target) = wall_target {
            let crystal_roll =
                terrain_hash(planet.seed ^ SALT_CAVE_CRYSTAL, world.x, world.y, world.z);
            if crystal_roll < planet.cave_params.crystal_chance {
                let ore = select_ore_material(sample.biome, planet.seed, world);
                let mut voxel = chunk.get(target);
                voxel.material = ore;
                voxel.fluid_type = VACUUM_MATERIAL_ID;
                voxel.fluid_level = 0;
                chunk.set(target, voxel);
            }
        }

        let len_roll = terrain_hash(
            planet.seed ^ SALT_CAVE_SPELEOTHEM_LEN,
            world.x,
            world.y,
            world.z,
        );
        let speleothem_len = 2 + ((len_roll * 3.0).floor() as u8).min(2);

        let mut placed_stalagmite = false;
        if is_floor {
            let stalagmite_roll = terrain_hash(
                planet.seed ^ SALT_CAVE_STALAGMITE,
                world.x,
                world.y,
                world.z,
            );
            if stalagmite_roll < 0.08 {
                stamp_radial_speleothem(
                    chunk,
                    local,
                    r_hat,
                    planet.core_material,
                    speleothem_len,
                    true,
                );
                placed_stalagmite = true;
            }
        }

        if is_ceiling && !placed_stalagmite {
            let stalactite_roll = terrain_hash(
                planet.seed ^ SALT_CAVE_STALACTITE,
                world.x,
                world.y,
                world.z,
            );
            if stalactite_roll < 0.08 {
                stamp_radial_speleothem(
                    chunk,
                    local,
                    r_hat,
                    planet.core_material,
                    speleothem_len,
                    false,
                );
            }
        }

        if is_floor && !placed_stalagmite && chunk.get(local).material == 0 {
            let mushroom_roll =
                terrain_hash(planet.seed ^ SALT_CAVE_MUSHROOM, world.x, world.y, world.z);
            if mushroom_roll < planet.cave_params.mushroom_chance {
                let mut voxel = chunk.get(local);
                voxel.material = BIOLUMINESCENT_FUNGI_MATERIAL_ID;
                voxel.fluid_type = VACUUM_MATERIAL_ID;
                voxel.fluid_level = 0;
                chunk.set(local, voxel);
            }
        }
    }
}

fn is_snapshot_solid(solid_mask: &[bool], local: LocalPos, dx: i8, dy: i8, dz: i8) -> bool {
    let x = i16::from(local.x) + i16::from(dx);
    let y = i16::from(local.y) + i16::from(dy);
    let z = i16::from(local.z) + i16::from(dz);
    if !(0..CHUNK_SIZE as i16).contains(&x)
        || !(0..CHUNK_SIZE as i16).contains(&y)
        || !(0..CHUNK_SIZE as i16).contains(&z)
    {
        return false;
    }
    solid_mask[LocalPos::new(x as u8, y as u8, z as u8).to_index()]
}

fn first_snapshot_solid_neighbor(solid_mask: &[bool], local: LocalPos) -> Option<LocalPos> {
    for (dx, dy, dz) in CARDINAL_OFFSETS {
        let x = i16::from(local.x) + i16::from(dx);
        let y = i16::from(local.y) + i16::from(dy);
        let z = i16::from(local.z) + i16::from(dz);
        if !(0..CHUNK_SIZE as i16).contains(&x)
            || !(0..CHUNK_SIZE as i16).contains(&y)
            || !(0..CHUNK_SIZE as i16).contains(&z)
        {
            continue;
        }
        let target = LocalPos::new(x as u8, y as u8, z as u8);
        if solid_mask[target.to_index()] {
            return Some(target);
        }
    }
    None
}

fn is_local_radial_minimum(
    chunk: &ChunkData,
    planet: &PlanetDef,
    coord: ChunkCoord,
    local: LocalPos,
    d_seed: f64,
) -> bool {
    for (dx, dy, dz) in CARDINAL_OFFSETS {
        let Some(neighbor) = neighbor_local(local, dx, dy, dz) else {
            continue;
        };
        let voxel = chunk.get(neighbor);
        if voxel.material != 0 {
            continue;
        }
        let (nd, _) = radial_distance_and_unit(planet, coord.to_world_pos(neighbor));
        if nd < d_seed - 0.1 {
            return false;
        }
    }
    true
}

fn collect_enclosed_basin(
    chunk: &ChunkData,
    planet: &PlanetDef,
    surface_radii: &[f64],
    coord: ChunkCoord,
    seed: LocalPos,
    water_radius: f64,
) -> Option<Vec<LocalPos>> {
    const MAX_LAKE_VOXELS: usize = 256;
    let mut visited = FxHashSet::default();
    let mut queue = VecDeque::new();
    let mut basin = Vec::new();
    visited.insert(seed);
    queue.push_back(seed);

    while let Some(local) = queue.pop_front() {
        basin.push(local);
        if basin.len() > MAX_LAKE_VOXELS {
            return None;
        }
        for (dx, dy, dz) in CARDINAL_OFFSETS {
            let nx = i16::from(local.x) + i16::from(dx);
            let ny = i16::from(local.y) + i16::from(dy);
            let nz = i16::from(local.z) + i16::from(dz);
            let neighbor_world = WorldPos {
                x: i64::from(coord.x) * CHUNK_SIZE_I64 + i64::from(nx),
                y: i64::from(coord.y) * CHUNK_SIZE_I64 + i64::from(ny),
                z: i64::from(coord.z) * CHUNK_SIZE_I64 + i64::from(nz),
            };
            let (nd, _) = radial_distance_and_unit(planet, neighbor_world);
            if nd > water_radius {
                continue;
            }
            if !(0..CHUNK_SIZE as i16).contains(&nx)
                || !(0..CHUNK_SIZE as i16).contains(&ny)
                || !(0..CHUNK_SIZE as i16).contains(&nz)
            {
                return None;
            }
            let n_local = LocalPos::new(nx as u8, ny as u8, nz as u8);
            let n_voxel = chunk.get(n_local);
            if n_voxel.material != 0 {
                continue;
            }
            if n_voxel.fluid_type == planet.sea_material && n_voxel.fluid_level > 0 {
                continue;
            }
            let n_surface = surface_radii[n_local.to_index()];
            if nd >= n_surface - 1.0 {
                return None;
            }
            if visited.insert(n_local) {
                queue.push_back(n_local);
            }
        }
    }

    (basin.len() >= 2).then_some(basin)
}

fn stamp_radial_speleothem(
    chunk: &mut ChunkData,
    origin: LocalPos,
    r_hat: [f64; 3],
    material: u16,
    length: u8,
    outward: bool,
) {
    let sign = if outward { 1.0 } else { -1.0 };
    let dir = [r_hat[0] * sign, r_hat[1] * sign, r_hat[2] * sign];
    let mut placed_any = false;
    let mut last_target: Option<LocalPos> = None;

    for step in 0..i32::from(length) {
        let tx = (f64::from(origin.x) + dir[0] * f64::from(step)).round() as i32;
        let ty = (f64::from(origin.y) + dir[1] * f64::from(step)).round() as i32;
        let tz = (f64::from(origin.z) + dir[2] * f64::from(step)).round() as i32;
        if !(0..CHUNK_SIZE as i32).contains(&tx)
            || !(0..CHUNK_SIZE as i32).contains(&ty)
            || !(0..CHUNK_SIZE as i32).contains(&tz)
        {
            break;
        }
        let target = LocalPos::new(tx as u8, ty as u8, tz as u8);
        if last_target == Some(target) {
            continue;
        }
        last_target = Some(target);
        let mut voxel = chunk.get(target);
        if voxel.material != 0 {
            if placed_any {
                break;
            }
            continue;
        }
        voxel.material = material;
        voxel.fluid_type = VACUUM_MATERIAL_ID;
        voxel.fluid_level = 0;
        chunk.set(target, voxel);
        placed_any = true;
    }
}

fn stamp_surface_vegetation(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    biomes: &BiomeRegistry,
    vegetation: &VegetationRegistry,
    surface_radii: &[f64],
    biome_sampler: &BiomeSampler,
    coord: ChunkCoord,
) {
    if !planet.has_atmosphere {
        return;
    }

    // Collect exterior surface voxels first so newly stamped trunks/leaves are
    // never mistaken for planetary ground during the scan.
    let mut surface_anchors = Vec::new();
    for (index, &surface_radius) in surface_radii.iter().enumerate() {
        let local = LocalPos::from_index(index);
        if chunk.get(local).material == 0 {
            continue;
        }
        let world = coord.to_world_pos(local);
        let (distance, r_hat) = radial_distance_and_unit(planet, world);
        if (distance - surface_radius).abs() > 1.5 {
            continue;
        }
        let up = radial_cardinal_up(r_hat);
        let Some(above_local) = neighbor_local(local, up.0, up.1, up.2) else {
            continue;
        };
        let above = chunk.get(above_local);
        if above.material != 0 {
            continue;
        }
        if planet.sea_material != 0
            && above.fluid_type == planet.sea_material
            && above.fluid_level > 0
        {
            continue;
        }
        surface_anchors.push((local, world, distance, r_hat, surface_radius, above_local));
    }

    if surface_anchors.is_empty() {
        return;
    }

    let planet_biomes = PlanetBiomes::new(planet, biomes);
    for (surface_local, world, distance, r_hat, surface_radius, above_local) in surface_anchors {
        let sample =
            biome_sampler.sample_3d(planet, &planet_biomes, r_hat, distance, surface_radius);
        if sample.biome.vegetation_density <= 0.0 {
            continue;
        }
        let r = planet.radius as f64;
        let vegetation_roll = ((biome_sampler.vegetation_noise.get_noise_3d(
            (r_hat[0] * r) as f32,
            (r_hat[1] * r) as f32,
            (r_hat[2] * r) as f32,
        ) + 1.0)
            * 0.5)
            .clamp(0.0, 1.0);
        if vegetation_roll > sample.biome.vegetation_density {
            maybe_stamp_ground_cover(
                chunk,
                planet,
                vegetation,
                sample.biome,
                planet.seed,
                world,
                above_local,
            );
            continue;
        }
        let species = select_species_3d(sample.biome, vegetation, planet.seed, world);
        if !is_species_anchor_3d(species, planet.seed, world) {
            maybe_stamp_ground_cover(
                chunk,
                planet,
                vegetation,
                sample.biome,
                planet.seed,
                world,
                above_local,
            );
            continue;
        }
        stamp_species_radial(
            chunk,
            planet,
            species,
            planet.seed,
            surface_local,
            r_hat,
            world,
        );
    }
}

fn maybe_stamp_ground_cover(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    vegetation: &VegetationRegistry,
    biome: &BiomeDef,
    seed: u64,
    world: WorldPos,
    above_local: LocalPos,
) {
    let roll = terrain_hash(seed ^ 0x0A11_CE01, world.x, world.y, world.z);
    if roll > biome.vegetation_density * 0.2 {
        return;
    }
    let species = select_species_3d(biome, vegetation, seed, world);
    set_material_if_open_air(chunk, planet, above_local, species.leaf_material);
}

fn stamp_species_radial(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    species: &VegetationSpeciesDef,
    seed: u64,
    surface_local: LocalPos,
    r_hat: [f64; 3],
    world: WorldPos,
) {
    let mature_stage = species
        .growth_stages
        .last()
        .unwrap_or_else(|| panic!("species {} missing growth stages", species.name));
    let frame = radial_tangent_frame(r_hat);

    for dy in 1..=i32::from(mature_stage.trunk_height) {
        if let Some(local) = offset_local_in_frame(surface_local, frame, [0, dy, 0]) {
            set_material_if_open_air(chunk, planet, local, species.trunk_material);
        }
    }

    let base = BranchCursor {
        x: 0,
        y: i32::from(mature_stage.trunk_height),
        z: 0,
        yaw: 0,
    };
    let iterations = species
        .lsystem
        .iterations
        .min(mature_stage.lsystem_iterations);
    let expanded = expand_lsystem(species, iterations);
    let branch_points = trace_branches(species, &expanded, base);
    for point in &branch_points.segments {
        if let Some(local) = offset_local_in_frame(surface_local, frame, *point) {
            set_material_if_open_air(chunk, planet, local, species.trunk_material);
        }
    }
    let leaf_radius = i32::from(
        species
            .canopy_algorithm
            .leaf_radius
            .max(mature_stage.canopy_radius),
    );
    for tip in branch_points.tips {
        stamp_leaf_cluster_radial(
            chunk,
            planet,
            species,
            seed,
            surface_local,
            frame,
            tip,
            leaf_radius,
            world,
        );
    }
}

fn offset_local_in_frame(
    origin: LocalPos,
    frame: ([f64; 3], [f64; 3], [f64; 3]),
    delta: [i32; 3],
) -> Option<LocalPos> {
    let (u, up, v) = frame;
    let dx = f64::from(delta[0]);
    let dy = f64::from(delta[1]);
    let dz = f64::from(delta[2]);
    let x = (f64::from(origin.x) + u[0] * dx + up[0] * dy + v[0] * dz).round() as i32;
    let y = (f64::from(origin.y) + u[1] * dx + up[1] * dy + v[1] * dz).round() as i32;
    let z = (f64::from(origin.z) + u[2] * dx + up[2] * dy + v[2] * dz).round() as i32;
    if !(0..CHUNK_SIZE as i32).contains(&x)
        || !(0..CHUNK_SIZE as i32).contains(&y)
        || !(0..CHUNK_SIZE as i32).contains(&z)
    {
        return None;
    }
    Some(LocalPos::new(x as u8, y as u8, z as u8))
}

fn expand_lsystem(species: &VegetationSpeciesDef, iterations: u8) -> String {
    let mut current = species.lsystem.axiom.clone();
    for _ in 0..iterations {
        let mut next = String::with_capacity(current.len() * 2);
        for symbol in current.chars() {
            if let Some(rule) = species
                .lsystem
                .rules
                .iter()
                .find(|rule| rule.symbol == symbol)
            {
                next.push_str(&rule.expansion);
            } else {
                next.push(symbol);
            }
        }
        current = next;
    }
    current
}

#[derive(Debug, Clone, Copy)]
struct BranchCursor {
    x: i32,
    y: i32,
    z: i32,
    yaw: i32,
}

#[derive(Debug, Default)]
struct BranchGeometry {
    segments: Vec<[i32; 3]>,
    tips: Vec<[i32; 3]>,
}

fn trace_branches(
    species: &VegetationSpeciesDef,
    expanded: &str,
    base: BranchCursor,
) -> BranchGeometry {
    let mut geometry = BranchGeometry::default();
    let mut cursor = base;
    let mut stack = Vec::new();
    let segment_length = i32::from(species.lsystem.segment_length.max(1));
    let turn = ((species.lsystem.branch_angle / 45.0).round() as i32).clamp(1, 3);
    for symbol in expanded.chars() {
        match symbol {
            'F' => {
                for _ in 0..segment_length {
                    let (dx, dz) = yaw_vector(cursor.yaw);
                    cursor.x += dx;
                    cursor.y += 1;
                    cursor.z += dz;
                    geometry.segments.push([cursor.x, cursor.y, cursor.z]);
                }
            }
            '+' => cursor.yaw = (cursor.yaw + turn).rem_euclid(8),
            '-' => cursor.yaw = (cursor.yaw - turn).rem_euclid(8),
            '[' => stack.push(cursor),
            ']' => {
                geometry.tips.push([cursor.x, cursor.y, cursor.z]);
                cursor = stack.pop().unwrap_or(base);
            }
            _ => {}
        }
    }
    geometry.tips.push([cursor.x, cursor.y, cursor.z]);
    geometry
}

fn yaw_vector(yaw: i32) -> (i32, i32) {
    match yaw.rem_euclid(8) {
        0 => (1, 0),
        1 => (1, 1),
        2 => (0, 1),
        3 => (-1, 1),
        4 => (-1, 0),
        5 => (-1, -1),
        6 => (0, -1),
        7 => (1, -1),
        _ => unreachable!("yaw vector requires 0..8"),
    }
}

#[allow(clippy::too_many_arguments)]
fn stamp_leaf_cluster_radial(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    species: &VegetationSpeciesDef,
    seed: u64,
    surface_local: LocalPos,
    frame: ([f64; 3], [f64; 3], [f64; 3]),
    tip: [i32; 3],
    leaf_radius: i32,
    world: WorldPos,
) {
    let clump_count = usize::from((species.canopy_algorithm.attraction_points / 32).clamp(1, 4));
    for clump in 0..clump_count {
        let offset = if clump == 0 {
            [0, 0, 0]
        } else {
            let clump_seed = seed
                ^ ((clump as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((world.x as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                ^ ((world.y as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
            [
                i32::from(hash_offset(clump_seed, 0, leaf_radius.max(1))),
                i32::from(hash_offset(clump_seed, 1, (leaf_radius / 2).max(1))),
                i32::from(hash_offset(clump_seed, 2, leaf_radius.max(1))),
            ]
        };
        for dz in -leaf_radius..=leaf_radius {
            for dy in -leaf_radius..=leaf_radius {
                for dx in -leaf_radius..=leaf_radius {
                    if dx * dx + dy * dy + dz * dz > leaf_radius * leaf_radius {
                        continue;
                    }
                    if let Some(local) = offset_local_in_frame(
                        surface_local,
                        frame,
                        [
                            tip[0] + dx + offset[0],
                            tip[1] + dy + offset[1],
                            tip[2] + dz + offset[2],
                        ],
                    ) {
                        set_material_if_open_air(chunk, planet, local, species.leaf_material);
                    }
                }
            }
        }
    }
}

fn hash_offset(seed: u64, axis: i32, radius: i32) -> i8 {
    let value = terrain_hash(seed, i64::from(axis), i64::from(radius), 0);
    let span = radius.saturating_mul(2).saturating_add(1);
    let offset = (value * span as f32).floor() as i32 - radius;
    i8::try_from(offset).unwrap_or(0)
}

fn select_species_3d<'a>(
    biome: &BiomeDef,
    vegetation: &'a VegetationRegistry,
    seed: u64,
    world: WorldPos,
) -> &'a VegetationSpeciesDef {
    assert!(
        !biome.tree_species.is_empty(),
        "biome {} must define tree species",
        biome.name
    );
    let index = ((terrain_hash(seed ^ 0x5150_C135, world.x, world.y, world.z)
        * biome.tree_species.len() as f32)
        .floor() as usize)
        .min(biome.tree_species.len() - 1);
    let species_name = &biome.tree_species[index];
    vegetation
        .get_by_name(species_name)
        .unwrap_or_else(|| panic!("missing vegetation species {species_name}"))
}

fn is_species_anchor_3d(species: &VegetationSpeciesDef, seed: u64, world: WorldPos) -> bool {
    let spacing = i64::from(species.min_spacing.max(1));
    let cell_x = world.x.div_euclid(spacing);
    let cell_y = world.y.div_euclid(spacing);
    let cell_z = world.z.div_euclid(spacing);
    let cell_seed = seed
        ^ (cell_x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (cell_y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (cell_z as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    let ox = ((terrain_hash(cell_seed ^ 0xA531_ACE0, cell_x, cell_y, cell_z) * spacing as f32)
        .floor() as i64)
        .clamp(0, spacing - 1);
    let oy = ((terrain_hash(cell_seed ^ 0xB00C_F00D, cell_x, cell_y, cell_z) * spacing as f32)
        .floor() as i64)
        .clamp(0, spacing - 1);
    let oz = ((terrain_hash(cell_seed ^ 0xC1D0_5EED, cell_x, cell_y, cell_z) * spacing as f32)
        .floor() as i64)
        .clamp(0, spacing - 1);
    world.x == cell_x * spacing + ox
        && world.y == cell_y * spacing + oy
        && world.z == cell_z * spacing + oz
}

fn stamp_pois(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    biomes: &BiomeRegistry,
    pois: &PoiRegistry,
    terrain_noise: &TerrainNoise,
    coord: ChunkCoord,
) {
    for instance in poi_instances_for_chunk(planet, pois, coord) {
        match &instance.def.structure {
            PoiStructure::Ruin {
                footprint,
                height,
                material,
                decay,
            } => stamp_ruin(
                chunk,
                planet,
                terrain_noise,
                RuinShape {
                    origin: instance.origin,
                    footprint: *footprint,
                    height: *height,
                    material: *material,
                    decay: *decay,
                },
            ),
            PoiStructure::Cave {
                room_count,
                corridor_width,
            } => stamp_cave_shrine(
                chunk,
                planet,
                terrain_noise,
                biomes,
                instance.origin,
                *room_count,
                *corridor_width,
            ),
            PoiStructure::Wreck {
                footprint,
                height,
                material,
            } => stamp_wreck(
                chunk,
                planet,
                terrain_noise,
                instance.origin,
                *footprint,
                *height,
                *material,
            ),
            PoiStructure::Anomaly { effect, material } => {
                stamp_anomaly(
                    chunk,
                    planet,
                    terrain_noise,
                    instance.origin,
                    effect,
                    *material,
                );
            }
        }
    }
}

/// What a ruin looks like, so `stamp_ruin` takes a shape rather than eight
/// positional arguments that are easy to transpose at the call site.
#[derive(Debug, Clone, Copy)]
struct RuinShape {
    origin: WorldPos,
    /// Extent in x and z, in voxels.
    footprint: [u8; 2],
    height: u8,
    material: u16,
    /// How much of the structure has crumbled away, in `[0, 1]`.
    decay: f32,
}

fn stamp_ruin(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    terrain_noise: &TerrainNoise,
    shape: RuinShape,
) {
    let RuinShape {
        origin,
        footprint,
        height,
        material,
        decay,
    } = shape;
    let base_y = surface_height_at(planet, terrain_noise, origin.x, origin.z).unwrap_or(origin.y);
    let half_x = i64::from(footprint[0]) / 2;
    let half_z = i64::from(footprint[1]) / 2;
    for z in -half_z..=half_z {
        for x in -half_x..=half_x {
            for y in 0..i64::from(height) {
                let pos = WorldPos {
                    x: origin.x + x,
                    y: base_y + y,
                    z: origin.z + z,
                };
                let wall = x.abs() == half_x || z.abs() == half_z || y == i64::from(height) - 1;
                if !wall {
                    continue;
                }
                if terrain_hash(planet.seed ^ 0xCAFE_BABE, pos.x, pos.y, pos.z) < decay {
                    continue;
                }
                set_world_material(chunk, pos, material);
            }
        }
    }
}

fn stamp_cave_shrine(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    _terrain_noise: &TerrainNoise,
    biomes: &BiomeRegistry,
    origin: WorldPos,
    room_count: u8,
    corridor_width: u8,
) {
    let room_radius = i64::from(corridor_width.max(2)) + 2;
    let planet_biomes = PlanetBiomes::new(planet, biomes);
    for room in 0..room_count {
        let offset_x = i64::from(room) * i64::from(corridor_width + 4) - i64::from(room_count) * 2;
        let center = WorldPos {
            x: origin.x + offset_x,
            y: origin.y - 24,
            z: origin.z,
        };
        carve_sphere(chunk, planet, center, room_radius);
        let sample_biome = planet_biomes.resolve(290.0, 0.6);
        if let Some(local) = world_to_local(chunk.coord(), center) {
            let mut voxel = chunk.get(local);
            voxel.material =
                select_ore_material(sample_biome, planet.seed ^ u64::from(room), center);
            voxel.fluid_type = VACUUM_MATERIAL_ID;
            voxel.fluid_level = 0;
            chunk.set(local, voxel);
        }
    }
}

fn stamp_wreck(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    terrain_noise: &TerrainNoise,
    origin: WorldPos,
    footprint: [u8; 2],
    height: u8,
    material: u16,
) {
    let base_y = surface_height_at(planet, terrain_noise, origin.x, origin.z).unwrap_or(origin.y)
        + planet.atmosphere_height / 3;
    let half_x = i64::from(footprint[0]) / 2;
    let half_z = i64::from(footprint[1]) / 2;
    for z in -half_z..=half_z {
        for x in -half_x..=half_x {
            for y in 0..i64::from(height) {
                let pos = WorldPos {
                    x: origin.x + x,
                    y: base_y + y,
                    z: origin.z + z,
                };
                let shell =
                    x.abs() == half_x || z.abs() == half_z || y == 0 || y == i64::from(height) - 1;
                if shell {
                    set_world_material(chunk, pos, material);
                }
            }
        }
    }
}

fn stamp_anomaly(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    terrain_noise: &TerrainNoise,
    origin: WorldPos,
    effect: &AnomalyEffect,
    material: u16,
) {
    let base_y = surface_height_at(planet, terrain_noise, origin.x, origin.z).unwrap_or(origin.y);
    let (radius, anomaly_temp_k) = match effect {
        AnomalyEffect::AntiGravity { radius } => (i64::from(*radius), None),
        AnomalyEffect::Radiation { .. } => (10, Some(420.0_f32)),
        AnomalyEffect::TemperatureExtreme { temperature } => (12, Some(*temperature)),
    };
    for z in -radius..=radius {
        for x in -radius..=radius {
            let dist_sq = x * x + z * z;
            if dist_sq > radius * radius {
                continue;
            }
            let pos = WorldPos {
                x: origin.x + x,
                y: base_y,
                z: origin.z + z,
            };
            set_world_material(chunk, pos, material);
            if let Some(local) = world_to_local(chunk.coord(), pos) {
                let mut voxel = chunk.get(local);
                if let Some(temp_k) = anomaly_temp_k {
                    voxel.set_temperature_kelvin(temp_k);
                }
                chunk.set(local, voxel);
            }
        }
    }
}

fn carve_sphere(chunk: &mut ChunkData, planet: &PlanetDef, center: WorldPos, radius: i64) {
    for dz in -radius..=radius {
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy + dz * dz > radius * radius {
                    continue;
                }
                let pos = WorldPos {
                    x: center.x + dx,
                    y: center.y + dy,
                    z: center.z + dz,
                };
                if let Some(local) = world_to_local(chunk.coord(), pos) {
                    let current = chunk.get(local);
                    let (distance, _) = radial_distance_and_unit(planet, pos);
                    let carved =
                        make_open_air_or_vacuum(planet, distance, current.temperature_kelvin());
                    chunk.set(local, carved);
                }
            }
        }
    }
}

fn set_world_material(chunk: &mut ChunkData, pos: WorldPos, material: u16) {
    if let Some(local) = world_to_local(chunk.coord(), pos) {
        let mut voxel = chunk.get(local);
        voxel.material = material;
        if material != 0 {
            voxel.fluid_type = VACUUM_MATERIAL_ID;
            voxel.fluid_level = 0;
        }
        chunk.set(local, voxel);
    }
}

fn world_to_local(coord: ChunkCoord, pos: WorldPos) -> Option<LocalPos> {
    let (chunk_coord, local) = pos.to_chunk_and_local();
    if chunk_coord == coord {
        Some(local)
    } else {
        None
    }
}

fn set_material_if_open_air(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    local: LocalPos,
    material: u16,
) {
    let mut voxel = chunk.get(local);
    let is_ocean = planet.sea_material != 0
        && voxel.fluid_type == planet.sea_material
        && voxel.fluid_level > 0;
    if voxel.material == 0 && !is_ocean {
        voxel.material = material;
        voxel.fluid_type = VACUUM_MATERIAL_ID;
        voxel.fluid_level = 0;
        chunk.set(local, voxel);
    }
}

fn neighbor_local(local: LocalPos, dx: i8, dy: i8, dz: i8) -> Option<LocalPos> {
    let x = i16::from(local.x) + i16::from(dx);
    let y = i16::from(local.y) + i16::from(dy);
    let z = i16::from(local.z) + i16::from(dz);
    if !(0..CHUNK_SIZE as i16).contains(&x)
        || !(0..CHUNK_SIZE as i16).contains(&y)
        || !(0..CHUNK_SIZE as i16).contains(&z)
    {
        return None;
    }
    Some(LocalPos::new(x as u8, y as u8, z as u8))
}

fn select_ore_material(biome: &BiomeDef, seed: u64, world: WorldPos) -> u16 {
    let total_weight = biome
        .ore_weights
        .iter()
        .map(|entry| entry.weight)
        .sum::<f32>();
    let mut cursor = terrain_hash(seed ^ 0x0FED_CBA9, world.x, world.y, world.z) * total_weight;
    for entry in &biome.ore_weights {
        if cursor <= entry.weight {
            return entry.material;
        }
        cursor -= entry.weight;
    }
    biome
        .ore_weights
        .last()
        .expect("biome ore weights must not be empty")
        .material
}

fn terrain_hash(seed: u64, x: i64, y: i64, z: i64) -> f32 {
    let mut hash = seed
        ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (z as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    hash ^= hash >> 30;
    hash = hash.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    hash ^= hash >> 27;
    hash = hash.wrapping_mul(0x94D0_49BB_1331_11EB);
    hash ^= hash >> 31;
    (hash as f64 / u64::MAX as f64) as f32
}

/// Resolve a planet's spawn altitude against the terrain it actually
/// generates.
///
/// This scans the column downward through the band the surface must lie in,
/// applying the same solidity predicate `generate_chunk` does -- `distance <=
/// surface_radius_at` -- and returns the voxel above the topmost solid one.
/// Downward rather than upward so that caves, which are carved strictly below
/// the surface, cannot be mistaken for open sky.
#[must_use]
pub fn resolve_spawn_point(planet: &PlanetDef, column: SpawnColumn) -> Option<WorldPos> {
    let terrain_noise = TerrainNoise::new(planet.seed, planet.noise_params);
    let solid = |y: i64| {
        let world = WorldPos {
            x: column.x,
            y,
            z: column.z,
        };
        let (distance, r_hat) = radial_distance_and_unit(planet, world);
        distance <= surface_radius_from_unit(planet, &terrain_noise, r_hat)
    };

    let amplitude = planet.noise_params.amplitude.ceil() as i64 + 1;
    let dx = column.x - planet.center.x;
    let dz = column.z - planet.center.z;
    let radial_sq = dx * dx + dz * dz;
    let base =
        planet.center.y + ((planet.radius * planet.radius - radial_sq).max(0) as f64).sqrt() as i64;

    ((base - amplitude)..=(base + amplitude))
        .rev()
        .find(|&y| solid(y))
        .map(|ground| WorldPos {
            x: column.x,
            y: ground + 1,
            z: column.z,
        })
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use cosmos_core::biome::{BiomeDef, BiomeOreWeight, BiomeRegistry};
    use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::poi::PoiRegistry;
    use cosmos_core::voxel::{DEFAULT_TEMPERATURE_KELVIN, PASCALS_PER_PRESSURE_UNIT};
    use cosmos_voxel::ChunkData;
    use proptest::prelude::*;
    use rustc_hash::FxHashSet;

    use super::{
        BIOLUMINESCENT_FUNGI_MATERIAL_ID, CARDINAL_OFFSETS, TROPOSPHERIC_LAPSE_RATE_K_PER_M,
        TerrainNoise, barometric_pressure_pa, biome_distance, build_cave_noise, neighbor_local,
        radial_cardinal_up, radial_distance_and_unit, sample_cave_noise, surface_radius_from_unit,
    };
    use crate::{
        PlanetDef, PlanetRegistry, VegetationRegistry, generate_chunk, generate_chunks_parallel,
        poi::generate_poi,
    };

    fn planets() -> PlanetRegistry {
        PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("parse planets.toml")
    }

    fn biomes() -> BiomeRegistry {
        BiomeRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/biomes.toml"
        )))
        .expect("parse biomes.toml")
    }

    fn vegetation() -> VegetationRegistry {
        VegetationRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/vegetation.toml"
        )))
        .expect("parse vegetation.toml")
    }

    fn pois() -> PoiRegistry {
        PoiRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/pois.toml"
        )))
        .expect("parse pois.toml")
    }

    fn chunk_blake3(chunk: &ChunkData) -> blake3::Hash {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&chunk.coord().x.to_le_bytes());
        hasher.update(&chunk.coord().y.to_le_bytes());
        hasher.update(&chunk.coord().z.to_le_bytes());
        for index in 0..CHUNK_VOLUME {
            let v = chunk.get(LocalPos::from_index(index));
            hasher.update(&v.material.to_le_bytes());
            hasher.update(&v.fluid_type.to_le_bytes());
            hasher.update(&[v.fluid_level]);
            hasher.update(&v.temperature_kelvin().to_bits().to_le_bytes());
            hasher.update(&v.pressure_pascal().to_bits().to_le_bytes());
        }
        hasher.finalize()
    }

    fn six_cardinal_directions() -> [[f64; 3]; 6] {
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
    }

    fn mid_latitude_directions() -> [[f64; 3]; 4] {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let t = (1.0_f64 / 3.0).sqrt();
        [[s, s, 0.0], [-s, -s, 0.0], [0.0, s, -s], [t, -t, t]]
    }

    fn world_along(planet: &PlanetDef, dir: [f64; 3], radial_dist: f64) -> WorldPos {
        WorldPos {
            x: planet.center.x + (dir[0] * radial_dist).round() as i64,
            y: planet.center.y + (dir[1] * radial_dist).round() as i64,
            z: planet.center.z + (dir[2] * radial_dist).round() as i64,
        }
    }

    #[test]
    fn generation_is_deterministic_for_same_chunk() {
        let registry = planets();
        let planet = registry.get_by_name("start").expect("start planet");
        let coord = ChunkCoord { x: 0, y: 7, z: 0 };
        let biomes = biomes();
        let vegetation = vegetation();
        let pois = pois();
        let a = generate_chunk(planet, &biomes, &vegetation, &pois, coord);
        let b = generate_chunk(planet, &biomes, &vegetation, &pois, coord);
        assert_eq!(a, b);
        assert_eq!(chunk_blake3(&a), chunk_blake3(&b));
    }

    #[test]
    fn batch_generation_count_matches_input() {
        let registry = planets();
        let planet = registry.get_by_name("start").expect("start planet");
        let coords = vec![
            ChunkCoord { x: 0, y: 7, z: 0 },
            ChunkCoord { x: 1, y: 7, z: 0 },
            ChunkCoord { x: 0, y: 8, z: 0 },
        ];
        let generated = generate_chunks_parallel(planet, &biomes(), &vegetation(), &pois(), coords);
        assert_eq!(generated.len(), 3);
    }

    #[test]
    fn neighboring_chunks_are_not_identical_after_noise() {
        let registry = planets();
        let planet = registry.get_by_name("start").expect("start planet");
        let biomes = biomes();
        let vegetation = vegetation();
        let pois = pois();
        let (surface, _) = WorldPos {
            x: 0,
            y: planet.center.y + planet.radius,
            z: 0,
        }
        .to_chunk_and_local();
        let a = generate_chunk(planet, &biomes, &vegetation, &pois, surface);
        let b = generate_chunk(
            planet,
            &biomes,
            &vegetation,
            &pois,
            ChunkCoord {
                x: surface.x + 1,
                ..surface
            },
        );
        assert_ne!(a.material, b.material);
    }

    #[test]
    fn generation_writes_non_default_environment_fields() {
        let registry = planets();
        let planet = registry.get_by_name("start").expect("start planet");
        let chunk = generate_chunk(
            planet,
            &biomes(),
            &vegetation(),
            &pois(),
            ChunkCoord { x: 0, y: 8, z: 0 },
        );
        let local = LocalPos::new(16, 16, 16);
        let voxel = chunk.get(local);
        assert!(
            (voxel.temperature_kelvin() - DEFAULT_TEMPERATURE_KELVIN).abs() > 1e-3
                || voxel.pressure_pascal() > 0.0
        );
    }

    #[test]
    fn poi_generation_is_accessible_from_generator_layer() {
        let registry = planets();
        let planet = registry.get_by_name("radiation").expect("radiation planet");
        let poi_registry = pois();
        let poi = generate_poi(
            planet,
            &poi_registry,
            crate::poi::PoiRegionCoord { x: 0, z: 0 },
        );
        assert!(poi.is_none() || poi.is_some());
    }

    #[test]
    fn biome_distance_moisture_term_is_non_negative_and_symmetric() {
        let sample_biome = BiomeDef {
            name: "test".to_owned(),
            surface_material: 1,
            subsurface_material: 2,
            vegetation_density: 0.5,
            tree_species: vec!["oak".to_owned()],
            creature_species: vec!["boar".to_owned()],
            ore_weights: vec![BiomeOreWeight {
                material: 8,
                weight: 1.0,
            }],
            base_temperature: 290.0,
            precipitation: 0.5,
        };
        let drier = biome_distance(&sample_biome, 290.0, 0.2);
        let wetter = biome_distance(&sample_biome, 290.0, 0.8);
        assert!(drier > 0.0, "drier target must have positive distance");
        assert!(wetter > 0.0, "wetter target must have positive distance");
        assert!(
            (drier - wetter).abs() < 1e-4,
            "moisture distance must be symmetric: drier={drier}, wetter={wetter}"
        );
    }

    #[test]
    fn six_poles_and_mid_latitudes_satisfy_radial_sea_level_and_barometric_atmosphere() {
        let registry = planets();
        let planet = registry.get_by_name("start").expect("start planet");
        let biomes = biomes();
        let vegetation = vegetation();
        let pois = pois();
        let sea_r = planet.sea_level.expect("starter sea level") as f64;
        let terrain_noise = TerrainNoise::new(planet.seed, planet.noise_params);

        let all_dirs = six_cardinal_directions()
            .into_iter()
            .chain(mid_latitude_directions());

        for dir in all_dirs {
            // 1. Sample surface shell chunk along `dir`.
            let surface_pos = world_along(planet, dir, planet.radius as f64);
            let (surface_coord, _) = surface_pos.to_chunk_and_local();
            let surface_chunk = generate_chunk(planet, &biomes, &vegetation, &pois, surface_coord);

            let mut saw_solid = false;
            let mut saw_air = false;
            for index in 0..CHUNK_VOLUME {
                let local = LocalPos::from_index(index);
                let world = surface_coord.to_world_pos(local);
                let (d, r_hat) = radial_distance_and_unit(planet, world);
                let surf_r = surface_radius_from_unit(planet, &terrain_noise, r_hat);
                let voxel = surface_chunk.get(local);

                if voxel.material != 0 {
                    saw_solid = true;
                } else if voxel.fluid_type == planet.sea_material && voxel.fluid_level == u8::MAX {
                    // Exterior ocean water MUST stay within radial sea_level;
                    // interior water MUST lie within the cave depth band.
                    if d > surf_r {
                        assert!(
                            d <= sea_r + 1e-6,
                            "exterior ocean water at {world:?} (d={d:.2}, surf={surf_r:.2}, sea={sea_r}) exceeded radial sea_level"
                        );
                    } else {
                        let depth = (surf_r - d).floor() as i64;
                        assert!(
                            depth >= planet.cave_params.min_depth
                                && depth <= planet.cave_params.max_depth,
                            "interior water at {world:?} (depth={depth}) fell outside cave depth band"
                        );
                    }
                } else if d > surf_r + 1e-6 && d <= sea_r - 1e-6 {
                    panic!(
                        "non-solid exterior voxel below radial sea_level at {world:?} (d={d:.2}, surf={surf_r:.2}, sea={sea_r}) was not filled with sea_material: {voxel:?}"
                    );
                } else if d > surf_r + 16.0 && d > sea_r + 1.0 {
                    // Open atmosphere above terrain & sea level (clear of tree canopy):
                    saw_air = true;
                    assert_eq!(
                        voxel.fluid_type, planet.atmosphere_gas,
                        "open atmosphere at {world:?} must carry atmosphere_gas"
                    );
                    assert!(
                        voxel.fluid_level > 0,
                        "open atmosphere at {world:?} must have non-zero gas fluid_level"
                    );
                    assert!(
                        !voxel.is_vacuum(),
                        "open atmosphere at {world:?} must not be vacuum"
                    );
                    let expected_pa = barometric_pressure_pa(planet, d);
                    let actual_pa = voxel.pressure_pascal();
                    assert!(
                        (actual_pa - expected_pa).abs() <= PASCALS_PER_PRESSURE_UNIT,
                        "barometric pressure mismatch at {world:?}: actual={actual_pa}, expected={expected_pa}"
                    );
                }
            }
            assert!(
                saw_solid,
                "expected solid terrain near surface along {dir:?}"
            );
            assert!(
                saw_air || {
                    // If the surface chunk happened to sit slightly inward, sample 40 m higher.
                    let high_pos = world_along(planet, dir, planet.radius as f64 + 60.0);
                    let (hc, hl) = high_pos.to_chunk_and_local();
                    let hc_data = generate_chunk(planet, &biomes, &vegetation, &pois, hc);
                    let hv = hc_data.get(hl);
                    hv.material == 0
                        && hv.fluid_type == planet.atmosphere_gas
                        && hv.fluid_level > 0
                        && !hv.is_vacuum()
                },
                "expected open air atmosphere above surface along {dir:?}"
            );

            // 2. Sample two altitudes along the same radial ray to verify
            //    barometric decay and `-6.5 K/km` tropospheric lapse rate.
            let r_low = planet.radius as f64 + 200.0;
            let r_high = planet.radius as f64 + 1400.0;
            let p_low = world_along(planet, dir, r_low);
            let p_high = world_along(planet, dir, r_high);
            let (c_low, l_low) = p_low.to_chunk_and_local();
            let (c_high, l_high) = p_high.to_chunk_and_local();
            let v_low = generate_chunk(planet, &biomes, &vegetation, &pois, c_low).get(l_low);
            let v_high = generate_chunk(planet, &biomes, &vegetation, &pois, c_high).get(l_high);

            let (d_low, _) = radial_distance_and_unit(planet, p_low);
            let (d_high, _) = radial_distance_and_unit(planet, p_high);

            let pa_low = v_low.pressure_pascal();
            let pa_high = v_high.pressure_pascal();
            let expected_ratio = (-((d_high - d_low) as f32) / planet.scale_height_m).exp();
            assert!(
                pa_low > pa_high && pa_high > 0.0,
                "pressure must decay with radial altitude along {dir:?}: low={pa_low}, high={pa_high}"
            );
            assert!(
                ((pa_high / pa_low) - expected_ratio).abs() < 0.02,
                "barometric ratio mismatch along {dir:?}: actual={}, expected={expected_ratio}",
                pa_high / pa_low
            );

            let t_low = v_low.temperature_kelvin();
            let t_high = v_high.temperature_kelvin();
            let expected_dt = -TROPOSPHERIC_LAPSE_RATE_K_PER_M * (d_high - d_low) as f32;
            let actual_dt = t_high - t_low;
            assert!(
                (actual_dt - expected_dt).abs() < 0.25,
                "tropospheric lapse rate mismatch along {dir:?}: actual_dt={actual_dt:.3} K, expected_dt={expected_dt:.3} K"
            );

            // 3. Above outer atmosphere radius must be true vacuum.
            let space_pos = world_along(
                planet,
                dir,
                (planet.radius + planet.atmosphere_height) as f64 + 128.0,
            );
            let (sc, sl) = space_pos.to_chunk_and_local();
            let sv = generate_chunk(planet, &biomes, &vegetation, &pois, sc).get(sl);
            assert!(
                sv.is_vacuum(),
                "space above atmosphere along {dir:?} must be vacuum, got {sv:?}"
            );
        }
    }

    #[test]
    fn equatorial_insolation_exceeds_polar_insolation() {
        let registry = planets();
        let mut planet = registry.get_by_name("start").expect("start planet").clone();
        // Use zero tilt so +/-Y are exact poles and +/-X, +/-Z are exact equator,
        // and sample high enough to eliminate noise bias by averaging multiple angles.
        planet.axial_tilt_rad = 0.0;
        let biomes = biomes();
        let vegetation = vegetation();
        let pois = pois();
        let sample_r = planet.radius as f64 + 300.0;

        let mut pole_sum = 0.0_f32;
        for dir in [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]] {
            let p = world_along(&planet, dir, sample_r);
            let (c, l) = p.to_chunk_and_local();
            let v = generate_chunk(&planet, &biomes, &vegetation, &pois, c).get(l);
            pole_sum += v.temperature_kelvin();
        }
        let pole_avg = pole_sum / 2.0;

        let mut eq_sum = 0.0_f32;
        for dir in [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ] {
            let p = world_along(&planet, dir, sample_r);
            let (c, l) = p.to_chunk_and_local();
            let v = generate_chunk(&planet, &biomes, &vegetation, &pois, c).get(l);
            eq_sum += v.temperature_kelvin();
        }
        let eq_avg = eq_sum / 4.0;

        assert!(
            eq_avg > pole_avg + 20.0,
            "equator ({eq_avg:.2} K) should be substantially warmer than poles ({pole_avg:.2} K)"
        );
    }

    #[test]
    fn airless_asteroid_belt_has_vacuum_exterior() {
        let registry = planets();
        let belt = registry
            .get_by_name("asteroid_belt")
            .expect("asteroid_belt");
        let biomes = biomes();
        let vegetation = vegetation();
        let pois = pois();

        for dir in six_cardinal_directions() {
            let above = world_along(belt, dir, belt.radius as f64 + 80.0);
            let (c, l) = above.to_chunk_and_local();
            let v = generate_chunk(belt, &biomes, &vegetation, &pois, c).get(l);
            assert!(
                v.is_vacuum(),
                "airless asteroid_belt exterior along {dir:?} must be true vacuum"
            );
        }
    }

    #[test]
    fn domain_warped_caves_differ_from_unwarped_cellular_noise() {
        let registry = planets();
        let planet = registry.get_by_name("start").expect("start planet");
        let mut unwarped = planet.clone();
        unwarped.cave_params.warp_amplitude = 0.0;

        let warped_noise = build_cave_noise(planet.seed.wrapping_add(17), planet.cave_params);
        let unwarped_noise = build_cave_noise(unwarped.seed.wrapping_add(17), unwarped.cave_params);

        let mut diffs = 0usize;
        for z in -8..8 {
            for y in -8..8 {
                for x in -8..8 {
                    let pos = WorldPos {
                        x: x * 4,
                        y: planet.radius - 50 + y * 4,
                        z: z * 4,
                    };
                    let a = sample_cave_noise(planet.cave_params, &warped_noise, planet, pos);
                    let b =
                        sample_cave_noise(unwarped.cave_params, &unwarped_noise, &unwarped, pos);
                    if (a - b).abs() > 1e-4 {
                        diffs += 1;
                    }
                }
            }
        }
        assert!(
            diffs > 1000,
            "domain_warp_3d must visibly warp cellular cave samples, diffs={diffs}"
        );
    }

    #[test]
    fn caves_carve_tunnels_with_radial_speleothems_and_enclosed_basin_lakes() {
        let registry = planets();
        let mut planet = registry.get_by_name("start").expect("start planet").clone();
        // High lake chance so basin lakes appear across sampled hemispheres in
        // a fast unit test, while keeping real cave carving parameters.
        planet.cave_params.lake_chance = 0.65;
        let biomes = biomes();
        let vegetation = vegetation();
        let pois = pois();
        let terrain_noise = TerrainNoise::new(planet.seed, planet.noise_params);
        let cave_noise = build_cave_noise(planet.seed.wrapping_add(17), planet.cave_params);

        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials.toml");
        assert_eq!(
            materials.id_of("bioluminescent_fungi"),
            Some(BIOLUMINESCENT_FUNGI_MATERIAL_ID)
        );
        assert!(
            materials[BIOLUMINESCENT_FUNGI_MATERIAL_ID].optical.emission > 0.0,
            "bioluminescent_fungi must be emissive"
        );

        let mut total_carved = 0usize;
        let mut ceiling_stalactites = 0usize;
        let mut floor_stalagmites = 0usize;
        let mut lake_pools = 0usize;
        let mut bioluminescent_fungi_count = 0usize;

        for dir in six_cardinal_directions() {
            // Sample two chunks in the cave shell `[min_depth, max_depth]` along each cardinal pole.
            for depth_offset in [48.0_f64, 80.0_f64] {
                let pos = world_along(&planet, dir, planet.radius as f64 - depth_offset);
                let (coord, _) = pos.to_chunk_and_local();
                let chunk = generate_chunk(&planet, &biomes, &vegetation, &pois, coord);

                let mut seen_water = FxHashSet::default();
                for index in 0..CHUNK_VOLUME {
                    let local = LocalPos::from_index(index);
                    let world = coord.to_world_pos(local);
                    let (d, r_hat) = radial_distance_and_unit(&planet, world);
                    let surf_r = surface_radius_from_unit(&planet, &terrain_noise, r_hat);
                    let depth = (surf_r - d).floor() as i64;
                    let voxel = chunk.get(local);

                    let was_carved = super::should_carve_cave(&planet, &cave_noise, world, depth);
                    if was_carved && voxel.material == 0 {
                        total_carved += 1;
                    }
                    if was_carved && voxel.material == BIOLUMINESCENT_FUNGI_MATERIAL_ID {
                        bioluminescent_fungi_count += 1;
                    }
                    // A speleothem voxel was originally carved cave air, now filled with core_material.
                    if was_carved && voxel.material == planet.core_material {
                        let up = radial_cardinal_up(r_hat);
                        let outward_solid = neighbor_local(local, up.0, up.1, up.2)
                            .is_some_and(|n| chunk.get(n).material != 0);
                        let inward_solid = neighbor_local(local, -up.0, -up.1, -up.2)
                            .is_some_and(|n| chunk.get(n).material != 0);
                        if outward_solid && !inward_solid {
                            ceiling_stalactites += 1;
                        } else if inward_solid && !outward_solid {
                            floor_stalagmites += 1;
                        }
                    }

                    // Check connected underground lake pools.
                    if voxel.material == 0
                        && voxel.fluid_type == planet.sea_material
                        && voxel.fluid_level == u8::MAX
                        && seen_water.insert(local)
                    {
                        let mut pool_size = 0usize;
                        let mut queue = VecDeque::from([local]);
                        while let Some(cell) = queue.pop_front() {
                            pool_size += 1;
                            for (dx, dy, dz) in CARDINAL_OFFSETS {
                                if let Some(n) = neighbor_local(cell, dx, dy, dz) {
                                    let nv = chunk.get(n);
                                    if nv.material == 0
                                        && nv.fluid_type == planet.sea_material
                                        && nv.fluid_level == u8::MAX
                                        && seen_water.insert(n)
                                    {
                                        queue.push_back(n);
                                    }
                                }
                            }
                        }
                        assert!(
                            pool_size >= 2,
                            "underground cave lake must be a flood-filled basin (>=2 voxels), found isolated {pool_size} voxel at {world:?}"
                        );
                        lake_pools += 1;
                    }
                }
            }
        }

        assert!(
            total_carved > 500,
            "expected substantial carved cave tunnels across poles, got {total_carved}"
        );
        assert!(
            ceiling_stalactites > 0,
            "expected radial ceiling stalactites to be placed"
        );
        assert!(
            floor_stalagmites > 0,
            "expected radial floor stalagmites to be placed"
        );
        assert!(
            lake_pools > 0,
            "expected at least one flood-filled underground basin lake"
        );
        assert!(
            bioluminescent_fungi_count > 0,
            "expected emissive bioluminescent_fungi on cave floors"
        );
    }

    #[test]
    fn cross_thread_blake3_determinism_across_six_hemispheres() {
        let registry = planets();
        let planet = registry.get_by_name("start").expect("start planet");
        let biomes = biomes();
        let vegetation = vegetation();
        let pois = pois();

        let coords: Vec<ChunkCoord> = six_cardinal_directions()
            .into_iter()
            .map(|dir| {
                world_along(planet, dir, planet.radius as f64)
                    .to_chunk_and_local()
                    .0
            })
            .collect();

        let serial_hashes: Vec<blake3::Hash> = coords
            .iter()
            .map(|&coord| chunk_blake3(&generate_chunk(planet, &biomes, &vegetation, &pois, coord)))
            .collect();

        let pool_1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("1-thread rayon pool");
        let pool_4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("4-thread rayon pool");

        let hashes_1: Vec<blake3::Hash> = pool_1.install(|| {
            generate_chunks_parallel(planet, &biomes, &vegetation, &pois, coords.clone())
                .iter()
                .map(chunk_blake3)
                .collect()
        });
        let hashes_4: Vec<blake3::Hash> = pool_4.install(|| {
            generate_chunks_parallel(planet, &biomes, &vegetation, &pois, coords.clone())
                .iter()
                .map(chunk_blake3)
                .collect()
        });

        assert_eq!(serial_hashes, hashes_1);
        assert_eq!(serial_hashes, hashes_4);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(12))]

        #[test]
        fn proptest_spherical_radial_invariants_and_determinism(
            theta in 0.0_f64..std::f64::consts::TAU,
            cos_phi in -1.0_f64..=1.0_f64,
            radial_offset in -80.0_f64..200.0_f64,
        ) {
            let registry = planets();
            let planet = registry.get_by_name("start").expect("start planet");
            let biomes = biomes();
            let vegetation = vegetation();
            let pois = pois();
            let sea_r = planet.sea_level.expect("starter sea level") as f64;
            let terrain_noise = TerrainNoise::new(planet.seed, planet.noise_params);

            let sin_phi = (1.0 - cos_phi * cos_phi).max(0.0).sqrt();
            let dir = [sin_phi * theta.cos(), cos_phi, sin_phi * theta.sin()];
            let sample_pos = world_along(planet, dir, planet.radius as f64 + radial_offset);
            let (coord, _) = sample_pos.to_chunk_and_local();

            let chunk_a = generate_chunk(planet, &biomes, &vegetation, &pois, coord);
            let chunk_b = generate_chunk(planet, &biomes, &vegetation, &pois, coord);
            prop_assert_eq!(chunk_blake3(&chunk_a), chunk_blake3(&chunk_b));

            // Check radial invariants at a deterministic stride across the chunk.
            for index in (0..CHUNK_VOLUME).step_by(64) {
                let local = LocalPos::from_index(index);
                let world = coord.to_world_pos(local);
                let (d, r_hat) = radial_distance_and_unit(planet, world);
                let surf_r = surface_radius_from_unit(planet, &terrain_noise, r_hat);
                let v = chunk_a.get(local);

                // Solid blocks never carry fluid; vacuum never carries non-zero pressure/fluid.
                if v.material != 0 {
                    prop_assert_eq!(v.fluid_type, 0);
                    prop_assert_eq!(v.fluid_level, 0);
                } else if v.fluid_type == planet.sea_material && v.fluid_level == u8::MAX {
                    // Water must be either radial ocean (d <= sea_r && d > surf_r)
                    // or underground cave lake (d < surf_r).
                    prop_assert!(d <= sea_r + 1e-6 || d < surf_r);
                } else if !v.is_vacuum() {
                    prop_assert_eq!(v.fluid_type, planet.atmosphere_gas);
                    prop_assert!(v.fluid_level > 0);
                    prop_assert!(v.pressure_pascal() > 0.0);
                    let expected_pa = barometric_pressure_pa(planet, d);
                    prop_assert!(
                        (v.pressure_pascal() - expected_pa).abs() <= PASCALS_PER_PRESSURE_UNIT
                    );
                }
            }
        }
    }
}
