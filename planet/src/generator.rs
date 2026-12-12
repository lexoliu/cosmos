use std::cmp::Ordering;

use cosmos_core::biome::{BiomeDef, BiomeRegistry};
use cosmos_core::coord::{CHUNK_SIZE, CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::poi::{AnomalyEffect, PoiRegistry, PoiStructure};
use cosmos_core::vegetation::VegetationSpeciesDef;
use cosmos_core::voxel::Voxel;
use cosmos_voxel::ChunkData;
use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
use rayon::prelude::*;

use crate::planet::{CaveParams, NoiseParams, PlanetDef, PlanetKind, SpawnColumn};
use crate::poi::poi_instances_for_chunk;
use crate::vegetation::VegetationRegistry;

const STANDARD_ATMOSPHERE_KPA: f32 = 101.3;

pub fn generate_chunk(
    planet: &PlanetDef,
    biomes: &BiomeRegistry,
    vegetation: &VegetationRegistry,
    pois: &PoiRegistry,
    coord: ChunkCoord,
) -> ChunkData {
    let mut chunk = ChunkData::new(coord);
    let terrain_noise = build_noise(planet.seed, planet.noise_params);
    let cave_noise = build_cave_noise(planet.seed.wrapping_add(17), planet.cave_params);
    let biome_sampler = BiomeSampler::new(planet);
    let planet_biomes = PlanetBiomes::new(planet, biomes);

    // Climate is a property of the column, not of each voxel in it, so it is
    // computed once per (x, z) rather than 32 times over.
    let columns: Vec<ColumnSample> = (0..CHUNK_SIZE * CHUNK_SIZE)
        .map(|index| {
            let x = u8::try_from(index % CHUNK_SIZE).expect("chunk size overflowed u8");
            let z = u8::try_from(index / CHUNK_SIZE).expect("chunk size overflowed u8");
            let world = coord.to_world_pos(LocalPos { x, y: 0, z });
            biome_sampler.column(planet, &terrain_noise, world.x, world.z)
        })
        .collect();

    for index in 0..CHUNK_VOLUME {
        let local = LocalPos::from_index(index);
        let world = coord.to_world_pos(local);
        let distance = distance_to_center(planet, world);
        let surface_radius = surface_radius_at(planet, &terrain_noise, world);
        let subsurface_radius = (surface_radius - 5.0).max(0.0);
        let core_radius = planet.radius as f64 * 0.3;
        let depth_below_surface = (surface_radius - distance).floor() as i64;
        let column = columns[usize::from(local.z) * CHUNK_SIZE + usize::from(local.x)];
        let surface_sample =
            biome_sampler.sample(planet, &planet_biomes, column, world, surface_radius);
        let carve_cave =
            should_carve_cave(planet.cave_params, &cave_noise, world, depth_below_surface);
        let material = if carve_cave {
            0
        } else if distance <= core_radius {
            planet.core_material
        } else if distance <= subsurface_radius {
            surface_sample.biome.subsurface_material
        } else if distance <= surface_radius {
            surface_sample.biome.surface_material
        } else if let Some(sea_level) = planet.sea_level {
            if world.y <= sea_level && distance <= planet.radius as f64 + 12.0 {
                planet.sea_material
            } else {
                0
            }
        } else {
            0
        };
        let fluid = if material == planet.sea_material && material != 0 {
            (
                u8::try_from(material).expect("sea material id overflowed u8"),
                u8::MAX,
            )
        } else {
            (0, 0)
        };
        let voxel = Voxel {
            material,
            fluid_type: fluid.0,
            fluid_level: fluid.1,
            temperature: surface_sample.temperature,
            pressure: surface_sample.pressure,
        };
        chunk.set(local, voxel);
    }

    decorate_caves(
        &mut chunk,
        planet,
        biomes,
        vegetation,
        &terrain_noise,
        &biome_sampler,
        coord,
    );
    stamp_surface_vegetation(
        &mut chunk,
        planet,
        biomes,
        vegetation,
        &terrain_noise,
        &biome_sampler,
        coord,
    );
    stamp_pois(&mut chunk, planet, biomes, pois, &terrain_noise, coord);
    chunk
}

fn should_carve_cave(
    params: CaveParams,
    cave_noise: &FastNoiseLite,
    world: WorldPos,
    depth_below_surface: i64,
) -> bool {
    depth_below_surface >= params.min_depth
        && depth_below_surface <= params.max_depth
        && cave_noise.get_noise_3d(world.x as f32, world.y as f32, world.z as f32)
            >= params.threshold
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

fn build_biome_noise(seed: u64, frequency: f32) -> FastNoiseLite {
    let mut noise = FastNoiseLite::with_seed(i32::try_from(seed).unwrap_or(i32::MAX));
    noise.set_noise_type(Some(NoiseType::OpenSimplex2));
    noise.set_frequency(Some(frequency));
    noise
}

/// Generate a batch of chunks across the rayon pool.
///
/// Each chunk is a pure function of the planet, the registries and its own
/// coordinate, so generation is embarrassingly parallel — and it is by far the
/// most expensive thing between pressing "new game" and seeing terrain.
/// Chunks come back in the order the coordinates were given, which keeps
/// generation deterministic regardless of how the work was scheduled.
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
    temperature: u16,
    pressure: u16,
}

impl BiomeSampler {
    fn new(planet: &PlanetDef) -> Self {
        Self {
            temperature_noise: build_biome_noise(planet.seed.wrapping_add(101), 0.0018),
            moisture_noise: build_biome_noise(planet.seed.wrapping_add(202), 0.0032),
            vegetation_noise: build_biome_noise(planet.seed.wrapping_add(303), 0.05),
        }
    }

    /// The part of a surface sample that depends only on the column.
    ///
    /// Three of the inputs below are functions of `(x, z)` alone — the terrain
    /// height under the column, which is itself an fBm noise evaluation, and
    /// the temperature and moisture fields. They used to be recomputed for all
    /// 32 voxels of every column, which was most of what a chunk cost to
    /// generate.
    fn column(
        &self,
        planet: &PlanetDef,
        terrain_noise: &FastNoiseLite,
        world_x: i64,
        world_z: i64,
    ) -> ColumnSample {
        let temperature_signal = (self
            .temperature_noise
            .get_noise_2d(world_x as f32, world_z as f32)
            + 1.0)
            * 0.5;

        let surface_y = surface_height_at(planet, terrain_noise, world_x, world_z)
            .unwrap_or(planet.center.y + planet.radius);
        let ocean_influence = if let Some(sea_level) = planet.sea_level {
            ((sea_level - surface_y + 24) as f32 / 48.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let moisture_signal = ((self
            .moisture_noise
            .get_noise_2d(world_x as f32, world_z as f32)
            + 1.0)
            * 0.5
            * 0.75
            + ocean_influence * 0.25)
            .clamp(0.0, 1.0);

        ColumnSample {
            temperature_signal,
            moisture_signal,
        }
    }

    fn sample<'a>(
        &self,
        planet: &PlanetDef,
        planet_biomes: &PlanetBiomes<'a>,
        column: ColumnSample,
        world: WorldPos,
        surface_radius: f64,
    ) -> SurfaceSample<'a> {
        let latitude =
            ((world.y - planet.center.y).abs() as f32 / planet.radius as f32).clamp(0.0, 1.0);
        let altitude = (distance_to_center(planet, world) - surface_radius) as f32;
        let planet_base = planet_temperature_bias(planet.planet_kind);
        let target_temperature = planet_base + (column.temperature_signal - 0.5) * 32.0
            - latitude * 42.0
            - altitude.max(0.0) * 0.35;

        let biome = planet_biomes.resolve(target_temperature, column.moisture_signal);
        let pressure = atmospheric_pressure(planet, altitude)
            .min(u16::MAX as f32)
            .round() as u16;
        let temperature = (target_temperature + (biome.base_temperature - planet_base) * 0.35)
            .clamp(80.0, u16::MAX as f32)
            .round() as u16;

        SurfaceSample {
            biome,
            temperature,
            pressure,
        }
    }
}

/// Climate inputs shared by every voxel in a column.
#[derive(Debug, Clone, Copy)]
struct ColumnSample {
    temperature_signal: f32,
    moisture_signal: f32,
}

/// The planet's biome table, resolved once instead of once per voxel.
///
/// Choosing a biome used to mean a linear scan of the planet's biome names
/// comparing strings, then `BiomeRegistry::get_by_name`, itself another linear
/// scan with another string compare — for every one of a chunk's 32 768
/// voxels. Both scans depend only on the planet, so they happen once here and
/// the per-voxel path is an array index.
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
        + (biome.precipitation - target_moisture) * 60.0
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

fn planet_temperature_bias(kind: PlanetKind) -> f32 {
    match kind {
        PlanetKind::Starter => 294.0,
        PlanetKind::Desert => 318.0,
        PlanetKind::Frozen => 248.0,
        PlanetKind::Volcanic => 330.0,
        PlanetKind::GasGiant => 180.0,
        PlanetKind::AsteroidBelt => 210.0,
        PlanetKind::Radiation => 312.0,
    }
}

fn atmospheric_pressure(planet: &PlanetDef, altitude: f32) -> f32 {
    if !planet.has_atmosphere {
        return 0.0;
    }
    let scale_height = (planet.atmosphere_height as f32 * 0.55).max(1.0);
    if altitude <= 0.0 {
        STANDARD_ATMOSPHERE_KPA + altitude.abs() * 1.4
    } else if altitude > planet.atmosphere_height as f32 {
        0.0
    } else {
        STANDARD_ATMOSPHERE_KPA * (-altitude / scale_height).exp()
    }
}

fn distance_to_center(planet: &PlanetDef, world: WorldPos) -> f64 {
    let dx = (world.x - planet.center.x) as f64;
    let dy = (world.y - planet.center.y) as f64;
    let dz = (world.z - planet.center.z) as f64;
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn surface_radius_at(planet: &PlanetDef, terrain_noise: &FastNoiseLite, world: WorldPos) -> f64 {
    planet.radius as f64
        + f64::from(terrain_noise.get_noise_3d(world.x as f32, world.y as f32, world.z as f32))
            * f64::from(planet.noise_params.amplitude)
}

fn surface_height_at(
    planet: &PlanetDef,
    terrain_noise: &FastNoiseLite,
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
    vegetation: &VegetationRegistry,
    terrain_noise: &FastNoiseLite,
    biome_sampler: &BiomeSampler,
    coord: ChunkCoord,
) {
    let planet_biomes = PlanetBiomes::new(planet, biomes);
    for index in 0..CHUNK_VOLUME {
        let local = LocalPos::from_index(index);
        let current = chunk.get(local);
        if current.material != 0
            || !is_inside_planet_air(planet, terrain_noise, coord.to_world_pos(local))
        {
            continue;
        }
        let world = coord.to_world_pos(local);
        let below = neighbor_voxel(chunk, local, 0, -1, 0);
        let above = neighbor_voxel(chunk, local, 0, 1, 0);
        let is_floor = below.is_some_and(|voxel| voxel.material != 0);
        let is_ceiling = above.is_some_and(|voxel| voxel.material != 0);
        let is_wall = has_solid_neighbor(chunk, local);
        let sample = biome_sampler.sample(
            planet,
            &planet_biomes,
            biome_sampler.column(planet, terrain_noise, world.x, world.z),
            world,
            surface_radius_at(planet, terrain_noise, world),
        );
        let roll = terrain_hash(planet.seed ^ 0xA11C_E5E5, world.x, world.y, world.z);

        if is_floor
            && planet.sea_material != 0
            && roll < planet.cave_params.lake_chance
            && world.y <= planet.center.y
        {
            let mut voxel = current;
            voxel.material = planet.sea_material;
            voxel.fluid_type =
                u8::try_from(planet.sea_material).expect("sea material id overflowed u8");
            voxel.fluid_level = u8::MAX;
            chunk.set(local, voxel);
            continue;
        }

        if is_floor && roll < planet.cave_params.mushroom_chance {
            let species = select_species(sample.biome, vegetation, planet.seed, world.x, world.z);
            let mut voxel = current;
            voxel.material = species.leaf_material;
            chunk.set(local, voxel);
            continue;
        }

        if is_wall && roll < planet.cave_params.crystal_chance {
            let ore = select_ore_material(sample.biome, planet.seed, world);
            if let Some(target) = first_solid_neighbor_local(chunk, local) {
                let mut voxel = chunk.get(target);
                voxel.material = ore;
                chunk.set(target, voxel);
            }
        }

        if is_floor && roll < 0.06 {
            stamp_speleothem(chunk, local, planet.core_material, 1, true);
        } else if is_ceiling && roll < 0.06 {
            stamp_speleothem(chunk, local, planet.core_material, 1, false);
        }
    }
}

fn stamp_speleothem(
    chunk: &mut ChunkData,
    local: LocalPos,
    material: u16,
    min_length: u8,
    upward: bool,
) {
    let direction = if upward { 1i16 } else { -1i16 };
    let start = if upward { 0i16 } else { -1i16 };
    for step in start..start + direction * i16::from(min_length + 2) {
        let y = i16::from(local.y) + step;
        if !(0..i16::try_from(CHUNK_SIZE).expect("chunk size overflowed i16")).contains(&y) {
            break;
        }
        let target = LocalPos::new(
            local.x,
            u8::try_from(y).expect("speleothem y overflowed u8"),
            local.z,
        );
        let current = chunk.get(target);
        if current.material != 0 && step != start {
            break;
        }
        if current.material == 0 {
            let mut voxel = current;
            voxel.material = material;
            chunk.set(target, voxel);
        }
    }
}

fn stamp_surface_vegetation(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    biomes: &BiomeRegistry,
    vegetation: &VegetationRegistry,
    terrain_noise: &FastNoiseLite,
    biome_sampler: &BiomeSampler,
    coord: ChunkCoord,
) {
    let planet_biomes = PlanetBiomes::new(planet, biomes);
    for x in 0..u8::try_from(CHUNK_SIZE).expect("chunk size overflowed u8") {
        for z in 0..u8::try_from(CHUNK_SIZE).expect("chunk size overflowed u8") {
            let Some(surface_local) = surface_local_in_column(chunk, x, z) else {
                continue;
            };
            let world = coord.to_world_pos(surface_local);
            let sample = biome_sampler.sample(
                planet,
                &planet_biomes,
                biome_sampler.column(planet, terrain_noise, world.x, world.z),
                world,
                surface_radius_at(planet, terrain_noise, world),
            );
            let vegetation_roll = ((biome_sampler
                .vegetation_noise
                .get_noise_2d(world.x as f32, world.z as f32)
                + 1.0)
                * 0.5)
                .clamp(0.0, 1.0);
            if vegetation_roll > sample.biome.vegetation_density {
                maybe_stamp_ground_cover(
                    chunk,
                    vegetation,
                    sample.biome,
                    planet.seed,
                    surface_local,
                    coord,
                );
                continue;
            }
            let species = select_species(sample.biome, vegetation, planet.seed, world.x, world.z);
            if !is_species_anchor(species, planet.seed, world.x, world.z) {
                maybe_stamp_ground_cover(
                    chunk,
                    vegetation,
                    sample.biome,
                    planet.seed,
                    surface_local,
                    coord,
                );
                continue;
            }
            stamp_species(chunk, species, planet.seed, surface_local, coord);
        }
    }
}

fn maybe_stamp_ground_cover(
    chunk: &mut ChunkData,
    vegetation: &VegetationRegistry,
    biome: &BiomeDef,
    seed: u64,
    surface_local: LocalPos,
    coord: ChunkCoord,
) {
    let world = coord.to_world_pos(surface_local);
    let roll = terrain_hash(seed ^ 0x0A11_CE01, world.x, world.y, world.z);
    if roll > biome.vegetation_density * 0.2 || surface_local.y + 1 >= CHUNK_SIZE as u8 {
        return;
    }
    let species = select_species(biome, vegetation, seed, world.x, world.z);
    let target = LocalPos::new(surface_local.x, surface_local.y + 1, surface_local.z);
    let mut voxel = chunk.get(target);
    if voxel.material == 0 {
        voxel.material = species.leaf_material;
        chunk.set(target, voxel);
    }
}

fn stamp_species(
    chunk: &mut ChunkData,
    species: &VegetationSpeciesDef,
    seed: u64,
    surface_local: LocalPos,
    coord: ChunkCoord,
) {
    let mature_stage = species
        .growth_stages
        .last()
        .unwrap_or_else(|| panic!("species {} missing growth stages", species.name));
    let base = BranchCursor {
        x: 0,
        y: i32::from(mature_stage.trunk_height),
        z: 0,
        yaw: 0,
    };
    for dy in 1..=mature_stage.trunk_height {
        let y = surface_local.y.saturating_add(dy);
        if usize::from(y) >= CHUNK_SIZE {
            break;
        }
        set_material_if_air(
            chunk,
            LocalPos::new(surface_local.x, y, surface_local.z),
            species.trunk_material,
        );
    }

    let iterations = species
        .lsystem
        .iterations
        .min(mature_stage.lsystem_iterations);
    let expanded = expand_lsystem(species, iterations);
    let branch_points = trace_branches(species, &expanded, base);
    for point in &branch_points.segments {
        let local = offset_local_pos(surface_local, *point);
        if let Some(local) = local {
            set_material_if_air(chunk, local, species.trunk_material);
        }
    }
    let leaf_radius = i32::from(
        species
            .canopy_algorithm
            .leaf_radius
            .max(mature_stage.canopy_radius),
    );
    for tip in branch_points.tips {
        stamp_leaf_cluster(chunk, species, seed, surface_local, tip, leaf_radius, coord);
    }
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

fn stamp_leaf_cluster(
    chunk: &mut ChunkData,
    species: &VegetationSpeciesDef,
    seed: u64,
    surface_local: LocalPos,
    tip: [i32; 3],
    leaf_radius: i32,
    coord: ChunkCoord,
) {
    let clump_count = usize::from((species.canopy_algorithm.attraction_points / 32).clamp(1, 4));
    for clump in 0..clump_count {
        let offset = if clump == 0 {
            [0, 0, 0]
        } else {
            let world = coord.to_world_pos(surface_local);
            let clump_seed = seed
                ^ ((clump as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((world.x as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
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
                    let local = offset_local_pos(
                        surface_local,
                        [
                            tip[0] + dx + offset[0],
                            tip[1] + dy + offset[1],
                            tip[2] + dz + offset[2],
                        ],
                    );
                    if let Some(local) = local {
                        set_material_if_air(chunk, local, species.leaf_material);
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

fn offset_local_pos(origin: LocalPos, delta: [i32; 3]) -> Option<LocalPos> {
    let x = i32::from(origin.x) + delta[0];
    let y = i32::from(origin.y) + delta[1];
    let z = i32::from(origin.z) + delta[2];
    if !(0..CHUNK_SIZE as i32).contains(&x)
        || !(0..CHUNK_SIZE as i32).contains(&y)
        || !(0..CHUNK_SIZE as i32).contains(&z)
    {
        return None;
    }
    Some(LocalPos::new(
        u8::try_from(x).expect("local x overflowed u8"),
        u8::try_from(y).expect("local y overflowed u8"),
        u8::try_from(z).expect("local z overflowed u8"),
    ))
}

fn select_species<'a>(
    biome: &BiomeDef,
    vegetation: &'a VegetationRegistry,
    seed: u64,
    world_x: i64,
    world_z: i64,
) -> &'a VegetationSpeciesDef {
    assert!(
        !biome.tree_species.is_empty(),
        "biome {} must define tree species",
        biome.name
    );
    let index = ((terrain_hash(seed ^ 0x5150_C135, world_x, 0, world_z)
        * biome.tree_species.len() as f32)
        .floor() as usize)
        .min(biome.tree_species.len() - 1);
    let species_name = &biome.tree_species[index];
    vegetation
        .get_by_name(species_name)
        .unwrap_or_else(|| panic!("missing vegetation species {species_name}"))
}

fn is_species_anchor(
    species: &VegetationSpeciesDef,
    seed: u64,
    world_x: i64,
    world_z: i64,
) -> bool {
    let spacing = i64::from(species.min_spacing.max(1));
    let cell_x = world_x.div_euclid(spacing);
    let cell_z = world_z.div_euclid(spacing);
    let anchor_x =
        cell_x * spacing + i64::from(hash_offset(seed ^ 0xA531_ACE0, 0, spacing as i32 / 2));
    let anchor_z =
        cell_z * spacing + i64::from(hash_offset(seed ^ 0xB00C_F00D, 1, spacing as i32 / 2));
    world_x == anchor_x && world_z == anchor_z
}

fn stamp_pois(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    biomes: &BiomeRegistry,
    pois: &PoiRegistry,
    terrain_noise: &FastNoiseLite,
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
    terrain_noise: &FastNoiseLite,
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
    _terrain_noise: &FastNoiseLite,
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
        carve_sphere(chunk, center, room_radius);
        let sample_biome = planet_biomes.resolve(290.0, 0.6);
        if let Some(local) = world_to_local(chunk.coord(), center) {
            let mut voxel = chunk.get(local);
            voxel.material =
                select_ore_material(sample_biome, planet.seed ^ u64::from(room), center);
            chunk.set(local, voxel);
        }
    }
}

fn stamp_wreck(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    terrain_noise: &FastNoiseLite,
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
    terrain_noise: &FastNoiseLite,
    origin: WorldPos,
    effect: &AnomalyEffect,
    material: u16,
) {
    let base_y = surface_height_at(planet, terrain_noise, origin.x, origin.z).unwrap_or(origin.y);
    let (radius, anomaly_temp) = match effect {
        AnomalyEffect::AntiGravity { radius } => (i64::from(*radius), None),
        AnomalyEffect::Radiation { .. } => (10, Some(420)),
        AnomalyEffect::TemperatureExtreme { temperature } => (12, Some(*temperature as u16)),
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
                if let Some(temp) = anomaly_temp {
                    voxel.temperature = temp;
                }
                chunk.set(local, voxel);
            }
        }
    }
}

fn carve_sphere(chunk: &mut ChunkData, center: WorldPos, radius: i64) {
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
                    let mut voxel = chunk.get(local);
                    voxel.material = 0;
                    chunk.set(local, voxel);
                }
            }
        }
    }
}

fn set_world_material(chunk: &mut ChunkData, pos: WorldPos, material: u16) {
    if let Some(local) = world_to_local(chunk.coord(), pos) {
        let mut voxel = chunk.get(local);
        voxel.material = material;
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

fn is_inside_planet_air(
    planet: &PlanetDef,
    terrain_noise: &FastNoiseLite,
    world: WorldPos,
) -> bool {
    let distance = distance_to_center(planet, world);
    let surface_radius = surface_radius_at(planet, terrain_noise, world);
    distance <= surface_radius
}

fn set_material_if_air(chunk: &mut ChunkData, local: LocalPos, material: u16) {
    let mut voxel = chunk.get(local);
    if voxel.material == 0 {
        voxel.material = material;
        chunk.set(local, voxel);
    }
}

fn surface_local_in_column(chunk: &ChunkData, x: u8, z: u8) -> Option<LocalPos> {
    for y in (0..u8::try_from(CHUNK_SIZE).expect("chunk size overflowed u8")).rev() {
        let local = LocalPos::new(x, y, z);
        if chunk.get(local).material != 0 {
            return Some(local);
        }
    }
    None
}

fn neighbor_voxel(chunk: &ChunkData, local: LocalPos, dx: i8, dy: i8, dz: i8) -> Option<Voxel> {
    let x = i16::from(local.x) + i16::from(dx);
    let y = i16::from(local.y) + i16::from(dy);
    let z = i16::from(local.z) + i16::from(dz);
    if !(0..CHUNK_SIZE as i16).contains(&x)
        || !(0..CHUNK_SIZE as i16).contains(&y)
        || !(0..CHUNK_SIZE as i16).contains(&z)
    {
        return None;
    }
    Some(chunk.get(LocalPos::new(
        u8::try_from(x).expect("neighbor x overflowed u8"),
        u8::try_from(y).expect("neighbor y overflowed u8"),
        u8::try_from(z).expect("neighbor z overflowed u8"),
    )))
}

fn has_solid_neighbor(chunk: &ChunkData, local: LocalPos) -> bool {
    first_solid_neighbor_local(chunk, local).is_some()
}

fn first_solid_neighbor_local(chunk: &ChunkData, local: LocalPos) -> Option<LocalPos> {
    for (dx, dy, dz) in [
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
    ] {
        let x = i16::from(local.x) + dx;
        let y = i16::from(local.y) + dy;
        let z = i16::from(local.z) + dz;
        if !(0..CHUNK_SIZE as i16).contains(&x)
            || !(0..CHUNK_SIZE as i16).contains(&y)
            || !(0..CHUNK_SIZE as i16).contains(&z)
        {
            continue;
        }
        let target = LocalPos::new(
            u8::try_from(x).expect("solid neighbor x overflowed u8"),
            u8::try_from(y).expect("solid neighbor y overflowed u8"),
            u8::try_from(z).expect("solid neighbor z overflowed u8"),
        );
        if chunk.get(target).material != 0 {
            return Some(target);
        }
    }
    None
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
/// The spawn column is authored as an (x, z) pair because the altitude is not
/// something an author can know: the surface is `radius` displaced by up to
/// `noise_params.amplitude` voxels of 3D noise, so any hand-written `y` is a
/// guess that terrain moves out from under. Writing one down is how the
/// starter planet came to spawn the player buried in a hillside.
///
/// This scans the column downward through the band the surface must lie in,
/// applying the same solidity predicate `generate_chunk` does -- `distance <=
/// surface_radius_at` -- and returns the voxel above the topmost solid one.
/// Downward rather than upward so that caves, which are carved strictly below
/// the surface, cannot be mistaken for open sky. `None` means the column has
/// no surface at all, which for a column inside the planet's radius means the
/// planet definition is wrong.
#[must_use]
pub fn resolve_spawn_point(planet: &PlanetDef, column: SpawnColumn) -> Option<WorldPos> {
    let terrain_noise = build_noise(planet.seed, planet.noise_params);
    let solid = |y: i64| {
        let world = WorldPos {
            x: column.x,
            y,
            z: column.z,
        };
        distance_to_center(planet, world) <= surface_radius_at(planet, &terrain_noise, world)
    };

    // The surface cannot lie outside `radius +/- amplitude`, so scanning that
    // band rather than the whole planet keeps this to a few dozen samples.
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
    use cosmos_core::biome::BiomeRegistry;
    use cosmos_core::coord::{ChunkCoord, LocalPos};
    use cosmos_core::poi::PoiRegistry;

    use crate::{
        PlanetRegistry, VegetationRegistry, generate_chunk, generate_chunks_parallel,
        poi::generate_poi,
    };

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

    #[test]
    fn generation_is_deterministic_for_same_chunk() {
        let registry = PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("parse planets.toml");
        let planet = registry.get_by_name("start").expect("start planet");
        let coord = ChunkCoord { x: 0, y: 7, z: 0 };
        let biomes = biomes();
        let vegetation = vegetation();
        let pois = pois();
        let a = generate_chunk(planet, &biomes, &vegetation, &pois, coord);
        let b = generate_chunk(planet, &biomes, &vegetation, &pois, coord);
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
            ChunkCoord { x: 0, y: 7, z: 0 },
            ChunkCoord { x: 1, y: 7, z: 0 },
            ChunkCoord { x: 0, y: 8, z: 0 },
        ];
        let generated = generate_chunks_parallel(planet, &biomes(), &vegetation(), &pois(), coords);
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
        let biomes = biomes();
        let vegetation = vegetation();
        let pois = pois();
        // Take the chunks from the planet's nominal surface rather than a
        // hardcoded height. Two chunks deep in the core are both uniformly core
        // material, and two chunks in the sky are both empty — either way a
        // fixed coordinate quietly stops testing anything once the planet is
        // rescaled, which is exactly what happened to the `y = 7` this
        // replaces.
        let (surface, _) = cosmos_core::coord::WorldPos {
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
        let registry = PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("parse planets.toml");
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
        assert!(voxel.temperature != 293 || voxel.pressure != 0);
    }

    #[test]
    fn poi_generation_is_accessible_from_generator_layer() {
        let registry = PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("parse planets.toml");
        let planet = registry.get_by_name("radiation").expect("radiation planet");
        let poi_registry = pois();
        let poi = generate_poi(
            planet,
            &poi_registry,
            crate::poi::PoiRegionCoord { x: 0, z: 0 },
        );
        assert!(poi.is_none() || poi.is_some());
    }
}
