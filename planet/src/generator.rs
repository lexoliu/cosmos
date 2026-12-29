mod region;

pub use region::{SurfaceRegion, surface_region};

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
use rustc_hash::{FxHashMap, FxHashSet};

use crate::planet::{CaveParams, NoiseParams, PlanetDef, PlanetKind, SpawnColumn};
use crate::poi::{
    RuinVoxelKind, anomaly_region_from_instance, generate_bsp_ruin_plan, local_to_world_pos,
    poi_instances_for_chunk,
};
use crate::vegetation::{
    MAX_TREE_EXTENT_M, TreeAnchor, VegetationRegistry, generate_tree_skeleton,
    rasterise_tree_in_chunk, tree_may_intersect_chunk,
};

/// Reference atmospheric pressure (1 atm) in pascals for ideal-gas density scaling.
pub const REFERENCE_PRESSURE_PA: f32 = STANDARD_ATMOSPHERE_PASCAL;
/// Reference temperature (20 °C) in kelvin for ideal-gas density scaling.
pub const REFERENCE_TEMPERATURE_K: f32 = 293.15;
/// Maximum density of fresh water at 3.98 °C under one atmosphere.
const DENSITY_MAXIMUM_K: f32 = 277.13;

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
const SALT_SHALLOW_ORE_VEIN: u64 = 0x0AE0_5EA1_0007_0007;
/// Minimum depth below the terrain surface (in metres/voxels) where shallow ore veins appear.
const SHALLOW_ORE_MIN_DEPTH: i64 = 6;
/// Fraction of 2×2×2 subsurface cells below [`SHALLOW_ORE_MIN_DEPTH`] populated with biome ore veins.
const SHALLOW_ORE_VEIN_CHANCE: f32 = 0.045;
const SALT_TREE_JX: u64 = 0x72EE_0001_A531_ACE0;
const SALT_TREE_JY: u64 = 0x72EE_0002_B00C_F00D;
const SALT_TREE_JZ: u64 = 0x72EE_0003_C1D0_5EED;
const SALT_TREE_DENSITY: u64 = 0x72EE_0004_DE45_1710;
const SALT_TREE_PRIO: u64 = 0x72EE_0005_9102_1733;
const TREE_POISSON_CELL_M: i64 = 4;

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
    relief: FastNoiseLite,
    vents: FastNoiseLite,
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

        // A relief province spans roughly eight local terrain wavelengths.
        let relief = build_biome_noise(seed.wrapping_add(83), params.frequency / 8.0);
        // One volcanic or impact centre per two terrain wavelengths.
        let mut vents = build_biome_noise(seed.wrapping_add(97), params.frequency * 0.5);
        vents.set_noise_type(Some(NoiseType::Cellular));
        vents.set_cellular_distance_function(Some(CellularDistanceFunction::Euclidean));
        vents.set_cellular_return_type(Some(CellularReturnType::Distance));
        Self {
            height,
            relief,
            vents,
            warp,
            core,
        }
    }
}

/// Generate the terrain, atmosphere, sea, caves, vegetation, and static POIs
/// for chunk `coord` on `planet`.
#[must_use]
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
        chunk.fill_voxel(vacuum);
        return chunk;
    }

    let terrain_noise = TerrainNoise::new(planet.seed, planet.noise_params);
    let cave_noise = build_cave_noise(planet.seed.wrapping_add(17), planet.cave_params);
    let biome_sampler = BiomeSampler::new(planet);
    let planet_biomes = PlanetBiomes::new(planet, biomes);

    let (surface_radii, has_surface_or_interior) = fill_chunk_terrain_and_atmosphere(
        &mut chunk,
        planet,
        &terrain_noise,
        &cave_noise,
        &biome_sampler,
        &planet_biomes,
        coord,
    );

    if has_surface_or_interior {
        decorate_caves(
            &mut chunk,
            planet,
            biomes,
            &surface_radii,
            &biome_sampler,
            coord,
        );
    }
    stamp_surface_vegetation(
        &mut chunk,
        planet,
        biomes,
        vegetation,
        &terrain_noise,
        &cave_noise,
        &surface_radii,
        &biome_sampler,
        has_surface_or_interior,
        coord,
    );
    stamp_pois(&mut chunk, planet, biomes, pois, coord);
    chunk
}

fn surface_cover(planet: &PlanetDef, biome: &BiomeDef, surface_radius: f64) -> MaterialId {
    let Some(sea) = planet.sea_level else {
        return biome.surface_material;
    };
    #[expect(
        clippy::cast_precision_loss,
        reason = "planetary radii fit in f64 metres"
    )]
    let depth = sea as f64 - surface_radius;
    // The outer metre above water is the swash zone. Waves sort coarse
    // sediment in the first three metres below it, with finer deposits beyond.
    if depth < -1.0 {
        biome.surface_material
    } else if depth <= 3.0 {
        biome.shore_material
    } else {
        biome.seabed_material
    }
}

fn sea_voxel(planet: &PlanetDef, sample: &SurfaceSample<'_>, depth_m: f32, basin_m: f32) -> Voxel {
    let mut temperature = sample.temperature_k;
    if let Some(ice) = planet.sea_ice {
        let melting = cosmos_simulate::FREEZING_POINT_WATER_K;
        // One-phase Stefan solution for conductive growth. A shallow basin can
        // freeze to the bed while a deeper one retains water under the same sky.
        let cooling = (melting - temperature).max(0.0);
        let thickness = (ice.depth_squared_per_kelvin * cooling).sqrt();
        if depth_m < thickness {
            let kelvin = cooling.mul_add(depth_m / thickness, temperature);
            return Voxel::new(
                ice.material,
                VACUUM_MATERIAL_ID,
                0,
                kelvin,
                sample.pressure_pa,
            );
        }
        // Inverse winter stratification over the liquid column.
        if temperature < DENSITY_MAXIMUM_K {
            let top = temperature.max(melting);
            let fraction = (depth_m - thickness) / (basin_m - thickness);
            temperature = (DENSITY_MAXIMUM_K - top).mul_add(fraction, top);
            // Rounding to the nearest stored temperature must not leave the
            // first liquid cell below the melting point on the first tick.
            temperature =
                temperature.max(melting + 0.5 / cosmos_core::voxel::TEMPERATURE_UNITS_PER_KELVIN);
        }
    }
    Voxel::new(
        VACUUM_MATERIAL_ID,
        planet.sea_material,
        u8::MAX,
        temperature,
        sample.pressure_pa,
    )
}

fn fill_chunk_terrain_and_atmosphere(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    terrain_noise: &TerrainNoise,
    cave_noise: &FastNoiseLite,
    biome_sampler: &BiomeSampler,
    planet_biomes: &PlanetBiomes<'_>,
    coord: ChunkCoord,
) -> (Vec<f64>, bool) {
    #[expect(
        clippy::cast_precision_loss,
        reason = "planetary radius and atmosphere height fit within f64 52-bit mantissa"
    )]
    let (radius_f64, outer_atmosphere_r) = (
        planet.radius as f64,
        if planet.has_atmosphere {
            (planet.radius + planet.atmosphere_height) as f64
        } else {
            planet.radius as f64
        },
    );

    let mut surface_radii = vec![0.0_f64; CHUNK_VOLUME];
    let mut has_surface_or_interior = false;
    let core_upper_bound = radius_f64.mul_add(0.30, (radius_f64 * 0.02).min(64.0)) + 1.0;

    for (index, cached_surface_radius) in surface_radii.iter_mut().enumerate() {
        let local = LocalPos::from_index(index);
        let world = coord.to_world_pos(local);
        let (distance, r_hat) = radial_distance_and_unit(planet, world);
        let surface_radius = surface_radius_from_unit(planet, terrain_noise, r_hat);
        *cached_surface_radius = surface_radius;
        if distance <= surface_radius + 2.0 {
            has_surface_or_interior = true;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "sea level radius fits within f64 52-bit mantissa"
        )]
        let sea = planet
            .sea_level
            .map(|r| r as f64)
            .filter(|&r| distance > surface_radius && distance <= r);
        let in_atmo = planet.has_atmosphere && distance < outer_atmosphere_r;
        if distance > surface_radius && sea.is_none() && !in_atmo {
            chunk.set_bulk_at(
                index,
                Voxel::VACUUM.with_temperature_kelvin(DEEP_SPACE_TEMP_K),
            );
            continue;
        }
        let core_radius = if distance <= core_upper_bound {
            core_radius_from_unit(planet, terrain_noise, r_hat)
        } else {
            0.0
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "depth below surface is bounded by planet radius in i64"
        )]
        let depth_below_surface = (surface_radius - distance).floor() as i64;
        let sample =
            biome_sampler.sample_3d(planet, planet_biomes, r_hat, distance, surface_radius);

        let voxel = if distance <= surface_radius {
            let carve_cave = distance > core_radius
                && should_carve_cave(planet, cave_noise, world, depth_below_surface);
            if carve_cave {
                make_open_air_or_vacuum(planet, distance, sample.temperature_k)
            } else {
                let material = if distance < core_radius {
                    planet.core_material
                } else if depth_below_surface >= 1 {
                    // Only the outer metre receives the surface cover. A
                    // newly exposed lower voxel must show the subsoil.
                    select_subsurface_material(
                        planet.seed,
                        sample.biome,
                        world,
                        depth_below_surface,
                    )
                } else {
                    surface_cover(planet, sample.biome, surface_radius)
                };
                Voxel::new(
                    material,
                    VACUUM_MATERIAL_ID,
                    0,
                    sample.temperature_k,
                    sample.pressure_pa,
                )
            }
        } else if let Some(level) = sea {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "local depths fit in f32 metres"
            )]
            let (depth, basin) = ((level - distance) as f32, (level - surface_radius) as f32);
            sea_voxel(planet, &sample, depth, basin)
        } else {
            make_open_air_or_vacuum(planet, distance, sample.temperature_k)
        };

        chunk.set_bulk_at(index, voxel);
    }

    chunk.mark_all_l1_dirty();
    chunk.reclaim_ext_if_default();
    (surface_radii, has_surface_or_interior)
}

/// Evaluate exact terrain surface radius along unit direction `r_hat`.
#[must_use]
pub(crate) fn surface_radius_for_unit(planet: &PlanetDef, r_hat: [f64; 3]) -> f64 {
    let terrain_noise = TerrainNoise::new(planet.seed, planet.noise_params);
    surface_radius_from_unit(planet, &terrain_noise, r_hat)
}

impl PlanetDef {
    /// Outward cardinal axis, with the same tie break used for vegetation growth.
    #[must_use]
    pub const fn surface_up(&self, pos: WorldPos) -> cosmos_core::direction::Direction {
        cosmos_core::direction::Direction::radial_up(self.center, pos)
    }

    /// Nearest outward voxel step, using the terrain generator's axis tie break.
    #[must_use]
    pub fn radial_up_step(&self, pos: WorldPos) -> [i64; 3] {
        let (x, y, z) = self.surface_up(pos).offset();
        [i64::from(x), i64::from(y), i64::from(z)]
    }

    /// Apply two tangent offsets and an outward displacement in voxel metres.
    #[must_use]
    pub fn habitat_offset(&self, pos: WorldPos, east: i64, height: i64, north: i64) -> WorldPos {
        self.surface_up(pos)
            .surface_offset(pos, east, height, north)
    }

    /// Height above the sea or nominal radius of a dry planet, rounded to metres.
    #[must_use]
    pub fn altitude_m(&self, pos: WorldPos) -> i64 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "planet-relative voxel distance fits i64"
        )]
        let radius = radial_distance_and_unit(self, pos).0.round() as i64;
        radius - self.sea_level.unwrap_or(self.radius)
    }

    /// Local terrain or sea surface beneath an observer. The axis-aligned
    /// column follows voxel gravity, including on an oblique hillside.
    #[must_use]
    pub fn exterior_position(&self, observer: WorldPos) -> WorldPos {
        let (distance, radial) = radial_distance_and_unit(self, observer);
        let terrain = surface_radius_for_unit(self, radial);
        #[expect(
            clippy::cast_precision_loss,
            reason = "planet radii fit exactly in f64"
        )]
        let exterior = self
            .sea_level
            .map_or(terrain, |sea| terrain.max(sea as f64));
        let height = column_height(distance, radial, exterior);
        self.habitat_offset(observer, 0, height, 0)
    }

    /// Probe a habitat near a group anchor, returning candidates in surface-first order.
    #[must_use]
    pub fn habitat_column(
        &self,
        biomes: &BiomeRegistry,
        def: &cosmos_core::creature::CreatureDef,
        anchor: WorldPos,
        bits: u64,
        first: bool,
    ) -> Option<[WorldPos; 6]> {
        let radius = if first {
            8 + i64::from(bits.to_le_bytes()[0] % 17)
        } else {
            2 + i64::from(bits.to_le_bytes()[0] % 4)
        };
        let side = (bits >> 8).cast_signed().rem_euclid(radius * 2 + 1) - radius;
        let (a, b) = match bits >> 62 {
            0 => (radius, side),
            1 => (-radius, side),
            2 => (side, radius),
            _ => (side, -radius),
        };
        let probe = self.habitat_offset(anchor, a, 0, b);
        let habitat = surface_habitat(self, biomes, probe);
        let [cold, hot] = def.spawn_conditions.temperature_range;
        if !habitat.biome.creature_species.contains(&def.name)
            || !(cold..=hot).contains(&habitat.temperature_k)
        {
            return None;
        }
        let (distance, radial) = radial_distance_and_unit(self, probe);
        let surface = column_height(distance, radial, habitat.radius_m);
        Some([1, 0, 2, -1, 3, -2].map(|height| self.habitat_offset(probe, 0, surface + height, 0)))
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "planet-relative terrain displacement fits i64"
)]
fn column_height(distance: f64, radial: [f64; 3], target: f64) -> i64 {
    let projection = radial.into_iter().map(f64::abs).fold(0., f64::max);
    ((target - distance) / projection).round() as i64
}

/// Climate and surface geometry along the radial direction of a world position.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceHabitat<'a> {
    /// Exterior terrain radius in metres, before vegetation and structures.
    pub radius_m: f64,
    /// Surface biome selected by the terrain generator.
    pub biome: &'a BiomeDef,
    /// Ambient temperature at the surface in kelvin.
    pub temperature_k: f32,
    /// Local moisture used by the Whittaker biome classifier, in [0, 1].
    pub moisture: f32,
}

/// Query the generated habitat without loading a chunk or changing simulation state.
#[must_use]
pub fn surface_habitat<'a>(
    planet: &PlanetDef,
    biomes: &'a BiomeRegistry,
    position: WorldPos,
) -> SurfaceHabitat<'a> {
    let (_, direction) = radial_distance_and_unit(planet, position);
    surface_sampler(planet, biomes)(direction)
}

/// Resolve noise fields and biome references once for a batch of unit radial
/// directions, such as the cells of the atmospheric circulation grid.
pub fn surface_sampler<'a>(
    planet: &PlanetDef,
    biomes: &'a BiomeRegistry,
) -> impl Fn([f64; 3]) -> SurfaceHabitat<'a> {
    let field = climate_sampler(planet, biomes);
    move |direction| {
        let (radius_m, sample) = field(direction);
        SurfaceHabitat {
            radius_m,
            biome: sample.biome,
            temperature_k: sample.temperature_k,
            moisture: sample.moisture,
        }
    }
}

fn radial_position(planet: &PlanetDef, raw_r_hat: [f64; 3], raw_surf_r: f64) -> WorldPos {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "planet-relative surface position fits in i64"
    )]
    WorldPos {
        x: planet.center.x + (raw_r_hat[0] * raw_surf_r).round() as i64,
        y: planet.center.y + (raw_r_hat[1] * raw_surf_r).round() as i64,
        z: planet.center.z + (raw_r_hat[2] * raw_surf_r).round() as i64,
    }
}

fn climate_sampler<'a>(
    planet: &PlanetDef,
    biomes: &'a BiomeRegistry,
) -> impl Fn([f64; 3]) -> (f64, SurfaceSample<'a>) {
    let terrain = TerrainNoise::new(planet.seed, planet.noise_params);
    let climate = BiomeSampler::new(planet);
    let table = PlanetBiomes::new(planet, biomes);
    move |direction| {
        let radius_m = surface_radius_from_unit(planet, &terrain, direction);
        let sample = climate.sample_3d(planet, &table, direction, radius_m, radius_m);
        (radius_m, sample)
    }
}

/// One radial sample of the exterior surface, averaged over a forest stand.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceCover {
    /// Visible terrain, water or ice.
    pub material: MaterialId,
    /// Canopy material and projected fraction of the underlying surface.
    pub canopy: Option<(MaterialId, f32)>,
    /// Elevation above the mean planetary radius, including the canopy.
    pub elevation_m: f32,
    /// Surface temperature before adding sea ice or tree cover, in kelvin.
    pub temperature_k: f32,
    /// Local moisture used for biome selection and plant growth, in [0, 1].
    pub moisture: f32,
}

impl SurfaceCover {
    /// Fraction of dry blades in the local ground cover, in [0, 1].
    #[must_use]
    pub fn grass_senescence(self) -> f32 {
        // Frost stops growth. Across the temperate band, evaporative
        // demand moves the lower moisture threshold up one band.
        let growth = |lo: f32, hi: f32, value: f32| {
            let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
            t * t * 2.0_f32.mul_add(-t, 3.0)
        };
        let thaw = growth(
            cosmos_simulate::FREEZING_POINT_WATER_K,
            TEMPERATE_K,
            self.temperature_k,
        );
        let heat = growth(TEMPERATE_K, TROPICAL_K, self.temperature_k);
        f32::mul_add(thaw, -growth(DRY_EDGE * heat, WET_EDGE, self.moisture), 1.0)
    }
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "radii are exact in f64, local relief fits in f32 metres"
)]
fn exposed_ground(planet: &PlanetDef, sample: &SurfaceSample<'_>, radius: f64) -> SurfaceCover {
    let (material, top) = if let Some(sea) = planet.sea_level
        && radius < sea as f64
    {
        let surface = sea_voxel(planet, sample, 0.0, (sea as f64 - radius) as f32);
        let material = if surface.material == VACUUM_MATERIAL_ID {
            surface.fluid_type
        } else {
            surface.material
        };
        (material, sea as f64)
    } else {
        (surface_cover(planet, sample.biome, radius), radius)
    };
    SurfaceCover {
        material,
        canopy: None,
        elevation_m: (top - planet.radius as f64) as f32,
        temperature_k: sample.temperature_k,
        moisture: sample.moisture,
    }
}

/// Sample visible cover without populating whole voxel chunks. Water and
/// plant growth follow the same climate and species limits as generation.
///
/// # Panics
///
/// Panics if the biome table names a missing plant or a species without growth stages.
#[expect(
    clippy::cast_precision_loss,
    reason = "radii are exact in f64, local relief fits in f32 metres"
)]
pub fn surface_cover_sampler(
    planet: &PlanetDef,
    biomes: &BiomeRegistry,
    vegetation: &VegetationRegistry,
) -> impl Fn([f64; 3]) -> SurfaceCover {
    let field = climate_sampler(planet, biomes);
    let density = vegetation_noise(planet);
    move |direction| {
        let (radius, sample) = field(direction);
        let mut cover = exposed_ground(planet, &sample, radius);
        let mean = planet.radius as f64;
        if !planet.has_atmosphere
            || sample.biome.vegetation_density == 0.0
            || planet
                .sea_level
                .is_some_and(|sea| radius <= sea as f64 + 0.5)
        {
            return cover;
        }
        let pos = radial_position(planet, direction, radius);
        if let Some(species) = select_species_3d(sample, vegetation, planet, pos) {
            let stage = species
                .growth_stages
                .last()
                .expect("validated plant growth stages");
            let leaves = species.canopy_algorithm.leaf_radius != 0;
            let (material, width) = if leaves {
                (species.leaf_material, stage.canopy_radius)
            } else {
                (species.trunk_material, species.lsystem.trunk_radius)
            };
            // Crown area divided by the square of the minimum spacing.
            let relative_radius = f32::from(width) / f32::from(species.min_spacing);
            let projected = std::f32::consts::PI * relative_radius * relative_radius;
            let fraction = (projected * tree_density(sample, &density, mean, direction)).min(1.0);
            cover.canopy = (fraction > 0.0).then_some((material, fraction));
            cover.elevation_m = fraction.mul_add(f32::from(stage.trunk_height), cover.elevation_m);
        }
        cover
    }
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

    #[expect(
        clippy::cast_precision_loss,
        reason = "planet-relative chunk bounds fit within f64 52-bit mantissa"
    )]
    let (closest_x, closest_y, closest_z, radius_f64, max_sea_r, max_atmo_r) = (
        (planet.center.x.clamp(min_x, max_x) - planet.center.x) as f64,
        (planet.center.y.clamp(min_y, max_y) - planet.center.y) as f64,
        (planet.center.z.clamp(min_z, max_z) - planet.center.z) as f64,
        planet.radius as f64,
        planet.sea_level.map_or(0.0, |sea| sea as f64),
        if planet.has_atmosphere {
            (planet.radius + planet.atmosphere_height) as f64
        } else {
            0.0
        },
    );
    let min_dist_sq = closest_x.mul_add(
        closest_x,
        closest_y.mul_add(closest_y, closest_z * closest_z),
    );

    let max_terrain_r = radius_f64 + f64::from(planet.noise_params.amplitude) + 2.0;
    let bound = max_terrain_r.max(max_sea_r).max(max_atmo_r);
    min_dist_sq > bound * bound
}

fn sample_cave_noise(
    params: CaveParams,
    cave_noise: &FastNoiseLite,
    planet: &PlanetDef,
    world: WorldPos,
) -> f32 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "fastnoise-lite 3D sampling takes f32 coordinates"
    )]
    let (rx, ry, rz) = (
        (world.x - planet.center.x) as f32,
        (world.y - planet.center.y) as f32,
        (world.z - planet.center.z) as f32,
    );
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
#[must_use]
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
    temperature: FastNoiseLite,
    moisture: FastNoiseLite,
    vegetation: FastNoiseLite,
}

#[derive(Debug, Clone, Copy)]
struct SurfaceSample<'a> {
    biome: &'a BiomeDef,
    insolation: f32,
    moisture: f32,
    temperature_k: f32,
    pressure_pa: f32,
}

impl BiomeSampler {
    fn new(planet: &PlanetDef) -> Self {
        Self {
            temperature: build_biome_noise(planet.seed.wrapping_add(101), 0.0018),
            moisture: build_biome_noise(planet.seed.wrapping_add(202), 0.0032),
            vegetation: vegetation_noise(planet),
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
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "planetary radius fits in f64 and fastnoise-lite expects f32 unit-sphere samples"
        )]
        let (sx, sy, sz) = {
            let r = planet.radius as f64;
            (
                (r_hat[0] * r) as f32,
                (r_hat[1] * r) as f32,
                (r_hat[2] * r) as f32,
            )
        };

        let temperature_signal = f32::midpoint(self.temperature.get_noise_3d(sx, sy, sz), 1.0);
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "sea level delta is bounded and used as normalized f32 coastal blend"
        )]
        let ocean_influence = planet.sea_level.map_or(0.0, |sea_r| {
            ((sea_r as f64 - surface_radius + 24.0) as f32 / 48.0).clamp(0.0, 1.0)
        });
        let moisture = f32::midpoint(self.moisture.get_noise_3d(sx, sy, sz), 1.0);

        let spin_axis = planet.spin_axis();
        let sin_lat = r_hat[0]
            .mul_add(
                spin_axis[0],
                r_hat[1].mul_add(spin_axis[1], r_hat[2] * spin_axis[2]),
            )
            .clamp(-1.0, 1.0);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "cos^2(lat) is clamped to [0.0, 1.0]"
        )]
        let cos_sq_lat = sin_lat.mul_add(-sin_lat, 1.0).clamp(0.0, 1.0) as f32;
        // Global spherical mean of cos^2(lat) is 2/3, so centering around 2/3
        // keeps the planetary average equal to `planet.surface_temperature_k`.
        let insolation_offset_k = (cos_sq_lat - (2.0 / 3.0)) * POLE_EQUATOR_INSOLATION_SPAN_K;

        // Subsiding air around 30 degrees latitude dries the subtropics.
        // Coastal evaporation moderates the dry belt.
        let dry_belt = (cos_sq_lat - 0.75).abs().mul_add(-4.0, 1.0).max(0.0);
        let humidity = moisture
            .mul_add(0.85, 0.12f32.mul_add(-dry_belt, 0.25 * ocean_influence))
            .clamp(0.0, 1.0);
        // A dry atmosphere lacks the reservoir supplying the coastal cycle.
        let moisture_signal = match planet.planet_kind {
            PlanetKind::Starter | PlanetKind::Frozen => humidity,
            PlanetKind::Desert => humidity * 0.20,
            PlanetKind::Volcanic
            | PlanetKind::Radiation
            | PlanetKind::AsteroidBelt
            | PlanetKind::GasGiant => 0.0,
        };
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "terrain height relative to sea level fits in f32 metres"
        )]
        let elevation =
            (surface_radius - planet.sea_level.unwrap_or(planet.radius) as f64).max(0.0) as f32;
        let lowland = (temperature_signal - 0.5)
            .mul_add(32.0, planet.surface_temperature_k + insolation_offset_k);
        let surface_temp_k = TROPOSPHERIC_LAPSE_RATE_K_PER_M.mul_add(-elevation, lowland);

        let insolation = cos_sq_lat.sqrt();
        let tidal = planet.sea_level.is_some() && elevation <= f32::from(PROP_ROOT_REACH_M);
        let biome = planet_biomes.resolve(surface_temp_k, moisture_signal, insolation, tidal);
        let blended_surface_temp_k =
            (biome.base_temperature - surface_temp_k).mul_add(0.35, surface_temp_k);

        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "altitude above surface fits in f64/f32"
        )]
        let altitude_above_ref_m = {
            let reference_radius = planet
                .sea_level
                .map_or(surface_radius, |sea_r| surface_radius.max(sea_r as f64));
            (distance - reference_radius).max(0.0) as f32
        };
        let temperature_k = TROPOSPHERIC_LAPSE_RATE_K_PER_M
            .mul_add(-altitude_above_ref_m, blended_surface_temp_k)
            .clamp(DEEP_SPACE_TEMP_K, MAX_ENCODABLE_TEMPERATURE_KELVIN);

        let pressure_pa = barometric_pressure_pa(planet, distance);

        SurfaceSample {
            biome,
            insolation,
            moisture: moisture_signal,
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
    fn resolve(
        &self,
        target_temperature: f32,
        target_moisture: f32,
        insolation: f32,
        tidal: bool,
    ) -> &'a BiomeDef {
        let class = whittaker_class(target_temperature, target_moisture, insolation, tidal);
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
    (biome.precipitation - target_moisture)
        .abs()
        .mul_add(60.0, (biome.base_temperature - target_temperature).abs())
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

// Mangrove stilt roots can bridge the two metres above the local water table.
const PROP_ROOT_REACH_M: u8 = 2;

// Shared boundaries of the Whittaker bands. The vegetation response is
// continuous on either side of each boundary.
const DRY_EDGE: f32 = 0.33;
const WET_EDGE: f32 = 0.66;
const TEMPERATE_K: f32 = 280.0;
const TROPICAL_K: f32 = 305.0;

fn whittaker_class(temperature: f32, moisture: f32, insolation: f32, tidal: bool) -> usize {
    let dry = moisture < DRY_EDGE;
    let wet = moisture >= WET_EDGE;
    let moisture_band = usize::from(!dry) + usize::from(wet);
    let (thermal, water) = if temperature >= TROPICAL_K {
        (0, moisture_band)
    } else if temperature >= TEMPERATE_K {
        // Rain on a well-drained upland supports forest. Swamps also
        // require a water table within reach of the roots.
        (
            1,
            if tidal {
                moisture_band
            } else {
                moisture_band.min(1)
            },
        )
    } else if temperature < 245.0 {
        // Permanent ice accumulates only where precipitation sustains it.
        (3, if wet { 2 } else { 0 })
    } else if dry || temperature < 255.0 || insolation < 0.35 {
        // The frost pine seedling sets the thermal and noon-light limits
        // of the forest. The exposed polar fringe above it is tundra.
        (2, 0)
    } else if !wet && temperature < 265.0 {
        // Open taiga occupies the cold half of the range between its
        // 260 K climate centre and the 270 K boreal forest centre.
        (3, 1)
    } else {
        (2, moisture_band)
    };
    thermal * 3 + water
}

/// Radial barometric pressure `P(d) = P0 * exp(-max(d - R, 0) / H)` in pascals.
#[must_use]
pub(crate) fn barometric_pressure_pa(planet: &PlanetDef, distance_m: f64) -> f32 {
    if !planet.has_atmosphere {
        return 0.0;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "planetary radius and atmosphere height fit within f64 52-bit mantissa"
    )]
    let (radius_f64, outer) = (
        planet.radius as f64,
        (planet.radius + planet.atmosphere_height) as f64,
    );
    if distance_m >= outer {
        return 0.0;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "altitude inside atmosphere fits in f32"
    )]
    let altitude_m = (distance_m - radius_f64).max(0.0) as f32;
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
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "normalized is clamped to [0.0, 1.0] so product fits in 0..=255"
    )]
    let level = (normalized * f32::from(u8::MAX)).round() as u8;
    level.max(1)
}

fn radial_distance_and_unit(planet: &PlanetDef, world: WorldPos) -> (f64, [f64; 3]) {
    #[expect(
        clippy::cast_precision_loss,
        reason = "planet-relative coordinates fit within f64 52-bit mantissa"
    )]
    let (dx, dy, dz) = (
        (world.x - planet.center.x) as f64,
        (world.y - planet.center.y) as f64,
        (world.z - planet.center.z) as f64,
    );
    let d = dx.mul_add(dx, dy.mul_add(dy, dz * dz)).sqrt();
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
        a[1].mul_add(b[2], -(a[2] * b[1])),
        a[2].mul_add(b[0], -(a[0] * b[2])),
        a[0].mul_add(b[1], -(a[1] * b[0])),
    ]
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let len = v[0].mul_add(v[0], v[1].mul_add(v[1], v[2] * v[2])).sqrt();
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
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "planetary radius fits in f64 and fastnoise-lite expects f32 unit-sphere samples"
    )]
    let (r, sx, sy, sz) = {
        let r = planet.radius as f64;
        (
            r,
            (r_hat[0] * r) as f32,
            (r_hat[1] * r) as f32,
            (r_hat[2] * r) as f32,
        )
    };
    let (wx, wy, wz) = if planet.noise_params.amplitude > 0.0 {
        terrain_noise.warp.domain_warp_3d(sx, sy, sz)
    } else {
        (sx, sy, sz)
    };
    let detail = terrain_noise.height.get_noise_3d(wx, wy, wz);
    let province = terrain_noise.relief.get_noise_3d(sx, sy, sz);
    // Incised valleys and ridges in uplifted terrain, gentler deposition
    // in basins. Blend continuously to keep coastline and slope transitions.
    let uplift = province.max(0.0);
    let ridge = 2.0f32.mul_add(-detail.abs(), 1.0);
    let plain = detail.mul_add(0.68, province * 0.32);
    let weathered = uplift.mul_add(ridge - plain, plain);
    let relief = match planet.planet_kind {
        PlanetKind::Starter => weathered,
        PlanetKind::Desert => {
            // A prevailing cross-equatorial wind drives asymmetric dunes.
            // Three quarters stoss slope and one quarter lee slip face.
            let [ax, ay, az] = planet.spin_axis();
            #[expect(
                clippy::cast_possible_truncation,
                reason = "surface noise uses f32 metres"
            )]
            let fetch =
                ax.mul_add(f64::from(wx), ay.mul_add(f64::from(wy), az * f64::from(wz))) as f32;
            let phase = (fetch * planet.noise_params.frequency * 2.0).rem_euclid(1.0);
            let dune = (phase / 0.75).min((1.0 - phase) / 0.25);
            // Sand accumulates in basins. Wind scours the high ridges bare.
            let sand = (0.5 - province).clamp(0.0, 1.0);
            sand.mul_add((dune - 0.5).mul_add(0.30, plain) - weathered, weathered)
        }
        PlanetKind::Frozen => {
            // Broad ice sheets bury low relief, with exposed nunataks above.
            let exposure = detail.abs().mul_add(0.5, province).clamp(0.0, 1.0);
            let sheet = province.mul_add(0.45, detail * 0.25);
            exposure.mul_add(weathered - sheet, sheet)
        }
        PlanetKind::Volcanic | PlanetKind::AsteroidBelt => {
            // Euclidean cellular distance is returned with a -1 offset.
            let radius = terrain_noise.vents.get_noise_3d(sx, sy, sz) + 1.0;
            if planet.planet_kind == PlanetKind::Volcanic {
                // Cinder cone with a collapsed central vent and a raised lip.
                let cone = (1.0 - radius / 0.48).max(0.0);
                let vent = (radius / 0.12).mul_add(-(radius / 0.12), 1.0).max(0.0);
                cone.mul_add(0.95, vent.mul_add(-0.62, weathered * 0.48))
            } else {
                // Excavated bowl, narrow ejecta rim, undisturbed far field.
                let x = radius / 0.26;
                let bowl = x.mul_add(-x, 1.0).max(0.0);
                let rim = (x - 1.0).abs().mul_add(-4.0, 1.0).max(0.0);
                bowl.mul_add(-0.58, rim.mul_add(0.16, plain * 0.65))
            }
        }
        PlanetKind::Radiation => {
            // Differential erosion exposes flat caps above incised gullies.
            let cap = (plain * 4.0).clamp(-1.0, 1.0);
            cap.mul_add(0.38, weathered * 0.52)
        }
        PlanetKind::GasGiant => plain,
    }
    .clamp(-1.0, 1.0);
    f64::from(relief).mul_add(f64::from(planet.noise_params.amplitude), r)
}

fn core_radius_from_unit(planet: &PlanetDef, terrain_noise: &TerrainNoise, r_hat: [f64; 3]) -> f64 {
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "core radius fits in f64 and fastnoise-lite expects f32 samples"
    )]
    let (core_base, core_amp, sx, sy, sz) = {
        let r = planet.radius as f64;
        let core_base = r * 0.30;
        let core_amp = (r * 0.02).min(64.0);
        (
            core_base,
            core_amp,
            (r_hat[0] * core_base) as f32,
            (r_hat[1] * core_base) as f32,
            (r_hat[2] * core_base) as f32,
        )
    };
    f64::from(terrain_noise.core.get_noise_3d(sx, sy, sz))
        .mul_add(core_amp, core_base)
        .max(0.0)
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
        #[expect(
            clippy::cast_possible_truncation,
            reason = "depth below surface fits in i64"
        )]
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
        populate_cave_lakes(
            chunk,
            planet,
            surface_radii,
            &is_original_solid,
            &mut is_cave_air,
            coord,
        );
    }

    // Pass 2: Radial speleothems (stalactites & stalagmites), cave ore
    // clusters, and bioluminescent floor fungi using independent salts.
    populate_cave_speleothems(
        chunk,
        planet,
        biomes,
        surface_radii,
        biome_sampler,
        &is_original_solid,
        &is_cave_air,
        coord,
    );
}

fn populate_cave_lakes(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    surface_radii: &[f64],
    is_original_solid: &[bool],
    is_cave_air: &mut [bool],
    coord: ChunkCoord,
) {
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
        if !is_snapshot_solid(is_original_solid, local, -up.0, -up.1, -up.2) {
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
            if let Some(basin) =
                collect_enclosed_basin(chunk, planet, surface_radii, coord, local, d_seed + depth)
            {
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

#[expect(
    clippy::too_many_arguments,
    reason = "internal cave decoration pass reads shared terrain snapshots"
)]
fn populate_cave_speleothems(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    biomes: &BiomeRegistry,
    surface_radii: &[f64],
    biome_sampler: &BiomeSampler,
    is_original_solid: &[bool],
    is_cave_air: &[bool],
    coord: ChunkCoord,
) {
    let planet_biomes = PlanetBiomes::new(planet, biomes);
    for (index, &cave_air) in is_cave_air.iter().enumerate().take(CHUNK_VOLUME) {
        if !cave_air {
            continue;
        }
        let local = LocalPos::from_index(index);
        let world = coord.to_world_pos(local);
        let (distance, r_hat) = radial_distance_and_unit(planet, world);
        let up = radial_cardinal_up(r_hat);
        let is_floor = is_snapshot_solid(is_original_solid, local, -up.0, -up.1, -up.2);
        let is_ceiling = is_snapshot_solid(is_original_solid, local, up.0, up.1, up.2);
        let wall_target = first_snapshot_solid_neighbor(is_original_solid, local);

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
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "len_roll is in [0, 1], so product is in 0..=3"
        )]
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
    neighbor_local(local, dx, dy, dz).is_some_and(|target| solid_mask[target.to_index()])
}

fn first_snapshot_solid_neighbor(solid_mask: &[bool], local: LocalPos) -> Option<LocalPos> {
    CARDINAL_OFFSETS
        .into_iter()
        .filter_map(|(dx, dy, dz)| neighbor_local(local, dx, dy, dz))
        .find(|target| solid_mask[target.to_index()])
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
            let n_local = neighbor_local(local, dx, dy, dz)?;
            let neighbor_world = coord.to_world_pos(n_local);
            let (nd, _) = radial_distance_and_unit(planet, neighbor_world);
            if nd > water_radius {
                continue;
            }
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
        #[expect(
            clippy::cast_possible_truncation,
            reason = "speleothem local coordinates are checked against 0..CHUNK_SIZE"
        )]
        let (tx, ty, tz) = (
            dir[0].mul_add(f64::from(step), f64::from(origin.x)).round() as i32,
            dir[1].mul_add(f64::from(step), f64::from(origin.y)).round() as i32,
            dir[2].mul_add(f64::from(step), f64::from(origin.z)).round() as i32,
        );
        let (Ok(ux), Ok(uy), Ok(uz)) = (u8::try_from(tx), u8::try_from(ty), u8::try_from(tz))
        else {
            break;
        };
        if usize::from(ux) >= CHUNK_SIZE
            || usize::from(uy) >= CHUNK_SIZE
            || usize::from(uz) >= CHUNK_SIZE
        {
            break;
        }
        let target = LocalPos::new(ux, uy, uz);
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

/// Enumerate all surviving spherical Poisson-disk tree anchors within the
/// `±1` chunk (`MAX_TREE_EXTENT_M`) halo around `coord`.
///
/// Guarantees `min_spacing` across chunk boundaries and all six planetary
/// hemispheres.
#[must_use]
pub fn sample_tree_anchors_for_chunk<'a>(
    planet: &PlanetDef,
    biomes: &BiomeRegistry,
    vegetation: &'a VegetationRegistry,
    coord: ChunkCoord,
) -> Vec<TreeAnchor<'a>> {
    if !planet.has_atmosphere || vegetation.is_empty() {
        return Vec::new();
    }
    let terrain_noise = TerrainNoise::new(planet.seed, planet.noise_params);
    let cave_noise = build_cave_noise(planet.seed.wrapping_add(17), planet.cave_params);
    let biome_sampler = BiomeSampler::new(planet);
    let planet_biomes = PlanetBiomes::new(planet, biomes);
    sample_tree_anchors_internal(
        planet,
        &planet_biomes,
        vegetation,
        &terrain_noise,
        &cave_noise,
        &biome_sampler,
        TreeArea::overlapping(coord),
    )
}

#[derive(Clone, Copy)]
struct CandidateTreeAnchor<'a> {
    cell: (i64, i64, i64),
    world_pos: WorldPos,
    r_hat: [f64; 3],
    surface_radius: f64,
    species: &'a VegetationSpeciesDef,
    priority: u64,
}

fn chunk_radial_bounds(planet: &PlanetDef, coord: ChunkCoord) -> (f64, f64) {
    let min_x = i64::from(coord.x) * CHUNK_SIZE_I64 - planet.center.x;
    let min_y = i64::from(coord.y) * CHUNK_SIZE_I64 - planet.center.y;
    let min_z = i64::from(coord.z) * CHUNK_SIZE_I64 - planet.center.z;
    let max_x = min_x + CHUNK_SIZE_I64 - 1;
    let max_y = min_y + CHUNK_SIZE_I64 - 1;
    let max_z = min_z + CHUNK_SIZE_I64 - 1;

    #[expect(
        clippy::cast_precision_loss,
        reason = "chunk bounds relative to planet center fit within f64 52-bit mantissa"
    )]
    let (cx, cy, cz, fx, fy, fz) = (
        0_i64.clamp(min_x, max_x) as f64,
        0_i64.clamp(min_y, max_y) as f64,
        0_i64.clamp(min_z, max_z) as f64,
        min_x.abs().max(max_x.abs()) as f64,
        min_y.abs().max(max_y.abs()) as f64,
        min_z.abs().max(max_z.abs()) as f64,
    );
    let min_d = cx.mul_add(cx, cy.mul_add(cy, cz * cz)).sqrt();
    let max_d = fx.mul_add(fx, fy.mul_add(fy, fz * fz)).sqrt();
    (min_d, max_d)
}

// A voxel chunk needs overhanging branches. A region visits every
// root chunk and projects the whole tree once, including its overhang.
#[derive(Clone, Copy)]
struct TreeArea {
    coord: ChunkCoord,
    reach_m: f32,
}

impl TreeArea {
    const fn overlapping(coord: ChunkCoord) -> Self {
        Self {
            coord,
            reach_m: MAX_TREE_EXTENT_M,
        }
    }
}

fn sample_tree_anchors_internal<'a>(
    planet: &PlanetDef,
    planet_biomes: &PlanetBiomes<'_>,
    vegetation: &'a VegetationRegistry,
    terrain_noise: &TerrainNoise,
    cave_noise: &FastNoiseLite,
    biome_sampler: &BiomeSampler,
    area: TreeArea,
) -> Vec<TreeAnchor<'a>> {
    if !planet.has_atmosphere || vegetation.is_empty() {
        return Vec::new();
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "planetary radius fits within f64 52-bit mantissa"
    )]
    let radius_f64 = planet.radius as f64;
    let surface_min = radius_f64 - f64::from(planet.noise_params.amplitude) - 4.0;
    let surface_max = radius_f64 + f64::from(planet.noise_params.amplitude) + 4.0;
    let coord = area.coord;
    let halo_f = f64::from(area.reach_m) + 2.0;
    let (chunk_min_d, chunk_max_d) = chunk_radial_bounds(planet, coord);
    if chunk_max_d < surface_min - halo_f || chunk_min_d > surface_max + halo_f {
        return Vec::new();
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "MAX_TREE_EXTENT_M is 28 m, well within i64"
    )]
    let halo_m = area.reach_m.ceil() as i64;
    let conflict_m = i64::from(vegetation.max_min_spacing().max(4));
    let total_pad = halo_m + conflict_m;

    let candidates = collect_tree_candidates(
        planet,
        planet_biomes,
        vegetation,
        terrain_noise,
        cave_noise,
        biome_sampler,
        coord,
        total_pad,
        surface_min,
        surface_max,
    );

    filter_surviving_tree_anchors(&candidates, conflict_m, &area)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal candidate collection carries precomputed surface bounds and noise samplers"
)]
fn collect_tree_candidates<'a>(
    planet: &PlanetDef,
    planet_biomes: &PlanetBiomes<'_>,
    vegetation: &'a VegetationRegistry,
    terrain_noise: &TerrainNoise,
    cave_noise: &FastNoiseLite,
    biome_sampler: &BiomeSampler,
    coord: ChunkCoord,
    total_pad: i64,
    surface_min: f64,
    surface_max: f64,
) -> FxHashMap<(i64, i64, i64), CandidateTreeAnchor<'a>> {
    let rel_min_x = i64::from(coord.x) * CHUNK_SIZE_I64 - planet.center.x - total_pad;
    let rel_max_x =
        i64::from(coord.x) * CHUNK_SIZE_I64 + CHUNK_SIZE_I64 - 1 - planet.center.x + total_pad;
    let rel_min_y = i64::from(coord.y) * CHUNK_SIZE_I64 - planet.center.y - total_pad;
    let rel_max_y =
        i64::from(coord.y) * CHUNK_SIZE_I64 + CHUNK_SIZE_I64 - 1 - planet.center.y + total_pad;
    let rel_min_z = i64::from(coord.z) * CHUNK_SIZE_I64 - planet.center.z - total_pad;
    let rel_max_z =
        i64::from(coord.z) * CHUNK_SIZE_I64 + CHUNK_SIZE_I64 - 1 - planet.center.z + total_pad;

    let cell_size = TREE_POISSON_CELL_M;
    #[expect(
        clippy::cast_precision_loss,
        reason = "TREE_POISSON_CELL_M is 4, exact in f64"
    )]
    let cell_size_f = cell_size as f64;
    let half_diag = cell_size_f * 0.866_025_403_8;

    let cell_ranges = [
        (rel_min_x, rel_max_x),
        (rel_min_y, rel_max_y),
        (rel_min_z, rel_max_z),
    ]
    .map(|(lo, hi)| lo.div_euclid(cell_size)..=hi.div_euclid(cell_size));

    let mut candidates: FxHashMap<(i64, i64, i64), CandidateTreeAnchor<'a>> = FxHashMap::default();

    for cz in cell_ranges[2].clone() {
        for cy in cell_ranges[1].clone() {
            for cx in cell_ranges[0].clone() {
                if let Some(candidate) = evaluate_tree_cell_candidate(
                    planet,
                    planet_biomes,
                    vegetation,
                    terrain_noise,
                    cave_noise,
                    biome_sampler,
                    (cx, cy, cz),
                    cell_size,
                    cell_size_f,
                    half_diag,
                    surface_min,
                    surface_max,
                ) {
                    candidates.insert(candidate.cell, candidate);
                }
            }
        }
    }
    candidates
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal cell evaluation uses precomputed terrain bounds and samplers"
)]
fn evaluate_tree_cell_candidate<'a>(
    planet: &PlanetDef,
    planet_biomes: &PlanetBiomes<'_>,
    vegetation: &'a VegetationRegistry,
    terrain_noise: &TerrainNoise,
    cave_noise: &FastNoiseLite,
    biome_sampler: &BiomeSampler,
    (cx, cy, cz): (i64, i64, i64),
    cell_size: i64,
    cell_size_f: f64,
    half_diag: f64,
    surface_min: f64,
    surface_max: f64,
) -> Option<CandidateTreeAnchor<'a>> {
    #[expect(
        clippy::cast_precision_loss,
        reason = "Poisson cell coordinates fit within f64 52-bit mantissa"
    )]
    let cell_f64 = [cx as f64, cy as f64, cz as f64];
    let center_x = (cell_f64[0] + 0.5) * cell_size_f;
    let center_y = (cell_f64[1] + 0.5) * cell_size_f;
    let center_z = (cell_f64[2] + 0.5) * cell_size_f;
    let center_d = center_x
        .mul_add(center_x, center_y.mul_add(center_y, center_z * center_z))
        .sqrt();
    if center_d < surface_min - half_diag - 2.0 || center_d > surface_max + half_diag + 2.0 {
        return None;
    }

    // Deterministic jittered point inside 3D cell `(cx, cy, cz)`.
    let jx = f64::from(terrain_hash(planet.seed ^ SALT_TREE_JX, cx, cy, cz));
    let jy = f64::from(terrain_hash(planet.seed ^ SALT_TREE_JY, cx, cy, cz));
    let jz = f64::from(terrain_hash(planet.seed ^ SALT_TREE_JZ, cx, cy, cz));
    let px = (cell_f64[0] + jx) * cell_size_f;
    let py = (cell_f64[1] + jy) * cell_size_f;
    let pz = (cell_f64[2] + jz) * cell_size_f;
    let pd = px.mul_add(px, py.mul_add(py, pz * pz)).sqrt();
    if pd < 1.0 {
        return None;
    }
    let raw_r_hat = [px / pd, py / pd, pz / pd];
    let raw_surf_r = surface_radius_from_unit(planet, terrain_noise, raw_r_hat);
    if (center_d - raw_surf_r).abs() > half_diag + 3.0 {
        return None;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "sea level radius fits within f64 52-bit mantissa"
    )]
    let under_sea = planet
        .sea_level
        .is_some_and(|sea_r| raw_surf_r <= sea_r as f64 + 0.5);
    if under_sea {
        return None;
    }

    // Snap to exact outermost exterior solid surface voxel along `raw_r_hat`.
    let (world_pos, d_solid, r_hat, surface_radius) =
        snap_exterior_surface_voxel(planet, terrain_noise, cave_noise, raw_r_hat, raw_surf_r)?;

    // Enforce unique cell ownership so each surface voxel belongs to at most one cell.
    let owner_cell = (
        (world_pos.x - planet.center.x).div_euclid(cell_size),
        (world_pos.y - planet.center.y).div_euclid(cell_size),
        (world_pos.z - planet.center.z).div_euclid(cell_size),
    );
    if owner_cell != (cx, cy, cz) {
        return None;
    }

    let sample = biome_sampler.sample_3d(planet, planet_biomes, r_hat, d_solid, surface_radius);
    if sample.biome.vegetation_density <= 0.0 || sample.biome.tree_species.is_empty() {
        return None;
    }

    let cell_roll = terrain_hash(planet.seed ^ SALT_TREE_DENSITY, cx, cy, cz);
    // Modulate the establishment probability, not the random draw. A
    // positive noise floor otherwise suppresses nearly all arid species.
    #[expect(clippy::cast_precision_loss, reason = "planetary radius fits in f64")]
    let density = tree_density(
        sample,
        &biome_sampler.vegetation,
        planet.radius as f64,
        r_hat,
    );
    if cell_roll >= density {
        return None;
    }

    let species = select_species_3d(sample, vegetation, planet, world_pos)?;
    let priority = terrain_hash_u64(planet.seed ^ SALT_TREE_PRIO, cx, cy, cz);

    Some(CandidateTreeAnchor {
        cell: owner_cell,
        world_pos,
        r_hat,
        surface_radius,
        species,
        priority,
    })
}

fn filter_surviving_tree_anchors<'a>(
    candidates: &FxHashMap<(i64, i64, i64), CandidateTreeAnchor<'a>>,
    conflict_m: i64,
    area: &TreeArea,
) -> Vec<TreeAnchor<'a>> {
    // Priority-dominance Poisson-disk conflict elimination: a candidate survives
    // iff no higher-priority candidate within `max(A.min_spacing, B.min_spacing)`
    // conflicts with it. Because conflict neighborhoods are symmetric and strictly
    // bounded by `conflict_m`, every chunk agrees identically on survival across
    // all chunk boundaries and hemispheres.
    let cell_size = TREE_POISSON_CELL_M;
    let search_cells = (conflict_m + cell_size - 1) / cell_size;
    let mut survivors = Vec::new();
    for (&cell, candidate) in candidates {
        if !tree_may_intersect_chunk(candidate.world_pos, area.reach_m, area.coord) {
            continue;
        }
        let mut suppressed = false;
        'conflict: for dz in -search_cells..=search_cells {
            for dy in -search_cells..=search_cells {
                for dx in -search_cells..=search_cells {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let neighbor_cell = (cell.0 + dx, cell.1 + dy, cell.2 + dz);
                    let Some(other) = candidates.get(&neighbor_cell) else {
                        continue;
                    };
                    if (other.priority, other.cell) <= (candidate.priority, candidate.cell) {
                        continue;
                    }
                    let req =
                        i64::from(candidate.species.min_spacing.max(other.species.min_spacing));
                    let ddx = candidate.world_pos.x - other.world_pos.x;
                    let ddy = candidate.world_pos.y - other.world_pos.y;
                    let ddz = candidate.world_pos.z - other.world_pos.z;
                    if ddx * ddx + ddy * ddy + ddz * ddz < req * req {
                        suppressed = true;
                        break 'conflict;
                    }
                }
            }
        }
        if !suppressed {
            survivors.push(TreeAnchor {
                world_pos: candidate.world_pos,
                r_hat: candidate.r_hat,
                surface_radius: candidate.surface_radius,
                species: candidate.species,
            });
        }
    }

    // Sort deterministically by world coordinate so overlapping outer leaf tips
    // always stamp in the exact same order from every adjacent chunk.
    survivors.sort_unstable_by_key(|anchor| {
        (anchor.world_pos.x, anchor.world_pos.y, anchor.world_pos.z)
    });
    survivors
}

fn snap_exterior_surface_voxel(
    planet: &PlanetDef,
    terrain_noise: &TerrainNoise,
    cave_noise: &FastNoiseLite,
    raw_r_hat: [f64; 3],
    raw_surf_r: f64,
) -> Option<(WorldPos, f64, [f64; 3], f64)> {
    let mut pos = radial_position(planet, raw_r_hat, raw_surf_r);
    let up = radial_cardinal_up(raw_r_hat);

    // Adjust along local cardinal radial normal so `pos` is the exact outermost
    // solid exterior surface voxel (`d <= surf_r`, outward neighbor `d > surf_r`).
    for _ in 0..3 {
        let (d, r_hat) = radial_distance_and_unit(planet, pos);
        let surf_r = surface_radius_from_unit(planet, terrain_noise, r_hat);
        if d > surf_r {
            pos = WorldPos {
                x: pos.x - i64::from(up.0),
                y: pos.y - i64::from(up.1),
                z: pos.z - i64::from(up.2),
            };
        } else {
            let above = WorldPos {
                x: pos.x + i64::from(up.0),
                y: pos.y + i64::from(up.1),
                z: pos.z + i64::from(up.2),
            };
            let (d_above, r_above) = radial_distance_and_unit(planet, above);
            let surf_above = surface_radius_from_unit(planet, terrain_noise, r_above);
            if d_above <= surf_above {
                pos = above;
            } else {
                break;
            }
        }
    }

    let (d, r_hat) = radial_distance_and_unit(planet, pos);
    let surf_r = surface_radius_from_unit(planet, terrain_noise, r_hat);
    if d > surf_r || (surf_r - d) > 1.5 {
        return None;
    }

    #[expect(clippy::cast_possible_truncation, reason = "surface depth fits in i64")]
    let depth = (surf_r - d).floor() as i64;
    if should_carve_cave(planet, cave_noise, pos, depth) {
        return None;
    }

    let up_final = radial_cardinal_up(r_hat);
    let above = WorldPos {
        x: pos.x + i64::from(up_final.0),
        y: pos.y + i64::from(up_final.1),
        z: pos.z + i64::from(up_final.2),
    };
    let (d_above, r_above) = radial_distance_and_unit(planet, above);
    let surf_above = surface_radius_from_unit(planet, terrain_noise, r_above);
    if d_above <= surf_above {
        return None;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "sea level radius fits within f64 52-bit mantissa"
    )]
    let under_sea = planet
        .sea_level
        .is_some_and(|sea_r| d_above <= sea_r as f64 + 0.5);
    if under_sea {
        return None;
    }

    Some((pos, d, r_hat, surf_r))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal vegetation pass consumes precomputed terrain snapshots"
)]
fn stamp_surface_vegetation(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    biomes: &BiomeRegistry,
    vegetation: &VegetationRegistry,
    terrain_noise: &TerrainNoise,
    cave_noise: &FastNoiseLite,
    surface_radii: &[f64],
    biome_sampler: &BiomeSampler,
    has_surface_or_interior: bool,
    coord: ChunkCoord,
) {
    if !planet.has_atmosphere || vegetation.is_empty() {
        return;
    }

    let planet_biomes = PlanetBiomes::new(planet, biomes);

    // Enumerate deterministic spherical Poisson-disk tree anchors across
    //    `coord` and its 26 neighbouring chunks (`±1` / `MAX_TREE_EXTENT_M` halo),
    //    evaluate L-system + space-colonization skeletons oriented along `r_hat`,
    //    and stamp only voxels intersecting `coord` into exterior air.
    let anchors = sample_tree_anchors_internal(
        planet,
        &planet_biomes,
        vegetation,
        terrain_noise,
        cave_noise,
        biome_sampler,
        TreeArea::overlapping(coord),
    );

    for anchor in anchors {
        let skeleton = generate_tree_skeleton(anchor.species, planet.seed, anchor.world_pos);
        if !tree_may_intersect_chunk(anchor.world_pos, skeleton.bounding_radius_m + 1.0, coord) {
            continue;
        }
        let frame = radial_tangent_frame(anchor.r_hat);
        rasterise_tree_in_chunk(
            &skeleton,
            anchor.world_pos,
            frame,
            anchor.species.trunk_material,
            anchor.species.leaf_material,
            coord,
            |local, world, material, is_trunk| {
                // Never stamp tree voxels inside underground caves below the true surface.
                let (d, _) = radial_distance_and_unit(planet, world);
                let surf_r = surface_radii[local.to_index()];
                if d < surf_r - 1.5 {
                    return;
                }
                if is_trunk {
                    set_trunk_if_exterior_air_or_leaves(
                        chunk,
                        planet,
                        local,
                        material,
                        anchor.species.leaf_material,
                    );
                } else {
                    set_material_if_open_air(chunk, planet, local, material);
                }
            },
        );
    }

    if !has_surface_or_interior {
        return;
    }
    // The air voxel owns its shrub, even when the soil is in another
    // chunk. The immutable terrain field excludes tree and cave surfaces.
    for (index, &radius) in surface_radii.iter().enumerate() {
        let local = LocalPos::from_index(index);
        let cell = chunk.get(local);
        if cell.material != 0 || (cell.fluid_level > 0 && cell.fluid_type == planet.sea_material) {
            continue;
        }
        let air = coord.to_world_pos(local);
        let (distance, _) = radial_distance_and_unit(planet, air);
        if distance <= radius || distance - radius > 1.5 {
            continue;
        }
        let ground = planet.habitat_offset(air, 0, -1, 0);
        let (d, r_hat) = radial_distance_and_unit(planet, ground);
        let (owner, soil) = ground.to_chunk_and_local();
        let ground_radius = if owner == coord {
            surface_radii[soil.to_index()]
        } else {
            surface_radius_from_unit(planet, terrain_noise, r_hat)
        };
        if d > ground_radius
            || d < ground_radius - 1.5
            || should_carve_cave(
                planet,
                cave_noise,
                ground,
                i64::from(ground_radius - d >= 1.0),
            )
        {
            continue;
        }
        let sample = biome_sampler.sample_3d(planet, &planet_biomes, r_hat, d, ground_radius);
        let Some(material) = shrub_material(sample, vegetation, planet, ground) else {
            continue;
        };
        // Root mats require a stable slope. Reject a rise of more than a
        // metre per metre along either tangent, including across chunk seams.
        let height = |east, north| {
            let pos = planet.habitat_offset(ground, east, 0, north);
            let (neighbour, loc) = pos.to_chunk_and_local();
            if neighbour == coord {
                surface_radii[loc.to_index()]
            } else {
                surface_radius_from_unit(
                    planet,
                    terrain_noise,
                    radial_distance_and_unit(planet, pos).1,
                )
            }
        };
        if (height(1, 0) - height(-1, 0)).hypot(height(0, 1) - height(0, -1)) <= 2.0 {
            set_material_if_open_air(chunk, planet, local, material);
        }
    }
}

fn set_trunk_if_exterior_air_or_leaves(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    local: LocalPos,
    trunk_material: u16,
    leaf_material: u16,
) {
    let mut voxel = chunk.get(local);
    let is_ocean = planet.sea_material != 0
        && voxel.fluid_type == planet.sea_material
        && voxel.fluid_level > 0;
    if !is_ocean && (voxel.material == 0 || (leaf_material != 0 && voxel.material == leaf_material))
    {
        voxel.material = trunk_material;
        voxel.fluid_type = VACUUM_MATERIAL_ID;
        voxel.fluid_level = 0;
        chunk.set(local, voxel);
    }
}

fn shrub_material(
    sample: SurfaceSample<'_>,
    vegetation: &VegetationRegistry,
    planet: &PlanetDef,
    ground: WorldPos,
) -> Option<MaterialId> {
    // Short grasses are part of the turf shader. Only established woody
    // understory occupies a metre of space, even in a wet forest.
    let density = sample.biome.vegetation_density * sample.biome.precipitation * sample.moisture;
    let roll = terrain_hash(planet.seed ^ 0x0A11_CE01, ground.x, ground.y, ground.z);
    if roll >= density * 0.2 {
        return None;
    }
    let species = select_species_3d(sample, vegetation, planet, ground)?;
    (species.canopy_algorithm.leaf_radius > 0 && species.leaf_material != 0)
        .then_some(species.leaf_material)
}

fn vegetation_noise(planet: &PlanetDef) -> FastNoiseLite {
    build_biome_noise(planet.seed.wrapping_add(303), 0.05)
}

fn tree_density(
    sample: SurfaceSample<'_>,
    noise: &FastNoiseLite,
    radius: f64,
    r_hat: [f64; 3],
) -> f32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "planetary radius fits in f64 and fastnoise-lite expects f32 samples"
    )]
    let [vx, vy, vz] = r_hat.map(|x| (x * radius) as f32);
    let noise_01 = f32::midpoint(noise.get_noise_3d(vx, vy, vz), 1.0).clamp(0.0, 1.0);
    // Relative water supply limits recruitment inside a climate band.
    // Use the biome's normal precipitation as the reference, so arid
    // specialists reach their normal density on much less water.
    let biome = sample.biome;
    let supply = if sample.moisture < biome.precipitation {
        sample.moisture / biome.precipitation
    } else {
        1.0
    };
    biome.vegetation_density * (0.5 + noise_01) * supply
}

fn select_species_3d<'a>(
    sample: SurfaceSample<'_>,
    vegetation: &'a VegetationRegistry,
    planet: &PlanetDef,
    world: WorldPos,
) -> Option<&'a VegetationSpeciesDef> {
    let names = &sample.biome.tree_species;
    let count = u64::try_from(names.len()).expect("species count fits in u64");
    if count == 0 {
        return None;
    }
    let roll = terrain_hash_u64(planet.seed ^ 0x5150_C135, world.x, world.y, world.z);
    let start = usize::try_from(roll % count).expect("bounded by species count");
    // Search cyclically from a seeded species so an unsuitable wetland
    // plant cannot exclude a viable upland neighbour in the same biome.
    names[start..]
        .iter()
        .chain(&names[..start])
        .find_map(|name| {
            let species = vegetation
                .get_by_name(name)
                .unwrap_or_else(|| panic!("missing vegetation species {name}"));
            let seedling = species
                .growth_stages
                .first()
                .expect("validated growth stages");
            let tidal = planet.sea_level.is_some()
                && planet.altitude_m(world) <= i64::from(PROP_ROOT_REACH_M);
            (sample.temperature_k >= f32::from(seedling.min_temperature)
                && sample.insolation >= seedling.min_light
                && if species.name == "mangrove" {
                    tidal
                } else {
                    planet.sea_level.is_none() || planet.altitude_m(world) > 1
                })
            .then_some(species)
        })
}

fn stamp_pois(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    biomes: &BiomeRegistry,
    pois: &PoiRegistry,
    coord: ChunkCoord,
) {
    for instance in poi_instances_for_chunk(planet, pois, coord) {
        match &instance.def.structure {
            PoiStructure::Ruin { .. } => {
                if let Some(plan) = generate_bsp_ruin_plan(planet, &instance) {
                    stamp_bsp_ruin(chunk, planet, &plan);
                }
            }
            PoiStructure::Cave {
                room_count,
                corridor_width,
            } => stamp_cave_shrine_radial(
                chunk,
                planet,
                biomes,
                &instance,
                *room_count,
                *corridor_width,
            ),
            PoiStructure::Anomaly { .. } => {
                if let Some(zone) = anomaly_region_from_instance(&instance) {
                    stamp_volumetric_anomaly(chunk, planet, &zone);
                }
            }
            PoiStructure::Wreck { .. } => {
                // Orbital wrecks are instantiated as `VoxelBody` templates in
                // vacuum orbit (`orbital_wrecks_for_planet`), never stamped as
                // static blocks inside a planetary atmosphere.
            }
        }
    }
}

fn stamp_bsp_ruin(chunk: &mut ChunkData, planet: &PlanetDef, plan: &crate::poi::BspRuinPlan) {
    let coord = chunk.coord();
    let min_x = i64::from(coord.x) * CHUNK_SIZE_I64;
    let min_y = i64::from(coord.y) * CHUNK_SIZE_I64;
    let min_z = i64::from(coord.z) * CHUNK_SIZE_I64;
    let max_x = min_x + CHUNK_SIZE_I64 - 1;
    let max_y = min_y + CHUNK_SIZE_I64 - 1;
    let max_z = min_z + CHUNK_SIZE_I64 - 1;

    #[expect(
        clippy::cast_possible_truncation,
        reason = "BSP ruin bounding radius is small and fits in i64"
    )]
    let bound = plan.bounding_radius_m().ceil() as i64;
    let bx0 = (plan.origin.x - bound).max(min_x);
    let bx1 = (plan.origin.x + bound).min(max_x);
    let by0 = (plan.origin.y - bound).max(min_y);
    let by1 = (plan.origin.y + bound).min(max_y);
    let bz0 = (plan.origin.z - bound).max(min_z);
    let bz1 = (plan.origin.z + bound).min(max_z);
    if bx0 > bx1 || by0 > by1 || bz0 > bz1 {
        return;
    }

    let (u, up, v) = radial_tangent_frame(plan.r_hat);

    for wz in bz0..=bz1 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "ruin-local offset fits within f64 52-bit mantissa"
        )]
        let dz = (wz - plan.origin.z) as f64;
        for wy in by0..=by1 {
            #[expect(
                clippy::cast_precision_loss,
                reason = "ruin-local offset fits within f64 52-bit mantissa"
            )]
            let dy = (wy - plan.origin.y) as f64;
            for wx in bx0..=bx1 {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "ruin-local offset fits within f64 52-bit mantissa"
                )]
                let dx = (wx - plan.origin.x) as f64;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "ruin-local rotated coordinate fits in i32"
                )]
                let (lx, ly, lz) = (
                    dx.mul_add(u[0], dy.mul_add(u[1], dz * u[2])).round() as i32,
                    dx.mul_add(up[0], dy.mul_add(up[1], dz * up[2])).round() as i32,
                    dx.mul_add(v[0], dy.mul_add(v[1], dz * v[2])).round() as i32,
                );

                let kind = plan.classify_local_voxel(planet.seed, lx, ly, lz);
                let local = local_pos_from_world(wx, wy, wz, min_x, min_y, min_z);
                match kind {
                    RuinVoxelKind::Outside => {}
                    RuinVoxelKind::Foundation(mat) => {
                        let mut voxel = chunk.get(local);
                        if voxel.material == 0 {
                            voxel.material = mat;
                            voxel.fluid_type = VACUUM_MATERIAL_ID;
                            voxel.fluid_level = 0;
                            chunk.set(local, voxel);
                        }
                    }
                    RuinVoxelKind::Floor(mat)
                    | RuinVoxelKind::Pillar(mat)
                    | RuinVoxelKind::Wall(mat)
                    | RuinVoxelKind::Roof(mat)
                    | RuinVoxelKind::LootContainer(mat) => {
                        let mut voxel = chunk.get(local);
                        voxel.material = mat;
                        voxel.fluid_type = VACUUM_MATERIAL_ID;
                        voxel.fluid_level = 0;
                        chunk.set(local, voxel);
                    }
                    RuinVoxelKind::InteriorAir => {
                        let current = chunk.get(local);
                        let world = WorldPos {
                            x: wx,
                            y: wy,
                            z: wz,
                        };
                        let (distance, _) = radial_distance_and_unit(planet, world);
                        let carved =
                            make_open_air_or_vacuum(planet, distance, current.temperature_kelvin());
                        chunk.set(local, carved);
                    }
                }
            }
        }
    }

    // Ensure every loot container's exact recorded world coordinate holds its
    // container block cleanly even under mid-latitude rounding.
    for container in &plan.loot_containers {
        if container.chunk == coord {
            let mut voxel = chunk.get(container.local);
            voxel.material = container.material;
            voxel.fluid_type = VACUUM_MATERIAL_ID;
            voxel.fluid_level = 0;
            chunk.set(container.local, voxel);
        }
    }
}

fn stamp_cave_shrine_radial(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    biomes: &BiomeRegistry,
    instance: &crate::poi::PoiInstance<'_>,
    room_count: u8,
    corridor_width: u8,
) {
    let frame = radial_tangent_frame(instance.r_hat);
    let room_radius = i64::from(corridor_width.max(2)) + 2;
    let step = i32::from(corridor_width.max(2) + 5);
    let mut centers = Vec::with_capacity(usize::from(room_count));
    for room in 0..room_count {
        let offset_u = i32::from(room) * step - (i32::from(room_count) * step) / 2;
        let center = local_to_world_pos(instance.origin, frame, [offset_u, 0, 0]);
        centers.push(center);
        carve_sphere(chunk, planet, center, room_radius);
    }

    // Connect consecutive underground chambers with radial-plane corridors.
    let corridor_r = i64::from((corridor_width / 2).max(1));
    for pair in centers.windows(2) {
        let a = pair[0];
        let b = pair[1];
        let steps = (a.x - b.x)
            .abs()
            .max((a.y - b.y).abs())
            .max((a.z - b.z).abs())
            .max(1);
        for s in 0..=steps {
            #[expect(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                reason = "corridor interpolation fits within f64 52-bit mantissa and world bounds fit in i64"
            )]
            let p = {
                let t = s as f64 / steps as f64;
                WorldPos {
                    x: a.x + ((b.x - a.x) as f64 * t).round() as i64,
                    y: a.y + ((b.y - a.y) as f64 * t).round() as i64,
                    z: a.z + ((b.z - a.z) as f64 * t).round() as i64,
                }
            };
            carve_sphere(chunk, planet, p, corridor_r);
        }
    }

    // Place ore altar pedestals at chamber centers.
    let sample_biome = surface_sampler(planet, biomes)(instance.r_hat).biome;
    for (idx, center) in centers.into_iter().enumerate() {
        if let Some(local) = world_to_local(chunk.coord(), center) {
            let mut voxel = chunk.get(local);
            voxel.material = select_ore_material(sample_biome, planet.seed ^ (idx as u64), center);
            voxel.fluid_type = VACUUM_MATERIAL_ID;
            voxel.fluid_level = 0;
            chunk.set(local, voxel);
        }
    }
}

#[inline]
fn local_pos_from_world(wx: i64, wy: i64, wz: i64, min_x: i64, min_y: i64, min_z: i64) -> LocalPos {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "coordinates are clamped within 0..CHUNK_SIZE"
    )]
    LocalPos::new((wx - min_x) as u8, (wy - min_y) as u8, (wz - min_z) as u8)
}

fn stamp_volumetric_anomaly(
    chunk: &mut ChunkData,
    planet: &PlanetDef,
    zone: &crate::poi::AnomalyRegion,
) {
    let coord = chunk.coord();
    let min_x = i64::from(coord.x) * CHUNK_SIZE_I64;
    let min_y = i64::from(coord.y) * CHUNK_SIZE_I64;
    let min_z = i64::from(coord.z) * CHUNK_SIZE_I64;
    let max_x = min_x + CHUNK_SIZE_I64 - 1;
    let max_y = min_y + CHUNK_SIZE_I64 - 1;
    let max_z = min_z + CHUNK_SIZE_I64 - 1;

    #[expect(
        clippy::cast_possible_truncation,
        reason = "anomaly radius is bounded within [8, 28] m"
    )]
    let radius_ceil = zone.radius_m.ceil() as i64;
    let bx0 = (zone.origin.x - radius_ceil).max(min_x);
    let bx1 = (zone.origin.x + radius_ceil).min(max_x);
    let by0 = (zone.origin.y - radius_ceil).max(min_y);
    let by1 = (zone.origin.y + radius_ceil).min(max_y);
    let bz0 = (zone.origin.z - radius_ceil).max(min_z);
    let bz1 = (zone.origin.z + radius_ceil).min(max_z);
    if bx0 > bx1 || by0 > by1 || bz0 > bz1 {
        return;
    }

    let radius_f64 = f64::from(zone.radius_m);
    let r_sq = radius_f64 * radius_f64;

    for wz in bz0..=bz1 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "anomaly-local coordinate offset fits in f64 52-bit mantissa"
        )]
        let dz = (wz - zone.origin.z) as f64;
        for wy in by0..=by1 {
            #[expect(
                clippy::cast_precision_loss,
                reason = "anomaly-local coordinate offset fits in f64 52-bit mantissa"
            )]
            let dy = (wy - zone.origin.y) as f64;
            for wx in bx0..=bx1 {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "anomaly-local coordinate offset fits in f64 52-bit mantissa"
                )]
                let dx = (wx - zone.origin.x) as f64;
                let d_sq = dx.mul_add(dx, dy.mul_add(dy, dz * dz));
                if d_sq > r_sq {
                    continue;
                }
                let dist = d_sq.sqrt();
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "norm is clamped to [0.0, 1.0]"
                )]
                let norm = (dist / radius_f64.max(1e-3)).clamp(0.0, 1.0) as f32;
                let falloff = norm.mul_add(-norm, 1.0).max(0.05);
                let radial_h =
                    dx.mul_add(zone.r_hat[0], dy.mul_add(zone.r_hat[1], dz * zone.r_hat[2]));
                let local = local_pos_from_world(wx, wy, wz, min_x, min_y, min_z);
                let mut voxel = chunk.get(local);
                let hash = terrain_hash(planet.seed ^ 0xA40A_1101, wx, wy, wz);
                apply_anomaly_to_voxel(
                    &mut voxel, zone, radius_f64, dist, norm, falloff, radial_h, hash,
                );
                chunk.set(local, voxel);
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal per-voxel anomaly modifier carries precomputed radial falloff"
)]
fn apply_anomaly_to_voxel(
    voxel: &mut Voxel,
    zone: &crate::poi::AnomalyRegion,
    radius_f64: f64,
    dist: f64,
    norm: f32,
    falloff: f32,
    radial_h: f64,
    hash: f32,
) {
    match zone.effect {
        AnomalyEffect::TemperatureExtreme { temperature } => {
            let ambient = voxel.temperature_kelvin();
            let target_temp = if norm <= 0.65 {
                temperature
            } else {
                (temperature - ambient).mul_add(falloff, ambient)
            };
            voxel.set_temperature_kelvin(target_temp);
            if radial_h.abs() <= 2.5 && dist <= radius_f64 * 0.55 && hash < 0.14 {
                voxel.material = zone.material;
                voxel.fluid_type = VACUUM_MATERIAL_ID;
                voxel.fluid_level = 0;
            }
        }
        AnomalyEffect::Radiation { intensity } => {
            let ambient = voxel.temperature_kelvin();
            let elevated = (65.0 * intensity)
                .mul_add(falloff, ambient)
                .clamp(DEEP_SPACE_TEMP_K, MAX_ENCODABLE_TEMPERATURE_KELVIN);
            voxel.set_temperature_kelvin(elevated);
            if radial_h.abs() <= 2.5 && dist <= radius_f64 * 0.6 && hash < 0.16 {
                voxel.material = zone.material;
                voxel.fluid_type = VACUUM_MATERIAL_ID;
                voxel.fluid_level = 0;
            }
        }
        AnomalyEffect::AntiGravity { .. } => {
            // Levitating mineral crystal shards suspended in open air along +r_hat.
            if voxel.material == 0
                && radial_h >= 2.5
                && radial_h <= radius_f64 * 0.75
                && dist <= radius_f64 * 0.75
                && hash < 0.04
            {
                voxel.material = zone.material;
                voxel.fluid_type = VACUUM_MATERIAL_ID;
                voxel.fluid_level = 0;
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
    let x = local
        .x
        .checked_add_signed(dx)
        .filter(|&v| usize::from(v) < CHUNK_SIZE)?;
    let y = local
        .y
        .checked_add_signed(dy)
        .filter(|&v| usize::from(v) < CHUNK_SIZE)?;
    let z = local
        .z
        .checked_add_signed(dz)
        .filter(|&v| usize::from(v) < CHUNK_SIZE)?;
    Some(LocalPos::new(x, y, z))
}

fn select_subsurface_material(
    seed: u64,
    biome: &BiomeDef,
    world: WorldPos,
    depth_below_surface: i64,
) -> u16 {
    if depth_below_surface >= SHALLOW_ORE_MIN_DEPTH && !biome.ore_weights.is_empty() {
        let vein_cell = WorldPos {
            x: world.x >> 1,
            y: world.y >> 1,
            z: world.z >> 1,
        };
        if terrain_hash(
            seed ^ SALT_SHALLOW_ORE_VEIN,
            vein_cell.x,
            vein_cell.y,
            vein_cell.z,
        ) < SHALLOW_ORE_VEIN_CHANCE
        {
            return select_ore_material(biome, seed ^ SALT_SHALLOW_ORE_VEIN, vein_cell);
        }
    }
    biome.subsurface_material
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

const fn terrain_hash_u64(seed: u64, x: i64, y: i64, z: i64) -> u64 {
    let mut hash = seed
        ^ x.cast_unsigned().wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ y.cast_unsigned().wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ z.cast_unsigned().wrapping_mul(0x94D0_49BB_1331_11EB);
    hash ^= hash >> 30;
    hash = hash.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    hash ^= hash >> 27;
    hash = hash.wrapping_mul(0x94D0_49BB_1331_11EB);
    hash ^ (hash >> 31)
}

fn terrain_hash(seed: u64, x: i64, y: i64, z: i64) -> f32 {
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "terrain hash normalizes full u64 to [0, 1] f32"
    )]
    let normalized = (terrain_hash_u64(seed, x, y, z) as f64 / u64::MAX as f64) as f32;
    normalized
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

    #[expect(
        clippy::cast_possible_truncation,
        reason = "noise amplitude is bounded below half planet radius"
    )]
    let amplitude = planet.noise_params.amplitude.ceil() as i64 + 1;
    let dx = column.x - planet.center.x;
    let dz = column.z - planet.center.z;
    let radial_sq = dx * dx + dz * dz;
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "planetary radius squared fits within f64 52-bit mantissa and square root fits in i64"
    )]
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

    use crate::planet::{test_materials, test_planets as planets};
    use cosmos_core::biome::{BiomeDef, BiomeOreWeight, BiomeRegistry};
    use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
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
        PlanetDef, VegetationRegistry, generate_chunk, generate_chunks_parallel, poi::generate_poi,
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

    use super::radial_position as world_along;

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

    // Fibonacci sphere gives equal-area samples without favouring the poles.
    fn sphere_directions(count: u32) -> impl Iterator<Item = [f64; 3]> {
        (0..count).map(move |i| {
            let z = (f64::from(i) + 0.5) * 2.0 / f64::from(count) - 1.0;
            let r = f64::mul_add(z, -z, 1.0).sqrt();
            let (sin, cos) =
                (f64::from(i) * std::f64::consts::PI * (3.0 - 5.0_f64.sqrt())).sin_cos();
            [r * cos, r * sin, z]
        })
    }

    #[test]
    fn non_habitable_worlds_expose_distinct_mineral_terrain_without_flora_or_fauna() {
        let registry = planets();
        let biomes = biomes();
        for name in ["volcanic", "radiation", "asteroid_belt", "gas_giant"] {
            let planet = registry.get_by_name(name).expect("planet");
            let table = super::PlanetBiomes::new(planet, &biomes);
            let terrain = TerrainNoise::new(planet.seed, planet.noise_params);
            let climate = super::BiomeSampler::new(planet);
            let mut materials = FxHashSet::default();
            for dir in sphere_directions(1024) {
                let radius = surface_radius_from_unit(planet, &terrain, dir);
                #[expect(clippy::cast_precision_loss, reason = "planet radius in metres")]
                let elevation = radius - planet.radius as f64;
                assert!(elevation.abs() <= f64::from(planet.noise_params.amplitude));
                let sample = climate.sample_3d(planet, &table, dir, radius, radius);
                assert_eq!(sample.biome.tree_species, [] as [std::string::String; 0]);
                assert_eq!(
                    sample.biome.creature_species,
                    [] as [std::string::String; 0]
                );
                assert_eq!(sample.moisture, 0.0);
                materials.insert(sample.biome.surface_material);
            }
            assert!(materials.len() >= 2, "{name}: {materials:?}");
        }
    }

    #[test]
    fn subfreezing_sea_basin_starts_as_solid_ice() {
        let registry = planets();
        let planet = registry.get_by_name("frozen").expect("planet");
        let terrain = TerrainNoise::new(planet.seed, planet.noise_params);
        #[expect(clippy::cast_precision_loss, reason = "sea radius in metres")]
        let sea = planet.sea_level.expect("ocean") as f64;
        let pos = sphere_directions(4096)
            .map(|dir| world_along(planet, dir, sea - 1.0))
            .find(|&pos| {
                let (radius, dir) = radial_distance_and_unit(planet, pos);
                radius <= sea && radius > surface_radius_from_unit(planet, &terrain, dir)
            })
            .expect("frozen sea basin");
        let (coord, local) = pos.to_chunk_and_local();
        let chunk = generate_chunk(planet, &biomes(), &vegetation(), &pois(), coord);
        assert_eq!(chunk.material(local), planet.sea_ice.expect("ice").material);
        assert_eq!(chunk.fluid_level(local), 0);
        assert!(chunk.temperature_kelvin(local) < cosmos_simulate::weather::FREEZING_POINT_WATER_K);
    }

    #[test]
    #[expect(clippy::cast_precision_loss, reason = "sea radius in metres")]
    fn deep_frozen_sea_retains_fresh_water_under_ice() {
        let registry = planets();
        let planet = registry.get_by_name("frozen").unwrap();
        let biomes = biomes();
        let vegetation = vegetation();
        let structures = pois();
        let habitat = super::surface_sampler(planet, &biomes);
        let cover = super::surface_cover_sampler(planet, &biomes, &vegetation);
        let sea = planet.sea_level.unwrap() as f64;
        // Select a real basin with at least a metre of liquid on both
        // sides of the sampled depth, allowing for voxel rounding.
        let sample_point = sphere_directions(16_384)
            .map(|dir| world_along(planet, dir, sea - 6.0))
            .find(|&pos| {
                let (radius, dir) = radial_distance_and_unit(planet, pos);
                radius - habitat(dir).radius_m > 1.0
            })
            .expect("deep polar sea");
        let (_, direction) = radial_distance_and_unit(planet, sample_point);
        assert_eq!(cover(direction).material, planet.sea_ice.unwrap().material);
        let (coord, local) = sample_point.to_chunk_and_local();
        let deep = generate_chunk(planet, &biomes, &vegetation, &structures, coord).get(local);
        assert_eq!(deep.material, super::VACUUM_MATERIAL_ID);
        assert_eq!(deep.fluid_type, planet.sea_material);
        assert_eq!(deep.fluid_level, u8::MAX);
        assert!(deep.temperature_kelvin() > cosmos_simulate::FREEZING_POINT_WATER_K);
        assert!(deep.temperature_kelvin() <= super::DENSITY_MAXIMUM_K);
    }

    #[test]
    fn grass_cures_in_drought_heat_and_frost_without_biome_steps() {
        let grass = test_materials().id_of("grass").unwrap();
        let grass_senescence = |temperature_k, moisture| {
            super::SurfaceCover {
                material: grass,
                canopy: None,
                elevation_m: 0.0,
                temperature_k,
                moisture,
            }
            .grass_senescence()
        };
        let damp = grass_senescence(285.0, 0.55);
        let hot = grass_senescence(310.0, 0.55);
        assert!(damp < hot && hot < grass_senescence(310.0, 0.4));
        assert!(grass_senescence(310.0, 0.9) < damp);
        assert!(grass_senescence(270.0, 0.55) > hot);
        for boundary in [super::TEMPERATE_K, super::TROPICAL_K] {
            let across =
                grass_senescence(boundary + 0.1, 0.5) - grass_senescence(boundary - 0.1, 0.5);
            assert!(across.abs() < 0.001);
        }
    }

    #[test]
    fn initial_ice_tracks_heat_transport_and_liquid_stratification() {
        let registry = planets();
        let planet = registry.get_by_name("start").unwrap();
        let biomes = biomes();
        let materials = test_materials();
        let ice = planet.sea_ice.unwrap();
        let properties = materials.get(ice.material).unwrap();
        let melting = properties.melting_point;
        let cold = super::SurfaceSample {
            biome: biomes.get_by_name("tundra").unwrap(),
            temperature_k: melting - 20.0,
            pressure_pa: planet.surface_pressure_pa,
            insolation: 0.0,
            moisture: 1.0,
        };
        // Independently balance conductive heat loss against latent heat
        // removed over the 120-day initial winter in the starter assets.
        let seconds = 120.0 * 86_400.0;
        let thickness = (2.0 * properties.thermal_conductivity * seconds * 20.0
            / (properties.density * properties.latent_heat_fusion))
            .sqrt();
        let at = |depth, basin| super::sea_voxel(planet, &cold, depth, basin);
        let shallow = at(0.9, 1.0);
        assert_eq!(shallow.material, ice.material);
        assert_eq!(shallow.fluid_level, 0);
        let top = at(0.0, 10.0);
        let base = at(thickness - 0.01, 10.0);
        let water = at(thickness + 0.01, 10.0);
        let bed = at(9.9, 10.0);
        assert_eq!(top.material, ice.material);
        assert_eq!(base.material, ice.material);
        assert!(top.temperature_kelvin() < base.temperature_kelvin());
        assert!(base.temperature_kelvin() < melting);
        for liquid in [water, bed] {
            assert_eq!(liquid.fluid_type, planet.sea_material);
            assert_eq!(liquid.fluid_level, u8::MAX);
            assert!(liquid.temperature_kelvin() >= melting);
        }
        assert!(bed.temperature_kelvin() > water.temperature_kelvin());
        let warm = super::SurfaceSample {
            temperature_k: 292.0,
            ..cold
        };
        let ocean = super::sea_voxel(planet, &warm, 0.0, 10.0);
        assert_eq!(ocean.fluid_type, planet.sea_material);
        assert!((ocean.temperature_kelvin() - warm.temperature_k).abs() < 0.05);
    }

    #[test]
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "test planet radii fit in f64 and relief is stored in metres as f32"
    )]
    fn distant_cover_tracks_generated_climate_and_shorelines() {
        let registry = planets();
        let biomes = biomes();
        let vegetation = vegetation();
        let mut forests = 0;
        let mut oceans = 0;
        let mut ice_fields = 0;
        for planet in registry.iter() {
            let terrain = super::surface_sampler(planet, &biomes);
            let cover = super::surface_cover_sampler(planet, &biomes, &vegetation);
            for dir in sphere_directions(1024) {
                let habitat = terrain(dir);
                let visible = cover(dir);
                assert!((visible.temperature_k - habitat.temperature_k).abs() < 0.001);
                assert!((visible.moisture - habitat.moisture).abs() < 1e-5);
                let elevation = habitat.radius_m - planet.radius as f64;
                if let Some(sea) = planet.sea_level
                    && habitat.radius_m < sea as f64
                {
                    assert_eq!(visible.canopy, None);
                    assert!((visible.elevation_m - (sea - planet.radius) as f32).abs() < 0.001);
                    if let Some(ice) = planet.sea_ice
                        && habitat.temperature_k < cosmos_simulate::FREEZING_POINT_WATER_K
                    {
                        assert_eq!(visible.material, ice.material);
                        ice_fields += 1;
                    } else {
                        assert_eq!(visible.material, planet.sea_material);
                        oceans += 1;
                    }
                } else {
                    assert_eq!(
                        visible.material,
                        super::surface_cover(planet, habitat.biome, habitat.radius_m)
                    );
                    if let Some((material, fraction)) = visible.canopy {
                        assert!(habitat.biome.vegetation_density > 0.0);
                        assert!(fraction > 0.0 && fraction <= 1.0);
                        assert!(habitat.biome.tree_species.iter().any(|name| {
                            let tree = vegetation.get_by_name(name).unwrap();
                            tree.leaf_material == material || tree.trunk_material == material
                        }));
                        assert!(visible.elevation_m > elevation as f32);
                        forests += 1;
                    } else {
                        assert!((visible.elevation_m - elevation as f32).abs() < 0.001);
                    }
                }
            }
        }
        assert!(forests > 0 && oceans > 0 && ice_fields > 0);
    }

    #[test]
    fn regional_relief_places_the_generated_forest_above_the_same_ground() {
        let planets = planets();
        let planet = planets.get_by_name("start").unwrap();
        let observer = planet.spawn_point.expect("spawn");
        let biomes = biomes();
        let flora = vegetation();
        let sample = |registry| super::surface_region(planet, &biomes, registry, observer, 48, 2.0);
        let barren = VegetationRegistry::default();
        let ground = sample(&barren);
        let forest = sample(&flora);
        assert_eq!(forest.samples.len(), 48 * 48);
        let mut crowns = 0;
        let mut branches = 0;
        for (cell, bare) in forest.samples.iter().zip(&ground.samples) {
            assert_eq!(cell.material, bare.material);
            assert_eq!(cell.elevation_m, bare.elevation_m);
            assert_eq!(bare.wood.mask | bare.leaves.mask, 0);
            if cell.wood.mask != 0 {
                assert!(flora.iter().any(|v| v.trunk_material == cell.wood.material));
                branches += 1;
            }
            if cell.leaves.mask != 0 {
                assert!(
                    flora
                        .iter()
                        .any(|v| v.leaf_material == cell.leaves.material)
                );
                crowns += 1;
            }
        }
        assert!(crowns > 0 && crowns < forest.samples.len() && branches > 0);
        let serial = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| sample(&flora));
        assert_eq!(serial.samples, forest.samples);
    }

    #[test]
    fn starter_surface_spans_wet_dry_warm_and_frozen_land() {
        let registry = planets();
        let planet = registry.get_by_name("start").expect("starter");
        let biomes = biomes();
        let table = super::PlanetBiomes::new(planet, &biomes);
        let terrain = TerrainNoise::new(planet.seed, planet.noise_params);
        let climate = super::BiomeSampler::new(planet);
        let trees = vegetation();
        let mut land = std::collections::BTreeSet::new();
        let mut established = std::collections::BTreeSet::new();
        let mut sea = 0;
        for dir in sphere_directions(8192) {
            let radius = surface_radius_from_unit(planet, &terrain, dir);
            #[expect(clippy::cast_precision_loss, reason = "starter radius fits exactly")]
            let water = planet.sea_level.expect("sea") as f64;
            if radius < water {
                sea += 1;
                continue;
            }
            let sample = climate.sample_3d(planet, &table, dir, radius, radius);
            let name = sample.biome.name.as_str();
            land.insert(name);
            if name == "swamp" {
                assert!(radius - water <= f64::from(super::PROP_ROOT_REACH_M));
            }
            if radius <= water + 0.5 {
                continue;
            }
            let ground = super::radial_position(planet, dir, radius);
            let species = super::select_species_3d(sample, &trees, planet, ground);
            if let Some(species) = species {
                established.insert(name);
                if species.name == "mangrove" {
                    assert!(planet.altitude_m(ground) <= i64::from(super::PROP_ROOT_REACH_M));
                }
            }
            if matches!(name, "taiga" | "snow_forest" | "boreal_forest") && radius > water + 2.0 {
                assert_eq!(
                    species.map(|p| p.name.as_str()),
                    Some("frost_pine"),
                    "{name} at {ground:?}"
                );
            }
        }
        assert!(sea > 0);
        for name in &planet.biome_table {
            assert!(land.contains(name.as_str()), "missing {name} in {land:?}");
            let biome = biomes.get_by_name(name).unwrap();
            assert_eq!(
                established.contains(name.as_str()),
                !biome.tree_species.is_empty(),
                "no viable stands in {name}"
            );
        }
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
            crate::poi::PoiRegionCoord { x: 0, y: 32, z: 0 },
        );
        assert!(poi.is_none() || poi.is_some());
    }

    #[test]
    fn biome_distance_moisture_term_is_non_negative_and_symmetric() {
        let sample_biome = BiomeDef {
            name: "test".to_owned(),
            surface_material: 1,
            subsurface_material: 2,
            shore_material: 20,
            seabed_material: 22,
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
        #[expect(
            clippy::cast_precision_loss,
            reason = "starter sea level fits within f64 52-bit mantissa"
        )]
        let sea_r = planet.sea_level.expect("starter sea level") as f64;
        let terrain_noise = TerrainNoise::new(planet.seed, planet.noise_params);

        let all_dirs = six_cardinal_directions()
            .into_iter()
            .chain(mid_latitude_directions());

        for dir in all_dirs {
            verify_radial_direction(
                planet,
                &biomes,
                &vegetation,
                &pois,
                &terrain_noise,
                sea_r,
                dir,
            );
        }
    }

    fn verify_radial_direction(
        planet: &PlanetDef,
        biomes: &BiomeRegistry,
        vegetation: &VegetationRegistry,
        pois: &PoiRegistry,
        terrain_noise: &TerrainNoise,
        sea_r: f64,
        dir: [f64; 3],
    ) {
        #[expect(
            clippy::cast_precision_loss,
            reason = "starter planet radius and atmosphere height fit within f64 52-bit mantissa"
        )]
        let (radius_f64, outer_atmo_f64) = (
            planet.radius as f64,
            (planet.radius + planet.atmosphere_height) as f64,
        );

        verify_surface_chunk_along_dir(
            planet,
            biomes,
            vegetation,
            pois,
            terrain_noise,
            sea_r,
            radius_f64,
            dir,
        );
        verify_atmosphere_column_along_dir(
            planet,
            biomes,
            vegetation,
            pois,
            radius_f64,
            outer_atmo_f64,
            dir,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "test helper checks surface, sea level, and open air in one chunk"
    )]
    fn verify_surface_chunk_along_dir(
        planet: &PlanetDef,
        biomes: &BiomeRegistry,
        vegetation: &VegetationRegistry,
        pois: &PoiRegistry,
        terrain_noise: &TerrainNoise,
        sea_r: f64,
        radius_f64: f64,
        dir: [f64; 3],
    ) {
        let surface_pos = world_along(planet, dir, radius_f64);
        let (surface_coord, _) = surface_pos.to_chunk_and_local();
        let surface_chunk = generate_chunk(planet, biomes, vegetation, pois, surface_coord);

        let mut saw_solid = false;
        let mut saw_air = false;
        for index in 0..CHUNK_VOLUME {
            let local = LocalPos::from_index(index);
            let world = surface_coord.to_world_pos(local);
            let (d, r_hat) = radial_distance_and_unit(planet, world);
            let surf_r = surface_radius_from_unit(planet, terrain_noise, r_hat);
            let voxel = surface_chunk.get(local);

            if voxel.material != 0 {
                saw_solid = true;
            } else if voxel.fluid_type == planet.sea_material && voxel.fluid_level == u8::MAX {
                if d > surf_r {
                    assert!(
                        d <= sea_r + 1e-6,
                        "exterior ocean water at {world:?} (d={d:.2}, surf={surf_r:.2}, sea={sea_r}) exceeded radial sea_level"
                    );
                } else {
                    #[expect(clippy::cast_possible_truncation, reason = "cave depth fits in i64")]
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
                let high_pos = world_along(planet, dir, radius_f64 + 60.0);
                let (hc, hl) = high_pos.to_chunk_and_local();
                let hc_data = generate_chunk(planet, biomes, vegetation, pois, hc);
                let hv = hc_data.get(hl);
                hv.material == 0
                    && hv.fluid_type == planet.atmosphere_gas
                    && hv.fluid_level > 0
                    && !hv.is_vacuum()
            },
            "expected open air atmosphere above surface along {dir:?}"
        );
    }

    fn verify_atmosphere_column_along_dir(
        planet: &PlanetDef,
        biomes: &BiomeRegistry,
        vegetation: &VegetationRegistry,
        pois: &PoiRegistry,
        radius_f64: f64,
        outer_atmo_f64: f64,
        dir: [f64; 3],
    ) {
        let r_low = radius_f64 + 200.0;
        let r_high = radius_f64 + 1400.0;
        let p_low = world_along(planet, dir, r_low);
        let p_high = world_along(planet, dir, r_high);
        let (c_low, l_low) = p_low.to_chunk_and_local();
        let (c_high, l_high) = p_high.to_chunk_and_local();
        let v_low = generate_chunk(planet, biomes, vegetation, pois, c_low).get(l_low);
        let v_high = generate_chunk(planet, biomes, vegetation, pois, c_high).get(l_high);

        let (d_low, _) = radial_distance_and_unit(planet, p_low);
        let (d_high, _) = radial_distance_and_unit(planet, p_high);

        let pressure_low = v_low.pressure_pascal();
        let pressure_high = v_high.pressure_pascal();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "altitude delta is ~1200 m and fits in f32"
        )]
        let delta_d = (d_high - d_low) as f32;
        let expected_ratio = (-delta_d / planet.scale_height_m).exp();
        assert!(
            pressure_low > pressure_high && pressure_high > 0.0,
            "pressure must decay with radial altitude along {dir:?}: low={pressure_low}, high={pressure_high}"
        );
        assert!(
            ((pressure_high / pressure_low) - expected_ratio).abs() < 0.02,
            "barometric ratio mismatch along {dir:?}: actual={}, expected={expected_ratio}",
            pressure_high / pressure_low
        );

        let t_low = v_low.temperature_kelvin();
        let t_high = v_high.temperature_kelvin();
        let expected_dt = -TROPOSPHERIC_LAPSE_RATE_K_PER_M * delta_d;
        let actual_dt = t_high - t_low;
        assert!(
            (actual_dt - expected_dt).abs() < 0.25,
            "tropospheric lapse rate mismatch along {dir:?}: actual_dt={actual_dt:.3} K, expected_dt={expected_dt:.3} K"
        );

        let space_pos = world_along(planet, dir, outer_atmo_f64 + 128.0);
        let (sc, sl) = space_pos.to_chunk_and_local();
        let sv = generate_chunk(planet, biomes, vegetation, pois, sc).get(sl);
        assert!(
            sv.is_vacuum(),
            "space above atmosphere along {dir:?} must be vacuum, got {sv:?}"
        );
    }

    #[test]
    fn equatorial_insolation_exceeds_polar_insolation() {
        let registry = planets();
        let mut planet = registry.get_by_name("start").expect("start planet").clone();
        // Use zero tilt so +/-Z are exact poles and +/-X, +/-Y are exact equator,
        // and sample high enough to eliminate noise bias by averaging multiple angles.
        planet.axial_tilt_rad = 0.0;
        let biomes = biomes();
        let vegetation = vegetation();
        let pois = pois();
        #[expect(
            clippy::cast_precision_loss,
            reason = "starter planet radius fits within f64 52-bit mantissa"
        )]
        let sample_r = planet.radius as f64 + 300.0;

        let mut pole_sum = 0.0_f32;
        for dir in [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]] {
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
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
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
    fn shore_and_basin_cells_use_the_local_sediment_instead_of_submerged_turf() {
        let registry = planets();
        let planet = registry.get_by_name("start").unwrap();
        let biomes = biomes();
        let vegetation = vegetation();
        let structures = pois();
        let sea = planet.sea_level.unwrap();
        // Sample the sea-facing slope spanning the benchmark shoreline.
        let mut shallow = 0;
        let mut deep = 0;
        for z in [-39, -7] {
            let coord = WorldPos {
                x: -16,
                y: sea - 1,
                z,
            }
            .to_chunk_and_local()
            .0;
            let chunk = generate_chunk(planet, &biomes, &vegetation, &structures, coord);
            for i in 0..CHUNK_VOLUME {
                let local = LocalPos::from_index(i);
                let pos = coord.to_world_pos(local);
                let voxel = chunk.get(local);
                if voxel.material == 0 || planet.altitude_m(pos) >= 0 {
                    continue;
                }
                let (distance, _) = radial_distance_and_unit(planet, pos);
                let h = super::surface_habitat(planet, &biomes, pos);
                if !(0.0..1.0).contains(&(h.radius_m - distance)) {
                    continue;
                }
                #[expect(clippy::cast_precision_loss, reason = "surface radius in metres")]
                let depth = sea as f64 - h.radius_m;
                let expected = if depth <= 3.0 {
                    shallow += 1;
                    h.biome.shore_material
                } else {
                    deep += 1;
                    h.biome.seabed_material
                };
                assert_eq!(voxel.material, expected, "wrong sediment at {pos:?}");
            }
        }
        assert!(
            shallow > 0 && deep > 0,
            "shore profile samples {shallow} / {deep}"
        );
    }

    #[test]
    fn understory_needs_a_leafy_species_in_a_viable_habitat() {
        let registry = planets();
        let planet = registry.get_by_name("start").unwrap();
        let biomes = biomes();
        let vegetation = vegetation();
        let summer = super::SurfaceSample {
            biome: biomes.get_by_name("tropical_forest").unwrap(),
            temperature_k: 304.0,
            pressure_pa: planet.surface_pressure_pa,
            insolation: 1.0,
            moisture: 1.0,
        };
        let desert = super::SurfaceSample {
            biome: biomes.get_by_name("desert").unwrap(),
            ..summer
        };
        let frozen = super::SurfaceSample {
            temperature_k: 240.0,
            ..summer
        };
        let dry = super::SurfaceSample {
            moisture: 0.0,
            ..summer
        };
        let density = super::vegetation_noise(planet);
        let recruitment = |sample| super::tree_density(sample, &density, 1.0, [0.0, 1.0, 0.0]);
        let half = super::SurfaceSample {
            moisture: summer.biome.precipitation * 0.5,
            ..summer
        };
        assert_eq!(recruitment(dry), 0.0);
        assert!(
            0.5f32
                .mul_add(-recruitment(summer), recruitment(half))
                .abs()
                < f32::EPSILON
        );
        let mut shrubs = 0;
        let mut tidal_mangroves = 0;
        let sea = planet.sea_level.unwrap();
        for x in -128..128 {
            let upland = WorldPos {
                x,
                y: sea + 10,
                z: 0,
            };
            for sample in [desert, frozen, dry] {
                assert_eq!(
                    super::shrub_material(sample, &vegetation, planet, upland),
                    None
                );
            }
            assert_eq!(
                super::select_species_3d(summer, &vegetation, planet, upland)
                    .unwrap()
                    .name,
                "oak"
            );
            let tidal = WorldPos {
                x,
                y: sea + 1,
                z: 0,
            };
            if super::select_species_3d(summer, &vegetation, planet, tidal)
                .unwrap()
                .name
                == "mangrove"
            {
                tidal_mangroves += 1;
            }
            if let Some(material) = super::shrub_material(summer, &vegetation, planet, upland) {
                assert_eq!(
                    material,
                    vegetation.get_by_name("oak").unwrap().leaf_material
                );
                shrubs += 1;
            }
        }
        assert!(shrubs > 0 && tidal_mangroves > 0);
    }

    #[test]
    fn polar_ice_caps_above_treeline_generate_no_trees() {
        let registry = planets();
        let planet = registry.get_by_name("start").expect("start planet");
        let biomes = biomes();
        let vegetation = vegetation();
        let spin = planet.spin_axis();
        #[expect(clippy::cast_precision_loss)]
        let r = planet.radius as f64;
        for sign in [1.0_f64, -1.0_f64] {
            let pole_dir = [spin[0] * sign, spin[1] * sign, spin[2] * sign];
            let p = world_along(planet, pole_dir, r);
            let (chunk, _) = p.to_chunk_and_local();
            let anchors = super::sample_tree_anchors_for_chunk(planet, &biomes, &vegetation, chunk);
            assert!(
                anchors.is_empty(),
                "polar cap at {chunk:?} must not generate trees above the treeline, found {}",
                anchors.len()
            );
        }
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
            #[expect(
                clippy::cast_precision_loss,
                reason = "belt radius fits within f64 52-bit mantissa"
            )]
            let above_r = belt.radius as f64 + 80.0;
            let above = world_along(belt, dir, above_r);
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

        let materials = test_materials();
        assert_eq!(
            materials.id_of("bioluminescent_fungi"),
            Some(BIOLUMINESCENT_FUNGI_MATERIAL_ID)
        );
        assert!(
            materials[BIOLUMINESCENT_FUNGI_MATERIAL_ID].optical.emission > 0.0,
            "bioluminescent_fungi must be emissive"
        );

        let mut stats = CaveFeatureStats::default();
        for dir in six_cardinal_directions() {
            // Sample two chunks in the cave shell `[min_depth, max_depth]` along each cardinal pole.
            for depth_offset in [48.0_f64, 80.0_f64] {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "starter planet radius fits within f64 52-bit mantissa"
                )]
                let probe_r = planet.radius as f64 - depth_offset;
                let probe_pos = world_along(&planet, dir, probe_r);
                let (coord, _) = probe_pos.to_chunk_and_local();
                let chunk = generate_chunk(&planet, &biomes, &vegetation, &pois, coord);
                inspect_cave_chunk_features(
                    &planet,
                    &terrain_noise,
                    &cave_noise,
                    &chunk,
                    coord,
                    &mut stats,
                );
            }
        }

        assert!(
            stats.total_carved > 500,
            "expected substantial carved cave tunnels across poles, got {}",
            stats.total_carved
        );
        assert!(
            stats.ceiling_stalactites > 0,
            "expected radial ceiling stalactites to be placed"
        );
        assert!(
            stats.floor_stalagmites > 0,
            "expected radial floor stalagmites to be placed"
        );
        assert!(
            stats.lake_pools > 0,
            "expected at least one flood-filled underground basin lake"
        );
        assert!(
            stats.bioluminescent_fungi_count > 0,
            "expected emissive bioluminescent_fungi on cave floors"
        );
    }

    #[derive(Default)]
    struct CaveFeatureStats {
        total_carved: usize,
        ceiling_stalactites: usize,
        floor_stalagmites: usize,
        lake_pools: usize,
        bioluminescent_fungi_count: usize,
    }

    fn inspect_cave_chunk_features(
        planet: &PlanetDef,
        terrain_noise: &TerrainNoise,
        cave_noise: &fastnoise_lite::FastNoiseLite,
        chunk: &ChunkData,
        coord: ChunkCoord,
        stats: &mut CaveFeatureStats,
    ) {
        let mut seen_water = FxHashSet::default();
        for index in 0..CHUNK_VOLUME {
            let local = LocalPos::from_index(index);
            let world = coord.to_world_pos(local);
            let (d, r_hat) = radial_distance_and_unit(planet, world);
            let surf_r = surface_radius_from_unit(planet, terrain_noise, r_hat);
            #[expect(clippy::cast_possible_truncation, reason = "cave depth fits in i64")]
            let depth = (surf_r - d).floor() as i64;
            let voxel = chunk.get(local);

            let was_carved = super::should_carve_cave(planet, cave_noise, world, depth);
            if was_carved && voxel.material == 0 {
                stats.total_carved += 1;
            }
            if was_carved && voxel.material == BIOLUMINESCENT_FUNGI_MATERIAL_ID {
                stats.bioluminescent_fungi_count += 1;
            }
            if was_carved && voxel.material == planet.core_material {
                let up = radial_cardinal_up(r_hat);
                let outward_solid = neighbor_local(local, up.0, up.1, up.2)
                    .is_some_and(|n| chunk.get(n).material != 0);
                let inward_solid = neighbor_local(local, -up.0, -up.1, -up.2)
                    .is_some_and(|n| chunk.get(n).material != 0);
                if outward_solid && !inward_solid {
                    stats.ceiling_stalactites += 1;
                } else if inward_solid && !outward_solid {
                    stats.floor_stalagmites += 1;
                }
            }

            if voxel.material == 0
                && voxel.fluid_type == planet.sea_material
                && voxel.fluid_level == u8::MAX
                && seen_water.insert(local)
            {
                let pool_size =
                    measure_cave_pool(chunk, planet.sea_material, local, &mut seen_water);
                assert!(
                    pool_size >= 2,
                    "underground cave lake must be a flood-filled basin (>=2 voxels), found isolated {pool_size} voxel at {world:?}"
                );
                stats.lake_pools += 1;
            }
        }
    }

    fn measure_cave_pool(
        chunk: &ChunkData,
        sea_material: u16,
        seed: LocalPos,
        seen_water: &mut FxHashSet<LocalPos>,
    ) -> usize {
        let mut pool_size = 0usize;
        let mut queue = VecDeque::from([seed]);
        while let Some(cell) = queue.pop_front() {
            pool_size += 1;
            for (dx, dy, dz) in CARDINAL_OFFSETS {
                if let Some(n) = neighbor_local(cell, dx, dy, dz) {
                    let nv = chunk.get(n);
                    if nv.material == 0
                        && nv.fluid_type == sea_material
                        && nv.fluid_level == u8::MAX
                        && seen_water.insert(n)
                    {
                        queue.push_back(n);
                    }
                }
            }
        }
        pool_size
    }

    #[test]
    fn temperate_and_grassland_underground_generates_coal_iron_and_copper_veins() {
        let registry = planets();
        let planet = registry.get_by_name("start").expect("start planet");
        let biomes = biomes();
        let vegetation = vegetation();
        let pois = pois();
        let terrain_noise = TerrainNoise::new(planet.seed, planet.noise_params);
        let biome_sampler = super::BiomeSampler::new(planet);
        let planet_biomes = super::PlanetBiomes::new(planet, &biomes);

        // Verify biome definitions include coal (26) in temperate/grassland biomes.
        for biome_name in ["grassland", "temperate_forest"] {
            let (_, biome) = biomes
                .iter()
                .find(|(_, b)| b.name == biome_name)
                .unwrap_or_else(|| panic!("missing biome {biome_name}"));
            assert!(
                biome.ore_weights.iter().any(|w| w.material == 26),
                "biome {biome_name} must include coal (material 26) in ore_weights"
            );
        }

        // Scan shallow underground chunks in temperate/grassland regions on starter planet.
        let mut coal_count = 0usize;
        let mut iron_count = 0usize;
        let mut copper_count = 0usize;
        #[expect(
            clippy::cast_precision_loss,
            reason = "starter planet radius fits in f64"
        )]
        let r = planet.radius as f64;
        for dir in mid_latitude_directions() {
            let surf_r = surface_radius_from_unit(planet, &terrain_noise, dir);
            let sample = biome_sampler.sample_3d(planet, &planet_biomes, dir, surf_r, surf_r);
            if sample.biome.name != "grassland" && sample.biome.name != "temperate_forest" {
                continue;
            }
            for depth in [12.0_f64, 28.0_f64, 44.0_f64] {
                let target = world_along(planet, dir, (r - depth).max(1.0));
                let (coord, _) = target.to_chunk_and_local();
                let chunk = generate_chunk(planet, &biomes, &vegetation, &pois, coord);
                for idx in 0..CHUNK_VOLUME {
                    match chunk.get(LocalPos::from_index(idx)).material {
                        26 => coal_count += 1,
                        9 => iron_count += 1,
                        27 => copper_count += 1,
                        _ => {}
                    }
                }
            }
        }
        assert!(
            coal_count > 0,
            "expected shallow underground coal veins (material 26) in temperate/grassland biomes"
        );
        assert!(
            iron_count > 0,
            "expected shallow underground iron ore veins (material 9) in temperate/grassland biomes"
        );
        assert!(
            copper_count > 0,
            "expected shallow underground copper ore veins (material 27) in temperate/grassland biomes"
        );
    }

    #[test]
    fn cross_thread_blake3_determinism_across_six_hemispheres() {
        let registry = planets();
        let planet = registry.get_by_name("start").expect("start planet");
        let biomes = biomes();
        let vegetation = vegetation();
        let pois = pois();

        #[expect(
            clippy::cast_precision_loss,
            reason = "starter planet radius fits within f64 52-bit mantissa"
        )]
        let radius_f64 = planet.radius as f64;
        let coords: Vec<ChunkCoord> = six_cardinal_directions()
            .into_iter()
            .map(|dir| world_along(planet, dir, radius_f64).to_chunk_and_local().0)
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
        let pool_8 = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .expect("8-thread rayon pool");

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
        let hashes_8: Vec<blake3::Hash> = pool_8.install(|| {
            generate_chunks_parallel(planet, &biomes, &vegetation, &pois, coords.clone())
                .iter()
                .map(chunk_blake3)
                .collect()
        });

        assert_eq!(serial_hashes, hashes_1);
        assert_eq!(serial_hashes, hashes_4);
        assert_eq!(serial_hashes, hashes_8);
    }

    #[test]
    fn spherical_poisson_disk_enforces_min_spacing_across_chunk_seams_and_six_hemispheres() {
        let registry = planets();
        let planet = registry.get_by_name("start").expect("start planet");
        let biomes = biomes();
        let vegetation = vegetation();
        let terrain_noise = TerrainNoise::new(planet.seed, planet.noise_params);
        #[expect(
            clippy::cast_precision_loss,
            reason = "starter sea level and radius fit within f64 52-bit mantissa"
        )]
        let (sea_r, radius_f64) = (
            planet.sea_level.expect("starter sea level") as f64,
            planet.radius as f64,
        );

        let mut total_hemispheres_with_trees = 0usize;

        for dir in six_cardinal_directions() {
            if verify_hemisphere_tree_spacing(
                planet,
                &biomes,
                &vegetation,
                &terrain_noise,
                sea_r,
                radius_f64,
                dir,
            ) {
                total_hemispheres_with_trees += 1;
            }
        }

        assert_eq!(
            total_hemispheres_with_trees, 6,
            "trees must spawn across all 6 hemispheres (including negative coordinates)"
        );
    }

    fn verify_hemisphere_tree_spacing(
        planet: &PlanetDef,
        biomes: &BiomeRegistry,
        vegetation: &VegetationRegistry,
        terrain_noise: &TerrainNoise,
        sea_r: f64,
        radius_f64: f64,
        dir: [f64; 3],
    ) -> bool {
        let base_pos = world_along(planet, dir, radius_f64);
        let (base_chunk, _) = base_pos.to_chunk_and_local();

        let mut per_chunk_anchors = Vec::new();
        let mut unique_anchors = std::collections::BTreeMap::new();
        for dz in 0..=1 {
            for dy in 0..=1 {
                for dx in 0..=1 {
                    let coord = ChunkCoord {
                        x: base_chunk.x + dx,
                        y: base_chunk.y + dy,
                        z: base_chunk.z + dz,
                    };
                    let anchors =
                        super::sample_tree_anchors_for_chunk(planet, biomes, vegetation, coord);
                    for anchor in &anchors {
                        let key = (anchor.world_pos.x, anchor.world_pos.y, anchor.world_pos.z);
                        if let Some(prev_species) = unique_anchors.insert(key, *anchor) {
                            assert_eq!(
                                prev_species.species.name, anchor.species.name,
                                "adjacent chunks must agree on species for shared anchor {key:?}"
                            );
                        }
                    }
                    per_chunk_anchors.push((coord, anchors));
                }
            }
        }

        let list: Vec<_> = unique_anchors.values().copied().collect();
        for anchor in &list {
            let (d, r_hat) = radial_distance_and_unit(planet, anchor.world_pos);
            let surf_r = surface_radius_from_unit(planet, terrain_noise, r_hat);
            assert!(
                d <= surf_r + 1e-6 && (surf_r - d) <= 1.5,
                "tree anchor at {:?} is not on exterior surface (d={d:.2}, surf_r={surf_r:.2})",
                anchor.world_pos
            );
            assert!(
                surf_r > sea_r,
                "tree anchor at {:?} spawned underwater (surf_r={surf_r:.2}, sea_r={sea_r})",
                anchor.world_pos
            );
        }

        for i in 0..list.len() {
            for j in (i + 1)..list.len() {
                let a = list[i];
                let b = list[j];
                let req = i64::from(a.species.min_spacing.max(b.species.min_spacing));
                let dx = a.world_pos.x - b.world_pos.x;
                let dy = a.world_pos.y - b.world_pos.y;
                let dz = a.world_pos.z - b.world_pos.z;
                let dist_sq = dx * dx + dy * dy + dz * dz;
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "tree spacing squared fits within f64 52-bit mantissa"
                )]
                let dist = (dist_sq as f64).sqrt();
                assert!(
                    dist_sq >= req * req,
                    "min_spacing violation across seam along {dir:?}: {:?} ({}) and {:?} ({}) dist={dist:.2} < {req}",
                    a.world_pos,
                    a.species.name,
                    b.world_pos,
                    b.species.name,
                );
            }
        }

        for (coord, anchors) in &per_chunk_anchors {
            for anchor in anchors {
                let (owner_chunk, _) = anchor.world_pos.to_chunk_and_local();
                if owner_chunk == *coord {
                    let back = super::sample_tree_anchors_for_chunk(
                        planet,
                        biomes,
                        vegetation,
                        owner_chunk,
                    );
                    assert!(
                        back.iter().any(|a| a.world_pos == anchor.world_pos),
                        "owner chunk {owner_chunk:?} must agree on its own anchor {:?}",
                        anchor.world_pos
                    );
                }
            }
        }

        !unique_anchors.is_empty()
    }

    #[test]
    fn overhanging_tree_canopies_stamp_seamlessly_across_chunk_boundaries() {
        let registry = planets();
        let planet = registry.get_by_name("start").expect("start planet");
        let biomes = biomes();
        let vegetation = vegetation();
        let pois = pois();
        let terrain_noise = TerrainNoise::new(planet.seed, planet.noise_params);

        // Find a real tree anchor whose L-system + space-colonization skeleton
        // crosses into a neighbouring chunk across a 0..32 seam.
        let mut verified_crossings = 0usize;

        #[expect(
            clippy::cast_precision_loss,
            reason = "starter planet radius fits within f64 52-bit mantissa"
        )]
        let radius_f64 = planet.radius as f64;
        'search: for dir in six_cardinal_directions() {
            let base_pos = world_along(planet, dir, radius_f64);
            let (base_chunk, _) = base_pos.to_chunk_and_local();
            for offset in -1..=1 {
                let coord = ChunkCoord {
                    x: base_chunk.x + offset,
                    y: base_chunk.y,
                    z: base_chunk.z,
                };
                let anchors =
                    super::sample_tree_anchors_for_chunk(planet, &biomes, &vegetation, coord);
                for anchor in anchors {
                    let (owner_chunk, _) = anchor.world_pos.to_chunk_and_local();
                    let skeleton = crate::vegetation::generate_tree_skeleton(
                        anchor.species,
                        planet.seed,
                        anchor.world_pos,
                    );
                    let frame = super::radial_tangent_frame(anchor.r_hat);

                    // Check each of the 26 neighbouring chunks for overhanging voxels of this tree.
                    for dz in -1..=1 {
                        for dy in -1..=1 {
                            for dx in -1..=1 {
                                if dx == 0 && dy == 0 && dz == 0 {
                                    continue;
                                }
                                let neighbor = ChunkCoord {
                                    x: owner_chunk.x + dx,
                                    y: owner_chunk.y + dy,
                                    z: owner_chunk.z + dz,
                                };
                                let mut expected_overhang = Vec::new();
                                crate::vegetation::rasterise_tree_in_chunk(
                                    &skeleton,
                                    anchor.world_pos,
                                    frame,
                                    anchor.species.trunk_material,
                                    anchor.species.leaf_material,
                                    neighbor,
                                    |local, world, mat, _| {
                                        let (d, r_hat) = radial_distance_and_unit(planet, world);
                                        let surf_r =
                                            surface_radius_from_unit(planet, &terrain_noise, r_hat);
                                        if d > surf_r + 1.0 {
                                            expected_overhang.push((local, mat));
                                        }
                                    },
                                );
                                if expected_overhang.len() < 4 {
                                    continue;
                                }

                                let neighbor_chunk =
                                    generate_chunk(planet, &biomes, &vegetation, &pois, neighbor);
                                let mut stamped_in_neighbor = 0usize;
                                for (local, _mat) in &expected_overhang {
                                    let v = neighbor_chunk.get(*local);
                                    if v.material == anchor.species.trunk_material
                                        || v.material == anchor.species.leaf_material
                                    {
                                        stamped_in_neighbor += 1;
                                    }
                                }
                                assert!(
                                    stamped_in_neighbor >= expected_overhang.len() / 2,
                                    "tree at {:?} ({owner_chunk:?}) sheared across seam into {neighbor:?}: stamped {stamped_in_neighbor} / {} overhanging voxels",
                                    anchor.world_pos,
                                    expected_overhang.len()
                                );
                                verified_crossings += 1;
                                if verified_crossings >= 3 {
                                    break 'search;
                                }
                            }
                        }
                    }
                }
            }
        }

        assert!(
            verified_crossings >= 3,
            "expected at least 3 verified cross-chunk overhanging tree canopies, got {verified_crossings}"
        );
    }

    #[test]
    fn tree_trunks_orient_along_local_radial_normal_not_hardcoded_plus_y() {
        let registry = planets();
        let planet = registry.get_by_name("start").expect("start planet");
        let biomes = biomes();
        let vegetation = vegetation();
        let pois = pois();

        #[expect(
            clippy::cast_precision_loss,
            reason = "starter planet radius fits within f64 52-bit mantissa"
        )]
        let radius_f64 = planet.radius as f64;
        // Check +X and -Y poles where local radial normal diverges 90° and 180° from +Y.
        for dir in [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]] {
            let base_pos = world_along(planet, dir, radius_f64);
            let (base_chunk, _) = base_pos.to_chunk_and_local();
            let anchors =
                super::sample_tree_anchors_for_chunk(planet, &biomes, &vegetation, base_chunk);
            let anchor = anchors
                .iter()
                .find(|a| a.world_pos.to_chunk_and_local().0 == base_chunk)
                .unwrap_or_else(|| panic!("expected a surface tree anchor near {dir:?}"));

            // Inspect 3 metres outward along local +r_hat from the anchor.
            #[expect(
                clippy::cast_possible_truncation,
                reason = "3 m radial offset fits in i64"
            )]
            let outward_probe = WorldPos {
                x: anchor.world_pos.x + (anchor.r_hat[0] * 3.0).round() as i64,
                y: anchor.world_pos.y + (anchor.r_hat[1] * 3.0).round() as i64,
                z: anchor.world_pos.z + (anchor.r_hat[2] * 3.0).round() as i64,
            };
            let (probe_chunk, probe_local) = outward_probe.to_chunk_and_local();
            let chunk = generate_chunk(planet, &biomes, &vegetation, &pois, probe_chunk);
            let voxel = chunk.get(probe_local);
            assert_eq!(
                voxel.material, anchor.species.trunk_material,
                "tree trunk at {:?} (r_hat={:?}) must grow outward along +r_hat to {outward_probe:?}, got material {}",
                anchor.world_pos, anchor.r_hat, voxel.material
            );
        }
    }

    #[test]
    fn trees_never_spawn_inside_underground_caves() {
        let registry = planets();
        let planet = registry.get_by_name("start").expect("start planet");
        let biomes = biomes();
        let vegetation = vegetation();
        let terrain_noise = TerrainNoise::new(planet.seed, planet.noise_params);

        #[expect(
            clippy::cast_precision_loss,
            reason = "starter planet radius fits within f64 52-bit mantissa"
        )]
        let deep_r = planet.radius as f64 - 70.0;
        for dir in six_cardinal_directions() {
            // Sample a deep cave chunk well below surface_radius (depth ~ 70 m).
            let deep_pos = world_along(planet, dir, deep_r);
            let (deep_chunk, _) = deep_pos.to_chunk_and_local();
            let anchors =
                super::sample_tree_anchors_for_chunk(planet, &biomes, &vegetation, deep_chunk);
            for anchor in anchors {
                let (d, r_hat) = radial_distance_and_unit(planet, anchor.world_pos);
                let surf_r = surface_radius_from_unit(planet, &terrain_noise, r_hat);
                assert!(
                    (surf_r - d) <= 1.5,
                    "tree anchor at {:?} spawned underground inside cave depth {:.2} m",
                    anchor.world_pos,
                    surf_r - d
                );
            }
        }
    }

    #[test]
    fn bsp_ruin_stamps_radially_with_loot_container_block_and_chunk_metadata() {
        let registry = planets();
        let planet = registry.get_by_name("start").expect("start planet");
        let biomes = biomes();
        let vegetation = vegetation();
        let pois = pois();
        let items = cosmos_core::item::ItemRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/items.toml"
        )))
        .expect("parse items.toml");

        // Locate a deterministic surface_ruin region on the starter planet.
        let r_reg = i32::try_from(planet.radius / crate::poi::POI_REGION_SIZE).expect("r_reg");
        let mut found_ruin = None;
        'scan: for rz in -12..=12 {
            for rx in -12..=12 {
                for ry in (r_reg - 4)..=(r_reg + 2) {
                    let region = crate::poi::PoiRegionCoord {
                        x: rx,
                        y: ry,
                        z: rz,
                    };
                    if let Some(inst) = generate_poi(planet, &pois, region)
                        && inst.def.name == "surface_ruin"
                    {
                        found_ruin = Some(inst);
                        break 'scan;
                    }
                }
            }
        }
        let instance = found_ruin.expect("expected to locate a surface_ruin on starter planet");
        let plan = crate::poi::generate_bsp_ruin_plan(planet, &instance).expect("bsp ruin plan");
        assert!(plan.rooms.len() >= 2);
        assert!(
            !plan.loot_containers.is_empty(),
            "surface_ruin must include loot containers"
        );
        assert!(
            !plan.guardian_spawns.is_empty(),
            "surface_ruin must include guardian spawns"
        );

        let container = &plan.loot_containers[0];
        let chunk = generate_chunk(planet, &biomes, &vegetation, &pois, container.chunk);
        assert_eq!(
            chunk.get(container.local).material,
            container.material,
            "stamped chunk must place loot container block at recorded PoiLootContainer coord"
        );

        let meta = crate::poi::poi_chunk_metadata(planet, &pois, container.chunk);
        assert!(
            meta.loot_containers
                .iter()
                .any(|c| c.world_pos == container.world_pos),
            "poi_chunk_metadata must report the ruin's loot container"
        );
        let inv = container.to_inventory(&items);
        assert!(
            inv.slots().iter().any(|slot| slot.stack.is_some()),
            "loot container must populate inventory stacks"
        );
    }

    #[test]
    fn volumetric_temperature_anomaly_modifies_3d_volume_and_wrecks_never_stamp_in_atmosphere() {
        let registry = planets();
        let desert = registry.get_by_name("desert").expect("desert planet");
        let start = registry.get_by_name("start").expect("start planet");
        let biomes = biomes();
        let vegetation = vegetation();
        let pois = pois();

        // 1. Verify a volumetric TemperatureExtreme anomaly modifies temperatures
        //    across multiple vertical/radial offsets (3D volume, not a 1-voxel disc).
        let zone = crate::poi::AnomalyRegion {
            poi_name: "thermal_anomaly".to_owned(),
            region: crate::poi::PoiRegionCoord { x: 0, y: 33, z: 0 },
            origin: WorldPos {
                x: desert.center.x,
                y: desert.center.y + desert.radius,
                z: desert.center.z,
            },
            r_hat: [0.0, 1.0, 0.0],
            radius_m: 16.0,
            effect: cosmos_core::poi::AnomalyEffect::TemperatureExtreme { temperature: 620.0 },
            material: 9,
        };
        let (coord, _) = zone.origin.to_chunk_and_local();
        let mut chunk = ChunkData::new(coord);
        for i in 0..CHUNK_VOLUME {
            chunk.set(
                LocalPos::from_index(i),
                cosmos_core::voxel::Voxel::new(0, 1, 128, 300.0, 68_000.0),
            );
        }
        super::stamp_volumetric_anomaly(&mut chunk, desert, &zone);
        let mut heated_y_levels = FxHashSet::default();
        for i in 0..CHUNK_VOLUME {
            let local = LocalPos::from_index(i);
            let v = chunk.get(local);
            if v.temperature_kelvin() > 500.0 {
                heated_y_levels.insert(local.y);
            }
        }
        assert!(
            heated_y_levels.len() >= 8,
            "TemperatureExtreme anomaly must heat a 3D volume across many vertical layers, got {} layers",
            heated_y_levels.len()
        );

        // 2. Verify orbital wrecks NEVER stamp static solid blocks inside the atmosphere.
        #[expect(
            clippy::cast_precision_loss,
            reason = "starter planet radius and atmosphere height fit within f64 52-bit mantissa"
        )]
        let atmo_mid_r = start.radius as f64 + (start.atmosphere_height as f64 / 3.0);
        for dir in six_cardinal_directions() {
            let probe_pos = world_along(start, dir, atmo_mid_r);
            let (c, _) = probe_pos.to_chunk_and_local();
            let chunk = generate_chunk(start, &biomes, &vegetation, &pois, c);
            for i in 0..CHUNK_VOLUME {
                assert_eq!(
                    chunk.get(LocalPos::from_index(i)).material,
                    0,
                    "mid-atmosphere chunk {c:?} must not contain static stamped orbital wreck blocks"
                );
            }
        }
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
            #[expect(
                clippy::cast_precision_loss,
                reason = "starter sea level and radius fit within f64 52-bit mantissa"
            )]
            let (sea_r, radius_f64) = (
                planet.sea_level.expect("starter sea level") as f64,
                planet.radius as f64,
            );
            let terrain_noise = TerrainNoise::new(planet.seed, planet.noise_params);

            let sin_phi = cos_phi.mul_add(-cos_phi, 1.0).max(0.0).sqrt();
            let dir = [sin_phi * theta.cos(), cos_phi, sin_phi * theta.sin()];
            let sample_pos = world_along(planet, dir, radius_f64 + radial_offset);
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
