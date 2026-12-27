//! CPU-authoritative 3D planetary wind, cloud water-column, and precipitation solver.
//!
//! - Combines planetary Coriolis / three-cell latitudinal circulation derived from
//!   `axial_tilt_rad` and `rotation_period_seconds` with local inter-chunk thermal
//!   pressure gradients (`-grad(T) * convection_constant`), updated on a deterministic
//!   20-tick cadence (1 s at 20 Hz).
//! - Maintains an authoritative CPU 2D spherical-shell cloud water-column grid
//!   advected by the wind field (never read back from GPU shaders), injecting
//!   deterministic `water` (rain), `snow`, or `ice` (hail) via `SimSalt::WeatherPrecipitation`.
//! - Exposes immutable, Morton-sorted [`WeatherSnapshot`]s for client `clouds.wgsl`
//!   and GPU precipitation particle rendering.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use glam::Vec3;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use cosmos_core::coord::{
    CHUNK_SIZE, CHUNK_SIZE_I64, CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos,
};
use cosmos_core::direction::Direction;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::sim::{SimSalt, chunk_rng, rand_core::Rng};
use cosmos_core::voxel::{
    DEFAULT_TEMPERATURE_KELVIN, MaterialId, VACUUM_MATERIAL_ID, Voxel, decode_temperature_kelvin,
};
use cosmos_voxel::VoxelWorld;

use crate::active::sort_chunks_morton;
use crate::fluid::{is_gas_voxel, voxel_fluid_species};

/// Default weather update cadence in server ticks (`20 ticks = 1.0 s` at 20 Hz).
pub const DEFAULT_WEATHER_UPDATE_INTERVAL_TICKS: u64 = 20;

/// Freezing temperature of water at standard pressure (K).
pub const FREEZING_POINT_WATER_K: f32 = 273.15;

/// Default spherical-shell cloud grid latitude resolution.
pub const DEFAULT_CLOUD_LAT_BINS: usize = 32;

/// Default spherical-shell cloud grid longitude resolution.
pub const DEFAULT_CLOUD_LON_BINS: usize = 64;

/// Planetary geometry and atmospheric parameters driving global circulation and precipitation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherPlanetParams {
    /// Planet centre in world voxel coordinates (m).
    pub center: WorldPos,
    /// Mean planetary surface radius (m).
    pub radius_m: f64,
    /// Atmosphere height above surface (m).
    pub atmosphere_height_m: f64,
    /// Axial tilt in radians (tilts spin axis from `+Z` toward `+Y`).
    pub axial_tilt_rad: f32,
    /// Sidereal rotation period in seconds (`<= 0.0` disables Coriolis/zonal forcing).
    pub rotation_period_seconds: f32,
    /// Evaporation rate over exposed liquid water (`kg/(m²·s)`).
    pub evaporation_rate_kg_m2_s: f32,
    /// Column cloud water saturation threshold (`kg/m²`) triggering precipitation.
    pub saturation_threshold_kg_m2: f32,
    /// Convective radial updraft speed threshold (`m/s`) converting precipitation to `ice` hail.
    pub hail_updraft_threshold_m_s: f32,
    /// Maximum cloud water column capacity (`kg/m²`).
    pub max_cloud_water_kg_m2: f32,
}

impl Default for WeatherPlanetParams {
    fn default() -> Self {
        Self::starter()
    }
}

impl WeatherPlanetParams {
    /// Reference parameters for the starter planet from spec 03 (`r = 5000 m`, `T_rot = 1200 s`).
    #[must_use]
    pub const fn starter() -> Self {
        Self {
            center: WorldPos { x: 0, y: 0, z: 0 },
            radius_m: 5_000.0,
            atmosphere_height_m: 8_000.0,
            axial_tilt_rad: 0.409,
            rotation_period_seconds: 1_200.0,
            evaporation_rate_kg_m2_s: 0.02,
            saturation_threshold_kg_m2: 1.0,
            hail_updraft_threshold_m_s: 8.0,
            max_cloud_water_kg_m2: 10.0,
        }
    }

    /// Returns the unit planetary spin axis vector tilted by `axial_tilt_rad`.
    #[must_use]
    pub fn spin_axis(&self) -> Vec3 {
        glam::DVec3::from_array(cosmos_core::direction::spin_axis(self.axial_tilt_rad)).as_vec3()
    }
}

/// Kind of precipitation injected by the CPU weather pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrecipitationKind {
    /// Liquid `water` (`T >= 273.15 K`, moderate updraft).
    Rain,
    /// Frozen `snow` (`T < 273.15 K`, moderate updraft).
    Snow,
    /// Solid `ice` hail (strong convective updraft `>= hail_updraft_threshold_m_s`).
    Hail,
}

/// Deterministic record of a single voxel precipitation injection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrecipitationEvent {
    /// World voxel where precipitation was deposited.
    pub pos: WorldPos,
    /// Type of precipitation injected.
    pub kind: PrecipitationKind,
    /// Local atmospheric temperature at injection (K).
    pub temperature_k: f32,
}

/// Immutable, deterministic snapshot of CPU weather state for client `clouds.wgsl`
/// and GPU precipitation particle systems.
#[derive(Debug, Clone, PartialEq)]
pub struct WeatherSnapshot {
    /// Authoritative simulation tick at which this snapshot was produced.
    pub tick: u64,
    /// Latitude bin count of `cloud_water_column` and `updraft_column`.
    pub lat_bins: usize,
    /// Longitude bin count of `cloud_water_column` and `updraft_column`.
    pub lon_bins: usize,
    /// Row-major (`lat * lon_bins + lon`) cloud water column density (`kg/m²`).
    pub cloud_water_column: Vec<f32>,
    /// Row-major (`lat * lon_bins + lon`) convective radial updraft speed (`m/s`).
    pub updraft_column: Vec<f32>,
    /// Per-chunk 3D wind vectors (`m/s`) sorted deterministically by sign-biased Morton code.
    pub wind_vectors: Vec<(ChunkCoord, Vec3)>,
}

/// Authoritative CPU weather state holding 3D per-chunk wind and the 2D spherical-shell
/// cloud water-column field.
#[derive(Debug, Clone)]
pub struct WeatherState {
    /// Per-chunk 3D tangent wind vector in m/s.
    pub wind: FxHashMap<ChunkCoord, Vec3>,
    /// Per-chunk radial convective updraft velocity in m/s.
    pub updraft: FxHashMap<ChunkCoord, f32>,
    lat_bins: usize,
    lon_bins: usize,
    cloud_water_column: Vec<f32>,
    updraft_column: Vec<f32>,
    last_updated_tick: u64,
}

impl Default for WeatherState {
    fn default() -> Self {
        Self::with_grid(DEFAULT_CLOUD_LAT_BINS, DEFAULT_CLOUD_LON_BINS)
    }
}

impl WeatherState {
    /// Creates an empty weather state with the default `32 x 64` spherical cloud grid.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty weather state with custom spherical cloud grid dimensions.
    #[must_use]
    pub fn with_grid(lat_bins: usize, lon_bins: usize) -> Self {
        let lat_bins = lat_bins.max(4);
        let lon_bins = lon_bins.max(8);
        let cells = lat_bins * lon_bins;
        Self {
            wind: FxHashMap::default(),
            updraft: FxHashMap::default(),
            lat_bins,
            lon_bins,
            cloud_water_column: vec![0.0; cells],
            updraft_column: vec![0.0; cells],
            last_updated_tick: 0,
        }
    }

    /// Seed the global water column at the centre of each latitude/longitude
    /// cell, with the same spin frame and bin order used by advection.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "the atmospheric grid uses 32 × 64 cells"
    )]
    pub fn from_climate(spin_axis: Vec3, water_at: impl Fn(Vec3) -> f32) -> Self {
        let mut state = Self::new();
        let d_lat = PI / state.lat_bins as f32;
        let d_lon = TAU / state.lon_bins as f32;
        for (index, water) in state.cloud_water_column.iter_mut().enumerate() {
            let lat = ((index / state.lon_bins) as f32 + 0.5).mul_add(d_lat, -FRAC_PI_2);
            let lon = ((index % state.lon_bins) as f32 + 0.5).mul_add(d_lon, -PI);
            *water = water_at(lat_lon_to_dir(lat, lon, spin_axis));
        }
        state
    }

    /// Returns the 3D wind vector (m/s) at `coord`, or `Vec3::ZERO` if not yet computed.
    #[must_use]
    pub fn wind_at(&self, coord: ChunkCoord) -> Vec3 {
        self.wind.get(&coord).copied().unwrap_or(Vec3::ZERO)
    }

    /// Returns the radial convective updraft speed (m/s) at `coord`.
    #[must_use]
    pub fn updraft_at(&self, coord: ChunkCoord) -> f32 {
        self.updraft.get(&coord).copied().unwrap_or(0.0)
    }

    /// Returns `(lat_bins, lon_bins)` dimensions of the CPU spherical cloud grid.
    #[must_use]
    pub const fn grid_dimensions(&self) -> (usize, usize) {
        (self.lat_bins, self.lon_bins)
    }

    /// Returns the last simulation tick on which the weather field updated.
    #[must_use]
    pub const fn last_updated_tick(&self) -> u64 {
        self.last_updated_tick
    }

    /// Reads cloud water column density (`kg/m²`) at spherical bin `(lat_idx, lon_idx)`.
    #[must_use]
    pub fn cloud_water_at_bin(&self, lat_idx: usize, lon_idx: usize) -> f32 {
        let li = lat_idx.min(self.lat_bins - 1);
        let lo = lon_idx % self.lon_bins;
        self.cloud_water_column[li * self.lon_bins + lo]
    }

    /// Sets cloud water column density (`kg/m²`) across all spherical bins.
    pub fn set_all_cloud_water(&mut self, kg_m2: f32) {
        let val = kg_m2.max(0.0);
        self.cloud_water_column.fill(val);
    }

    /// Reads cloud water column density (`kg/m²`) along unit radial vector `r_hat`.
    #[must_use]
    pub fn cloud_water_at_dir(&self, r_hat: Vec3, spin_axis: Vec3) -> f32 {
        let (li, lo) = dir_to_grid_bin(r_hat, spin_axis, self.lat_bins, self.lon_bins);
        self.cloud_water_column[li * self.lon_bins + lo]
    }

    /// Sets cloud water column density (`kg/m²`) in the bin containing unit radial vector `r_hat`.
    pub fn set_cloud_water_at_dir(&mut self, r_hat: Vec3, spin_axis: Vec3, kg_m2: f32) {
        let (li, lo) = dir_to_grid_bin(r_hat, spin_axis, self.lat_bins, self.lon_bins);
        self.cloud_water_column[li * self.lon_bins + lo] = kg_m2.max(0.0);
    }

    /// Sets convective updraft speed (`m/s`) in the bin containing unit radial vector `r_hat`.
    pub fn set_updraft_at_dir(&mut self, r_hat: Vec3, spin_axis: Vec3, updraft_m_s: f32) {
        let (li, lo) = dir_to_grid_bin(r_hat, spin_axis, self.lat_bins, self.lon_bins);
        self.updraft_column[li * self.lon_bins + lo] = updraft_m_s;
    }

    /// Builds an immutable, Morton-sorted [`WeatherSnapshot`] for client cloud and
    /// precipitation shaders.
    #[must_use]
    pub fn snapshot(&self) -> WeatherSnapshot {
        let coords: Vec<ChunkCoord> = self.wind.keys().copied().collect();
        let sorted = sort_chunks_morton(&coords);
        let wind_vectors = sorted.into_iter().map(|c| (c, self.wind_at(c))).collect();
        WeatherSnapshot {
            tick: self.last_updated_tick,
            lat_bins: self.lat_bins,
            lon_bins: self.lon_bins,
            cloud_water_column: self.cloud_water_column.clone(),
            updraft_column: self.updraft_column.clone(),
            wind_vectors,
        }
    }

    /// Removes per-chunk wind/updraft cache entries for an evicted chunk.
    pub fn evict_chunk(&mut self, coord: ChunkCoord) {
        self.wind.remove(&coord);
        self.updraft.remove(&coord);
    }
}

/// Configuration for the CPU wind and weather pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherStepConfig {
    /// Local inter-chunk thermal gradient wind gain (`m / (s · K)`).
    pub convection_constant: f32,
    /// Convective radial updraft gain per kelvin above reference temperature (`m / (s · K)`).
    pub updraft_gain: f32,
    /// Cadence in server ticks between weather updates (default `20` = 1.0 s at 20 Hz).
    pub update_interval_ticks: u64,
    /// Tick duration in seconds (default `0.05` s = 20 Hz).
    pub dt_seconds: f32,
    /// Optional planetary circulation & precipitation parameters.
    ///
    /// When `None`, [`step_weather`] computes purely local thermal forcing, while
    /// [`step_weather_world`] falls back to [`WeatherPlanetParams::starter`] for cloud
    /// column advection and precipitation rules.
    pub planet: Option<WeatherPlanetParams>,
    /// Number of deterministic precipitation columns attempted per saturated chunk per update.
    pub drops_per_chunk: u32,
    /// Liquid `fluid_level` deposited by a single rain injection (`1..=255`).
    pub rain_drop_fluid_level: u8,
    /// Cloud water column mass deducted per injected precipitation voxel (`kg/m²`).
    pub precip_water_cost_kg_m2: f32,
    /// World seed for deterministic `SimSalt::WeatherPrecipitation` sampling.
    pub world_seed: u64,
}

impl Default for WeatherStepConfig {
    fn default() -> Self {
        Self {
            convection_constant: 0.02,
            updraft_gain: 0.05,
            update_interval_ticks: DEFAULT_WEATHER_UPDATE_INTERVAL_TICKS,
            dt_seconds: 0.05,
            planet: None,
            drops_per_chunk: 4,
            rain_drop_fluid_level: 32,
            precip_water_cost_kg_m2: 0.1,
            world_seed: 0,
        }
    }
}

impl WeatherStepConfig {
    /// Creates a configuration bound to a specific planet's circulation and precipitation parameters.
    #[must_use]
    pub fn for_planet(planet: WeatherPlanetParams) -> Self {
        Self {
            planet: Some(planet),
            ..Self::default()
        }
    }
}

/// Summary counters returned by [`step_weather_world`].
#[derive(Debug, Default, Clone, PartialEq)]
pub struct WeatherStepStats {
    /// `true` if this tick fell on the weather update cadence and executed.
    pub updated: bool,
    /// Number of active chunks whose 3D wind vectors were updated.
    pub updated_chunks: usize,
    /// Number of liquid `water` rain voxels injected.
    pub rain_injected: usize,
    /// Number of `snow` voxels deposited.
    pub snow_injected: usize,
    /// Number of `ice` hail voxels injected.
    pub hail_injected: usize,
    /// Detailed precipitation events injected during this step (in deterministic Morton order).
    pub events: Vec<PrecipitationEvent>,
}

/// Updates per-chunk 3D wind vectors for `active` chunks (read-only world pass).
pub fn step_weather(
    world: &VoxelWorld,
    active: &[ChunkCoord],
    state: &mut WeatherState,
    config: WeatherStepConfig,
) {
    if active.is_empty() {
        return;
    }
    let sorted_coords = sort_chunks_morton(active);
    let computed: Vec<(ChunkCoord, Vec3, f32)> = sorted_coords
        .par_iter()
        .map(|&coord| {
            let (wind, updraft, _) = compute_chunk_wind_and_updraft(world, coord, config);
            (coord, wind, updraft)
        })
        .collect();

    for (coord, wind_vec, updraft_m_s) in computed {
        state.wind.insert(coord, wind_vec);
        state.updraft.insert(coord, updraft_m_s);
    }
}

/// Executes the full CPU-authoritative weather step on the configured tick cadence
/// (default every 20 ticks):
/// 1. Updates 3D planetary + thermal tangent wind and radial updrafts,
/// 2. Recharges and advects the CPU 2D spherical-shell cloud water-column field,
/// 3. Injects deterministic rain (`water`), `snow`, or hail (`ice`) into saturated chunks.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]
pub fn step_weather_world(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
    state: &mut WeatherState,
    config: WeatherStepConfig,
    tick: u64,
) -> WeatherStepStats {
    let interval = config.update_interval_ticks.max(1);
    if !tick.is_multiple_of(interval) {
        return WeatherStepStats::default();
    }

    let planet = config.planet.unwrap_or_default();
    if planet.atmosphere_height_m <= 0.0 {
        return WeatherStepStats::default();
    }
    let spin_axis = planet.spin_axis();
    let dt_weather = config.dt_seconds * (interval as f32);
    let sorted_coords = sort_chunks_morton(active);

    let chunk_samples: Vec<ChunkWeatherSample> = sorted_coords
        .par_iter()
        .map(|&coord| sample_chunk_weather(world, coord, materials, config, planet))
        .collect();

    for sample in &chunk_samples {
        state.wind.insert(sample.coord, sample.wind);
        state.updraft.insert(sample.coord, sample.updraft_m_s);
    }

    let mut forcing = vec![(0.0_f32, 0.0_f32, 0_u32); state.lat_bins * state.lon_bins];

    // Each column exchanges water through its exposed surface. A deeper
    // reservoir or an additional stack of dry chunks does not increase flux.
    for sample in &chunk_samples {
        let (li, lo) = dir_to_grid_bin(sample.r_hat, spin_axis, state.lat_bins, state.lon_bins);
        let idx = li * state.lon_bins + lo;
        let (area, updraft, count) = &mut forcing[idx];
        *area += sample.water_fraction;
        *updraft += sample.updraft_m_s;
        *count += 1;
    }

    for (idx, (area, sum_u, count)) in forcing.into_iter().enumerate() {
        if count > 0 {
            let exposure = area / count as f32;
            let water = &mut state.cloud_water_column[idx];
            *water = (exposure * planet.evaporation_rate_kg_m2_s.max(0.0))
                .mul_add(dt_weather, *water)
                .min(planet.max_cloud_water_kg_m2);
            let chunk_avg = sum_u / (count as f32);
            state.updraft_column[idx] = state.updraft_column[idx].max(chunk_avg);
        }
    }

    advect_cloud_columns(state, planet, dt_weather);

    let water_id = materials.id_of("water");
    let snow_id = materials.id_of("snow");
    let ice_id = materials.id_of("ice");

    let mut result = WeatherStepStats {
        updated: true,
        updated_chunks: sorted_coords.len(),
        ..WeatherStepStats::default()
    };

    for sample in &chunk_samples {
        let (li, lo) = dir_to_grid_bin(sample.r_hat, spin_axis, state.lat_bins, state.lon_bins);
        let idx = li * state.lon_bins + lo;
        if state.cloud_water_column[idx] < planet.saturation_threshold_kg_m2 {
            continue;
        }

        let effective_updraft = sample.updraft_m_s.max(state.updraft_column[idx]);
        let mut rng = chunk_rng(
            config.world_seed,
            sample.coord,
            tick,
            SimSalt::WeatherPrecipitation,
        );

        let up_dir = dominant_direction(sample.r_hat);
        for _ in 0..config.drops_per_chunk {
            if state.cloud_water_column[idx] < planet.saturation_threshold_kg_m2 {
                break;
            }
            let u = (rng.next_u64() as usize % CHUNK_SIZE) as u8;
            let v = (rng.next_u64() as usize % CHUNK_SIZE) as u8;

            let Some((drop_pos, local_temp_k)) =
                find_top_atmosphere_cell(world, materials, sample, up_dir, u, v)
            else {
                continue;
            };

            let kind = classify_precipitation(
                local_temp_k,
                effective_updraft,
                planet.hail_updraft_threshold_m_s,
            );

            if inject_precipitation_voxel(
                world,
                drop_pos,
                kind,
                local_temp_k,
                config.rain_drop_fluid_level,
                water_id,
                snow_id,
                ice_id,
            ) {
                state.cloud_water_column[idx] = (state.cloud_water_column[idx]
                    - config.precip_water_cost_kg_m2.max(0.0))
                .max(0.0);
                match kind {
                    PrecipitationKind::Rain => result.rain_injected += 1,
                    PrecipitationKind::Snow => result.snow_injected += 1,
                    PrecipitationKind::Hail => result.hail_injected += 1,
                }
                result.events.push(PrecipitationEvent {
                    pos: drop_pos,
                    kind,
                    temperature_k: local_temp_k,
                });
            }
        }
    }

    state.last_updated_tick = tick;
    result
}

#[derive(Debug, Clone, Copy)]
struct ChunkWeatherSample {
    coord: ChunkCoord,
    r_hat: Vec3,
    wind: Vec3,
    updraft_m_s: f32,
    mean_temp_k: f32,
    water_fraction: f32,
}

#[allow(clippy::cast_precision_loss)]
fn sample_chunk_weather(
    world: &VoxelWorld,
    coord: ChunkCoord,
    materials: &MaterialRegistry,
    config: WeatherStepConfig,
    planet: WeatherPlanetParams,
) -> ChunkWeatherSample {
    let (wind, updraft_m_s, mean_temp_k) = compute_chunk_wind_and_updraft(world, coord, config);
    let r_hat = chunk_radial_unit(coord, planet.center);

    let water_fraction = if planet.evaporation_rate_kg_m2_s > 0.0 {
        materials.id_of("water").map_or(0.0, |water_id| {
            exposed_water_fraction(world, coord, dominant_direction(r_hat), materials, water_id)
        })
    } else {
        0.0
    };

    ChunkWeatherSample {
        coord,
        r_hat,
        wind,
        updraft_m_s,
        mean_temp_k,
        water_fraction,
    }
}

fn compute_chunk_wind_and_updraft(
    world: &VoxelWorld,
    coord: ChunkCoord,
    config: WeatherStepConfig,
) -> (Vec3, f32, f32) {
    let center_temp = average_chunk_temperature(world, coord);
    let grad_x = average_chunk_temperature(
        world,
        ChunkCoord {
            x: coord.x + 1,
            ..coord
        },
    ) - average_chunk_temperature(
        world,
        ChunkCoord {
            x: coord.x - 1,
            ..coord
        },
    );
    let grad_y = average_chunk_temperature(
        world,
        ChunkCoord {
            y: coord.y + 1,
            ..coord
        },
    ) - average_chunk_temperature(
        world,
        ChunkCoord {
            y: coord.y - 1,
            ..coord
        },
    );
    let grad_z = average_chunk_temperature(
        world,
        ChunkCoord {
            z: coord.z + 1,
            ..coord
        },
    ) - average_chunk_temperature(
        world,
        ChunkCoord {
            z: coord.z - 1,
            ..coord
        },
    );

    let raw_thermal = -Vec3::new(grad_x, grad_y, grad_z) * config.convection_constant;
    let updraft = ((center_temp - DEFAULT_TEMPERATURE_KELVIN) * config.updraft_gain).max(0.0);
    let Some(planet) = config.planet else {
        return (raw_thermal, updraft, center_temp);
    };

    let r_hat = chunk_radial_unit(coord, planet.center);
    let spin_axis = planet.spin_axis();
    let planetary_wind = planetary_circulation_wind(r_hat, spin_axis, planet);
    let combined = planetary_wind + raw_thermal;
    let tangent_wind = combined - r_hat * combined.dot(r_hat);
    let radial_thermal = raw_thermal.dot(r_hat).max(0.0);
    (tangent_wind, updraft + radial_thermal, center_temp)
}

/// Evaluates three-cell Coriolis/latitudinal tangent wind (m/s) on a rotating tilted planet.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn planetary_circulation_wind(
    r_hat: Vec3,
    spin_axis: Vec3,
    planet: WeatherPlanetParams,
) -> Vec3 {
    if planet.rotation_period_seconds <= 0.0 || !planet.rotation_period_seconds.is_finite() {
        return Vec3::ZERO;
    }
    let sin_lat = r_hat.dot(spin_axis).clamp(-1.0, 1.0);
    let lat = sin_lat.asin();

    let mut east = spin_axis.cross(r_hat);
    if east.length_squared() < 1e-6 {
        let fallback = if spin_axis.x.abs() < 0.9 {
            Vec3::X
        } else {
            Vec3::Z
        };
        east = spin_axis.cross(fallback);
    }
    east = east.normalize_or_zero();
    let north = r_hat.cross(east).normalize_or_zero();

    let omega = TAU / planet.rotation_period_seconds;
    let coriolis = 2.0 * omega * sin_lat;
    let speed_scale = (omega * planet.radius_m as f32).clamp(0.0, 40.0);

    let u_zonal = -(3.0 * lat).cos() * speed_scale * 0.25;
    let v_meridional = (2.0 * lat).sin() * coriolis.abs().sqrt() * 2.0;

    east * u_zonal + north * v_meridional
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn advect_cloud_columns(state: &mut WeatherState, planet: WeatherPlanetParams, dt_seconds: f32) {
    if dt_seconds <= 0.0 || planet.radius_m <= 1.0 {
        return;
    }
    let lat_bins = state.lat_bins;
    let lon_bins = state.lon_bins;
    let spin_axis = planet.spin_axis();
    let d_lat = PI / (lat_bins as f32);
    let d_lon = TAU / (lon_bins as f32);
    let radius = planet.radius_m as f32;

    let mut next_water = vec![0.0f32; lat_bins * lon_bins];
    let mut next_updraft = vec![0.0f32; lat_bins * lon_bins];

    for li in 0..lat_bins {
        let lat = ((li as f32) + 0.5).mul_add(d_lat, -FRAC_PI_2);
        let cos_lat = lat.cos().max(0.1);
        for lo in 0..lon_bins {
            let lon = ((lo as f32) + 0.5).mul_add(d_lon, -PI);
            let r_hat = lat_lon_to_dir(lat, lon, spin_axis);
            let wind = planetary_circulation_wind(r_hat, spin_axis, planet);

            let mut east = spin_axis.cross(r_hat);
            if east.length_squared() < 1e-6 {
                east = Vec3::Z;
            }
            east = east.normalize_or_zero();
            let north = r_hat.cross(east).normalize_or_zero();

            let u = wind.dot(east);
            let v = wind.dot(north);

            let src_lat =
                (lat - (v * dt_seconds / radius)).clamp(-FRAC_PI_2 + 1e-4, FRAC_PI_2 - 1e-4);
            let src_lon = wrap_lon(lon - (u * dt_seconds / (radius * cos_lat)));

            let lat_f = ((src_lat + FRAC_PI_2) / d_lat - 0.5).clamp(0.0, (lat_bins - 1) as f32);
            let lon_f = ((src_lon + PI) / d_lon - 0.5).rem_euclid(lon_bins as f32);

            let li0 = (lat_f.floor() as usize).min(lat_bins - 1);
            let li1 = (li0 + 1).min(lat_bins - 1);
            let t_lat = lat_f - (li0 as f32);

            let lo0 = (lon_f.floor() as usize) % lon_bins;
            let lo1 = (lo0 + 1) % lon_bins;
            let t_lon = lon_f - lon_f.floor();

            let sample_grid = |grid: &[f32]| -> f32 {
                let c00 = grid[li0 * lon_bins + lo0];
                let c01 = grid[li0 * lon_bins + lo1];
                let c10 = grid[li1 * lon_bins + lo0];
                let c11 = grid[li1 * lon_bins + lo1];
                let top = c00.mul_add(1.0 - t_lon, c01 * t_lon);
                let bot = c10.mul_add(1.0 - t_lon, c11 * t_lon);
                top.mul_add(1.0 - t_lat, bot * t_lat)
            };

            let dst = li * lon_bins + lo;
            next_water[dst] =
                sample_grid(&state.cloud_water_column).clamp(0.0, planet.max_cloud_water_kg_m2);
            next_updraft[dst] = sample_grid(&state.updraft_column).max(0.0);
        }
    }

    state.cloud_water_column = next_water;
    state.updraft_column = next_updraft;
}

fn classify_precipitation(
    temp_k: f32,
    updraft_m_s: f32,
    hail_updraft_threshold_m_s: f32,
) -> PrecipitationKind {
    if updraft_m_s >= hail_updraft_threshold_m_s {
        PrecipitationKind::Hail
    } else if temp_k < FREEZING_POINT_WATER_K {
        PrecipitationKind::Snow
    } else {
        PrecipitationKind::Rain
    }
}

#[allow(clippy::cast_possible_truncation)]
fn column_top(dir: Direction, u: u8, v: u8) -> LocalPos {
    let last = (CHUNK_SIZE - 1) as u8;
    match dir {
        Direction::PosY => LocalPos::new(u, last, v),
        Direction::NegY => LocalPos::new(u, 0, v),
        Direction::PosX => LocalPos::new(last, u, v),
        Direction::NegX => LocalPos::new(0, u, v),
        Direction::PosZ => LocalPos::new(u, v, last),
        Direction::NegZ => LocalPos::new(u, v, 0),
    }
}

fn open_air(voxel: Voxel, materials: &MaterialRegistry) -> bool {
    voxel_fluid_species(voxel, materials).map_or(voxel.material == VACUUM_MATERIAL_ID, |species| {
        is_gas_voxel(voxel, species, materials)
    })
}

/// The outermost surface in the resident column. Start above any loaded
/// canopy or roof and walk inward, never searching for air below a solid.
fn exterior_surface(
    world: &VoxelWorld,
    materials: &MaterialRegistry,
    coord: ChunkCoord,
    up: Direction,
    u: u8,
    v: u8,
) -> Option<(WorldPos, Voxel)> {
    let top = coord.to_world_pos(column_top(up, u, v));
    let mut pos = top;
    let mut height = 0;
    while world
        .get_chunk(up.surface_offset(pos, 0, 1, 0).to_chunk_and_local().0)
        .is_some()
    {
        pos = up.surface_offset(pos, 0, CHUNK_SIZE_I64, 0);
        height += CHUNK_SIZE_I64;
    }
    for step in 0..(height + CHUNK_SIZE_I64) {
        let contact = up.surface_offset(pos, 0, -step, 0);
        let cell = world.get_voxel(contact);
        if !open_air(cell, materials) {
            return Some((contact, cell));
        }
    }
    None
}

#[expect(
    clippy::cast_precision_loss,
    reason = "a chunk face contains 1024 cells"
)]
fn exposed_water_fraction(
    world: &VoxelWorld,
    coord: ChunkCoord,
    up: Direction,
    materials: &MaterialRegistry,
    water_id: MaterialId,
) -> f32 {
    let Some(chunk) = world.get_chunk(coord) else {
        return 0.0;
    };
    let Some(ext) = chunk.ext.as_deref() else {
        return 0.0;
    };
    let mut exposed = 0_u32;
    for (index, &species) in ext.fluid_type.iter().enumerate() {
        if species != water_id || ext.fluid_level[index] == 0 {
            continue;
        }
        let local = LocalPos::from_index(index);
        let p = coord.to_world_pos(local);
        let above = up.surface_offset(p, 0, 1, 0);
        if !open_air(world.get_voxel(above), materials) {
            continue;
        }
        let (u, v) = match up {
            Direction::PosX | Direction::NegX => (local.y, local.z),
            Direction::PosY | Direction::NegY => (local.x, local.z),
            Direction::PosZ | Direction::NegZ => (local.x, local.y),
        };
        if let Some((surface, cell)) = exterior_surface(world, materials, coord, up, u, v)
            && surface == p
            && cell.temperature_kelvin() >= FREEZING_POINT_WATER_K
        {
            exposed += 1;
        }
    }
    exposed as f32 / (CHUNK_SIZE * CHUNK_SIZE) as f32
}

fn find_top_atmosphere_cell(
    world: &VoxelWorld,
    materials: &MaterialRegistry,
    sample: &ChunkWeatherSample,
    up: Direction,
    u: u8,
    v: u8,
) -> Option<(WorldPos, f32)> {
    let (surface, _) = exterior_surface(world, materials, sample.coord, up, u, v)?;
    let pos = up.surface_offset(surface, 0, 1, 0);
    let (coord, local) = pos.to_chunk_and_local();
    let air = world.get_chunk(coord)?.get(local);
    let temperature = air.temperature_kelvin();
    Some((
        pos,
        if temperature > 0.0 {
            temperature
        } else {
            sample.mean_temp_k
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn inject_precipitation_voxel(
    world: &mut VoxelWorld,
    pos: WorldPos,
    kind: PrecipitationKind,
    temp_k: f32,
    rain_level: u8,
    water_id: Option<MaterialId>,
    snow_id: Option<MaterialId>,
    ice_id: Option<MaterialId>,
) -> bool {
    let mut cell = world.get_voxel(pos);
    if cell.material != VACUUM_MATERIAL_ID {
        return false;
    }

    match kind {
        PrecipitationKind::Rain => {
            let Some(wid) = water_id else {
                return false;
            };
            let add = rain_level.max(1);
            cell.material = VACUUM_MATERIAL_ID;
            cell.fluid_type = wid;
            cell.fluid_level = add;
            cell.set_temperature_kelvin(temp_k.max(FREEZING_POINT_WATER_K));
        }
        PrecipitationKind::Snow => {
            let Some(mat_id) = snow_id else {
                return false;
            };
            cell.material = mat_id;
            cell.fluid_type = VACUUM_MATERIAL_ID;
            cell.fluid_level = 0;
            cell.set_pressure_pascal(0.0);
            cell.set_temperature_kelvin(temp_k.clamp(1.0, FREEZING_POINT_WATER_K - 1.0));
        }
        PrecipitationKind::Hail => {
            let Some(mat_id) = ice_id else {
                return false;
            };
            cell.material = mat_id;
            cell.fluid_type = VACUUM_MATERIAL_ID;
            cell.fluid_level = 0;
            cell.set_pressure_pascal(0.0);
            cell.set_temperature_kelvin(temp_k.clamp(1.0, FREEZING_POINT_WATER_K - 2.0));
        }
    }
    let _ = world.set_voxel(pos, cell);
    true
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn chunk_radial_unit(coord: ChunkCoord, center: WorldPos) -> Vec3 {
    let half = (CHUNK_SIZE_I64 as f64) * 0.5;
    let cx = (i64::from(coord.x) * CHUNK_SIZE_I64) as f64 + half;
    let cy = (i64::from(coord.y) * CHUNK_SIZE_I64) as f64 + half;
    let cz = (i64::from(coord.z) * CHUNK_SIZE_I64) as f64 + half;
    let v = Vec3::new(
        (cx - center.x as f64) as f32,
        (cy - center.y as f64) as f32,
        (cz - center.z as f64) as f32,
    );
    if v.length_squared() < 1e-6 {
        Vec3::Y
    } else {
        v.normalize()
    }
}

fn dominant_direction(v: Vec3) -> Direction {
    let ax = v.x.abs();
    let ay = v.y.abs();
    let az = v.z.abs();
    if ax >= ay && ax >= az {
        if v.x >= 0.0 {
            Direction::PosX
        } else {
            Direction::NegX
        }
    } else if ay >= az {
        if v.y >= 0.0 {
            Direction::PosY
        } else {
            Direction::NegY
        }
    } else if v.z >= 0.0 {
        Direction::PosZ
    } else {
        Direction::NegZ
    }
}

fn spin_basis(spin_axis: Vec3) -> (Vec3, Vec3, Vec3) {
    let up = if spin_axis.length_squared() < 1e-6 {
        Vec3::Y
    } else {
        spin_axis.normalize()
    };
    let ref_vec = if up.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
    let b1 = up.cross(ref_vec).normalize();
    let b2 = up.cross(b1).normalize();
    (b1, b2, up)
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
fn dir_to_grid_bin(
    r_hat: Vec3,
    spin_axis: Vec3,
    lat_bins: usize,
    lon_bins: usize,
) -> (usize, usize) {
    let (b1, b2, up) = spin_basis(spin_axis);
    let r = if r_hat.length_squared() < 1e-6 {
        up
    } else {
        r_hat.normalize()
    };
    let sin_lat = r.dot(up).clamp(-1.0, 1.0);
    let lat = sin_lat.asin();
    // Resolve the antimeridian in f64. The fast f32 atan2 approximation
    // can place an exact half-turn one ULP inside the last longitude bin.
    let lon = f64::from(r.dot(b2)).atan2(f64::from(r.dot(b1)));

    let lat_norm = (lat + FRAC_PI_2) / PI;
    let lon_norm = (lon + std::f64::consts::PI) / std::f64::consts::TAU;
    let li =
        ((lat_norm * lat_bins as f32).floor() as isize).clamp(0, (lat_bins - 1) as isize) as usize;
    let lo = ((lon_norm * lon_bins as f64).floor() as isize).rem_euclid(lon_bins as isize) as usize;
    (li, lo)
}

fn lat_lon_to_dir(lat: f32, lon: f32, spin_axis: Vec3) -> Vec3 {
    let (b1, b2, up) = spin_basis(spin_axis);
    let cos_lat = lat.cos();
    (up * lat.sin() + b1 * (cos_lat * lon.cos()) + b2 * (cos_lat * lon.sin())).normalize()
}

fn wrap_lon(lon: f32) -> f32 {
    let shifted = (lon + PI).rem_euclid(TAU);
    shifted - PI
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn average_chunk_temperature(world: &VoxelWorld, coord: ChunkCoord) -> f32 {
    let Some(ext) = world
        .get_chunk(coord)
        .and_then(|chunk| chunk.ext.as_deref())
    else {
        return DEFAULT_TEMPERATURE_KELVIN;
    };
    let total: f64 = ext
        .temperature
        .iter()
        .map(|&raw| f64::from(decode_temperature_kelvin(raw)))
        .sum();
    (total / CHUNK_VOLUME as f64) as f32
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use super::{WeatherPlanetParams, WeatherState, WeatherStepConfig, step_weather};

    #[test]
    fn weather_points_away_from_hotter_neighbor() {
        let mut world = VoxelWorld::new();
        let center = ChunkCoord { x: 0, y: 0, z: 0 };
        let east = ChunkCoord { x: 1, y: 0, z: 0 };
        let _ = world.set_voxel(
            WorldPos { x: 0, y: 0, z: 0 },
            Voxel::solid(2).with_temperature_kelvin(300.0),
        );
        let _ = world.set_voxel(
            WorldPos { x: 32, y: 0, z: 0 },
            Voxel::solid(2).with_temperature_kelvin(1200.0),
        );
        let mut state = WeatherState::new();
        step_weather(
            &world,
            &[center, east],
            &mut state,
            WeatherStepConfig::default(),
        );
        assert!(state.wind_at(center).x < 0.0);
    }

    #[test]
    fn planetary_wind_is_tangent_to_spherical_surface() {
        let world = VoxelWorld::new();
        let planet = WeatherPlanetParams::starter();
        let coord = ChunkCoord {
            x: 100,
            y: 120,
            z: -80,
        };
        let mut state = WeatherState::new();
        step_weather(
            &world,
            &[coord],
            &mut state,
            WeatherStepConfig::for_planet(planet),
        );
        let wind = state.wind_at(coord);
        assert!(wind.length() > 0.1, "expected non-zero planetary wind");
        let r_hat = super::chunk_radial_unit(coord, planet.center);
        assert!(
            wind.dot(r_hat).abs() < 1e-4,
            "wind {wind:?} should be tangent to radial vector {r_hat:?}"
        );
    }
}
