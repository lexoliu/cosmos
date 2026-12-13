//! 3D thermal solver for voxel chunks.
//!
//! Implements a contiguous per-chunk property cache, harmonic-mean Fourier
//! conduction with 3D FTCS stability substepping, radial Rayleigh convection,
//! and Stefan-Boltzmann radiation with gas-band absorption.

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use cosmos_core::coord::{
    CHUNK_SIZE, CHUNK_SIZE_I64, CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos,
};
use cosmos_core::direction::Direction;
use cosmos_core::material::{MaterialDef, MaterialRegistry, Phase};
use cosmos_core::sim::{SimSalt, chunk_rng, next_unit_f32};
use cosmos_core::voxel::{
    MAX_ENCODABLE_TEMPERATURE_KELVIN, MaterialId, Voxel, encode_temperature_kelvin,
};
use cosmos_voxel::{ChunkData, VoxelWorld};

use crate::active::{checkerboard_groups_from_slice, sort_chunks_morton};

/// Stefan-Boltzmann constant σ in W/(m²·K⁴).
pub const STEFAN_BOLTZMANN_SIGMA: f64 = 5.670_374_419e-8;

/// Universal gravitational constant G in N·m²/kg².
pub const GRAVITATIONAL_CONSTANT: f64 = 6.674_30e-11;

/// Minimum local gravitational acceleration (m/s²) required for buoyancy convection.
pub const MICROGRAVITY_THRESHOLD_M_S2: f32 = 0.05;

/// Default cosmic/vacuum ambient radiation sink temperature (K).
pub const DEFAULT_AMBIENT_TEMPERATURE_K: f32 = 2.725;

/// 3D explicit FTCS stability factor: `0.9 * (1 / 6) = 0.15`.
const FTCS_3D_SAFETY_FACTOR: f64 = 0.15;

/// Safety cap on per-tick conduction substeps for extreme synthetic conductivities.
const MAX_CONDUCTION_SUBSTEPS: u32 = 4096;

/// Voxel edge length `L` in metres (1 voxel = 1 m exactly).
const VOXEL_LENGTH_M: f64 = 1.0;

/// Chunk edge size as `i32` for sign-safe neighbour arithmetic.
const CHUNK_SIZE_I32: i32 = 32;
const _: () = assert!(CHUNK_SIZE == 32);

/// Effective physical phase of a voxel's active thermal medium.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VoxelPhase {
    /// True vacuum (zero mass, zero heat capacity).
    #[default]
    Vacuum,
    /// Structural solid (`voxel.material != 0`).
    Solid,
    /// Mobile liquid (`voxel.material == 0 && fluid_type != 0`).
    Liquid,
    /// Mobile gas or boiled vapour (`voxel.material == 0 && fluid_type != 0`).
    Gas,
}

/// Gravity model governing radial buoyancy convection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GravityField {
    /// Deep-space microgravity (`g = 0`; convection disabled).
    Microgravity,
    /// Uniform directional gravity field (downward direction and acceleration in m/s²).
    Uniform {
        /// Direction of gravitational pull (toward lower potential).
        down: Direction,
        /// Acceleration magnitude in m/s².
        accel_m_s2: f32,
    },
    /// Spherical planetary gravity (`g = G * mass_kg / r²`) directed toward `center`.
    Planetary {
        /// Planet centre in world voxel coordinates (metres).
        center: WorldPos,
        /// Planet mass in kg.
        mass_kg: f64,
    },
}

impl Default for GravityField {
    fn default() -> Self {
        Self::Uniform {
            down: Direction::NegY,
            accel_m_s2: 9.81,
        }
    }
}

/// Configuration for a single thermal simulation tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalStepConfig {
    /// Tick duration in seconds (default `0.05` s = 20 Hz).
    pub dt_seconds: f32,
    /// Minimum temperature difference `ΔT_crit` (K) to trigger buoyancy convection.
    pub convection_threshold_kelvin: f32,
    /// Background radiation sink temperature `T_env` (K) seen through vacuum or gas.
    pub ambient_temperature_k: f32,
    /// Whether Stefan-Boltzmann surface radiation is active during this step.
    pub radiation_enabled: bool,
    /// Gravitational field for radial buoyancy convection.
    pub gravity: GravityField,
    /// World seed for deterministic `chunk_rng` sampling.
    pub world_seed: u64,
    /// Authoritative simulation tick index for deterministic `chunk_rng` sampling.
    pub tick: u64,
}

impl Default for ThermalStepConfig {
    fn default() -> Self {
        Self {
            dt_seconds: 0.05,
            convection_threshold_kelvin: 5.0,
            ambient_temperature_k: DEFAULT_AMBIENT_TEMPERATURE_K,
            radiation_enabled: true,
            gravity: GravityField::default(),
            world_seed: 0,
            tick: 0,
        }
    }
}

/// Summary counters returned by a thermal step.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ThermalStepStats {
    /// Number of voxels whose quantized `Voxel` temperature changed.
    pub updated_voxels: usize,
    /// Number of buoyant fluid pairs swapped by radial convection.
    pub convective_exchanges: usize,
    /// Number of Fourier stability substeps executed in this tick.
    pub substeps: u32,
    /// Net energy radiated out of the active domain into the background environment (J).
    pub radiated_energy_j: f64,
    /// Active chunks whose thermal or phase state changed this tick (for idle-sleep tracking).
    pub changed_chunks: FxHashSet<ChunkCoord>,
    /// Per-chunk 6-bit face masks (matching [`Direction::all()`]) where heat crossed a chunk boundary.
    pub boundary_flux_faces: FxHashMap<ChunkCoord, u8>,
}

/// Pre-expanded per-voxel thermal properties stored contiguously per active chunk.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ThermalProps {
    /// Active material species (`0` for vacuum).
    pub species: MaterialId,
    /// Effective phase of the voxel.
    pub phase: VoxelPhase,
    /// Thermal conductivity `k` in W/(m·K).
    pub thermal_conductivity: f32,
    /// Effective bulk mass density `ρ` in kg/m³ (for 1 m³ voxel, equals mass in kg).
    pub density: f32,
    /// Specific heat capacity `c_p` in J/(kg·K).
    pub specific_heat: f32,
    /// Volumetric heat capacity `C = m · c_p` in J/K (for 1 m³ voxel).
    pub heat_capacity_j_per_k: f64,
    /// Surface emissivity `ε` in `0.0..=1.0`.
    pub emissivity: f32,
    /// Dynamic viscosity `μ` in Pa·s.
    pub viscosity: f32,
    /// Volumetric spectral optical absorption `[r, g, b]` in m⁻¹.
    pub absorption: [f32; 3],
    /// Mean Beer-Lambert gas absorptivity `α_mean = mean(1 - exp(-a_band * L))` in `0.0..=1.0`.
    pub gas_absorptivity: f32,
    /// True if thermal radiation passes into/through this cell (vacuum or gas).
    pub radiates_through: bool,
}

/// Contiguous `[ThermalProps; CHUNK_VOLUME]` cache for one active chunk.
#[derive(Debug, Clone)]
pub struct ChunkThermalCache {
    props: Box<[ThermalProps; CHUNK_VOLUME]>,
    non_vacuum_indices: Vec<u16>,
    fingerprint: u64,
}

impl ChunkThermalCache {
    /// Returns the contiguous slice of per-voxel thermal properties.
    #[must_use]
    pub fn props(&self) -> &[ThermalProps; CHUNK_VOLUME] {
        &self.props
    }

    /// Returns indices of non-vacuum voxels in ascending `LocalPos` index order.
    #[must_use]
    pub fn non_vacuum_indices(&self) -> &[u16] {
        &self.non_vacuum_indices
    }
}

/// Persistent per-world thermal and phase-change runtime state.
///
/// Holds:
/// - Per-active-chunk contiguous `[ThermalProps; CHUNK_VOLUME]` caches invalidated
///   only when chunk materials/fluids change.
/// - Sparse sub-kelvin sensible enthalpy remainders (J) so fixed-point `Voxel`
///   temperature quantization never stalls small gradients or drifts total energy.
/// - Sparse phase-change latent enthalpy accumulators (J), mirroring
///   `ChunkData::latent_heat_j`, plus vapour/condensed phase flags and sub-quantum
///   mass remainders for strict mass and enthalpy conservation across Solid ↔ Liquid ↔ Gas.
#[derive(Debug, Default, Clone)]
pub struct ThermalState {
    prop_caches: FxHashMap<ChunkCoord, ChunkThermalCache>,
    sub_kelvin_energy_j: FxHashMap<ChunkCoord, FxHashMap<LocalPos, f64>>,
    latent_heat_j: FxHashMap<ChunkCoord, FxHashMap<LocalPos, f64>>,
    vapor_voxels: FxHashMap<ChunkCoord, FxHashSet<LocalPos>>,
    condensed_voxels: FxHashMap<ChunkCoord, FxHashSet<LocalPos>>,
    mass_remainder_kg: FxHashMap<ChunkCoord, FxHashMap<LocalPos, f64>>,
    cache_hits: u64,
    cache_rebuilds: u64,
}

impl ThermalState {
    /// Creates an empty thermal state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Invalidates the cached `[ThermalProps; CHUNK_VOLUME]` for `coord`.
    pub fn invalidate_chunk(&mut self, coord: ChunkCoord) {
        self.prop_caches.remove(&coord);
    }

    /// Removes all cached properties and sparse per-voxel thermal/phase metadata
    /// for an evicted chunk so streaming eviction does not retain dead chunk entries.
    pub fn evict_chunk(&mut self, coord: ChunkCoord) {
        self.prop_caches.remove(&coord);
        self.sub_kelvin_energy_j.remove(&coord);
        self.latent_heat_j.remove(&coord);
        self.vapor_voxels.remove(&coord);
        self.condensed_voxels.remove(&coord);
        self.mass_remainder_kg.remove(&coord);
    }

    /// Clears all cached `[ThermalProps; CHUNK_VOLUME]` tables.
    pub fn clear_caches(&mut self) {
        self.prop_caches.clear();
    }

    /// Returns total property cache hits since creation.
    #[must_use]
    pub const fn cache_hits(&self) -> u64 {
        self.cache_hits
    }

    /// Returns total property cache rebuilds since creation.
    #[must_use]
    pub const fn cache_rebuilds(&self) -> u64 {
        self.cache_rebuilds
    }

    /// Returns the cached `[ThermalProps; CHUNK_VOLUME]` for `coord`, if built.
    #[must_use]
    pub fn chunk_props(&self, coord: ChunkCoord) -> Option<&[ThermalProps; CHUNK_VOLUME]> {
        self.prop_caches.get(&coord).map(ChunkThermalCache::props)
    }

    /// Returns the sparse sub-kelvin sensible energy remainder (J) at `(coord, local)`.
    #[must_use]
    pub fn sub_kelvin_energy_j(&self, coord: ChunkCoord, local: LocalPos) -> f64 {
        self.sub_kelvin_energy_j
            .get(&coord)
            .and_then(|map| map.get(&local))
            .copied()
            .unwrap_or(0.0)
    }

    /// Sets the sparse sub-kelvin sensible energy remainder (J) at `(coord, local)`.
    pub fn set_sub_kelvin_energy_j(&mut self, coord: ChunkCoord, local: LocalPos, joules: f64) {
        if joules.abs() <= 1e-12 || !joules.is_finite() {
            if let Some(map) = self.sub_kelvin_energy_j.get_mut(&coord) {
                map.remove(&local);
                if map.is_empty() {
                    self.sub_kelvin_energy_j.remove(&coord);
                }
            }
        } else {
            self.sub_kelvin_energy_j
                .entry(coord)
                .or_default()
                .insert(local, joules);
        }
    }

    /// Returns the sparse latent heat accumulator (J) at `(coord, local)`.
    #[must_use]
    pub fn latent_heat_j(&self, coord: ChunkCoord, local: LocalPos) -> f64 {
        self.latent_heat_j
            .get(&coord)
            .and_then(|map| map.get(&local))
            .copied()
            .unwrap_or(0.0)
    }

    /// Sets the sparse latent heat accumulator (J) at `(coord, local)`.
    pub fn set_latent_heat_j(&mut self, coord: ChunkCoord, local: LocalPos, joules: f64) {
        if joules.abs() <= 1e-12 || !joules.is_finite() {
            self.clear_latent_heat_j(coord, local);
        } else {
            self.latent_heat_j
                .entry(coord)
                .or_default()
                .insert(local, joules);
        }
    }

    /// Clears the sparse latent heat entry at `(coord, local)`.
    pub fn clear_latent_heat_j(&mut self, coord: ChunkCoord, local: LocalPos) {
        if let Some(map) = self.latent_heat_j.get_mut(&coord) {
            map.remove(&local);
            if map.is_empty() {
                self.latent_heat_j.remove(&coord);
            }
        }
    }

    /// Returns all non-zero latent heat entries for `coord` sorted by `LocalPos::to_index()`.
    #[must_use]
    pub fn latent_heat_entries(&self, coord: ChunkCoord) -> Vec<(LocalPos, f64)> {
        let Some(map) = self.latent_heat_j.get(&coord) else {
            return Vec::new();
        };
        let mut entries: Vec<(LocalPos, f64)> = map.iter().map(|(&pos, &j)| (pos, j)).collect();
        entries.sort_unstable_by_key(|(pos, _)| pos.to_index());
        entries
    }

    /// Returns `true` if the mobile fluid at `(coord, local)` is currently vaporised gas.
    #[must_use]
    pub fn is_vapor(&self, coord: ChunkCoord, local: LocalPos) -> bool {
        self.vapor_voxels
            .get(&coord)
            .is_some_and(|set| set.contains(&local))
    }

    /// Marks or clears `(coord, local)` as vaporised gas.
    pub fn set_vapor(&mut self, coord: ChunkCoord, local: LocalPos, is_vapor: bool) {
        if is_vapor {
            self.set_condensed_liquid(coord, local, false);
            self.vapor_voxels.entry(coord).or_default().insert(local);
        } else if let Some(set) = self.vapor_voxels.get_mut(&coord) {
            set.remove(&local);
            if set.is_empty() {
                self.vapor_voxels.remove(&coord);
            }
        }
    }

    /// Returns `true` if a `Phase::Gas` material at `(coord, local)` is currently condensed liquid.
    #[must_use]
    pub fn is_condensed_liquid(&self, coord: ChunkCoord, local: LocalPos) -> bool {
        self.condensed_voxels
            .get(&coord)
            .is_some_and(|set| set.contains(&local))
    }

    /// Marks or clears `(coord, local)` as condensed cryogenic liquid.
    pub fn set_condensed_liquid(&mut self, coord: ChunkCoord, local: LocalPos, is_liquid: bool) {
        if is_liquid {
            self.set_vapor(coord, local, false);
            self.condensed_voxels
                .entry(coord)
                .or_default()
                .insert(local);
        } else if let Some(set) = self.condensed_voxels.get_mut(&coord) {
            set.remove(&local);
            if set.is_empty() {
                self.condensed_voxels.remove(&coord);
            }
        }
    }

    /// Returns the sub-quantum mass remainder (kg) for `(coord, local)`.
    #[must_use]
    pub fn mass_remainder_kg(&self, coord: ChunkCoord, local: LocalPos) -> f64 {
        self.mass_remainder_kg
            .get(&coord)
            .and_then(|map| map.get(&local))
            .copied()
            .unwrap_or(0.0)
    }

    /// Sets the sub-quantum mass remainder (kg) for `(coord, local)`.
    pub fn set_mass_remainder_kg(&mut self, coord: ChunkCoord, local: LocalPos, kg: f64) {
        if kg.abs() <= 1e-12 || !kg.is_finite() {
            if let Some(map) = self.mass_remainder_kg.get_mut(&coord) {
                map.remove(&local);
                if map.is_empty() {
                    self.mass_remainder_kg.remove(&coord);
                }
            }
        } else {
            self.mass_remainder_kg
                .entry(coord)
                .or_default()
                .insert(local, kg);
        }
    }

    /// Clears all sparse thermal and phase metadata for `(coord, local)` (e.g. when voxel becomes vacuum).
    pub fn clear_voxel(&mut self, coord: ChunkCoord, local: LocalPos) {
        self.set_sub_kelvin_energy_j(coord, local, 0.0);
        self.clear_latent_heat_j(coord, local);
        self.set_vapor(coord, local, false);
        self.set_condensed_liquid(coord, local, false);
        self.set_mass_remainder_kg(coord, local, 0.0);
    }

    /// Swaps all sparse thermal/phase metadata between two voxel locations.
    pub fn swap_voxels(
        &mut self,
        coord_a: ChunkCoord,
        local_a: LocalPos,
        coord_b: ChunkCoord,
        local_b: LocalPos,
    ) {
        let sub_a = self.sub_kelvin_energy_j(coord_a, local_a);
        let sub_b = self.sub_kelvin_energy_j(coord_b, local_b);
        self.set_sub_kelvin_energy_j(coord_a, local_a, sub_b);
        self.set_sub_kelvin_energy_j(coord_b, local_b, sub_a);

        let lat_a = self.latent_heat_j(coord_a, local_a);
        let lat_b = self.latent_heat_j(coord_b, local_b);
        self.set_latent_heat_j(coord_a, local_a, lat_b);
        self.set_latent_heat_j(coord_b, local_b, lat_a);

        let vap_a = self.is_vapor(coord_a, local_a);
        let vap_b = self.is_vapor(coord_b, local_b);
        let cond_a = self.is_condensed_liquid(coord_a, local_a);
        let cond_b = self.is_condensed_liquid(coord_b, local_b);
        self.set_vapor(coord_a, local_a, vap_b);
        self.set_vapor(coord_b, local_b, vap_a);
        self.set_condensed_liquid(coord_a, local_a, cond_b);
        self.set_condensed_liquid(coord_b, local_b, cond_a);

        let mass_a = self.mass_remainder_kg(coord_a, local_a);
        let mass_b = self.mass_remainder_kg(coord_b, local_b);
        self.set_mass_remainder_kg(coord_a, local_a, mass_b);
        self.set_mass_remainder_kg(coord_b, local_b, mass_a);
    }

    /// Ensures the chunk's contiguous `[ThermalProps; CHUNK_VOLUME]` cache is fresh.
    ///
    /// Rebuilds the cache only when materials, fluids, or phase flags change.
    pub fn ensure_chunk_cache(
        &mut self,
        chunk: &ChunkData,
        materials: &MaterialRegistry,
    ) -> &ChunkThermalCache {
        let coord = chunk.coord();
        let fingerprint = chunk_material_fingerprint(chunk, self);
        let hit = self
            .prop_caches
            .get(&coord)
            .is_some_and(|cache| cache.fingerprint == fingerprint);
        if hit {
            self.cache_hits += 1;
        } else {
            self.cache_rebuilds += 1;
            let rebuilt = build_chunk_thermal_cache(chunk, self, materials, fingerprint);
            self.prop_caches.insert(coord, rebuilt);
        }
        &self.prop_caches[&coord]
    }
}

/// Resolves the effective physical phase and active `MaterialId` of `voxel`.
#[must_use]
pub fn effective_voxel_phase(
    voxel: &Voxel,
    state: &ThermalState,
    coord: ChunkCoord,
    local: LocalPos,
    materials: &MaterialRegistry,
) -> (VoxelPhase, MaterialId) {
    if voxel.material != 0 {
        return (VoxelPhase::Solid, voxel.material);
    }
    let fluid = voxel.fluid_type;
    if fluid == 0 || voxel.fluid_level == 0 {
        return (VoxelPhase::Vacuum, 0);
    }
    if state.is_vapor(coord, local) {
        return (VoxelPhase::Gas, fluid);
    }
    if state.is_condensed_liquid(coord, local) {
        return (VoxelPhase::Liquid, fluid);
    }
    let phase = materials
        .get(fluid)
        .map_or(Phase::Liquid, |def| def.phase_at_293k);
    match phase {
        Phase::Gas | Phase::Plasma => (VoxelPhase::Gas, fluid),
        Phase::Solid | Phase::Liquid => (VoxelPhase::Liquid, fluid),
    }
}

/// Computes the exact mass (kg) contained in a 1 m³ voxel.
#[must_use]
pub fn voxel_mass_kg(
    voxel: &Voxel,
    state: &ThermalState,
    coord: ChunkCoord,
    local: LocalPos,
    materials: &MaterialRegistry,
) -> f64 {
    let (phase, species) = effective_voxel_phase(voxel, state, coord, local, materials);
    let Some(def) = materials.get(species) else {
        return 0.0;
    };
    let rem = state.mass_remainder_kg(coord, local);
    match phase {
        VoxelPhase::Vacuum => 0.0,
        VoxelPhase::Solid => f64::from(def.density) * VOXEL_LENGTH_M,
        VoxelPhase::Liquid => f64::from(def.density)
            .mul_add(f64::from(voxel.fluid_level) / 255.0, rem)
            .max(0.0),
        VoxelPhase::Gas => f64::from(def.density)
            .mul_add(f64::from(voxel.fluid_level) / 128.0, rem)
            .max(0.0),
    }
}

/// Computes the exact continuous temperature (K) of a voxel including sub-kelvin
/// sensible energy remainder.
#[must_use]
pub fn voxel_exact_temperature_k(
    voxel: &Voxel,
    state: &ThermalState,
    coord: ChunkCoord,
    local: LocalPos,
    materials: &MaterialRegistry,
) -> f64 {
    let mass = voxel_mass_kg(voxel, state, coord, local, materials);
    let (_, species) = effective_voxel_phase(voxel, state, coord, local, materials);
    let cp = materials
        .get(species)
        .map_or(0.0, |d| f64::from(d.specific_heat));
    let cap = mass * cp;
    let base_k = f64::from(voxel.temperature_kelvin());
    if cap > 0.0 {
        (base_k + state.sub_kelvin_energy_j(coord, local) / cap).max(0.0)
    } else {
        base_k
    }
}

/// Computes `ThermalProps` for a single voxel.
#[must_use]
pub fn thermal_props_for_voxel(
    voxel: &Voxel,
    state: &ThermalState,
    coord: ChunkCoord,
    local: LocalPos,
    materials: &MaterialRegistry,
) -> ThermalProps {
    let (phase, species) = effective_voxel_phase(voxel, state, coord, local, materials);
    if phase == VoxelPhase::Vacuum {
        return ThermalProps {
            radiates_through: true,
            ..ThermalProps::default()
        };
    }
    let Some(def) = materials.get(species) else {
        return ThermalProps {
            radiates_through: true,
            ..ThermalProps::default()
        };
    };

    let mass_kg = voxel_mass_kg(voxel, state, coord, local, materials);
    let heat_capacity_j_per_k = mass_kg * f64::from(def.specific_heat);
    if heat_capacity_j_per_k <= 0.0 {
        return ThermalProps {
            radiates_through: true,
            ..ThermalProps::default()
        };
    }

    let radiates_through = phase == VoxelPhase::Gas;
    let emissivity = if radiates_through {
        0.0
    } else {
        def.emissivity.clamp(0.0, 1.0)
    };
    let absorption = def.optical.absorption;
    let gas_absorptivity = if phase == VoxelPhase::Gas {
        gas_band_absorptivity(absorption)
    } else {
        0.0
    };

    ThermalProps {
        species,
        phase,
        thermal_conductivity: def.thermal_conductivity.max(0.0),
        density: f64_to_f32(mass_kg),
        specific_heat: def.specific_heat,
        heat_capacity_j_per_k,
        emissivity,
        viscosity: def.viscosity.max(0.0),
        absorption,
        gas_absorptivity,
        radiates_through,
    }
}

/// Computes mean Beer-Lambert gas-band absorptivity over a 1 m voxel from spectral
/// volumetric absorption coefficients `[r, g, b]` (`m⁻¹`).
#[must_use]
pub fn gas_band_absorptivity(absorption: [f32; 3]) -> f32 {
    let mut sum = 0.0f64;
    for coeff in absorption {
        let a = f64::from(coeff.max(0.0));
        sum += (1.0 - (-a * VOXEL_LENGTH_M).exp()).clamp(0.0, 1.0);
    }
    f64_to_f32(sum / 3.0)
}

/// Harmonic mean conductivity across a 1 m² voxel interface: `2 * k_a * k_b / (k_a + k_b)`.
#[must_use]
pub fn harmonic_mean_conductivity(k_a: f64, k_b: f64) -> f64 {
    if k_a <= 0.0 || k_b <= 0.0 {
        0.0
    } else {
        2.0 * k_a * k_b / (k_a + k_b)
    }
}

/// Computes the dominant radial gravity direction (pointing toward lower potential)
/// and local gravitational acceleration `g_local` (m/s²) at `chunk_coord`.
///
/// Returns `None` in microgravity (`g_local < 0.05 m/s²`).
#[must_use]
pub fn chunk_radial_gravity(gravity: GravityField, coord: ChunkCoord) -> Option<(Direction, f32)> {
    match gravity {
        GravityField::Microgravity => None,
        GravityField::Uniform { down, accel_m_s2 } => {
            if accel_m_s2 >= MICROGRAVITY_THRESHOLD_M_S2 {
                Some((down, accel_m_s2))
            } else {
                None
            }
        }
        GravityField::Planetary { center, mass_kg } => {
            let half = i64_to_f64(CHUNK_SIZE_I64) * 0.5;
            let cx = i64_to_f64(i64::from(coord.x) * CHUNK_SIZE_I64) + half;
            let cy = i64_to_f64(i64::from(coord.y) * CHUNK_SIZE_I64) + half;
            let cz = i64_to_f64(i64::from(coord.z) * CHUNK_SIZE_I64) + half;

            let dx = i64_to_f64(center.x) - cx;
            let dy = i64_to_f64(center.y) - cy;
            let dz = i64_to_f64(center.z) - cz;
            let r_sq = dx.mul_add(dx, dy.mul_add(dy, dz * dz));
            if r_sq < 1.0 {
                return None;
            }
            let g_local = f64_to_f32(GRAVITATIONAL_CONSTANT * mass_kg / r_sq);
            if g_local < MICROGRAVITY_THRESHOLD_M_S2 {
                return None;
            }
            let ax = dx.abs();
            let ay = dy.abs();
            let az = dz.abs();
            let down = if ax >= ay && ax >= az {
                if dx >= 0.0 {
                    Direction::PosX
                } else {
                    Direction::NegX
                }
            } else if ay >= az {
                if dy >= 0.0 {
                    Direction::PosY
                } else {
                    Direction::NegY
                }
            } else if dz >= 0.0 {
                Direction::PosZ
            } else {
                Direction::NegZ
            };
            Some((down, g_local))
        }
    }
}

/// Computes the dimensionless Rayleigh buoyancy swap probability from spec 04.
#[must_use]
pub fn rayleigh_swap_probability(
    t_low_k: f64,
    t_high_k: f64,
    g_local_m_s2: f32,
    viscosity_pa_s: f32,
    density_kg_m3: f32,
    dt_seconds: f32,
) -> f32 {
    let delta_t = t_low_k - t_high_k;
    let t_mean = f64::midpoint(t_low_k, t_high_k);
    if delta_t <= 0.0 || t_mean <= 0.0 || g_local_m_s2 <= 0.0 || dt_seconds <= 0.0 {
        return 0.0;
    }
    let nu_kinematic = if density_kg_m3 > 0.0 {
        f64::from(viscosity_pa_s.max(0.0)) / f64::from(density_kg_m3)
    } else {
        0.0
    };
    let vel_scale = (f64::from(g_local_m_s2) * VOXEL_LENGTH_M).sqrt();
    let denom = VOXEL_LENGTH_M + nu_kinematic / vel_scale;
    let p = (delta_t / t_mean) * vel_scale * f64::from(dt_seconds) / denom;
    f64_to_f32(p.clamp(0.0, 1.0))
}

/// Computes total thermal + latent energy (J) across all chunks in `coords`.
#[must_use]
pub fn total_thermal_and_latent_energy_j(
    world: &VoxelWorld,
    state: &ThermalState,
    coords: &[ChunkCoord],
    materials: &MaterialRegistry,
) -> f64 {
    let sorted = sort_chunks_morton(coords);
    let mut total_j = 0.0f64;
    for coord in sorted {
        let Some(chunk) = world.get_chunk(coord) else {
            continue;
        };
        for index in 0..CHUNK_VOLUME {
            let local = LocalPos::from_index(index);
            let voxel = chunk.get(local);
            let (phase, species) = effective_voxel_phase(&voxel, state, coord, local, materials);
            if phase == VoxelPhase::Vacuum {
                continue;
            }
            let Some(def) = materials.get(species) else {
                continue;
            };
            let mass = voxel_mass_kg(&voxel, state, coord, local, materials);
            let cap = mass * f64::from(def.specific_heat);
            let sensible = cap.mul_add(
                f64::from(voxel.temperature_kelvin()),
                state.sub_kelvin_energy_j(coord, local),
            );
            let phase_baseline = match phase {
                VoxelPhase::Vacuum | VoxelPhase::Solid => 0.0,
                VoxelPhase::Liquid => mass * f64::from(def.latent_heat_fusion.max(0.0)),
                VoxelPhase::Gas => {
                    mass * (f64::from(def.latent_heat_fusion.max(0.0))
                        + f64::from(def.latent_heat_vaporization.max(0.0)))
                }
            };
            let latent_rem = state.latent_heat_j(coord, local);
            total_j += sensible + phase_baseline + latent_rem;
        }
    }
    total_j
}

/// Computes total material mass (kg) across all chunks in `coords`.
#[must_use]
pub fn total_mass_kg(
    world: &VoxelWorld,
    state: &ThermalState,
    coords: &[ChunkCoord],
    materials: &MaterialRegistry,
) -> f64 {
    let sorted = sort_chunks_morton(coords);
    let mut total_kg = 0.0f64;
    for coord in sorted {
        let Some(chunk) = world.get_chunk(coord) else {
            continue;
        };
        for index in 0..CHUNK_VOLUME {
            let local = LocalPos::from_index(index);
            let voxel = chunk.get(local);
            total_kg += voxel_mass_kg(&voxel, state, coord, local, materials);
        }
    }
    total_kg
}

/// Executes one thermal tick without external state persistence.
///
/// For cross-tick `SoA` cache reuse and `< 1e-6` sub-kelvin enthalpy conservation,
/// prefer [`step_thermal_with_state`].
pub fn step_thermal(
    world: &mut VoxelWorld,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: ThermalStepConfig,
) -> ThermalStepStats {
    let mut scratch = ThermalState::new();
    step_thermal_with_state(world, &mut scratch, active, materials, config)
}

/// Executes one 3D thermal tick using persistent [`ThermalState`] caches and
/// sub-kelvin enthalpy remainders.
pub fn step_thermal_with_state(
    world: &mut VoxelWorld,
    state: &mut ThermalState,
    active: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: ThermalStepConfig,
) -> ThermalStepStats {
    let dt_total = f64::from(config.dt_seconds.max(0.0));
    if active.is_empty() || dt_total <= 0.0 {
        return ThermalStepStats::default();
    }

    let sorted_coords: Vec<ChunkCoord> = sort_chunks_morton(active)
        .into_iter()
        .filter(|coord| world.get_chunk(*coord).is_some())
        .collect();
    if sorted_coords.is_empty() {
        return ThermalStepStats::default();
    }

    // 1. Ensure per-active-chunk contiguous SoA `[ThermalProps; CHUNK_VOLUME]` caches are fresh.
    for &coord in &sorted_coords {
        if let Some(chunk) = world.get_chunk(coord) {
            let _ = state.ensure_chunk_cache(chunk, materials);
        }
    }

    let coord_to_slot: FxHashMap<ChunkCoord, usize> = sorted_coords
        .iter()
        .enumerate()
        .map(|(slot, &coord)| (coord, slot))
        .collect();

    // Immutable slice of caches in deterministic Morton slot order for lock-free rayon reads.
    let caches: Vec<&ChunkThermalCache> = sorted_coords
        .iter()
        .filter_map(|coord| state.prop_caches.get(coord))
        .collect();

    // 2. Compute global 3D FTCS stability substep count across all active chunks.
    let substeps = compute_conduction_substeps(
        &sorted_coords,
        &caches,
        &coord_to_slot,
        world,
        state,
        materials,
        dt_total,
    );
    let dt_sub = dt_total / f64::from(substeps);

    // 3. Initialize double-buffered exact f64 temperature arrays (including sub-kelvin remainders).
    let mut temp_curr = init_temperature_buffers(&sorted_coords, &caches, world, state);
    let mut temp_next: Vec<Vec<f64>> = (0..sorted_coords.len())
        .map(|_| vec![0.0f64; CHUNK_VOLUME])
        .collect();

    let mut chunk_radiated_j = vec![0.0f64; sorted_coords.len()];
    let mut chunk_boundary_masks = vec![0u8; sorted_coords.len()];
    let mut chunk_any_flux = vec![false; sorted_coords.len()];
    let t_env_k = f64::from(config.ambient_temperature_k.max(0.0));

    // 4. Execute `substeps` double-buffered conduction + Stefan-Boltzmann radiation iterations in parallel.
    for _ in 0..substeps {
        let step_meta: Vec<(f64, u8, bool)> = temp_next
            .par_iter_mut()
            .enumerate()
            .map(|(slot, next_buf)| {
                step_chunk_conduction_radiation(
                    slot,
                    sorted_coords[slot],
                    caches[slot],
                    &caches,
                    &coord_to_slot,
                    &temp_curr,
                    next_buf,
                    world,
                    state,
                    materials,
                    dt_sub,
                    t_env_k,
                    config.radiation_enabled,
                )
            })
            .collect();

        for (slot, (rad_j, face_mask, had_flux)) in step_meta.into_iter().enumerate() {
            chunk_radiated_j[slot] += rad_j;
            chunk_boundary_masks[slot] |= face_mask;
            chunk_any_flux[slot] |= had_flux;
        }
        std::mem::swap(&mut temp_curr, &mut temp_next);
    }

    // 5. Commit updated temperatures and exact sub-kelvin energy remainders in deterministic Morton order.
    let (updated_voxels, radiated_energy_j, mut changed_chunks, mut boundary_flux_faces) =
        commit_temperature_buffers(
            world,
            state,
            &sorted_coords,
            &temp_curr,
            &chunk_radiated_j,
            &chunk_boundary_masks,
            &chunk_any_flux,
        );

    // 6. Radial Rayleigh buoyancy convection in deterministic 8-colour checkerboard Morton order.
    let convective_exchanges = run_radial_convection(
        world,
        state,
        &sorted_coords,
        materials,
        config,
        &mut changed_chunks,
        &mut boundary_flux_faces,
    );

    ThermalStepStats {
        updated_voxels,
        convective_exchanges,
        substeps,
        radiated_energy_j,
        changed_chunks,
        boundary_flux_faces,
    }
}

fn compute_conduction_substeps(
    sorted_coords: &[ChunkCoord],
    caches: &[&ChunkThermalCache],
    coord_to_slot: &FxHashMap<ChunkCoord, usize>,
    world: &VoxelWorld,
    state: &ThermalState,
    materials: &MaterialRegistry,
    dt_total: f64,
) -> u32 {
    let min_dt_sub = caches
        .par_iter()
        .enumerate()
        .map(|(slot, cache)| {
            chunk_min_stable_dt(
                sorted_coords[slot],
                cache,
                caches,
                coord_to_slot,
                world,
                state,
                materials,
            )
        })
        .reduce(|| f64::INFINITY, f64::min);

    if min_dt_sub.is_finite() && min_dt_sub > 0.0 && min_dt_sub < dt_total {
        let raw = (dt_total / min_dt_sub).ceil();
        f64_to_u32_clamped(raw, 1, MAX_CONDUCTION_SUBSTEPS)
    } else {
        1
    }
}

fn init_temperature_buffers(
    sorted_coords: &[ChunkCoord],
    caches: &[&ChunkThermalCache],
    world: &VoxelWorld,
    state: &ThermalState,
) -> Vec<Vec<f64>> {
    sorted_coords
        .par_iter()
        .enumerate()
        .map(|(slot, &coord)| {
            let mut temps = vec![0.0f64; CHUNK_VOLUME];
            let Some(chunk) = world.get_chunk(coord) else {
                return temps;
            };
            let props = caches[slot].props();
            for &idx_u16 in caches[slot].non_vacuum_indices() {
                let idx = usize::from(idx_u16);
                let local = LocalPos::from_index(idx);
                let voxel = chunk.get(local);
                let cap = props[idx].heat_capacity_j_per_k;
                let base_k = f64::from(voxel.temperature_kelvin());
                let rem_j = state.sub_kelvin_energy_j(coord, local);
                temps[idx] = if cap > 0.0 {
                    (base_k + rem_j / cap).max(0.0)
                } else {
                    base_k
                };
            }
            temps
        })
        .collect()
}

fn commit_temperature_buffers(
    world: &mut VoxelWorld,
    state: &mut ThermalState,
    sorted_coords: &[ChunkCoord],
    temp_curr: &[Vec<f64>],
    chunk_radiated_j: &[f64],
    chunk_boundary_masks: &[u8],
    chunk_any_flux: &[bool],
) -> (usize, f64, FxHashSet<ChunkCoord>, FxHashMap<ChunkCoord, u8>) {
    let mut updated_voxels = 0usize;
    let mut changed_chunks = FxHashSet::default();
    let mut boundary_flux_faces = FxHashMap::default();
    let mut radiated_energy_j = 0.0f64;

    for (slot, &coord) in sorted_coords.iter().enumerate() {
        radiated_energy_j += chunk_radiated_j[slot];
        if chunk_boundary_masks[slot] != 0 {
            boundary_flux_faces.insert(coord, chunk_boundary_masks[slot]);
        }
        if !chunk_any_flux[slot] {
            continue;
        }
        let Some(cache) = state.prop_caches.get(&coord) else {
            continue;
        };
        let indices_copy = cache.non_vacuum_indices.clone();
        let mut chunk_changed = false;

        for idx_u16 in indices_copy {
            let idx = usize::from(idx_u16);
            let local = LocalPos::from_index(idx);
            let Some(cap) = state
                .prop_caches
                .get(&coord)
                .map(|c| c.props[idx].heat_capacity_j_per_k)
            else {
                continue;
            };
            if cap <= 0.0 {
                continue;
            }
            let exact_k =
                temp_curr[slot][idx].clamp(0.0, f64::from(MAX_ENCODABLE_TEMPERATURE_KELVIN));
            let world_pos = coord.to_world_pos(local);
            let mut voxel = world.get_voxel(world_pos);
            let prev_raw = encode_temperature_kelvin(voxel.temperature_kelvin());
            voxel.set_temperature_kelvin(f64_to_f32(exact_k));
            let quantized_k = f64::from(voxel.temperature_kelvin());
            let next_raw = encode_temperature_kelvin(voxel.temperature_kelvin());
            let residual_j = (exact_k - quantized_k) * cap;

            let prev_rem = state.sub_kelvin_energy_j(coord, local);
            state.set_sub_kelvin_energy_j(coord, local, residual_j);

            if next_raw != prev_raw {
                let _ = world.set_voxel(world_pos, voxel);
                updated_voxels += 1;
                chunk_changed = true;
            } else if (residual_j - prev_rem).abs() > 1e-9 {
                chunk_changed = true;
            }
        }

        if chunk_changed {
            changed_chunks.insert(coord);
        }
    }

    (
        updated_voxels,
        radiated_energy_j,
        changed_chunks,
        boundary_flux_faces,
    )
}

#[allow(clippy::too_many_arguments)]
fn step_chunk_conduction_radiation(
    slot: usize,
    coord: ChunkCoord,
    cache: &ChunkThermalCache,
    all_caches: &[&ChunkThermalCache],
    coord_to_slot: &FxHashMap<ChunkCoord, usize>,
    temp_curr: &[Vec<f64>],
    next_buf: &mut [f64],
    world: &VoxelWorld,
    state: &ThermalState,
    materials: &MaterialRegistry,
    dt_sub: f64,
    t_env_k: f64,
    radiation_enabled: bool,
) -> (f64, u8, bool) {
    let props_arr = cache.props();
    let curr_chunk = &temp_curr[slot];
    let mut radiated_j = 0.0f64;
    let mut boundary_mask = 0u8;
    let mut any_flux = false;

    for &idx_u16 in cache.non_vacuum_indices() {
        let idx = usize::from(idx_u16);
        let p_self = props_arr[idx];
        let cap_self = p_self.heat_capacity_j_per_k;
        let t_self = curr_chunk[idx];
        if cap_self <= 0.0 {
            next_buf[idx] = t_self;
            continue;
        }

        let local = LocalPos::from_index(idx);
        let mut net_energy_j = 0.0f64;

        for (dir_bit, dir) in Direction::all().into_iter().enumerate() {
            let (n_props, t_neighbor, crossed_boundary) = lookup_neighbor_thermal(
                coord,
                local,
                dir,
                all_caches,
                coord_to_slot,
                temp_curr,
                world,
                state,
                materials,
            );

            // Fourier conduction across non-vacuum interfaces using harmonic mean conductivity.
            if n_props.phase != VoxelPhase::Vacuum {
                let k_eff = harmonic_mean_conductivity(
                    f64::from(p_self.thermal_conductivity),
                    f64::from(n_props.thermal_conductivity),
                );
                if k_eff > 0.0 {
                    let q_cond = k_eff * (t_neighbor - t_self) / VOXEL_LENGTH_M;
                    let de_cond = q_cond * dt_sub;
                    if de_cond != 0.0 {
                        net_energy_j += de_cond;
                        any_flux = true;
                        if crossed_boundary {
                            boundary_mask |= 1u8 << dir_bit;
                        }
                    }
                }
            }

            // Stefan-Boltzmann radiation with surrounding gas-band absorption.
            if radiation_enabled {
                let (rad_net, rad_env, rad_crossed) =
                    evaluate_face_radiation(p_self, t_self, n_props, t_neighbor, t_env_k, dt_sub);
                if rad_net != 0.0 || rad_env != 0.0 {
                    net_energy_j += rad_net;
                    radiated_j += rad_env;
                    any_flux = true;
                    if crossed_boundary && rad_crossed {
                        boundary_mask |= 1u8 << dir_bit;
                    }
                }
            }
        }

        next_buf[idx] = (t_self + net_energy_j / cap_self).max(0.0);
    }

    (radiated_j, boundary_mask, any_flux)
}

/// Evaluates Stefan-Boltzmann surface radiation and gas-band absorption across one face.
///
/// Returns `(net_energy_delta_for_self_j, escaped_to_env_j, exchanged_with_neighbor)`.
fn evaluate_face_radiation(
    p_self: ThermalProps,
    t_self: f64,
    n_props: ThermalProps,
    t_neighbor: f64,
    t_env_k: f64,
    dt_sub: f64,
) -> (f64, f64, bool) {
    let cap_self = p_self.heat_capacity_j_per_k;
    if !p_self.radiates_through && p_self.emissivity > 0.0 && n_props.radiates_through {
        if n_props.phase == VoxelPhase::Vacuum {
            let de_env = surface_to_env_radiation_j(
                f64::from(p_self.emissivity),
                1.0,
                t_self,
                t_env_k,
                cap_self,
                dt_sub,
            );
            return (-de_env, de_env, false);
        }
        if n_props.phase == VoxelPhase::Gas {
            let alpha = f64::from(n_props.gas_absorptivity);
            let de_gas = surface_to_gas_radiation_j(
                f64::from(p_self.emissivity),
                alpha,
                t_self,
                t_neighbor,
                cap_self,
                n_props.heat_capacity_j_per_k,
                dt_sub,
            );
            let de_env = surface_to_env_radiation_j(
                f64::from(p_self.emissivity),
                1.0 - alpha,
                t_self,
                t_env_k,
                cap_self,
                dt_sub,
            );
            return (-(de_gas + de_env), de_env, de_gas != 0.0);
        }
    } else if p_self.phase == VoxelPhase::Gas
        && p_self.gas_absorptivity > 0.0
        && !n_props.radiates_through
        && n_props.emissivity > 0.0
    {
        // Symmetric counterpart: gas absorbs exact `de_gas` emitted by neighbour surface.
        let alpha = f64::from(p_self.gas_absorptivity);
        let de_gas = surface_to_gas_radiation_j(
            f64::from(n_props.emissivity),
            alpha,
            t_neighbor,
            t_self,
            n_props.heat_capacity_j_per_k,
            cap_self,
            dt_sub,
        );
        return (de_gas, 0.0, de_gas != 0.0);
    }
    (0.0, 0.0, false)
}

/// Net radiative energy leaving a surface to a gas cell over `dt_sub` (J).
///
/// Positive when heat flows from surface to gas; clamped against pairwise
/// temperature inversion so both conservation and monotonicity hold.
fn surface_to_gas_radiation_j(
    emissivity: f64,
    alpha_band: f64,
    t_surface: f64,
    t_gas: f64,
    cap_surface: f64,
    cap_gas: f64,
    dt_sub: f64,
) -> f64 {
    if emissivity <= 0.0 || alpha_band <= 0.0 || cap_surface <= 0.0 || cap_gas <= 0.0 {
        return 0.0;
    }
    let q = emissivity * STEFAN_BOLTZMANN_SIGMA * alpha_band * (t_surface.powi(4) - t_gas.powi(4));
    let raw = q * dt_sub;
    // Bound energy transfer to at most 1/6 of pairwise equilibrium to prevent overshoot across 6 faces.
    let eq_limit =
        ((cap_surface * cap_gas) / (cap_surface + cap_gas)) * (t_surface - t_gas).abs() / 6.0;
    raw.clamp(-eq_limit, eq_limit)
}

/// Net radiative energy leaving a surface to the environment `T_env` over `dt_sub` (J).
fn surface_to_env_radiation_j(
    emissivity: f64,
    transmittance: f64,
    t_surface: f64,
    t_env: f64,
    cap_surface: f64,
    dt_sub: f64,
) -> f64 {
    if emissivity <= 0.0 || transmittance <= 0.0 || cap_surface <= 0.0 {
        return 0.0;
    }
    let q =
        emissivity * STEFAN_BOLTZMANN_SIGMA * transmittance * (t_surface.powi(4) - t_env.powi(4));
    let raw = q * dt_sub;
    let max_transfer = cap_surface * (t_surface - t_env).abs() / 6.0;
    raw.clamp(-max_transfer, max_transfer)
}

#[allow(clippy::too_many_arguments)]
fn lookup_neighbor_thermal(
    coord: ChunkCoord,
    local: LocalPos,
    dir: Direction,
    all_caches: &[&ChunkThermalCache],
    coord_to_slot: &FxHashMap<ChunkCoord, usize>,
    temp_curr: &[Vec<f64>],
    world: &VoxelWorld,
    state: &ThermalState,
    materials: &MaterialRegistry,
) -> (ThermalProps, f64, bool) {
    let (dx, dy, dz) = dir.offset();
    let nx = i32::from(local.x) + dx;
    let ny = i32::from(local.y) + dy;
    let nz = i32::from(local.z) + dz;

    if (0..CHUNK_SIZE_I32).contains(&nx)
        && (0..CHUNK_SIZE_I32).contains(&ny)
        && (0..CHUNK_SIZE_I32).contains(&nz)
    {
        let n_local = local_from_i32_wrapped(nx, ny, nz);
        let n_idx = n_local.to_index();
        let slot = coord_to_slot[&coord];
        return (
            all_caches[slot].props()[n_idx],
            temp_curr[slot][n_idx],
            false,
        );
    }

    let n_coord = ChunkCoord {
        x: coord.x + dx,
        y: coord.y + dy,
        z: coord.z + dz,
    };
    let n_local = local_from_i32_wrapped(nx, ny, nz);
    let n_idx = n_local.to_index();

    if let Some(&n_slot) = coord_to_slot.get(&n_coord) {
        return (
            all_caches[n_slot].props()[n_idx],
            temp_curr[n_slot][n_idx],
            true,
        );
    }

    let Some(n_chunk) = world.get_chunk(n_coord) else {
        return (
            ThermalProps {
                radiates_through: true,
                ..ThermalProps::default()
            },
            0.0,
            true,
        );
    };
    let voxel = n_chunk.get(n_local);
    let n_props = thermal_props_for_voxel(&voxel, state, n_coord, n_local, materials);
    let n_temp = voxel_exact_temperature_k(&voxel, state, n_coord, n_local, materials);
    (n_props, n_temp, true)
}

#[allow(clippy::too_many_arguments)]
fn chunk_min_stable_dt(
    coord: ChunkCoord,
    cache: &ChunkThermalCache,
    all_caches: &[&ChunkThermalCache],
    coord_to_slot: &FxHashMap<ChunkCoord, usize>,
    world: &VoxelWorld,
    state: &ThermalState,
    materials: &MaterialRegistry,
) -> f64 {
    let props_arr = cache.props();
    let mut min_dt = f64::INFINITY;

    for &idx_u16 in cache.non_vacuum_indices() {
        let idx = usize::from(idx_u16);
        let p = props_arr[idx];
        let k_self = f64::from(p.thermal_conductivity);
        if k_self <= 0.0 || p.heat_capacity_j_per_k <= 0.0 {
            continue;
        }

        // Spec 04 3D FTCS bound: dt_sub <= 0.15 * (rho * c_p) * L^2 / k.
        let dt_ftcs =
            FTCS_3D_SAFETY_FACTOR * p.heat_capacity_j_per_k * VOXEL_LENGTH_M * VOXEL_LENGTH_M
                / k_self;
        if dt_ftcs < min_dt {
            min_dt = dt_ftcs;
        }

        // Exact inhomogeneous interface stability check across 6 neighbours.
        let local = LocalPos::from_index(idx);
        let mut sum_k_eff = 0.0f64;
        for dir in Direction::all() {
            let (dx, dy, dz) = dir.offset();
            let nx = i32::from(local.x) + dx;
            let ny = i32::from(local.y) + dy;
            let nz = i32::from(local.z) + dz;
            let k_neighbor = if (0..CHUNK_SIZE_I32).contains(&nx)
                && (0..CHUNK_SIZE_I32).contains(&ny)
                && (0..CHUNK_SIZE_I32).contains(&nz)
            {
                let n_idx = local_from_i32_wrapped(nx, ny, nz).to_index();
                f64::from(props_arr[n_idx].thermal_conductivity)
            } else {
                let n_coord = ChunkCoord {
                    x: coord.x + dx,
                    y: coord.y + dy,
                    z: coord.z + dz,
                };
                let n_local = local_from_i32_wrapped(nx, ny, nz);
                if let Some(&n_slot) = coord_to_slot.get(&n_coord) {
                    f64::from(all_caches[n_slot].props()[n_local.to_index()].thermal_conductivity)
                } else if let Some(n_chunk) = world.get_chunk(n_coord) {
                    let v = n_chunk.get(n_local);
                    f64::from(
                        thermal_props_for_voxel(&v, state, n_coord, n_local, materials)
                            .thermal_conductivity,
                    )
                } else {
                    0.0
                }
            };
            sum_k_eff += harmonic_mean_conductivity(k_self, k_neighbor);
        }
        if sum_k_eff > 0.0 {
            let dt_iface = 0.9 * p.heat_capacity_j_per_k / sum_k_eff;
            if dt_iface < min_dt {
                min_dt = dt_iface;
            }
        }
    }

    min_dt
}

fn run_radial_convection(
    world: &mut VoxelWorld,
    state: &mut ThermalState,
    sorted_coords: &[ChunkCoord],
    materials: &MaterialRegistry,
    config: ThermalStepConfig,
    changed_chunks: &mut FxHashSet<ChunkCoord>,
    boundary_flux_faces: &mut FxHashMap<ChunkCoord, u8>,
) -> usize {
    type ChunkConvectionBatch = (ChunkCoord, Direction, Vec<(WorldPos, WorldPos)>);

    if matches!(config.gravity, GravityField::Microgravity) {
        return 0;
    }

    let groups = checkerboard_groups_from_slice(sorted_coords);
    let mut swapped_positions: FxHashSet<WorldPos> = FxHashSet::default();
    let mut total_exchanges = 0usize;

    for group in &groups {
        if group.is_empty() {
            continue;
        }
        // Collect candidate swaps in parallel across non-adjacent chunks of this colour,
        // preserving exact Morton chunk order.
        let group_swaps: Vec<ChunkConvectionBatch> = group
            .par_iter()
            .filter_map(|&coord| {
                let (down, g_local) = chunk_radial_gravity(config.gravity, coord)?;
                let up = opposite_direction(down);
                let swaps = collect_chunk_convection_swaps(
                    world, state, coord, up, g_local, materials, config,
                );
                Some((coord, up, swaps))
            })
            .collect();

        for (coord, up_dir, swaps) in group_swaps {
            let up_bit = direction_bit(up_dir);
            for (lower_pos, upper_pos) in swaps {
                if swapped_positions.contains(&lower_pos) || swapped_positions.contains(&upper_pos)
                {
                    continue;
                }
                let lower = world.get_voxel(lower_pos);
                let upper = world.get_voxel(upper_pos);
                let (c_low, l_low) = lower_pos.to_chunk_and_local();
                let (c_high, l_high) = upper_pos.to_chunk_and_local();

                // Re-verify both cells still belong to the same convective fluid species.
                let (phase_low, spec_low) =
                    effective_voxel_phase(&lower, state, c_low, l_low, materials);
                let (phase_high, spec_high) =
                    effective_voxel_phase(&upper, state, c_high, l_high, materials);
                if spec_low == 0
                    || spec_low != spec_high
                    || phase_low != phase_high
                    || !matches!(phase_low, VoxelPhase::Liquid | VoxelPhase::Gas)
                {
                    continue;
                }

                // Exact swap of voxel payloads + sparse enthalpy/mass metadata -> exact conservation.
                let _ = world.set_voxel(lower_pos, upper);
                let _ = world.set_voxel(upper_pos, lower);
                state.swap_voxels(c_low, l_low, c_high, l_high);
                state.invalidate_chunk(c_low);
                if c_high != c_low {
                    state.invalidate_chunk(c_high);
                    *boundary_flux_faces.entry(coord).or_insert(0) |= 1u8 << up_bit;
                }

                changed_chunks.insert(c_low);
                changed_chunks.insert(c_high);
                swapped_positions.insert(lower_pos);
                swapped_positions.insert(upper_pos);
                total_exchanges += 1;
            }
        }
    }

    total_exchanges
}

fn collect_chunk_convection_swaps(
    world: &VoxelWorld,
    state: &ThermalState,
    coord: ChunkCoord,
    up_dir: Direction,
    g_local: f32,
    materials: &MaterialRegistry,
    config: ThermalStepConfig,
) -> Vec<(WorldPos, WorldPos)> {
    let Some(chunk) = world.get_chunk(coord) else {
        return Vec::new();
    };
    let (ux, uy, uz) = up_dir.offset();
    let mut rng = chunk_rng(config.world_seed, coord, config.tick, SimSalt::Convection);
    let mut swaps = Vec::new();
    let mut used = vec![false; CHUNK_VOLUME];
    let threshold = f64::from(config.convection_threshold_kelvin);

    // Two-pass voxel checkerboard along the radial convection axis so no parcel teleports
    // multiple cells in one tick and evaluation order is strictly deterministic.
    let start_parity = (config.tick & 1) as u8;
    for parity_step in 0..2u8 {
        let target_parity = start_parity ^ parity_step;
        for index in 0..CHUNK_VOLUME {
            if used[index] {
                continue;
            }
            let local = LocalPos::from_index(index);
            let axis_coord = match up_dir {
                Direction::PosX | Direction::NegX => local.x,
                Direction::PosY | Direction::NegY => local.y,
                Direction::PosZ | Direction::NegZ => local.z,
            };
            if (axis_coord & 1) != target_parity {
                continue;
            }

            let lower = chunk.get(local);
            let (phase_low, spec_low) =
                effective_voxel_phase(&lower, state, coord, local, materials);
            if !matches!(phase_low, VoxelPhase::Liquid | VoxelPhase::Gas) || spec_low == 0 {
                continue;
            }

            let lower_pos = coord.to_world_pos(local);
            let upper_pos = WorldPos {
                x: lower_pos.x + i64::from(ux),
                y: lower_pos.y + i64::from(uy),
                z: lower_pos.z + i64::from(uz),
            };
            let (upper_coord, upper_local) = upper_pos.to_chunk_and_local();
            if upper_coord == coord && used[upper_local.to_index()] {
                continue;
            }
            let Some(upper_chunk) = world.get_chunk(upper_coord) else {
                continue;
            };
            let upper = upper_chunk.get(upper_local);
            let (phase_high, spec_high) =
                effective_voxel_phase(&upper, state, upper_coord, upper_local, materials);
            if spec_high != spec_low || phase_high != phase_low {
                continue;
            }

            let t_low = voxel_exact_temperature_k(&lower, state, coord, local, materials);
            let t_high =
                voxel_exact_temperature_k(&upper, state, upper_coord, upper_local, materials);
            if t_low - t_high <= threshold {
                continue;
            }

            let def = &materials[spec_low];
            let p_swap = rayleigh_swap_probability(
                t_low,
                t_high,
                g_local,
                def.viscosity,
                def.density,
                config.dt_seconds,
            );
            if p_swap > 0.0 && next_unit_f32(&mut rng) < p_swap {
                swaps.push((lower_pos, upper_pos));
                used[index] = true;
                if upper_coord == coord {
                    used[upper_local.to_index()] = true;
                }
            }
        }
    }

    swaps
}

fn build_chunk_thermal_cache(
    chunk: &ChunkData,
    state: &ThermalState,
    materials: &MaterialRegistry,
    fingerprint: u64,
) -> ChunkThermalCache {
    let coord = chunk.coord();
    let mut props = vec![
        ThermalProps {
            radiates_through: true,
            ..ThermalProps::default()
        };
        CHUNK_VOLUME
    ]
    .into_boxed_slice();
    let mut non_vacuum_indices = Vec::new();

    for index in 0..CHUNK_VOLUME {
        let local = LocalPos::from_index(index);
        let voxel = chunk.get(local);
        let entry = thermal_props_for_voxel(&voxel, state, coord, local, materials);
        if entry.phase != VoxelPhase::Vacuum {
            non_vacuum_indices.push(u16::try_from(index).expect("CHUNK_VOLUME fits u16"));
        }
        props[index] = entry;
    }

    let boxed_array: Box<[ThermalProps; CHUNK_VOLUME]> = props
        .try_into()
        .expect("boxed slice has exact CHUNK_VOLUME length");

    ChunkThermalCache {
        props: boxed_array,
        non_vacuum_indices,
        fingerprint,
    }
}

/// Fast content fingerprint of material/fluid occupancy and phase overrides for cache invalidation.
///
/// Intentionally excludes temperature and pressure so pure thermal ticks reuse the `SoA` cache.
fn chunk_material_fingerprint(chunk: &ChunkData, state: &ThermalState) -> u64 {
    const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

    let mut hash = FNV_OFFSET;

    // Mix 4 x u16 material IDs per u64 iteration for high throughput.
    for word_chunk in chunk.material.as_chunks::<4>().0 {
        let word = u64::from(word_chunk[0])
            | (u64::from(word_chunk[1]) << 16)
            | (u64::from(word_chunk[2]) << 32)
            | (u64::from(word_chunk[3]) << 48);
        hash ^= word;
        hash = hash.wrapping_mul(FNV_PRIME);
    }

    if let Some(ext) = chunk.ext.as_deref() {
        hash ^= 1;
        hash = hash.wrapping_mul(FNV_PRIME);
        for word_chunk in ext.fluid_type.as_chunks::<4>().0 {
            let word = u64::from(word_chunk[0])
                | (u64::from(word_chunk[1]) << 16)
                | (u64::from(word_chunk[2]) << 32)
                | (u64::from(word_chunk[3]) << 48);
            hash ^= word;
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        for bytes in ext.fluid_level.as_chunks::<8>().0 {
            let word = u64::from_le_bytes(*bytes);
            hash ^= word;
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    }

    let coord = chunk.coord();
    if let Some(vapors) = state.vapor_voxels.get(&coord) {
        let mut sum = 0u64;
        for &pos in vapors {
            sum = sum.wrapping_add((pos.to_index() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        }
        hash ^= sum ^ (vapors.len() as u64);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    if let Some(condensed) = state.condensed_voxels.get(&coord) {
        let mut sum = 0u64;
        for &pos in condensed {
            sum = sum.wrapping_add((pos.to_index() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        }
        hash ^= sum ^ ((condensed.len() as u64) << 16);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    if let Some(rems) = state.mass_remainder_kg.get(&coord) {
        let mut sum = 0u64;
        for (&pos, &kg) in rems {
            sum = sum.wrapping_add(
                (pos.to_index() as u64).wrapping_mul(0x94D0_49BB_1331_11EB) ^ kg.to_bits(),
            );
        }
        hash ^= sum ^ ((rems.len() as u64) << 32);
        hash = hash.wrapping_mul(FNV_PRIME);
    }

    hash
}

const fn opposite_direction(dir: Direction) -> Direction {
    match dir {
        Direction::PosX => Direction::NegX,
        Direction::NegX => Direction::PosX,
        Direction::PosY => Direction::NegY,
        Direction::NegY => Direction::PosY,
        Direction::PosZ => Direction::NegZ,
        Direction::NegZ => Direction::PosZ,
    }
}

const fn direction_bit(dir: Direction) -> u8 {
    match dir {
        Direction::PosX => 0,
        Direction::NegX => 1,
        Direction::PosY => 2,
        Direction::NegY => 3,
        Direction::PosZ => 4,
        Direction::NegZ => 5,
    }
}

/// Helper to build a material's SI thermal diffusivity `k / (rho * c_p)` in m²/s.
#[must_use]
pub fn thermal_diffusivity_m2_s(def: &MaterialDef) -> f64 {
    let cap = f64::from(def.density) * f64::from(def.specific_heat);
    if cap > 0.0 {
        f64::from(def.thermal_conductivity) / cap
    } else {
        0.0
    }
}

fn local_from_i32_wrapped(x: i32, y: i32, z: i32) -> LocalPos {
    LocalPos::new(
        u8::try_from(x.rem_euclid(CHUNK_SIZE_I32)).expect("wrapped x in 0..32"),
        u8::try_from(y.rem_euclid(CHUNK_SIZE_I32)).expect("wrapped y in 0..32"),
        u8::try_from(z.rem_euclid(CHUNK_SIZE_I32)).expect("wrapped z in 0..32"),
    )
}

#[allow(clippy::cast_possible_truncation)]
const fn f64_to_f32(value: f64) -> f32 {
    value as f32
}

#[allow(clippy::cast_precision_loss)]
const fn i64_to_f64(value: i64) -> f64 {
    value as f64
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn f64_to_u32_clamped(value: f64, min: u32, max: u32) -> u32 {
    value.clamp(f64::from(min), f64::from(max)) as u32
}
