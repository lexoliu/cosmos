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
    MAX_ENCODABLE_TEMPERATURE_KELVIN, MaterialId, Voxel, decode_temperature_kelvin,
    encode_temperature_kelvin,
};
use cosmos_voxel::{ChunkData, VoxelWorld};

use crate::active::{
    adjacent_chunk, checkerboard_groups_from_slice, sort_chunks_morton, step_face,
};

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

// Keep 10% of the local heat capacity in reserve at material interfaces.
const INTERFACE_SAFETY_FACTOR: f64 = 0.9;

/// Safety cap on per-tick conduction substeps for extreme synthetic conductivities.
const MAX_CONDUCTION_SUBSTEPS: u32 = 4096;

/// Voxel edge length `L` in metres (1 voxel = 1 m exactly).
const VOXEL_LENGTH_M: f64 = 1.0;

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
    stable_step_s: f64,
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

/// Persistent per-world thermal runtime state.
///
/// Holds:
/// - Per-active-chunk contiguous `[ThermalProps; CHUNK_VOLUME]` caches invalidated
///   only when chunk materials/fluids change.
/// - Per-chunk sub-kelvin sensible enthalpy remainders (J) so fixed-point `Voxel`
///   temperature quantization never stalls small gradients or drifts total energy.
/// - Sparse vapour/condensed phase flags and sub-quantum mass remainders for
///   strict mass and enthalpy conservation across Solid ↔ Liquid ↔ Gas.
///
/// Phase-change latent heat remainders (`latent_heat_j`) are persisted directly
/// on [`ChunkData::latent_heat_j`](cosmos_voxel::ChunkData::latent_heat_j).
#[derive(Debug, Default, Clone)]
pub struct ThermalState {
    pub(crate) melted: Vec<(WorldPos, Voxel)>,
    prop_caches: FxHashMap<ChunkCoord, ChunkThermalCache>,
    sub_kelvin_energy_j: FxHashMap<ChunkCoord, ChunkEnergy>,
    vapor_voxels: FxHashMap<ChunkCoord, FxHashSet<LocalPos>>,
    condensed_voxels: FxHashMap<ChunkCoord, FxHashSet<LocalPos>>,
    mass_remainder_kg: FxHashMap<ChunkCoord, FxHashMap<LocalPos, f64>>,
    cache_hits: u64,
    cache_rebuilds: u64,
}

pub(crate) fn exact_kelvin(base_k: f32, residual_j: f64, capacity_j_per_k: f64) -> f64 {
    let base_k = f64::from(base_k);
    if capacity_j_per_k > 0.0 {
        (base_k + residual_j / capacity_j_per_k).max(0.0)
    } else {
        base_k
    }
}

// Radiation can give nearly every cell in an active chunk a remainder,
// including the gas. Allocate by chunk and release the last cleared slab.
#[derive(Debug, Clone)]
struct ChunkEnergy {
    joules: Box<[f64; CHUNK_VOLUME]>,
    occupied: usize,
}

impl Default for ChunkEnergy {
    fn default() -> Self {
        Self {
            joules: vec![0.0; CHUNK_VOLUME]
                .into_boxed_slice()
                .try_into()
                .expect("one entry per voxel"),
            occupied: 0,
        }
    }
}

impl ChunkEnergy {
    fn replace(&mut self, index: usize, joules: f64) -> f64 {
        let old = std::mem::replace(&mut self.joules[index], joules);
        self.occupied += usize::from(joules != 0.0);
        self.occupied -= usize::from(old != 0.0);
        old
    }
}

fn sensible_remainder(joules: f64) -> f64 {
    // Discard rounding noise below one picojoule.
    if joules.abs() <= 1e-12 || !joules.is_finite() {
        0.0
    } else {
        joules
    }
}

// Phase overrides are private to ThermalState. Invalidate on a real edit
// instead of reducing sets of positions to a sum on every cache lookup.
fn set_phase_override(
    chunks: &mut FxHashMap<ChunkCoord, FxHashSet<LocalPos>>,
    coord: ChunkCoord,
    local: LocalPos,
    enabled: bool,
) -> bool {
    if enabled {
        return chunks.entry(coord).or_default().insert(local);
    }
    let Some(set) = chunks.get_mut(&coord) else {
        return false;
    };
    let removed = set.remove(&local);
    if set.is_empty() {
        chunks.remove(&coord);
    }
    removed
}

impl ThermalState {
    pub(crate) fn temperature_with_capacity(
        &self,
        voxel: &Voxel,
        coord: ChunkCoord,
        local: LocalPos,
        cap: f64,
    ) -> f64 {
        exact_kelvin(
            voxel.temperature_kelvin(),
            self.sub_kelvin_energy_j(coord, local),
            cap,
        )
    }

    pub(crate) fn mass_in_phase(
        &self,
        phase: VoxelPhase,
        def: &MaterialDef,
        level: u8,
        coord: ChunkCoord,
        local: LocalPos,
    ) -> f64 {
        let full_level = match phase {
            VoxelPhase::Vacuum => return 0.0,
            VoxelPhase::Solid => return f64::from(def.density) * VOXEL_LENGTH_M,
            VoxelPhase::Liquid => 255.0,
            // Gas at its reference density occupies half the level range.
            VoxelPhase::Gas => 128.0,
        };
        f64::from(def.density)
            .mul_add(
                f64::from(level) / full_level,
                self.mass_remainder_kg(coord, local),
            )
            .max(0.0)
    }

    /// Creates an empty thermal state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Solids which lost their load-bearing phase in the last phase pass,
    /// ordered by the solver's deterministic resolution order.
    pub fn take_melted(&mut self) -> Vec<(WorldPos, Voxel)> {
        std::mem::take(&mut self.melted)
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

    pub(crate) fn remainders(&self, coord: ChunkCoord) -> Option<&[f64; CHUNK_VOLUME]> {
        self.sub_kelvin_energy_j
            .get(&coord)
            .map(|energy| energy.joules.as_ref())
    }

    /// Returns the sub-kelvin sensible energy remainder (J) at `(coord, local)`.
    #[must_use]
    pub fn sub_kelvin_energy_j(&self, coord: ChunkCoord, local: LocalPos) -> f64 {
        self.remainders(coord)
            .map_or(0.0, |energy| energy[local.to_index()])
    }

    /// Sets the sub-kelvin sensible energy remainder (J) at `(coord, local)`.
    pub fn set_sub_kelvin_energy_j(&mut self, coord: ChunkCoord, local: LocalPos, joules: f64) {
        let value = sensible_remainder(joules);
        let energy = if value == 0.0 {
            let Some(energy) = self.sub_kelvin_energy_j.get_mut(&coord) else {
                return;
            };
            energy
        } else {
            self.sub_kelvin_energy_j.entry(coord).or_default()
        };
        energy.replace(local.to_index(), value);
        if energy.occupied == 0 {
            self.sub_kelvin_energy_j.remove(&coord);
        }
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
        }
        if set_phase_override(&mut self.vapor_voxels, coord, local, is_vapor) {
            self.invalidate_chunk(coord);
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
        }
        if set_phase_override(&mut self.condensed_voxels, coord, local, is_liquid) {
            self.invalidate_chunk(coord);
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
            let Some(map) = self.mass_remainder_kg.get_mut(&coord) else {
                return;
            };
            if map.remove(&local).is_none() {
                return;
            }
            if map.is_empty() {
                self.mass_remainder_kg.remove(&coord);
            }
        } else if self
            .mass_remainder_kg
            .entry(coord)
            .or_default()
            .insert(local, kg)
            == Some(kg)
        {
            return;
        }
        self.invalidate_chunk(coord);
    }

    /// Clears all sparse thermal and phase metadata for `(coord, local)` (e.g. when voxel becomes vacuum).
    pub fn clear_voxel(&mut self, coord: ChunkCoord, local: LocalPos) {
        self.set_sub_kelvin_energy_j(coord, local, 0.0);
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
        let fingerprint = chunk_material_fingerprint(chunk);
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
    state.mass_in_phase(phase, def, voxel.fluid_level, coord, local)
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
    thermal_parcel(voxel, state, coord, local, materials).2
}

fn thermal_parcel(
    voxel: &Voxel,
    state: &ThermalState,
    coord: ChunkCoord,
    local: LocalPos,
    materials: &MaterialRegistry,
) -> (VoxelPhase, MaterialId, f64) {
    let (phase, species) = effective_voxel_phase(voxel, state, coord, local, materials);
    let cap = materials.get(species).map_or(0.0, |def| {
        state.mass_in_phase(phase, def, voxel.fluid_level, coord, local)
            * f64::from(def.specific_heat)
    });
    (
        phase,
        species,
        state.temperature_with_capacity(voxel, coord, local, cap),
    )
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

    let mass_kg = state.mass_in_phase(phase, def, voxel.fluid_level, coord, local);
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
            let mass = state.mass_in_phase(phase, def, voxel.fluid_level, coord, local);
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
            let latent_rem = f64::from(chunk.latent_heat_j(local));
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
    // A cache bound may certify a single step. A tighter limit still
    // requires the actual neighbours, including inactive adjacent chunks.
    if caches.iter().all(|cache| dt_total < cache.stable_step_s) {
        return 1;
    }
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
            let remainders = state.remainders(coord);
            for &idx_u16 in caches[slot].non_vacuum_indices() {
                let idx = usize::from(idx_u16);
                let local = LocalPos::from_index(idx);
                let rem_j = remainders.map_or(0.0, |energy| energy[idx]);
                temps[idx] = exact_kelvin(
                    chunk.temperature_kelvin(local),
                    rem_j,
                    props[idx].heat_capacity_j_per_k,
                );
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
    let mut writes = Vec::new();

    for (slot, &coord) in sorted_coords.iter().enumerate() {
        radiated_energy_j += chunk_radiated_j[slot];
        if chunk_boundary_masks[slot] != 0 {
            boundary_flux_faces.insert(coord, chunk_boundary_masks[slot]);
        }
        if !chunk_any_flux[slot] {
            continue;
        }
        let cache = &state.prop_caches[&coord];
        let chunk = world.get_chunk(coord).expect("active thermal chunk");
        let remainders = state.sub_kelvin_energy_j.entry(coord).or_default();
        let mut chunk_changed = false;
        for &idx_u16 in cache.non_vacuum_indices() {
            let idx = usize::from(idx_u16);
            let local = LocalPos::from_index(idx);
            let cap = cache.props[idx].heat_capacity_j_per_k;
            let exact_k =
                temp_curr[slot][idx].clamp(0.0, f64::from(MAX_ENCODABLE_TEMPERATURE_KELVIN));
            let quantized_k =
                decode_temperature_kelvin(encode_temperature_kelvin(f64_to_f32(exact_k)));
            let residual_j = (exact_k - f64::from(quantized_k)) * cap;
            let prev_rem = remainders.replace(idx, sensible_remainder(residual_j));

            // Compare canonical SI values after quantization. Only changed cells
            // need a full voxel read and a world write for storage tracking.
            if quantized_k.to_bits() != chunk.temperature_kelvin(local).to_bits() {
                let mut voxel = chunk.get(local);
                voxel.set_temperature_kelvin(quantized_k);
                writes.push((local, voxel));
            } else if (residual_j - prev_rem).abs() > 1e-9 {
                chunk_changed = true;
            }
        }
        if remainders.occupied == 0 {
            state.sub_kelvin_energy_j.remove(&coord);
        }
        chunk_changed |= !writes.is_empty();
        updated_voxels += writes.len();
        for &(local, voxel) in &writes {
            let _ = world.set_voxel(coord.to_world_pos(local), voxel);
        }
        writes.clear();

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

// With the same medium on every face there is neither an interface
// nor a radiation path. The harmonic mean reduces to k itself. Preserve
// Direction::all() order and count opposing fluxes even when they cancel.
fn interior_conduction(
    local: LocalPos,
    index: usize,
    props: &[ThermalProps; CHUNK_VOLUME],
    temps: &[f64],
    dt_s: f64,
) -> Option<(f64, bool)> {
    if [local.x, local.y, local.z]
        .into_iter()
        .any(|v| v == 0 || usize::from(v) == CHUNK_SIZE - 1)
    {
        return None;
    }
    let faces = Direction::all().map(|dir| step_face(local, dir).0.to_index());
    let cell = &props[index];
    if faces
        .iter()
        .any(|&i| props[i].species != cell.species || props[i].phase != cell.phase)
    {
        return None;
    }
    let k = f64::from(cell.thermal_conductivity);
    let mut net = 0.0;
    let mut exchanged = false;
    for i in faces {
        let de = k * (temps[i] - temps[index]) / VOXEL_LENGTH_M * dt_s;
        net += de;
        exchanged |= de != 0.0;
    }
    Some((net, exchanged))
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
        let local = LocalPos::from_index(idx);
        if let Some((net, exchanged)) =
            interior_conduction(local, idx, props_arr, curr_chunk, dt_sub)
        {
            next_buf[idx] = (t_self + net / cap_self).max(0.0);
            any_flux |= exchanged;
            continue;
        }
        let mut net_energy_j = 0.0f64;

        for (dir_bit, dir) in Direction::all().into_iter().enumerate() {
            let (n_local, outside) = face_neighbor(coord, local, dir);
            let remote = outside.map(|other| {
                boundary_temperature(
                    other,
                    n_local,
                    all_caches,
                    coord_to_slot,
                    temp_curr,
                    world,
                    state,
                    materials,
                )
            });
            let (n_props, t_neighbor) = remote.as_ref().map_or_else(
                || {
                    let n_idx = n_local.to_index();
                    (&props_arr[n_idx], curr_chunk[n_idx])
                },
                |(props, t)| (props, *t),
            );
            let crossed_boundary = outside.is_some();
            let delta_k = t_neighbor - t_self;
            if n_props.phase != VoxelPhase::Vacuum && delta_k != 0.0 {
                let k_eff = harmonic_mean_conductivity(
                    f64::from(p_self.thermal_conductivity),
                    f64::from(n_props.thermal_conductivity),
                );
                if k_eff > 0.0 {
                    let q_cond = k_eff * delta_k / VOXEL_LENGTH_M;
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
            if radiation_enabled && p_self.radiates_through != n_props.radiates_through {
                let (rad_net, rad_env, rad_crossed) =
                    evaluate_face_radiation(p_self, t_self, *n_props, t_neighbor, t_env_k, dt_sub);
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

// The slot for the centre chunk is already known. Only exterior
// faces need a lookup in the active set or the surrounding world.
fn face_neighbor(
    coord: ChunkCoord,
    local: LocalPos,
    dir: Direction,
) -> (LocalPos, Option<ChunkCoord>) {
    let (next, crossed) = step_face(local, dir);
    (next, crossed.then(|| adjacent_chunk(coord, dir)))
}

#[allow(clippy::too_many_arguments)]
fn boundary_temperature(
    coord: ChunkCoord,
    local: LocalPos,
    all_caches: &[&ChunkThermalCache],
    coord_to_slot: &FxHashMap<ChunkCoord, usize>,
    temp_curr: &[Vec<f64>],
    world: &VoxelWorld,
    state: &ThermalState,
    materials: &MaterialRegistry,
) -> (ThermalProps, f64) {
    if let Some(&slot) = coord_to_slot.get(&coord) {
        let idx = local.to_index();
        return (all_caches[slot].props()[idx], temp_curr[slot][idx]);
    }
    let Some(chunk) = world.get_chunk(coord) else {
        return (
            ThermalProps {
                radiates_through: true,
                ..ThermalProps::default()
            },
            0.0,
        );
    };
    let voxel = chunk.get(local);
    let props = thermal_props_for_voxel(&voxel, state, coord, local, materials);
    let t = state.temperature_with_capacity(&voxel, coord, local, props.heat_capacity_j_per_k);
    (props, t)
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
            let (n_local, outside) = face_neighbor(coord, local, dir);
            let k_neighbor = outside.map_or_else(
                || f64::from(props_arr[n_local.to_index()].thermal_conductivity),
                |n_coord| {
                    if let Some(&n_slot) = coord_to_slot.get(&n_coord) {
                        f64::from(
                            all_caches[n_slot].props()[n_local.to_index()].thermal_conductivity,
                        )
                    } else if let Some(n_chunk) = world.get_chunk(n_coord) {
                        let v = n_chunk.get(n_local);
                        f64::from(
                            thermal_props_for_voxel(&v, state, n_coord, n_local, materials)
                                .thermal_conductivity,
                        )
                    } else {
                        0.0
                    }
                },
            );
            sum_k_eff += harmonic_mean_conductivity(k_self, k_neighbor);
        }
        if sum_k_eff > 0.0 {
            let dt_iface = INTERFACE_SAFETY_FACTOR * p.heat_capacity_j_per_k / sum_k_eff;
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
                let up = down.opposite();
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

                // Exact swap of voxel payloads + persisted latent heat + sparse metadata -> exact conservation.
                let lat_low = world
                    .get_chunk(c_low)
                    .map_or(0.0, |chunk| chunk.latent_heat_j(l_low));
                let lat_high = world
                    .get_chunk(c_high)
                    .map_or(0.0, |chunk| chunk.latent_heat_j(l_high));
                let _ = world.set_voxel(lower_pos, upper);
                let _ = world.set_voxel(upper_pos, lower);
                if lat_low != 0.0 || lat_high != 0.0 {
                    let _ = world.with_chunk_mut(c_low, |chunk| {
                        chunk.set_latent_heat_j(l_low, lat_high);
                    });
                    let _ = world.with_chunk_mut(c_high, |chunk| {
                        chunk.set_latent_heat_j(l_high, lat_low);
                    });
                }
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
    let Some(ext) = chunk.ext.as_deref() else {
        return Vec::new();
    };
    // Every active chunk was checked before conduction. A swap in an
    // earlier checkerboard group evicts both caches, so only intact local
    // data can be reused. Neighbours may be outside the active set.
    let cached = state.chunk_props(coord);
    let remainders = state.remainders(coord);
    let parcel = |source: &ChunkData, local: LocalPos| {
        let at = source.coord();
        let index = local.to_index();
        if at == coord
            && let Some(props) = cached
        {
            let p = &props[index];
            if p.phase != VoxelPhase::Vacuum {
                let t = exact_kelvin(
                    source.temperature_kelvin(local),
                    remainders.map_or(0.0, |energy| energy[index]),
                    p.heat_capacity_j_per_k,
                );
                return (p.phase, p.species, t);
            }
        }
        thermal_parcel(&source.get(local), state, at, local, materials)
    };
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
            if ext.fluid_level[index] == 0 || chunk.material[index] != 0 || used[index] {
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

            let (upper_local, outside) = face_neighbor(coord, local, up_dir);
            let upper_chunk = if let Some(neighbour) = outside {
                let Some(other) = world.get_chunk(neighbour) else {
                    continue;
                };
                other
            } else {
                if used[upper_local.to_index()] {
                    continue;
                }
                chunk
            };
            let (phase_low, spec_low, t_low) = parcel(chunk, local);
            if !matches!(phase_low, VoxelPhase::Liquid | VoxelPhase::Gas) || spec_low == 0 {
                continue;
            }
            let (phase_high, spec_high, t_high) = parcel(upper_chunk, upper_local);
            if spec_high != spec_low || phase_high != phase_low || t_low - t_high <= threshold {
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
                swaps.push((
                    coord.to_world_pos(local),
                    upper_chunk.coord().to_world_pos(upper_local),
                ));
                used[index] = true;
                if outside.is_none() {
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
    let mut min_capacity_over_k = f64::INFINITY;
    // Without phase or mass overrides the three occupancy fields fully
    // determine the properties, including the gas absorption spectrum.
    let no_overrides = !state.mass_remainder_kg.contains_key(&coord)
        && !state.vapor_voxels.contains_key(&coord)
        && !state.condensed_voxels.contains_key(&coord);
    let mut previous = None;
    for index in 0..CHUNK_VOLUME {
        let fluid = chunk
            .ext
            .as_deref()
            .map(|ext| (ext.fluid_type[index], ext.fluid_level[index]));
        let key = (chunk.material[index], fluid);
        let entry = if let Some((prev, entry)) = previous
            && prev == key
        {
            entry
        } else {
            let local = LocalPos::from_index(index);
            let entry = thermal_props_for_voxel(&chunk.get(local), state, coord, local, materials);
            if no_overrides {
                previous = Some((key, entry));
            }
            entry
        };
        if entry.phase != VoxelPhase::Vacuum {
            non_vacuum_indices.push(u16::try_from(index).expect("CHUNK_VOLUME fits u16"));
            if entry.thermal_conductivity > 0.0 {
                min_capacity_over_k = min_capacity_over_k
                    .min(entry.heat_capacity_j_per_k / f64::from(entry.thermal_conductivity));
            }
        }
        props[index] = entry;
    }

    let boxed_array: Box<[ThermalProps; CHUNK_VOLUME]> = props
        .try_into()
        .expect("boxed slice has exact CHUNK_VOLUME length");

    // Each face has harmonic conductivity 2 k k' / (k + k') <= 2 k.
    // Bound the sum over all six faces without assuming a neighbour material.
    let stable_step_s = min_capacity_over_k
        * (FTCS_3D_SAFETY_FACTOR * VOXEL_LENGTH_M * VOXEL_LENGTH_M)
            .min(INTERFACE_SAFETY_FACTOR / (6.0 * 2.0));
    ChunkThermalCache {
        props: boxed_array,
        non_vacuum_indices,
        stable_step_s,
        fingerprint,
    }
}

/// Fingerprint of material/fluid occupancy. Phase and mass edits evict the cache directly.
///
/// Intentionally excludes temperature and pressure so pure thermal ticks reuse the `SoA` cache.
fn chunk_material_fingerprint(chunk: &ChunkData) -> u64 {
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

    hash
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
