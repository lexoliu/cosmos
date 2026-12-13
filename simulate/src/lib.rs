//! Deterministic voxel simulation subsystems for Cosmos.
//!
//! Includes active-chunk scheduling, 3D thermal transport, enthalpy-conserving
//! phase change, fluids, granular media, combustion, chemistry, and weather.

/// Per-subsystem active-chunk tracking and checkerboard Morton scheduling.
pub mod active;
/// Oxygen-coupled combustion passes.
pub mod burning;
/// Pairwise interface chemical reactions.
pub mod chemistry;
/// Liquid and gas radial fluid solver.
pub mod fluid;
/// Falling and sliding granular material solver.
pub mod granular;
/// Pressure-adjusted Clausius-Clapeyron phase-change solver.
pub mod phase;
/// 3D thermal conduction, radial Rayleigh convection, and Stefan-Boltzmann radiation.
pub mod thermal;
/// Planetary wind and precipitation simulation.
pub mod weather;

pub use active::{
    ActiveChunks, CHECKERBOARD_COLORS, DEFAULT_IDLE_SLEEP_TICKS, SimKind, checkerboard_color,
    checkerboard_groups_from_slice, chunk_morton_code, dispatch_checkerboard_par,
    sort_chunks_morton,
};
pub use burning::{BurningStepConfig, BurningStepStats, step_burning};
pub use chemistry::{ChemistryStepStats, step_chemistry};
pub use fluid::{FluidStepConfig, FluidStepStats, step_fluid};
pub use granular::{GranularStepStats, step_granular};
pub use phase::{
    ClausiusClapeyronTable, MOLAR_GAS_CONSTANT, PhaseChangeStats, exact_clausius_clapeyron_k,
    melt_solid_with_overflow, step_phase_change, step_phase_change_with_state,
};
pub use thermal::{
    ChunkThermalCache, DEFAULT_AMBIENT_TEMPERATURE_K, GRAVITATIONAL_CONSTANT, GravityField,
    MICROGRAVITY_THRESHOLD_M_S2, STEFAN_BOLTZMANN_SIGMA, ThermalProps, ThermalState,
    ThermalStepConfig, ThermalStepStats, VoxelPhase, chunk_radial_gravity, effective_voxel_phase,
    gas_band_absorptivity, harmonic_mean_conductivity, rayleigh_swap_probability, step_thermal,
    step_thermal_with_state, thermal_diffusivity_m2_s, thermal_props_for_voxel, total_mass_kg,
    total_thermal_and_latent_energy_j, voxel_exact_temperature_k, voxel_mass_kg,
};
pub use weather::{WeatherState, WeatherStepConfig, step_weather};

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use super::step_phase_change;

    #[test]
    fn hot_water_enters_fluid_phase_overlay() {
        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials");
        let water = materials.id_of("water").expect("water material");
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let pos = WorldPos { x: 0, y: 0, z: 0 };
        let _ = world.set_voxel(pos, Voxel::solid(water).with_temperature_kelvin(400.0));

        let stats = step_phase_change(&mut world, &[coord], &materials);
        assert!(stats.changed_voxels >= 1);
        assert!(world.get_voxel(pos).fluid_level > 0);
    }
}
