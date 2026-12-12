pub mod active;
pub mod burning;
pub mod chemistry;
pub(crate) mod compat;
pub mod fluid;
pub mod granular;
pub mod phase;
pub mod thermal;
pub mod weather;

pub use active::{
    ActiveChunks, CHECKERBOARD_COLORS, DEFAULT_IDLE_SLEEP_TICKS, SimKind, checkerboard_color,
    checkerboard_groups_from_slice, chunk_morton_code, dispatch_checkerboard_par,
    sort_chunks_morton,
};
pub use burning::{
    AIR_OXYGEN_MASS_FRACTION, AIR_OXYGEN_MOLE_FRACTION, BurningState, BurningStepConfig,
    BurningStepStats, CO2_MOLAR_MASS_KG_PER_MOL, DEFAULT_COMBUSTION_ENTHALPY_J_PER_KG,
    DEFAULT_MIN_OXYGEN_PARTIAL_PRESSURE_PA, DEFAULT_STOICH_O2_PER_FUEL_MASS,
    OXYGEN_MOLAR_MASS_KG_PER_MOL, step_burning, step_burning_with_state,
};
pub use chemistry::{ChemistryStepStats, step_chemistry, step_chemistry_with_materials};
pub use fluid::{
    FLUID_FLOW_COEFF, FLUID_KINEMATIC_VISCOSITY_REF_M2_S, FluidStepConfig, FluidStepStats,
    RADIAL_SHELL_HALF_WIDTH_M, fluid_transfer_rate, hydrostatic_potential_m, ideal_gas_pressure_pa,
    local_gravity_m_s2, radial_altitude_m, step_fluid, update_gas_pressure,
};
pub use granular::{
    GranularStepConfig, GranularStepStats, step_granular, step_granular_with_config,
};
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
pub use weather::{
    DEFAULT_CLOUD_LAT_BINS, DEFAULT_CLOUD_LON_BINS, DEFAULT_WEATHER_UPDATE_INTERVAL_TICKS,
    FREEZING_POINT_WATER_K, PrecipitationEvent, PrecipitationKind, WeatherPlanetParams,
    WeatherSnapshot, WeatherState, WeatherStepConfig, WeatherStepStats, planetary_circulation_wind,
    step_weather, step_weather_world,
};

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
        let mut world = VoxelWorld::new();
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let pos = WorldPos { x: 0, y: 0, z: 0 };
        let _ = world.set_voxel(
            pos,
            Voxel {
                material: 4,
                temperature: 400,
                ..Voxel::VACUUM
            },
        );

        let stats = step_phase_change(&mut world, &[coord], &materials);
        assert!(stats.changed_voxels >= 1);
        assert!(world.get_voxel(pos).fluid_level > 0);
    }
}
