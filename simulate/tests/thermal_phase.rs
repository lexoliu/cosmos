//! Conservation, stability, radial convection, phase-change, scheduler, and
//! cross-thread `blake3` determinism tests for `cosmos-simulate`.

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::{MaterialId, STANDARD_ATMOSPHERE_PASCAL, Voxel};
use cosmos_simulate::{
    ActiveChunks, ClausiusClapeyronTable, GRAVITATIONAL_CONSTANT, GravityField, SimKind,
    ThermalState, ThermalStepConfig, VoxelPhase, chunk_radial_gravity, effective_voxel_phase,
    exact_clausius_clapeyron_k, harmonic_mean_conductivity, melt_solid_with_overflow,
    rayleigh_swap_probability, sort_chunks_morton, step_phase_change_with_state,
    step_thermal_with_state, total_mass_kg, total_thermal_and_latent_energy_j,
    voxel_exact_temperature_k,
};
use cosmos_voxel::VoxelWorld;
use proptest::prelude::*;

const SI_TOML: &str = r#"
[materials.air]
id = 1
display_name_key = "material.air"
density = 1.225
phase_at_293k = "Gas"
melting_point = 60.0
boiling_point = 78.8
molar_mass = 0.02897
thermal_conductivity = 0.026
specific_heat = 1005.0
latent_heat_fusion = 25000.0
latent_heat_vaporization = 199000.0
viscosity = 0.0000181
emissivity = 0.0
hardness = 0.0
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.0
sound_absorption = [0.01, 0.01, 0.02]
sound_speed = 343.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [1.0, 1.0, 1.0], roughness = 1.0, metallic = 0.0, emission = 0.0, ior = 1.0003, opacity = 0.0, absorption = [0.25, 0.30, 0.35], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.stone]
id = 2
display_name_key = "material.stone"
density = 2500.0
phase_at_293k = "Solid"
melting_point = 1500.0
boiling_point = 3000.0
molar_mass = 0.06008
thermal_conductivity = 2.5
specific_heat = 800.0
latent_heat_fusion = 400000.0
latent_heat_vaporization = 5000000.0
viscosity = 100.0
emissivity = 0.92
hardness = 3.0
tensile_strength = 5000000.0
compressive_strength = 100000000.0
slide_angle = 0.785
sound_absorption = [0.1, 0.1, 0.1]
sound_speed = 3000.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.5, 0.5, 0.5], roughness = 0.9, metallic = 0.0, emission = 0.0, ior = 1.5, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.iron]
id = 3
display_name_key = "material.iron"
density = 7874.0
phase_at_293k = "Solid"
melting_point = 1811.0
boiling_point = 3134.0
molar_mass = 0.055845
thermal_conductivity = 80.0
specific_heat = 449.0
latent_heat_fusion = 247000.0
latent_heat_vaporization = 6090000.0
viscosity = 0.006
emissivity = 0.28
hardness = 4.0
tensile_strength = 350000000.0
compressive_strength = 400000000.0
slide_angle = 1.57
sound_absorption = [0.02, 0.02, 0.02]
sound_speed = 5120.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.56, 0.57, 0.58], roughness = 0.35, metallic = 1.0, emission = 0.0, ior = 2.5, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.water]
id = 4
display_name_key = "material.water"
density = 1000.0
phase_at_293k = "Liquid"
melting_point = 273.15
boiling_point = 373.15
molar_mass = 0.01801528
thermal_conductivity = 0.6
specific_heat = 4184.0
latent_heat_fusion = 334000.0
latent_heat_vaporization = 2257000.0
viscosity = 0.001
emissivity = 0.95
hardness = 0.0
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.0
sound_absorption = [0.05, 0.04, 0.03]
sound_speed = 1480.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.08, 0.18, 0.28], roughness = 0.02, metallic = 0.0, emission = 0.0, ior = 1.333, opacity = 0.4, absorption = [0.02, 0.01, 0.005], subsurface = 0.15, subsurface_color = [0.1, 0.2, 0.3], _padding = 0.0 }

[materials.superconductor]
id = 5
display_name_key = "material.superconductor"
density = 100.0
phase_at_293k = "Solid"
melting_point = 2500.0
boiling_point = 3800.0
molar_mass = 0.063546
thermal_conductivity = 50000.0
specific_heat = 50.0
latent_heat_fusion = 100000.0
latent_heat_vaporization = 500000.0
viscosity = 0.0
emissivity = 0.15
hardness = 5.0
tensile_strength = 100000000.0
compressive_strength = 100000000.0
slide_angle = 1.57
sound_absorption = [0.01, 0.01, 0.01]
sound_speed = 6000.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.8, 0.85, 0.9], roughness = 0.1, metallic = 1.0, emission = 0.0, ior = 2.0, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.aerogel]
id = 6
display_name_key = "material.aerogel"
density = 100.0
phase_at_293k = "Solid"
melting_point = 1600.0
boiling_point = 3000.0
molar_mass = 0.06008
thermal_conductivity = 0.01
specific_heat = 1000.0
latent_heat_fusion = 100000.0
latent_heat_vaporization = 500000.0
viscosity = 0.0
emissivity = 0.88
hardness = 1.0
tensile_strength = 100000.0
compressive_strength = 500000.0
slide_angle = 0.8
sound_absorption = [0.8, 0.8, 0.8]
sound_speed = 300.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.9, 0.9, 0.95], roughness = 0.9, metallic = 0.0, emission = 0.0, ior = 1.05, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.fast_phase]
id = 7
display_name_key = "material.fast_phase"
density = 1000.0
phase_at_293k = "Solid"
melting_point = 273.15
boiling_point = 373.15
molar_mass = 0.01801528
thermal_conductivity = 20000.0
specific_heat = 1000.0
latent_heat_fusion = 50000.0
latent_heat_vaporization = 100000.0
viscosity = 0.001
emissivity = 0.9
hardness = 1.0
tensile_strength = 1000000.0
compressive_strength = 1000000.0
slide_angle = 0.7
sound_absorption = [0.1, 0.1, 0.1]
sound_speed = 1500.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.6, 0.8, 0.9], roughness = 0.2, metallic = 0.0, emission = 0.0, ior = 1.33, opacity = 0.9, absorption = [0.01, 0.01, 0.01], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.dense_solid]
id = 8
display_name_key = "material.dense_solid"
density = 1500.0
phase_at_293k = "Solid"
melting_point = 300.0
boiling_point = 600.0
molar_mass = 0.055845
thermal_conductivity = 5.0
specific_heat = 1000.0
latent_heat_fusion = 50000.0
latent_heat_vaporization = 100000.0
viscosity = 0.01
emissivity = 0.85
hardness = 2.0
tensile_strength = 1000000.0
compressive_strength = 1000000.0
slide_angle = 0.7
sound_absorption = [0.1, 0.1, 0.1]
sound_speed = 2000.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.4, 0.4, 0.5], roughness = 0.5, metallic = 0.0, emission = 0.0, ior = 1.5, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }
"#;

/// Builds a strict SI material registry matching spec 03 units (`kg/m³`, `J/(kg·K)`, `J/kg`, `Pa·s`).
fn si_materials() -> MaterialRegistry {
    MaterialRegistry::from_toml_str(SI_TOML).expect("parse SI test materials")
}

/// Computes a deterministic `blake3` world + thermal-state digest across `coords`.
fn blake3_world_digest(
    world: &VoxelWorld,
    state: &ThermalState,
    coords: &[ChunkCoord],
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    for coord in sort_chunks_morton(coords) {
        hasher.update(&coord.x.to_le_bytes());
        hasher.update(&coord.y.to_le_bytes());
        hasher.update(&coord.z.to_le_bytes());
        let Some(chunk) = world.get_chunk(coord) else {
            hasher.update(&[0u8]);
            continue;
        };
        hasher.update(&[1u8]);
        for index in 0..CHUNK_VOLUME {
            let local = LocalPos::from_index(index);
            let v = chunk.get(local);
            hasher.update(&v.material.to_le_bytes());
            hasher.update(&v.fluid_type.to_le_bytes());
            hasher.update(&[v.fluid_level]);
            hasher.update(&v.temperature_kelvin().to_bits().to_le_bytes());
            hasher.update(&v.pressure_pascal().to_bits().to_le_bytes());
            let sub_j = state.sub_kelvin_energy_j(coord, local);
            let lat_j = chunk.latent_heat_j(local);
            let flags = u8::from(state.is_vapor(coord, local))
                | (u8::from(state.is_condensed_liquid(coord, local)) << 1);
            hasher.update(&flags.to_le_bytes());
            hasher.update(&sub_j.to_bits().to_le_bytes());
            hasher.update(&lat_j.to_bits().to_le_bytes());
        }
    }
    *hasher.finalize().as_bytes()
}

#[test]
fn soa_thermal_props_cache_reused_across_ticks_and_invalidated_on_material_edit() {
    let materials = si_materials();
    let stone = materials.id_of("stone").expect("stone");
    let iron = materials.id_of("iron").expect("iron");
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };

    let mut world = VoxelWorld::new();
    let _ = world.set_voxel(
        WorldPos { x: 0, y: 0, z: 0 },
        Voxel::solid(stone).with_temperature_kelvin(900.0),
    );
    let _ = world.set_voxel(
        WorldPos { x: 1, y: 0, z: 0 },
        Voxel::solid(iron).with_temperature_kelvin(300.0),
    );

    let mut state = ThermalState::new();
    let cfg = ThermalStepConfig {
        radiation_enabled: false,
        ..ThermalStepConfig::default()
    };

    let _ = step_thermal_with_state(&mut world, &mut state, &[coord], &materials, cfg);
    assert_eq!(state.cache_rebuilds(), 1);
    assert_eq!(state.cache_hits(), 0);
    assert!(state.chunk_props(coord).is_some());

    // Subsequent temperature-only ticks hit the contiguous SoA cache without rebuilding.
    for tick in 1..=5 {
        let _ = step_thermal_with_state(
            &mut world,
            &mut state,
            &[coord],
            &materials,
            ThermalStepConfig { tick, ..cfg },
        );
    }
    assert_eq!(state.cache_rebuilds(), 1);
    assert_eq!(state.cache_hits(), 5);

    // Changing a voxel's material triggers an automatic cache rebuild.
    let _ = world.set_voxel(
        WorldPos { x: 2, y: 0, z: 0 },
        Voxel::solid(stone).with_temperature_kelvin(400.0),
    );
    let _ = step_thermal_with_state(&mut world, &mut state, &[coord], &materials, cfg);
    assert_eq!(state.cache_rebuilds(), 2);

    // Evicting the chunk clears its cached properties and sparse per-voxel metadata.
    let local = LocalPos::new(0, 0, 0);
    state.set_vapor(coord, local, true);
    state.set_mass_remainder_kg(coord, local, 0.5);
    state.evict_chunk(coord);
    assert!(state.chunk_props(coord).is_none());
    assert_eq!(state.sub_kelvin_energy_j(coord, local), 0.0);
    assert!(!state.is_vapor(coord, local));
    assert_eq!(state.mass_remainder_kg(coord, local), 0.0);
}

#[test]
fn harmonic_mean_conduction_rate_matches_fourier_law_not_arithmetic_mean() {
    let materials = si_materials();
    let iron = materials.id_of("iron").expect("iron");
    let aerogel = materials.id_of("aerogel").expect("aerogel");
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };

    let mut world = VoxelWorld::new();
    let p_a = WorldPos { x: 4, y: 4, z: 4 };
    let p_b = WorldPos { x: 5, y: 4, z: 4 };
    let _ = world.set_voxel(p_a, Voxel::solid(iron).with_temperature_kelvin(1000.0));
    let _ = world.set_voxel(p_b, Voxel::solid(aerogel).with_temperature_kelvin(300.0));

    let mut state = ThermalState::new();
    let cfg = ThermalStepConfig {
        dt_seconds: 1.0,
        radiation_enabled: false,
        gravity: GravityField::Microgravity,
        ..ThermalStepConfig::default()
    };
    let _ = step_thermal_with_state(&mut world, &mut state, &[coord], &materials, cfg);

    let k_eff = harmonic_mean_conductivity(
        f64::from(materials[iron].thermal_conductivity),
        f64::from(materials[aerogel].thermal_conductivity),
    );
    let expected_flux_j = k_eff * (1000.0 - 300.0) * 1.0;
    let aerogel_cap =
        f64::from(materials[aerogel].density) * f64::from(materials[aerogel].specific_heat);
    let expected_t_b = 300.0 + expected_flux_j / aerogel_cap;
    let actual_t_b = voxel_exact_temperature_k(
        &world.get_voxel(p_b),
        &state,
        coord,
        p_b.to_chunk_and_local().1,
        &materials,
    );

    // Harmonic mean gives ~0.02 W/(m*K) (not arithmetic ~40 W/(m*K), which would be 2000x larger!).
    assert!(
        (actual_t_b - expected_t_b).abs() < 1e-6,
        "expected {expected_t_b}, got {actual_t_b}"
    );
}

#[test]
fn sealed_multi_material_3d_box_conserves_energy_within_1e6_across_chunk_boundary() {
    let materials = si_materials();
    let stone = materials.id_of("stone").expect("stone");
    let iron = materials.id_of("iron").expect("iron");
    let water = materials.id_of("water").expect("water");

    let mut world = VoxelWorld::new();
    let c0 = ChunkCoord { x: 0, y: 0, z: 0 };
    let c1 = ChunkCoord { x: 1, y: 0, z: 0 };
    let active = [c0, c1];

    // Build an 8x4x4 multi-material block straddling the x = 31 | x = 32 chunk boundary.
    for x in 28i64..36 {
        for y in 4i64..8 {
            for z in 4i64..8 {
                let offset = i16::try_from((x - 28) * 70 + (y - 4) * 15).expect("small offset");
                let temp = 300.0 + f32::from(offset);
                let voxel = match (x + y + z) % 3 {
                    0 => Voxel::solid(stone).with_temperature_kelvin(temp),
                    1 => Voxel::solid(iron).with_temperature_kelvin(temp),
                    _ => Voxel::new(0, water, u8::MAX, temp, STANDARD_ATMOSPHERE_PASCAL),
                };
                let _ = world.set_voxel(WorldPos { x, y, z }, voxel);
            }
        }
    }

    let mut state = ThermalState::new();
    let initial_energy = total_thermal_and_latent_energy_j(&world, &state, &active, &materials);
    let initial_mass = total_mass_kg(&world, &state, &active, &materials);

    let cfg = ThermalStepConfig {
        dt_seconds: 0.05,
        radiation_enabled: false,
        gravity: GravityField::Microgravity,
        ..ThermalStepConfig::default()
    };

    for tick in 0..300 {
        let _ = step_thermal_with_state(
            &mut world,
            &mut state,
            &active,
            &materials,
            ThermalStepConfig { tick, ..cfg },
        );
    }

    let final_energy = total_thermal_and_latent_energy_j(&world, &state, &active, &materials);
    let final_mass = total_mass_kg(&world, &state, &active, &materials);
    let rel_energy_err = (final_energy - initial_energy).abs() / initial_energy;
    let rel_mass_err = (final_mass - initial_mass).abs() / initial_mass;

    assert!(
        rel_energy_err < 1e-6,
        "energy drift {rel_energy_err} exceeded 1e-6 (init={initial_energy}, final={final_energy})"
    );
    assert!(rel_mass_err < 1e-12, "mass drift {rel_mass_err}");
}

#[test]
fn sub_kelvin_accumulation_prevents_stalling_on_si_stone_and_conserves_energy() {
    let materials = si_materials();
    let stone = materials.id_of("stone").expect("stone");
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };

    let mut world = VoxelWorld::new();
    let p0 = WorldPos { x: 0, y: 0, z: 0 };
    let p1 = WorldPos { x: 1, y: 0, z: 0 };
    let _ = world.set_voxel(p0, Voxel::solid(stone).with_temperature_kelvin(1000.0));
    let _ = world.set_voxel(p1, Voxel::solid(stone).with_temperature_kelvin(300.0));

    let mut state = ThermalState::new();
    let initial_energy = total_thermal_and_latent_energy_j(&world, &state, &[coord], &materials);

    // One 20 s tick moves stone by ~0.0175 K (< 0.0625 K fixed-point quantum), so after 10 ticks
    // sub-kelvin accumulation must cross 0.0625 K instead of stalling forever.
    let cfg = ThermalStepConfig {
        dt_seconds: 20.0,
        radiation_enabled: false,
        gravity: GravityField::Microgravity,
        ..ThermalStepConfig::default()
    };
    for tick in 0..10 {
        let _ = step_thermal_with_state(
            &mut world,
            &mut state,
            &[coord],
            &materials,
            ThermalStepConfig { tick, ..cfg },
        );
    }

    assert!(world.get_voxel(p0).temperature_kelvin() < 1000.0);
    assert!(world.get_voxel(p1).temperature_kelvin() > 300.0);

    let final_energy = total_thermal_and_latent_energy_j(&world, &state, &[coord], &materials);
    let rel_err = (final_energy - initial_energy).abs() / initial_energy;
    assert!(rel_err < 1e-12, "sub-kelvin energy drift {rel_err}");
}

#[test]
fn opposing_fluxes_balance_inside_one_material() {
    let materials = si_materials();
    let stone = materials.id_of("stone").expect("stone");
    let mut world = VoxelWorld::new();
    let mut state = ThermalState::new();
    let center = WorldPos { x: 1, y: 1, z: 1 };
    let (coord, local) = center.to_chunk_and_local();
    let set = |world: &mut VoxelWorld, pos, t| {
        let _ = world.set_voxel(pos, Voxel::solid(stone).with_temperature_kelvin(t));
    };
    set(&mut world, center, 300.0);
    let neighbors = Direction::all().map(|dir| {
        let (dx, dy, dz) = dir.offset();
        let pos = WorldPos {
            x: center.x + i64::from(dx),
            y: center.y + i64::from(dy),
            z: center.z + i64::from(dz),
        };
        let t = if dx + dy + dz > 0 { 400.0 } else { 200.0 };
        set(&mut world, pos, t);
        (pos, t)
    });
    let report = step_thermal_with_state(
        &mut world,
        &mut state,
        &[coord],
        &materials,
        ThermalStepConfig {
            dt_seconds: 1.0,
            radiation_enabled: false,
            gravity: GravityField::Microgravity,
            ..ThermalStepConfig::default()
        },
    );
    assert_eq!(report.updated_voxels, 0);
    assert!(report.changed_chunks.contains(&coord));
    assert_eq!(state.sub_kelvin_energy_j(coord, local), 0.0);
    for (pos, t) in neighbors {
        let expected_j = f64::from(materials[stone].thermal_conductivity) * (300.0 - f64::from(t));
        let actual_j = state.sub_kelvin_energy_j(coord, pos.to_chunk_and_local().1);
        assert!((actual_j - expected_j).abs() < 1e-6);
    }
}

#[test]
fn moving_phase_overrides_refreshes_properties_even_with_equal_index_sums() {
    let materials = si_materials();
    let water = materials.id_of("water").expect("water");
    let mut world = VoxelWorld::new();
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };
    let chunk = world.get_or_create_chunk(coord);
    let cells = [0, 1, 2, 3].map(LocalPos::from_index);
    for local in cells {
        let _ = chunk.set(local, Voxel::VACUUM.with_fluid(water, 128));
    }
    let mut state = ThermalState::new();
    for local in [cells[0], cells[3]] {
        state.set_vapor(coord, local, true);
    }
    assert_eq!(
        state.ensure_chunk_cache(chunk, &materials).props()[0].phase,
        VoxelPhase::Gas
    );
    for (source, target) in [(0, 1), (3, 2)] {
        state.set_vapor(coord, cells[source], false);
        state.set_vapor(coord, cells[target], true);
    }
    let props = state.ensure_chunk_cache(chunk, &materials).props();
    assert_eq!(
        cells.map(|local| props[local.to_index()].phase),
        [
            VoxelPhase::Liquid,
            VoxelPhase::Gas,
            VoxelPhase::Gas,
            VoxelPhase::Liquid
        ]
    );
    let before = props[1].heat_capacity_j_per_k;
    state.set_mass_remainder_kg(coord, cells[1], 0.25);
    let after = state.ensure_chunk_cache(chunk, &materials).props()[1].heat_capacity_j_per_k;
    assert!(
        0.25f64
            .mul_add(-f64::from(materials[water].specific_heat), after - before)
            .abs()
            < 1e-8
    );
}

#[test]
fn consecutive_cells_with_the_same_contents_keep_phase_and_mass_overrides() {
    let materials = si_materials();
    let water = materials.id_of("water").expect("water");
    let mut world = VoxelWorld::new();
    let mut state = ThermalState::new();
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };
    let cells = [0, 1, 2].map(LocalPos::from_index);
    let chunk = world.get_or_create_chunk(coord);
    for local in cells {
        let _ = chunk.set(local, Voxel::VACUUM.with_fluid(water, 128));
    }
    state.set_vapor(coord, cells[1], true);
    state.set_mass_remainder_kg(coord, cells[2], 0.25);
    let props = state.ensure_chunk_cache(chunk, &materials).props();
    let cp = f64::from(materials[water].specific_heat);
    let density = f64::from(materials[water].density);
    assert_eq!(props[0].phase, VoxelPhase::Liquid);
    assert_eq!(props[1].phase, VoxelPhase::Gas);
    assert_eq!(props[2].phase, VoxelPhase::Liquid);
    let liquid = density * 128.0 / 255.0;
    for (p, mass) in props.iter().zip([liquid, density, liquid + 0.25]) {
        assert!(f64::mul_add(mass, -cp, p.heat_capacity_j_per_k).abs() < 1e-8);
    }
}

#[test]
fn thin_liquid_stability_accounts_for_inactive_neighbour_conductivity() {
    let materials = si_materials();
    let fast = materials.id_of("fast_phase").expect("fast_phase");
    let conductor = materials.id_of("superconductor").expect("superconductor");
    let center = WorldPos { x: 0, y: 1, z: 1 };
    let across = WorldPos { x: -1, ..center };
    let (coord, local) = center.to_chunk_and_local();
    let mut world = VoxelWorld::new();
    let _ = world.set_voxel(
        center,
        Voxel::new(0, fast, 1, 300.0, STANDARD_ATMOSPHERE_PASCAL),
    );
    for dir in Direction::all() {
        let (dx, dy, dz) = dir.offset();
        let pos = WorldPos {
            x: center.x + i64::from(dx),
            y: center.y + i64::from(dy),
            z: center.z + i64::from(dz),
        };
        let _ = world.set_voxel(pos, Voxel::solid(fast).with_temperature_kelvin(300.0));
    }
    let mut state = ThermalState::new();
    let step = |world: &mut VoxelWorld, state: &mut ThermalState, dt_seconds| {
        step_thermal_with_state(
            world,
            state,
            &[coord],
            &materials,
            ThermalStepConfig {
                dt_seconds,
                radiation_enabled: false,
                gravity: GravityField::Microgravity,
                ..ThermalStepConfig::default()
            },
        )
    };
    // With one level of liquid, the uniform limit is 29.41 ms. Replacing
    // only the inactive face lowers the interface limit to 27.45 ms.
    assert_eq!(step(&mut world, &mut state, 0.0285).substeps, 1);
    let hot = Voxel::solid(conductor).with_temperature_kelvin(400.0);
    let _ = world.set_voxel(across, hot);
    let short = step(&mut world, &mut state, 0.010);
    assert_eq!(short.substeps, 1);
    let k = harmonic_mean_conductivity(
        f64::from(materials[fast].thermal_conductivity),
        f64::from(materials[conductor].thermal_conductivity),
    );
    let cap = f64::from(materials[fast].density) * f64::from(materials[fast].specific_heat) / 255.0;
    let expected = 300.0 + k * 100.0 * f64::from(0.010_f32) / cap;
    let actual =
        voxel_exact_temperature_k(&world.get_voxel(center), &state, coord, local, &materials);
    assert!((actual - expected).abs() < 1e-9);
    let long = step(&mut world, &mut state, 0.0285);
    assert_eq!(long.substeps, 2);
    assert_eq!(long.boundary_flux_faces[&coord].count_ones(), 1);
    assert_eq!(world.get_voxel(across), hot);
}

#[test]
fn cfl_3d_substepping_stays_stable_at_extreme_conductivity_ratio() {
    let materials = si_materials();
    let super_mat = materials.id_of("superconductor").expect("superconductor");
    let aerogel = materials.id_of("aerogel").expect("aerogel");
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };

    let mut world = VoxelWorld::new();
    // 3x3x3 superconductor core (k = 50_000, rho*cp = 5_000 -> alpha = 10 m^2/s; Fo = 0.5 > 1/6!)
    // flanked by low-conductivity aerogel (ratio 5_000_000 : 1).
    for x in 2i64..5 {
        for y in 2i64..5 {
            for z in 2i64..5 {
                let temp = if x == 3 && y == 3 && z == 3 {
                    2000.0
                } else {
                    300.0
                };
                let _ = world.set_voxel(
                    WorldPos { x, y, z },
                    Voxel::solid(super_mat).with_temperature_kelvin(temp),
                );
            }
        }
    }
    let _ = world.set_voxel(
        WorldPos { x: 5, y: 3, z: 3 },
        Voxel::solid(aerogel).with_temperature_kelvin(250.0),
    );

    let mut state = ThermalState::new();
    let initial_energy = total_thermal_and_latent_energy_j(&world, &state, &[coord], &materials);

    let cfg = ThermalStepConfig {
        dt_seconds: 0.05,
        radiation_enabled: false,
        gravity: GravityField::Microgravity,
        ..ThermalStepConfig::default()
    };
    let report = step_thermal_with_state(&mut world, &mut state, &[coord], &materials, cfg);
    assert!(
        report.substeps > 1,
        "3D FTCS stability must subdivide tick for alpha = 10 m^2/s (got {} substeps)",
        report.substeps
    );

    // Every temperature must remain bounded in [250, 2000] without oscillation or divergence.
    for x in 2i64..=5 {
        for y in 2i64..5 {
            for z in 2i64..5 {
                let pos = WorldPos { x, y, z };
                let v = world.get_voxel(pos);
                if v.material == 0 {
                    continue;
                }
                let t = voxel_exact_temperature_k(
                    &v,
                    &state,
                    coord,
                    pos.to_chunk_and_local().1,
                    &materials,
                );
                assert!(
                    t.is_finite() && (250.0 - 1e-6..=2000.0 + 1e-6).contains(&t),
                    "unstable temperature {t} at {pos:?}"
                );
            }
        }
    }

    let final_energy = total_thermal_and_latent_energy_j(&world, &state, &[coord], &materials);
    let rel_err = (final_energy - initial_energy).abs() / initial_energy;
    assert!(rel_err < 1e-6, "CFL substep energy drift {rel_err}");
}

#[test]
#[allow(clippy::too_many_lines)]
fn radial_rayleigh_convection_rises_outward_in_all_six_hemisphere_orientations() {
    let materials = si_materials();
    let water = materials.id_of("water").expect("water");

    // Starter planet at origin: r = 5000 m, g_surface = 9.81 m/s^2 -> M = g * r^2 / G.
    let planet_center = WorldPos { x: 0, y: 0, z: 0 };
    let r = 5000.0f64;
    let mass_kg = 9.81 * r * r / GRAVITATIONAL_CONSTANT;
    let gravity = GravityField::Planetary {
        center: planet_center,
        mass_kg,
    };

    let cases: [(ChunkCoord, Direction, (i64, i64, i64)); 6] = [
        (
            ChunkCoord { x: 156, y: 0, z: 0 },
            Direction::NegX,
            (1, 0, 0),
        ),
        (
            ChunkCoord {
                x: -157,
                y: 0,
                z: 0,
            },
            Direction::PosX,
            (-1, 0, 0),
        ),
        (
            ChunkCoord { x: 0, y: 156, z: 0 },
            Direction::NegY,
            (0, 1, 0),
        ),
        (
            ChunkCoord {
                x: 0,
                y: -157,
                z: 0,
            },
            Direction::PosY,
            (0, -1, 0),
        ),
        (
            ChunkCoord { x: 0, y: 0, z: 156 },
            Direction::NegZ,
            (0, 0, 1),
        ),
        (
            ChunkCoord {
                x: 0,
                y: 0,
                z: -157,
            },
            Direction::PosZ,
            (0, 0, -1),
        ),
    ];

    for (coord, expected_down, (ox, oy, oz)) in cases {
        let (down, g_local) =
            chunk_radial_gravity(gravity, coord).expect("surface gravity above microgravity");
        assert_eq!(
            down, expected_down,
            "wrong radial gravity axis for {coord:?}"
        );
        assert!(
            (g_local - 9.81).abs() < 0.2,
            "unexpected surface gravity {g_local} at {coord:?}"
        );

        let mut world = VoxelWorld::new();
        let base_local = LocalPos::new(16, 16, 16);
        let inner_pos = coord.to_world_pos(base_local);
        let outer_pos = WorldPos {
            x: inner_pos.x + ox,
            y: inner_pos.y + oy,
            z: inner_pos.z + oz,
        };

        // Hot water closer to planet centre, cool water radially outward.
        let _ = world.set_voxel(
            inner_pos,
            Voxel::new(0, water, u8::MAX, 360.0, STANDARD_ATMOSPHERE_PASCAL),
        );
        let _ = world.set_voxel(
            outer_pos,
            Voxel::new(0, water, u8::MAX, 290.0, STANDARD_ATMOSPHERE_PASCAL),
        );

        let mut state = ThermalState::new();
        let initial_energy =
            total_thermal_and_latent_energy_j(&world, &state, &[coord], &materials);
        let initial_mass = total_mass_kg(&world, &state, &[coord], &materials);

        let mut total_swaps = 0usize;
        for tick in 0..80u64 {
            let report = step_thermal_with_state(
                &mut world,
                &mut state,
                &[coord],
                &materials,
                ThermalStepConfig {
                    dt_seconds: 0.25,
                    convection_threshold_kelvin: 5.0,
                    radiation_enabled: false,
                    gravity,
                    world_seed: 42,
                    tick,
                    ..ThermalStepConfig::default()
                },
            );
            total_swaps += report.convective_exchanges;
            if total_swaps > 0 {
                break;
            }
        }

        assert!(
            total_swaps >= 1,
            "hot fluid failed to convect radially outward for hemisphere {coord:?}"
        );
        let t_inner = world.get_voxel(inner_pos).temperature_kelvin();
        let t_outer = world.get_voxel(outer_pos).temperature_kelvin();
        assert!(
            t_outer > t_inner,
            "expected outward voxel ({t_outer} K) hotter than inward ({t_inner} K) at {coord:?}"
        );

        let final_energy = total_thermal_and_latent_energy_j(&world, &state, &[coord], &materials);
        let final_mass = total_mass_kg(&world, &state, &[coord], &materials);
        assert!((final_energy - initial_energy).abs() / initial_energy < 1e-6);
        assert!((final_mass - initial_mass).abs() / initial_mass < 1e-12);
    }
}

#[test]
fn microgravity_disables_convection_and_viscosity_dampens_swap_probability() {
    let p_water = rayleigh_swap_probability(360.0, 300.0, 9.81, 0.001, 1000.0, 0.05);
    let p_lava = rayleigh_swap_probability(360.0, 300.0, 9.81, 5000.0, 2800.0, 0.05);
    let p_inviscid = rayleigh_swap_probability(360.0, 300.0, 9.81, 0.0, 1000.0, 0.05);

    assert!(p_water > p_lava);
    assert!(p_inviscid.is_finite() && p_inviscid >= p_water);

    let materials = si_materials();
    let water = materials.id_of("water").expect("water");
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };
    let mut world = VoxelWorld::new();
    let _ = world.set_voxel(
        WorldPos { x: 0, y: 0, z: 0 },
        Voxel::new(0, water, u8::MAX, 360.0, STANDARD_ATMOSPHERE_PASCAL),
    );
    let _ = world.set_voxel(
        WorldPos { x: 0, y: 1, z: 0 },
        Voxel::new(0, water, u8::MAX, 290.0, STANDARD_ATMOSPHERE_PASCAL),
    );

    let mut state = ThermalState::new();
    let report = step_thermal_with_state(
        &mut world,
        &mut state,
        &[coord],
        &materials,
        ThermalStepConfig {
            dt_seconds: 1.0,
            radiation_enabled: false,
            gravity: GravityField::Microgravity,
            ..ThermalStepConfig::default()
        },
    );
    assert_eq!(report.convective_exchanges, 0);
}

#[test]
#[allow(clippy::too_many_lines)]
fn stefan_boltzmann_radiation_matches_emissivity_t_env_and_gas_absorption() {
    let materials = si_materials();
    let stone = materials.id_of("stone").expect("stone");
    let iron = materials.id_of("iron").expect("iron");
    let air = materials.id_of("air").expect("air");
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };

    // 1. Equilibrium at T == T_env radiates zero net energy.
    let mut eq_world = VoxelWorld::new();
    let _ = eq_world.set_voxel(
        WorldPos { x: 5, y: 5, z: 5 },
        Voxel::solid(stone).with_temperature_kelvin(300.0),
    );
    let mut eq_state = ThermalState::new();
    let eq_report = step_thermal_with_state(
        &mut eq_world,
        &mut eq_state,
        &[coord],
        &materials,
        ThermalStepConfig {
            dt_seconds: 1.0,
            ambient_temperature_k: 300.0,
            radiation_enabled: true,
            gravity: GravityField::Microgravity,
            ..ThermalStepConfig::default()
        },
    );
    assert!(eq_report.radiated_energy_j.abs() < 1e-9);

    // 2. Dielectric stone (higher emissivity) radiates more power than metallic iron at equal T.
    let mut rad_world_stone = VoxelWorld::new();
    let _ = rad_world_stone.set_voxel(
        WorldPos { x: 5, y: 5, z: 5 },
        Voxel::solid(stone).with_temperature_kelvin(1200.0),
    );
    let mut rad_world_iron = VoxelWorld::new();
    let _ = rad_world_iron.set_voxel(
        WorldPos { x: 5, y: 5, z: 5 },
        Voxel::solid(iron).with_temperature_kelvin(1200.0),
    );
    let cfg = ThermalStepConfig {
        dt_seconds: 1.0,
        ambient_temperature_k: 3.0,
        radiation_enabled: true,
        gravity: GravityField::Microgravity,
        ..ThermalStepConfig::default()
    };
    let mut s_stone = ThermalState::new();
    let mut s_iron = ThermalState::new();
    let e0_stone =
        total_thermal_and_latent_energy_j(&rad_world_stone, &s_stone, &[coord], &materials);
    let stats_stone = step_thermal_with_state(
        &mut rad_world_stone,
        &mut s_stone,
        &[coord],
        &materials,
        cfg,
    );
    let stats_iron =
        step_thermal_with_state(&mut rad_world_iron, &mut s_iron, &[coord], &materials, cfg);
    assert!(stats_stone.radiated_energy_j > stats_iron.radiated_energy_j);

    // Total energy balance: E_final + E_radiated == E_initial.
    let e1_stone =
        total_thermal_and_latent_energy_j(&rad_world_stone, &s_stone, &[coord], &materials);
    assert!(
        ((e1_stone + stats_stone.radiated_energy_j) - e0_stone).abs() / e0_stone < 1e-6,
        "radiation energy balance failed"
    );

    // 3. Hot solid facing absorbing gas heats the gas via alpha_band while conserving total energy.
    let mut gas_world = VoxelWorld::new();
    let hot_pos = WorldPos {
        x: 10,
        y: 10,
        z: 10,
    };
    let gas_pos = WorldPos {
        x: 11,
        y: 10,
        z: 10,
    };
    let _ = gas_world.set_voxel(hot_pos, Voxel::solid(stone).with_temperature_kelvin(1200.0));
    let _ = gas_world.set_voxel(
        gas_pos,
        Voxel::new(0, air, 128, 300.0, STANDARD_ATMOSPHERE_PASCAL),
    );
    let mut gas_state = ThermalState::new();
    let e_before = total_thermal_and_latent_energy_j(&gas_world, &gas_state, &[coord], &materials);
    let gas_report = step_thermal_with_state(
        &mut gas_world,
        &mut gas_state,
        &[coord],
        &materials,
        ThermalStepConfig {
            dt_seconds: 0.05,
            ambient_temperature_k: 3.0,
            radiation_enabled: true,
            gravity: GravityField::Microgravity,
            ..ThermalStepConfig::default()
        },
    );
    let t_gas_after = voxel_exact_temperature_k(
        &gas_world.get_voxel(gas_pos),
        &gas_state,
        coord,
        gas_pos.to_chunk_and_local().1,
        &materials,
    );
    assert!(
        t_gas_after > 300.0,
        "surrounding absorbing gas should warm from thermal radiation (got {t_gas_after} K)"
    );
    let e_after = total_thermal_and_latent_energy_j(&gas_world, &gas_state, &[coord], &materials);
    let rel_err = ((e_after + gas_report.radiated_energy_j) - e_before).abs() / e_before;
    assert!(
        rel_err < 1e-6,
        "solid+gas+radiated energy balance drift {rel_err}"
    );
}

#[test]
fn clausius_clapeyron_lookup_table_matches_exact_molar_curve() {
    let materials = si_materials();
    let water = materials.id_of("water").expect("water");
    let table = ClausiusClapeyronTable::from_materials(&materials);

    let delta_h_mol = 2_257_000.0 * 0.018_015_28;
    for p_pa in [
        500.0f32,
        50_662.5,
        101_325.0,
        202_650.0,
        500_000.0,
        1_000_000.0,
    ] {
        let exact = exact_clausius_clapeyron_k(373.15, 273.15, delta_h_mol, f64::from(p_pa));
        let lut = f64::from(table.boiling_point_k(water, p_pa));
        assert!(
            (lut - exact).abs() < 0.05,
            "Clausius-Clapeyron LUT error at {p_pa} Pa: lut={lut}, exact={exact}"
        );
    }

    let t_half_atm = table.boiling_point_k(water, 50_662.5);
    let t_one_atm = table.boiling_point_k(water, 101_325.0);
    let t_two_atm = table.boiling_point_k(water, 202_650.0);
    assert!(t_half_atm < t_one_atm);
    assert!(t_one_atm < t_two_atm);
    assert!((t_one_atm - 373.15).abs() < 0.05);
}

#[test]
#[allow(clippy::too_many_lines)]
fn sealed_solid_liquid_gas_liquid_solid_cycle_conserves_mass_and_energy_within_1e6() {
    let materials = si_materials();
    let subject = materials.id_of("fast_phase").expect("fast_phase");
    let iron = materials.id_of("iron").expect("iron");
    let cc_table = ClausiusClapeyronTable::from_materials(&materials);

    let coord = ChunkCoord { x: 0, y: 0, z: 0 };
    let sample_pos = WorldPos { x: 8, y: 8, z: 8 };
    let sample_local = sample_pos.to_chunk_and_local().1;

    let mut world = VoxelWorld::new();
    let _ = world.set_voxel(
        sample_pos,
        Voxel::new(subject, 0, 0, 250.0, STANDARD_ATMOSPHERE_PASCAL),
    );
    // Surround the sample with 6 high-heat-capacity iron blocks (6 * 3.53 MJ/K = 21.2 MJ/K)
    // inside a strictly sealed adiabatic domain so > 300 MJ is available to drive full boiling.
    let reservoir_positions = [
        WorldPos { x: 9, y: 8, z: 8 },
        WorldPos { x: 7, y: 8, z: 8 },
        WorldPos { x: 8, y: 9, z: 8 },
        WorldPos { x: 8, y: 7, z: 8 },
        WorldPos { x: 8, y: 8, z: 9 },
        WorldPos { x: 8, y: 8, z: 7 },
    ];
    for pos in reservoir_positions {
        let _ = world.set_voxel(pos, Voxel::solid(iron).with_temperature_kelvin(1600.0));
    }

    let mut state = ThermalState::new();
    let e_init_heat = total_thermal_and_latent_energy_j(&world, &state, &[coord], &materials);
    let m_init = total_mass_kg(&world, &state, &[coord], &materials);

    let mut saw_melting_plateau = false;
    let mut saw_liquid = false;
    let mut saw_gas = false;

    let cfg = ThermalStepConfig {
        dt_seconds: 50.0,
        radiation_enabled: false,
        gravity: GravityField::Microgravity,
        ..ThermalStepConfig::default()
    };

    for tick in 0..120u64 {
        let _ = step_thermal_with_state(
            &mut world,
            &mut state,
            &[coord],
            &materials,
            ThermalStepConfig { tick, ..cfg },
        );
        let _ =
            step_phase_change_with_state(&mut world, &mut state, &[coord], &materials, &cc_table);

        let v = world.get_voxel(sample_pos);
        let (phase, _) = effective_voxel_phase(&v, &state, coord, sample_local, &materials);
        let chunk_latent = world
            .get_chunk(coord)
            .map_or(0.0, |c| c.latent_heat_j(sample_local));
        if phase == VoxelPhase::Solid && chunk_latent > 0.0 {
            saw_melting_plateau = true;
        }
        if phase == VoxelPhase::Liquid {
            saw_liquid = true;
        }
        if phase == VoxelPhase::Gas {
            saw_gas = true;
        }

        let e_now = total_thermal_and_latent_energy_j(&world, &state, &[coord], &materials);
        let m_now = total_mass_kg(&world, &state, &[coord], &materials);
        assert!(
            (e_now - e_init_heat).abs() / e_init_heat < 1e-6,
            "heating tick {tick} violated energy conservation: init={e_init_heat}, now={e_now}"
        );
        assert!(
            (m_now - m_init).abs() / m_init < 1e-12,
            "heating tick {tick} violated mass conservation: init={m_init}, now={m_now}"
        );

        if saw_gas {
            break;
        }
    }

    assert!(
        saw_melting_plateau || saw_liquid,
        "expected melting transition"
    );
    assert!(saw_liquid, "sample should pass through Liquid phase");
    assert!(saw_gas, "sample should boil into Gas phase");

    // Now swap the reservoir temperature to cryogenic 50 K and verify Gas -> Liquid -> Solid conservation.
    for pos in reservoir_positions {
        let mut rv = world.get_voxel(pos);
        rv.set_temperature_kelvin(50.0);
        let _ = world.set_voxel(pos, rv);
        state.set_sub_kelvin_energy_j(coord, pos.to_chunk_and_local().1, 0.0);
    }
    let e_init_cool = total_thermal_and_latent_energy_j(&world, &state, &[coord], &materials);
    let mut saw_condensed = false;
    let mut saw_frozen = false;

    for tick in 200..360u64 {
        let _ = step_thermal_with_state(
            &mut world,
            &mut state,
            &[coord],
            &materials,
            ThermalStepConfig { tick, ..cfg },
        );
        let _ =
            step_phase_change_with_state(&mut world, &mut state, &[coord], &materials, &cc_table);

        let v = world.get_voxel(sample_pos);
        let (phase, _) = effective_voxel_phase(&v, &state, coord, sample_local, &materials);
        if phase == VoxelPhase::Liquid {
            saw_condensed = true;
        }
        if phase == VoxelPhase::Solid {
            saw_frozen = true;
        }

        let e_now = total_thermal_and_latent_energy_j(&world, &state, &[coord], &materials);
        let m_now = total_mass_kg(&world, &state, &[coord], &materials);
        assert!(
            (e_now - e_init_cool).abs() / e_init_cool < 1e-6,
            "cooling tick {tick} violated energy conservation: init={e_init_cool}, now={e_now}"
        );
        assert!(
            (m_now - m_init).abs() / m_init < 1e-12,
            "cooling tick {tick} violated mass conservation: init={m_init}, now={m_now}"
        );

        if saw_frozen {
            break;
        }
    }

    assert!(saw_condensed || saw_frozen, "gas should condense");
    assert!(saw_frozen, "liquid should freeze back to solid");
    assert_eq!(world.get_voxel(sample_pos).material, subject);
    assert_eq!(world.get_voxel(sample_pos).fluid_level, 0);
}

#[test]
fn partial_melt_reversal_conserves_energy_without_phase_hysteresis() {
    let materials = si_materials();
    let water = materials.id_of("water").expect("water");
    let cc_table = ClausiusClapeyronTable::from_materials(&materials);
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };
    let pos = WorldPos { x: 2, y: 2, z: 2 };
    let local = pos.to_chunk_and_local().1;

    let mut world = VoxelWorld::new();
    // Solid water at 300 K (only ~112 MJ above 273.15 K, less than 334 MJ fusion heat).
    let _ = world.set_voxel(pos, Voxel::solid(water).with_temperature_kelvin(300.0));
    let mut state = ThermalState::new();
    let e0 = total_thermal_and_latent_energy_j(&world, &state, &[coord], &materials);

    let _ = step_phase_change_with_state(&mut world, &mut state, &[coord], &materials, &cc_table);
    assert_eq!(world.get_voxel(pos).material, water);
    assert!(
        world
            .get_chunk(coord)
            .expect("chunk exists")
            .latent_heat_j(local)
            > 0.0
    );
    let e1 = total_thermal_and_latent_energy_j(&world, &state, &[coord], &materials);
    assert!((e1 - e0).abs() / e0 < 1e-6);

    // Extract 200 MJ of sensible energy (cooling past melting point back to pure solid).
    let prev_sub = state.sub_kelvin_energy_j(coord, local);
    state.set_sub_kelvin_energy_j(coord, local, prev_sub - 200_000_000.0);
    let e_before_cool = total_thermal_and_latent_energy_j(&world, &state, &[coord], &materials);

    let _ = step_phase_change_with_state(&mut world, &mut state, &[coord], &materials, &cc_table);
    assert_eq!(world.get_voxel(pos).material, water);
    assert_eq!(
        world
            .get_chunk(coord)
            .expect("chunk exists")
            .latent_heat_j(local),
        0.0
    );
    let e_after_cool = total_thermal_and_latent_energy_j(&world, &state, &[coord], &materials);
    assert!((e_after_cool - e_before_cool).abs() / e_before_cool < 1e-6);
}

#[test]
fn partial_phase_change_latent_heat_persists_on_chunk_data_across_state_reset() {
    let materials = si_materials();
    let water = materials.id_of("water").expect("water");
    let cc_table = ClausiusClapeyronTable::from_materials(&materials);
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };
    let pos = WorldPos { x: 3, y: 3, z: 3 };
    let local = pos.to_chunk_and_local().1;

    let mut world = VoxelWorld::new();
    // Solid water at 320 K and 1 atm: excess above 273.15 K is ~196 MJ (< 334 MJ fusion heat).
    let _ = world.set_voxel(
        pos,
        Voxel::new(water, 0, 0, 320.0, STANDARD_ATMOSPHERE_PASCAL),
    );
    world.clear_storage_dirty();

    let mut state = ThermalState::new();
    let e0 = total_thermal_and_latent_energy_j(&world, &state, &[coord], &materials);
    let _ = step_phase_change_with_state(&mut world, &mut state, &[coord], &materials, &cc_table);

    let persisted_latent = world
        .get_chunk(coord)
        .expect("chunk exists")
        .latent_heat_j(local);
    assert!(persisted_latent > 150_000_000.0);
    assert!(
        world.is_storage_dirty(coord),
        "updating ChunkData::latent_heat_j must mark chunk storage-dirty"
    );

    // Simulate chunk eviction/reload dropping runtime ThermalState while preserving ChunkData.
    let reloaded_chunk = world.get_chunk(coord).expect("chunk exists").clone();
    let mut reloaded_world = VoxelWorld::new();
    let _ = reloaded_world.insert_chunk(reloaded_chunk);
    let mut fresh_state = ThermalState::new();
    let e_reloaded =
        total_thermal_and_latent_energy_j(&reloaded_world, &fresh_state, &[coord], &materials);
    assert!((e_reloaded - e0).abs() / e0 < 1e-4);

    // Supply another +180 MJ of sensible energy; together with persisted ~196 MJ it completes melting.
    let mut v = reloaded_world.get_voxel(pos);
    v.set_temperature_kelvin(320.0);
    let _ = reloaded_world.set_voxel(pos, v);
    let e_before_finish =
        total_thermal_and_latent_energy_j(&reloaded_world, &fresh_state, &[coord], &materials);

    let report = step_phase_change_with_state(
        &mut reloaded_world,
        &mut fresh_state,
        &[coord],
        &materials,
        &cc_table,
    );
    assert_eq!(report.melted_voxels, 1);
    assert_eq!(fresh_state.take_melted(), [(pos, v)]);
    assert_eq!(reloaded_world.get_voxel(pos).material, 0);
    assert_eq!(reloaded_world.get_voxel(pos).fluid_type, water);
    assert_eq!(
        reloaded_world
            .get_chunk(coord)
            .expect("chunk exists")
            .latent_heat_j(local),
        0.0
    );
    let e_after_finish =
        total_thermal_and_latent_energy_j(&reloaded_world, &fresh_state, &[coord], &materials);
    assert!((e_after_finish - e_before_finish).abs() / e_before_finish < 1e-6);
}

#[test]
fn melting_solid_into_lower_density_liquid_overflows_and_conserves_mass() {
    let materials = si_materials();
    let dense = materials.id_of("dense_solid").expect("dense_solid");
    let water = materials.id_of("water").expect("water");
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };
    let origin = WorldPos { x: 4, y: 4, z: 4 };
    let overflow_neighbor = WorldPos { x: 5, y: 4, z: 4 };

    let mut world = VoxelWorld::new();
    let _ = world.set_voxel(origin, Voxel::solid(dense).with_temperature_kelvin(310.0));
    let mut state = ThermalState::new();
    let mass_before = total_mass_kg(&world, &state, &[coord], &materials);

    let placed = melt_solid_with_overflow(&mut world, &mut state, origin, water, 310.0, &materials);
    let mass_after = total_mass_kg(&world, &state, &[coord], &materials);

    assert_eq!(world.get_voxel(origin).material, 0);
    assert_eq!(world.get_voxel(origin).fluid_type, water);
    assert_eq!(world.get_voxel(origin).fluid_level, u8::MAX);
    assert_eq!(world.get_voxel(overflow_neighbor).fluid_type, water);
    assert!(world.get_voxel(overflow_neighbor).fluid_level > 0);
    assert!((placed - mass_before).abs() < 1e-6);
    assert!((mass_after - mass_before).abs() / mass_before < 1e-12);
}

#[test]
fn phase_change_preserves_wide_u16_material_ids_without_u8_truncation() {
    // Build a 260-material SI registry so the high-ID solid exceeds u8::MAX (255).
    let mut toml = String::from(
        r#"
[materials.air]
id = 1
display_name_key = "material.air"
density = 1.225
phase_at_293k = "Gas"
melting_point = 60.0
boiling_point = 78.8
molar_mass = 0.02897
thermal_conductivity = 0.026
specific_heat = 1005.0
latent_heat_fusion = 25000.0
latent_heat_vaporization = 199000.0
viscosity = 0.0000181
emissivity = 0.0
hardness = 0.0
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.0
sound_absorption = [0.01, 0.01, 0.02]
sound_speed = 343.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [1.0, 1.0, 1.0], roughness = 1.0, metallic = 0.0, emission = 0.0, ior = 1.0003, opacity = 0.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }
"#,
    );
    for id in 2u16..=260 {
        use std::fmt::Write as _;
        let _ = write!(
            toml,
            r#"
[materials.alloy_{id}]
id = {id}
display_name_key = "material.alloy_{id}"
density = 1000.0
phase_at_293k = "Solid"
melting_point = 300.0
boiling_point = 2000.0
molar_mass = 0.05
thermal_conductivity = 10.0
specific_heat = 1000.0
latent_heat_fusion = 10000.0
latent_heat_vaporization = 500000.0
viscosity = 0.01
emissivity = 0.5
hardness = 2.0
tensile_strength = 1000000.0
compressive_strength = 1000000.0
slide_angle = 0.7
sound_absorption = [0.1, 0.1, 0.1]
sound_speed = 2000.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = {{ albedo = [0.5, 0.5, 0.5], roughness = 0.5, metallic = 0.5, emission = 0.0, ior = 1.5, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }}
"#
        );
    }

    let materials = MaterialRegistry::from_toml_str(&toml).expect("parse wide registry");
    let wide_id: MaterialId = 260;
    let cc_table = ClausiusClapeyronTable::from_materials(&materials);
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };
    let pos = WorldPos { x: 1, y: 1, z: 1 };

    let mut world = VoxelWorld::new();
    let _ = world.set_voxel(
        pos,
        Voxel::new(wide_id, 0, 0, 400.0, STANDARD_ATMOSPHERE_PASCAL),
    );
    let mut state = ThermalState::new();
    let report =
        step_phase_change_with_state(&mut world, &mut state, &[coord], &materials, &cc_table);
    assert_eq!(report.melted_voxels, 1);

    let melted = world.get_voxel(pos);
    assert_eq!(melted.material, 0);
    assert_eq!(melted.fluid_type, wide_id);
    assert_eq!(melted.fluid_level, u8::MAX);
}

#[test]
fn active_chunks_idle_sleep_and_boundary_flux_neighbour_waking() {
    let materials = si_materials();
    let stone = materials.id_of("stone").expect("stone");

    let c0 = ChunkCoord { x: 0, y: 0, z: 0 };
    let c1 = ChunkCoord { x: 1, y: 0, z: 0 };
    let mut world = VoxelWorld::new();
    let _ = world.set_voxel(
        WorldPos { x: 31, y: 4, z: 4 },
        Voxel::solid(stone).with_temperature_kelvin(600.0),
    );
    let _ = world.set_voxel(
        WorldPos { x: 32, y: 4, z: 4 },
        Voxel::solid(stone).with_temperature_kelvin(300.0),
    );

    let mut active = ActiveChunks::with_idle_sleep_ticks(2);
    active.activate(SimKind::Thermal, c0);
    assert!(!active.is_active(SimKind::Thermal, c1));

    let mut state = ThermalState::new();
    let active_list = active.sorted_morton(SimKind::Thermal);
    let report = step_thermal_with_state(
        &mut world,
        &mut state,
        &active_list,
        &materials,
        ThermalStepConfig {
            radiation_enabled: false,
            gravity: GravityField::Microgravity,
            ..ThermalStepConfig::default()
        },
    );

    // Heat crossed +X face of c0 -> wake c1 via boundary_flux_faces!
    for (&coord, &mask) in &report.boundary_flux_faces {
        active.wake_boundary_faces(SimKind::Thermal, coord, mask);
    }
    assert!(active.is_active(SimKind::Thermal, c1));

    // Equalize temperatures so chunks become idle and sleep after 2 ticks.
    let _ = world.set_voxel(
        WorldPos { x: 31, y: 4, z: 4 },
        Voxel::solid(stone).with_temperature_kelvin(300.0),
    );
    state.set_sub_kelvin_energy_j(c0, LocalPos::new(31, 4, 4), 0.0);
    state.set_sub_kelvin_energy_j(c1, LocalPos::new(0, 4, 4), 0.0);

    for tick in 1..=2 {
        let list = active.sorted_morton(SimKind::Thermal);
        let step_stats = step_thermal_with_state(
            &mut world,
            &mut state,
            &list,
            &materials,
            ThermalStepConfig {
                tick,
                radiation_enabled: false,
                gravity: GravityField::Microgravity,
                ..ThermalStepConfig::default()
            },
        );
        let _ = active.record_tick_results(SimKind::Thermal, &step_stats.changed_chunks);
    }

    assert!(!active.is_active(SimKind::Thermal, c0));
    assert!(!active.is_active(SimKind::Thermal, c1));
}

#[test]
fn deterministic_replay_identical_blake3_world_hash_across_1_4_and_16_threads() {
    let materials = si_materials();
    let stone = materials.id_of("stone").expect("stone");
    let iron = materials.id_of("iron").expect("iron");
    let water = materials.id_of("water").expect("water");
    let air = materials.id_of("air").expect("air");
    let fast = materials.id_of("fast_phase").expect("fast_phase");
    let cc_table = ClausiusClapeyronTable::from_materials(&materials);

    // 8 chunks spanning negative and positive coordinates (-1..=0)^3.
    let coords: Vec<ChunkCoord> = (-1..=0)
        .flat_map(|x| (-1..=0).flat_map(move |y| (-1..=0).map(move |z| ChunkCoord { x, y, z })))
        .collect();

    let run_replay = |threads: usize| -> [u8; 32] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("build rayon thread pool");

        let mut world = VoxelWorld::new();
        // Populate a cross-boundary cluster centered at (0, 0, 0) touching all 8 chunks.
        for x in -3i64..=2 {
            for y in -3i64..=2 {
                for z in -3i64..=2 {
                    let temp_off =
                        i16::try_from((x + 3) * 90 + (y + 3) * 35 + (z + 3) * 20).expect("small");
                    let temp = 260.0 + f32::from(temp_off);
                    let water_off = i16::try_from((3 - y) * 25).expect("small");
                    let voxel = match (x.rem_euclid(4), y.rem_euclid(2)) {
                        (0, _) => Voxel::solid(stone).with_temperature_kelvin(temp),
                        (1, _) => Voxel::solid(iron).with_temperature_kelvin(temp),
                        (2, 0) => Voxel::new(
                            0,
                            water,
                            u8::MAX,
                            290.0 + f32::from(water_off),
                            STANDARD_ATMOSPHERE_PASCAL,
                        ),
                        (2, _) => Voxel::new(fast, 0, 0, temp, STANDARD_ATMOSPHERE_PASCAL),
                        _ => Voxel::new(0, air, 128, 295.0, STANDARD_ATMOSPHERE_PASCAL),
                    };
                    let _ = world.set_voxel(WorldPos { x, y, z }, voxel);
                }
            }
        }

        let planet_center = WorldPos {
            x: 0,
            y: -5000,
            z: 0,
        };
        let mass_kg = 9.81 * 5000.0 * 5000.0 / GRAVITATIONAL_CONSTANT;
        let gravity = GravityField::Planetary {
            center: planet_center,
            mass_kg,
        };

        let mut state = ThermalState::new();
        pool.install(|| {
            for tick in 0..12u64 {
                let _ = step_thermal_with_state(
                    &mut world,
                    &mut state,
                    &coords,
                    &materials,
                    ThermalStepConfig {
                        dt_seconds: 0.05,
                        convection_threshold_kelvin: 5.0,
                        ambient_temperature_k: 2.725,
                        radiation_enabled: true,
                        gravity,
                        world_seed: 0xC051_0519,
                        tick,
                    },
                );
                let _ = step_phase_change_with_state(
                    &mut world, &mut state, &coords, &materials, &cc_table,
                );
            }
        });

        blake3_world_digest(&world, &state, &coords)
    };

    let digest_1 = run_replay(1);
    let digest_4 = run_replay(4);
    let digest_16 = run_replay(16);

    assert_eq!(digest_1, digest_4, "1-thread vs 4-thread blake3 mismatch");
    assert_eq!(digest_4, digest_16, "4-thread vs 16-thread blake3 mismatch");
}

proptest! {
    #[test]
    fn sealed_two_material_pair_conserves_energy_and_reduces_gradient(
        left_k in 200u16..1400,
        right_k in 200u16..1400,
    ) {
        let materials = si_materials();
        let stone = materials.id_of("stone").expect("stone");
        let iron = materials.id_of("iron").expect("iron");
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let p_left = WorldPos { x: 10, y: 10, z: 10 };
        let p_right = WorldPos { x: 11, y: 10, z: 10 };

        let mut world = VoxelWorld::new();
        let _ = world.set_voxel(
            p_left,
            Voxel::solid(stone).with_temperature_kelvin(f32::from(left_k)),
        );
        let _ = world.set_voxel(
            p_right,
            Voxel::solid(iron).with_temperature_kelvin(f32::from(right_k)),
        );

        let mut state = ThermalState::new();
        let e_before = total_thermal_and_latent_energy_j(&world, &state, &[coord], &materials);
        let diff_before = (f64::from(left_k) - f64::from(right_k)).abs();

        let _ = step_thermal_with_state(
            &mut world,
            &mut state,
            &[coord],
            &materials,
            ThermalStepConfig {
                dt_seconds: 1.0,
                radiation_enabled: false,
                gravity: GravityField::Microgravity,
                ..ThermalStepConfig::default()
            },
        );

        let e_after = total_thermal_and_latent_energy_j(&world, &state, &[coord], &materials);
        let t_left = voxel_exact_temperature_k(
            &world.get_voxel(p_left),
            &state,
            coord,
            p_left.to_chunk_and_local().1,
            &materials,
        );
        let t_right = voxel_exact_temperature_k(
            &world.get_voxel(p_right),
            &state,
            coord,
            p_right.to_chunk_and_local().1,
            &materials,
        );
        let diff_after = (t_left - t_right).abs();

        prop_assert!((e_after - e_before).abs() / e_before.max(1.0) < 1e-9);
        prop_assert!(diff_after <= diff_before + 1e-9);
    }
}
