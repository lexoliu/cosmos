//! Conservation, stoichiometry, radial gravity, 20-tick CPU weather, and cross-thread
//! `blake3` determinism integration tests for issue #20 subsystems (`fluid`, `granular`,
//! `burning`, `chemistry`, and `weather`).

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::reaction::{Reaction, ReactionRegistry};
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_simulate::{
    BurningState, BurningStepConfig, CO2_MOLAR_MASS_KG_PER_MOL,
    DEFAULT_WEATHER_UPDATE_INTERVAL_TICKS, FluidStepConfig, GRAVITATIONAL_CONSTANT,
    GranularStepConfig, GravityField, OXYGEN_MOLAR_MASS_KG_PER_MOL, PrecipitationKind,
    WeatherPlanetParams, WeatherState, WeatherStepConfig, fluid_transfer_rate,
    ideal_gas_pressure_pa, sort_chunks_morton, step_burning_with_state,
    step_chemistry_with_materials, step_fluid, step_granular_with_config, step_weather_world,
};
use cosmos_voxel::VoxelWorld;
use glam::Vec3;

/// Strict SI material registry covering all #20 test scenarios (fluids, gases,
/// granular solids, combustion reactants/products, and precipitation species).
fn si_world_materials() -> MaterialRegistry {
    const SI_TOML: &str = r#"
[materials.air]
id = 1
density = 1.225
phase_at_293k = "Gas"
melting_point = 60.0
boiling_point = 78.8
thermal_conductivity = 0.026
specific_heat = 1005.0
latent_heat_fusion = 25000.0
latent_heat_vaporization = 199000.0
viscosity = 0.0000181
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

[materials.stone]
id = 2
density = 2500.0
phase_at_293k = "Solid"
melting_point = 1500.0
boiling_point = 3000.0
thermal_conductivity = 2.5
specific_heat = 800.0
latent_heat_fusion = 400000.0
latent_heat_vaporization = 5000000.0
viscosity = 100.0
hardness = 3.0
tensile_strength = 5000000.0
compressive_strength = 100000000.0
slide_angle = 1.57
sound_absorption = [0.1, 0.1, 0.1]
sound_speed = 3000.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.5, 0.5, 0.5], roughness = 0.9, metallic = 0.0, emission = 0.0, ior = 1.5, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.water]
id = 3
density = 1000.0
phase_at_293k = "Liquid"
melting_point = 273.15
boiling_point = 373.15
thermal_conductivity = 0.6
specific_heat = 4184.0
latent_heat_fusion = 334000.0
latent_heat_vaporization = 2257000.0
viscosity = 0.001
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

[materials.oil]
id = 4
density = 800.0
phase_at_293k = "Liquid"
melting_point = 240.0
boiling_point = 550.0
thermal_conductivity = 0.15
specific_heat = 2000.0
latent_heat_fusion = 150000.0
latent_heat_vaporization = 250000.0
viscosity = 0.05
hardness = 0.0
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.0
sound_absorption = [0.05, 0.04, 0.03]
sound_speed = 1300.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.12, 0.09, 0.05], roughness = 0.08, metallic = 0.0, emission = 0.0, ior = 1.47, opacity = 0.85, absorption = [0.2, 0.2, 0.2], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.lava]
id = 5
density = 2600.0
phase_at_293k = "Liquid"
melting_point = 1200.0
boiling_point = 2800.0
thermal_conductivity = 1.2
specific_heat = 1100.0
latent_heat_fusion = 400000.0
latent_heat_vaporization = 4000000.0
viscosity = 260.0
hardness = 0.0
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.0
sound_absorption = [0.1, 0.1, 0.1]
sound_speed = 1800.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.9, 0.25, 0.04], roughness = 0.3, metallic = 0.0, emission = 8.0, ior = 1.5, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.wood]
id = 6
density = 700.0
phase_at_293k = "Solid"
melting_point = 873.0
boiling_point = 1200.0
ignition_point = 520.0
thermal_conductivity = 0.12
specific_heat = 1700.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
hardness = 0.35
tensile_strength = 40000000.0
compressive_strength = 50000000.0
slide_angle = 0.785
sound_absorption = [0.35, 0.28, 0.2]
sound_speed = 3300.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.42, 0.27, 0.14], roughness = 0.92, metallic = 0.0, emission = 0.0, ior = 1.45, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.sand]
id = 7
density = 1600.0
phase_at_293k = "Solid"
melting_point = 1700.0
boiling_point = 2900.0
thermal_conductivity = 0.3
specific_heat = 830.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
hardness = 0.2
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.55
sound_absorption = [0.3, 0.35, 0.4]
sound_speed = 900.0
granular = true
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.8, 0.72, 0.52], roughness = 0.95, metallic = 0.0, emission = 0.0, ior = 1.5, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.gravel]
id = 8
density = 1800.0
phase_at_293k = "Solid"
melting_point = 1700.0
boiling_point = 2900.0
thermal_conductivity = 0.4
specific_heat = 840.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
hardness = 0.3
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.65
sound_absorption = [0.25, 0.3, 0.35]
sound_speed = 1100.0
granular = true
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.45, 0.44, 0.42], roughness = 0.95, metallic = 0.0, emission = 0.0, ior = 1.5, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.oxygen]
id = 9
density = 1.331
phase_at_293k = "Gas"
melting_point = 54.0
boiling_point = 90.0
thermal_conductivity = 0.026
specific_heat = 918.0
latent_heat_fusion = 13800.0
latent_heat_vaporization = 213000.0
viscosity = 0.0000204
hardness = 0.0
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.0
sound_absorption = [0.01, 0.01, 0.01]
sound_speed = 326.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [1.0, 1.0, 1.0], roughness = 1.0, metallic = 0.0, emission = 0.0, ior = 1.0003, opacity = 0.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.carbon_dioxide]
id = 10
density = 1.836
phase_at_293k = "Gas"
melting_point = 194.7
boiling_point = 194.7
thermal_conductivity = 0.016
specific_heat = 844.0
latent_heat_fusion = 184000.0
latent_heat_vaporization = 571000.0
viscosity = 0.0000148
hardness = 0.0
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.0
sound_absorption = [0.02, 0.02, 0.03]
sound_speed = 267.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.9, 0.9, 0.9], roughness = 1.0, metallic = 0.0, emission = 0.0, ior = 1.0004, opacity = 0.0, absorption = [0.05, 0.05, 0.08], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.ash]
id = 11
density = 350.0
phase_at_293k = "Solid"
melting_point = 1500.0
boiling_point = 2800.0
thermal_conductivity = 0.1
specific_heat = 800.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
hardness = 0.1
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.55
sound_absorption = [0.4, 0.4, 0.4]
sound_speed = 600.0
granular = true
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.35, 0.35, 0.35], roughness = 0.95, metallic = 0.0, emission = 0.0, ior = 1.4, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.snow]
id = 12
density = 300.0
phase_at_293k = "Solid"
melting_point = 273.15
boiling_point = 373.15
thermal_conductivity = 0.2
specific_heat = 2090.0
latent_heat_fusion = 334000.0
latent_heat_vaporization = 2257000.0
viscosity = 0.0
hardness = 0.1
tensile_strength = 0.0
compressive_strength = 0.0
slide_angle = 0.65
sound_absorption = [0.6, 0.7, 0.8]
sound_speed = 500.0
granular = true
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.95, 0.97, 1.0], roughness = 0.8, metallic = 0.0, emission = 0.0, ior = 1.31, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.4, subsurface_color = [0.8, 0.9, 1.0], _padding = 0.0 }

[materials.ice]
id = 13
density = 917.0
phase_at_293k = "Solid"
melting_point = 273.15
boiling_point = 373.15
thermal_conductivity = 2.22
specific_heat = 2090.0
latent_heat_fusion = 334000.0
latent_heat_vaporization = 2257000.0
viscosity = 0.0
hardness = 1.5
tensile_strength = 1000000.0
compressive_strength = 5000000.0
slide_angle = 1.57
sound_absorption = [0.05, 0.05, 0.05]
sound_speed = 3800.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.85, 0.93, 1.0], roughness = 0.08, metallic = 0.0, emission = 0.0, ior = 1.31, opacity = 0.65, absorption = [0.02, 0.01, 0.005], subsurface = 0.35, subsurface_color = [0.6, 0.85, 1.0], _padding = 0.0 }

[materials.tinder]
id = 14
density = 1.0
phase_at_293k = "Solid"
melting_point = 873.0
boiling_point = 1200.0
ignition_point = 500.0
thermal_conductivity = 0.12
specific_heat = 1700.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
hardness = 0.2
tensile_strength = 1000000.0
compressive_strength = 1000000.0
slide_angle = 0.785
sound_absorption = [0.3, 0.3, 0.3]
sound_speed = 2000.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.45, 0.3, 0.15], roughness = 0.9, metallic = 0.0, emission = 0.0, ior = 1.4, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.light_reagent]
id = 15
density = 100.0
phase_at_293k = "Solid"
melting_point = 2000.0
boiling_point = 3500.0
thermal_conductivity = 1.0
specific_heat = 500.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
hardness = 1.0
tensile_strength = 1000000.0
compressive_strength = 1000000.0
slide_angle = 1.57
sound_absorption = [0.1, 0.1, 0.1]
sound_speed = 2000.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.7, 0.7, 0.7], roughness = 0.5, metallic = 0.0, emission = 0.0, ior = 1.5, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.heavy_reagent]
id = 16
density = 400.0
phase_at_293k = "Solid"
melting_point = 2000.0
boiling_point = 3500.0
thermal_conductivity = 1.0
specific_heat = 500.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
hardness = 1.0
tensile_strength = 1000000.0
compressive_strength = 1000000.0
slide_angle = 1.57
sound_absorption = [0.1, 0.1, 0.1]
sound_speed = 2000.0
granular = false
signal = "None"
is_soil = false
is_farmland = false
optical = { albedo = [0.3, 0.3, 0.3], roughness = 0.5, metallic = 0.0, emission = 0.0, ior = 1.5, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }
"#;
    MaterialRegistry::from_toml_str(SI_TOML).expect("parse SI test materials")
}

/// Computes a portable `blake3` digest over all chunks in `world` in strict Morton order.
fn world_blake3_digest(world: &VoxelWorld) -> [u8; 32] {
    let coords: Vec<ChunkCoord> = world.iter_chunks().map(|(&c, _)| c).collect();
    let sorted = sort_chunks_morton(&coords);
    let mut hasher = blake3::Hasher::new();
    for coord in sorted {
        hasher.update(&coord.x.to_le_bytes());
        hasher.update(&coord.y.to_le_bytes());
        hasher.update(&coord.z.to_le_bytes());
        let chunk = world.get_chunk(coord).expect("chunk present");
        for idx in 0..CHUNK_VOLUME {
            let v = chunk.get(LocalPos::from_index(idx));
            hasher.update(&v.material.to_le_bytes());
            hasher.update(&[v.fluid_type, v.fluid_level]);
            hasher.update(&v.temperature.to_le_bytes());
            hasher.update(&v.pressure.to_le_bytes());
        }
    }
    *hasher.finalize().as_bytes()
}

fn total_fluid_levels(world: &VoxelWorld, species: MaterialId) -> u64 {
    let mut sum = 0u64;
    for (_, chunk) in world.iter_chunks() {
        for idx in 0..CHUNK_VOLUME {
            let v = chunk.get(LocalPos::from_index(idx));
            if v.material == 0 && u16::from(v.fluid_type) == species {
                sum += u64::from(v.fluid_level);
            }
        }
    }
    sum
}

fn total_solid_count(world: &VoxelWorld, mat: MaterialId) -> usize {
    let mut count = 0usize;
    for (_, chunk) in world.iter_chunks() {
        for idx in 0..CHUNK_VOLUME {
            if chunk.get(LocalPos::from_index(idx)).material == mat {
                count += 1;
            }
        }
    }
    count
}

fn planetary_gravity(radius_m: f64) -> GravityField {
    // Surface gravity 9.81 m/s² at `radius_m` from origin.
    let mass_kg = 9.81 * radius_m * radius_m / GRAVITATIONAL_CONSTANT;
    GravityField::Planetary {
        center: WorldPos { x: 0, y: 0, z: 0 },
        mass_kg,
    }
}

fn run_on_pool<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("build rayon thread pool");
    pool.install(f)
}

#[test]
fn radial_fluid_flows_inward_and_conserves_mass_across_all_six_hemispheres() {
    let materials = si_world_materials();
    let stone = materials.id_of("stone").expect("stone");
    let water = materials.id_of("water").expect("water");
    let radius: i64 = 500;
    let gravity = planetary_gravity(radius as f64);

    for dir in Direction::all() {
        let (dx, dy, dz) = dir.offset();
        // Build a sealed 3x3x3-interior (5x5x5 outer shell) stone box centred at `dir * radius`.
        let center = WorldPos {
            x: i64::from(dx) * radius,
            y: i64::from(dy) * radius,
            z: i64::from(dz) * radius,
        };
        let mut world = VoxelWorld::new();
        let mut active_set = rustc_hash::FxHashSet::default();

        for ox in -2..=2_i64 {
            for oy in -2..=2_i64 {
                for oz in -2..=2_i64 {
                    let pos = WorldPos {
                        x: center.x + ox,
                        y: center.y + oy,
                        z: center.z + oz,
                    };
                    active_set.insert(pos.to_chunk_and_local().0);
                    let is_wall = ox.abs() == 2 || oy.abs() == 2 || oz.abs() == 2;
                    if is_wall {
                        let _ = world.set_voxel(
                            pos,
                            Voxel {
                                material: stone,
                                ..Voxel::VACUUM
                            },
                        );
                    }
                }
            }
        }

        // Place water at the radially outermost interior cell (`center + dir`).
        let outer_pos = WorldPos {
            x: center.x + i64::from(dx),
            y: center.y + i64::from(dy),
            z: center.z + i64::from(dz),
        };
        let inner_pos = WorldPos {
            x: center.x - i64::from(dx),
            y: center.y - i64::from(dy),
            z: center.z - i64::from(dz),
        };
        let _ = world.set_voxel(
            outer_pos,
            Voxel {
                material: 0,
                fluid_type: water as u8,
                fluid_level: 240,
                temperature: 293,
                pressure: 0,
            },
        );

        let active: Vec<ChunkCoord> = active_set.into_iter().collect();
        let config = FluidStepConfig {
            gravity,
            world_seed: 77,
            ..FluidStepConfig::default()
        };

        let before_total = total_fluid_levels(&world, water);
        assert_eq!(before_total, 240);

        for tick in 1..=40 {
            let _ = step_fluid(&mut world, &active, &materials, config, tick);
            assert_eq!(
                total_fluid_levels(&world, water),
                before_total,
                "mass drift in hemisphere {dir:?} on tick {tick}"
            );
        }

        // Water must have moved radially inward toward `inner_pos`, leaving `outer_pos` depleted.
        assert!(
            world.get_voxel(inner_pos).fluid_level > world.get_voxel(outer_pos).fluid_level,
            "expected inward flow in hemisphere {dir:?}: inner={} outer={}",
            world.get_voxel(inner_pos).fluid_level,
            world.get_voxel(outer_pos).fluid_level
        );
    }
}

#[test]
fn lateral_fluid_splitting_has_zero_cartesian_axis_bias() {
    let materials = si_world_materials();
    let stone = materials.id_of("stone").expect("stone");
    let water = materials.id_of("water").expect("water");
    let mut world = VoxelWorld::new();
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };

    // Flat 5x5 floor at y = 4.
    for x in 10..=14 {
        for z in 10..=14 {
            let _ = world.set_voxel(
                WorldPos { x, y: 4, z },
                Voxel {
                    material: stone,
                    ..Voxel::VACUUM
                },
            );
        }
    }
    let origin = WorldPos { x: 12, y: 5, z: 12 };
    let _ = world.set_voxel(
        origin,
        Voxel {
            material: 0,
            fluid_type: water as u8,
            fluid_level: 255,
            temperature: 293,
            pressure: 0,
        },
    );

    let _ = step_fluid(
        &mut world,
        &[coord],
        &materials,
        FluidStepConfig::default(),
        1,
    );

    let px = world.get_voxel(WorldPos { x: 13, y: 5, z: 12 }).fluid_level;
    let nx = world.get_voxel(WorldPos { x: 11, y: 5, z: 12 }).fluid_level;
    let pz = world.get_voxel(WorldPos { x: 12, y: 5, z: 13 }).fluid_level;
    let nz = world.get_voxel(WorldPos { x: 12, y: 5, z: 11 }).fluid_level;
    assert!(px > 0, "expected lateral spread");
    assert_eq!(px, nx, "X axis asymmetry");
    assert_eq!(px, pz, "X vs Z axis bias");
    assert_eq!(pz, nz, "Z axis asymmetry");
    assert_eq!(total_fluid_levels(&world, water), 255);
}

#[test]
fn fluid_density_sorting_swaps_immiscible_fluids_but_never_overwrites_solids() {
    let materials = si_world_materials();
    let stone = materials.id_of("stone").expect("stone");
    let water = materials.id_of("water").expect("water");
    let oil = materials.id_of("oil").expect("oil");
    let wood = materials.id_of("wood").expect("wood");
    let lava = materials.id_of("lava").expect("lava");

    let mut world = VoxelWorld::new();
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };

    // Column A (x=5, z=5): stone floor at y=1, lighter oil at y=2, denser water at y=3.
    let _ = world.set_voxel(
        WorldPos { x: 5, y: 1, z: 5 },
        Voxel {
            material: stone,
            ..Voxel::VACUUM
        },
    );
    let _ = world.set_voxel(
        WorldPos { x: 5, y: 2, z: 5 },
        Voxel {
            material: 0,
            fluid_type: oil as u8,
            fluid_level: 200,
            temperature: 293,
            pressure: 0,
        },
    );
    let _ = world.set_voxel(
        WorldPos { x: 5, y: 3, z: 5 },
        Voxel {
            material: 0,
            fluid_type: water as u8,
            fluid_level: 220,
            temperature: 293,
            pressure: 0,
        },
    );

    // Column B (x=10, z=10): lighter structural wood (rho=700) at y=2, denser water (rho=1000) at y=3.
    // Walls enclose y=3 so water stays on top of wood.
    for (wx, wz) in [(9, 10), (11, 10), (10, 9), (10, 11)] {
        let _ = world.set_voxel(
            WorldPos { x: wx, y: 3, z: wz },
            Voxel {
                material: stone,
                ..Voxel::VACUUM
            },
        );
    }
    let _ = world.set_voxel(
        WorldPos { x: 10, y: 2, z: 10 },
        Voxel {
            material: wood,
            ..Voxel::VACUUM
        },
    );
    let _ = world.set_voxel(
        WorldPos { x: 10, y: 3, z: 10 },
        Voxel {
            material: 0,
            fluid_type: water as u8,
            fluid_level: 200,
            temperature: 293,
            pressure: 0,
        },
    );

    // Enclose column A laterally so fluid stays in the column.
    for y in 2..=3 {
        for (wx, wz) in [(4, 5), (6, 5), (5, 4), (5, 6)] {
            let _ = world.set_voxel(
                WorldPos { x: wx, y, z: wz },
                Voxel {
                    material: stone,
                    ..Voxel::VACUUM
                },
            );
        }
    }

    let stats = step_fluid(
        &mut world,
        &[coord],
        &materials,
        FluidStepConfig::default(),
        1,
    );
    assert_eq!(stats.density_swaps, 1);

    // Column A: water sunk to y=2, oil rose to y=3, exact mass conserved!
    let lower = world.get_voxel(WorldPos { x: 5, y: 2, z: 5 });
    let upper = world.get_voxel(WorldPos { x: 5, y: 3, z: 5 });
    assert_eq!(u16::from(lower.fluid_type), water);
    assert_eq!(lower.fluid_level, 220);
    assert_eq!(u16::from(upper.fluid_type), oil);
    assert_eq!(upper.fluid_level, 200);

    // Column B: solid wood untouched despite lower density than water!
    assert_eq!(
        world.get_voxel(WorldPos { x: 10, y: 2, z: 10 }).material,
        wood
    );
    assert_eq!(
        u16::from(world.get_voxel(WorldPos { x: 10, y: 3, z: 10 }).fluid_type),
        water
    );
    assert_eq!(
        world.get_voxel(WorldPos { x: 10, y: 3, z: 10 }).fluid_level,
        200
    );

    // Kinematic viscosity contrast: water flows orders of magnitude faster than lava.
    let water_rate = fluid_transfer_rate(
        materials[water].viscosity,
        materials[water].density,
        9.81,
        0.05,
    );
    let lava_rate = fluid_transfer_rate(
        materials[lava].viscosity,
        materials[lava].density,
        9.81,
        0.05,
    );
    assert!(water_rate > lava_rate * 200.0);
}

#[test]
fn sealed_room_ideal_gas_pressure_proportional_to_temperature_and_depressurizes_on_breach() {
    let materials = si_world_materials();
    let stone = materials.id_of("stone").expect("stone");
    let air = materials.id_of("air").expect("air");
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };

    let mut world = VoxelWorld::new();
    // 3x3x3 stone box with a single interior air cell at (8, 8, 8).
    let room_pos = WorldPos { x: 8, y: 8, z: 8 };
    for dx in -1..=1_i64 {
        for dy in -1..=1_i64 {
            for dz in -1..=1_i64 {
                if dx == 0 && dy == 0 && dz == 0 {
                    continue;
                }
                let _ = world.set_voxel(
                    WorldPos {
                        x: room_pos.x + dx,
                        y: room_pos.y + dy,
                        z: room_pos.z + dz,
                    },
                    Voxel {
                        material: stone,
                        ..Voxel::VACUUM
                    },
                );
            }
        }
    }

    let _ = world.set_voxel(
        room_pos,
        Voxel {
            material: 0,
            fluid_type: air as u8,
            fluid_level: 128,
            temperature: 300,
            pressure: 0,
        },
    );

    let _ = step_fluid(
        &mut world,
        &[coord],
        &materials,
        FluidStepConfig::default(),
        1,
    );
    let p_300 = f32::from(world.get_voxel(room_pos).pressure) * 16.0;
    let expected_300 = ideal_gas_pressure_pa(128, 1.225, 0.028_97, 300.0);
    assert!((p_300 - expected_300).abs() <= 16.0);

    // Heat sealed room to 600 K and 900 K -> P / T stays strictly constant!
    let mut cell = world.get_voxel(room_pos);
    cell.temperature = 600;
    let _ = world.set_voxel(room_pos, cell);
    let _ = step_fluid(
        &mut world,
        &[coord],
        &materials,
        FluidStepConfig::default(),
        2,
    );
    let p_600 = f32::from(world.get_voxel(room_pos).pressure) * 16.0;
    assert_eq!(world.get_voxel(room_pos).fluid_level, 128);
    assert!(
        ((p_600 / p_300) - 2.0).abs() < 0.002,
        "ratio={}",
        p_600 / p_300
    );

    let mut cell = world.get_voxel(room_pos);
    cell.temperature = 900;
    let _ = world.set_voxel(room_pos, cell);
    let _ = step_fluid(
        &mut world,
        &[coord],
        &materials,
        FluidStepConfig::default(),
        3,
    );
    let p_900 = f32::from(world.get_voxel(room_pos).pressure) * 16.0;
    assert_eq!(world.get_voxel(room_pos).fluid_level, 128);
    assert!(
        ((p_900 / p_300) - 3.0).abs() < 0.002,
        "ratio={}",
        p_900 / p_300
    );

    // Breach the +X wall into vacuum -> gas escapes down the pressure gradient, mass conserved!
    let breach_pos = WorldPos { x: 9, y: 8, z: 8 };
    let _ = world.set_voxel(breach_pos, Voxel::VACUUM);
    for tick in 4..=30 {
        let _ = step_fluid(
            &mut world,
            &[coord],
            &materials,
            FluidStepConfig::default(),
            tick,
        );
        assert_eq!(
            total_fluid_levels(&world, air),
            128,
            "gas mass must be conserved during depressurization"
        );
    }
    let p_after = f32::from(world.get_voxel(room_pos).pressure) * 16.0;
    assert!(
        p_after < p_900 * 0.25,
        "expected room to depressurize into vacuum: before={p_900}, after={p_after}"
    );
}

#[test]
fn vacuum_flame_extinction_and_stoichiometric_ash_co2_and_wind_bias() {
    let materials = si_world_materials();
    let oxygen = materials.id_of("oxygen").expect("oxygen");
    let co2 = materials.id_of("carbon_dioxide").expect("carbon_dioxide");
    let ash = materials.id_of("ash").expect("ash");
    let tinder = materials.id_of("tinder").expect("tinder");
    let wood = materials.id_of("wood").expect("wood");
    let stone = materials.id_of("stone").expect("stone");
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };

    // 1. Vacuum extinction: zero O2 -> flame extinguishes immediately without touching vacuum.
    {
        let mut world = VoxelWorld::new();
        let fuel_pos = WorldPos { x: 4, y: 4, z: 4 };
        let _ = world.set_voxel(
            fuel_pos,
            Voxel {
                material: wood,
                temperature: 800,
                ..Voxel::VACUUM
            },
        );
        let mut state = BurningState::new();
        let stats = step_burning_with_state(
            &mut world,
            &[coord],
            &materials,
            &mut state,
            None,
            BurningStepConfig::default(),
        );
        assert_eq!(stats.extinguished_voxels, 1);
        assert_eq!(stats.consumed_voxels, 0);
        assert_eq!(stats.o2_levels_consumed, 0);
        assert_eq!(world.get_voxel(fuel_pos).material, wood);
        for dir in Direction::all() {
            let (dx, dy, dz) = dir.offset();
            let n = world.get_voxel(WorldPos {
                x: 4 + i64::from(dx),
                y: 4 + i64::from(dy),
                z: 4 + i64::from(dz),
            });
            assert_eq!(n, Voxel::VACUUM);
        }
    }

    // 2. Stoichiometric combustion: consumes tinder & O2 -> emits CO2 (1 mol O2 = 1 mol CO2) & ash.
    {
        let mut world = VoxelWorld::new();
        let fuel_pos = WorldPos {
            x: 10,
            y: 10,
            z: 10,
        };
        let ox_pos = WorldPos {
            x: 11,
            y: 10,
            z: 10,
        };
        // Surround with stone except ox_pos and one CO2 vent at (9, 10, 10).
        for dir in Direction::all() {
            let (dx, dy, dz) = dir.offset();
            let n = WorldPos {
                x: 10 + i64::from(dx),
                y: 10 + i64::from(dy),
                z: 10 + i64::from(dz),
            };
            if n != ox_pos && n != (WorldPos { x: 9, y: 10, z: 10 }) {
                let _ = world.set_voxel(
                    n,
                    Voxel {
                        material: stone,
                        ..Voxel::VACUUM
                    },
                );
            }
        }
        let _ = world.set_voxel(
            fuel_pos,
            Voxel {
                material: tinder,
                temperature: 650,
                ..Voxel::VACUUM
            },
        );
        let p_o2 = ideal_gas_pressure_pa(128, materials[oxygen].density, 0.031_999, 293.0);
        let _ = world.set_voxel(
            ox_pos,
            Voxel {
                material: 0,
                fluid_type: oxygen as u8,
                fluid_level: 128,
                temperature: 293,
                pressure: (p_o2 / 16.0).round() as u16,
            },
        );

        let mut state = BurningState::new();
        let config = BurningStepConfig {
            burn_rate_fraction_per_s: 10.0, // 50% per 50ms tick -> finishes in 2 ticks
            ..BurningStepConfig::default()
        };
        let mut total_o2_lvl = 0usize;
        let mut total_co2_lvl = 0usize;
        let mut consumed = 0usize;
        for tick in 0..4 {
            let stats = step_burning_with_state(
                &mut world,
                &[coord],
                &materials,
                &mut state,
                None,
                BurningStepConfig { tick, ..config },
            );
            total_o2_lvl += stats.o2_levels_consumed;
            total_co2_lvl += stats.co2_levels_emitted;
            consumed += stats.consumed_voxels;
        }
        assert_eq!(consumed, 1);
        assert_eq!(world.get_voxel(fuel_pos).material, ash);
        assert!(total_o2_lvl > 0);
        assert!(total_co2_lvl > 0);

        // Verify molar stoichiometry: n_CO2_emitted / n_O2_consumed ≈ 1.0.
        let n_o2 = (total_o2_lvl as f64) * (f64::from(materials[oxygen].density) / 128.0)
            / OXYGEN_MOLAR_MASS_KG_PER_MOL;
        let n_co2 = (total_co2_lvl as f64) * (f64::from(materials[co2].density) / 128.0)
            / CO2_MOLAR_MASS_KG_PER_MOL;
        let molar_ratio = n_co2 / n_o2;
        assert!(
            (molar_ratio - 1.0).abs() < 0.05,
            "expected 1:1 O2->CO2 molar stoichiometry, got {molar_ratio}"
        );
    }

    // 3. Wind-biased heat propagation: downwind +X neighbour heats more than upwind -X neighbour.
    {
        let mut world = VoxelWorld::new();
        let fuel_pos = WorldPos {
            x: 15,
            y: 15,
            z: 15,
        };
        let downwind = WorldPos {
            x: 16,
            y: 15,
            z: 15,
        };
        let upwind = WorldPos {
            x: 14,
            y: 15,
            z: 15,
        };
        let ox_pos = WorldPos {
            x: 15,
            y: 16,
            z: 15,
        };
        let _ = world.set_voxel(
            fuel_pos,
            Voxel {
                material: wood,
                temperature: 700,
                ..Voxel::VACUUM
            },
        );
        let _ = world.set_voxel(
            downwind,
            Voxel {
                material: stone,
                temperature: 300,
                ..Voxel::VACUUM
            },
        );
        let _ = world.set_voxel(
            upwind,
            Voxel {
                material: stone,
                temperature: 300,
                ..Voxel::VACUUM
            },
        );
        let _ = world.set_voxel(
            ox_pos,
            Voxel {
                material: 0,
                fluid_type: oxygen as u8,
                fluid_level: 128,
                temperature: 293,
                pressure: 6333,
            },
        );

        let mut weather = WeatherState::new();
        weather.wind.insert(coord, Vec3::new(15.0, 0.0, 0.0));
        let mut state = BurningState::new();
        let _ = step_burning_with_state(
            &mut world,
            &[coord],
            &materials,
            &mut state,
            Some(&weather),
            BurningStepConfig::default(),
        );
        assert!(
            world.get_voxel(downwind).temperature > world.get_voxel(upwind).temperature,
            "downwind={} should exceed upwind={}",
            world.get_voxel(downwind).temperature,
            world.get_voxel(upwind).temperature
        );
    }
}

#[test]
fn chemistry_negative_cross_chunk_boundaries_and_heat_capacity_scaling() {
    let materials = si_world_materials();
    let light = materials.id_of("light_reagent").expect("light_reagent"); // rho*cp = 50_000 J/K
    let heavy = materials.id_of("heavy_reagent").expect("heavy_reagent"); // rho*cp = 200_000 J/K (4x)
    let stone = materials.id_of("stone").expect("stone");

    // Exothermic reaction releasing +4_000_000 J total (+2_000_000 J per voxel):
    // light_reagent ΔT = 2_000_000 / 50_000 = +40 K
    // heavy_reagent ΔT = 2_000_000 / 200_000 = +10 K
    let reactions = ReactionRegistry::new(vec![Reaction {
        reactant_a: light,
        reactant_b: heavy,
        min_temp: 300,
        product_a: light,
        product_b: heavy,
        heat_delta: 4_000_000,
    }]);

    // Test all three negative chunk boundaries (-X, -Y, -Z) when only chunk (0,0,0) is active.
    for (neg_pos, pos_pos) in [
        (
            WorldPos { x: -1, y: 4, z: 4 },
            WorldPos { x: 0, y: 4, z: 4 },
        ),
        (
            WorldPos { x: 4, y: -1, z: 4 },
            WorldPos { x: 4, y: 0, z: 4 },
        ),
        (
            WorldPos { x: 4, y: 4, z: -1 },
            WorldPos { x: 4, y: 4, z: 0 },
        ),
    ] {
        let mut world = VoxelWorld::new();
        // Place heavy on negative chunk, light on positive chunk (reversed from reactant_a/b).
        let _ = world.set_voxel(
            neg_pos,
            Voxel {
                material: heavy,
                temperature: 400,
                ..Voxel::VACUUM
            },
        );
        let _ = world.set_voxel(
            pos_pos,
            Voxel {
                material: light,
                temperature: 400,
                ..Voxel::VACUUM
            },
        );

        let stats = step_chemistry_with_materials(
            &mut world,
            &[ChunkCoord { x: 0, y: 0, z: 0 }],
            &reactions,
            &materials,
        );
        assert_eq!(stats.applied_reactions, 1);

        let dt_heavy = i32::from(world.get_voxel(neg_pos).temperature) - 400;
        let dt_light = i32::from(world.get_voxel(pos_pos).temperature) - 400;
        assert_eq!(dt_heavy, 10, "heavy ΔT mismatch across {neg_pos:?}");
        assert_eq!(dt_light, 40, "light ΔT mismatch across {pos_pos:?}");
        assert_eq!(world.get_voxel(neg_pos).material, heavy);
        assert_eq!(world.get_voxel(pos_pos).material, light);
    }

    // Verify no double-application when BOTH adjacent chunks are active.
    let single_use = ReactionRegistry::new(vec![Reaction {
        reactant_a: light,
        reactant_b: heavy,
        min_temp: 300,
        product_a: stone,
        product_b: heavy,
        heat_delta: 4_000_000,
    }]);
    let mut world = VoxelWorld::new();
    let _ = world.set_voxel(
        WorldPos { x: -1, y: 2, z: 2 },
        Voxel {
            material: light,
            temperature: 400,
            ..Voxel::VACUUM
        },
    );
    let _ = world.set_voxel(
        WorldPos { x: 0, y: 2, z: 2 },
        Voxel {
            material: heavy,
            temperature: 400,
            ..Voxel::VACUUM
        },
    );
    let stats = step_chemistry_with_materials(
        &mut world,
        &[
            ChunkCoord { x: -1, y: 0, z: 0 },
            ChunkCoord { x: 0, y: 0, z: 0 },
        ],
        &single_use,
        &materials,
    );
    assert_eq!(stats.applied_reactions, 1);
    assert_eq!(
        world.get_voxel(WorldPos { x: -1, y: 2, z: 2 }).material,
        stone
    );
    assert_eq!(
        world.get_voxel(WorldPos { x: 0, y: 2, z: 2 }).material,
        heavy
    );
}

#[test]
fn granular_cross_thread_and_slice_order_bitwise_determinism() {
    let materials = si_world_materials();
    let stone = materials.id_of("stone").expect("stone");
    let sand = materials.id_of("sand").expect("sand");
    let gravel = materials.id_of("gravel").expect("gravel");

    let build_scene = || {
        let mut world = VoxelWorld::new();
        let active = vec![
            ChunkCoord { x: -1, y: 0, z: 0 },
            ChunkCoord { x: 0, y: 0, z: 0 },
            ChunkCoord { x: -1, y: 0, z: -1 },
            ChunkCoord { x: 0, y: 0, z: -1 },
        ];
        // Build a stone base spanning negative and positive chunk boundaries.
        for x in -6..=6_i64 {
            for z in -6..=6_i64 {
                let _ = world.set_voxel(
                    WorldPos { x, y: 0, z },
                    Voxel {
                        material: stone,
                        ..Voxel::VACUUM
                    },
                );
            }
        }
        // Stack mixed sand and gravel towers that compete for diagonal slide targets across boundaries.
        for x in -3..=3_i64 {
            for z in -3..=3_i64 {
                let h = 6 - x.abs().max(z.abs());
                for y in 1..=h {
                    let mat = if (x + y + z).rem_euclid(2) == 0 {
                        sand
                    } else {
                        gravel
                    };
                    let _ = world.set_voxel(
                        WorldPos { x, y, z },
                        Voxel {
                            material: mat,
                            ..Voxel::VACUUM
                        },
                    );
                }
            }
        }
        (world, active)
    };

    let run_scenario = |threads: usize, reverse_slice: bool| {
        run_on_pool(threads, || {
            let (mut world, mut active) = build_scene();
            if reverse_slice {
                active.reverse();
            }
            let sand_before = total_solid_count(&world, sand);
            let gravel_before = total_solid_count(&world, gravel);

            for tick in 0..25 {
                let _ = step_granular_with_config(
                    &mut world,
                    &active,
                    &materials,
                    GranularStepConfig {
                        gravity: GravityField::default(),
                        world_seed: 0xDEAD_BEEF_1234_5678,
                        tick,
                    },
                );
            }

            assert_eq!(total_solid_count(&world, sand), sand_before);
            assert_eq!(total_solid_count(&world, gravel), gravel_before);
            world_blake3_digest(&world)
        })
    };

    let digest_1 = run_scenario(1, false);
    let digest_4 = run_scenario(4, false);
    let digest_16 = run_scenario(16, false);
    let digest_rev_16 = run_scenario(16, true);

    assert_eq!(digest_1, digest_4);
    assert_eq!(digest_4, digest_16);
    assert_eq!(digest_16, digest_rev_16);
}

#[test]
fn granular_falls_radially_inward_across_all_six_planetary_hemispheres() {
    let materials = si_world_materials();
    let sand = materials.id_of("sand").expect("sand");
    let radius: i64 = 500;
    let gravity = planetary_gravity(radius as f64);

    for dir in Direction::all() {
        let (dx, dy, dz) = dir.offset();
        let start = WorldPos {
            x: i64::from(dx) * (radius + 2),
            y: i64::from(dy) * (radius + 2),
            z: i64::from(dz) * (radius + 2),
        };
        let inward = WorldPos {
            x: i64::from(dx) * (radius + 1),
            y: i64::from(dy) * (radius + 1),
            z: i64::from(dz) * (radius + 1),
        };
        let mut world = VoxelWorld::new();
        let _ = world.set_voxel(
            start,
            Voxel {
                material: sand,
                ..Voxel::VACUUM
            },
        );
        let active = vec![start.to_chunk_and_local().0, inward.to_chunk_and_local().0];
        let stats = step_granular_with_config(
            &mut world,
            &active,
            &materials,
            GranularStepConfig {
                gravity,
                world_seed: 7,
                tick: 1,
            },
        );
        assert_eq!(stats.downward_swaps, 1, "hemisphere {dir:?}");
        assert_eq!(world.get_voxel(start).material, 0);
        assert_eq!(world.get_voxel(inward).material, sand);
    }
}

#[test]
fn cpu_weather_20_tick_cadence_rain_snow_hail_and_snapshot_determinism() {
    let materials = si_world_materials();
    let water = materials.id_of("water").expect("water");
    let snow = materials.id_of("snow").expect("snow");
    let ice = materials.id_of("ice").expect("ice");
    let air = materials.id_of("air").expect("air");

    let planet = WeatherPlanetParams::starter();
    let spin_axis = planet.spin_axis();
    let warm_coord = ChunkCoord { x: 0, y: 156, z: 0 }; // ~5000 m +Y
    let cold_coord = ChunkCoord { x: 156, y: 0, z: 0 }; // ~5000 m +X
    let storm_coord = ChunkCoord { x: 0, y: 0, z: 156 }; // ~5000 m +Z

    let build_weather_world = || {
        let mut world = VoxelWorld::new();
        for &(coord, temp_k) in &[
            (warm_coord, 295_u16),
            (cold_coord, 255_u16),
            (storm_coord, 295_u16),
        ] {
            let chunk = world.get_or_create_chunk(coord);
            for idx in 0..CHUNK_VOLUME {
                let _ = chunk.set(
                    LocalPos::from_index(idx),
                    Voxel {
                        material: 0,
                        fluid_type: air as u8,
                        fluid_level: 128,
                        temperature: temp_k,
                        pressure: 6333,
                    },
                );
            }
        }
        world
    };

    let run_weather = |threads: usize| {
        run_on_pool(threads, || {
            let mut world = build_weather_world();
            let mut state = WeatherState::new();
            state.set_all_cloud_water(3.0);
            // Drive strong convective updraft over storm_coord -> hail!
            state.set_updraft_at_dir(Vec3::Z, spin_axis, 14.0);

            let active = vec![storm_coord, cold_coord, warm_coord];
            let config = WeatherStepConfig {
                planet: Some(planet),
                world_seed: 9001,
                drops_per_chunk: 3,
                ..WeatherStepConfig::default()
            };

            // Off-cadence ticks 1..=19 must not update weather or inject precipitation.
            for tick in 1..DEFAULT_WEATHER_UPDATE_INTERVAL_TICKS {
                let stats =
                    step_weather_world(&mut world, &active, &materials, &mut state, config, tick);
                assert!(!stats.updated);
                assert_eq!(stats.rain_injected, 0);
                assert_eq!(stats.snow_injected, 0);
                assert_eq!(stats.hail_injected, 0);
            }

            // Cadence tick 20 updates 3D wind, advects clouds, and injects rain/snow/hail.
            let stats_20 = step_weather_world(
                &mut world,
                &active,
                &materials,
                &mut state,
                config,
                DEFAULT_WEATHER_UPDATE_INTERVAL_TICKS,
            );
            assert!(stats_20.updated);
            assert_eq!(stats_20.updated_chunks, 3);
            assert!(stats_20.rain_injected >= 1, "expected rain over warm chunk");
            assert!(stats_20.snow_injected >= 1, "expected snow over cold chunk");
            assert!(
                stats_20.hail_injected >= 1,
                "expected hail over storm chunk"
            );
            assert!(
                stats_20
                    .events
                    .iter()
                    .any(|e| e.kind == PrecipitationKind::Rain)
            );
            assert!(
                stats_20
                    .events
                    .iter()
                    .any(|e| e.kind == PrecipitationKind::Snow)
            );
            assert!(
                stats_20
                    .events
                    .iter()
                    .any(|e| e.kind == PrecipitationKind::Hail)
            );
            assert!(total_fluid_levels(&world, water) > 0);
            assert!(total_solid_count(&world, snow) > 0);
            assert!(total_solid_count(&world, ice) > 0);

            let snap = state.snapshot();
            assert_eq!(snap.tick, DEFAULT_WEATHER_UPDATE_INTERVAL_TICKS);
            assert_eq!(snap.wind_vectors.len(), 3);

            // Hash both world voxels and client weather snapshot.
            let mut hasher = blake3::Hasher::new();
            hasher.update(&world_blake3_digest(&world));
            for val in &snap.cloud_water_column {
                hasher.update(&val.to_bits().to_le_bytes());
            }
            for (c, w) in &snap.wind_vectors {
                hasher.update(&c.x.to_le_bytes());
                hasher.update(&c.y.to_le_bytes());
                hasher.update(&c.z.to_le_bytes());
                hasher.update(&w.x.to_bits().to_le_bytes());
                hasher.update(&w.y.to_bits().to_le_bytes());
                hasher.update(&w.z.to_bits().to_le_bytes());
            }
            *hasher.finalize().as_bytes()
        })
    };

    let h1 = run_weather(1);
    let h4 = run_weather(4);
    let h16 = run_weather(16);
    assert_eq!(h1, h4);
    assert_eq!(h4, h16);
}

#[test]
fn combined_all_subsystems_deterministic_across_1_4_and_16_threads() {
    let materials = si_world_materials();
    let stone = materials.id_of("stone").expect("stone");
    let water = materials.id_of("water").expect("water");
    let oil = materials.id_of("oil").expect("oil");
    let sand = materials.id_of("sand").expect("sand");
    let oxygen = materials.id_of("oxygen").expect("oxygen");
    let tinder = materials.id_of("tinder").expect("tinder");
    let light = materials.id_of("light_reagent").expect("light_reagent");
    let heavy = materials.id_of("heavy_reagent").expect("heavy_reagent");

    let reactions = ReactionRegistry::new(vec![Reaction {
        reactant_a: light,
        reactant_b: heavy,
        min_temp: 300,
        product_a: stone,
        product_b: heavy,
        heat_delta: 1_000_000,
    }]);

    let run_full = |threads: usize| {
        run_on_pool(threads, || {
            let mut world = VoxelWorld::new();
            let active = vec![
                ChunkCoord { x: 0, y: 0, z: 0 },
                ChunkCoord { x: -1, y: 0, z: 0 },
            ];
            for x in -4..=10_i64 {
                for z in 0..=6_i64 {
                    let _ = world.set_voxel(
                        WorldPos { x, y: 0, z },
                        Voxel {
                            material: stone,
                            ..Voxel::VACUUM
                        },
                    );
                }
            }
            // Fluids (water over oil)
            let _ = world.set_voxel(
                WorldPos { x: 2, y: 1, z: 2 },
                Voxel {
                    material: 0,
                    fluid_type: oil as u8,
                    fluid_level: 180,
                    temperature: 293,
                    pressure: 0,
                },
            );
            let _ = world.set_voxel(
                WorldPos { x: 2, y: 2, z: 2 },
                Voxel {
                    material: 0,
                    fluid_type: water as u8,
                    fluid_level: 220,
                    temperature: 293,
                    pressure: 0,
                },
            );
            // Granular sand stack
            for y in 1..=5 {
                let _ = world.set_voxel(
                    WorldPos { x: 6, y, z: 3 },
                    Voxel {
                        material: sand,
                        ..Voxel::VACUUM
                    },
                );
            }
            // Combustion + O2
            let _ = world.set_voxel(
                WorldPos { x: 9, y: 1, z: 3 },
                Voxel {
                    material: tinder,
                    temperature: 650,
                    ..Voxel::VACUUM
                },
            );
            let _ = world.set_voxel(
                WorldPos { x: 9, y: 2, z: 3 },
                Voxel {
                    material: 0,
                    fluid_type: oxygen as u8,
                    fluid_level: 128,
                    temperature: 293,
                    pressure: 6333,
                },
            );
            // Cross-chunk chemistry pair
            let _ = world.set_voxel(
                WorldPos { x: -1, y: 1, z: 2 },
                Voxel {
                    material: light,
                    temperature: 350,
                    ..Voxel::VACUUM
                },
            );
            let _ = world.set_voxel(
                WorldPos { x: 0, y: 1, z: 2 },
                Voxel {
                    material: heavy,
                    temperature: 350,
                    ..Voxel::VACUUM
                },
            );

            let mut burn_state = BurningState::new();
            let mut weather_state = WeatherState::new();
            weather_state.set_all_cloud_water(2.0);

            for tick in 0..=20 {
                let _ = step_fluid(
                    &mut world,
                    &active,
                    &materials,
                    FluidStepConfig {
                        world_seed: 1337,
                        ..FluidStepConfig::default()
                    },
                    tick,
                );
                let _ = step_granular_with_config(
                    &mut world,
                    &active,
                    &materials,
                    GranularStepConfig {
                        world_seed: 1337,
                        tick,
                        ..GranularStepConfig::default()
                    },
                );
                let _ = step_burning_with_state(
                    &mut world,
                    &active,
                    &materials,
                    &mut burn_state,
                    Some(&weather_state),
                    BurningStepConfig {
                        world_seed: 1337,
                        tick,
                        ..BurningStepConfig::default()
                    },
                );
                let _ = step_chemistry_with_materials(&mut world, &active, &reactions, &materials);
                let _ = step_weather_world(
                    &mut world,
                    &active,
                    &materials,
                    &mut weather_state,
                    WeatherStepConfig {
                        world_seed: 1337,
                        ..WeatherStepConfig::default()
                    },
                    tick,
                );
            }

            world_blake3_digest(&world)
        })
    };

    let d1 = run_full(1);
    let d4 = run_full(4);
    let d16 = run_full(16);
    assert_eq!(d1, d4);
    assert_eq!(d4, d16);
}
