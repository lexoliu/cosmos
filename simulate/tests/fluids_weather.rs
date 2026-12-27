//! Conservation, stoichiometry, radial gravity, 20-tick CPU weather, and cross-thread
//! `blake3` determinism integration tests for issue #20 subsystems (`fluid`, `granular`,
//! `burning`, `chemistry`, and `weather`).

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::direction::Direction;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::reaction::{Reaction, ReactionRegistry};
use cosmos_core::voxel::{MaterialId, STANDARD_ATMOSPHERE_PASCAL, Voxel};
use cosmos_simulate::{
    BurningState, BurningStepConfig, CO2_MOLAR_MASS_KG_PER_MOL,
    DEFAULT_WEATHER_UPDATE_INTERVAL_TICKS, FluidStepConfig, GAS_LEVEL_TO_DENSITY_SCALE,
    GRAVITATIONAL_CONSTANT, GranularStepConfig, GravityField, OXYGEN_MOLAR_MASS_KG_PER_MOL,
    PrecipitationKind, WeatherPlanetParams, WeatherState, WeatherStepConfig, fluid_transfer_rate,
    ideal_gas_pressure_pa, sort_chunks_morton, step_burning_with_state,
    step_chemistry_with_materials, step_fluid, step_granular_with_config, step_weather_world,
};
use cosmos_voxel::VoxelWorld;
use glam::Vec3;

/// Loads the canonical SI registry from `assets/materials.toml`.
fn canonical_si_materials() -> MaterialRegistry {
    MaterialRegistry::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../assets/materials.toml"
    )))
    .expect("parse canonical SI materials")
}

const CHEMISTRY_RATIO_TOML: &str = r#"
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

[materials.light_reagent]
id = 2
display_name_key = "material.stone"
density = 100.0
phase_at_293k = "Solid"
melting_point = 2000.0
boiling_point = 3500.0
molar_mass = 0.06
thermal_conductivity = 1.0
specific_heat = 500.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
emissivity = 0.8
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
id = 3
display_name_key = "material.iron"
density = 400.0
phase_at_293k = "Solid"
melting_point = 2000.0
boiling_point = 3500.0
molar_mass = 0.06
thermal_conductivity = 1.0
specific_heat = 500.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
emissivity = 0.8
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

[materials.light_product]
id = 4
display_name_key = "material.sand"
density = 100.0
phase_at_293k = "Solid"
melting_point = 2000.0
boiling_point = 3500.0
molar_mass = 0.06
thermal_conductivity = 1.0
specific_heat = 500.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
emissivity = 0.8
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
optical = { albedo = [0.8, 0.8, 0.6], roughness = 0.5, metallic = 0.0, emission = 0.0, ior = 1.5, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }

[materials.heavy_product]
id = 5
display_name_key = "material.steel"
density = 400.0
phase_at_293k = "Solid"
melting_point = 2000.0
boiling_point = 3500.0
molar_mass = 0.06
thermal_conductivity = 1.0
specific_heat = 500.0
latent_heat_fusion = 0.0
latent_heat_vaporization = 0.0
viscosity = 0.0
emissivity = 0.8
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
optical = { albedo = [0.2, 0.2, 0.25], roughness = 0.5, metallic = 0.0, emission = 0.0, ior = 1.5, opacity = 1.0, absorption = [0.0, 0.0, 0.0], subsurface = 0.0, subsurface_color = [0.0, 0.0, 0.0], _padding = 0.0 }
"#;

/// Builds a small validated SI material registry with controlled `ρ * c_p` ratios
/// for exact chemistry enthalpy-partitioning verification.
fn chemistry_ratio_materials() -> MaterialRegistry {
    MaterialRegistry::from_toml_str(CHEMISTRY_RATIO_TOML).expect("parse chemistry ratio materials")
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
            hasher.update(&v.fluid_type.to_le_bytes());
            hasher.update(&[v.fluid_level]);
            hasher.update(&v.temperature_kelvin().to_bits().to_le_bytes());
            hasher.update(&v.pressure_pascal().to_bits().to_le_bytes());
        }
    }
    *hasher.finalize().as_bytes()
}

fn total_fluid_levels(world: &VoxelWorld, species: MaterialId) -> u64 {
    let mut sum = 0u64;
    for (_, chunk) in world.iter_chunks() {
        for idx in 0..CHUNK_VOLUME {
            let v = chunk.get(LocalPos::from_index(idx));
            if v.material == 0 && v.fluid_type == species {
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
    let materials = canonical_si_materials();
    let stone = materials.id_of("stone").expect("stone");
    let water = materials.id_of("water").expect("water");
    let radius: i64 = 500;
    let gravity = planetary_gravity(500.0);

    for dir in Direction::all() {
        let (dx, dy, dz) = dir.offset();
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
                        let _ = world.set_voxel(pos, Voxel::solid(stone));
                    }
                }
            }
        }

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
        let _ = world.set_voxel(outer_pos, Voxel::VACUUM.with_fluid(water, 240));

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
    let materials = canonical_si_materials();
    let stone = materials.id_of("stone").expect("stone");
    let water = materials.id_of("water").expect("water");
    let mut world = VoxelWorld::new();
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };

    for x in 10..=14 {
        for z in 10..=14 {
            let _ = world.set_voxel(WorldPos { x, y: 4, z }, Voxel::solid(stone));
        }
    }
    let origin = WorldPos { x: 12, y: 5, z: 12 };
    let _ = world.set_voxel(origin, Voxel::VACUUM.with_fluid(water, 255));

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
    let materials = canonical_si_materials();
    let stone = materials.id_of("stone").expect("stone");
    let water = materials.id_of("water").expect("water");
    let oil = materials.id_of("oil").expect("oil");
    let wood = materials.id_of("wood").expect("wood");
    let lava = materials.id_of("lava").expect("lava");

    let mut world = VoxelWorld::new();
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };

    // Column A: stone floor at y=1, lighter oil at y=2, denser water at y=3.
    let _ = world.set_voxel(WorldPos { x: 5, y: 1, z: 5 }, Voxel::solid(stone));
    let _ = world.set_voxel(
        WorldPos { x: 5, y: 2, z: 5 },
        Voxel::VACUUM.with_fluid(oil, 200),
    );
    let _ = world.set_voxel(
        WorldPos { x: 5, y: 3, z: 5 },
        Voxel::VACUUM.with_fluid(water, 220),
    );

    // Column B: lighter structural wood at y=2, denser water at y=3.
    for (wx, wz) in [(9, 10), (11, 10), (10, 9), (10, 11)] {
        let _ = world.set_voxel(WorldPos { x: wx, y: 3, z: wz }, Voxel::solid(stone));
    }
    let _ = world.set_voxel(WorldPos { x: 10, y: 2, z: 10 }, Voxel::solid(wood));
    let _ = world.set_voxel(
        WorldPos { x: 10, y: 3, z: 10 },
        Voxel::VACUUM.with_fluid(water, 200),
    );

    for y in 2..=3 {
        for (wx, wz) in [(4, 5), (6, 5), (5, 4), (5, 6)] {
            let _ = world.set_voxel(WorldPos { x: wx, y, z: wz }, Voxel::solid(stone));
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

    let lower = world.get_voxel(WorldPos { x: 5, y: 2, z: 5 });
    let upper = world.get_voxel(WorldPos { x: 5, y: 3, z: 5 });
    assert_eq!(lower.fluid_type, water);
    assert_eq!(lower.fluid_level, 220);
    assert_eq!(upper.fluid_type, oil);
    assert_eq!(upper.fluid_level, 200);

    // Structural wood untouched despite lower density than water.
    assert_eq!(
        world.get_voxel(WorldPos { x: 10, y: 2, z: 10 }).material,
        wood
    );
    assert_eq!(
        world.get_voxel(WorldPos { x: 10, y: 3, z: 10 }).fluid_type,
        water
    );
    assert_eq!(
        world.get_voxel(WorldPos { x: 10, y: 3, z: 10 }).fluid_level,
        200
    );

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
    let materials = canonical_si_materials();
    let stone = materials.id_of("stone").expect("stone");
    let air = materials.id_of("air").expect("air");
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };

    let mut world = VoxelWorld::new();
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
                    Voxel::solid(stone),
                );
            }
        }
    }

    let _ = world.set_voxel(
        room_pos,
        Voxel::VACUUM
            .with_fluid(air, 128)
            .with_temperature_kelvin(300.0),
    );

    let _ = step_fluid(
        &mut world,
        &[coord],
        &materials,
        FluidStepConfig::default(),
        1,
    );
    let p_300 = world.get_voxel(room_pos).pressure_pascal();
    let expected_300 = ideal_gas_pressure_pa(
        128,
        materials[air].density,
        materials[air].molar_mass,
        300.0,
    );
    assert!((p_300 - expected_300).abs() <= 16.0);

    // Heat sealed room to 600 K and 900 K -> P / T stays strictly constant!
    let mut cell = world.get_voxel(room_pos);
    cell.set_temperature_kelvin(600.0);
    let _ = world.set_voxel(room_pos, cell);
    let _ = step_fluid(
        &mut world,
        &[coord],
        &materials,
        FluidStepConfig::default(),
        2,
    );
    let p_600 = world.get_voxel(room_pos).pressure_pascal();
    assert_eq!(world.get_voxel(room_pos).fluid_level, 128);
    assert!(
        ((p_600 / p_300) - 2.0).abs() < 0.002,
        "ratio={}",
        p_600 / p_300
    );

    let mut cell = world.get_voxel(room_pos);
    cell.set_temperature_kelvin(900.0);
    let _ = world.set_voxel(room_pos, cell);
    let _ = step_fluid(
        &mut world,
        &[coord],
        &materials,
        FluidStepConfig::default(),
        3,
    );
    let p_900 = world.get_voxel(room_pos).pressure_pascal();
    assert_eq!(world.get_voxel(room_pos).fluid_level, 128);
    assert!(
        ((p_900 / p_300) - 3.0).abs() < 0.002,
        "ratio={}",
        p_900 / p_300
    );

    // Breach +X wall into vacuum -> gas depressurizes while conserving total gas mass.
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
    let p_after = world.get_voxel(room_pos).pressure_pascal();
    assert!(
        p_after < p_900 * 0.25,
        "expected room to depressurize into vacuum: before={p_900}, after={p_after}"
    );
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn vacuum_flame_extinction_and_stoichiometric_ash_co2_and_wind_bias() {
    let materials = canonical_si_materials();
    let oxygen = materials.id_of("oxygen").expect("oxygen");
    let co2 = materials.id_of("carbon_dioxide").expect("carbon_dioxide");
    let ash = materials.id_of("ash").expect("ash");
    let wood = materials.id_of("wood").expect("wood");
    let leaves = materials.id_of("leaves").expect("leaves");
    let stone = materials.id_of("stone").expect("stone");
    let coord = ChunkCoord { x: 0, y: 0, z: 0 };

    // 1. Vacuum extinction: zero O2 -> flame extinguishes immediately without touching vacuum.
    {
        let mut world = VoxelWorld::new();
        let fuel_pos = WorldPos { x: 4, y: 4, z: 4 };
        let _ = world.set_voxel(fuel_pos, Voxel::solid(wood).with_temperature_kelvin(800.0));
        let mut burn_state = BurningState::new();
        let stats = step_burning_with_state(
            &mut world,
            &[coord],
            &materials,
            &mut burn_state,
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

    // 2. Stoichiometric combustion: consumes leaves & O2 -> emits CO2 (1 mol O2 = 1 mol CO2) & ash.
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
        for dir in Direction::all() {
            let (dx, dy, dz) = dir.offset();
            let n = WorldPos {
                x: 10 + i64::from(dx),
                y: 10 + i64::from(dy),
                z: 10 + i64::from(dz),
            };
            if n != ox_pos && n != (WorldPos { x: 9, y: 10, z: 10 }) {
                let _ = world.set_voxel(n, Voxel::solid(stone));
            }
        }
        let _ = world.set_voxel(
            fuel_pos,
            Voxel::solid(leaves).with_temperature_kelvin(650.0),
        );
        let p_o2 = ideal_gas_pressure_pa(
            200,
            materials[oxygen].density,
            materials[oxygen].molar_mass,
            293.0,
        );
        let _ = world.set_voxel(
            ox_pos,
            Voxel::VACUUM
                .with_fluid(oxygen, 200)
                .with_temperature_kelvin(293.0)
                .with_pressure_pascal(p_o2),
        );

        let mut burn_state = BurningState::new();
        let config = BurningStepConfig {
            burn_rate_fraction_per_s: 10.0,
            // Scale O2-to-fuel ratio so the 1-cell oxygen pocket finishes burning the 250 kg leaves block.
            stoich_o2_per_fuel_mass: 0.005,
            ..BurningStepConfig::default()
        };
        let mut consumed_o2_levels = 0usize;
        let mut emitted_co2_levels = 0usize;
        let mut consumed = 0usize;
        for tick in 0..4 {
            let stats = step_burning_with_state(
                &mut world,
                &[coord],
                &materials,
                &mut burn_state,
                None,
                BurningStepConfig { tick, ..config },
            );
            consumed_o2_levels += stats.o2_levels_consumed;
            emitted_co2_levels += stats.co2_levels_emitted;
            consumed += stats.consumed_voxels;
        }
        assert_eq!(consumed, 1);
        assert_eq!(world.get_voxel(fuel_pos).material, ash);
        assert!(consumed_o2_levels > 0);
        assert!(emitted_co2_levels > 0);

        let moles_oxygen = (consumed_o2_levels as f64)
            * (f64::from(materials[oxygen].density) * GAS_LEVEL_TO_DENSITY_SCALE)
            / OXYGEN_MOLAR_MASS_KG_PER_MOL;
        let moles_co2 = (emitted_co2_levels as f64)
            * (f64::from(materials[co2].density) * GAS_LEVEL_TO_DENSITY_SCALE)
            / CO2_MOLAR_MASS_KG_PER_MOL;
        let molar_ratio = moles_co2 / moles_oxygen;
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
        let _ = world.set_voxel(fuel_pos, Voxel::solid(wood).with_temperature_kelvin(700.0));
        let _ = world.set_voxel(downwind, Voxel::solid(stone).with_temperature_kelvin(300.0));
        let _ = world.set_voxel(upwind, Voxel::solid(stone).with_temperature_kelvin(300.0));
        let _ = world.set_voxel(
            ox_pos,
            Voxel::VACUUM
                .with_fluid(oxygen, 128)
                .with_temperature_kelvin(293.0)
                .with_pressure_pascal(STANDARD_ATMOSPHERE_PASCAL),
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
            world.get_voxel(downwind).temperature_kelvin()
                > world.get_voxel(upwind).temperature_kelvin(),
            "downwind={} should exceed upwind={}",
            world.get_voxel(downwind).temperature_kelvin(),
            world.get_voxel(upwind).temperature_kelvin()
        );
    }
}

#[test]
fn chemistry_negative_cross_chunk_boundaries_and_heat_capacity_scaling() {
    let materials = chemistry_ratio_materials();
    let light = materials.id_of("light_reagent").expect("light_reagent");
    let heavy = materials.id_of("heavy_reagent").expect("heavy_reagent");
    let light_prod = materials.id_of("light_product").expect("light_product");
    let heavy_prod = materials.id_of("heavy_product").expect("heavy_product");

    // Exothermic reaction releasing +4_000_000 J total (+2_000_000 J per voxel):
    // light_product (rho*cp = 50_000 J/K) -> ΔT = +40 K
    // heavy_product (rho*cp = 200_000 J/K) -> ΔT = +10 K
    let reactions = ReactionRegistry::new(vec![Reaction {
        reactant_a: light,
        reactant_b: heavy,
        min_temp_k: 300.0,
        product_a: light_prod,
        product_b: heavy_prod,
        enthalpy_per_voxel_j: 4_000_000.0,
    }]);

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
        // Reversed reactant orientation across negative cross-chunk face.
        let _ = world.set_voxel(neg_pos, Voxel::solid(heavy).with_temperature_kelvin(400.0));
        let _ = world.set_voxel(pos_pos, Voxel::solid(light).with_temperature_kelvin(400.0));

        let stats = step_chemistry_with_materials(
            &mut world,
            &[ChunkCoord { x: 0, y: 0, z: 0 }],
            &reactions,
            &materials,
        );
        assert_eq!(stats.applied_reactions, 1);

        let dt_heavy = world.get_voxel(neg_pos).temperature_kelvin() - 400.0;
        let dt_light = world.get_voxel(pos_pos).temperature_kelvin() - 400.0;
        assert!(
            (dt_heavy - 10.0).abs() < 0.1,
            "heavy ΔT mismatch across {neg_pos:?}: {dt_heavy}"
        );
        assert!(
            (dt_light - 40.0).abs() < 0.1,
            "light ΔT mismatch across {pos_pos:?}: {dt_light}"
        );
        assert_eq!(world.get_voxel(neg_pos).material, heavy_prod);
        assert_eq!(world.get_voxel(pos_pos).material, light_prod);
    }

    // Verify no double-application when BOTH adjacent chunks are active.
    let mut world = VoxelWorld::new();
    let _ = world.set_voxel(
        WorldPos { x: -1, y: 2, z: 2 },
        Voxel::solid(light).with_temperature_kelvin(400.0),
    );
    let _ = world.set_voxel(
        WorldPos { x: 0, y: 2, z: 2 },
        Voxel::solid(heavy).with_temperature_kelvin(400.0),
    );
    let stats = step_chemistry_with_materials(
        &mut world,
        &[
            ChunkCoord { x: -1, y: 0, z: 0 },
            ChunkCoord { x: 0, y: 0, z: 0 },
        ],
        &reactions,
        &materials,
    );
    assert_eq!(stats.applied_reactions, 1);
    assert_eq!(
        world.get_voxel(WorldPos { x: -1, y: 2, z: 2 }).material,
        light_prod
    );
    assert_eq!(
        world.get_voxel(WorldPos { x: 0, y: 2, z: 2 }).material,
        heavy_prod
    );
}

#[test]
fn granular_cross_thread_and_slice_order_bitwise_determinism() {
    let materials = canonical_si_materials();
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
        for x in -6..=6_i64 {
            for z in -6..=6_i64 {
                let _ = world.set_voxel(WorldPos { x, y: 0, z }, Voxel::solid(stone));
            }
        }
        for x in -3..=3_i64 {
            for z in -3..=3_i64 {
                let h = 6 - x.abs().max(z.abs());
                for y in 1..=h {
                    let mat = if (x + y + z).rem_euclid(2) == 0 {
                        sand
                    } else {
                        gravel
                    };
                    let _ = world.set_voxel(WorldPos { x, y, z }, Voxel::solid(mat));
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
    let materials = canonical_si_materials();
    let sand = materials.id_of("sand").expect("sand");
    let radius: i64 = 500;
    let gravity = planetary_gravity(500.0);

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
        let _ = world.set_voxel(start, Voxel::solid(sand));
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
fn weather_exchanges_moisture_only_across_an_exposed_liquid_surface() {
    let materials = canonical_si_materials();
    let water = materials.id_of("water").unwrap();
    let ice = materials.id_of("ice").unwrap();
    let stone = materials.id_of("stone").unwrap();
    let coord = ChunkCoord { x: 0, y: 156, z: 0 };
    let roof = ChunkCoord {
        y: coord.y + 1,
        ..coord
    };
    let mut world = VoxelWorld::new();
    let planet = WeatherPlanetParams {
        rotation_period_seconds: 0.0,
        ..WeatherPlanetParams::starter()
    };
    let mut weather = WeatherState::new();
    let update = |world: &mut VoxelWorld, weather: &mut WeatherState, seconds: f32| {
        let cfg = WeatherStepConfig {
            planet: Some(planet),
            dt_seconds: seconds,
            update_interval_ticks: 1,
            ..WeatherStepConfig::default()
        };
        step_weather_world(world, &[coord], &materials, weather, cfg, 1)
    };
    let moisture = |weather: &WeatherState| {
        weather
            .snapshot()
            .cloud_water_column
            .into_iter()
            .sum::<f32>()
    };
    let layer = |world: &mut VoxelWorld, coord, height, voxel| {
        let chunk = world.get_or_create_chunk(coord);
        for x in 0..32 {
            for z in 0..32 {
                let _ = chunk.set(LocalPos::new(x, height, z), voxel);
            }
        }
    };
    let liquid = Voxel::VACUUM
        .with_fluid(water, 255)
        .with_temperature_kelvin(298.0);
    layer(&mut world, coord, 2, liquid);
    update(&mut world, &mut weather, 0.5);
    let half = moisture(&weather);
    assert!(0.5f32.mul_add(-planet.evaporation_rate_kg_m2_s, half).abs() < 1e-5);
    layer(&mut world, coord, 3, liquid);
    weather.set_all_cloud_water(0.0);
    update(&mut world, &mut weather, 1.0);
    assert!(2.0f32.mul_add(-half, moisture(&weather)).abs() < 1e-5);
    weather.set_all_cloud_water(0.0);
    layer(&mut world, coord, 4, Voxel::solid(ice));
    update(&mut world, &mut weather, 1.0);
    assert!(moisture(&weather) < 1e-6);
    layer(&mut world, coord, 4, Voxel::VACUUM);
    layer(&mut world, roof, 8, Voxel::solid(stone));
    update(&mut world, &mut weather, 1.0);
    assert!(moisture(&weather) < 1e-6);
    weather.set_all_cloud_water(2.0);
    let stats = update(&mut world, &mut weather, 1.0);
    assert_ne!(stats.events, [] as [cosmos_simulate::PrecipitationEvent; 0]);
    for event in stats.events {
        let (chunk, local) = event.pos.to_chunk_and_local();
        assert_eq!(chunk, roof);
        assert_eq!(local.y, 9);
    }
}

fn build_weather_world(
    materials: &MaterialRegistry,
    warm: ChunkCoord,
    cold: ChunkCoord,
    storm: ChunkCoord,
) -> VoxelWorld {
    let mut world = VoxelWorld::new();
    let air = materials.id_of("air").expect("air");
    let rock = materials.id_of("stone").expect("stone");
    for (coord, temp_k) in [(warm, 295.0), (cold, 255.0), (storm, 295.0)] {
        let chunk = world.get_or_create_chunk(coord);
        let air_voxel = Voxel::VACUUM
            .with_fluid(air, 128)
            .with_temperature_kelvin(temp_k)
            .with_pressure_pascal(STANDARD_ATMOSPHERE_PASCAL);
        for idx in 0..CHUNK_VOLUME {
            let local = LocalPos::from_index(idx);
            let floor = (coord == warm && local.y == 0)
                || (coord == cold && local.x == 0)
                || (coord == storm && local.z == 0);
            let cell = if floor {
                Voxel::solid(rock).with_temperature_kelvin(temp_k)
            } else {
                air_voxel
            };
            let _ = chunk.set(local, cell);
        }
    }
    world
}

fn weather_digest(world: &VoxelWorld, snap: &cosmos_simulate::WeatherSnapshot) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&world_blake3_digest(world));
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
}

#[test]
fn cpu_weather_20_tick_cadence_rain_snow_hail_and_snapshot_determinism() {
    let materials = canonical_si_materials();
    let water = materials.id_of("water").expect("water");
    let snow = materials.id_of("snow").expect("snow");
    let ice = materials.id_of("ice").expect("ice");

    let planet = WeatherPlanetParams::starter();
    let spin_axis = planet.spin_axis();
    let warm_coord = ChunkCoord { x: 0, y: 156, z: 0 };
    let cold_coord = ChunkCoord { x: 156, y: 0, z: 0 };
    let storm_coord = ChunkCoord { x: 0, y: 0, z: 156 };

    let run_weather = |threads: usize| {
        run_on_pool(threads, || {
            let mut world = build_weather_world(&materials, warm_coord, cold_coord, storm_coord);
            let mut weather_state = WeatherState::new();
            weather_state.set_all_cloud_water(3.0);
            weather_state.set_updraft_at_dir(Vec3::Z, spin_axis, 14.0);

            let active = vec![storm_coord, cold_coord, warm_coord];
            let config = WeatherStepConfig {
                planet: Some(planet),
                world_seed: 9001,
                drops_per_chunk: 3,
                ..WeatherStepConfig::default()
            };

            for tick in 1..DEFAULT_WEATHER_UPDATE_INTERVAL_TICKS {
                let stats = step_weather_world(
                    &mut world,
                    &active,
                    &materials,
                    &mut weather_state,
                    config,
                    tick,
                );
                assert!(!stats.updated);
                assert_eq!(stats.rain_injected, 0);
                assert_eq!(stats.snow_injected, 0);
                assert_eq!(stats.hail_injected, 0);
            }

            let stats_20 = step_weather_world(
                &mut world,
                &active,
                &materials,
                &mut weather_state,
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
            assert_eq!(
                total_fluid_levels(&world, water),
                stats_20.rain_injected as u64 * u64::from(config.rain_drop_fluid_level),
                "rain must not turn the previous gas fill into liquid"
            );
            for event in &stats_20.events {
                let (coord, local) = event.pos.to_chunk_and_local();
                assert!(
                    (coord == warm_coord && local.y == 1)
                        || (coord == cold_coord && local.x == 1)
                        || (coord == storm_coord && local.z == 1)
                );
            }
            assert!(total_solid_count(&world, snow) > 0);
            assert!(total_solid_count(&world, ice) > 0);

            let snap = weather_state.snapshot();
            assert_eq!(snap.tick, DEFAULT_WEATHER_UPDATE_INTERVAL_TICKS);
            assert_eq!(snap.wind_vectors.len(), 3);

            weather_digest(&world, &snap)
        })
    };

    let h1 = run_weather(1);
    let h4 = run_weather(4);
    let h16 = run_weather(16);
    assert_eq!(h1, h4);
    assert_eq!(h4, h16);
}

#[test]
#[allow(clippy::too_many_lines)]
fn combined_all_subsystems_deterministic_across_1_4_and_16_threads() {
    let materials = canonical_si_materials();
    let reactions = ReactionRegistry::from_toml_str_with_materials(
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/reactions.toml"
        )),
        &materials,
    )
    .expect("parse reactions");
    let stone = materials.id_of("stone").expect("stone");
    let water = materials.id_of("water").expect("water");
    let oil = materials.id_of("oil").expect("oil");
    let sand = materials.id_of("sand").expect("sand");
    let oxygen = materials.id_of("oxygen").expect("oxygen");
    let leaves = materials.id_of("leaves").expect("leaves");
    let lava = materials.id_of("lava").expect("lava");

    let run_full = |threads: usize| {
        run_on_pool(threads, || {
            let mut world = VoxelWorld::new();
            let active = vec![
                ChunkCoord { x: 0, y: 0, z: 0 },
                ChunkCoord { x: -1, y: 0, z: 0 },
            ];
            for x in -4..=10_i64 {
                for z in 0..=6_i64 {
                    let _ = world.set_voxel(WorldPos { x, y: 0, z }, Voxel::solid(stone));
                }
            }
            let _ = world.set_voxel(
                WorldPos { x: 2, y: 1, z: 2 },
                Voxel::VACUUM.with_fluid(oil, 180),
            );
            let _ = world.set_voxel(
                WorldPos { x: 2, y: 2, z: 2 },
                Voxel::VACUUM.with_fluid(water, 220),
            );
            for y in 1..=5 {
                let _ = world.set_voxel(WorldPos { x: 6, y, z: 3 }, Voxel::solid(sand));
            }
            let _ = world.set_voxel(
                WorldPos { x: 9, y: 1, z: 3 },
                Voxel::solid(leaves).with_temperature_kelvin(650.0),
            );
            let _ = world.set_voxel(
                WorldPos { x: 9, y: 2, z: 3 },
                Voxel::VACUUM
                    .with_fluid(oxygen, 128)
                    .with_temperature_kelvin(293.0)
                    .with_pressure_pascal(STANDARD_ATMOSPHERE_PASCAL),
            );
            let _ = world.set_voxel(
                WorldPos { x: -1, y: 1, z: 2 },
                Voxel::VACUUM
                    .with_fluid(lava, 200)
                    .with_temperature_kelvin(1300.0),
            );
            let _ = world.set_voxel(
                WorldPos { x: 0, y: 1, z: 2 },
                Voxel::VACUUM
                    .with_fluid(water, 200)
                    .with_temperature_kelvin(400.0),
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
