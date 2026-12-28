use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::terrain::{FallingTerrain, TerrainUpdate};
use cosmos_core::voxel::Voxel;
use cosmos_physics::{GRAVITATIONAL_CONSTANT, GravityField, GravitySource};
use cosmos_voxel::VoxelWorld;
use glam::DVec3;

use super::{TerrainDynamics, local, neighbor, read, world_pos_to_dvec3};
use crate::config::{PHYSICS_SUBSTEP_DT_SECONDS, PHYSICS_SUBSTEPS};

const GROUND: WorldPos = WorldPos {
    x: 14,
    y: 15,
    z: 16,
};

fn gravity(center: WorldPos) -> GravityField {
    let mut field = GravityField::new();
    let radius = 5000.;
    let mass = radius * radius * 9.81 / GRAVITATIONAL_CONSTANT;
    field.insert(GravitySource::new(
        1,
        world_pos_to_dvec3(center),
        mass,
        radius,
    ));
    field
}

fn tick(
    system: &mut TerrainDynamics,
    world: &mut VoxelWorld,
    materials: &cosmos_core::material::MaterialRegistry,
    field: &GravityField,
) {
    system.begin_tick();
    for _ in 0..PHYSICS_SUBSTEPS {
        system.advance(world, materials, field, PHYSICS_SUBSTEP_DT_SECONDS);
    }
}

#[test]
fn columns_land_with_full_state_on_all_faces_and_replicate_in_order() {
    let mats = cosmos_compiled_assets::materials();
    let stone = mats.id_of("stone").unwrap();
    let sand = mats.id_of("sand").unwrap();
    let gravel = mats.id_of("gravel").unwrap();
    let snow = mats.id_of("snow").unwrap();
    let air = mats.id_of("air").unwrap();
    for up in Direction::all() {
        let at = |height| up.surface_offset(GROUND, 0, height, 0);
        let center = at(-5000);
        let field = gravity(center);
        let mut world = VoxelWorld::new();
        let mut system = TerrainDynamics::new(&mats, &cosmos_compiled_assets::vegetation());
        world.set_voxel(at(0), Voxel::solid(stone));
        let fill = Voxel::VACUUM
            .with_fluid(air, 123)
            .with_pressure_pascal(91_000.);
        world.set_voxel(at(1), fill);
        let grains = [sand, gravel, snow].map(|id| {
            Voxel::solid(id)
                .with_temperature_kelvin(264.5)
                .with_pressure_pascal(3_000.)
                .with_fluid(air, 5)
        });
        for (n, grain) in (6..).zip(grains) {
            world.set_voxel(at(n), grain);
            world.set_latent_heat_j(at(n), 0.125);
            system.placed.insert(at(n));
        }
        world.set_voxel(at(9), Voxel::solid(stone));
        system.edit(&mut world, &mats, center, at(5), stone);
        assert_eq!(system.motion.bodies.len(), 3);
        assert_eq!(world.get_voxel(at(9)), Voxel::solid(stone));
        assert!(system.placed.is_empty());
        let mut replica = TerrainDynamics::new(&mats, &cosmos_compiled_assets::vegetation());
        let mut mirror = VoxelWorld::new();
        let spawn = system.take_update(&world).unwrap();
        assert_eq!(spawn.edits.len(), 3);
        assert!(system.take_update(&world).is_none());
        replica.apply_update(&mut mirror, &spawn);
        let mut replay = TerrainDynamics::new(&mats, &cosmos_compiled_assets::vegetation());
        let mut other = VoxelWorld::new();
        other.set_voxel(at(0), Voxel::solid(stone));
        other.set_voxel(at(1), fill);
        let mut removals = 0;
        for frame in 0..40 {
            tick(&mut system, &mut world, &mats, &field);
            if frame == 0 {
                let pose = system.motion.bodies[0].pose;
                let delta = DVec3::from_array(pose.position_m) - world_pos_to_dvec3(at(6));
                let expected = field.acceleration_at(world_pos_to_dvec3(at(6)) + DVec3::splat(0.5))
                    * (0.5 * 0.05 * 0.05);
                assert!(
                    delta.distance(expected) < 1e-6,
                    "{up:?} {delta:?} vs {expected:?}"
                );
            }
            if frame == 5 {
                let saved: FallingTerrain =
                    bitcode::decode(&bitcode::encode(system.motion())).unwrap();
                replay.restore(saved);
                replica = TerrainDynamics::new(&mats, &cosmos_compiled_assets::vegetation());
                replica.apply_update(&mut mirror, &system.initial_update().unwrap());
            } else if frame > 5 {
                tick(&mut replay, &mut other, &mats, &field);
                assert_eq!(replay.motion(), system.motion());
            }
            let frame = system.take_update(&world).unwrap();
            assert_eq!(frame.spawned, [] as [cosmos_core::terrain::FallingBody; 0]);
            removals += frame.settled.len();
            let packet: TerrainUpdate = bitcode::decode(&bitcode::encode(&frame)).unwrap();
            replica.apply_update(&mut mirror, &packet);
            assert_eq!(replica.motion(), system.motion());
            if system.motion.bodies.is_empty() {
                break;
            }
        }
        assert_eq!(removals, 3, "landing on {up:?}");
        assert!(system.take_update(&world).is_none());
        for (n, grain) in (1..).zip(grains) {
            let cell = read(&world, &system.placed, at(n));
            assert_eq!(cell.voxel, grain);
            assert!(cell.placed);
            assert_eq!(cell.latent_heat_j.to_bits(), 0.125_f32.to_bits());
            assert_eq!(read(&mirror, &replica.placed, at(n)), cell);
            assert_eq!(read(&other, &replay.placed, at(n)), cell);
        }
        assert_eq!(world.get_voxel(at(6)), fill);
        assert_eq!(mirror.get_voxel(at(6)), fill);
    }
}

#[test]
fn oblique_gravity_moves_laterally_and_cannot_tunnel_through_a_floor() {
    let mats = cosmos_compiled_assets::materials();
    let stone = mats.id_of("stone").unwrap();
    let sand = mats.id_of("sand").unwrap();
    let center = WorldPos {
        x: -3000,
        y: -4000,
        z: 16,
    };
    let field = gravity(center);
    let mut world = VoxelWorld::new();
    let mut system = TerrainDynamics::new(&mats, &cosmos_compiled_assets::vegetation());
    let high = WorldPos {
        x: 20,
        y: 24,
        z: 16,
    };
    for x in 0..=28 {
        world.set_voxel(WorldPos { x, ..GROUND }, Voxel::solid(stone));
    }
    world.set_voxel(high, Voxel::solid(sand));
    system.edit(&mut world, &mats, center, high, 0);
    tick(&mut system, &mut world, &mats, &field);
    let pose = &mut system.motion.bodies[0].pose;
    assert!(pose.velocity_m_s[1] < pose.velocity_m_s[0] && pose.velocity_m_s[0] < 0.);
    pose.velocity_m_s = [-450., -600., 0.];
    tick(&mut system, &mut world, &mats, &field);
    assert_eq!(
        system.motion.bodies,
        [] as [cosmos_core::terrain::FallingBody; 0]
    );
    let foot = WorldPos {
        x: 14,
        y: 16,
        z: 16,
    };
    assert_eq!(world.get_voxel(foot).material, sand);
    assert_eq!(world.get_voxel(GROUND).material, stone);
}

#[test]
fn severed_limbs_keep_their_leaves_across_chunk_seams_but_do_not_uproot_neighbours() {
    let mats = cosmos_compiled_assets::materials();
    let stone = mats.id_of("stone").unwrap();
    let oak = cosmos_compiled_assets::vegetation()
        .get_by_name("oak")
        .unwrap()
        .clone();
    let wood = Voxel::solid(oak.trunk_material);
    let leaf = Voxel::solid(oak.leaf_material);
    let cut = WorldPos {
        x: 31,
        y: 30,
        z: 13,
    };
    let at = |x, y| Direction::PosY.surface_offset(cut, x, y, 0);
    let center = at(0, -5000);
    let mut system = TerrainDynamics::new(&mats, &cosmos_compiled_assets::vegetation());
    let mut world = VoxelWorld::new();
    for x in 0..=7 {
        world.set_voxel(at(x, -2), Voxel::solid(stone));
    }
    for y in -1..=2 {
        world.set_voxel(at(0, y), wood);
        world.set_voxel(at(6, y), wood);
    }
    world.set_voxel(at(1, 2), wood);
    for x in 2..6 {
        world.set_voxel(at(x, 2), leaf);
    }
    let tip = at(1, 3);
    world.set_voxel(tip, leaf.with_temperature_kelvin(283.5));
    world.set_voxel(cut, Voxel::VACUUM);
    system.edit(&mut world, &mats, center, cut, wood.material);
    assert_eq!(system.motion.bodies.len(), 1);
    let body = &system.motion.bodies[0];
    assert_eq!(body.cells.len(), 6);
    assert!(
        body.cells
            .iter()
            .any(|cell| cell.pos == local(tip, body.origin)
                && cell.voxel == leaf.with_temperature_kelvin(283.5))
    );
    assert_eq!(world.get_voxel(at(0, -1)), wood);
    assert_eq!(world.get_voxel(at(6, 2)), wood);
    assert_eq!(world.get_voxel(at(4, 2)), leaf);
    assert!(world.get_voxel(at(3, 2)).is_vacuum());
    for _ in 0..16 {
        tick(&mut system, &mut world, &mats, &gravity(center));
    }
    assert_eq!(
        system.motion.bodies,
        [] as [cosmos_core::terrain::FallingBody; 0]
    );
    assert_eq!(world.get_voxel(cut), wood);
    assert_eq!(
        world.get_voxel(at(1, 2)),
        leaf.with_temperature_kelvin(283.5)
    );
    assert_eq!(world.get_voxel(at(6, 2)), wood);
}

#[test]
fn placed_wood_is_not_a_tree_and_unknown_support_waits_for_streaming() {
    let mats = cosmos_compiled_assets::materials();
    let stone = mats.id_of("stone").unwrap();
    let wood = mats.id_of("wood").unwrap();
    let sand = mats.id_of("sand").unwrap();
    let mut system = TerrainDynamics::new(&mats, &cosmos_compiled_assets::vegetation());
    let mut world = VoxelWorld::new();
    let center = Direction::PosZ.surface_offset(GROUND, 0, -5000, 0);
    let beam = neighbor(GROUND, Direction::PosZ);
    system.placed.insert(beam);
    world.set_voxel(beam, Voxel::solid(wood));
    system.edit(&mut world, &mats, center, GROUND, wood);
    assert_eq!(
        system.motion.bodies,
        [] as [cosmos_core::terrain::FallingBody; 0]
    );
    let grain = WorldPos { z: 2, ..GROUND };
    world.set_voxel(grain, Voxel::solid(sand));
    system.edit(&mut world, &mats, center, grain, 0);
    let field = gravity(center);
    for _ in 0..24 {
        tick(&mut system, &mut world, &mats, &field);
    }
    let before = system.motion.bodies[0].pose;
    assert!(before.velocity_m_s[2] < 0.);
    assert_eq!(world.iter_chunks().count(), 1);
    world.set_voxel(WorldPos { z: -2, ..GROUND }, Voxel::solid(stone));
    for _ in 0..10 {
        tick(&mut system, &mut world, &mats, &field);
    }
    assert_eq!(
        system.motion.bodies,
        [] as [cosmos_core::terrain::FallingBody; 0]
    );
    assert_eq!(world.get_voxel(WorldPos { z: -1, ..GROUND }).material, sand);
}

#[test]
fn one_metre_fall_keeps_subvoxel_positions_and_uses_the_local_clock() {
    let mats = cosmos_compiled_assets::materials();
    let mut system = TerrainDynamics::new(&mats, &cosmos_compiled_assets::vegetation());
    let mut world = VoxelWorld::new();
    let up = Direction::NegX;
    let at = |height| up.surface_offset(GROUND, 0, height, 0);
    let center = at(-5000);
    let gravity = gravity(center);
    let grain = Voxel::solid(mats.id_of("sand").unwrap());
    world.set_voxel(GROUND, Voxel::solid(mats.id_of("stone").unwrap()));
    world.set_voxel(at(2), grain);
    system.edit(&mut world, &mats, center, at(2), 0);
    let mut last = world_pos_to_dvec3(at(2)).x;
    let expected = (2.0
        / gravity
            .acceleration_at(world_pos_to_dvec3(at(2)) + DVec3::splat(0.5))
            .length())
    .sqrt();
    for step in 1..=60 {
        system.advance(&mut world, &mats, &gravity, PHYSICS_SUBSTEP_DT_SECONDS);
        let Some(body) = system.motion.bodies.first() else {
            let elapsed = f64::from(step) * PHYSICS_SUBSTEP_DT_SECONDS;
            assert!((elapsed - expected).abs() <= PHYSICS_SUBSTEP_DT_SECONDS);
            assert_eq!(world.get_voxel(at(1)), grain);
            assert!(world.get_voxel(at(2)).is_vacuum());
            assert!(!system.occupies(at(1)));
            return;
        };
        assert!(system.occupies(at(1)) && system.occupies(at(2)));
        assert!(!system.occupies(at(0)));
        let x = body.pose.position_m[0];
        assert!(x > last && x < world_pos_to_dvec3(at(1)).x);
        last = x;
    }
    panic!("grain did not land within one second");
}

#[test]
fn landing_in_a_refilled_column_conserves_liquid_and_gas() {
    let mats = cosmos_compiled_assets::materials();
    let stone = Voxel::solid(mats.id_of("stone").unwrap());
    let sand = Voxel::solid(mats.id_of("sand").unwrap());
    let water = mats.id_of("water").unwrap();
    let air = mats.id_of("air").unwrap();
    let up = Direction::PosY;
    let at = |height| up.surface_offset(GROUND, 0, height, 0);
    let center = at(-5000);
    let field = gravity(center);
    for medium in [air, water] {
        let mut system = TerrainDynamics::new(&mats, &cosmos_compiled_assets::vegetation());
        let mut world = VoxelWorld::new();
        for h in 0..=5 {
            for d in Direction::all() {
                world.set_voxel(neighbor(at(h), d), stone);
            }
        }
        world.set_voxel(
            at(1),
            Voxel::VACUUM.with_fluid(medium, if medium == water { 255 } else { 110 }),
        );
        let gas = Voxel::VACUUM
            .with_fluid(air, 120)
            .with_temperature_kelvin(304.);
        for h in [2, 3] {
            world.set_voxel(at(h), gas);
        }
        world.set_voxel(at(4), sand);
        system.edit(&mut world, &mats, center, at(4), 0);
        // The surrounding gas has expanded into the original cell before impact.
        world.set_voxel(at(4), gas);
        let quantity = |world: &VoxelWorld, id| {
            (1..5)
                .map(|h| world.get_voxel(at(h)))
                .filter(|cell| cell.fluid_type == id)
                .map(|cell| u32::from(cell.fluid_level))
                .sum::<u32>()
        };
        let before = [water, air].map(|id| quantity(&world, id));
        for _ in 0..40 {
            tick(&mut system, &mut world, &mats, &field);
            if system.motion.bodies.is_empty() {
                break;
            }
        }
        assert!(system.motion.bodies.is_empty(), "stalled in {medium}");
        assert_eq!(world.get_voxel(at(1)), sand);
        assert_eq!([water, air].map(|id| quantity(&world, id)), before);
        assert_eq!(world.get_voxel(at(0)), stone);
        assert_eq!(world.get_voxel(at(5)), stone);
    }
}

#[test]
fn submerged_sand_displaces_water_around_a_roof_across_a_chunk_seam() {
    let mats = cosmos_compiled_assets::materials();
    let stone = Voxel::solid(mats.id_of("stone").unwrap());
    let grain = Voxel::solid(mats.id_of("sand").unwrap()).with_temperature_kelvin(288.0);
    let water = mats.id_of("water").unwrap();
    let full = Voxel::VACUUM.with_fluid(water, u8::MAX);
    // The only opening is past a bend in a bore on the negative X face.
    let up = Direction::NegX;
    let floor = WorldPos { x: 6, ..GROUND };
    let at = |h, side| up.surface_offset(floor, side, h, 0);
    let center = at(-5000, 0);
    let mut system = TerrainDynamics::new(&mats, &cosmos_compiled_assets::vegetation());
    let mut world = VoxelWorld::new();
    let shaft: Vec<_> = (1..=5)
        .map(|h| at(h, 0))
        .chain([at(5, 1), at(5, 2), at(6, 2), at(7, 2), at(8, 2)])
        .collect();
    for &pos in &shaft {
        for dir in Direction::all() {
            world.set_voxel(neighbor(pos, dir), stone);
        }
    }
    for &pos in &shaft {
        world.set_voxel(pos, full);
    }
    world.set_voxel(at(4, 0), grain);
    system.edit(&mut world, &mats, center, at(4, 0), 0);
    assert_eq!(system.motion.bodies.len(), 1);
    world.set_voxel(at(4, 0), full);
    let field = gravity(center);
    // A sealed, saturated cavity cannot lose mass to make room.
    for _ in 0..40 {
        tick(&mut system, &mut world, &mats, &field);
    }
    assert_eq!(system.motion.bodies.len(), 1);
    assert!(shaft.iter().all(|&p| world.get_voxel(p) == full));
    let surface = at(8, 2);
    assert_ne!(surface.to_chunk_and_local().0, floor.to_chunk_and_local().0);
    world.set_voxel(surface, Voxel::VACUUM);
    tick(&mut system, &mut world, &mats, &field);
    assert_eq!(
        system.motion.bodies,
        [] as [cosmos_core::terrain::FallingBody; 0]
    );
    assert_eq!(world.get_voxel(at(1, 0)), grain);
    assert_eq!(world.get_voxel(at(6, 0)), stone);
    assert!(shaft[1..].iter().all(|&p| world.get_voxel(p) == full));
    let update = system.take_update(&world).unwrap();
    assert!(
        update
            .edits
            .iter()
            .any(|c| c.pos == surface && c.voxel == full)
    );
}

#[test]
fn a_sealed_shaft_uses_partial_liquid_capacity_without_losing_heat() {
    let mats = cosmos_compiled_assets::materials();
    let stone = Voxel::solid(mats.id_of("stone").unwrap());
    let sand = Voxel::solid(mats.id_of("sand").unwrap());
    let water = mats.id_of("water").unwrap();
    let up = Direction::PosZ;
    let at = |h| up.surface_offset(GROUND, 0, h, 0);
    let center = at(-5000);
    let mut world = VoxelWorld::new();
    let mut system = TerrainDynamics::new(&mats, &cosmos_compiled_assets::vegetation());
    for h in 1..=5 {
        for dir in Direction::all() {
            world.set_voxel(neighbor(at(h), dir), stone);
        }
    }
    let full = Voxel::VACUUM.with_fluid(water, u8::MAX);
    for h in 1..=5 {
        world.set_voxel(at(h), full);
    }
    world.set_voxel(at(3), sand);
    system.edit(&mut world, &mats, center, at(3), 0);
    world.set_voxel(at(3), full);
    // Two partial cells total one metre of water with a 2:1 heat-capacity ratio.
    world.set_voxel(at(4), Voxel::new(0, water, 170, 285.0, 0.0));
    world.set_voxel(at(5), Voxel::new(0, water, 85, 300.0, 0.0));
    let field = gravity(center);
    for _ in 0..40 {
        tick(&mut system, &mut world, &mats, &field);
    }
    assert_eq!(
        system.motion.bodies,
        [] as [cosmos_core::terrain::FallingBody; 0]
    );
    assert_eq!(world.get_voxel(at(1)), sand);
    let mut temperatures = Vec::new();
    for h in 2..=5 {
        let liquid = world.get_voxel(at(h));
        assert_eq!(liquid.fluid_type, water);
        assert_eq!(liquid.fluid_level, u8::MAX);
        temperatures.push(liquid.temperature_kelvin());
    }
    assert!(temperatures.contains(&290.0));
    assert_eq!(world.get_voxel(at(6)), stone);
}

#[test]
fn severing_a_dry_stem_releases_water_beside_its_tip_across_a_chunk_boundary() {
    use crate::simulation::AuthoritativeSimulation;
    use cosmos_core::coord::CHUNK_SIZE_I64;
    use cosmos_simulate::SimKind;
    let mats = cosmos_compiled_assets::materials();
    let planets = cosmos_compiled_assets::planets();
    let planet = planets.get_by_name("start").unwrap();
    let vegetation = cosmos_compiled_assets::vegetation();
    let config = crate::config::SimulationConfig::default();
    let mut sim = AuthoritativeSimulation::new(
        &mats,
        planet,
        &cosmos_compiled_assets::biomes(),
        &vegetation,
        &planets,
        &config,
    )
    .unwrap();
    let mut world = VoxelWorld::new();
    let tip = WorldPos {
        x: CHUNK_SIZE_I64 - 1,
        y: planet.center.y + planet.radius + 3,
        z: 10,
    };
    let below = |pos| neighbor(pos, Direction::NegY);
    let cut = below(below(tip));
    let reservoir = neighbor(tip, Direction::PosX);
    let stone = Voxel::solid(mats.id_of("stone").unwrap());
    let wood = Voxel::solid(vegetation.get_by_name("birch").unwrap().trunk_material);
    let water = mats.id_of("water").unwrap();
    world.set_voxel(below(cut), stone);
    for pos in [cut, below(tip), tip] {
        world.set_voxel(pos, wood);
    }
    // A covered pocket whose only outlet is the upper stem on the other
    // side of the seam. The cut itself has no liquid neighbour.
    for dir in Direction::all() {
        let pos = neighbor(reservoir, dir);
        if pos != tip {
            world.set_voxel(pos, stone);
        }
    }
    let full = Voxel::new(0, water, u8::MAX, 293., 101_325.);
    world.set_voxel(reservoir, full);
    let previous = world.set_voxel(cut, Voxel::VACUUM);
    sim.wake_voxel_simulation(&world, &mats, cut, previous);
    assert!(sim.active_chunks.iter(SimKind::Fluid).next().is_none());
    sim.terrain_edited(&mut world, &mats, cut, previous);
    assert_eq!(sim.terrain.motion().bodies[0].cells.len(), 2);
    for pos in [tip, reservoir] {
        assert!(
            sim.active_chunks
                .is_active(SimKind::Fluid, pos.to_chunk_and_local().0)
        );
    }
    sim.step_voxel_simulation(
        &mut world,
        &mats,
        planet,
        &config,
        planet.seed,
        1,
        std::iter::empty(),
        None,
    );
    let inflow = world.get_voxel(tip);
    assert_eq!(inflow.fluid_type, water);
    assert!(inflow.fluid_level > 0);
    let remaining = world.get_voxel(reservoir);
    let volume = |v: Voxel| cosmos_core::voxel::decode_liquid_fraction(v.fluid_level);
    assert!((volume(inflow) + volume(remaining) - volume(full)).abs() < f64::EPSILON);
}

#[test]
fn a_burned_limb_and_its_crown_detach_when_ash_slides_away() {
    // Keep the ashes below their melting point.
    burn_limb(150_000.0);
}

#[test]
fn a_burned_limb_and_its_crown_detach_when_ash_melts() {
    burn_limb(cosmos_simulate::BurningStepConfig::default().combustion_enthalpy_j_per_kg);
}

fn burn_limb(heat_j_per_kg: f64) {
    use crate::simulation::AuthoritativeSimulation;
    use cosmos_simulate::SimKind;
    let mats = cosmos_compiled_assets::materials();
    let planets = cosmos_compiled_assets::planets();
    let planet = planets.get_by_name("start").unwrap();
    let mut config = crate::config::SimulationConfig::default();
    // Exhaust a cubic metre of wood in one test tick with one oxygen cell.
    config.burning.burn_rate_fraction_per_s = 1.0 / config.burning.dt_seconds;
    config.burning.stoich_o2_per_fuel_mass = 0.001;
    config.burning.fuel_heat_fraction = 1.0;
    config.burning.combustion_enthalpy_j_per_kg = heat_j_per_kg;
    let mut sim = AuthoritativeSimulation::new(
        &mats,
        planet,
        &cosmos_compiled_assets::biomes(),
        &cosmos_compiled_assets::vegetation(),
        &planets,
        &config,
    )
    .unwrap();
    let up = Direction::PosY;
    let at = |height| up.surface_offset(planet.center, 8, planet.radius + height, 8);
    let stone = Voxel::solid(mats.id_of("stone").unwrap());
    let vegetation = cosmos_compiled_assets::vegetation();
    let birch = vegetation.get_by_name("birch").unwrap();
    let wood = Voxel::solid(birch.trunk_material);
    let leaf = Voxel::solid(birch.leaf_material);
    let mut world = VoxelWorld::new();
    world.set_voxel(at(0), stone);
    world.set_voxel(at(1), wood.with_temperature_kelvin(700.0));
    world.set_voxel(at(2), wood);
    world.set_voxel(at(3), leaf);
    let adjacent = neighbor(at(1), Direction::PosX);
    world.set_voxel(
        adjacent,
        Voxel::VACUUM
            .with_fluid(mats.id_of("oxygen").unwrap(), u8::MAX)
            .with_temperature_kelvin(293.0)
            .with_pressure_pascal(101_325.0),
    );
    let chunk = at(1).to_chunk_and_local().0;
    sim.active_chunks.activate(SimKind::Burning, chunk);
    let step = |sim: &mut AuthoritativeSimulation, world: &mut VoxelWorld, tick| {
        sim.step_voxel_simulation(
            world,
            &mats,
            planet,
            &config,
            planet.seed,
            tick,
            std::iter::empty(),
            None,
        )
    };
    step(&mut sim, &mut world, 1);
    let ash = mats.id_of("ash").unwrap();
    assert_eq!(world.get_voxel(at(1)).material, ash);
    assert_eq!(
        sim.terrain.motion().bodies,
        [] as [cosmos_core::terrain::FallingBody; 0]
    );
    let burned = sim.terrain.take_update(&world).unwrap();
    assert!(
        burned
            .edits
            .iter()
            .any(|c| c.pos == at(1) && c.voxel.material == ash)
    );
    // The pedestal no longer supports the crown after the second tick.
    step(&mut sim, &mut world, 2);
    assert_eq!(world.get_voxel(at(1)).material, 0);
    let bodies = &sim.terrain.motion().bodies;
    let crown = bodies
        .iter()
        .find(|b| b.cells.len() == 2)
        .expect("unsupported crown");
    assert!(
        crown
            .cells
            .iter()
            .any(|c| c.voxel.material == wood.material)
    );
    assert!(
        crown
            .cells
            .iter()
            .any(|c| c.voxel.material == leaf.material)
    );
    assert_eq!(world.get_voxel(at(2)).material, 0);
    assert_eq!(world.get_voxel(at(3)).material, 0);
    assert_eq!(world.get_voxel(at(0)).material, stone.material);
}

#[test]
fn two_worlds_keep_their_own_gravity_when_the_observer_changes_planet() {
    use crate::simulation::AuthoritativeSimulation;
    let mats = cosmos_compiled_assets::materials();
    let planets = cosmos_compiled_assets::planets();
    let start = planets.get_by_name("start").unwrap();
    let desert = planets.get_by_name("desert").unwrap();
    let config = crate::config::SimulationConfig::default();
    let mut sim = AuthoritativeSimulation::new(
        &mats,
        start,
        &cosmos_compiled_assets::biomes(),
        &cosmos_compiled_assets::vegetation(),
        &planets,
        &config,
    )
    .unwrap();
    let mut world = VoxelWorld::new();
    let sand = Voxel::solid(mats.id_of("sand").unwrap());
    for (planet, up) in [(start, Direction::PosY), (desert, Direction::NegZ)] {
        let base = up.surface_offset(planet.center, 0, planet.radius, 0);
        world.set_voxel(base, Voxel::solid(mats.id_of("stone").unwrap()));
        let high = up.surface_offset(base, 0, 3, 0);
        world.set_voxel(high, sand);
        sim.terrain_edited(&mut world, &mats, high, Voxel::VACUUM);
    }
    assert_eq!(sim.step_physics(&mut world, &mats, desert, &config), 2);
    let bodies = &sim.terrain.motion().bodies;
    assert!(bodies[0].pose.velocity_m_s[1] < 0.);
    assert!(bodies[1].pose.velocity_m_s[2] > 0.);
    for _ in 0..20 {
        sim.step_physics(&mut world, &mats, start, &config);
    }
    assert_eq!(
        sim.terrain.motion().bodies,
        [] as [cosmos_core::terrain::FallingBody; 0]
    );
    for (planet, up) in [(start, Direction::PosY), (desert, Direction::NegZ)] {
        assert_eq!(
            world.get_voxel(up.surface_offset(planet.center, 0, planet.radius + 1, 0)),
            sand
        );
    }
}

#[test]
fn a_generated_birch_keeps_every_branch_and_leaf_through_a_cut_and_landing() {
    use cosmos_core::coord::ChunkCoord;
    use cosmos_planet::vegetation::{generate_tree_skeleton, rasterise_tree_in_chunk};
    use rustc_hash::FxHashSet;

    let mats = cosmos_compiled_assets::materials();
    let vegetation = cosmos_compiled_assets::vegetation();
    let birch = vegetation.get_by_name("birch").unwrap();
    let mut system = TerrainDynamics::new(&mats, &vegetation);
    let anchor = WorldPos {
        x: 32,
        y: 30,
        z: 32,
    };
    let center = Direction::PosY.surface_offset(anchor, 0, -5000, 0);
    let tree = generate_tree_skeleton(birch, 1, anchor);
    let mut world = VoxelWorld::new();
    let mut positions = FxHashSet::default();
    for x in 0..2 {
        for y in 0..2 {
            for z in 0..2 {
                let coord = ChunkCoord { x, y, z };
                world.insert_chunk(cosmos_voxel::ChunkData::new(coord));
                rasterise_tree_in_chunk(
                    &tree,
                    anchor,
                    ([1., 0., 0.], [0., 1., 0.], [0., 0., 1.]),
                    birch.trunk_material,
                    birch.leaf_material,
                    coord,
                    |_, p, material, stem| {
                        if stem || world.get_voxel(p).is_vacuum() {
                            positions.insert(p);
                            world.set_voxel(p, Voxel::solid(material));
                        }
                    },
                );
            }
        }
    }
    let stone = Voxel::solid(mats.id_of("stone").unwrap());
    for &p in &positions {
        if p.y == anchor.y {
            world.set_voxel(neighbor(p, Direction::NegY), stone);
        }
    }
    let mut cuts: Vec<_> = positions
        .iter()
        .copied()
        .filter(|p| p.y == anchor.y + 1 && world.get_voxel(*p).material == birch.trunk_material)
        .collect();
    cuts.sort_unstable_by_key(|p| (p.x, p.z));
    assert_ne!(cuts, [] as [cosmos_core::coord::WorldPos; 0]);
    let counts = |world: &VoxelWorld| {
        [birch.trunk_material, birch.leaf_material].map(|mat| {
            world
                .iter_chunks()
                .map(|(_, chunk)| chunk.material.iter().filter(|&&m| m == mat).count())
                .sum::<usize>()
        })
    };
    let [wood, leaves] = counts(&world);
    let remaining = [wood - cuts.len(), leaves];
    for cut in cuts {
        let before = world.set_voxel(cut, Voxel::VACUUM);
        system.edit(&mut world, &mats, center, cut, before.material);
    }
    let mut totals = counts(&world);
    let mut crossed = FxHashSet::default();
    for body in &system.motion.bodies {
        for cell in body.cells.iter() {
            let p = super::translate(body.origin, cell.pos);
            assert!(world.get_voxel(p).is_vacuum());
            crossed.insert(p.to_chunk_and_local().0);
            totals[usize::from(cell.voxel.material == birch.leaf_material)] += 1;
        }
    }
    assert!(crossed.len() > 1);
    assert!(system.motion.bodies.iter().any(|b| {
        b.cells
            .iter()
            .any(|c| c.voxel.material == birch.leaf_material)
            && b.cells
                .iter()
                .any(|c| c.voxel.material == birch.trunk_material)
    }));
    assert_eq!(totals, remaining);
    let field = gravity(center);
    for _ in 0..40 {
        tick(&mut system, &mut world, &mats, &field);
    }
    assert_eq!(
        system.motion.bodies,
        [] as [cosmos_core::terrain::FallingBody; 0]
    );
    assert_eq!(counts(&world), remaining);
}
