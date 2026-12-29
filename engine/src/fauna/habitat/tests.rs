use cosmos_compiled_assets as assets;

use super::*;
use crate::fauna::terrain::{self, HabitatTerrain};

const ORIGIN: WorldPos = WorldPos {
    x: 8,
    y: 5010,
    z: 8,
};

fn offset(x: i64, z: i64) -> WorldPos {
    Direction::PosY.surface_offset(ORIGIN, x, 0, z)
}

struct Habitat {
    world: GameWorld,
    planet: PlanetDef,
    materials: MaterialRegistry,
    items: ItemRegistry,
    behaviour: HabitatBehaviour,
    weather: WeatherState,
}

impl Habitat {
    fn new(name: &str) -> Self {
        let planets = assets::planets();
        let planet = planets.get_by_name(name).unwrap().clone();
        let world = GameWorld::new(
            planets,
            assets::biomes(),
            assets::vegetation(),
            assets::pois(),
            assets::creatures(),
            assets::behaviors(),
        );
        let behaviour = HabitatBehaviour::new(&world);
        Self {
            world,
            planet,
            materials: assets::materials(),
            items: assets::items(),
            behaviour,
            weather: WeatherState::new(),
        }
    }

    fn step(
        &mut self,
        tick: u64,
        hz: u32,
        players: &[FaunaPlayerTarget],
        animals: &[(HabitatActor<'_>, HabitatState)],
    ) -> Vec<HabitatStep> {
        self.behaviour.step(
            &HabitatTick {
                world: &self.world,
                weather: &self.weather,
                planet: &self.planet,
                materials: &self.materials,
                items: &self.items,
                players,
                tick,
                rate: NonZeroU32::new(hz).unwrap(),
            },
            animals,
        )
    }

    fn solid(&mut self, pos: WorldPos, name: &str) {
        let material = self.materials.id_of(name).unwrap();
        let _ = self
            .world
            .voxels_mut()
            .set_voxel(pos, Voxel::solid(material));
    }

    fn terrain(&mut self) -> HabitatTerrain<'_, impl Fn(WorldPos) -> bool> {
        HabitatTerrain {
            rate: crate::config::TICK_RATE,
            world: &mut self.world,
            planet: &self.planet,
            materials: &self.materials,
            occupied: |_| false,
        }
    }
}

fn actor(def: &CreatureDef, id: u64, position: WorldPos) -> HabitatActor<'_> {
    HabitatActor {
        id,
        def,
        pose: ActorPose {
            position,
            facing: Direction::PosZ,
            eye_height: def.senses.eye_height_m,
        },
        home: position,
        health: def.stats.max_health,
    }
}

fn player(position: WorldPos) -> FaunaPlayerTarget {
    FaunaPlayerTarget {
        id: 42,
        position,
        armor: 0.0,
    }
}

#[test]
fn scent_washes_out_at_the_track_and_wind_is_tangent_at_the_animal() {
    let mut env = Habitat::new("start");
    let params = crate::AuthoritativeSimulation::weather_planet_params(&env.planet);
    let dry = WorldPos {
        x: 0,
        y: env.planet.radius,
        z: 0,
    };
    let wet = WorldPos {
        x: env.planet.radius,
        y: 0,
        z: 0,
    };
    env.weather.set_cloud_water_at_dir(
        glam::Vec3::X,
        params.spin_axis(),
        2.0 * params.saturation_threshold_kg_m2,
    );
    // The updraft over the storm cannot carry a scent along the ground.
    env.weather
        .wind
        .insert(wet.to_chunk_and_local().0, glam::Vec3::new(9.0, 4.0, 0.0));
    assert_eq!(
        scent_field(&env.planet, &env.weather)(wet).wind_velocity_mps,
        glam::Vec3::Y * 4.0
    );
    env.behaviour.tracks.deposit(1, dry, 0);
    env.behaviour.tracks.deposit(2, wet, 0);
    for tick in 1..=20 {
        let _ = env.step(tick, 20, &[], &[]);
    }
    let tracks = env.behaviour.tracks.samples();
    assert!((tracks[0].strength - 0.9).abs() < 1e-5);
    assert!((tracks[1].strength - 0.5).abs() < 1e-5);
    for tick in 21..=40 {
        let _ = env.step(tick, 20, &[], &[]);
    }
    let tracks = env.behaviour.tracks.samples();
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].pos, dry);
}

#[test]
fn yield_rolls_are_independent_replayable_and_respect_probability_bounds() {
    let env = Habitat::new("start");
    let mut def = env.world.creatures().get_by_name("wolf").unwrap().clone();
    let wolf = actor(&def, 1, ORIGIN);
    let pose = wolf.pose;
    let mut observed = [false; 4];
    for tick in 1..=128 {
        let roll = || creature_death(&env.planet, tick, 1, pose, &def);
        let death = roll();
        assert_eq!(death.drops, roll().drops);
        let present = |i| usize::from(death.drops.contains(&def.drops[i]));
        observed[present(0) + 2 * present(1)] = true;
    }
    assert!(observed.into_iter().all(|seen| seen));
    def.drops[0].chance = 0.0;
    def.drops[1].chance = 1.0;
    for id in 1..=16 {
        let death = creature_death(&env.planet, 1, id, pose, &def);
        assert_eq!(death.drops, [def.drops[1]]);
    }
}

#[test]
fn physiology_and_step_counts_follow_elapsed_seconds() {
    let creatures = assets::creatures();
    let wolf = actor(creatures.get_by_name("wolf").unwrap(), 1, ORIGIN);
    let boar = actor(creatures.get_by_name("boar").unwrap(), 2, offset(2, 0));
    let simulate = |hz: u32| {
        let mut env = Habitat::new("start");
        let mut animals = [
            (wolf, HabitatState::default()),
            (boar, HabitatState::default()),
        ];
        let mut counts = [0_u32; 2];
        for tick in 1..=2 * u64::from(hz) {
            for (i, step) in env.step(tick, hz, &[], &animals).into_iter().enumerate() {
                animals[i].1 = step.state;
                counts[i] += u32::from(step.due);
            }
        }
        assert_eq!(counts, [13, 10]);
        animals.map(|(_, state)| state.needs)
    };
    for (a, b) in simulate(20).into_iter().zip(simulate(40)) {
        assert!((a.hunger - b.hunger).abs() < 1e-5);
        assert!((a.thirst - b.thirst).abs() < 1e-5);
        assert!((a.fatigue - b.fatigue).abs() < 1e-5);
        assert!((a.thirst - 0.205).abs() < 1e-5);
    }
}

#[test]
fn browsers_share_one_meal_between_competing_intents_and_cannot_reach_through_rock() {
    let creatures = assets::creatures();
    let def = creatures.get_by_name("boar").unwrap();
    let mut env = Habitat::new("start");
    let mut hungry = HabitatState::default();
    hungry.needs.hunger = 0.85;
    let animals = [
        (actor(def, 1, ORIGIN), hungry),
        (actor(def, 5, offset(2, 0)), hungry),
    ];
    let meal = offset(1, 0);
    for leaves in ["leaves", "mangrove_leaves", "frost_needles"] {
        env.solid(meal, leaves);
        let mut steps = env.step(1, 20, &[], &animals);
        assert!(steps.iter().all(|step| step.food.is_some()));
        assert_eq!(steps[0].consume(&mut env.world), Some(meal));
        assert_eq!(steps[1].consume(&mut env.world), None);
        assert!(steps[0].state.needs.hunger < 0.5);
        assert!(steps[1].state.needs.hunger > 0.8);
    }
    env.solid(meal, "stone");
    env.solid(offset(0, 1), "stone");
    env.solid(offset(1, 1), "leaves");
    let mut step = env.step(1, 20, &[], &animals[..1]).remove(0);
    assert_eq!(step.consume(&mut env.world), None);
    assert_eq!(step.destination, Some(offset(1, 1)));
}

#[test]
fn rest_yields_to_danger_and_liquid_water_quenches_thirst() {
    let creatures = assets::creatures();
    let boar = actor(creatures.get_by_name("boar").unwrap(), 1, ORIGIN);
    let mut env = Habitat::new("start");
    let mut state = HabitatState::default();
    state.needs.fatigue = 0.9;
    let sleep = env.step(1, 20, &[], &[(boar, state)]).remove(0);
    assert!(sleep.state.resting && sleep.destination.is_none());
    let awake = env
        .step(5, 20, &[player(offset(0, 3))], &[(boar, sleep.state)])
        .remove(0);
    assert!(awake.state.threatened && !awake.state.resting);
    assert!(awake.destination.unwrap().z < ORIGIN.z);
    state.needs.fatigue = 0.0;
    state.needs.thirst = 0.85;
    let pond = offset(1, 0);
    env.solid(pond, "water");
    assert!(env.step(9, 20, &[], &[(boar, state)])[0].state.needs.thirst > 0.8);
    let water = env.materials.id_of("water").unwrap();
    let _ = env
        .world
        .voxels_mut()
        .set_voxel(pond, Voxel::new(0, water, u8::MAX, 285.0, 101_325.0));
    let drink = env.step(13, 20, &[], &[(boar, state)]).remove(0);
    assert!(drink.state.needs.thirst < 0.3);
    assert!(drink.destination.is_none());
}

#[test]
fn turning_away_does_not_send_a_fleeing_animal_back_to_the_player() {
    use cosmos_core::creature::creature_display_material_runtime;

    let creatures = assets::creatures();
    for species in ["wolf", "boar"] {
        let def = creatures.get_by_name(species).unwrap();
        let mut env = Habitat::new("start");
        for z in -8..=0 {
            env.solid(Direction::PosY.surface_offset(ORIGIN, 0, -1, z), "grass");
        }
        let mut animal = actor(def, 1, ORIGIN);
        let marker = creature_display_material_runtime(def, env.planet.surface_material);
        terrain::occupy(&mut env.world, ORIGIN, marker, def, &env.materials);
        let mut state = HabitatState::default();
        let observer = player(offset(0, 3));
        let mut steps = 0;
        for tick in 1..=40 {
            let step = env
                .step(tick, 20, &[observer], &[(animal, state)])
                .remove(0);
            state = step.state;
            if !step.due {
                continue;
            }
            let goal = step.destination.unwrap();
            assert_eq!(goal, offset(0, -8));
            state
                .stride(
                    &mut env.terrain(),
                    tick,
                    def,
                    &mut animal.pose,
                    marker,
                    goal,
                )
                .unwrap();
            steps += 1;
            assert_eq!(animal.pose.position, offset(0, -steps));
            assert_eq!(animal.pose.facing, Direction::NegZ);
            if animal.pose.position == goal {
                break;
            }
        }
        assert_eq!(steps, 8);
        assert!(state.retreat.is_none());
    }
}

#[test]
fn a_new_threat_redirects_a_retreat_and_a_blocked_route_expires() {
    let creatures = assets::creatures();
    let def = creatures.get_by_name("boar").unwrap();
    let boar = actor(def, 1, ORIGIN);
    let mut env = Habitat::new("start");
    let first = env
        .step(
            1,
            20,
            &[player(offset(0, 3))],
            &[(boar, HabitatState::default())],
        )
        .remove(0);
    assert_eq!(first.destination, Some(offset(0, -8)));
    // The player steps behind the boar, outside its field of view.
    let alert = env
        .step(5, 20, &[player(offset(0, -3))], &[(boar, first.state)])
        .remove(0);
    assert_eq!(alert.destination, Some(offset(0, 8)));
    let mut state = alert.state;
    // No floor here. The boar must give up even when no stride succeeds.
    for tick in (5..=33).step_by(4) {
        assert!(state.retreat.is_some());
        assert_eq!(
            state.stride_target(&mut env.terrain(), tick, def, ORIGIN, offset(0, 8)),
            None
        );
    }
    assert!(state.retreat.is_none());
}

#[test]
fn pack_hunts_when_hungry_and_cannot_bite_through_cover_or_on_every_stride() {
    let creatures = assets::creatures();
    let wolf = actor(creatures.get_by_name("wolf").unwrap(), 1, ORIGIN);
    let mut env = Habitat::new("start");
    let target = player(offset(0, 2));
    let mut state = HabitatState::default();
    let alert = env.step(1, 20, &[target], &[(wolf, state)]).remove(0);
    assert!(alert.strike.is_none() && alert.destination.unwrap().z < ORIGIN.z);
    state.needs.hunger = 0.8;
    let mut strikes = Vec::new();
    for tick in 1..=40 {
        let step = env.step(tick, 20, &[target], &[(wolf, state)]).remove(0);
        state = step.state;
        if let Some((victim, damage)) = step.strike {
            assert_eq!(victim, target.position);
            assert!(damage > 0.0);
            strikes.push(tick);
        }
    }
    assert_eq!(strikes.len(), 2);
    assert!(strikes[1] - strikes[0] >= 20);
    env.solid(offset(0, 1), "stone");
    let wounded = HabitatActor {
        health: wolf.health * 0.9,
        ..wolf
    };
    let tracked = env
        .step(41, 20, &[target], &[(wounded, HabitatState::default())])
        .remove(0);
    assert!(tracked.strike.is_none());
    assert_eq!(tracked.destination, Some(target.position));
    let heard = env
        .step(45, 20, &[player(offset(0, 3))], &[(wounded, tracked.state)])
        .remove(0);
    assert_eq!(heard.destination, Some(offset(0, 3)));
    assert!(heard.state.threatened && heard.strike.is_none());
}

#[test]
fn calls_reach_an_off_stride_pack_member_once_in_stable_order() {
    let creatures = assets::creatures();
    let def = creatures.get_by_name("wolf").unwrap();
    let mut hunter = HabitatState::default();
    hunter.needs.hunger = 0.9;
    let mut ally = actor(def, 2, ORIGIN);
    ally.pose.facing = Direction::NegZ;
    let mut pack = [
        (actor(def, 41, offset(2, 0)), hunter),
        (actor(def, 1, offset(-2, 0)), hunter),
        (ally, HabitatState::default()),
    ];
    for _ in 0..2 {
        let mut env = Habitat::new("start");
        let call = env.step(1, 20, &[player(offset(0, 4))], &pack).remove(2);
        assert!(!call.due);
        assert_eq!(call.state.rally, Some(offset(-2, 0)));
        let follow = env.step(4, 20, &[], &[(ally, call.state)]).remove(0);
        assert_eq!(follow.destination, Some(offset(-2, 0)));
        assert_eq!(follow.state.rally, None);
        pack.swap(0, 1);
    }
}

#[test]
fn buried_worm_waits_for_vibrations_and_emerges_without_consuming_the_dune() {
    let creatures = assets::creatures();
    let def = creatures.get_by_name("sand_worm").unwrap();
    let mut env = Habitat::new("desert");
    let home = WorldPos {
        x: env.planet.center.x + env.planet.radius,
        y: 0,
        z: 0,
    };
    let up = env.planet.surface_up(home);
    assert_eq!(up, Direction::PosX);
    let sand = up.surface_offset(home, 0, -1, 0);
    let branch = up.surface_offset(home, 0, -1, 1);
    let air = Voxel::new(0, env.materials.id_of("air").unwrap(), 180, 318.0, 68_000.0);
    let _ = env.world.voxels_mut().set_voxel(home, air);
    env.solid(sand, "sand");
    env.solid(branch, "wood");
    let grain = env.world.voxels().get_voxel(sand);
    let marker = def.drops[0].material;
    assert_eq!(
        terrain::occupy(&mut env.world, home, marker, def, &env.materials),
        marker
    );
    let mut worm = actor(def, 1, home);
    let hide = env
        .step(1, 20, &[], &[(worm, HabitatState::default())])
        .remove(0);
    assert_eq!(hide.destination, Some(sand));
    assert_eq!(env.terrain().next_step(def, home, sand), Some(sand));
    assert_eq!(terrain::vacate(&mut env.world, home, marker), 0);
    assert_eq!(env.world.voxels().get_voxel(home), air);
    assert_eq!(
        terrain::occupy(&mut env.world, sand, marker, def, &env.materials),
        grain.material
    );
    assert_eq!(env.terrain().next_step(def, sand, branch), None);
    worm.pose.position = sand;
    let bystander = player(up.surface_offset(home, 0, 0, 2));
    let wait = env
        .step(6, 20, &[bystander], &[(worm, hide.state)])
        .remove(0);
    assert!(wait.due && wait.strike.is_none() && wait.destination.is_none());
    let footfall = player(up.surface_offset(home, 0, 0, 1));
    let rise = env
        .step(10, 20, &[footfall], &[(worm, wait.state)])
        .remove(0);
    assert!(rise.due && rise.strike.is_none());
    assert_eq!(rise.destination, Some(home));
    assert_eq!(env.terrain().next_step(def, sand, home), Some(home));
    assert_eq!(
        terrain::vacate(&mut env.world, sand, marker),
        grain.material
    );
    assert_eq!(env.world.voxels().get_voxel(sand), grain);
    assert_eq!(
        crate::fauna::step_facing(&env.planet, sand, home, worm.pose.facing),
        Direction::PosZ
    );
    worm.pose.position = home;
    assert!(
        env.step(15, 20, &[footfall], &[(worm, rise.state)])[0]
            .strike
            .is_some()
    );
}

#[test]
fn support_at_a_chunk_boundary_does_not_make_unknown_space_traversable() {
    use cosmos_core::coord::CHUNK_SIZE;
    let animals = assets::creatures();
    let def = animals.get_by_name("wolf").unwrap();
    let edge = i64::try_from(CHUNK_SIZE).unwrap();
    let boundary = (ORIGIN.y.div_euclid(edge) + 1) * edge;
    for y in [boundary - 1, boundary] {
        let mut env = Habitat::new("start");
        let start = WorldPos { y, ..ORIGIN };
        let dest = WorldPos {
            x: start.x + 1,
            ..start
        };
        env.solid(WorldPos { y: y - 1, ..dest }, "stone");
        let chunks = env.world.voxels().len();
        assert_eq!(env.terrain().next_step(def, start, dest), None);
        assert_eq!(env.world.voxels().len(), chunks);
        let (coord, _) = WorldPos {
            y: boundary,
            ..dest
        }
        .to_chunk_and_local();
        let _ = env.world.voxels_mut().get_or_create_chunk(coord);
        assert_eq!(env.terrain().next_step(def, start, dest), Some(dest));
    }
}

#[test]
fn a_swimmer_enters_the_top_wet_cell_and_a_boar_stays_on_the_bank() {
    let mut env = Habitat::new("start");
    let animals = assets::creatures();
    let wolf = animals.get_by_name("wolf").unwrap();
    let boar = animals.get_by_name("boar").unwrap();
    let up = Direction::PosY;
    let wet = up.surface_offset(ORIGIN, 1, -1, 0);
    let water = env.materials.id_of("water").unwrap();
    env.solid(up.surface_offset(ORIGIN, 0, -1, 0), "grass");
    let _ = env
        .world
        .voxels_mut()
        .set_voxel(wet, Voxel::VACUUM.with_fluid(water, u8::MAX));
    assert_eq!(
        env.terrain().next_step(wolf, ORIGIN, offset(1, 0)),
        Some(wet)
    );
    assert_eq!(env.terrain().next_step(boar, ORIGIN, offset(1, 0)), None);
    assert_eq!(env.terrain().next_step(wolf, wet, ORIGIN), Some(ORIGIN));
}

#[test]
fn walkers_detour_around_trunks_and_follow_the_surface_to_a_waypoint() {
    let mut env = Habitat::new("start");
    let animals = assets::creatures();
    let def = animals.get_by_name("wolf").unwrap();
    let up = Direction::PosY;
    let start = WorldPos {
        x: 2,
        y: ORIGIN.y,
        z: 0,
    };
    let at = |x, y, z| up.surface_offset(start, x, y, z);
    for x in 0..=5 {
        for z in 0..=1 {
            // A bank drops by one metre behind the trunk.
            env.solid(at(x, if x < 3 { -1 } else { -2 }, z), "grass");
        }
    }
    for y in 0..=2 {
        env.solid(at(1, y, 0), "wood");
    }
    let resident = env.world.voxels().len();
    let goal = at(5, 2, 0);
    let mut current = start;
    let mut visited = vec![start];
    for _ in 0..7 {
        let next = env.terrain().next_step(def, current, goal).unwrap();
        assert!(
            !visited.contains(&next),
            "backtrack from {current:?} to {next:?}"
        );
        visited.push(next);
        current = next;
    }
    assert_eq!(visited[1], at(0, 0, 1));
    assert_eq!(current, at(5, -1, 0));
    assert_eq!(env.terrain().next_step(def, current, goal), None);
    assert_eq!(env.world.voxels().len(), resident);
}

#[test]
fn a_walker_cannot_use_its_own_marker_as_a_step() {
    let mut env = Habitat::new("start");
    let animals = assets::creatures();
    let def = animals.get_by_name("wolf").unwrap();
    let at = |x, y| Direction::PosY.surface_offset(ORIGIN, x, y, 0);
    // The ledge is two metres high. Turning back from the flat cell on
    // the left must not reveal a one-metre stair under the walker.
    for x in [-1, 0] {
        env.solid(at(x, -1), "grass");
    }
    for y in -1..=1 {
        env.solid(at(1, y), "stone");
    }
    let marker =
        cosmos_core::creature::creature_display_material_runtime(def, env.planet.surface_material);
    terrain::occupy(&mut env.world, ORIGIN, marker, def, &env.materials);
    let goal = at(1, 2);
    assert_eq!(env.terrain().next_step(def, ORIGIN, goal), None);
    // A real block at the same position does support the approach.
    terrain::vacate(&mut env.world, ORIGIN, marker);
    env.solid(ORIGIN, "stone");
    assert_eq!(
        env.terrain().next_step(def, at(-1, 0), goal),
        Some(at(0, 1))
    );
}

#[test]
fn an_occupied_target_stops_the_approach_without_pacing_or_loading_more_terrain() {
    let mut env = Habitat::new("start");
    let animals = assets::creatures();
    let def = animals.get_by_name("boar").unwrap();
    let goal = offset(4, 0);
    for x in 0..=4 {
        env.solid(Direction::PosY.surface_offset(ORIGIN, x, -1, 0), "grass");
    }
    let resident = env.world.voxels().len();
    let mut terrain = HabitatTerrain {
        rate: crate::config::TICK_RATE,
        world: &mut env.world,
        planet: &env.planet,
        materials: &env.materials,
        occupied: |pos| pos == goal,
    };
    for x in 0..3 {
        assert_eq!(
            terrain.next_step(def, offset(x, 0), goal),
            Some(offset(x + 1, 0))
        );
    }
    assert_eq!(terrain.next_step(def, offset(3, 0), goal), None);
    assert_eq!(terrain.world.voxels().len(), resident);
}

#[test]
fn repeated_risers_require_a_landing_in_every_gravity_frame() {
    let creatures = assets::creatures();
    let def = creatures.get_by_name("ice_bear").unwrap();
    for up in Direction::all() {
        let mut env = Habitat::new("frozen");
        let start = up.surface_offset(env.planet.center, 0, env.planet.radius + 40, 0);
        let step = up.surface_offset(start, 1, 1, 0);
        let top = up.surface_offset(start, 2, 2, 0);
        for pos in [start, step, top] {
            env.solid(up.surface_offset(pos, 0, -1, 0), "ice");
        }
        for hz in [20, 60] {
            let mut terrain = env.terrain();
            terrain.rate = NonZeroU32::new(hz).unwrap();
            let mut state = HabitatState::default();
            assert_eq!(
                state.stride_target(&mut terrain, 1, def, start, top),
                Some(step)
            );
            let landing = state.landing_tick;
            let seconds = f64::from(u32::try_from(landing - 1).unwrap()) / f64::from(hz);
            // g = 8.4 m/s² here. A 1.2 m apex and 0.2 m descent take 0.75 s.
            assert!((0.74..=0.81).contains(&seconds), "{seconds}");
            for tick in 2..landing {
                assert_eq!(
                    state.stride_target(&mut terrain, tick, def, step, top),
                    None
                );
            }
            assert_eq!(
                state.stride_target(&mut terrain, landing, def, step, top),
                Some(top)
            );
            let descent = state.landing_tick;
            assert_eq!(
                state.stride_target(&mut terrain, descent, def, top, start),
                Some(step)
            );
            assert!(state.landing_tick > descent + u64::from(hz / 2));
        }
    }
}

#[test]
fn a_walker_can_step_onto_a_ledge_but_wont_put_its_head_in_a_wall() {
    let creatures = assets::creatures();
    let def = creatures.get_by_name("ice_bear").unwrap();
    for up in Direction::all() {
        let mut env = Habitat::new("frozen");
        let (x, y, z) = up.offset();
        let p = env.planet.center;
        let radius = env.planet.radius + 48;
        let origin = WorldPos {
            x: p.x + radius * i64::from(x),
            y: p.y + radius * i64::from(y),
            z: p.z + radius * i64::from(z),
        };
        let step = up.surface_offset(origin, 1, 0, 0);
        let riser = up.surface_offset(origin, 2, 0, 0);
        let top = up.surface_offset(riser, 0, 1, 0);
        env.solid(up.surface_offset(step, 0, -1, 0), "ice");
        env.solid(riser, "ice");
        assert_eq!(env.terrain().next_step(def, origin, step), Some(step));
        assert_eq!(env.terrain().next_step(def, step, top), Some(top));
        env.solid(top, "ice");
        assert_eq!(env.terrain().next_step(def, origin, step), None);
    }
}

#[test]
fn natural_groups_need_local_climate_clearance_and_room_for_the_whole_minimum_group() {
    let creatures = assets::creatures();
    for (planet, species) in [
        ("start", "wolf"),
        ("start", "boar"),
        ("desert", "sand_worm"),
        ("frozen", "ice_bear"),
    ] {
        let mut env = Habitat::new(planet);
        let def = creatures.get_by_name(species).unwrap();
        let conditions = &def.spawn_conditions;
        let [min, max] = conditions.group_size.map(usize::from);
        let start = env.planet.spawn_point.unwrap();
        let mut group = Vec::new();
        let mut anchor = start;
        // Check meridians from the spawn column toward the equator on the night side.
        for i in 0..=16 {
            anchor = Direction::PosY.surface_offset(start, 0, 0, -i * env.planet.radius / 24);
            group = env.terrain().spawn_group(def, anchor, 0, Vec::new(), max);
            if !group.is_empty() {
                break;
            }
        }
        assert!(
            (min..=max).contains(&group.len()),
            "{species} missing on {planet}"
        );
        assert_eq!(
            env.terrain().spawn_group(def, anchor, 0, Vec::new(), max),
            group
        );
        assert_eq!(
            env.terrain()
                .spawn_group(def, anchor, 0, Vec::new(), min - 1),
            [] as [cosmos_core::coord::WorldPos; 0]
        );
        let [cold, hot] = conditions.temperature_range;
        for &pos in &group {
            let site =
                cosmos_planet::generator::surface_habitat(&env.planet, env.world.biomes(), pos);
            assert!(site.biome.creature_species.contains(&def.name));
            if species == "sand_worm" {
                for x in -1..=1 {
                    for z in -1..=1 {
                        let floor = env.planet.habitat_offset(pos, x, -1, z);
                        assert!(terrain::diggable(
                            def.locomotion,
                            &env.materials,
                            env.world.voxels().get_voxel(floor).material
                        ));
                    }
                }
            }
            assert!((cold..=hot).contains(&site.temperature_k));
            for (east, north) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let neighbour = env.planet.habitat_offset(pos, east, 0, north);
                assert_eq!(env.world.voxels().get_voxel(neighbour).material, 0);
                assert!(!group.contains(&neighbour));
                if species == "ice_bear" {
                    let head = env.planet.habitat_offset(pos, east, 1, north);
                    let foot = env.planet.habitat_offset(pos, east, -1, north);
                    assert_eq!(env.world.voxels().get_voxel(head).material, 0);
                    assert_ne!(env.world.voxels().get_voxel(foot).material, 0);
                }
            }
            let same_chunk = group
                .iter()
                .filter(|p| p.to_chunk_and_local().0 == pos.to_chunk_and_local().0)
                .count();
            assert!(same_chunk <= usize::from(conditions.max_per_chunk));
            let head = env.planet.habitat_offset(pos, 0, 1, 0);
            let under = env.planet.habitat_offset(pos, 0, -1, 0);
            assert_ne!(env.world.voxels().get_voxel(under).material, 0);
            for cell in [pos, head] {
                let voxel = env.world.voxels().get_voxel(cell);
                assert_eq!(voxel.material, 0);
                assert!(!terrain::submerged(voxel, &env.materials));
            }
        }
        let pos = group[0];
        let from = env.planet.habitat_offset(pos, -1, 0, 0);
        let head = env.planet.habitat_offset(pos, 0, 1, 0);
        env.solid(head, "wood");
        assert_ne!(env.terrain().next_step(def, from, pos), Some(pos));
        let water = env.materials.id_of("water").unwrap();
        let _ = env
            .world
            .voxels_mut()
            .set_voxel(head, Voxel::new(0, water, 255, 285.0, 101_325.0));
        assert_ne!(env.terrain().next_step(def, from, pos), Some(pos));
    }
}
