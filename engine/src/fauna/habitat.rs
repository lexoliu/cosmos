//! Local perception and behaviour for the active habitat in each authoritative game mode.

use std::num::{NonZeroU32, NonZeroU64};

use cosmos_core::actor::ActorPose;
use cosmos_core::coord::WorldPos;
use cosmos_core::creature::CreatureDef;
use cosmos_core::direction::Direction;
use cosmos_core::item::ItemRegistry;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::Voxel;
use cosmos_planet::{GameWorld, PlanetDef};
use cosmos_simulate::WeatherState;
use cosmos_voxel::VoxelWorld;

use super::senses::{EyePoint, evaluate_sight_from};
use super::{
    BehaviourContext, BehaviourDagRegistry, BehaviourIntent, CapabilityStatus, CreatureNeeds,
    FaunaPlayerTarget, HearingResult, MAX_SCENT_SAMPLES_PER_SOURCE, NeedsDecayRates,
    PlanetaryFrame, ScentEnvironment, ScentTrailStore, SightResult, SoundEvent, SoundEventKind,
    estimate_light_level, evaluate_hearing, evaluate_smell, evaluate_thermal_comfort,
    is_photophobic_discomfort, movement_due, squared_dist_i64, step_world_pos, wander_seed,
};
use crate::power_net::{local_solar_sky_light, sun_direction_for_planet};

// The scent of a footstep fades over ten dry seconds.
pub(super) const SCENT_DECAY_PER_SECOND: f32 = 0.1;

/// Set a tangent heading and place the eyes at the same height as the articulated model.
#[must_use]
pub fn initial_pose(
    id: u64,
    def: &CreatureDef,
    planet: &PlanetDef,
    position: WorldPos,
) -> ActorPose {
    let variation =
        super::CreatureVariationInstance::for_actor(id, &def.name, def.body_plan.variation);
    let headings = [
        Direction::PosX,
        Direction::NegX,
        Direction::PosZ,
        Direction::NegZ,
    ];
    let heading = headings[usize::from(variation.seed_hash.to_le_bytes()[0] & 3)];
    ActorPose {
        position,
        facing: planet.surface_up(position).surface_direction(heading),
        eye_height: def.senses.eye_height_m * variation.size_scale,
    }
}

/// Roll each registered yield once, in registry order. Both the inventory and
/// the replicas consume this one result, including deaths with no drops.
#[must_use]
pub fn creature_death(
    planet: &PlanetDef,
    tick: u64,
    id: u64,
    pose: ActorPose,
    species: &CreatureDef,
) -> cosmos_net::CreatureDeath {
    use cosmos_core::sim::{SimSalt, chunk_rng, next_unit_f32};
    let (chunk, _) = pose.position.to_chunk_and_local();
    let mut rng = chunk_rng(planet.seed ^ id, chunk, tick, SimSalt::CreatureDrops);
    let drops = species
        .drops
        .iter()
        .copied()
        .filter(|entry| next_unit_f32(&mut rng) < entry.chance)
        .collect();
    cosmos_net::CreatureDeath {
        creature_id: id,
        pose,
        drops,
    }
}

/// Immutable pose and species data read by animals during one simulation tick.
#[derive(Clone, Copy, Debug)]
pub struct HabitatActor<'a> {
    /// Stable actor ID.
    pub id: u64,
    /// Registered species.
    pub def: &'a CreatureDef,
    /// Foot voxel, tangent heading and eye height.
    pub pose: ActorPose,
    /// Anchor for home ranges and patrols.
    pub home: WorldPos,
    /// Current hit points.
    pub health: f32,
}

pub(super) struct Observation<'a> {
    pub tick: u64,
    pub world: &'a VoxelWorld,
    pub materials: &'a MaterialRegistry,
    pub players: &'a [FaunaPlayerTarget],
    pub sounds: &'a [SoundEvent],
    pub scent_trails: &'a ScentTrailStore,
    pub scent_env: ScentEnvironment,
    pub ambient_sky_light: f32,
    pub is_nighttime: bool,
    pub seed: u64,
    pub hz: u32,
    pub frame: PlanetaryFrame,
}

impl Observation<'_> {
    fn target(
        &self,
        actor: &HabitatActor<'_>,
        eye: EyePoint,
        perception: f32,
    ) -> (Option<FaunaPlayerTarget>, SightResult) {
        let (x, y, z) = actor.pose.facing.offset();
        let facing = glam::IVec3::new(x, y, z).as_vec3();
        // Prefer a visible target over a nearer player behind a wall.
        self.players
            .iter()
            .map(|&player| {
                let sight = evaluate_sight_from(
                    eye,
                    facing,
                    player.position,
                    &actor.def.senses,
                    perception,
                    self.world,
                    self.materials,
                );
                (player, sight)
            })
            .min_by_key(|(player, sight)| {
                (
                    !sight.visible,
                    squared_dist_i64(actor.pose.position, player.position),
                    player.id,
                )
            })
            .map_or(
                (
                    None,
                    SightResult {
                        visible: false,
                        in_fov: false,
                        visibility_fraction: 0.0,
                        distance_m: f32::INFINITY,
                        obstructed_at: None,
                    },
                ),
                |(player, sight)| (Some(player), sight),
            )
    }

    pub(super) fn sense(
        &self,
        actor: &HabitatActor<'_>,
        eye: EyePoint,
        capabilities: CapabilityStatus,
        needs: CreatureNeeds,
        patrol_index: usize,
        allies: impl Iterator<Item = (u64, WorldPos)>,
    ) -> BehaviourContext {
        let perception = capabilities.perception_multiplier;
        let senses = &actor.def.senses;
        // The DDA excludes its starting voxel. Buried animals can hear vibrations
        // but cannot see out of the sediment or strike through it.
        let buried = super::terrain::diggable(
            actor.def.locomotion,
            self.materials,
            self.world.get_voxel(actor.pose.position).material,
        );
        let (target, sight) = self.target(actor, eye, if buried { 0.0 } else { perception });
        let head = eye.voxel;
        let mut hearing = HearingResult {
            heard: false,
            perceived_intensity: 0.0,
            wall_transmittance: 1.0,
            solid_voxels_crossed: 0,
            distance_m: f32::INFINITY,
        };
        let mut heard_origin = None;
        for sound in self.sounds {
            if sound.source_id == actor.id
                && matches!(
                    sound.kind,
                    SoundEventKind::Vocalization | SoundEventKind::BurrowVibration
                )
            {
                continue;
            }
            let result =
                evaluate_hearing(head, sound, senses, perception, self.world, self.materials);
            if result.heard && result.perceived_intensity > hearing.perceived_intensity {
                hearing = result;
                heard_origin = Some(sound.origin);
            }
        }
        let smell = evaluate_smell(head, senses, perception, self.scent_trails, self.scent_env);
        let light_level = estimate_light_level(
            head,
            self.ambient_sky_light,
            self.world,
            self.materials,
            &self.frame,
        );
        let photophobic_discomfort = is_photophobic_discomfort(light_level, senses);
        let thermal_comfort = evaluate_thermal_comfort(head, senses, self.world);
        let mut allies_nearby = 0;
        // The pack awareness radius is sixteen metres.
        let nearest_ally_pos = allies
            .filter_map(|(id, pos)| {
                let distance = squared_dist_i64(actor.pose.position, pos);
                (distance <= 16 * 16).then_some((distance, id, pos))
            })
            .inspect(|_| allies_nearby += 1)
            .min_by_key(|&(distance, id, _)| (distance, id))
            .map(|(_, _, pos)| pos);
        // Retain a player's exact position only while that player is visible.
        // Other actions navigate to the observed footstep or scent sample.
        let target = target.filter(|_| sight.visible);
        BehaviourContext {
            creature_id: actor.id,
            tick: self.tick,
            up: self.frame.radial_up_direction(actor.pose.position),
            home_up: self.frame.radial_up_direction(actor.home),
            wander_seed: wander_seed(
                self.seed, actor.def, actor.id, actor.home, self.tick, self.hz,
            ),
            position: actor.pose.position,
            home: actor.home,
            health: actor.health,
            max_health: actor.def.stats.max_health,
            base_damage: actor.def.stats.damage,
            needs,
            capabilities,
            sight,
            hearing,
            heard_origin,
            smell,
            light_level,
            photophobic_discomfort,
            thermal_comfort,
            is_nighttime: self.is_nighttime,
            target_id: target.map(|p| p.id),
            target_pos: target.map(|p| p.position),
            target_armor: target.map_or(0.0, |p| p.armor),
            allies_nearby,
            nearest_ally_pos,
            patrol_index,
            intents: Vec::new(),
        }
    }
}

/// Irradiance for the same local day, canopy and artificial lights used by perception.
#[must_use]
pub fn habitat_light(
    planet: &PlanetDef,
    sun: glam::Vec3,
    pos: WorldPos,
    world: &VoxelWorld,
    materials: &MaterialRegistry,
) -> f32 {
    let sky = local_solar_sky_light(pos, planet.center, sun);
    estimate_light_level(pos, sky, world, materials, &PlanetaryFrame::from(planet))
}

impl From<&PlanetDef> for PlanetaryFrame {
    fn from(planet: &PlanetDef) -> Self {
        #[expect(clippy::cast_precision_loss, reason = "planet radius in voxel metres")]
        Self {
            planet_center: planet.center,
            surface_radius_m: planet.radius as f64,
        }
    }
}

/// Peak paw clearance above a riser, shared with the articulated gait.
/// A folded paw clears about a quarter of the hip height, or a sixth of
/// the eye height in the walking species.
#[must_use]
pub fn leap_clearance_m(def: &CreatureDef) -> f64 {
    f64::from(def.senses.eye_height_m) / 6.0
}

// Turning away from danger takes it out of sight. Remember where to run,
// without following a player the animal can no longer see or hear.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Retreat {
    destination: WorldPos,
    strides: NonZeroU64,
}

impl Retreat {
    fn toward(ctx: &BehaviourContext, destination: WorldPos) -> Option<Self> {
        // One opportunity per metre of the unobstructed cardinal route.
        let (east, north) = ctx.up.surface_delta(ctx.position, destination);
        let strides = NonZeroU64::new(east.unsigned_abs() + north.unsigned_abs())?;
        Some(Self {
            destination,
            strides,
        })
    }
}

/// Persistent drives plus short-lived reactions between perception updates.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct HabitatState {
    /// Hunger, thirst, fear and fatigue, normalized to unit intervals.
    pub needs: CreatureNeeds,
    /// Next patrol waypoint.
    pub patrol_index: usize,
    threatened: bool,
    rally: Option<WorldPos>,
    retreat: Option<Retreat>,
    resting: bool,
    next_strike: u64,
    landing_tick: u64,
}

impl HabitatState {
    /// Resume physiology and patrol progress after loading a creature.
    #[must_use]
    pub fn restore(needs: cosmos_storage::CreatureNeedsRecord, patrol_index: usize) -> Self {
        Self {
            needs: needs.into(),
            patrol_index,
            ..Self::default()
        }
    }

    fn pending_destination(&mut self, ctx: &BehaviourContext, urgent: bool) -> Option<WorldPos> {
        // Direct perception supersedes both an ally's call and an earlier escape.
        let rally = self.rally.take().filter(|_| !urgent);
        self.retreat = self.retreat.filter(|run| {
            !urgent
                && rally.is_none()
                && ctx.up.surface_delta(ctx.position, run.destination) != (0, 0)
        });
        rally.or_else(|| self.retreat.map(|run| run.destination))
    }

    /// Advance the actor and its occupancy together, returning the two
    /// material changes to publish in departure and arrival order.
    pub fn stride(
        &mut self,
        terrain: &mut super::terrain::HabitatTerrain<'_, impl Fn(WorldPos) -> bool>,
        tick: u64,
        def: &CreatureDef,
        pose: &mut ActorPose,
        material: cosmos_core::voxel::MaterialId,
        target: WorldPos,
    ) -> Option<[(WorldPos, cosmos_core::voxel::MaterialId); 2]> {
        let origin = pose.position;
        let next = self.stride_target(terrain, tick, def, origin, target)?;
        let from = super::terrain::vacate(terrain.world, origin, material);
        let to = super::terrain::occupy(terrain.world, next, material, def, terrain.materials);
        pose.facing = super::step_facing(terrain.planet, origin, next, pose.facing);
        pose.position = next;
        Some([(origin, from), (next, to)])
    }

    // A walker can sense its surroundings while airborne but cannot
    // launch another stride until it has landed.
    fn stride_target(
        &mut self,
        terrain: &mut super::terrain::HabitatTerrain<'_, impl Fn(WorldPos) -> bool>,
        tick: u64,
        def: &CreatureDef,
        origin: WorldPos,
        target: WorldPos,
    ) -> Option<WorldPos> {
        if tick < self.landing_tick {
            return None;
        }
        // A blocked route costs a stride too. Time in flight does not.
        if let Some(retreat) = self.retreat.take()
            && retreat.destination == target
        {
            self.retreat = NonZeroU64::new(retreat.strides.get() - 1)
                .map(|strides| Retreat { strides, ..retreat });
        }
        let next = terrain.next_step(def, origin, target)?;
        if matches!(
            def.locomotion,
            cosmos_core::creature::LocomotionType::Walking { .. }
        ) {
            let up = terrain.planet.surface_up(origin);
            let (east, north) = up.surface_delta(origin, next);
            if next != up.surface_offset(origin, east, 0, north) {
                // The planner only admits one-metre risers and drops. The
                // dominant component is the projection normal to this step.
                let radial = crate::power_net::local_radial_up(next, terrain.planet.center);
                let gravity =
                    terrain.planet.surface_gravity_m_s2() * f64::from(radial.abs().max_element());
                let fall_time = |height: f64| (2.0 * height / gravity).sqrt();
                let duration = if next == up.surface_offset(origin, east, 1, north) {
                    let clearance = leap_clearance_m(def);
                    fall_time(1.0 + clearance) + fall_time(clearance)
                } else {
                    // The hind feet cross the departing rim before free fall.
                    f64::from(def.stats.speed).recip() + fall_time(1.0)
                };
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "positive one-metre flight rounded up to the first grounded tick"
                )]
                let ticks = (duration * f64::from(terrain.rate.get())).ceil() as u64;
                self.landing_tick = tick + ticks;
            }
        }
        Some(next)
    }

    fn advance(&mut self, dt: f32) {
        self.needs
            .step(NeedsDecayRates::default(), dt, self.threatened);
        if self.resting {
            // Recover a full fatigue meter over twenty seconds of uninterrupted rest.
            self.needs.rest(dt / 20.0);
        }
    }
}

/// Wind affects the observer. Precipitation washes each scent sample where
/// it was left, even when the animal is tracking from a different climate.
pub(crate) fn scent_field<'a>(
    planet: &'a PlanetDef,
    weather: &'a WeatherState,
) -> impl Fn(WorldPos) -> ScentEnvironment + 'a {
    let params = crate::AuthoritativeSimulation::weather_planet_params(planet);
    let pole = params.spin_axis();
    move |pos| {
        let up = crate::power_net::local_radial_up(pos, planet.center);
        let saturation = weather.cloud_water_at_dir(up, pole) / params.saturation_threshold_kg_m2;
        ScentEnvironment {
            wind_velocity_mps: crate::simulation::surface_wind(weather, planet, pos),
            // The cloud field spans clear to saturated at 0..1. The next
            // column of excess water spans drizzle to driving rain.
            rain_intensity: (saturation - 1.0).clamp(0.0, 1.0),
        }
    }
}

/// The world and connected players at the beginning of an authoritative tick.
#[derive(Debug)]
pub struct HabitatTick<'a> {
    /// Loaded world. Perception must never generate new terrain.
    pub world: &'a GameWorld,
    /// Planet providing gravity, climate and daylight.
    pub planet: &'a PlanetDef,
    /// Immutable local circulation and cloud field for the active planet.
    pub weather: &'a WeatherState,
    /// Optical, acoustic and mechanical properties.
    pub materials: &'a MaterialRegistry,
    /// Harvest equivalence of local vegetation.
    pub items: &'a ItemRegistry,
    /// Player stimuli.
    pub players: &'a [FaunaPlayerTarget],
    /// Simulation time in ticks.
    pub tick: u64,
    /// Ticks per second.
    pub rate: NonZeroU32,
}

/// One actor's resolved intents. Only the authoritative owner edits the world.
#[derive(Debug)]
pub struct HabitatStep {
    /// Actor to apply the result to.
    pub id: u64,
    /// Drives after this tick.
    pub state: HabitatState,
    /// True when scheduled to act and publish a new pose.
    pub due: bool,
    /// Point to step towards, in world coordinates.
    pub destination: Option<WorldPos>,
    /// Target and damage of an attack within range.
    pub strike: Option<(WorldPos, f32)>,
    food: Option<(WorldPos, cosmos_core::voxel::MaterialId)>,
    alert_radius: Option<f32>,
}

impl HabitatStep {
    /// Consume once, even if two animals selected the same food before either moved.
    pub fn consume(&mut self, world: &mut GameWorld) -> Option<WorldPos> {
        let (pos, material) = self.food.take()?;
        if world.voxels().get_voxel(pos).material != material {
            return None;
        }
        cosmos_planet::remove_voxel_for_player(world, pos)?;
        // A meal satisfies 45% of hunger.
        self.state.needs.feed(0.45);
        Some(pos)
    }

    fn resolve(&mut self, ctx: &BehaviourContext, actor: &HabitatActor<'_>, env: &HabitatTick<'_>) {
        let urgent = ctx.sight.visible || ctx.hearing.heard;
        self.state.threatened = urgent || ctx.photophobic_discomfort;
        if let Some(destination) = self.state.pending_destination(ctx, urgent) {
            self.state.resting = false;
            self.destination = Some(destination);
            return;
        }
        // Keep resting until recovered, or wake immediately when disturbed.
        self.state.resting =
            !urgent && self.state.needs.fatigue > if self.state.resting { 0.3 } else { 0.85 };
        if self.state.resting {
            return;
        }
        if !urgent && self.state.needs.thirst > 0.7 && self.drink(actor, env) {
            return;
        }
        for intent in &ctx.intents {
            match *intent {
                BehaviourIntent::MoveTo { destination, .. } => {
                    self.destination.get_or_insert(destination);
                }
                BehaviourIntent::FleeFrom { destination, .. } => {
                    if self.destination.is_none() {
                        self.destination = Some(destination);
                        self.state.retreat = Retreat::toward(ctx, destination);
                    }
                }
                BehaviourIntent::Hide { cover_pos } => {
                    let below = ctx.home_up.surface_offset(cover_pos, 0, -1, 0);
                    if actor.pose.position != below {
                        self.destination = Some(if can_dig(actor, env, below) {
                            below
                        } else {
                            cover_pos
                        });
                    }
                }
                BehaviourIntent::Perch { perch_pos } => self.destination = Some(perch_pos),
                BehaviourIntent::AdvancePatrol { next_index } => {
                    self.state.patrol_index = next_index;
                }
                BehaviourIntent::MeleeAttack {
                    target_pos,
                    final_damage,
                    ..
                }
                | BehaviourIntent::RangedAttack {
                    target_pos,
                    final_damage,
                    ..
                } => {
                    // A heard target behind rock must be reached before a strike can land.
                    if self.destination.is_none()
                        && ctx.sight.visible
                        && env.tick >= self.state.next_strike
                    {
                        self.strike = Some((target_pos, final_damage));
                        // One strike per second, independent of the animal's running speed.
                        self.state.next_strike = env.tick + u64::from(env.rate.get());
                    } else if !ctx.sight.visible {
                        self.destination.get_or_insert(target_pos);
                    }
                }
                BehaviourIntent::Dig { direction } => {
                    let next = step_world_pos(actor.pose.position, direction);
                    if can_dig(actor, env, next) {
                        self.destination = Some(next);
                    } else if actor.pose.position != actor.home && next == actor.home {
                        self.destination = Some(actor.home);
                    }
                }
                BehaviourIntent::Eat { target_material } => {
                    let food = env.items.item_for_material(target_material);
                    // Eight metres is the feeding patch around a browsing animal.
                    if let Some((pos, voxel)) = nearest(env.world, actor.pose.position, 8, |v| {
                        v.material == target_material
                            || (v.material != 0
                                && food.is_some()
                                && env.items.item_for_material(v.material) == food)
                    }) {
                        if in_reach(env.world, actor.pose.position, pos) {
                            self.food = Some((pos, voxel.material));
                        } else {
                            self.destination = Some(pos);
                        }
                    } else {
                        self.destination = Some(ctx.wander_goal(8));
                    }
                }
                BehaviourIntent::Drink => {
                    self.drink(actor, env);
                }
                BehaviourIntent::Sleep => self.state.resting = true,
                BehaviourIntent::CallAllies { radius } => self.alert_radius = Some(radius),
            }
        }
    }

    fn drink(&mut self, actor: &HabitatActor<'_>, env: &HabitatTick<'_>) -> bool {
        let Some(water) = env.materials.id_of("water") else {
            return false;
        };
        // Reservoirs within six metres are reachable during a drinking stop.
        let Some((pos, _)) = nearest(env.world, actor.pose.position, 6, |v| {
            v.material == 0 && v.fluid_type == water && v.fluid_level > 0
        }) else {
            return false;
        };
        if in_reach(env.world, actor.pose.position, pos) {
            // One visit restores 60% of hydration.
            self.state.needs.hydrate(0.6);
        } else {
            self.destination = Some(pos);
        }
        true
    }
}

fn in_reach(world: &GameWorld, origin: WorldPos, target: WorldPos) -> bool {
    if squared_dist_i64(origin, target) > 3 {
        return false;
    }
    // A muzzle can round a corner only along a clear sequence of face neighbours.
    let axes = [
        WorldPos {
            x: target.x,
            ..origin
        },
        WorldPos {
            y: target.y,
            ..origin
        },
        WorldPos {
            z: target.z,
            ..origin
        },
    ];
    axes.into_iter().any(|next| {
        next != origin
            && (next == target
                || (world.voxels().get_voxel(next).material == 0 && in_reach(world, next, target)))
    })
}

fn can_dig(actor: &HabitatActor<'_>, env: &HabitatTick<'_>, pos: WorldPos) -> bool {
    let material = env.world.voxels().get_voxel(pos).material;
    super::terrain::diggable(actor.def.locomotion, env.materials, material)
}

// Visit Manhattan shells without allocating a cube or generating unseen chunks.
fn nearest(
    world: &GameWorld,
    origin: WorldPos,
    radius: i64,
    matches: impl Fn(Voxel) -> bool,
) -> Option<(WorldPos, Voxel)> {
    for distance in 1..=radius {
        for dz in -distance..=distance {
            let remaining = distance - dz.abs();
            for dy in -remaining..=remaining {
                let x = remaining - dy.abs();
                for dx in [-x, x].into_iter().take(if x == 0 { 1 } else { 2 }) {
                    let pos = WorldPos {
                        x: origin.x + dx,
                        y: origin.y + dy,
                        z: origin.z + dz,
                    };
                    let voxel = world.voxels().get_voxel(pos);
                    if matches(voxel) {
                        return Some((pos, voxel));
                    }
                }
            }
        }
    }
    None
}

/// Session-owned behaviour trees, tracks and recent footfalls.
#[derive(Debug)]
pub struct HabitatBehaviour {
    trees: BehaviourDagRegistry,
    tracks: ScentTrailStore,
    footsteps: Vec<(u64, SoundEvent)>,
    previous: Vec<FaunaPlayerTarget>,
}

impl HabitatBehaviour {
    /// Compile the registered behaviours once when opening a world.
    #[must_use]
    pub fn new(world: &GameWorld) -> Self {
        Self {
            trees: BehaviourDagRegistry::from_asset_registry(world.behaviors()),
            tracks: ScentTrailStore::new(MAX_SCENT_SAMPLES_PER_SOURCE * 8),
            footsteps: Vec::new(),
            previous: Vec::new(),
        }
    }

    fn track(
        &mut self,
        env: &HabitatTick<'_>,
        dt: f32,
        scent_at: impl Fn(WorldPos) -> ScentEnvironment,
    ) {
        self.tracks
            .step_decay(SCENT_DECAY_PER_SECOND * dt, scent_at);
        // Hold a footstep for a quarter second so it reaches the next scheduled observation.
        let lifetime = u64::from(env.rate.get().div_ceil(4));
        self.footsteps
            .retain(|(tick, _)| env.tick.saturating_sub(*tick) < lifetime);
        for player in env.players {
            let previous = self.previous.iter().find(|p| p.id == player.id);
            if previous.is_some_and(|p| p.position == player.position) {
                continue;
            }
            self.tracks.deposit(player.id, player.position, env.tick);
            if previous.is_some() {
                self.footsteps.push((
                    env.tick,
                    SoundEvent {
                        origin: player.position,
                        base_range_m: 0.0,
                        intensity: 1.0,
                        source_id: player.id,
                        kind: SoundEventKind::Footstep,
                    },
                ));
            }
        }
        self.previous.clear();
        self.previous.extend_from_slice(env.players);
    }

    /// Advance drives every tick and evaluate expensive senses only at each animal's stride.
    ///
    /// # Panics
    ///
    /// Panics if a species references a missing tree despite world validation.
    pub fn step(
        &mut self,
        env: &HabitatTick<'_>,
        animals: &[(HabitatActor<'_>, HabitatState)],
    ) -> Vec<HabitatStep> {
        #[expect(
            clippy::cast_precision_loss,
            reason = "simulation rate expressed in seconds"
        )]
        let dt = 1.0 / env.rate.get() as f32;
        let scent_at = scent_field(env.planet, env.weather);
        self.track(env, dt, &scent_at);
        let sounds: Vec<_> = self.footsteps.iter().map(|(_, sound)| *sound).collect();
        let sun = sun_direction_for_planet(env.tick, env.planet, env.rate);
        let mut steps = Vec::with_capacity(animals.len());
        for &(actor, mut state) in animals {
            state.advance(dt);
            let mut step = HabitatStep {
                id: actor.id,
                state,
                due: movement_due(actor.def, actor.id, env.tick, env.rate),
                destination: None,
                strike: None,
                food: None,
                alert_radius: None,
            };
            if step.due {
                let ambient_sky_light =
                    local_solar_sky_light(actor.pose.position, env.planet.center, sun);
                let frame = PlanetaryFrame::from(env.planet);
                let mut ctx = Observation {
                    tick: env.tick,
                    world: env.world.voxels(),
                    materials: env.materials,
                    players: env.players,
                    sounds: &sounds,
                    scent_trails: &self.tracks,
                    scent_env: scent_at(actor.pose.position),
                    ambient_sky_light,
                    is_nighttime: ambient_sky_light <= 0.0,
                    seed: env.planet.seed,
                    hz: env.rate.get(),
                    frame,
                }
                .sense(
                    &actor,
                    EyePoint::from_pose(actor.pose, &frame),
                    CapabilityStatus {
                        perception_multiplier: 1.0,
                        locomotion_multiplier: 1.0,
                        attack_multiplier: 1.0,
                        core_integrity: 1.0,
                        core_destroyed: false,
                    },
                    state.needs,
                    state.patrol_index,
                    animals.iter().filter_map(|(ally, _)| {
                        (ally.id != actor.id && ally.def.name == actor.def.name)
                            .then_some((ally.id, ally.pose.position))
                    }),
                );
                let dag = self
                    .trees
                    .get(&actor.def.behavior)
                    .expect("registered species behaviour");
                let _status = dag.evaluate(&mut ctx, dt);
                step.resolve(&ctx, &actor, env);
            }
            steps.push(step);
        }
        Self::resolve_calls(&mut steps, animals);
        steps
    }

    fn resolve_calls(steps: &mut [HabitatStep], animals: &[(HabitatActor<'_>, HabitatState)]) {
        // Calls are simultaneous. A visible target or nearby threat takes
        // precedence over a call. Break equal distances by stable actor ID.
        let callers: Vec<_> = steps
            .iter()
            .zip(animals)
            .filter_map(|(step, (actor, _))| Some((actor, f64::from(step.alert_radius?).powi(2))))
            .collect();
        if callers.is_empty() {
            return;
        }
        for (step, (ally, _)) in steps.iter_mut().zip(animals) {
            if step.state.threatened || step.strike.is_some() || step.food.is_some() {
                continue;
            }
            let nearest = callers
                .iter()
                .filter_map(|(caller, range_sq)| {
                    if caller.id == ally.id || caller.def.name != ally.def.name {
                        return None;
                    }
                    let distance = squared_dist_i64(caller.pose.position, ally.pose.position);
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "local pack distances in metres"
                    )]
                    ((distance as f64) <= *range_sq).then_some((
                        distance,
                        caller.id,
                        caller.pose.position,
                    ))
                })
                .min_by_key(|&(distance, id, _)| (distance, id));
            if let Some((_, _, source)) = nearest {
                step.state.threatened = true;
                step.state.resting = false;
                if step.due {
                    step.destination = Some(source);
                } else {
                    step.state.rally = Some(source);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
