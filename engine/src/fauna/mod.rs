//! Multi-voxel `.vox` fauna subsystem, pathfinding, behaviour DAGs, senses, and LOD.
//!
//! Implements `specs/04b-vegetation-fauna-and-player-body.md` including two-level JPS voxel
//! pathfinding, trait-based behaviour DAGs, voxel-native senses, and 4-tier 128-chunk LOD
//! freeze/restore.

pub mod behavior;
pub mod body;
pub mod lod;
pub mod pathfinding;
pub mod senses;
pub mod vox;

use std::collections::BTreeMap;

use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::creature::{
    CreatureDef, CreatureRegistry, LocomotionType, creature_display_material_runtime,
};
use cosmos_core::direction::Direction;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::Voxel;
use cosmos_physics::PhysicsStep;
use cosmos_voxel::VoxelWorld;
use glam::{DVec3, Vec3};
use rustc_hash::FxHashMap;

pub use behavior::{
    ALL_BEHAVIOUR_TEMPLATES, ActionStatus, AlliesNearbyCond, AttackMeleeAction, AttackRangedAction,
    BehaviourAction, BehaviourCondition, BehaviourContext, BehaviourDag, BehaviourDagBuilder,
    BehaviourDagError, BehaviourDagRegistry, BehaviourIntent, CallAlliesAction, CanHearTargetCond,
    CanSeeTargetCond, CanSmellTrailCond, ChaseTargetAction, CompositeNode, ConditionResult,
    DagNode, DigAction, DrinkAction, EatAction, FearAboveCond, FlankTargetAction,
    FleeFromTargetAction, FollowNearestAllyAction, HealthBelowCond, HideAction, HungerAboveCond,
    IsNighttimeCond, LightLevelBelowCond, NearNestCond, NodeId, PatrolAction, PerchAction,
    PhotophobicDiscomfortCond, ReturnToNestAction, SleepAction, TargetInRangeCond,
    TemperatureInRangeCond, ThirstAboveCond, WanderAction,
};
pub use body::{
    BodyDamageOutcome, BodyPartState, CapabilityStatus, CreatureBody, CreatureVariationInstance,
    SeveredLimbDebris, body_part_def, region_contains,
};
pub use lod::{
    CreatureFreezeRecord, FreezeCodecError, LOD_FREEZE_THRESHOLD_CHUNKS, LOD_FULL_MAX_CHUNKS,
    LOD_SIMPLIFIED_MAX_CHUNKS, LodTier, PhysicsLod, RenderLod,
};
pub use pathfinding::{
    CachedPath, ChunkConnectivityGraph, ChunkFaceSummary, DEFAULT_GLOBAL_EXPANSION_BUDGET_PER_TICK,
    FineJpsSearch, LocomotionProfileKey, MAX_FINE_SEGMENT_EXPANSIONS, PathfindingScheduler,
    PathfindingTickReport, PlanetaryFrame, SearchOutcome, SearchStepResult, chunk_distance_between,
    is_air_voxel, is_fluid_voxel, is_solid_voxel, is_voxel_traversable, locomotion_neighbors,
    step_world_pos,
};
pub use senses::{
    CreatureNeeds, HEARING_AUDIBILITY_THRESHOLD, HearingResult, MAX_SCENT_SAMPLES_PER_SOURCE,
    NeedsDecayRates, ScentEnvironment, ScentSample, ScentTrailStore, SightResult, SmellResult,
    SoundEvent, SoundEventKind, ThermalComfort, compute_acoustic_wall_transmittance,
    compute_melee_damage, compute_ranged_damage, estimate_light_level, evaluate_hearing,
    evaluate_sight, evaluate_smell, evaluate_thermal_comfort, is_photophobic_discomfort,
    sight_fov_half_angle_rad,
};
pub use vox::{
    FaunaArchetype, VOX_DEFAULT_VERSION, VOX_MAGIC, VoxColor, VoxDict, VoxError, VoxFile,
    VoxGroupNode, VoxModel, VoxSceneNode, VoxShapeModel, VoxShapeNode, VoxTemplateCache,
    VoxTransformNode, VoxVoxel, build_archetype_vox, build_procedural_vox_for_body_plan,
    default_vox_palette,
};

/// Default dynamic global active creature population cap (`specs/04b`).
pub const DEFAULT_POPULATION_CAP: usize = 500;

/// Player target information supplied each tick for fauna perception, LOD, and target-armour
/// combat mitigation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaunaPlayerTarget {
    /// Player identifier.
    pub id: u64,
    /// Player world voxel position.
    pub position: WorldPos,
    /// Player's equipped armour damage reduction factor (`0.0..=0.9`).
    pub armor: f32,
}

/// Combat hit event emitted by fauna melee or ranged attacks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaunaDamageEvent {
    /// Attacking creature ID.
    pub attacker_id: u64,
    /// Attacker's own armour (recorded only for audit/testing — NEVER used to mitigate outgoing hits).
    pub attacker_armor: f32,
    /// Target entity ID.
    pub target_id: Option<u64>,
    /// Target's armour factor applied to mitigate incoming damage.
    pub target_armor: f32,
    /// Unmitigated base attack damage.
    pub base_damage: f32,
    /// Attacker's surviving attack body-part capability multiplier (`0.0..=1.0`).
    pub attack_multiplier: f32,
    /// Final damage dealt to target.
    pub final_damage: f32,
    /// `true` for melee, `false` for ranged.
    pub is_melee: bool,
}

/// Live active creature entity managed by [`FaunaManager`].
#[derive(Debug, Clone)]
pub struct CreatureEntity {
    /// Unique creature ID (`CREATURE_TABLE` key).
    pub id: u64,
    /// Species definition snapshot.
    pub def: CreatureDef,
    /// Multi-voxel physical body with regional parts and fracture support.
    pub body: CreatureBody,
    /// Current voxel anchor position.
    pub position: WorldPos,
    /// Cardinal facing direction.
    pub facing: Direction,
    /// Home / nest anchor position.
    pub home: WorldPos,
    /// Current health points.
    pub health: f32,
    /// Survival needs (`hunger`, `thirst`, `fear`, `fatigue`).
    pub needs: CreatureNeeds,
    /// Patrol waypoint cursor.
    pub patrol_index: usize,
    /// Current 4-tier distance LOD.
    pub lod: LodTier,
    /// Last authoritative tick when AI evaluated for this creature.
    pub last_ai_tick: u64,
    /// Cursor index into the currently cached path waypoints.
    pub path_cursor: usize,
    /// Most recent intents emitted by this creature's behaviour DAG.
    pub last_intents: Vec<BehaviourIntent>,
}

impl CreatureEntity {
    /// Returns the unit facing vector derived from `self.facing`.
    #[must_use]
    pub const fn facing_vec3(&self) -> Vec3 {
        let (x, y, z) = self.facing.offset();
        #[allow(clippy::cast_precision_loss)]
        Vec3::new(x as f32, y as f32, z as f32)
    }

    /// Effective locomotion speed in `m/s`, scaled by surviving locomotion body parts.
    #[must_use]
    pub fn effective_speed_mps(&self) -> f32 {
        self.def.stats.speed * self.body.capabilities().locomotion_multiplier
    }

    /// Serializes this live creature into a deterministic [`CreatureFreezeRecord`].
    #[must_use]
    pub fn to_freeze_record(&self, tick: u64) -> CreatureFreezeRecord {
        let vel = self.body.physics_body.velocity;
        CreatureFreezeRecord {
            id: self.id,
            species_name: self.def.name.clone(),
            behavior_name: self.def.behavior.clone(),
            position: self.position,
            facing: self.facing,
            eye_height: f32::from(self.def.body_plan.size[1]).max(1.0) * 0.75,
            velocity: [vel.x, vel.y, vel.z],
            home: self.home,
            health: self.health,
            needs: self.needs,
            patrol_index: self.patrol_index,
            variation: self.body.variation,
            material: self.body.material,
            removed_voxels: self.body.removed_voxels(),
            frozen_at_tick: tick,
        }
    }
}

/// Summary of LOD transitions and freeze/restore events during a tick.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LodSyncReport {
    /// Creature IDs frozen into `CREATURE_TABLE` records this tick (`>= 128` chunks).
    pub frozen_ids: Vec<u64>,
    /// Creature IDs restored from frozen records this tick (`< 128` chunks).
    pub restored_ids: Vec<u64>,
}

/// Tick output report returned by [`FaunaManager::step_tick`].
#[derive(Debug, Clone, Default)]
pub struct FaunaTickReport {
    /// LOD freeze/restore transitions.
    pub lod: LodSyncReport,
    /// Two-level JPS pathfinding budget & completion diagnostics.
    pub pathfinding: PathfindingTickReport,
    /// Number of creatures whose AI evaluated this tick (respecting 1/4/16 LOD intervals).
    pub ai_evaluated_count: usize,
    /// Combat damage events emitted this tick (strictly mitigated by target armour).
    pub damage_events: Vec<FaunaDamageEvent>,
    /// World voxel edits performed by creatures this tick (e.g. burrowing excavation or eating).
    pub voxel_edits: Vec<(WorldPos, Voxel)>,
}

/// Authoritative fauna orchestrator for multi-voxel creatures and AI.
///
/// Owns `.vox` templates, trait-based behaviour DAGs, the 50k-budget JPS pathfinder, sensory
/// trails, severed limb debris, and 128-chunk freeze/restore records.
#[derive(Debug)]
pub struct FaunaManager {
    world_seed: u64,
    population_cap: usize,
    next_creature_id: u64,
    creatures: BTreeMap<u64, CreatureEntity>,
    frozen: BTreeMap<u64, CreatureFreezeRecord>,
    templates: VoxTemplateCache,
    behaviors: BehaviourDagRegistry,
    pathfinder: PathfindingScheduler,
    scent_trails: ScentTrailStore,
    debris: Vec<SeveredLimbDebris>,
    pending_sounds: Vec<SoundEvent>,
}

impl FaunaManager {
    /// Creates a new [`FaunaManager`] preloaded with all planet-specific `.vox` archetypes,
    /// all 8 canonical behaviour DAG templates, and a `50_000`-expansion/tick JPS scheduler.
    #[must_use]
    pub fn new(world_seed: u64) -> Self {
        Self {
            world_seed,
            population_cap: DEFAULT_POPULATION_CAP,
            next_creature_id: 1,
            creatures: BTreeMap::new(),
            frozen: BTreeMap::new(),
            templates: VoxTemplateCache::with_all_planet_archetypes(),
            behaviors: BehaviourDagRegistry::with_default_templates(),
            pathfinder: PathfindingScheduler::new(DEFAULT_GLOBAL_EXPANSION_BUDGET_PER_TICK),
            scent_trails: ScentTrailStore::new(MAX_SCENT_SAMPLES_PER_SOURCE * 8),
            debris: Vec::new(),
            pending_sounds: Vec::new(),
        }
    }

    /// Configures a custom global pathfinding node expansion budget per tick.
    pub fn set_pathfinding_budget(&mut self, budget_per_tick: usize) {
        self.pathfinder = PathfindingScheduler::new(budget_per_tick);
    }

    /// Configures the dynamic global creature population cap.
    pub const fn set_population_cap(&mut self, cap: usize) {
        self.population_cap = cap;
    }

    /// Mutable access to the `.vox` template cache (for loading custom binary `.vox` files).
    pub const fn templates_mut(&mut self) -> &mut VoxTemplateCache {
        &mut self.templates
    }

    /// Read-only access to the `.vox` template cache.
    #[must_use]
    pub const fn templates(&self) -> &VoxTemplateCache {
        &self.templates
    }

    /// Mutable access to the trait-based behaviour DAG registry.
    pub const fn behaviors_mut(&mut self) -> &mut BehaviourDagRegistry {
        &mut self.behaviors
    }

    /// Read-only access to the trait-based behaviour DAG registry.
    #[must_use]
    pub const fn behaviors(&self) -> &BehaviourDagRegistry {
        &self.behaviors
    }

    /// Read-only access to the pathfinding scheduler.
    #[must_use]
    pub const fn pathfinder(&self) -> &PathfindingScheduler {
        &self.pathfinder
    }

    /// Mutable access to the pathfinding scheduler.
    pub const fn pathfinder_mut(&mut self) -> &mut PathfindingScheduler {
        &mut self.pathfinder
    }

    /// Active (unfrozen) creatures keyed by ID.
    #[must_use]
    pub const fn creatures(&self) -> &BTreeMap<u64, CreatureEntity> {
        &self.creatures
    }

    /// Frozen creature records awaiting player return or `CREATURE_TABLE` flush.
    #[must_use]
    pub const fn frozen_creatures(&self) -> &BTreeMap<u64, CreatureFreezeRecord> {
        &self.frozen
    }

    /// Active severed limb debris bodies.
    #[must_use]
    pub fn debris(&self) -> &[SeveredLimbDebris] {
        &self.debris
    }

    /// Retrieves an active creature by ID.
    #[must_use]
    pub fn get_creature(&self, id: u64) -> Option<&CreatureEntity> {
        self.creatures.get(&id)
    }

    /// Retrieves a mutable active creature by ID.
    pub fn get_creature_mut(&mut self, id: u64) -> Option<&mut CreatureEntity> {
        self.creatures.get_mut(&id)
    }

    /// Enqueues a world sound event for the upcoming fauna tick.
    pub fn push_sound_event(&mut self, event: SoundEvent) {
        self.pending_sounds.push(event);
    }

    /// Deposits a decaying scent sample at `pos` for `source_id`.
    pub fn deposit_scent(&mut self, source_id: u64, pos: WorldPos, tick: u64) {
        self.scent_trails.deposit(source_id, pos, tick);
    }

    /// Spawns a new multi-voxel creature from `def` at `position` with deterministic procedural
    /// variation sampled from `(world_seed, spawn_chunk, spawn_tick, "creature_variation")`.
    ///
    /// Returns `None` if the global population cap has been reached.
    pub fn spawn_creature(
        &mut self,
        def: CreatureDef,
        position: WorldPos,
        spawn_tick: u64,
        materials: &MaterialRegistry,
    ) -> Option<u64> {
        if self.creatures.len() + self.frozen.len() >= self.population_cap {
            return None;
        }
        let id = self.next_creature_id;
        self.next_creature_id = self.next_creature_id.saturating_add(1);

        let (spawn_chunk, _) = position.to_chunk_and_local();
        let salt = format!("{}:{id}", def.name);
        let variation = CreatureVariationInstance::sample(
            self.world_seed,
            spawn_chunk,
            spawn_tick,
            def.body_plan.variation,
            &salt,
        );
        let vox = self.templates.get_or_build(&def.body_plan).clone();
        let material = creature_display_material_runtime(&def, 32);
        #[allow(clippy::cast_precision_loss)]
        let world_dvec = DVec3::new(position.x as f64, position.y as f64, position.z as f64);
        let body = CreatureBody::from_vox(
            id,
            world_dvec,
            &def.body_plan,
            &vox,
            material,
            variation,
            materials,
        );

        let health = def.stats.max_health;
        self.creatures.insert(
            id,
            CreatureEntity {
                id,
                def,
                body,
                position,
                facing: Direction::PosZ,
                home: position,
                health,
                needs: CreatureNeeds::default(),
                patrol_index: 0,
                lod: LodTier::Full,
                last_ai_tick: spawn_tick,
                path_cursor: 0,
                last_intents: Vec::new(),
            },
        );
        Some(id)
    }

    /// Damages specific template-local voxels on `creature_id`, triggering capability
    /// degradation and 6-connected limb fracture debris.
    pub fn damage_creature_voxels(
        &mut self,
        creature_id: u64,
        voxels: &[[u8; 3]],
        materials: &MaterialRegistry,
    ) -> Option<BodyDamageOutcome> {
        let entity = self.creatures.get_mut(&creature_id)?;
        let outcome = entity.body.remove_voxels(voxels, materials);
        if !outcome.debris.is_empty() {
            self.debris.extend(outcome.debris.clone());
        }
        entity.health =
            (entity.def.stats.max_health * outcome.capabilities.core_integrity).min(entity.health);
        if outcome.capabilities.core_destroyed {
            self.creatures.remove(&creature_id);
            self.pathfinder.cancel_creature(creature_id);
        }
        Some(outcome)
    }

    /// Damages `count` voxels of `part_name` on `creature_id`.
    pub fn damage_creature_part(
        &mut self,
        creature_id: u64,
        part_name: &str,
        count: usize,
        materials: &MaterialRegistry,
    ) -> Option<BodyDamageOutcome> {
        let entity = self.creatures.get_mut(&creature_id)?;
        let outcome = entity.body.damage_part_voxels(part_name, count, materials);
        if !outcome.debris.is_empty() {
            self.debris.extend(outcome.debris.clone());
        }
        entity.health =
            (entity.def.stats.max_health * outcome.capabilities.core_integrity).min(entity.health);
        if outcome.capabilities.core_destroyed {
            self.creatures.remove(&creature_id);
            self.pathfinder.cancel_creature(creature_id);
        }
        Some(outcome)
    }

    /// Notifies the fauna pathfinder that a world voxel changed at `pos` (e.g. a player placed
    /// a wall or dug a tunnel), incrementally dirtying chunk connectivity and re-planning
    /// affected creature paths.
    pub fn on_voxel_modified(&mut self, pos: WorldPos) -> Vec<u64> {
        let positions: FxHashMap<u64, (WorldPos, LocomotionType)> = self
            .creatures
            .iter()
            .map(|(&id, c)| (id, (c.position, c.def.locomotion)))
            .collect();
        let invalidated = self.pathfinder.on_voxel_modified(pos, &positions);
        for &id in &invalidated {
            if let Some(c) = self.creatures.get_mut(&id) {
                c.path_cursor = 0;
            }
        }
        invalidated
    }

    /// Explicitly freezes an active creature into a deterministic [`CreatureFreezeRecord`]
    /// (deallocating its live [`CreatureBody`] and suspending AI/pathfinding).
    pub fn freeze_creature(&mut self, id: u64, tick: u64) -> Option<CreatureFreezeRecord> {
        let entity = self.creatures.remove(&id)?;
        self.pathfinder.cancel_creature(id);
        let record = entity.to_freeze_record(tick);
        self.frozen.insert(id, record.clone());
        Some(record)
    }

    /// Restores a creature deterministically from a [`CreatureFreezeRecord`] back into active
    /// simulation, reconstructing its exact `.vox` body, variation, removed voxels, and needs.
    pub fn restore_creature(
        &mut self,
        record: &CreatureFreezeRecord,
        def: CreatureDef,
        materials: &MaterialRegistry,
    ) -> u64 {
        let id = record.id;
        self.frozen.remove(&id);
        if id >= self.next_creature_id {
            self.next_creature_id = id.saturating_add(1);
        }

        let vox = self.templates.get_or_build(&def.body_plan).clone();
        #[allow(clippy::cast_precision_loss)]
        let world_dvec = DVec3::new(
            record.position.x as f64,
            record.position.y as f64,
            record.position.z as f64,
        );
        let mut body = CreatureBody::from_vox(
            id,
            world_dvec,
            &def.body_plan,
            &vox,
            record.material,
            record.variation,
            materials,
        );
        body.physics_body.velocity =
            DVec3::new(record.velocity[0], record.velocity[1], record.velocity[2]);
        if !record.removed_voxels.is_empty() {
            body.apply_removed_voxels(&record.removed_voxels, materials);
        }

        self.creatures.insert(
            id,
            CreatureEntity {
                id,
                def,
                body,
                position: record.position,
                facing: record.facing,
                home: record.home,
                health: record.health,
                needs: record.needs,
                patrol_index: record.patrol_index,
                lod: LodTier::Coarse,
                last_ai_tick: record.frozen_at_tick,
                path_cursor: 0,
                last_intents: Vec::new(),
            },
        );
        id
    }

    /// Synchronizes all 4 LOD tiers against `players`, freezing creatures at `>= 128` chunks
    /// and restoring frozen creatures whose nearest player is `< 128` chunks away.
    pub fn sync_lod_and_freeze(
        &mut self,
        tick: u64,
        players: &[FaunaPlayerTarget],
        registry: &CreatureRegistry,
        materials: &MaterialRegistry,
    ) -> LodSyncReport {
        let player_positions: Vec<WorldPos> = players.iter().map(|p| p.position).collect();
        let mut report = LodSyncReport::default();

        // 1. Update active creatures and freeze any at >= 128 chunks.
        let mut to_freeze = Vec::new();
        for (&id, entity) in &mut self.creatures {
            let tier = LodTier::from_nearest_player(entity.position, &player_positions);
            entity.lod = tier;
            if tier == LodTier::Frozen {
                to_freeze.push(id);
            }
        }
        for id in to_freeze {
            if self.freeze_creature(id, tick).is_some() {
                report.frozen_ids.push(id);
            }
        }

        // 2. Restore frozen creatures that re-entered < 128 chunks of any player.
        let mut to_restore = Vec::new();
        for (&id, record) in &self.frozen {
            let tier = LodTier::from_nearest_player(record.position, &player_positions);
            if tier != LodTier::Frozen {
                to_restore.push((id, tier));
            }
        }
        for (id, tier) in to_restore {
            if let Some(record) = self.frozen.get(&id).cloned()
                && let Some(def) = registry.get_by_name(&record.species_name).cloned()
            {
                self.restore_creature(&record, def, materials);
                if let Some(entity) = self.creatures.get_mut(&id) {
                    entity.lod = tier;
                }
                report.restored_ids.push(id);
            }
        }

        report
    }

    /// Executes one deterministic 20 Hz (`dt = 0.05 s`) fauna simulation tick.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn step_tick(
        &mut self,
        tick: u64,
        dt_seconds: f32,
        ambient_sky_light: f32,
        scent_env: ScentEnvironment,
        players: &[FaunaPlayerTarget],
        world: &mut VoxelWorld,
        materials: &MaterialRegistry,
        creature_registry: &CreatureRegistry,
        frame: &PlanetaryFrame,
    ) -> FaunaTickReport {
        // 1. 4-tier LOD transitions and 128-chunk freeze/restore.
        let lod = self.sync_lod_and_freeze(tick, players, creature_registry, materials);

        // 2. Decay scent trails (accelerated by rain).
        self.scent_trails.step_decay(0.005, scent_env);

        // 3. Advance two-level JPS pathfinding within the strict round-robin global budget.
        let pathfinding = self.pathfinder.step_tick(world, materials, frame);
        let mut report = FaunaTickReport {
            lod,
            pathfinding,
            ..FaunaTickReport::default()
        };

        // Snapshot ally positions before AI evaluation for deterministic pack/swarm queries.
        let snapshot_allies: Vec<(u64, String, WorldPos)> = self
            .creatures
            .values()
            .map(|c| (c.id, c.def.name.clone(), c.position))
            .collect();
        let sounds = std::mem::take(&mut self.pending_sounds);
        let is_nighttime = (tick % 24_000) >= 18_000;

        // 4. Evaluate LOD-scheduled creatures in deterministic sorted CreatureId order.
        let creature_ids: Vec<u64> = self.creatures.keys().copied().collect();
        let mut ally_alerts: Vec<(String, WorldPos, f32)> = Vec::new();

        for id in creature_ids {
            let Some(lod) = self.creatures.get(&id).map(|c| c.lod) else {
                continue;
            };
            if !lod.should_tick_ai(id, tick) {
                continue;
            }
            report.ai_evaluated_count += 1;

            let Some(entity) = self.creatures.get(&id) else {
                continue;
            };
            let head = entity.body.head_world_pos();
            let facing_vec = entity.facing_vec3();
            let capabilities = entity.body.capabilities();
            let senses = entity.def.senses;

            // Find nearest player target.
            let nearest_player = players.iter().copied().min_by(|a, b| {
                let da = squared_dist_i64(entity.position, a.position);
                let db = squared_dist_i64(entity.position, b.position);
                da.cmp(&db).then_with(|| a.id.cmp(&b.id))
            });

            let sight = nearest_player.map_or(
                SightResult {
                    visible: false,
                    in_fov: false,
                    visibility_fraction: 0.0,
                    distance_m: f32::INFINITY,
                    obstructed_at: None,
                },
                |player| {
                    evaluate_sight(
                        head,
                        facing_vec,
                        player.position,
                        &senses,
                        capabilities.perception_multiplier,
                        world,
                        materials,
                    )
                },
            );

            // Evaluate acoustic stimuli with material sound_absorption attenuation.
            let mut best_hearing = HearingResult {
                heard: false,
                perceived_intensity: 0.0,
                wall_transmittance: 1.0,
                solid_voxels_crossed: 0,
                distance_m: f32::INFINITY,
            };
            let mut heard_origin = None;
            for sound in &sounds {
                if sound.source_id == id {
                    continue;
                }
                let res = evaluate_hearing(
                    head,
                    sound,
                    &senses,
                    capabilities.perception_multiplier,
                    world,
                    materials,
                );
                if res.heard && res.perceived_intensity > best_hearing.perceived_intensity {
                    best_hearing = res;
                    heard_origin = Some(sound.origin);
                }
            }

            let smell = evaluate_smell(
                head,
                &senses,
                capabilities.perception_multiplier,
                &self.scent_trails,
                scent_env,
            );
            let light_level =
                estimate_light_level(head, ambient_sky_light, world, materials, frame);
            let photophobic_discomfort = is_photophobic_discomfort(light_level, &senses);
            let thermal_comfort = evaluate_thermal_comfort(entity.position, &senses, world);

            // Count same-species allies within 16 m.
            let mut allies_nearby = 0_usize;
            let mut nearest_ally_pos = None;
            let mut nearest_ally_dist_sq = i128::MAX;
            for (ally_id, ally_species, ally_pos) in &snapshot_allies {
                if *ally_id == id || *ally_species != entity.def.name {
                    continue;
                }
                let dsq = squared_dist_i64(entity.position, *ally_pos);
                if dsq <= 16 * 16 {
                    allies_nearby += 1;
                    if dsq < nearest_ally_dist_sq {
                        nearest_ally_dist_sq = dsq;
                        nearest_ally_pos = Some(*ally_pos);
                    }
                }
            }

            // Update survival needs.
            let threat_detected = sight.visible || best_hearing.heard;
            if let Some(ent_mut) = self.creatures.get_mut(&id) {
                ent_mut
                    .needs
                    .step(NeedsDecayRates::default(), dt_seconds, threat_detected);
            }

            let Some(entity) = self.creatures.get(&id) else {
                continue;
            };
            let mut ctx = BehaviourContext {
                creature_id: id,
                tick,
                position: entity.position,
                home: entity.home,
                health: entity.health,
                max_health: entity.def.stats.max_health,
                base_damage: entity.def.stats.damage,
                needs: entity.needs,
                capabilities,
                sight,
                hearing: best_hearing,
                heard_origin,
                smell,
                light_level,
                photophobic_discomfort,
                thermal_comfort,
                is_nighttime,
                target_id: nearest_player.map(|p| p.id),
                target_pos: nearest_player.map(|p| p.position),
                target_armor: nearest_player.map_or(0.0, |p| p.armor),
                allies_nearby,
                nearest_ally_pos,
                patrol_index: entity.patrol_index,
                intents: Vec::new(),
            };

            let behavior_name = entity.def.behavior.clone();
            if let Some(dag) = self.behaviors.get(&behavior_name) {
                let _status = dag.evaluate(&mut ctx, dt_seconds);
            }

            let intents = ctx.intents;
            self.apply_intents(
                id,
                tick,
                &intents,
                world,
                materials,
                frame,
                &mut ally_alerts,
                &mut report,
            );
        }

        // Propagate ally alert calls deterministically.
        for (species, origin, radius) in ally_alerts {
            let radius_sq = f64::from(radius) * f64::from(radius);
            for ally in self.creatures.values_mut() {
                if ally.def.name != species {
                    continue;
                }
                #[allow(clippy::cast_precision_loss)]
                let dsq = squared_dist_i64(ally.position, origin) as f64;
                if dsq <= radius_sq {
                    ally.needs.fear = (ally.needs.fear + 0.15).clamp(0.0, 1.0);
                }
            }
        }

        // 5. Step severed limb debris under radial planetary gravity.
        for piece in &mut self.debris {
            let pos = piece.body.position;
            #[allow(clippy::cast_possible_truncation)]
            let wp = WorldPos {
                x: pos.x.round() as i64,
                y: pos.y.round() as i64,
                z: pos.z.round() as i64,
            };
            let up = frame.radial_up_direction(wp);
            let (ux, uy, uz) = up.offset();
            let gravity = DVec3::new(
                -f64::from(ux) * 9.81,
                -f64::from(uy) * 9.81,
                -f64::from(uz) * 9.81,
            );
            piece.integrate(PhysicsStep {
                dt_seconds: f64::from(dt_seconds),
                gravity_acceleration: gravity,
            });
        }

        report
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn apply_intents(
        &mut self,
        id: u64,
        tick: u64,
        intents: &[BehaviourIntent],
        world: &mut VoxelWorld,
        materials: &MaterialRegistry,
        frame: &PlanetaryFrame,
        ally_alerts: &mut Vec<(String, WorldPos, f32)>,
        report: &mut FaunaTickReport,
    ) {
        let Some(entity) = self.creatures.get_mut(&id) else {
            return;
        };
        entity.last_ai_tick = tick;
        entity.last_intents = intents.to_vec();

        let species_name = entity.def.name.clone();
        let attacker_armor = entity.def.stats.armor;
        let locomotion = entity.def.locomotion;
        let capabilities = entity.body.capabilities();
        let can_move = capabilities.locomotion_multiplier > 0.0;

        for intent in intents {
            match intent {
                BehaviourIntent::MoveTo { destination, .. }
                | BehaviourIntent::FleeFrom { destination, .. } => {
                    if !can_move {
                        continue;
                    }
                    let cur_pos = entity.position;
                    let needs_request = match self.pathfinder.cached_path(id) {
                        Some(cached) => cached.goal != *destination,
                        None => !self.pathfinder.has_pending(id),
                    };
                    if needs_request {
                        self.pathfinder
                            .request_path(id, cur_pos, *destination, locomotion);
                        entity.path_cursor = 0;
                    }
                    if let Some(cached) = self.pathfinder.cached_path(id) {
                        let next_idx =
                            (entity.path_cursor + 1).min(cached.waypoints.len().saturating_sub(1));
                        if let Some(&next_wp) = cached.waypoints.get(next_idx)
                            && next_wp != entity.position
                        {
                            entity.facing =
                                facing_from_delta(entity.position, next_wp, entity.facing);
                            entity.position = next_wp;
                            #[allow(clippy::cast_precision_loss)]
                            {
                                entity.body.physics_body.position = DVec3::new(
                                    next_wp.x as f64,
                                    next_wp.y as f64,
                                    next_wp.z as f64,
                                );
                            }
                            entity.path_cursor = next_idx;
                        }
                    }
                }
                BehaviourIntent::MeleeAttack {
                    target_id,
                    base_damage,
                    target_armor,
                    final_damage,
                    ..
                } => {
                    report.damage_events.push(FaunaDamageEvent {
                        attacker_id: id,
                        attacker_armor,
                        target_id: *target_id,
                        target_armor: *target_armor,
                        base_damage: *base_damage,
                        attack_multiplier: capabilities.attack_multiplier,
                        final_damage: *final_damage,
                        is_melee: true,
                    });
                }
                BehaviourIntent::RangedAttack {
                    target_id,
                    target_armor,
                    final_damage,
                    ..
                } => {
                    report.damage_events.push(FaunaDamageEvent {
                        attacker_id: id,
                        attacker_armor,
                        target_id: *target_id,
                        target_armor: *target_armor,
                        base_damage: entity.def.stats.damage * 0.75,
                        attack_multiplier: capabilities.attack_multiplier,
                        final_damage: *final_damage,
                        is_melee: false,
                    });
                }
                BehaviourIntent::Dig { direction } => {
                    if let LocomotionType::Burrowing { max_hardness } = locomotion {
                        let target = step_world_pos(entity.position, *direction);
                        let voxel = world.get_voxel(target);
                        if voxel.material != 0
                            && materials
                                .get(voxel.material)
                                .is_some_and(|m| m.hardness <= max_hardness)
                        {
                            let _ = world.set_voxel(target, Voxel::VACUUM);
                            report.voxel_edits.push((target, Voxel::VACUUM));
                        }
                    }
                }
                BehaviourIntent::Eat { target_material } => {
                    let mut ate = false;
                    for dir in Direction::all() {
                        let probe = step_world_pos(entity.position, dir);
                        if world.get_voxel(probe).material == *target_material {
                            let _ = world.set_voxel(probe, Voxel::VACUUM);
                            report.voxel_edits.push((probe, Voxel::VACUUM));
                            entity.needs.feed(0.45);
                            ate = true;
                            break;
                        }
                    }
                    if !ate {
                        entity.needs.feed(0.15);
                    }
                }
                BehaviourIntent::Drink => {
                    let down = frame.radial_up_direction(entity.position);
                    let _ = down;
                    entity.needs.hydrate(0.5);
                }
                BehaviourIntent::Sleep => {
                    entity.needs.rest(0.35);
                }
                BehaviourIntent::CallAllies { radius } => {
                    ally_alerts.push((species_name.clone(), entity.position, *radius));
                }
                BehaviourIntent::Hide { .. } | BehaviourIntent::Perch { .. } => {
                    entity.needs.rest(0.1);
                }
                BehaviourIntent::AdvancePatrol { next_index } => {
                    entity.patrol_index = *next_index;
                }
            }
        }
    }
}

fn squared_dist_i64(a: WorldPos, b: WorldPos) -> i128 {
    let dx = i128::from(a.x) - i128::from(b.x);
    let dy = i128::from(a.y) - i128::from(b.y);
    let dz = i128::from(a.z) - i128::from(b.z);
    dx * dx + dy * dy + dz * dz
}

const fn facing_from_delta(from: WorldPos, to: WorldPos, fallback: Direction) -> Direction {
    let dx = to.x - from.x;
    let dy = to.y - from.y;
    let dz = to.z - from.z;
    let ax = dx.unsigned_abs();
    let ay = dy.unsigned_abs();
    let az = dz.unsigned_abs();
    if ax == 0 && ay == 0 && az == 0 {
        return fallback;
    }
    if ax >= ay && ax >= az {
        if dx >= 0 {
            Direction::PosX
        } else {
            Direction::NegX
        }
    } else if az >= ay {
        if dz >= 0 {
            Direction::PosZ
        } else {
            Direction::NegZ
        }
    } else if dy >= 0 {
        Direction::PosY
    } else {
        Direction::NegY
    }
}

/// Deterministic chunk spawn RNG seed derived from `(world_seed, coord, tick, "creature_spawn")`.
#[must_use]
pub fn chunk_spawn_rng_u64(world_seed: u64, coord: ChunkCoord, tick: u64, salt: &str) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"creature_spawn");
    hasher.update(&world_seed.to_le_bytes());
    hasher.update(&coord.x.to_le_bytes());
    hasher.update(&coord.y.to_le_bytes());
    hasher.update(&coord.z.to_le_bytes());
    hasher.update(&tick.to_le_bytes());
    hasher.update(salt.as_bytes());
    let digest = hasher.finalize();
    let b = digest.as_bytes();
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Schedule one-metre steps at species speed, staggering actors over the tick.
#[must_use]
pub fn movement_due(def: &CreatureDef, id: u64, tick: u64, rate: std::num::NonZeroU32) -> bool {
    // Millimetres per second retain fractional speeds without accumulating drift.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "positive species speeds in millimetres per second"
    )]
    let speed = (def.stats.speed * 1000.0).round() as u64;
    let period = u64::from(rate.get()) * 1000;
    // Actor IDs and simulation ticks both start at one.
    let phase = tick.wrapping_sub(1).wrapping_add(id.wrapping_sub(1)) % period;
    phase * speed % period < speed
}

/// Neighbouring steps in order of progress toward a target, in the local gravity frame.
pub fn step_candidates(
    planet: &cosmos_planet::PlanetDef,
    def: &CreatureDef,
    origin: WorldPos,
    target: WorldPos,
) -> impl Iterator<Item = WorldPos> + use<> {
    let distance = |pos: WorldPos| squared_dist_i64(target, pos);
    let mut candidates = Vec::with_capacity(12);
    let grounded = matches!(
        def.locomotion,
        LocomotionType::Walking { .. } | LocomotionType::Climbing { .. }
    );
    for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
        for height in -1..=1 {
            if grounded || height == 0 {
                candidates.push(planet.habitat_offset(origin, dx, height, dz));
            }
        }
    }
    if !grounded {
        for height in [-1, 1] {
            candidates.push(planet.habitat_offset(origin, 0, height, 0));
        }
    }
    let current = distance(origin);
    candidates.retain(|&pos| distance(pos) < current);
    candidates.sort_unstable_by_key(|&pos| (distance(pos), pos.x, pos.y, pos.z));
    candidates.into_iter()
}

/// Face the tangent component of a ground step, including on steep slopes.
///
/// # Panics
///
/// Panics if the two positions are identical.
#[must_use]
pub fn step_facing(
    planet: &cosmos_planet::PlanetDef,
    origin: WorldPos,
    next: WorldPos,
) -> Direction {
    let up = planet.radial_up_step(origin);
    let delta = [next.x - origin.x, next.y - origin.y, next.z - origin.z];
    let axis = (0..3)
        .find(|&i| delta[i] != 0 && up[i] == 0)
        .or_else(|| (0..3).find(|&i| delta[i] != 0))
        .expect("step moves one voxel");
    [
        [Direction::NegX, Direction::PosX],
        [Direction::NegY, Direction::PosY],
        [Direction::NegZ, Direction::PosZ],
    ][axis][usize::from(delta[axis] > 0)]
}

/// Hold a seeded local waypoint for four seconds so an animal can complete a stride.
#[must_use]
pub fn wander_target(
    planet: &cosmos_planet::PlanetDef,
    def: &CreatureDef,
    id: u64,
    home: WorldPos,
    tick: u64,
    rate: std::num::NonZeroU32,
    radius: f32,
) -> WorldPos {
    let epoch = tick / (u64::from(rate.get()) * 4);
    let bits = chunk_spawn_rng_u64(
        planet.seed ^ id,
        home.to_chunk_and_local().0,
        epoch,
        &def.name,
    );
    #[expect(
        clippy::cast_possible_truncation,
        reason = "local roaming radius rounded to voxel metres"
    )]
    let stride = radius.round().max(2.0) as i64;
    let span = 2 * stride + 1;
    planet.habitat_offset(
        home,
        bits.cast_signed().rem_euclid(span) - stride,
        0,
        bits.rotate_left(32).cast_signed().rem_euclid(span) - stride,
    )
}
