//! Authoritative player physics, SI metabolic survival, directional limb damage, tools/combat,
//! and atomic trade subsystem for `cosmos-engine` (GitHub issue #35).
//!
//! Submodules:
//! - [`body`]: Spherical radial [`PlayerBody`] with parallel-transported tangent basis, 1 m ledge
//!   auto-step, fluid-buoyancy swimming, climbing, 6-DoF zero-G EVA jetpack, and fall impacts.
//! - [`survival`]: SI metabolic [`PlayerStats`] (hunger, `< 50 kPa`/underwater O2 + tanks,
//!   homeothermic `310.15 K` + 5-slot `{Helmet, Suit, Legs, Boots, Backpack}` insulation,
//!   Sievert radiation).
//! - [`limb_damage`]: Fixed-map [`BodyPartMap`] (`BodyPart -> BodyPartState`), directional hit
//!   routing, capability penalties, lootable corpse [`VoxelBody`] drops, and bed respawn.
//! - [`combat`]: Hardness/tier/durability mining, world-interaction machine crafting I/O, melee
//!   strikes, ballistic [`VoxelBody`] projectiles, and timed voxel-destroying explosives.
//! - [`trade`]: Server-validated two-phase atomic face-to-face trade with tamper/disconnect
//!   rollback, territory- and power-scoped [`MarketTerminal`]s, and radio [`TradeBeacon`]s.

pub mod body;
pub mod combat;
pub mod limb_damage;
pub mod survival;
pub mod trade;

use cosmos_core::coord::WorldPos;
use cosmos_core::item::Inventory;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::MaterialId;
use cosmos_net::PlayerId;
use cosmos_physics::BodyRegistry;
use cosmos_voxel::VoxelWorld;

pub use body::{
    AUTO_STEP_MAX_HEIGHT_M, BASE_JUMP_SPEED_MPS, BASE_WALK_SPEED_MPS, BodyMovementModifiers,
    BodyStepOutcome, CLIMB_SPEED_MPS, FALL_DAMAGE_PER_MPS, GravitySource, JETPACK_ACCEL_MPS2,
    JETPACK_FUEL_BURN_PER_SEC, MAX_FALL_SPEED_MPS, MAX_SPRINT_STAMINA, MovementState,
    PLAYER_CAPSULE_RADIUS_M, PLAYER_EYE_HEIGHT_M, PLAYER_HEIGHT_M, PlayerBody, PlayerMoveInput,
    SAFE_LANDING_SPEED_MPS, SPRINT_SPEED_MULTIPLIER, ZERO_G_GRAVITY_THRESHOLD_MPS2,
    intersects_solid_capsule, is_solid_voxel, normalise_pos, relative_position_m,
    segment_aabb_distance_sq,
};
pub use combat::{
    ActiveExplosive, BallisticProjectile, BlastEntityImpact, CombatTarget,
    DROPPED_ITEM_DECAY_TICKS, DetonationReport, DroppedItemEntity, DroppedItemRegistry,
    ExplosiveManager, ExplosiveSpec, MACHINE_INTERACT_RANGE_M, MELEE_REACH_M, MINING_REACH_M,
    MachineIoError, MachineIoOutcome, MeleeHit, MineOutcome, MiningSession, ProjectileImpact,
    ProjectileManager, ProjectileSpec, compute_mine_time_seconds, extract_output_from_machine,
    insert_held_item_into_machine, max_harvestable_hardness, perform_melee_strike,
    required_tier_for_hardness, step_mining, tool_tier_multiplier,
};
pub use limb_damage::{
    BodyPart, BodyPartMap, BodyPartState, CORPSE_LOOT_RANGE_M, CapabilityPenalties,
    CorpseContainer, CorpseLootError, CorpseRegistry, DEFAULT_CORPSE_DESPAWN_TICKS,
    DEFAULT_PART_MAX_HEALTH, DamageApplication, MAX_ARMOR_REDUCTION, PART_SATIATED_REGEN_PER_SEC,
    RespawnOutcome, RespawnPoint, apply_directional_damage, apply_leg_first_fall_damage,
    armor_damage_reduction, armor_for_body_part, handle_death_and_respawn, route_directional_hit,
};
pub use survival::{
    ArmorSlot, CORE_TEMP_NORM_K, CORE_TEMP_SAFE_MAX_K, CORE_TEMP_SAFE_MIN_K, DEFAULT_MAX_HEALTH,
    EquipmentLoadout, EquippedPiece, HEALTH_REGEN_HUNGER_THRESHOLD, HEALTH_REGEN_PER_SEC,
    HUNGER_BASE_DRAIN_PER_SEC, LETHAL_HYPERTHERMIA_K, MAX_HUNGER, MAX_OXYGEN,
    MIN_BREATHABLE_PRESSURE_PA, OXYGEN_BASE_DRAIN_PER_SEC, OXYGEN_REFILL_PER_SEC, PlayerStats,
    RADIATION_DECAY_PER_SEC_SV, RADIATION_LETHAL_DAMAGE_PER_SEC, RADIATION_LETHAL_THRESHOLD_SV,
    RADIATION_SICKNESS_PEAK_DAMAGE_PER_SEC, RADIATION_SICKNESS_THRESHOLD_SV, SEVERE_HYPOTHERMIA_K,
    STARVATION_DAMAGE_PER_SEC, SUFFOCATION_DAMAGE_PER_SEC, SuitEquipStats, SurvivalEnvironment,
    SurvivalTickOutcome, TEMP_DRIFT_TAU_S, TEMP_RECOVER_TAU_S, THERMAL_DAMAGE_PER_SEC_PER_K,
    UNEQUIPPED_AMBIENT_MAX_K, UNEQUIPPED_AMBIENT_MIN_K,
};
pub use trade::{
    BuyOrder, FACE_TO_FACE_TRADE_RANGE_M, FaceToFaceTradeManager, FaceToFaceTradeSession,
    MIN_TERMINAL_POWER_SATISFACTION, MarketTerminal, OrderPostResult, RelayedListing, SellOrder,
    TerritoryAccess, TerritoryScope, TradeAuditKind, TradeBeacon, TradeBeaconNetwork,
    TradeConfirmResult, TradeError, TradeLogEntry, TradeRollbackReason, TradeSessionState,
};

/// Integrated authoritative player state coupling spherical physics, SI survival, limb health,
/// equipment, inventory, mining, and respawn tracking.
#[derive(Debug, Clone)]
pub struct PlayerSimActor {
    /// Authoritative player identifier.
    pub player_id: PlayerId,
    /// Spherical-radial continuous physics body.
    pub body: PlayerBody,
    /// Per-limb physiological state map.
    pub parts: BodyPartMap,
    /// SI metabolic survival stats.
    pub stats: PlayerStats,
    /// Five-slot worn equipment loadout.
    pub loadout: EquipmentLoadout,
    /// Player item inventory (capacity tracks backpack slot bonus).
    pub inventory: Inventory,
    /// Active mining progress against a target voxel.
    pub mining: MiningSession,
    /// Priority-ordered respawn target (bed -> planet spawn -> world spawn).
    pub respawn: RespawnPoint,
    /// Cumulative player death counter.
    pub death_count: u32,
}

/// Combined outcome emitted by [`PlayerSimActor::step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerSimTickOutcome {
    /// Spherical body physics step metrics.
    pub body: BodyStepOutcome,
    /// Optional leg-first fall damage applied on landing.
    pub fall_damage: Option<DamageApplication>,
    /// SI metabolic survival step metrics.
    pub survival: SurvivalTickOutcome,
    /// Whether the player died and respawned during this step.
    pub respawned_corpse_id: Option<u64>,
}

impl PlayerSimActor {
    /// Spawns a healthy [`PlayerSimActor`] at `spawn` with `corpse_material` assigned to its parts.
    #[must_use]
    pub fn spawn(
        player_id: PlayerId,
        spawn: WorldPos,
        corpse_material: MaterialId,
        gravity: Option<&GravitySource>,
    ) -> Self {
        Self {
            player_id,
            body: PlayerBody::spawn_at(spawn, gravity),
            parts: BodyPartMap::new_healthy(corpse_material),
            stats: PlayerStats::default(),
            loadout: EquipmentLoadout::default(),
            inventory: Inventory::default_player(),
            mining: MiningSession::default(),
            respawn: RespawnPoint {
                bed: None,
                planet_spawn: Some(spawn),
                world_spawn: WorldPos { x: 0, y: 0, z: 0 },
            },
            death_count: 0,
        }
    }

    /// Synchronizes backpack EVA jetpack fuel capacity when equipping a new backpack.
    pub fn refill_jetpack_from_loadout(&mut self) {
        self.body
            .set_jetpack_fuel(self.loadout.jetpack_fuel_capacity());
    }

    /// Advances physics, leg-first fall damage, SI survival, satiated limb regeneration, and
    /// automatic corpse drop + respawn on death by `dt_seconds`.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        world: &VoxelWorld,
        materials: &MaterialRegistry,
        gravity: Option<&GravitySource>,
        climbable_materials: &[MaterialId],
        input: PlayerMoveInput,
        mut env: SurvivalEnvironment,
        corpses: &mut CorpseRegistry,
        bodies: &mut BodyRegistry,
        current_tick: u64,
        dt_seconds: f32,
    ) -> PlayerSimTickOutcome {
        let modifiers = self.parts.movement_modifiers(&self.loadout);
        let body_out = self.body.step(
            world,
            materials,
            gravity,
            climbable_materials,
            input,
            modifiers,
            dt_seconds,
        );

        let fall_damage = if body_out.fall_damage > 0.0 {
            Some(apply_leg_first_fall_damage(
                &mut self.parts,
                &mut self.stats,
                &mut self.loadout,
                body_out.fall_damage,
            ))
        } else {
            None
        };

        env.head_submerged |= self.body.movement().head_submerged;
        let survival_out = self.stats.step(
            &env,
            &self.loadout,
            self.body.movement().sprinting,
            dt_seconds,
        );

        if !self.stats.is_dead() {
            self.parts
                .regenerate_with_food(self.stats.hunger, dt_seconds);
            self.stats
                .sync_max_health_from_torso(self.parts[BodyPart::Torso].ratio());
        }

        let respawned_corpse_id = if self.stats.is_dead() {
            let mat = self.parts[BodyPart::Torso].material;
            let outcome = handle_death_and_respawn(
                self.player_id,
                self.body.world_position(),
                mat,
                self.respawn,
                gravity,
                &mut self.inventory,
                &mut self.loadout,
                &mut self.death_count,
                corpses,
                bodies,
                materials,
                current_tick,
                DEFAULT_CORPSE_DESPAWN_TICKS,
            );
            self.body = outcome.fresh_body;
            self.parts = outcome.fresh_parts;
            self.stats = outcome.fresh_stats;
            self.inventory = outcome.fresh_inventory;
            self.loadout = outcome.fresh_loadout;
            self.mining.reset();
            Some(outcome.corpse_body_id)
        } else {
            None
        };

        PlayerSimTickOutcome {
            body: body_out,
            fall_damage,
            survival: survival_out,
            respawned_corpse_id,
        }
    }
}
