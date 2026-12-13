//! Directional body-part damage (`BodyPartMap`), armour reduction, capability penalties,
//! lootable corpse [`VoxelBody`] drops, and bed/spawn-point respawning.
//!
//! Replaces placeholder `health % 6` hit routing with radial-basis directional hit detection,
//! fixed-position `[f32; 6]` body-part serialization, leg-first fall damage spillover, and
//! deterministic corpse persistence (`specs/02` and `specs/04b`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::suboptimal_flops
)]

use std::ops::{Index, IndexMut};

use bitcode::{Decode, Encode};
use cosmos_core::coord::{ChunkCoord, LocalPos, WorldPos};
use cosmos_core::item::{Inventory, ItemRegistry, ItemStack};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::MaterialId;
use cosmos_net::PlayerId;
use cosmos_physics::{BodyRegistry, VoxelBody};
use cosmos_voxel::ChunkData;
use glam::DVec3;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::player_sim::body::{BodyMovementModifiers, GravitySource, PLAYER_HEIGHT_M, PlayerBody};
use crate::player_sim::survival::{
    ArmorSlot, EquipmentLoadout, HEALTH_REGEN_HUNGER_THRESHOLD, PlayerStats,
};

/// Default maximum health of each individual body part.
pub const DEFAULT_PART_MAX_HEALTH: f32 = 100.0;

/// Passive body-part regeneration rate (HP/s) for non-destroyed parts when satiated (`hunger > 50`).
pub const PART_SATIATED_REGEN_PER_SEC: f32 = 0.25;

/// Default corpse persistence duration in 20 Hz ticks (`10 minutes = 12 000 ticks`).
pub const DEFAULT_CORPSE_DESPAWN_TICKS: u64 = 12_000;

/// Default corpse looting interaction reach in SI metres.
pub const CORPSE_LOOT_RANGE_M: f64 = 3.5;

/// Maximum fractional armour damage reduction (`90%` cap per `specs/02`).
pub const MAX_ARMOR_REDUCTION: f32 = 0.9;

/// Canonical six player body parts in fixed network transmission order (`specs/04b`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub enum BodyPart {
    /// Head: governs perception range and screen blur overlay.
    Head,
    /// Torso: governs maximum overall HP proportionally.
    Torso,
    /// Left arm: contributes to tool swing speed, aim accuracy, and carry capability.
    LeftArm,
    /// Right arm: contributes to tool swing speed, aim accuracy, and carry capability.
    RightArm,
    /// Left leg: losing it halves movement speed; losing both disables jumping.
    LeftLeg,
    /// Right leg: losing it halves movement speed; losing both disables jumping.
    RightLeg,
}

impl BodyPart {
    /// Total number of body parts.
    pub const COUNT: usize = 6;

    /// Canonical iteration and fixed-position network array order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Head,
        Self::Torso,
        Self::LeftArm,
        Self::RightArm,
        Self::LeftLeg,
        Self::RightLeg,
    ];

    /// Iterates over all six body parts in canonical order.
    pub fn iter() -> impl ExactSizeIterator<Item = Self> {
        Self::ALL.into_iter()
    }

    /// Returns the fixed array index (`0..6`) for this body part.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Head => 0,
            Self::Torso => 1,
            Self::LeftArm => 2,
            Self::RightArm => 3,
            Self::LeftLeg => 4,
            Self::RightLeg => 5,
        }
    }

    /// Returns the primary [`ArmorSlot`] that shields this body part.
    #[must_use]
    pub const fn primary_armor_slot(self) -> ArmorSlot {
        match self {
            Self::Head => ArmorSlot::Helmet,
            Self::Torso | Self::LeftArm | Self::RightArm => ArmorSlot::Suit,
            Self::LeftLeg | Self::RightLeg => ArmorSlot::Legs,
        }
    }
}

/// Physiological state of one [`BodyPart`] (`specs/04b`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BodyPartState {
    /// Remaining health (`0.0` = destroyed; requires crafted medical item to restore).
    pub health: f32,
    /// Maximum health of this body part.
    pub max_health: f32,
    /// Structural material (flesh, bone, or cybernetic).
    pub material: MaterialId,
}

impl BodyPartState {
    /// Creates a healthy body part with `DEFAULT_PART_MAX_HEALTH` and `material`.
    #[must_use]
    pub const fn healthy(material: MaterialId) -> Self {
        Self {
            health: DEFAULT_PART_MAX_HEALTH,
            max_health: DEFAULT_PART_MAX_HEALTH,
            material,
        }
    }

    /// Normalized health fraction in `[0.0, 1.0]`.
    #[must_use]
    pub fn ratio(self) -> f32 {
        if self.max_health <= 0.0 {
            return 0.0;
        }
        (self.health / self.max_health).clamp(0.0, 1.0)
    }

    /// Returns `true` when the part is destroyed (`health <= 0.0`).
    #[must_use]
    pub fn is_destroyed(self) -> bool {
        self.health <= 0.0
    }
}

/// Fixed-size typed map keyed by [`BodyPart`] (zero-allocation equivalent of
/// `EnumMap<BodyPart, BodyPartState>`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BodyPartMap {
    entries: [BodyPartState; BodyPart::COUNT],
}

impl Default for BodyPartMap {
    fn default() -> Self {
        Self::new_healthy(1)
    }
}

impl BodyPartMap {
    /// Creates a full-health body part map using `material` for every part.
    #[must_use]
    pub const fn new_healthy(material: MaterialId) -> Self {
        Self {
            entries: [BodyPartState::healthy(material); BodyPart::COUNT],
        }
    }

    /// Borrows the [`BodyPartState`] for `part`.
    #[must_use]
    pub const fn get(&self, part: BodyPart) -> &BodyPartState {
        &self.entries[part.index()]
    }

    /// Mutably borrows the [`BodyPartState`] for `part`.
    pub const fn get_mut(&mut self, part: BodyPart) -> &mut BodyPartState {
        &mut self.entries[part.index()]
    }

    /// Iterates over `(BodyPart, &BodyPartState)` in canonical [`BodyPart::ALL`] order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (BodyPart, &BodyPartState)> {
        BodyPart::ALL
            .into_iter()
            .map(|part| (part, &self.entries[part.index()]))
    }

    /// Exports body-part health as a fixed-position `[f32; 6]` array in [`BodyPart::iter()`] order
    /// for deterministic network transmission (`specs/04b`).
    #[must_use]
    pub fn to_network_health_array(&self) -> [f32; BodyPart::COUNT] {
        std::array::from_fn(|i| self.entries[i].health)
    }

    /// Restores a [`BodyPartMap`] from a fixed-position `[f32; 6]` network health array.
    #[must_use]
    pub fn from_network_health_array(
        healths: [f32; BodyPart::COUNT],
        material: MaterialId,
    ) -> Self {
        let entries = std::array::from_fn(|i| BodyPartState {
            health: healths[i].clamp(0.0, DEFAULT_PART_MAX_HEALTH),
            max_health: DEFAULT_PART_MAX_HEALTH,
            material,
        });
        Self { entries }
    }

    /// Computes active gameplay capability penalties derived from current limb states.
    #[must_use]
    pub fn capabilities(&self) -> CapabilityPenalties {
        let head = self[BodyPart::Head].ratio();
        let torso = self[BodyPart::Torso].ratio();
        let left_arm = self[BodyPart::LeftArm].ratio();
        let right_arm = self[BodyPart::RightArm].ratio();
        let left_leg = self[BodyPart::LeftLeg];
        let right_leg = self[BodyPart::RightLeg];

        let avg_arm = f32::midpoint(left_arm, right_arm);
        let destroyed_legs = u8::from(left_leg.is_destroyed()) + u8::from(right_leg.is_destroyed());

        let (move_speed_scale, can_jump, jump_height_scale) = match destroyed_legs {
            0 => {
                let avg_leg = f32::midpoint(left_leg.ratio(), right_leg.ratio());
                (0.75 + 0.25 * avg_leg, true, avg_leg.clamp(0.25, 1.0))
            }
            1 => {
                let intact = if left_leg.is_destroyed() {
                    right_leg.ratio()
                } else {
                    left_leg.ratio()
                };
                // Movement speed halved for one destroyed leg.
                let intact_factor = 0.75 + 0.25 * intact;
                (0.5 * intact_factor, true, 0.5 * intact.max(0.2))
            }
            _ => {
                // Movement speed halved per destroyed leg (0.5 * 0.5 = 0.25); no jumping.
                (0.25, false, 0.0)
            }
        };

        CapabilityPenalties {
            perception_range_scale: 0.35 + 0.65 * head,
            screen_blur: 1.0 - head,
            max_health_scale: torso,
            tool_swing_speed_scale: 0.25 + 0.75 * avg_arm,
            aim_accuracy_scale: 0.25 + 0.75 * avg_arm,
            carry_capacity_scale: 0.40 + 0.60 * (0.5 * torso + 0.5 * avg_arm),
            move_speed_scale,
            jump_height_scale,
            can_jump,
        }
    }

    /// Builds [`BodyMovementModifiers`] combining limb penalties with worn [`EquipmentLoadout`].
    #[must_use]
    pub fn movement_modifiers(&self, loadout: &EquipmentLoadout) -> BodyMovementModifiers {
        let caps = self.capabilities();
        BodyMovementModifiers {
            speed_multiplier: (caps.move_speed_scale * loadout.speed_modifier()).clamp(0.1, 2.0),
            jump_multiplier: caps.jump_height_scale,
            can_jump: caps.can_jump,
            boot_fall_mitigation: loadout.fall_mitigation(),
        }
    }

    /// Regenerates non-destroyed (`health > 0.0`) body parts slowly when satiated (`hunger > 50`).
    ///
    /// Destroyed parts (`health == 0.0`) are never passively regenerated and require crafted
    /// medical restoration via [`Self::restore_part_with_medical_item`].
    pub fn regenerate_with_food(&mut self, hunger: f32, dt_seconds: f32) {
        if hunger <= HEALTH_REGEN_HUNGER_THRESHOLD || dt_seconds <= 0.0 {
            return;
        }
        let delta = PART_SATIATED_REGEN_PER_SEC * dt_seconds;
        for state in &mut self.entries {
            if state.health > 0.0 && state.health < state.max_health {
                state.health = (state.health + delta).min(state.max_health);
            }
        }
    }

    /// Restores a body part (including destroyed parts at `0.0`) using a crafted medical item.
    pub fn restore_part_with_medical_item(&mut self, part: BodyPart, restore_amount: f32) {
        if restore_amount <= 0.0 {
            return;
        }
        let state = self.get_mut(part);
        state.health = (state.health + restore_amount).min(state.max_health);
    }
}

impl Index<BodyPart> for BodyPartMap {
    type Output = BodyPartState;

    fn index(&self, index: BodyPart) -> &Self::Output {
        &self.entries[index.index()]
    }
}

impl IndexMut<BodyPart> for BodyPartMap {
    fn index_mut(&mut self, index: BodyPart) -> &mut Self::Output {
        &mut self.entries[index.index()]
    }
}

/// Functional capability multipliers derived from [`BodyPartMap`] (`specs/04b`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CapabilityPenalties {
    /// Multiplier on sight / perception range (degraded by `Head` damage).
    pub perception_range_scale: f32,
    /// Visual blur intensity in `[0.0, 1.0]` (`0.0` clear, `1.0` head destroyed).
    pub screen_blur: f32,
    /// Multiplier on maximum overall HP (proportional to `Torso` integrity).
    pub max_health_scale: f32,
    /// Multiplier on melee & mining tool swing speed (degraded by `Arm` damage).
    pub tool_swing_speed_scale: f32,
    /// Multiplier on ranged/melee aim accuracy (degraded by `Arm` damage).
    pub aim_accuracy_scale: f32,
    /// Multiplier on effective carry weight/capacity (degraded by `Torso` + `Arm` damage).
    pub carry_capacity_scale: f32,
    /// Multiplier on walking/running speed (halved per destroyed leg).
    pub move_speed_scale: f32,
    /// Multiplier on jump impulse height (`0.0` when both legs destroyed).
    pub jump_height_scale: f32,
    /// Whether the player can jump (`false` when both legs are destroyed).
    pub can_jump: bool,
}

/// Computes diminishing-returns armour damage reduction (`specs/02`):
/// `min(total_armor / (total_armor + 100.0), 0.9)`.
#[must_use]
pub fn armor_damage_reduction(total_armor: f32) -> f32 {
    let armor = total_armor.max(0.0);
    (armor / (armor + 100.0)).min(MAX_ARMOR_REDUCTION)
}

/// Returns the effective armour protecting `part` from `loadout`.
#[must_use]
pub fn armor_for_body_part(loadout: &EquipmentLoadout, part: BodyPart) -> f32 {
    let primary = loadout
        .get(part.primary_armor_slot())
        .map_or(0.0, |p| p.stats.armor.max(0.0));
    match part {
        BodyPart::LeftLeg | BodyPart::RightLeg => {
            let boots = loadout
                .get(ArmorSlot::Boots)
                .map_or(0.0, |b| b.stats.armor.max(0.0));
            primary + boots
        }
        _ => primary,
    }
}

/// Determines which [`BodyPart`] is struck by a hit at `hit_world_pos` relative to the player's
/// radial basis `(feet_pos, up, right)`.
///
/// Works identically across all planetary hemispheres without assuming a Cartesian Y-up axis.
#[must_use]
pub fn route_directional_hit(
    hit_world_pos: DVec3,
    feet_pos: DVec3,
    up: DVec3,
    right: DVec3,
) -> BodyPart {
    let rel = hit_world_pos - feet_pos;
    let height_frac = (rel.dot(up) / PLAYER_HEIGHT_M).clamp(0.0, 1.0);
    let lateral = rel.dot(right);

    if height_frac >= 0.78 {
        BodyPart::Head
    } else if height_frac < 0.45 {
        if lateral < 0.0 {
            BodyPart::LeftLeg
        } else {
            BodyPart::RightLeg
        }
    } else if lateral.abs() > 0.18 {
        if lateral < 0.0 {
            BodyPart::LeftArm
        } else {
            BodyPart::RightArm
        }
    } else {
        BodyPart::Torso
    }
}

/// Result of applying a directional hit or fall impact to a player.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DamageApplication {
    /// Primary body part struck.
    pub hit_part: BodyPart,
    /// Effective damage applied to `hit_part` after armour reduction.
    pub effective_damage: f32,
    /// Overflow damage spilled into `Torso` (e.g. from shattered legs on a hard fall).
    pub torso_spill_damage: f32,
    /// Whether the protecting armour piece broke from durability wear.
    pub armor_piece_broke: bool,
    /// Whether the player died (`stats.health <= 0.0`).
    pub player_died: bool,
}

/// Applies directional damage to `part`, factoring armour reduction, armour wear, limb health,
/// and overall [`PlayerStats`] health/max-health synchronization.
pub fn apply_directional_damage(
    parts: &mut BodyPartMap,
    stats: &mut PlayerStats,
    loadout: &mut EquipmentLoadout,
    part: BodyPart,
    raw_damage: f32,
) -> DamageApplication {
    if raw_damage <= 0.0 {
        return DamageApplication {
            hit_part: part,
            effective_damage: 0.0,
            torso_spill_damage: 0.0,
            armor_piece_broke: false,
            player_died: stats.is_dead(),
        };
    }

    let armor = armor_for_body_part(loadout, part);
    let reduction = armor_damage_reduction(armor);
    let effective = raw_damage * (1.0 - reduction);

    let wear = (raw_damage * 0.25).round().max(1.0) as u32;
    let armor_piece_broke = loadout.degrade_slot(part.primary_armor_slot(), wear);

    let part_state = parts.get_mut(part);
    let before = part_state.health;
    part_state.health = (part_state.health - effective).max(0.0);

    // Excess lethal overflow on a limb spills half into torso; torso damage reduces max HP.
    let overflow = (effective - before).max(0.0);
    let torso_spill = if overflow > 0.0 && part != BodyPart::Torso {
        let spill_armor = armor_for_body_part(loadout, BodyPart::Torso);
        let spill = overflow * 0.5 * (1.0 - armor_damage_reduction(spill_armor));
        let torso = parts.get_mut(BodyPart::Torso);
        torso.health = (torso.health - spill).max(0.0);
        spill
    } else {
        0.0
    };

    // Scale overall health damage by part criticality so non-fatal limb destruction does not
    // immediately kill a full-health player while torso/head hits remain highly dangerous.
    let overall_weight = match part {
        BodyPart::Head => 0.85,
        BodyPart::Torso => 1.0,
        BodyPart::LeftArm | BodyPart::RightArm => 0.45,
        BodyPart::LeftLeg | BodyPart::RightLeg => 0.55,
    };
    stats.health = (stats.health - effective * overall_weight - torso_spill).max(0.0);
    stats.sync_max_health_from_torso(parts[BodyPart::Torso].ratio());

    DamageApplication {
        hit_part: part,
        effective_damage: effective,
        torso_spill_damage: torso_spill,
        armor_piece_broke,
        player_died: stats.is_dead(),
    }
}

/// Applies radial fall-impact damage to `LeftLeg` and `RightLeg` first, spilling any excess past
/// zero leg health into `Torso` (`specs/04b`).
pub fn apply_leg_first_fall_damage(
    parts: &mut BodyPartMap,
    stats: &mut PlayerStats,
    loadout: &mut EquipmentLoadout,
    raw_fall_damage: f32,
) -> DamageApplication {
    if raw_fall_damage <= 0.0 {
        return DamageApplication {
            hit_part: BodyPart::LeftLeg,
            effective_damage: 0.0,
            torso_spill_damage: 0.0,
            armor_piece_broke: false,
            player_died: stats.is_dead(),
        };
    }

    let leg_armor = armor_for_body_part(loadout, BodyPart::LeftLeg);
    let leg_effective_total = raw_fall_damage * (1.0 - armor_damage_reduction(leg_armor));
    let half = leg_effective_total * 0.5;

    let wear = (raw_fall_damage * 0.25).round().max(1.0) as u32;
    let broke_boots = loadout.degrade_slot(ArmorSlot::Boots, wear);
    let broke_legs = loadout.degrade_slot(ArmorSlot::Legs, wear);

    let mut leg_overflow = 0.0_f32;
    for leg in [BodyPart::LeftLeg, BodyPart::RightLeg] {
        let leg_part = parts.get_mut(leg);
        let absorbed = leg_part.health.min(half);
        leg_part.health = (leg_part.health - half).max(0.0);
        leg_overflow += (half - absorbed).max(0.0);
    }

    let torso_spill = if leg_overflow > 0.0 {
        let torso_armor = armor_for_body_part(loadout, BodyPart::Torso);
        let eff_spill = leg_overflow * (1.0 - armor_damage_reduction(torso_armor));
        let torso = parts.get_mut(BodyPart::Torso);
        torso.health = (torso.health - eff_spill).max(0.0);
        eff_spill
    } else {
        0.0
    };

    stats.health = (stats.health - leg_effective_total * 0.5 - torso_spill).max(0.0);
    stats.sync_max_health_from_torso(parts[BodyPart::Torso].ratio());

    DamageApplication {
        hit_part: BodyPart::LeftLeg,
        effective_damage: leg_effective_total,
        torso_spill_damage: torso_spill,
        armor_piece_broke: broke_boots || broke_legs,
        player_died: stats.is_dead(),
    }
}

/// Priority-ordered respawn target: bed/sleeping bag -> planet spawn point -> world spawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RespawnPoint {
    /// Player-claimed bed or sleeping bag position (highest priority).
    pub bed: Option<WorldPos>,
    /// Active planet surface spawn point (second priority).
    pub planet_spawn: Option<WorldPos>,
    /// Fallback world origin spawn point.
    pub world_spawn: WorldPos,
}

impl RespawnPoint {
    /// Resolves the authoritative respawn coordinate according to `specs/02` priority order.
    #[must_use]
    pub const fn resolve(self) -> WorldPos {
        if let Some(bed) = self.bed {
            bed
        } else if let Some(planet) = self.planet_spawn {
            planet
        } else {
            self.world_spawn
        }
    }
}

/// Inert lootable corpse container backed by a [`VoxelBody`] in [`BodyRegistry`].
#[derive(Debug, Clone, PartialEq)]
pub struct CorpseContainer {
    /// Identifier of the inert corpse [`VoxelBody`] inside [`BodyRegistry`].
    pub body_id: u64,
    /// Player who died and dropped this corpse.
    pub owner: PlayerId,
    /// World position of the corpse in SI metres.
    pub position: DVec3,
    /// Lootable items (dropped inventory + equipped gear).
    pub loot: Vec<ItemStack>,
    /// Authoritative tick when the corpse was created.
    pub created_tick: u64,
    /// Authoritative tick at or after which the corpse despawns.
    pub despawn_tick: u64,
}

/// Errors returned by corpse looting interactions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorpseLootError {
    /// No active corpse matches the requested `body_id`.
    CorpseNotFound,
    /// Looting player is outside [`CORPSE_LOOT_RANGE_M`].
    OutOfRange,
    /// Requested loot slot index is out of bounds.
    InvalidSlot,
}

/// Authoritative registry of active lootable player corpses.
#[derive(Debug, Default)]
pub struct CorpseRegistry {
    corpses: FxHashMap<u64, CorpseContainer>,
    next_body_id: u64,
}

impl CorpseRegistry {
    /// Creates an empty corpse registry with body IDs starting at `first_body_id`.
    #[must_use]
    pub fn new(first_body_id: u64) -> Self {
        Self {
            corpses: FxHashMap::default(),
            next_body_id: first_body_id.max(1),
        }
    }

    /// Borrows a corpse container by its `VoxelBody` identifier.
    #[must_use]
    pub fn get(&self, body_id: u64) -> Option<&CorpseContainer> {
        self.corpses.get(&body_id)
    }

    /// Returns the number of active lootable corpses.
    #[must_use]
    pub fn len(&self) -> usize {
        self.corpses.len()
    }

    /// Returns `true` when no corpses are currently active.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.corpses.is_empty()
    }

    /// Drops a dead player's inventory and equipped gear into a newly spawned inert [`VoxelBody`]
    /// corpse registered in `bodies`.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_corpse_from_player(
        &mut self,
        owner: PlayerId,
        death_position: DVec3,
        corpse_material: MaterialId,
        inventory: &mut Inventory,
        loadout: &mut EquipmentLoadout,
        bodies: &mut BodyRegistry,
        materials: &MaterialRegistry,
        current_tick: u64,
        despawn_ticks: u64,
    ) -> u64 {
        let body_id = self.next_body_id;
        self.next_body_id = self.next_body_id.saturating_add(1);

        // Drain all inventory stacks, cursor item, and worn equipment into the corpse.
        let mut loot = Vec::new();
        let existing_stacks: Vec<ItemStack> = inventory
            .slots()
            .iter()
            .filter_map(|slot| slot.stack)
            .collect();
        for stack in existing_stacks {
            let extracted = inventory.extract_item(stack.item, stack.count);
            if extracted > 0 {
                loot.push(ItemStack {
                    item: stack.item,
                    count: extracted,
                    durability: stack.durability,
                });
            }
        }
        if let Some(cursor_stack) = inventory.cursor() {
            inventory.set_cursor(None);
            loot.push(cursor_stack);
        }
        loot.extend(loadout.drain_all_stacks());

        // Construct a 1x2x1 inert VoxelBody at the death position.
        let mut voxel_body = VoxelBody::new(body_id);
        voxel_body.position = death_position;
        let mut chunk = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
        let mat = if corpse_material == 0 {
            1
        } else {
            corpse_material
        };
        chunk.material[LocalPos::new(0, 0, 0).to_index()] = mat;
        chunk.material[LocalPos::new(0, 1, 0).to_index()] = mat;
        voxel_body.insert_chunk(ChunkCoord { x: 0, y: 0, z: 0 }, chunk);
        voxel_body.recompute_mass_properties(materials);
        bodies.insert(voxel_body);

        self.corpses.insert(
            body_id,
            CorpseContainer {
                body_id,
                owner,
                position: death_position,
                loot,
                created_tick: current_tick,
                despawn_tick: current_tick.saturating_add(despawn_ticks),
            },
        );
        body_id
    }

    /// Transfers as many items as fit from corpse `body_id` into `recipient_inventory`.
    ///
    /// Any items that do not fit remain safely inside the corpse.
    ///
    /// # Errors
    ///
    /// Returns [`CorpseLootError::CorpseNotFound`] or [`CorpseLootError::OutOfRange`].
    pub fn loot_all(
        &mut self,
        body_id: u64,
        looter_position: DVec3,
        recipient_inventory: &mut Inventory,
        items: &ItemRegistry,
    ) -> Result<Vec<ItemStack>, CorpseLootError> {
        let corpse = self
            .corpses
            .get_mut(&body_id)
            .ok_or(CorpseLootError::CorpseNotFound)?;
        if looter_position.distance(corpse.position) > CORPSE_LOOT_RANGE_M {
            return Err(CorpseLootError::OutOfRange);
        }

        let mut looted = Vec::new();
        let mut remaining = Vec::new();
        for stack in corpse.loot.drain(..) {
            if let Some(leftover) = recipient_inventory.insert_stack(items, stack) {
                let moved = stack.count.saturating_sub(leftover.count);
                if moved > 0 {
                    looted.push(ItemStack {
                        item: stack.item,
                        count: moved,
                        durability: stack.durability,
                    });
                }
                remaining.push(leftover);
            } else {
                looted.push(stack);
            }
        }
        corpse.loot = remaining;
        Ok(looted)
    }

    /// Despawns all corpses whose `despawn_tick <= current_tick`, removing their [`VoxelBody`]
    /// from `bodies`. Returns the list of despawned body IDs.
    pub fn despawn_expired(&mut self, current_tick: u64, bodies: &mut BodyRegistry) -> Vec<u64> {
        let mut expired: Vec<u64> = self
            .corpses
            .values()
            .filter(|corpse| current_tick >= corpse.despawn_tick)
            .map(|corpse| corpse.body_id)
            .collect();
        expired.sort_unstable();
        for id in &expired {
            self.corpses.remove(id);
            bodies.remove(*id);
        }
        expired
    }
}

/// Complete outcome of handling player death and respawning at the resolved [`RespawnPoint`].
#[derive(Debug, Clone)]
pub struct RespawnOutcome {
    /// Body ID of the lootable corpse [`VoxelBody`] spawned at the death site.
    pub corpse_body_id: u64,
    /// Authoritative respawn voxel coordinate selected from bed / planet spawn / world spawn.
    pub respawn_pos: WorldPos,
    /// Fresh healthy [`PlayerBody`] positioned at `respawn_pos`.
    pub fresh_body: PlayerBody,
    /// Fresh full-health [`BodyPartMap`].
    pub fresh_parts: BodyPartMap,
    /// Fresh healthy [`PlayerStats`].
    pub fresh_stats: PlayerStats,
    /// Empty default-capacity [`Inventory`].
    pub fresh_inventory: Inventory,
    /// Empty [`EquipmentLoadout`].
    pub fresh_loadout: EquipmentLoadout,
}

/// Executes full death handling + respawn: drops all items/equipment into a lootable corpse
/// `VoxelBody`, increments `death_count`, and constructs fresh state at `respawn.resolve()`.
#[allow(clippy::too_many_arguments)]
pub fn handle_death_and_respawn(
    player_id: PlayerId,
    death_position: DVec3,
    corpse_material: MaterialId,
    respawn: RespawnPoint,
    gravity: Option<&GravitySource>,
    inventory: &mut Inventory,
    loadout: &mut EquipmentLoadout,
    death_count: &mut u32,
    corpses: &mut CorpseRegistry,
    bodies: &mut BodyRegistry,
    materials: &MaterialRegistry,
    current_tick: u64,
    despawn_ticks: u64,
) -> RespawnOutcome {
    let corpse_body_id = corpses.spawn_corpse_from_player(
        player_id,
        death_position,
        corpse_material,
        inventory,
        loadout,
        bodies,
        materials,
        current_tick,
        despawn_ticks,
    );
    *death_count = death_count.saturating_add(1);
    let respawn_pos = respawn.resolve();
    RespawnOutcome {
        corpse_body_id,
        respawn_pos,
        fresh_body: PlayerBody::spawn_at(respawn_pos, gravity),
        fresh_parts: BodyPartMap::new_healthy(corpse_material),
        fresh_stats: PlayerStats::default(),
        fresh_inventory: Inventory::default_player(),
        fresh_loadout: EquipmentLoadout::default(),
    }
}
