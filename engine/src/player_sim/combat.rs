//! Tool-gated mining (`hardness`, tool tier, durability), world-interaction machine/crafting I/O,
//! melee combat, ballistic [`VoxelBody`] projectiles, and timed voxel-destroying explosives.
//!
//! All physical quantities use SI units (`m`, `s`, `kg`, `N·s`, `Pa`, `K`) and deterministic
//! fixed-timestep updates (`specs/02-gameplay-and-progression.md`).

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::suboptimal_flops
)]

use cosmos_core::coord::{ChunkCoord, LocalPos, WorldPos};
use cosmos_core::item::{Inventory, ItemId, ItemKind, ItemRegistry, ItemStack, ToolType};
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_industry::MachineState;
use cosmos_net::PlayerId;
use cosmos_physics::{BodyRegistry, VoxelBody};
use cosmos_voxel::{ChunkData, VoxelWorld};
use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::compat::{voxel_pressure_pascal, voxel_temperature_kelvin};
use crate::player_sim::body::{GravitySource, is_solid_voxel, normalise_pos};
use crate::player_sim::limb_damage::{BodyPart, route_directional_hit};

/// Default player block mining reach in SI metres.
pub const MINING_REACH_M: f64 = 5.0;

/// Default world-interaction reach for inserting/extracting machine items in SI metres.
pub const MACHINE_INTERACT_RANGE_M: f64 = 4.0;

/// Melee weapon/tool attack reach in SI metres (`specs/02`).
pub const MELEE_REACH_M: f64 = 2.5;

/// Default dropped world-item decay duration in 20 Hz ticks (`5 minutes = 6 000 ticks`).
pub const DROPPED_ITEM_DECAY_TICKS: u64 = 6_000;

/// Molar mass of dry Earth-like air in SI `kg/mol` (used for ideal-gas aerodynamic drag).
const AIR_MOLAR_MASS_KG_PER_MOL: f64 = 0.028_964_7;

/// Universal gas constant in SI `J / (mol * K)`.
const UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K: f64 = 8.314_462_6;

/// Returns the spec-02 mining speed multiplier for a tool tier:
/// bare hand (`0`) = `0.5`, stone (`1`) = `1.0`, copper (`2`) = `1.5`,
/// iron (`3`) = `2.0`, steel (`4`) = `3.0`, advanced (`5+`) = `5.0`.
#[must_use]
pub const fn tool_tier_multiplier(tier: u8) -> f32 {
    match tier {
        0 => 0.5,
        1 => 1.0,
        2 => 1.5,
        3 => 2.0,
        4 => 3.0,
        _ => 5.0,
    }
}

/// Returns the maximum material `hardness` harvestable by a tool of `tier`.
#[must_use]
pub const fn max_harvestable_hardness(tier: u8) -> f32 {
    match tier {
        0 => 0.5,
        1 => 1.6,
        2 => 4.5,
        3 => 8.0,
        4 => 16.0,
        _ => f32::INFINITY,
    }
}

/// Returns the minimum tool tier required to harvest a material with `hardness`.
#[must_use]
pub fn required_tier_for_hardness(hardness: f32) -> u8 {
    for tier in 0..=5 {
        if hardness <= max_harvestable_hardness(tier) {
            return tier;
        }
    }
    5
}

/// Computes total mining time in SI seconds (`specs/02`):
/// `base_hardness / (tool_efficiency * tier_multiplier * arm_swing_speed_scale)`.
#[must_use]
pub fn compute_mine_time_seconds(
    base_hardness: f32,
    tool_efficiency: f32,
    tool_tier: u8,
    arm_swing_speed_scale: f32,
) -> f32 {
    let denom =
        tool_efficiency.max(0.1) * tool_tier_multiplier(tool_tier) * arm_swing_speed_scale.max(0.1);
    (base_hardness.max(0.0) / denom).max(0.05)
}

/// Active continuous mining progress against a single target voxel.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct MiningSession {
    /// Currently targeted voxel coordinate, if any.
    pub target: Option<WorldPos>,
    /// Accumulated mining time in SI seconds on `target`.
    pub elapsed_seconds: f32,
    /// Required total mining time in SI seconds for the current tool/material pair.
    pub required_seconds: f32,
}

impl MiningSession {
    /// Resets any in-progress mining timer.
    pub const fn reset(&mut self) {
        self.target = None;
        self.elapsed_seconds = 0.0;
        self.required_seconds = 0.0;
    }

    /// Returns normalized mining progress in `[0.0, 1.0]`.
    #[must_use]
    pub fn progress_fraction(&self) -> f32 {
        if self.required_seconds <= 0.0 {
            return 0.0;
        }
        (self.elapsed_seconds / self.required_seconds).clamp(0.0, 1.0)
    }
}

/// Outcome of a single [`step_mining`] call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MineOutcome {
    /// Target voxel is outside [`MINING_REACH_M`].
    OutOfRange,
    /// Target voxel is vacuum or non-solid.
    EmptyTarget,
    /// Held tool tier cannot harvest a material of this hardness.
    InsufficientTier {
        /// Minimum required tool tier.
        required_tier: u8,
        /// Active held tool tier (`0` for bare hands).
        tool_tier: u8,
        /// Target material hardness.
        material_hardness: f32,
    },
    /// Mining is underway on `pos`.
    InProgress {
        /// Target voxel coordinate.
        pos: WorldPos,
        /// Completion fraction in `[0.0, 1.0)`.
        progress_fraction: f32,
    },
    /// Voxel was broken, durability consumed, and drop inserted into inventory.
    Harvested {
        /// Broken voxel coordinate.
        pos: WorldPos,
        /// Material that was mined.
        material: MaterialId,
        /// Harvested block item ID, if registered in `ItemRegistry`.
        harvested_item: Option<ItemId>,
        /// Whether the held tool broke (`durability == 0`) on this harvest.
        tool_broke: bool,
        /// Remaining durability on the held tool, if applicable.
        remaining_durability: Option<u32>,
    },
}

/// Advances hardness- and tool-tier-gated mining against `target_pos` by `dt_seconds`.
#[allow(clippy::too_many_arguments)]
pub fn step_mining(
    session: &mut MiningSession,
    actor_pos: DVec3,
    target_pos: WorldPos,
    hotbar_index: usize,
    arm_swing_speed_scale: f32,
    dt_seconds: f32,
    world: &mut VoxelWorld,
    materials: &MaterialRegistry,
    items: &ItemRegistry,
    inventory: &mut Inventory,
) -> MineOutcome {
    let target_center = DVec3::new(
        target_pos.x as f64 + 0.5,
        target_pos.y as f64 + 0.5,
        target_pos.z as f64 + 0.5,
    );
    if actor_pos.distance(target_center) > MINING_REACH_M {
        session.reset();
        return MineOutcome::OutOfRange;
    }

    let voxel = world.get_voxel(target_pos);
    if voxel.material == 0 {
        session.reset();
        return MineOutcome::EmptyTarget;
    }
    let Some(mat_def) = materials.get(voxel.material) else {
        session.reset();
        return MineOutcome::EmptyTarget;
    };
    if mat_def.phase_at_293k != Phase::Solid {
        session.reset();
        return MineOutcome::EmptyTarget;
    }

    let (tool_tier, tool_efficiency, uses_durability) = inventory
        .stack_at_hotbar(hotbar_index)
        .and_then(|stack| items.get(stack.item))
        .map_or((0u8, 1.0_f32, false), |def| match def.kind {
            ItemKind::Tool {
                tier, efficiency, ..
            } => (tier, efficiency, true),
            _ => (0, 1.0, false),
        });

    if mat_def.hardness > max_harvestable_hardness(tool_tier) {
        session.reset();
        return MineOutcome::InsufficientTier {
            required_tier: required_tier_for_hardness(mat_def.hardness),
            tool_tier,
            material_hardness: mat_def.hardness,
        };
    }

    let required = compute_mine_time_seconds(
        mat_def.hardness,
        tool_efficiency,
        tool_tier,
        arm_swing_speed_scale,
    );
    if session.target != Some(target_pos) {
        session.target = Some(target_pos);
        session.elapsed_seconds = 0.0;
    }
    session.required_seconds = required;
    session.elapsed_seconds += dt_seconds.max(0.0);

    if session.elapsed_seconds + 1e-5 < required {
        return MineOutcome::InProgress {
            pos: target_pos,
            progress_fraction: session.progress_fraction(),
        };
    }

    // Complete harvest: break voxel, spend 1 durability, grant block drop.
    world.set_voxel(target_pos, Voxel::VACUUM);
    let remaining_durability = if uses_durability {
        inventory.spend_hotbar_durability(hotbar_index, 1)
    } else {
        None
    };
    let tool_broke = remaining_durability == Some(0);

    let harvested_item = items.item_for_material(voxel.material);
    if let Some(item_id) = harvested_item {
        let _overflow = inventory.insert_stack(
            items,
            ItemStack {
                item: item_id,
                count: 1,
                durability: items[item_id].default_durability(),
            },
        );
    }

    session.reset();
    MineOutcome::Harvested {
        pos: target_pos,
        material: voxel.material,
        harvested_item,
        tool_broke,
        remaining_durability,
    }
}

/// Errors returned by world-interaction machine crafting I/O (`specs/02` "no crafting menu").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MachineIoError {
    /// Player is outside [`MACHINE_INTERACT_RANGE_M`].
    OutOfRange,
    /// Held hotbar slot is empty when attempting to insert into a machine.
    EmptyHand,
    /// Machine input buffer is at maximum slot capacity.
    InputBufferFull,
    /// Machine output buffer has no items to extract.
    OutputBufferEmpty,
    /// Player inventory is full and cannot accept extracted items.
    InventoryFull,
}

/// Result of a direct world-interaction machine transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MachineIoOutcome {
    /// Inserted an input item into `MachineState::input_buffer`.
    InputInserted {
        /// Transferred item identifier.
        item: ItemId,
        /// Number of units transferred.
        count: u16,
    },
    /// Inserted a fuel item to heat/power a furnace or generator.
    FuelInserted {
        /// Fuel item identifier.
        item: ItemId,
        /// Temperature rise applied in SI kelvin.
        heat_added_k: u16,
    },
    /// Extracted a finished output item from `MachineState::output_buffer`.
    OutputExtracted {
        /// Extracted item identifier.
        item: ItemId,
        /// Number of units extracted into player inventory.
        count: u16,
    },
}

/// Transfers items directly from the player's held hotbar slot into a world machine's input or
/// fuel slot without any drag-and-drop crafting grid (`specs/02`).
///
/// # Errors
///
/// Returns [`MachineIoError`] if out of range, hand empty, or buffer full.
#[allow(clippy::too_many_arguments)]
pub fn insert_held_item_into_machine(
    actor_pos: DVec3,
    machine_pos: WorldPos,
    machine: &mut MachineState,
    max_input_slots: usize,
    inventory: &mut Inventory,
    hotbar_index: usize,
    max_count: u16,
    items: &ItemRegistry,
) -> Result<MachineIoOutcome, MachineIoError> {
    let machine_center = DVec3::new(
        machine_pos.x as f64 + 0.5,
        machine_pos.y as f64 + 0.5,
        machine_pos.z as f64 + 0.5,
    );
    if actor_pos.distance(machine_center) > MACHINE_INTERACT_RANGE_M {
        return Err(MachineIoError::OutOfRange);
    }

    let held = inventory
        .stack_at_hotbar(hotbar_index)
        .ok_or(MachineIoError::EmptyHand)?;
    let transfer_count = max_count.max(1).min(held.count);
    let def = &items[held.item];

    if let ItemKind::Fuel { energy_per_unit } = def.kind {
        let extracted = inventory.extract_item(held.item, 1);
        if extracted == 0 {
            return Err(MachineIoError::EmptyHand);
        }
        let heat_added = (energy_per_unit * 0.5).round().clamp(50.0, 1_200.0) as u16;
        machine.temperature = machine.temperature.saturating_add(heat_added).min(2_400);
        return Ok(MachineIoOutcome::FuelInserted {
            item: held.item,
            heat_added_k: heat_added,
        });
    }

    if let Some(existing) = machine
        .input_buffer
        .iter_mut()
        .find(|s| s.item == held.item && s.durability == held.durability)
    {
        let extracted = inventory.extract_item(held.item, transfer_count);
        existing.count = existing.count.saturating_add(extracted);
        return Ok(MachineIoOutcome::InputInserted {
            item: held.item,
            count: extracted,
        });
    }

    if machine.input_buffer.len() >= max_input_slots.min(4) {
        return Err(MachineIoError::InputBufferFull);
    }

    let extracted = inventory.extract_item(held.item, transfer_count);
    machine.input_buffer.push(ItemStack {
        item: held.item,
        count: extracted,
        durability: held.durability,
    });
    Ok(MachineIoOutcome::InputInserted {
        item: held.item,
        count: extracted,
    })
}

/// Extracts finished items from a world machine's output buffer directly into the player's
/// inventory (`specs/02`).
///
/// # Errors
///
/// Returns [`MachineIoError`] if out of range, output empty, or player inventory full.
pub fn extract_output_from_machine(
    actor_pos: DVec3,
    machine_pos: WorldPos,
    machine: &mut MachineState,
    inventory: &mut Inventory,
    items: &ItemRegistry,
) -> Result<MachineIoOutcome, MachineIoError> {
    let machine_center = DVec3::new(
        machine_pos.x as f64 + 0.5,
        machine_pos.y as f64 + 0.5,
        machine_pos.z as f64 + 0.5,
    );
    if actor_pos.distance(machine_center) > MACHINE_INTERACT_RANGE_M {
        return Err(MachineIoError::OutOfRange);
    }

    let Some(output_stack) = machine.output_buffer.pop() else {
        return Err(MachineIoError::OutputBufferEmpty);
    };

    if let Some(leftover) = inventory.insert_stack(items, output_stack) {
        let moved = output_stack.count.saturating_sub(leftover.count);
        machine.output_buffer.push(leftover);
        if moved == 0 {
            return Err(MachineIoError::InventoryFull);
        }
        return Ok(MachineIoOutcome::OutputExtracted {
            item: output_stack.item,
            count: moved,
        });
    }

    Ok(MachineIoOutcome::OutputExtracted {
        item: output_stack.item,
        count: output_stack.count,
    })
}

/// A single-voxel dropped item resting in the world with a 5-minute decay timer (`specs/02`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DroppedItemEntity {
    /// Unique dropped item identifier.
    pub id: u64,
    /// World voxel position where the item rests.
    pub position: WorldPos,
    /// Item stack contained in the drop.
    pub stack: ItemStack,
    /// Authoritative tick when dropped.
    pub spawned_tick: u64,
    /// Authoritative tick at or after which the drop decays.
    pub despawn_tick: u64,
}

/// Registry of dropped world items with deterministic 5-minute decay.
#[derive(Debug, Default)]
pub struct DroppedItemRegistry {
    drops: Vec<DroppedItemEntity>,
    next_id: u64,
}

impl DroppedItemRegistry {
    /// Drops `count` units of `item` from `inventory` into the world at `position`.
    pub fn drop_from_inventory(
        &mut self,
        position: WorldPos,
        item: ItemId,
        count: u16,
        inventory: &mut Inventory,
        current_tick: u64,
    ) -> Option<u64> {
        let extracted = inventory.extract_item(item, count);
        if extracted == 0 {
            return None;
        }
        self.next_id = self.next_id.saturating_add(1);
        let id = self.next_id;
        self.drops.push(DroppedItemEntity {
            id,
            position,
            stack: ItemStack {
                item,
                count: extracted,
                durability: None,
            },
            spawned_tick: current_tick,
            despawn_tick: current_tick.saturating_add(DROPPED_ITEM_DECAY_TICKS),
        });
        Some(id)
    }

    /// Picks up all dropped items within `pickup_range_m` of `actor_pos` into `inventory`.
    pub fn pickup_nearby(
        &mut self,
        actor_pos: DVec3,
        pickup_range_m: f64,
        inventory: &mut Inventory,
        items: &ItemRegistry,
    ) -> Vec<ItemStack> {
        let mut picked = Vec::new();
        let mut remaining = Vec::with_capacity(self.drops.len());
        for mut drop in self.drops.drain(..) {
            let center = DVec3::new(
                drop.position.x as f64 + 0.5,
                drop.position.y as f64 + 0.5,
                drop.position.z as f64 + 0.5,
            );
            if actor_pos.distance(center) <= pickup_range_m {
                if let Some(leftover) = inventory.insert_stack(items, drop.stack) {
                    let moved = drop.stack.count.saturating_sub(leftover.count);
                    if moved > 0 {
                        picked.push(ItemStack {
                            item: drop.stack.item,
                            count: moved,
                            durability: drop.stack.durability,
                        });
                    }
                    drop.stack = leftover;
                    remaining.push(drop);
                } else {
                    picked.push(drop.stack);
                }
            } else {
                remaining.push(drop);
            }
        }
        self.drops = remaining;
        picked
    }

    /// Removes all dropped items whose `despawn_tick <= current_tick`.
    pub fn despawn_expired(&mut self, current_tick: u64) -> usize {
        let before = self.drops.len();
        self.drops.retain(|drop| current_tick < drop.despawn_tick);
        before - self.drops.len()
    }

    /// Returns active dropped items.
    #[must_use]
    pub fn items(&self) -> &[DroppedItemEntity] {
        &self.drops
    }
}

/// Target capsule descriptor used for melee, ballistic, and explosive hit resolution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CombatTarget {
    /// Target entity or player identifier.
    pub id: u64,
    /// Target feet position in SI metres.
    pub feet_pos: DVec3,
    /// Target local radial `up` unit vector.
    pub up: DVec3,
    /// Target local tangent `right` unit vector.
    pub right: DVec3,
    /// Capsule radius in SI metres.
    pub radius_m: f64,
    /// Capsule height in SI metres.
    pub height_m: f64,
}

impl CombatTarget {
    /// Center point of the target capsule.
    #[must_use]
    pub fn center(&self) -> DVec3 {
        self.feet_pos + self.up * (0.5 * self.height_m)
    }

    /// Returns `true` if `point` lies inside this target's radially-oriented capsule.
    #[must_use]
    pub fn contains_point(&self, point: DVec3) -> bool {
        let rel = point - self.feet_pos;
        let h = rel.dot(self.up);
        let h_clamped = h.clamp(
            self.radius_m,
            (self.height_m - self.radius_m).max(self.radius_m),
        );
        let axis_pt = self.feet_pos + self.up * h_clamped;
        (point - axis_pt).length_squared() <= self.radius_m * self.radius_m
    }
}

/// Result of a melee weapon/tool strike.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeleeHit {
    /// Struck target identifier.
    pub target_id: u64,
    /// World-space contact point in SI metres.
    pub hit_point: DVec3,
    /// Body part struck based on target's radial basis.
    pub hit_part: BodyPart,
    /// Raw pre-armour melee damage.
    pub raw_damage: f32,
    /// Knockback impulse vector in SI `N·s`.
    pub knockback_impulse_ns: DVec3,
    /// Cooldown before the next swing in SI seconds (scaled by arm health).
    pub swing_cooldown_s: f32,
    /// Whether the held tool broke on this strike.
    pub tool_broke: bool,
}

/// Performs a forward melee ray-cast (`<= 2.5 m`), resolving terrain occlusion, directional body
/// part hit, knockback impulse, arm-health swing cooldown, and tool durability wear.
#[allow(clippy::too_many_arguments)]
pub fn perform_melee_strike(
    attacker_eye: DVec3,
    look_dir: DVec3,
    hotbar_index: usize,
    arm_swing_speed_scale: f32,
    targets: &[CombatTarget],
    world: &VoxelWorld,
    materials: &MaterialRegistry,
    items: &ItemRegistry,
    inventory: &mut Inventory,
) -> Option<MeleeHit> {
    let dir = look_dir.normalize_or_zero();
    if dir.length_squared() < 0.5 {
        return None;
    }

    let (raw_damage, base_cooldown_s, knockback_ns, uses_durability) = inventory
        .stack_at_hotbar(hotbar_index)
        .and_then(|stack| items.get(stack.item))
        .map_or((6.0_f32, 0.55_f32, 180.0_f64, false), |def| {
            match def.kind {
                ItemKind::Tool {
                    tool_type, tier, ..
                } => {
                    let tier_bonus = f32::from(tier) * 5.0;
                    match tool_type {
                        ToolType::Sword => (16.0 + tier_bonus * 1.5, 0.45, 320.0, true),
                        ToolType::Axe | ToolType::Hammer => (14.0 + tier_bonus, 0.70, 380.0, true),
                        ToolType::Pickaxe | ToolType::Shovel | ToolType::Wrench => {
                            (10.0 + tier_bonus * 0.8, 0.60, 240.0, true)
                        }
                    }
                }
                _ => (6.0, 0.55, 180.0, false),
            }
        });

    let steps = 25u32;
    let step_len = MELEE_REACH_M / f64::from(steps);
    for step in 1..=steps {
        let sample = attacker_eye + dir * (step_len * f64::from(step));
        let (vpos, _) = normalise_pos(WorldPos { x: 0, y: 0, z: 0 }, sample);
        if is_solid_voxel(world, materials, vpos) {
            return None;
        }
        if let Some(target) = targets.iter().find(|t| t.contains_point(sample)) {
            let hit_part = route_directional_hit(sample, target.feet_pos, target.up, target.right);
            let tool_broke = if uses_durability {
                inventory.spend_hotbar_durability(hotbar_index, 1) == Some(0)
            } else {
                false
            };
            return Some(MeleeHit {
                target_id: target.id,
                hit_point: sample,
                hit_part,
                raw_damage,
                knockback_impulse_ns: dir * knockback_ns,
                swing_cooldown_s: base_cooldown_s / arm_swing_speed_scale.max(0.25),
                tool_broke,
            });
        }
    }
    None
}

/// Physical parameters of a ballistic [`VoxelBody`] projectile (`specs/02`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProjectileSpec {
    /// Projectile mass in SI kilograms.
    pub mass_kg: f64,
    /// Aerodynamic cross-sectional area in SI `m^2`.
    pub cross_section_m2: f64,
    /// Dimensionless aerodynamic drag coefficient `C_d`.
    pub drag_coeff: f64,
    /// Raw kinetic impact damage on entity hit.
    pub damage: f32,
    /// Maximum voxel hardness destroyed at terrain impact (`0.0` = no voxel destruction).
    pub max_destructible_hardness: f32,
    /// Maximum flight lifetime in SI seconds before despawn.
    pub lifetime_s: f32,
    /// Voxel material assigned to the projectile's [`VoxelBody`].
    pub voxel_material: MaterialId,
}

impl ProjectileSpec {
    /// Arrow fired from a bow (`0.05 kg`, moderate drag, breaks fragile wood/dirt).
    #[must_use]
    pub const fn arrow() -> Self {
        Self {
            mass_kg: 0.05,
            cross_section_m2: 0.002,
            drag_coeff: 0.45,
            damage: 28.0,
            max_destructible_hardness: 0.4,
            lifetime_s: 12.0,
            voxel_material: 5,
        }
    }

    /// High-velocity iron slug fired from a railgun (`0.5 kg`, penetrates stone).
    #[must_use]
    pub const fn railgun_slug() -> Self {
        Self {
            mass_kg: 0.5,
            cross_section_m2: 0.004,
            drag_coeff: 0.25,
            damage: 75.0,
            max_destructible_hardness: 1.6,
            lifetime_s: 15.0,
            voxel_material: 3,
        }
    }
}

/// Active ballistic projectile tracked alongside its [`VoxelBody`] in [`BodyRegistry`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BallisticProjectile {
    /// Identifier of the projectile's [`VoxelBody`] in [`BodyRegistry`].
    pub body_id: u64,
    /// Firing player identifier.
    pub owner: PlayerId,
    /// Physical ballistic specification.
    pub spec: ProjectileSpec,
    /// Remaining flight time before automatic despawn in SI seconds.
    pub remaining_lifetime_s: f32,
}

/// Impact event produced when a ballistic projectile strikes terrain or an entity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProjectileImpact {
    /// Projectile struck a solid voxel.
    Terrain {
        /// Projectile body ID (now despawned).
        body_id: u64,
        /// Struck voxel coordinate.
        voxel_pos: WorldPos,
        /// Material of the struck voxel.
        material: MaterialId,
        /// Whether the voxel was destroyed by impact energy.
        voxel_destroyed: bool,
        /// Exact impact point in SI metres.
        impact_point: DVec3,
        /// Impact velocity in SI `m/s`.
        impact_velocity: DVec3,
    },
    /// Projectile struck a [`CombatTarget`].
    Entity {
        /// Projectile body ID (now despawned).
        body_id: u64,
        /// Struck target identifier.
        target_id: u64,
        /// World-space hit point in SI metres.
        hit_point: DVec3,
        /// Directional body part struck.
        hit_part: BodyPart,
        /// Raw impact damage.
        damage: f32,
        /// Momentum transfer impulse in SI `N·s`.
        impulse_ns: DVec3,
    },
}

/// Authoritative manager for ballistic [`VoxelBody`] projectiles.
#[derive(Debug)]
pub struct ProjectileManager {
    projectiles: Vec<BallisticProjectile>,
    next_body_id: u64,
}

impl Default for ProjectileManager {
    fn default() -> Self {
        Self::new(100_000)
    }
}

impl ProjectileManager {
    /// Creates an empty projectile manager with body IDs starting at `first_body_id`.
    #[must_use]
    pub const fn new(first_body_id: u64) -> Self {
        Self {
            projectiles: Vec::new(),
            next_body_id: first_body_id,
        }
    }

    /// Returns currently flying projectiles.
    #[must_use]
    pub fn active(&self) -> &[BallisticProjectile] {
        &self.projectiles
    }

    /// Spawns a ballistic [`VoxelBody`] projectile at `origin` with initial `velocity_mps`.
    pub fn spawn(
        &mut self,
        owner: PlayerId,
        origin: DVec3,
        velocity_mps: DVec3,
        spec: ProjectileSpec,
        bodies: &mut BodyRegistry,
        materials: &MaterialRegistry,
    ) -> u64 {
        let body_id = self.next_body_id;
        self.next_body_id = self.next_body_id.saturating_add(1);

        let mut body = VoxelBody::new(body_id);
        body.position = origin;
        body.velocity = velocity_mps;
        let mut chunk = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
        chunk.material[LocalPos::new(0, 0, 0).to_index()] = spec.voxel_material.max(1);
        body.insert_chunk(ChunkCoord { x: 0, y: 0, z: 0 }, chunk);
        body.recompute_mass_properties(materials);
        body.mass = spec.mass_kg.max(1e-3);
        bodies.insert(body);

        self.projectiles.push(BallisticProjectile {
            body_id,
            owner,
            spec,
            remaining_lifetime_s: spec.lifetime_s,
        });
        body_id
    }

    /// Advances all active ballistic projectiles under radial gravity and ideal-gas atmospheric
    /// drag, sweeping collisions against targets and terrain.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn step_all(
        &mut self,
        world: &mut VoxelWorld,
        materials: &MaterialRegistry,
        gravity: Option<&GravitySource>,
        targets: &[CombatTarget],
        bodies: &mut BodyRegistry,
        dt_seconds: f32,
    ) -> Vec<ProjectileImpact> {
        let dt = f64::from(dt_seconds.max(0.0));
        let mut impacts = Vec::new();
        let mut survivors = Vec::with_capacity(self.projectiles.len());

        for mut proj in self.projectiles.drain(..) {
            proj.remaining_lifetime_s -= dt_seconds;
            if proj.remaining_lifetime_s <= 0.0 {
                bodies.remove(proj.body_id);
                continue;
            }

            let Some(body) = bodies.get_mut(proj.body_id) else {
                continue;
            };
            let prev_pos = body.position;
            let (curr_vpos, curr_off) = normalise_pos(WorldPos { x: 0, y: 0, z: 0 }, prev_pos);

            // Radial planetary gravity + ideal-gas aerodynamic drag (zero in vacuum).
            let grav_accel =
                gravity.map_or(DVec3::ZERO, |src| src.gravity_vector(curr_vpos, curr_off));
            let local_voxel = world.get_voxel(curr_vpos);
            let pressure_pa = f64::from(voxel_pressure_pascal(local_voxel));
            let temp_k = f64::from(voxel_temperature_kelvin(local_voxel)).max(1.0);
            let rho = if pressure_pa > 0.0 {
                (pressure_pa * AIR_MOLAR_MASS_KG_PER_MOL)
                    / (UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K * temp_k)
            } else {
                0.0
            };

            let speed = body.velocity.length();
            let drag_accel = if rho > 0.0 && speed > 1e-6 {
                let drag_mag =
                    0.5 * rho * proj.spec.drag_coeff * proj.spec.cross_section_m2 * speed * speed
                        / proj.spec.mass_kg.max(1e-3);
                // Clamp drag deceleration so explicit integration never reverses velocity.
                let clamped_drag = drag_mag.min(speed / dt.max(1e-6));
                -(body.velocity / speed) * clamped_drag
            } else {
                DVec3::ZERO
            };

            body.velocity += (grav_accel + drag_accel) * dt;
            let next_pos = prev_pos + body.velocity * dt;
            let vel_snapshot = body.velocity;

            // Sweep segment [prev_pos, next_pos] for entity or terrain impact.
            let seg = next_pos - prev_pos;
            let seg_len = seg.length();
            let sweep_steps = ((seg_len / 0.15).ceil() as u32).max(1);
            let mut hit: Option<ProjectileImpact> = None;

            for step in 1..=sweep_steps {
                let t = f64::from(step) / f64::from(sweep_steps);
                let pt = prev_pos + seg * t;

                if let Some(target) = targets.iter().find(|tgt| tgt.contains_point(pt)) {
                    let hit_part =
                        route_directional_hit(pt, target.feet_pos, target.up, target.right);
                    hit = Some(ProjectileImpact::Entity {
                        body_id: proj.body_id,
                        target_id: target.id,
                        hit_point: pt,
                        hit_part,
                        damage: proj.spec.damage,
                        impulse_ns: vel_snapshot * proj.spec.mass_kg,
                    });
                    break;
                }

                let (vpos, _) = normalise_pos(WorldPos { x: 0, y: 0, z: 0 }, pt);
                if is_solid_voxel(world, materials, vpos) {
                    let mat = world.get_voxel(vpos).material;
                    let hardness = materials.get(mat).map_or(f32::INFINITY, |m| m.hardness);
                    let voxel_destroyed = hardness <= proj.spec.max_destructible_hardness;
                    if voxel_destroyed {
                        world.set_voxel(vpos, Voxel::VACUUM);
                    }
                    hit = Some(ProjectileImpact::Terrain {
                        body_id: proj.body_id,
                        voxel_pos: vpos,
                        material: mat,
                        voxel_destroyed,
                        impact_point: pt,
                        impact_velocity: vel_snapshot,
                    });
                    break;
                }
            }

            if let Some(impact) = hit {
                bodies.remove(proj.body_id);
                impacts.push(impact);
            } else {
                body.position = next_pos;
                survivors.push(proj);
            }
        }

        self.projectiles = survivors;
        impacts
    }
}

/// Parameters defining a timed voxel-destroying explosive (`specs/02`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExplosiveSpec {
    /// Fuse duration in SI seconds before detonation.
    pub fuse_seconds: f32,
    /// Spherical blast radius in SI metres.
    pub blast_radius_m: f64,
    /// Reference radius in SI metres for inverse-square falloff `1 / (1 + (r / r_ref)^2)`.
    pub reference_radius_m: f64,
    /// Peak blast damage at epicenter.
    pub peak_damage: f32,
    /// Peak radial outward impulse in SI `N·s` at epicenter.
    pub peak_impulse_ns: f64,
    /// Maximum voxel hardness destroyed within `blast_radius_m`.
    pub max_destructible_hardness: f32,
}

impl ExplosiveSpec {
    /// Placed TNT charge (`3.0 s` fuse, `4.0 m` blast radius, destroys stone and iron ore).
    #[must_use]
    pub const fn tnt() -> Self {
        Self {
            fuse_seconds: 3.0,
            blast_radius_m: 4.0,
            reference_radius_m: 1.0,
            peak_damage: 120.0,
            peak_impulse_ns: 4_000.0,
            max_destructible_hardness: 2.5,
        }
    }

    /// Thrown fragmentation grenade (`2.5 s` fuse, `3.0 m` blast radius).
    #[must_use]
    pub const fn grenade() -> Self {
        Self {
            fuse_seconds: 2.5,
            blast_radius_m: 3.0,
            reference_radius_m: 1.0,
            peak_damage: 85.0,
            peak_impulse_ns: 2_200.0,
            max_destructible_hardness: 1.5,
        }
    }

    /// Computes inverse-square attenuation factor in `(0.0, 1.0]` for distance `dist_m`.
    #[must_use]
    pub fn inverse_square_attenuation(&self, dist_m: f64) -> f64 {
        let ratio = dist_m.max(0.0) / self.reference_radius_m.max(0.1);
        1.0 / (1.0 + ratio * ratio)
    }
}

/// Active timed explosive (either placed on terrain or thrown as a dynamic [`VoxelBody`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActiveExplosive {
    /// Unique explosive identifier.
    pub id: u64,
    /// Player who placed or threw the explosive.
    pub owner: PlayerId,
    /// Optional dynamic [`VoxelBody`] ID for thrown explosives.
    pub body_id: Option<u64>,
    /// Current epicenter position in SI metres.
    pub position: DVec3,
    /// Remaining fuse timer in SI seconds.
    pub fuse_remaining_s: f32,
    /// Explosive parameters.
    pub spec: ExplosiveSpec,
}

/// Per-entity impact recorded during an explosive detonation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlastEntityImpact {
    /// Affected target identifier.
    pub target_id: u64,
    /// Distance from detonation epicenter in SI metres.
    pub distance_m: f64,
    /// Inverse-square attenuation factor applied.
    pub attenuation: f64,
    /// Raw blast damage dealt to target.
    pub damage: f32,
    /// Radial outward impulse vector in SI `N·s`.
    pub impulse_ns: DVec3,
}

/// Summary report emitted when an [`ActiveExplosive`] detonates.
#[derive(Debug, Clone, PartialEq)]
pub struct DetonationReport {
    /// Identifier of the detonated explosive.
    pub explosive_id: u64,
    /// Detonation center in SI metres.
    pub center: DVec3,
    /// Coordinates of all voxels destroyed by the blast.
    pub destroyed_voxels: Vec<WorldPos>,
    /// Entity blast damage and inverse-square impulse records.
    pub entity_impacts: Vec<BlastEntityImpact>,
    /// Dynamic [`VoxelBody`] IDs that received radial blast impulses.
    pub bodies_impulsed: Vec<u64>,
}

/// Authoritative manager for placed and thrown timed voxel-destroying explosives.
#[derive(Debug)]
pub struct ExplosiveManager {
    active: Vec<ActiveExplosive>,
    next_explosive_id: u64,
    next_body_id: u64,
}

impl Default for ExplosiveManager {
    fn default() -> Self {
        Self::new(1, 200_000)
    }
}

impl ExplosiveManager {
    /// Creates an empty explosive manager.
    #[must_use]
    pub const fn new(first_explosive_id: u64, first_body_id: u64) -> Self {
        Self {
            active: Vec::new(),
            next_explosive_id: first_explosive_id,
            next_body_id: first_body_id,
        }
    }

    /// Returns currently ticking explosives.
    #[must_use]
    pub fn active(&self) -> &[ActiveExplosive] {
        &self.active
    }

    /// Places a stationary timed explosive at `pos`.
    pub fn place(&mut self, owner: PlayerId, pos: WorldPos, spec: ExplosiveSpec) -> u64 {
        let id = self.next_explosive_id;
        self.next_explosive_id = self.next_explosive_id.saturating_add(1);
        self.active.push(ActiveExplosive {
            id,
            owner,
            body_id: None,
            position: DVec3::new(pos.x as f64 + 0.5, pos.y as f64 + 0.5, pos.z as f64 + 0.5),
            fuse_remaining_s: spec.fuse_seconds.max(0.0),
            spec,
        });
        id
    }

    /// Throws a timed explosive as a dynamic [`VoxelBody`] from `origin` with `velocity_mps`.
    pub fn throw_explosive(
        &mut self,
        owner: PlayerId,
        origin: DVec3,
        velocity_mps: DVec3,
        spec: ExplosiveSpec,
        bodies: &mut BodyRegistry,
        materials: &MaterialRegistry,
    ) -> u64 {
        let id = self.next_explosive_id;
        self.next_explosive_id = self.next_explosive_id.saturating_add(1);
        let body_id = self.next_body_id;
        self.next_body_id = self.next_body_id.saturating_add(1);

        let mut body = VoxelBody::new(body_id);
        body.position = origin;
        body.velocity = velocity_mps;
        let mut chunk = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
        chunk.material[LocalPos::new(0, 0, 0).to_index()] = 1;
        body.insert_chunk(ChunkCoord { x: 0, y: 0, z: 0 }, chunk);
        body.recompute_mass_properties(materials);
        body.mass = 1.0;
        bodies.insert(body);

        self.active.push(ActiveExplosive {
            id,
            owner,
            body_id: Some(body_id),
            position: origin,
            fuse_remaining_s: spec.fuse_seconds.max(0.0),
            spec,
        });
        id
    }

    /// Steps explosive physics and fuses by `dt_seconds`, detonating expired charges with
    /// spherical voxel destruction and inverse-square blast impulse/damage.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn step_all(
        &mut self,
        world: &mut VoxelWorld,
        materials: &MaterialRegistry,
        gravity: Option<&GravitySource>,
        targets: &[CombatTarget],
        bodies: &mut BodyRegistry,
        dt_seconds: f32,
    ) -> Vec<DetonationReport> {
        let dt = f64::from(dt_seconds.max(0.0));
        let mut detonations = Vec::new();
        let mut remaining = Vec::with_capacity(self.active.len());

        for mut exp in self.active.drain(..) {
            // Integrate thrown explosive body if attached.
            if let Some(body_id) = exp.body_id
                && let Some(body) = bodies.get_mut(body_id)
            {
                let (vpos, off) = normalise_pos(WorldPos { x: 0, y: 0, z: 0 }, body.position);
                let g = gravity.map_or(DVec3::ZERO, |src| src.gravity_vector(vpos, off));
                body.velocity += g * dt;
                let candidate_pos = body.position + body.velocity * dt;
                let (candidate_voxel, _) =
                    normalise_pos(WorldPos { x: 0, y: 0, z: 0 }, candidate_pos);
                if is_solid_voxel(world, materials, candidate_voxel) {
                    body.velocity = DVec3::ZERO;
                } else {
                    body.position = candidate_pos;
                }
                exp.position = body.position;
            }

            exp.fuse_remaining_s -= dt_seconds;
            if exp.fuse_remaining_s > 0.0 {
                remaining.push(exp);
                continue;
            }

            // Detonate! Remove thrown body first so we don't impulse ourselves.
            if let Some(body_id) = exp.body_id {
                bodies.remove(body_id);
            }

            let center = exp.position;
            let radius = exp.spec.blast_radius_m.max(0.0);
            let radius_sq = radius * radius;
            let mut destroyed_voxels = Vec::new();

            let min_x = (center.x - radius).floor() as i64;
            let max_x = (center.x + radius).ceil() as i64;
            let min_y = (center.y - radius).floor() as i64;
            let max_y = (center.y + radius).ceil() as i64;
            let min_z = (center.z - radius).floor() as i64;
            let max_z = (center.z + radius).ceil() as i64;

            for vz in min_z..=max_z {
                for vy in min_y..=max_y {
                    for vx in min_x..=max_x {
                        let voxel_center =
                            DVec3::new(vx as f64 + 0.5, vy as f64 + 0.5, vz as f64 + 0.5);
                        if voxel_center.distance_squared(center) > radius_sq {
                            continue;
                        }
                        let pos = WorldPos {
                            x: vx,
                            y: vy,
                            z: vz,
                        };
                        let voxel = world.get_voxel(pos);
                        if voxel.material == 0 {
                            continue;
                        }
                        let hardness = materials
                            .get(voxel.material)
                            .map_or(f32::INFINITY, |m| m.hardness);
                        if hardness <= exp.spec.max_destructible_hardness {
                            world.set_voxel(pos, Voxel::VACUUM);
                            destroyed_voxels.push(pos);
                        }
                    }
                }
            }

            // Compute inverse-square blast damage and outward impulse for targets.
            let mut entity_impacts = Vec::new();
            for target in targets {
                let offset = target.center() - center;
                let dist = offset.length();
                if dist > radius {
                    continue;
                }
                let attenuation = exp.spec.inverse_square_attenuation(dist);
                let dir = if dist > 1e-6 {
                    offset / dist
                } else {
                    target.up
                };
                entity_impacts.push(BlastEntityImpact {
                    target_id: target.id,
                    distance_m: dist,
                    attenuation,
                    damage: (f64::from(exp.spec.peak_damage) * attenuation) as f32,
                    impulse_ns: dir * (exp.spec.peak_impulse_ns * attenuation),
                });
            }

            // Apply inverse-square impulses to all dynamic VoxelBodies within blast radius.
            let mut body_ids: Vec<u64> = bodies.iter().map(|(&id, _)| id).collect();
            body_ids.sort_unstable();
            let mut bodies_impulsed = Vec::new();
            for bid in body_ids {
                if let Some(body) = bodies.get_mut(bid) {
                    if body.mass <= 0.0 {
                        continue;
                    }
                    let offset = body.position - center;
                    let dist = offset.length();
                    if dist > radius {
                        continue;
                    }
                    let attenuation = exp.spec.inverse_square_attenuation(dist);
                    let dir = if dist > 1e-6 { offset / dist } else { DVec3::Y };
                    let impulse = dir * (exp.spec.peak_impulse_ns * attenuation);
                    body.velocity += impulse / body.mass;
                    bodies_impulsed.push(bid);
                }
            }

            detonations.push(DetonationReport {
                explosive_id: exp.id,
                center,
                destroyed_voxels,
                entity_impacts,
                bodies_impulsed,
            });
        }

        self.active = remaining;
        detonations
    }
}
