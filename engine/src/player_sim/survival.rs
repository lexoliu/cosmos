//! SI metabolic survival dynamics and 5-slot equipment loadout (`Helmet`, `Suit`, `Legs`,
//! `Boots`, `Backpack`).
//!
//! Implements the exact SI physiological formulas from `specs/02-gameplay-and-progression.md`:
//! - Hunger consumption (`0.5 / min` base, `2x` sprinting), starvation (`1 HP/s`), and satiated
//!   regeneration (`0.5 HP/s` when `hunger > 50`).
//! - Pressure-gated (`P >= 50 kPa`) and non-submerged oxygen balance with tank scaling
//!   `(1.0 + oxygen_capacity_seconds / 50.0)` and suffocation (`5 HP/s`).
//! - Homeothermic `310.15 K` core temperature balanced across `283.0..=305.0 K` unequipped ambient
//!   air, widened by 5-slot thermal insulation `[283 - I, 305 + 0.5 * I]`.
//! - Sievert (`Sv`) equivalent radiation dose accumulation, shielding mitigation, ambient decay,
//!   sickness (`> 0.5 Sv`), and lethal exposure (`>= 1.0 Sv`).

#![allow(clippy::suboptimal_flops)]

use cosmos_core::item::{DEFAULT_INVENTORY_CAPACITY, EquipSlot, ItemStack};
use cosmos_core::voxel::Voxel;
use serde::{Deserialize, Serialize};

use crate::compat::{voxel_pressure_pascal, voxel_temperature_kelvin};

/// Default maximum health points when torso integrity is 100%.
pub const DEFAULT_MAX_HEALTH: f32 = 100.0;

/// Maximum hunger reserve.
pub const MAX_HUNGER: f32 = 100.0;

/// Maximum oxygen reserve.
pub const MAX_OXYGEN: f32 = 100.0;

/// Homeothermic normal human core body temperature in SI kelvin (`37.0 °C`).
pub const CORE_TEMP_NORM_K: f32 = 310.15;

/// Lower bound of the safe core body temperature band in SI kelvin (`35.0 °C`).
pub const CORE_TEMP_SAFE_MIN_K: f32 = 308.0;

/// Upper bound of the safe core body temperature band in SI kelvin (`39.0 °C`).
pub const CORE_TEMP_SAFE_MAX_K: f32 = 312.0;

/// Severe hypothermia core temperature threshold in SI kelvin.
pub const SEVERE_HYPOTHERMIA_K: f32 = 301.0;

/// Lethal hyperthermia core temperature threshold in SI kelvin.
pub const LETHAL_HYPERTHERMIA_K: f32 = 317.0;

/// Lower bound of the unequipped ambient thermal-neutral band in SI kelvin (`10.0 °C`).
pub const UNEQUIPPED_AMBIENT_MIN_K: f32 = 283.0;

/// Upper bound of the unequipped ambient thermal-neutral band in SI kelvin (`32.0 °C`).
pub const UNEQUIPPED_AMBIENT_MAX_K: f32 = 305.0;

/// Core temperature relaxation time constant in SI seconds inside the comfort band.
pub const TEMP_RECOVER_TAU_S: f32 = 60.0;

/// Core temperature drift time constant in SI seconds outside the comfort band.
pub const TEMP_DRIFT_TAU_S: f32 = 120.0;

/// Thermal HP drain coefficient in `HP / (s * K)` outside the safe core band.
pub const THERMAL_DAMAGE_PER_SEC_PER_K: f32 = 0.5;

/// Minimum ambient breathable air pressure in SI pascals (`50 kPa`).
pub const MIN_BREATHABLE_PRESSURE_PA: f32 = 50_000.0;

/// Base hunger drain rate (`0.5 / minute` = `1/120` per second).
pub const HUNGER_BASE_DRAIN_PER_SEC: f32 = 0.5 / 60.0;

/// Health drain per second during starvation (`hunger == 0`).
pub const STARVATION_DAMAGE_PER_SEC: f32 = 1.0;

/// Minimum hunger level required for passive health regeneration.
pub const HEALTH_REGEN_HUNGER_THRESHOLD: f32 = 50.0;

/// Passive health regeneration rate in HP/s when satiated (`hunger > 50`).
pub const HEALTH_REGEN_PER_SEC: f32 = 0.5;

/// Base oxygen depletion rate per second in vacuum, `< 50 kPa`, anoxic gas, or underwater.
pub const OXYGEN_BASE_DRAIN_PER_SEC: f32 = 2.0;

/// Passive oxygen refill rate per second in breathable atmosphere (`>= 50 kPa`, not submerged).
pub const OXYGEN_REFILL_PER_SEC: f32 = 25.0;

/// Health drain per second during suffocation (`oxygen == 0`).
pub const SUFFOCATION_DAMAGE_PER_SEC: f32 = 5.0;

/// Ambient equivalent radiation dose decay rate outside radiation zones (`Sv/s`).
pub const RADIATION_DECAY_PER_SEC_SV: f32 = 0.0001;

/// Equivalent dose threshold (`Sv`) above which radiation sickness causes damage.
pub const RADIATION_SICKNESS_THRESHOLD_SV: f32 = 0.5;

/// Equivalent dose threshold (`Sv`) causing rapid lethal radiation poisoning.
pub const RADIATION_LETHAL_THRESHOLD_SV: f32 = 1.0;

/// Health drain per second at lethal radiation dose (`>= 1.0 Sv`).
pub const RADIATION_LETHAL_DAMAGE_PER_SEC: f32 = 25.0;

/// Peak radiation sickness health drain per second between `0.5 Sv` and `1.0 Sv`.
pub const RADIATION_SICKNESS_PEAK_DAMAGE_PER_SEC: f32 = 2.0;

/// Canonical 5-slot armour and utility equipment slots from `specs/02` and `specs/04b`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArmorSlot {
    /// Head armour, radiation/thermal protection, O2 feed.
    Helmet,
    /// Torso pressure seal, thermal insulation, armour.
    Suit,
    /// Leg armour, thermal/radiation shielding.
    Legs,
    /// Foot armour, impact/traction modifiers.
    Boots,
    /// Inventory slot bonus, O2 tank seconds, EVA jetpack fuel.
    Backpack,
}

impl ArmorSlot {
    /// All five equipment slots in canonical order.
    pub const ALL: [Self; 5] = [
        Self::Helmet,
        Self::Suit,
        Self::Legs,
        Self::Boots,
        Self::Backpack,
    ];

    /// Maps a `cosmos-core` [`EquipSlot`] onto its corresponding [`ArmorSlot`].
    #[must_use]
    pub const fn from_core_slot(slot: EquipSlot) -> Self {
        match slot {
            EquipSlot::Head => Self::Helmet,
            EquipSlot::Chest => Self::Suit,
            EquipSlot::Legs => Self::Legs,
            EquipSlot::Feet => Self::Boots,
            EquipSlot::Backpack => Self::Backpack,
        }
    }
}

/// SI equipment stat modifiers for a single worn item (matching `specs/02` `EquipStats`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SuitEquipStats {
    /// Armour rating contributing to diminishing-returns damage reduction.
    pub armor: f32,
    /// Ambient thermal comfort range widening in SI kelvin.
    pub insulation_k: f32,
    /// Equivalent radiation shielding fraction (`0.0..=1.0`).
    pub radiation_shielding: f32,
    /// Oxygen tank duration extension in SI seconds at full breathing rate.
    pub oxygen_capacity_seconds: f32,
    /// Additional inventory slots provided (typically backpack).
    pub inventory_bonus: u8,
    /// Movement speed multiplier (e.g. `1.0` neutral, `< 1.0` heavy armour).
    pub speed_modifier: f32,
    /// Zero-G EVA jetpack fuel capacity (backpack).
    pub jetpack_fuel: f32,
    /// Fall-damage reduction fraction (`0.0..=0.5`, typically boots).
    pub fall_mitigation: f32,
    /// Whether this piece provides vacuum pressurisation seal (spacesuit/helmet).
    pub pressurized: bool,
}

impl Default for SuitEquipStats {
    fn default() -> Self {
        Self {
            armor: 0.0,
            insulation_k: 0.0,
            radiation_shielding: 0.0,
            oxygen_capacity_seconds: 0.0,
            inventory_bonus: 0,
            speed_modifier: 1.0,
            jetpack_fuel: 0.0,
            fall_mitigation: 0.0,
            pressurized: false,
        }
    }
}

/// An equipped item occupying one [`ArmorSlot`] with tracked durability.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EquippedPiece {
    /// Underlying inventory item stack reference.
    pub item: ItemStack,
    /// SI stat modifiers contributed while worn.
    pub stats: SuitEquipStats,
    /// Remaining durability points (`0` means broken).
    pub durability: u32,
    /// Maximum durability points for repair clamping.
    pub max_durability: u32,
}

impl EquippedPiece {
    /// Constructs a full-durability equipped piece.
    #[must_use]
    pub const fn new(item: ItemStack, stats: SuitEquipStats, max_durability: u32) -> Self {
        Self {
            item,
            stats,
            durability: max_durability,
            max_durability,
        }
    }

    /// Consumes `amount` durability, returning `true` if the item broke (`durability == 0`).
    pub const fn wear(&mut self, amount: u32) -> bool {
        self.durability = self.durability.saturating_sub(amount);
        self.item.durability = Some(self.durability);
        self.durability == 0
    }

    /// Repairs the piece by `amount` up to `max_durability`.
    pub const fn repair(&mut self, amount: u32) {
        let repaired = self.durability.saturating_add(amount);
        self.durability = if repaired > self.max_durability {
            self.max_durability
        } else {
            repaired
        };
        self.item.durability = Some(self.durability);
    }
}

/// Five-slot player equipment loadout (`Helmet`, `Suit`, `Legs`, `Boots`, `Backpack`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EquipmentLoadout {
    /// Head armour, radiation/thermal protection, O2 feed.
    pub helmet: Option<EquippedPiece>,
    /// Torso pressure seal, thermal insulation, armour.
    pub suit: Option<EquippedPiece>,
    /// Leg armour, thermal/radiation shielding.
    pub legs: Option<EquippedPiece>,
    /// Foot armour, impact/traction modifiers.
    pub boots: Option<EquippedPiece>,
    /// Inventory slot bonus, O2 tank seconds, EVA jetpack fuel.
    pub backpack: Option<EquippedPiece>,
}

impl EquipmentLoadout {
    /// Equips `piece` into `slot`, returning any previously worn piece.
    pub const fn equip(&mut self, slot: ArmorSlot, piece: EquippedPiece) -> Option<EquippedPiece> {
        match slot {
            ArmorSlot::Helmet => self.helmet.replace(piece),
            ArmorSlot::Suit => self.suit.replace(piece),
            ArmorSlot::Legs => self.legs.replace(piece),
            ArmorSlot::Boots => self.boots.replace(piece),
            ArmorSlot::Backpack => self.backpack.replace(piece),
        }
    }

    /// Unequips and returns the piece in `slot`, if any.
    pub const fn unequip(&mut self, slot: ArmorSlot) -> Option<EquippedPiece> {
        match slot {
            ArmorSlot::Helmet => self.helmet.take(),
            ArmorSlot::Suit => self.suit.take(),
            ArmorSlot::Legs => self.legs.take(),
            ArmorSlot::Boots => self.boots.take(),
            ArmorSlot::Backpack => self.backpack.take(),
        }
    }

    /// Borrows the piece currently worn in `slot`.
    #[must_use]
    pub const fn get(&self, slot: ArmorSlot) -> Option<&EquippedPiece> {
        match slot {
            ArmorSlot::Helmet => self.helmet.as_ref(),
            ArmorSlot::Suit => self.suit.as_ref(),
            ArmorSlot::Legs => self.legs.as_ref(),
            ArmorSlot::Boots => self.boots.as_ref(),
            ArmorSlot::Backpack => self.backpack.as_ref(),
        }
    }

    /// Iterates over all five `(ArmorSlot, &EquippedPiece)` entries that are currently occupied.
    pub fn iter_equipped(&self) -> impl Iterator<Item = (ArmorSlot, &EquippedPiece)> {
        [
            self.helmet.as_ref().map(|p| (ArmorSlot::Helmet, p)),
            self.suit.as_ref().map(|p| (ArmorSlot::Suit, p)),
            self.legs.as_ref().map(|p| (ArmorSlot::Legs, p)),
            self.boots.as_ref().map(|p| (ArmorSlot::Boots, p)),
            self.backpack.as_ref().map(|p| (ArmorSlot::Backpack, p)),
        ]
        .into_iter()
        .flatten()
    }

    /// Removes and returns all equipped item stacks (used when dropping equipment on death).
    pub fn drain_all_stacks(&mut self) -> Vec<ItemStack> {
        let mut dropped = Vec::new();
        for slot in ArmorSlot::ALL {
            if let Some(piece) = self.unequip(slot) {
                dropped.push(piece.item);
            }
        }
        dropped
    }

    /// Applies durability wear to `slot`, unequipping the piece if it breaks.
    ///
    /// Returns `true` if a piece was present and broke.
    pub const fn degrade_slot(&mut self, slot: ArmorSlot, amount: u32) -> bool {
        let slot_ref = match slot {
            ArmorSlot::Helmet => &mut self.helmet,
            ArmorSlot::Suit => &mut self.suit,
            ArmorSlot::Legs => &mut self.legs,
            ArmorSlot::Boots => &mut self.boots,
            ArmorSlot::Backpack => &mut self.backpack,
        };
        if let Some(piece) = slot_ref.as_mut()
            && piece.wear(amount)
        {
            *slot_ref = None;
            return true;
        }
        false
    }

    /// Total thermal insulation across all 5 slots in SI kelvin.
    #[must_use]
    pub fn total_insulation_k(&self) -> f32 {
        self.iter_equipped()
            .map(|(_, p)| p.stats.insulation_k.max(0.0))
            .sum()
    }

    /// Total radiation shielding factor across all 5 slots, clamped to `[0.0, 0.99]`.
    #[must_use]
    pub fn total_radiation_shielding(&self) -> f32 {
        self.iter_equipped()
            .map(|(_, p)| p.stats.radiation_shielding.max(0.0))
            .sum::<f32>()
            .clamp(0.0, 0.99)
    }

    /// Total oxygen tank capacity in SI seconds across all equipped slots.
    #[must_use]
    pub fn total_oxygen_capacity_seconds(&self) -> f32 {
        self.iter_equipped()
            .map(|(_, p)| p.stats.oxygen_capacity_seconds.max(0.0))
            .sum()
    }

    /// Total bonus inventory slots provided by equipment (primarily backpack).
    #[must_use]
    pub fn total_inventory_bonus(&self) -> u8 {
        self.iter_equipped().fold(0u8, |acc, (_, p)| {
            acc.saturating_add(p.stats.inventory_bonus)
        })
    }

    /// Effective total inventory slot capacity (`27 + total_inventory_bonus`).
    #[must_use]
    pub fn effective_inventory_capacity(&self) -> usize {
        DEFAULT_INVENTORY_CAPACITY + usize::from(self.total_inventory_bonus())
    }

    /// Aggregate movement speed multiplier across all equipped gear (clamped to `[0.25, 2.0]`).
    #[must_use]
    pub fn speed_modifier(&self) -> f32 {
        self.iter_equipped()
            .fold(1.0_f32, |acc, (_, p)| acc * p.stats.speed_modifier.max(0.1))
            .clamp(0.25, 2.0)
    }

    /// Total zero-G EVA jetpack fuel capacity across equipped gear.
    #[must_use]
    pub fn jetpack_fuel_capacity(&self) -> f32 {
        self.iter_equipped()
            .map(|(_, p)| p.stats.jetpack_fuel.max(0.0))
            .sum()
    }

    /// Aggregate boot fall-damage mitigation fraction clamped to `[0.0, 0.5]`.
    #[must_use]
    pub fn fall_mitigation(&self) -> f32 {
        self.boots
            .as_ref()
            .map_or(0.0, |b| b.stats.fall_mitigation.clamp(0.0, 0.5))
    }

    /// Returns `true` when both helmet and suit provide vacuum pressurisation.
    #[must_use]
    pub fn is_pressurized(&self) -> bool {
        self.helmet.as_ref().is_some_and(|h| h.stats.pressurized)
            && self.suit.as_ref().is_some_and(|s| s.stats.pressurized)
    }

    /// Computes the ambient temperature comfort band `[T_ambient_min, T_ambient_max]` in SI kelvin:
    ///
    /// - `T_ambient_min = 283.0 - total_insulation_k`
    /// - `T_ambient_max = 305.0 + 0.5 * total_insulation_k`
    #[must_use]
    pub fn ambient_comfort_band_k(&self) -> (f32, f32) {
        let insulation = self.total_insulation_k();
        (
            UNEQUIPPED_AMBIENT_MIN_K - insulation,
            UNEQUIPPED_AMBIENT_MAX_K + 0.5 * insulation,
        )
    }

    /// Preset full Space-Age pressurized spacesuit across all 5 slots (80 K insulation, 0.80
    /// radiation shielding, O2 tanks, EVA jetpack fuel, +9 inventory slots).
    #[must_use]
    pub fn spacesuit_preset(placeholder_item_id: u16) -> Self {
        let stack = |dur| ItemStack {
            item: placeholder_item_id,
            count: 1,
            durability: Some(dur),
        };
        Self {
            helmet: Some(EquippedPiece::new(
                stack(400),
                SuitEquipStats {
                    armor: 12.0,
                    insulation_k: 20.0,
                    radiation_shielding: 0.20,
                    oxygen_capacity_seconds: 100.0,
                    pressurized: true,
                    ..SuitEquipStats::default()
                },
                400,
            )),
            suit: Some(EquippedPiece::new(
                stack(500),
                SuitEquipStats {
                    armor: 20.0,
                    insulation_k: 35.0,
                    radiation_shielding: 0.35,
                    speed_modifier: 0.95,
                    pressurized: true,
                    ..SuitEquipStats::default()
                },
                500,
            )),
            legs: Some(EquippedPiece::new(
                stack(400),
                SuitEquipStats {
                    armor: 10.0,
                    insulation_k: 15.0,
                    radiation_shielding: 0.15,
                    ..SuitEquipStats::default()
                },
                400,
            )),
            boots: Some(EquippedPiece::new(
                stack(400),
                SuitEquipStats {
                    armor: 8.0,
                    insulation_k: 10.0,
                    radiation_shielding: 0.10,
                    fall_mitigation: 0.25,
                    ..SuitEquipStats::default()
                },
                400,
            )),
            backpack: Some(EquippedPiece::new(
                stack(500),
                SuitEquipStats {
                    oxygen_capacity_seconds: 200.0,
                    inventory_bonus: 9,
                    jetpack_fuel: 100.0,
                    ..SuitEquipStats::default()
                },
                500,
            )),
        }
    }

    /// Preset Radiation-Suit loadout (`0.95` total radiation shielding, `30 K` insulation).
    #[must_use]
    pub fn radiation_suit_preset(placeholder_item_id: u16) -> Self {
        let stack = |dur| ItemStack {
            item: placeholder_item_id,
            count: 1,
            durability: Some(dur),
        };
        Self {
            helmet: Some(EquippedPiece::new(
                stack(350),
                SuitEquipStats {
                    armor: 8.0,
                    insulation_k: 8.0,
                    radiation_shielding: 0.25,
                    oxygen_capacity_seconds: 50.0,
                    pressurized: true,
                    ..SuitEquipStats::default()
                },
                350,
            )),
            suit: Some(EquippedPiece::new(
                stack(400),
                SuitEquipStats {
                    armor: 15.0,
                    insulation_k: 12.0,
                    radiation_shielding: 0.45,
                    speed_modifier: 0.92,
                    pressurized: true,
                    ..SuitEquipStats::default()
                },
                400,
            )),
            legs: Some(EquippedPiece::new(
                stack(350),
                SuitEquipStats {
                    armor: 7.0,
                    insulation_k: 6.0,
                    radiation_shielding: 0.15,
                    ..SuitEquipStats::default()
                },
                350,
            )),
            boots: Some(EquippedPiece::new(
                stack(350),
                SuitEquipStats {
                    armor: 5.0,
                    insulation_k: 4.0,
                    radiation_shielding: 0.10,
                    ..SuitEquipStats::default()
                },
                350,
            )),
            backpack: None,
        }
    }
}

/// SI environmental fields sampled at the player's location for metabolic survival ticks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SurvivalEnvironment {
    /// Local ambient temperature in SI kelvin.
    pub ambient_temperature_k: f32,
    /// Local ambient gas pressure in SI pascals.
    pub ambient_pressure_pa: f32,
    /// Whether the local gas composition contains breathable oxygen.
    pub breathable_gas: bool,
    /// Whether the player's head/eyes are submerged in liquid.
    pub head_submerged: bool,
    /// Local ionizing radiation flux in SI `Sv/s`.
    pub radiation_flux_sv_per_s: f32,
}

impl SurvivalEnvironment {
    /// Temperate Earth-like starter planet surface (`288 K`, `101 325 Pa`, breathable, `0 Sv/s`).
    #[must_use]
    pub const fn temperate_surface() -> Self {
        Self {
            ambient_temperature_k: 288.0,
            ambient_pressure_pa: 101_325.0,
            breathable_gas: true,
            head_submerged: false,
            radiation_flux_sv_per_s: 0.0,
        }
    }

    /// Deep-space vacuum (`2.7 K`, `0 Pa`, unbreathable, low cosmic background).
    #[must_use]
    pub const fn space_vacuum() -> Self {
        Self {
            ambient_temperature_k: 2.7,
            ambient_pressure_pa: 0.0,
            breathable_gas: false,
            head_submerged: false,
            radiation_flux_sv_per_s: 0.0,
        }
    }

    /// Constructs a [`SurvivalEnvironment`] directly from a world [`Voxel`] using `compat` SI
    /// field accessors.
    #[must_use]
    pub fn from_voxel(
        voxel: Voxel,
        breathable_gas: bool,
        head_submerged: bool,
        radiation_flux_sv_per_s: f32,
    ) -> Self {
        Self {
            ambient_temperature_k: voxel_temperature_kelvin(voxel),
            ambient_pressure_pa: voxel_pressure_pascal(voxel),
            breathable_gas,
            head_submerged,
            radiation_flux_sv_per_s: radiation_flux_sv_per_s.max(0.0),
        }
    }

    /// Returns `true` when ambient air is directly breathable without oxygen tank draw.
    #[must_use]
    pub fn is_breathable(&self) -> bool {
        self.breathable_gas
            && !self.head_submerged
            && self.ambient_pressure_pa >= MIN_BREATHABLE_PRESSURE_PA
    }
}

/// Five SI-coupled player survival dimensions from `specs/02-gameplay-and-progression.md`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlayerStats {
    /// Current physiological health (`0.0..=max_health`, death at `0.0`).
    pub health: f32,
    /// Effective maximum health (`0.0..=100.0`, scaled by torso integrity).
    pub max_health: f32,
    /// Caloric reserve (`0.0..=100.0`, starvation at `0.0`).
    pub hunger: f32,
    /// Blood/suit oxygen reserve (`0.0..=100.0`, suffocation at `0.0`).
    pub oxygen: f32,
    /// Core body temperature in SI kelvin (norm `310.15 K`, safe band `308.0..=312.0 K`).
    pub body_temperature_k: f32,
    /// Accumulated equivalent radiation dose in SI sieverts (`Sv`).
    pub radiation_dose_sv: f32,
}

impl Default for PlayerStats {
    fn default() -> Self {
        Self {
            health: DEFAULT_MAX_HEALTH,
            max_health: DEFAULT_MAX_HEALTH,
            hunger: MAX_HUNGER,
            oxygen: MAX_OXYGEN,
            body_temperature_k: CORE_TEMP_NORM_K,
            radiation_dose_sv: 0.0,
        }
    }
}

/// Detailed breakdown produced by a single [`PlayerStats::step`] tick.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct SurvivalTickOutcome {
    /// Health lost to starvation (`hunger == 0`).
    pub starvation_damage: f32,
    /// Health lost to suffocation (`oxygen == 0`).
    pub suffocation_damage: f32,
    /// Health lost to core hypothermia (`< 308 K`) or hyperthermia (`> 312 K`).
    pub thermal_damage: f32,
    /// Health lost to equivalent radiation dose (`> 0.5 Sv`).
    pub radiation_damage: f32,
    /// Health recovered from satiated metabolic regeneration (`hunger > 50`).
    pub health_regenerated: f32,
    /// Total environmental damage applied during this step.
    pub total_damage: f32,
    /// Active lower ambient comfort bound in SI kelvin.
    pub comfort_min_k: f32,
    /// Active upper ambient comfort bound in SI kelvin.
    pub comfort_max_k: f32,
    /// Whether the player was breathing ambient air directly.
    pub breathing_ambient_air: bool,
    /// Whether the player's health reached `0.0`.
    pub dead: bool,
}

impl PlayerStats {
    /// Updates `max_health` from torso integrity (`0.0..=1.0`) and clamps current `health`.
    pub fn sync_max_health_from_torso(&mut self, torso_integrity_ratio: f32) {
        self.max_health = (DEFAULT_MAX_HEALTH * torso_integrity_ratio.clamp(0.0, 1.0)).max(0.0);
        self.health = self.health.min(self.max_health);
    }

    /// Consumes food, restoring `hunger_restore` clamped to `[0.0, 100.0]`.
    pub fn eat_food(&mut self, hunger_restore: f32) {
        if hunger_restore > 0.0 {
            self.hunger = (self.hunger + hunger_restore).min(MAX_HUNGER);
        }
    }

    /// Directly restores health up to `max_health` (e.g. from medical consumables).
    pub fn heal(&mut self, amount: f32) {
        if amount > 0.0 && self.health > 0.0 {
            self.health = (self.health + amount).min(self.max_health);
        }
    }

    /// Applies radiation decontamination reducing accumulated `radiation_dose_sv`.
    pub fn decontaminate(&mut self, reduction_sv: f32) {
        if reduction_sv > 0.0 {
            self.radiation_dose_sv = (self.radiation_dose_sv - reduction_sv).max(0.0);
        }
    }

    /// Returns `true` when the player is dead (`health <= 0.0`).
    #[must_use]
    pub fn is_dead(&self) -> bool {
        self.health <= 0.0
    }

    /// Advances all SI survival dimensions by `dt_seconds`.
    ///
    /// # Panics
    ///
    /// Panics if `dt_seconds` is negative or non-finite.
    #[allow(clippy::too_many_lines)]
    pub fn step(
        &mut self,
        env: &SurvivalEnvironment,
        loadout: &EquipmentLoadout,
        sprinting: bool,
        dt_seconds: f32,
    ) -> SurvivalTickOutcome {
        assert!(
            dt_seconds >= 0.0 && dt_seconds.is_finite(),
            "timestep must be finite and non-negative: {dt_seconds}"
        );
        let (comfort_min_k, comfort_max_k) = loadout.ambient_comfort_band_k();
        let breathing_ambient_air = env.is_breathable();

        if dt_seconds == 0.0 || self.health <= 0.0 {
            return SurvivalTickOutcome {
                comfort_min_k,
                comfort_max_k,
                breathing_ambient_air,
                dead: self.health <= 0.0,
                ..SurvivalTickOutcome::default()
            };
        }

        // 1. Hunger drain & starvation.
        let hunger_rate = if sprinting {
            HUNGER_BASE_DRAIN_PER_SEC * 2.0
        } else {
            HUNGER_BASE_DRAIN_PER_SEC
        };
        self.hunger = (self.hunger - hunger_rate * dt_seconds).max(0.0);
        let starvation_damage = if self.hunger <= 0.0 {
            STARVATION_DAMAGE_PER_SEC * dt_seconds
        } else {
            0.0
        };

        // 2. Pressure-gated (< 50 kPa) and underwater oxygen balance + tank extension.
        if breathing_ambient_air {
            self.oxygen = (self.oxygen + OXYGEN_REFILL_PER_SEC * dt_seconds).min(MAX_OXYGEN);
        } else {
            let duration_scale = 1.0 + loadout.total_oxygen_capacity_seconds() / 50.0;
            let drain_rate = OXYGEN_BASE_DRAIN_PER_SEC / duration_scale;
            self.oxygen = (self.oxygen - drain_rate * dt_seconds).max(0.0);
        }
        let suffocation_damage = if self.oxygen <= 0.0 {
            SUFFOCATION_DAMAGE_PER_SEC * dt_seconds
        } else {
            0.0
        };

        // 3. Homeothermic metabolic core body temperature (norm 310.15 K).
        if env.ambient_temperature_k < comfort_min_k {
            let delta_excess = env.ambient_temperature_k - comfort_min_k;
            self.body_temperature_k += (delta_excess / TEMP_DRIFT_TAU_S) * dt_seconds;
        } else if env.ambient_temperature_k > comfort_max_k {
            let delta_excess = env.ambient_temperature_k - comfort_max_k;
            self.body_temperature_k += (delta_excess / TEMP_DRIFT_TAU_S) * dt_seconds;
        } else {
            let relax_factor = (dt_seconds / TEMP_RECOVER_TAU_S).min(1.0);
            self.body_temperature_k += (CORE_TEMP_NORM_K - self.body_temperature_k) * relax_factor;
        }

        let thermal_damage = if self.body_temperature_k < CORE_TEMP_SAFE_MIN_K {
            THERMAL_DAMAGE_PER_SEC_PER_K
                * (CORE_TEMP_SAFE_MIN_K - self.body_temperature_k)
                * dt_seconds
        } else if self.body_temperature_k > CORE_TEMP_SAFE_MAX_K {
            THERMAL_DAMAGE_PER_SEC_PER_K
                * (self.body_temperature_k - CORE_TEMP_SAFE_MAX_K)
                * dt_seconds
        } else {
            0.0
        };

        // 4. Sievert radiation dose accumulation, shielding, ambient decay, and toxicity.
        if env.radiation_flux_sv_per_s > 0.0 {
            let shielding = loadout.total_radiation_shielding();
            self.radiation_dose_sv += env.radiation_flux_sv_per_s * (1.0 - shielding) * dt_seconds;
        } else {
            self.radiation_dose_sv =
                (self.radiation_dose_sv - RADIATION_DECAY_PER_SEC_SV * dt_seconds).max(0.0);
        }

        let radiation_damage = if self.radiation_dose_sv >= RADIATION_LETHAL_THRESHOLD_SV {
            RADIATION_LETHAL_DAMAGE_PER_SEC * dt_seconds
        } else if self.radiation_dose_sv > RADIATION_SICKNESS_THRESHOLD_SV {
            let severity = ((self.radiation_dose_sv - RADIATION_SICKNESS_THRESHOLD_SV)
                / (RADIATION_LETHAL_THRESHOLD_SV - RADIATION_SICKNESS_THRESHOLD_SV))
                .clamp(0.1, 1.0);
            RADIATION_SICKNESS_PEAK_DAMAGE_PER_SEC * severity * dt_seconds
        } else {
            0.0
        };

        // 5. Net health change: environmental damage vs satiated passive regeneration.
        let total_damage =
            starvation_damage + suffocation_damage + thermal_damage + radiation_damage;
        self.health = (self.health - total_damage).max(0.0);

        let health_regenerated = if self.health > 0.0
            && total_damage == 0.0
            && self.hunger > HEALTH_REGEN_HUNGER_THRESHOLD
            && self.health < self.max_health
        {
            let before = self.health;
            self.health = (self.health + HEALTH_REGEN_PER_SEC * dt_seconds).min(self.max_health);
            self.health - before
        } else {
            0.0
        };

        SurvivalTickOutcome {
            starvation_damage,
            suffocation_damage,
            thermal_damage,
            radiation_damage,
            health_regenerated,
            total_damage,
            comfort_min_k,
            comfort_max_k,
            breathing_ambient_air,
            dead: self.health <= 0.0,
        }
    }
}
