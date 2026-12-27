use bitcode::{Decode, Encode};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::text::{GameSlice, GameStr, static_slice};
use crate::voxel::MaterialId;

/// Registry index identifying an item definition.
pub type ItemId = u16;

/// Default player inventory slot count (including hotbar slots).
pub const DEFAULT_INVENTORY_CAPACITY: usize = 27;
/// Number of quick-access hotbar slots.
pub const HOTBAR_SIZE: usize = 9;

/// Archetype of a tool or melee weapon item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolType {
    /// Mining tool effective against stone and ores.
    Pickaxe,
    /// Woodcutting tool effective against timber and flora.
    Axe,
    /// Excavation tool effective against loose soils and sand.
    Shovel,
    /// Melee combat blade.
    Sword,
    /// Heavy demolition and forging tool.
    Hammer,
    /// Mechanical assembly and machine configuration tool.
    Wrench,
}

/// Wearable equipment slot on an actor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EquipSlot {
    /// Helmet / head protection slot.
    Head,
    /// Torso / suit chestplate slot.
    Chest,
    /// Leggings slot.
    Legs,
    /// Boots slot.
    Feet,
    /// Back-mounted utility or storage pack slot.
    Backpack,
}

/// Passive defensive and capacity modifiers granted by equipped gear.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EquipStats {
    /// Flat physical armor rating.
    pub armor: f32,
    /// Fractional radiation attenuation in `0..=1`.
    pub radiation_resistance: f32,
    /// Additional breathable oxygen reserve capacity.
    pub oxygen_bonus: u16,
    /// Extra inventory slots granted while equipped.
    pub inventory_bonus_slots: u8,
}

/// Immediate physiological effect applied when consuming an item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConsumableEffect {
    /// Restores the given amount of health points.
    RestoreHealth(u16),
    /// Restores the given amount of hunger/nutrition units.
    RestoreHunger(u16),
    /// Replenishes the given amount of oxygen units.
    RestoreOxygen(u16),
}

/// Functional category and item-specific metadata for an [`ItemDef`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ItemKind {
    /// Placeable voxel block item linked to a [`MaterialId`].
    Block {
        /// Voxel material placed when used.
        material: MaterialId,
    },
    /// Harvest or combat tool with finite durability.
    Tool {
        /// Tool category determining material effectiveness.
        tool_type: ToolType,
        /// Harvest power tier.
        tier: u8,
        /// Maximum durability points before breaking.
        durability: u32,
        /// Harvest speed multiplier.
        efficiency: f32,
    },
    /// Wearable armor or utility pack.
    Equipment {
        /// Target equipment slot.
        slot: EquipSlot,
        /// Modifiers granted while equipped.
        stats: EquipStats,
    },
    /// Single-use restorative item.
    Consumable {
        /// Physiological effect applied on consumption.
        effect: ConsumableEffect,
    },
    /// Intermediate crafting or machine component.
    Component,
    /// Combustible or reactor fuel item.
    Fuel {
        /// Usable energy released per unit in joules (`J`).
        energy_per_unit: f32,
    },
}

/// Complete item definition loaded into [`ItemRegistry`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ItemDef {
    /// Unique item identifier or localization key.
    pub name: GameStr,
    /// Item category and category-specific parameters.
    pub kind: ItemKind,
    /// Maximum number of identical items per inventory slot.
    pub max_stack: u16,
    /// Associated voxel material, if any.
    pub material: Option<MaterialId>,
    /// Additional natural materials that yield this item when gathered.
    /// Placement and crafting always use the canonical material above.
    #[serde(default, skip_serializing_if = "<[MaterialId]>::is_empty")]
    pub harvest_from: GameSlice<MaterialId>,
}

/// Concrete item stack stored in an inventory slot or cursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct ItemStack {
    /// Item definition identifier.
    pub item: ItemId,
    /// Number of items in this stack.
    pub count: u16,
    /// Remaining durability for tools/equipment, or `None` for non-durable items.
    pub durability: Option<u32>,
}

/// Single inventory slot optionally holding an [`ItemStack`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct ItemSlot {
    /// Stack currently stored in this slot, if occupied.
    pub stack: Option<ItemStack>,
}

/// Fixed-capacity player or container inventory with hotbar mapping and cursor hand slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct Inventory {
    slots: Vec<ItemSlot>,
    hotbar: [usize; HOTBAR_SIZE],
    cursor: Option<ItemStack>,
}

/// Loaded registry of item definitions indexed by [`ItemId`] and name.
#[derive(Debug, Default, Clone)]
pub struct ItemRegistry {
    items: Vec<ItemDef>,
    by_name: FxHashMap<String, ItemId>,
    by_material: FxHashMap<MaterialId, ItemId>,
}

/// Compile-time static representation of an [`ItemDef`].
#[derive(Debug, Clone, PartialEq)]
pub struct StaticItemDef {
    /// Unique static item identifier.
    pub name: &'static str,
    /// Item category and parameters.
    pub kind: ItemKind,
    /// Maximum stack count per slot.
    pub max_stack: u16,
    /// Associated voxel material, if any.
    pub material: Option<MaterialId>,
    /// Natural material variants harvested as this item.
    pub harvest_from: &'static [MaterialId],
}

impl ItemRegistry {
    /// Builds an [`ItemRegistry`] from compile-time static item definitions.
    ///
    /// # Panics
    ///
    /// Panics if any item fails [`Self::new`] validation.
    #[must_use]
    pub fn from_static_items(items: &'static [StaticItemDef]) -> Self {
        let owned = items
            .iter()
            .map(|item| ItemDef {
                name: GameStr::Borrowed(item.name),
                kind: item.kind.clone(),
                max_stack: item.max_stack,
                material: item.material,
                harvest_from: static_slice(item.harvest_from),
            })
            .collect();
        Self::new(owned)
    }

    /// Validates and indexes a list of [`ItemDef`] entries into an [`ItemRegistry`].
    ///
    /// # Panics
    ///
    /// Panics if the registry exceeds `u16::MAX` items, any item has an empty or
    /// duplicate name, `max_stack == 0`, mismatched block material, vacuum or conflicting harvest sources, or invalid tool/
    /// equipment stack/durability invariants.
    #[must_use]
    pub fn new(items: Vec<ItemDef>) -> Self {
        let mut by_name = FxHashMap::default();
        let mut by_material = FxHashMap::default();
        for (index, item) in items.iter().enumerate() {
            let id = u16::try_from(index).expect("item registry index overflowed ItemId");
            assert!(!item.name.is_empty(), "item name must not be empty");
            assert!(
                item.max_stack > 0,
                "item {} max_stack must be positive",
                item.name
            );
            match item.kind {
                ItemKind::Block { material } => {
                    assert_eq!(
                        item.material,
                        Some(material),
                        "block item {} must mirror source material",
                        item.name
                    );
                }
                ItemKind::Tool { durability, .. } => {
                    assert_eq!(
                        item.max_stack, 1,
                        "tool item {} must have max_stack = 1",
                        item.name
                    );
                    assert!(
                        durability > 0,
                        "tool {} durability must be positive",
                        item.name
                    );
                }
                ItemKind::Equipment { .. } => {
                    assert_eq!(
                        item.max_stack, 1,
                        "equipment item {} must have max_stack = 1",
                        item.name
                    );
                }
                ItemKind::Consumable { .. } | ItemKind::Component | ItemKind::Fuel { .. } => {}
            }
            for source in item.material.iter().chain(item.harvest_from.iter()) {
                assert_ne!(*source, 0, "vacuum cannot yield an item");
                assert!(
                    by_material.insert(*source, id).is_none(),
                    "material {source} has conflicting item definitions"
                );
            }
            assert!(
                by_name.insert(item.name.to_string(), id).is_none(),
                "duplicate item name {}",
                item.name
            );
        }
        Self {
            items,
            by_name,
            by_material,
        }
    }

    /// Parses an item registry from TOML text containing `[[item]]` entries.
    ///
    /// # Errors
    ///
    /// Returns a [`toml::de::Error`] if `input` is not valid item registry TOML.
    ///
    /// # Panics
    ///
    /// Panics if any parsed item fails [`Self::new`] validation.
    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct ItemTable {
            item: Vec<ItemDef>,
        }

        let parsed: ItemTable = toml::from_str(input)?;
        Ok(Self::new(parsed.item))
    }

    /// Returns the number of registered item definitions.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` if no items are registered.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Iterates over all `(ItemId, &ItemDef)` pairs in registry order.
    ///
    /// # Panics
    ///
    /// Panics if the registry length exceeds `u16::MAX`, which [`Self::new`] already rejects.
    pub fn iter(&self) -> impl Iterator<Item = (ItemId, &ItemDef)> {
        self.items
            .iter()
            .enumerate()
            .map(|(index, def)| (u16::try_from(index).expect("item id fits in u16"), def))
    }

    /// Returns the item definition for `id`, or `None` if out of bounds.
    #[must_use]
    pub fn get(&self, id: ItemId) -> Option<&ItemDef> {
        self.items.get(usize::from(id))
    }

    /// Looks up an item ID and definition by unique `name`.
    #[must_use]
    pub fn get_by_name(&self, name: &str) -> Option<(ItemId, &ItemDef)> {
        let id = *self.by_name.get(name)?;
        Some((id, &self.items[usize::from(id)]))
    }

    /// Finds the item yielded by a canonical block or a natural variant.
    #[must_use]
    pub fn item_for_material(&self, material: MaterialId) -> Option<ItemId> {
        self.by_material.get(&material).copied()
    }

    /// A harvest stack for a voxel or creature drop, including registered aliases.
    #[must_use]
    pub fn stack_for_material(&self, material: MaterialId, count: u16) -> Option<ItemStack> {
        let item = self.item_for_material(material)?;
        Some(ItemStack {
            item,
            count,
            durability: self[item].default_durability(),
        })
    }

    /// Returns the voxel [`MaterialId`] linked to `item`, if any.
    #[must_use]
    pub fn material_of(&self, item: ItemId) -> Option<MaterialId> {
        self.get(item).and_then(|def| def.material)
    }

    /// Returns the registered name of `item`, or `None` if `item` is unknown.
    #[must_use]
    pub fn name_of(&self, item: ItemId) -> Option<&str> {
        self.get(item).map(|def| def.name.as_ref())
    }
}

impl std::ops::Index<ItemId> for ItemRegistry {
    type Output = ItemDef;

    fn index(&self, index: ItemId) -> &Self::Output {
        self.get(index).expect("item id missing from registry")
    }
}

impl ItemDef {
    /// Returns the starting durability if this item is a durable tool.
    #[must_use]
    pub const fn default_durability(&self) -> Option<u32> {
        match self.kind {
            ItemKind::Tool { durability, .. } => Some(durability),
            _ => None,
        }
    }

    /// Returns `true` if this item can be placed into the voxel world as a block.
    #[must_use]
    pub const fn is_placeable(&self) -> bool {
        matches!(self.kind, ItemKind::Block { .. })
    }

    /// Returns the block [`MaterialId`] if this item is an [`ItemKind::Block`].
    #[must_use]
    pub const fn block_material(&self) -> Option<MaterialId> {
        match self.kind {
            ItemKind::Block { material } => Some(material),
            _ => None,
        }
    }
}

impl Inventory {
    /// Creates an empty [`Inventory`] with `capacity` slots.
    ///
    /// # Panics
    ///
    /// Panics if `capacity < HOTBAR_SIZE`.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        assert!(
            capacity >= HOTBAR_SIZE,
            "inventory capacity must fit hotbar"
        );
        let mut slots = Vec::with_capacity(capacity);
        slots.resize_with(capacity, || ItemSlot { stack: None });
        let hotbar = std::array::from_fn(|index| index);
        Self {
            slots,
            hotbar,
            cursor: None,
        }
    }

    /// Creates a standard player inventory with [`DEFAULT_INVENTORY_CAPACITY`] slots.
    #[must_use]
    pub fn default_player() -> Self {
        Self::new(DEFAULT_INVENTORY_CAPACITY)
    }

    /// Returns a slice of all inventory slots.
    #[must_use]
    pub fn slots(&self) -> &[ItemSlot] {
        &self.slots
    }

    /// Returns the mapping from hotbar index (`0..HOTBAR_SIZE`) to slot index.
    #[must_use]
    pub const fn hotbar(&self) -> &[usize; HOTBAR_SIZE] {
        &self.hotbar
    }

    /// Returns the stack currently held on the UI cursor, if any.
    #[must_use]
    pub const fn cursor(&self) -> Option<ItemStack> {
        self.cursor
    }

    /// Replaces the stack held on the UI cursor.
    pub const fn set_cursor(&mut self, cursor: Option<ItemStack>) {
        self.cursor = cursor;
    }

    /// Returns the [`ItemStack`] in the slot bound to `hotbar_index`.
    ///
    /// # Panics
    ///
    /// Panics if `hotbar_index >= HOTBAR_SIZE` or points to an out-of-bounds slot.
    #[must_use]
    pub fn stack_at_hotbar(&self, hotbar_index: usize) -> Option<ItemStack> {
        let slot_index = self.hotbar[hotbar_index];
        self.slots[slot_index].stack
    }

    /// Counts total units of `item` across all inventory slots.
    #[must_use]
    pub fn count_item(&self, item: ItemId) -> u16 {
        self.slots
            .iter()
            .filter_map(|slot| slot.stack)
            .filter(|stack| stack.item == item)
            .map(|stack| stack.count)
            .sum()
    }

    /// Counts total units across all items associated with `material`.
    #[must_use]
    pub fn count_material(&self, items: &ItemRegistry, material: MaterialId) -> u16 {
        self.slots
            .iter()
            .filter_map(|slot| slot.stack)
            .filter(|stack| items.material_of(stack.item) == Some(material))
            .map(|stack| stack.count)
            .sum()
    }

    /// Finds the [`ItemId`] of the first inventory stack associated with `material`.
    #[must_use]
    pub fn first_item_for_material(
        &self,
        items: &ItemRegistry,
        material: MaterialId,
    ) -> Option<ItemId> {
        self.slots
            .iter()
            .filter_map(|slot| slot.stack)
            .find(|stack| items.material_of(stack.item) == Some(material))
            .map(|stack| stack.item)
    }

    /// Inserts `stack` into matching or empty slots, returning any unplaced remainder.
    ///
    /// # Panics
    ///
    /// Panics if `stack.item` is missing from `items` or if a durable tool/equipment
    /// stack has `count != 1`.
    pub fn insert_stack(
        &mut self,
        items: &ItemRegistry,
        mut stack: ItemStack,
    ) -> Option<ItemStack> {
        if stack.count == 0 {
            return None;
        }
        let def = &items[stack.item];
        if matches!(def.kind, ItemKind::Tool { .. } | ItemKind::Equipment { .. }) {
            assert_eq!(stack.count, 1, "durable item stacks must have count 1");
            if stack.durability.is_none() {
                stack.durability = def.default_durability();
            }
        }
        for slot in &mut self.slots {
            let Some(existing) = slot.stack.as_mut() else {
                continue;
            };
            if existing.item != stack.item || existing.durability != stack.durability {
                continue;
            }
            let max_stack = def.max_stack;
            let free = max_stack.saturating_sub(existing.count);
            if free == 0 {
                continue;
            }
            let moved = free.min(stack.count);
            existing.count += moved;
            stack.count -= moved;
            if stack.count == 0 {
                return None;
            }
        }
        for slot in &mut self.slots {
            if slot.stack.is_some() {
                continue;
            }
            let moved = def.max_stack.min(stack.count);
            slot.stack = Some(ItemStack {
                item: stack.item,
                count: moved,
                durability: stack.durability,
            });
            stack.count -= moved;
            if stack.count == 0 {
                return None;
            }
        }
        Some(stack)
    }

    /// Removes up to `count` units of `item` across slots and returns the quantity extracted.
    pub fn extract_item(&mut self, item: ItemId, count: u16) -> u16 {
        let mut remaining = count;
        let mut extracted = 0;
        for slot in &mut self.slots {
            let Some(stack) = slot.stack.as_mut() else {
                continue;
            };
            if stack.item != item {
                continue;
            }
            let moved = stack.count.min(remaining);
            stack.count -= moved;
            extracted += moved;
            remaining -= moved;
            if stack.count == 0 {
                slot.stack = None;
            }
            if remaining == 0 {
                break;
            }
        }
        extracted
    }

    /// Removes up to `count` units matching `material` across slots and returns the quantity extracted.
    pub fn extract_material(
        &mut self,
        items: &ItemRegistry,
        material: MaterialId,
        count: u16,
    ) -> u16 {
        let mut remaining = count;
        let mut extracted = 0;
        for slot in &mut self.slots {
            let Some(stack) = slot.stack.as_mut() else {
                continue;
            };
            if items.material_of(stack.item) != Some(material) {
                continue;
            }
            let moved = stack.count.min(remaining);
            stack.count -= moved;
            extracted += moved;
            remaining -= moved;
            if stack.count == 0 {
                slot.stack = None;
            }
            if remaining == 0 {
                break;
            }
        }
        extracted
    }

    /// Consumes `amount` durability from the item at `hotbar_index`, returning remaining durability
    /// (`Some(0)` if the item broke) or `None` if the slot has no durable item.
    ///
    /// # Panics
    ///
    /// Panics if `amount == 0`, `hotbar_index >= HOTBAR_SIZE`, or the mapped slot index is out of bounds.
    pub fn spend_hotbar_durability(&mut self, hotbar_index: usize, amount: u32) -> Option<u32> {
        assert!(amount > 0, "durability spend amount must be positive");
        let slot_index = self.hotbar[hotbar_index];
        let slot = self
            .slots
            .get_mut(slot_index)
            .unwrap_or_else(|| panic!("hotbar slot index out of bounds: {slot_index}"));
        let stack = slot.stack.as_mut()?;
        let durability = stack.durability?;
        if durability <= amount {
            slot.stack = None;
            return Some(0);
        }
        let remaining = durability - amount;
        stack.durability = Some(remaining);
        Some(remaining)
    }

    /// Replaces the stack in `slot_index` directly (used by Creative catalog actions).
    pub fn set_slot(&mut self, slot_index: usize, stack: Option<ItemStack>) {
        if let Some(slot) = self.slots.get_mut(slot_index) {
            slot.stack = stack;
        }
    }

    /// Handles a primary (left) click on `slot_index`: picks up, merges, or swaps with `cursor`.
    pub fn click_slot(&mut self, items: &ItemRegistry, slot_index: usize) {
        let Some(slot) = self.slots.get_mut(slot_index) else {
            return;
        };
        match (self.cursor, slot.stack) {
            (None, None) => {}
            (None, Some(existing)) => {
                self.cursor = Some(existing);
                slot.stack = None;
            }
            (Some(held), None) => {
                slot.stack = Some(held);
                self.cursor = None;
            }
            (Some(mut held), Some(mut existing)) => {
                if held.item == existing.item && held.durability == existing.durability {
                    let max_stack = items[held.item].max_stack;
                    let free = max_stack.saturating_sub(existing.count);
                    if free > 0 {
                        let moved = free.min(held.count);
                        existing.count += moved;
                        held.count -= moved;
                        slot.stack = Some(existing);
                        self.cursor = (held.count > 0).then_some(held);
                        return;
                    }
                }
                slot.stack = Some(held);
                self.cursor = Some(existing);
            }
        }
    }

    /// Handles a secondary (right) click on `slot_index`: splits stack in half or places one unit.
    pub fn right_click_slot(&mut self, items: &ItemRegistry, slot_index: usize) {
        let Some(slot) = self.slots.get_mut(slot_index) else {
            return;
        };
        match (self.cursor, slot.stack) {
            (None, Some(mut existing)) => {
                let take = existing.count.div_ceil(2);
                let leave = existing.count - take;
                self.cursor = Some(ItemStack {
                    item: existing.item,
                    count: take,
                    durability: existing.durability,
                });
                if leave == 0 {
                    slot.stack = None;
                } else {
                    existing.count = leave;
                    slot.stack = Some(existing);
                }
            }
            (Some(mut held), None) => {
                slot.stack = Some(ItemStack {
                    item: held.item,
                    count: 1,
                    durability: held.durability,
                });
                held.count -= 1;
                self.cursor = (held.count > 0).then_some(held);
            }
            (Some(mut held), Some(mut existing)) => {
                let max_stack = items[held.item].max_stack;
                if held.item == existing.item
                    && held.durability == existing.durability
                    && existing.count < max_stack
                {
                    existing.count += 1;
                    held.count -= 1;
                    slot.stack = Some(existing);
                    self.cursor = (held.count > 0).then_some(held);
                }
            }
            (None, None) => {}
        }
    }

    /// Quick-moves the stack in `slot_index` between the hotbar (`0..HOTBAR_SIZE`)
    /// and the main backpack (`HOTBAR_SIZE..len`).
    pub fn quick_move_slot(&mut self, items: &ItemRegistry, slot_index: usize) {
        let Some(mut moving) = self.slots.get_mut(slot_index).and_then(|s| s.stack.take()) else {
            return;
        };
        let target_range = if slot_index < HOTBAR_SIZE {
            HOTBAR_SIZE..self.slots.len()
        } else {
            0..HOTBAR_SIZE.min(self.slots.len())
        };
        let max_stack = items[moving.item].max_stack;

        // Pass 1: merge into matching stacks in the target section.
        for idx in target_range.clone() {
            let Some(existing) = self.slots[idx].stack.as_mut() else {
                continue;
            };
            if existing.item == moving.item && existing.durability == moving.durability {
                let free = max_stack.saturating_sub(existing.count);
                let moved = free.min(moving.count);
                existing.count += moved;
                moving.count -= moved;
                if moving.count == 0 {
                    return;
                }
            }
        }
        // Pass 2: place into empty slots in the target section.
        for idx in target_range {
            if self.slots[idx].stack.is_none() {
                self.slots[idx].stack = Some(moving);
                return;
            }
        }
        // Target section full: put any remainder back in the original slot.
        self.slots[slot_index].stack = Some(moving);
    }

    /// Returns any stack held on `cursor` back into inventory slots (called when closing the UI).
    pub fn return_cursor_to_inventory(&mut self, items: &ItemRegistry) {
        if let Some(held) = self.cursor.take() {
            let leftover = self.insert_stack(items, held);
            self.cursor = leftover;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Inventory, ItemKind, ItemRegistry, ToolType};

    #[test]
    fn items_asset_loads() {
        let materials = crate::material::MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials.toml");
        let wood_material = materials.id_of("wood").expect("wood material");
        let items = ItemRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/items.toml"
        )))
        .expect("parse items.toml");
        let (wood_id, wood) = items.get_by_name("wood_block").expect("wood item");
        assert_eq!(wood.material, Some(wood_material));
        assert_eq!(items.material_of(wood_id), Some(wood_material));
    }

    #[test]
    fn inventory_stacks_material_items_and_tracks_material_counts() {
        let materials = crate::material::MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials.toml");
        let wood_material = materials.id_of("wood").expect("wood material");
        let items = ItemRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/items.toml"
        )))
        .expect("parse items.toml");
        let (wood_id, _) = items.get_by_name("wood_block").expect("wood item");
        let mut inventory = Inventory::default_player();
        assert!(
            inventory
                .insert_stack(
                    &items,
                    super::ItemStack {
                        item: wood_id,
                        count: 40,
                        durability: None,
                    },
                )
                .is_none()
        );
        assert_eq!(inventory.count_item(wood_id), 40);
        assert_eq!(inventory.count_material(&items, wood_material), 40);

        // Left-click picks up stack onto cursor; right-click places 1 into empty backpack slot.
        inventory.click_slot(&items, 0);
        assert_eq!(inventory.slots()[0].stack, None);
        assert_eq!(inventory.cursor().map(|s| s.count), Some(40));

        inventory.right_click_slot(&items, 9);
        assert_eq!(inventory.slots()[9].stack.map(|s| s.count), Some(1));
        assert_eq!(inventory.cursor().map(|s| s.count), Some(39));

        // Closing inventory returns cursor stack safely without losing items.
        inventory.return_cursor_to_inventory(&items);
        assert_eq!(inventory.cursor(), None);
        assert_eq!(inventory.count_item(wood_id), 40);

        // Quick-move shifts a stack from hotbar slot 0 into the backpack.
        inventory.quick_move_slot(&items, 0);
        assert_eq!(inventory.slots()[0].stack, None);
        assert_eq!(inventory.count_item(wood_id), 40);
    }

    #[test]
    fn durable_items_require_single_stack_entries() {
        let registry = ItemRegistry::new(vec![super::ItemDef {
            name: "stone_pickaxe".into(),
            kind: ItemKind::Tool {
                tool_type: ToolType::Pickaxe,
                tier: 1,
                durability: 64,
                efficiency: 1.0,
            },
            max_stack: 1,
            material: None,
            harvest_from: super::GameSlice::default(),
        }]);
        let mut inventory = Inventory::default_player();
        assert!(
            inventory
                .insert_stack(
                    &registry,
                    super::ItemStack {
                        item: 0,
                        count: 1,
                        durability: None,
                    },
                )
                .is_none()
        );
        assert_eq!(
            inventory.slots()[0].stack.expect("tool stack").durability,
            Some(64)
        );
    }

    #[test]
    fn spending_hotbar_durability_decrements_and_breaks_tools() {
        let registry = ItemRegistry::new(vec![super::ItemDef {
            name: "stone_pickaxe".into(),
            kind: ItemKind::Tool {
                tool_type: ToolType::Pickaxe,
                tier: 1,
                durability: 4,
                efficiency: 1.0,
            },
            max_stack: 1,
            material: None,
            harvest_from: super::GameSlice::default(),
        }]);
        let mut inventory = Inventory::default_player();
        assert!(
            inventory
                .insert_stack(
                    &registry,
                    super::ItemStack {
                        item: 0,
                        count: 1,
                        durability: None,
                    },
                )
                .is_none()
        );

        assert_eq!(inventory.spend_hotbar_durability(0, 1), Some(3));
        assert_eq!(
            inventory.slots()[0].stack.expect("tool stack").durability,
            Some(3)
        );
        assert_eq!(inventory.spend_hotbar_durability(0, 3), Some(0));
        assert!(inventory.slots()[0].stack.is_none());
    }
}
