use bitcode::{Decode, Encode};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::text::GameStr;
use crate::voxel::MaterialId;

pub type ItemId = u16;

pub const DEFAULT_INVENTORY_CAPACITY: usize = 27;
pub const HOTBAR_SIZE: usize = 9;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolType {
    Pickaxe,
    Axe,
    Shovel,
    Sword,
    Hammer,
    Wrench,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EquipSlot {
    Head,
    Chest,
    Legs,
    Feet,
    Backpack,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EquipStats {
    pub armor: f32,
    pub radiation_resistance: f32,
    pub oxygen_bonus: u16,
    pub inventory_bonus_slots: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConsumableEffect {
    RestoreHealth(u16),
    RestoreHunger(u16),
    RestoreOxygen(u16),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ItemKind {
    Block {
        material: MaterialId,
    },
    Tool {
        tool_type: ToolType,
        tier: u8,
        durability: u32,
        efficiency: f32,
    },
    Equipment {
        slot: EquipSlot,
        stats: EquipStats,
    },
    Consumable {
        effect: ConsumableEffect,
    },
    Component,
    Fuel {
        energy_per_unit: f32,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ItemDef {
    pub name: GameStr,
    pub kind: ItemKind,
    pub max_stack: u16,
    pub material: Option<MaterialId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct ItemStack {
    pub item: ItemId,
    pub count: u16,
    pub durability: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct ItemSlot {
    pub stack: Option<ItemStack>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct Inventory {
    slots: Vec<ItemSlot>,
    hotbar: [usize; HOTBAR_SIZE],
    cursor: Option<ItemStack>,
}

#[derive(Debug, Default, Clone)]
pub struct ItemRegistry {
    items: Vec<ItemDef>,
    by_name: FxHashMap<String, ItemId>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StaticItemDef {
    pub name: &'static str,
    pub kind: ItemKind,
    pub max_stack: u16,
    pub material: Option<MaterialId>,
}

impl ItemRegistry {
    #[must_use]
    pub fn from_static_items(items: &'static [StaticItemDef]) -> Self {
        let owned = items
            .iter()
            .map(|item| ItemDef {
                name: GameStr::Borrowed(item.name),
                kind: item.kind.clone(),
                max_stack: item.max_stack,
                material: item.material,
            })
            .collect();
        Self::new(owned)
    }

    #[must_use]
    pub fn new(items: Vec<ItemDef>) -> Self {
        let mut by_name = FxHashMap::default();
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
            assert!(
                by_name.insert(item.name.to_string(), id).is_none(),
                "duplicate item name {}",
                item.name
            );
        }
        Self { items, by_name }
    }

    pub fn from_toml_str(input: &str) -> Result<Self, toml::de::Error> {
        #[derive(Deserialize)]
        struct ItemTable {
            item: Vec<ItemDef>,
        }

        let parsed: ItemTable = toml::from_str(input)?;
        Ok(Self::new(parsed.item))
    }

    #[must_use]
    pub fn get(&self, id: ItemId) -> Option<&ItemDef> {
        self.items.get(usize::from(id))
    }

    #[must_use]
    pub fn get_by_name(&self, name: &str) -> Option<(ItemId, &ItemDef)> {
        let id = *self.by_name.get(name)?;
        Some((id, &self.items[usize::from(id)]))
    }

    #[must_use]
    pub fn item_for_material(&self, material: MaterialId) -> Option<ItemId> {
        self.items
            .iter()
            .position(|item| item.material == Some(material))
            .and_then(|index| u16::try_from(index).ok())
    }

    #[must_use]
    pub fn material_of(&self, item: ItemId) -> Option<MaterialId> {
        self.get(item).and_then(|def| def.material)
    }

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
    #[must_use]
    pub fn default_durability(&self) -> Option<u32> {
        match self.kind {
            ItemKind::Tool { durability, .. } => Some(durability),
            _ => None,
        }
    }

    #[must_use]
    pub const fn is_placeable(&self) -> bool {
        matches!(self.kind, ItemKind::Block { .. })
    }

    #[must_use]
    pub fn block_material(&self) -> Option<MaterialId> {
        match self.kind {
            ItemKind::Block { material } => Some(material),
            _ => None,
        }
    }
}

impl Inventory {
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

    #[must_use]
    pub fn default_player() -> Self {
        Self::new(DEFAULT_INVENTORY_CAPACITY)
    }

    #[must_use]
    pub fn slots(&self) -> &[ItemSlot] {
        &self.slots
    }

    #[must_use]
    pub fn hotbar(&self) -> &[usize; HOTBAR_SIZE] {
        &self.hotbar
    }

    #[must_use]
    pub fn cursor(&self) -> Option<ItemStack> {
        self.cursor
    }

    pub fn set_cursor(&mut self, cursor: Option<ItemStack>) {
        self.cursor = cursor;
    }

    #[must_use]
    pub fn stack_at_hotbar(&self, hotbar_index: usize) -> Option<ItemStack> {
        let slot_index = self.hotbar[hotbar_index];
        self.slots[slot_index].stack
    }

    #[must_use]
    pub fn count_item(&self, item: ItemId) -> u16 {
        self.slots
            .iter()
            .filter_map(|slot| slot.stack)
            .filter(|stack| stack.item == item)
            .map(|stack| stack.count)
            .sum()
    }

    #[must_use]
    pub fn count_material(&self, items: &ItemRegistry, material: MaterialId) -> u16 {
        self.slots
            .iter()
            .filter_map(|slot| slot.stack)
            .filter(|stack| items.material_of(stack.item) == Some(material))
            .map(|stack| stack.count)
            .sum()
    }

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
