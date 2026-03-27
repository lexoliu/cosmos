use smallvec::SmallVec;

use cosmos_core::direction::Direction;
use cosmos_core::item::{ItemId, ItemRegistry, ItemStack};
use cosmos_core::voxel::MaterialId;

#[derive(Debug, Clone, PartialEq)]
pub enum LogisticsKind {
    Belt { direction: Direction, speed: f32 },
    Sorter { filter: Option<MaterialId> },
    Container { capacity: u16 },
    Pipe { fluid_only: bool },
    Pump { rate: f32 },
    Hopper,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LogisticsState {
    pub kind: LogisticsKind,
    pub items: SmallVec<[ItemStack; 4]>,
    pub powered: bool,
}

impl LogisticsState {
    #[must_use]
    pub fn container_capacity(&self) -> Option<u16> {
        match self.kind {
            LogisticsKind::Container { capacity } => Some(capacity),
            _ => None,
        }
    }

    #[must_use]
    pub fn belt_speed(&self) -> Option<f32> {
        match self.kind {
            LogisticsKind::Belt { speed, .. } => Some(speed),
            _ => None,
        }
    }

    pub fn set_sorter_filter(&mut self, filter: Option<MaterialId>) {
        let LogisticsKind::Sorter {
            filter: ref mut current,
        } = self.kind
        else {
            panic!("set_sorter_filter called on non-sorter logistics state");
        };
        *current = filter;
    }

    #[must_use]
    pub fn container_items(&self) -> Option<&[ItemStack]> {
        match self.kind {
            LogisticsKind::Container { .. } => Some(&self.items),
            _ => None,
        }
    }

    pub fn container_insert(&mut self, stack: ItemStack) -> bool {
        let LogisticsKind::Container { capacity } = self.kind else {
            panic!("container_insert called on non-container logistics state");
        };
        let current = self
            .items
            .iter()
            .map(|item| u32::from(item.count))
            .sum::<u32>();
        if current + u32::from(stack.count) > u32::from(capacity) {
            return false;
        }
        if let Some(existing) = self
            .items
            .iter_mut()
            .find(|item| item.item == stack.item && item.durability == stack.durability)
        {
            existing.count = existing.count.saturating_add(stack.count);
            return true;
        }
        self.items.push(stack);
        true
    }

    pub fn container_extract(&mut self, item: ItemId, count: u16) -> u16 {
        let LogisticsKind::Container { .. } = self.kind else {
            panic!("container_extract called on non-container logistics state");
        };
        let Some(index) = self.items.iter().position(|entry| entry.item == item) else {
            return 0;
        };
        let stack = &mut self.items[index];
        let extracted = stack.count.min(count);
        stack.count -= extracted;
        if stack.count == 0 {
            self.items.remove(index);
        }
        extracted
    }

    #[must_use]
    pub fn container_material_items(&self, items: &ItemRegistry) -> Option<Vec<(MaterialId, u16)>> {
        self.container_items().map(|entries| {
            entries
                .iter()
                .map(|entry| {
                    (
                        items.material_of(entry.item).unwrap_or_else(|| {
                            panic!("container item {} missing backing material", entry.item)
                        }),
                        entry.count,
                    )
                })
                .collect()
        })
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use smallvec::smallvec;

    use cosmos_core::direction::Direction;

    use super::{ItemStack, LogisticsKind, LogisticsState};

    #[test]
    fn belt_reports_speed() {
        let state = LogisticsState {
            kind: LogisticsKind::Belt {
                direction: Direction::PosX,
                speed: 2.5,
            },
            items: smallvec![],
            powered: true,
        };
        assert_eq!(state.belt_speed(), Some(2.5));
    }

    #[test]
    fn container_insert_and_extract_round_trip() {
        let mut state = LogisticsState {
            kind: LogisticsKind::Container { capacity: 10 },
            items: smallvec![],
            powered: true,
        };
        assert!(state.container_insert(ItemStack {
            item: 7,
            count: 4,
            durability: None,
        }));
        assert_eq!(state.container_extract(7, 3), 3);
        assert_eq!(state.container_items().expect("container")[0].count, 1);
    }

    #[test]
    fn sorter_filter_is_mutable() {
        let mut state = LogisticsState {
            kind: LogisticsKind::Sorter { filter: None },
            items: smallvec![],
            powered: true,
        };
        state.set_sorter_filter(Some(9));
        assert!(matches!(
            state.kind,
            LogisticsKind::Sorter { filter: Some(9) }
        ));
    }

    proptest! {
        #[test]
        fn container_insert_extract_preserves_item_count(
            capacity in 1u16..128,
            first in 0u16..128,
            second in 0u16..128,
            extract in 0u16..128,
        ) {
            let mut state = LogisticsState {
                kind: LogisticsKind::Container { capacity },
                items: smallvec![],
                powered: true,
            };
            let item = 7;
            let mut inserted_total = 0u16;
            for count in [first, second] {
                if state.container_insert(ItemStack {
                    item,
                    count,
                    durability: None,
                }) {
                    inserted_total = inserted_total.saturating_add(count);
                }
            }

            let stored_before_extract = state
                .container_items()
                .expect("container")
                .iter()
                .map(|stack| stack.count)
                .sum::<u16>();
            let extracted = state.container_extract(item, extract);
            let stored_after_extract = state
                .container_items()
                .expect("container")
                .iter()
                .map(|stack| stack.count)
                .sum::<u16>();

            prop_assert!(stored_before_extract <= capacity);
            prop_assert_eq!(stored_before_extract, inserted_total.min(capacity));
            prop_assert_eq!(stored_after_extract + extracted, stored_before_extract);
            prop_assert!(extracted <= extract);
        }
    }
}
