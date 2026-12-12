//! Logistics transport: belts with backpressure, sorters, hoppers, `ItemId`-safe containers,
//! and fluid-coupled pipes/pumps.

use std::collections::HashMap;
use std::fmt::{Display, Formatter};
use std::hash::BuildHasher;

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::item::{ItemId, ItemRegistry, ItemStack};
use cosmos_core::material::{MaterialRegistry, Phase};
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_voxel::VoxelWorld;

use crate::catalog::MachineRegistry;
use crate::machine::MachineState;

const MAX_BELT_STACKS: usize = 4;
const MAX_SORTER_STACKS: usize = 2;
const MAX_HOPPER_STACKS: usize = 4;

/// Logistics block archetype and routing/capacity parameters.
#[derive(Debug, Clone, PartialEq)]
pub enum LogisticsKind {
    /// Conveyor belt moving items along `direction` at `speed` (`m/s`).
    Belt {
        /// Transport direction along the belt.
        direction: Direction,
        /// Linear belt speed in `m/s`.
        speed: f32,
    },
    /// Item sorter diverting items matching `filter` to a side output.
    Sorter {
        /// Optional `MaterialId` routed to `filtered_side`.
        filter: Option<MaterialId>,
    },
    /// Item storage container bounded by `capacity` total item units.
    Container {
        /// Maximum total item count across stored stacks.
        capacity: u16,
    },
    /// Fluid conduit block coupled to `VoxelWorld` fluid fields.
    Pipe {
        /// Whether this pipe rejects solid item transport.
        fluid_only: bool,
    },
    /// Powered fluid pump transferring `rate` (`m^3/s`) from intake to output.
    Pump {
        /// Volumetric pumping rate in `m^3/s`.
        rate: f32,
    },
    /// Automated extractor/inserter transferring items from source to destination.
    Hopper,
}

/// Per-block runtime state for a logistics node.
#[derive(Debug, Clone, PartialEq)]
pub struct LogisticsState {
    /// Logistics block kind and configuration.
    pub kind: LogisticsKind,
    /// Buffered item stacks currently held on or inside this block.
    pub items: SmallVec<[ItemStack; 4]>,
    /// Whether this logistics block currently has power.
    pub powered: bool,
}

/// Error returned when invoking a container-only or sorter-only operation on another block kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogisticsActionError {
    /// Target block is not a `LogisticsKind::Container`.
    NotAContainer,
    /// Target block is not a `LogisticsKind::Sorter`.
    NotASorter,
}

impl Display for LogisticsActionError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAContainer => f.write_str("target logistics block is not a container"),
            Self::NotASorter => f.write_str("target logistics block is not a sorter"),
        }
    }
}

/// Directional routing configuration for a [`LogisticsKind::Sorter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SorterRouteConfig {
    /// Default output direction for unmatched items.
    pub forward: Direction,
    /// Diverted output direction for items matching the sorter's material filter.
    pub filtered_side: Direction,
}

impl Default for SorterRouteConfig {
    fn default() -> Self {
        Self {
            forward: Direction::PosX,
            filtered_side: Direction::PosZ,
        }
    }
}

/// Extraction/insertion face configuration for a [`LogisticsKind::Hopper`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HopperRouteConfig {
    /// Neighbor direction from which the hopper extracts items.
    pub extract_dir: Direction,
    /// Neighbor direction into which the hopper inserts items.
    pub insert_dir: Direction,
}

impl Default for HopperRouteConfig {
    fn default() -> Self {
        Self {
            extract_dir: Direction::PosY,
            insert_dir: Direction::NegY,
        }
    }
}

/// Intake/output face configuration for a [`LogisticsKind::Pump`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PumpRouteConfig {
    /// Neighbor direction from which fluid is drawn.
    pub intake_dir: Direction,
    /// Neighbor direction into which fluid is pushed.
    pub output_dir: Direction,
}

impl Default for PumpRouteConfig {
    fn default() -> Self {
        Self {
            intake_dir: Direction::NegX,
            output_dir: Direction::PosX,
        }
    }
}

/// Summary statistics emitted by [`LogisticsNetwork::step`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LogisticsStepStats {
    /// Number of belt-to-neighbor item transfers completed.
    pub belt_transfers: usize,
    /// Number of sorter routing transfers completed.
    pub sorter_routes: usize,
    /// Number of hopper extract/insert transfers completed.
    pub hopper_transfers: usize,
    /// Number of pump/pipe fluid transfers completed.
    pub fluid_transfers: usize,
    /// Number of nodes stalled by downstream backpressure.
    pub backpressured_nodes: usize,
}

/// Authoritative network state for belts, sorters, hoppers, containers, pipes, and pumps.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct LogisticsNetwork {
    /// Logistics block states keyed by world position.
    pub nodes: FxHashMap<WorldPos, LogisticsState>,
    /// Per-belt fractional transport progress (`0.0..=1.0`).
    pub belt_progress: FxHashMap<WorldPos, f32>,
    /// Per-sorter directional configuration overrides.
    pub sorter_routes: FxHashMap<WorldPos, SorterRouteConfig>,
    /// Per-hopper directional configuration overrides.
    pub hopper_routes: FxHashMap<WorldPos, HopperRouteConfig>,
    /// Per-pump directional configuration overrides.
    pub pump_routes: FxHashMap<WorldPos, PumpRouteConfig>,
    /// Signal-driven valve open fractions (`0.0` = closed, `1.0` = open).
    pub valve_open_fraction: FxHashMap<WorldPos, f32>,
}

/// Shared asset registries and machine material lookup passed to [`LogisticsNetwork::step`].
#[derive(Debug, Clone, Copy)]
pub struct LogisticsRegistries<'a> {
    /// Machine catalog definitions.
    pub machines: &'a MachineRegistry,
    /// Map of machine positions to their backing `MaterialId`.
    pub machine_materials: &'a FxHashMap<WorldPos, MaterialId>,
    /// Item registry.
    pub items: &'a ItemRegistry,
    /// Material registry.
    pub materials: &'a MaterialRegistry,
}

impl LogisticsState {
    /// Returns container item capacity if this node is a container.
    #[must_use]
    pub const fn container_capacity(&self) -> Option<u16> {
        match self.kind {
            LogisticsKind::Container { capacity } => Some(capacity),
            _ => None,
        }
    }

    /// Returns belt speed in `m/s` if this node is a belt.
    #[must_use]
    pub const fn belt_speed(&self) -> Option<f32> {
        match self.kind {
            LogisticsKind::Belt { speed, .. } => Some(speed),
            _ => None,
        }
    }

    /// Updates a sorter's material filter.
    ///
    /// # Panics
    ///
    /// Panics if `self` is not a [`LogisticsKind::Sorter`].
    pub fn set_sorter_filter(&mut self, filter: Option<MaterialId>) {
        self.try_set_sorter_filter(filter)
            .expect("set_sorter_filter called on non-sorter logistics state");
    }

    /// Fallibly updates a sorter's material filter.
    ///
    /// # Errors
    ///
    /// Returns [`LogisticsActionError::NotASorter`] if `self` is not a sorter.
    pub const fn try_set_sorter_filter(
        &mut self,
        filter: Option<MaterialId>,
    ) -> Result<(), LogisticsActionError> {
        let LogisticsKind::Sorter {
            filter: ref mut current,
        } = self.kind
        else {
            return Err(LogisticsActionError::NotASorter);
        };
        *current = filter;
        Ok(())
    }

    /// Returns a slice of stored item stacks if `self` is a container.
    #[must_use]
    pub fn container_items(&self) -> Option<&[ItemStack]> {
        match self.kind {
            LogisticsKind::Container { .. } => Some(&self.items),
            _ => None,
        }
    }

    /// Returns `(ItemId, count)` pairs for all items in a container, including non-material items.
    #[must_use]
    pub fn container_item_list(&self) -> Option<Vec<(ItemId, u16)>> {
        self.container_items().map(|entries| {
            entries
                .iter()
                .map(|entry| (entry.item, entry.count))
                .collect()
        })
    }

    /// Inserts `stack` into a container, returning `false` when capacity would be exceeded.
    ///
    /// # Panics
    ///
    /// Panics if `self` is not a [`LogisticsKind::Container`].
    pub fn container_insert(&mut self, stack: ItemStack) -> bool {
        self.try_container_insert(stack)
            .expect("container_insert called on non-container logistics state")
    }

    /// Fallibly inserts `stack` into a container, respecting total capacity.
    ///
    /// # Errors
    ///
    /// Returns [`LogisticsActionError::NotAContainer`] if `self` is not a container.
    pub fn try_container_insert(&mut self, stack: ItemStack) -> Result<bool, LogisticsActionError> {
        let LogisticsKind::Container { capacity } = self.kind else {
            return Err(LogisticsActionError::NotAContainer);
        };
        if stack.count == 0 {
            return Ok(true);
        }
        let current = self
            .items
            .iter()
            .map(|item| u32::from(item.count))
            .sum::<u32>();
        if current + u32::from(stack.count) > u32::from(capacity) {
            return Ok(false);
        }
        if let Some(existing) = self
            .items
            .iter_mut()
            .find(|item| item.item == stack.item && item.durability == stack.durability)
        {
            existing.count = existing.count.saturating_add(stack.count);
            return Ok(true);
        }
        self.items.push(stack);
        Ok(true)
    }

    /// Extracts up to `count` units of `item` from a container, returning the actual count moved.
    ///
    /// # Panics
    ///
    /// Panics if `self` is not a [`LogisticsKind::Container`].
    pub fn container_extract(&mut self, item: ItemId, count: u16) -> u16 {
        self.try_container_extract(item, count)
            .expect("container_extract called on non-container logistics state")
    }

    /// Fallibly extracts up to `count` units of `item` from a container.
    ///
    /// # Errors
    ///
    /// Returns [`LogisticsActionError::NotAContainer`] if `self` is not a container.
    pub fn try_container_extract(
        &mut self,
        item: ItemId,
        count: u16,
    ) -> Result<u16, LogisticsActionError> {
        let LogisticsKind::Container { .. } = self.kind else {
            return Err(LogisticsActionError::NotAContainer);
        };
        let Some(index) = self.items.iter().position(|entry| entry.item == item) else {
            return Ok(0);
        };
        let stack = &mut self.items[index];
        let extracted = stack.count.min(count);
        stack.count -= extracted;
        if stack.count == 0 {
            self.items.remove(index);
        }
        Ok(extracted)
    }

    /// Returns only container entries that have a backing `MaterialId`, skipping
    /// non-material items (tools, components, fuels, consumables) safely without panicking.
    #[must_use]
    pub fn container_material_items(&self, items: &ItemRegistry) -> Option<Vec<(MaterialId, u16)>> {
        self.container_items().map(|entries| {
            entries
                .iter()
                .filter_map(|entry| {
                    items
                        .material_of(entry.item)
                        .map(|material| (material, entry.count))
                })
                .collect()
        })
    }
}

impl LogisticsNetwork {
    /// Steps hoppers, sorters, belts, pumps, and fluid-coupled pipes in deterministic order.
    pub fn step<S: BuildHasher>(
        &mut self,
        world: &mut VoxelWorld,
        machines: &mut HashMap<WorldPos, MachineState, S>,
        registries: LogisticsRegistries<'_>,
        dt_seconds: f32,
    ) -> LogisticsStepStats {
        let mut stats = LogisticsStepStats::default();
        let mut positions = self.nodes.keys().copied().collect::<Vec<_>>();
        positions.sort_by_key(|p| (p.x, p.y, p.z));

        self.step_hoppers(&positions, machines, registries, &mut stats);
        self.step_sorters(&positions, machines, registries, &mut stats);
        self.step_belts(&positions, machines, registries, dt_seconds, &mut stats);
        stats.fluid_transfers +=
            self.step_pipes_and_pumps(&positions, world, registries.materials, dt_seconds);

        stats
    }

    fn step_hoppers<S: BuildHasher>(
        &mut self,
        positions: &[WorldPos],
        machines: &mut HashMap<WorldPos, MachineState, S>,
        registries: LogisticsRegistries<'_>,
        stats: &mut LogisticsStepStats,
    ) {
        for &pos in positions {
            let Some(node) = self.nodes.get(&pos) else {
                continue;
            };
            if !matches!(node.kind, LogisticsKind::Hopper) || !node.powered {
                continue;
            }
            let route = self.hopper_routes.get(&pos).copied().unwrap_or_default();
            let src_pos = offset_pos(pos, route.extract_dir);
            let dst_pos = offset_pos(pos, route.insert_dir);

            if self.nodes[&pos].items.len() < MAX_HOPPER_STACKS
                && let Some(extracted) = self.extract_one_stack_from(src_pos, machines)
            {
                push_stack_merging(
                    &mut self.nodes.get_mut(&pos).expect("hopper").items,
                    extracted,
                );
                stats.hopper_transfers += 1;
            }

            if let Some(front) = self.nodes[&pos].items.first().copied() {
                if self.insert_stack_into(dst_pos, front, machines, registries) {
                    self.nodes.get_mut(&pos).expect("hopper").items.remove(0);
                    stats.hopper_transfers += 1;
                } else {
                    stats.backpressured_nodes += 1;
                }
            }
        }
    }

    fn step_sorters<S: BuildHasher>(
        &mut self,
        positions: &[WorldPos],
        machines: &mut HashMap<WorldPos, MachineState, S>,
        registries: LogisticsRegistries<'_>,
        stats: &mut LogisticsStepStats,
    ) {
        for &pos in positions {
            let Some(node) = self.nodes.get(&pos) else {
                continue;
            };
            let LogisticsKind::Sorter { filter } = node.kind else {
                continue;
            };
            if !node.powered {
                continue;
            }
            let Some(front) = node.items.first().copied() else {
                continue;
            };
            let route = self.sorter_routes.get(&pos).copied().unwrap_or_default();
            let matches_filter =
                filter.is_some() && registries.items.material_of(front.item) == filter;
            let target_dir = if matches_filter {
                route.filtered_side
            } else {
                route.forward
            };
            let dst_pos = offset_pos(pos, target_dir);
            if self.insert_stack_into(dst_pos, front, machines, registries) {
                self.nodes.get_mut(&pos).expect("sorter").items.remove(0);
                stats.sorter_routes += 1;
            } else {
                stats.backpressured_nodes += 1;
            }
        }
    }

    fn step_belts<S: BuildHasher>(
        &mut self,
        positions: &[WorldPos],
        machines: &mut HashMap<WorldPos, MachineState, S>,
        registries: LogisticsRegistries<'_>,
        dt_seconds: f32,
        stats: &mut LogisticsStepStats,
    ) {
        for &pos in positions {
            let Some(node) = self.nodes.get(&pos) else {
                continue;
            };
            let LogisticsKind::Belt { direction, speed } = node.kind else {
                continue;
            };
            if !node.powered || speed <= 0.0 || node.items.is_empty() {
                if node.items.is_empty() {
                    self.belt_progress.insert(pos, 0.0);
                }
                continue;
            }
            let progress = self.belt_progress.entry(pos).or_insert(0.0);
            *progress = speed
                .max(0.0)
                .mul_add(dt_seconds.max(0.0), *progress)
                .min(1.0);
            if *progress + 1e-6 >= 1.0 {
                let front = node.items[0];
                let dst_pos = offset_pos(pos, direction);
                if self.insert_stack_into(dst_pos, front, machines, registries) {
                    self.nodes.get_mut(&pos).expect("belt").items.remove(0);
                    *self.belt_progress.get_mut(&pos).expect("progress") = 0.0;
                    stats.belt_transfers += 1;
                } else {
                    stats.backpressured_nodes += 1;
                }
            }
        }
    }

    fn extract_one_stack_from<S: BuildHasher>(
        &mut self,
        src_pos: WorldPos,
        machines: &mut HashMap<WorldPos, MachineState, S>,
    ) -> Option<ItemStack> {
        if let Some(machine) = machines.get_mut(&src_pos)
            && !machine.output_buffer.is_empty()
        {
            return Some(machine.output_buffer.remove(0));
        }
        let src_node = self.nodes.get_mut(&src_pos)?;
        match src_node.kind {
            LogisticsKind::Container { .. }
            | LogisticsKind::Belt { .. }
            | LogisticsKind::Hopper => {
                if src_node.items.is_empty() {
                    None
                } else {
                    Some(src_node.items.remove(0))
                }
            }
            _ => None,
        }
    }

    fn insert_stack_into<S: BuildHasher>(
        &mut self,
        dst_pos: WorldPos,
        stack: ItemStack,
        machines: &mut HashMap<WorldPos, MachineState, S>,
        registries: LogisticsRegistries<'_>,
    ) -> bool {
        if let Some(machine) = machines.get_mut(&dst_pos) {
            let max_slots = registries
                .machine_materials
                .get(&dst_pos)
                .and_then(|&mat| registries.machines.get_by_material(mat))
                .map_or(4, |def| def.max_input_slots);
            return machine.push_input_stack(stack, registries.items, max_slots);
        }
        let Some(dst_node) = self.nodes.get_mut(&dst_pos) else {
            return false;
        };
        match dst_node.kind {
            LogisticsKind::Container { .. } => dst_node.container_insert(stack),
            LogisticsKind::Belt { .. } => {
                if dst_node.items.len() >= MAX_BELT_STACKS {
                    false
                } else {
                    dst_node.items.push(stack);
                    true
                }
            }
            LogisticsKind::Sorter { .. } => {
                if dst_node.items.len() >= MAX_SORTER_STACKS {
                    false
                } else {
                    dst_node.items.push(stack);
                    true
                }
            }
            LogisticsKind::Hopper => {
                if dst_node.items.len() >= MAX_HOPPER_STACKS {
                    false
                } else {
                    push_stack_merging(&mut dst_node.items, stack);
                    true
                }
            }
            LogisticsKind::Pipe { .. } | LogisticsKind::Pump { .. } => false,
        }
    }

    fn step_pipes_and_pumps(
        &self,
        positions: &[WorldPos],
        world: &mut VoxelWorld,
        materials: &MaterialRegistry,
        dt_seconds: f32,
    ) -> usize {
        let mut transfers = 0usize;

        for &pos in positions {
            let Some(node) = self.nodes.get(&pos) else {
                continue;
            };
            let LogisticsKind::Pump { rate } = node.kind else {
                continue;
            };
            if !node.powered || rate <= 0.0 {
                continue;
            }
            let valve = self
                .valve_open_fraction
                .get(&pos)
                .copied()
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);
            if valve <= 0.0 {
                continue;
            }
            let route = self.pump_routes.get(&pos).copied().unwrap_or_default();
            let intake_pos = offset_pos(pos, route.intake_dir);
            let output_pos = offset_pos(pos, route.output_dir);
            let units = float_to_u8_clamped(rate * dt_seconds.max(0.0) * valve * 255.0);
            if units > 0 && move_fluid(world, intake_pos, output_pos, units, materials, &self.nodes)
            {
                transfers += 1;
            }
        }

        for &pos in positions {
            let Some(node) = self.nodes.get(&pos) else {
                continue;
            };
            if !matches!(node.kind, LogisticsKind::Pipe { .. }) {
                continue;
            }
            let valve = self
                .valve_open_fraction
                .get(&pos)
                .copied()
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);
            if valve <= 0.0 {
                continue;
            }
            let src = world.get_voxel(pos);
            if src.fluid_level == 0 {
                continue;
            }
            for dir in Direction::all() {
                let nb = offset_pos(pos, dir);
                let nb_is_pipe = self.nodes.get(&nb).is_some_and(|n| {
                    matches!(
                        n.kind,
                        LogisticsKind::Pipe { .. } | LogisticsKind::Pump { .. }
                    )
                });
                let dst = world.get_voxel(nb);
                if nb_is_pipe {
                    let nb_valve = self
                        .valve_open_fraction
                        .get(&nb)
                        .copied()
                        .unwrap_or(1.0)
                        .clamp(0.0, 1.0);
                    if nb_valve <= 0.0 {
                        continue;
                    }
                    if src.fluid_level > dst.fluid_level + 1 {
                        let diff = (src.fluid_level - dst.fluid_level) / 2;
                        if move_fluid(world, pos, nb, diff, materials, &self.nodes) {
                            transfers += 1;
                        }
                    }
                } else if dst.material == 0 && src.fluid_level > dst.fluid_level + 1 {
                    let diff = (src.fluid_level - dst.fluid_level) / 2;
                    if move_fluid(world, pos, nb, diff, materials, &self.nodes) {
                        transfers += 1;
                    }
                }
            }
        }

        transfers
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
const fn float_to_u8_clamped(value: f32) -> u8 {
    value.round().clamp(0.0, 255.0) as u8
}

fn move_fluid(
    world: &mut VoxelWorld,
    from: WorldPos,
    to: WorldPos,
    max_units: u8,
    materials: &MaterialRegistry,
    nodes: &FxHashMap<WorldPos, LogisticsState>,
) -> bool {
    let mut src = world.get_voxel(from);
    if src.fluid_level == 0 || max_units == 0 {
        return false;
    }
    let src_fluid = voxel_fluid_type(src);
    let mut dst = world.get_voxel(to);
    let dst_is_pipe = nodes.get(&to).is_some_and(|n| {
        matches!(
            n.kind,
            LogisticsKind::Pipe { .. } | LogisticsKind::Pump { .. }
        )
    });
    if !dst_is_pipe && !can_accept_fluid(dst, src_fluid, materials) {
        return false;
    }
    if dst.fluid_level > 0 && voxel_fluid_type(dst) != src_fluid {
        return false;
    }
    let free = u8::MAX.saturating_sub(dst.fluid_level);
    let amount = max_units.min(src.fluid_level).min(free);
    if amount == 0 {
        return false;
    }
    src.fluid_level -= amount;
    if src.fluid_level == 0 {
        if MaterialId::from(src.material) == src_fluid {
            src.material = 0;
        }
        set_voxel_fluid(&mut src, 0, 0);
    }
    let new_level = dst.fluid_level.saturating_add(amount);
    set_voxel_fluid(&mut dst, src_fluid, new_level);
    let _ = world.set_voxel(from, src);
    let _ = world.set_voxel(to, dst);
    true
}

fn can_accept_fluid(voxel: Voxel, _fluid_type: MaterialId, materials: &MaterialRegistry) -> bool {
    if voxel.material == 0 {
        return true;
    }
    materials
        .get(voxel.material)
        .is_some_and(|def| def.phase_at_293k != Phase::Solid)
}

#[inline]
const fn voxel_fluid_type(voxel: Voxel) -> MaterialId {
    voxel.fluid_type as MaterialId
}

#[inline]
fn set_voxel_fluid(voxel: &mut Voxel, fluid_type: MaterialId, fluid_level: u8) {
    voxel.fluid_type = u8::try_from(fluid_type).unwrap_or(u8::MAX);
    voxel.fluid_level = fluid_level;
}

fn push_stack_merging(buffer: &mut SmallVec<[ItemStack; 4]>, stack: ItemStack) {
    if let Some(existing) = buffer
        .iter_mut()
        .find(|entry| entry.item == stack.item && entry.durability == stack.durability)
    {
        existing.count = existing.count.saturating_add(stack.count);
        return;
    }
    buffer.push(stack);
}

#[inline]
const fn offset_pos(pos: WorldPos, dir: Direction) -> WorldPos {
    let (dx, dy, dz) = dir.offset();
    WorldPos {
        x: pos.x + dx as i64,
        y: pos.y + dy as i64,
        z: pos.z + dz as i64,
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use rustc_hash::FxHashMap;
    use smallvec::smallvec;

    use cosmos_core::coord::WorldPos;
    use cosmos_core::direction::Direction;
    use cosmos_core::item::ItemRegistry;
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::VoxelWorld;

    use crate::catalog::MachineRegistry;
    use crate::machine::MachineState;

    use super::{
        HopperRouteConfig, ItemStack, LogisticsKind, LogisticsNetwork, LogisticsRegistries,
        LogisticsState, PumpRouteConfig, SorterRouteConfig,
    };

    fn items() -> ItemRegistry {
        ItemRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/items.toml"
        )))
        .expect("parse items.toml")
    }

    fn materials() -> MaterialRegistry {
        MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials.toml")
    }

    fn machines() -> MachineRegistry {
        MachineRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/machines.toml"
        )))
        .expect("parse machines.toml")
    }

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
    fn non_material_items_in_container_never_panic() {
        let items = items();
        let (pickaxe_id, _) = items.get_by_name("stone_pickaxe").expect("stone_pickaxe");
        let (ore_id, _) = items.get_by_name("iron_ore_block").expect("iron_ore_block");
        let mut state = LogisticsState {
            kind: LogisticsKind::Container { capacity: 16 },
            items: smallvec![],
            powered: true,
        };
        assert!(state.container_insert(ItemStack {
            item: pickaxe_id,
            count: 1,
            durability: Some(96),
        }));
        assert!(state.container_insert(ItemStack {
            item: ore_id,
            count: 5,
            durability: None,
        }));

        let all = state.container_item_list().expect("container item list");
        assert_eq!(all, vec![(pickaxe_id, 1), (ore_id, 5)]);
        let mat_only = state
            .container_material_items(&items)
            .expect("material items");
        assert_eq!(mat_only, vec![(8, 5)]);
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

    fn setup_belt_sorter_fixture(
        ore_item: u16,
        stone_item: u16,
    ) -> (
        LogisticsNetwork,
        FxHashMap<WorldPos, MachineState>,
        FxHashMap<WorldPos, u16>,
        WorldPos,
        WorldPos,
        WorldPos,
    ) {
        let mut net = LogisticsNetwork::default();
        let mut machine_states = FxHashMap::default();
        let mut machine_materials = FxHashMap::default();

        let machine_pos = WorldPos { x: 0, y: 2, z: 0 };
        let hopper_pos = WorldPos { x: 0, y: 1, z: 0 };
        let belt_pos = WorldPos { x: 0, y: 0, z: 0 };
        let sorter_pos = WorldPos { x: 1, y: 0, z: 0 };
        let ore_chest = WorldPos { x: 1, y: 0, z: 1 };
        let other_chest = WorldPos { x: 2, y: 0, z: 0 };

        machine_states.insert(
            machine_pos,
            MachineState {
                recipe: None,
                progress: 0,
                input_buffer: smallvec![],
                output_buffer: smallvec![
                    ItemStack {
                        item: ore_item,
                        count: 3,
                        durability: None,
                    },
                    ItemStack {
                        item: stone_item,
                        count: 2,
                        durability: None,
                    },
                ],
                powered: true,
                temperature: 293,
            },
        );
        machine_materials.insert(machine_pos, 6);

        net.nodes.insert(
            hopper_pos,
            LogisticsState {
                kind: LogisticsKind::Hopper,
                items: smallvec![],
                powered: true,
            },
        );
        net.hopper_routes
            .insert(hopper_pos, HopperRouteConfig::default());
        net.nodes.insert(
            belt_pos,
            LogisticsState {
                kind: LogisticsKind::Belt {
                    direction: Direction::PosX,
                    speed: 20.0,
                },
                items: smallvec![],
                powered: true,
            },
        );
        net.nodes.insert(
            sorter_pos,
            LogisticsState {
                kind: LogisticsKind::Sorter { filter: Some(8) },
                items: smallvec![],
                powered: true,
            },
        );
        net.sorter_routes.insert(
            sorter_pos,
            SorterRouteConfig {
                forward: Direction::PosX,
                filtered_side: Direction::PosZ,
            },
        );
        net.nodes.insert(
            ore_chest,
            LogisticsState {
                kind: LogisticsKind::Container { capacity: 16 },
                items: smallvec![],
                powered: true,
            },
        );
        net.nodes.insert(
            other_chest,
            LogisticsState {
                kind: LogisticsKind::Container { capacity: 1 },
                items: smallvec![],
                powered: true,
            },
        );
        (
            net,
            machine_states,
            machine_materials,
            sorter_pos,
            ore_chest,
            other_chest,
        )
    }

    #[test]
    fn belt_sorter_hopper_and_backpressure_conserve_items() {
        let items = items();
        let materials = materials();
        let machines_reg = machines();
        let (ore_item, _) = items.get_by_name("iron_ore_block").expect("iron_ore_block");
        let (stone_item, _) = items.get_by_name("stone_block").expect("stone_block");

        let mut world = VoxelWorld::new();
        let (mut net, mut machine_states, machine_materials, sorter_pos, ore_chest, other_chest) =
            setup_belt_sorter_fixture(ore_item, stone_item);

        for _ in 0..10 {
            let _ = net.step(
                &mut world,
                &mut machine_states,
                LogisticsRegistries {
                    machines: &machines_reg,
                    machine_materials: &machine_materials,
                    items: &items,
                    materials: &materials,
                },
                0.05,
            );
        }

        assert_eq!(net.nodes[&ore_chest].items[0].count, 3);
        assert!(net.nodes[&other_chest].items.is_empty());
        assert_eq!(net.nodes[&sorter_pos].items[0].count, 2);
        assert_eq!(net.nodes[&sorter_pos].items[0].item, stone_item);
    }

    #[test]
    fn pump_and_pipes_conserve_voxel_fluid() {
        let items = items();
        let materials = materials();
        let machines_reg = machines();
        let mut world = VoxelWorld::new();
        let mut net = LogisticsNetwork::default();
        let mut machine_states = FxHashMap::default();
        let machine_materials = FxHashMap::default();

        let src = WorldPos { x: 0, y: 1, z: 0 };
        let pump = WorldPos { x: 1, y: 1, z: 0 };
        let pipe1 = WorldPos { x: 2, y: 1, z: 0 };
        let pipe2 = WorldPos { x: 3, y: 1, z: 0 };

        let _ = world.set_voxel(
            src,
            Voxel {
                material: 4,
                fluid_type: 4,
                fluid_level: 200,
                ..Voxel::VACUUM
            },
        );
        net.nodes.insert(
            pump,
            LogisticsState {
                kind: LogisticsKind::Pump { rate: 10.0 },
                items: smallvec![],
                powered: true,
            },
        );
        net.pump_routes.insert(
            pump,
            PumpRouteConfig {
                intake_dir: Direction::NegX,
                output_dir: Direction::PosX,
            },
        );
        net.nodes.insert(
            pipe1,
            LogisticsState {
                kind: LogisticsKind::Pipe { fluid_only: true },
                items: smallvec![],
                powered: true,
            },
        );
        net.nodes.insert(
            pipe2,
            LogisticsState {
                kind: LogisticsKind::Pipe { fluid_only: true },
                items: smallvec![],
                powered: true,
            },
        );

        for _ in 0..5 {
            let _ = net.step(
                &mut world,
                &mut machine_states,
                LogisticsRegistries {
                    machines: &machines_reg,
                    machine_materials: &machine_materials,
                    items: &items,
                    materials: &materials,
                },
                0.05,
            );
        }

        let total_fluid = [src, pump, pipe1, pipe2, WorldPos { x: 4, y: 1, z: 0 }]
            .into_iter()
            .map(|p| u32::from(world.get_voxel(p).fluid_level))
            .sum::<u32>()
            + u32::from(world.get_voxel(WorldPos { x: 2, y: 0, z: 0 }).fluid_level)
            + u32::from(world.get_voxel(WorldPos { x: 2, y: 2, z: 0 }).fluid_level)
            + u32::from(world.get_voxel(WorldPos { x: 2, y: 1, z: 1 }).fluid_level)
            + u32::from(world.get_voxel(WorldPos { x: 2, y: 1, z: -1 }).fluid_level)
            + u32::from(world.get_voxel(WorldPos { x: 3, y: 0, z: 0 }).fluid_level)
            + u32::from(world.get_voxel(WorldPos { x: 3, y: 2, z: 0 }).fluid_level)
            + u32::from(world.get_voxel(WorldPos { x: 3, y: 1, z: 1 }).fluid_level)
            + u32::from(world.get_voxel(WorldPos { x: 3, y: 1, z: -1 }).fluid_level);

        assert_eq!(total_fluid, 200);
        assert!(world.get_voxel(src).fluid_level < 200);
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
