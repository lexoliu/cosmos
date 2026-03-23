use std::collections::VecDeque;

use cosmos_core::recipe::RecipeRegistry;
use cosmos_core::achievement::AchievementId;
use cosmos_core::achievement::{AchievementRegistry, PlayerAchievements};
use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::item::{HOTBAR_SIZE, Inventory, ItemRegistry, ItemStack};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::MaterialId;
use cosmos_industry::{MachineRegistry, MachineState};
use cosmos_net::ServerPacket;
use cosmos_planet::{
    GameWorld, PlanetDef, extract_stack, gather_event_for_material, insert_stack,
    place_voxel_for_player, remove_voxel_for_player, starter_inventory, starter_quickbar,
};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::game_mode::GameMode;
use crate::interaction::{
    AchievementToastViewModel, ChatCommand, ChatEntry, ChatMessageKind, ChatState,
};

pub const QUICKBAR_SIZE: usize = HOTBAR_SIZE;
pub const DEFAULT_SURVIVAL_VALUE: u16 = 100;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InteractionTarget {
    pub hit: WorldPos,
    pub place: WorldPos,
    pub face: Direction,
    pub material: MaterialId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurvivalMeter(u16);

impl SurvivalMeter {
    pub const MAX: u16 = DEFAULT_SURVIVAL_VALUE;

    #[must_use]
    pub const fn new(value: u16) -> Self {
        assert!(value <= Self::MAX, "survival meter exceeded maximum");
        Self(value)
    }

    #[must_use]
    pub const fn full() -> Self {
        Self(Self::MAX)
    }

    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[must_use]
    pub const fn value(self) -> u16 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurvivalStats {
    pub health: SurvivalMeter,
    pub hunger: SurvivalMeter,
    pub oxygen: SurvivalMeter,
    pub body_temperature: SurvivalMeter,
    pub radiation: SurvivalMeter,
}

impl Default for SurvivalStats {
    fn default() -> Self {
        Self {
            health: SurvivalMeter::new(DEFAULT_SURVIVAL_VALUE),
            hunger: SurvivalMeter::new(DEFAULT_SURVIVAL_VALUE),
            oxygen: SurvivalMeter::new(DEFAULT_SURVIVAL_VALUE),
            body_temperature: SurvivalMeter::new(DEFAULT_SURVIVAL_VALUE),
            radiation: SurvivalMeter::new(0),
        }
    }
}

#[derive(Debug)]
pub struct InGameSession {
    world: GameWorld,
    active_planet: PlanetDef,
    game_mode: GameMode,
    items: ItemRegistry,
    materials: MaterialRegistry,
    machines: MachineRegistry,
    recipes: RecipeRegistry,
    machine_blocks: FxHashMap<WorldPos, MachineState>,
    achievements: AchievementRegistry,
    progress: PlayerAchievements,
    quickbar: [usize; QUICKBAR_SIZE],
    quickbar_index: usize,
    inventory: Inventory,
    target: Option<InteractionTarget>,
    chat: ChatState,
    toasts: VecDeque<AchievementToastViewModel>,
    pending_packets: Vec<ServerPacket>,
    stats: SurvivalStats,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InteractionProbeResult {
    pub hit: Option<InteractionTarget>,
}

impl InGameSession {
    #[must_use]
    pub fn new(
        world: GameWorld,
        active_planet: PlanetDef,
        game_mode: GameMode,
        items: ItemRegistry,
        materials: MaterialRegistry,
        machines: MachineRegistry,
        recipes: RecipeRegistry,
        achievements: AchievementRegistry,
    ) -> Self {
        let quickbar = starter_quickbar();
        let inventory = starter_inventory(&items, &materials, &active_planet);
        Self {
            world,
            active_planet,
            game_mode,
            items,
            materials,
            machines,
            recipes,
            machine_blocks: FxHashMap::default(),
            achievements,
            progress: PlayerAchievements::new(),
            quickbar,
            quickbar_index: 0,
            inventory,
            target: None,
            chat: ChatState::new(),
            toasts: VecDeque::new(),
            pending_packets: Vec::new(),
            stats: Self::initial_stats(game_mode),
        }
    }

    #[must_use]
    fn initial_stats(game_mode: GameMode) -> SurvivalStats {
        match game_mode {
            GameMode::Survival | GameMode::Educational | GameMode::Adventure => {
                SurvivalStats::default()
            }
            GameMode::Creative => SurvivalStats {
                health: SurvivalMeter::new(DEFAULT_SURVIVAL_VALUE),
                hunger: SurvivalMeter::new(DEFAULT_SURVIVAL_VALUE),
                oxygen: SurvivalMeter::new(DEFAULT_SURVIVAL_VALUE),
                body_temperature: SurvivalMeter::new(DEFAULT_SURVIVAL_VALUE),
                radiation: SurvivalMeter::new(0),
            },
        }
    }

    #[must_use]
    pub fn world(&self) -> &GameWorld {
        &self.world
    }

    #[must_use]
    pub fn world_mut(&mut self) -> &mut GameWorld {
        &mut self.world
    }

    #[must_use]
    pub fn active_planet(&self) -> &PlanetDef {
        &self.active_planet
    }

    #[must_use]
    pub fn game_mode(&self) -> GameMode {
        self.game_mode
    }

    #[must_use]
    pub fn materials(&self) -> &MaterialRegistry {
        &self.materials
    }

    #[must_use]
    pub fn items(&self) -> &ItemRegistry {
        &self.items
    }

    #[must_use]
    pub fn quickbar(&self) -> &[usize; QUICKBAR_SIZE] {
        &self.quickbar
    }

    #[must_use]
    pub fn selected_slot(&self) -> usize {
        self.quickbar_index
    }

    #[must_use]
    pub fn selected_material(&self) -> MaterialId {
        self.selected_item()
            .and_then(|stack| self.items.material_of(stack.item))
            .unwrap_or(0)
    }

    #[must_use]
    pub fn selected_item(&self) -> Option<ItemStack> {
        let slot = self.quickbar[self.quickbar_index];
        self.inventory.slots().get(slot).and_then(|entry| entry.stack)
    }

    #[must_use]
    pub fn selected_item_name(&self) -> &str {
        self.selected_item()
            .and_then(|stack| self.items.name_of(stack.item))
            .unwrap_or("empty")
    }

    #[must_use]
    pub fn selected_item_stack_count(&self) -> u16 {
        self.selected_item().map(|stack| stack.count).unwrap_or(0)
    }

    #[must_use]
    pub fn inventory(&self) -> &Inventory {
        &self.inventory
    }

    #[must_use]
    pub fn target(&self) -> Option<InteractionTarget> {
        self.target
    }

    pub fn apply_probe(&mut self, probe: InteractionProbeResult) {
        self.target = probe.hit;
    }

    #[must_use]
    pub fn chat(&self) -> &ChatState {
        &self.chat
    }

    #[must_use]
    pub fn chat_mut(&mut self) -> &mut ChatState {
        &mut self.chat
    }

    pub fn open_chat(&mut self) {
        self.chat.open();
    }

    pub fn close_chat(&mut self) {
        self.chat.close();
    }

    pub fn submit_chat(&mut self, sender: &str) -> bool {
        let Some(command) = self.chat.take_submission() else {
            return false;
        };
        match command {
            ChatCommand::Say { content } => {
                self.chat.push(ChatEntry {
                    sender: sender.to_owned(),
                    content: content.clone(),
                    kind: ChatMessageKind::Player,
                });
                self.pending_packets
                    .push(ServerPacket::chat_broadcast(sender, content));
            }
            ChatCommand::Whisper { player, content } => {
                self.chat.push(ChatEntry {
                    sender: sender.to_owned(),
                    content,
                    kind: ChatMessageKind::Whisper { target: player },
                });
            }
        }
        self.close_chat();
        true
    }

    #[must_use]
    pub fn progress(&self) -> &PlayerAchievements {
        &self.progress
    }

    #[must_use]
    pub fn achievements(&self) -> &AchievementRegistry {
        &self.achievements
    }

    #[must_use]
    pub fn stats(&self) -> SurvivalStats {
        self.stats
    }

    #[must_use]
    pub fn next_hint(&self) -> Option<AchievementId> {
        for id in [
            AchievementId::new("lumberjack"),
            AchievementId::new("home_sweet_home"),
            AchievementId::new("alchemist"),
            AchievementId::new("automation_pioneer"),
            AchievementId::new("liftoff"),
        ] {
            if !self.progress.is_unlocked(&id) {
                return Some(id);
            }
        }
        None
    }

    pub fn select_slot(&mut self, slot: usize) {
        assert!(slot < QUICKBAR_SIZE, "quickbar slot out of range");
        self.quickbar_index = slot;
    }

    pub fn cycle_slot(&mut self, delta: i32) {
        let size = i32::try_from(QUICKBAR_SIZE).expect("quickbar size overflowed i32");
        let next = (self.quickbar_index as i32 + delta).rem_euclid(size);
        self.quickbar_index = usize::try_from(next).expect("next quickbar index overflowed usize");
    }

    #[must_use]
    pub fn available_count(&self, material: MaterialId) -> u16 {
        self.inventory.count_material(&self.items, material)
    }

    pub fn break_target(&mut self) -> bool {
        let Some(target) = self.target else {
            return false;
        };
        let Some(material) = remove_voxel_for_player(&mut self.world, target.hit) else {
            return false;
        };
        self.machine_blocks.remove(&target.hit);
        let item = self
            .items
            .item_for_material(material)
            .unwrap_or_else(|| panic!("missing item for material {material}"));
        insert_stack(
            &mut self.inventory,
            &self.items,
            ItemStack {
                item,
                count: 1,
                durability: self.items[item].default_durability(),
            },
        );
        self.pending_packets
            .push(ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                pos: target.hit,
                material: 0,
            }));
        self.apply_material_event(material, 1);
        true
    }

    pub fn place_selected(&mut self) -> bool {
        let Some(target) = self.target else {
            return false;
        };
        let material = self.selected_material();
        if material == 0 || extract_stack(&mut self.inventory, &self.items, material, 1) == 0 {
            return false;
        }
        let built_shelter =
            place_voxel_for_player(&mut self.world, &self.materials, target.place, material);
        if self.machines.get_by_material(material).is_some() {
            let state = self.default_machine_state(material);
            self.machine_blocks.entry(target.place).or_insert(state);
        }
        self.pending_packets
            .push(ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                pos: target.place,
                material,
            }));
        if built_shelter {
            self.apply_event("build_shelter", 1);
        }
        true
    }

    pub fn interact_target(&mut self) -> bool {
        let Some(target) = self.target else {
            return false;
        };
        if self.machines.get_by_material(target.material).is_some() {
            if self.selected_item().is_some() {
                return self.insert_selected_into_machine(target.hit);
            }
            return self.extract_from_machine(target.hit);
        }
        self.place_selected()
    }

    pub fn tick_machines(&mut self) {
        let positions = self.machine_blocks.keys().copied().collect::<Vec<_>>();
        for pos in positions {
            let Some(machine) = self.machine_blocks.get_mut(&pos) else {
                continue;
            };
            let result = machine.tick(&self.recipes, &self.items);
            if result.produced_outputs {
                if machine
                    .output_buffer
                    .iter()
                    .any(|stack| self.items.material_of(stack.item) == Some(3))
                {
                    self.apply_event("smelt_ingot", 1);
                }
            }
        }
    }

    #[must_use]
    pub fn queued_toasts(&self) -> Vec<AchievementToastViewModel> {
        self.toasts.iter().cloned().collect()
    }

    pub fn drain_toasts(&mut self) -> Vec<AchievementToastViewModel> {
        self.toasts.drain(..).collect()
    }

    pub fn drain_packets(&mut self) -> Vec<ServerPacket> {
        self.pending_packets.drain(..).collect()
    }

    fn apply_material_event(&mut self, material: MaterialId, amount: u64) {
        if let Some(event) = gather_event_for_material(&self.materials, material) {
            self.apply_event(event, amount);
        }
    }

    fn default_machine_state(&self, material: MaterialId) -> MachineState {
        MachineState {
            recipe: self.recipes.first_for_machine_material(material),
            progress: 0,
            input_buffer: SmallVec::new(),
            output_buffer: SmallVec::new(),
            powered: self
                .machines
                .get_by_material(material)
                .map(|machine| machine.base_power_watts <= 0.0)
                .unwrap_or(false),
            temperature: 293,
        }
    }

    fn insert_selected_into_machine(&mut self, pos: WorldPos) -> bool {
        let world_material = self.world_mut().get_voxel_lazy(pos).material;
        if self.machines.get_by_material(world_material).is_none() {
            return false;
        }
        if !self.machine_blocks.contains_key(&pos) {
            let state = self.default_machine_state(world_material);
            self.machine_blocks.insert(pos, state);
        }
        let Some(selected) = self.selected_item() else {
            return false;
        };
        let item_def = &self.items[selected.item];
        if let cosmos_core::item::ItemKind::Fuel { energy_per_unit } = item_def.kind {
            if self.inventory.extract_item(selected.item, 1) == 0 {
                return false;
            }
            let machine = self
                .machine_blocks
                .get_mut(&pos)
                .expect("machine state must exist");
            machine.temperature = machine
                .temperature
                .saturating_add(energy_per_unit.round().clamp(1.0, 2000.0) as u16);
            machine.powered = true;
            return true;
        }
        let machine = self
            .machine_blocks
            .get_mut(&pos)
            .expect("machine state must exist");
        let machine_def = self
            .machines
            .get_by_material(world_material)
            .expect("machine definition must exist");
        if machine.input_buffer.len() >= usize::from(machine_def.max_input_slots) {
            return false;
        }
        if self.inventory.extract_item(selected.item, 1) == 0 {
            return false;
        }
        machine.input_buffer.push(ItemStack {
            item: selected.item,
            count: 1,
            durability: selected.durability,
        });
        true
    }

    fn extract_from_machine(&mut self, pos: WorldPos) -> bool {
        let Some(machine) = self.machine_blocks.get_mut(&pos) else {
            return false;
        };
        let Some(stack) = machine.output_buffer.pop() else {
            return false;
        };
        insert_stack(&mut self.inventory, &self.items, stack);
        true
    }

    fn apply_event(&mut self, event: &str, amount: u64) {
        let unlocked = self.progress.apply_event(event, amount, &self.achievements);
        for achievement in unlocked {
            let def = self
                .achievements
                .get(&achievement)
                .expect("unlocked achievement missing definition");
            self.toasts
                .push_back(AchievementToastViewModel::from_definition(def));
            self.chat.push(ChatEntry {
                sender: "system".into(),
                content: format!("{} — {}", def.name, def.description),
                kind: ChatMessageKind::AchievementUnlock,
            });
            self.pending_packets.push(ServerPacket::AchievementUnlock {
                achievement_id: achievement.as_str().to_owned(),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::game_mode::GameMode;
    use cosmos_core::achievement::AchievementRegistry;
    use cosmos_core::biome::BiomeRegistry;
    use cosmos_core::coord::WorldPos;
    use cosmos_core::direction::Direction;
    use cosmos_core::item::{ItemRegistry, ItemStack};
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::poi::PoiRegistry;
    use cosmos_core::recipe::RecipeRegistry;
    use cosmos_industry::MachineRegistry;
    use cosmos_planet::{GameWorld, PlanetRegistry, VegetationRegistry};

    use super::{
        DEFAULT_SURVIVAL_VALUE, InGameSession, InteractionProbeResult, InteractionTarget,
        QUICKBAR_SIZE,
    };

    fn registry() -> PlanetRegistry {
        PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/planets.toml"
        )))
        .expect("parse planets.toml")
    }

    fn materials() -> MaterialRegistry {
        MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/materials.toml"
        )))
        .expect("parse materials.toml")
    }

    fn items() -> ItemRegistry {
        ItemRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/items.toml"
        )))
        .expect("parse items.toml")
    }

    fn biomes() -> BiomeRegistry {
        BiomeRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/biomes.toml"
        )))
        .expect("parse biomes.toml")
    }

    fn vegetation() -> VegetationRegistry {
        VegetationRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/vegetation.toml"
        )))
        .expect("parse vegetation.toml")
    }

    fn pois() -> PoiRegistry {
        PoiRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/pois.toml"
        )))
        .expect("parse pois.toml")
    }

    fn achievements() -> AchievementRegistry {
        AchievementRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/achievements.toml"
        )))
        .expect("parse achievements.toml")
    }

    fn machines() -> MachineRegistry {
        MachineRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/machines.toml"
        )))
        .expect("parse machines.toml")
    }

    fn recipes() -> RecipeRegistry {
        RecipeRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/recipes.toml"
        )))
        .expect("parse recipes.toml")
    }

    fn item_id(items: &ItemRegistry, name: &str) -> u16 {
        items.get_by_name(name).expect("named item").0
    }

    #[test]
    fn session_bootstraps_quickbar_and_inventory() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = GameWorld::new(registry.clone(), biomes(), vegetation(), pois());
        world.prewarm_spawn_area(&active_planet, 1);
        let session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        assert_eq!(session.quickbar().len(), QUICKBAR_SIZE);
        assert_eq!(session.selected_material(), active_planet.surface_material);
        assert!(session.available_count(active_planet.surface_material) > 0);
    }

    #[test]
    fn apply_probe_sets_target_from_gpu_result() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = GameWorld::new(registry.clone(), biomes(), vegetation(), pois());
        world.prewarm_spawn_area(&active_planet, 1);
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: WorldPos { x: 0, y: 1, z: 0 },
                place: WorldPos { x: 0, y: 2, z: 0 },
                face: Direction::PosY,
                material: 5,
            }),
        });
        let target = session.target().expect("target from probe");
        assert_eq!(target.place.y, 2);
        assert_eq!(target.material, 5);
    }

    #[test]
    fn breaking_surface_material_unlocks_lumberjack_event_pipeline() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = GameWorld::new(registry.clone(), biomes(), vegetation(), pois());
        world.prewarm_spawn_area(&active_planet, 1);
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let wood_hit = WorldPos { x: 0, y: 0, z: 0 };
        let wood_place = WorldPos { x: 0, y: 1, z: 0 };
        let _ = session.world_mut().set_voxel_lazy(
            wood_hit,
            cosmos_core::voxel::Voxel {
                material: active_planet.surface_material,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: wood_hit,
                place: wood_place,
                face: Direction::PosY,
                material: active_planet.surface_material,
            }),
        });
        let target = session.target().expect("initial target");
        let before = session.available_count(active_planet.surface_material);
        assert!(session.break_target());
        assert_eq!(
            session.world().voxels().get_voxel(target.hit).material,
            0,
            "broken voxel should become vacuum"
        );
        assert_eq!(
            session.available_count(active_planet.surface_material),
            before + 1
        );
        let toasts = session.drain_toasts();
        assert_eq!(toasts.len(), 1);
        assert_eq!(toasts[0].title, "Lumberjack");
        assert!(
            session
                .progress()
                .is_unlocked(&cosmos_core::achievement::AchievementId::new("lumberjack"))
        );
    }

    #[test]
    fn placing_selected_material_consumes_inventory() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = GameWorld::new(registry.clone(), biomes(), vegetation(), pois());
        world.prewarm_spawn_area(&active_planet, 1);
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: WorldPos { x: 0, y: 7, z: 0 },
                place: WorldPos { x: 0, y: 8, z: 0 },
                face: Direction::PosY,
                material: active_planet.surface_material,
            }),
        });
        let target = session.target().expect("initial target");
        let before = session.available_count(session.selected_material());
        assert!(session.place_selected());
        assert_eq!(
            session.world().voxels().get_voxel(target.place).material,
            session.selected_material()
        );
        assert_eq!(
            session.available_count(session.selected_material()),
            before - 1
        );
    }

    #[test]
    fn selecting_slot_changes_material() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = GameWorld::new(registry.clone(), biomes(), vegetation(), pois());
        world.prewarm_spawn_area(&active_planet, 1);
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        session.select_slot(2);
        assert_eq!(session.selected_material(), active_planet.core_material);
    }

    #[test]
    fn probe_result_can_clear_target() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = GameWorld::new(registry.clone(), biomes(), vegetation(), pois());
        world.prewarm_spawn_area(&active_planet, 1);
        let mut session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        session.apply_probe(InteractionProbeResult { hit: None });
        assert!(session.target().is_none());
    }

    #[test]
    fn survival_session_tracks_all_five_survival_axes() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = GameWorld::new(registry.clone(), biomes(), vegetation(), pois());
        world.prewarm_spawn_area(&active_planet, 1);
        let session = InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            items(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        let stats = session.stats();
        assert_eq!(stats.health.value(), DEFAULT_SURVIVAL_VALUE);
        assert_eq!(stats.hunger.value(), DEFAULT_SURVIVAL_VALUE);
        assert_eq!(stats.oxygen.value(), DEFAULT_SURVIVAL_VALUE);
        assert_eq!(stats.body_temperature.value(), DEFAULT_SURVIVAL_VALUE);
        assert_eq!(stats.radiation.value(), 0);
    }

    #[test]
    fn furnace_loop_smelt_extract_and_unlocks_alchemist() {
        let registry = registry();
        let active_planet = registry.get_by_name("start").expect("start planet").clone();
        let mut world = GameWorld::new(registry.clone(), biomes(), vegetation(), pois());
        world.prewarm_spawn_area(&active_planet, 1);
        let item_registry = items();
        let furnace_item = item_id(&item_registry, "furnace_block");
        let ore_item = item_id(&item_registry, "iron_ore_block");
        let fuel_item = item_id(&item_registry, "coal_chunk");
        let iron_material = materials().id_of("iron").expect("iron material");
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            item_registry.clone(),
            materials(),
            machines(),
            recipes(),
            achievements(),
        );
        assert!(session
            .inventory
            .insert_stack(
                &item_registry,
                ItemStack {
                    item: furnace_item,
                    count: 1,
                    durability: None,
                },
            )
            .is_none());
        assert!(session
            .inventory
            .insert_stack(
                &item_registry,
                ItemStack {
                    item: ore_item,
                    count: 1,
                    durability: None,
                },
            )
            .is_none());
        assert!(session
            .inventory
            .insert_stack(
                &item_registry,
                ItemStack {
                    item: fuel_item,
                    count: 1,
                    durability: None,
                },
            )
            .is_none());
        let furnace_slot = session
            .inventory
            .slots()
            .iter()
            .position(|slot| slot.stack.map(|stack| stack.item) == Some(furnace_item))
            .expect("furnace slot");
        let ore_slot = session
            .inventory
            .slots()
            .iter()
            .position(|slot| slot.stack.map(|stack| stack.item) == Some(ore_item))
            .expect("ore slot");
        let fuel_slot = session
            .inventory
            .slots()
            .iter()
            .position(|slot| slot.stack.map(|stack| stack.item) == Some(fuel_item))
            .expect("fuel slot");
        session.quickbar[5] = furnace_slot;
        session.quickbar[6] = ore_slot;
        session.quickbar[7] = fuel_slot;
        session.quickbar[8] = 8;

        session.select_slot(5);
        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: WorldPos { x: 0, y: 7, z: 1 },
                place: WorldPos { x: 0, y: 8, z: 1 },
                face: Direction::PosY,
                material: active_planet.surface_material,
            }),
        });
        assert!(session.place_selected());
        assert_eq!(
            session.world().voxels().get_voxel(WorldPos { x: 0, y: 8, z: 1 }).material,
            6
        );

        session.apply_probe(InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit: WorldPos { x: 0, y: 8, z: 1 },
                place: WorldPos { x: 0, y: 9, z: 1 },
                face: Direction::PosY,
                material: 6,
            }),
        });
        session.select_slot(6);
        assert!(session.interact_target());
        session.select_slot(7);
        assert!(session.interact_target());

        for _ in 0..220 {
            session.tick_machines();
        }

        session.select_slot(8);
        assert!(session.interact_target());
        assert!(session.available_count(iron_material) > 0);
        assert!(
            session
                .progress()
                .is_unlocked(&cosmos_core::achievement::AchievementId::new("alchemist"))
        );
    }
}
