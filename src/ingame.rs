use std::collections::VecDeque;

use cosmos_core::achievement::AchievementId;
use cosmos_core::achievement::{AchievementRegistry, PlayerAchievements};
use cosmos_core::coord::WorldPos;
use cosmos_core::direction::Direction;
use cosmos_core::item::ItemStack;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::MaterialId;
use cosmos_net::ServerPacket;
use cosmos_planet::{
    GameWorld, PlanetDef, extract_stack, gather_event_for_material, insert_stack,
    place_voxel_for_player, remove_voxel_for_player, starter_inventory, starter_quickbar,
};

use crate::game_mode::GameMode;
use crate::interaction::{
    AchievementToastViewModel, ChatCommand, ChatEntry, ChatMessageKind, ChatState,
};

pub const QUICKBAR_SIZE: usize = 9;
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
    materials: MaterialRegistry,
    achievements: AchievementRegistry,
    progress: PlayerAchievements,
    quickbar: [MaterialId; QUICKBAR_SIZE],
    quickbar_index: usize,
    inventory: Vec<ItemStack>,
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
        materials: MaterialRegistry,
        achievements: AchievementRegistry,
    ) -> Self {
        let quickbar = starter_quickbar(&materials, &active_planet);
        let inventory = starter_inventory(&materials, &active_planet);
        Self {
            world,
            active_planet,
            game_mode,
            materials,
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
    pub fn quickbar(&self) -> &[MaterialId; QUICKBAR_SIZE] {
        &self.quickbar
    }

    #[must_use]
    pub fn selected_slot(&self) -> usize {
        self.quickbar_index
    }

    #[must_use]
    pub fn selected_material(&self) -> MaterialId {
        self.quickbar[self.quickbar_index]
    }

    #[must_use]
    pub fn inventory(&self) -> &[ItemStack] {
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
        self.inventory
            .iter()
            .find(|stack| stack.material == material)
            .map(|stack| stack.count)
            .unwrap_or(0)
    }

    pub fn break_target(&mut self) -> bool {
        let Some(target) = self.target else {
            return false;
        };
        let Some(material) = remove_voxel_for_player(&mut self.world, target.hit) else {
            return false;
        };
        insert_stack(&mut self.inventory, ItemStack { material, count: 1 });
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
        if material == 0 || extract_stack(&mut self.inventory, material, 1) == 0 {
            return false;
        }
        let built_shelter =
            place_voxel_for_player(&mut self.world, &self.materials, target.place, material);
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
    use cosmos_core::material::MaterialRegistry;
    use cosmos_core::poi::PoiRegistry;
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
            materials(),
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
            materials(),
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
            materials(),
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
            materials(),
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
            materials(),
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
            materials(),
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
            materials(),
            achievements(),
        );
        let stats = session.stats();
        assert_eq!(stats.health.value(), DEFAULT_SURVIVAL_VALUE);
        assert_eq!(stats.hunger.value(), DEFAULT_SURVIVAL_VALUE);
        assert_eq!(stats.oxygen.value(), DEFAULT_SURVIVAL_VALUE);
        assert_eq!(stats.body_temperature.value(), DEFAULT_SURVIVAL_VALUE);
        assert_eq!(stats.radiation.value(), 0);
    }
}
