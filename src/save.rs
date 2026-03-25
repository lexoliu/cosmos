use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Context;
use cosmos_net::ChunkDataPacket;
use cosmos_storage::{
    ChatRecord, ChunkRecord, CreatureRecord, DirtyChunk, MachineRecord, ScriptRecord,
    StorageDatabase,
};
use serde::{Deserialize, Serialize};

use crate::game_mode::GameMode;
use crate::ingame::InGameSession;
pub const LOCAL_PLAYER_ID: u64 = 1;
pub const CHAT_HISTORY_LIMIT: usize = 100_000;
pub const DEFAULT_SAVE_NAME: &str = "singleplayer";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveMeta {
    pub name: String,
    pub created: u64,
    pub last_played: u64,
    pub play_time_seconds: u64,
    pub world_seed: u64,
    pub game_mode: GameMode,
}

#[derive(Debug, Clone)]
pub struct ResumeSnapshot {
    pub player: cosmos_storage::PlayerRecord,
    pub chunks: Vec<ChunkRecord>,
    pub creatures: Vec<CreatureRecord>,
    pub machines: Vec<MachineRecord>,
    pub scripts: Vec<ScriptRecord>,
    pub chat: Vec<ChatRecord>,
}

#[must_use]
pub fn save_root_dir() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| panic!("local data directory is unavailable"))
        .join("cosmos")
        .join("saves")
}

#[must_use]
pub fn default_singleplayer_save_dir() -> PathBuf {
    save_root_dir().join(DEFAULT_SAVE_NAME)
}

#[must_use]
pub fn world_database_path(save_dir: &Path) -> PathBuf {
    save_dir.join("world.redb")
}

#[must_use]
pub fn save_meta_path(save_dir: &Path) -> PathBuf {
    save_dir.join("meta.toml")
}

#[must_use]
pub fn has_singleplayer_save(save_dir: &Path) -> bool {
    world_database_path(save_dir).exists()
}

pub fn save_singleplayer_session(
    save_dir: &Path,
    session: &InGameSession,
    elapsed: Duration,
) -> anyhow::Result<()> {
    std::fs::create_dir_all(save_dir)
        .with_context(|| format!("create save directory {}", save_dir.display()))?;
    let database_path = world_database_path(save_dir);
    let storage = StorageDatabase::open(&database_path)
        .with_context(|| format!("open save database {}", database_path.display()))?;
    let chunks = session
        .world()
        .voxels()
        .iter_chunks()
        .map(|(_, chunk)| {
            let packet = ChunkDataPacket::encode_chunk(chunk).expect("encode loaded chunk");
            DirtyChunk {
                record: ChunkRecord {
                    coord: packet.coord,
                    compressed_chunk: packet.compressed_bytes,
                },
            }
        })
        .collect::<Vec<_>>();
    storage.write_chunk_batch(&chunks)?;
    storage.write_player(LOCAL_PLAYER_ID, &session.snapshot_player_record())?;
    storage.replace_creatures(&session.snapshot_creature_records())?;
    storage.replace_machines(&session.snapshot_machine_records())?;
    storage.replace_scripts(&session.snapshot_script_records())?;
    storage.replace_chat_history(&snapshot_chat_records(session))?;
    let prior = load_save_meta(save_dir)?;
    let meta = SaveMeta::updated(
        prior.as_ref(),
        DEFAULT_SAVE_NAME,
        session.active_planet().seed,
        session.game_mode(),
        elapsed,
    );
    save_save_meta(save_dir, &meta)?;
    Ok(())
}

pub fn load_singleplayer_snapshot(save_dir: &Path) -> anyhow::Result<Option<ResumeSnapshot>> {
    if !has_singleplayer_save(save_dir) {
        return Ok(None);
    }
    let database_path = world_database_path(save_dir);
    let storage = StorageDatabase::open(&database_path)
        .with_context(|| format!("open save database {}", database_path.display()))?;
    let Some(player) = storage.load_player(LOCAL_PLAYER_ID)? else {
        return Ok(None);
    };
    Ok(Some(ResumeSnapshot {
        player,
        chunks: storage.load_chunks()?,
        creatures: storage.load_creatures()?,
        machines: storage.load_machines()?,
        scripts: storage
            .load_scripts()?
            .into_iter()
            .map(|(_, record)| record)
            .collect(),
        chat: storage.load_chat_history(CHAT_HISTORY_LIMIT)?,
    }))
}

impl ResumeSnapshot {
    pub fn restore_world(&self, world: &mut cosmos_planet::GameWorld) -> anyhow::Result<()> {
        for record in &self.chunks {
            let chunk = ChunkDataPacket {
                coord: record.coord,
                compressed_bytes: record.compressed_chunk.clone(),
            }
            .decode_chunk()
            .context("decode saved chunk")?;
            world.insert_generated_chunk(chunk);
        }
        Ok(())
    }

    pub fn restore_session(&self, session: &mut InGameSession) {
        session.restore_player_record(self.player.clone());
        session.restore_chat_records(&self.chat);
        session.restore_creature_records(&self.creatures);
        session.restore_machine_records(&self.machines);
        session.restore_script_records(&self.scripts);
    }
}

impl SaveMeta {
    #[must_use]
    pub fn updated(
        previous: Option<&Self>,
        name: &str,
        world_seed: u64,
        game_mode: GameMode,
        elapsed: Duration,
    ) -> Self {
        let now = unix_timestamp_now();
        let elapsed_seconds = elapsed.as_secs();
        let created = previous.map_or(now, |meta| meta.created);
        let play_time_seconds = previous.map_or(elapsed_seconds, |meta| {
            meta.play_time_seconds.saturating_add(elapsed_seconds)
        });
        Self {
            name: name.to_owned(),
            created,
            last_played: now,
            play_time_seconds,
            world_seed,
            game_mode,
        }
    }
}

pub fn load_save_meta(save_dir: &Path) -> anyhow::Result<Option<SaveMeta>> {
    let path = save_meta_path(save_dir);
    if !path.exists() {
        return Ok(None);
    }
    let source = std::fs::read_to_string(&path)
        .with_context(|| format!("read save metadata {}", path.display()))?;
    let meta = toml::from_str(&source)
        .with_context(|| format!("parse save metadata {}", path.display()))?;
    Ok(Some(meta))
}

pub fn save_save_meta(save_dir: &Path, meta: &SaveMeta) -> anyhow::Result<()> {
    std::fs::create_dir_all(save_dir)
        .with_context(|| format!("create save directory {}", save_dir.display()))?;
    let path = save_meta_path(save_dir);
    let source = toml::to_string_pretty(meta).context("serialize save metadata")?;
    std::fs::write(&path, source).with_context(|| format!("write save metadata {}", path.display()))
}

fn snapshot_chat_records(session: &InGameSession) -> Vec<ChatRecord> {
    session
        .chat()
        .history()
        .iter()
        .enumerate()
        .map(|(index, entry)| ChatRecord {
            timestamp_millis: u64::try_from(index).expect("chat history length overflowed u64"),
            sender: entry.sender.clone(),
            content: entry.content.clone(),
        })
        .collect()
}

fn unix_timestamp_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time is before unix epoch")
        .as_secs()
}

#[cfg(test)]
mod tests {
    use cosmos_script::compile_wasm_component;
    use tempfile::tempdir;

    use super::{
        DEFAULT_SAVE_NAME, load_save_meta, load_singleplayer_snapshot, save_meta_path,
        save_singleplayer_session, world_database_path,
    };
    use crate::game_mode::GameMode;
    use crate::ingame::InGameSession;
    use cosmos_compiled_assets as compiled_assets;
    use cosmos_core::direction::Direction;
    use cosmos_planet::GameWorld;

    #[test]
    fn singleplayer_save_round_trips_world_player_chat_and_creatures() {
        let dir = tempdir().expect("tempdir");
        let save_dir = dir.path().join("singleplayer");
        let planets = compiled_assets::planets();
        let biomes = compiled_assets::biomes();
        let vegetation = compiled_assets::vegetation();
        let pois = compiled_assets::pois();
        let items = compiled_assets::items();
        let materials = compiled_assets::materials();
        let machines = compiled_assets::machines();
        let recipes = compiled_assets::recipes();
        let achievements = compiled_assets::achievements();
        let creatures = compiled_assets::creatures();
        let behaviors = compiled_assets::behaviors();
        let active_planet = planets
            .get_by_name("start")
            .expect("missing start planet")
            .clone();
        let mut world = GameWorld::new(
            planets.clone(),
            biomes.clone(),
            vegetation.clone(),
            pois.clone(),
            creatures.clone(),
            behaviors.clone(),
        );
        world.prewarm_spawn_area(&active_planet, 1);
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items.clone(),
            materials.clone(),
            machines.clone(),
            recipes.clone(),
            achievements.clone(),
        );
        let moved = session.move_player(Direction::PosX) || session.move_player(Direction::NegX);
        assert!(moved, "player should be able to move before saving");
        session.open_chat();
        session.chat_mut().draft_mut().push_str("persistent hello");
        assert!(session.submit_chat("player-local"));
        let _ = session.tick_world();
        assert!(session.creature_count() > 0);

        save_singleplayer_session(&save_dir, &session, std::time::Duration::from_secs(5))
            .expect("save session");
        let snapshot = load_singleplayer_snapshot(&save_dir)
            .expect("load snapshot")
            .expect("saved snapshot");
        let meta = load_save_meta(&save_dir)
            .expect("load save meta")
            .expect("saved metadata");

        assert_eq!(snapshot.player.position, session.player_position());
        assert_eq!(snapshot.player.inventory, *session.inventory());
        assert_eq!(snapshot.player.achievements.unlocked.len(), 0);
        assert!(!snapshot.chunks.is_empty());
        assert_eq!(snapshot.chat.len(), 1);
        assert_eq!(snapshot.creatures.len(), session.creature_count());
        assert_eq!(meta.name, DEFAULT_SAVE_NAME);
        assert_eq!(meta.world_seed, active_planet.seed);
        assert_eq!(meta.game_mode, GameMode::Survival);
        assert_eq!(meta.play_time_seconds, 5);
        assert!(world_database_path(&save_dir).exists());
        assert!(save_meta_path(&save_dir).exists());

        let mut restored_world =
            GameWorld::new(planets, biomes, vegetation, pois, creatures, behaviors);
        restored_world.prewarm_spawn_area(&active_planet, 1);
        snapshot
            .restore_world(&mut restored_world)
            .expect("restore world");
        let mut restored = InGameSession::new(
            restored_world,
            active_planet,
            GameMode::Survival,
            items,
            materials,
            machines,
            recipes,
            achievements,
        );
        snapshot.restore_session(&mut restored);

        assert_eq!(restored.player_position(), session.player_position());
        assert_eq!(restored.inventory(), session.inventory());
        assert_eq!(restored.progress(), session.progress());
        assert_eq!(restored.chat().history(), session.chat().history());
        assert_eq!(restored.creature_count(), session.creature_count());
    }

    #[test]
    fn singleplayer_save_round_trips_running_python_script_state() {
        let dir = tempdir().expect("tempdir");
        let save_dir = dir.path().join("singleplayer");
        let planets = compiled_assets::planets();
        let biomes = compiled_assets::biomes();
        let vegetation = compiled_assets::vegetation();
        let pois = compiled_assets::pois();
        let items = compiled_assets::items();
        let materials = compiled_assets::materials();
        let machines = compiled_assets::machines();
        let recipes = compiled_assets::recipes();
        let achievements = compiled_assets::achievements();
        let creatures = compiled_assets::creatures();
        let behaviors = compiled_assets::behaviors();
        let active_planet = planets
            .get_by_name("start")
            .expect("missing start planet")
            .clone();
        let mut world = GameWorld::new(
            planets.clone(),
            biomes.clone(),
            vegetation.clone(),
            pois.clone(),
            creatures.clone(),
            behaviors.clone(),
        );
        world.prewarm_spawn_area(&active_planet, 1);
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items.clone(),
            materials.clone(),
            machines.clone(),
            recipes.clone(),
            achievements.clone(),
        );
        let processor_material = materials
            .id_of("processor_block")
            .expect("processor material");
        let processor_pos = cosmos_core::coord::WorldPos {
            x: session.player_position().x,
            y: session.player_position().y + 2,
            z: session.player_position().z,
        };
        let target_pos = cosmos_core::coord::WorldPos {
            x: processor_pos.x + 1,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let source =
            "def tick():\n    builder.place(1, 0, 0, 4)\n    display.print('save-restore-ok')\n";
        session.restore_script_records(&[cosmos_storage::ScriptRecord {
            id: 1,
            pos: processor_pos,
            chip: cosmos_core::script::ComputeChip::SiliconControl,
            editor_buffer: source.as_bytes().to_vec(),
            program: cosmos_core::script::ScriptProgram::Python(
                cosmos_core::script::PythonSource {
                    source_text: source.into(),
                },
            ),
            compiled_cache: None,
            disk_pages: Vec::new(),
            running: true,
        }]);
        assert_eq!(session.world().voxels().get_voxel(target_pos).material, 0);

        save_singleplayer_session(&save_dir, &session, std::time::Duration::from_secs(5))
            .expect("save session");
        let snapshot = load_singleplayer_snapshot(&save_dir)
            .expect("load snapshot")
            .expect("saved snapshot");
        assert_eq!(snapshot.scripts.len(), 1);
        assert_eq!(
            snapshot.scripts[0],
            cosmos_storage::ScriptRecord {
                id: 1,
                pos: processor_pos,
                chip: cosmos_core::script::ComputeChip::SiliconControl,
                editor_buffer: source.as_bytes().to_vec(),
                program: cosmos_core::script::ScriptProgram::Python(
                    cosmos_core::script::PythonSource {
                        source_text: source.into(),
                    },
                ),
                compiled_cache: None,
                disk_pages: Vec::new(),
                running: true,
            }
        );

        let mut restored_world =
            GameWorld::new(planets, biomes, vegetation, pois, creatures, behaviors);
        restored_world.prewarm_spawn_area(&active_planet, 1);
        snapshot
            .restore_world(&mut restored_world)
            .expect("restore world");
        let mut restored = InGameSession::new(
            restored_world,
            active_planet,
            GameMode::Survival,
            items,
            materials,
            machines,
            recipes,
            achievements,
        );
        restored.restore_script_records(&snapshot.scripts);

        assert_eq!(restored.snapshot_script_records(), snapshot.scripts);
        assert!(restored.tick_world());
        let packets = restored.drain_packets();
        assert!(packets.iter().any(|packet| {
            matches!(
                packet,
                cosmos_net::ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "save-restore-ok"
            )
        }));
        assert!(packets.iter().any(|packet| {
            matches!(
                packet,
                cosmos_net::ServerPacket::VoxelChange(cosmos_net::VoxelChange { pos, material })
                    if *pos == target_pos && *material == 4
            )
        }));
        assert_eq!(restored.world().voxels().get_voxel(target_pos).material, 4);
    }

    #[test]
    fn singleplayer_save_round_trips_python_script_disk_pages() {
        let dir = tempdir().expect("tempdir");
        let save_dir = dir.path().join("singleplayer");
        let planets = compiled_assets::planets();
        let biomes = compiled_assets::biomes();
        let vegetation = compiled_assets::vegetation();
        let pois = compiled_assets::pois();
        let items = compiled_assets::items();
        let materials = compiled_assets::materials();
        let machines = compiled_assets::machines();
        let recipes = compiled_assets::recipes();
        let achievements = compiled_assets::achievements();
        let creatures = compiled_assets::creatures();
        let behaviors = compiled_assets::behaviors();
        let active_planet = planets
            .get_by_name("start")
            .expect("missing start planet")
            .clone();
        let mut world = GameWorld::new(
            planets.clone(),
            biomes.clone(),
            vegetation.clone(),
            pois.clone(),
            creatures.clone(),
            behaviors.clone(),
        );
        world.prewarm_spawn_area(&active_planet, 1);
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items.clone(),
            materials.clone(),
            machines.clone(),
            recipes.clone(),
            achievements.clone(),
        );
        let processor_material = materials
            .id_of("processor_block")
            .expect("processor material");
        let processor_pos = cosmos_core::coord::WorldPos {
            x: session.player_position().x,
            y: session.player_position().y + 2,
            z: session.player_position().z,
        };
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let source = "def tick():\n    disk.write(9, b'ore')\n";
        session.restore_script_records(&[cosmos_storage::ScriptRecord {
            id: 4,
            pos: processor_pos,
            chip: cosmos_core::script::ComputeChip::SiliconControl,
            editor_buffer: source.as_bytes().to_vec(),
            program: cosmos_core::script::ScriptProgram::Python(
                cosmos_core::script::PythonSource {
                    source_text: source.into(),
                },
            ),
            compiled_cache: None,
            disk_pages: Vec::new(),
            running: true,
        }]);

        let _ = session.tick_world();
        save_singleplayer_session(&save_dir, &session, std::time::Duration::from_secs(5))
            .expect("save session");
        let snapshot = load_singleplayer_snapshot(&save_dir)
            .expect("load snapshot")
            .expect("saved snapshot");
        assert_eq!(snapshot.scripts.len(), 1);
        assert_eq!(
            snapshot.scripts[0].disk_pages,
            vec![cosmos_storage::ScriptDiskPageRecord {
                addr: 9,
                data: b"ore".to_vec(),
            }]
        );

        let mut restored_world =
            GameWorld::new(planets, biomes, vegetation, pois, creatures, behaviors);
        restored_world.prewarm_spawn_area(&active_planet, 1);
        snapshot
            .restore_world(&mut restored_world)
            .expect("restore world");
        let mut restored = InGameSession::new(
            restored_world,
            active_planet,
            GameMode::Survival,
            items,
            materials,
            machines,
            recipes,
            achievements,
        );
        restored.restore_script_records(&snapshot.scripts);

        assert_eq!(restored.snapshot_script_records(), snapshot.scripts);
    }

    #[test]
    fn singleplayer_save_round_trips_running_wasm_script_state() {
        let dir = tempdir().expect("tempdir");
        let save_dir = dir.path().join("singleplayer");
        let planets = compiled_assets::planets();
        let biomes = compiled_assets::biomes();
        let vegetation = compiled_assets::vegetation();
        let pois = compiled_assets::pois();
        let items = compiled_assets::items();
        let materials = compiled_assets::materials();
        let machines = compiled_assets::machines();
        let recipes = compiled_assets::recipes();
        let achievements = compiled_assets::achievements();
        let creatures = compiled_assets::creatures();
        let behaviors = compiled_assets::behaviors();
        let active_planet = planets
            .get_by_name("start")
            .expect("missing start planet")
            .clone();
        let mut world = GameWorld::new(
            planets.clone(),
            biomes.clone(),
            vegetation.clone(),
            pois.clone(),
            creatures.clone(),
            behaviors.clone(),
        );
        world.prewarm_spawn_area(&active_planet, 1);
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items.clone(),
            materials.clone(),
            machines.clone(),
            recipes.clone(),
            achievements.clone(),
        );
        let processor_material = materials
            .id_of("processor_block")
            .expect("processor material");
        let processor_pos = cosmos_core::coord::WorldPos {
            x: session.player_position().x,
            y: session.player_position().y + 2,
            z: session.player_position().z,
        };
        let target_pos = cosmos_core::coord::WorldPos {
            x: processor_pos.x + 1,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let editor_buffer = r#"(module
            (import "cosmos:processor/builder" "place" (func $builder_place (param i32 i32 i32 i32)))
            (import "cosmos:processor/display" "print" (func $display_print (param i32 i32)))
            (memory (export "memory") 1)
            (data (i32.const 0) "wasm-save-restore-ok")
            (func (export "cosmos:processor/guest#tick")
                i32.const 1
                i32.const 0
                i32.const 0
                i32.const 5
                call $builder_place
                i32.const 0
                i32.const 20
                call $display_print)
        )"#;
        let component_bytes =
            compile_wasm_component(editor_buffer).expect("compile test wasm component");
        session.restore_script_records(&[cosmos_storage::ScriptRecord {
            id: 2,
            pos: processor_pos,
            chip: cosmos_core::script::ComputeChip::CryoCompute,
            editor_buffer: editor_buffer.as_bytes().to_vec(),
            program: cosmos_core::script::ScriptProgram::Wasm(cosmos_core::script::WasmComponent {
                component_bytes: component_bytes.clone(),
            }),
            compiled_cache: None,
            disk_pages: Vec::new(),
            running: true,
        }]);
        assert_eq!(session.world().voxels().get_voxel(target_pos).material, 0);

        save_singleplayer_session(&save_dir, &session, std::time::Duration::from_secs(5))
            .expect("save session");
        let snapshot = load_singleplayer_snapshot(&save_dir)
            .expect("load snapshot")
            .expect("saved snapshot");
        assert_eq!(snapshot.scripts.len(), 1);
        assert_eq!(snapshot.scripts[0].id, 2);
        assert_eq!(snapshot.scripts[0].pos, processor_pos);
        assert_eq!(
            snapshot.scripts[0].chip,
            cosmos_core::script::ComputeChip::CryoCompute
        );
        assert_eq!(
            snapshot.scripts[0].editor_buffer,
            editor_buffer.as_bytes().to_vec()
        );
        assert_eq!(
            snapshot.scripts[0].program,
            cosmos_core::script::ScriptProgram::Wasm(cosmos_core::script::WasmComponent {
                component_bytes: component_bytes.clone(),
            })
        );
        assert!(snapshot.scripts[0].compiled_cache.is_some());
        assert!(snapshot.scripts[0].running);

        let mut restored_world =
            GameWorld::new(planets, biomes, vegetation, pois, creatures, behaviors);
        restored_world.prewarm_spawn_area(&active_planet, 1);
        snapshot
            .restore_world(&mut restored_world)
            .expect("restore world");
        let mut restored = InGameSession::new(
            restored_world,
            active_planet,
            GameMode::Survival,
            items,
            materials,
            machines,
            recipes,
            achievements,
        );
        restored.restore_script_records(&snapshot.scripts);

        assert_eq!(restored.snapshot_script_records(), snapshot.scripts);
        assert!(restored.tick_world());
        let packets = restored.drain_packets();
        assert!(packets.iter().any(|packet| {
            matches!(
                packet,
                cosmos_net::ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "wasm-save-restore-ok"
            )
        }));
        assert!(packets.iter().any(|packet| {
            matches!(
                packet,
                cosmos_net::ServerPacket::VoxelChange(cosmos_net::VoxelChange { pos, material })
                    if *pos == target_pos && *material == 5
            )
        }));
        assert_eq!(restored.world().voxels().get_voxel(target_pos).material, 5);
    }

    #[test]
    fn singleplayer_save_round_trips_machine_state() {
        let dir = tempdir().expect("tempdir");
        let save_dir = dir.path().join("singleplayer");
        let planets = compiled_assets::planets();
        let biomes = compiled_assets::biomes();
        let vegetation = compiled_assets::vegetation();
        let pois = compiled_assets::pois();
        let items = compiled_assets::items();
        let materials = compiled_assets::materials();
        let machines = compiled_assets::machines();
        let recipes = compiled_assets::recipes();
        let achievements = compiled_assets::achievements();
        let creatures = compiled_assets::creatures();
        let behaviors = compiled_assets::behaviors();
        let active_planet = planets
            .get_by_name("start")
            .expect("missing start planet")
            .clone();
        let mut world = GameWorld::new(
            planets.clone(),
            biomes.clone(),
            vegetation.clone(),
            pois.clone(),
            creatures.clone(),
            behaviors.clone(),
        );
        world.prewarm_spawn_area(&active_planet, 1);
        let mut session = InGameSession::new(
            world,
            active_planet.clone(),
            GameMode::Survival,
            items.clone(),
            materials.clone(),
            machines.clone(),
            recipes.clone(),
            achievements.clone(),
        );
        let processor_material = materials
            .id_of("processor_block")
            .expect("processor material");
        let furnace_material = materials.id_of("furnace").expect("furnace material");
        let processor_pos = cosmos_core::coord::WorldPos {
            x: session.player_position().x,
            y: session.player_position().y + 2,
            z: session.player_position().z,
        };
        let machine_pos = cosmos_core::coord::WorldPos {
            x: processor_pos.x + 1,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        let _ = session.world_mut().set_voxel_lazy(
            processor_pos,
            cosmos_core::voxel::Voxel {
                material: processor_material,
                temperature: 293,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        let _ = session.world_mut().set_voxel_lazy(
            machine_pos,
            cosmos_core::voxel::Voxel {
                material: furnace_material,
                temperature: 950,
                ..cosmos_core::voxel::Voxel::VACUUM
            },
        );
        session.restore_machine_records(&[cosmos_storage::MachineRecord {
            pos: machine_pos,
            material: furnace_material,
            recipe: Some(0),
            progress: 77,
            input_buffer: vec![cosmos_core::item::ItemStack {
                item: items.item_for_material(8).expect("iron ore item"),
                count: 1,
                durability: None,
            }],
            output_buffer: Vec::new(),
            powered: true,
            temperature: 950,
        }]);
        let source = "def tick():\n    display.print(machine.recipe(1, 0, 0))\n";
        session.restore_script_records(&[cosmos_storage::ScriptRecord {
            id: 3,
            pos: processor_pos,
            chip: cosmos_core::script::ComputeChip::SiliconControl,
            editor_buffer: source.as_bytes().to_vec(),
            program: cosmos_core::script::ScriptProgram::Python(
                cosmos_core::script::PythonSource {
                    source_text: source.into(),
                },
            ),
            compiled_cache: None,
            disk_pages: Vec::new(),
            running: true,
        }]);

        save_singleplayer_session(&save_dir, &session, std::time::Duration::from_secs(5))
            .expect("save session");
        let snapshot = load_singleplayer_snapshot(&save_dir)
            .expect("load snapshot")
            .expect("saved snapshot");
        assert_eq!(snapshot.machines.len(), 2);
        assert!(snapshot.machines.iter().any(|machine| {
            machine.pos == machine_pos
                && machine.recipe == Some(0)
                && machine.progress == 77
                && machine.temperature == 950
        }));

        let mut restored_world =
            GameWorld::new(planets, biomes, vegetation, pois, creatures, behaviors);
        restored_world.prewarm_spawn_area(&active_planet, 1);
        snapshot
            .restore_world(&mut restored_world)
            .expect("restore world");
        let mut restored = InGameSession::new(
            restored_world,
            active_planet,
            GameMode::Survival,
            items,
            materials,
            machines,
            recipes,
            achievements,
        );
        restored.restore_machine_records(&snapshot.machines);
        restored.restore_script_records(&snapshot.scripts);

        assert!(restored.tick_world());
        let packets = restored.drain_packets();
        assert!(packets.iter().any(|packet| {
            matches!(
                packet,
                cosmos_net::ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "iron_ingot"
            )
        }));
    }
}
