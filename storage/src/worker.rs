use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Context;
use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
use tokio::sync::mpsc;

use crate::facade::{DirtyChunk, StorageCommand};
use crate::record::{
    CHUNK_KEY_LEN, ChatRecord, CreatureRecord, MachineRecord, PlayerRecord, ScriptRecord,
    WORLD_POS_KEY_LEN, world_pos_from_key, world_pos_key,
};

const CHUNK_TABLE: TableDefinition<[u8; CHUNK_KEY_LEN], &[u8]> = TableDefinition::new("chunk");
const SCRIPT_TABLE: TableDefinition<[u8; WORLD_POS_KEY_LEN], &[u8]> =
    TableDefinition::new("script");
const MACHINE_TABLE: TableDefinition<[u8; WORLD_POS_KEY_LEN], &[u8]> =
    TableDefinition::new("machine");
const CHAT_TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("chat");
const CREATURE_TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("creature");
const PLAYER_TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("player");
const PLACED_VOXEL_TABLE: TableDefinition<[u8; WORLD_POS_KEY_LEN], &[u8]> =
    TableDefinition::new("placed_voxel");
const EVENT_TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("event");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StorageBatchPolicy {
    pub max_dirty_chunks: usize,
    pub flush_interval_seconds: u64,
}

impl Default for StorageBatchPolicy {
    fn default() -> Self {
        Self {
            max_dirty_chunks: 100,
            flush_interval_seconds: 5,
        }
    }
}

#[derive(Debug)]
pub struct StorageWorker {
    rx: mpsc::Receiver<StorageCommand>,
    policy: StorageBatchPolicy,
    db: StorageDatabase,
    next_event_id: u64,
}

#[derive(Debug)]
pub struct StorageDatabase {
    path: PathBuf,
    db: Database,
}

impl StorageDatabase {
    pub fn open(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let db = Database::create(&path)
            .with_context(|| format!("open redb database at {}", path.display()))?;
        let write = db.begin_write().context("begin redb write")?;
        {
            let _ = write.open_table(CHUNK_TABLE).context("open chunk table")?;
            let _ = write
                .open_table(SCRIPT_TABLE)
                .context("open script table")?;
            let _ = write
                .open_table(MACHINE_TABLE)
                .context("open machine table")?;
            let _ = write.open_table(CHAT_TABLE).context("open chat table")?;
            let _ = write
                .open_table(CREATURE_TABLE)
                .context("open creature table")?;
            let _ = write
                .open_table(PLAYER_TABLE)
                .context("open player table")?;
            let _ = write
                .open_table(PLACED_VOXEL_TABLE)
                .context("open placed voxel table")?;
            let _ = write.open_table(EVENT_TABLE).context("open event table")?;
        }
        write.commit().context("commit redb schema init")?;
        Ok(Self { path, db })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn write_chunk_batch(&self, chunks: &[DirtyChunk]) -> anyhow::Result<()> {
        if chunks.is_empty() {
            return Ok(());
        }
        let write = self.db.begin_write().context("begin chunk write")?;
        {
            let mut table = write
                .open_table(CHUNK_TABLE)
                .context("open chunk table for write")?;
            for chunk in chunks {
                let key = crate::record::chunk_coord_key(chunk.record.coord);
                table
                    .insert(key, bitcode::encode(&chunk.record).as_slice())
                    .context("insert chunk record")?;
            }
        }
        write.commit().context("commit chunk batch")?;
        Ok(())
    }

    pub fn write_script(
        &self,
        key: [u8; WORLD_POS_KEY_LEN],
        record: &ScriptRecord,
    ) -> anyhow::Result<()> {
        let write = self.db.begin_write().context("begin script write")?;
        {
            let mut table = write
                .open_table(SCRIPT_TABLE)
                .context("open script table for write")?;
            table
                .insert(key, bitcode::encode(record).as_slice())
                .context("insert script record")?;
        }
        write.commit().context("commit script write")?;
        Ok(())
    }

    pub fn replace_scripts(&self, scripts: &[ScriptRecord]) -> anyhow::Result<()> {
        let write = self.db.begin_write().context("begin script batch write")?;
        {
            let mut table = write
                .open_table(SCRIPT_TABLE)
                .context("open script table for batch write")?;
            let mut existing = Vec::new();
            for entry in table.iter().context("iterate script table")? {
                let (key, _) = entry.context("read script entry")?;
                existing.push(key.value());
            }
            for key in existing {
                if scripts
                    .iter()
                    .any(|record| crate::record::world_pos_key(record.pos) == key)
                {
                    continue;
                }
                table.remove(key).context("remove stale script record")?;
            }
            for record in scripts {
                table
                    .insert(
                        crate::record::world_pos_key(record.pos),
                        bitcode::encode(record).as_slice(),
                    )
                    .context("insert script record")?;
            }
        }
        write.commit().context("commit script batch")?;
        Ok(())
    }

    pub fn replace_machines(&self, machines: &[MachineRecord]) -> anyhow::Result<()> {
        let write = self.db.begin_write().context("begin machine batch write")?;
        {
            let mut table = write
                .open_table(MACHINE_TABLE)
                .context("open machine table for batch write")?;
            let mut existing = Vec::new();
            for entry in table.iter().context("iterate machine table")? {
                let (key, _) = entry.context("read machine entry")?;
                existing.push(key.value());
            }
            for key in existing {
                if machines
                    .iter()
                    .any(|record| crate::record::world_pos_key(record.pos) == key)
                {
                    continue;
                }
                table.remove(key).context("remove stale machine record")?;
            }
            for record in machines {
                table
                    .insert(
                        crate::record::world_pos_key(record.pos),
                        bitcode::encode(record).as_slice(),
                    )
                    .context("insert machine record")?;
            }
        }
        write.commit().context("commit machine batch")?;
        Ok(())
    }

    pub fn append_chat(&self, timestamp_millis: u64, record: &ChatRecord) -> anyhow::Result<()> {
        let write = self.db.begin_write().context("begin chat write")?;
        {
            let mut table = write
                .open_table(CHAT_TABLE)
                .context("open chat table for write")?;
            table
                .insert(timestamp_millis, bitcode::encode(record).as_slice())
                .context("insert chat record")?;
        }
        write.commit().context("commit chat write")?;
        Ok(())
    }

    pub fn append_event(&self, event_id: u64, bytes: &[u8]) -> anyhow::Result<()> {
        let write = self.db.begin_write().context("begin event write")?;
        {
            let mut table = write
                .open_table(EVENT_TABLE)
                .context("open event table for write")?;
            table.insert(event_id, bytes).context("insert event")?;
        }
        write.commit().context("commit event write")?;
        Ok(())
    }

    pub fn replace_creatures(&self, creatures: &[CreatureRecord]) -> anyhow::Result<()> {
        let write = self.db.begin_write().context("begin creature write")?;
        {
            let mut table = write
                .open_table(CREATURE_TABLE)
                .context("open creature table for write")?;
            let mut existing = Vec::new();
            for entry in table.iter().context("iterate creature table")? {
                let (key, _) = entry.context("read creature entry")?;
                existing.push(key.value());
            }
            for id in existing {
                if creatures.iter().any(|creature| creature.id == id) {
                    continue;
                }
                table.remove(id).context("remove stale creature record")?;
            }
            for creature in creatures {
                table
                    .insert(creature.id, bitcode::encode(creature).as_slice())
                    .context("insert creature record")?;
            }
        }
        write.commit().context("commit creature batch")?;
        Ok(())
    }

    pub fn write_player(&self, player_id: u64, record: &PlayerRecord) -> anyhow::Result<()> {
        let write = self.db.begin_write().context("begin player write")?;
        {
            let mut table = write
                .open_table(PLAYER_TABLE)
                .context("open player table for write")?;
            table
                .insert(player_id, bitcode::encode(record).as_slice())
                .context("insert player record")?;
        }
        write.commit().context("commit player write")?;
        Ok(())
    }

    pub fn replace_placed_voxels(
        &self,
        positions: &[cosmos_core::coord::WorldPos],
    ) -> anyhow::Result<()> {
        let write = self.db.begin_write().context("begin placed voxel write")?;
        {
            let mut table = write
                .open_table(PLACED_VOXEL_TABLE)
                .context("open placed voxel table for write")?;
            let mut existing = Vec::new();
            for entry in table.iter().context("iterate placed voxel table")? {
                let (key, _) = entry.context("read placed voxel entry")?;
                existing.push(key.value());
            }
            for key in existing {
                if positions.iter().any(|&pos| world_pos_key(pos) == key) {
                    continue;
                }
                table
                    .remove(key)
                    .context("remove stale placed voxel record")?;
            }
            for &pos in positions {
                table
                    .insert(world_pos_key(pos), [1u8].as_slice())
                    .context("insert placed voxel record")?;
            }
        }
        write.commit().context("commit placed voxel write")?;
        Ok(())
    }

    pub fn load_chunk(
        &self,
        key: [u8; CHUNK_KEY_LEN],
    ) -> anyhow::Result<Option<crate::record::ChunkRecord>> {
        let read = self.db.begin_read().context("begin chunk read")?;
        let table = read
            .open_table(CHUNK_TABLE)
            .context("open chunk table for read")?;
        let Some(value) = table.get(key).context("read chunk value")? else {
            return Ok(None);
        };
        let bytes = value.value();
        Ok(Some(
            bitcode::decode::<crate::record::ChunkRecord>(bytes).context("decode chunk record")?,
        ))
    }

    pub fn load_chunks(&self) -> anyhow::Result<Vec<crate::record::ChunkRecord>> {
        let read = self.db.begin_read().context("begin chunk scan")?;
        let table = read
            .open_table(CHUNK_TABLE)
            .context("open chunk table for scan")?;
        let mut records = Vec::new();
        for entry in table.iter().context("iterate chunk table")? {
            let (_, value) = entry.context("read chunk entry")?;
            records.push(
                bitcode::decode::<crate::record::ChunkRecord>(value.value())
                    .context("decode chunk record")?,
            );
        }
        Ok(records)
    }

    pub fn load_creatures(&self) -> anyhow::Result<Vec<CreatureRecord>> {
        let read = self.db.begin_read().context("begin creature read")?;
        let table = read
            .open_table(CREATURE_TABLE)
            .context("open creature table for read")?;
        let mut creatures = Vec::new();
        for entry in table.iter().context("iterate creature table")? {
            let (_, value) = entry.context("read creature entry")?;
            creatures.push(
                bitcode::decode::<CreatureRecord>(value.value())
                    .context("decode creature record")?,
            );
        }
        Ok(creatures)
    }

    pub fn load_scripts(
        &self,
    ) -> anyhow::Result<Vec<([u8; WORLD_POS_KEY_LEN], crate::record::ScriptRecord)>> {
        let read = self.db.begin_read().context("begin script read")?;
        let table = read
            .open_table(SCRIPT_TABLE)
            .context("open script table for read")?;
        let mut scripts = Vec::new();
        for entry in table.iter().context("iterate script table")? {
            let (key, value) = entry.context("read script entry")?;
            scripts.push((
                key.value(),
                bitcode::decode::<crate::record::ScriptRecord>(value.value())
                    .context("decode script record")?,
            ));
        }
        Ok(scripts)
    }

    pub fn load_machines(&self) -> anyhow::Result<Vec<MachineRecord>> {
        let read = self.db.begin_read().context("begin machine read")?;
        let table = read
            .open_table(MACHINE_TABLE)
            .context("open machine table for read")?;
        let mut machines = Vec::new();
        for entry in table.iter().context("iterate machine table")? {
            let (_, value) = entry.context("read machine entry")?;
            machines.push(
                bitcode::decode::<MachineRecord>(value.value()).context("decode machine record")?,
            );
        }
        Ok(machines)
    }

    pub fn load_chat_history(&self, limit: usize) -> anyhow::Result<Vec<ChatRecord>> {
        let read = self.db.begin_read().context("begin chat read")?;
        let table = read
            .open_table(CHAT_TABLE)
            .context("open chat table for read")?;
        let mut history = Vec::new();
        for entry in table.iter().context("iterate chat table")? {
            let (_, value) = entry.context("read chat entry")?;
            history
                .push(bitcode::decode::<ChatRecord>(value.value()).context("decode chat record")?);
        }
        if history.len() > limit {
            let drain = history.len() - limit;
            history.drain(0..drain);
        }
        Ok(history)
    }

    pub fn replace_chat_history(&self, history: &[ChatRecord]) -> anyhow::Result<()> {
        let write = self.db.begin_write().context("begin chat rewrite")?;
        {
            let mut table = write
                .open_table(CHAT_TABLE)
                .context("open chat table for rewrite")?;
            let mut existing = Vec::new();
            for entry in table.iter().context("iterate chat table for rewrite")? {
                let (key, _) = entry.context("read chat entry for rewrite")?;
                existing.push(key.value());
            }
            for key in existing {
                table.remove(key).context("remove stale chat record")?;
            }
            for record in history {
                table
                    .insert(record.timestamp_millis, bitcode::encode(record).as_slice())
                    .context("insert rewritten chat record")?;
            }
        }
        write.commit().context("commit chat rewrite")?;
        Ok(())
    }

    pub fn load_player(&self, player_id: u64) -> anyhow::Result<Option<PlayerRecord>> {
        let read = self.db.begin_read().context("begin player read")?;
        let table = read
            .open_table(PLAYER_TABLE)
            .context("open player table for read")?;
        let Some(value) = table.get(player_id).context("read player value")? else {
            return Ok(None);
        };
        Ok(Some(
            bitcode::decode::<PlayerRecord>(value.value()).context("decode player record")?,
        ))
    }

    pub fn load_placed_voxels(&self) -> anyhow::Result<Vec<cosmos_core::coord::WorldPos>> {
        let read = self.db.begin_read().context("begin placed voxel read")?;
        let table = read
            .open_table(PLACED_VOXEL_TABLE)
            .context("open placed voxel table for read")?;
        let mut positions = Vec::new();
        for entry in table.iter().context("iterate placed voxel table")? {
            let (key, _) = entry.context("read placed voxel entry")?;
            positions.push(world_pos_from_key(key.value()));
        }
        Ok(positions)
    }
}

impl StorageWorker {
    pub fn new(
        rx: mpsc::Receiver<StorageCommand>,
        policy: StorageBatchPolicy,
        db: StorageDatabase,
    ) -> Self {
        Self {
            rx,
            policy,
            db,
            next_event_id: 0,
        }
    }

    #[must_use]
    pub fn policy(&self) -> StorageBatchPolicy {
        self.policy
    }

    #[must_use]
    pub fn database(&self) -> &StorageDatabase {
        &self.db
    }

    pub async fn recv(&mut self) -> Option<StorageCommand> {
        self.rx.recv().await
    }

    pub async fn drain_once(&mut self) -> anyhow::Result<usize> {
        let mut chunk_batch = Vec::new();
        let mut processed = 0usize;
        let timeout = Duration::from_secs(self.policy.flush_interval_seconds.max(1));

        while chunk_batch.len() < self.policy.max_dirty_chunks {
            let command = if chunk_batch.is_empty() {
                match tokio::time::timeout(timeout, self.rx.recv()).await {
                    Ok(command) => command,
                    Err(_) => break,
                }
            } else {
                self.rx.try_recv().ok()
            };

            let Some(command) = command else {
                break;
            };
            match command {
                StorageCommand::WriteChunk(chunk) => chunk_batch.push(chunk),
                StorageCommand::WriteScript { key, record } => {
                    self.db.write_script(key, &record)?;
                    processed += 1;
                }
                StorageCommand::AppendChat(record) => {
                    self.db.append_chat(record.timestamp_millis, &record)?;
                    processed += 1;
                }
                StorageCommand::WriteEvent(bytes) => {
                    self.db.append_event(self.next_event_id, &bytes)?;
                    self.next_event_id += 1;
                    processed += 1;
                }
            }
        }

        if !chunk_batch.is_empty() {
            self.db.write_chunk_batch(&chunk_batch)?;
            processed += chunk_batch.len();
        }

        Ok(processed)
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::WorldPos;
    use cosmos_core::item::ItemStack;
    use cosmos_core::script::{ComputeChip, PythonSource, ScriptProgram, WasmComponent};
    use tempfile::tempdir;
    use tokio::sync::mpsc;

    use crate::facade::StorageCommand;
    use crate::record::{
        ChatRecord, ChunkRecord, CreatureNeedsRecord, CreatureRecord, MachineRecord,
        PlayerAchievementRecord, PlayerRecord, PlayerStatsRecord, ScriptRecord, chunk_coord_key,
    };
    use crate::worker::{StorageBatchPolicy, StorageDatabase, StorageWorker};

    fn make_wasm_script_record() -> ScriptRecord {
        ScriptRecord {
            id: 7,
            pos: WorldPos { x: 1, y: 2, z: 3 },
            chip: ComputeChip::StoneLogic,
            editor_buffer: b"(module)".to_vec(),
            program: ScriptProgram::Wasm(WasmComponent {
                component_bytes: b"wasm".to_vec(),
            }),
            compiled_cache: None,
            disk_pages: Vec::new(),
            running: false,
        }
    }

    fn make_python_script_record() -> ScriptRecord {
        let source = "def tick():\n    return 1\n";
        ScriptRecord {
            id: 8,
            pos: WorldPos { x: -8, y: 6, z: 4 },
            chip: ComputeChip::SiliconControl,
            editor_buffer: source.as_bytes().to_vec(),
            program: ScriptProgram::Python(PythonSource {
                source_text: source.into(),
            }),
            compiled_cache: None,
            disk_pages: Vec::new(),
            running: true,
        }
    }

    fn make_machine_record() -> MachineRecord {
        MachineRecord {
            pos: WorldPos { x: 3, y: -2, z: 9 },
            material: 6,
            recipe: Some(1),
            progress: 99,
            input_buffer: vec![ItemStack {
                item: 8,
                count: 1,
                durability: None,
            }],
            output_buffer: vec![ItemStack {
                item: 3,
                count: 2,
                durability: None,
            }],
            powered: true,
            temperature: 901,
        }
    }

    #[tokio::test]
    async fn worker_persists_chunk_and_script_records() {
        let dir = tempdir().expect("tempdir");
        let db = StorageDatabase::open(dir.path().join("storage.redb")).expect("open db");
        let (tx, rx) = mpsc::channel(8);
        let mut worker = StorageWorker::new(rx, StorageBatchPolicy::default(), db);
        let wasm_script = make_wasm_script_record();
        let python_script = make_python_script_record();

        let chunk = ChunkRecord {
            coord: cosmos_core::coord::ChunkCoord { x: 0, y: 0, z: 0 },
            compressed_chunk: vec![1, 2, 3],
        };
        tx.send(StorageCommand::WriteChunk(crate::facade::DirtyChunk {
            record: chunk.clone(),
        }))
        .await
        .expect("send chunk");
        tx.send(StorageCommand::WriteScript {
            key: [0; crate::record::WORLD_POS_KEY_LEN],
            record: wasm_script.clone(),
        })
        .await
        .expect("send wasm script");
        tx.send(StorageCommand::WriteScript {
            key: [1; crate::record::WORLD_POS_KEY_LEN],
            record: python_script.clone(),
        })
        .await
        .expect("send python script");
        worker.drain_once().await.expect("drain once");

        let stored = worker
            .database()
            .load_chunk(chunk_coord_key(chunk.coord))
            .expect("load chunk")
            .expect("stored chunk");
        assert_eq!(stored, chunk);
        let scripts = worker.database().load_scripts().expect("load scripts");
        assert_eq!(scripts.len(), 2);
        assert_eq!(
            scripts,
            vec![
                ([0; crate::record::WORLD_POS_KEY_LEN], wasm_script),
                ([1; crate::record::WORLD_POS_KEY_LEN], python_script),
            ]
        );
    }

    #[tokio::test]
    async fn worker_exposes_policy_and_receives_commands() {
        let dir = tempdir().expect("tempdir");
        let db = StorageDatabase::open(dir.path().join("storage.redb")).expect("open db");
        let (tx, rx) = mpsc::channel(1);
        let policy = StorageBatchPolicy::default();
        let mut worker = StorageWorker::new(rx, policy, db);
        assert_eq!(worker.policy(), policy);

        tx.send(StorageCommand::AppendChat(ChatRecord {
            timestamp_millis: 7,
            sender: "a".into(),
            content: "b".into(),
        }))
        .await
        .expect("send command");
        assert!(matches!(
            worker.recv().await,
            Some(StorageCommand::AppendChat(_))
        ));
    }

    #[test]
    fn database_round_trips_creature_snapshots() {
        let dir = tempdir().expect("tempdir");
        let db = StorageDatabase::open(dir.path().join("storage.redb")).expect("open db");
        let creatures = vec![CreatureRecord {
            id: 5,
            species_name: "wolf".into(),
            pose: cosmos_core::actor::ActorPose {
                position: cosmos_core::coord::WorldPos { x: 1, y: 2, z: 3 },
                facing: cosmos_core::direction::Direction::PosX,
                eye_height: 1.0,
            },
            profile: cosmos_core::actor::ActorProfile {
                movement: cosmos_core::actor::MovementProfile {
                    speed: 4.0,
                    can_translate: true,
                    can_step_over_solids: true,
                },
                sensors: cosmos_core::actor::SensorProfile {
                    sight_range: 16.0,
                    interaction_range: 2.0,
                },
            },
            material: 7,
            home: cosmos_core::coord::WorldPos { x: 1, y: 2, z: 3 },
            health: 18.0,
            needs: CreatureNeedsRecord {
                hunger_milli: 250,
                thirst_milli: 125,
                fear_milli: 50,
                fatigue_milli: 375,
            },
            patrol_index: 4,
            variation: cosmos_core::creature::BodyVariation {
                color_jitter: 0.2,
                size_scale: [0.9, 1.1],
            },
        }];

        db.replace_creatures(&creatures).expect("write creatures");
        let loaded = db.load_creatures().expect("load creatures");

        assert_eq!(loaded, creatures);
    }

    #[test]
    fn database_loads_recent_chat_history_in_order() {
        let dir = tempdir().expect("tempdir");
        let db = StorageDatabase::open(dir.path().join("storage.redb")).expect("open db");
        for index in 0..3_u64 {
            db.append_chat(
                index,
                &ChatRecord {
                    timestamp_millis: index,
                    sender: format!("player-{index}"),
                    content: format!("message-{index}"),
                },
            )
            .expect("append chat");
        }

        let history = db.load_chat_history(2).expect("load chat history");

        assert_eq!(history.len(), 2);
        assert_eq!(history[0].content, "message-1");
        assert_eq!(history[1].content, "message-2");
    }

    #[test]
    fn database_round_trips_player_records() {
        let dir = tempdir().expect("tempdir");
        let db = StorageDatabase::open(dir.path().join("storage.redb")).expect("open db");
        let record = PlayerRecord {
            position: cosmos_core::coord::WorldPos { x: 4, y: 5, z: 6 },
            inventory: cosmos_core::item::Inventory::new(27),
            selected_slot: 2,
            stats: PlayerStatsRecord {
                health: 95,
                hunger: 70,
                oxygen: 88,
                body_temperature: 63,
                radiation: 9,
            },
            body: crate::record::PlayerBodyRecord::uniform(
                crate::record::PlayerBodyPartRecord::new(100, 0),
            ),
            achievements: PlayerAchievementRecord {
                unlocked: vec![cosmos_core::achievement::AchievementId::new("lumberjack")],
                progress: vec![(
                    cosmos_core::achievement::AchievementId::new("lumberjack"),
                    1,
                )],
            },
        };

        db.write_player(7, &record).expect("write player");
        let loaded = db
            .load_player(7)
            .expect("load player")
            .expect("stored player");

        assert_eq!(loaded, record);
    }

    #[test]
    fn database_round_trips_machine_records() {
        let dir = tempdir().expect("tempdir");
        let db = StorageDatabase::open(dir.path().join("storage.redb")).expect("open db");
        let machines = vec![make_machine_record()];

        db.replace_machines(&machines).expect("write machines");
        let loaded = db.load_machines().expect("load machines");

        assert_eq!(loaded, machines);
    }

    #[test]
    fn database_round_trips_placed_voxels() {
        let dir = tempdir().expect("tempdir");
        let db = StorageDatabase::open(dir.path().join("storage.redb")).expect("open db");
        let positions = vec![
            WorldPos { x: 4, y: 5, z: 6 },
            WorldPos { x: -3, y: 9, z: 1 },
        ];

        db.replace_placed_voxels(&positions)
            .expect("write placed voxels");
        let mut loaded = db.load_placed_voxels().expect("load placed voxels");
        loaded.sort_unstable_by_key(|pos| (pos.x, pos.y, pos.z));
        let mut expected = positions;
        expected.sort_unstable_by_key(|pos| (pos.x, pos.y, pos.z));

        assert_eq!(loaded, expected);
    }
}
