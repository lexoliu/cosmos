use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Context;
use redb::{Database, ReadableDatabase, TableDefinition};
use tokio::sync::mpsc;

use crate::facade::{DirtyChunk, StorageCommand};
use crate::record::{CHUNK_KEY_LEN, ChatRecord, ScriptRecord};

const CHUNK_TABLE: TableDefinition<[u8; CHUNK_KEY_LEN], &[u8]> = TableDefinition::new("chunk");
const SCRIPT_TABLE: TableDefinition<[u8; CHUNK_KEY_LEN], &[u8]> = TableDefinition::new("script");
const CHAT_TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("chat");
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
            let _ = write.open_table(CHAT_TABLE).context("open chat table")?;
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
        key: [u8; CHUNK_KEY_LEN],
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
    use tempfile::tempdir;
    use tokio::sync::mpsc;

    use crate::facade::StorageCommand;
    use crate::record::{ChatRecord, ChunkRecord, ScriptRecord, chunk_coord_key};
    use crate::worker::{StorageBatchPolicy, StorageDatabase, StorageWorker};

    #[tokio::test]
    async fn worker_persists_chunk_and_script_records() {
        let dir = tempdir().expect("tempdir");
        let db = StorageDatabase::open(dir.path().join("storage.redb")).expect("open db");
        let (tx, rx) = mpsc::channel(8);
        let mut worker = StorageWorker::new(rx, StorageBatchPolicy::default(), db);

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
            key: [0; crate::record::CHUNK_KEY_LEN],
            record: ScriptRecord {
                source_code: b"src".to_vec(),
                wasm_bytes: b"wasm".to_vec(),
            },
        })
        .await
        .expect("send script");
        worker.drain_once().await.expect("drain once");

        let stored = worker
            .database()
            .load_chunk(chunk_coord_key(chunk.coord))
            .expect("load chunk")
            .expect("stored chunk");
        assert_eq!(stored, chunk);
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
}
