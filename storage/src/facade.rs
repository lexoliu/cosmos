use tokio::sync::{mpsc, oneshot};

use crate::record::{
    ChatRecord, ChunkRecord, PlayerPubkey, PlayerRecord, ScriptRecord, WORLD_POS_KEY_LEN,
    WorldEvent,
};

/// A dirty chunk snapshot queued for persistence in `CHUNK_TABLE`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirtyChunk {
    /// Compressed chunk bundle.
    pub record: ChunkRecord,
}

/// Combined chunk checkpoint and WAL event batch queued from the game thread.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PersistenceBatch {
    /// Authoritative simulation tick for this batch.
    pub world_tick: u64,
    /// Dirty chunks ready to be written to `CHUNK_TABLE`.
    pub dirty_chunks: Vec<DirtyChunk>,
    /// World events to append to `EVENT_TABLE`.
    pub events: Vec<WorldEvent>,
    /// Whether this batch commits a new chunk checkpoint and advances `META_WORLD_TICK`.
    pub is_checkpoint: bool,
}

/// Commands accepted by [`crate::worker::StorageWorker`].
#[derive(Debug)]
pub enum StorageCommand {
    /// Buffer a dirty chunk for batched RLE+zstd persistence.
    WriteChunk(DirtyChunk),
    /// Append a single WAL [`WorldEvent`] to `EVENT_TABLE`.
    WriteEvent(WorldEvent),
    /// Append a batch of WAL [`WorldEvent`]s to `EVENT_TABLE`.
    WriteEvents(Vec<WorldEvent>),
    /// Persist a combined chunk + WAL batch from the game thread.
    PersistenceBatch(PersistenceBatch),
    /// Atomically commit a chunk checkpoint at `world_tick` and truncate superseded WAL events.
    CommitCheckpoint {
        /// Authoritative tick of the checkpoint.
        world_tick: u64,
        /// Checkpointed chunks.
        chunks: Vec<DirtyChunk>,
    },
    /// Persist a programmable processor record by full 24-byte `WorldPos` key.
    WriteScript {
        /// Full world coordinate key.
        key: [u8; WORLD_POS_KEY_LEN],
        /// Script state.
        record: ScriptRecord,
    },
    /// Persist a player record by 32-byte Ed25519 public key.
    WritePlayer {
        /// Full 32-byte Ed25519 public key.
        pubkey: PlayerPubkey,
        /// Player state.
        record: Box<PlayerRecord>,
    },
    /// Append a chat message under the next monotonic `u64` sequence ID.
    AppendChat(ChatRecord),
    /// Flush all buffered commands (including pending dirty chunks) to `redb`.
    Flush(oneshot::Sender<Result<(), String>>),
    /// Flush pending WAL/metadata commands without flushing buffered dirty chunks.
    FlushWal(oneshot::Sender<Result<(), String>>),
}

/// The storage worker is no longer accepting commands.
///
/// `tokio`'s own send error hands the whole command back, which for a chunk
/// write means carrying a full `ChunkRecord` in the error path of every call —
/// large enough that clippy flags it, and useless to callers besides: once the
/// worker has stopped there is nowhere to put the command. The only fact worth
/// reporting is that the queue is closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the storage worker has stopped accepting commands")]
pub struct StorageQueueClosed;

/// Async bounded-channel handle used by the game thread and server tasks to talk to `StorageWorker`.
#[derive(Debug, Clone)]
pub struct StorageFacade {
    tx: mpsc::Sender<StorageCommand>,
}

impl StorageFacade {
    /// Wraps a command sender connected to a [`crate::worker::StorageWorker`].
    #[must_use]
    pub const fn new(tx: mpsc::Sender<StorageCommand>) -> Self {
        Self { tx }
    }

    /// Enqueues a dirty chunk snapshot for batched persistence.
    ///
    /// # Errors
    /// Returns [`StorageQueueClosed`] if the worker channel has closed.
    pub async fn enqueue_dirty_chunk(&self, record: ChunkRecord) -> Result<(), StorageQueueClosed> {
        self.send(StorageCommand::WriteChunk(DirtyChunk { record }))
            .await
    }

    /// Enqueues a single [`WorldEvent`] into the `EVENT_TABLE` write-ahead log.
    ///
    /// # Errors
    /// Returns [`StorageQueueClosed`] if the worker channel has closed.
    pub async fn enqueue_event(&self, event: WorldEvent) -> Result<(), StorageQueueClosed> {
        self.send(StorageCommand::WriteEvent(event)).await
    }

    /// Enqueues multiple [`WorldEvent`]s into the `EVENT_TABLE` write-ahead log.
    ///
    /// # Errors
    /// Returns [`StorageQueueClosed`] if the worker channel has closed.
    pub async fn enqueue_events(&self, events: Vec<WorldEvent>) -> Result<(), StorageQueueClosed> {
        self.send(StorageCommand::WriteEvents(events)).await
    }

    /// Enqueues a combined [`PersistenceBatch`] from the authoritative game thread.
    ///
    /// # Errors
    /// Returns [`StorageQueueClosed`] if the worker channel has closed.
    pub async fn enqueue_persistence_batch(
        &self,
        batch: PersistenceBatch,
    ) -> Result<(), StorageQueueClosed> {
        self.send(StorageCommand::PersistenceBatch(batch)).await
    }

    /// Enqueues an atomic chunk checkpoint at `world_tick`.
    ///
    /// # Errors
    /// Returns [`StorageQueueClosed`] if the worker channel has closed.
    pub async fn commit_checkpoint(
        &self,
        world_tick: u64,
        chunks: Vec<DirtyChunk>,
    ) -> Result<(), StorageQueueClosed> {
        self.send(StorageCommand::CommitCheckpoint { world_tick, chunks })
            .await
    }

    /// Enqueues a script block write.
    ///
    /// # Errors
    /// Returns [`StorageQueueClosed`] if the worker channel has closed.
    pub async fn enqueue_script(
        &self,
        key: [u8; WORLD_POS_KEY_LEN],
        record: ScriptRecord,
    ) -> Result<(), StorageQueueClosed> {
        self.send(StorageCommand::WriteScript { key, record }).await
    }

    /// Enqueues a player record write keyed by 32-byte Ed25519 public key.
    ///
    /// # Errors
    /// Returns [`StorageQueueClosed`] if the worker channel has closed.
    pub async fn enqueue_player(
        &self,
        pubkey: PlayerPubkey,
        record: PlayerRecord,
    ) -> Result<(), StorageQueueClosed> {
        self.send(StorageCommand::WritePlayer {
            pubkey,
            record: Box::new(record),
        })
        .await
    }

    /// Enqueues a chat record to be assigned the next monotonic sequence ID.
    ///
    /// # Errors
    /// Returns [`StorageQueueClosed`] if the worker channel has closed.
    pub async fn append_chat(&self, record: ChatRecord) -> Result<(), StorageQueueClosed> {
        self.send(StorageCommand::AppendChat(record)).await
    }

    /// Flushes all pending buffered commands and dirty chunks to disk and awaits completion.
    ///
    /// # Errors
    /// Returns [`StorageQueueClosed`] if the worker stopped before flushing.
    pub async fn flush(&self) -> Result<(), StorageQueueClosed> {
        let (ack_tx, ack_rx) = oneshot::channel();
        self.send(StorageCommand::Flush(ack_tx)).await?;
        match ack_rx.await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(_)) | Err(_) => Err(StorageQueueClosed),
        }
    }

    /// Flushes WAL/metadata commands without flushing buffered dirty chunks.
    ///
    /// # Errors
    /// Returns [`StorageQueueClosed`] if the worker stopped before flushing.
    pub async fn flush_wal(&self) -> Result<(), StorageQueueClosed> {
        let (ack_tx, ack_rx) = oneshot::channel();
        self.send(StorageCommand::FlushWal(ack_tx)).await?;
        match ack_rx.await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(_)) | Err(_) => Err(StorageQueueClosed),
        }
    }

    async fn send(&self, command: StorageCommand) -> Result<(), StorageQueueClosed> {
        self.tx.send(command).await.map_err(|_| StorageQueueClosed)
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::WorldPos;
    use cosmos_core::script::{ComputeChip, PythonSource, ScriptProgram, WasmComponent};
    use tempfile::tempdir;
    use tokio::sync::mpsc;

    use crate::facade::{StorageCommand, StorageFacade};
    use crate::record::{
        ChatRecord, ChunkRecord, PLAYER_PUBKEY_LEN, ScriptRecord, WORLD_POS_KEY_LEN, WorldEvent,
        WorldEventKind,
    };
    use crate::worker::{StorageBatchPolicy, StorageDatabase, StorageWorker};

    fn make_wasm_script_record() -> ScriptRecord {
        ScriptRecord {
            id: 9,
            pos: WorldPos { x: 1, y: 2, z: 3 },
            chip: ComputeChip::SiliconControl,
            editor_buffer: b"(module)".to_vec(),
            program: ScriptProgram::Wasm(WasmComponent {
                component_bytes: b"wasm".to_vec(),
            }),
            disk_pages: Vec::new(),
            running: false,
        }
    }

    fn make_python_script_record() -> ScriptRecord {
        let source = "def tick():\n    return 0\n";
        ScriptRecord {
            id: 11,
            pos: WorldPos { x: -5, y: 4, z: 19 },
            chip: ComputeChip::SiliconControl,
            editor_buffer: source.as_bytes().to_vec(),
            program: ScriptProgram::Python(PythonSource {
                source_text: source.into(),
            }),
            disk_pages: Vec::new(),
            running: true,
        }
    }

    #[tokio::test]
    async fn enqueue_commands_reach_channel() {
        let (tx, mut rx) = mpsc::channel(8);
        let facade = StorageFacade::new(tx);

        let event = WorldEvent {
            tick: 12,
            kind: WorldEventKind::TickAdvance { world_tick: 12 },
        };
        facade
            .enqueue_event(event.clone())
            .await
            .expect("enqueue event");
        match rx.recv().await.expect("receive event") {
            StorageCommand::WriteEvent(received) => assert_eq!(received, event),
            other => panic!("unexpected command: {other:?}"),
        }

        let chunk = ChunkRecord {
            coord: cosmos_core::coord::ChunkCoord { x: 0, y: 0, z: 0 },
            compressed_chunk: vec![9],
        };
        facade
            .enqueue_dirty_chunk(chunk.clone())
            .await
            .expect("enqueue chunk");
        match rx.recv().await.expect("receive chunk") {
            StorageCommand::WriteChunk(dirty) => assert_eq!(dirty.record, chunk),
            other => panic!("unexpected command: {other:?}"),
        }

        let script = make_wasm_script_record();
        facade
            .enqueue_script([0; WORLD_POS_KEY_LEN], script.clone())
            .await
            .expect("enqueue script");
        match rx.recv().await.expect("receive script") {
            StorageCommand::WriteScript { key, record } => {
                assert_eq!(key, [0; WORLD_POS_KEY_LEN]);
                assert_eq!(record, script);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let python_script = make_python_script_record();
        facade
            .enqueue_script([1; WORLD_POS_KEY_LEN], python_script.clone())
            .await
            .expect("enqueue python script");
        match rx.recv().await.expect("receive python script") {
            StorageCommand::WriteScript { key, record } => {
                assert_eq!(key, [1; WORLD_POS_KEY_LEN]);
                assert_eq!(record, python_script);
                assert!(matches!(
                    record.program,
                    ScriptProgram::Python(PythonSource { source_text })
                    if source_text == "def tick():\n    return 0\n"
                ));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let chat = ChatRecord {
            unix_ms: 1,
            sender_pubkey: [5u8; PLAYER_PUBKEY_LEN],
            sender_name: "a".into(),
            content: "b".into(),
        };
        facade.append_chat(chat.clone()).await.expect("append chat");
        match rx.recv().await.expect("receive chat") {
            StorageCommand::AppendChat(record) => assert_eq!(record, chat),
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[tokio::test]
    async fn worker_exposes_policy_and_receives_commands() {
        let (tx, rx) = mpsc::channel(1);
        let policy = StorageBatchPolicy::default();
        let dir = tempdir().expect("tempdir");
        let db = StorageDatabase::open(dir.path().join("storage.redb")).expect("open db");
        let mut worker = StorageWorker::new(rx, policy, db);
        assert_eq!(worker.policy(), policy);

        let event = WorldEvent {
            tick: 7,
            kind: WorldEventKind::ClearVoxel {
                pos: WorldPos { x: 1, y: 2, z: 3 },
            },
        };
        tx.send(StorageCommand::WriteEvent(event.clone()))
            .await
            .expect("send command");
        match worker.recv().await {
            Some(StorageCommand::WriteEvent(received)) => assert_eq!(received, event),
            other => panic!("unexpected command: {other:?}"),
        }
    }
}
