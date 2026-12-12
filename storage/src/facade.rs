use tokio::sync::mpsc;

use crate::record::{ChatRecord, ChunkRecord, ScriptRecord, WORLD_POS_KEY_LEN};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirtyChunk {
    pub record: ChunkRecord,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StorageCommand {
    WriteChunk(DirtyChunk),
    WriteEvent(Vec<u8>),
    WriteScript {
        key: [u8; WORLD_POS_KEY_LEN],
        record: ScriptRecord,
    },
    AppendChat(ChatRecord),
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

#[derive(Debug, Clone)]
pub struct StorageFacade {
    tx: mpsc::Sender<StorageCommand>,
}

impl StorageFacade {
    #[must_use]
    pub fn new(tx: mpsc::Sender<StorageCommand>) -> Self {
        Self { tx }
    }

    pub async fn enqueue_dirty_chunk(&self, record: ChunkRecord) -> Result<(), StorageQueueClosed> {
        self.send(StorageCommand::WriteChunk(DirtyChunk { record }))
            .await
    }

    pub async fn enqueue_event(&self, event: Vec<u8>) -> Result<(), StorageQueueClosed> {
        self.send(StorageCommand::WriteEvent(event)).await
    }

    pub async fn enqueue_script(
        &self,
        key: [u8; WORLD_POS_KEY_LEN],
        record: ScriptRecord,
    ) -> Result<(), StorageQueueClosed> {
        self.send(StorageCommand::WriteScript { key, record }).await
    }

    pub async fn append_chat(&self, record: ChatRecord) -> Result<(), StorageQueueClosed> {
        self.send(StorageCommand::AppendChat(record)).await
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
    use crate::record::{ChatRecord, ChunkRecord, ScriptRecord, WORLD_POS_KEY_LEN};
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
            compiled_cache: Some(b"cache".to_vec()),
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
            compiled_cache: None,
            disk_pages: Vec::new(),
            running: true,
        }
    }

    #[tokio::test]
    async fn enqueue_commands_reach_channel() {
        let (tx, mut rx) = mpsc::channel(5);
        let facade = StorageFacade::new(tx);

        facade
            .enqueue_event(vec![1, 2, 3])
            .await
            .expect("enqueue event");
        match rx.recv().await.expect("receive event") {
            StorageCommand::WriteEvent(bytes) => assert_eq!(bytes, vec![1, 2, 3]),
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
            timestamp_millis: 1,
            sender: "a".into(),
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

        tx.send(StorageCommand::WriteEvent(vec![7]))
            .await
            .expect("send command");
        assert_eq!(
            worker.recv().await,
            Some(StorageCommand::WriteEvent(vec![7]))
        );
    }
}
