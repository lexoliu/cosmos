use tokio::sync::mpsc;

use crate::record::{ChatRecord, ChunkRecord, ScriptRecord};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirtyChunk {
    pub record: ChunkRecord,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StorageCommand {
    WriteChunk(DirtyChunk),
    WriteEvent(Vec<u8>),
    WriteScript { key: [u8; 12], record: ScriptRecord },
    AppendChat(ChatRecord),
}

#[derive(Debug, Clone)]
pub struct StorageFacade {
    tx: mpsc::Sender<StorageCommand>,
}

impl StorageFacade {
    #[must_use]
    pub fn new(tx: mpsc::Sender<StorageCommand>) -> Self {
        Self { tx }
    }

    pub async fn enqueue_dirty_chunk(&self, record: ChunkRecord) -> Result<(), mpsc::error::SendError<StorageCommand>> {
        self.tx.send(StorageCommand::WriteChunk(DirtyChunk { record })).await
    }

    pub async fn enqueue_event(&self, event: Vec<u8>) -> Result<(), mpsc::error::SendError<StorageCommand>> {
        self.tx.send(StorageCommand::WriteEvent(event)).await
    }

    pub async fn enqueue_script(
        &self,
        key: [u8; 12],
        record: ScriptRecord,
    ) -> Result<(), mpsc::error::SendError<StorageCommand>> {
        self.tx.send(StorageCommand::WriteScript { key, record }).await
    }

    pub async fn append_chat(&self, record: ChatRecord) -> Result<(), mpsc::error::SendError<StorageCommand>> {
        self.tx.send(StorageCommand::AppendChat(record)).await
    }
}
