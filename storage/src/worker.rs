use tokio::sync::mpsc;

use crate::facade::StorageCommand;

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
}

impl StorageWorker {
    pub fn new(rx: mpsc::Receiver<StorageCommand>, policy: StorageBatchPolicy) -> Self {
        Self { rx, policy }
    }

    #[must_use]
    pub fn policy(&self) -> StorageBatchPolicy {
        self.policy
    }

    pub async fn recv(&mut self) -> Option<StorageCommand> {
        self.rx.recv().await
    }
}
