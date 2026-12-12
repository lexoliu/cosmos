//! Per-chunk simulation actor mailbox and workload accounting.

use flume::{Receiver, Sender};
use smallvec::SmallVec;
use tokio::sync::oneshot;

use cosmos_core::coord::{ChunkCoord, LocalPos};
use cosmos_core::voxel::MaterialId;
pub use cosmos_simulate::SimKind;
use cosmos_voxel::ChunkData;

use crate::Tick;

/// Messages dispatched to a [`ChunkActor`] mailbox.
#[derive(Debug)]
pub enum ChunkMessage {
    /// Activate fluid simulation on the chunk.
    FluidFlow,
    /// Activate thermal simulation on the chunk.
    HeatTransfer,
    /// Query a single voxel's material ID asynchronously.
    QueryVoxel {
        /// Local voxel position within the chunk.
        local_pos: LocalPos,
        /// Oneshot reply channel.
        respond_to: oneshot::Sender<MaterialId>,
    },
}

/// Summary of messages processed while draining a [`ChunkMailbox`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MailboxDrain {
    /// Total messages drained.
    pub drained_messages: usize,
    /// Newly activated simulation subsystems.
    pub activated_systems: usize,
    /// Fulfilled voxel read queries.
    pub fulfilled_queries: usize,
}

/// Asynchronous multi-producer mailbox backed by `flume`.
#[derive(Debug, Clone)]
pub struct ChunkMailbox {
    sender: Sender<ChunkMessage>,
    receiver: Receiver<ChunkMessage>,
}

impl Default for ChunkMailbox {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkMailbox {
    /// Creates an empty [`ChunkMailbox`].
    #[must_use]
    pub fn new() -> Self {
        let (sender, receiver) = flume::unbounded();
        Self { sender, receiver }
    }

    /// Clones a sender handle to this mailbox.
    #[must_use]
    pub fn sender(&self) -> Sender<ChunkMessage> {
        self.sender.clone()
    }

    /// Enqueues a [`ChunkMessage`].
    ///
    /// # Errors
    /// Returns a `flume::SendError` if the mailbox receiver has been dropped.
    pub fn push(&self, message: ChunkMessage) -> Result<(), flume::SendError<ChunkMessage>> {
        self.sender.send(message)
    }

    /// Returns the number of queued messages.
    #[must_use]
    pub fn len(&self) -> usize {
        self.receiver.len()
    }

    /// Returns `true` when no messages are queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.receiver.is_empty()
    }

    fn drain(&self) -> SmallVec<[ChunkMessage; 4]> {
        self.receiver.try_iter().collect()
    }
}

/// Owning wrapper around a single chunk's voxel data, active simulation systems, and mailbox.
#[derive(Debug)]
pub struct ChunkActor {
    coord: ChunkCoord,
    data: ChunkData,
    active_systems: SmallVec<[SimKind; 4]>,
    mailbox: ChunkMailbox,
    last_tick: Option<Tick>,
}

impl ChunkActor {
    /// Creates a new [`ChunkActor`] for `coord` owning `data`.
    #[must_use]
    pub fn new(coord: ChunkCoord, data: ChunkData) -> Self {
        Self {
            coord,
            data,
            active_systems: SmallVec::new(),
            mailbox: ChunkMailbox::default(),
            last_tick: None,
        }
    }

    /// Returns the chunk coordinate owned by this actor.
    #[must_use]
    pub const fn coord(&self) -> ChunkCoord {
        self.coord
    }

    /// Returns immutable access to the chunk's voxel data.
    #[must_use]
    pub const fn data(&self) -> &ChunkData {
        &self.data
    }

    /// Returns mutable access to the chunk's voxel data.
    #[must_use]
    pub const fn data_mut(&mut self) -> &mut ChunkData {
        &mut self.data
    }

    /// Returns the currently active simulation subsystems on this chunk.
    #[must_use]
    pub fn active_systems(&self) -> &[SimKind] {
        &self.active_systems
    }

    /// Returns `true` if the mailbox has queued messages.
    #[must_use]
    pub fn has_pending_messages(&self) -> bool {
        !self.mailbox.is_empty()
    }

    /// Returns the number of pending mailbox messages.
    #[must_use]
    pub fn mailbox_len(&self) -> usize {
        self.mailbox.len()
    }

    /// Estimates scheduling workload units for this actor.
    #[must_use]
    pub fn workload_units(&self) -> usize {
        self.active_systems.len().max(1) + self.mailbox.len()
    }

    /// Activates simulation subsystem `kind` if not already active.
    pub fn activate_system(&mut self, kind: SimKind) {
        if !self.active_systems.contains(&kind) {
            self.active_systems.push(kind);
        }
    }

    /// Deactivates simulation subsystem `kind` if active.
    pub fn deactivate_system(&mut self, kind: SimKind) {
        if let Some(index) = self
            .active_systems
            .iter()
            .position(|active| *active == kind)
        {
            self.active_systems.swap_remove(index);
        }
    }

    /// Returns a reference to the actor's [`ChunkMailbox`].
    #[must_use]
    pub const fn mailbox(&self) -> &ChunkMailbox {
        &self.mailbox
    }

    /// Enqueues a [`ChunkMessage`] on this actor's mailbox.
    ///
    /// # Errors
    /// Returns a `flume::SendError` if the mailbox receiver has been dropped.
    pub fn queue_message(
        &self,
        message: ChunkMessage,
    ) -> Result<(), flume::SendError<ChunkMessage>> {
        self.mailbox.push(message)
    }

    /// Drains all queued messages, activating systems and answering voxel queries.
    pub fn drain_mailbox(&mut self) -> MailboxDrain {
        let mut drain = MailboxDrain::default();
        for message in self.mailbox.drain() {
            drain.drained_messages += 1;
            match message {
                ChunkMessage::FluidFlow => {
                    let before = self.active_systems.len();
                    self.activate_system(SimKind::Fluid);
                    if self.active_systems.len() != before {
                        drain.activated_systems += 1;
                    }
                }
                ChunkMessage::HeatTransfer => {
                    let before = self.active_systems.len();
                    self.activate_system(SimKind::Thermal);
                    if self.active_systems.len() != before {
                        drain.activated_systems += 1;
                    }
                }
                ChunkMessage::QueryVoxel {
                    local_pos,
                    respond_to,
                } => {
                    let _ = respond_to.send(self.data.get(local_pos).material);
                    drain.fulfilled_queries += 1;
                }
            }
        }
        drain
    }

    /// Returns the last tick on which this actor executed, if any.
    #[must_use]
    pub const fn last_tick(&self) -> Option<Tick> {
        self.last_tick
    }

    /// Records that this actor ran on `tick`.
    pub const fn mark_tick(&mut self, tick: Tick) {
        self.last_tick = Some(tick);
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, LocalPos};
    use cosmos_core::voxel::Voxel;
    use cosmos_voxel::ChunkData;

    use super::{ChunkActor, ChunkMailbox, ChunkMessage};
    use crate::Tick;

    #[test]
    fn mailbox_uses_flume_queue() {
        let mailbox = ChunkMailbox::new();
        mailbox
            .push(ChunkMessage::FluidFlow)
            .expect("queue fluid flow");
        mailbox
            .push(ChunkMessage::HeatTransfer)
            .expect("queue heat transfer");
        assert_eq!(mailbox.len(), 2);
        assert!(!mailbox.is_empty());
    }

    #[test]
    fn actor_mailbox_activates_systems_and_answers_queries() {
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let mut chunk = ChunkData::new(coord);
        let local = LocalPos::new(1, 2, 3);
        let _ = chunk.set(
            local,
            Voxel {
                material: 9,
                ..Voxel::VACUUM
            },
        );
        let mut actor = ChunkActor::new(coord, chunk);
        let (tx, mut rx) = tokio::sync::oneshot::channel();
        actor
            .queue_message(ChunkMessage::HeatTransfer)
            .expect("queue heat transfer");
        actor
            .queue_message(ChunkMessage::QueryVoxel {
                local_pos: local,
                respond_to: tx,
            })
            .expect("queue voxel query");

        let drain = actor.drain_mailbox();
        assert_eq!(drain.drained_messages, 2);
        assert_eq!(drain.activated_systems, 1);
        assert_eq!(drain.fulfilled_queries, 1);
        assert!(
            actor
                .active_systems()
                .contains(&cosmos_simulate::SimKind::Thermal)
        );
        assert_eq!(rx.try_recv().expect("query response available"), 9);
    }

    #[test]
    fn actor_marks_last_tick() {
        let coord = ChunkCoord { x: 1, y: 0, z: 0 };
        let mut actor = ChunkActor::new(coord, ChunkData::new(coord));
        actor.mark_tick(Tick(9));
        assert_eq!(actor.last_tick(), Some(Tick(9)));
    }
}
