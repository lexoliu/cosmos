use smallvec::SmallVec;
use tokio::sync::oneshot;

use cosmos_core::coord::ChunkCoord;
use cosmos_voxel::ChunkData;

use crate::Tick;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimKind {
    Thermal,
    Fluid,
    Granular,
    Burning,
    Weather,
}

#[derive(Debug)]
pub enum ChunkMessage {
    FluidFlow,
    HeatTransfer,
    QueryVoxel {
        respond_to: oneshot::Sender<Option<u16>>,
    },
}

#[derive(Debug, Default)]
pub struct ChunkMailbox {
    pub queued_messages: Vec<ChunkMessage>,
}

#[derive(Debug)]
pub struct ChunkActor {
    pub coord: ChunkCoord,
    pub data: ChunkData,
    pub active_systems: SmallVec<[SimKind; 4]>,
    pub mailbox: ChunkMailbox,
    pub last_tick: Option<Tick>,
}

impl ChunkActor {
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
}
