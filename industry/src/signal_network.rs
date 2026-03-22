use rustc_hash::FxHashMap;

use cosmos_core::coord::WorldPos;
use cosmos_core::signal::{SignalChannel, SignalStrength};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SignalVoxelState {
    pub channel: SignalChannel,
    pub strength: SignalStrength,
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct SignalNetworkState {
    pub voxels: FxHashMap<WorldPos, SignalVoxelState>,
}
