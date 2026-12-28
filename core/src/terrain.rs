//! Sparse voxel shapes and SI motion shared by physics, storage and replication.

use std::sync::Arc;

use bitcode::{Decode, Encode};
use serde::{Deserialize, Serialize};

use crate::coord::WorldPos;
use crate::voxel::Voxel;

/// A cell and the state which moves with it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct TerrainCell {
    /// Local to the shape in flight, absolute for a terrain edit.
    pub pos: WorldPos,
    /// Complete solid, fluid, pressure and temperature state.
    pub voxel: Voxel,
    /// Sub-quantum heat stored by the phase solver, in joules.
    pub latent_heat_j: f32,
    /// Whether this cell may be harvested in adventure mode.
    pub placed: bool,
}

/// Endpoints of one fixed world tick, shared by all cells in a rigid fragment.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct FallingPose {
    /// Stable identifier within this world.
    pub id: u64,
    /// Previous tick's translation in metres.
    pub previous_position_m: [f64; 3],
    /// Current world translation of the local grid origin in metres.
    pub position_m: [f64; 3],
    /// Linear velocity in metres per second.
    pub velocity_m_s: [f64; 3],
}

/// An indivisible moving group. A grain is a group of one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct FallingBody {
    /// Grid origin at detachment. Its vacated volume receives displaced fluid.
    pub origin: WorldPos,
    /// Immutable local geometry, shared between snapshots.
    pub cells: Arc<[TerrainCell]>,
    /// Local centre of mass in metres, measured from the minimum corner.
    pub center_of_mass_m: [f64; 3],
    /// Motion of the grid relative to the universe.
    pub pose: FallingPose,
}

/// The complete motion checkpoint for one world.
#[derive(Debug, Clone, Default, PartialEq, Encode, Decode)]
pub struct FallingTerrain {
    /// Last assigned body id, retained after landing to prevent reuse.
    pub last_id: u64,
    /// Airborne bodies ordered by increasing id.
    pub bodies: Vec<FallingBody>,
}

/// One ordered change to the static grid and its moving fragments.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct TerrainUpdate {
    /// Absolute grid writes, including displaced liquid and gas.
    pub edits: Vec<TerrainCell>,
    /// New shapes or an initial subscription snapshot.
    pub spawned: Vec<FallingBody>,
    /// Later ticks only send updated transforms.
    pub moved: Vec<FallingPose>,
    /// Shapes retired in the same update as their landing edits.
    pub settled: Vec<u64>,
}
