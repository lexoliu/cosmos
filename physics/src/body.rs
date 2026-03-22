use glam::{DMat3, DQuat, DVec3};
use rustc_hash::FxHashMap;

use cosmos_core::coord::ChunkCoord;
use cosmos_voxel::ChunkData;

#[derive(Debug, Clone)]
pub struct VoxelBody {
    pub id: u64,
    pub chunks: FxHashMap<ChunkCoord, ChunkData>,
    pub position: DVec3,
    pub rotation: DQuat,
    pub velocity: DVec3,
    pub angular_velocity: DVec3,
    pub mass: f64,
    pub center_of_mass: DVec3,
    pub inertia_tensor: DMat3,
}

impl VoxelBody {
    #[must_use]
    pub fn new(id: u64) -> Self {
        Self {
            id,
            chunks: FxHashMap::default(),
            position: DVec3::ZERO,
            rotation: DQuat::IDENTITY,
            velocity: DVec3::ZERO,
            angular_velocity: DVec3::ZERO,
            mass: 0.0,
            center_of_mass: DVec3::ZERO,
            inertia_tensor: DMat3::ZERO,
        }
    }
}
