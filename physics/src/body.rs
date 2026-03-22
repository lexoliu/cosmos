use glam::{DMat3, DQuat, DVec3};
use rustc_hash::FxHashMap;

use cosmos_core::coord::ChunkCoord;
use cosmos_core::material::MaterialRegistry;
use cosmos_voxel::ChunkData;

use crate::mass::{accumulate_chunk_mass, MassProperties};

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

    pub fn recompute_mass_properties(&mut self, materials: &MaterialRegistry) -> MassProperties {
        let mut total_mass = 0.0;
        let mut weighted_center = DVec3::ZERO;

        for chunk in self.chunks.values() {
            let props = accumulate_chunk_mass(chunk, materials);
            total_mass += props.mass;
            weighted_center += props.center_of_mass * props.mass;
        }

        let center_of_mass = if total_mass == 0.0 {
            DVec3::ZERO
        } else {
            weighted_center / total_mass
        };

        self.mass = total_mass;
        self.center_of_mass = center_of_mass;
        self.inertia_tensor = DMat3::ZERO;

        MassProperties {
            mass: self.mass,
            center_of_mass: self.center_of_mass,
            inertia_tensor: self.inertia_tensor,
        }
    }

    pub fn insert_chunk(&mut self, coord: ChunkCoord, chunk: ChunkData) -> Option<ChunkData> {
        self.chunks.insert(coord, chunk)
    }
}
