use glam::{DMat3, DQuat, DVec3};
use petgraph::unionfind::UnionFind;
use rustc_hash::{FxHashMap, FxHashSet};

use cosmos_core::coord::{ChunkCoord, LocalPos};
use cosmos_core::material::MaterialRegistry;
use cosmos_voxel::ChunkData;

use crate::mass::{MassProperties, accumulate_chunk_mass};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicsStep {
    pub dt_seconds: f64,
    pub gravity_acceleration: DVec3,
}

impl Default for PhysicsStep {
    fn default() -> Self {
        Self {
            dt_seconds: 1.0 / 60.0,
            gravity_acceleration: DVec3::new(0.0, -9.81, 0.0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyAabb {
    pub min: DVec3,
    pub max: DVec3,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollisionContact {
    pub penetration_axis: DVec3,
    pub penetration_depth: f64,
}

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
        let mut total_inertia = DMat3::ZERO;

        for chunk in self.chunks.values() {
            let props = accumulate_chunk_mass(chunk, materials);
            total_mass += props.mass;
            weighted_center += props.center_of_mass * props.mass;
            total_inertia += props.inertia_tensor;
        }

        let center_of_mass = if total_mass == 0.0 {
            DVec3::ZERO
        } else {
            weighted_center / total_mass
        };

        self.mass = total_mass;
        self.center_of_mass = center_of_mass;
        self.inertia_tensor = total_inertia;

        MassProperties {
            mass: self.mass,
            center_of_mass: self.center_of_mass,
            inertia_tensor: self.inertia_tensor,
        }
    }

    pub fn integrate(&mut self, step: PhysicsStep) {
        if self.mass == 0.0 {
            return;
        }
        self.velocity += step.gravity_acceleration * step.dt_seconds;
        self.position += self.velocity * step.dt_seconds;

        let angular_speed = self.angular_velocity.length();
        if angular_speed > 0.0 {
            let axis = self.angular_velocity / angular_speed;
            let delta = DQuat::from_axis_angle(axis, angular_speed * step.dt_seconds);
            self.rotation = (delta * self.rotation).normalize();
        }
    }

    #[must_use]
    pub fn aabb(&self) -> Option<BodyAabb> {
        let mut occupied = self.occupied_voxel_positions();
        let first = occupied.next()?;
        let mut min = first;
        let mut max = first + DVec3::ONE;
        for pos in occupied {
            min = min.min(pos);
            max = max.max(pos + DVec3::ONE);
        }
        Some(BodyAabb { min, max })
    }

    #[must_use]
    pub fn collide_with(&self, other: &Self) -> Option<CollisionContact> {
        let a = self.aabb()?;
        let b = other.aabb()?;
        let overlap = aabb_overlap(a, b)?;
        Some(CollisionContact {
            penetration_axis: overlap.0,
            penetration_depth: overlap.1,
        })
    }

    pub fn resolve_collision_with(&mut self, other: &mut Self) -> Option<CollisionContact> {
        let contact = self.collide_with(other)?;
        let half = contact.penetration_depth * 0.5;
        self.position -= contact.penetration_axis * half;
        other.position += contact.penetration_axis * half;
        self.velocity -= contact.penetration_axis * self.velocity.dot(contact.penetration_axis);
        other.velocity -= contact.penetration_axis * other.velocity.dot(contact.penetration_axis);
        Some(contact)
    }

    #[must_use]
    pub fn fracture_components(&self) -> Vec<FxHashSet<ChunkCoord>> {
        let coords = self.chunks.keys().copied().collect::<Vec<_>>();
        if coords.is_empty() {
            return Vec::new();
        }
        let index_by_coord = coords
            .iter()
            .enumerate()
            .map(|(index, coord)| (*coord, index))
            .collect::<FxHashMap<_, _>>();
        let mut uf = UnionFind::new(coords.len());
        for (index, coord) in coords.iter().enumerate() {
            for neighbor in neighbors_6(*coord) {
                if let Some(&other) = index_by_coord.get(&neighbor) {
                    uf.union(index, other);
                }
            }
        }
        let mut groups = FxHashMap::<usize, FxHashSet<ChunkCoord>>::default();
        for (index, coord) in coords.iter().enumerate() {
            groups.entry(uf.find(index)).or_default().insert(*coord);
        }
        groups.into_values().collect()
    }

    pub fn insert_chunk(&mut self, coord: ChunkCoord, chunk: ChunkData) -> Option<ChunkData> {
        self.chunks.insert(coord, chunk)
    }

    fn occupied_voxel_positions(&self) -> impl Iterator<Item = DVec3> + '_ {
        let body_position = self.position;
        self.chunks.iter().flat_map(move |(coord, chunk)| {
            chunk
                .material
                .iter()
                .enumerate()
                .filter_map(move |(index, material)| {
                    if *material == 0 {
                        return None;
                    }
                    let local = LocalPos::from_index(index);
                    let world = coord.to_world_pos(local);
                    Some(body_position + DVec3::new(world.x as f64, world.y as f64, world.z as f64))
                })
        })
    }
}

fn aabb_overlap(a: BodyAabb, b: BodyAabb) -> Option<(DVec3, f64)> {
    let overlap_x = (a.max.x - b.min.x).min(b.max.x - a.min.x);
    let overlap_y = (a.max.y - b.min.y).min(b.max.y - a.min.y);
    let overlap_z = (a.max.z - b.min.z).min(b.max.z - a.min.z);
    if overlap_x <= 0.0 || overlap_y <= 0.0 || overlap_z <= 0.0 {
        return None;
    }

    let (axis, depth) = if overlap_x <= overlap_y && overlap_x <= overlap_z {
        (
            DVec3::new(
                if a.center().x <= b.center().x {
                    -1.0
                } else {
                    1.0
                },
                0.0,
                0.0,
            ),
            overlap_x,
        )
    } else if overlap_y <= overlap_z {
        (
            DVec3::new(
                0.0,
                if a.center().y <= b.center().y {
                    -1.0
                } else {
                    1.0
                },
                0.0,
            ),
            overlap_y,
        )
    } else {
        (
            DVec3::new(
                0.0,
                0.0,
                if a.center().z <= b.center().z {
                    -1.0
                } else {
                    1.0
                },
            ),
            overlap_z,
        )
    };
    Some((axis, depth))
}

impl BodyAabb {
    fn center(self) -> DVec3 {
        (self.min + self.max) * 0.5
    }
}

fn neighbors_6(coord: ChunkCoord) -> [ChunkCoord; 6] {
    [
        ChunkCoord {
            x: coord.x + 1,
            y: coord.y,
            z: coord.z,
        },
        ChunkCoord {
            x: coord.x - 1,
            y: coord.y,
            z: coord.z,
        },
        ChunkCoord {
            x: coord.x,
            y: coord.y + 1,
            z: coord.z,
        },
        ChunkCoord {
            x: coord.x,
            y: coord.y - 1,
            z: coord.z,
        },
        ChunkCoord {
            x: coord.x,
            y: coord.y,
            z: coord.z + 1,
        },
        ChunkCoord {
            x: coord.x,
            y: coord.y,
            z: coord.z - 1,
        },
    ]
}

#[cfg(test)]
mod tests {
    use glam::DVec3;

    use cosmos_core::coord::ChunkCoord;
    use cosmos_core::material::MaterialRegistry;
    use cosmos_voxel::ChunkData;

    use super::{PhysicsStep, VoxelBody};

    #[test]
    fn recompute_mass_properties_updates_cached_mass() {
        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/materials.toml"
        )))
        .expect("parse materials");
        let mut body = VoxelBody::new(1);
        let mut chunk = ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 });
        chunk.material[0] = 1;
        body.insert_chunk(ChunkCoord { x: 0, y: 0, z: 0 }, chunk);
        let props = body.recompute_mass_properties(&materials);
        assert!(props.mass > 0.0);
        assert!(body.mass > 0.0);
        assert!(body.inertia_tensor.determinant().is_finite());
    }

    #[test]
    fn integrate_applies_gravity_and_motion() {
        let mut body = VoxelBody::new(1);
        body.mass = 1.0;
        body.velocity = DVec3::new(1.0, 0.0, 0.0);
        body.integrate(PhysicsStep::default());
        assert!(body.position.x > 0.0);
        assert!(body.velocity.y < 0.0);
    }

    #[test]
    fn fracture_components_split_disconnected_chunks() {
        let mut body = VoxelBody::new(1);
        body.insert_chunk(
            ChunkCoord { x: 0, y: 0, z: 0 },
            ChunkData::new(ChunkCoord { x: 0, y: 0, z: 0 }),
        );
        body.insert_chunk(
            ChunkCoord { x: 2, y: 0, z: 0 },
            ChunkData::new(ChunkCoord { x: 2, y: 0, z: 0 }),
        );
        let groups = body.fracture_components();
        assert_eq!(groups.len(), 2);
    }
}
