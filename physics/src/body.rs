//! Rigid-body representation, world-space transforms, and 60 Hz Euler/gyroscopic integration.

use glam::{DMat3, DQuat, DVec3};
use rustc_hash::FxHashMap;

use cosmos_core::coord::{CHUNK_SIZE, CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::voxel::MaterialId;
use cosmos_voxel::{ChunkData, VoxelWorld};

use crate::collision::{
    CollisionContact, CollisionImpulseReport, CollisionMaterial, detect_body_vs_body_contacts,
    detect_body_vs_world_contacts, resolve_body_vs_body_contacts, resolve_body_vs_world_contacts,
};
use crate::fracture::{
    fracture_body_components, fracture_body_under_impact, split_body_disconnected,
};
use crate::gravity::{DEFAULT_DRAG_COEFFICIENT, GravityField, MediumSampler};
use crate::mass::{MassProperties, VOXEL_VOLUME_M3, accumulate_chunks_mass, symmetrize};
use crate::morton::{chunk_morton_key, local_morton_decode};

/// Fixed physics step parameters for direct integration calls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicsStep {
    /// Timestep duration in seconds (default `1/60 s`).
    pub dt_seconds: f64,
    /// Uniform fallback gravitational acceleration in `m/s²` when not using a [`GravityField`].
    ///
    /// Prefer [`VoxelBody::integrate_in_environment`] with a radial [`GravityField`] for
    /// planetary and orbital simulation.
    pub gravity_acceleration: DVec3,
}

impl Default for PhysicsStep {
    fn default() -> Self {
        Self {
            dt_seconds: 1.0 / 60.0,
            gravity_acceleration: DVec3::ZERO,
        }
    }
}

/// Axis-aligned bounding box in world coordinates (metres).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyAabb {
    /// Minimum world corner `(x, y, z)` in metres.
    pub min: DVec3,
    /// Maximum world corner `(x, y, z)` in metres.
    pub max: DVec3,
}

impl BodyAabb {
    /// Geometric center of the bounding box.
    #[must_use]
    pub fn center(self) -> DVec3 {
        (self.min + self.max) * 0.5
    }

    /// Half-extents along each world axis.
    #[must_use]
    pub fn half_extents(self) -> DVec3 {
        (self.max - self.min) * 0.5
    }

    /// Returns whether two world-space AABBs overlap with strictly positive volume.
    #[must_use]
    pub fn intersects(self, other: Self) -> bool {
        self.min.x < other.max.x
            && self.max.x > other.min.x
            && self.min.y < other.max.y
            && self.max.y > other.min.y
            && self.min.z < other.max.z
            && self.max.z > other.min.z
    }
}

/// Rotated oriented bounding box (OBB) in world coordinates (metres).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyObb {
    /// World-space center of the box in metres.
    pub center: DVec3,
    /// Positive half-extents along the box's local axes in metres.
    pub half_extents: DVec3,
    /// Orientation quaternion mapping box-local directions into world space.
    pub rotation: DQuat,
}

impl BodyObb {
    /// Returns the tight world-space [`BodyAabb`] enclosing this rotated OBB.
    #[must_use]
    pub fn to_world_aabb(self) -> BodyAabb {
        let rot = DMat3::from_quat(self.rotation);
        let hx = self.half_extents.x;
        let hy = self.half_extents.y;
        let hz = self.half_extents.z;
        let ext = DVec3::new(
            rot.x_axis
                .x
                .abs()
                .mul_add(hx, rot.y_axis.x.abs().mul_add(hy, rot.z_axis.x.abs() * hz)),
            rot.x_axis
                .y
                .abs()
                .mul_add(hx, rot.y_axis.y.abs().mul_add(hy, rot.z_axis.y.abs() * hz)),
            rot.x_axis
                .z
                .abs()
                .mul_add(hx, rot.y_axis.z.abs().mul_add(hy, rot.z_axis.z.abs() * hz)),
        );
        BodyAabb {
            min: self.center - ext,
            max: self.center + ext,
        }
    }
}

/// Surface voxel entry with a 6-bit exposed-face mask (`+X, -X, +Y, -Y, +Z, -Z`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceVoxel {
    /// Body-local integer voxel coordinate.
    pub local_pos: WorldPos,
    /// Bitmask of exposed faces: bit 0=`+X`, 1=`-X`, 2=`+Y`, 3=`-Y`, 4=`+Z`, 5=`-Z`.
    pub exposed_faces: u8,
}

/// Outward unit face normals corresponding to `SurfaceVoxel::exposed_faces` bits `0..6`.
pub(crate) const FACE_NORMALS: [DVec3; 6] = [
    DVec3::X,
    DVec3::NEG_X,
    DVec3::Y,
    DVec3::NEG_Y,
    DVec3::Z,
    DVec3::NEG_Z,
];

/// Integer neighbor offsets corresponding to `SurfaceVoxel::exposed_faces` bits `0..6`.
pub(crate) const FACE_OFFSETS: [(i64, i64, i64); 6] = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
];

/// Rigid voxel body with cached SI mass properties, orientation, and chunked voxel grid.
///
/// World-space coordinates are defined around the body's center of mass:
/// - `world_center_of_mass() = self.position + self.center_of_mass`
/// - `local_to_world(p_local) = world_center_of_mass() + self.rotation * (p_local - self.center_of_mass)`
///
/// When `rotation == DQuat::IDENTITY`, `local_to_world(p_local)` reduces to
/// `self.position + p_local`. All rigid-body rotation occurs strictly about
/// `world_center_of_mass()`.
#[derive(Debug, Clone)]
pub struct VoxelBody {
    /// Unique body identifier.
    pub id: u64,
    /// Body-local voxel chunks keyed by [`ChunkCoord`].
    pub chunks: FxHashMap<ChunkCoord, ChunkData>,
    /// World-space reference translation in metres (`world_com - center_of_mass`).
    pub position: DVec3,
    /// Body orientation quaternion in world space (unit length).
    pub rotation: DQuat,
    /// Linear velocity of the center of mass in world `m/s`.
    pub velocity: DVec3,
    /// Angular velocity vector in world `rad/s`.
    pub angular_velocity: DVec3,
    /// Cached total mass in kilograms (`kg`).
    pub mass: f64,
    /// Cached body-local center of mass in metres (`m`).
    pub center_of_mass: DVec3,
    /// Cached body-local 3x3 symmetric inertia tensor about `center_of_mass` in `kg·m²`.
    pub inertia_tensor: DMat3,
    /// Dirty flag set whenever chunks or voxels are edited.
    mass_dirty: bool,
}

impl VoxelBody {
    /// Assemble the local material grid shared by mass calculation and rendering.
    #[must_use]
    pub fn from_terrain_cells(id: u64, cells: &[cosmos_core::terrain::TerrainCell]) -> Self {
        let mut hull = Self::new(id);
        for cell in cells {
            hull.set_voxel_material(cell.pos, cell.voxel.material);
        }
        hull
    }

    /// Creates an empty [`VoxelBody`] at the origin with identity orientation.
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
            mass_dirty: false,
        }
    }

    /// Marks cached mass properties as needing recomputation after direct chunk edits.
    pub const fn mark_mass_dirty(&mut self) {
        self.mass_dirty = true;
    }

    /// Returns whether cached mass properties are out of date relative to voxel edits.
    #[must_use]
    pub const fn is_mass_dirty(&self) -> bool {
        self.mass_dirty
    }

    /// Recomputes mass properties only if marked dirty, returning the current cached properties.
    pub fn ensure_mass_properties(&mut self, materials: &MaterialRegistry) -> MassProperties {
        if self.mass_dirty {
            self.recompute_mass_properties(materials)
        } else {
            MassProperties {
                mass: self.mass,
                center_of_mass: self.center_of_mass,
                inertia_tensor: self.inertia_tensor,
            }
        }
    }

    /// Recomputes exact mass, center of mass, and 3x3 inertia tensor in deterministic
    /// Morton order via Steiner's parallel-axis theorem.
    ///
    /// If the body already had non-zero mass and a non-identity rotation, `self.position`
    /// is shifted so unedited voxels remain stationary in world space across the `CoM` update.
    pub fn recompute_mass_properties(&mut self, materials: &MaterialRegistry) -> MassProperties {
        let had_mass = self.mass > 0.0;
        let old_com = self.center_of_mass;
        let old_world_com = self.world_center_of_mass();

        let props = accumulate_chunks_mass(&self.chunks, materials);

        self.mass = props.mass;
        self.center_of_mass = props.center_of_mass;
        self.inertia_tensor = props.inertia_tensor;
        self.mass_dirty = false;

        if had_mass && props.mass > 0.0 {
            let new_world_com =
                old_world_com + self.rotation.normalize() * (props.center_of_mass - old_com);
            self.position = new_world_com - props.center_of_mass;
        }

        props
    }

    /// World-space position of the body's center of mass in metres.
    #[must_use]
    pub fn world_center_of_mass(&self) -> DVec3 {
        self.position + self.center_of_mass
    }

    /// Moves the body so its world-space center of mass equals `world_com`.
    pub fn set_world_center_of_mass(&mut self, world_com: DVec3) {
        self.position = world_com - self.center_of_mass;
    }

    /// Transforms a body-local point (metres) into world space (metres), rotating about `CoM`.
    #[must_use]
    pub fn local_to_world(&self, local_point: DVec3) -> DVec3 {
        self.world_center_of_mass() + self.rotation * (local_point - self.center_of_mass)
    }

    /// Transforms a world-space point (metres) into body-local coordinates (metres).
    #[must_use]
    pub fn world_to_local(&self, world_point: DVec3) -> DVec3 {
        self.center_of_mass
            + self.rotation.conjugate() * (world_point - self.world_center_of_mass())
    }

    /// Velocity of a world-space point attached to this rigid body:
    /// `v_point = v + ω × (world_point - world_com)`.
    #[must_use]
    pub fn velocity_at_world_point(&self, world_point: DVec3) -> DVec3 {
        self.velocity
            + self
                .angular_velocity
                .cross(world_point - self.world_center_of_mass())
    }

    /// Inverse of the body-local inertia tensor (`I_body⁻¹`), or [`DMat3::ZERO`] if singular.
    #[must_use]
    pub fn inverse_inertia_body(&self) -> DMat3 {
        if self.mass <= 0.0 {
            return DMat3::ZERO;
        }
        let det = self.inertia_tensor.determinant();
        if !det.is_finite() || det <= 1e-15 {
            return DMat3::ZERO;
        }
        symmetrize(self.inertia_tensor.inverse())
    }

    /// World-space inertia tensor `I_world = R · I_body · Rᵀ` in `kg·m²`.
    #[must_use]
    pub fn world_inertia_tensor(&self) -> DMat3 {
        let rot = DMat3::from_quat(self.rotation.normalize());
        symmetrize(rot * self.inertia_tensor * rot.transpose())
    }

    /// World-space inverse inertia tensor `I_world⁻¹ = R · I_body⁻¹ · Rᵀ` in `(kg·m²)⁻¹`.
    #[must_use]
    pub fn world_inverse_inertia_tensor(&self) -> DMat3 {
        let inv_body = self.inverse_inertia_body();
        if inv_body == DMat3::ZERO {
            return DMat3::ZERO;
        }
        let rot = DMat3::from_quat(self.rotation.normalize());
        symmetrize(rot * inv_body * rot.transpose())
    }

    /// Linear momentum `p = m · v` in `kg·m/s`.
    #[must_use]
    pub fn linear_momentum(&self) -> DVec3 {
        self.velocity * self.mass
    }

    /// Spin angular momentum about the body's center of mass `L_spin = I_world · ω` in `kg·m²/s`.
    #[must_use]
    pub fn angular_momentum_world(&self) -> DVec3 {
        self.world_inertia_tensor() * self.angular_velocity
    }

    /// Total angular momentum about an arbitrary world reference point `origin`:
    /// `L_origin = (world_com - origin) × (m · v) + I_world · ω`.
    #[must_use]
    pub fn total_angular_momentum_about(&self, origin: DVec3) -> DVec3 {
        (self.world_center_of_mass() - origin).cross(self.linear_momentum())
            + self.angular_momentum_world()
    }

    /// Total mechanical kinetic energy `½ m |v|² + ½ ω · (I_world · ω)` in joules (`J`).
    #[must_use]
    pub fn kinetic_energy(&self) -> f64 {
        let linear = 0.5 * self.mass * self.velocity.length_squared();
        let rotational = 0.5 * self.angular_velocity.dot(self.angular_momentum_world());
        linear + rotational
    }

    /// Integrates linear and rotational dynamics under a uniform acceleration step.
    ///
    /// Rotational motion uses the world-space inertia tensor and full gyroscopic coupling
    /// about `center_of_mass`.
    pub fn integrate(&mut self, step: PhysicsStep) {
        if self.mass <= 0.0 || step.dt_seconds <= 0.0 {
            return;
        }
        let force = step.gravity_acceleration * self.mass;
        self.integrate_with_forces(step.dt_seconds, force, DVec3::ZERO);
    }

    /// Integrates rigid-body dynamics over `dt_seconds` under total world-space `external_force`
    /// (in `N`) and `external_torque` about `world_center_of_mass()` (in `N·m`).
    ///
    /// Uses symplectic Euler for translation and 4th-order Runge-Kutta in world angular
    /// momentum space (`dL/dt = τ`, `ω = R · I_body⁻¹ · Rᵀ · L`, algebraically equivalent to
    /// `I_world · dω/dt = τ - ω × (I_world · ω)`) so torque-free motion conserves `L_world`
    /// to machine precision and resolves Dzhanibekov / gyroscopic flips accurately.
    pub fn integrate_with_forces(
        &mut self,
        dt_seconds: f64,
        external_force: DVec3,
        external_torque: DVec3,
    ) {
        if self.mass <= 0.0 || dt_seconds <= 0.0 {
            return;
        }

        // Symplectic Euler translation of center of mass.
        let acceleration = external_force / self.mass;
        self.velocity += acceleration * dt_seconds;
        self.position += self.velocity * dt_seconds;

        self.rotation = self.rotation.normalize();
        let inv_inertia_body = self.inverse_inertia_body();

        if inv_inertia_body == DMat3::ZERO {
            // Degenerate/mock inertia tensor: preserve angular_velocity and rotate quaternion.
            let q_dot = quaternion_derivative(self.rotation, self.angular_velocity);
            self.rotation = (self.rotation + q_dot * dt_seconds).normalize();
            return;
        }

        // Exact world angular momentum formulation:
        // dL/dt = tau,  omega(q, L) = R(q) * I_body^-1 * R(q)^T * L,  dq/dt = 0.5 * (0, omega) * q.
        let l0 = self.world_inertia_tensor() * self.angular_velocity;
        let q0 = self.rotation;

        let omega1 = omega_from_momentum(q0, inv_inertia_body, l0);
        let k1 = quaternion_derivative(q0, omega1);

        let q2 = (q0 + k1 * (0.5 * dt_seconds)).normalize();
        let l2 = l0 + external_torque * (0.5 * dt_seconds);
        let omega2 = omega_from_momentum(q2, inv_inertia_body, l2);
        let k2 = quaternion_derivative(q2, omega2);

        let q3 = (q0 + k2 * (0.5 * dt_seconds)).normalize();
        let omega3 = omega_from_momentum(q3, inv_inertia_body, l2);
        let k3 = quaternion_derivative(q3, omega3);

        let q4 = (q0 + k3 * dt_seconds).normalize();
        let l4 = l0 + external_torque * dt_seconds;
        let omega4 = omega_from_momentum(q4, inv_inertia_body, l4);
        let k4 = quaternion_derivative(q4, omega4);

        let q_next = (q0 + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt_seconds / 6.0)).normalize();
        self.rotation = q_next;
        self.angular_velocity = omega_from_momentum(q_next, inv_inertia_body, l4);
    }

    /// Computes radial buoyancy force (`N`) and torque about `CoM` (`N·m`) over all occupied
    /// voxels submerged in a fluid/gas medium:
    /// `F_buoyancy = Σ ρ_medium · g_local · 1 m³ · r̂`.
    #[must_use]
    pub fn compute_buoyancy_force_and_torque(
        &self,
        gravity: &GravityField,
        medium: &dyn MediumSampler,
    ) -> (DVec3, DVec3) {
        if self.mass <= 0.0 || self.chunks.is_empty() {
            return (DVec3::ZERO, DVec3::ZERO);
        }
        let world_com = self.world_center_of_mass();
        let mut total_force = DVec3::ZERO;
        let mut total_torque = DVec3::ZERO;

        for local_wp in self.occupied_voxels_morton() {
            let local_center = world_pos_center(local_wp);
            let world_pos = self.local_to_world(local_center);
            let sample = medium.sample_medium(world_pos);
            if sample.density_kg_m3 <= 0.0 {
                continue;
            }
            let g_vec = gravity.acceleration_at(world_pos);
            let g_mag = g_vec.length();
            if g_mag <= 0.0 {
                continue;
            }
            let radial_up = -g_vec / g_mag;
            let f_i = radial_up * (sample.density_kg_m3 * g_mag * VOXEL_VOLUME_M3);
            total_force += f_i;
            total_torque += (world_pos - world_com).cross(f_i);
        }

        (total_force, total_torque)
    }

    /// Computes quadratic aerodynamic/hydrodynamic drag force (`N`) and torque about `CoM` (`N·m`)
    /// summed over exposed voxel faces facing into the relative flow:
    /// `F_drag = -0.5 · ρ_medium · C_d · A_projected · v_rel · |v_rel|`.
    #[must_use]
    pub fn compute_drag_force_and_torque(
        &self,
        medium: &dyn MediumSampler,
        drag_coefficient: f64,
    ) -> (DVec3, DVec3) {
        if self.mass <= 0.0 || drag_coefficient <= 0.0 || self.chunks.is_empty() {
            return (DVec3::ZERO, DVec3::ZERO);
        }
        let world_com = self.world_center_of_mass();
        let rot = self.rotation.normalize();
        let mut total_force = DVec3::ZERO;
        let mut total_torque = DVec3::ZERO;

        for sv in self.surface_voxels() {
            let voxel_center = world_pos_center(sv.local_pos);
            for (bit, &local_normal) in FACE_NORMALS.iter().enumerate() {
                if (sv.exposed_faces & (1u8 << bit)) == 0 {
                    continue;
                }
                let face_local = voxel_center + local_normal * 0.5;
                let sample_local = voxel_center + local_normal;
                let face_world = self.local_to_world(face_local);
                let sample_world = self.local_to_world(sample_local);

                let sample = medium.sample_medium(sample_world);
                if sample.density_kg_m3 <= 0.0 {
                    continue;
                }

                let v_rel = self.velocity_at_world_point(face_world) - sample.velocity_m_s;
                let speed_sq = v_rel.length_squared();
                if speed_sq <= 1e-24 {
                    continue;
                }
                let speed = speed_sq.sqrt();
                let world_normal = rot * local_normal;
                let cos_theta = world_normal.dot(v_rel / speed);
                if cos_theta <= 0.0 {
                    continue;
                }

                // Exposed unit voxel face area is 1 m², projected area is cos_theta * 1 m².
                let f_face =
                    -v_rel * (0.5 * sample.density_kg_m3 * drag_coefficient * cos_theta * speed);
                total_force += f_face;
                total_torque += (face_world - world_com).cross(f_face);
            }
        }

        (total_force, total_torque)
    }

    /// Integrates one full 60 Hz step under spherical SOI gravity, optional radial buoyancy
    /// and quadratic medium drag, and external/thruster forces and torques.
    pub fn integrate_in_environment(
        &mut self,
        dt_seconds: f64,
        gravity: &GravityField,
        medium: Option<&dyn MediumSampler>,
        drag_coefficient: f64,
        thruster_force: DVec3,
        thruster_torque: DVec3,
    ) {
        if self.mass <= 0.0 || dt_seconds <= 0.0 {
            return;
        }
        let world_com = self.world_center_of_mass();
        let f_grav = gravity.acceleration_at(world_com) * self.mass;

        let (f_buoy, t_buoy, f_drag, t_drag) = if let Some(sampler) = medium {
            let (fb, tb) = self.compute_buoyancy_force_and_torque(gravity, sampler);
            let (fd, td) = self.compute_drag_force_and_torque(sampler, drag_coefficient);
            // Clamp linear drag impulse so a single timestep cannot reverse velocity.
            let max_drag_force = self.velocity.length() * self.mass / dt_seconds;
            let fd_clamped = if fd.length() > max_drag_force && max_drag_force > 0.0 {
                fd.normalize() * max_drag_force
            } else {
                fd
            };
            (fb, tb, fd_clamped, td)
        } else {
            (DVec3::ZERO, DVec3::ZERO, DVec3::ZERO, DVec3::ZERO)
        };

        let total_force = f_grav + f_buoy + f_drag + thruster_force;
        let total_torque = t_buoy + t_drag + thruster_torque;
        self.integrate_with_forces(dt_seconds, total_force, total_torque);
    }

    /// Convenience wrapper using [`DEFAULT_DRAG_COEFFICIENT`].
    pub fn integrate_in_gravity_and_medium(
        &mut self,
        dt_seconds: f64,
        gravity: &GravityField,
        medium: Option<&dyn MediumSampler>,
    ) {
        self.integrate_in_environment(
            dt_seconds,
            gravity,
            medium,
            DEFAULT_DRAG_COEFFICIENT,
            DVec3::ZERO,
            DVec3::ZERO,
        );
    }

    /// Inserts or replaces a chunk in this body and marks mass properties dirty.
    pub fn insert_chunk(&mut self, coord: ChunkCoord, chunk: ChunkData) -> Option<ChunkData> {
        self.mass_dirty = true;
        self.chunks.insert(coord, chunk)
    }

    /// Returns the solid material at a body-local integer voxel coordinate (`0` if empty).
    #[must_use]
    pub fn get_voxel_material(&self, local_world_pos: WorldPos) -> MaterialId {
        let (chunk_coord, local) = local_world_pos.to_chunk_and_local();
        self.chunks
            .get(&chunk_coord)
            .map_or(0, |chunk| chunk.material[local.to_index()])
    }

    /// Returns whether a body-local integer voxel coordinate contains a solid voxel (`material != 0`).
    #[must_use]
    pub fn has_solid_voxel(&self, local_world_pos: WorldPos) -> bool {
        self.get_voxel_material(local_world_pos) != 0
    }

    /// Sets the solid material at a body-local integer voxel coordinate, creating or pruning
    /// chunks as needed and marking mass properties dirty. Returns the previous material ID.
    pub fn set_voxel_material(
        &mut self,
        local_world_pos: WorldPos,
        material: MaterialId,
    ) -> MaterialId {
        let (chunk_coord, local) = local_world_pos.to_chunk_and_local();
        let idx = local.to_index();
        if material == 0 {
            let Some(chunk) = self.chunks.get_mut(&chunk_coord) else {
                return 0;
            };
            let prev = chunk.material[idx];
            if prev != 0 {
                chunk.material[idx] = 0;
                self.mass_dirty = true;
                if chunk.material.iter().all(|&m| m == 0) {
                    self.chunks.remove(&chunk_coord);
                }
            }
            prev
        } else {
            let chunk = self
                .chunks
                .entry(chunk_coord)
                .or_insert_with(|| ChunkData::new(chunk_coord));
            let prev = chunk.material[idx];
            if prev != material {
                chunk.material[idx] = material;
                self.mass_dirty = true;
            }
            prev
        }
    }

    /// Returns the body-local min and max bounds `(min, max)` covering all occupied voxels.
    #[must_use]
    pub fn local_bounds(&self) -> Option<(DVec3, DVec3)> {
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = DVec3::splat(f64::NEG_INFINITY);
        let mut any = false;

        for (coord, chunk) in &self.chunks {
            for (index, &material) in chunk.material.iter().enumerate() {
                if material == 0 {
                    continue;
                }
                let local = LocalPos::from_index(index);
                let wp = coord.to_world_pos(local);
                let p = world_pos_origin(wp);
                min = min.min(p);
                max = max.max(p + DVec3::ONE);
                any = true;
            }
        }

        any.then_some((min, max))
    }

    /// Returns the rotated world-space [`BodyObb`] enclosing all occupied voxels of this body.
    #[must_use]
    pub fn obb(&self) -> Option<BodyObb> {
        let (min, max) = self.local_bounds()?;
        let local_center = (min + max) * 0.5;
        let half_extents = (max - min) * 0.5;
        Some(BodyObb {
            center: self.local_to_world(local_center),
            half_extents,
            rotation: self.rotation.normalize(),
        })
    }

    /// Returns the rotated world-space [`BodyAabb`] enclosing this body.
    #[must_use]
    pub fn aabb(&self) -> Option<BodyAabb> {
        self.obb().map(BodyObb::to_world_aabb)
    }

    /// Returns all occupied body-local voxel coordinates in deterministic Morton order.
    #[must_use]
    pub fn occupied_voxels_morton(&self) -> Vec<WorldPos> {
        let mut ordered_chunks: Vec<(u128, ChunkCoord, &ChunkData)> = self
            .chunks
            .iter()
            .map(|(&coord, chunk)| (chunk_morton_key(coord), coord, chunk))
            .collect();
        ordered_chunks.sort_unstable_by_key(|(key, _, _)| *key);

        let mut out = Vec::new();
        for (_, coord, chunk) in ordered_chunks {
            for morton in 0..CHUNK_VOLUME {
                let Ok(morton_u16) = u16::try_from(morton) else {
                    break;
                };
                let local = local_morton_decode(morton_u16);
                if chunk.material[local.to_index()] != 0 {
                    out.push(coord.to_world_pos(local));
                }
            }
        }
        out
    }

    /// Returns all exposed surface voxels of this body in deterministic Morton order.
    #[must_use]
    pub fn surface_voxels(&self) -> Vec<SurfaceVoxel> {
        let mut ordered_chunks: Vec<(u128, ChunkCoord, &ChunkData)> = self
            .chunks
            .iter()
            .map(|(&coord, chunk)| (chunk_morton_key(coord), coord, chunk))
            .collect();
        ordered_chunks.sort_unstable_by_key(|(key, _, _)| *key);

        let mut surface = Vec::new();
        let chunk_size_i8 = i32::try_from(CHUNK_SIZE).unwrap_or(32);
        for (_, coord, chunk) in ordered_chunks {
            for morton in 0..CHUNK_VOLUME {
                let Ok(morton_u16) = u16::try_from(morton) else {
                    break;
                };
                let local = local_morton_decode(morton_u16);
                if chunk.material[local.to_index()] == 0 {
                    continue;
                }
                let wp = coord.to_world_pos(local);
                let mut mask = 0u8;
                for (bit, &(dx, dy, dz)) in FACE_OFFSETS.iter().enumerate() {
                    let nx = i32::from(local.x) + i32::try_from(dx).unwrap_or(0);
                    let ny = i32::from(local.y) + i32::try_from(dy).unwrap_or(0);
                    let nz = i32::from(local.z) + i32::try_from(dz).unwrap_or(0);
                    let neighbor_occupied = if (0..chunk_size_i8).contains(&nx)
                        && (0..chunk_size_i8).contains(&ny)
                        && (0..chunk_size_i8).contains(&nz)
                    {
                        let nlocal = LocalPos::new(
                            u8::try_from(nx).unwrap_or(0),
                            u8::try_from(ny).unwrap_or(0),
                            u8::try_from(nz).unwrap_or(0),
                        );
                        chunk.material[nlocal.to_index()] != 0
                    } else {
                        self.has_solid_voxel(WorldPos {
                            x: wp.x + dx,
                            y: wp.y + dy,
                            z: wp.z + dz,
                        })
                    };
                    if !neighbor_occupied {
                        mask |= 1u8 << bit;
                    }
                }
                if mask != 0 {
                    surface.push(SurfaceVoxel {
                        local_pos: wp,
                        exposed_faces: mask,
                    });
                }
            }
        }
        surface
    }

    /// Detects rotated voxel-level collision contacts between `self` and `other`.
    #[must_use]
    pub fn detect_contacts_with(&self, other: &Self) -> Vec<CollisionContact> {
        detect_body_vs_body_contacts(self, other)
    }

    /// Returns the deepest rotated voxel-level contact between `self` and `other`, if any.
    #[must_use]
    pub fn collide_with(&self, other: &Self) -> Option<CollisionContact> {
        let contacts = detect_body_vs_body_contacts(self, other);
        contacts
            .into_iter()
            .max_by(|a, b| a.penetration_depth.total_cmp(&b.penetration_depth))
    }

    /// Detects and resolves rotated voxel-level collisions between `self` and `other` using
    /// default collision material parameters, conserving linear and angular momentum.
    pub fn resolve_collision_with(&mut self, other: &mut Self) -> Option<CollisionContact> {
        self.resolve_collision_with_material(other, CollisionMaterial::default())
            .into_iter()
            .max_by(|a, b| {
                a.contact
                    .penetration_depth
                    .total_cmp(&b.contact.penetration_depth)
            })
            .map(|report| report.contact)
    }

    /// Detects and resolves rotated voxel-level collisions between `self` and `other` with
    /// explicit restitution and Coulomb friction parameters.
    pub fn resolve_collision_with_material(
        &mut self,
        other: &mut Self,
        material: CollisionMaterial,
    ) -> Vec<CollisionImpulseReport> {
        let contacts = detect_body_vs_body_contacts(self, other);
        resolve_body_vs_body_contacts(self, other, &contacts, material)
    }

    /// Detects rotated voxel-level contacts between `self` and static terrain in `world`.
    #[must_use]
    pub fn detect_contacts_with_world(&self, world: &VoxelWorld) -> Vec<CollisionContact> {
        detect_body_vs_world_contacts(self, world)
    }

    /// Detects and resolves rotated voxel-level contacts between `self` and static terrain
    /// in `world` with restitution and Coulomb friction.
    pub fn resolve_collision_with_world(
        &mut self,
        world: &VoxelWorld,
        material: CollisionMaterial,
    ) -> Vec<CollisionImpulseReport> {
        let contacts = detect_body_vs_world_contacts(self, world);
        resolve_body_vs_world_contacts(self, &contacts, material)
    }

    /// Returns the 6-connected occupied-voxel components of this body in deterministic order.
    #[must_use]
    pub fn fracture_components(&self) -> Vec<Vec<WorldPos>> {
        fracture_body_components(self)
    }

    /// Splits a disconnected body into child [`VoxelBody`] instances with recomputed mass
    /// properties and momentum-conserving velocities `v_child = v + ω × (com_child - com_parent)`.
    ///
    /// Returns an empty `Vec` if the body is empty or remains a single connected component.
    pub fn split_disconnected(
        &self,
        materials: &MaterialRegistry,
        next_body_id: &mut u64,
    ) -> Vec<Self> {
        split_body_disconnected(self, materials, next_body_id)
    }

    /// Applies an impact stress (`Pa`) at `impact_voxel`, detaching overstressed voxel(s)
    /// into debris fragments and splitting any newly disconnected components while conserving
    /// total mass, linear momentum, and angular momentum.
    pub fn fracture_under_impact(
        &self,
        impact_voxel: WorldPos,
        impact_stress_pa: f64,
        materials: &MaterialRegistry,
        next_body_id: &mut u64,
    ) -> Vec<Self> {
        fracture_body_under_impact(
            self,
            impact_voxel,
            impact_stress_pa,
            materials,
            next_body_id,
        )
    }
}

#[inline]
fn omega_from_momentum(rotation: DQuat, inv_inertia_body: DMat3, angular_momentum: DVec3) -> DVec3 {
    let rot = DMat3::from_quat(rotation);
    let inv_world = rot * inv_inertia_body * rot.transpose();
    inv_world * angular_momentum
}

#[inline]
fn quaternion_derivative(rotation: DQuat, omega: DVec3) -> DQuat {
    let omega_quat = DQuat::from_xyzw(omega.x, omega.y, omega.z, 0.0);
    (omega_quat * rotation) * 0.5
}

#[inline]
#[allow(clippy::cast_precision_loss)]
pub(crate) const fn world_pos_origin(wp: WorldPos) -> DVec3 {
    DVec3::new(wp.x as f64, wp.y as f64, wp.z as f64)
}

#[inline]
#[allow(clippy::cast_precision_loss)]
pub(crate) fn world_pos_center(wp: WorldPos) -> DVec3 {
    DVec3::new(wp.x as f64 + 0.5, wp.y as f64 + 0.5, wp.z as f64 + 0.5)
}
