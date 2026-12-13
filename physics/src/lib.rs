//! Rigid-body voxel dynamics, spherical gravity, rotated voxel collision,
//! structural fracture, and Keplerian / SOI orbital mechanics in SI units.

pub mod body;
pub mod collision;
pub mod fracture;
pub mod gravity;
pub mod mass;
pub mod morton;
pub mod orbit;
pub mod registry;

pub use body::{BodyAabb, BodyObb, PhysicsStep, SurfaceVoxel, VoxelBody};
pub use collision::{
    CollisionContact, CollisionImpulseReport, CollisionMaterial, SatOverlap,
    detect_body_vs_body_contacts, detect_body_vs_world_contacts, obb_sat_overlap,
    resolve_body_vs_body_contacts, resolve_body_vs_body_impulses, resolve_body_vs_world_contacts,
};
pub use fracture::{fracture_body_components, fracture_body_under_impact, split_body_disconnected};
pub use gravity::{
    DEFAULT_DRAG_COEFFICIENT, GRAVITATIONAL_CONSTANT, GravityField, GravitySource, MediumSample,
    MediumSampler, UniformMedium, VoxelWorldMedium,
};
pub use mass::{
    MassProperties, VOXEL_EDGE_M, VOXEL_VOLUME_M3, accumulate_chunk_mass, accumulate_chunks_mass,
    point_mass_inertia, voxel_self_inertia,
};
pub use morton::{chunk_morton_key, local_morton_decode, local_morton_encode, world_morton_key};
pub use orbit::{
    HohmannTransfer, KeplerOrbit, OnRailsConfig, OnRailsStepResult, OrbitError, OrbitalMode,
    SoiTransition, soi_radius, solve_eccentric_anomaly, solve_hyperbolic_anomaly,
    step_on_rails_with_soi, update_orbital_mode,
};
pub use registry::{BodyRegistry, RegistryCollisionReport};
