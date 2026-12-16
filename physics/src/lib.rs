//! Rigid-body voxel dynamics, spherical gravity, rotated voxel collision,
//! structural fracture, and Keplerian / SOI orbital mechanics in SI units.

pub mod body;
pub mod collision;
pub mod flight;
pub mod fracture;
pub mod gravity;
pub mod mass;
pub mod morton;
pub mod orbit;
pub mod pilot_hud;
pub mod registry;

pub use body::{BodyAabb, BodyObb, PhysicsStep, SurfaceVoxel, VoxelBody};
pub use collision::{
    CollisionContact, CollisionImpulseReport, CollisionMaterial, SatOverlap,
    detect_body_vs_body_contacts, detect_body_vs_world_contacts, obb_sat_overlap,
    resolve_body_vs_body_contacts, resolve_body_vs_body_impulses, resolve_body_vs_world_contacts,
};
pub use flight::{
    AerodynamicResult, AnchorCriteria, AtmosphereField, BoardingState, ControlSeat,
    DEFAULT_ASSEMBLED_BASE_THRUST_N, DEFAULT_ASSEMBLED_MIN_TWR, DEFAULT_ASSEMBLED_THRUSTER_ISP_S,
    DEFAULT_ASSEMBLED_WING_AREA_M2, DEFAULT_FUEL_CAPACITY_PER_TANK_KG, DEFAULT_MAX_SHIP_VOXELS,
    DEFAULT_MIN_DYNAMIC_PRESSURE_PA, DEFAULT_SEA_LEVEL_DENSITY_KG_M3, FlightControlInput,
    FlightError, FlightRegime, FlightStepReport, FuelTank, IDEAL_GAS_CONSTANT_J_MOL_K, InputFocus,
    PlanetaryAtmosphere, PlayerAttachment, STANDARD_GRAVITY_M_S2, SasPidConfig, SasPidState,
    ShipAssembly, ShipBlockClassifier, ShipBlockRole, ShipMaterialConfig, ThrusterActuationReport,
    ThrusterBlock, ThrusterKind, WingVoxel, anchor_ship_to_world, assemble_ship_from_voxels,
    assemble_ship_from_world, can_anchor_to_world, classify_flight_regime,
    collect_connected_ship_voxels, disassemble_ship_to_world_voxels, ideal_gas_density_kg_m3,
    orientation_from_forward_up, wing_lift_coefficient,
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
pub use pilot_hud::{
    ArtificialHorizon, PilotHudTelemetry, PilotHudViewModel, PilotOrbitalElements,
    PilotOrbitalReadout, PilotSurfaceContext,
};
pub use registry::{BodyRegistry, RegistryCollisionReport};
