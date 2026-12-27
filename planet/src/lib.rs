//! Procedural planet generation, world streaming, POIs, vegetation, and shelter gameplay.

/// Shelter detection and player voxel/inventory gameplay helpers.
pub mod gameplay;
/// Deterministic spherical chunk, terrain, cave, and climate generation.
pub mod generator;
/// Planetary definitions, SI validation, and registry loading.
pub mod planet;
/// Deterministic 3D points of interest, BSP ruins, anomalies, and orbital wrecks.
pub mod poi;
/// L-system and space-colonization procedural vegetation generation.
pub mod vegetation;
/// Authoritative planet-backed voxel world wrapper and spawn-area streaming.
pub mod world;

pub use gameplay::{
    DEFAULT_SHELTER_RADIUS, DEFAULT_STARTER_STACK, MIN_SHELTER_VOLUME, SHELTER_STARTER_STACK,
    extract_stack, gather_event_for_material, insert_stack, is_enclosed_air_volume,
    place_voxel_for_player, placement_creates_shelter, remove_voxel_for_player,
    remove_voxel_or_liquid_for_player, starter_inventory, starter_quickbar,
};
pub use generator::{
    generate_chunk, generate_chunks_parallel, resolve_spawn_point, sample_tree_anchors_for_chunk,
};
pub use planet::{
    CaveParams, GRAVITATIONAL_CONSTANT, NoiseParams, PlanetDef, PlanetKind, PlanetLoadError,
    PlanetRegistry, SatelliteDef, SeaIce, SpawnColumn, StaticPlanetDef, StaticSatelliteDef,
    validate_planet_def,
};
pub use poi::{
    AnomalyFieldSample, AnomalyRegion, BspDoorway, BspPillar, BspRoom, BspRuinPlan,
    LOOT_CONTAINER_MATERIAL, MIN_ORBITAL_WRECK_CLEARANCE_M, OrbitalWreckTemplate, POI_REGION_SIZE,
    PoiChunkMetadata, PoiGuardianSpawn, PoiInstance, PoiLootContainer, PoiRegionCoord,
    PoiValidationError, RuinVoxelKind, anomaly_radius_m, anomaly_regions_for_chunk,
    build_orbital_wreck_template, evaluate_anomaly_regions, generate_bsp_ruin_plan,
    generate_orbital_wreck_for_region, generate_poi, orbital_wrecks_for_planet, poi_chunk_metadata,
    poi_instances_for_chunk, query_anomaly_field, validate_poi_registry,
};
pub use vegetation::{
    BranchSegment, LeafCluster, MAX_TREE_EXTENT_M, StaticLSystemDef, StaticLSystemRule,
    StaticVegetationSpeciesDef, TreeAnchor, TreeSkeleton, VegetationLoadError, VegetationRegistry,
    expand_lsystem, generate_tree_skeleton, validate_species_def,
};
pub use world::{GameWorld, SpawnArea};
