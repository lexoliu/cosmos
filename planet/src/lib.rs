pub mod gameplay;
pub mod generator;
pub mod planet;
pub mod poi;
pub mod vegetation;
mod voxel_si;
pub mod world;

pub use gameplay::{
    DEFAULT_SHELTER_RADIUS, DEFAULT_STARTER_STACK, MIN_SHELTER_VOLUME, SHELTER_STARTER_STACK,
    extract_stack, gather_event_for_material, insert_stack, is_enclosed_air_volume,
    place_voxel_for_player, placement_creates_shelter, remove_voxel_for_player, starter_inventory,
    starter_quickbar,
};
pub use generator::{generate_chunk, generate_chunks_parallel, resolve_spawn_point};
pub use planet::{
    CaveParams, GRAVITATIONAL_CONSTANT, NoiseParams, PlanetDef, PlanetKind, PlanetLoadError,
    PlanetRegistry, SatelliteDef, SpawnColumn, StaticPlanetDef, StaticSatelliteDef,
    validate_planet_def,
};
pub use poi::{
    POI_REGION_SIZE, PoiInstance, PoiRegionCoord, generate_poi, poi_instances_for_chunk,
};
pub use vegetation::{
    StaticLSystemDef, StaticLSystemRule, StaticVegetationSpeciesDef, VegetationRegistry,
};
pub use world::{GameWorld, SpawnArea};
