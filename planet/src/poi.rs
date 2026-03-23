use cosmos_core::coord::{CHUNK_SIZE_I64, ChunkCoord, WorldPos};
use cosmos_core::poi::{PoiDef, PoiRegistry, PoiStructure};

use crate::{PlanetDef, PlanetKind};

pub const POI_REGION_SIZE: i64 = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PoiRegionCoord {
    pub x: i32,
    pub z: i32,
}

#[derive(Debug, Clone)]
pub struct PoiInstance<'a> {
    pub def: &'a PoiDef,
    pub origin: WorldPos,
}

pub fn poi_instances_for_chunk<'a>(
    planet: &PlanetDef,
    pois: &'a PoiRegistry,
    coord: ChunkCoord,
) -> Vec<PoiInstance<'a>> {
    let min_world_x = i64::from(coord.x) * CHUNK_SIZE_I64;
    let min_world_z = i64::from(coord.z) * CHUNK_SIZE_I64;
    let max_world_x = min_world_x + CHUNK_SIZE_I64 - 1;
    let max_world_z = min_world_z + CHUNK_SIZE_I64 - 1;
    let min_region_x = div_floor(min_world_x - max_structure_extent(pois), POI_REGION_SIZE);
    let max_region_x = div_floor(max_world_x + max_structure_extent(pois), POI_REGION_SIZE);
    let min_region_z = div_floor(min_world_z - max_structure_extent(pois), POI_REGION_SIZE);
    let max_region_z = div_floor(max_world_z + max_structure_extent(pois), POI_REGION_SIZE);

    let mut instances = Vec::new();
    for region_z in min_region_z..=max_region_z {
        for region_x in min_region_x..=max_region_x {
            let region = PoiRegionCoord {
                x: i32::try_from(region_x).expect("poi region x overflowed i32"),
                z: i32::try_from(region_z).expect("poi region z overflowed i32"),
            };
            if let Some(instance) = generate_poi(planet, pois, region) {
                instances.push(instance);
            }
        }
    }
    instances
}

pub fn generate_poi<'a>(
    planet: &PlanetDef,
    pois: &'a PoiRegistry,
    region: PoiRegionCoord,
) -> Option<PoiInstance<'a>> {
    let selection_roll = unit_hash(planet.seed ^ 0xC02D_AA13_9E37_79B9, region.x, 0, region.z);
    if selection_roll > 0.16 {
        return None;
    }

    let def_name = match planet.planet_kind {
        PlanetKind::Starter => {
            if selection_roll < 0.05 {
                "cave_shrine"
            } else if selection_roll < 0.11 {
                "surface_ruin"
            } else {
                "orbital_wreck"
            }
        }
        PlanetKind::Desert | PlanetKind::Volcanic => {
            if selection_roll < 0.07 {
                "cave_shrine"
            } else {
                "surface_ruin"
            }
        }
        PlanetKind::Frozen => {
            if selection_roll < 0.09 {
                "surface_ruin"
            } else {
                "orbital_wreck"
            }
        }
        PlanetKind::GasGiant | PlanetKind::AsteroidBelt | PlanetKind::Radiation => {
            "radiation_anomaly"
        }
    };
    let def = pois
        .get_by_name(def_name)
        .unwrap_or_else(|| panic!("missing poi definition {def_name}"));

    let min_spacing = i32::try_from(def.min_spacing).expect("poi min spacing overflowed i32");
    let spacing_regions = (min_spacing
        / i32::try_from(POI_REGION_SIZE).expect("poi region size overflowed i32"))
    .max(1);
    if !is_primary_region(planet.seed, region, spacing_regions) {
        return None;
    }

    let base_x = i64::from(region.x) * POI_REGION_SIZE;
    let base_z = i64::from(region.z) * POI_REGION_SIZE;
    let offset_x = i64::from(sample_region_offset(planet.seed ^ 0x51C3_F00D, region, 0));
    let offset_z = i64::from(sample_region_offset(planet.seed ^ 0x7155_1A5E, region, 1));
    let radius = poi_altitude_radius(planet, &def.structure);
    let surface_y = planet.center.y + radius;
    let origin = WorldPos {
        x: base_x + offset_x,
        y: surface_y,
        z: base_z + offset_z,
    };
    Some(PoiInstance { def, origin })
}

fn poi_altitude_radius(planet: &PlanetDef, structure: &PoiStructure) -> i64 {
    match structure {
        PoiStructure::Ruin { height, .. } => planet.radius - i64::from(*height / 2),
        PoiStructure::Cave { .. } => planet.radius - 36,
        PoiStructure::Wreck { .. } => planet.radius + planet.atmosphere_height / 2,
        PoiStructure::Anomaly { .. } => planet.radius + planet.atmosphere_height / 3,
    }
}

fn is_primary_region(seed: u64, region: PoiRegionCoord, spacing_regions: i32) -> bool {
    let cell_x = region.x.div_euclid(spacing_regions);
    let cell_z = region.z.div_euclid(spacing_regions);
    let origin_x = cell_x * spacing_regions;
    let origin_z = cell_z * spacing_regions;
    let offset_x = i32::from(sample_region_offset(
        seed ^ 0x7A11_AB1E,
        PoiRegionCoord {
            x: cell_x,
            z: cell_z,
        },
        0,
    ))
    .rem_euclid(spacing_regions);
    let offset_z = i32::from(sample_region_offset(
        seed ^ 0x55A7_7A77,
        PoiRegionCoord {
            x: cell_x,
            z: cell_z,
        },
        1,
    ))
    .rem_euclid(spacing_regions);
    region.x == origin_x + offset_x && region.z == origin_z + offset_z
}

fn max_structure_extent(pois: &PoiRegistry) -> i64 {
    pois.iter()
        .map(|poi| match &poi.structure {
            PoiStructure::Ruin {
                footprint, height, ..
            } => i64::from(footprint[0].max(footprint[1]).max(*height)),
            PoiStructure::Cave {
                room_count,
                corridor_width,
            } => i64::from(room_count.saturating_mul(12).max(*corridor_width)),
            PoiStructure::Wreck {
                footprint, height, ..
            } => i64::from(footprint[0].max(footprint[1]).max(*height)),
            PoiStructure::Anomaly { .. } => 24,
        })
        .max()
        .unwrap_or(0)
}

fn sample_region_offset(seed: u64, region: PoiRegionCoord, salt: i32) -> i32 {
    let roll = unit_hash(seed, region.x, salt, region.z);
    (roll * POI_REGION_SIZE as f32).floor() as i32
}

fn unit_hash(seed: u64, x: i32, y: i32, z: i32) -> f32 {
    let mut hash = seed
        ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (z as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    hash ^= hash >> 30;
    hash = hash.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    hash ^= hash >> 27;
    hash = hash.wrapping_mul(0x94D0_49BB_1331_11EB);
    hash ^= hash >> 31;
    (hash as f64 / u64::MAX as f64) as f32
}

fn div_floor(value: i64, divisor: i64) -> i64 {
    value.div_euclid(divisor)
}

#[cfg(test)]
mod tests {
    use cosmos_core::poi::PoiRegistry;

    use super::{POI_REGION_SIZE, PoiRegionCoord, generate_poi, poi_instances_for_chunk};
    use crate::PlanetRegistry;
    use cosmos_core::coord::ChunkCoord;

    fn planets() -> PlanetRegistry {
        PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/planets.toml"
        )))
        .expect("parse planets.toml")
    }

    fn pois() -> PoiRegistry {
        PoiRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/pois.toml"
        )))
        .expect("parse pois.toml")
    }

    #[test]
    fn poi_generation_is_deterministic_per_region() {
        let planets = planets();
        let planet = planets.get_by_name("start").expect("start planet");
        let pois = pois();
        let first = generate_poi(planet, &pois, PoiRegionCoord { x: 0, z: 0 })
            .map(|instance| instance.def.name.clone());
        let second = generate_poi(planet, &pois, PoiRegionCoord { x: 0, z: 0 })
            .map(|instance| instance.def.name.clone());
        assert_eq!(first, second);
    }

    #[test]
    fn chunk_queries_neighboring_regions_for_intersections() {
        let planets = planets();
        let planet = planets.get_by_name("start").expect("start planet");
        let pois = pois();
        let coord = ChunkCoord {
            x: i32::try_from(POI_REGION_SIZE / 32).expect("poi region to chunk overflowed i32"),
            y: 7,
            z: 0,
        };
        let instances = poi_instances_for_chunk(planet, &pois, coord);
        assert!(instances.len() <= 9);
    }
}
