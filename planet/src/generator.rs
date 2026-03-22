use cosmos_core::coord::{ChunkCoord, LocalPos};
use cosmos_voxel::ChunkData;

use crate::planet::PlanetDef;

pub fn generate_chunk(planet: &PlanetDef, coord: ChunkCoord) -> ChunkData {
    let mut chunk = ChunkData::new(coord);

    for index in 0..cosmos_core::coord::CHUNK_VOLUME {
        let local = LocalPos::from_index(index);
        let world = coord.to_world_pos(local);

        let dx = world.x - planet.center.x;
        let dy = world.y - planet.center.y;
        let dz = world.z - planet.center.z;
        let dist2 = dx * dx + dy * dy + dz * dz;
        let radius = planet.radius;
        let radius2 = radius * radius;

        let material = if dist2 <= radius2 / 9 {
            planet.core_material
        } else if dist2 <= (radius - 5).max(0).pow(2) {
            planet.subsurface_material
        } else if dist2 <= radius2 {
            planet.surface_material
        } else if let Some(sea_level) = planet.sea_level {
            if world.y <= sea_level && dist2 <= (radius + 12).pow(2) {
                planet.sea_material
            } else {
                0
            }
        } else {
            0
        };

        if material != 0 {
            let mut voxel = chunk.get(local);
            voxel.material = material;
            chunk.set(local, voxel);
        }
    }

    chunk
}

pub fn generate_chunks<'a>(
    planet: &'a PlanetDef,
    coords: impl IntoIterator<Item = ChunkCoord> + 'a,
) -> impl Iterator<Item = ChunkData> + 'a {
    coords.into_iter().map(move |coord| generate_chunk(planet, coord))
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::ChunkCoord;

    use crate::{generate_chunk, generate_chunks, PlanetRegistry};

    #[test]
    fn generation_is_deterministic_for_same_chunk() {
        let registry = PlanetRegistry::from_toml_str(include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../assets/planets.toml")))
            .expect("parse planets.toml");
        let planet = registry.get_by_name("start").expect("start planet");
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let a = generate_chunk(planet, coord);
        let b = generate_chunk(planet, coord);
        assert_eq!(a, b);
    }

    #[test]
    fn batch_generation_count_matches_input() {
        let registry = PlanetRegistry::from_toml_str(include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../assets/planets.toml")))
            .expect("parse planets.toml");
        let planet = registry.get_by_name("start").expect("start planet");
        let coords = vec![
            ChunkCoord { x: 0, y: 0, z: 0 },
            ChunkCoord { x: 1, y: 0, z: 0 },
            ChunkCoord { x: 0, y: 1, z: 0 },
        ];
        let generated = generate_chunks(planet, coords).collect::<Vec<_>>();
        assert_eq!(generated.len(), 3);
    }
}
