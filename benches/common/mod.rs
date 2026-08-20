#![allow(dead_code)]

use cosmos_compiled_assets as compiled_assets;
use cosmos_core::coord::{CHUNK_SIZE, CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::material::{MaterialDef, MaterialRegistry, Phase};
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_net::{
    ChunkDataPacket, PlayerId, ServerFrame, ServerPacket, Tick, Vec3Wire, VoxelChange,
};
use cosmos_planet::generate_chunk;
use cosmos_voxel::{ChunkData, VoxelWorld};

pub fn first_material_id(
    materials: &MaterialRegistry,
    predicate: impl Fn(&MaterialDef) -> bool,
) -> MaterialId {
    let mut id: MaterialId = 1;
    loop {
        match materials.get(id) {
            Some(material) if predicate(material) => return id,
            Some(_) => {
                id = id
                    .checked_add(1)
                    .expect("material id space exhausted while searching registry");
            }
            None => panic!("no material matched benchmark selection predicate"),
        }
    }
}

pub fn generated_chunk(coord: ChunkCoord) -> ChunkData {
    let planets = compiled_assets::planets();
    let biomes = compiled_assets::biomes();
    let vegetation = compiled_assets::vegetation();
    let pois = compiled_assets::pois();
    let planet = planets
        .get_by_name("start")
        .expect("start planet definition");
    generate_chunk(planet, &biomes, &vegetation, &pois, coord)
}

pub fn patterned_chunk(coord: ChunkCoord) -> ChunkData {
    let materials = compiled_assets::materials();
    let primary = first_material_id(&materials, |material| {
        material.phase_at_293k == Phase::Solid && !material.granular
    });
    let secondary = first_material_id(&materials, |material| material.granular);
    let liquid = first_material_id(&materials, |material| {
        material.phase_at_293k == Phase::Liquid
    });
    let mut chunk = ChunkData::new(coord);
    for index in 0..CHUNK_VOLUME {
        let local = LocalPos::from_index(index);
        let material = if index % 19 == 0 { secondary } else { primary };
        let voxel = if index % 23 == 0 {
            Voxel {
                material: liquid,
                fluid_type: u8::try_from(liquid).expect("liquid material id overflowed u8"),
                fluid_level: u8::MAX / 2,
                temperature: 333,
                pressure: 12,
            }
        } else {
            Voxel {
                material,
                temperature: 293
                    + u16::try_from(index % 11).expect("temperature offset overflowed u16"),
                ..Voxel::VACUUM
            }
        };
        let _ = chunk.set(local, voxel);
    }
    chunk
}

pub fn uniform_chunk(coord: ChunkCoord) -> ChunkData {
    let materials = compiled_assets::materials();
    let solid = first_material_id(&materials, |material| {
        material.phase_at_293k == Phase::Solid && !material.granular
    });
    let mut chunk = ChunkData::new(coord);
    chunk.fill_material(solid);
    chunk
}

pub fn sample_server_frame() -> ServerFrame {
    let chunk = patterned_chunk(ChunkCoord { x: 2, y: 0, z: -1 });
    let chunk_packet = ChunkDataPacket::encode_chunk(&chunk).expect("encode benchmark chunk");
    ServerFrame::from_routed_packets(
        Tick(42),
        [
            ServerPacket::ChatBroadcast {
                sender_name: "benchmark".to_owned(),
                content: "frame payload".to_owned(),
            }
            .into_routed(),
            ServerPacket::VoxelChange(VoxelChange {
                pos: WorldPos { x: 9, y: 17, z: -4 },
                material: chunk.material[0],
            })
            .into_routed(),
            ServerPacket::ChunkData(chunk_packet).into_routed(),
            ServerPacket::EntityUpdate {
                player: PlayerId(7),
                position: Vec3Wire::new(9.0, 17.0, -4.0),
            }
            .into_routed(),
            ServerPacket::ScriptOutput {
                pos: WorldPos { x: 8, y: 18, z: -4 },
                text: "tick complete".to_owned(),
            }
            .into_routed(),
            ServerPacket::AchievementUnlock {
                achievement_id: "automation_pioneer".to_owned(),
            }
            .into_routed(),
        ],
    )
}

pub fn populated_simulation_world() -> (VoxelWorld, Vec<ChunkCoord>, MaterialRegistry) {
    let materials = compiled_assets::materials();
    let solid = first_material_id(&materials, |material| {
        material.phase_at_293k == Phase::Solid && !material.granular
    });
    let granular = first_material_id(&materials, |material| material.granular);
    let liquid = first_material_id(&materials, |material| {
        material.phase_at_293k == Phase::Liquid
    });
    let active = vec![
        ChunkCoord { x: 0, y: 0, z: 0 },
        ChunkCoord { x: 1, y: 0, z: 0 },
        ChunkCoord { x: 0, y: 0, z: 1 },
        ChunkCoord { x: 1, y: 0, z: 1 },
    ];
    let mut world = VoxelWorld::new();
    for &coord in &active {
        for z in 0..CHUNK_SIZE {
            for x in 0..CHUNK_SIZE {
                for y in 0..6 {
                    let world_pos = coord.to_world_pos(LocalPos::new(
                        u8::try_from(x).expect("x benchmark coordinate overflowed u8"),
                        u8::try_from(y).expect("y benchmark coordinate overflowed u8"),
                        u8::try_from(z).expect("z benchmark coordinate overflowed u8"),
                    ));
                    let material = if y <= 1 { solid } else { granular };
                    let _ = world.set_voxel(
                        world_pos,
                        Voxel {
                            material,
                            temperature: if (x + z) % 2 == 0 { 520 } else { 280 },
                            pressure: 8,
                            ..Voxel::VACUUM
                        },
                    );
                }
                let liquid_pos = coord.to_world_pos(LocalPos::new(
                    u8::try_from(x).expect("x benchmark coordinate overflowed u8"),
                    8,
                    u8::try_from(z).expect("z benchmark coordinate overflowed u8"),
                ));
                let _ = world.set_voxel(
                    liquid_pos,
                    Voxel {
                        material: liquid,
                        fluid_type: u8::try_from(liquid).expect("liquid material id overflowed u8"),
                        fluid_level: u8::MAX,
                        temperature: 320,
                        pressure: 12,
                    },
                );
            }
        }
    }
    world.clear_dirty();
    (world, active, materials)
}
