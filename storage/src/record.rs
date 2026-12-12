use bitcode::{Decode, Encode};
use cosmos_core::achievement::AchievementId;
use cosmos_core::actor::{ActorPose, ActorProfile};
use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::creature::BodyVariation;
use cosmos_core::item::{Inventory, ItemStack};
use cosmos_core::script::{ComputeChip, ScriptProgram};
use cosmos_core::voxel::MaterialId;

pub const CHUNK_KEY_LEN: usize = 12;
pub const WORLD_POS_KEY_LEN: usize = 15;

#[must_use]
pub fn chunk_coord_key(coord: ChunkCoord) -> [u8; CHUNK_KEY_LEN] {
    let mut key = [0u8; CHUNK_KEY_LEN];
    key[0..4].copy_from_slice(&coord.x.to_be_bytes());
    key[4..8].copy_from_slice(&coord.y.to_be_bytes());
    key[8..12].copy_from_slice(&coord.z.to_be_bytes());
    key
}

#[must_use]
pub fn world_pos_key(pos: WorldPos) -> [u8; WORLD_POS_KEY_LEN] {
    let (chunk, local) = pos.to_chunk_and_local();
    let mut key = [0u8; WORLD_POS_KEY_LEN];
    key[0..CHUNK_KEY_LEN].copy_from_slice(&chunk_coord_key(chunk));
    key[12] = local.x;
    key[13] = local.y;
    key[14] = local.z;
    key
}

#[must_use]
pub fn world_pos_from_key(key: [u8; WORLD_POS_KEY_LEN]) -> WorldPos {
    let chunk = ChunkCoord {
        x: i32::from_be_bytes([key[0], key[1], key[2], key[3]]),
        y: i32::from_be_bytes([key[4], key[5], key[6], key[7]]),
        z: i32::from_be_bytes([key[8], key[9], key[10], key[11]]),
    };
    let local = cosmos_core::coord::LocalPos::new(key[12], key[13], key[14]);
    chunk.to_world_pos(local)
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ChunkRecord {
    pub coord: ChunkCoord,
    pub compressed_chunk: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ScriptDiskPageRecord {
    pub addr: u64,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ScriptRecord {
    pub id: u64,
    pub pos: WorldPos,
    pub chip: ComputeChip,
    pub editor_buffer: Vec<u8>,
    pub program: ScriptProgram,
    pub compiled_cache: Option<Vec<u8>>,
    pub disk_pages: Vec<ScriptDiskPageRecord>,
    pub running: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct MachineRecord {
    pub pos: WorldPos,
    pub material: MaterialId,
    pub recipe: Option<u16>,
    pub progress: u32,
    pub input_buffer: Vec<ItemStack>,
    pub output_buffer: Vec<ItemStack>,
    pub powered: bool,
    pub temperature: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ChatRecord {
    pub timestamp_millis: u64,
    pub sender: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct PlayerAchievementRecord {
    pub unlocked: Vec<AchievementId>,
    pub progress: Vec<(AchievementId, u64)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub struct CreatureNeedsRecord {
    pub hunger_milli: u16,
    pub thirst_milli: u16,
    pub fear_milli: u16,
    pub fatigue_milli: u16,
}

#[derive(Debug, Clone, PartialEq, Encode, Decode)]
pub struct CreatureRecord {
    pub id: u64,
    pub species_name: String,
    pub pose: ActorPose,
    pub profile: ActorProfile,
    pub material: MaterialId,
    pub home: WorldPos,
    pub health: f32,
    pub needs: CreatureNeedsRecord,
    pub patrol_index: usize,
    pub variation: BodyVariation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub struct PlayerStatsRecord {
    pub health: u16,
    pub hunger: u16,
    pub oxygen: u16,
    pub body_temperature: u16,
    pub radiation: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub struct PlayerBodyPartRecord {
    pub health: u16,
    pub material: MaterialId,
}

impl PlayerBodyPartRecord {
    #[must_use]
    pub const fn new(health: u16, material: MaterialId) -> Self {
        Self { health, material }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub struct PlayerBodyRecord {
    pub head: PlayerBodyPartRecord,
    pub torso: PlayerBodyPartRecord,
    pub left_arm: PlayerBodyPartRecord,
    pub right_arm: PlayerBodyPartRecord,
    pub left_leg: PlayerBodyPartRecord,
    pub right_leg: PlayerBodyPartRecord,
}

impl PlayerBodyRecord {
    #[must_use]
    pub const fn uniform(part: PlayerBodyPartRecord) -> Self {
        Self {
            head: part,
            torso: part,
            left_arm: part,
            right_arm: part,
            left_leg: part,
            right_leg: part,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct PlayerRecord {
    pub position: WorldPos,
    pub inventory: Inventory,
    pub selected_slot: usize,
    pub stats: PlayerStatsRecord,
    pub body: PlayerBodyRecord,
    pub achievements: PlayerAchievementRecord,
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ScriptKey {
    pub pos: WorldPos,
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::direction::Direction;
    use cosmos_core::item::{Inventory, ItemStack};
    use cosmos_core::script::{ComputeChip, PythonSource, ScriptProgram, WasmComponent};

    use super::{
        CHUNK_KEY_LEN, ChatRecord, ChunkRecord, CreatureNeedsRecord, CreatureRecord, MachineRecord,
        PlayerAchievementRecord, PlayerBodyPartRecord, PlayerBodyRecord, PlayerRecord,
        PlayerStatsRecord, ScriptKey, ScriptRecord, WORLD_POS_KEY_LEN, chunk_coord_key,
        world_pos_from_key, world_pos_key,
    };

    fn make_python_script_record(source: &str) -> ScriptRecord {
        ScriptRecord {
            id: 23,
            pos: WorldPos { x: -4, y: 12, z: 8 },
            chip: ComputeChip::SiliconControl,
            editor_buffer: source.as_bytes().to_vec(),
            program: ScriptProgram::Python(PythonSource {
                source_text: source.into(),
            }),
            compiled_cache: None,
            disk_pages: Vec::new(),
            running: false,
        }
    }

    #[test]
    fn records_round_trip_with_bitcode() {
        let chunk = ChunkRecord {
            coord: ChunkCoord { x: 1, y: 2, z: 3 },
            compressed_chunk: vec![1, 2, 3],
        };
        let script = ScriptRecord {
            id: 17,
            pos: WorldPos { x: 4, y: 5, z: 6 },
            chip: ComputeChip::CryoCompute,
            editor_buffer: b"(module)".to_vec(),
            program: ScriptProgram::Wasm(WasmComponent {
                component_bytes: vec![0, 97, 115, 109],
            }),
            compiled_cache: Some(vec![1, 2, 3]),
            disk_pages: Vec::new(),
            running: true,
        };
        let chat = ChatRecord {
            timestamp_millis: 42,
            sender: "lexoliu".to_owned(),
            content: "hello".to_owned(),
        };
        let machine = MachineRecord {
            pos: WorldPos { x: 2, y: 3, z: 4 },
            material: 6,
            recipe: Some(1),
            progress: 77,
            input_buffer: vec![ItemStack {
                item: 8,
                count: 2,
                durability: None,
            }],
            output_buffer: vec![ItemStack {
                item: 3,
                count: 1,
                durability: None,
            }],
            powered: true,
            temperature: 912,
        };
        let creature = CreatureRecord {
            id: 9,
            species_name: "wolf".into(),
            pose: cosmos_core::actor::ActorPose {
                position: WorldPos { x: 7, y: 8, z: 9 },
                facing: Direction::PosZ,
                eye_height: 1.0,
            },
            profile: cosmos_core::actor::ActorProfile {
                movement: cosmos_core::actor::MovementProfile {
                    speed: 4.0,
                    can_translate: true,
                    can_step_over_solids: true,
                },
                sensors: cosmos_core::actor::SensorProfile {
                    sight_range: 32.0,
                    interaction_range: 2.5,
                },
            },
            material: 5,
            home: WorldPos { x: 7, y: 8, z: 9 },
            health: 12.0,
            needs: CreatureNeedsRecord {
                hunger_milli: 200,
                thirst_milli: 300,
                fear_milli: 100,
                fatigue_milli: 150,
            },
            patrol_index: 2,
            variation: cosmos_core::creature::BodyVariation {
                color_jitter: 0.2,
                size_scale: [0.9, 1.1],
            },
        };
        let player = PlayerRecord {
            position: WorldPos {
                x: 10,
                y: 11,
                z: 12,
            },
            inventory: Inventory::new(27),
            selected_slot: 3,
            stats: PlayerStatsRecord {
                health: 100,
                hunger: 80,
                oxygen: 90,
                body_temperature: 76,
                radiation: 4,
            },
            body: PlayerBodyRecord {
                head: PlayerBodyPartRecord {
                    health: 95,
                    material: 1,
                },
                torso: PlayerBodyPartRecord {
                    health: 88,
                    material: 2,
                },
                left_arm: PlayerBodyPartRecord {
                    health: 70,
                    material: 3,
                },
                right_arm: PlayerBodyPartRecord {
                    health: 67,
                    material: 4,
                },
                left_leg: PlayerBodyPartRecord {
                    health: 92,
                    material: 5,
                },
                right_leg: PlayerBodyPartRecord {
                    health: 84,
                    material: 6,
                },
            },
            achievements: PlayerAchievementRecord {
                unlocked: vec![cosmos_core::achievement::AchievementId::new("lumberjack")],
                progress: vec![(
                    cosmos_core::achievement::AchievementId::new("lumberjack"),
                    1,
                )],
            },
        };
        let key = ScriptKey {
            pos: WorldPos { x: 4, y: 5, z: 6 },
        };

        let chunk_bytes = bitcode::encode(&chunk);
        let script_bytes = bitcode::encode(&script);
        let chat_bytes = bitcode::encode(&chat);
        let machine_bytes = bitcode::encode(&machine);
        let creature_bytes = bitcode::encode(&creature);
        let player_bytes = bitcode::encode(&player);
        let key_bytes = bitcode::encode(&key);

        assert_eq!(
            bitcode::decode::<ChunkRecord>(&chunk_bytes).expect("decode chunk"),
            chunk
        );
        assert_eq!(
            bitcode::decode::<ScriptRecord>(&script_bytes).expect("decode script"),
            script
        );
        assert_eq!(
            bitcode::decode::<ChatRecord>(&chat_bytes).expect("decode chat"),
            chat
        );
        assert_eq!(
            bitcode::decode::<MachineRecord>(&machine_bytes).expect("decode machine"),
            machine
        );
        assert_eq!(
            bitcode::decode::<CreatureRecord>(&creature_bytes).expect("decode creature"),
            creature
        );
        assert_eq!(
            bitcode::decode::<PlayerRecord>(&player_bytes).expect("decode player"),
            player
        );
        assert_eq!(
            bitcode::decode::<ScriptKey>(&key_bytes).expect("decode key"),
            key
        );
    }

    #[test]
    fn coordinate_keys_have_stable_width() {
        assert_eq!(
            chunk_coord_key(ChunkCoord { x: 1, y: 2, z: 3 }).len(),
            CHUNK_KEY_LEN
        );
        assert_eq!(
            world_pos_key(WorldPos { x: 4, y: 5, z: 6 }).len(),
            WORLD_POS_KEY_LEN
        );
        let pos = WorldPos { x: 4, y: 5, z: 6 };
        assert_eq!(world_pos_from_key(world_pos_key(pos)), pos);
    }

    #[test]
    fn python_script_records_round_trip_with_bitcode() {
        let source = "def tick():\n    return 0\n";
        let script = make_python_script_record(source);

        let decoded = bitcode::decode::<ScriptRecord>(&bitcode::encode(&script))
            .expect("decode python script");

        assert_eq!(decoded, script);
        assert!(matches!(
            decoded.program,
            ScriptProgram::Python(PythonSource { source_text }) if source_text == source
        ));
    }
}
