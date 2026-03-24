use bitcode::{Decode, Encode};
use cosmos_core::achievement::AchievementId;
use cosmos_core::actor::{ActorPose, ActorProfile};
use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::creature::BodyVariation;
use cosmos_core::item::Inventory;
use cosmos_core::voxel::MaterialId;

pub const CHUNK_KEY_LEN: usize = 12;

#[must_use]
pub fn chunk_coord_key(coord: ChunkCoord) -> [u8; CHUNK_KEY_LEN] {
    let mut key = [0u8; CHUNK_KEY_LEN];
    key[0..4].copy_from_slice(&coord.x.to_be_bytes());
    key[4..8].copy_from_slice(&coord.y.to_be_bytes());
    key[8..12].copy_from_slice(&coord.z.to_be_bytes());
    key
}

#[must_use]
pub fn world_pos_key(pos: WorldPos) -> [u8; CHUNK_KEY_LEN] {
    let (chunk, local) = pos.to_chunk_and_local();
    let mut key = chunk_coord_key(chunk);
    key[9] = local.x;
    key[10] = local.y;
    key[11] = local.z;
    key
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ChunkRecord {
    pub coord: ChunkCoord,
    pub compressed_chunk: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ScriptRecord {
    pub source_code: Vec<u8>,
    pub wasm_bytes: Vec<u8>,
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

#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct PlayerRecord {
    pub position: WorldPos,
    pub inventory: Inventory,
    pub selected_slot: usize,
    pub stats: PlayerStatsRecord,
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
    use cosmos_core::item::Inventory;

    use super::{
        CHUNK_KEY_LEN, ChatRecord, ChunkRecord, CreatureNeedsRecord, CreatureRecord,
        PlayerAchievementRecord, PlayerRecord, PlayerStatsRecord, ScriptKey, ScriptRecord,
        chunk_coord_key, world_pos_key,
    };

    #[test]
    fn records_round_trip_with_bitcode() {
        let chunk = ChunkRecord {
            coord: ChunkCoord { x: 1, y: 2, z: 3 },
            compressed_chunk: vec![1, 2, 3],
        };
        let script = ScriptRecord {
            source_code: b"print('hi')".to_vec(),
            wasm_bytes: vec![0, 97, 115, 109],
        };
        let chat = ChatRecord {
            timestamp_millis: 42,
            sender: "lexoliu".to_owned(),
            content: "hello".to_owned(),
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
            CHUNK_KEY_LEN
        );
    }
}
