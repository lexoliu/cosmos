use cosmos_core::actor::ActorPose;
use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::creature::{BodyVariation, DropEntry};
use cosmos_core::direction::Direction;
use cosmos_core::identity::{DisplayName, IdentityCode};
use cosmos_core::script::{ComputeChip, PythonSource, ScriptProgram, WasmComponent};
use cosmos_net::{
    AUTH_CHALLENGE_BYTES, AuthRequest, ChunkDataPacket, ClientPacket, CreatureDeath, CreatureSpawn,
    CreatureUpdate, PlayerId, PlayerPresence, ScriptData, ServerFrame, ServerPacket, SessionId,
    StreamChannel, StreamRoute, Tick,
};
use ed25519_dalek::SigningKey;

fn sample_auth(seed: u8) -> AuthRequest {
    AuthRequest::signed(
        &SigningKey::from_bytes(&[seed; 32]),
        DisplayName::new(format!("player-{seed}")).expect("display name"),
        [0; AUTH_CHALLENGE_BYTES],
        u64::from(seed),
        None,
    )
}

#[test]
fn chunk_packet_round_trips_through_lz4_helper() {
    let packet =
        ChunkDataPacket::from_uncompressed(ChunkCoord { x: 1, y: 2, z: 3 }, b"chunk-bytes");
    let decoded = packet.decompress().expect("decompress chunk bytes");
    assert_eq!(decoded, b"chunk-bytes");
}

#[test]
fn packet_constructor_helpers_match_expected_variants() {
    assert!(matches!(
        ClientPacket::hello(SessionId(7), 1, sample_auth(7)),
        ClientPacket::Hello { .. }
    ));
    assert!(matches!(
        ClientPacket::chat("hi"),
        ClientPacket::ChatSend { .. }
    ));
    assert!(matches!(
        ServerPacket::welcome(1),
        ServerPacket::Welcome { .. }
    ));
    assert!(matches!(
        ServerPacket::auth_challenge([0; AUTH_CHALLENGE_BYTES]),
        ServerPacket::AuthChallenge { .. }
    ));
    assert!(matches!(
        ServerPacket::pong(Tick(4)),
        ServerPacket::Pong { .. }
    ));
}

#[test]
fn stream_routes_stay_consistent_with_channel_classes() {
    let reliable = StreamRoute::for_channel(StreamChannel::Scripts);
    let achievements = ServerPacket::AchievementUnlock {
        achievement_id: "lumberjack".into(),
    }
    .into_routed();
    let script_data = ServerPacket::ScriptData {
        script: ScriptData {
            pos: cosmos_core::coord::WorldPos { x: 0, y: 0, z: 0 },
            chip: ComputeChip::StoneLogic,
            running: false,
            editor_buffer: "pass".into(),
            program: ScriptProgram::Python(PythonSource {
                source_text: "pass".into(),
            }),
        },
    }
    .into_routed();
    let unordered = StreamRoute::for_channel(StreamChannel::ChunkData);
    let unreliable = StreamRoute::for_channel(StreamChannel::Voice);
    let creature_update = ServerPacket::CreatureUpdate(CreatureUpdate {
        creature_id: 9,
        pose: ActorPose {
            position: WorldPos { x: 1, y: 2, z: 3 },
            facing: Direction::PosX,
            eye_height: 1.0,
        },
        health: 12.0,
        hunger: 0.5,
        fear: 0.2,
        fatigue: 0.1,
    })
    .into_routed();
    assert_eq!(reliable.stream_index, 0);
    assert_eq!(achievements.route.channel, StreamChannel::Achievements);
    assert_eq!(script_data.route.channel, StreamChannel::Scripts);
    assert_eq!(creature_update.route.channel, StreamChannel::EntityState);
    assert_eq!(unordered.stream_index, 1);
    assert_eq!(unreliable.stream_index, 2);
}

#[test]
fn creature_packets_round_trip_through_bitcode() {
    let spawn = ServerPacket::CreatureSpawn(CreatureSpawn {
        creature_id: 7,
        species_name: "wolf".into(),
        pose: ActorPose {
            position: WorldPos { x: 4, y: 5, z: 6 },
            facing: Direction::NegZ,
            eye_height: 1.2,
        },
        material: 11,
        variation: BodyVariation {
            color_jitter: 0.15,
            size_scale: [0.9, 1.1],
        },
        health: 24.0,
    });
    let death = ServerPacket::CreatureDeath(CreatureDeath {
        creature_id: 7,
        pose: ActorPose {
            position: WorldPos { x: 4, y: 5, z: 6 },
            facing: Direction::NegZ,
            eye_height: 1.2,
        },
        drops: vec![DropEntry {
            material: 3,
            count: 2,
            chance: 1.0,
        }],
    });

    let spawn_round_trip = ServerPacket::decode(&spawn.encode()).expect("decode creature spawn");
    let death_round_trip = ServerPacket::decode(&death.encode()).expect("decode creature death");
    assert!(matches!(
        spawn_round_trip,
        ServerPacket::CreatureSpawn(packet)
            if packet.creature_id == 7 && packet.species_name == "wolf"
    ));
    assert!(matches!(
        death_round_trip,
        ServerPacket::CreatureDeath(packet)
            if packet.creature_id == 7 && packet.drops.len() == 1
    ));
}

#[test]
fn server_frames_coalesce_packets_by_channel_and_round_trip() {
    let frame = ServerFrame::from_routed_packets(
        Tick(9),
        [
            ServerPacket::welcome(1).into_routed(),
            ServerPacket::PlayerRoster {
                players: vec![PlayerPresence {
                    player: PlayerId(3),
                    identity_code: IdentityCode::from_bytes([3; 8]),
                    display_name: "player-3".into(),
                }],
            }
            .into_routed(),
            ServerPacket::CreatureSpawn(CreatureSpawn {
                creature_id: 3,
                species_name: "boar".into(),
                pose: ActorPose {
                    position: WorldPos { x: 8, y: 9, z: 10 },
                    facing: Direction::PosZ,
                    eye_height: 1.1,
                },
                material: 12,
                variation: BodyVariation {
                    color_jitter: 0.1,
                    size_scale: [0.95, 1.05],
                },
                health: 18.0,
            })
            .into_routed(),
            ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                pos: WorldPos { x: 8, y: 9, z: 10 },
                material: 12,
            })
            .into_routed(),
        ],
    );

    assert_eq!(frame.tick, Tick(9));
    assert_eq!(frame.chat.len(), 2);
    assert_eq!(frame.entity_state.len(), 1);
    assert_eq!(frame.voxel_ops.len(), 1);

    let decoded = ServerFrame::decode(&frame.encode()).expect("decode server frame");
    let routed = decoded.into_routed_packets();
    assert_eq!(routed.len(), 4);
    assert_eq!(routed[0].route.channel, StreamChannel::Chat);
    assert_eq!(routed[1].route.channel, StreamChannel::Chat);
    assert_eq!(routed[2].route.channel, StreamChannel::VoxelOps);
    assert_eq!(routed[3].route.channel, StreamChannel::EntityState);
}

#[test]
fn script_packets_round_trip_split_python_and_wasm_programs() {
    let python_source = "def tick():\n    return 0\n";
    let python_save = ClientPacket::ScriptSave {
        id: cosmos_net::ScriptId(17),
        pos: WorldPos { x: 3, y: 4, z: 5 },
        editor_buffer: python_source.into(),
        program: ScriptProgram::Python(PythonSource {
            source_text: python_source.into(),
        }),
    };
    assert_eq!(python_save.route().channel, StreamChannel::Scripts);
    let python_round_trip =
        ClientPacket::decode(&python_save.encode()).expect("decode python script save");
    assert!(matches!(
        python_round_trip,
        ClientPacket::ScriptSave {
            editor_buffer,
            program: ScriptProgram::Python(PythonSource { source_text }),
            ..
        } if editor_buffer == python_source && source_text == python_source
    ));

    let wasm_editor = "(component)";
    let wasm_component = vec![0x00, 0x61, 0x73, 0x6d, 0x01];
    let wasm_data = ServerPacket::ScriptData {
        script: ScriptData {
            pos: WorldPos { x: 6, y: 7, z: 8 },
            chip: ComputeChip::CryoCompute,
            running: true,
            editor_buffer: wasm_editor.into(),
            program: ScriptProgram::Wasm(WasmComponent {
                component_bytes: wasm_component.clone(),
            }),
        },
    };
    assert_eq!(wasm_data.route().channel, StreamChannel::Scripts);
    let wasm_round_trip =
        ServerPacket::decode(&wasm_data.encode()).expect("decode wasm script data");
    assert!(matches!(
        wasm_round_trip,
        ServerPacket::ScriptData {
            script: ScriptData {
                editor_buffer,
                program: ScriptProgram::Wasm(WasmComponent { component_bytes }),
                ..
            }
        } if editor_buffer == wasm_editor && component_bytes == wasm_component
    ));
}
