//! Integration tests for QUIC network transport, auth, chat, and chunk streaming.

use cosmos::identity::LocalIdentity;
use cosmos::network_client::{RemoteClient, RemoteClientConfig};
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
use cosmos_server::{Server, ServerConfig};
use ed25519_dalek::SigningKey;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::thread::JoinHandle;
use tempfile::tempdir;
use tokio::sync::oneshot;
use tokio::time::{Duration, Instant, timeout};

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
            ServerPacket::EntityUpdate {
                player: PlayerId(3),
                position: cosmos_net::Vec3Wire::new(8.0, 9.0, 10.0),
            }
            .into_routed(),
        ],
    );

    assert_eq!(frame.tick, Tick(9));
    assert_eq!(frame.chat.len(), 2);
    assert_eq!(frame.voxel_ops.len(), 2);
    assert_eq!(frame.entity_state.len(), 1);

    let decoded = ServerFrame::decode(&frame.encode()).expect("decode server frame");
    let routed = decoded.into_routed_packets();
    assert_eq!(routed.len(), 5);
    assert_eq!(routed[0].route.channel, StreamChannel::Chat);
    assert_eq!(routed[1].route.channel, StreamChannel::Chat);
    assert_eq!(routed[2].route.channel, StreamChannel::VoxelOps);
    assert_eq!(routed[3].route.channel, StreamChannel::VoxelOps);
    assert_eq!(routed[4].route.channel, StreamChannel::EntityState);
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

#[tokio::test(flavor = "current_thread")]
async fn remote_client_connects_to_real_server_and_streams_frames() {
    let dir = tempdir().expect("tempdir");
    let server_path = dir.path().join("server.redb");
    let endpoint = Server::bind_endpoint(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .expect("bind server endpoint");
    let server_addr = endpoint.bind_addr;
    let (ready_tx, ready_rx) = oneshot::channel();
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let server_thread = spawn_server(server_path, endpoint, ready_tx, shutdown_rx);

    timeout(Duration::from_secs(120), ready_rx)
        .await
        .expect("server ready timed out")
        .expect("server ready channel closed");

    let identity_path = dir.path().join("client.identity");
    let identity = LocalIdentity::load_or_generate(&identity_path).expect("load local identity");
    let config = RemoteClientConfig::insecure_localhost(
        server_addr,
        SessionId(44),
        ServerConfig::CURRENT_PROTOCOL,
        DisplayName::new("player-44").expect("display name"),
    );
    let mut client = timeout(
        Duration::from_secs(10),
        RemoteClient::connect_insecure(&identity, config),
    )
    .await
    .expect("client connect timed out")
    .expect("connect remote client");

    let hello = recv_frame_until(&mut client, Duration::from_secs(30), |frame| {
        frame.chat.iter().any(|packet| {
            matches!(
                packet,
                ServerPacket::Welcome { protocol }
                    if *protocol == ServerConfig::CURRENT_PROTOCOL
            )
        }) && !frame.entity_state.is_empty()
    })
    .await;
    assert!(hello.chat.iter().any(|packet| matches!(
        packet,
        ServerPacket::Welcome { protocol }
            if *protocol == ServerConfig::CURRENT_PROTOCOL
    )));
    assert_ne!(hello.entity_state, [] as [ServerPacket; 0]);

    client
        .send_packet(&ClientPacket::chat("network hello"))
        .await
        .expect("send chat");
    let chat = recv_frame_until(&mut client, Duration::from_secs(30), |frame| {
        frame.chat.iter().any(|packet| {
            matches!(
                packet,
                ServerPacket::ChatBroadcast { sender_name, content }
                    if sender_name == "player-44" && content == "network hello"
            )
        })
    })
    .await;
    assert!(chat.chat.iter().any(|packet| matches!(
        packet,
        ServerPacket::ChatBroadcast { sender_name, content }
            if sender_name == "player-44" && content == "network hello"
    )));

    client
        .subscribe_region(cosmos_net::SubscribeRegion {
            center: ChunkCoord { x: 0, y: 0, z: 0 },
            radius: 1,
        })
        .await
        .expect("subscribe region");
    let chunks = recv_frame_until(&mut client, Duration::from_secs(30), |frame| {
        !frame.chunk_data.is_empty()
    })
    .await;
    assert_ne!(chunks.chunk_data, [] as [ServerPacket; 0]);
    assert!(
        chunks
            .chunk_data
            .iter()
            .all(|packet| matches!(packet, ServerPacket::ChunkData(_)))
    );

    client.close(b"done");
    shutdown_tx.send(()).expect("signal server shutdown");
    server_thread.join().expect("server thread joined");
}

fn spawn_server(
    server_path: std::path::PathBuf,
    endpoint: cosmos_net::ServerEndpoint,
    ready_tx: oneshot::Sender<()>,
    shutdown_rx: oneshot::Receiver<()>,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build test runtime")
            .block_on(async move {
                let mut server = Server::with_config(server_path, ServerConfig::new(1));
                ready_tx.send(()).expect("signal server ready");
                server
                    .run_with_endpoint(endpoint, None, Some(shutdown_rx))
                    .await
                    .expect("run networked server");
            });
    })
}

async fn recv_frame_until(
    client: &mut RemoteClient,
    timeout_duration: Duration,
    predicate: impl Fn(&ServerFrame) -> bool,
) -> ServerFrame {
    let deadline = Instant::now() + timeout_duration;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(
            remaining > Duration::ZERO,
            "timed out waiting for server frame"
        );
        let frame = timeout(remaining, client.recv_frame())
            .await
            .expect("read frame timed out")
            .expect("read frame")
            .expect("server closed connection before expected frame");
        if predicate(&frame) {
            return frame;
        }
    }
}
