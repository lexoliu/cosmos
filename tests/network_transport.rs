use cosmos_core::coord::ChunkCoord;
use cosmos_net::{
    ChunkDataPacket, ClientPacket, ScriptData, ServerPacket, SessionId, StreamChannel,
    StreamRoute, Tick,
};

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
        ClientPacket::hello(SessionId(7), 1),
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
            source_code: "pass".into(),
            wasm_bytes: vec![0x00, 0x61, 0x73, 0x6d],
        },
    }
    .into_routed();
    let unordered = StreamRoute::for_channel(StreamChannel::ChunkData);
    let unreliable = StreamRoute::for_channel(StreamChannel::Voice);
    assert_eq!(reliable.stream_index, 0);
    assert_eq!(achievements.route.channel, StreamChannel::Achievements);
    assert_eq!(script_data.route.channel, StreamChannel::Scripts);
    assert_eq!(unordered.stream_index, 1);
    assert_eq!(unreliable.stream_index, 2);
}
