//! Authoritative multiplayer networking, QUIC multi-stream & RFC 9221 Datagram transport,
//! full 32-byte Ed25519 access control, spatial interest filtering, 1 Hz time sync,
//! 60 Hz continuous `PlayerBody` prediction/rollback, and server-side anti-cheat validation.

pub mod access;
pub mod actor;
pub mod anticheat;
pub mod endpoint;
pub mod interest;
pub mod prediction;
pub mod protocol;
pub mod scheduler;
pub mod session;
pub mod time_sync;
pub mod transport;

pub use access::{AccessDeniedReason, ServerAccessConfig};
pub use actor::{ChunkActor, ChunkMailbox, ChunkMessage, MailboxDrain, SimKind};
pub use anticheat::{
    AnomalyStats, AntiCheatConfig, AntiCheatViolation, DEFAULT_ANOMALY_KICK_THRESHOLD,
    DEFAULT_MAX_HORIZONTAL_SPEED_MPS, DEFAULT_MAX_REACH_M, DEFAULT_MAX_SCRIPT_OPS_PER_SEC,
    DEFAULT_MAX_SCRIPT_PAYLOAD_BYTES, DEFAULT_MAX_STEP_DISPLACEMENT_M,
    DEFAULT_MAX_VERTICAL_SPEED_MPS, DEFAULT_MAX_VOXEL_OPS_PER_SEC, PlayerAntiCheatValidator,
    RateLimitedAction, check_movement, check_reach,
};
pub use endpoint::{
    ChunkStreamQueue, ClientEndpoint, DEFAULT_DATAGRAM_RECV_BUFFER_BYTES,
    DEFAULT_DATAGRAM_SEND_BUFFER_BYTES, DEFAULT_MAX_CONCURRENT_BIDI_STREAMS,
    DEFAULT_MAX_CONCURRENT_UNI_STREAMS, EndpointError, QuicPeerTransport, ServerEndpoint,
    chunk_distance_sq, cosmos_transport_config,
};
pub use interest::{
    ChunkInterestDiff, DEFAULT_CHUNK_VIEW_RADIUS, DEFAULT_VOICE_RADIUS_M, InterestManager,
    SpatialInterest, chunk_coord_from_dvec3, world_pos_center,
};
pub use prediction::{
    CLIENT_PREDICTION_DT_SECONDS, CLIENT_PREDICTION_HZ, DEFAULT_RECONCILE_EPSILON_M,
    MAX_PREDICTION_HISTORY_TICKS, PREDICTION_SUBSTEPS_PER_SERVER_TICK, PlaneCollider,
    PlayerBodyInput, PlayerBodyState, PlayerMotionParams, PlayerPredictionHistory,
    PlayerWorldCollider, PredictedInput, PredictedState, PredictionHistory, ReconciliationOutcome,
    VoxelViewCollider, step_player_body, step_player_body_server_tick,
};
pub use protocol::{
    AUTH_CHALLENGE_BYTES, AuthError, AuthIdentity, AuthRequest, AuthTimestampPolicy,
    ChunkDataPacket, ChunkSnapshotField, ClientPacket, ControlFrame, CreatureDeath, CreatureSpawn,
    CreatureUpdate, DEFAULT_AUTH_TIMESTAMP_SKEW_MS, DatagramPacket, FramingError,
    MAX_CHUNK_UNCOMPRESSED_BYTES, MAX_DATAGRAM_BYTES, MAX_PREAUTH_FRAME_BYTES,
    MAX_STREAM_FRAME_BYTES, MAX_VOICE_FRAME_BYTES, PacketKind, PlayerId, PlayerPresence,
    PlayerPublicKey, ProtocolError, PublicKeyParseError, RoutedPacket, ScriptData, ScriptId,
    ServerFrame, ServerPacket, SessionId, SignatureBytes, SubscribeRegion, Tick, TimeSync,
    Vec3Wire, VoxelChange, read_bounded_frame, read_control_frame, read_postauth_client_packet,
    read_preauth_client_packet, read_quic_frame, read_server_frame, recv_chunk_uni_stream,
    recv_datagram, rle_decode_u8, rle_decode_u16, rle_encode_u8, rle_encode_u16,
    send_chunk_uni_stream, send_datagram, validate_frame_header, write_bounded_frame,
    write_client_packet, write_control_frame, write_quic_frame, write_server_frame,
};
pub use scheduler::{
    ActorTask, CheckerboardBatch, ChunkColor, LocalScheduler, SchedulerConfig, TickReport,
};
pub use session::{
    AuthenticatedSession, ConnectionPhase, DisconnectCode, HandshakeError, SessionRegistry,
};
pub use time_sync::{
    ClientClockSync, MAX_CLOCK_DRIFT_TICKS, SERVER_TICK_HZ, TIME_SYNC_INTERVAL_TICKS,
    TimeSyncAdjustment, TimeSyncScheduler,
};
pub use transport::{StreamChannel, StreamClass, StreamRoute};
