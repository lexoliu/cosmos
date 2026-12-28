use std::collections::VecDeque;
use std::fs;
use std::net::SocketAddr;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

use clap::Parser;
use cosmos_compiled_assets as compiled_assets;
use cosmos_core::achievement::{AchievementRegistry, PlayerAchievements};
use cosmos_core::actor::{ActorPose, ActorProfile, MovementProfile, SensorProfile, WorldActor};
use cosmos_core::behavior::behavior_tree_can_attack;
use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::creature::{BodyVariation, CreatureDef, creature_display_material_runtime};
use cosmos_core::crop::CropRegistry;
use cosmos_core::direction::Direction;
use cosmos_core::identity::{
    IdentityCode, PUBLIC_KEY_BYTES, SIGNATURE_BYTES, SignedPlayerIdentity,
};
use cosmos_core::item::{Inventory, ItemRegistry, ItemStack};
use cosmos_core::material::MaterialRegistry;
use cosmos_core::recipe::RecipeRegistry;
use cosmos_core::script::{PythonSource, ScriptProgram, WasmComponent};
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_engine::fauna::{
    FaunaPlayerTarget,
    habitat::{HabitatActor, HabitatBehaviour, HabitatState, HabitatTick, creature_death},
    terrain::{self, HabitatTerrain},
};
use cosmos_engine::{
    AuthoritativeSimulation, SimulationConfig, VoiceAcousticMedium, VoiceListenerState,
    VoiceListenerTarget, VoiceRouting, VoiceSenderState, classify_voice_medium,
};
use cosmos_industry::agriculture::{fertilize_crop, harvest_crop, plant_crop};
use cosmos_industry::mechanical::{set_motor_angular_velocity, set_piston_target};
use cosmos_industry::{
    AgricultureConfig, ChunkAgriData, LogisticsState, MachineRegistry, MachineState,
    MechanicalKind, MechanicalState, SignalNetworkState, SignalVoxelState,
    machine_power_demand_milliwatts, power_satisfaction_milli,
};
pub use cosmos_net::ServerAccessConfig;
use cosmos_net::{
    AUTH_CHALLENGE_BYTES, AuthRequest, AuthTimestampPolicy, ChunkDataPacket, ClientPacket,
    DisconnectCode, FramingError, MAX_PREAUTH_FRAME_BYTES, MAX_STREAM_FRAME_BYTES, PlayerId,
    PlayerPresence, PlayerPublicKey, RoutedPacket, ScriptId, ServerFrame, ServerPacket, SessionId,
    Tick, read_quic_frame, write_quic_frame,
};
use cosmos_planet::{
    GameWorld, PlanetDef, SpawnArea, gather_event_for_material, place_voxel_for_player,
    starter_inventory,
};
use cosmos_script::{
    CellOffset, ComputeChip, ContainerItemSample, CreatureSensorSample, GlobalScriptBudget,
    MachineStatus as ScriptMachineStatus, MechanicalSample, MechanicalSampleKind,
    OrbitContextSample, ProcessorId, ProcessorInstance, SCRIPT_ACTION_RANGE, ScriptEffect,
    ScriptLanguage, ScriptModule, ScriptRuntime, ScriptSource, ScriptTickContext, ScriptTickResult,
    ScriptValidator, SignalSampleKey, ThrusterSample, sensor_distance_ahead,
};
use cosmos_storage::{
    CreatureRecord, MachineRecord, PlayerBodyPartRecord, PlayerBodyRecord, PlayerEquipmentRecord,
    PlayerPubkey, PlayerRecord, PlayerStatsRecord, ScriptDiskPageRecord, ScriptRecord,
    StorageDatabase, encode_chunk_bundle, world_pos_key,
};
use data_encoding::BASE32_NOPAD;
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier};
use quinn::{RecvStream, SendStream};
use rand_core::RngCore;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};
use tokio::time::{Duration, MissedTickBehavior};
use tracing::{info, warn};

/// Simulation tick interval in milliseconds (20 Hz).
pub const SERVER_TICK_MILLIS: u64 = cosmos_engine::TICK_INTERVAL_MILLIS;
/// Interval in ticks between creature population respawn maintenance checks.
pub const CREATURE_RESPAWN_INTERVAL_TICKS: u64 = 180;
/// Interval in ticks between periodic dirty-state persistence flushes.
pub const DIRTY_FLUSH_INTERVAL_TICKS: u64 = 100;
const INVITE_CODE_PREFIX: &str = "INV";
const INVITE_ID_BYTES: usize = 8;
const INVITE_ID_ENCODED_LEN: usize = 13;
const INVITE_PAYLOAD_BYTES: usize = INVITE_ID_BYTES + 8 + PUBLIC_KEY_BYTES;
const INVITE_TOKEN_BYTES: usize = INVITE_PAYLOAD_BYTES + SIGNATURE_BYTES;

#[derive(Debug, Parser)]
struct ServerArgs {
    #[arg(long, default_value = "cosmos-server.redb")]
    storage: PathBuf,
    #[arg(long, default_value_t = 1)]
    prewarm_radius: i32,
    #[arg(long)]
    max_ticks: Option<u64>,
}

// `ServerAccessConfig` is re-exported from `cosmos_net` and authorizes admins, bans,
// and whitelists strictly by full 32-byte Ed25519 public keys (`PlayerPublicKey`).

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct InviteId([u8; INVITE_ID_BYTES]);

impl InviteId {
    fn random(rng: &mut impl RngCore) -> Self {
        let mut bytes = [0_u8; INVITE_ID_BYTES];
        rng.fill_bytes(&mut bytes);
        Self(bytes)
    }

    const fn bytes(self) -> [u8; INVITE_ID_BYTES] {
        self.0
    }

    fn encoded_payload(self) -> String {
        BASE32_NOPAD.encode(&self.0)
    }
}

impl std::fmt::Display for InviteId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let payload = self.encoded_payload();
        write!(f, "{}-{}-{}", &payload[..4], &payload[4..8], &payload[8..])
    }
}

impl FromStr for InviteId {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let compact = value.replace('-', "");
        if compact.len() != INVITE_ID_ENCODED_LEN {
            return Err(format!(
                "invite id payload must be {INVITE_ID_ENCODED_LEN} base32 characters, got {}",
                compact.len()
            ));
        }
        let bytes = BASE32_NOPAD
            .decode(compact.as_bytes())
            .map_err(|_| "invite id contains invalid base32 data".to_owned())?;
        Ok(Self(bytes.try_into().map_err(|_| {
            "invite id contains invalid base32 data".to_owned()
        })?))
    }
}

impl Serialize for InviteId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for InviteId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        value.parse().map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InvitationTokenPayload {
    invite_id: InviteId,
    expires_at_millis: u64,
    server_public_key: [u8; PUBLIC_KEY_BYTES],
}

impl InvitationTokenPayload {
    const fn encode_bytes(self) -> [u8; INVITE_PAYLOAD_BYTES] {
        let mut bytes = [0_u8; INVITE_PAYLOAD_BYTES];
        let invite = self.invite_id.bytes();
        let expires = self.expires_at_millis.to_le_bytes();
        let mut cursor = 0;
        while cursor < INVITE_ID_BYTES {
            bytes[cursor] = invite[cursor];
            cursor += 1;
        }
        let mut expires_index = 0;
        while expires_index < 8 {
            bytes[INVITE_ID_BYTES + expires_index] = expires[expires_index];
            expires_index += 1;
        }
        let mut key_index = 0;
        while key_index < PUBLIC_KEY_BYTES {
            bytes[INVITE_ID_BYTES + 8 + key_index] = self.server_public_key[key_index];
            key_index += 1;
        }
        bytes
    }

    fn decode_bytes(bytes: [u8; INVITE_PAYLOAD_BYTES]) -> Self {
        let invite_id = InviteId(
            bytes[..INVITE_ID_BYTES]
                .try_into()
                .expect("invite id payload must match exact byte length"),
        );
        let expires_at_millis = u64::from_le_bytes(
            bytes[INVITE_ID_BYTES..INVITE_ID_BYTES + 8]
                .try_into()
                .expect("invite expiry payload must match exact byte length"),
        );
        let server_public_key = bytes[INVITE_ID_BYTES + 8..]
            .try_into()
            .expect("invite public key payload must match exact byte length");
        Self {
            invite_id,
            expires_at_millis,
            server_public_key,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ServerInvitationRecord {
    invite_id: InviteId,
    issued_for: String,
    expires_at_millis: u64,
    remaining_uses: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
struct ServerFileInvitationConfig {
    expiry_hours: u64,
    use_limit: u32,
    active: Vec<ServerInvitationRecord>,
}

impl Default for ServerFileInvitationConfig {
    fn default() -> Self {
        Self {
            expiry_hours: 24 * 7,
            use_limit: 1,
            active: Vec::new(),
        }
    }
}

/// World persistence and backup retention configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerWorldConfig {
    auto_save_interval_seconds: u64,
    backup_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
struct ServerFileServerConfig {
    name: String,
    max_players: u32,
    tick_rate: u32,
    view_distance: u32,
    pvp: bool,
    game_mode: ServerPlayerMode,
}

impl Default for ServerFileServerConfig {
    fn default() -> Self {
        Self {
            name: "My Cosmos Server".to_owned(),
            max_players: 32,
            tick_rate: 20,
            view_distance: 8,
            pvp: true,
            game_mode: ServerPlayerMode::Survival,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
struct ServerFilePerformanceConfig {
    max_creatures: usize,
    creature_view_distance: u32,
    pathfinding_budget: u32,
}

impl Default for ServerFilePerformanceConfig {
    fn default() -> Self {
        Self {
            max_creatures: cosmos_engine::fauna::DEFAULT_POPULATION_CAP,
            creature_view_distance: 64,
            pathfinding_budget: 50_000,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
struct ServerFileConfig {
    #[serde(default)]
    server: ServerFileServerConfig,
    #[serde(default)]
    access: ServerAccessConfig,
    #[serde(default)]
    world: ServerWorldConfig,
    #[serde(default)]
    performance: ServerFilePerformanceConfig,
    #[serde(default)]
    invitations: ServerFileInvitationConfig,
}

impl Default for ServerWorldConfig {
    fn default() -> Self {
        Self {
            auto_save_interval_seconds: 300,
            backup_count: 5,
        }
    }
}

/// Configuration for initializing and running an authoritative [`Server`].
#[derive(Debug, Clone, PartialEq)]
pub struct ServerConfig {
    protocol: u32,
    prewarm_radius: i32,
    max_players: NonZeroU32,
    tick_rate_hz: NonZeroU32,
    script_budget: GlobalScriptBudget,
    voice_routing: VoiceRouting,
    default_player_mode: ServerPlayerMode,
    pvp_enabled: bool,
    access: ServerAccessConfig,
    world: ServerWorldConfig,
}

impl ServerConfig {
    /// Current network protocol version expected from connecting clients.
    pub const CURRENT_PROTOCOL: u32 = 2;

    /// Chunks to prewarm around spawn. Horizontal reach follows the configured
    /// view distance; vertical reach stays short because players stand on a
    /// planet surface, not in the middle of a cube of terrain.
    ///
    /// # Panics
    ///
    /// Panics if `prewarm_radius` is negative.
    #[must_use]
    pub fn spawn_area(&self) -> SpawnArea {
        let horizontal = u8::try_from(self.prewarm_radius)
            .expect("server view distance must be non-negative")
            .min(SpawnArea::MAX_HORIZONTAL_RADIUS);
        SpawnArea::new(horizontal, horizontal.min(SpawnArea::MAX_VERTICAL_RADIUS))
    }

    /// Creates a [`ServerConfig`] with default settings and the given prewarm chunk radius.
    ///
    /// # Panics
    ///
    /// Never panics; internal non-zero defaults are statically valid.
    #[must_use]
    pub fn new(prewarm_radius: i32) -> Self {
        Self {
            protocol: Self::CURRENT_PROTOCOL,
            prewarm_radius,
            max_players: NonZeroU32::new(32).expect("default max players must be non-zero"),
            tick_rate_hz: NonZeroU32::new(20).expect("default tick rate must be non-zero"),
            script_budget: GlobalScriptBudget {
                fuel_ceiling_per_tick: 1_000_000,
            },
            voice_routing: VoiceRouting::default(),
            default_player_mode: ServerPlayerMode::Survival,
            pvp_enabled: true,
            access: ServerAccessConfig::default(),
            world: ServerWorldConfig::default(),
        }
    }

    fn from_file(file_config: &ServerFileConfig) -> Self {
        let prewarm_radius = i32::try_from(file_config.server.view_distance)
            .expect("server view distance overflowed i32");
        let mut config = Self::new(prewarm_radius);
        config.max_players = NonZeroU32::new(file_config.server.max_players)
            .expect("server max_players must be positive");
        config.tick_rate_hz = NonZeroU32::new(file_config.server.tick_rate)
            .expect("server tick_rate must be positive");
        config.default_player_mode = file_config.server.game_mode;
        config.pvp_enabled = file_config.server.pvp;
        config.access = file_config.access.clone();
        config.world = file_config.world.clone();
        config
    }

    fn tick_interval(&self) -> Duration {
        Duration::from_nanos(1_000_000_000 / u64::from(self.tick_rate_hz.get()))
    }

    fn tick_millis(&self) -> u64 {
        1_000u64.div_ceil(u64::from(self.tick_rate_hz.get()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ConnectedClient {
    player: PlayerId,
    session: SessionId,
    subscribed_region: Option<cosmos_net::SubscribeRegion>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PlayerState {
    player: PlayerId,
    session: SessionId,
    public_key: PlayerPubkey,
    identity_code: IdentityCode,
    display_name: String,
    mode: ServerPlayerMode,
    position: WorldPos,
    connected: bool,
    inventory: Inventory,
    achievements: PlayerAchievements,
}

impl PlayerState {
    fn presence(&self) -> PlayerPresence {
        PlayerPresence {
            player: self.player,
            identity_code: self.identity_code,
            display_name: self.display_name.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ScriptSaveRequest {
    id: ScriptId,
    pos: WorldPos,
    editor_buffer: String,
    program: ScriptProgram,
}

#[derive(Debug, Clone, PartialEq)]
struct SessionPacket {
    session: SessionId,
    packet: RoutedPacket<ServerPacket>,
}

#[derive(Debug, Clone)]
struct RuntimeConnection {
    outbound: mpsc::UnboundedSender<ServerFrame>,
    transport: quinn::Connection,
}

#[derive(Debug, Default)]
struct PacketOutcome {
    direct: Vec<RoutedPacket<ServerPacket>>,
    targeted: Vec<SessionPacket>,
    disconnects: Vec<DisconnectRequest>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DisconnectRequest {
    session: SessionId,
    reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum AdminCommand {
    Kick {
        player_name: String,
    },
    Ban {
        player_name: String,
    },
    Unban {
        target: UnbanTarget,
    },
    Teleport {
        player_name: String,
        position: WorldPos,
    },
    Give {
        player_name: String,
        item_name: String,
        count: u16,
    },
    GameMode {
        player_name: String,
        mode: ServerPlayerMode,
    },
    Time {
        ticks: u64,
    },
    Weather {
        weather: ServerWeatherKind,
    },
    Invite {
        issued_for: String,
    },
    Backup,
    WhitelistAdd {
        public_key: PlayerPublicKey,
    },
    WhitelistRemove {
        public_key: PlayerPublicKey,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct UnbanTarget {
    value: String,
}

impl UnbanTarget {
    fn parse(input: &str) -> Self {
        Self {
            value: input.to_owned(),
        }
    }

    fn resolve(&self, server: &Server) -> Result<(PlayerPublicKey, String), String> {
        if let Ok(public_key) = PlayerPublicKey::from_str(&self.value) {
            let label = server
                .players
                .iter()
                .find(|player| PlayerPublicKey::from_bytes(player.public_key) == public_key)
                .map_or_else(
                    || public_key.to_string(),
                    |player| format!("{} ({public_key})", player.display_name),
                );
            return Ok((public_key, label));
        }
        let player = server.find_player_by_name(&self.value)?;
        let public_key = PlayerPublicKey::from_bytes(player.public_key);
        Ok((
            public_key,
            format!("{} ({})", player.display_name, public_key),
        ))
    }
}

#[derive(Debug, Clone, PartialEq)]
struct ServerCreatureState {
    id: u64,
    species_name: String,
    pose: ActorPose,
    profile: ActorProfile,
    material: MaterialId,
    home: WorldPos,
    health: f32,
    activity: HabitatState,
    variation: BodyVariation,
}

#[derive(Debug, Clone, PartialEq)]
struct ServerRobotState {
    id: u64,
    pose: ActorPose,
    profile: ActorProfile,
    material: MaterialId,
    carried: Option<ItemStack>,
    traveled_voxels: u64,
}

#[derive(Debug, Clone, PartialEq)]
struct ServerMachineState {
    facing: Direction,
    material: MaterialId,
    state: MachineState,
}

/// Errors returned while running the networked QUIC server loop.
#[derive(Debug, thiserror::Error)]
pub enum ServerRuntimeError {
    /// Failed to bind or configure the QUIC server endpoint.
    #[error("bind QUIC endpoint: {0}")]
    Endpoint(#[from] cosmos_net::EndpointError),
    /// QUIC connection failed or closed unexpectedly.
    #[error("network connection failed: {0}")]
    Connection(#[from] quinn::ConnectionError),
    /// Writing a frame to a QUIC stream failed.
    #[error("network write failed: {0}")]
    Write(#[from] quinn::WriteError),
    /// Reading an exact frame header or payload from a QUIC stream failed.
    #[error("network read failed: {0}")]
    ReadExact(#[from] quinn::ReadExactError),
    /// Bounded QUIC frame encoding or length validation failed.
    #[error("network framing failed: {0}")]
    Framing(#[from] FramingError),
    /// Decoding a client protocol packet failed.
    #[error("protocol decode failed: {0}")]
    Protocol(#[from] cosmos_net::ProtocolError),
    /// Internal server event channel closed unexpectedly.
    #[error("server event channel closed")]
    ChannelClosed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
enum ServerPlayerMode {
    #[default]
    Survival,
    Creative,
    Educational,
    Adventure,
}

impl ServerPlayerMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Survival => "survival",
            Self::Creative => "creative",
            Self::Educational => "educational",
            Self::Adventure => "adventure",
        }
    }
}

impl FromStr for ServerPlayerMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "survival" => Ok(Self::Survival),
            "creative" => Ok(Self::Creative),
            "educational" => Ok(Self::Educational),
            "adventure" => Ok(Self::Adventure),
            _ => Err(format!("unknown game mode {value}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
enum ServerWeatherKind {
    #[default]
    Clear,
    Rain,
    Storm,
    Snow,
}

impl ServerWeatherKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Clear => "clear",
            Self::Rain => "rain",
            Self::Storm => "storm",
            Self::Snow => "snow",
        }
    }
}

impl FromStr for ServerWeatherKind {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "clear" => Ok(Self::Clear),
            "rain" => Ok(Self::Rain),
            "storm" => Ok(Self::Storm),
            "snow" => Ok(Self::Snow),
            _ => Err(format!("unknown weather type {value}")),
        }
    }
}

#[derive(Debug)]
enum ServerEvent {
    Connected {
        session: SessionId,
        identity: SignedPlayerIdentity,
        invitation_code: Option<String>,
        outbound: mpsc::UnboundedSender<ServerFrame>,
        transport: quinn::Connection,
    },
    Packet {
        session: SessionId,
        packet: ClientPacket,
    },
    Disconnected {
        session: SessionId,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct VerifiedAuth {
    identity: SignedPlayerIdentity,
    invitation_code: Option<String>,
}

#[derive(Default)]
struct CellSensorSamples {
    sensed_voxels: FxHashMap<CellOffset, MaterialId>,
    signal_values: FxHashMap<SignalSampleKey, u8>,
    machine_statuses: FxHashMap<CellOffset, ScriptMachineStatus>,
    machine_progress: FxHashMap<CellOffset, f32>,
    power_supply_w: FxHashMap<CellOffset, f32>,
    power_demand_w: FxHashMap<CellOffset, f32>,
    power_satisfaction: FxHashMap<CellOffset, f32>,
    soil_moisture: FxHashMap<CellOffset, f32>,
    soil_nutrient: FxHashMap<CellOffset, f32>,
    crop_stage: FxHashMap<CellOffset, u8>,
    crop_harvestable: FxHashMap<CellOffset, bool>,
    container_items: FxHashMap<CellOffset, Vec<ContainerItemSample>>,
    container_capacities: FxHashMap<CellOffset, u16>,
    belt_speeds: FxHashMap<CellOffset, f32>,
    mechanical_samples: FxHashMap<CellOffset, MechanicalSample>,
}

impl PacketOutcome {
    const fn from_direct(direct: Vec<RoutedPacket<ServerPacket>>) -> Self {
        Self {
            direct,
            targeted: Vec::new(),
            disconnects: Vec::new(),
        }
    }
}

impl AdminCommand {
    fn parse(input: &str) -> Result<Self, String> {
        let trimmed = input.trim();
        let command = trimmed
            .strip_prefix('/')
            .ok_or_else(|| "admin command must start with /".to_owned())?;
        let parts = command.split_whitespace().collect::<Vec<_>>();
        let Some(name) = parts.first().copied() else {
            return Err("admin command must not be blank".to_owned());
        };
        match name {
            "kick" => Ok(Self::Kick {
                player_name: parse_single_arg(&parts, "/kick <player>")?.to_owned(),
            }),
            "ban" => Ok(Self::Ban {
                player_name: parse_single_arg(&parts, "/ban <player>")?.to_owned(),
            }),
            "unban" => Ok(Self::Unban {
                target: UnbanTarget::parse(parse_single_arg(&parts, "/unban <player>")?),
            }),
            "tp" => Ok(Self::Teleport {
                player_name: parse_exact_args(&parts, 5, "/tp <player> <x> <y> <z>")?[1].to_owned(),
                position: WorldPos {
                    x: parts[2]
                        .parse()
                        .map_err(|_| "invalid /tp x coordinate".to_owned())?,
                    y: parts[3]
                        .parse()
                        .map_err(|_| "invalid /tp y coordinate".to_owned())?,
                    z: parts[4]
                        .parse()
                        .map_err(|_| "invalid /tp z coordinate".to_owned())?,
                },
            }),
            "give" => Ok(Self::Give {
                player_name: parse_exact_args(&parts, 4, "/give <player> <item> <count>")?[1]
                    .to_owned(),
                item_name: parts[2].to_owned(),
                count: parts[3]
                    .parse()
                    .map_err(|_| "invalid /give count".to_owned())?,
            }),
            "gamemode" => Ok(Self::GameMode {
                player_name: parse_exact_args(&parts, 3, "/gamemode <player> <mode>")?[1]
                    .to_owned(),
                mode: ServerPlayerMode::from_str(parts[2])?,
            }),
            "time" => Ok(Self::Time {
                ticks: parse_single_arg(&parts, "/time <ticks>")?
                    .parse()
                    .map_err(|_| "invalid /time ticks".to_owned())?,
            }),
            "weather" => Ok(Self::Weather {
                weather: ServerWeatherKind::from_str(parse_single_arg(&parts, "/weather <type>")?)?,
            }),
            "invite" => Ok(Self::Invite {
                issued_for: parse_single_arg(&parts, "/invite <player>")?.to_owned(),
            }),
            "backup" => {
                parse_exact_args(&parts, 1, "/backup")?;
                Ok(Self::Backup)
            }
            "whitelist" => {
                parse_exact_args(&parts, 3, "/whitelist add|remove <public-key-hex>")?;
                let public_key =
                    PlayerPublicKey::from_str(parts[2]).map_err(|error| error.to_string())?;
                match parts[1] {
                    "add" => Ok(Self::WhitelistAdd { public_key }),
                    "remove" => Ok(Self::WhitelistRemove { public_key }),
                    _ => Err("whitelist action must be add or remove".to_owned()),
                }
            }
            other => Err(format!("unknown admin command /{other}")),
        }
    }
}

fn parse_single_arg<'a>(parts: &'a [&str], usage: &str) -> Result<&'a str, String> {
    Ok(parse_exact_args(parts, 2, usage)?[1])
}

fn parse_exact_args<'a>(
    parts: &'a [&str],
    expected: usize,
    usage: &str,
) -> Result<&'a [&'a str], String> {
    if parts.len() != expected {
        return Err(format!("usage: {usage}"));
    }
    Ok(parts)
}

fn load_server_file_config(path: &Path) -> ServerFileConfig {
    let config = match fs::read_to_string(path) {
        Ok(content) => toml::from_str(&content)
            .unwrap_or_else(|error| panic!("parse server config {}: {error}", path.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => ServerFileConfig::default(),
        Err(error) => panic!("read server config {}: {error}", path.display()),
    };
    assert!(
        config.invitations.expiry_hours > 0,
        "server invitation expiry_hours must be positive"
    );
    assert!(
        config.invitations.use_limit > 0,
        "server invitation use_limit must be positive"
    );
    config
}

fn load_or_create_invite_signing_key(storage_path: &Path) -> SigningKey {
    let key_path = storage_path
        .parent()
        .unwrap_or_else(|| panic!("storage path must have parent: {}", storage_path.display()))
        .join("invite-signing.key");
    match fs::read(&key_path) {
        Ok(bytes) => {
            let key_bytes: [u8; 32] = bytes.try_into().unwrap_or_else(|bytes: Vec<u8>| {
                panic!(
                    "invite signing key {} must be exactly 32 bytes, got {}",
                    key_path.display(),
                    bytes.len()
                )
            });
            SigningKey::from_bytes(&key_bytes)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            if let Some(parent) = key_path.parent() {
                fs::create_dir_all(parent).unwrap_or_else(|create_error| {
                    panic!(
                        "create invite key directory {}: {create_error}",
                        parent.display()
                    )
                });
            }
            let signing_key = SigningKey::generate(&mut rand_core::OsRng);
            fs::write(&key_path, signing_key.to_bytes()).unwrap_or_else(|write_error| {
                panic!(
                    "write invite signing key {}: {write_error}",
                    key_path.display()
                )
            });
            signing_key
        }
        Err(error) => panic!("read invite signing key {}: {error}", key_path.display()),
    }
}

fn current_unix_millis() -> u64 {
    u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time must not precede unix epoch")
            .as_millis(),
    )
    .expect("unix millis overflowed u64")
}

fn format_grouped_code(prefix: &str, encoded: &str, chunk_len: usize) -> String {
    let mut grouped =
        String::with_capacity(prefix.len() + 1 + encoded.len() + encoded.len() / chunk_len);
    grouped.push_str(prefix);
    grouped.push('-');
    for (index, ch) in encoded.chars().enumerate() {
        if index > 0 && index % chunk_len == 0 {
            grouped.push('-');
        }
        grouped.push(ch);
    }
    grouped
}

impl WorldActor for ServerCreatureState {
    fn pose(&self) -> ActorPose {
        self.pose
    }

    fn set_pose(&mut self, pose: ActorPose) {
        self.pose = pose;
    }

    fn profile(&self) -> ActorProfile {
        self.profile
    }
}

impl WorldActor for ServerRobotState {
    fn pose(&self) -> ActorPose {
        self.pose
    }

    fn set_pose(&mut self, pose: ActorPose) {
        self.pose = pose;
    }

    fn profile(&self) -> ActorProfile {
        self.profile
    }
}

/// Authoritative headless game server managing world state, scripts, persistence, and QUIC clients.
#[derive(Debug)]
pub struct Server {
    config: ServerConfig,
    tick: Tick,
    weather: ServerWeatherKind,
    invite_signing_key: SigningKey,
    storage_path: PathBuf,
    config_path: PathBuf,
    file_config: ServerFileConfig,
    world: GameWorld,
    simulation: AuthoritativeSimulation,
    sim_config: SimulationConfig,
    active_planet: PlanetDef,
    items: ItemRegistry,
    materials: MaterialRegistry,
    machines: MachineRegistry,
    recipes: RecipeRegistry,
    crops: CropRegistry,
    achievements: AchievementRegistry,
    clients: Vec<ConnectedClient>,
    players: Vec<PlayerState>,
    script_runtime: ScriptRuntime,
    script_validator: ScriptValidator,
    script_owners: FxHashMap<ProcessorId, PlayerId>,
    processor_targets: FxHashMap<ProcessorId, u64>,
    signal_state: SignalNetworkState,
    agriculture: FxHashMap<ChunkCoord, ChunkAgriData>,
    storage: StorageDatabase,
    next_player_id: u64,
    machine_blocks: FxHashMap<WorldPos, ServerMachineState>,
    mechanical_blocks: FxHashMap<WorldPos, MechanicalState>,
    processor_thrusters: FxHashMap<WorldPos, ThrusterSample>,
    processor_orbits: FxHashMap<WorldPos, OrbitContextSample>,
    processor_radios: FxHashMap<WorldPos, FxHashMap<u8, VecDeque<Vec<u8>>>>,
    processor_disks: FxHashMap<WorldPos, FxHashMap<u32, Vec<u8>>>,
    logistics_blocks: FxHashMap<WorldPos, LogisticsState>,
    fauna: HabitatBehaviour,
    creatures: Vec<ServerCreatureState>,
    next_creature_id: u64,
    robots: Vec<ServerRobotState>,
    next_robot_id: u64,
}

impl Server {
    /// Opens or initializes a server backed by `storage_path` using file configuration defaults.
    ///
    /// # Panics
    ///
    /// Panics if `storage_path` has no parent directory, the start planet definition is
    /// missing, or simulation, scripting, or storage initialization fails.
    pub fn new(storage_path: impl Into<PathBuf>) -> Self {
        Self::open(storage_path.into(), None)
    }

    /// Opens or initializes a server backed by `storage_path` with an explicit [`ServerConfig`].
    ///
    /// # Panics
    ///
    /// Panics if `config.prewarm_radius` is negative, `storage_path` has no parent directory,
    /// or simulation, scripting, or storage initialization fails.
    pub fn with_config(storage_path: impl Into<PathBuf>, config: ServerConfig) -> Self {
        Self::open(storage_path.into(), Some(config))
    }

    fn open(storage_path: PathBuf, override_config: Option<ServerConfig>) -> Self {
        let config_path = storage_path
            .parent()
            .unwrap_or_else(|| panic!("storage path must have parent: {}", storage_path.display()))
            .join("server.toml");
        let mut file_config = load_server_file_config(&config_path);
        let (config, area) = if let Some(config) = override_config {
            file_config.access.clone_from(&config.access);
            file_config.world.clone_from(&config.world);
            file_config.server.max_players = config.max_players.get();
            file_config.server.tick_rate = config.tick_rate_hz.get();
            file_config.server.pvp = config.pvp_enabled;
            file_config.server.game_mode = config.default_player_mode;
            file_config.server.view_distance =
                u32::try_from(config.prewarm_radius).expect("prewarm radius overflowed u32");
            let area = config.spawn_area();
            (config, area)
        } else {
            // File-configured servers stream the larger view on subscription.
            (ServerConfig::from_file(&file_config), SpawnArea::new(1, 1))
        };
        let invite_signing_key = load_or_create_invite_signing_key(&storage_path);
        let planets = compiled_assets::planets();
        let materials = compiled_assets::materials();
        let items = compiled_assets::items();
        let machines = compiled_assets::machines();
        let recipes = compiled_assets::recipes();
        let crops = compiled_assets::crops();
        let biomes = compiled_assets::biomes();
        let vegetation = compiled_assets::vegetation();
        let achievements = compiled_assets::achievements();
        let pois = compiled_assets::pois();
        let creatures = compiled_assets::creatures();
        let behaviors = compiled_assets::behaviors();
        let active_planet = planets
            .get_by_name("start")
            .expect("missing start planet definition")
            .clone();
        let mut world = GameWorld::new(planets, biomes, vegetation, pois, creatures, behaviors);
        world.prewarm_spawn_area(&active_planet, area);
        let sim_config = SimulationConfig::default();
        let simulation = AuthoritativeSimulation::new(
            &materials,
            &active_planet,
            world.biomes(),
            world.vegetation(),
            world.planets(),
            &sim_config,
        )
        .expect("init authoritative simulation");
        let script_validator = ScriptValidator::new().expect("create script validator");
        let script_runtime = ScriptRuntime::new(script_validator.engine().clone());
        let storage = StorageDatabase::open(storage_path).expect("open server storage");
        let mut server = Self {
            config,
            tick: Tick(0),
            weather: ServerWeatherKind::Clear,
            invite_signing_key,
            storage_path: storage.path().to_path_buf(),
            config_path,
            file_config,
            fauna: HabitatBehaviour::new(&world),
            world,
            simulation,
            sim_config,
            active_planet,
            items,
            materials,
            machines,
            recipes,
            crops,
            achievements,
            clients: Vec::new(),
            players: Vec::new(),
            script_runtime,
            script_validator,
            script_owners: FxHashMap::default(),
            processor_targets: FxHashMap::default(),
            signal_state: SignalNetworkState::default(),
            agriculture: FxHashMap::default(),
            storage,
            next_player_id: 1,
            machine_blocks: FxHashMap::default(),
            mechanical_blocks: FxHashMap::default(),
            processor_thrusters: FxHashMap::default(),
            processor_orbits: FxHashMap::default(),
            processor_radios: FxHashMap::default(),
            processor_disks: FxHashMap::default(),
            logistics_blocks: FxHashMap::default(),
            creatures: Vec::new(),
            next_creature_id: 1,
            robots: Vec::new(),
            next_robot_id: 1,
        };
        server.restore_chunks();
        server.restore_machine_blocks();
        server.restore_robots();
        server.restore_scripts();
        server.restore_or_bootstrap_creatures();
        server
    }

    /// Populate the world's creatures, and make the result durable.
    ///
    /// The initial roll used to be left unsaved: nothing persisted creatures
    /// until the first tick that moved one, so a server restarted before then
    /// found no records and rolled again -- against a world that had since
    /// picked up whatever voxels the previous run persisted, so the second
    /// roll landed the creatures somewhere else. Spec 09 requires the world to
    /// come back identical after a restart, and re-rolling the fauna is
    /// exactly the kind of divergence that criterion is there to catch.
    fn restore_or_bootstrap_creatures(&mut self) {
        if self.restore_creatures() {
            return;
        }
        self.bootstrap_creatures();
        self.persist_creatures();
    }

    fn persist_config_file(&self) -> anyhow::Result<()> {
        if let Some(parent) = self.config_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let encoded = toml::to_string_pretty(&self.file_config)?;
        fs::write(&self.config_path, encoded)?;
        Ok(())
    }

    fn encode_invitation_code(&self, payload: InvitationTokenPayload) -> String {
        let payload_bytes = payload.encode_bytes();
        let signature = self.invite_signing_key.sign(&payload_bytes).to_bytes();
        let mut bytes = Vec::with_capacity(INVITE_TOKEN_BYTES);
        bytes.extend_from_slice(&payload_bytes);
        bytes.extend_from_slice(&signature);
        format_grouped_code(INVITE_CODE_PREFIX, &BASE32_NOPAD.encode(&bytes), 6)
    }

    fn decode_invitation_code(
        invitation_code: &str,
    ) -> Result<(InvitationTokenPayload, [u8; SIGNATURE_BYTES]), String> {
        let compact = invitation_code
            .strip_prefix(&format!("{INVITE_CODE_PREFIX}-"))
            .ok_or_else(|| format!("invitation code must start with {INVITE_CODE_PREFIX}-"))?
            .replace('-', "");
        let decoded = BASE32_NOPAD
            .decode(compact.as_bytes())
            .map_err(|_| "invitation code contains invalid base32 data".to_owned())?;
        let decoded: [u8; INVITE_TOKEN_BYTES] = decoded.try_into().map_err(|bytes: Vec<u8>| {
            format!(
                "invitation code must decode to exactly {INVITE_TOKEN_BYTES} bytes, got {}",
                bytes.len()
            )
        })?;
        let payload = InvitationTokenPayload::decode_bytes(
            decoded[..INVITE_PAYLOAD_BYTES]
                .try_into()
                .expect("invite payload slice must match exact byte length"),
        );
        let signature = decoded[INVITE_PAYLOAD_BYTES..]
            .try_into()
            .expect("invite signature slice must match exact byte length");
        Ok((payload, signature))
    }

    fn prune_expired_invitations(&mut self, now_millis: u64) -> bool {
        let previous_len = self.file_config.invitations.active.len();
        self.file_config
            .invitations
            .active
            .retain(|record| record.remaining_uses > 0 && record.expires_at_millis >= now_millis);
        previous_len != self.file_config.invitations.active.len()
    }

    fn next_invite_id(&self) -> InviteId {
        let mut rng = rand_core::OsRng;
        loop {
            let candidate = InviteId::random(&mut rng);
            if self
                .file_config
                .invitations
                .active
                .iter()
                .all(|record| record.invite_id != candidate)
            {
                return candidate;
            }
        }
    }

    fn command_invite(&mut self, issued_for: &str) -> Result<PacketOutcome, String> {
        let now_millis = current_unix_millis();
        let pruned = self.prune_expired_invitations(now_millis);
        let expires_at_millis = now_millis
            .checked_add(
                self.file_config
                    .invitations
                    .expiry_hours
                    .checked_mul(60 * 60 * 1000)
                    .expect("invitation expiry_hours overflowed millis"),
            )
            .expect("invitation expiry timestamp overflowed u64");
        let invite_id = self.next_invite_id();
        let payload = InvitationTokenPayload {
            invite_id,
            expires_at_millis,
            server_public_key: self.invite_signing_key.verifying_key().to_bytes(),
        };
        let invitation_code = self.encode_invitation_code(payload);
        self.file_config
            .invitations
            .active
            .push(ServerInvitationRecord {
                invite_id,
                issued_for: issued_for.to_owned(),
                expires_at_millis,
                remaining_uses: self.file_config.invitations.use_limit,
            });
        self.persist_config_file()
            .map_err(|error| error.to_string())?;
        if pruned {
            info!(
                expired_invites_pruned = true,
                "issued fresh invitation after pruning expired records"
            );
        }
        Ok(PacketOutcome::from_direct(vec![
            Self::player_summary_packet(format!("invitation for {issued_for}: {invitation_code}")),
        ]))
    }

    fn authorize_identity(
        &mut self,
        public_key: PlayerPublicKey,
        invitation_code: Option<&str>,
    ) -> Result<(), String> {
        if self.config.access.is_banned(public_key) {
            return Err(format!("identity {public_key} is banned"));
        }
        if self.config.access.is_admin(public_key) {
            return Ok(());
        }
        if self.config.access.invite_only && !self.config.access.is_whitelisted(public_key) {
            let invitation_code =
                invitation_code.ok_or_else(|| format!("identity {public_key} is not invited"))?;
            self.register_invited_identity(public_key, invitation_code)?;
        }
        if self.config.access.whitelist_enabled && !self.config.access.is_whitelisted(public_key) {
            return Err(format!("identity {public_key} is not whitelisted"));
        }
        Ok(())
    }

    fn register_invited_identity(
        &mut self,
        public_key: PlayerPublicKey,
        invitation_code: &str,
    ) -> Result<(), String> {
        let now_millis = current_unix_millis();
        let pruned = self.prune_expired_invitations(now_millis);
        let (payload, signature_bytes) = Self::decode_invitation_code(invitation_code)?;
        if payload.server_public_key != self.invite_signing_key.verifying_key().to_bytes() {
            return Err("invitation is for a different server".to_owned());
        }
        let signature = Signature::from_bytes(&signature_bytes);
        self.invite_signing_key
            .verifying_key()
            .verify(&payload.encode_bytes(), &signature)
            .map_err(|_| "invitation signature verification failed".to_owned())?;
        if payload.expires_at_millis < now_millis {
            if pruned {
                self.persist_config_file()
                    .map_err(|error| error.to_string())?;
            }
            return Err("invitation expired".to_owned());
        }
        let invite_index = self
            .file_config
            .invitations
            .active
            .iter()
            .position(|record| {
                record.invite_id == payload.invite_id
                    && record.expires_at_millis == payload.expires_at_millis
            })
            .ok_or_else(|| "invitation is not active".to_owned())?;
        let remaining_uses = {
            let record = self
                .file_config
                .invitations
                .active
                .get_mut(invite_index)
                .expect("invite record index must exist");
            assert!(
                record.remaining_uses > 0,
                "active invitation {} must have at least one remaining use",
                record.invite_id
            );
            record.remaining_uses -= 1;
            record.remaining_uses
        };
        if remaining_uses == 0 {
            let _ = self.file_config.invitations.active.remove(invite_index);
        }
        self.config.access.whitelist_add(public_key);
        self.file_config.access = self.config.access.clone();
        self.persist_config_file()
            .map_err(|error| error.to_string())
    }

    /// Returns the configured network protocol version.
    #[must_use]
    pub const fn protocol(&self) -> u32 {
        self.config.protocol
    }

    /// Processes an in-process client authentication handshake for `session`.
    #[must_use]
    pub fn connect_local(&mut self, session: SessionId, auth: AuthRequest) -> ServerFrame {
        let packets = match verify_auth_request(
            self.config.protocol,
            self.config.protocol,
            auth,
            [0; AUTH_CHALLENGE_BYTES],
        ) {
            Ok(verified) => match self.connect_verified(session, &verified) {
                Ok(packets) => packets,
                Err(message) => vec![ServerPacket::error(message).into_routed()],
            },
            Err(message) => vec![ServerPacket::error(message).into_routed()],
        };
        ServerFrame::from_routed_packets(self.tick, packets)
    }

    /// Processes a single in-process client packet for `session` and returns the resulting frame.
    #[must_use]
    pub fn handle_local_packet(&mut self, session: SessionId, packet: ClientPacket) -> ServerFrame {
        match packet {
            ClientPacket::VoiceFrame { opus_data } => ServerFrame::from_routed_packets(
                self.tick,
                self.route_voice_packets(session, &opus_data)
                    .into_iter()
                    .filter_map(|packet| (packet.session == session).then_some(packet.packet)),
            ),
            packet => {
                let outcome = self.handle_client_packet_outcome(session, packet);
                for disconnect in outcome.disconnects {
                    let _ = self.disconnect(disconnect.session);
                }
                ServerFrame::from_routed_packets(self.tick, outcome.direct)
            }
        }
    }

    /// Disconnects an in-process client `session` and returns any broadcast departure packets.
    #[must_use]
    pub fn disconnect_local(&mut self, session: SessionId) -> ServerFrame {
        ServerFrame::from_routed_packets(self.tick, self.disconnect(session))
    }

    /// Advances the authoritative simulation by one tick and returns the resulting [`ServerFrame`].
    #[must_use]
    pub fn tick_frame(&mut self) -> ServerFrame {
        let packets = self.tick_once();
        ServerFrame::from_routed_packets(self.tick, packets)
    }

    fn connect(
        &mut self,
        session: SessionId,
        identity: &SignedPlayerIdentity,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        let roster = self
            .players
            .iter()
            .filter(|player| player.connected)
            .map(PlayerState::presence)
            .collect::<Vec<_>>();
        let player = PlayerId(self.next_player_id);
        self.next_player_id += 1;
        let public_key = identity.public_key_bytes();
        let identity_code = identity.code();
        let display_name = identity.display_name().as_str().to_owned();
        let spawn = self
            .active_planet
            .spawn_point
            .expect("start planet spawn point missing");
        let saved = self
            .storage
            .load_player(public_key)
            .expect("load persisted player record");
        let (position, inventory, achievements) = if let Some(record) = saved {
            (
                record.position,
                record.inventory,
                PlayerAchievements::from_snapshot(
                    record.achievements.unlocked,
                    record.achievements.progress,
                ),
            )
        } else {
            (
                spawn,
                starter_inventory(&self.items, &self.materials, &self.active_planet),
                PlayerAchievements::new(),
            )
        };
        self.clients.push(ConnectedClient {
            player,
            session,
            subscribed_region: None,
        });
        self.players.push(PlayerState {
            player,
            session,
            public_key,
            identity_code,
            display_name,
            mode: self.config.default_player_mode,
            position,
            connected: true,
            inventory,
            achievements,
        });
        let mut outgoing = vec![ServerPacket::welcome(self.config.protocol).into_routed()];
        outgoing.extend(
            self.storage
                .load_chat_history(32)
                .expect("load persisted chat history")
                .into_iter()
                .map(|record| {
                    ServerPacket::chat_broadcast(record.sender_name, record.content).into_routed()
                }),
        );
        if !roster.is_empty() {
            outgoing.push(ServerPacket::PlayerRoster { players: roster }.into_routed());
        }
        let joined = self
            .players
            .iter()
            .find(|state| state.player == player)
            .unwrap_or_else(|| panic!("connected player {player:?} missing from player state"))
            .presence();
        outgoing.push(ServerPacket::PlayerJoined { player: joined }.into_routed());
        outgoing.push(
            ServerPacket::EntityUpdate {
                player,
                position: player_position_wire(position),
            }
            .into_routed(),
        );
        if let Some(update) = self.simulation.terrain.initial_update() {
            outgoing.push(ServerPacket::Terrain(update).into_routed());
        }
        outgoing.extend(self.creatures.iter().map(|creature| {
            ServerPacket::CreatureSpawn(Self::creature_spawn_packet(creature)).into_routed()
        }));
        outgoing
    }

    fn disconnect(&mut self, session: SessionId) -> Vec<RoutedPacket<ServerPacket>> {
        let Some(index) = self
            .clients
            .iter()
            .position(|client| client.session == session)
        else {
            return Vec::new();
        };
        let player = self.clients.remove(index).player;
        let leaving = self
            .players
            .iter()
            .find(|state| state.player == player)
            .unwrap_or_else(|| panic!("disconnecting player {player:?} missing from player state"))
            .presence();
        let state = self.player_mut(player);
        state.connected = false;
        self.persist_player(player);
        vec![ServerPacket::PlayerLeft { player: leaving }.into_routed()]
    }

    #[cfg(test)]
    fn handle_client_packet(
        &mut self,
        session: SessionId,
        packet: ClientPacket,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        self.handle_client_packet_outcome(session, packet).direct
    }

    fn handle_client_packet_outcome(
        &mut self,
        session: SessionId,
        packet: ClientPacket,
    ) -> PacketOutcome {
        match packet {
            ClientPacket::Hello {
                session,
                protocol,
                auth,
            } => match verify_auth_request(
                self.config.protocol,
                protocol,
                auth,
                [0; AUTH_CHALLENGE_BYTES],
            ) {
                Ok(verified) => match self.connect_verified(session, &verified) {
                    Ok(packets) => PacketOutcome::from_direct(packets),
                    Err(message) => {
                        PacketOutcome::from_direct(vec![ServerPacket::error(message).into_routed()])
                    }
                },
                Err(message) => {
                    PacketOutcome::from_direct(vec![ServerPacket::error(message).into_routed()])
                }
            },
            ClientPacket::Ping { at } => {
                PacketOutcome::from_direct(vec![ServerPacket::pong(at).into_routed()])
            }
            ClientPacket::Subscribe { region } => {
                PacketOutcome::from_direct(self.handle_subscribe(session, &region))
            }
            ClientPacket::Input { tick, direction } => {
                PacketOutcome::from_direct(self.handle_input(session, tick, direction))
            }
            ClientPacket::PlaceVoxel { pos, material } => {
                PacketOutcome::from_direct(self.handle_place_voxel(session, pos, material))
            }
            ClientPacket::RemoveVoxel { pos } => {
                PacketOutcome::from_direct(self.handle_remove_voxel(session, pos))
            }
            ClientPacket::ChatSend { content } => self.handle_chat_send(session, content),
            ClientPacket::ScriptSave {
                id,
                pos,
                editor_buffer,
                program,
            } => PacketOutcome::from_direct(self.handle_script_save(
                session,
                &ScriptSaveRequest {
                    id,
                    pos,
                    editor_buffer,
                    program,
                },
            )),
            ClientPacket::ScriptRun { pos } => {
                PacketOutcome::from_direct(self.handle_script_run(session, pos))
            }
            ClientPacket::ScriptStop { pos } => {
                PacketOutcome::from_direct(self.handle_script_stop(session, pos))
            }
            ClientPacket::VoiceFrame { .. } => PacketOutcome::default(),
        }
    }

    fn route_voice_packets(&mut self, session: SessionId, opus_data: &[u8]) -> Vec<SessionPacket> {
        let sender = self.player_for_session(session).clone();
        let sender_state = VoiceSenderState {
            sender_id: sender.player.0,
            position: sender.position,
            medium: self.voice_medium_at(sender.position),
            emission_gain: 1.0,
        };
        let position = player_position_wire(sender.position);
        let mut packets = Vec::new();
        for client in self.clients.clone() {
            if client.session == session {
                continue;
            }
            let listener = self
                .players
                .iter()
                .find(|state| state.player == client.player)
                .expect("connected client missing player state")
                .clone();
            let target = VoiceListenerTarget::new(
                listener.player.0,
                VoiceListenerState {
                    position: listener.position,
                    medium: self.voice_medium_at(listener.position),
                },
            );
            if self
                .config
                .voice_routing
                .delivery(sender_state, target)
                .is_none()
            {
                continue;
            }
            packets.push(SessionPacket {
                session: client.session,
                packet: ServerPacket::VoiceFrame {
                    sender: sender.player,
                    opus_data: opus_data.to_vec(),
                    position,
                }
                .into_routed(),
            });
        }
        packets
    }

    fn connect_verified(
        &mut self,
        session: SessionId,
        verified: &VerifiedAuth,
    ) -> Result<Vec<RoutedPacket<ServerPacket>>, String> {
        self.authorize_identity(
            PlayerPublicKey::from_signed_identity(&verified.identity),
            verified.invitation_code.as_deref(),
        )?;
        let connected_players = self.connected_player_count();
        let max_players = usize::try_from(self.config.max_players.get())
            .expect("server max_players overflowed usize");
        if connected_players >= max_players {
            return Err(format!(
                "server is full ({connected_players}/{max_players})"
            ));
        }
        Ok(self.connect(session, &verified.identity))
    }

    fn connected_player_count(&self) -> usize {
        self.players
            .iter()
            .filter(|player| player.connected)
            .count()
    }

    fn handle_subscribe(
        &mut self,
        session: SessionId,
        region: &cosmos_net::SubscribeRegion,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        let Some(client) = self
            .clients
            .iter_mut()
            .find(|client| client.session == session)
        else {
            return vec![ServerPacket::error("unknown session").into_routed()];
        };
        match Self::chunk_packets_for_region(&mut self.world, region) {
            Ok(packets) => {
                client.subscribed_region = Some(region.clone());
                packets
                    .into_iter()
                    .map(|packet| ServerPacket::ChunkData(packet).into_routed())
                    .collect()
            }
            Err(error) => vec![ServerPacket::error(error).into_routed()],
        }
    }

    fn handle_input(
        &mut self,
        session: SessionId,
        tick: Tick,
        direction: Direction,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        let state = self.player_for_session(session);
        let player = state.player;
        let position = self
            .simulation
            .player_step(
                self.world.voxels(),
                &self.materials,
                state.position,
                direction,
            )
            .unwrap_or(state.position);
        self.player_mut(player).position = position;
        vec![
            ServerPacket::Ack { tick }.into_routed(),
            ServerPacket::EntityUpdate {
                player,
                position: player_position_wire(position),
            }
            .into_routed(),
        ]
    }

    fn handle_place_voxel(
        &mut self,
        session: SessionId,
        pos: WorldPos,
        material: u16,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        let player = self.player_for_session(session).player;
        if self.simulation.terrain.occupies(pos) {
            return vec![
                ServerPacket::error("moving terrain occupies the placement").into_routed(),
            ];
        }
        let built = if material == self.robot_material() {
            self.spawn_robot(pos);
            false
        } else {
            let previous = self.world.get_voxel_lazy(pos);
            let built = place_voxel_for_player(&mut self.world, &self.materials, pos, material);
            self.simulation.terrain.placed.insert(pos);
            self.terrain_edited(pos, previous);
            built
        };
        if material == self.robot_material() {
            self.simulation.terrain.placed.insert(pos);
        }
        if self.machines.get_by_material(material).is_some() {
            self.machine_blocks
                .insert(pos, self.default_machine_state(material));
        }
        let mut outgoing = vec![
            ServerPacket::VoxelChange(cosmos_net::VoxelChange { pos, material }).into_routed(),
        ];
        self.publish_terrain(&mut outgoing);
        if built {
            outgoing.extend(self.apply_player_event(player, "build_shelter", 1));
        }
        outgoing.push(
            ServerPacket::EntityUpdate {
                player,
                position: player_position_wire(self.player_for_session(session).position),
            }
            .into_routed(),
        );
        outgoing
    }

    fn handle_remove_voxel(
        &mut self,
        session: SessionId,
        pos: WorldPos,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        let player = self.player_for_session(session).player;
        if !self.can_player_remove_voxel(player, pos) {
            return Vec::new();
        }
        let mut outgoing = Vec::new();
        if let Some(creature) = self.creature_at(pos)
            && self.world.voxels().get_voxel(pos).material == creature.material
        {
            let id = creature.id;
            let creature = self.remove_creature_by_id(id).expect("present creature");
            let death = self.creature_death_packet(&creature);
            outgoing.push(self.voxel_change(pos));
            for entry in &death.drops {
                self.collect_material(player, entry.material, entry.count, &mut outgoing);
            }
            outgoing.push(ServerPacket::CreatureDeath(death).into_routed());
        } else {
            let Some(material) = self.remove_world_actor_or_voxel(pos) else {
                return Vec::new();
            };
            outgoing.push(self.voxel_change(pos));
            self.publish_terrain(&mut outgoing);
            self.collect_material(player, material, 1, &mut outgoing);
        }
        outgoing.push(
            ServerPacket::EntityUpdate {
                player,
                position: player_position_wire(self.player_for_session(session).position),
            }
            .into_routed(),
        );
        outgoing
    }

    fn collect_material(
        &mut self,
        player: PlayerId,
        material: MaterialId,
        count: u8,
        outgoing: &mut Vec<RoutedPacket<ServerPacket>>,
    ) {
        let Some(stack) = self.items.stack_for_material(material, u16::from(count)) else {
            debug_assert!(false, "missing item definition for material {material}");
            tracing::error!(material, "missing item definition for harvested material");
            return;
        };
        let index = self.player_index(player);
        let _leftover = self.players[index]
            .inventory
            .insert_stack(&self.items, stack);
        if let Some(event) = gather_event_for_material(&self.materials, material) {
            outgoing.extend(self.apply_player_event(player, event, u64::from(count)));
        }
    }

    fn handle_script_save(
        &mut self,
        session: SessionId,
        request: &ScriptSaveRequest,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        let player = self.player_for_session(session).player;
        let script_id = ProcessorId(request.id.0);
        let chip = ComputeChip::SiliconControl;
        let language = request.program.language();
        let wasm_bytes = match &request.program {
            ScriptProgram::Python(_) => None,
            ScriptProgram::Wasm(component) => Some(component.component_bytes.clone()),
        };
        let processor = ProcessorInstance::new(
            script_id,
            request.pos,
            chip,
            ScriptSource {
                processor_pos: request.pos,
                language,
                source_code: request.editor_buffer.clone().into_bytes(),
            },
            ScriptModule {
                processor_pos: request.pos,
                language,
                wasm_bytes,
            },
        );
        match self
            .script_runtime
            .validate_and_upsert(&self.script_validator, processor)
        {
            Ok(()) => {
                self.script_owners.insert(script_id, player);
                let _ = self.processor_radios.entry(request.pos).or_default();
                let _ = self.processor_disks.entry(request.pos).or_default();
                let persisted = self
                    .script_runtime
                    .get(script_id)
                    .map(|processor| self.script_record(processor, false))
                    .expect("saved processor must exist after validation");
                self.storage
                    .write_script(world_pos_key(request.pos), &persisted)
                    .expect("persist script record");
                let mut outgoing = vec![
                    ServerPacket::ScriptSaved {
                        id: request.id,
                        tick: self.tick,
                    }
                    .into_routed(),
                    ServerPacket::ScriptData {
                        script: cosmos_net::ScriptData {
                            pos: request.pos,
                            chip,
                            running: false,
                            editor_buffer: request.editor_buffer.clone(),
                            program: request.program.clone(),
                        },
                    }
                    .into_routed(),
                    ServerPacket::EntityUpdate {
                        player,
                        position: player_position_wire(self.player_for_session(session).position),
                    }
                    .into_routed(),
                ];
                outgoing.extend(self.apply_player_event(
                    player,
                    "script_line_written",
                    line_count(&request.editor_buffer),
                ));
                outgoing
            }
            Err(error) => vec![
                ServerPacket::ScriptError {
                    pos: request.pos,
                    error: error.to_string(),
                }
                .into_routed(),
            ],
        }
    }

    fn handle_script_run(
        &mut self,
        session: SessionId,
        pos: WorldPos,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        let player = self.player_for_session(session).player;
        let Some(processor_id) = self
            .script_runtime
            .get_by_pos(pos)
            .map(|processor| processor.id)
        else {
            return vec![
                ServerPacket::ScriptError {
                    pos,
                    error: format!("no saved processor script at {pos:?}"),
                }
                .into_routed(),
            ];
        };
        self.script_runtime
            .start(processor_id)
            .expect("start saved processor");
        self.persist_processor_state(processor_id, true);
        let mut outgoing = vec![
            ServerPacket::ScriptOutput {
                pos,
                text: format!("processor at {pos:?} running"),
            }
            .into_routed(),
        ];
        outgoing.extend(self.apply_player_event(player, "run_script", 1));
        outgoing
    }

    fn handle_script_stop(
        &mut self,
        _session: SessionId,
        pos: WorldPos,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        let Some(processor_id) = self
            .script_runtime
            .get_by_pos(pos)
            .map(|processor| processor.id)
        else {
            return vec![
                ServerPacket::ScriptError {
                    pos,
                    error: format!("no saved processor script at {pos:?}"),
                }
                .into_routed(),
            ];
        };
        self.script_runtime
            .stop(processor_id)
            .expect("stop saved processor");
        self.persist_processor_state(processor_id, false);
        vec![
            ServerPacket::ScriptOutput {
                pos,
                text: format!("processor at {pos:?} paused"),
            }
            .into_routed(),
        ]
    }

    fn handle_chat_send(&mut self, session: SessionId, content: String) -> PacketOutcome {
        if content.trim_start().starts_with('/') {
            return self.handle_admin_chat_command(session, &content);
        }
        let player_state = self.player_for_session(session);
        let sender = player_state.display_name.clone();
        let sender_pubkey = player_state.public_key;
        let unix_ms = self.tick.0 * self.config.tick_millis();
        self.storage
            .append_chat(&cosmos_storage::ChatRecord {
                unix_ms,
                sender_pubkey,
                sender_name: sender.clone(),
                content: content.clone(),
            })
            .expect("persist chat record");
        PacketOutcome::from_direct(vec![
            ServerPacket::chat_broadcast(sender, content).into_routed(),
        ])
    }

    fn handle_admin_chat_command(&mut self, session: SessionId, content: &str) -> PacketOutcome {
        if !self.player_is_admin(session) {
            return PacketOutcome::from_direct(vec![
                ServerPacket::error("admin command unavailable for this identity").into_routed(),
            ]);
        }
        let command = match AdminCommand::parse(content) {
            Ok(command) => command,
            Err(message) => {
                return PacketOutcome::from_direct(vec![
                    ServerPacket::error(message).into_routed(),
                ]);
            }
        };
        match self.execute_admin_command(command) {
            Ok(outcome) => outcome,
            Err(message) => {
                PacketOutcome::from_direct(vec![ServerPacket::error(message).into_routed()])
            }
        }
    }

    fn execute_admin_command(&mut self, command: AdminCommand) -> Result<PacketOutcome, String> {
        match command {
            AdminCommand::Kick { player_name } => self.command_kick(&player_name),
            AdminCommand::Ban { player_name } => self.command_ban(&player_name),
            AdminCommand::Unban { target } => self.command_unban(&target),
            AdminCommand::Teleport {
                player_name,
                position,
            } => self.command_teleport(&player_name, position),
            AdminCommand::Give {
                player_name,
                item_name,
                count,
            } => self.command_give(&player_name, &item_name, count),
            AdminCommand::GameMode { player_name, mode } => {
                self.command_game_mode(&player_name, mode)
            }
            AdminCommand::Time { ticks } => Ok(self.command_time(ticks)),
            AdminCommand::Weather { weather } => Ok(self.command_weather(weather)),
            AdminCommand::Invite { issued_for } => self.command_invite(&issued_for),
            AdminCommand::Backup => self.command_backup(),
            AdminCommand::WhitelistAdd { public_key } => self.command_whitelist_add(public_key),
            AdminCommand::WhitelistRemove { public_key } => {
                self.command_whitelist_remove(public_key)
            }
        }
    }

    fn player_is_admin(&self, session: SessionId) -> bool {
        self.config.access.is_admin(PlayerPublicKey::from_bytes(
            self.player_for_session(session).public_key,
        ))
    }

    fn find_player_by_name(&self, player_name: &str) -> Result<&PlayerState, String> {
        self.players
            .iter()
            .find(|player| player.display_name == player_name)
            .ok_or_else(|| format!("unknown player {player_name}"))
    }

    fn find_player_by_name_mut(&mut self, player_name: &str) -> Result<&mut PlayerState, String> {
        self.players
            .iter_mut()
            .find(|player| player.display_name == player_name)
            .ok_or_else(|| format!("unknown player {player_name}"))
    }

    fn player_summary_packet(message: impl Into<String>) -> RoutedPacket<ServerPacket> {
        ServerPacket::chat_broadcast("server", message.into()).into_routed()
    }

    fn command_kick(&self, player_name: &str) -> Result<PacketOutcome, String> {
        let target = self.find_player_by_name(player_name)?;
        if !target.connected {
            return Err(format!("player {player_name} is not connected"));
        }
        Ok(PacketOutcome {
            direct: vec![Self::player_summary_packet(format!("kicked {player_name}"))],
            targeted: vec![SessionPacket {
                session: target.session,
                packet: ServerPacket::error(format!("kicked by admin: {player_name}"))
                    .into_routed(),
            }],
            disconnects: vec![DisconnectRequest {
                session: target.session,
                reason: format!("kicked player {player_name}"),
            }],
        })
    }

    fn command_ban(&mut self, player_name: &str) -> Result<PacketOutcome, String> {
        let (display_name, public_key) = {
            let target = self.find_player_by_name(player_name)?;
            (
                target.display_name.clone(),
                PlayerPublicKey::from_bytes(target.public_key),
            )
        };
        self.config.access.ban(public_key);
        self.file_config.access = self.config.access.clone();
        self.persist_config_file()
            .map_err(|error| error.to_string())?;
        let mut outcome = self.command_kick(player_name)?;
        outcome.direct.insert(
            0,
            Self::player_summary_packet(format!("banned {display_name} ({public_key})")),
        );
        Ok(outcome)
    }

    fn command_unban(&mut self, target: &UnbanTarget) -> Result<PacketOutcome, String> {
        let (public_key, label) = target.resolve(self)?;
        self.config.access.unban(public_key);
        self.file_config.access = self.config.access.clone();
        self.persist_config_file()
            .map_err(|error| error.to_string())?;
        Ok(PacketOutcome::from_direct(vec![
            Self::player_summary_packet(format!("unbanned {label}")),
        ]))
    }

    fn command_teleport(
        &mut self,
        player_name: &str,
        position: WorldPos,
    ) -> Result<PacketOutcome, String> {
        let (player_id, display_name) = {
            let player = self.find_player_by_name_mut(player_name)?;
            player.position = position;
            (player.player, player.display_name.clone())
        };
        self.persist_player(player_id);
        Ok(PacketOutcome::from_direct(vec![
            Self::player_summary_packet(format!(
                "teleported {} to {},{},{}",
                display_name, position.x, position.y, position.z
            )),
            ServerPacket::EntityUpdate {
                player: player_id,
                position: player_position_wire(position),
            }
            .into_routed(),
        ]))
    }

    fn command_give(
        &mut self,
        player_name: &str,
        item_name: &str,
        count: u16,
    ) -> Result<PacketOutcome, String> {
        if count == 0 {
            return Err("give count must be positive".to_owned());
        }
        let (item_id, item_def) = self
            .items
            .get_by_name(item_name)
            .ok_or_else(|| format!("unknown item {item_name}"))?;
        let durability = item_def.default_durability();
        let item_stack = ItemStack {
            item: item_id,
            count,
            durability,
        };
        let items = self.items.clone();
        let (player_id, display_name, leftover) = {
            let player = self.find_player_by_name_mut(player_name)?;
            let leftover = player.inventory.insert_stack(&items, item_stack);
            (player.player, player.display_name.clone(), leftover)
        };
        if let Some(overflow) = leftover {
            return Err(format!(
                "inventory overflow for {} after giving {}x {} ({} leftover)",
                display_name, count, item_name, overflow.count
            ));
        }
        self.persist_player(player_id);
        Ok(PacketOutcome::from_direct(vec![
            Self::player_summary_packet(format!("gave {count}x {item_name} to {display_name}")),
        ]))
    }

    fn command_game_mode(
        &mut self,
        player_name: &str,
        mode: ServerPlayerMode,
    ) -> Result<PacketOutcome, String> {
        let display_name = {
            let player = self.find_player_by_name_mut(player_name)?;
            player.mode = mode;
            player.display_name.clone()
        };
        Ok(PacketOutcome::from_direct(vec![
            Self::player_summary_packet(format!(
                "set {} game mode to {}",
                display_name,
                mode.as_str()
            )),
        ]))
    }

    fn command_time(&mut self, ticks: u64) -> PacketOutcome {
        self.tick = Tick(ticks);
        PacketOutcome::from_direct(vec![Self::player_summary_packet(format!(
            "set world time to {ticks}"
        ))])
    }

    fn command_weather(&mut self, weather: ServerWeatherKind) -> PacketOutcome {
        self.weather = weather;
        PacketOutcome::from_direct(vec![Self::player_summary_packet(format!(
            "set weather to {}",
            weather.as_str()
        ))])
    }

    fn command_backup(&mut self) -> Result<PacketOutcome, String> {
        self.persist_dirty_chunks();
        self.persist_machines();
        self.persist_creatures();
        self.persist_players();
        self.persist_all_scripts();
        let backup_path = self
            .create_backup_file()
            .map_err(|error| error.to_string())?;
        Ok(PacketOutcome::from_direct(vec![
            Self::player_summary_packet(format!("backup written to {}", backup_path.display())),
        ]))
    }

    fn command_whitelist_add(
        &mut self,
        public_key: PlayerPublicKey,
    ) -> Result<PacketOutcome, String> {
        self.config.access.whitelist_add(public_key);
        self.file_config.access = self.config.access.clone();
        self.persist_config_file()
            .map_err(|error| error.to_string())?;
        Ok(PacketOutcome::from_direct(vec![
            Self::player_summary_packet(format!("whitelist added {public_key}")),
        ]))
    }

    fn command_whitelist_remove(
        &mut self,
        public_key: PlayerPublicKey,
    ) -> Result<PacketOutcome, String> {
        self.config.access.whitelist_remove(public_key);
        self.file_config.access = self.config.access.clone();
        self.persist_config_file()
            .map_err(|error| error.to_string())?;
        Ok(PacketOutcome::from_direct(vec![
            Self::player_summary_packet(format!("whitelist removed {public_key}")),
        ]))
    }

    fn create_backup_file(&self) -> anyhow::Result<PathBuf> {
        let backup_dir = self
            .storage_path
            .parent()
            .unwrap_or_else(|| {
                panic!(
                    "storage path must have parent: {}",
                    self.storage_path.display()
                )
            })
            .join("backups");
        fs::create_dir_all(&backup_dir)?;
        let timestamp_millis = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time must not precede unix epoch")
            .as_millis();
        let backup_path = backup_dir.join(format!("backup-{timestamp_millis}.redb"));
        let copied = fs::copy(&self.storage_path, &backup_path)?;
        assert!(copied > 0, "backup copy must write bytes");

        let mut backups = fs::read_dir(&backup_dir)?
            .map(|entry| entry.map(|dir_entry| dir_entry.path()))
            .collect::<Result<Vec<_>, _>>()?;
        backups.sort();
        let stale = backups.len().saturating_sub(self.config.world.backup_count);
        for old in backups.into_iter().take(stale) {
            fs::remove_file(old)?;
        }
        Ok(backup_path)
    }

    #[cfg(test)]
    fn tick_n(&mut self, ticks: u64) -> Vec<RoutedPacket<ServerPacket>> {
        let mut outgoing = Vec::new();
        for _ in 0..ticks {
            outgoing.extend(self.tick_once());
        }
        outgoing
    }

    #[cfg(test)]
    fn player_position(&self, player_index: usize) -> WorldPos {
        self.players[player_index].position
    }

    #[cfg(test)]
    fn generate_and_modify_world(&mut self) {
        let spawn = self.active_planet.spawn_point.expect("spawn point missing");
        let _ = self
            .world
            .set_voxel_lazy(spawn, Voxel::solid(7).with_temperature_kelvin(333.0));
        self.persist_dirty_chunks();
    }

    #[cfg(test)]
    fn world_hash(&self) -> u64 {
        let mut hash = 0u64;
        for (coord, chunk) in self.world.voxels().iter_chunks() {
            hash ^= coord_hash(*coord);
            let packet = ChunkDataPacket::encode_chunk(chunk).expect("encode chunk packet");
            for byte in packet.compressed_bytes {
                hash = hash.rotate_left(5) ^ u64::from(byte);
            }
        }
        hash
    }

    #[cfg(test)]
    fn reload_chunk(&mut self, coord: ChunkCoord) {
        let Some(bundle) = self
            .storage
            .load_chunk_bundle(coord)
            .expect("load persisted chunk")
        else {
            return;
        };
        self.world.voxels_mut().insert_chunk(bundle.chunk);
    }

    fn persist_dirty_chunks(&mut self) {
        let dirty = self
            .world
            .voxels()
            .storage_dirty()
            .iter()
            .copied()
            .collect::<Vec<_>>();
        let batch = dirty
            .iter()
            .filter_map(|&coord| {
                let chunk = self.world.voxels().get_chunk(coord)?;
                Some(cosmos_storage::DirtyChunk {
                    record: encode_chunk_bundle(chunk, None).expect("encode dirty chunk"),
                })
            })
            .collect::<Vec<_>>();
        self.storage
            .write_terrain(
                self.tick.0,
                &batch,
                &self.simulation.terrain.placed_positions(),
                self.simulation.terrain.motion(),
                0,
            )
            .expect("persist terrain and moving fragments");
        self.world.voxels_mut().clear_storage_dirty();
    }

    fn persist_creatures(&self) {
        let creatures = self
            .creatures
            .iter()
            .map(|creature| CreatureRecord {
                id: creature.id,
                species_name: creature.species_name.clone(),
                pose: creature.pose,
                profile: creature.profile,
                material: creature.material,
                home: creature.home,
                health: creature.health,
                needs: creature.activity.needs.into(),
                patrol_index: creature.activity.patrol_index,
                variation: creature.variation,
            })
            .collect::<Vec<_>>();
        self.storage
            .replace_creatures(&creatures)
            .expect("persist creature snapshot");
    }

    fn snapshot_machine_records(&self) -> Vec<MachineRecord> {
        self.machine_blocks
            .iter()
            .map(|(pos, machine)| MachineRecord {
                pos: *pos,
                material: machine.material,
                recipe: machine.state.recipe,
                progress: machine.state.progress,
                input_buffer: machine.state.input_buffer.iter().copied().collect(),
                output_buffer: machine.state.output_buffer.iter().copied().collect(),
                powered: machine.state.powered,
                temperature: machine.state.temperature,
            })
            .collect()
    }

    fn persist_machines(&self) {
        self.storage
            .replace_machines(&self.snapshot_machine_records())
            .expect("persist machine snapshot");
    }

    fn persist_player(&self, player: PlayerId) {
        let state = self
            .players
            .iter()
            .find(|state| state.player == player)
            .expect("persisted player state missing");
        let (unlocked, progress) = state.achievements.snapshot();
        self.storage
            .write_player(
                state.public_key,
                &PlayerRecord {
                    position: state.position,
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    inventory: state.inventory.clone(),
                    selected_slot: 0,
                    equipment: PlayerEquipmentRecord::default(),
                    stats: PlayerStatsRecord::default(),
                    body: PlayerBodyRecord::uniform(PlayerBodyPartRecord::new(100.0, 0)),
                    blueprints: Vec::new(),
                    tech_unlocked: Vec::new(),
                    achievements: cosmos_storage::PlayerAchievementRecord { unlocked, progress },
                },
            )
            .expect("persist player record");
    }

    fn persist_players(&self) {
        for state in &self.players {
            self.persist_player(state.player);
        }
    }

    fn can_player_remove_voxel(&self, player: PlayerId, pos: WorldPos) -> bool {
        !matches!(self.player(player).mode, ServerPlayerMode::Adventure)
            || self.simulation.terrain.placed.contains(&pos)
    }

    fn restore_creatures(&mut self) -> bool {
        let records = self
            .storage
            .load_creatures()
            .expect("load creature snapshot");
        if records.is_empty() {
            return false;
        }
        self.creatures.clear();
        self.next_creature_id = 1;
        for record in records {
            let def = self.creature_def(&record.species_name);
            let _ = terrain::occupy(
                &mut self.world,
                record.pose.position,
                record.material,
                &def,
                &self.materials,
            );
            self.next_creature_id = self.next_creature_id.max(record.id + 1);
            self.creatures.push(ServerCreatureState {
                id: record.id,
                species_name: record.species_name,
                pose: record.pose,
                profile: record.profile,
                material: record.material,
                home: record.home,
                health: record.health,
                activity: HabitatState::restore(record.needs, record.patrol_index),
                variation: record.variation,
            });
        }
        true
    }

    fn chunk_packets_for_region(
        world: &mut GameWorld,
        region: &cosmos_net::SubscribeRegion,
    ) -> Result<Vec<ChunkDataPacket>, String> {
        let mut coords = chunk_coords_in_radius(region.center, region.radius);
        coords.sort_by_key(|&coord| manhattan_distance(coord, region.center));
        world.ensure_chunks(&coords);
        coords
            .into_iter()
            .map(|coord| {
                let chunk = world
                    .voxels()
                    .get_chunk(coord)
                    .ok_or_else(|| format!("chunk {coord:?} unavailable"))?;
                ChunkDataPacket::encode_chunk(chunk)
                    .map_err(|error| format!("encode chunk {coord:?}: {error}"))
            })
            .collect()
    }

    fn player_for_session(&self, session: SessionId) -> &PlayerState {
        let player = self
            .clients
            .iter()
            .find(|client| client.session == session)
            .expect("connected session missing client")
            .player;
        self.player(player)
    }

    fn player_index(&self, player: PlayerId) -> usize {
        self.players
            .iter()
            .position(|state| state.player == player)
            .expect("player state missing")
    }

    fn player(&self, player: PlayerId) -> &PlayerState {
        &self.players[self.player_index(player)]
    }

    fn player_mut(&mut self, player: PlayerId) -> &mut PlayerState {
        let index = self.player_index(player);
        &mut self.players[index]
    }

    fn voice_medium_at(&mut self, position: WorldPos) -> VoiceAcousticMedium {
        let water = self
            .materials
            .id_of("water")
            .expect("materials.toml must define water");
        classify_voice_medium(self.world.get_voxel_lazy(position), water)
    }

    fn robot_material(&self) -> MaterialId {
        self.materials
            .id_of("service_robot")
            .expect("materials.toml must define service_robot")
    }

    fn default_machine_state(&self, material: MaterialId) -> ServerMachineState {
        let machine = self
            .machines
            .get_by_material(material)
            .unwrap_or_else(|| panic!("missing machine definition for material {material}"));
        ServerMachineState {
            facing: Direction::PosZ,
            material,
            state: MachineState {
                recipe: self.recipes.first_for_machine_material(material),
                progress: 0,
                input_buffer: std::iter::empty().collect(),
                output_buffer: std::iter::empty().collect(),
                powered: machine.base_power_watts <= 0.0,
                temperature: 293,
            },
        }
    }

    fn robot_at(&self, pos: WorldPos) -> Option<usize> {
        self.robots
            .iter()
            .position(|robot| robot.pose.position == pos)
    }

    fn spawn_robot(&mut self, pos: WorldPos) {
        let material = self.robot_material();
        let replaced = self.world.set_voxel_lazy(pos, Voxel::solid(material));
        assert!(
            replaced.material == 0,
            "server robot spawn at {pos:?} replaced non-empty voxel {}",
            replaced.material
        );
        self.simulation.terrain.placed.insert(pos);
        self.robots.push(ServerRobotState {
            id: self.next_robot_id,
            pose: ActorPose {
                position: pos,
                facing: Direction::PosZ,
                eye_height: 1.0,
            },
            profile: ActorProfile {
                movement: MovementProfile {
                    speed: 3.5,
                    can_translate: true,
                    can_step_over_solids: true,
                },
                sensors: SensorProfile {
                    sight_range: 24.0,
                    interaction_range: 2.5,
                },
            },
            material,
            carried: None,
            traveled_voxels: 0,
        });
        self.next_robot_id += 1;
    }

    fn creature_at(&self, pos: WorldPos) -> Option<&ServerCreatureState> {
        self.creatures.iter().find(|c| c.pose.position == pos)
    }

    fn voxel_change(&self, pos: WorldPos) -> RoutedPacket<ServerPacket> {
        ServerPacket::VoxelChange(cosmos_net::VoxelChange {
            pos,
            material: self.world.voxels().get_voxel(pos).material,
        })
        .into_routed()
    }

    fn terrain_edited(&mut self, pos: WorldPos, previous: Voxel) {
        self.simulation
            .terrain_edited(self.world.voxels_mut(), &self.materials, pos, previous);
    }

    fn publish_terrain(&mut self, outgoing: &mut Vec<RoutedPacket<ServerPacket>>) {
        if let Some(update) = self.simulation.terrain.take_update(self.world.voxels()) {
            outgoing.push(ServerPacket::Terrain(update).into_routed());
        }
    }

    fn remove_world_actor_or_voxel(&mut self, pos: WorldPos) -> Option<MaterialId> {
        if let Some(index) = self.robot_at(pos) {
            let previous = self.world.get_voxel_lazy(pos);
            let robot = self.robots.remove(index);
            let _ = self
                .world
                .set_voxel_lazy(robot.pose.position, Voxel::VACUUM);
            self.simulation.terrain.placed.remove(&robot.pose.position);
            self.terrain_edited(pos, previous);
            return Some(robot.material);
        }
        let previous = self.world.get_voxel_lazy(pos);
        let occupant = self.creature_at(pos).map(|c| c.material);
        let removed = terrain::excavate(&mut self.world, &self.materials, pos, occupant);
        if removed.is_some() {
            self.simulation.terrain.placed.remove(&pos);
            self.terrain_edited(pos, previous);
            self.machine_blocks.remove(&pos);
            self.mechanical_blocks.remove(&pos);
            if let Some(processor) = self.script_runtime.get_by_pos(pos).cloned() {
                let _ = self.script_runtime.remove(processor.id);
                self.script_owners.remove(&processor.id);
                self.processor_targets.remove(&processor.id);
                self.processor_radios.remove(&pos);
                self.processor_disks.remove(&pos);
                self.persist_all_scripts();
            }
        }
        removed
    }

    fn restore_chunks(&mut self) {
        for record in self.storage.load_chunks().expect("load persisted chunks") {
            let bundle = cosmos_storage::decode_chunk_bundle(&record).unwrap_or_else(|error| {
                panic!("decode persisted chunk {:?}: {error}", record.coord)
            });
            self.world.voxels_mut().insert_chunk(bundle.chunk);
        }
        self.world.voxels_mut().clear_render_dirty();
        self.world.voxels_mut().clear_storage_dirty();
        self.tick = Tick(self.storage.world_tick().expect("load terrain tick"));
        self.simulation.terrain.restore(
            self.storage
                .load_falling_terrain()
                .expect("load moving terrain"),
        );
        self.simulation.terrain.placed = self
            .storage
            .load_placed_voxels()
            .expect("load placed voxel snapshot")
            .into_iter()
            .collect();
    }

    fn restore_machine_blocks(&mut self) {
        self.machine_blocks.clear();
        for record in self.storage.load_machines().expect("load machine snapshot") {
            let world_material = self.world.get_voxel_lazy(record.pos).material;
            assert_eq!(
                world_material, record.material,
                "persisted machine at {:?} expected material {} but found {}",
                record.pos, record.material, world_material
            );
            self.machine_blocks.insert(
                record.pos,
                ServerMachineState {
                    facing: Direction::PosZ,
                    material: record.material,
                    state: MachineState {
                        recipe: record.recipe,
                        progress: record.progress,
                        input_buffer: record.input_buffer.into_iter().collect(),
                        output_buffer: record.output_buffer.into_iter().collect(),
                        powered: record.powered,
                        temperature: record.temperature,
                    },
                },
            );
        }
        for (coord, chunk) in self.world.voxels().iter_chunks() {
            for (index, material) in chunk.material.iter().copied().enumerate() {
                if self.machines.get_by_material(material).is_none() {
                    continue;
                }
                let local = cosmos_core::coord::LocalPos::from_index(index);
                let pos = coord.to_world_pos(local);
                if !self.machine_blocks.contains_key(&pos) {
                    self.machine_blocks
                        .insert(pos, self.default_machine_state(material));
                }
            }
        }
    }

    fn restore_robots(&mut self) {
        self.robots.clear();
        self.next_robot_id = 1;
        let robot_material = self.robot_material();
        let robot_positions =
            self.world
                .voxels()
                .iter_chunks()
                .flat_map(|(coord, chunk)| {
                    chunk.material.iter().copied().enumerate().filter_map(
                        move |(index, material)| {
                            if material != robot_material {
                                return None;
                            }
                            let local = cosmos_core::coord::LocalPos::from_index(index);
                            Some(coord.to_world_pos(local))
                        },
                    )
                })
                .collect::<Vec<_>>();
        for pos in robot_positions {
            self.robots.push(ServerRobotState {
                id: self.next_robot_id,
                pose: ActorPose {
                    position: pos,
                    facing: Direction::PosZ,
                    eye_height: 1.0,
                },
                profile: ActorProfile {
                    movement: MovementProfile {
                        speed: 3.5,
                        can_translate: true,
                        can_step_over_solids: true,
                    },
                    sensors: SensorProfile {
                        sight_range: 24.0,
                        interaction_range: 2.5,
                    },
                },
                material: robot_material,
                carried: None,
                traveled_voxels: 0,
            });
            self.next_robot_id += 1;
        }
    }

    fn restore_scripts(&mut self) {
        self.processor_radios.clear();
        self.processor_disks.clear();
        let records = self.storage.load_scripts().expect("load persisted scripts");
        for (_, record) in records {
            let processor = ProcessorInstance::new(
                ProcessorId(record.id),
                record.pos,
                record.chip,
                ScriptSource {
                    processor_pos: record.pos,
                    language: record.program.language(),
                    source_code: record.editor_buffer.clone(),
                },
                ScriptModule {
                    processor_pos: record.pos,
                    language: record.program.language(),
                    wasm_bytes: match &record.program {
                        ScriptProgram::Python(_) => None,
                        ScriptProgram::Wasm(component) => Some(component.component_bytes.clone()),
                    },
                },
            );
            self.script_runtime
                .validate_and_upsert(&self.script_validator, processor)
                .unwrap_or_else(|error| {
                    panic!("restore persisted script at {:?}: {error}", record.pos)
                });
            self.processor_radios
                .insert(record.pos, FxHashMap::default());
            self.processor_disks.insert(
                record.pos,
                record
                    .disk_pages
                    .iter()
                    .filter_map(|page| {
                        u32::try_from(page.addr)
                            .ok()
                            .map(|addr| (addr, page.data.clone()))
                    })
                    .collect(),
            );
            if record.running {
                let processor_id = self
                    .script_runtime
                    .get_by_pos(record.pos)
                    .map(|processor| processor.id)
                    .expect("restored processor must be indexed by position");
                self.script_runtime
                    .start(processor_id)
                    .expect("start restored processor");
            }
        }
    }

    fn persist_processor_state(&self, id: ProcessorId, running: bool) {
        let processor = self
            .script_runtime
            .get(id)
            .unwrap_or_else(|| panic!("persisted processor state missing {id:?}"));
        let record = self.script_record(processor, running);
        self.storage
            .write_script(world_pos_key(processor.pos), &record)
            .expect("persist processor script state");
    }

    fn persist_all_scripts(&self) {
        let records = self
            .script_runtime
            .iter()
            .map(|(_, processor)| {
                self.script_record(processor, self.script_runtime.is_running(processor.id))
            })
            .collect::<Vec<_>>();
        self.storage
            .replace_scripts(&records)
            .expect("replace persisted script snapshot");
    }

    fn script_record(&self, processor: &ProcessorInstance, running: bool) -> ScriptRecord {
        ScriptRecord {
            id: processor.id.0,
            pos: processor.pos,
            chip: processor.chip,
            editor_buffer: processor.source.source_code.clone(),
            program: match processor.source.language {
                ScriptLanguage::Python => {
                    let source_text = String::from_utf8(processor.source.source_code.clone())
                        .unwrap_or_else(|error| {
                            panic!("persisted python source must be utf8: {error}")
                        });
                    ScriptProgram::Python(PythonSource { source_text })
                }
                ScriptLanguage::Wasm => ScriptProgram::Wasm(WasmComponent {
                    component_bytes: processor.module.wasm_bytes.clone().unwrap_or_else(|| {
                        panic!(
                            "persisted wasm processor missing component bytes {:?}",
                            processor.id
                        )
                    }),
                }),
            },
            disk_pages: self.serialized_disk_pages(processor.pos),
            running,
        }
    }

    fn serialized_disk_pages(&self, pos: WorldPos) -> Vec<ScriptDiskPageRecord> {
        let mut pages = self
            .processor_disks
            .get(&pos)
            .into_iter()
            .flat_map(|disk| disk.iter())
            .map(|(addr, data)| ScriptDiskPageRecord {
                addr: u64::from(*addr),
                data: data.clone(),
            })
            .collect::<Vec<_>>();
        pages.sort_by_key(|page| page.addr);
        pages
    }

    fn apply_player_event(
        &mut self,
        player: PlayerId,
        event: &str,
        count: u64,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        let index = self.player_index(player);
        let unlocked =
            self.players[index]
                .achievements
                .apply_event(event, count, &self.achievements);
        unlocked
            .into_iter()
            .map(|achievement| {
                ServerPacket::AchievementUnlock {
                    achievement_id: achievement.as_str().to_owned(),
                }
                .into_routed()
            })
            .collect()
    }

    fn bootstrap_creatures(&mut self) {
        let spawn = self
            .active_planet
            .spawn_point
            .expect("active planet spawn point missing");
        self.populate_habitat(spawn, true);
    }

    fn populate_habitat(&mut self, anchor: WorldPos, initial: bool) {
        let tick = self.tick.0;
        let maintenance = tick.is_multiple_of(CREATURE_RESPAWN_INTERVAL_TICKS);
        let groups = terrain::spawning_species(&self.world, &self.active_planet, tick, |name| {
            initial || (maintenance && !self.creatures.iter().any(|c| c.species_name == name))
        });
        for def in groups {
            let remaining = self
                .file_config
                .performance
                .max_creatures
                .saturating_sub(self.creatures.len());
            let residents = self
                .creatures
                .iter()
                .filter(|c| c.species_name == def.name)
                .map(|c| c.pose.position)
                .collect::<Vec<_>>();
            let group = self
                .habitat_terrain(None)
                .spawn_group(&def, anchor, tick, residents, remaining);
            for pos in group {
                self.spawn_creature(&def, pos);
            }
        }
    }

    fn creature_def(&self, species_name: &str) -> CreatureDef {
        self.world
            .creatures()
            .get_by_name(species_name)
            .unwrap_or_else(|| panic!("missing creature species {species_name}"))
            .clone()
    }

    fn habitat_terrain(
        &mut self,
        moving: Option<u64>,
    ) -> HabitatTerrain<'_, impl Fn(WorldPos) -> bool> {
        let players = &self.players;
        let planet = &self.active_planet;
        let creatures = &self.creatures;
        let robots = &self.robots;
        let machines = &self.machine_blocks;
        HabitatTerrain {
            rate: self.config.tick_rate_hz,
            world: &mut self.world,
            planet,
            materials: &self.materials,
            occupied: move |pos| {
                players.iter().any(|p| {
                    p.connected
                        && (p.position == pos || planet.habitat_offset(p.position, 0, 1, 0) == pos)
                }) || creatures
                    .iter()
                    .any(|c| Some(c.id) != moving && c.pose.position == pos)
                    || robots.iter().any(|r| r.pose.position == pos)
                    || machines.contains_key(&pos)
            },
        }
    }

    fn spawn_creature(&mut self, def: &CreatureDef, pos: WorldPos) {
        let material = creature_display_material_runtime(def, self.active_planet.surface_material);
        let _ = terrain::occupy(&mut self.world, pos, material, def, &self.materials);
        let creature = ServerCreatureState {
            id: self.next_creature_id,
            species_name: def.name.clone(),
            pose: cosmos_engine::fauna::habitat::initial_pose(
                self.next_creature_id,
                def,
                &self.active_planet,
                pos,
            ),
            profile: ActorProfile {
                movement: MovementProfile {
                    speed: def.stats.speed,
                    can_translate: true,
                    can_step_over_solids: false,
                },
                sensors: SensorProfile {
                    sight_range: def.senses.sight_range,
                    interaction_range: 2.5,
                },
            },
            material,
            home: pos,
            health: def.stats.max_health,
            activity: HabitatState::default(),
            variation: def.body_plan.variation,
        };
        self.creatures.push(creature);
        self.next_creature_id += 1;
    }

    fn creature_spawn_packet(creature: &ServerCreatureState) -> cosmos_net::CreatureSpawn {
        cosmos_net::CreatureSpawn {
            creature_id: creature.id,
            species_name: creature.species_name.clone(),
            pose: creature.pose,
            material: creature.material,
            variation: creature.variation,
            health: creature.health,
        }
    }

    const fn creature_update_packet(creature: &ServerCreatureState) -> cosmos_net::CreatureUpdate {
        cosmos_net::CreatureUpdate {
            creature_id: creature.id,
            pose: creature.pose,
            health: creature.health,
            hunger: creature.activity.needs.hunger,
            fear: creature.activity.needs.fear,
            fatigue: creature.activity.needs.fatigue,
        }
    }

    fn creature_death_packet(&self, creature: &ServerCreatureState) -> cosmos_net::CreatureDeath {
        let def = self
            .world
            .creatures()
            .get_by_name(&creature.species_name)
            .expect("registered creature");
        creature_death(
            &self.active_planet,
            self.tick.0,
            creature.id,
            creature.pose,
            def,
        )
    }

    fn remove_creature_by_id(&mut self, id: u64) -> Option<ServerCreatureState> {
        let index = self
            .creatures
            .iter()
            .position(|creature| creature.id == id)?;
        let creature = self.creatures.remove(index);
        self.clear_creature_target_references(id);
        let _ = terrain::vacate(&mut self.world, creature.pose.position, creature.material);
        Some(creature)
    }

    fn clear_creature_target_references(&mut self, creature_id: u64) {
        self.processor_targets
            .retain(|_, target| *target != creature_id);
    }

    fn sample_creature_sensors(&self) -> Vec<CreatureSensorSample> {
        self.creatures
            .iter()
            .map(|creature| {
                let def = self.creature_def(&creature.species_name);
                let hostile = behavior_tree_can_attack(
                    self.world
                        .behaviors()
                        .get(&def.behavior)
                        .unwrap_or_else(|| panic!("missing behavior tree {}", def.behavior)),
                );
                CreatureSensorSample {
                    id: creature.id,
                    species: creature.species_name.clone(),
                    pos: creature.pose.position,
                    health: creature.health,
                    hostile,
                }
            })
            .collect()
    }

    fn sample_cell_at(
        &mut self,
        origin: WorldPos,
        offset: CellOffset,
        samples: &mut CellSensorSamples,
    ) {
        let absolute = offset_world_pos(origin, offset);
        let (coord, local) = absolute.to_chunk_and_local();
        samples
            .sensed_voxels
            .insert(offset, self.world.get_voxel_lazy(absolute).material);
        if let Some(signal) = self.signal_state.voxels.get(&absolute) {
            samples.signal_values.insert(
                SignalSampleKey {
                    offset,
                    channel: signal.channel,
                },
                signal.strength,
            );
        }
        if let Some(machine) = self.machine_blocks.get(&absolute) {
            let status = match machine.state.status() {
                cosmos_industry::MachineStatus::Idle => ScriptMachineStatus::Idle,
                cosmos_industry::MachineStatus::Working => ScriptMachineStatus::Working,
                cosmos_industry::MachineStatus::Blocked => ScriptMachineStatus::Blocked,
                cosmos_industry::MachineStatus::Unpowered => ScriptMachineStatus::Unpowered,
            };
            samples.machine_statuses.insert(offset, status);
            samples.machine_progress.insert(
                offset,
                machine
                    .state
                    .progress_fraction(&self.recipes)
                    .clamp(0.0, 1.0),
            );
            #[expect(
                clippy::cast_precision_loss,
                reason = "machine power demand in milliwatts fits within f32 mantissa"
            )]
            let demand_w =
                machine_power_demand_milliwatts(self.machines.get_by_material(machine.material))
                    as f32
                    / 1000.0;
            let sat = f32::from(power_satisfaction_milli(machine.state.powered)) / 1000.0;
            samples.power_supply_w.insert(offset, demand_w * sat);
            samples.power_demand_w.insert(offset, demand_w);
            samples.power_satisfaction.insert(offset, sat);
        }
        if let Some(chunk_agri) = self.agriculture.get(&coord) {
            if let Some(soil) = chunk_agri.soils.get(&local) {
                samples.soil_moisture.insert(offset, soil.moisture);
                samples.soil_nutrient.insert(offset, soil.nutrient);
            }
            if let Some(crop) = chunk_agri.crops.get(&local) {
                samples.crop_stage.insert(offset, crop.stage);
                samples.crop_harvestable.insert(offset, crop.harvestable);
            }
        }
        if let Some(logistics) = self.logistics_blocks.get(&absolute) {
            if let Some(items) = logistics.container_material_items(&self.items) {
                samples.container_items.insert(
                    offset,
                    items
                        .into_iter()
                        .map(|(material, count)| ContainerItemSample { material, count })
                        .collect(),
                );
                samples.container_capacities.insert(
                    offset,
                    logistics
                        .container_capacity()
                        .expect("container items require container capacity"),
                );
            }
            if let Some(speed) = logistics.belt_speed() {
                samples.belt_speeds.insert(offset, speed);
            }
        }
        if let Some(mechanical) = self.mechanical_blocks.get(&absolute) {
            let kind = match &mechanical.kind {
                MechanicalKind::Piston { .. } => MechanicalSampleKind::Piston,
                MechanicalKind::Motor { .. } => MechanicalSampleKind::Motor,
                MechanicalKind::Hinge { .. } => MechanicalSampleKind::Hinge,
                MechanicalKind::Rotator => MechanicalSampleKind::Rotator,
            };
            samples.mechanical_samples.insert(
                offset,
                MechanicalSample {
                    kind,
                    current_value: mechanical.current_value,
                    target_value: mechanical.target_value,
                },
            );
        }
    }

    fn sample_script_context(&mut self, pos: WorldPos) -> ScriptTickContext {
        let facing = self
            .machine_blocks
            .get(&pos)
            .map_or(Direction::PosZ, |machine| machine.facing);
        let creature_samples = self.sample_creature_sensors();
        let mut samples = CellSensorSamples::default();
        for dz in -cosmos_script::SCRIPT_SENSOR_RANGE..=cosmos_script::SCRIPT_SENSOR_RANGE {
            for dy in -cosmos_script::SCRIPT_SENSOR_RANGE..=cosmos_script::SCRIPT_SENSOR_RANGE {
                for dx in -cosmos_script::SCRIPT_SENSOR_RANGE..=cosmos_script::SCRIPT_SENSOR_RANGE {
                    self.sample_cell_at(pos, CellOffset::new(dx, dy, dz), &mut samples);
                }
            }
        }
        let processor_voxel = self.world.get_voxel_lazy(pos);
        ScriptTickContext {
            world_seed: self.active_planet.seed,
            tick: self.tick.0,
            sensor_distance_m: sensor_distance_ahead(
                pos,
                facing,
                cosmos_script::SCRIPT_SENSOR_RANGE,
                |target| self.world.get_voxel_lazy(target).material,
            ),
            temperature_k: processor_voxel.temperature_kelvin(),
            pressure_pa: processor_voxel.pressure_pascal(),
            soil_moisture: samples.soil_moisture,
            soil_nutrient: samples.soil_nutrient,
            crop_stage: samples.crop_stage,
            crop_harvestable: samples.crop_harvestable,
            container_items: samples.container_items,
            container_capacities: samples.container_capacities,
            belt_speeds: samples.belt_speeds,
            mechanical_samples: samples.mechanical_samples,
            thruster_sample: self.processor_thrusters.get(&pos).copied(),
            orbit_sample: self.processor_orbits.get(&pos).copied(),
            creature_samples,
            sensed_voxels: samples.sensed_voxels,
            signal_values: samples.signal_values,
            machine_statuses: samples.machine_statuses,
            machine_progress: samples.machine_progress,
            power_supply_w: samples.power_supply_w,
            power_demand_w: samples.power_demand_w,
            power_satisfaction: samples.power_satisfaction,
            radio_messages: self
                .processor_radios
                .get(&pos)
                .cloned()
                .unwrap_or_else(FxHashMap::default),
            disk_pages: self
                .processor_disks
                .get(&pos)
                .cloned()
                .unwrap_or_else(FxHashMap::default),
            ..ScriptTickContext::default()
        }
    }

    fn tick_scripts(&mut self) -> Vec<RoutedPacket<ServerPacket>> {
        let active = self
            .script_runtime
            .active_processors()
            .map(|(id, processor)| (*id, processor.pos))
            .collect::<Vec<_>>();
        if active.is_empty() {
            return Vec::new();
        }
        let budgets = self
            .script_runtime
            .allocated_budgets(self.config.script_budget);
        let contexts = active
            .iter()
            .map(|(id, pos)| (*id, self.sample_script_context(*pos)))
            .collect::<FxHashMap<_, _>>();
        let mut outgoing = Vec::new();
        for result in self.script_runtime.tick(&budgets, contexts) {
            match result {
                ScriptTickResult::Output(output) => {
                    let processor_id = output.processor;
                    if let Err(error) = self.apply_script_output(&mut outgoing, output) {
                        outgoing.push(
                            ServerPacket::ScriptError {
                                pos: error.0,
                                error: error.1.clone(),
                            }
                            .into_routed(),
                        );
                        let processor_id = self
                            .script_runtime
                            .get_by_pos(error.0)
                            .map(|processor| processor.id)
                            .expect("script error position must resolve to processor");
                        self.script_runtime
                            .stop(processor_id)
                            .expect("stop trapping processor");
                        self.persist_processor_state(processor_id, false);
                    } else {
                        self.persist_processor_state(processor_id, true);
                    }
                }
                ScriptTickResult::Trap(trap) => {
                    if trap.circuit_breaker_tripped {
                        self.persist_processor_state(trap.processor, false);
                    }
                    outgoing.push(
                        ServerPacket::ScriptError {
                            pos: trap.pos,
                            error: trap.error,
                        }
                        .into_routed(),
                    );
                }
            }
        }
        outgoing
    }

    fn apply_script_radio_consume(&mut self, pos: WorldPos, channel: u8) -> Result<(), String> {
        let Some(queues) = self.processor_radios.get_mut(&pos) else {
            return Err(format!(
                "script radio consume missing processor queues at {pos:?}"
            ));
        };
        let Some(queue) = queues.get_mut(&channel) else {
            return Err(format!(
                "script radio consume missing channel {channel} at {pos:?}"
            ));
        };
        if queue.pop_front().is_none() {
            return Err(format!(
                "script radio consume found empty channel {channel} at {pos:?}"
            ));
        }
        Ok(())
    }

    fn apply_script_place_voxel(
        &mut self,
        pos: WorldPos,
        offset: CellOffset,
        material: MaterialId,
        outgoing: &mut Vec<RoutedPacket<ServerPacket>>,
    ) -> Result<(), String> {
        if self.materials.get(material).is_none() {
            return Err(format!("script placed unknown material {material}"));
        }
        let target = offset_world_pos(pos, offset);
        let previous = self.world.get_voxel_lazy(target);
        if self.simulation.terrain.occupies(target) || previous.material != 0 {
            return Err(format!("script place target {target:?} is occupied"));
        }
        if material == self.robot_material() {
            self.spawn_robot(target);
        } else {
            let _ = place_voxel_for_player(&mut self.world, &self.materials, target, material);
            self.simulation.terrain.placed.insert(target);
            self.terrain_edited(target, previous);
            if self.machines.get_by_material(material).is_some() {
                self.machine_blocks
                    .insert(target, self.default_machine_state(material));
            }
        }
        outgoing.push(
            ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                pos: target,
                material,
            })
            .into_routed(),
        );
        Ok(())
    }

    fn apply_script_fire_weapon(
        &mut self,
        processor_id: ProcessorId,
        pos: WorldPos,
        outgoing: &mut Vec<RoutedPacket<ServerPacket>>,
    ) -> Result<(), String> {
        let Some(target_id) = self.processor_targets.get(&processor_id).copied() else {
            return Err("script weapon has no selected creature".into());
        };
        let Some(target_pos) = self
            .creatures
            .iter()
            .find(|creature| creature.id == target_id)
            .map(|creature| creature.pose.position)
        else {
            return Err(format!(
                "script weapon target creature {target_id} is missing"
            ));
        };
        let dx = target_pos.x - pos.x;
        let dy = target_pos.y - pos.y;
        let dz = target_pos.z - pos.z;
        let max_distance_sq = i128::from(SCRIPT_ACTION_RANGE) * i128::from(SCRIPT_ACTION_RANGE);
        let distance_sq = i128::from(dx) * i128::from(dx)
            + i128::from(dy) * i128::from(dy)
            + i128::from(dz) * i128::from(dz);
        if distance_sq > max_distance_sq {
            return Err(format!(
                "script weapon target creature {target_id} is out of range from {pos:?}"
            ));
        }
        let Some(creature) = self.remove_creature_by_id(target_id) else {
            return Err(format!(
                "script weapon target creature {target_id} is missing"
            ));
        };
        outgoing.push(self.voxel_change(creature.pose.position));
        outgoing
            .push(ServerPacket::CreatureDeath(self.creature_death_packet(&creature)).into_routed());
        Ok(())
    }

    fn apply_script_set_machine_recipe(
        &mut self,
        offset: CellOffset,
        pos: WorldPos,
        recipe_name: &str,
    ) -> Result<(), String> {
        let target = offset_world_pos(pos, offset);
        let Some(machine) = self.machine_blocks.get_mut(&target) else {
            return Err(format!(
                "script machine set_recipe target {target:?} is missing"
            ));
        };
        let Some((recipe_id, _)) = self.recipes.iter().enumerate().find(|(_, recipe)| {
            recipe.name.as_ref() == recipe_name && recipe.machine_material == machine.material
        }) else {
            return Err(format!(
                "script machine set_recipe unknown recipe {recipe_name} for material {}",
                machine.material
            ));
        };
        let recipe_id =
            u16::try_from(recipe_id).expect("recipe registry index must fit within u16");
        machine.state.set_recipe(Some(recipe_id));
        Ok(())
    }

    fn apply_script_container_insert(
        &mut self,
        target: WorldPos,
        material: MaterialId,
        count: u16,
    ) -> Result<(), String> {
        let Some(logistics) = self.logistics_blocks.get_mut(&target) else {
            return Err(format!(
                "script container insert target {target:?} is missing"
            ));
        };
        let Some(item) = self.items.item_for_material(material) else {
            return Err(format!(
                "script container insert material {material} has no backing item"
            ));
        };
        if !logistics.container_insert(ItemStack {
            item,
            count,
            durability: None,
        }) {
            return Err(format!("script container insert target {target:?} is full"));
        }
        Ok(())
    }

    fn apply_script_container_extract(
        &mut self,
        target: WorldPos,
        material: MaterialId,
        count: u16,
    ) -> Result<(), String> {
        let Some(logistics) = self.logistics_blocks.get_mut(&target) else {
            return Err(format!(
                "script container extract target {target:?} is missing"
            ));
        };
        let Some(item) = self.items.item_for_material(material) else {
            return Err(format!(
                "script container extract material {material} has no backing item"
            ));
        };
        let extracted = logistics.container_extract(item, count);
        if extracted != count {
            return Err(format!(
                "script container extract target {target:?} expected {count} but removed {extracted}"
            ));
        }
        Ok(())
    }

    fn apply_script_agriculture_effect(
        &mut self,
        pos: WorldPos,
        effect: &ScriptEffect,
    ) -> Result<(), String> {
        match *effect {
            ScriptEffect::AgricultureHarvest { offset } => {
                let target = offset_world_pos(pos, offset);
                harvest_crop(
                    self.world.voxels_mut(),
                    &mut self.agriculture,
                    &self.crops,
                    target,
                )
                .map_err(|error| {
                    format!("script agri.harvest target {target:?} failed: {error}")
                })?;
                self.simulation.terrain.placed.remove(&target);
            }
            ScriptEffect::AgriculturePlant {
                offset,
                seed_material,
            } => {
                let target = offset_world_pos(pos, offset);
                plant_crop(
                    self.world.voxels_mut(),
                    &mut self.agriculture,
                    &self.crops,
                    target,
                    seed_material,
                )
                .map_err(|error| format!("script agri.plant target {target:?} failed: {error}"))?;
                self.simulation.terrain.placed.insert(target);
            }
            ScriptEffect::AgricultureFertilize { offset } => {
                let target = offset_world_pos(pos, offset);
                fertilize_crop(&mut self.agriculture, target).map_err(|error| {
                    format!("script agri.fertilize target {target:?} failed: {error}")
                })?;
            }
            _ => unreachable!("non-agriculture effect passed to apply_script_agriculture_effect"),
        }
        Ok(())
    }

    fn apply_script_mechanical_or_logistics_effect(
        &mut self,
        pos: WorldPos,
        effect: &ScriptEffect,
    ) -> Result<(), String> {
        match *effect {
            ScriptEffect::SetMotorAngularVelocity { offset, rad_per_s } => {
                let target = offset_world_pos(pos, offset);
                set_motor_angular_velocity(&mut self.mechanical_blocks, target, rad_per_s).map_err(
                    |error| {
                        format!(
                            "script actuator.motor_set_angular_velocity target {target:?} failed: {error}"
                        )
                    },
                )?;
            }
            ScriptEffect::SetPistonTarget {
                offset,
                extension_m,
            } => {
                let target = offset_world_pos(pos, offset);
                set_piston_target(&mut self.mechanical_blocks, target, extension_m).map_err(
                    |error| {
                        format!(
                            "script actuator.piston_set_target target {target:?} failed: {error}"
                        )
                    },
                )?;
            }
            ScriptEffect::SetHingeAngle { offset, angle_rad } => {
                let target = offset_world_pos(pos, offset);
                let Some(state) = self.mechanical_blocks.get_mut(&target) else {
                    return Err(format!(
                        "script actuator.hinge_set_angle target {target:?} is missing mechanical state"
                    ));
                };
                let MechanicalKind::Hinge { max_angle } = state.kind else {
                    return Err(format!(
                        "script actuator.hinge_set_angle target {target:?} is not a hinge"
                    ));
                };
                if angle_rad.abs() > max_angle {
                    return Err(format!(
                        "script actuator.hinge_set_angle angle {angle_rad} exceeds max {max_angle}"
                    ));
                }
                state.target_value = angle_rad;
            }
            ScriptEffect::SetThrusterPower { fraction } => {
                let Some(thruster) = self.processor_thrusters.get_mut(&pos) else {
                    return Err(format!(
                        "script actuator.thruster_set_power processor {pos:?} is missing thruster state"
                    ));
                };
                thruster.target_power = fraction;
            }
            ScriptEffect::ContainerInsert {
                offset,
                material,
                count,
            } => {
                self.apply_script_container_insert(offset_world_pos(pos, offset), material, count)?;
            }
            ScriptEffect::ContainerExtract {
                offset,
                material,
                count,
            } => {
                self.apply_script_container_extract(
                    offset_world_pos(pos, offset),
                    material,
                    count,
                )?;
            }
            ScriptEffect::SorterSetFilter { offset, material } => {
                let target = offset_world_pos(pos, offset);
                let Some(logistics) = self.logistics_blocks.get_mut(&target) else {
                    return Err(format!(
                        "script sorter set_filter target {target:?} is missing"
                    ));
                };
                logistics.set_sorter_filter(Some(material));
            }
            ScriptEffect::SignalWrite {
                offset,
                value,
                channel,
            } => {
                let target = offset_world_pos(pos, offset);
                self.signal_state.voxels.insert(
                    target,
                    SignalVoxelState {
                        channel,
                        strength: value,
                    },
                );
            }
            _ => unreachable!("non-mechanical/logistics effect passed"),
        }
        Ok(())
    }

    fn apply_single_script_effect(
        &mut self,
        processor_id: ProcessorId,
        pos: WorldPos,
        effect: ScriptEffect,
        outgoing: &mut Vec<RoutedPacket<ServerPacket>>,
    ) -> Result<(), String> {
        match effect {
            ScriptEffect::Print(text) => {
                outgoing.push(ServerPacket::ScriptOutput { pos, text }.into_routed());
            }
            ScriptEffect::DisplayClear | ScriptEffect::DisplayPixel { .. } => {}
            ScriptEffect::Log { level, message } => {
                tracing::debug!(?pos, ?level, %message, "script log");
            }
            ScriptEffect::RadioSend { channel, payload } => {
                for queues in self.processor_radios.values_mut() {
                    queues
                        .entry(channel)
                        .or_insert_with(VecDeque::new)
                        .push_back(payload.clone());
                }
            }
            ScriptEffect::RadioConsume { channel } => {
                self.apply_script_radio_consume(pos, channel)?;
            }
            ScriptEffect::DiskWrite { addr, data } => {
                self.processor_disks
                    .entry(pos)
                    .or_default()
                    .insert(addr, data);
            }
            ScriptEffect::PlaceVoxel { offset, material } => {
                self.apply_script_place_voxel(pos, offset, material, outgoing)?;
            }
            ScriptEffect::RemoveVoxel { offset } => {
                let target = offset_world_pos(pos, offset);
                if self.remove_world_actor_or_voxel(target).is_none() {
                    return Err(format!("script remove target {target:?} has no terrain"));
                }
                outgoing.push(self.voxel_change(target));
            }
            ScriptEffect::TargetCreature { id } => {
                if self.creatures.iter().all(|creature| creature.id != id) {
                    return Err(format!("script target creature {id} is missing"));
                }
                self.processor_targets.insert(processor_id, id);
            }
            ScriptEffect::FireWeapon => {
                self.apply_script_fire_weapon(processor_id, pos, outgoing)?;
            }
            ScriptEffect::SetMachineRecipe {
                offset,
                recipe_name,
            } => {
                self.apply_script_set_machine_recipe(offset, pos, &recipe_name)?;
            }
            effect @ (ScriptEffect::AgricultureHarvest { .. }
            | ScriptEffect::AgriculturePlant { .. }
            | ScriptEffect::AgricultureFertilize { .. }) => {
                self.apply_script_agriculture_effect(pos, &effect)?;
            }
            effect @ (ScriptEffect::SetMotorAngularVelocity { .. }
            | ScriptEffect::SetPistonTarget { .. }
            | ScriptEffect::SetHingeAngle { .. }
            | ScriptEffect::SetThrusterPower { .. }
            | ScriptEffect::ContainerInsert { .. }
            | ScriptEffect::ContainerExtract { .. }
            | ScriptEffect::SorterSetFilter { .. }
            | ScriptEffect::SignalWrite { .. }) => {
                self.apply_script_mechanical_or_logistics_effect(pos, &effect)?;
            }
        }
        Ok(())
    }

    fn apply_script_output(
        &mut self,
        outgoing: &mut Vec<RoutedPacket<ServerPacket>>,
        output: cosmos_script::ScriptTickOutput,
    ) -> Result<(), (WorldPos, String)> {
        let pos = output.pos;
        let processor_id = output.processor;
        for effect in output.effects {
            self.apply_single_script_effect(processor_id, pos, effect, outgoing)
                .map_err(|error| (pos, error))?;
        }
        Ok(())
    }

    /// Returns read-only access to the authoritative `cosmos-engine` physics and simulation state.
    #[must_use]
    pub const fn simulation(&self) -> &AuthoritativeSimulation {
        &self.simulation
    }

    /// Returns mutable access to the authoritative `cosmos-engine` physics and simulation state.
    pub const fn simulation_mut(&mut self) -> &mut AuthoritativeSimulation {
        &mut self.simulation
    }

    fn tick_once(&mut self) -> Vec<RoutedPacket<ServerPacket>> {
        self.tick = Tick(self.tick.0 + 1);
        let _ = self.simulation.step_physics(
            self.world.voxels_mut(),
            &self.materials,
            &self.active_planet,
            &self.sim_config,
        );
        self.sim_config.weather.dt_seconds = self.config.tick_interval().as_secs_f32();
        let _ = self.simulation.step_voxel_simulation(
            self.world.voxels_mut(),
            &self.materials,
            &self.active_planet,
            &self.sim_config,
            self.active_planet.seed,
            self.tick.0,
            self.players
                .iter()
                .filter(|p| p.connected)
                .map(|p| p.position),
            None,
        );
        let mut outgoing = self.maintain_creature_population();
        outgoing.extend(self.tick_creatures());
        outgoing.extend(self.tick_scripts());
        self.publish_terrain(&mut outgoing);
        self.tick_agriculture();
        for machine in self.machine_blocks.values_mut() {
            let _ = machine.state.tick(&self.recipes, &self.items);
        }
        if self.tick.0.is_multiple_of(DIRTY_FLUSH_INTERVAL_TICKS) {
            self.persist_dirty_chunks();
            self.persist_machines();
            self.persist_creatures();
            self.persist_players();
        }
        outgoing
    }

    fn tick_agriculture(&mut self) {
        let active = self.agriculture.keys().copied().collect::<Vec<_>>();
        let _ = AuthoritativeSimulation::step_agriculture_chunks(
            self.world.voxels_mut(),
            &mut self.agriculture,
            &active,
            &self.crops,
            &self.materials,
            AgricultureConfig::default(),
            self.active_planet.center,
            None,
        );
    }

    fn maintain_creature_population(&mut self) -> Vec<RoutedPacket<ServerPacket>> {
        let tick = self.tick.0;
        if !tick.is_multiple_of(CREATURE_RESPAWN_INTERVAL_TICKS)
            && !self.world.creatures().iter().any(|def| {
                tick.is_multiple_of(u64::from(def.spawn_conditions.spawn_interval_ticks))
            })
        {
            return Vec::new();
        }
        let before = self.creatures.len();
        let mut anchors: Vec<_> = self
            .players
            .iter()
            .filter(|p| p.connected)
            .map(|p| (p.player.0, p.position))
            .collect();
        anchors.sort_unstable_by_key(|&(id, _)| id);
        let mut visited = FxHashSet::default();
        if anchors.is_empty() {
            let spawn = self
                .active_planet
                .spawn_point
                .expect("active planet spawn point missing");
            self.populate_habitat(spawn, false);
        }
        for (_, anchor) in anchors {
            if visited.insert(anchor.to_chunk_and_local().0) {
                self.populate_habitat(anchor, false);
            }
        }
        let mut outgoing = Vec::new();
        for creature in &self.creatures[before..] {
            outgoing.push(
                ServerPacket::CreatureSpawn(Self::creature_spawn_packet(creature)).into_routed(),
            );
            outgoing.push(
                ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                    pos: creature.pose.position,
                    material: creature.material,
                })
                .into_routed(),
            );
        }
        outgoing
    }

    fn fauna_targets(&self) -> Vec<FaunaPlayerTarget> {
        self.players
            .iter()
            .filter(|p| p.connected)
            .map(|p| FaunaPlayerTarget {
                id: p.player.0,
                position: p.position,
                armor: 0.0,
            })
            .collect()
    }

    fn tick_creatures(&mut self) -> Vec<RoutedPacket<ServerPacket>> {
        let players = self.fauna_targets();
        let animals: Vec<_> = self
            .creatures
            .iter()
            .map(|c| {
                let def = self
                    .world
                    .creatures()
                    .get_by_name(&c.species_name)
                    .expect("registered creature");
                (
                    HabitatActor {
                        id: c.id,
                        def,
                        pose: c.pose,
                        home: c.home,
                        health: c.health,
                    },
                    c.activity,
                )
            })
            .collect();
        let steps = self.fauna.step(
            &HabitatTick {
                world: &self.world,
                weather: &self.simulation.weather,
                planet: &self.active_planet,
                materials: &self.materials,
                items: &self.items,
                players: &players,
                tick: self.tick.0,
                rate: self.config.tick_rate_hz,
            },
            &animals,
        );
        let mut outgoing = Vec::new();
        for (index, mut step) in steps.into_iter().enumerate() {
            if let Some(pos) = step.consume(&mut self.world) {
                outgoing.push(
                    ServerPacket::VoxelChange(cosmos_net::VoxelChange { pos, material: 0 })
                        .into_routed(),
                );
            }
            if let Some(target) = step.destination {
                let creature = &self.creatures[index];
                let mut pose = creature.pose;
                let material = creature.material;
                let def = self.creature_def(&creature.species_name);
                let tick = self.tick.0;
                let changes = step.state.stride(
                    &mut self.habitat_terrain(Some(step.id)),
                    tick,
                    &def,
                    &mut pose,
                    material,
                    target,
                );
                if let Some(changes) = changes {
                    self.creatures[index].pose = pose;
                    for (pos, material) in changes {
                        outgoing.push(
                            ServerPacket::VoxelChange(cosmos_net::VoxelChange { pos, material })
                                .into_routed(),
                        );
                    }
                }
            }
            let creature = &mut self.creatures[index];
            creature.activity = step.state;
            if !step.due {
                continue;
            }
            let origin = creature.pose.position;
            if let Some((target, _)) = step.strike
                && origin != target
            {
                creature.pose.facing = cosmos_engine::fauna::step_facing(
                    &self.active_planet,
                    origin,
                    target,
                    creature.pose.facing,
                );
            }
            outgoing.push(
                ServerPacket::CreatureUpdate(Self::creature_update_packet(creature)).into_routed(),
            );
        }
        outgoing
    }

    /// Binds a QUIC server endpoint on `bind_addr`.
    ///
    /// # Errors
    ///
    /// Returns an error if binding or configuring the QUIC endpoint fails.
    pub fn bind_endpoint(
        bind_addr: SocketAddr,
    ) -> Result<cosmos_net::ServerEndpoint, cosmos_net::EndpointError> {
        cosmos_net::ServerEndpoint::bind(bind_addr)
    }

    /// Runs the networked server loop against a bound QUIC `endpoint` until `max_ticks` or `shutdown`.
    ///
    /// # Errors
    ///
    /// Returns an error if the internal event channel closes unexpectedly.
    pub async fn run_with_endpoint(
        &mut self,
        endpoint: cosmos_net::ServerEndpoint,
        max_ticks: Option<u64>,
        shutdown: Option<oneshot::Receiver<()>>,
    ) -> Result<(), ServerRuntimeError> {
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let accept_endpoint = endpoint.endpoint.clone();
        let connection_config = self.config.clone();
        let accept_task = tokio::spawn(async move {
            accept_connections(accept_endpoint, event_tx, connection_config).await;
        });
        let mut connections: FxHashMap<SessionId, RuntimeConnection> = FxHashMap::default();
        let period = self.config.tick_interval();
        let mut interval = tokio::time::interval(period);
        interval.set_missed_tick_behavior(MissedTickBehavior::Skip);
        let shutdown = async move {
            if let Some(signal) = shutdown {
                let _ = signal.await;
            } else {
                std::future::pending::<()>().await;
            }
        };
        tokio::pin!(shutdown);
        let outcome = loop {
            tokio::select! {
                () = &mut shutdown => break Ok(()),
                scheduled = interval.tick() => {
                    let frame = self.runtime_frame();
                    if !frame.is_empty() {
                        broadcast_frame(&mut connections, &frame);
                    }
                    if max_ticks.is_some_and(|limit| self.tick.0 >= limit) {
                        break Ok(());
                    }
                    // An overdue simulation can leave the timer permanently
                    // ready. Let QUIC receive inputs and flush this tick even
                    // on a single-threaded runtime.
                    if scheduled.elapsed() >= period {
                        tokio::task::yield_now().await;
                    }
                }
                event = event_rx.recv() => {
                    let Some(event) = event else {
                        break Err(ServerRuntimeError::ChannelClosed);
                    };
                    self.handle_runtime_event(event, &mut connections);
                }
            }
        };
        self.persist_dirty_chunks();
        endpoint.endpoint.close(0u32.into(), b"server shutdown");
        accept_task.abort();
        outcome
    }

    /// Runs the headless tick loop until `max_ticks` is reached, or indefinitely when `None`.
    pub async fn run(&mut self, max_ticks: Option<u64>) {
        let mut interval = tokio::time::interval(self.config.tick_interval());
        interval.set_missed_tick_behavior(MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            self.runtime_frame();
            if max_ticks.is_some_and(|limit| self.tick.0 >= limit) {
                break;
            }
        }
        self.persist_dirty_chunks();
    }

    fn runtime_frame(&mut self) -> ServerFrame {
        let frame = self.tick_frame();
        if !frame.is_empty() {
            info!(
                tick = self.tick.0,
                routed_packets = frame.packet_count(),
                chat_packets = frame.chat.len(),
                entity_packets = frame.entity_state.len(),
                chunk_packets = frame.chunk_data.len(),
                voxel_packets = frame.voxel_ops.len(),
                "authoritative server tick produced updates"
            );
        }
        frame
    }

    fn handle_runtime_event(
        &mut self,
        event: ServerEvent,
        connections: &mut FxHashMap<SessionId, RuntimeConnection>,
    ) {
        match event {
            ServerEvent::Connected {
                session,
                identity,
                invitation_code,
                outbound,
                transport,
            } => {
                if connections.contains_key(&session) {
                    let _ = outbound.send(ServerFrame::from_routed_packets(
                        self.tick,
                        vec![
                            ServerPacket::error(format!("session {session:?} is already active"))
                                .into_routed(),
                        ],
                    ));
                    transport.close(
                        DisconnectCode::SessionCollision.as_varint(),
                        b"session id collision",
                    );
                    return;
                }
                connections.insert(
                    session,
                    RuntimeConnection {
                        outbound,
                        transport,
                    },
                );
                match self.connect_verified(
                    session,
                    &VerifiedAuth {
                        identity,
                        invitation_code,
                    },
                ) {
                    Ok(packets) => send_direct_packets(connections, session, self.tick, packets),
                    Err(message) => {
                        send_direct_packets(
                            connections,
                            session,
                            self.tick,
                            vec![ServerPacket::error(message).into_routed()],
                        );
                        dispatch_disconnect_packets(connections, session, self.tick, Vec::new());
                    }
                }
            }
            ServerEvent::Packet { session, packet } => match packet {
                ClientPacket::VoiceFrame { opus_data } => {
                    dispatch_targeted_packets(
                        connections,
                        self.tick,
                        self.route_voice_packets(session, &opus_data),
                    );
                }
                packet => {
                    let outcome = self.handle_client_packet_outcome(session, packet);
                    dispatch_targeted_packets(connections, self.tick, outcome.targeted);
                    dispatch_session_packets(connections, session, self.tick, outcome.direct);
                    disconnect_sessions(connections, outcome.disconnects);
                }
            },
            ServerEvent::Disconnected { session } => {
                let responses = self.disconnect(session);
                dispatch_disconnect_packets(connections, session, self.tick, responses);
            }
        }
    }
}

fn offset_world_pos(origin: WorldPos, offset: CellOffset) -> WorldPos {
    WorldPos {
        x: origin.x + i64::from(offset.dx),
        y: origin.y + i64::from(offset.dy),
        z: origin.z + i64::from(offset.dz),
    }
}

fn line_count(source: &str) -> u64 {
    source.lines().count().max(1) as u64
}

#[cfg(test)]
#[expect(
    clippy::cast_sign_loss,
    reason = "chunk coordinate bit-mixing hashes two's-complement bits"
)]
const fn coord_hash(coord: ChunkCoord) -> u64 {
    (coord.x as u64).wrapping_mul(0x9E37_79B1)
        ^ (coord.y as u64).wrapping_mul(0x85EB_CA77)
        ^ (coord.z as u64).wrapping_mul(0xC2B2_AE3D)
}

fn verify_auth_request(
    expected_protocol: u32,
    protocol: u32,
    auth: AuthRequest,
    challenge_nonce: [u8; AUTH_CHALLENGE_BYTES],
) -> Result<VerifiedAuth, String> {
    if protocol != expected_protocol {
        return Err(format!(
            "client protocol {protocol} does not match server protocol {expected_protocol}"
        ));
    }
    let identity = auth
        .verify(challenge_nonce)
        .map_err(|error| format!("identity verification failed: {error}"))?;
    Ok(VerifiedAuth {
        identity,
        invitation_code: auth.invitation_code,
    })
}

const fn player_position_wire(pos: WorldPos) -> cosmos_net::Vec3Wire {
    #[expect(
        clippy::cast_precision_loss,
        reason = "wire entity positions use f32 coordinates"
    )]
    cosmos_net::Vec3Wire::new(pos.x as f32, pos.y as f32, pos.z as f32)
}

const fn manhattan_distance(a: ChunkCoord, b: ChunkCoord) -> i32 {
    (a.x - b.x).abs() + (a.y - b.y).abs() + (a.z - b.z).abs()
}

fn chunk_coords_in_radius(center: ChunkCoord, radius: u32) -> Vec<ChunkCoord> {
    let radius = i32::try_from(radius).expect("subscribe radius overflowed i32");
    let mut coords = Vec::new();
    for dz in -radius..=radius {
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                coords.push(ChunkCoord {
                    x: center.x + dx,
                    y: center.y + dy,
                    z: center.z + dz,
                });
            }
        }
    }
    coords
}

async fn accept_connections(
    endpoint: quinn::Endpoint,
    event_tx: mpsc::UnboundedSender<ServerEvent>,
    config: ServerConfig,
) {
    loop {
        let Some(incoming) = endpoint.accept().await else {
            break;
        };
        let event_tx = event_tx.clone();
        let config = config.clone();
        tokio::spawn(async move {
            match incoming.await {
                Ok(connection) => {
                    if let Err(error) = handle_connection(connection, event_tx, &config).await {
                        warn!(?error, "connection task exited with error");
                    }
                }
                Err(error) => {
                    warn!(?error, "failed to accept incoming QUIC connection");
                }
            }
        });
    }
}

fn verify_auth_request_fresh(
    expected_protocol: u32,
    protocol: u32,
    auth: AuthRequest,
    challenge_nonce: [u8; AUTH_CHALLENGE_BYTES],
    server_unix_ms: u64,
) -> Result<VerifiedAuth, String> {
    if protocol != expected_protocol {
        return Err(format!(
            "client protocol {protocol} does not match server protocol {expected_protocol}"
        ));
    }
    let identity = auth
        .verify_with_freshness(
            challenge_nonce,
            server_unix_ms,
            AuthTimestampPolicy::default(),
        )
        .map_err(|error| format!("identity verification failed: {error}"))?;
    Ok(VerifiedAuth {
        identity,
        invitation_code: auth.invitation_code,
    })
}

async fn authenticate_connection(
    connection: &quinn::Connection,
    send: &mut SendStream,
    recv: &mut RecvStream,
    config: &ServerConfig,
) -> Result<Option<(SessionId, VerifiedAuth)>, ServerRuntimeError> {
    let mut challenge_nonce = [0_u8; AUTH_CHALLENGE_BYTES];
    rand_core::OsRng.fill_bytes(&mut challenge_nonce);
    write_server_frame(
        send,
        &ServerFrame::from_routed_packets(
            Tick(0),
            vec![ServerPacket::auth_challenge(challenge_nonce).into_routed()],
        ),
        MAX_PREAUTH_FRAME_BYTES,
    )
    .await?;
    match read_client_packet(recv, MAX_PREAUTH_FRAME_BYTES).await {
        Ok(Some(ClientPacket::Hello {
            session,
            protocol,
            auth,
        })) => match verify_auth_request_fresh(
            config.protocol,
            protocol,
            auth,
            challenge_nonce,
            current_unix_millis(),
        ) {
            Ok(verified) => Ok(Some((session, verified))),
            Err(message) => {
                let _ = write_server_frame(
                    send,
                    &ServerFrame::from_routed_packets(
                        Tick(0),
                        vec![ServerPacket::error(message).into_routed()],
                    ),
                    MAX_PREAUTH_FRAME_BYTES,
                )
                .await;
                let _ = send.finish();
                connection.close(DisconnectCode::AuthFailed.as_varint(), b"auth failed");
                Ok(None)
            }
        },
        Ok(Some(packet)) => {
            let message = format!(
                "expected Hello after auth challenge, got {}",
                packet.variant_name()
            );
            let _ = write_server_frame(
                send,
                &ServerFrame::from_routed_packets(
                    Tick(0),
                    vec![ServerPacket::error(message).into_routed()],
                ),
                MAX_PREAUTH_FRAME_BYTES,
            )
            .await;
            let _ = send.finish();
            connection.close(
                DisconnectCode::ProtocolViolation.as_varint(),
                b"expected hello",
            );
            Ok(None)
        }
        Ok(None) => Ok(None),
        Err(error) => {
            let code = match &error {
                ServerRuntimeError::Framing(FramingError::FrameTooLarge { .. }) => {
                    DisconnectCode::FrameTooLarge
                }
                _ => DisconnectCode::ProtocolViolation,
            };
            connection.close(code.as_varint(), b"framing violation");
            Err(error)
        }
    }
}

async fn handle_connection(
    connection: quinn::Connection,
    event_tx: mpsc::UnboundedSender<ServerEvent>,
    config: &ServerConfig,
) -> Result<(), ServerRuntimeError> {
    let (mut send, mut recv) = connection.open_bi().await?;
    let Some((session, verified)) =
        authenticate_connection(&connection, &mut send, &mut recv, config).await?
    else {
        return Ok(());
    };
    let (outbound_tx, mut outbound_rx) = mpsc::unbounded_channel();
    let writer = tokio::spawn(async move {
        while let Some(frame) = outbound_rx.recv().await {
            write_server_frame(&mut send, &frame, MAX_STREAM_FRAME_BYTES).await?;
        }
        let _ = send.finish();
        Ok::<(), ServerRuntimeError>(())
    });
    event_tx
        .send(ServerEvent::Connected {
            session,
            identity: verified.identity,
            invitation_code: verified.invitation_code,
            outbound: outbound_tx.clone(),
            transport: connection.clone(),
        })
        .map_err(|_| ServerRuntimeError::ChannelClosed)?;
    loop {
        match read_client_packet(&mut recv, MAX_STREAM_FRAME_BYTES).await {
            Ok(Some(ClientPacket::Hello { .. })) => {
                connection.close(
                    DisconnectCode::DuplicateHello.as_varint(),
                    b"duplicate hello",
                );
                break;
            }
            Ok(Some(packet)) => {
                event_tx
                    .send(ServerEvent::Packet { session, packet })
                    .map_err(|_| ServerRuntimeError::ChannelClosed)?;
            }
            Ok(None) => break,
            Err(error) => {
                let code = match &error {
                    ServerRuntimeError::Framing(FramingError::FrameTooLarge { .. }) => {
                        DisconnectCode::FrameTooLarge
                    }
                    _ => DisconnectCode::ProtocolViolation,
                };
                connection.close(code.as_varint(), b"protocol error");
                warn!(?error, ?session, "closing misbehaving client connection");
                break;
            }
        }
    }
    event_tx
        .send(ServerEvent::Disconnected { session })
        .map_err(|_| ServerRuntimeError::ChannelClosed)?;
    drop(outbound_tx);
    let _ = writer.await;
    Ok(())
}

async fn read_client_packet(
    recv: &mut RecvStream,
    max_bytes: usize,
) -> Result<Option<ClientPacket>, ServerRuntimeError> {
    let Some(bytes) = read_quic_frame(recv, max_bytes).await? else {
        return Ok(None);
    };
    Ok(Some(ClientPacket::decode(&bytes)?))
}

async fn write_server_frame(
    send: &mut SendStream,
    frame: &ServerFrame,
    max_bytes: usize,
) -> Result<(), ServerRuntimeError> {
    write_quic_frame(send, &frame.encode(), max_bytes).await?;
    Ok(())
}

#[cfg(test)]
async fn read_message_bytes(recv: &mut RecvStream) -> Result<Option<Vec<u8>>, ServerRuntimeError> {
    Ok(read_quic_frame(recv, MAX_STREAM_FRAME_BYTES).await?)
}

#[cfg(test)]
async fn write_message_bytes(
    send: &mut SendStream,
    bytes: &[u8],
) -> Result<(), ServerRuntimeError> {
    write_quic_frame(send, bytes, MAX_STREAM_FRAME_BYTES).await?;
    Ok(())
}

fn broadcast_frame(connections: &mut FxHashMap<SessionId, RuntimeConnection>, frame: &ServerFrame) {
    connections.retain(|_, connection| connection.outbound.send(frame.clone()).is_ok());
}

fn send_direct_packets(
    connections: &mut FxHashMap<SessionId, RuntimeConnection>,
    session: SessionId,
    tick: Tick,
    packets: Vec<RoutedPacket<ServerPacket>>,
) {
    if packets.is_empty() {
        return;
    }
    let Some(connection) = connections.get(&session) else {
        return;
    };
    let frame = ServerFrame::from_routed_packets(tick, packets);
    if connection.outbound.send(frame).is_err() {
        let _ = connections.remove(&session);
    }
}

fn dispatch_session_packets(
    connections: &mut FxHashMap<SessionId, RuntimeConnection>,
    session: SessionId,
    tick: Tick,
    packets: Vec<RoutedPacket<ServerPacket>>,
) {
    if packets.is_empty() {
        return;
    }
    let broadcast = packets
        .iter()
        .filter(|packet| packet_is_broadcast(&packet.packet))
        .cloned()
        .collect::<Vec<_>>();
    send_direct_packets(connections, session, tick, packets);
    if broadcast.is_empty() {
        return;
    }
    let frame = ServerFrame::from_routed_packets(tick, broadcast);
    connections.retain(|candidate, connection| {
        if *candidate == session {
            true
        } else {
            connection.outbound.send(frame.clone()).is_ok()
        }
    });
}

fn dispatch_disconnect_packets(
    connections: &mut FxHashMap<SessionId, RuntimeConnection>,
    session: SessionId,
    tick: Tick,
    packets: Vec<RoutedPacket<ServerPacket>>,
) {
    if let Some(connection) = connections.remove(&session) {
        connection.transport.close(0u32.into(), b"session closed");
    }
    if packets.is_empty() {
        return;
    }
    let frame = ServerFrame::from_routed_packets(tick, packets);
    broadcast_frame(connections, &frame);
}

fn dispatch_targeted_packets(
    connections: &mut FxHashMap<SessionId, RuntimeConnection>,
    tick: Tick,
    packets: Vec<SessionPacket>,
) {
    if packets.is_empty() {
        return;
    }
    let mut grouped: FxHashMap<SessionId, Vec<RoutedPacket<ServerPacket>>> = FxHashMap::default();
    for packet in packets {
        grouped
            .entry(packet.session)
            .or_default()
            .push(packet.packet);
    }
    for (session, packets) in grouped {
        send_direct_packets(connections, session, tick, packets);
    }
}

fn disconnect_sessions(
    connections: &mut FxHashMap<SessionId, RuntimeConnection>,
    disconnects: Vec<DisconnectRequest>,
) {
    for disconnect in disconnects {
        if let Some(connection) = connections.remove(&disconnect.session) {
            connection
                .transport
                .close(0u32.into(), disconnect.reason.as_bytes());
        }
    }
}

const fn packet_is_broadcast(packet: &ServerPacket) -> bool {
    match packet {
        ServerPacket::Welcome { .. }
        | ServerPacket::AuthChallenge { .. }
        | ServerPacket::Pong { .. }
        | ServerPacket::Ack { .. }
        | ServerPacket::PlayerRoster { .. }
        | ServerPacket::ChunkData(_)
        | ServerPacket::ScriptSaved { .. }
        | ServerPacket::ScriptOutput { .. }
        | ServerPacket::ScriptError { .. }
        | ServerPacket::AchievementUnlock { .. }
        | ServerPacket::ScriptData { .. }
        | ServerPacket::Error { .. }
        | ServerPacket::VoiceFrame { .. } => false,
        ServerPacket::EntityUpdate { .. }
        | ServerPacket::CreatureSpawn(_)
        | ServerPacket::CreatureUpdate(_)
        | ServerPacket::CreatureDeath(_)
        | ServerPacket::VoxelChange(_)
        | ServerPacket::Terrain(_)
        | ServerPacket::PlayerJoined { .. }
        | ServerPacket::PlayerLeft { .. }
        | ServerPacket::ChatBroadcast { .. }
        | ServerPacket::TimeSync { .. } => true,
    }
}

/// Parse the command line, bring the server up and run it to completion.
///
/// The binary is a three-line wrapper around this. The server used to live in
/// `main.rs` and be pulled into the library with `#[path = "main.rs"] mod`,
/// which compiled the whole file twice — once as the binary, once as a module —
/// so `fn main` and every test-only helper read as dead code in the library
/// build.
///
/// # Panics
///
/// Panics if `prewarm_radius` is negative or server initialization fails.
#[tokio::main(flavor = "current_thread")]
pub async fn run() {
    tracing_subscriber::fmt::init();
    let args = ServerArgs::parse();
    let mut server = Server::with_config(args.storage, ServerConfig::new(args.prewarm_radius));
    info!(
        tick = server.tick.0,
        chunks = server.world.len(),
        "server bootstrap complete"
    );
    server.run(args.max_ticks).await;
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::net::{IpAddr, Ipv4Addr, SocketAddr};
    use std::num::NonZeroU32;

    use tempfile::tempdir;

    use super::{
        CREATURE_RESPAWN_INTERVAL_TICKS, DisconnectRequest, PacketOutcome, Server, ServerConfig,
        ServerPlayerMode, ServerWeatherKind, current_unix_millis, player_position_wire,
        read_message_bytes, write_message_bytes,
    };
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::direction::Direction;
    use cosmos_core::identity::DisplayName;
    use cosmos_core::item::ItemStack;
    use cosmos_core::script::{PythonSource, ScriptProgram, WasmComponent};
    use cosmos_core::voxel::Voxel;
    use cosmos_engine::VoiceRouting;
    use cosmos_industry::{
        ChunkAgriData, CropState, LogisticsKind, LogisticsState, MechanicalKind, MechanicalState,
        SoilState,
    };
    use cosmos_net::{
        AUTH_CHALLENGE_BYTES, AuthRequest, ChunkDataPacket, ChunkSnapshotField, ClientEndpoint,
        ClientPacket, PacketKind, PlayerId, PlayerPresence, PlayerPublicKey, ProtocolError,
        ScriptId, ServerFrame, ServerPacket, SessionId, StreamChannel, Tick,
    };
    use cosmos_physics::KeplerOrbit;
    use cosmos_script::{
        OrbitContextSample, ProcessorId, SCRIPT_ACTION_RANGE, ThrusterSample,
        compile_wasm_component,
    };
    use cosmos_storage::ScriptDiskPageRecord;
    use ed25519_dalek::SigningKey;
    use quinn::RecvStream;
    use rustc_hash::FxHashMap;
    use tokio::sync::oneshot;
    use tokio::time::{Duration, Instant, timeout};

    fn test_auth(session: SessionId, challenge_nonce: [u8; AUTH_CHALLENGE_BYTES]) -> AuthRequest {
        test_auth_with_invitation(session, challenge_nonce, None)
    }

    fn test_auth_with_invitation(
        session: SessionId,
        challenge_nonce: [u8; AUTH_CHALLENGE_BYTES],
        invitation_code: Option<String>,
    ) -> AuthRequest {
        let seed = u8::try_from(session.0).expect("test session id must fit in u8");
        AuthRequest::signed(
            &SigningKey::from_bytes(&[seed; 32]),
            DisplayName::new(format!("player-{}", session.0)).expect("display name"),
            challenge_nonce,
            current_unix_millis(),
            invitation_code,
        )
    }

    fn test_public_key(session: SessionId) -> PlayerPublicKey {
        PlayerPublicKey::from_bytes(
            test_auth(session, [0; AUTH_CHALLENGE_BYTES])
                .identity
                .public_key,
        )
    }

    fn test_hello(session: SessionId) -> ClientPacket {
        ClientPacket::hello(
            session,
            ServerConfig::CURRENT_PROTOCOL,
            test_auth(session, [0; AUTH_CHALLENGE_BYTES]),
        )
    }

    fn test_presence(session: SessionId, player: PlayerId) -> PlayerPresence {
        PlayerPresence {
            player,
            identity_code: test_auth(session, [0; AUTH_CHALLENGE_BYTES])
                .verify([0; AUTH_CHALLENGE_BYTES])
                .expect("verified auth")
                .code(),
            display_name: format!("player-{}", session.0),
        }
    }

    fn extract_invitation_code(outcome: &PacketOutcome) -> String {
        match &outcome.direct[0].packet {
            ServerPacket::ChatBroadcast { content, .. } => content
                .split(": ")
                .nth(1)
                .expect("invitation message must contain code")
                .to_owned(),
            packet => panic!("expected invitation chat packet, got {packet:?}"),
        }
    }

    fn tick_wasm(body: &str) -> Vec<u8> {
        compile_wasm_component(&format!("(module {body})")).expect("compile test wasm component")
    }

    async fn read_frame_until(
        recv: &mut RecvStream,
        timeout_duration: Duration,
        predicate: impl Fn(&ServerFrame) -> bool,
    ) -> ServerFrame {
        let deadline = Instant::now() + timeout_duration;
        loop {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .expect("frame predicate timed out");
            let frame_bytes = timeout(remaining, read_message_bytes(recv))
                .await
                .expect("read server frame timed out")
                .expect("read server frame")
                .expect("server frame bytes");
            let frame = ServerFrame::decode(&frame_bytes).expect("decode server frame");
            if predicate(&frame) {
                return frame;
            }
        }
    }

    fn only_terrain_update(frame: &ServerFrame) -> &cosmos_core::terrain::TerrainUpdate {
        let mut updates = frame.voxel_ops.iter().filter_map(|p| match p {
            ServerPacket::Terrain(change) => Some(change),
            _ => None,
        });
        let update = updates.next().expect("missing terrain update");
        assert!(
            updates.next().is_none(),
            "multiple terrain updates in one frame"
        );
        update
    }

    #[test]
    fn a_late_joiner_receives_the_crown_once_and_retires_it_with_the_landing() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("forest.redb");
        let mut server = Server::with_config(&path, ServerConfig::new(1));
        let player = SessionId(21);
        let old = server.handle_local_packet(
            player,
            ClientPacket::hello(player, 1, test_auth(player, [0; AUTH_CHALLENGE_BYTES])),
        );
        assert!(matches!(old.chat.as_slice(), [ServerPacket::Error { .. }]));
        let hello = server.handle_local_packet(player, test_hello(player));
        assert!(
            !hello
                .voxel_ops
                .iter()
                .any(|p| matches!(p, ServerPacket::Terrain(_)))
        );
        let feet = server.player_for_session(player).position;
        let at = |height| Direction::PosY.surface_offset(feet, 2, height, 0);
        let tree = cosmos_compiled_assets::vegetation()
            .get_by_name("birch")
            .unwrap()
            .clone();
        let wood = Voxel::solid(tree.trunk_material);
        let leaf = Voxel::solid(tree.leaf_material).with_temperature_kelvin(279.);
        let stone = Voxel::solid(server.materials.id_of("stone").unwrap());
        for (height, voxel) in [(-1, stone), (0, wood), (1, wood), (2, wood), (3, leaf)] {
            server.world.set_voxel_lazy(at(height), voxel);
        }
        let cut = server.handle_local_packet(player, ClientPacket::RemoveVoxel { pos: at(0) });
        let cut = ServerFrame::decode(&cut.encode()).unwrap();
        let spawn = only_terrain_update(&cut);
        assert_eq!(spawn.spawned.len(), 1);
        assert_eq!(spawn.edits.len(), 3);
        assert_eq!(spawn.spawned[0].cells.len(), 3);
        let id = spawn.spawned[0].pose.id;
        let blocked = server.handle_local_packet(
            player,
            ClientPacket::PlaceVoxel {
                pos: at(1),
                material: stone.material,
            },
        );
        assert!(matches!(
            blocked.chat.as_slice(),
            [ServerPacket::Error { .. }]
        ));
        let moving = server.tick_frame();
        assert_eq!(moving.tick, Tick(1));
        let update = only_terrain_update(&moving);
        assert_eq!(update.spawned, [] as [cosmos_core::terrain::FallingBody; 0]);
        assert_eq!(update.moved.len(), 1, "{update:?}");
        assert_eq!(update.moved[0].id, id);
        let late = SessionId(22);
        let view = server.handle_local_packet(late, test_hello(late));
        let view = ServerFrame::decode(&view.encode()).unwrap();
        let initial = only_terrain_update(&view);
        assert_eq!(initial.spawned, server.simulation.terrain.motion().bodies);
        assert_eq!(initial.moved, [] as [cosmos_core::terrain::FallingPose; 0]);

        server.persist_dirty_chunks();
        let saved = server.simulation.terrain.motion().clone();
        drop(server);
        let mut server = Server::with_config(&path, ServerConfig::new(1));
        assert_eq!(server.tick, moving.tick);
        assert_eq!(*server.simulation.terrain.motion(), saved);
        for h in 0..=3 {
            assert_eq!(server.world.get_voxel_lazy(at(h)).material, 0);
        }
        let mut retired = false;
        for _ in 0..15 {
            let frame = ServerFrame::decode(&server.tick_frame().encode()).unwrap();
            for packet in frame.voxel_ops {
                let ServerPacket::Terrain(t) = packet else {
                    continue;
                };
                assert_eq!(t.spawned, [] as [cosmos_core::terrain::FallingBody; 0]);
                if !t.settled.is_empty() {
                    assert_eq!(t.settled, [id]);
                    assert!(!retired);
                    assert!(t.edits.iter().any(|c| c.pos == at(0) && c.voxel == wood));
                    assert!(t.edits.iter().any(|c| c.pos == at(2) && c.voxel == leaf));
                    retired = true;
                }
            }
        }
        assert!(retired);
        assert_eq!(
            server.simulation.terrain.motion().bodies,
            [] as [cosmos_core::terrain::FallingBody; 0]
        );
        server.persist_dirty_chunks();
        assert_eq!(
            server.storage.load_falling_terrain().unwrap().bodies,
            [] as [cosmos_core::terrain::FallingBody; 0]
        );
        assert_eq!(server.world.get_voxel_lazy(at(2)), leaf);
    }

    #[test]
    fn hello_and_subscribe_stream_spawn_chunks_in_distance_order() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));

        let hello = server.handle_client_packet(SessionId(7), test_hello(SessionId(7)));
        assert!(matches!(hello[0].packet, ServerPacket::Welcome { .. }));
        assert_eq!(hello[0].route.channel, StreamChannel::Chat);
        assert!(
            hello
                .iter()
                .any(|packet| matches!(packet.packet, ServerPacket::CreatureSpawn(_)))
        );

        let packets = server.handle_client_packet(
            SessionId(7),
            ClientPacket::Subscribe {
                region: cosmos_net::SubscribeRegion {
                    center: ChunkCoord { x: 0, y: 0, z: 0 },
                    radius: 1,
                },
            },
        );
        assert_eq!(packets.len(), 27);
        assert!(
            packets
                .iter()
                .all(|packet| packet.route.channel == StreamChannel::ChunkData)
        );
        let distances = packets
            .iter()
            .map(|packet| match &packet.packet {
                ServerPacket::ChunkData(chunk) => {
                    chunk.coord.x.abs() + chunk.coord.y.abs() + chunk.coord.z.abs()
                }
                _ => unreachable!("subscribe only emits chunk packets"),
            })
            .collect::<Vec<_>>();
        assert!(distances.windows(2).all(|pair| pair[0] <= pair[1]));
    }

    #[test]
    fn mining_a_burrow_replicates_the_surface_then_harvests_the_animal_only_once() {
        let dir = tempdir().unwrap();
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let session = SessionId(7);
        let _ = server.handle_client_packet(session, test_hello(session));
        let player = server.player_for_session(session).player;
        let feet = server.player(player).position;
        let pos = server.active_planet.habitat_offset(feet, 1, 0, 0);
        let sand = server.materials.id_of("sand").unwrap();
        let def = server.creature_def("sand_worm");
        let _ = server.world.set_voxel_lazy(pos, Voxel::solid(sand));
        server.spawn_creature(&def, pos);
        let creature = server.creature_at(pos).unwrap().clone();
        let count = |s: &Server, material| {
            s.player(player)
                .inventory
                .count_material(&s.items, material)
        };
        let before = count(&server, sand);
        let cover = server.handle_remove_voxel(session, pos);
        assert!(
            cover
                .iter()
                .any(|p| matches!(&p.packet, ServerPacket::VoxelChange(c)
            if c.pos == pos && c.material == creature.material))
        );
        assert!(
            !cover
                .iter()
                .any(|p| matches!(p.packet, ServerPacket::CreatureDeath(_)))
        );
        assert_eq!(count(&server, sand), before + 1);
        assert_eq!(server.remove_world_actor_or_voxel(pos), None);
        let before = count(&server, creature.material);
        let harvest = server.handle_remove_voxel(session, pos);
        let death = harvest
            .iter()
            .find_map(|p| match &p.packet {
                ServerPacket::CreatureDeath(death) => Some(death),
                _ => None,
            })
            .unwrap();
        assert_eq!(death.creature_id, creature.id);
        let units: u32 = death
            .drops
            .iter()
            .filter(|d| d.material == creature.material)
            .map(|entry| u32::from(entry.count))
            .sum();
        assert_eq!(
            u32::from(count(&server, creature.material)),
            u32::from(before) + units
        );
        assert!(server.creature_at(pos).is_none());
        assert_eq!(
            server.handle_remove_voxel(session, pos),
            [] as [cosmos_net::RoutedPacket<cosmos_net::ServerPacket>; 0]
        );
        assert_eq!(server.world.get_voxel_lazy(pos).material, 0);
    }

    #[test]
    fn adventure_players_cannot_remove_natural_voxels() {
        let dir = tempdir().expect("tempdir");
        let mut config = ServerConfig::new(1);
        config.default_player_mode = ServerPlayerMode::Adventure;
        let mut server = Server::with_config(dir.path().join("server.redb"), config);
        let session = SessionId(7);
        let _ = server.handle_client_packet(session, test_hello(session));
        let player_pos = server.player_for_session(session).position;
        let target = WorldPos {
            x: player_pos.x,
            y: player_pos.y + 1,
            z: player_pos.z,
        };
        let material = server.active_planet.surface_material;
        let _ = server.world.set_voxel_lazy(target, Voxel::solid(material));

        assert_eq!(server.handle_remove_voxel(session, target), []);
        assert_eq!(server.world.get_voxel_lazy(target).material, material);
    }

    #[test]
    fn adventure_players_can_remove_player_placed_voxels() {
        let dir = tempdir().expect("tempdir");
        let mut config = ServerConfig::new(1);
        config.default_player_mode = ServerPlayerMode::Adventure;
        let mut server = Server::with_config(dir.path().join("server.redb"), config);
        let session = SessionId(8);
        let _ = server.handle_client_packet(session, test_hello(session));
        let player_pos = server.player_for_session(session).position;
        let support = WorldPos {
            x: player_pos.x,
            y: player_pos.y + 1,
            z: player_pos.z,
        };
        let placed = WorldPos {
            x: support.x,
            y: support.y + 1,
            z: support.z,
        };
        let surface_material = server.active_planet.surface_material;
        let _ = server
            .world
            .set_voxel_lazy(support, Voxel::solid(surface_material));
        let _ = server.world.set_voxel_lazy(placed, Voxel::VACUUM);

        let placed_packets = server.handle_place_voxel(session, placed, surface_material);
        assert!(
            placed_packets
                .iter()
                .any(|packet| matches!(&packet.packet, ServerPacket::VoxelChange(change) if change.pos == placed && change.material == surface_material))
        );

        let removed_packets = server.handle_remove_voxel(session, placed);
        assert!(
            removed_packets
                .iter()
                .any(|packet| matches!(&packet.packet, ServerPacket::VoxelChange(change) if change.pos == placed && change.material == 0))
        );
        assert_eq!(server.world.get_voxel_lazy(placed).material, 0);
    }

    #[test]
    fn banned_identity_is_rejected_before_join() {
        let dir = tempdir().expect("tempdir");
        let mut config = ServerConfig::new(1);
        let banned = test_public_key(SessionId(9));
        config.access.ban(banned);
        let mut server = Server::with_config(dir.path().join("server.redb"), config);

        let packets = server.handle_client_packet(SessionId(9), test_hello(SessionId(9)));

        assert!(matches!(
            &packets[0].packet,
            ServerPacket::Error { message } if message.contains("banned")
        ));
        assert_eq!(server.clients, []);
    }

    #[test]
    fn whitelist_blocks_unknown_identity_until_allowed() {
        let dir = tempdir().expect("tempdir");
        let mut config = ServerConfig::new(1);
        config.access.whitelist_enabled = true;
        let allowed = test_public_key(SessionId(10));
        config.access.whitelist_add(allowed);
        let mut server = Server::with_config(dir.path().join("server.redb"), config);

        let blocked = server.handle_client_packet(SessionId(11), test_hello(SessionId(11)));
        assert!(matches!(
            &blocked[0].packet,
            ServerPacket::Error { message } if message.contains("whitelisted")
        ));

        let allowed_packets = server.handle_client_packet(SessionId(10), test_hello(SessionId(10)));
        assert!(matches!(
            allowed_packets[0].packet,
            ServerPacket::Welcome { .. }
        ));
        assert_eq!(server.clients.len(), 1);
    }

    #[test]
    fn max_players_limit_rejects_extra_connection() {
        let dir = tempdir().expect("tempdir");
        let mut config = ServerConfig::new(1);
        config.max_players = NonZeroU32::new(1).expect("max players");
        let mut server = Server::with_config(dir.path().join("server.redb"), config);

        let first = server.handle_client_packet(SessionId(70), test_hello(SessionId(70)));
        assert!(matches!(first[0].packet, ServerPacket::Welcome { .. }));

        let second = server.handle_client_packet(SessionId(71), test_hello(SessionId(71)));
        assert!(matches!(
            &second[0].packet,
            ServerPacket::Error { message } if message.contains("server is full")
        ));
    }

    #[test]
    fn invite_only_accepts_valid_invitation_and_registers_identity() {
        let dir = tempdir().expect("tempdir");
        let mut config = ServerConfig::new(1);
        config.access.invite_only = true;
        let admin_key = test_public_key(SessionId(60));
        let invited_key = test_public_key(SessionId(61));
        config.access.add_admin(admin_key);
        let mut server = Server::with_config(dir.path().join("server.redb"), config);
        let _ = server.handle_client_packet(SessionId(60), test_hello(SessionId(60)));

        let blocked = server.handle_client_packet(
            SessionId(61),
            ClientPacket::hello(
                SessionId(61),
                ServerConfig::CURRENT_PROTOCOL,
                test_auth_with_invitation(SessionId(61), [0; AUTH_CHALLENGE_BYTES], None),
            ),
        );
        assert!(matches!(
            &blocked[0].packet,
            ServerPacket::Error { message } if message.contains("not invited")
        ));

        let invite = server
            .handle_client_packet_outcome(SessionId(60), ClientPacket::chat("/invite player-61"));
        let invitation_code = extract_invitation_code(&invite);
        assert_eq!(server.file_config.invitations.active.len(), 1);

        let joined = server.handle_client_packet(
            SessionId(61),
            ClientPacket::hello(
                SessionId(61),
                ServerConfig::CURRENT_PROTOCOL,
                test_auth_with_invitation(
                    SessionId(61),
                    [0; AUTH_CHALLENGE_BYTES],
                    Some(invitation_code),
                ),
            ),
        );
        assert!(
            matches!(joined[0].packet, ServerPacket::Welcome { .. }),
            "expected welcome packet, got {:?}",
            joined[0].packet
        );
        assert!(server.config.access.is_whitelisted(invited_key));
        assert_eq!(server.file_config.invitations.active, []);
        let config_text =
            fs::read_to_string(dir.path().join("server.toml")).expect("read persisted config");
        assert!(config_text.contains(&invited_key.to_string()));
    }

    #[test]
    fn invitation_codes_respect_single_use_limit() {
        let dir = tempdir().expect("tempdir");
        let mut config = ServerConfig::new(1);
        config.access.invite_only = true;
        let admin_key = test_public_key(SessionId(62));
        config.access.add_admin(admin_key);
        let mut server = Server::with_config(dir.path().join("server.redb"), config);
        let _ = server.handle_client_packet(SessionId(62), test_hello(SessionId(62)));
        let invite = server
            .handle_client_packet_outcome(SessionId(62), ClientPacket::chat("/invite player-63"));
        let invitation_code = extract_invitation_code(&invite);

        let first_join = server.handle_client_packet(
            SessionId(63),
            ClientPacket::hello(
                SessionId(63),
                ServerConfig::CURRENT_PROTOCOL,
                test_auth_with_invitation(
                    SessionId(63),
                    [0; AUTH_CHALLENGE_BYTES],
                    Some(invitation_code.clone()),
                ),
            ),
        );
        assert!(
            matches!(first_join[0].packet, ServerPacket::Welcome { .. }),
            "expected welcome packet, got {:?}",
            first_join[0].packet
        );

        let second_join = server.handle_client_packet(
            SessionId(64),
            ClientPacket::hello(
                SessionId(64),
                ServerConfig::CURRENT_PROTOCOL,
                test_auth_with_invitation(
                    SessionId(64),
                    [0; AUTH_CHALLENGE_BYTES],
                    Some(invitation_code),
                ),
            ),
        );
        assert!(matches!(
            &second_join[0].packet,
            ServerPacket::Error { message } if message.contains("not active")
        ));
    }

    #[test]
    fn admin_ban_command_marks_identity_and_disconnects_player() {
        let dir = tempdir().expect("tempdir");
        let mut config = ServerConfig::new(1);
        let admin_key = test_public_key(SessionId(40));
        config.access.add_admin(admin_key);
        let mut server = Server::with_config(dir.path().join("server.redb"), config);
        let _ = server.handle_client_packet(SessionId(40), test_hello(SessionId(40)));
        let _ = server.handle_client_packet(SessionId(41), test_hello(SessionId(41)));

        let outcome = server
            .handle_client_packet_outcome(SessionId(40), ClientPacket::chat("/ban player-41"));

        let banned_key =
            PlayerPublicKey::from_bytes(server.player_for_session(SessionId(41)).public_key);
        assert!(server.config.access.is_banned(banned_key));
        assert_eq!(
            outcome.disconnects,
            vec![DisconnectRequest {
                session: SessionId(41),
                reason: "kicked player player-41".to_owned(),
            }]
        );
        assert!(outcome.targeted.iter().any(|packet| {
            packet.session == SessionId(41)
                && matches!(
                    &packet.packet.packet,
                    ServerPacket::Error { message } if message.contains("kicked by admin")
                )
        }));
    }

    #[test]
    fn admin_unban_command_accepts_player_name() {
        let dir = tempdir().expect("tempdir");
        let mut config = ServerConfig::new(1);
        let admin_key = test_public_key(SessionId(42));
        config.access.add_admin(admin_key);
        let mut server = Server::with_config(dir.path().join("server.redb"), config);
        let _ = server.handle_client_packet(SessionId(42), test_hello(SessionId(42)));
        let _ = server.handle_client_packet(SessionId(43), test_hello(SessionId(43)));

        let banned_key =
            PlayerPublicKey::from_bytes(server.player_for_session(SessionId(43)).public_key);
        let _ = server
            .handle_client_packet_outcome(SessionId(42), ClientPacket::chat("/ban player-43"));
        assert!(server.config.access.is_banned(banned_key));

        let outcome = server
            .handle_client_packet_outcome(SessionId(42), ClientPacket::chat("/unban player-43"));

        assert!(!server.config.access.is_banned(banned_key));
        assert!(outcome.direct.iter().any(|packet| matches!(
            &packet.packet,
            ServerPacket::ChatBroadcast { sender_name, content }
                if sender_name == "server" && content.contains("unbanned player-43")
        )));
    }

    #[test]
    fn admin_tp_and_give_commands_update_player_state() {
        let dir = tempdir().expect("tempdir");
        let mut config = ServerConfig::new(1);
        let admin_key = test_public_key(SessionId(42));
        config.access.add_admin(admin_key);
        let mut server = Server::with_config(dir.path().join("server.redb"), config);
        let _ = server.handle_client_packet(SessionId(42), test_hello(SessionId(42)));
        let _ = server.handle_client_packet(SessionId(43), test_hello(SessionId(43)));

        let tp = server
            .handle_client_packet_outcome(SessionId(42), ClientPacket::chat("/tp player-43 9 8 7"));
        assert_eq!(
            server.player_for_session(SessionId(43)).position,
            WorldPos { x: 9, y: 8, z: 7 }
        );
        assert!(tp.direct.iter().any(|packet| matches!(
            packet.packet,
            ServerPacket::EntityUpdate { player, .. } if player == PlayerId(2)
        )));

        let stone = server.materials.id_of("stone").expect("stone material");
        let item_name = server
            .items
            .name_of(
                server
                    .items
                    .item_for_material(stone)
                    .expect("material-backed item for give test"),
            )
            .expect("item name")
            .to_owned();
        let item_id = server
            .items
            .get_by_name(&item_name)
            .expect("item id by name")
            .0;
        let before_count = server
            .player_for_session(SessionId(43))
            .inventory
            .count_item(item_id);
        let give = server.handle_client_packet_outcome(
            SessionId(42),
            ClientPacket::chat(format!("/give player-43 {item_name} 2")),
        );
        assert_eq!(
            server
                .player_for_session(SessionId(43))
                .inventory
                .count_item(item_id),
            before_count + 2
        );
        assert!(give.direct.iter().any(|packet| matches!(
            &packet.packet,
            ServerPacket::ChatBroadcast { sender_name, content }
                if sender_name == "server" && content.contains("gave 2x")
        )));
    }

    #[test]
    fn admin_backup_and_whitelist_commands_update_server_state() {
        let dir = tempdir().expect("tempdir");
        let mut config = ServerConfig::new(1);
        config.world.backup_count = 1;
        let admin_key = test_public_key(SessionId(44));
        let target_key = test_public_key(SessionId(45));
        config.access.add_admin(admin_key);
        let mut server = Server::with_config(dir.path().join("server.redb"), config);
        let _ = server.handle_client_packet(SessionId(44), test_hello(SessionId(44)));

        let add = server.handle_client_packet_outcome(
            SessionId(44),
            ClientPacket::chat(format!("/whitelist add {target_key}")),
        );
        assert!(server.config.access.is_whitelisted(target_key));
        let config_text =
            fs::read_to_string(dir.path().join("server.toml")).expect("read persisted config");
        assert!(config_text.contains(&target_key.to_string()));
        assert!(matches!(
            add.direct[0].packet,
            ServerPacket::ChatBroadcast { .. }
        ));

        let first_backup =
            server.handle_client_packet_outcome(SessionId(44), ClientPacket::chat("/backup"));
        assert!(matches!(
            &first_backup.direct[0].packet,
            ServerPacket::ChatBroadcast { content, .. } if content.contains("backup written")
        ));
        let second_backup =
            server.handle_client_packet_outcome(SessionId(44), ClientPacket::chat("/backup"));
        assert!(matches!(
            &second_backup.direct[0].packet,
            ServerPacket::ChatBroadcast { content, .. } if content.contains("backup written")
        ));
        let backup_dir = dir.path().join("backups");
        let backups = fs::read_dir(&backup_dir).expect("read backup dir").count();
        assert_eq!(backups, 1);

        let remove = server.handle_client_packet_outcome(
            SessionId(44),
            ClientPacket::chat(format!("/whitelist remove {target_key}")),
        );
        assert!(!server.config.access.is_whitelisted(target_key));
        let config_text =
            fs::read_to_string(dir.path().join("server.toml")).expect("read persisted config");
        assert!(!config_text.contains(&target_key.to_string()));
        assert!(matches!(
            remove.direct[0].packet,
            ServerPacket::ChatBroadcast { .. }
        ));
    }

    #[test]
    fn admin_gamemode_time_and_weather_commands_update_server_state() {
        let dir = tempdir().expect("tempdir");
        let mut config = ServerConfig::new(1);
        let admin_key = test_public_key(SessionId(47));
        config.access.add_admin(admin_key);
        let mut server = Server::with_config(dir.path().join("server.redb"), config);
        let _ = server.handle_client_packet(SessionId(47), test_hello(SessionId(47)));
        let _ = server.handle_client_packet(SessionId(48), test_hello(SessionId(48)));

        let gamemode = server.handle_client_packet_outcome(
            SessionId(47),
            ClientPacket::chat("/gamemode player-48 creative"),
        );
        assert_eq!(
            server.player_for_session(SessionId(48)).mode,
            ServerPlayerMode::Creative
        );
        assert!(matches!(
            &gamemode.direct[0].packet,
            ServerPacket::ChatBroadcast { content, .. } if content.contains("creative")
        ));

        let time =
            server.handle_client_packet_outcome(SessionId(47), ClientPacket::chat("/time 1440"));
        assert_eq!(server.tick, Tick(1440));
        assert!(matches!(
            &time.direct[0].packet,
            ServerPacket::ChatBroadcast { content, .. } if content.contains("1440")
        ));

        let weather = server
            .handle_client_packet_outcome(SessionId(47), ClientPacket::chat("/weather storm"));
        assert_eq!(server.weather, ServerWeatherKind::Storm);
        assert!(matches!(
            &weather.direct[0].packet,
            ServerPacket::ChatBroadcast { content, .. } if content.contains("storm")
        ));
    }

    #[test]
    fn configured_population_limit_applies_to_bootstrap_and_repopulation() {
        let dir = tempdir().unwrap();
        fs::write(
            dir.path().join("server.toml"),
            "[performance]\nmax_creatures = 1\n",
        )
        .unwrap();
        let mut server = Server::new(dir.path().join("server.redb"));
        assert_eq!(server.creatures.len(), 1);
        server.bootstrap_creatures();
        assert_eq!(server.creatures.len(), 1);
    }

    #[test]
    fn server_loads_access_and_world_from_server_toml() {
        let dir = tempdir().expect("tempdir");
        let storage_path = dir.path().join("server.redb");
        let admin_key = test_public_key(SessionId(46));
        fs::write(
            dir.path().join("server.toml"),
            format!(
                "[server]\nmax_players = 7\ntick_rate = 40\nview_distance = 6\npvp = false\ngame_mode = \"creative\"\n\n[access]\nwhitelist_enabled = true\nadmins = [\"{admin_key}\"]\n\n[world]\nbackup_count = 2\n"
            ),
        )
        .expect("write server config");

        let server = Server::new(storage_path);

        assert_eq!(server.config.prewarm_radius, 6);
        assert_eq!(server.config.max_players.get(), 7);
        assert_eq!(server.config.tick_rate_hz.get(), 40);
        assert_eq!(server.config.tick_interval(), Duration::from_millis(25));
        assert_eq!(
            server.config.default_player_mode,
            ServerPlayerMode::Creative
        );
        assert!(!server.config.pvp_enabled);
        assert!(server.config.access.whitelist_enabled);
        assert!(server.config.access.is_admin(admin_key));
        assert_eq!(server.config.world.backup_count, 2);
    }

    #[test]
    fn input_and_voxel_ops_emit_ack_and_authoritative_updates() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(1), test_hello(SessionId(1)));

        let input = server.handle_client_packet(
            SessionId(1),
            ClientPacket::Input {
                tick: cosmos_net::Tick(3),
                direction: Direction::PosX,
            },
        );
        assert!(matches!(input[0].packet, ServerPacket::Ack { .. }));
        assert!(matches!(input[1].packet, ServerPacket::EntityUpdate { .. }));
        assert!(
            !input
                .iter()
                .any(|packet| matches!(packet.packet, ServerPacket::CreatureUpdate(_)))
        );

        let tick_packets = server.tick_n(1);
        assert!(
            tick_packets
                .iter()
                .any(|packet| matches!(packet.packet, ServerPacket::CreatureUpdate(_)))
        );

        let voxel = server.handle_client_packet(
            SessionId(1),
            ClientPacket::PlaceVoxel {
                pos: WorldPos { x: 0, y: 0, z: 0 },
                material: 4,
            },
        );
        assert!(matches!(voxel[0].packet, ServerPacket::VoxelChange(_)));
        assert_eq!(voxel[0].route.channel, StreamChannel::VoxelOps);
        assert_eq!(
            server
                .world
                .get_voxel_lazy(WorldPos { x: 0, y: 0, z: 0 })
                .material,
            4
        );
    }

    #[test]
    fn bank_exit_and_blocked_input_both_return_authoritative_footing() {
        let dir = tempdir().unwrap();
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let session = SessionId(7);
        let _ = server.handle_client_packet(session, test_hello(session));
        let start = server.player_for_session(session).position;
        let up = server.active_planet.surface_up(start);
        let east = up.surface_direction(Direction::PosX);
        let at = |x, h| up.surface_offset(start, x, h, 0);
        let water = Voxel::VACUUM.with_fluid(server.materials.id_of("water").unwrap(), u8::MAX);
        let stone = Voxel::solid(server.materials.id_of("stone").unwrap());
        for x in 0..=2 {
            for h in -1..=3 {
                let cell = if x == 0 && h <= 0 {
                    water
                } else if h < x {
                    stone
                } else {
                    Voxel::VACUUM
                };
                server.world.set_voxel_lazy(at(x, h), cell);
            }
        }
        server.world.set_voxel_lazy(at(0, 2), stone);
        server.world.set_voxel_lazy(at(2, 2), stone);
        for (n, direction, expected) in [
            (1, east, start),
            (2, up, start),
            (3, east, at(1, 1)),
            (4, east, at(1, 1)),
            (5, up, at(1, 1)),
        ] {
            if n == 2 {
                server.world.set_voxel_lazy(at(0, 2), Voxel::VACUUM);
            }
            let tick = cosmos_net::Tick(n);
            let packets =
                server.handle_client_packet(session, ClientPacket::Input { tick, direction });
            assert_eq!(server.player_for_session(session).position, expected);
            assert_eq!(packets[0].packet, ServerPacket::Ack { tick });
            assert!(
                matches!(&packets[1].packet, ServerPacket::EntityUpdate { position, .. } if *position == player_position_wire(expected))
            );
        }
    }

    #[test]
    fn directional_input_moves_player_along_requested_axis() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(1), test_hello(SessionId(1)));
        let before = server.player_for_session(SessionId(1)).position;

        let input = server.handle_client_packet(
            SessionId(1),
            ClientPacket::Input {
                tick: cosmos_net::Tick(4),
                direction: Direction::NegZ,
            },
        );

        let after = server.player_for_session(SessionId(1)).position;
        assert_eq!(after.x, before.x);
        assert_eq!(after.z, before.z - 1);
        assert!(matches!(
            &input[1].packet,
            ServerPacket::EntityUpdate { position, .. } if *position == player_position_wire(after)
        ));
    }

    #[test]
    fn script_save_validates_and_returns_script_packets() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(2), test_hello(SessionId(2)));

        let packets = server.handle_client_packet(
            SessionId(2),
            ClientPacket::ScriptSave {
                id: ScriptId(9),
                pos: WorldPos { x: 1, y: 2, z: 3 },
                editor_buffer: "(module)".into(),
                program: ScriptProgram::Wasm(WasmComponent {
                    component_bytes: tick_wasm(r#"(func (export "tick"))"#),
                }),
            },
        );
        assert!(matches!(
            packets[0].packet,
            ServerPacket::ScriptSaved { .. }
        ));
        assert!(matches!(packets[1].packet, ServerPacket::ScriptData { .. }));
        assert_eq!(packets[0].route.channel, StreamChannel::Scripts);
        assert_eq!(packets[1].route.channel, StreamChannel::Scripts);
    }

    #[test]
    fn python_script_runs_end_to_end_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(12), test_hello(SessionId(12)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x,
            y: spawn.y + 2,
            z: spawn.z,
        };
        let target = WorldPos {
            x: processor_pos.x + 1,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        assert_eq!(server.world.get_voxel_lazy(target).material, 0);

        let source =
            "def tick():\n    actuator.builder_place(1, 0, 0, 4)\n    display.print('python-ok')\n";
        let save_packets = server.handle_client_packet(
            SessionId(12),
            ClientPacket::ScriptSave {
                id: ScriptId(52),
                pos: processor_pos,
                editor_buffer: source.into(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source.into(),
                }),
            },
        );
        assert!(matches!(
            save_packets[0].packet,
            ServerPacket::ScriptSaved { .. }
        ));
        let ServerPacket::ScriptData { script } = &save_packets[1].packet else {
            panic!("expected script data packet: {:?}", save_packets[1].packet);
        };
        assert_eq!(script.pos, processor_pos);
        assert_eq!(script.editor_buffer, source);
        assert!(matches!(
            &script.program,
            ScriptProgram::Python(PythonSource { source_text }) if source_text == source
        ));

        let persisted_scripts = server
            .storage
            .load_scripts()
            .expect("load persisted scripts");
        assert_eq!(persisted_scripts.len(), 1);
        assert_eq!(persisted_scripts[0].1.pos, processor_pos);
        assert!(matches!(
            &persisted_scripts[0].1.program,
            ScriptProgram::Python(PythonSource { source_text }) if source_text == source
        ));

        let run_packets = server.handle_client_packet(
            SessionId(12),
            ClientPacket::ScriptRun { pos: processor_pos },
        );
        assert!(matches!(
            run_packets[0].packet,
            ServerPacket::ScriptOutput { .. }
        ));

        let tick_packets = server.tick_n(1);
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "python-ok"
            )
        }));
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::VoxelChange(cosmos_net::VoxelChange { pos, material })
                    if *pos == target && *material == 4
            )
        }));
        assert_eq!(server.world.get_voxel_lazy(target).material, 4);
    }

    #[test]
    fn python_script_reads_processor_temperature_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(16), test_hello(SessionId(16)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x,
            y: spawn.y,
            z: spawn.z + 1,
        };
        let _ = server.world.set_voxel_lazy(
            processor_pos,
            Voxel::solid(1).with_temperature_kelvin(333.0),
        );

        let source = "def tick():\n    display.print(f'{sensor.temperature():.0f}')\n";
        let _ = server.handle_client_packet(
            SessionId(16),
            ClientPacket::ScriptSave {
                id: ScriptId(53),
                pos: processor_pos,
                editor_buffer: source.into(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source.into(),
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(16),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let tick_packets = server.tick_n(1);
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "333"
            )
        }));
    }

    #[test]
    fn python_script_reads_processor_self_id_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(17), test_hello(SessionId(17)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x,
            y: spawn.y,
            z: spawn.z + 1,
        };
        let source = "def tick():\n    display.print(str(system.self_id()))\n";
        let _ = server.handle_client_packet(
            SessionId(17),
            ClientPacket::ScriptSave {
                id: ScriptId(54),
                pos: processor_pos,
                editor_buffer: source.into(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source.into(),
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(17),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let tick_packets = server.tick_n(1);
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "54"
            )
        }));
    }

    #[test]
    fn python_script_reads_processor_gps_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(18), test_hello(SessionId(18)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x + 2,
            y: spawn.y - 1,
            z: spawn.z + 3,
        };
        let source =
            "def tick():\n    pos = sensor.gps()\n    display.print(f'{pos.x},{pos.y},{pos.z}')\n";
        let _ = server.handle_client_packet(
            SessionId(18),
            ClientPacket::ScriptSave {
                id: ScriptId(55),
                pos: processor_pos,
                editor_buffer: source.into(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source.into(),
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(18),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let tick_packets = server.tick_n(1);
        let expected = format!(
            "{},{},{}",
            processor_pos.x, processor_pos.y, processor_pos.z
        );
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == &expected
            )
        }));
    }

    #[test]
    fn python_script_reads_distance_ahead_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(18), test_hello(SessionId(18)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        // Above head height, so the only thing the sensor can see along +Z is
        // the obstacle this test puts there. At ground level the ray reaches
        // the hillside first and the reading says nothing about the sensor.
        let processor_pos = WorldPos {
            x: spawn.x + 2,
            y: spawn.y + 2,
            z: spawn.z + 3,
        };
        let obstacle_pos = WorldPos {
            x: processor_pos.x,
            y: processor_pos.y,
            z: processor_pos.z + 2,
        };
        assert_eq!(
            server.world.get_voxel_lazy(processor_pos).material,
            0,
            "the sensor rig must start in open air"
        );
        let _ = server.world.set_voxel_lazy(obstacle_pos, Voxel::solid(4));
        let source = "def tick():\n    display.print(f'{sensor.distance():.0f}')\n";
        let _ = server.handle_client_packet(
            SessionId(18),
            ClientPacket::ScriptSave {
                id: ScriptId(55),
                pos: processor_pos,
                editor_buffer: source.into(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source.into(),
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(18),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let tick_packets = server.tick_n(1);
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "2"
            )
        }));
    }

    #[test]
    fn python_script_reads_agriculture_sensors_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(19), test_hello(SessionId(19)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x + 2,
            y: spawn.y - 1,
            z: spawn.z + 3,
        };
        let crop_pos = WorldPos {
            x: processor_pos.x + 1,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        let _ = server.world.set_voxel_lazy(crop_pos, Voxel::solid(3));
        let (coord, local) = crop_pos.to_chunk_and_local();
        server.agriculture.insert(
            coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([(
                    local,
                    CropState {
                        crop_id: 0,
                        resting_material: 2,
                        stage: 1,
                        progress: 0,
                        water_deficit: 0.0,
                        nutrient_deficit: 0.0,
                        harvestable: true,
                    },
                )]),
                soils: FxHashMap::from_iter([(
                    local,
                    SoilState {
                        moisture: 0.4,
                        nutrient: 0.7,
                    },
                )]),
            },
        );
        let source = "def tick():\n    display.print(f'{agri.soil_moisture(1, 0, 0):.2f}')\n    display.print(f'{agri.soil_nutrient(1, 0, 0):.2f}')\n    display.print(str(agri.crop_stage(1, 0, 0)))\n    display.print(str(agri.crop_harvestable(1, 0, 0)))\n";
        let _ = server.handle_client_packet(
            SessionId(19),
            ClientPacket::ScriptSave {
                id: ScriptId(56),
                pos: processor_pos,
                editor_buffer: source.into(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source.into(),
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(19),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let tick_packets = server.tick_n(1);
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "0.40"
            )
        }));
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "0.70"
            )
        }));
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "1"
            )
        }));
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "True"
            )
        }));
    }

    fn agri_sensor_wasm_module() -> &'static str {
        concat!(
            "(import \"cosmos:processor/agri@0.1.0\" \"soil-moisture\" (func $soil_moisture (param i32 i32 i32) (result f32)))\n",
            "(import \"cosmos:processor/agri@0.1.0\" \"soil-nutrient\" (func $soil_nutrient (param i32 i32 i32) (result f32)))\n",
            "(import \"cosmos:processor/agri@0.1.0\" \"crop-stage\" (func $crop_stage (param i32 i32 i32) (result i32)))\n",
            "(import \"cosmos:processor/agri@0.1.0\" \"crop-harvestable\" (func $crop_harvestable (param i32 i32 i32) (result i32)))\n",
            "(import \"cosmos:processor/display@0.1.0\" \"print\" (func $display_print (param i32 i32)))\n",
            "(memory (export \"memory\") 1)\n",
            "(data (i32.const 0) \"agri-ok\")\n",
            "(func (export \"tick\")\n",
            "    i32.const 1\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    call $soil_moisture\n",
            "    f32.const 0.4\n",
            "    f32.ne\n",
            "    if\n",
            "      unreachable\n",
            "    end\n",
            "    i32.const 1\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    call $soil_nutrient\n",
            "    f32.const 0.7\n",
            "    f32.ne\n",
            "    if\n",
            "      unreachable\n",
            "    end\n",
            "    i32.const 1\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    call $crop_stage\n",
            "    i32.const 1\n",
            "    i32.ne\n",
            "    if\n",
            "      unreachable\n",
            "    end\n",
            "    i32.const 1\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    call $crop_harvestable\n",
            "    i32.eqz\n",
            "    if\n",
            "      unreachable\n",
            "    end\n",
            "    i32.const 0\n",
            "    i32.const 7\n",
            "    call $display_print)\n",
        )
    }

    #[test]
    fn wasm_script_reads_agriculture_sensors_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(20), test_hello(SessionId(20)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x + 2,
            y: spawn.y - 1,
            z: spawn.z + 3,
        };
        let crop_pos = WorldPos {
            x: processor_pos.x + 1,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        let _ = server.world.set_voxel_lazy(crop_pos, Voxel::solid(3));
        let (coord, local) = crop_pos.to_chunk_and_local();
        server.agriculture.insert(
            coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([(
                    local,
                    CropState {
                        crop_id: 0,
                        resting_material: 2,
                        stage: 1,
                        progress: 0,
                        water_deficit: 0.0,
                        nutrient_deficit: 0.0,
                        harvestable: true,
                    },
                )]),
                soils: FxHashMap::from_iter([(
                    local,
                    SoilState {
                        moisture: 0.4,
                        nutrient: 0.7,
                    },
                )]),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(20),
            ClientPacket::ScriptSave {
                id: ScriptId(57),
                pos: processor_pos,
                editor_buffer: "agri wasm".into(),
                program: ScriptProgram::Wasm(WasmComponent {
                    component_bytes: tick_wasm(agri_sensor_wasm_module()),
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(20),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let tick_packets = server.tick_n(1);
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "agri-ok"
            )
        }));
    }

    fn setup_agri_control_server(
        session: SessionId,
    ) -> (tempfile::TempDir, Server, WorldPos, WorldPos, WorldPos) {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(session, test_hello(session));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x + 2,
            y: spawn.y - 1,
            z: spawn.z + 3,
        };
        let harvest_pos = WorldPos {
            x: processor_pos.x + 1,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        let plant_pos = WorldPos {
            x: processor_pos.x + 2,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        let _ = server.world.set_voxel_lazy(harvest_pos, Voxel::solid(4));
        let _ = server.world.set_voxel_lazy(plant_pos, Voxel::solid(3));
        for dy in 1..=16 {
            let _ = server.world.set_voxel_lazy(
                WorldPos {
                    x: plant_pos.x,
                    y: plant_pos.y + dy,
                    z: plant_pos.z,
                },
                Voxel::VACUUM,
            );
        }
        let (coord, harvest_local) = harvest_pos.to_chunk_and_local();
        let (_, plant_local) = plant_pos.to_chunk_and_local();
        server.agriculture.insert(
            coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([(
                    harvest_local,
                    CropState {
                        crop_id: 0,
                        resting_material: 3,
                        stage: 1,
                        progress: 0,
                        water_deficit: 0.0,
                        nutrient_deficit: 0.0,
                        harvestable: true,
                    },
                )]),
                soils: FxHashMap::from_iter([
                    (
                        harvest_local,
                        SoilState {
                            moisture: 0.4,
                            nutrient: 0.7,
                        },
                    ),
                    (
                        plant_local,
                        SoilState {
                            moisture: 0.5,
                            nutrient: 0.2,
                        },
                    ),
                ]),
            },
        );
        (dir, server, processor_pos, harvest_pos, plant_pos)
    }

    fn assert_agri_control_outcome(
        server: &mut Server,
        tick_packets: &[cosmos_net::RoutedPacket<ServerPacket>],
        processor_pos: WorldPos,
        harvest_pos: WorldPos,
        plant_pos: WorldPos,
    ) {
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "agri-act"
            )
        }));
        assert_eq!(server.world.get_voxel_lazy(harvest_pos).material, 3);
        let (coord, harvest_local) = harvest_pos.to_chunk_and_local();
        let (_, plant_local) = plant_pos.to_chunk_and_local();
        let chunk = server
            .agriculture
            .get(&coord)
            .expect("agriculture chunk should exist");
        assert!(!chunk.crops.contains_key(&harvest_local));
        let planted = chunk
            .crops
            .get(&plant_local)
            .expect("plant action should create crop overlay");
        assert_eq!(planted.crop_id, 0);
        assert_eq!(planted.resting_material, 3);
        assert_eq!(planted.stage, 0);
        assert_eq!(planted.progress, 1);
        assert_eq!(
            chunk
                .soils
                .get(&plant_local)
                .expect("plant soil should exist after fertilize")
                .nutrient,
            0.9
        );
    }

    #[test]
    fn python_script_controls_agriculture_through_server_tick() {
        let (_dir, mut server, processor_pos, harvest_pos, plant_pos) =
            setup_agri_control_server(SessionId(23));
        let source = "def tick():\n    agri.harvest(1, 0, 0)\n    agri.plant(2, 0, 0, 3)\n    agri.fertilize(2, 0, 0)\n    display.print('agri-act')\n";
        let _ = server.handle_client_packet(
            SessionId(23),
            ClientPacket::ScriptSave {
                id: ScriptId(60),
                pos: processor_pos,
                editor_buffer: source.into(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source.into(),
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(23),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let tick_packets = server.tick_n(1);
        assert_agri_control_outcome(
            &mut server,
            &tick_packets,
            processor_pos,
            harvest_pos,
            plant_pos,
        );
    }

    #[test]
    fn wasm_script_controls_agriculture_through_server_tick() {
        let (_dir, mut server, processor_pos, harvest_pos, plant_pos) =
            setup_agri_control_server(SessionId(24));
        let module_body = concat!(
            "(import \"cosmos:processor/agri@0.1.0\" \"harvest\" (func $harvest (param i32 i32 i32)))\n",
            "(import \"cosmos:processor/agri@0.1.0\" \"plant\" (func $plant (param i32 i32 i32 i32)))\n",
            "(import \"cosmos:processor/agri@0.1.0\" \"fertilize\" (func $fertilize (param i32 i32 i32)))\n",
            "(import \"cosmos:processor/display@0.1.0\" \"print\" (func $display_print (param i32 i32)))\n",
            "(memory (export \"memory\") 1)\n",
            "(data (i32.const 0) \"agri-act\")\n",
            "(func (export \"tick\")\n",
            "    i32.const 1\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    call $harvest\n",
            "    i32.const 2\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    i32.const 3\n",
            "    call $plant\n",
            "    i32.const 2\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    call $fertilize\n",
            "    i32.const 0\n",
            "    i32.const 8\n",
            "    call $display_print)\n",
        );
        let _ = server.handle_client_packet(
            SessionId(24),
            ClientPacket::ScriptSave {
                id: ScriptId(61),
                pos: processor_pos,
                editor_buffer: "agri wasm actions".into(),
                program: ScriptProgram::Wasm(WasmComponent {
                    component_bytes: tick_wasm(module_body),
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(24),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let tick_packets = server.tick_n(1);
        assert_agri_control_outcome(
            &mut server,
            &tick_packets,
            processor_pos,
            harvest_pos,
            plant_pos,
        );
    }

    #[test]
    fn python_script_controls_mechanical_blocks_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(25), test_hello(SessionId(25)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x + 2,
            y: spawn.y - 1,
            z: spawn.z + 3,
        };
        let motor_pos = WorldPos {
            x: processor_pos.x + 1,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        let piston_pos = WorldPos {
            x: processor_pos.x + 2,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        server.mechanical_blocks.insert(
            motor_pos,
            MechanicalState {
                kind: MechanicalKind::Motor {
                    max_angular_velocity_rad_per_s: 60.0,
                },
                signal_input: 0,
                current_value: 0.0,
                target_value: 0.0,
            },
        );
        server.mechanical_blocks.insert(
            piston_pos,
            MechanicalState {
                kind: MechanicalKind::Piston { max_extension: 4 },
                signal_input: 0,
                current_value: 0.0,
                target_value: 0.0,
            },
        );
        let target_rad_per_s = 32.5_f32 * std::f32::consts::TAU / 60.0;
        let source = format!(
            "def tick():\n    actuator.motor_set_angular_velocity(1, 0, 0, {target_rad_per_s})\n    actuator.piston_set_target(2, 0, 0, 3.0)\n    display.print('mech-ok')\n"
        );
        let _ = server.handle_client_packet(
            SessionId(25),
            ClientPacket::ScriptSave {
                id: ScriptId(62),
                pos: processor_pos,
                editor_buffer: source.clone(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source,
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(25),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let tick_packets = server.tick_n(1);
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "mech-ok"
            )
        }));
        let motor_rad_per_s = server
            .mechanical_blocks
            .get(&motor_pos)
            .expect("motor state should exist")
            .target_value;
        assert!(
            (motor_rad_per_s - target_rad_per_s).abs() < 1e-4,
            "motor_rad_per_s={motor_rad_per_s}"
        );
        assert_eq!(
            server
                .mechanical_blocks
                .get(&piston_pos)
                .expect("piston state should exist")
                .target_value,
            3.0
        );
    }

    fn mechanical_wasm_module(target_rad_per_s: f32) -> String {
        format!(
            concat!(
                "(import \"cosmos:processor/actuator@0.1.0\" \"motor-set-angular-velocity\" (func $motor_set_speed (param i32 i32 i32 f32)))\n",
                "(import \"cosmos:processor/actuator@0.1.0\" \"piston-set-target\" (func $piston_set_target (param i32 i32 i32 f32)))\n",
                "(import \"cosmos:processor/display@0.1.0\" \"print\" (func $display_print (param i32 i32)))\n",
                "(memory (export \"memory\") 1)\n",
                "(data (i32.const 0) \"mech-ok\")\n",
                "(func (export \"tick\")\n",
                "    i32.const 1\n",
                "    i32.const 0\n",
                "    i32.const 0\n",
                "    f32.const {target_rad_per_s}\n",
                "    call $motor_set_speed\n",
                "    i32.const 2\n",
                "    i32.const 0\n",
                "    i32.const 0\n",
                "    f32.const 3\n",
                "    call $piston_set_target\n",
                "    i32.const 0\n",
                "    i32.const 7\n",
                "    call $display_print)\n",
            ),
            target_rad_per_s = target_rad_per_s,
        )
    }

    #[test]
    fn wasm_script_controls_mechanical_blocks_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(26), test_hello(SessionId(26)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x + 2,
            y: spawn.y - 1,
            z: spawn.z + 3,
        };
        let motor_pos = WorldPos {
            x: processor_pos.x + 1,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        let piston_pos = WorldPos {
            x: processor_pos.x + 2,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        server.mechanical_blocks.insert(
            motor_pos,
            MechanicalState {
                kind: MechanicalKind::Motor {
                    max_angular_velocity_rad_per_s: 60.0,
                },
                signal_input: 0,
                current_value: 0.0,
                target_value: 0.0,
            },
        );
        server.mechanical_blocks.insert(
            piston_pos,
            MechanicalState {
                kind: MechanicalKind::Piston { max_extension: 4 },
                signal_input: 0,
                current_value: 0.0,
                target_value: 0.0,
            },
        );
        let target_rad_per_s = 32.5_f32 * std::f32::consts::TAU / 60.0;
        let module_body = mechanical_wasm_module(target_rad_per_s);
        let _ = server.handle_client_packet(
            SessionId(26),
            ClientPacket::ScriptSave {
                id: ScriptId(63),
                pos: processor_pos,
                editor_buffer: "mechanical wasm actions".into(),
                program: ScriptProgram::Wasm(WasmComponent {
                    component_bytes: tick_wasm(&module_body),
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(26),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let tick_packets = server.tick_n(1);
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "mech-ok"
            )
        }));
        let motor_rad_per_s = server
            .mechanical_blocks
            .get(&motor_pos)
            .expect("motor state should exist")
            .target_value;
        assert!(
            (motor_rad_per_s - target_rad_per_s).abs() < 1e-4,
            "motor_rad_per_s={motor_rad_per_s}"
        );
        assert_eq!(
            server
                .mechanical_blocks
                .get(&piston_pos)
                .expect("piston state should exist")
                .target_value,
            3.0
        );
    }

    #[test]
    fn python_script_controls_thruster_and_reads_orbit_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(27), test_hello(SessionId(27)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x + 2,
            y: spawn.y - 1,
            z: spawn.z + 3,
        };
        server.processor_thrusters.insert(
            processor_pos,
            ThrusterSample {
                current_power: 0.0,
                target_power: 0.0,
            },
        );
        server.processor_orbits.insert(
            processor_pos,
            OrbitContextSample {
                orbit: KeplerOrbit {
                    semi_major_axis: 7000.0,
                    eccentricity: 0.1,
                    inclination: 0.2,
                    longitude_ascending: 0.3,
                    argument_periapsis: 0.4,
                    mean_anomaly_epoch: 0.5,
                },
                current_radius_m: 6800.0,
                mu: 398_600.441_8,
                body_radius_m: 0.0,
            },
        );
        let source = "def tick():\n    current = orbit.current()\n    transfer = orbit.hohmann(12000.0)\n    display.print(f'{current.semi_major_axis_m:.1f}')\n    display.print(str(transfer.burn1_dv > 0.0))\n    display.print(f'{orbit.circularize():.3f}')\n    actuator.thruster_set_power(0.75)\n";
        let _ = server.handle_client_packet(
            SessionId(27),
            ClientPacket::ScriptSave {
                id: ScriptId(64),
                pos: processor_pos,
                editor_buffer: source.into(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source.into(),
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(27),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let tick_packets = server.tick_n(1);
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "7000.0"
            )
        }));
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "True"
            )
        }));
        assert_eq!(
            server
                .processor_thrusters
                .get(&processor_pos)
                .expect("thruster state should exist")
                .target_power,
            0.75
        );
    }

    #[test]
    fn wasm_script_controls_thruster_and_reads_orbit_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(28), test_hello(SessionId(28)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x + 2,
            y: spawn.y - 1,
            z: spawn.z + 3,
        };
        server.processor_thrusters.insert(
            processor_pos,
            ThrusterSample {
                current_power: 0.0,
                target_power: 0.0,
            },
        );
        server.processor_orbits.insert(
            processor_pos,
            OrbitContextSample {
                orbit: KeplerOrbit {
                    semi_major_axis: 7000.0,
                    eccentricity: 0.1,
                    inclination: 0.2,
                    longitude_ascending: 0.3,
                    argument_periapsis: 0.4,
                    mean_anomaly_epoch: 0.5,
                },
                current_radius_m: 6800.0,
                mu: 398_600.441_8,
                body_radius_m: 0.0,
            },
        );
        let module_body = concat!(
            "(import \"cosmos:processor/actuator@0.1.0\" \"thruster-set-power\" (func $thruster_set_power (param f32)))\n",
            "(import \"cosmos:processor/orbit@0.1.0\" \"current\" (func $orbit_current (param i32)))\n",
            "(import \"cosmos:processor/orbit@0.1.0\" \"hohmann\" (func $orbit_hohmann (param f64 i32)))\n",
            "(import \"cosmos:processor/orbit@0.1.0\" \"circularize\" (func $orbit_circularize (result f64)))\n",
            "(import \"cosmos:processor/display@0.1.0\" \"print\" (func $display_print (param i32 i32)))\n",
            "(memory (export \"memory\") 1)\n",
            "(data (i32.const 0) \"orbit-ok\")\n",
            "(func (export \"tick\")\n",
            "    f32.const 0.75\n",
            "    call $thruster_set_power\n",
            "    i32.const 16\n",
            "    call $orbit_current\n",
            "    f64.const 12000\n",
            "    i32.const 64\n",
            "    call $orbit_hohmann\n",
            "    call $orbit_circularize\n",
            "    f64.const 0\n",
            "    f64.eq\n",
            "    if\n",
            "      unreachable\n",
            "    end\n",
            "    i32.const 0\n",
            "    i32.const 8\n",
            "    call $display_print)\n",
        );
        let _ = server.handle_client_packet(
            SessionId(28),
            ClientPacket::ScriptSave {
                id: ScriptId(65),
                pos: processor_pos,
                editor_buffer: "thruster orbit wasm".into(),
                program: ScriptProgram::Wasm(WasmComponent {
                    component_bytes: tick_wasm(module_body),
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(28),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let tick_packets = server.tick_n(1);
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "orbit-ok"
            )
        }));
        assert_eq!(
            server
                .processor_thrusters
                .get(&processor_pos)
                .expect("thruster state should exist")
                .target_power,
            0.75
        );
    }

    fn setup_logistics_test_server(
        session: SessionId,
    ) -> (tempfile::TempDir, Server, WorldPos, u16, WorldPos, WorldPos) {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(session, test_hello(session));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x + 2,
            y: spawn.y - 1,
            z: spawn.z + 3,
        };
        let ore_material = server
            .materials
            .id_of("iron_ore")
            .expect("iron_ore material");
        let ore_item = server
            .items
            .item_for_material(ore_material)
            .expect("ore material item");
        let container_pos = WorldPos {
            x: processor_pos.x + 1,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        let belt_pos = WorldPos {
            x: processor_pos.x + 2,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        let sorter_pos = WorldPos {
            x: processor_pos.x + 3,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        server.logistics_blocks.insert(
            container_pos,
            LogisticsState {
                kind: LogisticsKind::Container { capacity: 10 },
                items: std::iter::once(ItemStack {
                    item: ore_item,
                    count: 5,
                    durability: None,
                })
                .collect(),
                powered: true,
            },
        );
        server.logistics_blocks.insert(
            belt_pos,
            LogisticsState {
                kind: LogisticsKind::Belt {
                    direction: Direction::PosX,
                    speed: 1.5,
                },
                items: std::iter::empty().collect(),
                powered: true,
            },
        );
        server.logistics_blocks.insert(
            sorter_pos,
            LogisticsState {
                kind: LogisticsKind::Sorter { filter: None },
                items: std::iter::empty().collect(),
                powered: true,
            },
        );
        (
            dir,
            server,
            processor_pos,
            ore_material,
            container_pos,
            sorter_pos,
        )
    }

    fn assert_logistics_control_outcome(
        server: &Server,
        ore_material: u16,
        container_pos: WorldPos,
        sorter_pos: WorldPos,
    ) {
        let container = server
            .logistics_blocks
            .get(&container_pos)
            .expect("container logistics state");
        assert_eq!(
            container.container_material_items(&server.items),
            Some(vec![(ore_material, 4)])
        );
        let sorter = server
            .logistics_blocks
            .get(&sorter_pos)
            .expect("sorter logistics state");
        assert!(matches!(
            sorter.kind,
            LogisticsKind::Sorter {
                filter: Some(filter)
            } if filter == ore_material
        ));
    }

    #[test]
    fn python_script_controls_logistics_through_server_tick() {
        let (_dir, mut server, processor_pos, ore_material, container_pos, sorter_pos) =
            setup_logistics_test_server(SessionId(21));
        let source = format!(
            "def tick():\n    items = logistics_io.container_list(1, 0, 0)\n    display.print(str(len(items)))\n    display.print(str(items[0][0]))\n    display.print(str(items[0][1]))\n    display.print(f'{{logistics_io.belt_speed(2, 0, 0):.1f}}')\n    display.print(str(logistics_io.container_insert(1, 0, 0, {ore_material}, 2)))\n    display.print(str(logistics_io.container_extract(1, 0, 0, {ore_material}, 3)))\n    logistics_io.sorter_set_filter(3, 0, 0, {ore_material})\n",
        );
        let _ = server.handle_client_packet(
            SessionId(21),
            ClientPacket::ScriptSave {
                id: ScriptId(58),
                pos: processor_pos,
                editor_buffer: source.clone(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source,
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(21),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let tick_packets = server.tick_n(1);
        let expected_outputs = [
            "1".to_owned(),
            ore_material.to_string(),
            "5".to_owned(),
            "1.5".to_owned(),
            "2".to_owned(),
            "3".to_owned(),
        ];
        for expected in expected_outputs {
            assert!(tick_packets.iter().any(|packet| {
                matches!(
                    &packet.packet,
                    ServerPacket::ScriptOutput { pos, text }
                        if *pos == processor_pos && text == &expected
                )
            }));
        }
        assert_logistics_control_outcome(&server, ore_material, container_pos, sorter_pos);
    }

    fn logistics_wasm_module(ore_material: u16) -> String {
        format!(
            concat!(
                "(import \"cosmos:processor/logistics-io@0.1.0\" \"container-list\" ",
                "(func $container_list (param i32 i32 i32 i32)))\n",
                "(import \"cosmos:processor/logistics-io@0.1.0\" \"container-insert\" ",
                "(func $container_insert (param i32 i32 i32 i32 i32) (result i32)))\n",
                "(import \"cosmos:processor/logistics-io@0.1.0\" \"container-extract\" ",
                "(func $container_extract (param i32 i32 i32 i32 i32) (result i32)))\n",
                "(import \"cosmos:processor/logistics-io@0.1.0\" \"belt-speed\" ",
                "(func $belt_speed (param i32 i32 i32) (result f32)))\n",
                "(import \"cosmos:processor/logistics-io@0.1.0\" \"sorter-set-filter\" ",
                "(func $sorter_set_filter (param i32 i32 i32 i32)))\n",
                "(import \"cosmos:processor/display@0.1.0\" \"print\" (func $display_print (param i32 i32)))\n",
                "(memory (export \"memory\") 1)\n",
                "(data (i32.const 0) \"logi-ok\")\n",
                "(global $heap (mut i32) (i32.const 32))\n",
                "(func (export \"cabi_realloc\") (param i32 i32 i32 i32) (result i32)\n",
                "  (local $ptr i32)\n",
                "  global.get $heap\n",
                "  local.set $ptr\n",
                "  local.get $ptr\n",
                "  local.get 3\n",
                "  i32.add\n",
                "  global.set $heap\n",
                "  local.get $ptr)\n",
                "(func (export \"tick\")\n",
                "  (local $items_ptr i32)\n",
                "  (local $items_len i32)\n",
                "  i32.const 1\n",
                "  i32.const 0\n",
                "  i32.const 0\n",
                "  i32.const 16\n",
                "  call $container_list\n",
                "  i32.const 16\n",
                "  i32.load\n",
                "  local.set $items_ptr\n",
                "  i32.const 20\n",
                "  i32.load\n",
                "  local.set $items_len\n",
                "  local.get $items_len\n",
                "  i32.const 1\n",
                "  i32.ne\n",
                "  if\n",
                "    unreachable\n",
                "  end\n",
                "  local.get $items_ptr\n",
                "  i32.load16_u\n",
                "  i32.const {ore_material}\n",
                "  i32.ne\n",
                "  if\n",
                "    unreachable\n",
                "  end\n",
                "  local.get $items_ptr\n",
                "  i32.load16_u offset=2\n",
                "  i32.const 5\n",
                "  i32.ne\n",
                "  if\n",
                "    unreachable\n",
                "  end\n",
                "  i32.const 1\n",
                "  i32.const 0\n",
                "  i32.const 0\n",
                "  i32.const {ore_material}\n",
                "  i32.const 2\n",
                "  call $container_insert\n",
                "  i32.eqz\n",
                "  if\n",
                "    unreachable\n",
                "  end\n",
                "  i32.const 1\n",
                "  i32.const 0\n",
                "  i32.const 0\n",
                "  i32.const {ore_material}\n",
                "  i32.const 3\n",
                "  call $container_extract\n",
                "  i32.const 3\n",
                "  i32.ne\n",
                "  if\n",
                "    unreachable\n",
                "  end\n",
                "  i32.const 2\n",
                "  i32.const 0\n",
                "  i32.const 0\n",
                "  call $belt_speed\n",
                "  f32.const 1.5\n",
                "  f32.ne\n",
                "  if\n",
                "    unreachable\n",
                "  end\n",
                "  i32.const 3\n",
                "  i32.const 0\n",
                "  i32.const 0\n",
                "  i32.const {ore_material}\n",
                "  call $sorter_set_filter\n",
                "  i32.const 0\n",
                "  i32.const 7\n",
                "  call $display_print)\n",
            ),
            ore_material = ore_material,
        )
    }

    #[test]
    fn wasm_script_controls_logistics_through_server_tick() {
        let (_dir, mut server, processor_pos, ore_material, container_pos, sorter_pos) =
            setup_logistics_test_server(SessionId(22));
        let module_body = logistics_wasm_module(ore_material);
        let _ = server.handle_client_packet(
            SessionId(22),
            ClientPacket::ScriptSave {
                id: ScriptId(59),
                pos: processor_pos,
                editor_buffer: "logistics wasm".into(),
                program: ScriptProgram::Wasm(WasmComponent {
                    component_bytes: tick_wasm(&module_body),
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(22),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let tick_packets = server.tick_n(1);
        assert!(
            tick_packets.iter().any(|packet| {
                matches!(
                    &packet.packet,
                    ServerPacket::ScriptOutput { pos, text }
                        if *pos == processor_pos && text == "logi-ok"
                )
            }),
            "tick packets: {tick_packets:?}"
        );
        assert_logistics_control_outcome(&server, ore_material, container_pos, sorter_pos);
    }

    #[test]
    fn python_script_reads_creature_type_and_health_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(19), test_hello(SessionId(19)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x,
            y: spawn.y,
            z: spawn.z + 1,
        };
        let creature = server.creatures.first().expect("bootstrapped creature");
        let creature_id = creature.id;
        let creature_species_name = creature.species_name.clone();
        let expected_health = format!("{:.0}", creature.health);
        let range = {
            let dx = creature.pose.position.x - processor_pos.x;
            let dy = creature.pose.position.y - processor_pos.y;
            let dz = creature.pose.position.z - processor_pos.z;
            #[expect(
                clippy::cast_precision_loss,
                reason = "test creature delta fits within f32 sensor range"
            )]
            let dist = ((dx * dx + dy * dy + dz * dz) as f32).sqrt();
            dist + 2.0
        };
        let source = format!(
            "def tick():\n    for c in sensor.creatures({range}):\n        if c.id == {creature_id}:\n            display.print(c.species)\n            display.print(f'{{c.health:.0f}}')\n",
        );
        let _ = server.handle_client_packet(
            SessionId(19),
            ClientPacket::ScriptSave {
                id: ScriptId(56),
                pos: processor_pos,
                editor_buffer: source.clone(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source,
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(19),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let tick_packets = server.tick_n(1);
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == &creature_species_name
            )
        }));
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == &expected_health
            )
        }));
    }

    #[test]
    fn python_script_lists_creatures_in_sensor_range_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(20), test_hello(SessionId(20)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x,
            y: spawn.y,
            z: spawn.z + 1,
        };
        let nearest_distance = server
            .creatures
            .iter()
            .map(|creature| {
                let dx = creature.pose.position.x - processor_pos.x;
                let dy = creature.pose.position.y - processor_pos.y;
                let dz = creature.pose.position.z - processor_pos.z;
                dx.abs() + dy.abs() + dz.abs()
            })
            .max()
            .expect("bootstrapped creature distance");
        let expected_count = server.creatures.len();
        let expected_first = server
            .creatures
            .iter()
            .min_by_key(|creature| creature.id)
            .expect("bootstrapped creature")
            .species_name
            .clone();
        let source = format!(
            "def tick():\n    creatures = sensor.creatures({nearest_distance}.0)\n    display.print(str(len(creatures)))\n    display.print(creatures[0].species)\n",
        );
        let _ = server.handle_client_packet(
            SessionId(20),
            ClientPacket::ScriptSave {
                id: ScriptId(57),
                pos: processor_pos,
                editor_buffer: source.clone(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source,
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(20),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let tick_packets = server.tick_n(1);
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == &expected_count.to_string()
            )
        }));
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == &expected_first
            )
        }));
    }

    #[test]
    fn python_script_targets_specific_creature_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(21), test_hello(SessionId(21)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x,
            y: spawn.y,
            z: spawn.z + 1,
        };
        let target_id = server
            .creatures
            .iter()
            .min_by_key(|creature| creature.id)
            .expect("bootstrapped creature")
            .id;
        let source = format!("def tick():\n    actuator.weapon_target_creature({target_id})\n");
        let _ = server.handle_client_packet(
            SessionId(21),
            ClientPacket::ScriptSave {
                id: ScriptId(58),
                pos: processor_pos,
                editor_buffer: source.clone(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source,
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(21),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let _ = server.tick_n(1);
        assert_eq!(
            server.processor_targets.get(&ProcessorId(58)),
            Some(&target_id)
        );
    }

    #[test]
    fn python_script_targets_nearest_hostile_creature_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(22), test_hello(SessionId(22)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x,
            y: spawn.y,
            z: spawn.z + 1,
        };
        let target_id = server
            .creatures
            .iter()
            .min_by_key(|creature| {
                let dx = creature.pose.position.x - processor_pos.x;
                let dy = creature.pose.position.y - processor_pos.y;
                let dz = creature.pose.position.z - processor_pos.z;
                (dx * dx + dy * dy + dz * dz, creature.id)
            })
            .expect("bootstrapped creature")
            .id;
        let range = server
            .creatures
            .iter()
            .map(|creature| {
                let dx = creature.pose.position.x - processor_pos.x;
                let dy = creature.pose.position.y - processor_pos.y;
                let dz = creature.pose.position.z - processor_pos.z;
                dx.abs() + dy.abs() + dz.abs()
            })
            .max()
            .expect("bootstrapped creature distance");
        let source =
            format!("def tick():\n    actuator.weapon_target_nearest_creature({range}.0)\n");
        let _ = server.handle_client_packet(
            SessionId(22),
            ClientPacket::ScriptSave {
                id: ScriptId(59),
                pos: processor_pos,
                editor_buffer: source.clone(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source,
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(22),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let _ = server.tick_n(1);
        assert_eq!(
            server.processor_targets.get(&ProcessorId(59)),
            Some(&target_id)
        );
    }

    #[test]
    fn python_script_fires_weapon_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(23), test_hello(SessionId(23)));
        // Site the processor next to the creature it is going to shoot.
        //
        // This used to sit beside the declared spawn point and assume the
        // seeded fauna happened to land within weapon range of it, which held
        // only while the surface was almost exactly at the spawn altitude. The
        // subject here is a script firing a weapon, not where fauna spawn.
        let (target_id, target_pos) = server
            .creatures
            .iter()
            .map(|creature| (creature.id, creature.pose.position))
            .min_by_key(|(id, _)| *id)
            .expect("bootstrapped creature");
        let processor_pos = WorldPos {
            x: target_pos.x + 2,
            y: target_pos.y + 1,
            z: target_pos.z,
        };
        let distance_sq = {
            let dx = target_pos.x - processor_pos.x;
            let dy = target_pos.y - processor_pos.y;
            let dz = target_pos.z - processor_pos.z;
            dx * dx + dy * dy + dz * dz
        };
        assert!(
            distance_sq <= i64::from(SCRIPT_ACTION_RANGE) * i64::from(SCRIPT_ACTION_RANGE),
            "the processor must be sited within weapon range of its target"
        );
        let source = format!(
            "def tick():\n    actuator.weapon_target_creature({target_id})\n    actuator.weapon_fire()\n"
        );
        let _ = server.handle_client_packet(
            SessionId(23),
            ClientPacket::ScriptSave {
                id: ScriptId(60),
                pos: processor_pos,
                editor_buffer: source.clone(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source,
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(23),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let tick_packets = server.tick_n(1);
        assert!(
            server
                .creatures
                .iter()
                .all(|creature| creature.id != target_id)
        );
        assert_eq!(server.processor_targets.get(&ProcessorId(60)), None);
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::CreatureDeath(death) if death.creature_id == target_id
            )
        }));
    }

    #[test]
    fn python_script_sets_machine_recipe_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(24), test_hello(SessionId(24)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x,
            y: spawn.y,
            z: spawn.z + 1,
        };
        let furnace_material = server.materials.id_of("furnace").expect("furnace material");
        let machine_pos = WorldPos {
            x: processor_pos.x + 1,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        let _ = server
            .world
            .set_voxel_lazy(machine_pos, Voxel::solid(furnace_material));
        let mut machine = server.default_machine_state(furnace_material);
        machine.state.set_recipe(None);
        server.machine_blocks.insert(machine_pos, machine);
        let source = "def tick():\n    machine_io.set_recipe(1, 0, 0, 'iron_ingot')\n    display.print(machine_io.status(1, 0, 0))\n";
        let _ = server.handle_client_packet(
            SessionId(24),
            ClientPacket::ScriptSave {
                id: ScriptId(61),
                pos: processor_pos,
                editor_buffer: source.into(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source.into(),
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(24),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let _ = server.tick_n(2);
        let machine = server
            .machine_blocks
            .get(&machine_pos)
            .expect("machine block state");
        assert_eq!(
            machine.state.recipe_name(&server.recipes),
            Some("iron_ingot")
        );
        let tick_packets = server.tick_n(1);
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && !text.is_empty()
            )
        }));
    }

    #[test]
    fn python_scripts_exchange_radio_messages_across_server_ticks() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(26), test_hello(SessionId(26)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let sender_pos = WorldPos {
            x: spawn.x,
            y: spawn.y,
            z: spawn.z + 1,
        };
        let receiver_pos = WorldPos {
            x: spawn.x + 1,
            y: spawn.y,
            z: spawn.z + 1,
        };
        let sender = "def tick():\n    radio.send(4, b'ping')\n";
        let receiver = "def tick():\n    data = radio.recv(4)\n    if data == b'ping':\n        display.print('ping')\n";
        let _ = server.handle_client_packet(
            SessionId(26),
            ClientPacket::ScriptSave {
                id: ScriptId(71),
                pos: sender_pos,
                editor_buffer: sender.into(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: sender.into(),
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(26),
            ClientPacket::ScriptSave {
                id: ScriptId(72),
                pos: receiver_pos,
                editor_buffer: receiver.into(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: receiver.into(),
                }),
            },
        );
        let _ =
            server.handle_client_packet(SessionId(26), ClientPacket::ScriptRun { pos: sender_pos });
        let _ = server
            .handle_client_packet(SessionId(26), ClientPacket::ScriptRun { pos: receiver_pos });

        let first_packets = server.tick_n(1);
        assert!(!first_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text } if *pos == receiver_pos && text == "ping"
            )
        }));

        let second_packets = server.tick_n(1);
        assert!(second_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text } if *pos == receiver_pos && text == "ping"
            )
        }));
    }

    #[test]
    fn python_script_persists_disk_pages_and_reads_them_on_next_tick() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("server.redb");
        let mut server = Server::with_config(&path, ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(27), test_hello(SessionId(27)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x,
            y: spawn.y,
            z: spawn.z + 1,
        };
        let source = "def tick():\n    data = disk.read(9)\n    if data == b'ore':\n        display.print('ore')\n    disk.write(9, b'ore')\n";
        let _ = server.handle_client_packet(
            SessionId(27),
            ClientPacket::ScriptSave {
                id: ScriptId(73),
                pos: processor_pos,
                editor_buffer: source.into(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source.into(),
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(27),
            ClientPacket::ScriptRun { pos: processor_pos },
        );

        let first_packets = server.tick_n(1);
        assert!(!first_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text } if *pos == processor_pos && text == "ore"
            )
        }));
        let persisted = server
            .storage
            .load_scripts()
            .expect("load persisted scripts")
            .into_iter()
            .find(|(_, record)| record.pos == processor_pos)
            .map(|(_, record)| record)
            .expect("persisted processor");
        assert_eq!(
            persisted.disk_pages,
            vec![ScriptDiskPageRecord {
                addr: 9,
                data: b"ore".to_vec(),
            }]
        );

        let second_packets = server.tick_n(1);
        assert!(second_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text } if *pos == processor_pos && text == "ore"
            )
        }));
    }

    #[test]
    fn machine_recipe_state_restores_after_server_restart() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("server.redb");
        let mut server = Server::with_config(&path, ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(25), test_hello(SessionId(25)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x,
            y: spawn.y,
            z: spawn.z + 1,
        };
        let furnace_material = server.materials.id_of("furnace").expect("furnace material");
        let machine_pos = WorldPos {
            x: processor_pos.x + 1,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        let _ = server
            .world
            .set_voxel_lazy(machine_pos, Voxel::solid(furnace_material));
        let mut machine = server.default_machine_state(furnace_material);
        machine.state.set_recipe(None);
        server.machine_blocks.insert(machine_pos, machine);
        let source = "def tick():\n    machine_io.set_recipe(1, 0, 0, 'iron_ingot')\n";
        let _ = server.handle_client_packet(
            SessionId(25),
            ClientPacket::ScriptSave {
                id: ScriptId(62),
                pos: processor_pos,
                editor_buffer: source.into(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source.into(),
                }),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(25),
            ClientPacket::ScriptRun { pos: processor_pos },
        );
        let _ = server.tick_n(1);
        server.persist_dirty_chunks();
        server.persist_machines();
        drop(server);

        let server = Server::with_config(&path, ServerConfig::new(1));
        let machine = server
            .machine_blocks
            .get(&machine_pos)
            .expect("restored machine block state");
        assert_eq!(
            machine.state.recipe_name(&server.recipes),
            Some("iron_ingot")
        );
    }

    fn assert_running_script_restores_after_restart(
        script_id: ScriptId,
        editor_buffer: &str,
        program: ScriptProgram,
        expected_output: &str,
        expected_material: u16,
    ) {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("server.redb");
        let mut server = Server::with_config(&path, ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(4), test_hello(SessionId(4)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x,
            y: spawn.y + 2,
            z: spawn.z,
        };
        let target_pos = WorldPos {
            x: processor_pos.x + 1,
            y: processor_pos.y,
            z: processor_pos.z,
        };
        let _ = server.handle_client_packet(
            SessionId(4),
            ClientPacket::ScriptSave {
                id: script_id,
                pos: processor_pos,
                editor_buffer: editor_buffer.into(),
                program,
            },
        );
        let _ = server
            .handle_client_packet(SessionId(4), ClientPacket::ScriptRun { pos: processor_pos });

        let persisted_scripts = server
            .storage
            .load_scripts()
            .expect("load persisted scripts");
        assert_eq!(persisted_scripts.len(), 1);
        assert_eq!(persisted_scripts[0].1.pos, processor_pos);
        assert!(persisted_scripts[0].1.running);
        drop(server);

        let mut server = Server::with_config(&path, ServerConfig::new(1));
        let processor = server
            .script_runtime
            .get_by_pos(processor_pos)
            .expect("restored processor");
        assert_eq!(processor.id, ProcessorId(script_id.0));
        assert!(server.script_runtime.is_running(processor.id));
        let tick_packets = server.tick_n(1);
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == expected_output
            )
        }));
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::VoxelChange(cosmos_net::VoxelChange { pos, material })
                    if *pos == target_pos && *material == expected_material
            )
        }));
        assert_eq!(
            server.world.get_voxel_lazy(target_pos).material,
            expected_material
        );
    }

    #[test]
    fn running_python_scripts_restore_as_active_after_restart() {
        let source = "def tick():\n    actuator.builder_place(1, 0, 0, 4)\n    display.print('python-restart-ok')\n";
        assert_running_script_restores_after_restart(
            ScriptId(77),
            source,
            ScriptProgram::Python(PythonSource {
                source_text: source.into(),
            }),
            "python-restart-ok",
            4,
        );
    }

    #[test]
    fn running_wasm_scripts_restore_as_active_after_restart() {
        let module_body = concat!(
            "(import \"cosmos:processor/actuator@0.1.0\" \"builder-place\" (func $builder_place (param i32 i32 i32 i32)))\n",
            "(import \"cosmos:processor/display@0.1.0\" \"print\" (func $display_print (param i32 i32)))\n",
            "(memory (export \"memory\") 1)\n",
            "(data (i32.const 0) \"wasm-restart-ok\")\n",
            "(func (export \"tick\")\n",
            "    i32.const 1\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    i32.const 6\n",
            "    call $builder_place\n",
            "    i32.const 0\n",
            "    i32.const 15\n",
            "    call $display_print)\n",
        );
        assert_running_script_restores_after_restart(
            ScriptId(78),
            &format!("(module {module_body})"),
            ScriptProgram::Wasm(WasmComponent {
                component_bytes: tick_wasm(module_body),
            }),
            "wasm-restart-ok",
            6,
        );
    }

    #[test]
    fn chunk_packets_round_trip_chunk_data() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let packets = Server::chunk_packets_for_region(
            &mut server.world,
            &cosmos_net::SubscribeRegion {
                center: ChunkCoord { x: 0, y: 0, z: 0 },
                radius: 0,
            },
        )
        .unwrap();
        let chunk = packets[0].decode_chunk().expect("decode chunk");
        let round_trip = ChunkDataPacket::encode_chunk(&chunk).expect("re-encode chunk");
        assert_eq!(round_trip.coord, packets[0].coord);
    }

    #[test]
    fn world_state_persists_across_restart() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("server.redb");
        let mut server = Server::with_config(&path, ServerConfig::new(1));
        server.generate_and_modify_world();
        let snapshot_hash = server.world_hash();
        drop(server);

        let mut server2 = Server::with_config(&path, ServerConfig::new(1));
        let spawn = server2.active_planet.spawn_point.expect("spawn point");
        let (coord, _) = spawn.to_chunk_and_local();
        server2.reload_chunk(coord);
        let recovered_hash = server2.world_hash();
        assert_eq!(snapshot_hash, recovered_hash);
    }

    #[test]
    fn creature_state_persists_across_restart() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("server.redb");
        let mut server = Server::with_config(&path, ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(13), test_hello(SessionId(13)));
        let _ = server.tick_n(8);
        server.creatures[0].activity.needs = cosmos_engine::fauna::CreatureNeeds {
            hunger: 0.7354,
            thirst: 0.3716,
            fear: 0.164,
            fatigue: 0.85,
        };
        server.creatures[0].activity.patrol_index = 2;
        let before = server
            .creatures
            .iter()
            .map(|creature| {
                (
                    creature.id,
                    creature.pose.position,
                    creature.species_name.clone(),
                    cosmos_storage::CreatureNeedsRecord::from(creature.activity.needs),
                    creature.activity.patrol_index,
                )
            })
            .collect::<Vec<_>>();
        server.persist_creatures();
        drop(server);

        let server2 = Server::with_config(&path, ServerConfig::new(1));
        let after = server2
            .creatures
            .iter()
            .map(|creature| {
                (
                    creature.id,
                    creature.pose.position,
                    creature.species_name.clone(),
                    cosmos_storage::CreatureNeedsRecord::from(creature.activity.needs),
                    creature.activity.patrol_index,
                )
            })
            .collect::<Vec<_>>();

        assert_eq!(after, before);
    }

    #[test]
    fn autonomous_ticks_advance_creatures_without_player_input() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(11), test_hello(SessionId(11)));
        let before = server
            .creatures
            .iter()
            .map(|creature| (creature.id, creature.pose.position))
            .collect::<std::collections::BTreeMap<_, _>>();

        let packets = server.tick_n(8);

        assert!(
            packets
                .iter()
                .any(|packet| matches!(packet.packet, ServerPacket::CreatureUpdate(_)))
        );
        assert!(server.creatures.iter().any(|creature| {
            before
                .get(&creature.id)
                .is_some_and(|position| *position != creature.pose.position)
        }));
    }

    #[test]
    fn maintenance_ticks_respawn_missing_species() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(12), test_hello(SessionId(12)));
        let missing = server
            .creatures
            .last()
            .expect("bootstrapped creature")
            .species_name
            .clone();
        let ids: Vec<_> = server
            .creatures
            .iter()
            .filter(|c| c.species_name == missing)
            .map(|c| c.id)
            .collect();
        for id in ids {
            server.remove_creature_by_id(id).expect("initial pack");
        }
        assert!(server.creatures.iter().all(|c| c.species_name != missing));

        let packets = server.tick_n(CREATURE_RESPAWN_INTERVAL_TICKS);

        assert!(
            packets
                .iter()
                .any(|packet| matches!(packet.packet, ServerPacket::CreatureSpawn(_)))
        );
        assert!(
            server
                .creatures
                .iter()
                .any(|creature| creature.species_name == missing)
        );
    }

    #[test]
    fn protocol_error_helpers_are_typed() {
        let error = ProtocolError::packet_decode(PacketKind::Server, "bad packet");
        assert!(matches!(
            error,
            ProtocolError::PacketDecode {
                kind: PacketKind::Server,
                ..
            }
        ));
        let mismatch = ProtocolError::chunk_snapshot_len(ChunkSnapshotField::Pressure, 32, 1);
        assert!(matches!(
            mismatch,
            ProtocolError::ChunkSnapshotLenMismatch {
                field: ChunkSnapshotField::Pressure,
                expected: 32,
                actual: 1,
            }
        ));
    }

    #[test]
    fn disconnect_marks_player_offline_and_emits_leave_packet() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(3), test_hello(SessionId(3)));
        assert_eq!(
            server.player_position(0),
            server.active_planet.spawn_point.expect("spawn point")
        );

        let packets = server.disconnect(SessionId(3));
        assert!(matches!(
            &packets[0].packet,
            ServerPacket::PlayerLeft { player } if player == &test_presence(SessionId(3), PlayerId(1))
        ));
        assert!(!server.players[0].connected);
    }

    #[test]
    fn joining_player_receives_existing_roster_with_identity_data() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(11), test_hello(SessionId(11)));

        let packets = server.handle_client_packet(SessionId(12), test_hello(SessionId(12)));

        assert!(packets.iter().any(|packet| matches!(
            &packet.packet,
            ServerPacket::PlayerRoster { players }
                if players == &vec![test_presence(SessionId(11), PlayerId(1))]
        )));
        assert!(packets.iter().any(|packet| matches!(
            &packet.packet,
            ServerPacket::PlayerJoined { player }
                if player == &test_presence(SessionId(12), PlayerId(2))
        )));
    }

    #[test]
    fn chat_messages_persist_and_replay_to_new_connections() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("server.redb");
        let mut server = Server::with_config(&path, ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(21), test_hello(SessionId(21)));
        let sent = server.handle_client_packet(
            SessionId(21),
            ClientPacket::ChatSend {
                content: "hello fauna".into(),
            },
        );
        assert!(matches!(sent[0].packet, ServerPacket::ChatBroadcast { .. }));
        drop(server);

        let mut server2 = Server::with_config(&path, ServerConfig::new(1));
        let hello = server2.handle_client_packet(SessionId(22), test_hello(SessionId(22)));

        assert!(hello.iter().any(|packet| matches!(
            &packet.packet,
            ServerPacket::ChatBroadcast { sender_name, content }
                if sender_name == "player-21" && content == "hello fauna"
        )));
    }

    #[test]
    fn player_state_persists_for_reconnecting_session() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("server.redb");
        let mut server = Server::with_config(&path, ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(31), test_hello(SessionId(31)));
        let _ = server.handle_client_packet(
            SessionId(31),
            ClientPacket::Input {
                tick: cosmos_net::Tick(2),
                direction: Direction::PosX,
            },
        );
        let moved = server.player_for_session(SessionId(31)).position;
        server.disconnect(SessionId(31));
        drop(server);

        let mut server2 = Server::with_config(&path, ServerConfig::new(1));
        let hello = server2.handle_client_packet(SessionId(31), test_hello(SessionId(31)));
        let restored = server2.player_for_session(SessionId(31)).position;

        assert_eq!(restored, moved);
        assert!(hello.iter().any(|packet| matches!(
            &packet.packet,
            ServerPacket::EntityUpdate { position, .. } if *position == player_position_wire(moved)
        )));
    }

    #[test]
    fn voice_packets_only_route_to_players_within_range() {
        let dir = tempdir().expect("tempdir");
        let mut config = ServerConfig::new(1);
        config.voice_routing = VoiceRouting {
            max_distance_voxels: 8,
            server_gain_limit: 1.0,
        };
        let mut server = Server::with_config(dir.path().join("server.redb"), config);
        let _ = server.handle_client_packet(SessionId(41), test_hello(SessionId(41)));
        let _ = server.handle_client_packet(SessionId(42), test_hello(SessionId(42)));
        let _ = server.handle_client_packet(SessionId(43), test_hello(SessionId(43)));

        server.players[0].position = WorldPos { x: 0, y: 0, z: 0 };
        server.players[1].position = WorldPos { x: 3, y: 0, z: 0 };
        server.players[2].position = WorldPos { x: 20, y: 0, z: 0 };

        let air = Voxel::VACUUM
            .with_fluid(cosmos_core::voxel::AIR_MATERIAL_ID, 128)
            .with_pressure_pascal(cosmos_core::voxel::STANDARD_ATMOSPHERE_PASCAL);
        let _ = server.world.set_voxel_lazy(server.players[0].position, air);
        let _ = server.world.set_voxel_lazy(server.players[1].position, air);
        let _ = server.world.set_voxel_lazy(server.players[2].position, air);

        let routed = server.route_voice_packets(SessionId(41), &[1, 2, 3]);

        assert_eq!(routed.len(), 1);
        assert_eq!(routed[0].session, SessionId(42));
        assert!(matches!(
            &routed[0].packet.packet,
            ServerPacket::VoiceFrame { sender, opus_data, .. }
                if sender.0 == 1 && opus_data == &vec![1, 2, 3]
        ));
    }

    #[test]
    fn voice_packets_do_not_cross_vacuum() {
        let dir = tempdir().expect("tempdir");
        let mut config = ServerConfig::new(1);
        config.voice_routing = VoiceRouting {
            max_distance_voxels: 8,
            server_gain_limit: 1.0,
        };
        let mut server = Server::with_config(dir.path().join("server.redb"), config);
        let _ = server.handle_client_packet(SessionId(51), test_hello(SessionId(51)));
        let _ = server.handle_client_packet(SessionId(52), test_hello(SessionId(52)));

        server.players[0].position = WorldPos { x: 0, y: 0, z: 0 };
        server.players[1].position = WorldPos { x: 2, y: 0, z: 0 };
        let air = Voxel::VACUUM
            .with_fluid(cosmos_core::voxel::AIR_MATERIAL_ID, 128)
            .with_pressure_pascal(cosmos_core::voxel::STANDARD_ATMOSPHERE_PASCAL);
        let _ = server.world.set_voxel_lazy(server.players[0].position, air);
        let _ = server
            .world
            .set_voxel_lazy(server.players[1].position, Voxel::VACUUM);

        let routed = server.route_voice_packets(SessionId(51), &[9, 9, 9]);

        assert_eq!(routed, []);
    }

    async fn open_test_quic_client_streams(
        server_addr: SocketAddr,
    ) -> (
        ClientEndpoint,
        quinn::Connection,
        quinn::SendStream,
        RecvStream,
    ) {
        let client =
            ClientEndpoint::bind_insecure(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
                .expect("bind insecure client");
        let connection = timeout(
            Duration::from_secs(10),
            client
                .endpoint
                .connect(server_addr, "localhost")
                .expect("start connect"),
        )
        .await
        .expect("connect timed out")
        .expect("connect");
        let (send, recv) = timeout(Duration::from_secs(5), connection.accept_bi())
            .await
            .expect("accept bi stream timed out")
            .expect("accept bi stream");
        (client, connection, send, recv)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn quic_transport_round_trips_hello_and_chat() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("server.redb");
        let endpoint = Server::bind_endpoint(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .expect("bind server endpoint");
        let server_addr = endpoint.bind_addr;
        let (ready_tx, ready_rx) = oneshot::channel();
        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let server_thread = std::thread::spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("build test runtime")
                .block_on(async move {
                    let mut server = Server::with_config(path, ServerConfig::new(1));
                    ready_tx.send(()).expect("signal server ready");
                    server
                        .run_with_endpoint(endpoint, None, Some(shutdown_rx))
                        .await
                        .expect("run networked server");
                });
        });
        timeout(Duration::from_secs(120), ready_rx)
            .await
            .expect("server ready timed out")
            .expect("server ready channel closed");

        let (_client, connection, mut send, mut recv) =
            open_test_quic_client_streams(server_addr).await;

        let challenge_bytes = timeout(Duration::from_secs(5), read_message_bytes(&mut recv))
            .await
            .expect("read auth challenge frame timed out")
            .expect("read auth challenge frame")
            .expect("auth challenge frame bytes");
        let challenge = ServerFrame::decode(&challenge_bytes).expect("decode auth challenge frame");
        let nonce = challenge
            .chat
            .iter()
            .find_map(|packet| match packet {
                ServerPacket::AuthChallenge { nonce } => Some(*nonce),
                _ => None,
            })
            .expect("auth challenge packet");

        timeout(
            Duration::from_secs(5),
            write_message_bytes(
                &mut send,
                &ClientPacket::hello(
                    SessionId(44),
                    ServerConfig::CURRENT_PROTOCOL,
                    test_auth(SessionId(44), nonce),
                )
                .encode(),
            ),
        )
        .await
        .expect("write hello timed out")
        .expect("write hello");
        let hello = read_frame_until(&mut recv, Duration::from_secs(5), |frame| {
            frame.chat.iter().any(|packet| {
                matches!(
                    packet,
                    ServerPacket::Welcome { protocol } if *protocol == ServerConfig::CURRENT_PROTOCOL
                )
            }) && !frame.entity_state.is_empty()
        })
        .await;
        assert!(hello.chat.iter().any(|packet| matches!(
            packet,
            ServerPacket::Welcome { protocol } if *protocol == ServerConfig::CURRENT_PROTOCOL
        )));
        assert_ne!(hello.entity_state, []);

        timeout(
            Duration::from_secs(5),
            write_message_bytes(&mut send, &ClientPacket::chat("network hello").encode()),
        )
        .await
        .expect("write chat timed out")
        .expect("write chat");
        let chat = read_frame_until(&mut recv, Duration::from_secs(5), |frame| {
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

        connection.close(0u32.into(), b"done");
        shutdown_tx.send(()).expect("signal server shutdown");
        server_thread.join().expect("server thread joined");
    }
}
