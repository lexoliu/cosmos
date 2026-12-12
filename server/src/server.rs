use std::collections::{BTreeSet, VecDeque};
use std::fs;
use std::net::SocketAddr;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

use clap::Parser;
use cosmos_audio::{
    AcousticMedium, AudioListenerState, STANDARD_AIR_SOUND_SPEED_MPS, VoiceListenerTarget,
    VoiceRouting, VoiceSenderState,
};
use cosmos_compiled_assets as compiled_assets;
use cosmos_core::achievement::{AchievementRegistry, PlayerAchievements};
use cosmos_core::actor::{
    ActorPose, ActorProfile, MoveOutcome, MovementProfile, SensorProfile, WorldActor,
    try_move_actor,
};
use cosmos_core::behavior::behavior_tree_can_attack;
use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::creature::{
    BodyVariation, CreatureDef, creature_display_material_runtime, spawn_allows_planet_type_runtime,
};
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
use cosmos_industry::agriculture::{fertilize_crop, harvest_crop, plant_crop};
use cosmos_industry::mechanical::{set_motor_speed, set_piston_target};
use cosmos_industry::{
    AgricultureConfig, ChunkAgriData, LogisticsState, MachineRegistry, MachineState,
    MechanicalKind, MechanicalState, SignalNetworkState, SignalVoxelState,
    machine_power_demand_milliwatts, power_satisfaction_milli, step_agriculture,
};
use cosmos_net::{
    AUTH_CHALLENGE_BYTES, AuthRequest, ChunkDataPacket, ClientPacket, PlayerId, PlayerPresence,
    PredictedInput, PredictedState, PredictionHistory, RoutedPacket, ScriptId, ServerFrame,
    ServerPacket, SessionId, Tick,
};
use cosmos_planet::{
    GameWorld, PlanetDef, SpawnArea, gather_event_for_material, insert_stack,
    place_voxel_for_player, remove_voxel_for_player, starter_inventory,
};
use cosmos_script::runtime::{
    ContainerItemSample, MechanicalSample, MechanicalSampleKind, OrbitContextSample, ThrusterSample,
};
use cosmos_script::{
    CellOffset, ComputeChip, CreatureSensorSample, GlobalScriptBudget, ProcessorId,
    ProcessorInstance, SCRIPT_ACTION_RANGE, ScriptEffect, ScriptLanguage, ScriptModule,
    ScriptRuntime, ScriptSource, ScriptTickContext, ScriptTickResult, ScriptValidator,
    SignalSampleKey, sensor_distance_ahead,
};
use cosmos_storage::{
    ChunkRecord, CreatureNeedsRecord, CreatureRecord, MachineRecord, PlayerBodyPartRecord,
    PlayerBodyRecord, PlayerRecord, PlayerStatsRecord, ScriptDiskPageRecord, ScriptRecord,
    StorageDatabase, world_pos_key,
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

pub const SERVER_TICK_MILLIS: u64 = 50;
pub const CREATURE_RESPAWN_INTERVAL_TICKS: u64 = 180;
pub const DIRTY_FLUSH_INTERVAL_TICKS: u64 = 100;
const STANDARD_ATMOSPHERE_PRESSURE_KPA: f32 = 101.3;
const THIN_ATMOSPHERE_DENSITY_CUTOFF: f32 = 0.75;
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
#[derive(Default)]
pub struct ServerAccessConfig {
    whitelist_enabled: bool,
    invite_only: bool,
    admins: BTreeSet<IdentityCode>,
    banned: BTreeSet<IdentityCode>,
    allowed: BTreeSet<IdentityCode>,
}

impl ServerAccessConfig {
    fn is_admin(&self, identity_code: IdentityCode) -> bool {
        self.admins.contains(&identity_code)
    }
}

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
        write!(f, "{}-{}-{}", &payload[..4], &payload[4..8], &payload[8..],)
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
    max_creatures: u32,
    creature_view_distance: u32,
    pathfinding_budget: u32,
}

impl Default for ServerFilePerformanceConfig {
    fn default() -> Self {
        Self {
            max_creatures: 500,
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
    pub const CURRENT_PROTOCOL: u32 = 1;

    /// Chunks to prewarm around spawn. Horizontal reach follows the configured
    /// view distance; vertical reach stays short because players stand on a
    /// planet surface, not in the middle of a cube of terrain.
    #[must_use]
    pub fn spawn_area(&self) -> SpawnArea {
        let horizontal = u8::try_from(self.prewarm_radius)
            .expect("server view distance must be non-negative")
            .min(SpawnArea::MAX_HORIZONTAL_RADIUS);
        SpawnArea::new(horizontal, horizontal.min(SpawnArea::MAX_VERTICAL_RADIUS))
    }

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
        identity_code: IdentityCode,
    },
    WhitelistRemove {
        identity_code: IdentityCode,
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

    fn resolve(&self, server: &Server) -> Result<(IdentityCode, String), String> {
        if let Ok(identity_code) = IdentityCode::from_str(&self.value) {
            let label = server
                .players
                .iter()
                .find(|player| player.identity_code == identity_code)
                .map(|player| format!("{} ({identity_code})", player.display_name))
                .unwrap_or_else(|| identity_code.to_string());
            return Ok((identity_code, label));
        }
        let player = server.find_player_by_name(&self.value)?;
        Ok((
            player.identity_code,
            format!("{} ({})", player.display_name, player.identity_code),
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

#[derive(Debug, Clone, Copy, PartialEq)]
struct ServerPlayerActor {
    pose: ActorPose,
    profile: ActorProfile,
}

#[derive(Debug, Clone, PartialEq)]
struct ServerMachineState {
    facing: Direction,
    material: MaterialId,
    state: MachineState,
}

#[derive(Debug, thiserror::Error)]
pub enum ServerRuntimeError {
    #[error("bind QUIC endpoint: {0}")]
    Endpoint(#[from] cosmos_net::EndpointError),
    #[error("network connection failed: {0}")]
    Connection(#[from] quinn::ConnectionError),
    #[error("network write failed: {0}")]
    Write(#[from] quinn::WriteError),
    #[error("network read failed: {0}")]
    ReadExact(#[from] quinn::ReadExactError),
    #[error("protocol decode failed: {0}")]
    Protocol(#[from] cosmos_net::ProtocolError),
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

impl PacketOutcome {
    fn from_direct(direct: Vec<RoutedPacket<ServerPacket>>) -> Self {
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
                parse_exact_args(&parts, 3, "/whitelist add|remove <identity-code>")?;
                let identity_code =
                    IdentityCode::from_str(parts[2]).map_err(|error| error.to_string())?;
                match parts[1] {
                    "add" => Ok(Self::WhitelistAdd { identity_code }),
                    "remove" => Ok(Self::WhitelistRemove { identity_code }),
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

fn load_server_file_config(path: &PathBuf) -> ServerFileConfig {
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

fn load_or_create_invite_signing_key(storage_path: &PathBuf) -> SigningKey {
    let key_path = storage_path
        .parent()
        .unwrap_or_else(|| panic!("storage path must have parent: {:?}", storage_path))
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

const fn player_profile() -> ActorProfile {
    ActorProfile {
        movement: MovementProfile {
            speed: 4.5,
            can_translate: true,
            can_step_over_solids: true,
        },
        sensors: SensorProfile {
            sight_range: 96.0,
            interaction_range: 4.0,
        },
    }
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

impl WorldActor for ServerPlayerActor {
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
    active_planet: PlanetDef,
    items: ItemRegistry,
    materials: MaterialRegistry,
    machines: MachineRegistry,
    recipes: RecipeRegistry,
    crops: CropRegistry,
    achievements: AchievementRegistry,
    clients: Vec<ConnectedClient>,
    players: Vec<PlayerState>,
    prediction: PredictionHistory,
    script_runtime: ScriptRuntime,
    script_validator: ScriptValidator,
    script_owners: FxHashMap<ProcessorId, PlayerId>,
    processor_targets: FxHashMap<ProcessorId, u64>,
    signal_state: SignalNetworkState,
    agriculture: FxHashMap<ChunkCoord, ChunkAgriData>,
    storage: StorageDatabase,
    next_player_id: u64,
    machine_blocks: FxHashMap<WorldPos, ServerMachineState>,
    placed_voxels: FxHashSet<WorldPos>,
    mechanical_blocks: FxHashMap<WorldPos, MechanicalState>,
    processor_thrusters: FxHashMap<WorldPos, ThrusterSample>,
    processor_orbits: FxHashMap<WorldPos, OrbitContextSample>,
    processor_radios: FxHashMap<WorldPos, FxHashMap<u8, VecDeque<Vec<u8>>>>,
    processor_disks: FxHashMap<WorldPos, FxHashMap<u64, Vec<u8>>>,
    logistics_blocks: FxHashMap<WorldPos, LogisticsState>,
    creatures: Vec<ServerCreatureState>,
    next_creature_id: u64,
    robots: Vec<ServerRobotState>,
    next_robot_id: u64,
}

impl Server {
    pub fn new(storage_path: impl Into<PathBuf>) -> Self {
        let storage_path = storage_path.into();
        let config_path = storage_path
            .parent()
            .unwrap_or_else(|| panic!("storage path must have parent: {:?}", storage_path))
            .join("server.toml");
        let file_config = load_server_file_config(&config_path);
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
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        let script_validator = ScriptValidator::new().expect("create script validator");
        let script_runtime = ScriptRuntime::new(script_validator.engine().clone());
        let storage = StorageDatabase::open(storage_path).expect("open server storage");
        let mut server = Self {
            config: ServerConfig::from_file(&file_config),
            tick: Tick(0),
            weather: ServerWeatherKind::Clear,
            invite_signing_key,
            storage_path: storage.path().to_path_buf(),
            config_path,
            file_config,
            world,
            active_planet,
            items,
            materials,
            machines,
            recipes,
            crops,
            achievements,
            clients: Vec::new(),
            players: Vec::new(),
            prediction: PredictionHistory::new(),
            script_runtime,
            script_validator,
            script_owners: FxHashMap::default(),
            processor_targets: FxHashMap::default(),
            signal_state: SignalNetworkState::default(),
            agriculture: FxHashMap::default(),
            storage,
            next_player_id: 1,
            machine_blocks: FxHashMap::default(),
            placed_voxels: FxHashSet::default(),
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
        server.restore_placed_voxels();
        server.restore_machine_blocks();
        server.restore_robots();
        server.restore_scripts();
        server.restore_or_bootstrap_creatures();
        server
    }

    pub fn with_config(storage_path: impl Into<PathBuf>, config: ServerConfig) -> Self {
        let mut server = Self::new(storage_path);
        server.config = config;
        server.file_config.access = server.config.access.clone();
        server.file_config.world = server.config.world.clone();
        server.file_config.server.max_players = server.config.max_players.get();
        server.file_config.server.tick_rate = server.config.tick_rate_hz.get();
        server.file_config.server.pvp = server.config.pvp_enabled;
        server.file_config.server.game_mode = server.config.default_player_mode;
        server.file_config.server.view_distance =
            u32::try_from(server.config.prewarm_radius).expect("prewarm radius overflowed u32");
        server.world = GameWorld::new(
            compiled_assets::planets(),
            compiled_assets::biomes(),
            compiled_assets::vegetation(),
            compiled_assets::pois(),
            compiled_assets::creatures(),
            compiled_assets::behaviors(),
        );
        server
            .world
            .prewarm_spawn_area(&server.active_planet, server.config.spawn_area());
        server.restore_chunks();
        server.restore_placed_voxels();
        server.machine_blocks.clear();
        server.restore_machine_blocks();
        server.restore_robots();
        server.restore_scripts();
        server.creatures.clear();
        server.next_creature_id = 1;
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
        &self,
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
        identity_code: IdentityCode,
        invitation_code: Option<&str>,
    ) -> Result<(), String> {
        if self.config.access.banned.contains(&identity_code) {
            return Err(format!("identity {identity_code} is banned"));
        }
        if self.config.access.is_admin(identity_code) {
            return Ok(());
        }
        if self.config.access.invite_only && !self.config.access.allowed.contains(&identity_code) {
            let invitation_code = invitation_code
                .ok_or_else(|| format!("identity {identity_code} is not invited"))?;
            self.register_invited_identity(identity_code, invitation_code)?;
        }
        if self.config.access.whitelist_enabled
            && !self.config.access.allowed.contains(&identity_code)
        {
            return Err(format!("identity {identity_code} is not whitelisted"));
        }
        Ok(())
    }

    fn register_invited_identity(
        &mut self,
        identity_code: IdentityCode,
        invitation_code: &str,
    ) -> Result<(), String> {
        let now_millis = current_unix_millis();
        let pruned = self.prune_expired_invitations(now_millis);
        let (payload, signature_bytes) = self.decode_invitation_code(invitation_code)?;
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
        self.config.access.allowed.insert(identity_code);
        self.file_config.access = self.config.access.clone();
        self.persist_config_file()
            .map_err(|error| error.to_string())
    }

    #[must_use]
    pub const fn protocol(&self) -> u32 {
        self.config.protocol
    }

    #[must_use]
    pub fn connect_local(&mut self, session: SessionId, auth: AuthRequest) -> ServerFrame {
        let packets = match verify_auth_request(
            self.config.protocol,
            self.config.protocol,
            auth,
            [0; AUTH_CHALLENGE_BYTES],
        ) {
            Ok(verified) => match self.connect_verified(session, verified) {
                Ok(packets) => packets,
                Err(message) => vec![ServerPacket::error(message).into_routed()],
            },
            Err(message) => vec![ServerPacket::error(message).into_routed()],
        };
        ServerFrame::from_routed_packets(self.tick, packets)
    }

    #[must_use]
    pub fn handle_local_packet(&mut self, session: SessionId, packet: ClientPacket) -> ServerFrame {
        match packet {
            ClientPacket::VoiceFrame { opus_data } => ServerFrame::from_routed_packets(
                self.tick,
                self.route_voice_packets(session, opus_data)
                    .into_iter()
                    .filter_map(|packet| (packet.session == session).then_some(packet.packet))
                    .collect::<Vec<_>>(),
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

    #[must_use]
    pub fn disconnect_local(&mut self, session: SessionId) -> ServerFrame {
        ServerFrame::from_routed_packets(self.tick, self.disconnect(session))
    }

    #[must_use]
    pub fn tick_frame(&mut self) -> ServerFrame {
        ServerFrame::from_routed_packets(self.tick, self.tick_once())
    }

    fn connect(
        &mut self,
        session: SessionId,
        identity: SignedPlayerIdentity,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        let roster = self
            .players
            .iter()
            .filter(|player| player.connected)
            .map(PlayerState::presence)
            .collect::<Vec<_>>();
        let player = PlayerId(self.next_player_id);
        self.next_player_id += 1;
        let identity_code = identity.code();
        let display_name = identity.display_name().as_str().to_owned();
        let spawn = self
            .active_planet
            .spawn_point
            .expect("start planet spawn point missing");
        let saved = self
            .storage
            .load_player(session.0)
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
                    ServerPacket::chat_broadcast(record.sender, record.content).into_routed()
                }),
        );
        if !roster.is_empty() {
            outgoing.push(ServerPacket::PlayerRoster { players: roster }.into_routed());
        }
        let joined = self
            .players
            .iter()
            .find(|state| state.player == player)
            .unwrap_or_else(|| panic!("connected player {:?} missing from player state", player))
            .presence();
        outgoing.push(ServerPacket::PlayerJoined { player: joined }.into_routed());
        outgoing.push(
            ServerPacket::EntityUpdate {
                player,
                position: player_position_wire(position),
            }
            .into_routed(),
        );
        outgoing.extend(self.creatures.iter().map(|creature| {
            ServerPacket::CreatureSpawn(self.creature_spawn_packet(creature)).into_routed()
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
            .unwrap_or_else(|| {
                panic!(
                    "disconnecting player {:?} missing from player state",
                    player
                )
            })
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
                Ok(verified) => match self.connect_verified(session, verified) {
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
                PacketOutcome::from_direct(self.handle_subscribe(session, region))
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
                ScriptSaveRequest {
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

    fn route_voice_packets(
        &mut self,
        session: SessionId,
        opus_data: Vec<u8>,
    ) -> Vec<SessionPacket> {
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
                AudioListenerState {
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
                    opus_data: opus_data.clone(),
                    position: position.clone(),
                }
                .into_routed(),
            });
        }
        packets
    }

    fn connect_verified(
        &mut self,
        session: SessionId,
        verified: VerifiedAuth,
    ) -> Result<Vec<RoutedPacket<ServerPacket>>, String> {
        self.authorize_identity(
            verified.identity.code(),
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
        Ok(self.connect(session, verified.identity))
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
        region: cosmos_net::SubscribeRegion,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        let Some(client) = self
            .clients
            .iter_mut()
            .find(|client| client.session == session)
        else {
            return vec![ServerPacket::error("unknown session").into_routed()];
        };
        client.subscribed_region = Some(region.clone());
        self.chunk_packets_for_region(&region)
            .into_iter()
            .map(|packet| ServerPacket::ChunkData(packet).into_routed())
            .collect()
    }

    fn handle_input(
        &mut self,
        session: SessionId,
        tick: Tick,
        direction: Direction,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        let player = self.player_for_session(session).player;
        let current_position = self.player_for_session(session).position;
        let mut actor = self.player_actor(current_position, direction);
        let position = match try_move_actor(&mut actor, &self.world, direction) {
            MoveOutcome::Moved(next) => {
                self.player_mut(player).position = next;
                next
            }
            MoveOutcome::Blocked(_) | MoveOutcome::Immobile => current_position,
        };
        self.prediction
            .push_input(PredictedInput { tick, direction });
        self.prediction.push_state(PredictedState {
            tick,
            player_pos: position,
        });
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
        let built = if material == self.robot_material() {
            self.spawn_robot(pos);
            false
        } else {
            let built = place_voxel_for_player(&mut self.world, &self.materials, pos, material);
            self.placed_voxels.insert(pos);
            built
        };
        if material == self.robot_material() {
            self.placed_voxels.insert(pos);
        }
        if self.machines.get_by_material(material).is_some() {
            self.machine_blocks
                .insert(pos, self.default_machine_state(material));
        }
        let mut outgoing = vec![
            ServerPacket::VoxelChange(cosmos_net::VoxelChange { pos, material }).into_routed(),
        ];
        if built {
            let unlocked = {
                let registry = self.achievements.clone();
                self.player_mut(player)
                    .achievements
                    .apply_event("build_shelter", 1, &registry)
            };
            for achievement in unlocked {
                outgoing.push(
                    ServerPacket::AchievementUnlock {
                        achievement_id: achievement.as_str().to_owned(),
                    }
                    .into_routed(),
                );
            }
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
        let Some(material) = self.remove_world_actor_or_voxel(pos) else {
            return Vec::new();
        };
        let mut outgoing = vec![
            ServerPacket::VoxelChange(cosmos_net::VoxelChange { pos, material: 0 }).into_routed(),
        ];
        let item = self
            .items
            .item_for_material(material)
            .unwrap_or_else(|| panic!("missing item for material {material}"));
        let durability = self.items[item].default_durability();
        let items = self.items.clone();
        {
            let player_state = self.player_mut(player);
            insert_stack(
                &mut player_state.inventory,
                &items,
                ItemStack {
                    item,
                    count: 1,
                    durability,
                },
            );
        }
        if let Some(event) = gather_event_for_material(&self.materials, material) {
            let unlocked = {
                let registry = self.achievements.clone();
                self.player_mut(player)
                    .achievements
                    .apply_event(event, 1, &registry)
            };
            for achievement in unlocked {
                outgoing.push(
                    ServerPacket::AchievementUnlock {
                        achievement_id: achievement.as_str().to_owned(),
                    }
                    .into_routed(),
                );
            }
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

    fn handle_script_save(
        &mut self,
        session: SessionId,
        request: ScriptSaveRequest,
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
                wasm_bytes: wasm_bytes.clone(),
            },
        );
        match self.script_runtime.validate_and_upsert_with_cache(
            &self.script_validator,
            processor,
            None,
        ) {
            Ok(_) => {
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
                outgoing.extend(self.apply_script_event(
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
                    error: format!("no saved processor script at {:?}", pos),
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
                text: format!("processor at {:?} running", pos),
            }
            .into_routed(),
        ];
        outgoing.extend(self.apply_script_event(player, "run_script", 1));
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
                    error: format!("no saved processor script at {:?}", pos),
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
                text: format!("processor at {:?} paused", pos),
            }
            .into_routed(),
        ]
    }

    fn handle_chat_send(&mut self, session: SessionId, content: String) -> PacketOutcome {
        if content.trim_start().starts_with('/') {
            return self.handle_admin_chat_command(session, &content);
        }
        let sender = self.player_for_session(session).display_name.clone();
        let timestamp_millis = self.tick.0 * self.config.tick_millis();
        self.storage
            .append_chat(
                timestamp_millis,
                &cosmos_storage::ChatRecord {
                    timestamp_millis,
                    sender: sender.clone(),
                    content: content.clone(),
                },
            )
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
            AdminCommand::Time { ticks } => self.command_time(ticks),
            AdminCommand::Weather { weather } => self.command_weather(weather),
            AdminCommand::Invite { issued_for } => self.command_invite(&issued_for),
            AdminCommand::Backup => self.command_backup(),
            AdminCommand::WhitelistAdd { identity_code } => {
                self.command_whitelist_add(identity_code)
            }
            AdminCommand::WhitelistRemove { identity_code } => {
                self.command_whitelist_remove(identity_code)
            }
        }
    }

    fn player_is_admin(&self, session: SessionId) -> bool {
        self.config
            .access
            .admins
            .contains(&self.player_for_session(session).identity_code)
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

    fn command_kick(&mut self, player_name: &str) -> Result<PacketOutcome, String> {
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
        let (display_name, identity_code) = {
            let target = self.find_player_by_name(player_name)?;
            (target.display_name.clone(), target.identity_code)
        };
        self.config.access.banned.insert(identity_code);
        self.file_config.access = self.config.access.clone();
        self.persist_config_file()
            .map_err(|error| error.to_string())?;
        let mut outcome = self.command_kick(player_name)?;
        outcome.direct.insert(
            0,
            Self::player_summary_packet(format!("banned {} ({})", display_name, identity_code)),
        );
        Ok(outcome)
    }

    fn command_unban(&mut self, target: &UnbanTarget) -> Result<PacketOutcome, String> {
        let (identity_code, label) = target.resolve(self)?;
        self.config.access.banned.remove(&identity_code);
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
            Self::player_summary_packet(format!(
                "gave {}x {} to {}",
                count, item_name, display_name
            )),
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

    fn command_time(&mut self, ticks: u64) -> Result<PacketOutcome, String> {
        self.tick = Tick(ticks);
        Ok(PacketOutcome::from_direct(vec![
            Self::player_summary_packet(format!("set world time to {ticks}")),
        ]))
    }

    fn command_weather(&mut self, weather: ServerWeatherKind) -> Result<PacketOutcome, String> {
        self.weather = weather;
        Ok(PacketOutcome::from_direct(vec![
            Self::player_summary_packet(format!("set weather to {}", weather.as_str())),
        ]))
    }

    fn command_backup(&mut self) -> Result<PacketOutcome, String> {
        self.persist_dirty_chunks();
        self.persist_machines();
        self.persist_creatures();
        self.persist_players();
        self.persist_placed_voxels();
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
        identity_code: IdentityCode,
    ) -> Result<PacketOutcome, String> {
        self.config.access.allowed.insert(identity_code);
        self.file_config.access = self.config.access.clone();
        self.persist_config_file()
            .map_err(|error| error.to_string())?;
        Ok(PacketOutcome::from_direct(vec![
            Self::player_summary_packet(format!("whitelist added {identity_code}")),
        ]))
    }

    fn command_whitelist_remove(
        &mut self,
        identity_code: IdentityCode,
    ) -> Result<PacketOutcome, String> {
        self.config.access.allowed.remove(&identity_code);
        self.file_config.access = self.config.access.clone();
        self.persist_config_file()
            .map_err(|error| error.to_string())?;
        Ok(PacketOutcome::from_direct(vec![
            Self::player_summary_packet(format!("whitelist removed {identity_code}")),
        ]))
    }

    fn create_backup_file(&self) -> anyhow::Result<PathBuf> {
        let backup_dir = self
            .storage_path
            .parent()
            .unwrap_or_else(|| panic!("storage path must have parent: {:?}", self.storage_path))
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
        let _ = self.world.set_voxel_lazy(
            spawn,
            Voxel {
                material: 7,
                temperature: 333,
                ..Voxel::VACUUM
            },
        );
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
        let Some(record) = self
            .storage
            .load_chunk(cosmos_storage::chunk_coord_key(coord))
            .expect("load persisted chunk")
        else {
            return;
        };
        let packet = ChunkDataPacket {
            coord: record.coord,
            compressed_bytes: record.compressed_chunk,
        };
        let chunk = packet.decode_chunk().expect("decode persisted chunk");
        self.world.voxels_mut().insert_chunk(chunk);
    }

    fn persist_dirty_chunks(&mut self) {
        let dirty = self.world.voxels().dirty_chunks().collect::<Vec<_>>();
        let records = dirty
            .iter()
            .map(|&coord| {
                let chunk = self
                    .world
                    .voxels()
                    .get_chunk(coord)
                    .expect("dirty chunk must exist for persistence");
                let packet = ChunkDataPacket::encode_chunk(chunk).expect("encode dirty chunk");
                ChunkRecord {
                    coord,
                    compressed_chunk: packet.compressed_bytes,
                }
            })
            .collect::<Vec<_>>();
        let batch = records
            .into_iter()
            .map(|record| cosmos_storage::DirtyChunk { record })
            .collect::<Vec<_>>();
        self.storage
            .write_chunk_batch(&batch)
            .expect("persist dirty chunks");
        self.world.voxels_mut().clear_dirty();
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
                needs: CreatureNeedsRecord {
                    hunger_milli: 0,
                    thirst_milli: 0,
                    fear_milli: 0,
                    fatigue_milli: 0,
                },
                patrol_index: 0,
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

    fn snapshot_placed_voxels(&self) -> Vec<WorldPos> {
        let mut positions = self.placed_voxels.iter().copied().collect::<Vec<_>>();
        positions.sort_unstable_by_key(|pos| (pos.x, pos.y, pos.z));
        positions
    }

    fn persist_placed_voxels(&self) {
        self.storage
            .replace_placed_voxels(&self.snapshot_placed_voxels())
            .expect("persist placed voxel snapshot");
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
                state.session.0,
                &PlayerRecord {
                    position: state.position,
                    inventory: state.inventory.clone(),
                    selected_slot: 0,
                    stats: PlayerStatsRecord {
                        health: 100,
                        hunger: 100,
                        oxygen: 100,
                        body_temperature: 100,
                        radiation: 0,
                    },
                    body: PlayerBodyRecord::uniform(PlayerBodyPartRecord::new(100, 0)),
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
            || self.placed_voxels.contains(&pos)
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
            let replaced = self.world.set_voxel_lazy(
                record.pose.position,
                Voxel {
                    material: record.material,
                    temperature: 293,
                    ..Voxel::VACUUM
                },
            );
            // A creature's display voxel lives in the chunk as well as in the
            // creature record, so a restored chunk already carries it. Landing
            // on that same material is the round trip working; landing on
            // anything else means the creature is inside a block.
            assert!(
                replaced.material == 0 || replaced.material == record.material,
                "restoring creature at {:?} replaced non-empty voxel {}",
                record.pose.position,
                replaced.material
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
                variation: record.variation,
            });
        }
        true
    }

    fn chunk_packets_for_region(
        &mut self,
        region: &cosmos_net::SubscribeRegion,
    ) -> Vec<ChunkDataPacket> {
        let mut packets = Vec::new();
        for coord in chunk_coords_in_radius(region.center, region.radius) {
            let chunk = self
                .world
                .ensure_chunk(coord)
                .expect("subscribe region must map to a generated chunk");
            packets.push(ChunkDataPacket::encode_chunk(chunk).expect("encode subscribed chunk"));
        }
        packets.sort_by_key(|packet| manhattan_distance(packet.coord, region.center));
        packets
    }

    fn player_for_session(&self, session: SessionId) -> &PlayerState {
        let player = self
            .clients
            .iter()
            .find(|client| client.session == session)
            .expect("connected session missing client")
            .player;
        self.players
            .iter()
            .find(|state| state.player == player)
            .expect("connected client missing player state")
    }

    fn player(&self, player: PlayerId) -> &PlayerState {
        self.players
            .iter()
            .find(|state| state.player == player)
            .expect("player state missing")
    }

    fn player_mut(&mut self, player: PlayerId) -> &mut PlayerState {
        self.players
            .iter_mut()
            .find(|state| state.player == player)
            .expect("player state missing")
    }

    fn player_actor(&self, position: WorldPos, facing: Direction) -> ServerPlayerActor {
        ServerPlayerActor {
            pose: ActorPose {
                position,
                facing,
                eye_height: 1.6,
            },
            profile: player_profile(),
        }
    }

    fn voice_medium_at(&mut self, position: WorldPos) -> AcousticMedium {
        let water = self
            .materials
            .id_of("water")
            .expect("materials.toml must define water");
        let voxel = self.world.get_voxel_lazy(position);
        if voxel.material == water {
            return AcousticMedium::Underwater;
        }
        if voxel.pressure == 0 {
            return AcousticMedium::Vacuum;
        }

        let density =
            (f32::from(voxel.pressure) / STANDARD_ATMOSPHERE_PRESSURE_KPA).clamp(0.0, 1.0);
        if density < THIN_ATMOSPHERE_DENSITY_CUTOFF {
            AcousticMedium::ThinAtmosphere {
                density,
                sound_speed: STANDARD_AIR_SOUND_SPEED_MPS,
            }
        } else {
            AcousticMedium::Atmosphere {
                sound_speed: STANDARD_AIR_SOUND_SPEED_MPS,
            }
        }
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
                input_buffer: Default::default(),
                output_buffer: Default::default(),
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
        let replaced = self.world.set_voxel_lazy(
            pos,
            Voxel {
                material,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
        assert!(
            replaced.material == 0,
            "server robot spawn at {pos:?} replaced non-empty voxel {}",
            replaced.material
        );
        self.placed_voxels.insert(pos);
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

    fn remove_world_actor_or_voxel(&mut self, pos: WorldPos) -> Option<MaterialId> {
        if let Some(index) = self.robot_at(pos) {
            let robot = self.robots.remove(index);
            let _ = self
                .world
                .set_voxel_lazy(robot.pose.position, Voxel::VACUUM);
            self.placed_voxels.remove(&robot.pose.position);
            return Some(robot.material);
        }
        let removed = remove_voxel_for_player(&mut self.world, pos);
        if removed.is_some() {
            self.placed_voxels.remove(&pos);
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
            let packet = ChunkDataPacket {
                coord: record.coord,
                compressed_bytes: record.compressed_chunk,
            };
            let chunk = packet.decode_chunk().unwrap_or_else(|error| {
                panic!("decode persisted chunk {:?}: {error}", record.coord)
            });
            self.world.voxels_mut().insert_chunk(chunk);
        }
        self.world.voxels_mut().clear_dirty();
    }

    fn restore_placed_voxels(&mut self) {
        self.placed_voxels = self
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
                .validate_and_upsert_with_cache(
                    &self.script_validator,
                    processor,
                    record.compiled_cache.as_deref(),
                )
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
                    .map(|page| (page.addr, page.data.clone()))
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
            compiled_cache: self
                .script_runtime
                .serialize_compiled_module(processor.id)
                .expect("serialize processor compiled cache"),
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
                addr: *addr,
                data: data.clone(),
            })
            .collect::<Vec<_>>();
        pages.sort_by_key(|page| page.addr);
        pages
    }

    fn apply_script_event(
        &mut self,
        player: PlayerId,
        event: &str,
        count: u64,
    ) -> Vec<RoutedPacket<ServerPacket>> {
        let unlocked = {
            let registry = self.achievements.clone();
            self.player_mut(player)
                .achievements
                .apply_event(event, count, &registry)
        };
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
        let anchor = self.ground_anchor(spawn);
        let mut species = Vec::new();
        for biome_name in &self.active_planet.biome_table {
            let biome = self
                .world
                .biomes()
                .get_by_name(biome_name)
                .unwrap_or_else(|| panic!("active planet references missing biome {biome_name}"));
            for creature in &biome.creature_species {
                if !species.contains(creature) {
                    species.push(creature.clone());
                }
            }
        }
        for species_name in species {
            let def = self.creature_def(&species_name);
            if !spawn_allows_planet_type_runtime(
                &def.spawn_conditions,
                self.active_planet.planet_kind.tag(),
            ) {
                continue;
            }
            if let Some(pos) = self.find_spawn_position(&def, anchor) {
                let _ = self.spawn_creature(&def, pos);
            }
        }
    }

    /// The first free voxel above the ground in `column`.
    ///
    /// A planet's declared spawn point is a fixed altitude while the terrain
    /// under it rides the noise, so the two can be tens of voxels apart. The
    /// creature search that uses this anchor only looks a voxel or two up and
    /// down, so anchoring it to the spawn point meant fauna simply failed to
    /// spawn whenever the surface was not almost exactly there.
    fn ground_anchor(&mut self, column: WorldPos) -> WorldPos {
        let reach = self.active_planet.noise_params.amplitude.ceil() as i64 + 8;
        for offset in (-reach..=reach).rev() {
            let probe = WorldPos {
                y: column.y + offset,
                ..column
            };
            if self.world.get_voxel_lazy(probe).material != 0 {
                return WorldPos {
                    y: probe.y + 1,
                    ..column
                };
            }
        }
        column
    }

    fn creature_def(&self, species_name: &str) -> CreatureDef {
        self.world
            .creatures()
            .get_by_name(species_name)
            .unwrap_or_else(|| panic!("missing creature species {species_name}"))
            .clone()
    }

    fn find_spawn_position(&mut self, def: &CreatureDef, anchor: WorldPos) -> Option<WorldPos> {
        for radius in 2_i64..=8 {
            for dz in -radius..=radius {
                for dx in -radius..=radius {
                    for dy in -1_i64..=2 {
                        let pos = WorldPos {
                            x: anchor.x + dx,
                            y: anchor.y + dy,
                            z: anchor.z + dz,
                        };
                        let voxel = self.world.get_voxel_lazy(pos);
                        let below = self.world.get_voxel_lazy(WorldPos {
                            x: pos.x,
                            y: pos.y - 1,
                            z: pos.z,
                        });
                        let head = self.world.get_voxel_lazy(WorldPos {
                            x: pos.x,
                            y: pos.y + 1,
                            z: pos.z,
                        });
                        let fits = match def.locomotion {
                            cosmos_core::creature::LocomotionType::Walking { .. }
                            | cosmos_core::creature::LocomotionType::Climbing { .. } => {
                                voxel.material == 0 && head.material == 0 && below.material != 0
                            }
                            cosmos_core::creature::LocomotionType::Flying { .. } => {
                                voxel.material == 0 && below.material == 0
                            }
                            cosmos_core::creature::LocomotionType::Burrowing { .. } => {
                                voxel.material != 0
                            }
                            cosmos_core::creature::LocomotionType::Aquatic { .. } => {
                                voxel.material == self.active_planet.sea_material
                            }
                        };
                        if fits {
                            return Some(pos);
                        }
                    }
                }
            }
        }
        None
    }

    fn spawn_creature(&mut self, def: &CreatureDef, pos: WorldPos) -> ServerCreatureState {
        let material = creature_display_material_runtime(def, self.active_planet.surface_material);
        let replaced = self.world.set_voxel_lazy(
            pos,
            Voxel {
                material,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
        assert!(
            replaced.material == 0,
            "server creature spawn at {pos:?} replaced non-empty voxel {}",
            replaced.material
        );
        let creature = ServerCreatureState {
            id: self.next_creature_id,
            species_name: def.name.clone(),
            pose: ActorPose {
                position: pos,
                facing: Direction::PosZ,
                eye_height: 1.0,
            },
            profile: ActorProfile {
                movement: MovementProfile {
                    speed: def.stats.speed,
                    can_translate: true,
                    can_step_over_solids: true,
                },
                sensors: SensorProfile {
                    sight_range: def.senses.sight_range,
                    interaction_range: 2.5,
                },
            },
            material,
            home: pos,
            health: def.stats.max_health,
            variation: def.body_plan.variation,
        };
        self.creatures.push(creature.clone());
        self.next_creature_id += 1;
        creature
    }

    fn creature_spawn_packet(&self, creature: &ServerCreatureState) -> cosmos_net::CreatureSpawn {
        cosmos_net::CreatureSpawn {
            creature_id: creature.id,
            species_name: creature.species_name.clone(),
            pose: creature.pose,
            material: creature.material,
            variation: creature.variation,
            health: creature.health,
        }
    }

    fn creature_update_packet(&self, creature: &ServerCreatureState) -> cosmos_net::CreatureUpdate {
        let home_distance = (creature.pose.position.x - creature.home.x).abs()
            + (creature.pose.position.y - creature.home.y).abs()
            + (creature.pose.position.z - creature.home.z).abs();
        cosmos_net::CreatureUpdate {
            creature_id: creature.id,
            pose: creature.pose,
            health: creature.health,
            hunger: (home_distance as f32 / 16.0).clamp(0.0, 1.0),
            fear: 0.0,
            fatigue: 0.0,
        }
    }

    fn creature_death_packet(
        &self,
        creature: &ServerCreatureState,
        def: &CreatureDef,
    ) -> cosmos_net::CreatureDeath {
        cosmos_net::CreatureDeath {
            creature_id: creature.id,
            pose: creature.pose,
            drops: def.drops.clone(),
        }
    }

    fn remove_creature_by_id(&mut self, id: u64) -> Option<ServerCreatureState> {
        let index = self
            .creatures
            .iter()
            .position(|creature| creature.id == id)?;
        let creature = self.creatures.remove(index);
        let _ = self
            .world
            .set_voxel_lazy(creature.pose.position, Voxel::VACUUM);
        Some(creature)
    }

    fn clear_creature_target_references(&mut self, creature_id: u64) {
        self.processor_targets
            .retain(|_, target| *target != creature_id);
    }

    fn sample_script_context(&mut self, pos: WorldPos) -> ScriptTickContext {
        let facing = self
            .machine_blocks
            .get(&pos)
            .map(|machine| machine.facing)
            .unwrap_or(Direction::PosZ);
        let creature_samples = self
            .creatures
            .iter()
            .map(|creature| {
                let def = self.creature_def(&creature.species_name);
                let max_health = def.stats.max_health;
                let hostile = behavior_tree_can_attack(
                    self.world
                        .behaviors()
                        .get(&def.behavior)
                        .unwrap_or_else(|| panic!("missing behavior tree {}", def.behavior)),
                );
                CreatureSensorSample {
                    id: creature.id,
                    species_name: creature.species_name.clone(),
                    pos: creature.pose.position,
                    health_percent: ((creature.health / max_health) * 100.0).round() as i32,
                    hostile,
                }
            })
            .collect();
        let mut sensed_voxels = FxHashMap::default();
        let mut signal_values = FxHashMap::default();
        let mut machine_status_codes = FxHashMap::default();
        let mut machine_recipe_names = FxHashMap::default();
        let mut machine_progress_milli = FxHashMap::default();
        let mut power_supply_milliwatts = FxHashMap::default();
        let mut power_demand_milliwatts = FxHashMap::default();
        let mut power_satisfaction_levels_milli = FxHashMap::default();
        let mut soil_moisture = FxHashMap::default();
        let mut soil_nutrient = FxHashMap::default();
        let mut crop_stage = FxHashMap::default();
        let mut crop_harvestable = FxHashMap::default();
        let mut container_items = FxHashMap::default();
        let mut container_capacities = FxHashMap::default();
        let mut belt_speeds = FxHashMap::default();
        let mut mechanical_samples = FxHashMap::default();
        for dz in -cosmos_script::SCRIPT_SENSOR_RANGE..=cosmos_script::SCRIPT_SENSOR_RANGE {
            for dy in -cosmos_script::SCRIPT_SENSOR_RANGE..=cosmos_script::SCRIPT_SENSOR_RANGE {
                for dx in -cosmos_script::SCRIPT_SENSOR_RANGE..=cosmos_script::SCRIPT_SENSOR_RANGE {
                    let offset = CellOffset::new(dx, dy, dz);
                    let absolute = offset_world_pos(pos, offset);
                    let (coord, local) = absolute.to_chunk_and_local();
                    sensed_voxels.insert(offset, self.world.get_voxel_lazy(absolute).material);
                    if let Some(signal) = self.signal_state.voxels.get(&absolute) {
                        signal_values.insert(
                            SignalSampleKey {
                                offset,
                                channel: signal.channel,
                            },
                            signal.strength,
                        );
                    }
                    if let Some(machine) = self.machine_blocks.get(&absolute) {
                        machine_status_codes.insert(offset, machine.state.status().code());
                        machine_recipe_names.insert(
                            offset,
                            machine
                                .state
                                .recipe_name(&self.recipes)
                                .unwrap_or_default()
                                .to_owned(),
                        );
                        machine_progress_milli.insert(
                            offset,
                            (machine.state.progress_fraction(&self.recipes) * 1000.0)
                                .round()
                                .clamp(0.0, 1000.0) as u16,
                        );
                        let demand_milli = machine_power_demand_milliwatts(
                            self.machines.get_by_material(machine.material),
                        );
                        let satisfaction_milli = power_satisfaction_milli(machine.state.powered);
                        power_supply_milliwatts
                            .insert(offset, demand_milli * i32::from(satisfaction_milli) / 1000);
                        power_demand_milliwatts.insert(offset, demand_milli);
                        power_satisfaction_levels_milli.insert(offset, satisfaction_milli);
                    }
                    if let Some(chunk_agri) = self.agriculture.get(&coord) {
                        if let Some(soil) = chunk_agri.soils.get(&local) {
                            soil_moisture.insert(offset, soil.moisture);
                            soil_nutrient.insert(offset, soil.nutrient);
                        }
                        if let Some(crop) = chunk_agri.crops.get(&local) {
                            crop_stage.insert(offset, crop.stage);
                            crop_harvestable.insert(offset, crop.harvestable);
                        }
                    }
                    if let Some(logistics) = self.logistics_blocks.get(&absolute) {
                        if let Some(items) = logistics.container_material_items(&self.items) {
                            container_items.insert(
                                offset,
                                items
                                    .into_iter()
                                    .map(|(material, count)| ContainerItemSample {
                                        material,
                                        count,
                                    })
                                    .collect(),
                            );
                            container_capacities.insert(
                                offset,
                                logistics
                                    .container_capacity()
                                    .expect("container items require container capacity"),
                            );
                        }
                        if let Some(speed) = logistics.belt_speed() {
                            belt_speeds.insert(offset, speed);
                        }
                    }
                    if let Some(mechanical) = self.mechanical_blocks.get(&absolute) {
                        let kind = match &mechanical.kind {
                            MechanicalKind::Piston { .. } => MechanicalSampleKind::Piston,
                            MechanicalKind::Motor { .. } => MechanicalSampleKind::Motor,
                            MechanicalKind::Hinge { .. } => MechanicalSampleKind::Hinge,
                            MechanicalKind::Rotator => MechanicalSampleKind::Rotator,
                        };
                        mechanical_samples.insert(
                            offset,
                            MechanicalSample {
                                kind,
                                current_value: mechanical.current_value,
                                target_value: mechanical.target_value,
                            },
                        );
                    }
                }
            }
        }
        ScriptTickContext {
            tick: self.tick.0,
            sensor_distance: sensor_distance_ahead(
                pos,
                facing,
                cosmos_script::SCRIPT_SENSOR_RANGE,
                |target| self.world.get_voxel_lazy(target).material,
            ),
            soil_moisture,
            soil_nutrient,
            crop_stage,
            crop_harvestable,
            container_items,
            container_capacities,
            belt_speeds,
            mechanical_samples,
            thruster_sample: self.processor_thrusters.get(&pos).copied(),
            orbit_sample: self.processor_orbits.get(&pos).copied(),
            processor_temperature_kelvin: i32::from(self.world.get_voxel_lazy(pos).temperature),
            creature_samples,
            sensed_voxels,
            signal_values,
            machine_status_codes,
            machine_recipe_names,
            machine_progress_milli,
            power_supply_milliwatts,
            power_demand_milliwatts,
            power_satisfaction_milli: power_satisfaction_levels_milli,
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
                ScriptTickResult::Output(output) | ScriptTickResult::Pending(output) => {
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
                    self.persist_processor_state(trap.processor, false);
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

    fn apply_script_output(
        &mut self,
        outgoing: &mut Vec<RoutedPacket<ServerPacket>>,
        output: cosmos_script::ScriptTickOutput,
    ) -> Result<(), (WorldPos, String)> {
        for effect in output.effects {
            match effect {
                ScriptEffect::Print(text) => {
                    outgoing.push(
                        ServerPacket::ScriptOutput {
                            pos: output.pos,
                            text,
                        }
                        .into_routed(),
                    );
                }
                ScriptEffect::RadioSend { channel, data } => {
                    for queues in self.processor_radios.values_mut() {
                        queues
                            .entry(channel)
                            .or_insert_with(VecDeque::new)
                            .push_back(data.clone());
                    }
                }
                ScriptEffect::RadioConsume { channel } => {
                    let Some(queues) = self.processor_radios.get_mut(&output.pos) else {
                        return Err((
                            output.pos,
                            format!(
                                "script radio consume missing processor queues at {:?}",
                                output.pos
                            ),
                        ));
                    };
                    let Some(queue) = queues.get_mut(&channel) else {
                        return Err((
                            output.pos,
                            format!(
                                "script radio consume missing channel {} at {:?}",
                                channel, output.pos
                            ),
                        ));
                    };
                    let Some(_) = queue.pop_front() else {
                        return Err((
                            output.pos,
                            format!(
                                "script radio consume found empty channel {} at {:?}",
                                channel, output.pos
                            ),
                        ));
                    };
                }
                ScriptEffect::DiskWrite { addr, data } => {
                    self.processor_disks
                        .entry(output.pos)
                        .or_default()
                        .insert(addr, data);
                }
                ScriptEffect::PlaceVoxel { offset, material } => {
                    if self.materials.get(material).is_none() {
                        return Err((
                            output.pos,
                            format!("script placed unknown material {}", material),
                        ));
                    }
                    let target = offset_world_pos(output.pos, offset);
                    if self.world.get_voxel_lazy(target).material != 0 {
                        return Err((
                            output.pos,
                            format!("script place target {:?} is occupied", target),
                        ));
                    }
                    if material == self.robot_material() {
                        self.spawn_robot(target);
                    } else {
                        let _ = place_voxel_for_player(
                            &mut self.world,
                            &self.materials,
                            target,
                            material,
                        );
                        self.placed_voxels.insert(target);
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
                }
                ScriptEffect::RemoveVoxel { offset } => {
                    let target = offset_world_pos(output.pos, offset);
                    let Some(_) = self.remove_world_actor_or_voxel(target) else {
                        return Err((
                            output.pos,
                            format!("script remove target {:?} is empty", target),
                        ));
                    };
                    outgoing.push(
                        ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                            pos: target,
                            material: 0,
                        })
                        .into_routed(),
                    );
                }
                ScriptEffect::MoveRobot { target } => {
                    self.move_robot_for_script(output.processor, output.pos, target, outgoing)
                        .map_err(|error| (output.pos, error))?;
                }
                ScriptEffect::TargetCreature { id } => {
                    if self.creatures.iter().all(|creature| creature.id != id) {
                        return Err((
                            output.pos,
                            format!("script target creature {id} is missing"),
                        ));
                    }
                    self.processor_targets.insert(output.processor, id);
                }
                ScriptEffect::FireWeapon => {
                    let Some(target_id) = self.processor_targets.get(&output.processor).copied()
                    else {
                        return Err((output.pos, "script weapon has no selected creature".into()));
                    };
                    let Some(target_pos) = self
                        .creatures
                        .iter()
                        .find(|creature| creature.id == target_id)
                        .map(|creature| creature.pose.position)
                    else {
                        return Err((
                            output.pos,
                            format!("script weapon target creature {target_id} is missing"),
                        ));
                    };
                    let dx = target_pos.x - output.pos.x;
                    let dy = target_pos.y - output.pos.y;
                    let dz = target_pos.z - output.pos.z;
                    let max_distance_sq =
                        i128::from(SCRIPT_ACTION_RANGE) * i128::from(SCRIPT_ACTION_RANGE);
                    let distance_sq = i128::from(dx) * i128::from(dx)
                        + i128::from(dy) * i128::from(dy)
                        + i128::from(dz) * i128::from(dz);
                    if distance_sq > max_distance_sq {
                        return Err((
                            output.pos,
                            format!(
                                "script weapon target creature {target_id} is out of range from {:?}",
                                output.pos
                            ),
                        ));
                    }
                    let Some(creature) = self.remove_creature_by_id(target_id) else {
                        return Err((
                            output.pos,
                            format!("script weapon target creature {target_id} is missing"),
                        ));
                    };
                    let def = self.creature_def(&creature.species_name).clone();
                    self.clear_creature_target_references(target_id);
                    outgoing.push(
                        ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                            pos: creature.pose.position,
                            material: 0,
                        })
                        .into_routed(),
                    );
                    outgoing.push(
                        ServerPacket::CreatureDeath(self.creature_death_packet(&creature, &def))
                            .into_routed(),
                    );
                }
                ScriptEffect::SetMachineRecipe {
                    offset,
                    recipe_name,
                } => {
                    let target = offset_world_pos(output.pos, offset);
                    let Some(machine) = self.machine_blocks.get_mut(&target) else {
                        return Err((
                            output.pos,
                            format!("script machine set_recipe target {:?} is missing", target),
                        ));
                    };
                    let Some((recipe_id, _)) =
                        self.recipes.iter().enumerate().find(|(_, recipe)| {
                            recipe.name.as_ref() == recipe_name
                                && recipe.machine_material == machine.material
                        })
                    else {
                        return Err((
                            output.pos,
                            format!(
                                "script machine set_recipe unknown recipe {} for material {}",
                                recipe_name, machine.material
                            ),
                        ));
                    };
                    let recipe_id = u16::try_from(recipe_id)
                        .expect("recipe registry index must fit within u16");
                    machine.state.set_recipe(Some(recipe_id));
                }
                ScriptEffect::AgricultureHarvest { offset } => {
                    let target = offset_world_pos(output.pos, offset);
                    harvest_crop(
                        self.world.voxels_mut(),
                        &mut self.agriculture,
                        &self.crops,
                        target,
                    )
                    .map_err(|error| {
                        (
                            output.pos,
                            format!("script agri.harvest target {:?} failed: {}", target, error),
                        )
                    })?;
                    self.placed_voxels.remove(&target);
                }
                ScriptEffect::AgriculturePlant {
                    offset,
                    seed_material,
                } => {
                    let target = offset_world_pos(output.pos, offset);
                    plant_crop(
                        self.world.voxels_mut(),
                        &mut self.agriculture,
                        &self.crops,
                        target,
                        seed_material,
                    )
                    .map_err(|error| {
                        (
                            output.pos,
                            format!("script agri.plant target {:?} failed: {}", target, error),
                        )
                    })?;
                    self.placed_voxels.insert(target);
                }
                ScriptEffect::AgricultureFertilize { offset } => {
                    let target = offset_world_pos(output.pos, offset);
                    fertilize_crop(&mut self.agriculture, target).map_err(|error| {
                        (
                            output.pos,
                            format!(
                                "script agri.fertilize target {:?} failed: {}",
                                target, error
                            ),
                        )
                    })?;
                }
                ScriptEffect::SetMotorSpeed { offset, rpm } => {
                    let target = offset_world_pos(output.pos, offset);
                    set_motor_speed(&mut self.mechanical_blocks, target, rpm).map_err(|error| {
                        (
                            output.pos,
                            format!(
                                "script motor.set_speed target {:?} failed: {}",
                                target, error
                            ),
                        )
                    })?;
                }
                ScriptEffect::SetPistonTarget { offset, position } => {
                    let target = offset_world_pos(output.pos, offset);
                    set_piston_target(&mut self.mechanical_blocks, target, position).map_err(
                        |error| {
                            (
                                output.pos,
                                format!(
                                    "script piston.set_target target {:?} failed: {}",
                                    target, error
                                ),
                            )
                        },
                    )?;
                }
                ScriptEffect::SetThrusterPower { power } => {
                    let Some(thruster) = self.processor_thrusters.get_mut(&output.pos) else {
                        return Err((
                            output.pos,
                            format!(
                                "script thruster.set_power processor {:?} is missing thruster state",
                                output.pos
                            ),
                        ));
                    };
                    thruster.target_power = power;
                }
                ScriptEffect::ContainerInsert {
                    offset,
                    material,
                    count,
                } => {
                    let target = offset_world_pos(output.pos, offset);
                    let Some(logistics) = self.logistics_blocks.get_mut(&target) else {
                        return Err((
                            output.pos,
                            format!("script container insert target {:?} is missing", target),
                        ));
                    };
                    let Some(item) = self.items.item_for_material(material) else {
                        return Err((
                            output.pos,
                            format!(
                                "script container insert material {} has no backing item",
                                material
                            ),
                        ));
                    };
                    if !logistics.container_insert(ItemStack {
                        item,
                        count,
                        durability: None,
                    }) {
                        return Err((
                            output.pos,
                            format!("script container insert target {:?} is full", target),
                        ));
                    }
                }
                ScriptEffect::ContainerExtract {
                    offset,
                    material,
                    count,
                } => {
                    let target = offset_world_pos(output.pos, offset);
                    let Some(logistics) = self.logistics_blocks.get_mut(&target) else {
                        return Err((
                            output.pos,
                            format!("script container extract target {:?} is missing", target),
                        ));
                    };
                    let Some(item) = self.items.item_for_material(material) else {
                        return Err((
                            output.pos,
                            format!(
                                "script container extract material {} has no backing item",
                                material
                            ),
                        ));
                    };
                    let extracted = logistics.container_extract(item, count);
                    if extracted != count {
                        return Err((
                            output.pos,
                            format!(
                                "script container extract target {:?} expected {} but removed {}",
                                target, count, extracted
                            ),
                        ));
                    }
                }
                ScriptEffect::SorterSetFilter { offset, material } => {
                    let target = offset_world_pos(output.pos, offset);
                    let Some(logistics) = self.logistics_blocks.get_mut(&target) else {
                        return Err((
                            output.pos,
                            format!("script sorter set_filter target {:?} is missing", target),
                        ));
                    };
                    logistics.set_sorter_filter(Some(material));
                }
                ScriptEffect::SignalWrite {
                    offset,
                    value,
                    channel,
                } => {
                    let target = offset_world_pos(output.pos, offset);
                    self.signal_state.voxels.insert(
                        target,
                        SignalVoxelState {
                            channel,
                            strength: value,
                        },
                    );
                }
            }
        }
        Ok(())
    }

    fn move_robot_for_script(
        &mut self,
        processor_id: ProcessorId,
        processor_pos: WorldPos,
        target: CellOffset,
        outgoing: &mut Vec<RoutedPacket<ServerPacket>>,
    ) -> Result<(), String> {
        let Some((index, _)) = self.robots.iter().enumerate().min_by_key(|(_, robot)| {
            (robot.pose.position.x - processor_pos.x).abs()
                + (robot.pose.position.y - processor_pos.y).abs()
                + (robot.pose.position.z - processor_pos.z).abs()
        }) else {
            return Err("processor has no robot to control".into());
        };
        let mut robot = self.robots[index].clone();
        let origin = robot.pose.position;
        let target_pos = offset_world_pos(processor_pos, target);
        let Some(next) = candidate_directions(origin, target_pos)
            .into_iter()
            .find_map(
                |direction| match try_move_actor(&mut robot, &self.world, direction) {
                    MoveOutcome::Moved(next) => Some(next),
                    MoveOutcome::Blocked(_) | MoveOutcome::Immobile => None,
                },
            )
        else {
            return Err(format!(
                "robot at {:?} could not move toward {:?}",
                origin, target_pos
            ));
        };
        let _ = self.world.set_voxel_lazy(origin, Voxel::VACUUM);
        let _ = self.world.set_voxel_lazy(
            next,
            Voxel {
                material: robot.material,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
        self.placed_voxels.remove(&origin);
        self.placed_voxels.insert(next);
        robot.traveled_voxels += 1;
        self.robots[index] = robot.clone();
        outgoing.push(
            ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                pos: origin,
                material: 0,
            })
            .into_routed(),
        );
        outgoing.push(
            ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                pos: next,
                material: robot.material,
            })
            .into_routed(),
        );
        if let Some(owner) = self.script_owners.get(&processor_id).copied() {
            outgoing.extend(self.apply_script_event(owner, "robot_move_voxel", 1));
        }
        Ok(())
    }

    fn tick_once(&mut self) -> Vec<RoutedPacket<ServerPacket>> {
        self.tick = Tick(self.tick.0 + 1);
        let mut outgoing = self.maintain_creature_population();
        outgoing.extend(self.tick_creatures());
        outgoing.extend(self.tick_scripts());
        self.tick_agriculture();
        for machine in self.machine_blocks.values_mut() {
            let _ = machine.state.tick(&self.recipes, &self.items);
        }
        if self.tick.0.is_multiple_of(DIRTY_FLUSH_INTERVAL_TICKS) {
            self.persist_dirty_chunks();
            self.persist_machines();
            self.persist_creatures();
            self.persist_players();
            self.persist_placed_voxels();
        }
        outgoing
    }

    fn tick_agriculture(&mut self) {
        let active = self.agriculture.keys().copied().collect::<Vec<_>>();
        if active.is_empty() {
            return;
        }
        let _ = step_agriculture(
            self.world.voxels_mut(),
            &mut self.agriculture,
            &active,
            &self.crops,
            &self.materials,
            AgricultureConfig::default(),
        );
    }

    fn maintain_creature_population(&mut self) -> Vec<RoutedPacket<ServerPacket>> {
        if !self.tick.0.is_multiple_of(CREATURE_RESPAWN_INTERVAL_TICKS) {
            return Vec::new();
        }
        let anchor = self
            .players
            .iter()
            .find(|player| player.connected)
            .map(|player| player.position)
            .unwrap_or_else(|| {
                self.active_planet
                    .spawn_point
                    .expect("active planet spawn point missing")
            });
        let mut species = Vec::new();
        for biome_name in &self.active_planet.biome_table {
            let biome = self
                .world
                .biomes()
                .get_by_name(biome_name)
                .unwrap_or_else(|| panic!("active planet references missing biome {biome_name}"));
            for creature in &biome.creature_species {
                if !species.contains(creature) {
                    species.push(creature.clone());
                }
            }
        }
        let mut outgoing = Vec::new();
        for species_name in species {
            if self
                .creatures
                .iter()
                .any(|creature| creature.species_name == species_name)
            {
                continue;
            }
            let def = self.creature_def(&species_name);
            if !spawn_allows_planet_type_runtime(
                &def.spawn_conditions,
                self.active_planet.planet_kind.tag(),
            ) {
                continue;
            }
            if let Some(pos) = self.find_spawn_position(&def, anchor) {
                let creature = self.spawn_creature(&def, pos);
                outgoing.push(
                    ServerPacket::CreatureSpawn(self.creature_spawn_packet(&creature))
                        .into_routed(),
                );
                outgoing.push(
                    ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                        pos,
                        material: creature.material,
                    })
                    .into_routed(),
                );
            }
        }
        outgoing
    }

    fn tick_creatures(&mut self) -> Vec<RoutedPacket<ServerPacket>> {
        let mut outgoing = Vec::new();
        for index in 0..self.creatures.len() {
            let mut creature = self.creatures[index].clone();
            let origin = creature.pose.position;
            let target = self
                .players
                .iter()
                .filter(|player| player.connected)
                .min_by_key(|player| {
                    (player.position.x - origin.x).abs()
                        + (player.position.y - origin.y).abs()
                        + (player.position.z - origin.z).abs()
                })
                .map(|player| player.position)
                .unwrap_or(creature.home);
            let mut moved = None;
            for direction in candidate_directions(origin, target) {
                match try_move_actor(&mut creature, &self.world, direction) {
                    MoveOutcome::Moved(next) => {
                        moved = Some(next);
                        break;
                    }
                    MoveOutcome::Blocked(_) => continue,
                    MoveOutcome::Immobile => break,
                }
            }
            let Some(next) = moved else {
                continue;
            };
            let _ = self.world.set_voxel_lazy(origin, Voxel::VACUUM);
            let _ = self.world.set_voxel_lazy(
                next,
                Voxel {
                    material: creature.material,
                    temperature: 293,
                    ..Voxel::VACUUM
                },
            );
            self.creatures[index] = creature.clone();
            outgoing.push(
                ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                    pos: origin,
                    material: 0,
                })
                .into_routed(),
            );
            outgoing.push(
                ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                    pos: next,
                    material: creature.material,
                })
                .into_routed(),
            );
            outgoing.push(
                ServerPacket::CreatureUpdate(self.creature_update_packet(&creature)).into_routed(),
            );
        }
        outgoing
    }

    pub fn bind_endpoint(
        bind_addr: SocketAddr,
    ) -> Result<cosmos_net::ServerEndpoint, cosmos_net::EndpointError> {
        cosmos_net::ServerEndpoint::bind(bind_addr)
    }

    pub async fn run_with_endpoint(
        &mut self,
        endpoint: cosmos_net::ServerEndpoint,
        max_ticks: Option<u64>,
        mut shutdown: Option<oneshot::Receiver<()>>,
    ) -> Result<(), ServerRuntimeError> {
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let accept_endpoint = endpoint.endpoint.clone();
        let connection_config = self.config.clone();
        let accept_task = tokio::spawn(async move {
            accept_connections(accept_endpoint, event_tx, connection_config).await;
        });
        let mut connections: FxHashMap<SessionId, RuntimeConnection> = FxHashMap::default();
        let mut interval = tokio::time::interval(self.config.tick_interval());
        interval.set_missed_tick_behavior(MissedTickBehavior::Skip);
        loop {
            if let Some(shutdown_rx) = shutdown.as_mut() {
                tokio::select! {
                    _ = shutdown_rx => break,
                    _ = interval.tick() => {
                        let frame = ServerFrame::from_routed_packets(self.tick, self.tick_once());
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
                            broadcast_frame(&mut connections, frame);
                        }
                        if max_ticks.is_some_and(|limit| self.tick.0 >= limit) {
                            break;
                        }
                    }
                    maybe_event = event_rx.recv() => {
                        let Some(event) = maybe_event else {
                            break;
                        };
                        self.handle_runtime_event(event, &mut connections);
                    }
                }
            } else {
                tokio::select! {
                    _ = interval.tick() => {
                        let frame = ServerFrame::from_routed_packets(self.tick, self.tick_once());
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
                            broadcast_frame(&mut connections, frame);
                        }
                        if max_ticks.is_some_and(|limit| self.tick.0 >= limit) {
                            break;
                        }
                    }
                    maybe_event = event_rx.recv() => {
                        let Some(event) = maybe_event else {
                            break;
                        };
                        self.handle_runtime_event(event, &mut connections);
                    }
                }
            }
        }
        endpoint.endpoint.close(0u32.into(), b"server shutdown");
        accept_task.abort();
        Ok(())
    }

    pub async fn run(&mut self, max_ticks: Option<u64>) {
        let mut interval = tokio::time::interval(self.config.tick_interval());
        interval.set_missed_tick_behavior(MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            let frame = ServerFrame::from_routed_packets(self.tick, self.tick_once());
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
            if max_ticks.is_some_and(|limit| self.tick.0 >= limit) {
                break;
            }
        }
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
                assert!(
                    connections
                        .insert(
                            session,
                            RuntimeConnection {
                                outbound,
                                transport,
                            },
                        )
                        .is_none(),
                    "duplicate active session {session:?}"
                );
                match self.connect_verified(
                    session,
                    VerifiedAuth {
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
                        self.route_voice_packets(session, opus_data),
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
fn coord_hash(coord: ChunkCoord) -> u64 {
    (coord.x as u64).wrapping_mul(0x9E37_79B1)
        ^ (coord.y as u64).wrapping_mul(0x85EB_CA77)
        ^ (coord.z as u64).wrapping_mul(0xC2B2_AE3D)
}

fn candidate_directions(origin: WorldPos, target: WorldPos) -> Vec<Direction> {
    let dx = target.x - origin.x;
    let dy = target.y - origin.y;
    let dz = target.z - origin.z;
    let mut directions = vec![
        if dx >= 0 {
            Direction::PosX
        } else {
            Direction::NegX
        },
        if dy >= 0 {
            Direction::PosY
        } else {
            Direction::NegY
        },
        if dz >= 0 {
            Direction::PosZ
        } else {
            Direction::NegZ
        },
    ];
    directions.sort_by_key(|direction| {
        let (step_x, step_y, step_z) = direction.offset();
        let candidate = WorldPos {
            x: origin.x + i64::from(step_x),
            y: origin.y + i64::from(step_y),
            z: origin.z + i64::from(step_z),
        };
        (target.x - candidate.x).abs()
            + (target.y - candidate.y).abs()
            + (target.z - candidate.z).abs()
    });
    directions.dedup();
    directions
}

fn verify_auth_request(
    expected_protocol: u32,
    protocol: u32,
    auth: AuthRequest,
    challenge_nonce: [u8; AUTH_CHALLENGE_BYTES],
) -> Result<VerifiedAuth, String> {
    if protocol != expected_protocol {
        return Err(format!(
            "client protocol {} does not match server protocol {}",
            protocol, expected_protocol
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

fn player_position_wire(pos: WorldPos) -> cosmos_net::Vec3Wire {
    cosmos_net::Vec3Wire::new(pos.x as f32, pos.y as f32, pos.z as f32)
}

fn manhattan_distance(a: ChunkCoord, b: ChunkCoord) -> i32 {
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

async fn handle_connection(
    connection: quinn::Connection,
    event_tx: mpsc::UnboundedSender<ServerEvent>,
    config: &ServerConfig,
) -> Result<(), ServerRuntimeError> {
    let (mut send, mut recv) = connection.open_bi().await?;
    let mut challenge_nonce = [0_u8; AUTH_CHALLENGE_BYTES];
    rand_core::OsRng.fill_bytes(&mut challenge_nonce);
    write_server_frame(
        &mut send,
        &ServerFrame::from_routed_packets(
            Tick(0),
            vec![ServerPacket::auth_challenge(challenge_nonce).into_routed()],
        ),
    )
    .await?;
    let (session, verified) = match read_client_packet(&mut recv).await? {
        Some(ClientPacket::Hello {
            session,
            protocol,
            auth,
        }) => match verify_auth_request(config.protocol, protocol, auth, challenge_nonce) {
            Ok(verified) => (session, verified),
            Err(message) => {
                write_server_frame(
                    &mut send,
                    &ServerFrame::from_routed_packets(
                        Tick(0),
                        vec![ServerPacket::error(message).into_routed()],
                    ),
                )
                .await?;
                let _ = send.finish();
                return Ok(());
            }
        },
        Some(packet) => panic!("client must respond to auth challenge with hello, got {packet:?}"),
        None => return Ok(()),
    };
    let (outbound_tx, mut outbound_rx) = mpsc::unbounded_channel();
    let writer = tokio::spawn(async move {
        while let Some(frame) = outbound_rx.recv().await {
            write_server_frame(&mut send, &frame).await?;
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
    while let Some(packet) = read_client_packet(&mut recv).await? {
        match packet {
            ClientPacket::Hello { session, .. } => {
                panic!("client sent duplicate hello for {session:?}");
            }
            packet => {
                // The hello was verified before this loop, so the session is
                // known for every packet in it. This used to hold an `Option`
                // filled in by a hello handled inside the loop.
                event_tx
                    .send(ServerEvent::Packet { session, packet })
                    .map_err(|_| ServerRuntimeError::ChannelClosed)?;
            }
        }
    }
    event_tx
        .send(ServerEvent::Disconnected { session })
        .map_err(|_| ServerRuntimeError::ChannelClosed)?;
    drop(outbound_tx);
    writer.await.expect("frame writer task panicked")?;
    Ok(())
}

async fn read_client_packet(
    recv: &mut RecvStream,
) -> Result<Option<ClientPacket>, ServerRuntimeError> {
    let Some(bytes) = read_message_bytes(recv).await? else {
        return Ok(None);
    };
    Ok(Some(ClientPacket::decode(&bytes)?))
}

async fn write_server_frame(
    send: &mut SendStream,
    frame: &ServerFrame,
) -> Result<(), ServerRuntimeError> {
    write_message_bytes(send, &frame.encode()).await
}

async fn read_message_bytes(recv: &mut RecvStream) -> Result<Option<Vec<u8>>, ServerRuntimeError> {
    let mut header = [0_u8; 4];
    match recv.read_exact(&mut header).await {
        Ok(()) => {}
        Err(quinn::ReadExactError::FinishedEarly(0)) => return Ok(None),
        Err(error) => return Err(ServerRuntimeError::ReadExact(error)),
    }
    let len = u32::from_le_bytes(header);
    let len = usize::try_from(len).expect("frame length overflowed usize");
    let mut bytes = vec![0_u8; len];
    recv.read_exact(&mut bytes).await?;
    Ok(Some(bytes))
}

async fn write_message_bytes(
    send: &mut SendStream,
    bytes: &[u8],
) -> Result<(), ServerRuntimeError> {
    let len = u32::try_from(bytes.len()).expect("network frame exceeded u32::MAX");
    send.write_all(&len.to_le_bytes()).await?;
    send.write_all(bytes).await?;
    Ok(())
}

fn broadcast_frame(connections: &mut FxHashMap<SessionId, RuntimeConnection>, frame: ServerFrame) {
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
    broadcast_frame(connections, frame);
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

fn packet_is_broadcast(packet: &ServerPacket) -> bool {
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
        | ServerPacket::Error { .. } => false,
        ServerPacket::EntityUpdate { .. }
        | ServerPacket::CreatureSpawn(_)
        | ServerPacket::CreatureUpdate(_)
        | ServerPacket::CreatureDeath(_)
        | ServerPacket::VoxelChange(_)
        | ServerPacket::PlayerJoined { .. }
        | ServerPacket::PlayerLeft { .. }
        | ServerPacket::ChatBroadcast { .. } => true,
        ServerPacket::VoiceFrame { .. } => false,
    }
}

/// Parse the command line, bring the server up and run it to completion.
///
/// The binary is a three-line wrapper around this. The server used to live in
/// `main.rs` and be pulled into the library with `#[path = "main.rs"] mod`,
/// which compiled the whole file twice — once as the binary, once as a module —
/// so `fn main` and every test-only helper read as dead code in the library
/// build.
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
        ServerPlayerMode, ServerWeatherKind, read_message_bytes, write_message_bytes,
    };
    use cosmos_audio::VoiceRouting;
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::direction::Direction;
    use cosmos_core::identity::DisplayName;
    use cosmos_core::item::ItemStack;
    use cosmos_core::script::{PythonSource, ScriptProgram, WasmComponent};
    use cosmos_core::voxel::Voxel;
    use cosmos_industry::{
        ChunkAgriData, CropState, LogisticsKind, LogisticsState, MechanicalKind, MechanicalState,
        SoilState,
    };
    use cosmos_net::{
        AUTH_CHALLENGE_BYTES, AuthRequest, ChunkDataPacket, ChunkSnapshotField, ClientEndpoint,
        ClientPacket, PacketKind, PlayerId, PlayerPresence, ProtocolError, ScriptId, ServerFrame,
        ServerPacket, SessionId, StreamChannel, Tick,
    };
    use cosmos_physics::KeplerOrbit;
    use cosmos_script::runtime::{OrbitContextSample, ThrusterSample};
    use cosmos_script::{ProcessorId, SCRIPT_ACTION_RANGE, compile_wasm_component};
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
            session.0,
            invitation_code,
        )
    }

    fn test_hello(session: SessionId) -> ClientPacket {
        ClientPacket::hello(session, 1, test_auth(session, [0; AUTH_CHALLENGE_BYTES]))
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
        let _ = server.world.set_voxel_lazy(
            target,
            Voxel {
                material,
                ..Voxel::VACUUM
            },
        );

        assert!(server.handle_remove_voxel(session, target).is_empty());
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
        let _ = server.world.set_voxel_lazy(
            support,
            Voxel {
                material: surface_material,
                ..Voxel::VACUUM
            },
        );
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
        let banned = test_auth(SessionId(9), [0; AUTH_CHALLENGE_BYTES])
            .identity
            .into_signed()
            .expect("signed identity")
            .code();
        config.access.banned.insert(banned);
        let mut server = Server::with_config(dir.path().join("server.redb"), config);

        let packets = server.handle_client_packet(SessionId(9), test_hello(SessionId(9)));

        assert!(matches!(
            &packets[0].packet,
            ServerPacket::Error { message } if message.contains("banned")
        ));
        assert!(server.clients.is_empty());
    }

    #[test]
    fn whitelist_blocks_unknown_identity_until_allowed() {
        let dir = tempdir().expect("tempdir");
        let mut config = ServerConfig::new(1);
        config.access.whitelist_enabled = true;
        let allowed = test_auth(SessionId(10), [0; AUTH_CHALLENGE_BYTES])
            .identity
            .into_signed()
            .expect("signed identity")
            .code();
        config.access.allowed.insert(allowed);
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
        let admin_code = test_auth(SessionId(60), [0; AUTH_CHALLENGE_BYTES])
            .identity
            .into_signed()
            .expect("signed admin identity")
            .code();
        let invited_code = test_auth(SessionId(61), [0; AUTH_CHALLENGE_BYTES])
            .identity
            .into_signed()
            .expect("signed invited identity")
            .code();
        config.access.admins.insert(admin_code);
        let mut server = Server::with_config(dir.path().join("server.redb"), config);
        let _ = server.handle_client_packet(SessionId(60), test_hello(SessionId(60)));

        let blocked = server.handle_client_packet(
            SessionId(61),
            ClientPacket::hello(
                SessionId(61),
                1,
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
                1,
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
        assert!(server.config.access.allowed.contains(&invited_code));
        assert!(server.file_config.invitations.active.is_empty());
        let config_text =
            fs::read_to_string(dir.path().join("server.toml")).expect("read persisted config");
        assert!(config_text.contains(&invited_code.to_string()));
    }

    #[test]
    fn invitation_codes_respect_single_use_limit() {
        let dir = tempdir().expect("tempdir");
        let mut config = ServerConfig::new(1);
        config.access.invite_only = true;
        let admin_code = test_auth(SessionId(62), [0; AUTH_CHALLENGE_BYTES])
            .identity
            .into_signed()
            .expect("signed admin identity")
            .code();
        config.access.admins.insert(admin_code);
        let mut server = Server::with_config(dir.path().join("server.redb"), config);
        let _ = server.handle_client_packet(SessionId(62), test_hello(SessionId(62)));
        let invite = server
            .handle_client_packet_outcome(SessionId(62), ClientPacket::chat("/invite player-63"));
        let invitation_code = extract_invitation_code(&invite);

        let first_join = server.handle_client_packet(
            SessionId(63),
            ClientPacket::hello(
                SessionId(63),
                1,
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
                1,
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
        let admin_code = test_auth(SessionId(40), [0; AUTH_CHALLENGE_BYTES])
            .identity
            .into_signed()
            .expect("signed admin identity")
            .code();
        config.access.admins.insert(admin_code);
        let mut server = Server::with_config(dir.path().join("server.redb"), config);
        let _ = server.handle_client_packet(SessionId(40), test_hello(SessionId(40)));
        let _ = server.handle_client_packet(SessionId(41), test_hello(SessionId(41)));

        let outcome = server
            .handle_client_packet_outcome(SessionId(40), ClientPacket::chat("/ban player-41"));

        let banned_code = server.player_for_session(SessionId(41)).identity_code;
        assert!(server.config.access.banned.contains(&banned_code));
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
        let admin_code = test_auth(SessionId(42), [0; AUTH_CHALLENGE_BYTES])
            .identity
            .into_signed()
            .expect("signed admin identity")
            .code();
        config.access.admins.insert(admin_code);
        let mut server = Server::with_config(dir.path().join("server.redb"), config);
        let _ = server.handle_client_packet(SessionId(42), test_hello(SessionId(42)));
        let _ = server.handle_client_packet(SessionId(43), test_hello(SessionId(43)));

        let banned_code = server.player_for_session(SessionId(43)).identity_code;
        let _ = server
            .handle_client_packet_outcome(SessionId(42), ClientPacket::chat("/ban player-43"));
        assert!(server.config.access.banned.contains(&banned_code));

        let outcome = server
            .handle_client_packet_outcome(SessionId(42), ClientPacket::chat("/unban player-43"));

        assert!(!server.config.access.banned.contains(&banned_code));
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
        let admin_code = test_auth(SessionId(42), [0; AUTH_CHALLENGE_BYTES])
            .identity
            .into_signed()
            .expect("signed admin identity")
            .code();
        config.access.admins.insert(admin_code);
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

        let item_name = server
            .items
            .name_of(
                server
                    .items
                    .item_for_material(1)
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
        let admin_code = test_auth(SessionId(44), [0; AUTH_CHALLENGE_BYTES])
            .identity
            .into_signed()
            .expect("signed admin identity")
            .code();
        let target_code = test_auth(SessionId(45), [0; AUTH_CHALLENGE_BYTES])
            .identity
            .into_signed()
            .expect("signed target identity")
            .code();
        config.access.admins.insert(admin_code);
        let mut server = Server::with_config(dir.path().join("server.redb"), config);
        let _ = server.handle_client_packet(SessionId(44), test_hello(SessionId(44)));

        let add = server.handle_client_packet_outcome(
            SessionId(44),
            ClientPacket::chat(format!("/whitelist add {target_code}")),
        );
        assert!(server.config.access.allowed.contains(&target_code));
        let config_text =
            fs::read_to_string(dir.path().join("server.toml")).expect("read persisted config");
        assert!(config_text.contains(&target_code.to_string()));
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
            ClientPacket::chat(format!("/whitelist remove {target_code}")),
        );
        assert!(!server.config.access.allowed.contains(&target_code));
        let config_text =
            fs::read_to_string(dir.path().join("server.toml")).expect("read persisted config");
        assert!(!config_text.contains(&target_code.to_string()));
        assert!(matches!(
            remove.direct[0].packet,
            ServerPacket::ChatBroadcast { .. }
        ));
    }

    #[test]
    fn admin_gamemode_time_and_weather_commands_update_server_state() {
        let dir = tempdir().expect("tempdir");
        let mut config = ServerConfig::new(1);
        let admin_code = test_auth(SessionId(47), [0; AUTH_CHALLENGE_BYTES])
            .identity
            .into_signed()
            .expect("signed admin identity")
            .code();
        config.access.admins.insert(admin_code);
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
    fn server_loads_access_and_world_from_server_toml() {
        let dir = tempdir().expect("tempdir");
        let storage_path = dir.path().join("server.redb");
        let admin_code = test_auth(SessionId(46), [0; AUTH_CHALLENGE_BYTES])
            .identity
            .into_signed()
            .expect("signed admin identity")
            .code();
        fs::write(
            dir.path().join("server.toml"),
            format!(
                "[server]\nmax_players = 7\ntick_rate = 40\nview_distance = 6\npvp = false\ngame_mode = \"creative\"\n\n[access]\nwhitelist_enabled = true\nadmins = [\"{admin_code}\"]\n\n[world]\nbackup_count = 2\n"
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
        assert!(server.config.access.admins.contains(&admin_code));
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
            ServerPacket::EntityUpdate { position, .. }
                if position.x == after.x as f32
                    && position.y == after.y as f32
                    && position.z == after.z as f32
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
                    component_bytes: tick_wasm(r#"(func (export "cosmos:processor/guest#tick"))"#),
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

        let source = "def tick():\n    builder.place(1, 0, 0, 4)\n    display.print('python-ok')\n";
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
        assert!(persisted_scripts[0].1.compiled_cache.is_none());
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
            Voxel {
                material: 1,
                temperature: 333,
                ..Voxel::VACUUM
            },
        );

        let source = "def tick():\n    display.print(str(sensor.temperature()))\n";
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
        let source = "def tick():\n    x, y, z = sensor.gps()\n    display.print(f'{x},{y},{z}')\n";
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
        let _ = server.world.set_voxel_lazy(
            obstacle_pos,
            Voxel {
                material: 4,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
        let source = "def tick():\n    display.print(str(sensor.distance()))\n";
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
        let _ = server.world.set_voxel_lazy(
            crop_pos,
            Voxel {
                material: 3,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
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
        let _ = server.world.set_voxel_lazy(
            crop_pos,
            Voxel {
                material: 3,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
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
        let module_body = concat!(
            "(import \"cosmos:processor/agriculture\" \"soil-moisture\" (func $soil_moisture (param i32 i32 i32) (result f32)))\n",
            "(import \"cosmos:processor/agriculture\" \"soil-nutrient\" (func $soil_nutrient (param i32 i32 i32) (result f32)))\n",
            "(import \"cosmos:processor/agriculture\" \"crop-stage\" (func $crop_stage (param i32 i32 i32) (result i32)))\n",
            "(import \"cosmos:processor/agriculture\" \"crop-harvestable\" (func $crop_harvestable (param i32 i32 i32) (result i32)))\n",
            "(import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
            "(memory (export \"memory\") 1)\n",
            "(data (i32.const 0) \"agri-ok\")\n",
            "(func (export \"cosmos:processor/guest#tick\")\n",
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
        );
        let _ = server.handle_client_packet(
            SessionId(20),
            ClientPacket::ScriptSave {
                id: ScriptId(57),
                pos: processor_pos,
                editor_buffer: "agri wasm".into(),
                program: ScriptProgram::Wasm(WasmComponent {
                    component_bytes: tick_wasm(module_body),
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

    #[test]
    fn python_script_controls_agriculture_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(23), test_hello(SessionId(23)));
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
        let _ = server.world.set_voxel_lazy(
            harvest_pos,
            Voxel {
                material: 3,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
        let _ = server.world.set_voxel_lazy(
            plant_pos,
            Voxel {
                material: 2,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
        let (coord, harvest_local) = harvest_pos.to_chunk_and_local();
        let (_, plant_local) = plant_pos.to_chunk_and_local();
        server.agriculture.insert(
            coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([(
                    harvest_local,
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
        let source = "def tick():\n    agri.harvest(1, 0, 0)\n    agri.plant(2, 0, 0, 2)\n    agri.fertilize(2, 0, 0)\n    display.print('agri-act')\n";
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
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "agri-act"
            )
        }));
        assert_eq!(server.world.get_voxel_lazy(harvest_pos).material, 2);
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
        assert_eq!(planted.resting_material, 2);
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
    fn wasm_script_controls_agriculture_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(24), test_hello(SessionId(24)));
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
        let _ = server.world.set_voxel_lazy(
            harvest_pos,
            Voxel {
                material: 3,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
        let _ = server.world.set_voxel_lazy(
            plant_pos,
            Voxel {
                material: 2,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
        let (coord, harvest_local) = harvest_pos.to_chunk_and_local();
        let (_, plant_local) = plant_pos.to_chunk_and_local();
        server.agriculture.insert(
            coord,
            ChunkAgriData {
                crops: FxHashMap::from_iter([(
                    harvest_local,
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
        let module_body = concat!(
            "(import \"cosmos:processor/agriculture\" \"harvest\" (func $harvest (param i32 i32 i32)))\n",
            "(import \"cosmos:processor/agriculture\" \"plant\" (func $plant (param i32 i32 i32 i32)))\n",
            "(import \"cosmos:processor/agriculture\" \"fertilize\" (func $fertilize (param i32 i32 i32)))\n",
            "(import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
            "(memory (export \"memory\") 1)\n",
            "(data (i32.const 0) \"agri-act\")\n",
            "(func (export \"cosmos:processor/guest#tick\")\n",
            "    i32.const 1\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    call $harvest\n",
            "    i32.const 2\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    i32.const 2\n",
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
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "agri-act"
            )
        }));
        assert_eq!(server.world.get_voxel_lazy(harvest_pos).material, 2);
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
        assert_eq!(planted.resting_material, 2);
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
                kind: MechanicalKind::Motor { max_rpm: 60.0 },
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
        let source = "def tick():\n    motor.set_speed(1, 0, 0, 32.5)\n    piston.set_target(2, 0, 0, 3.0)\n    display.print('mech-ok')\n";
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

        let tick_packets = server.tick_n(1);
        assert!(tick_packets.iter().any(|packet| {
            matches!(
                &packet.packet,
                ServerPacket::ScriptOutput { pos, text }
                    if *pos == processor_pos && text == "mech-ok"
            )
        }));
        assert_eq!(
            server
                .mechanical_blocks
                .get(&motor_pos)
                .expect("motor state should exist")
                .target_value,
            32.5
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
                kind: MechanicalKind::Motor { max_rpm: 60.0 },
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
        let module_body = concat!(
            "(import \"cosmos:processor/motor\" \"set-speed\" (func $motor_set_speed (param i32 i32 i32 f32)))\n",
            "(import \"cosmos:processor/piston\" \"set-target\" (func $piston_set_target (param i32 i32 i32 f32)))\n",
            "(import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
            "(memory (export \"memory\") 1)\n",
            "(data (i32.const 0) \"mech-ok\")\n",
            "(func (export \"cosmos:processor/guest#tick\")\n",
            "    i32.const 1\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    f32.const 32.5\n",
            "    call $motor_set_speed\n",
            "    i32.const 2\n",
            "    i32.const 0\n",
            "    i32.const 0\n",
            "    f32.const 3\n",
            "    call $piston_set_target\n",
            "    i32.const 0\n",
            "    i32.const 7\n",
            "    call $display_print)\n",
        );
        let _ = server.handle_client_packet(
            SessionId(26),
            ClientPacket::ScriptSave {
                id: ScriptId(63),
                pos: processor_pos,
                editor_buffer: "mechanical wasm actions".into(),
                program: ScriptProgram::Wasm(WasmComponent {
                    component_bytes: tick_wasm(module_body),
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
        assert_eq!(
            server
                .mechanical_blocks
                .get(&motor_pos)
                .expect("motor state should exist")
                .target_value,
            32.5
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
                current_radius: 6800.0,
                mu: 398600.4418,
            },
        );
        let source = "def tick():\n    current = orbit.current()\n    transfer = orbit.hohmann(12000.0)\n    display.print(f'{current[\"semi_major_axis\"]:.1f}')\n    display.print(str(transfer['burn1_dv'] > 0.0))\n    display.print(f'{orbit.circularize():.3f}')\n    thruster.set_power(0.75)\n";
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
                current_radius: 6800.0,
                mu: 398600.4418,
            },
        );
        let module_body = concat!(
            "(import \"cosmos:processor/thruster\" \"set-power\" (func $thruster_set_power (param f32)))\n",
            "(import \"cosmos:processor/orbit\" \"current\" (func $orbit_current (param i32)))\n",
            "(import \"cosmos:processor/orbit\" \"hohmann\" (func $orbit_hohmann (param f64 i32)))\n",
            "(import \"cosmos:processor/orbit\" \"circularize\" (func $orbit_circularize (result f64)))\n",
            "(import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
            "(memory (export \"memory\") 1)\n",
            "(data (i32.const 0) \"orbit-ok\")\n",
            "(func (export \"cosmos:processor/guest#tick\")\n",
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

    #[test]
    fn python_script_controls_logistics_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(21), test_hello(SessionId(21)));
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
        let source = format!(
            "def tick():\n    items = container.list(1, 0, 0)\n    display.print(str(len(items)))\n    display.print(str(items[0]['material']))\n    display.print(str(items[0]['count']))\n    display.print(f'{{belt.speed(2, 0, 0):.1f}}')\n    display.print(str(container.insert(1, 0, 0, {ore_material}, 2)))\n    display.print(str(container.extract(1, 0, 0, {ore_material}, 3)))\n    sorter.set_filter(3, 0, 0, {ore_material})\n",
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
            "True".to_owned(),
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
    fn wasm_script_controls_logistics_through_server_tick() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(22), test_hello(SessionId(22)));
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
        let module_body = format!(
            concat!(
                "(import \"cosmos:processor/container\" \"list\" ",
                "(func $container_list (param i32 i32 i32 i32)))\n",
                "(import \"cosmos:processor/container\" \"insert\" ",
                "(func $container_insert (param i32 i32 i32 i32 i32) (result i32)))\n",
                "(import \"cosmos:processor/container\" \"extract\" ",
                "(func $container_extract (param i32 i32 i32 i32 i32) (result i32)))\n",
                "(import \"cosmos:processor/belt\" \"speed\" ",
                "(func $belt_speed (param i32 i32 i32) (result f32)))\n",
                "(import \"cosmos:processor/sorter\" \"set-filter\" ",
                "(func $sorter_set_filter (param i32 i32 i32 i32)))\n",
                "(import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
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
                "(func (export \"cosmos:processor/guest#tick\")\n",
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
        );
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
        let source = format!(
            "def tick():\n    display.print(sensor.creature_type({}))\n    display.print(str(sensor.creature_health({})))\n",
            creature_id, creature_id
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
                    if *pos == processor_pos && text == "100"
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
            "def tick():\n    creatures = sensor.creatures({nearest_distance})\n    display.print(str(len(creatures)))\n    display.print(creatures[0]['type'])\n",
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
        let source = format!("def tick():\n    weapon.target_creature({target_id})\n");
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
        let source = format!("def tick():\n    weapon.target_nearest_creature({range})\n");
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
        let source =
            format!("def tick():\n    weapon.target_creature({target_id})\n    weapon.fire()\n");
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
        let _ = server.world.set_voxel_lazy(
            machine_pos,
            Voxel {
                material: furnace_material,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
        let mut machine = server.default_machine_state(furnace_material);
        machine.state.set_recipe(None);
        server.machine_blocks.insert(machine_pos, machine);
        let source = "def tick():\n    if machine.recipe(1, 0, 0) == '':\n        machine.set_recipe(1, 0, 0, 'iron_ingot')\n    else:\n        display.print(machine.recipe(1, 0, 0))\n";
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
                    if *pos == processor_pos && text == "iron_ingot"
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
        let source = "def tick():\n    disk.write(9, b'ore')\n    data = disk.read(9)\n    if data == b'ore':\n        display.print('ore')\n";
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
        let _ = server.world.set_voxel_lazy(
            machine_pos,
            Voxel {
                material: furnace_material,
                temperature: 293,
                ..Voxel::VACUUM
            },
        );
        let mut machine = server.default_machine_state(furnace_material);
        machine.state.set_recipe(None);
        server.machine_blocks.insert(machine_pos, machine);
        let source = "def tick():\n    machine.set_recipe(1, 0, 0, 'iron_ingot')\n";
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

    #[test]
    fn running_script_moves_robot_and_tracks_progress() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(3), test_hello(SessionId(3)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x,
            y: spawn.y,
            z: spawn.z + 1,
        };
        let robot_pos = WorldPos {
            x: spawn.x + 1,
            y: spawn.y,
            z: spawn.z + 1,
        };
        let _ = server.handle_client_packet(
            SessionId(3),
            ClientPacket::PlaceVoxel {
                pos: robot_pos,
                material: server.robot_material(),
            },
        );
        let _ = server.handle_client_packet(
            SessionId(3),
            ClientPacket::ScriptSave {
                id: ScriptId(41),
                pos: processor_pos,
                editor_buffer: "robot.move_by(2,0,0)".into(),
                program: ScriptProgram::Wasm(WasmComponent {
                    component_bytes: tick_wasm(
                        r#"
                        (import "cosmos:processor/robot" "move-by" (func $robot_move (param i32 i32 i32)))
                        (func (export "cosmos:processor/guest#tick")
                            i32.const 2
                            i32.const 0
                            i32.const 0
                            call $robot_move)
                        "#,
                    ),
                }),
            },
        );
        let run_packets = server
            .handle_client_packet(SessionId(3), ClientPacket::ScriptRun { pos: processor_pos });
        assert!(matches!(
            run_packets[0].packet,
            ServerPacket::ScriptOutput { .. }
        ));

        let tick_packets = server.tick_n(1);
        assert!(tick_packets.iter().any(|packet| matches!(
            packet.packet,
            ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                pos,
                material: 0,
            }) if pos == robot_pos
        )));
        assert_eq!(
            server
                .world
                .get_voxel_lazy(WorldPos {
                    x: spawn.x + 2,
                    y: spawn.y,
                    z: spawn.z + 1,
                })
                .material,
            server.robot_material()
        );
        let owner = server.player_for_session(SessionId(3)).player;
        assert_eq!(
            {
                let registry = server.achievements.clone();
                server.player_mut(owner).achievements.progress_of(
                    &cosmos_core::achievement::AchievementId::new("robot_engineer"),
                    &registry,
                )
            },
            1
        );
    }

    #[test]
    fn running_python_script_moves_robot_and_tracks_progress() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let _ = server.handle_client_packet(SessionId(14), test_hello(SessionId(14)));
        let spawn = server.active_planet.spawn_point.expect("spawn point");
        let processor_pos = WorldPos {
            x: spawn.x,
            y: spawn.y,
            z: spawn.z + 1,
        };
        let robot_pos = WorldPos {
            x: spawn.x + 1,
            y: spawn.y,
            z: spawn.z + 1,
        };
        let _ = server.handle_client_packet(
            SessionId(14),
            ClientPacket::PlaceVoxel {
                pos: robot_pos,
                material: server.robot_material(),
            },
        );
        let source = "def tick():\n    robot.move(2, 0, 0)\n    display.print('python-robot-ok')\n";
        let _ = server.handle_client_packet(
            SessionId(14),
            ClientPacket::ScriptSave {
                id: ScriptId(78),
                pos: processor_pos,
                editor_buffer: source.into(),
                program: ScriptProgram::Python(PythonSource {
                    source_text: source.into(),
                }),
            },
        );
        let run_packets = server.handle_client_packet(
            SessionId(14),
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
                    if *pos == processor_pos && text == "python-robot-ok"
            )
        }));
        assert!(tick_packets.iter().any(|packet| matches!(
            packet.packet,
            ServerPacket::VoxelChange(cosmos_net::VoxelChange {
                pos,
                material: 0,
            }) if pos == robot_pos
        )));
        assert_eq!(
            server
                .world
                .get_voxel_lazy(WorldPos {
                    x: spawn.x + 2,
                    y: spawn.y,
                    z: spawn.z + 1,
                })
                .material,
            server.robot_material()
        );
        let owner = server.player_for_session(SessionId(14)).player;
        assert_eq!(
            {
                let registry = server.achievements.clone();
                server.player_mut(owner).achievements.progress_of(
                    &cosmos_core::achievement::AchievementId::new("robot_engineer"),
                    &registry,
                )
            },
            1
        );
    }

    fn assert_running_script_restores_after_restart(
        script_id: ScriptId,
        editor_buffer: &str,
        program: ScriptProgram,
        expect_compiled_cache: bool,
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
        assert_eq!(
            persisted_scripts[0].1.compiled_cache.is_some(),
            expect_compiled_cache
        );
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
        let source =
            "def tick():\n    builder.place(1, 0, 0, 4)\n    display.print('python-restart-ok')\n";
        assert_running_script_restores_after_restart(
            ScriptId(77),
            source,
            ScriptProgram::Python(PythonSource {
                source_text: source.into(),
            }),
            false,
            "python-restart-ok",
            4,
        );
    }

    #[test]
    fn running_wasm_scripts_restore_as_active_after_restart() {
        let module_body = concat!(
            "(import \"cosmos:processor/builder\" \"place\" (func $builder_place (param i32 i32 i32 i32)))\n",
            "(import \"cosmos:processor/display\" \"print\" (func $display_print (param i32 i32)))\n",
            "(memory (export \"memory\") 1)\n",
            "(data (i32.const 0) \"wasm-restart-ok\")\n",
            "(func (export \"cosmos:processor/guest#tick\")\n",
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
            true,
            "wasm-restart-ok",
            6,
        );
    }

    #[test]
    fn chunk_packets_round_trip_chunk_data() {
        let dir = tempdir().expect("tempdir");
        let mut server = Server::with_config(dir.path().join("server.redb"), ServerConfig::new(1));
        let packets = server.chunk_packets_for_region(&cosmos_net::SubscribeRegion {
            center: ChunkCoord { x: 0, y: 0, z: 0 },
            radius: 0,
        });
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
        let before = server
            .creatures
            .iter()
            .map(|creature| {
                (
                    creature.id,
                    creature.pose.position,
                    creature.species_name.clone(),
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
        let removed = server.creatures.pop().expect("bootstrapped creature");
        let _ = server
            .world
            .set_voxel_lazy(removed.pose.position, Voxel::VACUUM);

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
                .any(|creature| creature.species_name == removed.species_name)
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
            ServerPacket::EntityUpdate { position, .. }
                if position.x == moved.x as f32
                    && position.y == moved.y as f32
                    && position.z == moved.z as f32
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

        let air = Voxel {
            pressure: 101,
            temperature: 293,
            ..Voxel::VACUUM
        };
        let _ = server.world.set_voxel_lazy(server.players[0].position, air);
        let _ = server.world.set_voxel_lazy(server.players[1].position, air);
        let _ = server.world.set_voxel_lazy(server.players[2].position, air);

        let routed = server.route_voice_packets(SessionId(41), vec![1, 2, 3]);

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
        let air = Voxel {
            pressure: 101,
            temperature: 293,
            ..Voxel::VACUUM
        };
        let _ = server.world.set_voxel_lazy(server.players[0].position, air);
        let _ = server
            .world
            .set_voxel_lazy(server.players[1].position, Voxel::VACUUM);

        let routed = server.route_voice_packets(SessionId(51), vec![9, 9, 9]);

        assert!(routed.is_empty());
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
        timeout(Duration::from_secs(30), ready_rx)
            .await
            .expect("server ready timed out")
            .expect("server ready channel closed");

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
        let (mut send, mut recv) = timeout(Duration::from_secs(5), connection.accept_bi())
            .await
            .expect("accept bi stream timed out")
            .expect("accept bi stream");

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
                &ClientPacket::hello(SessionId(44), 1, test_auth(SessionId(44), nonce)).encode(),
            ),
        )
        .await
        .expect("write hello timed out")
        .expect("write hello");
        let hello = read_frame_until(&mut recv, Duration::from_secs(5), |frame| {
            frame.chat.iter().any(|packet| {
                matches!(
                    packet,
                    ServerPacket::Welcome { protocol } if *protocol == 1
                )
            }) && !frame.entity_state.is_empty()
        })
        .await;
        assert!(hello.chat.iter().any(|packet| matches!(
            packet,
            ServerPacket::Welcome { protocol } if *protocol == 1
        )));
        assert!(!hello.entity_state.is_empty());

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
