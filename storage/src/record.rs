use bitcode::{Decode, Encode};
use cosmos_core::achievement::AchievementId;
use cosmos_core::actor::{ActorPose, ActorProfile};
use cosmos_core::coord::{ChunkCoord, LocalPos, WorldPos};
use cosmos_core::creature::BodyVariation;
use cosmos_core::crop::CropId;
use cosmos_core::item::{Inventory, ItemStack};
use cosmos_core::script::{ComputeChip, ScriptProgram};
use cosmos_core::voxel::{MaterialId, Voxel};
use cosmos_voxel::VoxelWorld;
use rustc_hash::FxHashMap;

/// Byte length of an encoded [`ChunkCoord`] key in `CHUNK_TABLE` (`3 × i32 LE`).
pub const CHUNK_KEY_LEN: usize = 12;

/// Byte length of an encoded [`WorldPos`] key in block tables (`3 × i64 LE`).
pub const WORLD_POS_KEY_LEN: usize = 24;

/// Byte length of an Ed25519 public key in `PLAYER_TABLE`.
pub const PLAYER_PUBKEY_LEN: usize = 32;

/// Canonical 32-byte Ed25519 public key identifying a player across storage and networking.
pub type PlayerPubkey = [u8; PLAYER_PUBKEY_LEN];

/// Encodes a [`ChunkCoord`] as 12 little-endian bytes (`x`, `y`, `z`).
#[must_use]
pub fn chunk_coord_key(coord: ChunkCoord) -> [u8; CHUNK_KEY_LEN] {
    let mut key = [0u8; CHUNK_KEY_LEN];
    key[0..4].copy_from_slice(&coord.x.to_le_bytes());
    key[4..8].copy_from_slice(&coord.y.to_le_bytes());
    key[8..12].copy_from_slice(&coord.z.to_le_bytes());
    key
}

/// Decodes a 12-byte little-endian `CHUNK_TABLE` key into a [`ChunkCoord`].
#[must_use]
pub const fn chunk_coord_from_key(key: [u8; CHUNK_KEY_LEN]) -> ChunkCoord {
    ChunkCoord {
        x: i32::from_le_bytes([key[0], key[1], key[2], key[3]]),
        y: i32::from_le_bytes([key[4], key[5], key[6], key[7]]),
        z: i32::from_le_bytes([key[8], key[9], key[10], key[11]]),
    }
}

/// Encodes a full [`WorldPos`] as 24 little-endian bytes (`x`, `y`, `z`).
#[must_use]
pub fn world_pos_key(pos: WorldPos) -> [u8; WORLD_POS_KEY_LEN] {
    let mut key = [0u8; WORLD_POS_KEY_LEN];
    key[0..8].copy_from_slice(&pos.x.to_le_bytes());
    key[8..16].copy_from_slice(&pos.y.to_le_bytes());
    key[16..24].copy_from_slice(&pos.z.to_le_bytes());
    key
}

/// Decodes a 24-byte little-endian block table key into a [`WorldPos`].
#[must_use]
pub const fn world_pos_from_key(key: [u8; WORLD_POS_KEY_LEN]) -> WorldPos {
    WorldPos {
        x: i64::from_le_bytes([
            key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7],
        ]),
        y: i64::from_le_bytes([
            key[8], key[9], key[10], key[11], key[12], key[13], key[14], key[15],
        ]),
        z: i64::from_le_bytes([
            key[16], key[17], key[18], key[19], key[20], key[21], key[22], key[23],
        ]),
    }
}

/// Compressed chunk bundle stored in `CHUNK_TABLE`.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ChunkRecord {
    /// Coordinate of the stored chunk.
    pub coord: ChunkCoord,
    /// RLE + `zstd`-compressed chunk payload (`ChunkData`, `ChunkExtData`, `latent_heat_j`,
    /// `ChunkBlockEntities`, and `ChunkAgriData`).
    pub compressed_chunk: Vec<u8>,
}

/// Persisted crop growth state inside a chunk's agriculture overlay.
#[derive(Debug, Clone, PartialEq, Encode, Decode)]
pub struct CropStateRecord {
    /// Crop definition ID in `CropRegistry`.
    pub crop_id: CropId,
    /// Soil or resting material ID beneath the crop.
    pub resting_material: MaterialId,
    /// Current growth stage index.
    pub stage: u8,
    /// Ticks accumulated toward the next stage.
    pub progress: u32,
    /// Accumulated water stress.
    pub water_deficit: f32,
    /// Accumulated nutrient stress.
    pub nutrient_deficit: f32,
    /// Whether the crop can currently be harvested.
    pub harvestable: bool,
}

/// Persisted soil moisture and nutrient state inside a chunk's agriculture overlay.
#[derive(Debug, Clone, PartialEq, Encode, Decode)]
pub struct SoilStateRecord {
    /// Normalized moisture fraction `[0, 1]`.
    pub moisture: f32,
    /// Normalized nutrient fraction `[0, 1]`.
    pub nutrient: f32,
}

/// Sparse per-chunk agriculture overlay persisted alongside chunk voxel data.
#[derive(Debug, Default, Clone, PartialEq, Encode, Decode)]
pub struct ChunkAgriRecord {
    /// Active crops indexed by local voxel position.
    pub crops: FxHashMap<LocalPos, CropStateRecord>,
    /// Managed soil plots indexed by local voxel position.
    pub soils: FxHashMap<LocalPos, SoilStateRecord>,
}

/// Persisted state for a machine block entity.
#[derive(Debug, Clone, PartialEq, Encode, Decode)]
pub struct MachineBlockStateRecord {
    /// Machine block material ID.
    pub material: MaterialId,
    /// Active recipe ID, if any.
    pub recipe: Option<u16>,
    /// Current recipe progress in ticks.
    pub progress: u32,
    /// Buffered input item stacks.
    pub input_buffer: Vec<ItemStack>,
    /// Buffered output item stacks.
    pub output_buffer: Vec<ItemStack>,
    /// Whether the machine is currently powered.
    pub powered: bool,
    /// Internal machine temperature in kelvin.
    pub temperature_k: f32,
}

/// Persisted kind parameters for a mechanical block entity.
#[derive(Debug, Clone, PartialEq, Encode, Decode)]
pub enum MechanicalKindRecord {
    /// Linear piston with maximum extension in metres.
    Piston { max_extension: u8 },
    /// Rotary motor with maximum angular velocity in rad/s.
    Motor {
        /// Maximum angular velocity in radians per second.
        max_angular_velocity_rad_per_s: f32,
    },
    /// Articulated hinge with maximum angle in radians.
    Hinge { max_angle_rad: f32 },
    /// Continuous rotator.
    Rotator,
}

/// Persisted state for a mechanical block entity.
#[derive(Debug, Clone, PartialEq, Encode, Decode)]
pub struct MechanicalBlockStateRecord {
    /// Mechanical variant and physical limits.
    pub kind: MechanicalKindRecord,
    /// Latest 16-channel or scalar signal input.
    pub signal_input: u16,
    /// Current kinematic extension/angle/RPM value.
    pub current_value: f32,
    /// Commanded target extension/angle/RPM value.
    pub target_value: f32,
}

/// Persisted programmable processor block state (no native machine-code caches).
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ScriptBlockStateRecord {
    /// Unique processor ID.
    pub id: u64,
    /// Installed compute chip tier.
    pub chip: ComputeChip,
    /// Editable UTF-8 source buffer displayed in the editor.
    pub editor_buffer: Vec<u8>,
    /// Executable Python source or validated Wasm component bytes.
    pub program: ScriptProgram,
    /// Persistent script disk pages.
    pub disk_pages: Vec<ScriptDiskPageRecord>,
    /// Whether the processor is actively running.
    pub running: bool,
}

/// Persisted state for a planetary market terminal block entity.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct MarketTerminalStateRecord {
    /// Terminal identifier.
    pub terminal_id: u64,
    /// Optional owner public key.
    pub owner_pubkey: Option<PlayerPubkey>,
}

/// Non-composite facet payload inside a composite block entity.
#[derive(Debug, Clone, PartialEq, Encode, Decode)]
pub enum BlockEntityFacetRecord {
    /// Storage container inventory and slot capacity.
    Container {
        /// Stored inventory.
        inventory: Inventory,
        /// Maximum capacity in stacks/items.
        capacity: u16,
    },
    /// Programmable script processor.
    Processor(ScriptBlockStateRecord),
    /// Industrial processing machine.
    Machine(MachineBlockStateRecord),
    /// Articulated mechanical actuator.
    Mechanical(MechanicalBlockStateRecord),
    /// Trade/market terminal.
    MarketTerminal(MarketTerminalStateRecord),
    /// Player-editable sign text.
    Sign(String),
}

/// Named sub-entity entry inside a composite block entity.
#[derive(Debug, Clone, PartialEq, Encode, Decode)]
pub struct BlockEntitySlotRecord {
    /// Slot name (e.g. `"processor"`, `"machine"`).
    pub slot: String,
    /// Sub-entity facet payload.
    pub facet: BlockEntityFacetRecord,
}

/// Sparse per-block entity payload aligned with `ChunkBlockEntities`.
#[derive(Debug, Clone, PartialEq, Encode, Decode)]
pub enum BlockEntityRecord {
    /// Storage container inventory and slot capacity.
    Container {
        /// Stored inventory.
        inventory: Inventory,
        /// Maximum capacity in stacks/items.
        capacity: u16,
    },
    /// Programmable script processor.
    Processor(ScriptBlockStateRecord),
    /// Industrial processing machine.
    Machine(MachineBlockStateRecord),
    /// Articulated mechanical actuator.
    Mechanical(MechanicalBlockStateRecord),
    /// Trade/market terminal.
    MarketTerminal(MarketTerminalStateRecord),
    /// Player-editable sign text.
    Sign(String),
    /// Named-slot composition hosting multiple block entity facets on one voxel.
    Composite(Vec<BlockEntitySlotRecord>),
}

/// Sparse per-chunk block entity overlay persisted alongside chunk voxel data.
#[derive(Debug, Default, Clone, PartialEq, Encode, Decode)]
pub struct ChunkBlockEntitiesRecord {
    /// Active block entities indexed by local voxel position.
    pub entities: FxHashMap<LocalPos, BlockEntityRecord>,
}

/// Persistent script flash/disk page record.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ScriptDiskPageRecord {
    /// Virtual page address.
    pub addr: u64,
    /// Raw page bytes.
    pub data: Vec<u8>,
}

/// Persisted programmable processor record stored in `SCRIPT_TABLE`.
///
/// Native Wasmtime AOT caches are intentionally excluded so untrusted machine code
/// is never stored in or loaded from `world.redb`.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ScriptRecord {
    /// Unique script/processor identifier.
    pub id: u64,
    /// World voxel coordinate of the processor block.
    pub pos: WorldPos,
    /// Installed compute chip tier.
    pub chip: ComputeChip,
    /// Editable UTF-8 source buffer shown in the UI.
    pub editor_buffer: Vec<u8>,
    /// Executable program (`Python` source or validated `Wasm` component bytes).
    pub program: ScriptProgram,
    /// Persistent script disk pages.
    pub disk_pages: Vec<ScriptDiskPageRecord>,
    /// Whether the processor is enabled.
    pub running: bool,
}

/// Persisted standalone machine record stored in `MACHINE_TABLE`.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct MachineRecord {
    /// World voxel coordinate of the machine.
    pub pos: WorldPos,
    /// Machine block material ID.
    pub material: MaterialId,
    /// Active recipe ID, if any.
    pub recipe: Option<u16>,
    /// Current recipe progress in ticks.
    pub progress: u32,
    /// Input item buffer.
    pub input_buffer: Vec<ItemStack>,
    /// Output item buffer.
    pub output_buffer: Vec<ItemStack>,
    /// Whether the machine is powered.
    pub powered: bool,
    /// Fixed-point machine temperature.
    pub temperature: u16,
}

/// Persisted chat message stored in `CHAT_TABLE` under a monotonic `u64` sequence key.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ChatRecord {
    /// Unix timestamp in milliseconds when the message was accepted by the server.
    pub unix_ms: u64,
    /// Full 32-byte Ed25519 public key of the sender.
    pub sender_pubkey: PlayerPubkey,
    /// Display name at send time.
    pub sender_name: String,
    /// UTF-8 message body.
    pub content: String,
}

/// Persisted player achievement unlocks and progress counters.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct PlayerAchievementRecord {
    /// Unlocked achievement IDs.
    pub unlocked: Vec<AchievementId>,
    /// Progress counters per achievement ID.
    pub progress: Vec<(AchievementId, u64)>,
}

/// Persisted creature needs in milli-units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Encode, Decode)]
pub struct CreatureNeedsRecord {
    /// Hunger milli-level.
    pub hunger_milli: u16,
    /// Thirst milli-level.
    pub thirst_milli: u16,
    /// Fear milli-level.
    pub fear_milli: u16,
    /// Fatigue milli-level.
    pub fatigue_milli: u16,
}

/// Persisted multi-voxel creature state stored in `CREATURE_TABLE`.
#[derive(Debug, Clone, PartialEq, Encode, Decode)]
pub struct CreatureRecord {
    /// Unique creature ID.
    pub id: u64,
    /// Species identifier key.
    pub species_name: String,
    /// Current pose.
    pub pose: ActorPose,
    /// Movement and sensor profile.
    pub profile: ActorProfile,
    /// Primary creature material ID.
    pub material: MaterialId,
    /// Home anchor coordinate.
    pub home: WorldPos,
    /// Current health.
    pub health: f32,
    /// Survival needs.
    pub needs: CreatureNeedsRecord,
    /// Current patrol waypoint index.
    pub patrol_index: usize,
    /// Procedural body variation parameters.
    pub variation: BodyVariation,
}

/// Persisted 5-slot armour and utility equipment worn by a player.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Encode, Decode)]
pub struct PlayerEquipmentRecord {
    /// Head/helmet slot.
    pub helmet: Option<ItemStack>,
    /// Chest/suit slot.
    pub suit: Option<ItemStack>,
    /// Legs slot.
    pub legs: Option<ItemStack>,
    /// Boots/feet slot.
    pub boots: Option<ItemStack>,
    /// Backpack utility slot.
    pub backpack: Option<ItemStack>,
}

/// Persisted SI `f32` survival stats for a player.
#[derive(Debug, Clone, Copy, PartialEq, Encode, Decode)]
pub struct PlayerStatsRecord {
    /// Health points (`0.0..=100.0`).
    pub health: f32,
    /// Satiation (`0.0..=100.0`).
    pub hunger: f32,
    /// Oxygen reserve (`0.0..=100.0`).
    pub oxygen: f32,
    /// Core body temperature in kelvin (nominal `310.15 K`).
    pub body_temperature_k: f32,
    /// Accumulated equivalent radiation dose in sieverts (Sv).
    pub radiation_sv: f32,
}

impl Default for PlayerStatsRecord {
    fn default() -> Self {
        Self {
            health: 100.0,
            hunger: 100.0,
            oxygen: 100.0,
            body_temperature_k: 310.15,
            radiation_sv: 0.0,
        }
    }
}

/// Persisted health and material of a single player body part.
#[derive(Debug, Clone, Copy, PartialEq, Encode, Decode)]
pub struct PlayerBodyPartRecord {
    /// Part health (`0.0` = destroyed).
    pub health: f32,
    /// Part material (flesh, bone, cybernetic).
    pub material: MaterialId,
}

impl PlayerBodyPartRecord {
    /// Constructs a body part record from health and material ID.
    #[must_use]
    pub const fn new(health: f32, material: MaterialId) -> Self {
        Self { health, material }
    }
}

/// Persisted 6-part body state for a player.
#[derive(Debug, Clone, Copy, PartialEq, Encode, Decode)]
pub struct PlayerBodyRecord {
    /// Head state.
    pub head: PlayerBodyPartRecord,
    /// Torso state.
    pub torso: PlayerBodyPartRecord,
    /// Left arm state.
    pub left_arm: PlayerBodyPartRecord,
    /// Right arm state.
    pub right_arm: PlayerBodyPartRecord,
    /// Left leg state.
    pub left_leg: PlayerBodyPartRecord,
    /// Right leg state.
    pub right_leg: PlayerBodyPartRecord,
}

impl PlayerBodyRecord {
    /// Creates a body record with identical initial state on all six parts.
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

/// Persisted player state stored in `PLAYER_TABLE` under `[u8; 32]` Ed25519 public key.
#[derive(Debug, Clone, PartialEq, Encode, Decode)]
pub struct PlayerRecord {
    /// World voxel position.
    pub position: WorldPos,
    /// Orientation quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
    /// Player inventory including hotbar and cursor stack.
    pub inventory: Inventory,
    /// Currently selected hotbar slot index.
    pub selected_slot: usize,
    /// 5-slot armour/utility equipment.
    pub equipment: PlayerEquipmentRecord,
    /// SI survival stats.
    pub stats: PlayerStatsRecord,
    /// Per-limb body state.
    pub body: PlayerBodyRecord,
    /// Saved blueprint identifiers or names.
    pub blueprints: Vec<String>,
    /// Unlocked technology node identifiers.
    pub tech_unlocked: Vec<String>,
    /// Achievement unlocks and counters.
    pub achievements: PlayerAchievementRecord,
}

/// World-coordinate key wrapper for scripts.
#[derive(Debug, Clone, PartialEq, Eq, Encode, Decode)]
pub struct ScriptKey {
    /// World voxel coordinate.
    pub pos: WorldPos,
}

/// Write-ahead log entry stored in `EVENT_TABLE` under a monotonic `u64` sequence key.
#[derive(Debug, Clone, PartialEq, Encode, Decode)]
pub struct WorldEvent {
    /// Authoritative simulation tick at which the event occurred.
    pub tick: u64,
    /// Event payload.
    pub kind: WorldEventKind,
}

/// Deterministic world mutation recorded in the `EVENT_TABLE` write-ahead log.
#[derive(Debug, Clone, PartialEq, Encode, Decode)]
pub enum WorldEventKind {
    /// Set a voxel's material, fluid, temperature (K), and pressure (Pa).
    SetVoxel {
        /// Absolute world coordinate.
        pos: WorldPos,
        /// Solid material ID (`0` = no solid block).
        material: MaterialId,
        /// Fluid/gas material ID (`0` = none).
        fluid_type: MaterialId,
        /// Normalized fluid/gas level (`0..=255`).
        fluid_level: u8,
        /// Temperature in kelvin.
        temperature_k: f32,
        /// Pressure in pascals.
        pressure_pa: f32,
    },
    /// Clear a voxel to vacuum.
    ClearVoxel {
        /// Absolute world coordinate.
        pos: WorldPos,
    },
    /// Update sparse sub-step latent heat accumulator at a world position.
    SetLatentHeat {
        /// Absolute world coordinate.
        pos: WorldPos,
        /// Enthalpy remainder in joules (`0.0` removes the entry).
        joules: f32,
    },
    /// Insert or update a block entity at a world position.
    SetBlockEntity {
        /// Absolute world coordinate.
        pos: WorldPos,
        /// Block entity payload.
        entity: BlockEntityRecord,
    },
    /// Remove a block entity at a world position.
    RemoveBlockEntity {
        /// Absolute world coordinate.
        pos: WorldPos,
    },
    /// Insert, update, or clear crop/soil state at a world position.
    SetAgriState {
        /// Absolute world coordinate.
        pos: WorldPos,
        /// Updated crop state, if any.
        crop: Option<CropStateRecord>,
        /// Updated soil state, if any.
        soil: Option<SoilStateRecord>,
    },
    /// Advance authoritative `world_tick`.
    TickAdvance {
        /// New authoritative tick value.
        world_tick: u64,
    },
    /// Executed player trade entry persisted for auditability.
    TradeExecuted {
        /// Seller Ed25519 public key.
        seller_pubkey: PlayerPubkey,
        /// Buyer Ed25519 public key.
        buyer_pubkey: PlayerPubkey,
        /// Traded item ID.
        item_id: u16,
        /// Quantity traded.
        count: u16,
        /// Total trade price.
        price: u64,
    },
}

/// Converts SI voxel parameters into a [`Voxel`].
#[must_use]
pub fn voxel_from_si(
    material: MaterialId,
    fluid_type: MaterialId,
    fluid_level: u8,
    temperature_k: f32,
    pressure_pa: f32,
) -> Voxel {
    // Current cosmos-core Voxel uses unscaled integer fields until #15 lands SI accessors.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let temp_u16 = temperature_k.clamp(0.0, f32::from(u16::MAX)).round() as u16;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let press_u16 = pressure_pa.clamp(0.0, f32::from(u16::MAX)).round() as u16;
    let fluid_u8 = u8::try_from(fluid_type).unwrap_or(u8::MAX);
    Voxel {
        material,
        fluid_type: fluid_u8,
        fluid_level,
        temperature: temp_u16,
        pressure: press_u16,
    }
}

/// Computes a deterministic `blake3` digest over a world's chunks, sparse overlays, and tick.
#[must_use]
#[allow(clippy::implicit_hasher)]
pub fn world_blake3_hash(
    world_tick: u64,
    world: &VoxelWorld,
    latent_heat: &FxHashMap<ChunkCoord, FxHashMap<LocalPos, f32>>,
    block_entities: &FxHashMap<ChunkCoord, ChunkBlockEntitiesRecord>,
    agri: &FxHashMap<ChunkCoord, ChunkAgriRecord>,
) -> blake3::Hash {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&world_tick.to_le_bytes());

    let mut chunks: Vec<_> = world.iter_chunks().collect();
    chunks.sort_by_key(|(coord, _)| (coord.x, coord.y, coord.z));

    hasher.update(&(chunks.len() as u64).to_le_bytes());
    for (coord, chunk) in chunks {
        hasher.update(&coord.x.to_le_bytes());
        hasher.update(&coord.y.to_le_bytes());
        hasher.update(&coord.z.to_le_bytes());
        for &m in chunk.material.as_slice() {
            hasher.update(&m.to_le_bytes());
        }
        match chunk.ext.as_deref() {
            Some(ext) => {
                hasher.update(&[1u8]);
                hasher.update(&ext.fluid_type);
                hasher.update(&ext.fluid_level);
                for &t in &ext.temperature {
                    hasher.update(&t.to_le_bytes());
                }
                for &p in &ext.pressure {
                    hasher.update(&p.to_le_bytes());
                }
            }
            None => {
                hasher.update(&[0u8]);
            }
        }
    }

    let mut latent_coords: Vec<_> = latent_heat
        .iter()
        .filter(|(_, entries)| !entries.is_empty())
        .collect();
    latent_coords.sort_by_key(|(c, _)| (c.x, c.y, c.z));
    hasher.update(&(latent_coords.len() as u64).to_le_bytes());
    for (coord, entries) in latent_coords {
        hasher.update(&chunk_coord_key(*coord));
        let mut sorted: Vec<_> = entries.iter().map(|(&p, &j)| (p, j)).collect();
        sorted.sort_by_key(|(p, _)| p.to_index());
        hasher.update(&(sorted.len() as u64).to_le_bytes());
        for (pos, joules) in sorted {
            hasher.update(&[pos.x, pos.y, pos.z]);
            hasher.update(&joules.to_bits().to_le_bytes());
        }
    }

    let mut be_coords: Vec<_> = block_entities
        .iter()
        .filter(|(_, be)| !be.entities.is_empty())
        .collect();
    be_coords.sort_by_key(|(c, _)| (c.x, c.y, c.z));
    hasher.update(&(be_coords.len() as u64).to_le_bytes());
    for (coord, be) in be_coords {
        hasher.update(&chunk_coord_key(*coord));
        let mut sorted: Vec<_> = be.entities.iter().map(|(&p, e)| (p, e.clone())).collect();
        sorted.sort_by_key(|(p, _)| p.to_index());
        let encoded = bitcode::encode(&sorted);
        hasher.update(&(encoded.len() as u64).to_le_bytes());
        hasher.update(&encoded);
    }

    let mut agri_coords: Vec<_> = agri
        .iter()
        .filter(|(_, a)| !a.crops.is_empty() || !a.soils.is_empty())
        .collect();
    agri_coords.sort_by_key(|(c, _)| (c.x, c.y, c.z));
    hasher.update(&(agri_coords.len() as u64).to_le_bytes());
    for (coord, a) in agri_coords {
        hasher.update(&chunk_coord_key(*coord));
        let mut crops: Vec<_> = a.crops.iter().map(|(&p, c)| (p, c.clone())).collect();
        crops.sort_by_key(|(p, _)| p.to_index());
        let mut soils: Vec<_> = a.soils.iter().map(|(&p, s)| (p, s.clone())).collect();
        soils.sort_by_key(|(p, _)| p.to_index());
        let encoded = bitcode::encode(&(crops, soils));
        hasher.update(&(encoded.len() as u64).to_le_bytes());
        hasher.update(&encoded);
    }

    hasher.finalize()
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{ChunkCoord, WorldPos};
    use cosmos_core::direction::Direction;
    use cosmos_core::item::{Inventory, ItemStack};
    use cosmos_core::script::{ComputeChip, PythonSource, ScriptProgram, WasmComponent};

    use super::{
        CHUNK_KEY_LEN, ChatRecord, ChunkRecord, CreatureNeedsRecord, CreatureRecord, MachineRecord,
        PLAYER_PUBKEY_LEN, PlayerAchievementRecord, PlayerBodyPartRecord, PlayerBodyRecord,
        PlayerEquipmentRecord, PlayerRecord, PlayerStatsRecord, ScriptKey, ScriptRecord,
        WORLD_POS_KEY_LEN, chunk_coord_from_key, chunk_coord_key, world_pos_from_key,
        world_pos_key,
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
            disk_pages: Vec::new(),
            running: false,
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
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
            disk_pages: Vec::new(),
            running: true,
        };
        let chat = ChatRecord {
            unix_ms: 42,
            sender_pubkey: [7u8; PLAYER_PUBKEY_LEN],
            sender_name: "lexoliu".to_owned(),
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
            rotation: [0.0, 0.0, 0.0, 1.0],
            inventory: Inventory::new(27),
            selected_slot: 3,
            equipment: PlayerEquipmentRecord::default(),
            stats: PlayerStatsRecord::default(),
            body: PlayerBodyRecord::uniform(PlayerBodyPartRecord::new(100.0, 1)),
            blueprints: vec!["starter_hut".to_owned()],
            tech_unlocked: vec!["smelting".to_owned()],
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

        assert_eq!(
            bitcode::decode::<ChunkRecord>(&bitcode::encode(&chunk)).expect("decode chunk"),
            chunk
        );
        assert_eq!(
            bitcode::decode::<ScriptRecord>(&bitcode::encode(&script)).expect("decode script"),
            script
        );
        assert_eq!(
            bitcode::decode::<ChatRecord>(&bitcode::encode(&chat)).expect("decode chat"),
            chat
        );
        assert_eq!(
            bitcode::decode::<MachineRecord>(&bitcode::encode(&machine)).expect("decode machine"),
            machine
        );
        assert_eq!(
            bitcode::decode::<CreatureRecord>(&bitcode::encode(&creature))
                .expect("decode creature"),
            creature
        );
        assert_eq!(
            bitcode::decode::<PlayerRecord>(&bitcode::encode(&player)).expect("decode player"),
            player
        );
        assert_eq!(
            bitcode::decode::<ScriptKey>(&bitcode::encode(&key)).expect("decode key"),
            key
        );
    }

    #[test]
    fn coordinate_keys_have_stable_width_and_full_i64_range() {
        let coord = ChunkCoord {
            x: -1024,
            y: 2048,
            z: i32::MIN,
        };
        let ckey = chunk_coord_key(coord);
        assert_eq!(ckey.len(), CHUNK_KEY_LEN);
        assert_eq!(chunk_coord_from_key(ckey), coord);

        let pos = WorldPos {
            x: i64::MIN + 7,
            y: 0,
            z: i64::MAX - 9,
        };
        let wkey = world_pos_key(pos);
        assert_eq!(wkey.len(), WORLD_POS_KEY_LEN);
        assert_eq!(world_pos_from_key(wkey), pos);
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
