//! Sparse per-chunk block entity overlay types and deterministic serialization.
//!
//! Blocks carrying rich state beyond voxel material/fluid/thermal payload
//! (containers, script processors, machines, mechanical joints, market
//! terminals, signs, or named-slot compositions) live in a sparse
//! [`ChunkBlockEntities`] map allocated only on chunks that contain them.

use bitcode::{Decode, Encode};
use cosmos_core::coord::{CHUNK_SIZE, LocalPos};
use cosmos_core::item::{Inventory, ItemStack};
use cosmos_core::recipe::RecipeId;
use cosmos_core::script::{ComputeChip, ScriptProgram};
use cosmos_core::signal::SignalStrength;
use cosmos_core::voxel::MaterialId;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Per-chunk sparse overlay mapping chunk-local voxel coordinates to rich block state.
pub type ChunkBlockEntities = FxHashMap<LocalPos, BlockEntity>;

/// Persisted disk page attached to a scriptable processor block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct ScriptDiskPage {
    /// Logical page address.
    pub addr: u64,
    /// Raw page bytes.
    pub data: Vec<u8>,
}

/// Persisted state for a programmable processor block.
///
/// Native Wasmtime AOT caches are intentionally excluded so untrusted saves
/// never deserialize native machine code.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct ScriptState {
    /// Stable processor identifier.
    pub id: u64,
    /// Installed compute chip tier governing per-tick execution quotas.
    pub chip: ComputeChip,
    /// UTF-8 editable source buffer shown in the in-game editor.
    pub editor_buffer: Vec<u8>,
    /// Executable program payload (Python source or Wasm component bytes).
    pub program: ScriptProgram,
    /// Persisted processor storage pages.
    pub disk_pages: Vec<ScriptDiskPage>,
    /// Whether the processor is currently running.
    pub running: bool,
}

/// Persisted state for an industrial processing machine block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct MachineState {
    /// Structural material identifying the machine definition.
    pub material: MaterialId,
    /// Active recipe selected on this machine, if any.
    pub recipe: Option<RecipeId>,
    /// Completed tick progress toward the active recipe duration.
    pub progress: u32,
    /// Buffered input stacks waiting to be consumed.
    pub input_buffer: Vec<ItemStack>,
    /// Buffered output stacks waiting to be extracted.
    pub output_buffer: Vec<ItemStack>,
    /// Whether the machine is currently supplied with power.
    pub powered: bool,
    /// Operating temperature in SI kelvin (K).
    pub temperature_k: f32,
}

/// Mechanical actuator kind with SI motion limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub enum MechanicalKind {
    /// Linear piston with maximum extension in metres.
    Piston {
        /// Maximum piston extension in metres (1 voxel = 1 m).
        max_extension_m: u8,
    },
    /// Rotary motor with maximum angular velocity in rad/s.
    Motor {
        /// Maximum angular velocity in radians per second.
        max_angular_velocity_rad_per_s: f32,
    },
    /// Angular hinge with maximum deflection angle in radians.
    Hinge {
        /// Maximum hinge angle in radians.
        max_angle_rad: f32,
    },
    /// Continuous 360-degree rotator.
    Rotator,
}

/// Persisted state for a signal- or script-driven mechanical joint block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct MechanicalState {
    /// Mechanical actuator variant and physical limit.
    pub kind: MechanicalKind,
    /// Current control signal strength (`0..=15`).
    pub signal_input: SignalStrength,
    /// Current physical actuation value (metres, radians, or rad/s).
    pub current_value: f32,
    /// Target physical actuation value (metres, radians, or rad/s).
    pub target_value: f32,
}

/// Trade order direction on a player market terminal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub enum MarketOrderKind {
    /// Seller deposited items at an ask price.
    Sell,
    /// Buyer deposited currency at a bid price.
    Buy,
}

/// Single player-to-player order hosted on a market terminal block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct MarketOrder {
    /// Unique order identifier within the terminal or server.
    pub order_id: u64,
    /// Ed25519 public key of the player who posted the order.
    pub owner_pubkey: [u8; 32],
    /// Whether this is a buy or sell order.
    pub kind: MarketOrderKind,
    /// Item stack being bought or sold.
    pub item: ItemStack,
    /// Price per unit of currency.
    pub unit_price: u64,
}

/// Persisted state for an asynchronous trade market terminal block.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
pub struct MarketTerminalState {
    /// Optional Ed25519 public key of the terminal owner.
    pub owner_pubkey: Option<[u8; 32]>,
    /// Active buy/sell orders registered on this terminal.
    pub orders: Vec<MarketOrder>,
    /// Currency held in escrow for active buy orders.
    pub escrow_currency: u64,
}

/// Named-slot block entity composition for blocks hosting multiple stateful roles.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct CompositeBlockEntity {
    /// Optional container inventory slot.
    pub container: Option<Inventory>,
    /// Optional programmable processor slot.
    pub processor: Option<ScriptState>,
    /// Optional industrial machine slot.
    pub machine: Option<MachineState>,
    /// Optional mechanical joint slot.
    pub mechanical: Option<MechanicalState>,
    /// Optional market terminal slot.
    pub market_terminal: Option<MarketTerminalState>,
    /// Optional sign text slot.
    pub sign: Option<String>,
}

impl CompositeBlockEntity {
    /// Returns `true` if no named slots are populated.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.container.is_none()
            && self.processor.is_none()
            && self.machine.is_none()
            && self.mechanical.is_none()
            && self.market_terminal.is_none()
            && self.sign.is_none()
    }
}

/// Rich per-voxel state stored in a chunk's sparse [`ChunkBlockEntities`] overlay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub enum BlockEntity {
    /// Storage container holding an item inventory.
    Container(Inventory),
    /// Programmable script processor block.
    Processor(ScriptState),
    /// Industrial recipe machine block.
    Machine(MachineState),
    /// Signal- or script-driven mechanical joint block.
    Mechanical(MechanicalState),
    /// Player-to-player asynchronous trade terminal block.
    MarketTerminal(MarketTerminalState),
    /// Player-authored sign text.
    Sign(String),
    /// Multi-role block composing two or more named block-entity slots.
    Composite(Box<CompositeBlockEntity>),
}

/// Typed errors returned when decoding [`ChunkBlockEntities`] payloads.
#[derive(Debug, Error)]
pub enum BlockEntityCodecError {
    /// Bitcode deserialization failed.
    #[error("failed to decode block entities payload: {0}")]
    Bitcode(#[from] bitcode::Error),
    /// A decoded block entity coordinate lies outside `0..CHUNK_SIZE`.
    #[error("block entity local position ({x}, {y}, {z}) is out of chunk bounds 0..{CHUNK_SIZE}")]
    LocalPosOutOfBounds {
        /// Invalid local X coordinate.
        x: u8,
        /// Invalid local Y coordinate.
        y: u8,
        /// Invalid local Z coordinate.
        z: u8,
    },
    /// Two entries in a serialized record referenced the same `LocalPos`.
    #[error("duplicate block entity entry at local position ({x}, {y}, {z})")]
    DuplicateLocalPos {
        /// Duplicate local X coordinate.
        x: u8,
        /// Duplicate local Y coordinate.
        y: u8,
        /// Duplicate local Z coordinate.
        z: u8,
    },
    /// A decoded block entity contained a non-finite floating-point field (`NaN` or `±inf`).
    #[error("block entity at ({x}, {y}, {z}) has non-finite field `{field}`")]
    NonFiniteFloat {
        /// Name of the invalid floating-point field.
        field: &'static str,
        /// Local X coordinate.
        x: u8,
        /// Local Y coordinate.
        y: u8,
        /// Local Z coordinate.
        z: u8,
    },
}

/// Deterministic, index-sorted serializable representation of [`ChunkBlockEntities`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct ChunkBlockEntitiesRecord {
    /// Entries sorted in ascending `LocalPos::to_index()` order.
    pub entries: Vec<(LocalPos, BlockEntity)>,
}

impl ChunkBlockEntitiesRecord {
    /// Converts a [`ChunkBlockEntities`] map into a deterministically sorted record.
    #[must_use]
    pub fn from_map(entities: &ChunkBlockEntities) -> Self {
        let mut entries: Vec<(LocalPos, BlockEntity)> = entities
            .iter()
            .map(|(&pos, entity)| (pos, entity.clone()))
            .collect();
        entries.sort_unstable_by_key(|(pos, _)| pos.to_index());
        Self { entries }
    }

    /// Validates coordinates and field bounds and converts the record back into
    /// [`ChunkBlockEntities`].
    ///
    /// # Errors
    ///
    /// Returns [`BlockEntityCodecError::LocalPosOutOfBounds`] if any coordinate
    /// is outside `0..CHUNK_SIZE`, [`BlockEntityCodecError::DuplicateLocalPos`]
    /// if the same voxel appears more than once, or
    /// [`BlockEntityCodecError::NonFiniteFloat`] if any floating-point state
    /// field is `NaN` or infinite.
    pub fn into_map(self) -> Result<ChunkBlockEntities, BlockEntityCodecError> {
        let mut map =
            FxHashMap::with_capacity_and_hasher(self.entries.len(), rustc_hash::FxBuildHasher);
        for (pos, entity) in self.entries {
            if usize::from(pos.x) >= CHUNK_SIZE
                || usize::from(pos.y) >= CHUNK_SIZE
                || usize::from(pos.z) >= CHUNK_SIZE
            {
                return Err(BlockEntityCodecError::LocalPosOutOfBounds {
                    x: pos.x,
                    y: pos.y,
                    z: pos.z,
                });
            }
            validate_block_entity(pos, &entity)?;
            if map.insert(pos, entity).is_some() {
                return Err(BlockEntityCodecError::DuplicateLocalPos {
                    x: pos.x,
                    y: pos.y,
                    z: pos.z,
                });
            }
        }
        Ok(map)
    }
}

const fn check_finite(
    pos: LocalPos,
    field: &'static str,
    value: f32,
) -> Result<(), BlockEntityCodecError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(BlockEntityCodecError::NonFiniteFloat {
            field,
            x: pos.x,
            y: pos.y,
            z: pos.z,
        })
    }
}

const fn validate_machine(
    pos: LocalPos,
    machine: &MachineState,
) -> Result<(), BlockEntityCodecError> {
    check_finite(pos, "machine.temperature_k", machine.temperature_k)
}

fn validate_mechanical(
    pos: LocalPos,
    mechanical: &MechanicalState,
) -> Result<(), BlockEntityCodecError> {
    match mechanical.kind {
        MechanicalKind::Motor {
            max_angular_velocity_rad_per_s,
        } => check_finite(
            pos,
            "mechanical.kind.max_angular_velocity_rad_per_s",
            max_angular_velocity_rad_per_s,
        )?,
        MechanicalKind::Hinge { max_angle_rad } => {
            check_finite(pos, "mechanical.kind.max_angle_rad", max_angle_rad)?;
        }
        MechanicalKind::Piston { .. } | MechanicalKind::Rotator => {}
    }
    check_finite(pos, "mechanical.current_value", mechanical.current_value)?;
    check_finite(pos, "mechanical.target_value", mechanical.target_value)
}

fn validate_block_entity(pos: LocalPos, entity: &BlockEntity) -> Result<(), BlockEntityCodecError> {
    match entity {
        BlockEntity::Machine(machine) => validate_machine(pos, machine),
        BlockEntity::Mechanical(mechanical) => validate_mechanical(pos, mechanical),
        BlockEntity::Composite(composite) => {
            if let Some(machine) = &composite.machine {
                validate_machine(pos, machine)?;
            }
            if let Some(mechanical) = &composite.mechanical {
                validate_mechanical(pos, mechanical)?;
            }
            Ok(())
        }
        BlockEntity::Container(_)
        | BlockEntity::Processor(_)
        | BlockEntity::MarketTerminal(_)
        | BlockEntity::Sign(_) => Ok(()),
    }
}

/// Encodes [`ChunkBlockEntities`] deterministically with `bitcode`.
#[must_use]
pub fn encode_block_entities(entities: &ChunkBlockEntities) -> Vec<u8> {
    let record = ChunkBlockEntitiesRecord::from_map(entities);
    bitcode::encode(&record)
}

/// Decodes [`ChunkBlockEntities`] from `bitcode` bytes and validates coordinates.
///
/// # Errors
///
/// Returns [`BlockEntityCodecError`] if `bytes` cannot be decoded or contains
/// out-of-bounds or duplicate local coordinates.
pub fn decode_block_entities(bytes: &[u8]) -> Result<ChunkBlockEntities, BlockEntityCodecError> {
    let record: ChunkBlockEntitiesRecord = bitcode::decode(bytes)?;
    record.into_map()
}
