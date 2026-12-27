//! Four-tier 128-chunk fauna LOD classification and deterministic freeze/restore records
//! ready for `CREATURE_TABLE` persistence (`specs/04b-vegetation-fauna-and-player-body.md`).

use bitcode::{Decode, Encode};
use cosmos_core::actor::{ActorPose, ActorProfile, MovementProfile, SensorProfile};
use cosmos_core::coord::WorldPos;
use cosmos_core::creature::BodyVariation;
use cosmos_core::direction::Direction;
use cosmos_core::voxel::MaterialId;
use cosmos_storage::{CreatureNeedsRecord, CreatureRecord};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::fauna::body::CreatureVariationInstance;
use crate::fauna::pathfinding::chunk_distance_between;
use crate::fauna::senses::CreatureNeeds;

/// Upper bound of Tier 0 (`Full` simulation) in chunks (`4 × 32 m = 128 m`).
pub const LOD_FULL_MAX_CHUNKS: f32 = 4.0;

/// Upper bound of Tier 1 (`Simplified` simulation) in chunks (`16 × 32 m = 512 m`).
pub const LOD_SIMPLIFIED_MAX_CHUNKS: f32 = 16.0;

/// Freeze/restore boundary in chunks (`128 × 32 m = 4 096 m`), matching both the LOD table
/// and despawn/freeze section of `specs/04b`.
pub const LOD_FREEZE_THRESHOLD_CHUNKS: f32 = 128.0;

/// Errors returned when decoding a [`CreatureFreezeRecord`] from `CREATURE_TABLE` bytes.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum FreezeCodecError {
    /// `bitcode` deserialization failed.
    #[error("failed to decode CreatureFreezeRecord: {0}")]
    Decode(String),
}

/// Physics fidelity level paired with each [`LodTier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PhysicsLod {
    /// Full multi-voxel `VoxelBody` collision and fracture.
    FullVoxelBody,
    /// Simplified bounding-box collision.
    SimplifiedAabb,
    /// Position-only kinematic update (no collision).
    PositionOnly,
    /// Deallocated while frozen in `CREATURE_TABLE`.
    None,
}

/// S64 rendering fidelity paired with each [`LodTier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RenderLod {
    /// Full S64 voxel detail.
    FullS64,
    /// S64 level-1 mip detail.
    S64L1,
    /// S64 level-0 coarse proxy.
    S64L0,
    /// Not rendered while frozen.
    None,
}

/// Four-tier distance LOD controlling AI tick frequency, physics, rendering, and freezing
/// (`specs/04b` Performance / LOD table).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LodTier {
    /// `0..=4` chunks (`<= 128 m`): AI every tick (20 Hz), full `VoxelBody`, full S64.
    Full,
    /// `4..=16` chunks (`<= 512 m`): AI every 4 ticks (5 Hz), simplified AABB, S64 L1.
    Simplified,
    /// `16..128` chunks (`< 4 096 m`): AI every 16 ticks (~1.25 Hz), position-only, S64 L0.
    Coarse,
    /// `>= 128` chunks (`>= 4 096 m`): frozen and serialized to `CREATURE_TABLE`.
    Frozen,
}

impl LodTier {
    /// Classifies a creature's LOD tier from its Euclidean chunk distance to the nearest player.
    #[must_use]
    pub fn from_chunk_distance(distance_chunks: f32) -> Self {
        if distance_chunks >= LOD_FREEZE_THRESHOLD_CHUNKS {
            Self::Frozen
        } else if distance_chunks > LOD_SIMPLIFIED_MAX_CHUNKS {
            Self::Coarse
        } else if distance_chunks > LOD_FULL_MAX_CHUNKS {
            Self::Simplified
        } else {
            Self::Full
        }
    }

    /// Classifies a creature's LOD tier given its position and all active player positions.
    ///
    /// When no players are present, returns [`Self::Frozen`].
    #[must_use]
    pub fn from_nearest_player(creature_pos: WorldPos, player_positions: &[WorldPos]) -> Self {
        let Some(min_chunks) = player_positions
            .iter()
            .map(|&p| chunk_distance_between(creature_pos, p))
            .reduce(f32::min)
        else {
            return Self::Frozen;
        };
        Self::from_chunk_distance(min_chunks)
    }

    /// AI evaluation interval in authoritative 20 Hz ticks (`None` when frozen).
    #[must_use]
    pub const fn ai_tick_interval(self) -> Option<u64> {
        match self {
            Self::Full => Some(1),
            Self::Simplified => Some(4),
            Self::Coarse => Some(16),
            Self::Frozen => None,
        }
    }

    /// Whether a creature at this LOD tier should run its AI tick on `tick` (deterministic
    /// phase spread by `creature_id` to balance frame load).
    #[must_use]
    pub const fn should_tick_ai(self, creature_id: u64, tick: u64) -> bool {
        match self.ai_tick_interval() {
            Some(1) => true,
            Some(interval) => tick.wrapping_add(creature_id).is_multiple_of(interval),
            None => false,
        }
    }

    /// Physics fidelity associated with this LOD tier.
    #[must_use]
    pub const fn physics_lod(self) -> PhysicsLod {
        match self {
            Self::Full => PhysicsLod::FullVoxelBody,
            Self::Simplified => PhysicsLod::SimplifiedAabb,
            Self::Coarse => PhysicsLod::PositionOnly,
            Self::Frozen => PhysicsLod::None,
        }
    }

    /// Rendering fidelity associated with this LOD tier.
    #[must_use]
    pub const fn render_lod(self) -> RenderLod {
        match self {
            Self::Full => RenderLod::FullS64,
            Self::Simplified => RenderLod::S64L1,
            Self::Coarse => RenderLod::S64L0,
            Self::Frozen => RenderLod::None,
        }
    }
}

/// Complete deterministic serialization payload for a creature frozen across the 128-chunk
/// boundary, ready for `bitcode` storage in `CREATURE_TABLE` (`specs/04b`, `specs/07`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Encode, Decode)]
pub struct CreatureFreezeRecord {
    /// Stable creature identifier (`CREATURE_TABLE` `u64` key).
    pub id: u64,
    /// Species name key in `CreatureRegistry`.
    pub species_name: String,
    /// Active behaviour DAG template name.
    pub behavior_name: String,
    /// Last authoritative world voxel position.
    pub position: WorldPos,
    /// Cardinal facing direction.
    pub facing: Direction,
    /// Eye height in metres.
    pub eye_height: f32,
    /// Linear velocity `[x, y, z]` in `m/s`.
    pub velocity: [f64; 3],
    /// Home/nest anchor position.
    pub home: WorldPos,
    /// Remaining health points.
    pub health: f32,
    /// Homeostatic needs snapshot.
    pub needs: CreatureNeeds,
    /// Current patrol waypoint index.
    pub patrol_index: usize,
    /// Deterministic procedural scale/colour variation sampled at spawn.
    pub variation: CreatureVariationInstance,
    /// Body voxel material ID.
    pub material: MaterialId,
    /// Sorted list of template-local voxel coordinates previously destroyed or severed.
    pub removed_voxels: Vec<[u8; 3]>,
    /// Authoritative tick when this creature entered the frozen state.
    pub frozen_at_tick: u64,
}

impl CreatureFreezeRecord {
    /// Encodes this record to canonical `bitcode` bytes for `CREATURE_TABLE`.
    #[must_use]
    pub fn encode_bitcode(&self) -> Vec<u8> {
        bitcode::encode(self)
    }

    /// Decodes a [`CreatureFreezeRecord`] from `bitcode` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FreezeCodecError::Decode`] if the byte payload is malformed.
    pub fn decode_bitcode(bytes: &[u8]) -> Result<Self, FreezeCodecError> {
        bitcode::decode(bytes).map_err(|err| FreezeCodecError::Decode(err.to_string()))
    }

    /// Computes a deterministic `blake3` checksum of the serialized creature state.
    #[must_use]
    pub fn state_digest(&self) -> [u8; 32] {
        *blake3::hash(&self.encode_bitcode()).as_bytes()
    }

    /// Converts into a [`cosmos_storage::CreatureRecord`] compatible with
    /// `StorageDatabase::replace_creatures` / `CREATURE_TABLE`.
    #[must_use]
    pub fn to_storage_record(
        &self,
        speed: f32,
        sight_range: f32,
        variation_def: BodyVariation,
    ) -> CreatureRecord {
        CreatureRecord {
            id: self.id,
            species_name: self.species_name.clone(),
            pose: ActorPose {
                position: self.position,
                facing: self.facing,
                eye_height: self.eye_height,
            },
            profile: ActorProfile {
                movement: MovementProfile {
                    speed,
                    can_translate: true,
                    can_step_over_solids: false,
                },
                sensors: SensorProfile {
                    sight_range,
                    interaction_range: 2.5,
                },
            },
            material: self.material,
            home: self.home,
            health: self.health,
            needs: self.needs.into(),
            patrol_index: self.patrol_index,
            variation: variation_def,
        }
    }
}

impl From<CreatureNeeds> for CreatureNeedsRecord {
    fn from(needs: CreatureNeeds) -> Self {
        Self {
            hunger_milli: unit_to_milli(needs.hunger),
            thirst_milli: unit_to_milli(needs.thirst),
            fear_milli: unit_to_milli(needs.fear),
            fatigue_milli: unit_to_milli(needs.fatigue),
        }
    }
}

impl From<CreatureNeedsRecord> for CreatureNeeds {
    fn from(record: CreatureNeedsRecord) -> Self {
        Self {
            hunger: f32::from(record.hunger_milli) / 1000.0,
            thirst: f32::from(record.thirst_milli) / 1000.0,
            fear: f32::from(record.fear_milli) / 1000.0,
            fatigue: f32::from(record.fatigue_milli) / 1000.0,
        }
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn unit_to_milli(value: f32) -> u16 {
    (value.clamp(0.0, 1.0) * 1000.0).round() as u16
}
