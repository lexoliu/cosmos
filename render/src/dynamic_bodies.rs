//! Dynamic `VoxelBody` GPU descriptors, BVH broadphase, and incremental S64 payload arena.
//!
//! Dynamic voxel bodies (ships, creatures, debris, mechanical sub-bodies,
//! projectiles, held tools) live completely outside the static `VoxelWorld`
//! chunk arena (`SceneArena`). Each body owns its own local-space S64 chunk(s)
//! uploaded into a persistent `dynamic_s64_words` storage buffer.
//!
//! Moving or rotating a body updates only its compact [`DynamicBodyGpu`]
//! descriptor and the flat BVH over active bodies — zero S64 rebuilds and zero
//! voxel payload uploads. Only voxel edits rebuild and re-upload a body's S64
//! payload slice.

use bytemuck::{Pod, Zeroable, cast_slice};
use cosmos_core::coord::{CHUNK_SIZE, CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};
use cosmos_core::voxel::MaterialId;
use rustc_hash::FxHashMap;
use thiserror::Error;

use crate::s64::{S64, S64Builder, S64Lod};
use crate::scene::SceneSample;

/// Maximum active dynamic bodies supported by the 16-bit G-buffer body tag
/// (`0` = static world, `1..=65535` = dynamic body slot + 1).
pub const MAX_DYNAMIC_BODIES: usize = 65_534;

/// Default initial payload capacity in `u64` words for dynamic body S64 trees (64 KiB).
pub const DEFAULT_DYNAMIC_S64_WORDS: usize = 8_192;

/// Default dynamic S64 GPU buffer budget (64 MiB).
pub const DEFAULT_DYNAMIC_S64_BUDGET_BYTES: usize = 64 * 1024 * 1024;

/// Bitflag: dynamic body participates in primary, GI, and reflection rays.
pub const DYNAMIC_BODY_FLAG_ACTIVE: u32 = 1 << 0;
/// Bitflag: dynamic body casts directional and volumetric shadows.
pub const DYNAMIC_BODY_FLAG_CAST_SHADOWS: u32 = 1 << 1;
/// Bitflag: dynamic body receives directional shadows.
pub const DYNAMIC_BODY_FLAG_RECEIVE_SHADOWS: u32 = 1 << 2;
/// Bitflag: body spans more than one `32^3` chunk; `payload_offset_u64` points
/// to a dense `dx * dy * dz` table of biased (`offset + 1`) `u32` chunk S64
/// payload offsets.
pub const DYNAMIC_BODY_FLAG_MULTI_CHUNK: u32 = 1 << 3;

/// Default flags for a visible, shadow-casting, shadow-receiving dynamic body.
pub const DYNAMIC_BODY_DEFAULT_FLAGS: u32 =
    DYNAMIC_BODY_FLAG_ACTIVE | DYNAMIC_BODY_FLAG_CAST_SHADOWS | DYNAMIC_BODY_FLAG_RECEIVE_SHADOWS;

/// BVH node kind marker: empty root (no active dynamic bodies).
pub const BVH_NODE_EMPTY: u32 = 0;
/// BVH node kind marker: interior split node referencing two children.
pub const BVH_NODE_INTERIOR: u32 = 1;
/// BVH node kind marker: leaf node referencing a contiguous slice of bodies.
pub const BVH_NODE_LEAF: u32 = 2;

/// Maximum bodies stored directly in a single BVH leaf node.
const BVH_LEAF_MAX_BODIES: usize = 2;

/// Power-of-two size classes in `u64` words (up to 16 384 u64 words = 128 KiB per block).
const SIZE_CLASSES_U64: [u32; 13] = [
    4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384,
];

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "CHUNK_SIZE is 32, which fits losslessly in i32"
)]
const CHUNK_AXIS: i32 = CHUNK_SIZE as i32;
const ROOT_CHILD_AXIS: i32 = 16;
const LEAF_AXIS: i32 = 4;
const UNIFORM_LEAF_FLAG_HI: u32 = 1 << 31;

/// Errors returned by dynamic body arena operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum DynamicBodyError {
    /// A single S64 payload or chunk table exceeded the largest arena block class.
    #[error("dynamic body payload ({words} u64 words) exceeds maximum arena block class")]
    PayloadTooLarge {
        /// Requested size in `u64` words.
        words: usize,
    },
    /// Growing the dynamic S64 arena would exceed its configured byte budget.
    #[error(
        "dynamic s64 arena budget exceeded: requested {requested_bytes} bytes > budget {budget_bytes} bytes"
    )]
    BudgetExceeded {
        /// Bytes needed after growth.
        requested_bytes: usize,
        /// Configured dynamic S64 arena budget in bytes.
        budget_bytes: usize,
    },
    /// Registering another body would exceed [`MAX_DYNAMIC_BODIES`].
    #[error("dynamic body count exceeded maximum supported capacity ({MAX_DYNAMIC_BODIES})")]
    TooManyBodies,
    /// Operation referenced a body identifier that is not currently registered.
    #[error("dynamic body {id} does not exist")]
    UnknownBody {
        /// Unregistered dynamic body identifier.
        id: u64,
    },
}

/// World-space rigid transform of a dynamic `VoxelBody` in SI metres.
///
/// Quaternion layout is `[x, y, z, w]` (unit quaternion, identity `[0, 0, 0, 1]`),
/// matching `glam::Quat` and `assets/shaders/common/scene.wgsl`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicBodyTransform {
    /// Body local origin in shared universe coordinates (metres).
    pub position_m: [f64; 3],
    /// Unit quaternion `[x, y, z, w]` rotating body-local vectors into world space.
    pub rotation: [f32; 4],
    /// Uniform edge length of each local body voxel in SI metres (`1.0` for standard bodies;
    /// e.g. `0.10..=0.14` for high-detail multi-voxel creature models).
    pub voxel_scale: f32,
    /// Source grid for detached terrain. Keeps foliage, grain and wind phase
    /// anchored to the same voxels as the surrounding, undisturbed world.
    pub terrain_origin: Option<WorldPos>,
}

impl Default for DynamicBodyTransform {
    fn default() -> Self {
        Self::from_translation([0.0; 3])
    }
}

impl DynamicBodyTransform {
    /// Construct a transform with a normalized orientation quaternion and unit `1.0 m` voxel scale.
    #[must_use]
    pub fn new(position_m: [f64; 3], rotation: [f32; 4]) -> Self {
        Self {
            rotation: quat_normalize(rotation),
            ..Self::from_translation(position_m)
        }
    }

    /// Returns a copy with a custom uniform local-voxel edge scale in SI metres (`> 0`).
    ///
    /// # Panics
    ///
    /// Panics if `voxel_scale` is non-finite or `<= 0.0`.
    #[must_use]
    pub fn with_scale(mut self, voxel_scale: f32) -> Self {
        assert!(
            voxel_scale.is_finite() && voxel_scale > 0.0,
            "dynamic body voxel_scale must be finite and positive, got {voxel_scale}"
        );
        self.voxel_scale = voxel_scale;
        self
    }

    /// Construct a pure translation transform with identity rotation.
    #[must_use]
    pub const fn from_translation(position_m: [f64; 3]) -> Self {
        Self {
            position_m,
            rotation: [0.0, 0.0, 0.0, 1.0],
            voxel_scale: 1.0,
            terrain_origin: None,
        }
    }

    /// Construct a rigid transform from a world position, rotation axis, and angle in radians.
    #[must_use]
    pub fn from_position_axis_angle(position_m: [f64; 3], axis: [f32; 3], angle_rad: f32) -> Self {
        Self {
            rotation: quat_from_axis_angle(axis, angle_rad),
            ..Self::from_translation(position_m)
        }
    }

    #[must_use]
    fn normalized(self) -> Self {
        let scale = if self.voxel_scale.is_finite() && self.voxel_scale > 0.0 {
            self.voxel_scale
        } else {
            1.0
        };
        Self {
            rotation: quat_normalize(self.rotation),
            voxel_scale: scale,
            ..self
        }
    }
}

/// Normalize a `[x, y, z, w]` quaternion, falling back to identity on zero length.
#[must_use]
pub fn quat_normalize(q: [f32; 4]) -> [f32; 4] {
    let len_sq = q[0].mul_add(q[0], q[1].mul_add(q[1], q[2].mul_add(q[2], q[3] * q[3])));
    if len_sq <= 1e-12 || !len_sq.is_finite() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let inv = 1.0 / len_sq.sqrt();
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

/// Conjugate (inverse) of a unit quaternion `[x, y, z, w]`.
#[must_use]
pub const fn quat_conj(q: [f32; 4]) -> [f32; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

/// Construct a unit quaternion from a rotation axis and angle in radians.
#[must_use]
pub fn quat_from_axis_angle(axis: [f32; 3], angle_rad: f32) -> [f32; 4] {
    let len = axis[0]
        .mul_add(axis[0], axis[1].mul_add(axis[1], axis[2] * axis[2]))
        .sqrt();
    if len <= 1e-8 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let inv = 1.0 / len;
    let half = 0.5 * angle_rad;
    let (s, c) = half.sin_cos();
    quat_normalize([axis[0] * inv * s, axis[1] * inv * s, axis[2] * inv * s, c])
}

/// Rotate a 3D vector by unit quaternion `[x, y, z, w]`.
/// Mirrors `quat_rotate` in `assets/shaders/common/scene.wgsl`.
#[must_use]
pub fn quat_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let qv = [q[0], q[1], q[2]];
    let tx = 2.0 * qv[1].mul_add(v[2], -(qv[2] * v[1]));
    let ty = 2.0 * qv[2].mul_add(v[0], -(qv[0] * v[2]));
    let tz = 2.0 * qv[0].mul_add(v[1], -(qv[1] * v[0]));
    let cx = qv[1].mul_add(tz, -(qv[2] * ty));
    let cy = qv[2].mul_add(tx, -(qv[0] * tz));
    let cz = qv[0].mul_add(ty, -(qv[1] * tx));
    [
        q[3].mul_add(tx, v[0]) + cx,
        q[3].mul_add(ty, v[1]) + cy,
        q[3].mul_add(tz, v[2]) + cz,
    ]
}

/// GPU-aligned descriptor for one active dynamic `VoxelBody` (192 bytes, 16-byte aligned).
///
/// Mirrors `DynamicBodyGpu` in `assets/shaders/common/scene.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct DynamicBodyGpu {
    /// `xyz` = camera-relative body origin (m), `w` = bounding sphere radius (m).
    pub pos_rel_radius: [f32; 4],
    /// Unit quaternion `[x, y, z, w]` rotating body-local -> world.
    pub rotation: [f32; 4],
    /// Conjugate unit quaternion `[-x, -y, -z, w]` rotating world -> body-local.
    pub inv_rotation: [f32; 4],
    /// `xyz` = previous-frame body origin relative to current camera (m), `w` = terrain source X relative to the camera voxel.
    pub prev_pos_rel_pad: [f32; 4],
    /// Previous-frame unit quaternion `[x, y, z, w]` for body-relative motion vectors.
    pub prev_rotation: [f32; 4],
    /// Tight camera-relative AABB min (`xyz`), `w` = terrain source Y relative to the camera voxel.
    pub world_aabb_min: [f32; 4],
    /// Tight camera-relative AABB max (`xyz`), `w` = terrain source Z relative to the camera voxel.
    pub world_aabb_max: [f32; 4],
    /// Tight body-local voxel AABB min (`xyz`), `w` = metres per local voxel.
    pub local_aabb_min: [f32; 4],
    /// Tight body-local voxel AABB max (`xyz`, integer metres as `f32`), `w` = 0.0.
    pub local_aabb_max: [f32; 4],
    /// `xyz` = minimum local `ChunkCoord`, `w` = low 32 bits of body ID.
    pub chunk_min_id: [i32; 4],
    /// `xyz` = local chunk grid dimensions (`dx, dy, dz >= 1`). Low byte of `w` holds
    /// flags, upper bytes hold optional signed-normalized RGB coat variation.
    pub grid_dims_flags: [u32; 4],
    /// `x` = `u64` word offset in `dynamic_s64_words`, `y` = GPU slot index, `z` = high 32 bits of body ID, `w` = detached terrain.
    pub payload_meta: [u32; 4],
}

impl DynamicBodyGpu {
    /// Inactive placeholder slot so GPU storage buffers always have non-zero size.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            pos_rel_radius: [0.0, 0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            inv_rotation: [0.0, 0.0, 0.0, 1.0],
            prev_pos_rel_pad: [0.0, 0.0, 0.0, 0.0],
            prev_rotation: [0.0, 0.0, 0.0, 1.0],
            world_aabb_min: [0.0, 0.0, 0.0, 0.0],
            world_aabb_max: [0.0, 0.0, 0.0, 0.0],
            local_aabb_min: [0.0, 0.0, 0.0, 0.0],
            local_aabb_max: [0.0, 0.0, 0.0, 0.0],
            chunk_min_id: [0, 0, 0, 0],
            grid_dims_flags: [1, 1, 1, 0],
            payload_meta: [0, 0, 0, 0],
        }
    }

    /// Previous-frame camera-relative position of a surface point currently at
    /// `curr_point_rel` on this body. Mirrors `dynamic_body_prev_pos_rel` in WGSL.
    #[must_use]
    pub fn prev_point_rel(&self, curr_point_rel: [f32; 3]) -> [f32; 3] {
        let rel = [
            curr_point_rel[0] - self.pos_rel_radius[0],
            curr_point_rel[1] - self.pos_rel_radius[1],
            curr_point_rel[2] - self.pos_rel_radius[2],
        ];
        let local = quat_rotate(self.inv_rotation, rel);
        let prev_rot = quat_rotate(self.prev_rotation, local);
        [
            self.prev_pos_rel_pad[0] + prev_rot[0],
            self.prev_pos_rel_pad[1] + prev_rot[1],
            self.prev_pos_rel_pad[2] + prev_rot[2],
        ]
    }

    /// World-space displacement (`curr - prev`) of a surface point on this body
    /// between the previous frame and the current frame, in metres.
    /// Mirrors `dynamic_body_world_displacement` in WGSL.
    #[must_use]
    pub fn world_displacement(&self, curr_point_rel: [f32; 3]) -> [f32; 3] {
        let prev = self.prev_point_rel(curr_point_rel);
        [
            curr_point_rel[0] - prev[0],
            curr_point_rel[1] - prev[1],
            curr_point_rel[2] - prev[2],
        ]
    }
}

/// GPU-aligned flat BVH node over active dynamic bodies (48 bytes, 16-byte aligned).
///
/// Mirrors `DynamicBvhNodeGpu` in `assets/shaders/common/scene.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct DynamicBvhNodeGpu {
    /// Camera-relative AABB min (`xyz`), `w` = 0.0.
    pub aabb_min: [f32; 4],
    /// Camera-relative AABB max (`xyz`), `w` = 0.0.
    pub aabb_max: [f32; 4],
    /// Nodes are stored in pre-order. `end` skips the whole subtree on a
    /// miss and the root's `end` bounds the active part of the GPU buffer.
    /// Interior: `[left_node, right_node, BVH_NODE_INTERIOR, end]`.
    /// Leaf: `[first_body, body_count, BVH_NODE_LEAF, end]`.
    /// Empty root: `[0, 0, BVH_NODE_EMPTY, 0]`.
    pub node_info: [u32; 4],
}

impl DynamicBvhNodeGpu {
    /// Empty placeholder BVH node indicating zero active dynamic bodies.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            aabb_min: [0.0, 0.0, 0.0, 0.0],
            aabb_max: [0.0, 0.0, 0.0, 0.0],
            node_info: [0, 0, BVH_NODE_EMPTY, 0],
        }
    }
}

/// Telemetry returned by [`GpuDynamicBodyManager::flush`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DynamicBodyFlushStats {
    /// Number of active dynamic bodies packed into the GPU descriptor buffer.
    pub active_bodies: usize,
    /// Number of nodes in the flat GPU BVH.
    pub bvh_nodes: usize,
    /// Number of body S64 chunks rebuilt since the previous flush.
    pub s64_rebuilds: usize,
    /// Bytes written to `dynamic_s64_words` during this flush (`0` on transform-only updates!).
    pub s64_dirty_bytes_uploaded: usize,
    /// Whether `dynamic_s64_words` required a full buffer reallocation/resync.
    pub s64_full_resync: bool,
    /// Bytes written to `dynamic_bodies` descriptor buffer during this flush.
    pub descriptor_bytes_uploaded: usize,
    /// Bytes written to `dynamic_bvh_nodes` during this flush.
    pub bvh_bytes_uploaded: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DirtyWordRange {
    start_u32: usize,
    end_u32: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct S64Allocation {
    offset_u64: u32,
    class_index: usize,
    used_u64: u32,
}

/// Persistent CPU-mirrored storage arena for dynamic body S64 payloads and
/// multi-chunk offset tables.
#[derive(Debug)]
struct DynamicS64Arena {
    words: Vec<u32>,
    bump_u64: usize,
    budget_bytes: usize,
    free_lists: [Vec<u32>; SIZE_CLASSES_U64.len()],
    dirty_ranges: Vec<DirtyWordRange>,
    full_sync_needed: bool,
}

impl DynamicS64Arena {
    fn new(initial_words_u64: usize, budget_bytes: usize) -> Self {
        let initial_u32 = initial_words_u64.max(16) * 2;
        Self {
            words: vec![0u32; initial_u32],
            bump_u64: 0,
            budget_bytes,
            free_lists: std::array::from_fn(|_| Vec::new()),
            dirty_ranges: Vec::new(),
            full_sync_needed: true,
        }
    }

    fn size_class_for(words_u64: usize) -> Result<usize, DynamicBodyError> {
        SIZE_CLASSES_U64
            .iter()
            .position(|&cap| cap as usize >= words_u64.max(1))
            .ok_or(DynamicBodyError::PayloadTooLarge { words: words_u64 })
    }

    fn alloc_u64(&mut self, words_u64: usize) -> Result<S64Allocation, DynamicBodyError> {
        let class_index = Self::size_class_for(words_u64)?;
        let offset_u64 = if let Some(reused) = self.free_lists[class_index].pop() {
            reused
        } else {
            let block_u64 = SIZE_CLASSES_U64[class_index] as usize;
            let offset = self.bump_u64;
            let new_bump = offset + block_u64;
            let required_u32 = new_bump * 2;
            if required_u32 > self.words.len() {
                let max_u32 = self.budget_bytes / std::mem::size_of::<u32>();
                if required_u32 > max_u32 {
                    return Err(DynamicBodyError::BudgetExceeded {
                        requested_bytes: required_u32 * std::mem::size_of::<u32>(),
                        budget_bytes: self.budget_bytes,
                    });
                }
                let grown = required_u32
                    .next_power_of_two()
                    .max(self.words.len() * 2)
                    .min(max_u32);
                self.words.resize(grown, 0);
                self.full_sync_needed = true;
                self.dirty_ranges.clear();
            }
            self.bump_u64 = new_bump;
            u32::try_from(offset).expect("dynamic s64 offset overflowed u32")
        };
        Ok(S64Allocation {
            offset_u64,
            class_index,
            used_u64: u32::try_from(words_u64).expect("dynamic s64 length overflowed u32"),
        })
    }

    fn free(&mut self, alloc: S64Allocation) {
        self.free_lists[alloc.class_index].push(alloc.offset_u64);
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "splitting u64 S64 word into low and high u32 halves is intentional"
    )]
    fn write_u64_slice(&mut self, offset_u64: u32, source: &[u64]) {
        let start_u32 = offset_u64 as usize * 2;
        for (i, &word) in source.iter().enumerate() {
            let dst = start_u32 + i * 2;
            self.words[dst] = word as u32;
            self.words[dst + 1] = (word >> 32) as u32;
        }
        self.record_dirty(start_u32, start_u32 + source.len() * 2);
    }

    fn write_u32_table(&mut self, offset_u64: u32, table: &[u32]) {
        let start_u32 = offset_u64 as usize * 2;
        self.words[start_u32..start_u32 + table.len()].copy_from_slice(table);
        let padded_len = table.len().next_multiple_of(2);
        if padded_len > table.len() {
            self.words[start_u32 + table.len()] = 0;
        }
        self.record_dirty(start_u32, start_u32 + padded_len);
    }

    fn record_dirty(&mut self, start_u32: usize, end_u32: usize) {
        if start_u32 < end_u32 && !self.full_sync_needed {
            self.dirty_ranges
                .push(DirtyWordRange { start_u32, end_u32 });
        }
    }

    fn take_full_sync_needed(&mut self) -> bool {
        let needed = self.full_sync_needed;
        self.full_sync_needed = false;
        if needed {
            self.dirty_ranges.clear();
        }
        needed
    }

    fn take_dirty_ranges(&mut self) -> Vec<DirtyWordRange> {
        if self.dirty_ranges.is_empty() {
            return Vec::new();
        }
        let mut ranges = std::mem::take(&mut self.dirty_ranges);
        ranges.sort_unstable_by_key(|r| (r.start_u32, r.end_u32));
        let mut merged: Vec<DirtyWordRange> = Vec::with_capacity(ranges.len());
        for range in ranges {
            if let Some(last) = merged.last_mut()
                && range.start_u32 <= last.end_u32
            {
                last.end_u32 = last.end_u32.max(range.end_u32);
                continue;
            }
            merged.push(range);
        }
        merged
    }

    fn words(&self) -> &[u32] {
        &self.words
    }

    const fn buffer_bytes(&self) -> usize {
        self.words.len() * std::mem::size_of::<u32>()
    }
}

#[derive(Debug)]
struct BodyChunkEntry {
    alloc: S64Allocation,
    local_min: [i32; 3],
    local_max: [i32; 3],
}

#[derive(Debug)]
struct BodyRecord {
    id: u64,
    transform: DynamicBodyTransform,
    prev_transform: DynamicBodyTransform,
    flags: u32,
    chunks: FxHashMap<ChunkCoord, BodyChunkEntry>,
    chunk_table_alloc: Option<S64Allocation>,
    chunk_min: [i32; 3],
    grid_dims: [u32; 3],
    local_aabb_min: [f32; 3],
    local_aabb_max: [f32; 3],
    payload_offset_u64: u32,
    has_voxels: bool,
}

/// CPU-side manager for dynamic `VoxelBody` instances, S64 payloads, and BVH broadphase.
///
/// Decoupled from `wgpu` so unit tests can validate layout, incremental updates,
/// BVH builds, and CPU-vs-GPU ray intersection parity without a device.
#[derive(Debug)]
pub struct DynamicBodyScene {
    arena: DynamicS64Arena,
    bodies: FxHashMap<u64, BodyRecord>,
    builder: S64Builder,
    descriptors: Vec<DynamicBodyGpu>,
    bvh_nodes: Vec<DynamicBvhNodeGpu>,
    descriptors_dirty: bool,
    last_camera_origin: [i64; 3],
    last_camera_offset: [f32; 3],
    pending_s64_rebuilds: usize,
}

impl Default for DynamicBodyScene {
    fn default() -> Self {
        Self::new(DEFAULT_DYNAMIC_S64_WORDS, DEFAULT_DYNAMIC_S64_BUDGET_BYTES)
    }
}

impl DynamicBodyScene {
    /// Create a dynamic body scene pre-sized for `initial_s64_words_u64` words
    /// and capped at `budget_bytes`.
    #[must_use]
    pub fn new(initial_s64_words_u64: usize, budget_bytes: usize) -> Self {
        Self {
            arena: DynamicS64Arena::new(initial_s64_words_u64, budget_bytes),
            bodies: FxHashMap::default(),
            builder: S64Builder::new(),
            descriptors: vec![DynamicBodyGpu::empty()],
            bvh_nodes: vec![DynamicBvhNodeGpu::empty()],
            descriptors_dirty: true,
            last_camera_origin: [0, 0, 0],
            last_camera_offset: [0.0, 0.0, 0.0],
            pending_s64_rebuilds: 0,
        }
    }

    /// Number of registered dynamic bodies (including empty ones).
    #[must_use]
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// Whether a body with `id` is registered.
    #[must_use]
    pub fn contains_body(&self, id: u64) -> bool {
        self.bodies.contains_key(&id)
    }

    /// Number of active bodies currently packed in the GPU descriptor table.
    #[must_use]
    pub fn active_body_count(&self) -> usize {
        if self
            .bvh_nodes
            .first()
            .map_or(BVH_NODE_EMPTY, |n| n.node_info[2])
            == BVH_NODE_EMPTY
        {
            0
        } else {
            self.descriptors.len()
        }
    }

    /// Packed GPU descriptors in BVH leaf order.
    #[must_use]
    pub fn descriptors(&self) -> &[DynamicBodyGpu] {
        &self.descriptors
    }

    /// Packed flat GPU BVH nodes.
    #[must_use]
    pub fn bvh_nodes(&self) -> &[DynamicBvhNodeGpu] {
        &self.bvh_nodes
    }

    /// Raw `dynamic_s64_words` storage buffer backing all dynamic body S64 trees.
    #[must_use]
    pub fn s64_words(&self) -> &[u32] {
        self.arena.words()
    }

    /// Current transform of body `id`, if registered.
    #[must_use]
    pub fn body_transform(&self, id: u64) -> Option<DynamicBodyTransform> {
        self.bodies.get(&id).map(|b| b.transform)
    }

    /// Insert or replace all voxel chunks of dynamic body `id`, building S64
    /// trees from dense `32^3` chunk material arrays.
    ///
    /// If `id` is new, its previous-frame transform is initialized to `transform`
    /// (zero initial motion vector). If `id` already exists, its previous-frame
    /// transform is carried over from its prior `transform`.
    ///
    /// # Errors
    ///
    /// Returns an error if the dynamic body count or S64 arena budget is exceeded.
    pub fn upsert_body_chunks<'a>(
        &mut self,
        id: u64,
        transform: DynamicBodyTransform,
        flags: u32,
        chunks: impl IntoIterator<Item = (ChunkCoord, &'a [MaterialId; CHUNK_VOLUME])>,
    ) -> Result<(), DynamicBodyError> {
        let mut built = Vec::new();
        for (coord, materials) in chunks {
            let Some((lmin, lmax)) = tight_chunk_voxel_bounds(materials) else {
                continue;
            };
            let s64 = self.builder.build_for_chunk_material(materials);
            self.pending_s64_rebuilds += 1;
            built.push((coord, s64, lmin, lmax));
        }
        self.upsert_body_prebuilt(id, transform, flags, built)
    }

    /// Insert or replace a dynamic body using pre-built [`S64`] chunks (e.g.
    /// built in parallel via `rayon`).
    ///
    /// # Errors
    ///
    /// Returns an error if the dynamic body count or S64 arena budget is exceeded.
    pub fn upsert_body_s64(
        &mut self,
        id: u64,
        transform: DynamicBodyTransform,
        flags: u32,
        chunks: impl IntoIterator<Item = (ChunkCoord, S64)>,
    ) -> Result<(), DynamicBodyError> {
        let mut built = Vec::new();
        for (coord, s64) in chunks {
            let Some((lmin, lmax)) = tight_s64_voxel_bounds(&s64) else {
                continue;
            };
            self.pending_s64_rebuilds += 1;
            built.push((coord, s64, lmin, lmax));
        }
        self.upsert_body_prebuilt(id, transform, flags, built)
    }

    fn upsert_body_prebuilt(
        &mut self,
        id: u64,
        transform: DynamicBodyTransform,
        flags: u32,
        built: Vec<(ChunkCoord, S64, [i32; 3], [i32; 3])>,
    ) -> Result<(), DynamicBodyError> {
        let is_new = !self.bodies.contains_key(&id);
        if is_new && self.bodies.len() >= MAX_DYNAMIC_BODIES {
            return Err(DynamicBodyError::TooManyBodies);
        }

        let clean_transform = transform.normalized();
        let prev_transform = self
            .bodies
            .get(&id)
            .map_or(clean_transform, |existing| existing.transform);

        // Free any previous S64 allocations for this body before reallocating
        // (reusing the same size-class blocks via the free-list).
        if let Some(old) = self.bodies.remove(&id) {
            self.free_body_allocations(&old);
        }

        let mut chunk_entries = FxHashMap::default();
        for (coord, s64, local_min, local_max) in built {
            let alloc = self.arena.alloc_u64(s64.data.len())?;
            self.arena.write_u64_slice(alloc.offset_u64, &s64.data);
            chunk_entries.insert(
                coord,
                BodyChunkEntry {
                    alloc,
                    local_min,
                    local_max,
                },
            );
        }

        let record = self.finalize_body_record(
            id,
            clean_transform,
            prev_transform,
            flags & !DYNAMIC_BODY_FLAG_MULTI_CHUNK,
            chunk_entries,
        )?;
        self.bodies.insert(id, record);
        self.descriptors_dirty = true;
        Ok(())
    }

    /// Incrementally update a single `32^3` chunk of an existing dynamic body,
    /// leaving all other chunks of that body (and all other bodies) untouched.
    ///
    /// # Errors
    ///
    /// Returns [`DynamicBodyError::UnknownBody`] if `id` is not registered or
    /// an arena error if the S64 budget or payload size class is exceeded.
    ///
    /// # Panics
    ///
    /// Panics if an S64 payload length overflows `u32`.
    pub fn upsert_body_chunk_materials(
        &mut self,
        id: u64,
        coord: ChunkCoord,
        materials: &[MaterialId; CHUNK_VOLUME],
    ) -> Result<(), DynamicBodyError> {
        if !self.bodies.contains_key(&id) {
            return Err(DynamicBodyError::UnknownBody { id });
        }

        let bounds = tight_chunk_voxel_bounds(materials);
        let new_s64 = bounds.map(|_| {
            self.pending_s64_rebuilds += 1;
            self.builder.build_for_chunk_material(materials)
        });

        let mut record = self.bodies.remove(&id).expect("checked contains_key above");
        if let Some(table_alloc) = record.chunk_table_alloc.take() {
            self.arena.free(table_alloc);
        }

        match (bounds, new_s64) {
            (Some((local_min, local_max)), Some(s64)) => {
                let new_class = DynamicS64Arena::size_class_for(s64.data.len())?;
                if let Some(existing) = record.chunks.get_mut(&coord)
                    && existing.alloc.class_index == new_class
                {
                    // In-place overwrite: zero allocation churn.
                    self.arena
                        .write_u64_slice(existing.alloc.offset_u64, &s64.data);
                    existing.alloc.used_u64 =
                        u32::try_from(s64.data.len()).expect("s64 length overflowed u32");
                    existing.local_min = local_min;
                    existing.local_max = local_max;
                } else {
                    if let Some(old) = record.chunks.remove(&coord) {
                        self.arena.free(old.alloc);
                    }
                    let alloc = self.arena.alloc_u64(s64.data.len())?;
                    self.arena.write_u64_slice(alloc.offset_u64, &s64.data);
                    record.chunks.insert(
                        coord,
                        BodyChunkEntry {
                            alloc,
                            local_min,
                            local_max,
                        },
                    );
                }
            }
            _ => {
                if let Some(old) = record.chunks.remove(&coord) {
                    self.arena.free(old.alloc);
                }
            }
        }

        let updated = self.finalize_body_record(
            record.id,
            record.transform,
            record.prev_transform,
            record.flags & !DYNAMIC_BODY_FLAG_MULTI_CHUNK,
            record.chunks,
        )?;
        self.bodies.insert(id, updated);
        self.descriptors_dirty = true;
        Ok(())
    }

    fn finalize_body_record(
        &mut self,
        id: u64,
        transform: DynamicBodyTransform,
        prev_transform: DynamicBodyTransform,
        base_flags: u32,
        chunks: FxHashMap<ChunkCoord, BodyChunkEntry>,
    ) -> Result<BodyRecord, DynamicBodyError> {
        if chunks.is_empty() {
            return Ok(BodyRecord {
                id,
                transform,
                prev_transform,
                flags: base_flags,
                chunks,
                chunk_table_alloc: None,
                chunk_min: [0, 0, 0],
                grid_dims: [1, 1, 1],
                local_aabb_min: [0.0, 0.0, 0.0],
                local_aabb_max: [0.0, 0.0, 0.0],
                payload_offset_u64: 0,
                has_voxels: false,
            });
        }

        let mut cmin = [i32::MAX; 3];
        let mut cmax = [i32::MIN; 3];
        let mut vmin = [i32::MAX; 3];
        let mut vmax = [i32::MIN; 3];

        for (&coord, entry) in &chunks {
            cmin[0] = cmin[0].min(coord.x);
            cmin[1] = cmin[1].min(coord.y);
            cmin[2] = cmin[2].min(coord.z);
            cmax[0] = cmax[0].max(coord.x);
            cmax[1] = cmax[1].max(coord.y);
            cmax[2] = cmax[2].max(coord.z);

            let base = [
                coord.x * CHUNK_AXIS,
                coord.y * CHUNK_AXIS,
                coord.z * CHUNK_AXIS,
            ];
            for axis in 0..3 {
                vmin[axis] = vmin[axis].min(base[axis] + entry.local_min[axis]);
                vmax[axis] = vmax[axis].max(base[axis] + entry.local_max[axis]);
            }
        }

        let dx = u32::try_from(cmax[0] - cmin[0] + 1).expect("grid dim x overflowed");
        let dy = u32::try_from(cmax[1] - cmin[1] + 1).expect("grid dim y overflowed");
        let dz = u32::try_from(cmax[2] - cmin[2] + 1).expect("grid dim z overflowed");
        let total_slots = (dx as usize) * (dy as usize) * (dz as usize);

        let (payload_offset_u64, chunk_table_alloc, multi_chunk) = if total_slots == 1 {
            let entry = chunks.values().next().expect("non-empty chunks");
            (entry.alloc.offset_u64, None, false)
        } else {
            let mut table = vec![0u32; total_slots];
            for (&coord, entry) in &chunks {
                let lx = usize::try_from(coord.x - cmin[0]).expect("rel chunk x >= 0");
                let ly = usize::try_from(coord.y - cmin[1]).expect("rel chunk y >= 0");
                let lz = usize::try_from(coord.z - cmin[2]).expect("rel chunk z >= 0");
                let idx = lx + ly * (dx as usize) + lz * (dx as usize) * (dy as usize);
                table[idx] = entry.alloc.offset_u64 + 1;
            }
            let table_words_u64 = total_slots.div_ceil(2);
            let alloc = self.arena.alloc_u64(table_words_u64)?;
            self.arena.write_u32_table(alloc.offset_u64, &table);
            (alloc.offset_u64, Some(alloc), true)
        };

        let flags = if multi_chunk {
            base_flags | DYNAMIC_BODY_FLAG_MULTI_CHUNK
        } else {
            base_flags & !DYNAMIC_BODY_FLAG_MULTI_CHUNK
        };

        #[expect(
            clippy::cast_precision_loss,
            reason = "body-local voxel bounds are compact integer coordinates well within f32 mantissa"
        )]
        let (local_aabb_min, local_aabb_max) = (
            [vmin[0] as f32, vmin[1] as f32, vmin[2] as f32],
            [vmax[0] as f32, vmax[1] as f32, vmax[2] as f32],
        );

        Ok(BodyRecord {
            id,
            transform,
            prev_transform,
            flags,
            chunks,
            chunk_table_alloc,
            chunk_min: cmin,
            grid_dims: [dx, dy, dz],
            local_aabb_min,
            local_aabb_max,
            payload_offset_u64,
            has_voxels: true,
        })
    }

    fn free_body_allocations(&mut self, record: &BodyRecord) {
        if let Some(table_alloc) = record.chunk_table_alloc {
            self.arena.free(table_alloc);
        }
        for entry in record.chunks.values() {
            self.arena.free(entry.alloc);
        }
    }

    /// Update ONLY the rigid transform of body `id` (zero S64 rebuild, zero
    /// voxel payload upload). The previous frame's transform is recorded
    /// automatically for body-relative motion vectors.
    ///
    /// # Errors
    ///
    /// Returns [`DynamicBodyError::UnknownBody`] if `id` is not registered.
    pub fn set_body_transform(
        &mut self,
        id: u64,
        transform: DynamicBodyTransform,
    ) -> Result<(), DynamicBodyError> {
        let Some(record) = self.bodies.get_mut(&id) else {
            return Err(DynamicBodyError::UnknownBody { id });
        };
        record.prev_transform = record.transform;
        record.transform = transform.normalized();
        self.descriptors_dirty = true;
        Ok(())
    }

    /// Update both current and explicit previous-frame transforms of body `id`
    /// (zero S64 rebuild), useful when applying an authoritative `RenderSnapshot`.
    ///
    /// # Errors
    ///
    /// Returns [`DynamicBodyError::UnknownBody`] if `id` is not registered.
    pub fn set_body_transforms(
        &mut self,
        id: u64,
        current: DynamicBodyTransform,
        previous: DynamicBodyTransform,
    ) -> Result<(), DynamicBodyError> {
        let Some(record) = self.bodies.get_mut(&id) else {
            return Err(DynamicBodyError::UnknownBody { id });
        };
        record.transform = current.normalized();
        record.prev_transform = previous.normalized();
        self.descriptors_dirty = true;
        Ok(())
    }

    /// Update body flags (active / shadow casting / shadow receiving) without
    /// touching its S64 payload.
    ///
    /// # Errors
    ///
    /// Returns [`DynamicBodyError::UnknownBody`] if `id` is not registered.
    pub fn set_body_flags(&mut self, id: u64, flags: u32) -> Result<(), DynamicBodyError> {
        let Some(record) = self.bodies.get_mut(&id) else {
            return Err(DynamicBodyError::UnknownBody { id });
        };
        let multi = record.flags & DYNAMIC_BODY_FLAG_MULTI_CHUNK;
        record.flags = (flags & !DYNAMIC_BODY_FLAG_MULTI_CHUNK) | multi;
        self.descriptors_dirty = true;
        Ok(())
    }

    /// Remove dynamic body `id`, recycling all of its S64 arena blocks.
    pub fn remove_body(&mut self, id: u64) -> bool {
        let Some(old) = self.bodies.remove(&id) else {
            return false;
        };
        self.free_body_allocations(&old);
        self.descriptors_dirty = true;
        true
    }

    /// Rebuild camera-relative [`DynamicBodyGpu`] descriptors and the flat BVH
    /// when transforms, membership, or camera position changed.
    ///
    /// Returns `true` if descriptors/BVH were rebuilt and need upload.
    pub fn prepare_for_camera(
        &mut self,
        camera_origin_m: [i64; 3],
        camera_offset_m: [f32; 3],
    ) -> bool {
        let offset_changed = self
            .last_camera_offset
            .iter()
            .zip(camera_offset_m.iter())
            .any(|(a, b)| a.to_bits() != b.to_bits());
        let camera_changed = self.last_camera_origin != camera_origin_m || offset_changed;
        if !self.descriptors_dirty && !camera_changed {
            return false;
        }

        self.last_camera_origin = camera_origin_m;
        self.last_camera_offset = camera_offset_m;
        self.descriptors_dirty = false;

        #[expect(
            clippy::cast_precision_loss,
            reason = "world camera coordinates fit within f64's 53-bit integer precision for planetary scales"
        )]
        let cam_m = [
            camera_origin_m[0] as f64 + f64::from(camera_offset_m[0]),
            camera_origin_m[1] as f64 + f64::from(camera_offset_m[1]),
            camera_origin_m[2] as f64 + f64::from(camera_offset_m[2]),
        ];

        // Sort by body ID for deterministic descriptor & BVH layout across runs.
        let mut active: Vec<&BodyRecord> = self
            .bodies
            .values()
            .filter(|b| b.has_voxels && (b.flags & DYNAMIC_BODY_FLAG_ACTIVE) != 0)
            .collect();
        active.sort_unstable_by_key(|b| b.id);

        if active.is_empty() {
            let already_empty = self.descriptors.len() == 1
                && self.descriptors[0].grid_dims_flags[3] == 0
                && self.bvh_nodes.len() == 1
                && self.bvh_nodes[0].node_info[2] == BVH_NODE_EMPTY;
            if already_empty {
                return false;
            }
            self.descriptors.clear();
            self.descriptors.push(DynamicBodyGpu::empty());
            self.bvh_nodes.clear();
            self.bvh_nodes.push(DynamicBvhNodeGpu::empty());
            return true;
        }

        let mut unsorted: Vec<DynamicBodyGpu> = Vec::with_capacity(active.len());
        for body in active {
            unsorted.push(build_body_gpu(body, cam_m, camera_origin_m));
        }

        let (ordered_bodies, bvh_nodes) = build_bvh(unsorted);
        self.descriptors = ordered_bodies;
        self.bvh_nodes = bvh_nodes;
        true
    }

    /// CPU reference view mirroring `assets/shaders/common/scene.wgsl` dynamic
    /// body traversal (used to verify shader math and BVH traversal parity).
    #[must_use]
    pub fn cpu_view(&self) -> DynamicBodySceneView<'_> {
        DynamicBodySceneView {
            bodies: &self.descriptors,
            bvh_nodes: &self.bvh_nodes,
            s64_words: self.arena.words(),
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "camera-relative offsets are intentionally narrowed to f32 for GPU shaders and body ID low 32 bits are stored for diagnostics"
)]
fn build_body_gpu(body: &BodyRecord, cam_m: [f64; 3], camera_voxel: [i64; 3]) -> DynamicBodyGpu {
    // Subtract on the shared integer grid before narrowing the three offsets
    // into the unused lanes of the GPU descriptor.
    #[expect(
        clippy::cast_precision_loss,
        reason = "visible terrain offsets fit the exact integer range of f32"
    )]
    let source = body.transform.terrain_origin.map_or([0.0; 3], |p| {
        [
            (p.x - camera_voxel[0]) as f32,
            (p.y - camera_voxel[1]) as f32,
            (p.z - camera_voxel[2]) as f32,
        ]
    });
    let pos_rel = [
        (body.transform.position_m[0] - cam_m[0]) as f32,
        (body.transform.position_m[1] - cam_m[1]) as f32,
        (body.transform.position_m[2] - cam_m[2]) as f32,
    ];
    let prev_pos_rel = [
        (body.prev_transform.position_m[0] - cam_m[0]) as f32,
        (body.prev_transform.position_m[1] - cam_m[1]) as f32,
        (body.prev_transform.position_m[2] - cam_m[2]) as f32,
    ];
    let rot = quat_normalize(body.transform.rotation);
    let inv_rot = quat_conj(rot);
    let prev_rot = quat_normalize(body.prev_transform.rotation);

    let scale = if body.transform.voxel_scale.is_finite() && body.transform.voxel_scale > 0.0 {
        body.transform.voxel_scale
    } else {
        1.0
    };
    let scaled_lmin = [
        body.local_aabb_min[0] * scale,
        body.local_aabb_min[1] * scale,
        body.local_aabb_min[2] * scale,
    ];
    let scaled_lmax = [
        body.local_aabb_max[0] * scale,
        body.local_aabb_max[1] * scale,
        body.local_aabb_max[2] * scale,
    ];
    let (wmin, wmax, radius) = rotated_world_aabb(pos_rel, rot, scaled_lmin, scaled_lmax);

    DynamicBodyGpu {
        pos_rel_radius: [pos_rel[0], pos_rel[1], pos_rel[2], radius],
        rotation: rot,
        inv_rotation: inv_rot,
        prev_pos_rel_pad: [prev_pos_rel[0], prev_pos_rel[1], prev_pos_rel[2], source[0]],
        prev_rotation: prev_rot,
        world_aabb_min: [wmin[0], wmin[1], wmin[2], source[1]],
        world_aabb_max: [wmax[0], wmax[1], wmax[2], source[2]],
        local_aabb_min: [
            body.local_aabb_min[0],
            body.local_aabb_min[1],
            body.local_aabb_min[2],
            scale,
        ],
        local_aabb_max: [
            body.local_aabb_max[0],
            body.local_aabb_max[1],
            body.local_aabb_max[2],
            0.0,
        ],
        chunk_min_id: [
            body.chunk_min[0],
            body.chunk_min[1],
            body.chunk_min[2],
            body.id as i32,
        ],
        grid_dims_flags: [
            body.grid_dims[0],
            body.grid_dims[1],
            body.grid_dims[2],
            body.flags,
        ],
        payload_meta: [
            body.payload_offset_u64,
            0,
            (body.id >> 32) as u32,
            u32::from(body.transform.terrain_origin.is_some()),
        ],
    }
}

/// Compute tight camera-relative world AABB and bounding sphere radius for a
/// rotated local-space box `[lmin, lmax]`.
#[must_use]
pub fn rotated_world_aabb(
    pos_rel: [f32; 3],
    rot: [f32; 4],
    lmin: [f32; 3],
    lmax: [f32; 3],
) -> ([f32; 3], [f32; 3], f32) {
    let center_local = [
        lmin[0].midpoint(lmax[0]),
        lmin[1].midpoint(lmax[1]),
        lmin[2].midpoint(lmax[2]),
    ];
    let half = [
        0.5 * (lmax[0] - lmin[0]),
        0.5 * (lmax[1] - lmin[1]),
        0.5 * (lmax[2] - lmin[2]),
    ];
    let center_rot = quat_rotate(rot, center_local);
    let center_world = [
        pos_rel[0] + center_rot[0],
        pos_rel[1] + center_rot[1],
        pos_rel[2] + center_rot[2],
    ];
    let ex = quat_rotate(rot, [half[0], 0.0, 0.0]);
    let ey = quat_rotate(rot, [0.0, half[1], 0.0]);
    let ez = quat_rotate(rot, [0.0, 0.0, half[2]]);
    let ext = [
        ex[0].abs() + ey[0].abs() + ez[0].abs() + 1e-4,
        ex[1].abs() + ey[1].abs() + ez[1].abs() + 1e-4,
        ex[2].abs() + ey[2].abs() + ez[2].abs() + 1e-4,
    ];
    let wmin = [
        center_world[0] - ext[0],
        center_world[1] - ext[1],
        center_world[2] - ext[2],
    ];
    let wmax = [
        center_world[0] + ext[0],
        center_world[1] + ext[1],
        center_world[2] + ext[2],
    ];
    let radius = half[0]
        .mul_add(half[0], half[1].mul_add(half[1], half[2] * half[2]))
        .sqrt();
    (wmin, wmax, radius)
}

fn build_bvh(mut bodies: Vec<DynamicBodyGpu>) -> (Vec<DynamicBodyGpu>, Vec<DynamicBvhNodeGpu>) {
    let count = bodies.len();
    let mut nodes = Vec::with_capacity(count * 2);
    build_bvh_recursive(&mut bodies, 0, count, &mut nodes);
    for (slot, body) in bodies.iter_mut().enumerate() {
        body.payload_meta[1] = u32::try_from(slot).expect("body slot overflowed u32");
    }
    (bodies, nodes)
}

fn build_bvh_recursive(
    bodies: &mut [DynamicBodyGpu],
    start: usize,
    end: usize,
    nodes: &mut Vec<DynamicBvhNodeGpu>,
) -> u32 {
    let node_index = u32::try_from(nodes.len()).expect("bvh node count overflowed u32");
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    let mut cmin = [f32::INFINITY; 3];
    let mut cmax = [f32::NEG_INFINITY; 3];

    for body in &bodies[start..end] {
        for axis in 0..3 {
            bmin[axis] = bmin[axis].min(body.world_aabb_min[axis]);
            bmax[axis] = bmax[axis].max(body.world_aabb_max[axis]);
            let c = body.world_aabb_min[axis].midpoint(body.world_aabb_max[axis]);
            cmin[axis] = cmin[axis].min(c);
            cmax[axis] = cmax[axis].max(c);
        }
    }

    let count = end - start;
    if count <= BVH_LEAF_MAX_BODIES {
        nodes.push(DynamicBvhNodeGpu {
            aabb_min: [bmin[0], bmin[1], bmin[2], 0.0],
            aabb_max: [bmax[0], bmax[1], bmax[2], 0.0],
            node_info: [
                u32::try_from(start).expect("leaf start overflowed u32"),
                u32::try_from(count).expect("leaf count overflowed u32"),
                BVH_NODE_LEAF,
                node_index + 1,
            ],
        });
        return node_index;
    }

    // Write each subtree in a contiguous range starting at its parent.
    nodes.push(DynamicBvhNodeGpu::empty());

    let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };

    let mid = start + count / 2;
    bodies[start..end].select_nth_unstable_by(mid - start, |a, b| {
        let ca = a.world_aabb_min[axis] + a.world_aabb_max[axis];
        let cb = b.world_aabb_min[axis] + b.world_aabb_max[axis];
        ca.total_cmp(&cb)
    });

    let left = build_bvh_recursive(bodies, start, mid, nodes);
    let right = build_bvh_recursive(bodies, mid, end, nodes);

    nodes[node_index as usize] = DynamicBvhNodeGpu {
        aabb_min: [bmin[0], bmin[1], bmin[2], 0.0],
        aabb_max: [bmax[0], bmax[1], bmax[2], 0.0],
        node_info: [
            left,
            right,
            BVH_NODE_INTERIOR,
            u32::try_from(nodes.len()).expect("bvh node count overflowed u32"),
        ],
    };
    node_index
}

fn tight_chunk_voxel_bounds(
    materials: &[MaterialId; CHUNK_VOLUME],
) -> Option<([i32; 3], [i32; 3])> {
    let mut min = [i32::MAX; 3];
    let mut max = [i32::MIN; 3];
    let mut any = false;
    for (idx, &mat) in materials.iter().enumerate() {
        if mat == 0 {
            continue;
        }
        any = true;
        let local = LocalPos::from_index(idx);
        let x = i32::from(local.x);
        let y = i32::from(local.y);
        let z = i32::from(local.z);
        min[0] = min[0].min(x);
        min[1] = min[1].min(y);
        min[2] = min[2].min(z);
        max[0] = max[0].max(x + 1);
        max[1] = max[1].max(y + 1);
        max[2] = max[2].max(z + 1);
    }
    any.then_some((min, max))
}

fn tight_s64_voxel_bounds(s64: &S64) -> Option<([i32; 3], [i32; 3])> {
    if s64.data.is_empty() || s64.data[0].trailing_zeros() >= 8 {
        return None;
    }
    let mut min = [i32::MAX; 3];
    let mut max = [i32::MIN; 3];
    let mut any = false;
    for z in 0..32u8 {
        for y in 0..32u8 {
            for x in 0..32u8 {
                if s64.query(LocalPos::new(x, y, z)) != 0 {
                    any = true;
                    min[0] = min[0].min(i32::from(x));
                    min[1] = min[1].min(i32::from(y));
                    min[2] = min[2].min(i32::from(z));
                    max[0] = max[0].max(i32::from(x) + 1);
                    max[1] = max[1].max(i32::from(y) + 1);
                    max[2] = max[2].max(i32::from(z) + 1);
                }
            }
        }
    }
    any.then_some((min, max))
}

/// GPU-backed dynamic `VoxelBody` manager owning the `dynamic_bodies`,
/// `dynamic_bvh_nodes`, and persistent `dynamic_s64_words` storage buffers.
#[derive(Debug)]
pub struct GpuDynamicBodyManager {
    scene: DynamicBodyScene,
    bodies_buffer: wgpu::Buffer,
    bvh_buffer: wgpu::Buffer,
    s64_buffer: wgpu::Buffer,
    last_flush: DynamicBodyFlushStats,
}

impl GpuDynamicBodyManager {
    /// Create an empty GPU dynamic body manager with valid sentinel buffers.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_scene(device, DynamicBodyScene::default())
    }

    /// Create a GPU dynamic body manager initialized from `scene`.
    #[must_use]
    pub fn with_scene(device: &wgpu::Device, scene: DynamicBodyScene) -> Self {
        let bodies_buffer =
            Self::create_storage_buffer(device, "dynamic bodies", cast_slice(scene.descriptors()));
        let bvh_buffer =
            Self::create_storage_buffer(device, "dynamic bvh nodes", cast_slice(scene.bvh_nodes()));
        let s64_buffer =
            Self::create_storage_buffer(device, "dynamic s64 words", cast_slice(scene.s64_words()));
        Self {
            scene,
            bodies_buffer,
            bvh_buffer,
            s64_buffer,
            last_flush: DynamicBodyFlushStats::default(),
        }
    }

    fn create_storage_buffer(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
        let size = (bytes.len().max(16) as u64).next_multiple_of(4);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        {
            let mut mapped = buffer.slice(..).get_mapped_range_mut();
            mapped[..bytes.len()].copy_from_slice(bytes);
        }
        buffer.unmap();
        buffer
    }

    /// GPU storage buffer bound to `@binding(16)` (`dynamic_bodies`).
    #[must_use]
    pub const fn bodies_buffer(&self) -> &wgpu::Buffer {
        &self.bodies_buffer
    }

    /// GPU storage buffer bound to `@binding(17)` (`dynamic_bvh_nodes`).
    #[must_use]
    pub const fn bvh_buffer(&self) -> &wgpu::Buffer {
        &self.bvh_buffer
    }

    /// GPU storage buffer bound to `@binding(18)` (`dynamic_s64_words`).
    #[must_use]
    pub const fn s64_buffer(&self) -> &wgpu::Buffer {
        &self.s64_buffer
    }

    /// Read-only access to the CPU-side dynamic body scene.
    #[must_use]
    pub const fn scene(&self) -> &DynamicBodyScene {
        &self.scene
    }

    /// Mutable access to the CPU-side dynamic body scene.
    pub const fn scene_mut(&mut self) -> &mut DynamicBodyScene {
        &mut self.scene
    }

    /// Upload and rebuild statistics from the most recent [`Self::flush`].
    #[must_use]
    pub const fn last_flush_stats(&self) -> DynamicBodyFlushStats {
        self.last_flush
    }

    /// Number of currently active dynamic bodies in the GPU BVH.
    #[must_use]
    pub fn active_body_count(&self) -> u32 {
        u32::try_from(
            self.scene
                .bodies
                .values()
                .filter(|b| b.has_voxels && (b.flags & DYNAMIC_BODY_FLAG_ACTIVE) != 0)
                .count(),
        )
        .unwrap_or(u32::MAX)
    }

    /// Whether any S64 payload, transform, membership, or camera-relative
    /// descriptor update is pending for `(camera_origin_m, camera_offset_m)`.
    #[must_use]
    pub fn has_pending_updates(
        &self,
        camera_origin_m: [i64; 3],
        camera_offset_m: [f32; 3],
    ) -> bool {
        if self.scene.bodies.is_empty()
            && !self.scene.descriptors_dirty
            && !self.scene.arena.full_sync_needed
            && self.scene.arena.dirty_ranges.is_empty()
        {
            return false;
        }
        let offset_changed =
            self.scene.last_camera_offset.map(f32::to_bits) != camera_offset_m.map(f32::to_bits);
        self.scene.descriptors_dirty
            || self.scene.last_camera_origin != camera_origin_m
            || offset_changed
            || self.scene.arena.full_sync_needed
            || !self.scene.arena.dirty_ranges.is_empty()
    }

    /// Flush dirty dynamic S64 ranges and (when transforms or camera changed)
    /// descriptor + BVH buffers to the GPU.
    ///
    /// Transform-only updates write ONLY `dynamic_bodies` and `dynamic_bvh_nodes`
    /// (`s64_rebuilds == 0`, `s64_dirty_bytes_uploaded == 0`).
    pub fn flush(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera_origin_m: [i64; 3],
        camera_offset_m: [f32; 3],
    ) -> DynamicBodyFlushStats {
        let s64_rebuilds = std::mem::take(&mut self.scene.pending_s64_rebuilds);
        let descriptors_updated = self
            .scene
            .prepare_for_camera(camera_origin_m, camera_offset_m);

        let s64_full_resync = self.scene.arena.take_full_sync_needed();
        let s64_dirty_bytes_uploaded = if s64_full_resync {
            let bytes = cast_slice(self.scene.arena.words());
            let target_size = self.scene.arena.buffer_bytes().max(16) as u64;
            if self.s64_buffer.size() == target_size {
                queue.write_buffer(&self.s64_buffer, 0, bytes);
            } else {
                self.s64_buffer = Self::create_storage_buffer(device, "dynamic s64 words", bytes);
            }
            bytes.len()
        } else {
            let ranges = self.scene.arena.take_dirty_ranges();
            let mut uploaded = 0usize;
            for range in ranges {
                let slice = &self.scene.arena.words()[range.start_u32..range.end_u32];
                let bytes = cast_slice(slice);
                queue.write_buffer(
                    &self.s64_buffer,
                    (range.start_u32 * std::mem::size_of::<u32>()) as u64,
                    bytes,
                );
                uploaded += bytes.len();
            }
            uploaded
        };

        let (descriptor_bytes_uploaded, bvh_bytes_uploaded) = if descriptors_updated {
            let desc_bytes = cast_slice(self.scene.descriptors());
            if self.bodies_buffer.size() < desc_bytes.len() as u64 {
                self.bodies_buffer =
                    Self::create_storage_buffer(device, "dynamic bodies", desc_bytes);
            } else {
                queue.write_buffer(&self.bodies_buffer, 0, desc_bytes);
            }

            let bvh_bytes = cast_slice(self.scene.bvh_nodes());
            if self.bvh_buffer.size() < bvh_bytes.len() as u64 {
                self.bvh_buffer =
                    Self::create_storage_buffer(device, "dynamic bvh nodes", bvh_bytes);
            } else {
                queue.write_buffer(&self.bvh_buffer, 0, bvh_bytes);
            }
            (desc_bytes.len(), bvh_bytes.len())
        } else {
            (0, 0)
        };

        let stats = DynamicBodyFlushStats {
            active_bodies: self.scene.active_body_count(),
            bvh_nodes: self.scene.bvh_nodes().len(),
            s64_rebuilds,
            s64_dirty_bytes_uploaded,
            s64_full_resync,
            descriptor_bytes_uploaded,
            bvh_bytes_uploaded,
        };
        self.last_flush = stats;
        stats
    }
}

/// CPU reference ray hit matching `RayHit` in `assets/shaders/common/scene.wgsl`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicRayHit {
    /// Zero-based index into the packed `dynamic_bodies` descriptor buffer.
    pub body_index: u32,
    /// Low 32 bits of the body identifier.
    pub body_id_low: i32,
    /// Hit voxel coordinates in body-local integer grid space.
    pub local_voxel: [i32; 3],
    /// Axis-aligned hit face normal in body-local space.
    pub local_normal: [i32; 3],
    /// Unit surface normal rotated into world space.
    pub world_normal: [f32; 3],
    /// Ray distance from origin to the hit surface in metres.
    pub distance: f32,
    /// Material identifier of the hit voxel.
    pub material: MaterialId,
}

/// Read-only CPU reference view over packed dynamic body GPU buffers.
///
/// Mirrors the WGSL BVH + rotated OBB + S64 DDA traversal in
/// `assets/shaders/common/scene.wgsl` so unit tests pin both implementations.
#[derive(Debug, Clone, Copy)]
pub struct DynamicBodySceneView<'a> {
    bodies: &'a [DynamicBodyGpu],
    bvh_nodes: &'a [DynamicBvhNodeGpu],
    s64_words: &'a [u32],
}

impl DynamicBodySceneView<'_> {
    /// Read a 64-bit S64 word from the packed `u32` dynamic S64 buffer.
    #[must_use]
    pub fn s64_word(&self, index: u32) -> u64 {
        let base = index as usize * 2;
        u64::from(self.s64_words[base]) | (u64::from(self.s64_words[base + 1]) << 32)
    }

    /// Sample a body-local voxel coordinate from a packed [`DynamicBodyGpu`].
    #[must_use]
    pub fn sample_body_voxel(&self, body: &DynamicBodyGpu, local_voxel: [i32; 3]) -> SceneSample {
        let cx = local_voxel[0].div_euclid(CHUNK_AXIS);
        let cy = local_voxel[1].div_euclid(CHUNK_AXIS);
        let cz = local_voxel[2].div_euclid(CHUNK_AXIS);
        let rx = cx - body.chunk_min_id[0];
        let ry = cy - body.chunk_min_id[1];
        let rz = cz - body.chunk_min_id[2];
        let dx = i32::try_from(body.grid_dims_flags[0]).unwrap_or(i32::MAX);
        let dy = i32::try_from(body.grid_dims_flags[1]).unwrap_or(i32::MAX);
        let dz = i32::try_from(body.grid_dims_flags[2]).unwrap_or(i32::MAX);
        if rx < 0 || ry < 0 || rz < 0 || rx >= dx || ry >= dy || rz >= dz {
            return SceneSample {
                material: 0,
                skip: CHUNK_AXIS,
            };
        }

        let chunk_offset_u64 = if (body.grid_dims_flags[3] & DYNAMIC_BODY_FLAG_MULTI_CHUNK) == 0 {
            body.payload_meta[0]
        } else {
            let slot = usize::try_from(rx + ry * dx + rz * dx * dy).unwrap_or(usize::MAX);
            let biased = self.s64_words[body.payload_meta[0] as usize * 2 + slot];
            if biased == 0 {
                return SceneSample {
                    material: 0,
                    skip: CHUNK_AXIS,
                };
            }
            biased - 1
        };

        let local = [
            local_voxel[0].rem_euclid(CHUNK_AXIS),
            local_voxel[1].rem_euclid(CHUNK_AXIS),
            local_voxel[2].rem_euclid(CHUNK_AXIS),
        ];
        self.sample_s64_chunk(chunk_offset_u64, local)
    }

    #[expect(
        clippy::cast_sign_loss,
        reason = "local coordinates are normalized to 0..32 via rem_euclid"
    )]
    fn sample_s64_chunk(&self, offset: u32, local: [i32; 3]) -> SceneSample {
        let header = self.s64_word(offset);
        let root_mask = (header & 0xFF) as u32;
        let branch_count = ((header >> 8) & 0xF) as u32;
        let leaf_count = ((header >> 12) & 0xFFF) as u32;
        let stored_lod = S64Lod::from_bits(((header >> 24) & 0x3) as u8);
        debug_assert_eq!(stored_lod, S64Lod::L2);

        let root_index = (local[0] / ROOT_CHILD_AXIS)
            + (local[1] / ROOT_CHILD_AXIS) * 2
            + (local[2] / ROOT_CHILD_AXIS) * 4;
        if root_mask & (1 << root_index) == 0 {
            return SceneSample {
                material: 0,
                skip: ROOT_CHILD_AXIS,
            };
        }

        let branch_rank = (root_mask & ((1u32 << root_index) - 1)).count_ones();
        let branch_word = offset + 1 + branch_rank * 2;
        let branch_mask = self.s64_word(branch_word);
        let leaf_base = (self.s64_word(branch_word + 1) & 0xFFFF_FFFF) as u32;

        let leaf_index = ((local[0] % ROOT_CHILD_AXIS) / LEAF_AXIS)
            + ((local[1] % ROOT_CHILD_AXIS) / LEAF_AXIS) * 4
            + ((local[2] % ROOT_CHILD_AXIS) / LEAF_AXIS) * 16;
        if branch_mask & (1u64 << leaf_index) == 0 {
            return SceneSample {
                material: 0,
                skip: LEAF_AXIS,
            };
        }
        let prefix = if leaf_index == 0 {
            0
        } else {
            (1u64 << leaf_index) - 1
        };
        let leaf_rank = (branch_mask & prefix).count_ones();
        let leaves_start = offset + 1 + branch_count * 2;
        let descriptor = self.s64_word(leaves_start + leaf_base + leaf_rank);
        if (descriptor >> 32) as u32 & UNIFORM_LEAF_FLAG_HI != 0 {
            return SceneSample {
                material: (descriptor & 0xFFFF) as MaterialId,
                skip: 1,
            };
        }

        let payload_start = leaves_start + leaf_count;
        let voxel_index = (local[0] % LEAF_AXIS)
            + (local[1] % LEAF_AXIS) * LEAF_AXIS
            + (local[2] % LEAF_AXIS) * LEAF_AXIS * LEAF_AXIS;
        let word = self
            .s64_word(payload_start + (descriptor & 0xFFFF_FFFF) as u32 + (voxel_index / 4) as u32);
        let shift = ((voxel_index % 4) * 16) as u32;
        let material = ((word >> shift) & 0xFFFF) as MaterialId;
        SceneSample { material, skip: 1 }
    }

    /// Trace a camera-relative ray against the BVH of active dynamic bodies.
    #[must_use]
    pub fn trace_ray_rel(
        &self,
        ray_origin_rel: [f32; 3],
        dir: [f32; 3],
        max_distance: f32,
        required_flags: u32,
    ) -> Option<DynamicRayHit> {
        let mut best = None;
        let mut best_t = max_distance;
        let end = self.bvh_nodes.first()?.node_info[3];
        let mut index = 0;
        while index < end {
            let node = &self.bvh_nodes[index as usize];
            index = node.node_info[3];
            if intersect_aabb_cpu(
                ray_origin_rel,
                dir,
                [node.aabb_min[0], node.aabb_min[1], node.aabb_min[2]],
                [node.aabb_max[0], node.aabb_max[1], node.aabb_max[2]],
                best_t,
            )
            .is_none()
            {
                continue;
            }
            if node.node_info[2] == BVH_NODE_LEAF {
                let first = node.node_info[0];
                let count = node.node_info[1];
                for offset in 0..count {
                    let body_idx = first + offset;
                    let body = &self.bodies[body_idx as usize];
                    if (body.grid_dims_flags[3] & required_flags) != required_flags {
                        continue;
                    }
                    if let Some(hit) =
                        self.trace_single_body(body_idx, body, ray_origin_rel, dir, best_t)
                    {
                        best_t = hit.distance;
                        best = Some(hit);
                    }
                }
            } else {
                index = node.node_info[0];
            }
        }
        best
    }

    #[expect(
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "CPU reference mirror of WGSL rotated OBB + S64 DDA traversal"
    )]
    fn trace_single_body(
        &self,
        body_index: u32,
        body: &DynamicBodyGpu,
        ray_origin_rel: [f32; 3],
        dir: [f32; 3],
        best_t: f32,
    ) -> Option<DynamicRayHit> {
        let rel = [
            ray_origin_rel[0] - body.pos_rel_radius[0],
            ray_origin_rel[1] - body.pos_rel_radius[1],
            ray_origin_rel[2] - body.pos_rel_radius[2],
        ];
        let scale = if body.local_aabb_min[3] > 1e-4 {
            body.local_aabb_min[3]
        } else {
            1.0
        };
        let inv_scale = 1.0 / scale;
        let raw_local_origin = quat_rotate(body.inv_rotation, rel);
        let local_origin = [
            raw_local_origin[0] * inv_scale,
            raw_local_origin[1] * inv_scale,
            raw_local_origin[2] * inv_scale,
        ];
        let local_dir = quat_rotate(body.inv_rotation, dir);
        let best_t_local = best_t * inv_scale;
        let lmin = [
            body.local_aabb_min[0],
            body.local_aabb_min[1],
            body.local_aabb_min[2],
        ];
        let lmax = [
            body.local_aabb_max[0],
            body.local_aabb_max[1],
            body.local_aabb_max[2],
        ];
        let (t_enter, t_exit, entry_normal) =
            intersect_aabb_cpu(local_origin, local_dir, lmin, lmax, best_t_local)?;
        let t_limit = t_exit.min(best_t_local);
        if t_enter >= t_limit {
            return None;
        }

        let lmin_i = [
            lmin[0].floor() as i32,
            lmin[1].floor() as i32,
            lmin[2].floor() as i32,
        ];
        let lmax_i = [
            lmax[0].ceil() as i32 - 1,
            lmax[1].ceil() as i32 - 1,
            lmax[2].ceil() as i32 - 1,
        ];
        let step_sign = [
            axis_sign_cpu(local_dir[0]),
            axis_sign_cpu(local_dir[1]),
            axis_sign_cpu(local_dir[2]),
        ];
        let mut t = t_enter;
        let mut normal = entry_normal;

        for step in 0..256u32 {
            let eps = (0.5 * (t_limit - t).max(0.0)).min(1e-4);
            let probe = [
                local_dir[0].mul_add(t + eps, local_origin[0]),
                local_dir[1].mul_add(t + eps, local_origin[1]),
                local_dir[2].mul_add(t + eps, local_origin[2]),
            ];
            let mut voxel = [
                probe[0].floor() as i32,
                probe[1].floor() as i32,
                probe[2].floor() as i32,
            ];
            if step == 0 {
                for a in 0..3 {
                    voxel[a] = voxel[a].clamp(lmin_i[a], lmax_i[a]);
                }
            } else if voxel[0] < lmin_i[0]
                || voxel[1] < lmin_i[1]
                || voxel[2] < lmin_i[2]
                || voxel[0] > lmax_i[0]
                || voxel[1] > lmax_i[1]
                || voxel[2] > lmax_i[2]
            {
                break;
            }

            let sample = self.sample_body_voxel(body, voxel);
            if sample.material != 0 {
                if normal == [0, 0, 0] {
                    let ad = [local_dir[0].abs(), local_dir[1].abs(), local_dir[2].abs()];
                    if ad[0] >= ad[1] && ad[0] >= ad[2] {
                        normal = [-step_sign[0], 0, 0];
                    } else if ad[1] >= ad[2] {
                        normal = [0, -step_sign[1], 0];
                    } else {
                        normal = [0, 0, -step_sign[2]];
                    }
                }
                let raw_n = quat_rotate(
                    body.rotation,
                    [normal[0] as f32, normal[1] as f32, normal[2] as f32],
                );
                let len = raw_n[0]
                    .mul_add(raw_n[0], raw_n[1].mul_add(raw_n[1], raw_n[2] * raw_n[2]))
                    .sqrt();
                let world_normal = [raw_n[0] / len, raw_n[1] / len, raw_n[2] / len];
                return Some(DynamicRayHit {
                    body_index,
                    body_id_low: body.chunk_min_id[3],
                    local_voxel: voxel,
                    local_normal: normal,
                    world_normal,
                    distance: t * scale,
                    material: sample.material,
                });
            }

            let align_mask = !(sample.skip - 1);
            let cell = [
                voxel[0] & align_mask,
                voxel[1] & align_mask,
                voxel[2] & align_mask,
            ];
            let mut t_axis = [1e30f32; 3];
            for a in 0..3 {
                if local_dir[a].abs() > 1e-6 {
                    let bound = if local_dir[a] > 0.0 {
                        (cell[a] + sample.skip) as f32
                    } else {
                        cell[a] as f32
                    };
                    t_axis[a] = (bound - local_origin[a]) / local_dir[a];
                }
            }
            let t_next = if t_axis[0] <= t_axis[1] && t_axis[0] <= t_axis[2] {
                normal = [-step_sign[0], 0, 0];
                t_axis[0]
            } else if t_axis[1] <= t_axis[2] {
                normal = [0, -step_sign[1], 0];
                t_axis[1]
            } else {
                normal = [0, 0, -step_sign[2]];
                t_axis[2]
            };

            t = t_next.max(t + 1e-4);
            if t >= t_limit {
                break;
            }
        }
        None
    }
}

fn axis_sign_cpu(v: f32) -> i32 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

fn intersect_aabb_cpu(
    ro: [f32; 3],
    rd: [f32; 3],
    bmin: [f32; 3],
    bmax: [f32; 3],
    t_max: f32,
) -> Option<(f32, f32, [i32; 3])> {
    let mut t_min = -1e30f32;
    let mut t_hi = t_max;
    let mut normal = [0i32; 3];

    for axis in 0..3 {
        if rd[axis].abs() < 1e-8 {
            if ro[axis] < bmin[axis] || ro[axis] > bmax[axis] {
                return None;
            }
        } else {
            let inv = 1.0 / rd[axis];
            let a = (bmin[axis] - ro[axis]) * inv;
            let b = (bmax[axis] - ro[axis]) * inv;
            let t0 = a.min(b);
            let t1 = a.max(b);
            if t0 > t_min {
                t_min = t0;
                normal = [0, 0, 0];
                normal[axis] = if rd[axis] > 0.0 { -1 } else { 1 };
            }
            t_hi = t_hi.min(t1);
        }
    }
    if t_hi < t_min.max(0.0) {
        return None;
    }
    Some((t_min.max(0.0), t_hi, normal))
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

    use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};

    use super::{
        BVH_NODE_EMPTY, DYNAMIC_BODY_DEFAULT_FLAGS, DYNAMIC_BODY_FLAG_ACTIVE,
        DYNAMIC_BODY_FLAG_MULTI_CHUNK, DynamicBodyGpu, DynamicBodyScene, DynamicBodyTransform,
        DynamicBvhNodeGpu, quat_conj, quat_from_axis_angle, quat_rotate,
    };

    fn cube_chunk(min: u8, max: u8, material: u16) -> Box<[u16; CHUNK_VOLUME]> {
        let mut materials: Box<[u16; CHUNK_VOLUME]> = vec![0u16; CHUNK_VOLUME]
            .into_boxed_slice()
            .try_into()
            .expect("chunk volume length");
        for z in min..max {
            for y in min..max {
                for x in min..max {
                    materials[LocalPos::new(x, y, z).to_index()] = material;
                }
            }
        }
        materials
    }

    #[test]
    fn gpu_struct_layouts_match_wgsl_alignment() {
        assert_eq!(std::mem::size_of::<DynamicBodyGpu>(), 192);
        assert_eq!(std::mem::size_of::<DynamicBvhNodeGpu>(), 48);
        assert_eq!(std::mem::size_of::<DynamicBodyGpu>() % 16, 0);
        assert_eq!(std::mem::size_of::<DynamicBvhNodeGpu>() % 16, 0);
    }

    #[test]
    fn quaternion_rotation_and_inverse_round_trip() {
        let q = quat_from_axis_angle([0.0, 1.0, 0.0], FRAC_PI_4);
        let q_inv = quat_conj(q);
        let v = [1.0, 2.0, -3.0];
        let rotated = quat_rotate(q, v);
        let back = quat_rotate(q_inv, rotated);
        for axis in 0..3 {
            assert!((back[axis] - v[axis]).abs() < 1e-5);
        }
        // Rotating +Z by +90 deg around +Y maps +Z -> +X.
        let q90 = quat_from_axis_angle([0.0, 1.0, 0.0], FRAC_PI_2);
        let z_rot = quat_rotate(q90, [0.0, 0.0, 1.0]);
        assert!((z_rot[0] - 1.0).abs() < 1e-5);
        assert!(z_rot[1].abs() < 1e-5);
        assert!(z_rot[2].abs() < 1e-5);
    }

    #[test]
    fn rotated_body_ray_hit_returns_accurate_world_normal_and_material() {
        let mut scene = DynamicBodyScene::default();
        let cube = cube_chunk(0, 4, 7);
        // Place a 4x4x4 cube centred near (0, 0, -10), rotated 45 deg around Y.
        let rot = quat_from_axis_angle([0.0, 1.0, 0.0], FRAC_PI_4);
        // Body origin shifted so local (2, 2, 2) lands at world (0, 0, -10).
        let center_offset = quat_rotate(rot, [2.0, 2.0, 2.0]);
        let pos = [
            -f64::from(center_offset[0]),
            -f64::from(center_offset[1]),
            -10.0 - f64::from(center_offset[2]),
        ];
        scene
            .upsert_body_chunks(
                1,
                DynamicBodyTransform::new(pos, rot),
                DYNAMIC_BODY_DEFAULT_FLAGS,
                [(ChunkCoord { x: 0, y: 0, z: 0 }, &*cube)],
            )
            .expect("insert cube");
        scene.prepare_for_camera([0, 0, 0], [0.0, 0.0, 0.0]);

        let view = scene.cpu_view();
        // Ray slightly to the right (+X = 0.5) hits the rotated +Z face whose
        // world normal is (+sin 45°, 0, +cos 45°).
        let hit_right = view
            .trace_ray_rel(
                [0.5, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                100.0,
                DYNAMIC_BODY_FLAG_ACTIVE,
            )
            .expect("must hit +Z rotated face");
        assert_eq!(hit_right.material, 7);
        assert_eq!(hit_right.local_normal, [0, 0, 1]);
        let s45 = std::f32::consts::FRAC_1_SQRT_2;
        assert!((hit_right.world_normal[0] - s45).abs() < 1e-4);
        assert!(hit_right.world_normal[1].abs() < 1e-4);
        assert!((hit_right.world_normal[2] - s45).abs() < 1e-4);

        // Ray slightly to the left (-X = -0.5) hits the rotated -X face whose
        // world normal is (-cos 45°, 0, +sin 45°).
        let hit_left = view
            .trace_ray_rel(
                [-0.5, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                100.0,
                DYNAMIC_BODY_FLAG_ACTIVE,
            )
            .expect("must hit -X rotated face");
        assert_eq!(hit_left.material, 7);
        assert_eq!(hit_left.local_normal, [-1, 0, 0]);
        assert!((hit_left.world_normal[0] + s45).abs() < 1e-4);
        assert!((hit_left.world_normal[2] - s45).abs() < 1e-4);
    }

    #[test]
    fn transform_update_triggers_zero_s64_rebuilds_and_tracks_motion_vector() {
        let mut scene = DynamicBodyScene::default();
        let cube = cube_chunk(0, 2, 3);
        let t0 = DynamicBodyTransform::from_translation([0.0, 0.0, -10.0]);
        scene
            .upsert_body_chunks(
                42,
                t0,
                DYNAMIC_BODY_DEFAULT_FLAGS,
                [(ChunkCoord { x: 0, y: 0, z: 0 }, &*cube)],
            )
            .expect("insert");
        assert_eq!(scene.pending_s64_rebuilds, 1);
        scene.pending_s64_rebuilds = 0;
        let _ = scene.arena.take_full_sync_needed();
        let _ = scene.arena.take_dirty_ranges();

        // Translate by (+3, +1, 0) and rotate by 90 deg around Y.
        let t1 = DynamicBodyTransform::from_position_axis_angle(
            [3.0, 1.0, -10.0],
            [0.0, 1.0, 0.0],
            FRAC_PI_2,
        );
        scene.set_body_transform(42, t1).expect("update transform");
        assert_eq!(scene.pending_s64_rebuilds, 0);
        assert_eq!(scene.arena.take_dirty_ranges(), []);

        scene.prepare_for_camera([0, 0, 0], [0.0, 0.0, 0.0]);
        let gpu = scene.descriptors()[0];
        // Local point (0, 0, 1) moved from t0 -> (0, 0, -9) to t1 -> (3 + 1, 1, -10) = (4, 1, -10).
        let curr_rel = [4.0, 1.0, -10.0];
        let prev_rel = gpu.prev_point_rel(curr_rel);
        assert!((prev_rel[0] - 0.0).abs() < 1e-4, "prev_rel={prev_rel:?}");
        assert!((prev_rel[1] - 0.0).abs() < 1e-4, "prev_rel={prev_rel:?}");
        assert!((prev_rel[2] + 9.0).abs() < 1e-4, "prev_rel={prev_rel:?}");
        let disp = gpu.world_displacement(curr_rel);
        assert!((disp[0] - 4.0).abs() < 1e-4);
        assert!((disp[1] - 1.0).abs() < 1e-4);
        assert!((disp[2] + 1.0).abs() < 1e-4);
    }

    #[test]
    fn multi_chunk_body_and_bvh_over_many_bodies_trace_accurately() {
        let mut scene = DynamicBodyScene::default();
        // Multi-chunk ship spanning chunks (0,0,0) and (1,0,0) across the x = 32 seam.
        let mut c0: Box<[u16; CHUNK_VOLUME]> = vec![0u16; CHUNK_VOLUME]
            .into_boxed_slice()
            .try_into()
            .expect("chunk volume length");
        for z in 0..2u8 {
            for y in 0..2u8 {
                for x in 30..32u8 {
                    c0[LocalPos::new(x, y, z).to_index()] = 4;
                }
            }
        }
        let c1 = cube_chunk(0, 2, 5);
        scene
            .upsert_body_chunks(
                100,
                DynamicBodyTransform::from_translation([-32.0, -1.0, -12.0]),
                DYNAMIC_BODY_DEFAULT_FLAGS,
                [
                    (ChunkCoord { x: 0, y: 0, z: 0 }, &*c0),
                    (ChunkCoord { x: 1, y: 0, z: 0 }, &*c1),
                ],
            )
            .expect("insert multi-chunk body");

        // Add 10 more bodies at distinct positions to build a multi-level BVH.
        let small = cube_chunk(0, 2, 9);
        for i in 0..10u32 {
            let fi = f64::from(i);
            scene
                .upsert_body_chunks(
                    200 + u64::from(i),
                    DynamicBodyTransform::from_translation([
                        (fi - 5.0) * 8.0,
                        10.0,
                        fi.mul_add(-2.0, -20.0),
                    ]),
                    DYNAMIC_BODY_DEFAULT_FLAGS,
                    [(ChunkCoord { x: 0, y: 0, z: 0 }, &*small)],
                )
                .expect("insert extra body");
        }
        scene.prepare_for_camera([0, 0, 0], [0.0, 0.0, 0.0]);
        assert_eq!(scene.active_body_count(), 11);
        assert_ne!(scene.bvh_nodes()[0].node_info[2], BVH_NODE_EMPTY);

        let multi_desc = scene
            .descriptors()
            .iter()
            .find(|b| b.chunk_min_id[3] == 100)
            .expect("multi-chunk body present");
        assert_ne!(
            multi_desc.grid_dims_flags[3] & DYNAMIC_BODY_FLAG_MULTI_CHUNK,
            0
        );

        let view = scene.cpu_view();
        // Local x = 31 (chunk 0, material 4) sits at world x = -1.
        let hit0 = view
            .trace_ray_rel(
                [-0.5, 0.5, 0.0],
                [0.0, 0.0, -1.0],
                100.0,
                DYNAMIC_BODY_FLAG_ACTIVE,
            )
            .expect("hit chunk 0 of multi-chunk body");
        assert_eq!(hit0.material, 4);

        // Local x = 32 (chunk 1, material 5) sits at world x = +0.5.
        let hit1 = view
            .trace_ray_rel(
                [0.5, 0.5, 0.0],
                [0.0, 0.0, -1.0],
                100.0,
                DYNAMIC_BODY_FLAG_ACTIVE,
            )
            .expect("hit chunk 1 of multi-chunk body");
        assert_eq!(hit1.material, 5);
    }

    #[test]
    fn preorder_skips_whole_subtrees_and_finds_the_nearest_body_from_either_end() {
        let mut scene = DynamicBodyScene::default();
        // An odd count splits unevenly. A ray along the axis intersects
        // every box, and in one direction visits the furthest leaf first.
        for i in 1..=17_u16 {
            let cube = cube_chunk(0, 1, i);
            scene
                .upsert_body_chunks(
                    u64::from(i),
                    DynamicBodyTransform::from_translation([f64::from(i) * 2.0, 0.0, 0.0]),
                    DYNAMIC_BODY_DEFAULT_FLAGS,
                    [(ChunkCoord { x: 0, y: 0, z: 0 }, &*cube)],
                )
                .unwrap();
        }
        scene.prepare_for_camera([0; 3], [0.0; 3]);
        let nodes = scene.bvh_nodes();
        assert_eq!(nodes[0].node_info[3] as usize, nodes.len());
        for (idx, node) in nodes.iter().enumerate() {
            let [left, right, kind, end] = node.node_info;
            if kind == super::BVH_NODE_INTERIOR {
                assert_eq!(left as usize, idx + 1);
                assert_eq!(nodes[left as usize].node_info[3], right);
                assert_eq!(nodes[right as usize].node_info[3], end);
            } else {
                assert_eq!(end as usize, idx + 1);
            }
        }
        let view = scene.cpu_view();
        for (x, dx, expected) in [(0.0, 1.0, 1), (36.0, -1.0, 17), (17.5, 1.0, 9)] {
            let hit = view
                .trace_ray_rel(
                    [x, 0.5, 0.5],
                    [dx, 0.0, 0.0],
                    40.0,
                    DYNAMIC_BODY_FLAG_ACTIVE,
                )
                .expect("ray should hit the closest cube");
            assert_eq!(hit.material, expected);
        }
    }

    #[test]
    fn removing_all_bodies_marks_bvh_empty() {
        let mut scene = DynamicBodyScene::default();
        let cube = cube_chunk(0, 2, 2);
        scene
            .upsert_body_chunks(
                7,
                DynamicBodyTransform::from_translation([0.0, 0.0, -8.0]),
                DYNAMIC_BODY_DEFAULT_FLAGS,
                [(ChunkCoord { x: 0, y: 0, z: 0 }, &*cube)],
            )
            .expect("insert");
        scene.prepare_for_camera([0, 0, 0], [0.0, 0.0, 0.0]);
        assert_eq!(scene.active_body_count(), 1);

        assert!(scene.remove_body(7));
        scene.prepare_for_camera([0, 0, 0], [0.0, 0.0, 0.0]);
        assert_eq!(scene.active_body_count(), 0);
        assert_eq!(scene.bvh_nodes()[0].node_info[2], BVH_NODE_EMPTY);
        assert!(
            scene
                .cpu_view()
                .trace_ray_rel(
                    [0.5, 0.5, 0.0],
                    [0.0, 0.0, -1.0],
                    100.0,
                    DYNAMIC_BODY_FLAG_ACTIVE
                )
                .is_none()
        );
    }
}
