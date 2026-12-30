//! Persistent GPU storage arena, incremental staging and shared-memory uploads,
//! and spherical 4 km S64 LOD residency management.
//!
//! The arena preserves the exact `scene_words` binary layout consumed by
//! [`crate::scene::SceneView`] and `assets/shaders/common/scene.wgsl`, so edits
//! and chunk streaming mutate only touched payload blocks and hash slots
//! instead of repacking and re-uploading the entire loaded world.

mod compact;

use bytemuck::cast_slice;
use cosmos_core::coord::{CHUNK_SIZE, ChunkCoord};
use rustc_hash::FxHashMap;
use thiserror::Error;

use crate::platform::BufferUploadPath;
use crate::s64::{S64, S64Lod};
use crate::scene::{
    LEAVES_PER_CHUNK, ResolvedLeaf, SCENE_HASH_SLOT_WORDS, SCENE_HEADER_WORDS, SceneBounds,
    SceneView, SkyPlane, chunk_hash,
};

/// Default GPU voxel residency budget from spec 05 (~220 MB across L2 + L1 + L0).
pub const GPU_VOXEL_BUDGET_BYTES: usize = 220 * 1024 * 1024;
/// L2 full-detail voxel band outer radius in metres (8 chunks).
pub const L2_MAX_DISTANCE_M: f32 = 256.0;
/// L1 4 m macro-voxel band outer radius in metres (32 chunks).
pub const L1_MAX_DISTANCE_M: f32 = 1024.0;
/// L0 16 m silhouette band outer radius in metres (128 chunks).
pub const L0_MAX_DISTANCE_M: f32 = 4096.0;
/// Initial hash table capacity (slots, power of two).
pub const DEFAULT_INITIAL_HASH_CAPACITY: usize = 256;
/// Initial payload capacity in `u64` words (32 KiB).
pub const DEFAULT_INITIAL_PAYLOAD_WORDS: usize = 4096;
/// Default allocation unit of the reusable staging buffers (4 MiB).
pub const DEFAULT_RING_BUFFER_BYTES: usize = 4 * 1024 * 1024;

const CHUNK_AXIS_F64: f64 = 32.0;
const _: () = assert!(CHUNK_SIZE == 32);

/// Power-of-two size classes in `u64` words (max L2 chunk is 8 721 words).
const SIZE_CLASSES_U64: [u32; 13] = [
    4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384,
];

/// Errors returned by [`SceneArena`] operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ArenaError {
    /// A chunk's S64 payload exceeded the largest arena size class.
    #[error("s64 chunk payload ({words} u64 words) exceeds maximum arena size class")]
    ChunkTooLarge {
        /// Encoded S64 payload length in `u64` words.
        words: usize,
    },
    /// Growing the arena or hash table would exceed the configured byte budget.
    #[error(
        "gpu voxel arena budget exceeded: requested {requested_bytes} bytes > budget {budget_bytes} bytes"
    )]
    BudgetExceeded {
        /// Bytes required for the requested growth.
        requested_bytes: usize,
        /// Configured upper byte budget.
        budget_bytes: usize,
    },
}

/// Spherical LOD band thresholds and GPU memory budget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LodBandConfig {
    /// Maximum spherical distance (metres) for full-precision L2 chunks.
    pub l2_max_distance_m: f32,
    /// Maximum spherical distance (metres) for 4 m macro-voxel L1 chunks.
    pub l1_max_distance_m: f32,
    /// Maximum spherical distance (metres) for 16 m silhouette L0 chunks.
    pub l0_max_distance_m: f32,
    /// Maximum GPU voxel residency budget in bytes.
    pub gpu_budget_bytes: usize,
}

impl Default for LodBandConfig {
    fn default() -> Self {
        Self {
            l2_max_distance_m: L2_MAX_DISTANCE_M,
            l1_max_distance_m: L1_MAX_DISTANCE_M,
            l0_max_distance_m: L0_MAX_DISTANCE_M,
            gpu_budget_bytes: GPU_VOXEL_BUDGET_BYTES,
        }
    }
}

impl LodBandConfig {
    /// Euclidean 3D distance in metres from `camera_m` to the centre of `coord`.
    #[must_use]
    pub fn chunk_distance_m(camera_m: [f64; 3], coord: ChunkCoord) -> f32 {
        let half = CHUNK_AXIS_F64 * 0.5;
        let cx = f64::from(coord.x).mul_add(CHUNK_AXIS_F64, half);
        let cy = f64::from(coord.y).mul_add(CHUNK_AXIS_F64, half);
        let cz = f64::from(coord.z).mul_add(CHUNK_AXIS_F64, half);
        let dx = cx - camera_m[0];
        let dy = cy - camera_m[1];
        let dz = cz - camera_m[2];
        #[expect(
            clippy::cast_possible_truncation,
            reason = "LOD distance in metres fits in f32"
        )]
        let dist = dz.mul_add(dz, dy.mul_add(dy, dx * dx)).sqrt() as f32;
        dist
    }

    /// Select the S64 LOD band for a spherical distance in metres, or `None`
    /// beyond the L0 horizon (where analytic planet sphere impostors take over).
    #[must_use]
    pub fn lod_for_distance(&self, distance_m: f32) -> Option<S64Lod> {
        if distance_m <= self.l2_max_distance_m {
            Some(S64Lod::L2)
        } else if distance_m <= self.l1_max_distance_m {
            Some(S64Lod::L1)
        } else if distance_m <= self.l0_max_distance_m {
            Some(S64Lod::L0)
        } else {
            None
        }
    }

    /// Spherical residency LOD for `coord` around `camera_m`.
    ///
    /// Residency is strictly spherical and never depends on camera orientation
    /// or frustum planes, so off-frustum shadow, GI, and reflection geometry
    /// stays resident.
    #[must_use]
    pub fn lod_for_chunk(&self, camera_m: [f64; 3], coord: ChunkCoord) -> Option<S64Lod> {
        self.lod_for_distance(Self::chunk_distance_m(camera_m, coord))
    }

    /// Streaming priority score (smaller = stream sooner). Camera forward is
    /// used strictly to order initial loads, never to evict resident chunks.
    #[must_use]
    pub fn streaming_priority(
        &self,
        camera_m: [f64; 3],
        camera_forward: [f32; 3],
        coord: ChunkCoord,
    ) -> f32 {
        let half = CHUNK_AXIS_F64 * 0.5;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "camera-relative chunk offset fits in f32"
        )]
        let dx = (f64::from(coord.x).mul_add(CHUNK_AXIS_F64, half) - camera_m[0]) as f32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "camera-relative chunk offset fits in f32"
        )]
        let dy = (f64::from(coord.y).mul_add(CHUNK_AXIS_F64, half) - camera_m[1]) as f32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "camera-relative chunk offset fits in f32"
        )]
        let dz = (f64::from(coord.z).mul_add(CHUNK_AXIS_F64, half) - camera_m[2]) as f32;
        let dist = dz.mul_add(dz, dy.mul_add(dy, dx * dx)).sqrt();
        if dist < 1e-4 {
            return 0.0;
        }
        let inv = 1.0 / dist;
        let alignment = dz.mul_add(
            camera_forward[2],
            dy.mul_add(camera_forward[1], dx * camera_forward[0]),
        ) * inv;
        // Front-of-camera chunks get up to a 0.5x distance priority boost while
        // preserving spherical distance ordering overall.
        dist * 0.5f32.mul_add(-alignment.clamp(-1.0, 1.0), 1.0)
    }
}

/// Contiguous dirty `u32` word range within [`SceneArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirtyWordRange {
    /// Inclusive start index in `u32` words.
    pub start_u32: usize,
    /// Exclusive end index in `u32` words.
    pub end_u32: usize,
}

impl DirtyWordRange {
    /// Starting byte offset into the GPU scene buffer.
    #[must_use]
    pub const fn byte_offset(self) -> u64 {
        (self.start_u32 * std::mem::size_of::<u32>()) as u64
    }

    /// Length of this dirty slice in bytes.
    #[must_use]
    pub const fn byte_len(self) -> usize {
        (self.end_u32 - self.start_u32) * std::mem::size_of::<u32>()
    }
}

/// Per-LOD chunk residency counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LodCounts {
    /// Resident L2 (1 m) chunks.
    pub l2: usize,
    /// Resident L1 (4 m) chunks.
    pub l1: usize,
    /// Resident L0 (16 m) chunks.
    pub l0: usize,
}

impl LodCounts {
    /// Total resident chunks across L2, L1, and L0 bands.
    #[must_use]
    pub const fn total(self) -> usize {
        self.l2 + self.l1 + self.l0
    }
}

/// Telemetry from a [`GpuSceneArena::flush`] operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaFlushStats {
    /// Number of dirty bytes transferred to the GPU in this flush.
    pub dirty_bytes_uploaded: usize,
    /// Number of coalesced dirty ranges uploaded.
    pub dirty_ranges_uploaded: usize,
    /// Whether all resident scene data was uploaded from the CPU.
    pub full_resync: bool,
    /// Total size of the persistent GPU arena buffer in bytes.
    pub arena_bytes: usize,
    /// Total resident chunks after the flush.
    pub resident_chunks: usize,
    /// Per-LOD resident chunk counts after the flush.
    pub lod_counts: LodCounts,
    /// Active buffer upload path (staging or shared primary buffer).
    pub upload_path: BufferUploadPath,
}

// A 128 m cube centred on the nearest chunk boundary. Chunk coordinates
// wrap independently, so a one-chunk step replaces just the incoming plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NearField {
    first: [i32; 3],
}

impl NearField {
    const EDGE: i32 = 4;
    // The two layouts share the same 1 MiB reservation.
    const WORDS: usize = (1 << 20) / size_of::<u32>();

    fn around(camera: [i32; 3]) -> Self {
        let size = i64::try_from(CHUNK_SIZE).expect("chunk edge");
        let first = camera.map(|v| {
            let boundary = (i64::from(v) + size / 2).div_euclid(size);
            i32::try_from(boundary).expect("chunk boundary") - Self::EDGE / 2
        });
        Self { first }
    }

    fn contains(self, coord: ChunkCoord) -> bool {
        [coord.x, coord.y, coord.z]
            .into_iter()
            .zip(self.first)
            .all(|(v, low)| (low..low + Self::EDGE).contains(&v))
    }

    fn page(coord: ChunkCoord) -> usize {
        let [x, y, z] = [coord.x, coord.y, coord.z].map(|v| v.rem_euclid(Self::EDGE));
        let slot = x + Self::EDGE * (y + Self::EDGE * z);
        SCENE_HEADER_WORDS + usize::try_from(slot).expect("near slot") * LEAVES_PER_CHUNK * 2
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ArenaSlot {
    offset_u64: u32,
    class_index: usize,
    used_u64: u32,
    lod: S64Lod,
    roots: u8,
}

/// Persistent CPU-mirrored GPU scene arena with size-class free-list allocation,
/// open-addressed linear-probing hash table (backward-shift delete), and
/// incremental dirty byte-range tracking.
#[derive(Debug)]
pub struct SceneArena {
    words: Vec<u32>,
    hash_capacity: usize,
    payload_bump_u64: usize,
    budget_bytes: usize,
    slots: FxHashMap<ChunkCoord, ArenaSlot>,
    free_lists: [Vec<u32>; SIZE_CLASSES_U64.len()],
    dirty_ranges: Vec<DirtyWordRange>,
    full_sync_needed: bool,
    lod_counts: LodCounts,
    bounds: SceneBounds,
    near_field: Option<NearField>,
    compact: Option<compact::Directory>,
    coverage: compact::Coverage,
    sky: Option<SkyPlane>,
}

impl Default for SceneArena {
    fn default() -> Self {
        Self::new(
            DEFAULT_INITIAL_HASH_CAPACITY,
            DEFAULT_INITIAL_PAYLOAD_WORDS,
            GPU_VOXEL_BUDGET_BYTES,
        )
    }
}

impl SceneArena {
    /// Create a persistent arena pre-sized for `initial_hash_capacity` slots
    /// (rounded to a power of two >= 2) and `initial_payload_words` `u64` words.
    ///
    /// # Panics
    ///
    /// Panics if the initial hash capacity or payload base overflows `u32`.
    #[must_use]
    pub fn new(
        initial_hash_capacity: usize,
        initial_payload_words: usize,
        budget_bytes: usize,
    ) -> Self {
        let hash_capacity = initial_hash_capacity.max(2).next_power_of_two();
        // Both readers use the offsets in the header. Grow the payload
        // from the front and the index from the end into the same slack.
        let hash_base = SCENE_HEADER_WORDS + initial_payload_words * 2;
        let total_u32 = hash_base + hash_capacity * SCENE_HASH_SLOT_WORDS;

        let mut words = vec![0u32; total_u32];
        words[0] = 0;
        words[1] = u32::try_from(hash_capacity).expect("hash capacity overflowed u32");
        words[2] = u32::try_from(hash_base).expect("hash base overflowed u32");
        words[3] = u32::try_from(SCENE_HEADER_WORDS).expect("header fits in u32");

        Self {
            words,
            hash_capacity,
            payload_bump_u64: 0,
            budget_bytes,
            slots: FxHashMap::default(),
            free_lists: std::array::from_fn(|_| Vec::new()),
            dirty_ranges: Vec::new(),
            full_sync_needed: true,
            lod_counts: LodCounts::default(),
            bounds: SceneBounds::default(),
            near_field: None,
            compact: None,
            coverage: compact::Coverage::default(),
            sky: None,
        }
    }

    fn for_camera() -> Self {
        // Keep the directory in the scene binding. Standalone arenas and
        // exported scenes need no space for camera-dependent state.
        let mut arena = Self::new(
            DEFAULT_INITIAL_HASH_CAPACITY,
            DEFAULT_INITIAL_PAYLOAD_WORDS + NearField::WORDS / 2,
            GPU_VOXEL_BUDGET_BYTES,
        );
        arena.words[3] += u32::try_from(NearField::WORDS).expect("near index size");
        arena
    }

    fn payload_base(&self) -> usize {
        self.words[3] as usize
    }

    fn update_page(&mut self, coord: ChunkCoord) {
        let page = match self.slots.get(&coord) {
            Some(slot) if slot.roots != 0 => self.view().resolved_chunk(slot.offset_u64),
            _ => [ResolvedLeaf::AIR; LEAVES_PER_CHUNK],
        };
        let start = NearField::page(coord);
        let words: &[u32] = cast_slice(&page);
        let end = start + words.len();
        if self.words[start..end] != *words {
            self.words[start..end].copy_from_slice(words);
            self.record_dirty(start, end);
        }
    }

    fn position_index(&mut self, camera: [i32; 3]) -> bool {
        if self.payload_base() == SCENE_HEADER_WORDS || self.is_empty() {
            return false;
        }
        let next = NearField::around(camera);
        let previous = self.near_field.replace(next);
        if previous == Some(next) {
            return false;
        }
        // Reorient the plane with the camera window. Between crossings
        // its normal remains a valid separating direction as the eye moves.
        self.sky = None;
        if previous.is_none() {
            self.compact = self.pack_directory();
        }
        if self.compact.is_some() {
            return true;
        }
        let [xs, ys, zs] = next.first.map(|v| v..v + NearField::EDGE);
        for z in zs {
            for y in ys.clone() {
                for x in xs.clone() {
                    let coord = ChunkCoord { x, y, z };
                    if !previous.is_some_and(|field| field.contains(coord)) {
                        self.update_page(coord);
                    }
                }
            }
        }
        true
    }

    fn update_sky(&mut self, normal: [f32; 3]) {
        if self.sky.is_none() && self.payload_base() != SCENE_HEADER_WORDS {
            let mut plane = SkyPlane::new(normal);
            let view = self.view();
            for (&coord, slot) in &self.slots {
                if slot.roots != 0 {
                    plane.include(view, coord, slot.offset_u64);
                }
            }
            self.sky = Some(plane);
        }
    }

    pub(crate) fn sky_plane(&self, camera: [i32; 3]) -> [f32; 4] {
        self.sky.map_or([0.0; 4], |plane| plane.relative_to(camera))
    }

    fn update_directory(&mut self, coord: ChunkCoord, old: Option<u8>, new: Option<u8>) {
        self.coverage
            .update(coord, old.unwrap_or_default(), new.unwrap_or_default());
        let old = old.map(|mask| mask != 0);
        let new = new.map(|mask| mask != 0);
        // A replacement can raise or lower the roof without changing
        // occupancy. Rebuild only when the previous peak may have gone.
        if let Some(plane) = &mut self.sky {
            if plane.peak == Some(coord) {
                self.sky = None;
            } else if new == Some(true) {
                plane.include(
                    SceneView::new(&self.words),
                    coord,
                    self.slots[&coord].offset_u64,
                );
            }
        }
        if old == new {
            self.refresh_directory(coord, false);
            return;
        }
        if let Some(occupied) = old {
            self.bounds.remove(coord, occupied);
        }
        if let Some(occupied) = new {
            self.bounds.insert(coord, occupied);
        }
        let bounds = self.bounds.header();
        self.refresh_directory(coord, self.words[4..10] != bounds[..6]);
        if self.words[4..SCENE_HEADER_WORDS] != bounds {
            self.words[4..SCENE_HEADER_WORDS].copy_from_slice(&bounds);
            self.record_dirty(4, SCENE_HEADER_WORDS);
        }
    }

    /// Raw packed `u32` scene words matching the GPU storage buffer layout.
    #[must_use]
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// Read-only CPU reference [`SceneView`] over the arena's current words.
    #[must_use]
    pub fn view(&self) -> SceneView<'_> {
        SceneView::new(&self.words)
    }

    /// Number of resident chunks in the arena.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether the arena contains zero resident chunks.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Current resident chunk counts broken down by S64 LOD band.
    #[must_use]
    pub const fn lod_counts(&self) -> LodCounts {
        self.lod_counts
    }

    /// Maximum configured GPU memory budget in bytes.
    #[must_use]
    pub const fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    /// Current total size of the backing GPU buffer in bytes.
    #[must_use]
    pub const fn buffer_bytes(&self) -> usize {
        self.words.len() * std::mem::size_of::<u32>()
    }

    /// Bytes actively occupied by live S64 chunk payloads (excluding free-list slack).
    #[must_use]
    pub fn live_payload_bytes(&self) -> usize {
        self.slots
            .values()
            .map(|slot| slot.used_u64 as usize * std::mem::size_of::<u64>())
            .sum()
    }

    /// Resident LOD of `coord`, if present.
    #[must_use]
    pub fn chunk_lod(&self, coord: ChunkCoord) -> Option<S64Lod> {
        self.slots.get(&coord).map(|slot| slot.lod)
    }

    /// Resident payload offset in `u64` words, if present.
    #[must_use]
    pub fn chunk_offset_u64(&self, coord: ChunkCoord) -> Option<u32> {
        self.slots.get(&coord).map(|slot| slot.offset_u64)
    }

    /// Whether any un-flushed dirty ranges or a full buffer resync are pending.
    #[must_use]
    pub const fn has_pending_writes(&self) -> bool {
        self.full_sync_needed || !self.dirty_ranges.is_empty()
    }

    fn hash_base(&self) -> usize {
        self.words[2] as usize
    }

    fn payload_end(&self) -> usize {
        self.payload_base() + self.payload_bump_u64 * 2
    }

    // Payload and index grow towards one another. The unused gap is
    // never addressed by the renderer, even on the first upload.
    fn resident_ranges(&self) -> [DirtyWordRange; 2] {
        [
            DirtyWordRange {
                start_u32: 0,
                end_u32: self.payload_end(),
            },
            DirtyWordRange {
                start_u32: self.hash_base(),
                end_u32: self.words.len(),
            },
        ]
    }

    fn record_dirty(&mut self, start_u32: usize, end_u32: usize) {
        if start_u32 < end_u32 && !self.full_sync_needed {
            self.dirty_ranges
                .push(DirtyWordRange { start_u32, end_u32 });
        }
    }

    fn size_class_for(words_u64: usize) -> Result<usize, ArenaError> {
        SIZE_CLASSES_U64
            .iter()
            .position(|&cap| cap as usize >= words_u64.max(1))
            .ok_or(ArenaError::ChunkTooLarge { words: words_u64 })
    }

    const fn adjust_lod_count(&mut self, lod: S64Lod, delta: isize) {
        let target = match lod {
            S64Lod::L2 => &mut self.lod_counts.l2,
            S64Lod::L1 => &mut self.lod_counts.l1,
            S64Lod::L0 => &mut self.lod_counts.l0,
        };
        *target = target
            .checked_add_signed(delta)
            .expect("lod count underflowed");
    }

    /// Insert or update `coord` with `s64`, reusing its existing arena block
    /// in place whenever its size class is unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`ArenaError::ChunkTooLarge`] if `s64` exceeds the maximum size
    /// class, or [`ArenaError::BudgetExceeded`] if growing the arena would
    /// exceed [`Self::budget_bytes`].
    ///
    /// # Panics
    ///
    /// Panics if chunk counts or payload lengths overflow `u32`.
    pub fn upsert_chunk(&mut self, coord: ChunkCoord, s64: &S64) -> Result<(), ArenaError> {
        let source = &s64.data;
        if source.is_empty() {
            let _ = self.remove_chunk(coord);
            return Ok(());
        }
        let lod = s64.lod_level();
        let roots = crate::s64::root_mask(source[0]);
        let new_class = Self::size_class_for(source.len())?;
        let used_u64 = u32::try_from(source.len()).expect("s64 length overflowed u32");

        // Fast path: chunk already resident in the same size class -> overwrite
        // ONLY its payload slice in place (zero hash table mutation).
        if let Some(&existing) = self.slots.get(&coord)
            && existing.class_index == new_class
        {
            self.write_payload_words(existing.offset_u64, source);
            if existing.lod != lod {
                self.adjust_lod_count(existing.lod, -1);
                self.adjust_lod_count(lod, 1);
            }
            self.slots.insert(
                coord,
                ArenaSlot {
                    offset_u64: existing.offset_u64,
                    class_index: new_class,
                    used_u64,
                    lod,
                    roots,
                },
            );
            self.update_directory(coord, Some(existing.roots), Some(roots));
            return Ok(());
        }

        // Reserve index and payload together. A failed growth must leave
        // all old offsets, free lists and dirty ranges intact.
        let count = self.slots.len() + usize::from(!self.slots.contains_key(&coord));
        let new_offset = self.alloc_block(new_class, count)?;
        self.write_payload_words(new_offset, source);

        if let Some(old) = self.slots.insert(
            coord,
            ArenaSlot {
                offset_u64: new_offset,
                class_index: new_class,
                used_u64,
                lod,
                roots,
            },
        ) {
            self.free_lists[old.class_index].push(old.offset_u64);
            if old.lod != lod {
                self.adjust_lod_count(old.lod, -1);
                self.adjust_lod_count(lod, 1);
            }
            self.update_hash_slot(coord, new_offset);
            self.update_directory(coord, Some(old.roots), Some(roots));
        } else {
            self.adjust_lod_count(lod, 1);
            self.insert_hash_slot(coord, new_offset);
            self.words[0] = u32::try_from(self.slots.len()).expect("chunk count overflowed u32");
            self.record_dirty(0, 1);
            self.update_directory(coord, None, Some(roots));
        }

        Ok(())
    }

    /// Remove `coord` from the arena, returning its payload block to the
    /// free-list and backward-shifting its hash chain cleanly.
    ///
    /// # Panics
    ///
    /// Panics if resident chunk counts overflow `u32`.
    pub fn remove_chunk(&mut self, coord: ChunkCoord) -> bool {
        let Some(old) = self.slots.remove(&coord) else {
            return false;
        };
        self.free_lists[old.class_index].push(old.offset_u64);
        self.adjust_lod_count(old.lod, -1);
        self.delete_hash_slot(coord);
        self.words[0] = u32::try_from(self.slots.len()).expect("chunk count overflowed u32");
        self.record_dirty(0, 1);
        self.update_directory(coord, Some(old.roots), None);
        true
    }

    /// Remove all resident chunks, resetting hash slots, free lists, and bump cursor
    /// while retaining the allocated backing buffer capacity.
    pub fn clear(&mut self) {
        if self.slots.is_empty() && self.payload_bump_u64 == 0 {
            return;
        }
        self.slots.clear();
        for list in &mut self.free_lists {
            list.clear();
        }
        self.payload_bump_u64 = 0;
        self.lod_counts = LodCounts::default();
        self.bounds = SceneBounds::default();
        self.near_field = None;
        self.compact = None;
        self.coverage = compact::Coverage::default();
        self.sky = None;
        self.words[0] = 0;
        // We are discarding pending writes. Invalidate every CPU page so
        // even a reload of the same region is uploaded on the next view.
        let payload = self.payload_base();
        self.words[4..payload].fill(0);
        let hash_base = self.hash_base();
        self.words[hash_base..].fill(0);
        self.dirty_ranges.clear();
        self.record_dirty(0, SCENE_HEADER_WORDS);
        self.record_dirty(hash_base, self.words.len());
    }

    /// Evict chunks outside the spherical L0 horizon around `camera_m`, keeping
    /// all chunks inside the sphere (including off-frustum shadow/GI/reflection
    /// neighbours) resident.
    pub fn evict_outside_sphere(
        &mut self,
        camera_m: [f64; 3],
        config: &LodBandConfig,
    ) -> Vec<ChunkCoord> {
        let to_evict: Vec<ChunkCoord> = self
            .slots
            .keys()
            .copied()
            .filter(|&coord| config.lod_for_chunk(camera_m, coord).is_none())
            .collect();
        for &coord in &to_evict {
            self.remove_chunk(coord);
        }
        to_evict
    }

    /// Return whether a full buffer resync is required and clear the flag.
    pub fn take_full_sync_needed(&mut self) -> bool {
        let needed = self.full_sync_needed;
        self.full_sync_needed = false;
        if needed {
            self.dirty_ranges.clear();
        }
        needed
    }

    /// Drain and coalesce pending dirty `u32` word ranges. When growing a
    /// mirror, retain the old prefix before applying these writes.
    pub fn take_dirty_ranges(&mut self) -> Vec<DirtyWordRange> {
        if self.dirty_ranges.is_empty() {
            return Vec::new();
        }
        let mut ranges = std::mem::take(&mut self.dirty_ranges);
        ranges.sort_unstable_by_key(|r| (r.start_u32, r.end_u32));
        let mut merged: Vec<DirtyWordRange> = Vec::with_capacity(ranges.len());
        for range in ranges {
            // Coalesce adjacent or near-adjacent dirty ranges (gap <= 64 words = 256 B)
            // to avoid issuing many tiny queue uploads on neighbouring chunk updates.
            if let Some(last) = merged.last_mut()
                && range.start_u32 <= last.end_u32.saturating_add(64)
            {
                last.end_u32 = last.end_u32.max(range.end_u32);
                continue;
            }
            merged.push(range);
        }
        merged
    }

    fn alloc_block(&mut self, class_index: usize, count: usize) -> Result<u32, ArenaError> {
        let extra = if self.free_lists[class_index].is_empty() {
            SIZE_CLASSES_U64[class_index] as usize
        } else {
            0
        };
        // Linear probing at no more than half occupancy.
        let capacity = self.hash_capacity.max((2 * count).next_power_of_two());
        let new_bump = self.payload_bump_u64 + extra;
        let required = self.payload_base() + new_bump * 2 + capacity * SCENE_HASH_SLOT_WORDS;
        if required > self.words.len() {
            let max_words = self.budget_bytes / size_of::<u32>();
            if required > max_words {
                return Err(ArenaError::BudgetExceeded {
                    requested_bytes: required * size_of::<u32>(),
                    budget_bytes: self.budget_bytes,
                });
            }
            // The camera directory has a fixed size. Only the space for
            // terrain and the hash table should double on each growth.
            let fixed = self.payload_base() - SCENE_HEADER_WORDS;
            let grown = fixed
                + (required - fixed)
                    .next_power_of_two()
                    .max((self.words.len() - fixed) * 2);
            // Keep pending edits, including writes made earlier in this
            // batch. The existing payload stays at the same offsets.
            self.words.resize(grown.min(max_words), 0);
            self.rebuild_index(capacity);
        } else if capacity != self.hash_capacity {
            self.rebuild_index(capacity);
        }
        if let Some(offset) = self.free_lists[class_index].pop() {
            return Ok(offset);
        }
        let offset = self.payload_bump_u64;
        self.payload_bump_u64 = new_bump;
        Ok(u32::try_from(offset).expect("arena payload offset overflowed u32"))
    }

    fn write_payload_words(&mut self, offset_u64: u32, source: &[u64]) {
        let start_u32 = self.payload_base() + offset_u64 as usize * 2;
        for (i, &word) in source.iter().enumerate() {
            let dst = start_u32 + i * 2;
            #[expect(clippy::cast_possible_truncation, reason = "explicit low-32 split")]
            let lo = word as u32;
            self.words[dst] = lo;
            self.words[dst + 1] = (word >> 32) as u32;
        }
        let end_u32 = start_u32 + source.len() * 2;
        self.record_dirty(start_u32, end_u32);
    }

    fn rebuild_index(&mut self, capacity: usize) {
        let base = self.words.len() - capacity * SCENE_HASH_SLOT_WORDS;
        self.hash_capacity = capacity;
        self.words[1] = u32::try_from(capacity).expect("hash capacity overflowed u32");
        self.words[2] = u32::try_from(base).expect("hash base overflowed u32");
        let table = &mut self.words[base..];
        table.fill(0);
        for (&coord, slot) in &self.slots {
            Self::write_slot(table, coord, slot.offset_u64);
        }
        self.record_dirty(1, 3);
        self.record_dirty(base, self.words.len());
    }

    fn insert_hash_slot(&mut self, coord: ChunkCoord, offset_u64: u32) {
        let base = self.hash_base();
        let slot = base + Self::write_slot(&mut self.words[base..], coord, offset_u64);
        self.record_dirty(slot, slot + SCENE_HASH_SLOT_WORDS);
    }

    fn write_slot(table: &mut [u32], coord: ChunkCoord, offset_u64: u32) -> usize {
        let capacity = table.len() / SCENE_HASH_SLOT_WORDS;
        let mask = capacity - 1;
        let mut index = (chunk_hash(coord) as usize) & mask;
        for _ in 0..capacity {
            let slot = index * SCENE_HASH_SLOT_WORDS;
            if table[slot + 3] == 0 {
                table[slot] = coord.x.cast_unsigned();
                table[slot + 1] = coord.y.cast_unsigned();
                table[slot + 2] = coord.z.cast_unsigned();
                table[slot + 3] = offset_u64 + 1;
                return slot;
            }
            index = (index + 1) & mask;
        }
        unreachable!("hash table capacity is always at least 2x resident count");
    }

    fn update_hash_slot(&mut self, coord: ChunkCoord, new_offset_u64: u32) {
        let mask = self.hash_capacity - 1;
        let mut index = (chunk_hash(coord) as usize) & mask;
        for _ in 0..self.hash_capacity {
            let slot = self.hash_base() + index * SCENE_HASH_SLOT_WORDS;
            debug_assert_ne!(
                self.words[slot + 3],
                0,
                "updated chunk missing from hash table"
            );
            if self.words[slot].cast_signed() == coord.x
                && self.words[slot + 1].cast_signed() == coord.y
                && self.words[slot + 2].cast_signed() == coord.z
            {
                self.words[slot + 3] = new_offset_u64 + 1;
                self.record_dirty(slot + 3, slot + 4);
                return;
            }
            index = (index + 1) & mask;
        }
        unreachable!("updated chunk not found in hash table");
    }

    fn delete_hash_slot(&mut self, coord: ChunkCoord) {
        let mask = self.hash_capacity - 1;
        let mut index = (chunk_hash(coord) as usize) & mask;
        let mut found = None;
        for _ in 0..self.hash_capacity {
            let slot = self.hash_base() + index * SCENE_HASH_SLOT_WORDS;
            if self.words[slot + 3] == 0 {
                break;
            }
            if self.words[slot].cast_signed() == coord.x
                && self.words[slot + 1].cast_signed() == coord.y
                && self.words[slot + 2].cast_signed() == coord.z
            {
                found = Some(index);
                break;
            }
            index = (index + 1) & mask;
        }
        let Some(mut hole) = found else {
            return;
        };

        // Backward-shift deletion preserves open-addressing probe chains with zero tombstones.
        let mut curr = (hole + 1) & mask;
        loop {
            let curr_slot = self.hash_base() + curr * SCENE_HASH_SLOT_WORDS;
            if self.words[curr_slot + 3] == 0 {
                let hole_slot = self.hash_base() + hole * SCENE_HASH_SLOT_WORDS;
                self.words[hole_slot..hole_slot + SCENE_HASH_SLOT_WORDS].fill(0);
                self.record_dirty(hole_slot, hole_slot + SCENE_HASH_SLOT_WORDS);
                break;
            }
            let curr_coord = ChunkCoord {
                x: self.words[curr_slot].cast_signed(),
                y: self.words[curr_slot + 1].cast_signed(),
                z: self.words[curr_slot + 2].cast_signed(),
            };
            let bucket = (chunk_hash(curr_coord) as usize) & mask;
            let dist_hole = hole.wrapping_sub(bucket) & mask;
            let dist_curr = curr.wrapping_sub(bucket) & mask;
            if dist_hole < dist_curr {
                let hole_slot = self.hash_base() + hole * SCENE_HASH_SLOT_WORDS;
                let moved = [
                    self.words[curr_slot],
                    self.words[curr_slot + 1],
                    self.words[curr_slot + 2],
                    self.words[curr_slot + 3],
                ];
                self.words[hole_slot..hole_slot + SCENE_HASH_SLOT_WORDS].copy_from_slice(&moved);
                self.record_dirty(hole_slot, hole_slot + SCENE_HASH_SLOT_WORDS);
                hole = curr;
            }
            curr = (curr + 1) & mask;
        }
    }
}

/// Persistent scene storage with reusable staging buffers and shared
/// primary buffers on devices supporting `MAPPABLE_PRIMARY_BUFFERS`.
#[derive(Debug)]
pub struct GpuSceneArena {
    arena: SceneArena,
    upload_path: BufferUploadPath,
    gpu_buffer: wgpu::Buffer,
    staging: wgpu::util::StagingBelt,
    last_flush: ArenaFlushStats,
}

impl GpuSceneArena {
    /// Create a GPU scene arena selecting shared primary buffers when
    /// `device` has `MAPPABLE_PRIMARY_BUFFERS` enabled.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let upload_path = if device
            .features()
            .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
        {
            BufferUploadPath::SharedMappablePrimary
        } else {
            BufferUploadPath::StagingWriteBuffer
        };
        Self::with_config(
            device,
            SceneArena::for_camera(),
            upload_path,
            DEFAULT_RING_BUFFER_BYTES,
        )
    }

    /// Create a GPU scene arena with an explicit [`SceneArena`], upload path,
    /// and staging allocation size (for tuning or testing both upload paths).
    #[must_use]
    pub fn with_config(
        device: &wgpu::Device,
        mut arena: SceneArena,
        upload_path: BufferUploadPath,
        ring_bytes: usize,
    ) -> Self {
        let actual_path = match upload_path {
            BufferUploadPath::SharedMappablePrimary
                if device
                    .features()
                    .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS) =>
            {
                BufferUploadPath::SharedMappablePrimary
            }
            _ => BufferUploadPath::StagingWriteBuffer,
        };

        let initial_bytes = arena.buffer_bytes().max(64) as u64;
        let gpu_buffer =
            Self::create_arena_buffer(device, initial_bytes, actual_path, Some(&arena));
        // A populated arena passed to with_config is already resident.
        // A fresh arena still batches the first world load as one sync.
        if !arena.is_empty() {
            arena.full_sync_needed = false;
            arena.dirty_ranges.clear();
        }

        let last_flush = ArenaFlushStats {
            dirty_bytes_uploaded: 0,
            dirty_ranges_uploaded: 0,
            full_resync: false,
            arena_bytes: arena.buffer_bytes(),
            resident_chunks: arena.len(),
            lod_counts: arena.lod_counts(),
            upload_path: actual_path,
        };

        Self {
            arena,
            upload_path: actual_path,
            gpu_buffer,
            staging: wgpu::util::StagingBelt::new(ring_bytes as u64),
            last_flush,
        }
    }

    fn create_arena_buffer(
        device: &wgpu::Device,
        size: u64,
        upload_path: BufferUploadPath,
        initial: Option<&SceneArena>,
    ) -> wgpu::Buffer {
        let mut usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        if upload_path == BufferUploadPath::SharedMappablePrimary {
            usage |= wgpu::BufferUsages::MAP_WRITE;
        }
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("persistent scene arena"),
            size,
            usage,
            mapped_at_creation: initial.is_some(),
        });
        if let Some(arena) = initial {
            let mut mapped = buffer.slice(..).get_mapped_range_mut();
            for range in arena.resident_ranges() {
                let words = range.start_u32..range.end_u32;
                mapped[words.start * size_of::<u32>()..words.end * size_of::<u32>()]
                    .copy_from_slice(cast_slice(&arena.words()[words]));
            }
            drop(mapped);
            buffer.unmap();
        }
        buffer
    }

    fn stage_writes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ranges: &[DirtyWordRange],
        grow: bool,
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("stream scene payload and index"),
        });
        if grow {
            let next = Self::create_arena_buffer(
                device,
                self.arena.buffer_bytes() as u64,
                self.upload_path,
                None,
            );
            let payload_bytes = (self.arena.payload_end() * size_of::<u32>()) as u64;
            encoder.copy_buffer_to_buffer(
                &self.gpu_buffer,
                0,
                &next,
                0,
                self.gpu_buffer.size().min(payload_bytes),
            );
            self.gpu_buffer = next;
        }
        // Queue writes precede submitted commands. Encode edits after the
        // old prefix copy in the same command buffer so they always win.
        for &range in ranges {
            let bytes = cast_slice(&self.arena.words()[range.start_u32..range.end_u32]);
            let size = wgpu::BufferSize::new(bytes.len() as u64).expect("nonempty dirty range");
            self.staging
                .write_buffer(
                    &mut encoder,
                    &self.gpu_buffer,
                    range.byte_offset(),
                    size,
                    device,
                )
                .copy_from_slice(bytes);
        }
        self.staging.finish();
        queue.submit([encoder.finish()]);
        self.staging.recall();
    }

    pub(crate) fn sync_index(
        &mut self,
        camera: [i32; 3],
        up: [f32; 3],
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        if self.arena.position_index(camera) && self.arena.has_pending_writes() {
            self.flush(device, queue);
        }
        self.arena.update_sky(up);
    }

    pub(crate) const fn has_compact_index(&self) -> bool {
        self.arena.compact.is_some()
    }

    pub(crate) const fn has_index(&self) -> bool {
        self.arena.near_field.is_some()
    }

    /// Borrow the underlying persistent GPU storage buffer.
    #[must_use]
    pub const fn buffer(&self) -> &wgpu::Buffer {
        &self.gpu_buffer
    }

    /// Active buffer upload path selected for this GPU arena.
    #[must_use]
    pub const fn upload_path(&self) -> BufferUploadPath {
        self.upload_path
    }

    /// Borrow the CPU-mirrored [`SceneArena`].
    #[must_use]
    pub const fn arena(&self) -> &SceneArena {
        &self.arena
    }

    /// Mutably borrow the CPU-mirrored [`SceneArena`].
    pub const fn arena_mut(&mut self) -> &mut SceneArena {
        &mut self.arena
    }

    /// Telemetry recorded by the most recent [`Self::flush`] call.
    #[must_use]
    pub const fn last_flush_stats(&self) -> ArenaFlushStats {
        self.last_flush
    }

    /// Insert or update a single chunk in the arena without flushing yet.
    ///
    /// # Errors
    ///
    /// Propagates [`ArenaError`] from [`SceneArena::upsert_chunk`].
    pub fn upsert_chunk(&mut self, coord: ChunkCoord, s64: &S64) -> Result<(), ArenaError> {
        self.arena.upsert_chunk(coord, s64)
    }

    /// Remove a chunk from the arena without flushing yet.
    pub fn remove_chunk(&mut self, coord: ChunkCoord) -> bool {
        self.arena.remove_chunk(coord)
    }

    /// Remove all resident chunks from the arena without flushing yet.
    pub fn clear(&mut self) {
        self.arena.clear();
    }

    /// Evict chunks outside the spherical L0 horizon around `camera_m`.
    pub fn evict_outside_sphere(
        &mut self,
        camera_m: [f64; 3],
        config: &LodBandConfig,
    ) -> Vec<ChunkCoord> {
        self.arena.evict_outside_sphere(camera_m, config)
    }

    /// Flush pending dirty byte ranges without waiting for in-flight readers.
    pub fn flush(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> ArenaFlushStats {
        let required_bytes = self.arena.buffer_bytes() as u64;
        let need_realloc = required_bytes > self.gpu_buffer.size();
        let full_resync = self.arena.take_full_sync_needed();
        let ranges = if full_resync {
            self.arena.resident_ranges().to_vec()
        } else {
            self.arena.take_dirty_ranges()
        };

        if need_realloc && full_resync {
            self.gpu_buffer = Self::create_arena_buffer(
                device,
                required_bytes,
                self.upload_path,
                Some(&self.arena),
            );
        } else if need_realloc
            || (self.upload_path == BufferUploadPath::StagingWriteBuffer && !ranges.is_empty())
        {
            self.stage_writes(device, queue, &ranges, need_realloc);
        } else {
            // Do not map a live buffer while in-flight frames are reading it.
            for range in &ranges {
                let bytes = cast_slice(&self.arena.words()[range.start_u32..range.end_u32]);
                queue.write_buffer(&self.gpu_buffer, range.byte_offset(), bytes);
            }
        }
        let total_dirty_bytes: usize = ranges.iter().map(|r| r.byte_len()).sum();
        let range_count = ranges.len();

        let stats = ArenaFlushStats {
            dirty_bytes_uploaded: total_dirty_bytes,
            dirty_ranges_uploaded: range_count,
            full_resync,
            arena_bytes: self.arena.buffer_bytes(),
            resident_chunks: self.arena.len(),
            lod_counts: self.arena.lod_counts(),
            upload_path: self.upload_path,
        };
        self.last_flush = stats;
        stats
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};

    use super::{GPU_VOXEL_BUDGET_BYTES, LEAVES_PER_CHUNK, LodBandConfig, NearField, SceneArena};
    use crate::s64::{L1_DIRTY_EMPTY, S64Builder, S64Lod, l1_mark_dirty};

    fn boxed_chunk(fill: u16) -> Box<[u16; CHUNK_VOLUME]> {
        vec![fill; CHUNK_VOLUME]
            .into_boxed_slice()
            .try_into()
            .expect("chunk volume matches")
    }

    #[test]
    fn single_voxel_edit_updates_in_place_with_minimal_dirty_bytes() {
        let mut builder = S64Builder::new();
        let mut arena = SceneArena::new(64, 4096, GPU_VOXEL_BUDGET_BYTES);

        let mut chunks = Vec::new();
        for x in 0..8i32 {
            let mut mats = boxed_chunk(3);
            mats[LocalPos::new(1, 1, 1).to_index()] = 7; // make leaf 0 mixed
            let s64 = builder.build_for_chunk_material(&mats);
            let coord = ChunkCoord { x, y: 0, z: 0 };
            arena.upsert_chunk(coord, &s64).expect("insert chunk");
            chunks.push((coord, mats, s64));
        }
        // Drain initial full sync.
        assert!(arena.take_full_sync_needed());
        assert_eq!(arena.take_dirty_ranges(), Vec::new());

        let (coord0, ref mut mats0, ref s64_0) = chunks[0];
        let old_offset = arena.chunk_offset_u64(coord0).expect("offset");

        // Edit one voxel inside already-mixed leaf 0 -> same S64 size -> in-place write!
        let pos = LocalPos::new(2, 2, 2);
        mats0[pos.to_index()] = 12;
        let mut dirty = L1_DIRTY_EMPTY;
        l1_mark_dirty(&mut dirty, pos);
        let updated = builder.rebuild_partial(Some(s64_0), mats0, &dirty);
        arena.upsert_chunk(coord0, &updated).expect("update chunk");

        assert!(
            !arena.take_full_sync_needed(),
            "in-place edit must not trigger full resync"
        );
        assert_eq!(arena.chunk_offset_u64(coord0), Some(old_offset));
        let ranges = arena.take_dirty_ranges();
        assert_eq!(
            ranges.len(),
            1,
            "only one contiguous payload range should be dirty"
        );
        assert_eq!(ranges[0].byte_len(), updated.byte_len());
        assert!(
            ranges[0].byte_len() < arena.live_payload_bytes() / 4,
            "dirty upload ({}) must be a small fraction of resident arena ({})",
            ranges[0].byte_len(),
            arena.live_payload_bytes()
        );
        assert_eq!(arena.view().sample([2, 2, 2]).material, 12);
    }

    #[test]
    fn directory_size_is_independent_of_terrain_growth() {
        let mut indexed = SceneArena::for_camera();
        let mut tree = SceneArena::default();
        let mut cells = boxed_chunk(1);
        for material in cells.iter_mut().step_by(2) {
            *material = 2;
        }
        let chunk = S64Builder::new().build_for_chunk_material(&cells);
        // Full mixed payloads cross multiple size classes and buffer sizes.
        for x in -8..8 {
            let coord = ChunkCoord { x, y: 0, z: 0 };
            indexed.upsert_chunk(coord, &chunk).unwrap();
            tree.upsert_chunk(coord, &chunk).unwrap();
            assert_eq!(
                indexed.buffer_bytes() - tree.buffer_bytes(),
                NearField::WORDS * size_of::<u32>()
            );
        }
    }

    #[test]
    fn near_field_streams_changed_pages_and_rebuilds_after_a_pending_edit_is_cleared() {
        let mut arena = SceneArena::for_camera();
        let mut builder = S64Builder::new();
        let west = ChunkCoord { x: -2, y: 0, z: 0 };
        let east = ChunkCoord { x: 2, ..west };
        let red = builder.build_for_chunk_material(&boxed_chunk(1));
        let green = builder.build_for_chunk_material(&boxed_chunk(2));
        // A coarse resident exercises the camera window and S64 walk.
        arena
            .upsert_chunk(ChunkCoord { x: 4, ..west }, &red.to_l1())
            .unwrap();
        arena.upsert_chunk(west, &red).unwrap();
        arena.upsert_chunk(east, &green).unwrap();
        assert!(arena.position_index([-16, 0, 0]));
        assert!(arena.take_full_sync_needed());
        let page = NearField::page(west);
        assert_eq!(page, NearField::page(east));
        let mut gpu = arena.words().to_vec();
        assert_eq!(gpu[page], 1);
        assert!(!arena.position_index([15, 0, 0]));
        assert!(!arena.has_pending_writes());

        assert!(arena.position_index([16, 0, 0]));
        let ranges = arena.take_dirty_ranges();
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0].start_u32, page);
        assert_eq!(ranges[0].end_u32, page + 2 * LEAVES_PER_CHUNK);
        gpu[page..ranges[0].end_u32].copy_from_slice(&arena.words()[page..ranges[0].end_u32]);
        assert_eq!(gpu[page], 2);
        // A distant edit in the same slot must not touch the visible page.
        arena.upsert_chunk(west, &red).unwrap();
        assert_eq!(arena.words()[page], 2);
        arena.upsert_chunk(east, &red).unwrap();
        assert_eq!(arena.words()[page], 1);
        arena.clear();
        arena
            .upsert_chunk(ChunkCoord { x: 4, ..west }, &red.to_l1())
            .unwrap();
        arena.upsert_chunk(east, &red).unwrap();
        assert!(arena.position_index([16, 0, 0]));
        for dirty in arena.take_dirty_ranges() {
            let part = dirty.start_u32..dirty.end_u32;
            gpu[part.clone()].copy_from_slice(&arena.words()[part]);
        }
        assert_eq!(gpu[page], 1);
        assert_eq!(
            &gpu[..arena.payload_end()],
            &arena.words()[..arena.payload_end()]
        );
    }

    #[test]
    fn sky_plane_tracks_occupied_leaves_across_edits_lod_changes_and_eviction() {
        let mut arena = SceneArena::for_camera();
        let mut builder = S64Builder::new();
        let camera = [-17, 5, 0];
        let up = [-0.6, 0.8, 0.0];
        let base = ChunkCoord { x: -1, y: 0, z: 0 };
        let overhang = ChunkCoord { y: 1, ..base };
        let pane = |builder: &mut S64Builder, x, y, lod| {
            let mut cells = boxed_chunk(0);
            cells[LocalPos::new(x, y, 20).to_index()] = 16;
            builder.build_for_chunk_lod(&cells, lod)
        };
        let check = |arena: &mut SceneArena, expected: [i32; 2]| {
            arena.update_sky(up);
            let [nx, ny, nz, h] = arena.sky_plane(camera);
            assert_eq!([nx, ny, nz].map(f32::to_bits), up.map(f32::to_bits));
            let [x, y] = expected;
            let top = f64::mul_add(
                f64::from(y - camera[1]),
                f64::from(ny),
                f64::from(x - camera[0]) * f64::from(nx),
            );
            assert!((f64::from(h) - top).abs() < 1e-5);
        };
        let lower = pane(&mut builder, 15, 2, S64Lod::L2);
        arena.upsert_chunk(base, &lower).unwrap();
        assert!(arena.position_index(camera));
        check(&mut arena, [-20, 4]);
        // Same occupancy and allocation class. A mixed leaf may fill
        // its entire L1 cube although the pane itself is one metre.
        arena
            .upsert_chunk(base, &pane(&mut builder, 2, 10, S64Lod::L2))
            .unwrap();
        check(&mut arena, [-32, 12]);
        arena
            .upsert_chunk(overhang, &pane(&mut builder, 11, 20, S64Lod::L1))
            .unwrap();
        check(&mut arena, [-24, 56]);
        arena
            .upsert_chunk(overhang, &pane(&mut builder, 11, 20, S64Lod::L0))
            .unwrap();
        check(&mut arena, [-32, 64]);
        assert!(arena.remove_chunk(overhang));
        check(&mut arena, [-32, 12]);
        arena.upsert_chunk(base, &lower).unwrap();
        check(&mut arena, [-20, 4]);
        let other = [16, 5, 0];
        assert!(arena.position_index(other));
        arena.update_sky([0.0, 0.0, -1.0]);
        assert_eq!(arena.sky_plane(other)[3].to_bits(), (-20.0f32).to_bits());
        arena.clear();
        assert_eq!(arena.sky_plane(other).map(f32::to_bits), [0; 4]);
    }

    #[test]
    fn empty_layers_follow_edits_and_evictions_without_changing_residency() {
        let mut arena = SceneArena::default();
        let mut builder = S64Builder::new();
        // Empty and nonempty L0 payloads fit the same allocation class.
        let air = builder.build_for_chunk_lod(&boxed_chunk(0), S64Lod::L0);
        let stone = builder.build_for_chunk_lod(&boxed_chunk(3), S64Lod::L0);
        let low = ChunkCoord {
            x: -1,
            y: -2,
            z: -3,
        };
        let high = ChunkCoord { x: 3, y: 2, z: 1 };
        let centre = ChunkCoord { x: 0, y: 0, z: 0 };
        let lower = 1 | (2 << 10) | (3 << 20);
        let upper = 3 | (2 << 10) | (1 << 20);
        arena.upsert_chunk(low, &air).unwrap();
        arena.upsert_chunk(high, &air).unwrap();
        arena.upsert_chunk(centre, &stone).unwrap();
        let bounds = arena.words()[4..10].to_vec();
        assert_eq!(&arena.words()[10..12], &[lower, upper]);
        assert!(arena.take_full_sync_needed());
        let mut mirror = arena.words().to_vec();
        for (value, expected) in [(&stone, 0), (&air, upper)] {
            arena.upsert_chunk(high, value).unwrap();
            for range in arena.take_dirty_ranges() {
                let part = range.start_u32..range.end_u32;
                mirror[part.clone()].copy_from_slice(&arena.words()[part]);
            }
            assert_eq!(mirror, arena.words());
            assert_eq!(&mirror[4..10], &bounds);
            assert_eq!(&mirror[10..12], &[lower, expected]);
        }
        arena.upsert_chunk(low, &stone).unwrap();
        assert_eq!(&arena.words()[10..12], &[0, upper]);
        assert!(arena.remove_chunk(centre));
        let four = 4 | (4 << 10) | (4 << 20);
        assert_eq!(&arena.words()[10..12], &[0, four]);
        assert!(arena.remove_chunk(low));
        assert_eq!(&arena.words()[10..12], &[0; 2]);
        arena.clear();
        arena.upsert_chunk(centre, &stone).unwrap();
        assert_eq!(&arena.words()[10..12], &[0; 2]);
    }

    #[test]
    fn rehashing_streams_only_the_index_header_and_new_payload() {
        let mut builder = S64Builder::new();
        let coord = |x| ChunkCoord { x, y: 0, z: -1 };
        let sample = |x: i32| [32 * i64::from(x), 0, -1];
        let stone = builder.build_for_chunk_material(&boxed_chunk(3));
        let ore = builder.build_for_chunk_material(&boxed_chunk(7));
        // Leave room for nine size-class blocks and the final 32-slot
        // table so only the index needs to grow.
        let block = stone.data.len().max(ore.data.len()).next_power_of_two();
        let reserve = 9 * block + 32 * super::SCENE_HASH_SLOT_WORDS / 2;
        let mut arena = SceneArena::new(2, reserve, GPU_VOXEL_BUDGET_BYTES);
        arena.upsert_chunk(coord(0), &stone).unwrap();
        assert!(arena.take_full_sync_needed());
        let mut mirror = arena.words().to_vec();
        let start = super::SCENE_HEADER_WORDS;
        let end = start + stone.data.len() * 2;
        for x in 1..=8 {
            arena.upsert_chunk(coord(x), &ore).unwrap();
            assert!(!arena.take_full_sync_needed());
            for range in arena.take_dirty_ranges() {
                assert!(range.end_u32 <= start || range.start_u32 >= end);
                let part = range.start_u32..range.end_u32;
                mirror[part.clone()].copy_from_slice(&arena.words()[part]);
            }
            let view = super::SceneView::new(&mirror);
            assert_eq!(view.sample(sample(0)).material, 3);
            for i in 1..=x {
                assert_eq!(view.sample(sample(i)).material, 7);
            }
        }
        assert!(arena.remove_chunk(coord(4)));
        assert_eq!(arena.view().sample(sample(4)).material, 0);
        assert_eq!(arena.view().sample(sample(5)).material, 7);
        arena.clear();
        arena.upsert_chunk(coord(-1), &ore).unwrap();
        assert_eq!(arena.view().sample(sample(-1)).material, 7);
        assert_eq!(arena.view().sample(sample(0)).material, 0);
    }

    #[test]
    fn growing_the_backing_buffer_preserves_lookups_and_failed_inserts_are_atomic() {
        let stone = S64Builder::new().build_for_chunk_material(&boxed_chunk(3));
        let block = stone.data.len().next_power_of_two();
        let coord = |x| ChunkCoord { x, y: 0, z: 0 };
        let budget = (super::SCENE_HEADER_WORDS + 4 * super::SCENE_HASH_SLOT_WORDS)
            * size_of::<u32>()
            + 2 * block * size_of::<u64>();
        let mut arena = SceneArena::new(2, block, budget);
        arena.upsert_chunk(coord(0), &stone).unwrap();
        assert!(arena.take_full_sync_needed());
        let mut mirror = arena.words().to_vec();
        arena.upsert_chunk(coord(1), &stone).unwrap();
        assert!(!arena.take_full_sync_needed());
        assert_eq!(arena.buffer_bytes(), budget);
        mirror.resize(arena.words().len(), 0);
        for range in arena.take_dirty_ranges() {
            let part = range.start_u32..range.end_u32;
            mirror[part.clone()].copy_from_slice(&arena.words()[part]);
        }
        assert_eq!(mirror, arena.words());
        let before = arena.words().to_vec();
        assert!(matches!(
            arena.upsert_chunk(coord(2), &stone),
            Err(super::ArenaError::BudgetExceeded { .. })
        ));
        assert!(!arena.has_pending_writes());
        assert_eq!(arena.words(), before);
        for x in [0, 32] {
            assert_eq!(arena.view().sample([x, 0, 0]).material, 3);
        }
    }

    #[test]
    fn repeated_insert_remove_recycles_free_list_without_arena_growth() {
        let mut builder = S64Builder::new();
        let mut arena = SceneArena::new(64, 2048, GPU_VOXEL_BUDGET_BYTES);
        let solid = boxed_chunk(5);
        let s64 = builder.build_for_chunk_material(&solid);

        let c0 = ChunkCoord { x: 0, y: 0, z: 0 };
        arena.upsert_chunk(c0, &s64).expect("insert");
        let baseline_bytes = arena.buffer_bytes();

        for i in 1..200i32 {
            let prev = ChunkCoord {
                x: i - 1,
                y: 0,
                z: 0,
            };
            let next = ChunkCoord { x: i, y: 0, z: 0 };
            assert!(arena.remove_chunk(prev));
            arena.upsert_chunk(next, &s64).expect("re-insert");
            assert_eq!(arena.view().sample([i64::from(i) * 32, 0, 0]).material, 5);
            assert!(
                !arena
                    .view()
                    .sample([i64::from(i - 1) * 32, 0, 0])
                    .is_solid()
            );
        }
        assert_eq!(arena.len(), 1);
        assert_eq!(arena.buffer_bytes(), baseline_bytes);
    }

    #[test]
    fn spherical_lod_keeps_behind_camera_chunks_resident_and_evicts_beyond_4km() {
        let config = LodBandConfig::default();
        let camera = [0.0, 0.0, 0.0];

        // Directly behind a -Z camera (+Z direction): still resident in L2/L1/L0!
        assert_eq!(
            config.lod_for_chunk(camera, ChunkCoord { x: 0, y: 0, z: 4 }),
            Some(S64Lod::L2)
        );
        assert_eq!(
            config.lod_for_chunk(camera, ChunkCoord { x: 0, y: 0, z: 20 }),
            Some(S64Lod::L1)
        );
        assert_eq!(
            config.lod_for_chunk(camera, ChunkCoord { x: 0, y: 0, z: 100 }),
            Some(S64Lod::L0)
        );
        // Beyond 4096 m (> 128 chunks): evicted for sphere impostors.
        assert_eq!(
            config.lod_for_chunk(camera, ChunkCoord { x: 0, y: 0, z: 140 }),
            None
        );

        let mut builder = S64Builder::new();
        let solid = boxed_chunk(2);
        let l0 = builder.build_for_chunk_lod(&solid, S64Lod::L0);
        let mut arena = SceneArena::new(32, 512, GPU_VOXEL_BUDGET_BYTES);
        let behind_near = ChunkCoord { x: 0, y: 0, z: 5 };
        let behind_far = ChunkCoord { x: 0, y: 0, z: 100 };
        let outside = ChunkCoord { x: 0, y: 0, z: 140 };
        arena.upsert_chunk(behind_near, &l0).expect("near");
        arena.upsert_chunk(behind_far, &l0).expect("far");
        arena.upsert_chunk(outside, &l0).expect("outside");

        let evicted = arena.evict_outside_sphere(camera, &config);
        assert_eq!(evicted, vec![outside]);
        assert_eq!(arena.len(), 2);
        assert_eq!(arena.chunk_lod(behind_near), Some(S64Lod::L0));
        assert_eq!(arena.chunk_lod(behind_far), Some(S64Lod::L0));
    }

    #[test]
    fn lod_bands_fit_within_220_mb_budget_at_4km_scale() {
        let mut builder = S64Builder::new();
        let mut surface_chunk = boxed_chunk(0);
        for z in 0..32u8 {
            for y in 0..16u8 {
                for x in 0..32u8 {
                    surface_chunk[LocalPos::new(x, y, z).to_index()] = if y == 15 { 2 } else { 1 };
                }
            }
        }
        let l2 = builder.build_for_chunk_material(&surface_chunk);
        let l1 = l2.to_l1();
        let l0 = l2.to_l0();

        // Spec 05 target scale: ~2 200 L2 + ~30 000 L1 + ~200 000 L0 chunks.
        let estimated_payload_bytes =
            2_200 * l2.byte_len() + 30_000 * l1.byte_len() + 200_000 * l0.byte_len();
        let hash_table_bytes = (232_200usize * 2).next_power_of_two() * 16;
        let total_bytes = estimated_payload_bytes + hash_table_bytes;
        assert!(
            total_bytes < GPU_VOXEL_BUDGET_BYTES,
            "4 km LOD total ({total_bytes} B) exceeded 220 MiB budget ({GPU_VOXEL_BUDGET_BYTES} B)"
        );
    }
}
