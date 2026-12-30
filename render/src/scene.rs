//! GPU scene buffer: the packed form of the loaded voxel world that the
//! compute passes traverse.
//!
//! The buffer is a flat `u32` array so it can be bound as a single read-only
//! storage buffer:
//!
//! ```text
//! word 0            chunk_count
//! word 1            hash_capacity (power of two, possibly retained when empty)
//! word 2            hash_base     (word index of the chunk hash table)
//! word 3            payload_base  (word index of the S64 payload)
//! word 4..7         scene AABB min voxel `[x, y, z]` (`i32` bits, inclusive)
//! word 7..10        scene AABB max voxel `[x, y, z]` (`i32` bits, exclusive)
//! word 10..12       empty chunk layers at the low and high faces (10 bits per axis)
//! near field        optional direct leaf index for the current interactive camera
//! hash table        hash_capacity * 4 words: [coord.x, coord.y, coord.z, offset + 1]
//! payload           S64 words, split low half then high half per word
//! ```
//!
//! Both regions are addressed through the header. In a persistent arena
//! the payload grows from the front and the index grows from the end.
//! A hash slot with a zero fourth word is empty, which is why chunk payload
//! offsets are stored biased by one. Lookup is open-addressed with linear
//! probing, so a chunk query costs a couple of probes instead of the linear
//! scan over every loaded chunk that the traversal used to perform.
//!
//! [`SceneView`] is a CPU reference implementation of exactly the decode the
//! WGSL traversal performs. The shader is a transliteration of it, so the
//! tests here are what keep the two in sync: a divergence between this module
//! and `assets/shaders/common/scene.wgsl` is a bug in one of the two.

use std::collections::BTreeMap;

use cosmos_core::coord::{CHUNK_SIZE, ChunkCoord, LocalPos};
use cosmos_core::voxel::MaterialId;

use crate::chunk_gpu::ChunkGpuManager;
use crate::s64::S64Lod;

/// Header words in front of the hash table (48 bytes, 16-byte aligned).
pub const SCENE_HEADER_WORDS: usize = 12;
/// `u32` words per chunk hash slot.
pub const SCENE_HASH_SLOT_WORDS: usize = 4;
/// Returned by [`SceneView::chunk_payload_offset`] when no chunk is loaded.
pub const NO_CHUNK: u32 = u32::MAX;

/// Edge length of the cube an S64 root child covers.
const ROOT_CHILD_AXIS: i32 = 16;
/// Edge length of the cube an S64 leaf covers.
const LEAF_AXIS: i32 = 4;
const LEAVES_PER_AXIS: usize = CHUNK_SIZE / LEAF_AXIS as usize;
pub(crate) const LEAVES_PER_CHUNK: usize = LEAVES_PER_AXIS.pow(3);
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "CHUNK_SIZE is 32"
)]
const CHUNK_AXIS: i32 = CHUNK_SIZE as i32;

const UNIFORM_LEAF_FLAG_HI: u32 = 1 << 31;

/// Hash multipliers for chunk coordinates. Odd constants with well-mixed bit
/// patterns; the exact values only have to match the shader.
const HASH_X: u32 = 0x9E37_79B1;
const HASH_Y: u32 = 0x85EB_CA6B;
const HASH_Z: u32 = 0xC2B2_AE35;

/// A voxel sample: the material at a position, plus the edge length of the
/// empty axis-aligned cube the position sits in.
///
/// `skip` lets the ray march advance over provably empty space in one step —
/// a whole absent chunk, an empty S64 root child, or an empty leaf — instead
/// of stepping voxel by voxel through air.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SceneSample {
    /// Material at the sampled voxel, or `0` for empty space.
    pub material: MaterialId,
    /// Edge length of the empty aligned cube containing the sample. Always
    /// `1` for a solid voxel.
    pub skip: i32,
}

/// A resolved 4 m leaf. Mixed leaves retain the S64 masks but point
/// directly into the scene. Constants carry the largest usable skip.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ResolvedLeaf([u32; 2]);

impl ResolvedLeaf {
    pub(crate) const AIR: Self = Self::constant(0, CHUNK_AXIS);

    const fn constant(material: MaterialId, span: i32) -> Self {
        Self([material as u32, UNIFORM_LEAF_FLAG_HI | span.cast_unsigned()])
    }

    const fn coarse(material: MaterialId, span: i32) -> Self {
        Self::constant(material, if material == 0 { span } else { 1 })
    }

    const fn empty_leaf(branch_mask: u64, leaf_index: i32) -> Self {
        // The low bit of each two-bit coordinate runs over the eight
        // leaves of an aligned eight-metre cube.
        let block = 0x0033_0033_u64 << (leaf_index & 0b10_10_10);
        Self::constant(
            0,
            if branch_mask & block == 0 {
                2 * LEAF_AXIS
            } else {
                LEAF_AXIS
            },
        )
    }
}

impl SceneSample {
    const fn empty(skip: i32) -> Self {
        Self { material: 0, skip }
    }

    const fn solid(material: MaterialId) -> Self {
        Self { material, skip: 1 }
    }

    /// Depth of a liquid in this voxel along the outward radial face, in metres.
    /// Resolve partial cells through the same optical palette as the ray marcher.
    #[must_use]
    pub fn liquid_height_m(self, palette: &[crate::MaterialGpu], liquid: MaterialId) -> f32 {
        if liquid == 0 {
            return 0.0;
        }
        if self.material == liquid {
            return 1.0;
        }
        // As in material_of, a sparse palette has no optics for unknown ids.
        if let Some(entry) = palette.get(usize::from(self.material)) {
            let [base, _, _, layer] = entry.subsurface_color_pad;
            if layer < 0.0 && base.to_bits() == f32::from(liquid).to_bits() {
                return -layer;
            }
        }
        0.0
    }

    /// Whether this sample hit a non-empty voxel (`material != 0`).
    #[must_use]
    pub const fn is_solid(self) -> bool {
        self.material != 0
    }
}

/// Smallest power of two that is at least `2 * count`, and at least 1.
#[must_use]
const fn hash_capacity_for(count: usize) -> usize {
    if count == 0 {
        return 0;
    }
    (count * 2).next_power_of_two()
}

/// Chunk coordinate hash. Must stay identical to `chunk_hash` in
/// `assets/shaders/common/scene.wgsl`.
#[must_use]
pub(crate) const fn chunk_hash(coord: ChunkCoord) -> u32 {
    let x = coord.x.cast_unsigned().wrapping_mul(HASH_X);
    let y = coord.y.cast_unsigned().wrapping_mul(HASH_Y);
    let z = coord.z.cast_unsigned().wrapping_mul(HASH_Z);
    let mixed = x ^ y ^ z;
    // Final avalanche so low bits of the coordinate spread across the index.
    let mixed = mixed ^ (mixed >> 15);
    mixed.wrapping_mul(0x2545_F491) ^ (mixed >> 13)
}

// Count each occupied coordinate plane so evicting a boundary chunk
// never scans the entire volume. The sky needs the resident extent,
// including air. Short optical rays can stop at the last nonempty layer.
#[derive(Debug, Default)]
pub(crate) struct SceneBounds {
    resident: [BTreeMap<i32, usize>; 3],
    occupied: [BTreeMap<i32, usize>; 3],
}

impl SceneBounds {
    pub(crate) fn chunk_box(&self) -> Option<([i32; 3], [usize; 3])> {
        let mut first = [0; 3];
        let mut size = [0; 3];
        for (i, planes) in self.resident.iter().enumerate() {
            let (&lo, _) = planes.first_key_value()?;
            let (&hi, _) = planes.last_key_value()?;
            // The direct shader uses exact, chunk-aligned i32 voxel bounds.
            lo.checked_mul(CHUNK_AXIS)?;
            hi.checked_add(1)?.checked_mul(CHUNK_AXIS)?;
            first[i] = lo;
            size[i] = lo.abs_diff(hi) as usize + 1;
        }
        Some((first, size))
    }

    pub(crate) fn insert(&mut self, coord: ChunkCoord, occupied: bool) {
        for (axis, value) in [coord.x, coord.y, coord.z].into_iter().enumerate() {
            *self.resident[axis].entry(value).or_default() += 1;
            if occupied {
                *self.occupied[axis].entry(value).or_default() += 1;
            }
        }
    }

    pub(crate) fn remove(&mut self, coord: ChunkCoord, occupied: bool) {
        fn decrement(planes: &mut BTreeMap<i32, usize>, value: i32) {
            let count = planes.get_mut(&value).expect("removing a resident plane");
            *count -= 1;
            if *count == 0 {
                planes.remove(&value);
            }
        }
        for (axis, value) in [coord.x, coord.y, coord.z].into_iter().enumerate() {
            decrement(&mut self.resident[axis], value);
            if occupied {
                decrement(&mut self.occupied[axis], value);
            }
        }
    }

    pub(crate) fn header(&self) -> [u32; SCENE_HEADER_WORDS - 4] {
        // Each face can trim up to 1023 full chunks. When space is
        // sparser, include the excess empty layers in the optical box.
        const BITS: usize = u32::BITS as usize / 3;
        const MASK: u32 = (1u32 << BITS) - 1;
        let mut header = [0u32; SCENE_HEADER_WORDS - 4];
        for (axis, planes) in self.resident.iter().enumerate() {
            let Some((&first, _)) = planes.first_key_value() else {
                continue;
            };
            let (&last, _) = planes.last_key_value().expect("resident plane");
            let lo = |v: i32| v.saturating_mul(CHUNK_AXIS);
            let hi = |v: i32| lo(v.saturating_add(1));
            header[axis] = lo(first).cast_unsigned();
            header[axis + 3] = hi(last).cast_unsigned();
            let range = &self.occupied[axis];
            if let (Some((&near, _)), Some((&far, _))) =
                (range.first_key_value(), range.last_key_value())
            {
                let trim = |d: u32| (d / CHUNK_AXIS.cast_unsigned()).min(MASK) << (BITS * axis);
                header[6] |= trim(lo(near).abs_diff(lo(first)));
                header[7] |= trim(hi(last).abs_diff(hi(far)));
            }
        }
        header
    }
}

// A support plane of the resident terrain along local up. A chunk
// whose highest corner is below the current maximum cannot raise it.
// Only the masks are needed, even when a mixed leaf holds 64 materials.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SkyPlane {
    normal: [f32; 3],
    height: f64,
    pub(crate) peak: Option<ChunkCoord>,
}

impl SkyPlane {
    pub(crate) const fn new(normal: [f32; 3]) -> Self {
        Self {
            normal,
            height: f64::NEG_INFINITY,
            peak: None,
        }
    }

    fn project(self, p: [i32; 3]) -> f64 {
        let [x, y, z] = self.normal.map(f64::from);
        f64::mul_add(
            z,
            f64::from(p[2]),
            f64::mul_add(y, f64::from(p[1]), x * f64::from(p[0])),
        )
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "subtract camera in f64 before projecting in shader precision"
    )]
    pub(crate) fn relative_to(self, camera: [i32; 3]) -> [f32; 4] {
        if self.peak.is_none() {
            return [0.0; 4];
        }
        let [x, y, z] = self.normal;
        [x, y, z, (self.height - self.project(camera)) as f32]
    }

    pub(crate) fn include(&mut self, scene: SceneView<'_>, coord: ChunkCoord, offset: u32) {
        let edge = self
            .normal
            .map(|v| f64::from(v.max(0.0)))
            .into_iter()
            .sum::<f64>();
        let base = self.project([coord.x, coord.y, coord.z]) * f64::from(CHUNK_AXIS);
        if f64::mul_add(f64::from(CHUNK_AXIS), edge, base) <= self.height {
            return;
        }
        let header = scene.s64_word(offset);
        let coarse = S64Lod::from_bits(((header >> 24) & 3) as u8) == S64Lod::L0;
        let mut roots = u32::from(crate::s64::root_mask(header));
        let mut branch = offset + 1;
        while roots != 0 {
            let root = roots.trailing_zeros().cast_signed();
            roots &= roots - 1;
            let corner = [root & 1, (root >> 1) & 1, root >> 2];
            let origin = self
                .project(corner)
                .mul_add(f64::from(ROOT_CHILD_AXIS), base);
            let high = f64::mul_add(f64::from(ROOT_CHILD_AXIS), edge, origin);
            let address = branch;
            branch += 2;
            if high <= self.height {
                continue;
            }
            if coarse {
                self.height = high;
                self.peak = Some(coord);
                continue;
            }
            // L1 may fill the whole 4 m cube, including the air next to
            // a thin sheet. Enclose that cube at both L1 and L2.
            let mut mask = scene.s64_word(address);
            while mask != 0 {
                let leaf = mask.trailing_zeros().cast_signed();
                mask &= mask - 1;
                let corner = [leaf & 3, (leaf >> 2) & 3, leaf >> 4];
                let top = (self.project(corner) + edge).mul_add(f64::from(LEAF_AXIS), origin);
                if top > self.height {
                    self.height = top;
                    self.peak = Some(coord);
                }
            }
        }
    }
}

/// The GPU reads the header as aligned pairs of u32 words even
/// when the first word tells it the scene is empty.
pub(crate) const fn shader_words(words: &[u32]) -> &[u32] {
    match words {
        [] | [0] => &[0; SCENE_HEADER_WORDS],
        _ => words,
    }
}

/// Pack the chunks currently resident in `chunk_gpu` into the flat scene
/// buffer described in the module docs.
///
/// # Panics
///
/// Panics if chunk counts or payload offsets overflow `u32`.
#[must_use]
pub fn pack_scene_words(chunk_gpu: &ChunkGpuManager) -> Vec<u32> {
    let chunk_count = chunk_gpu.iter().count();
    let capacity = hash_capacity_for(chunk_count);
    let hash_base = SCENE_HEADER_WORDS;
    let payload_base = hash_base + capacity * SCENE_HASH_SLOT_WORDS;

    let mut hash_table = vec![0u32; capacity * SCENE_HASH_SLOT_WORDS];
    // Payload offsets are S64 word indices, so the payload is emitted in the
    // same order chunks are visited and each chunk records where it landed.
    let mut payload_words: Vec<u32> = Vec::with_capacity(chunk_gpu.total_s64_words() * 2);

    // Sorting keeps the packed payload deterministic for a given resident set,
    // which is what makes golden-image and buffer tests reproducible.
    let mut chunks = chunk_gpu.iter().map(|(_, chunk)| chunk).collect::<Vec<_>>();
    chunks.sort_by_key(|chunk| (chunk.coord.z, chunk.coord.y, chunk.coord.x));

    let mut bounds = SceneBounds::default();
    for chunk in chunks {
        let source = chunk.s64_words();
        if source.is_empty() {
            continue;
        }
        bounds.insert(chunk.coord, crate::s64::root_mask(source[0]) != 0);

        let offset = payload_words.len() / 2;
        for &word in source {
            #[expect(clippy::cast_possible_truncation, reason = "explicit low-32 split")]
            let lo = word as u32;
            let hi = (word >> 32) as u32;
            payload_words.push(lo);
            payload_words.push(hi);
        }

        insert_hash_slot(
            &mut hash_table,
            capacity,
            chunk.coord,
            u32::try_from(offset).expect("chunk payload offset overflowed u32"),
        );
    }

    let mut words = Vec::with_capacity(payload_base + payload_words.len());
    words.push(u32::try_from(chunk_count).expect("chunk count overflowed u32"));
    words.push(u32::try_from(capacity).expect("hash capacity overflowed u32"));
    words.push(u32::try_from(hash_base).expect("hash base overflowed u32"));
    words.push(u32::try_from(payload_base).expect("payload base overflowed u32"));
    words.extend(bounds.header());
    words.extend(hash_table);
    words.extend(payload_words);
    words
}

fn insert_hash_slot(table: &mut [u32], capacity: usize, coord: ChunkCoord, offset: u32) {
    debug_assert!(
        capacity.is_power_of_two(),
        "hash capacity must be a power of two"
    );
    let mask = capacity - 1;
    let mut index = (chunk_hash(coord) as usize) & mask;
    for _ in 0..capacity {
        let slot = index * SCENE_HASH_SLOT_WORDS;
        if table[slot + 3] == 0 {
            table[slot] = coord.x.cast_unsigned();
            table[slot + 1] = coord.y.cast_unsigned();
            table[slot + 2] = coord.z.cast_unsigned();
            table[slot + 3] = offset + 1;
            return;
        }
        index = (index + 1) & mask;
    }
    unreachable!("chunk hash table is sized at twice the chunk count and cannot fill");
}

pub(crate) struct CompactBranch {
    pub(crate) dominant: MaterialId,
    pub(crate) payload: u32,
    pub(crate) leaves: [u32; 64],
}

/// Read-only view over a packed scene buffer, mirroring the WGSL decode.
#[derive(Debug, Clone, Copy)]
pub struct SceneView<'a> {
    words: &'a [u32],
}

impl<'a> SceneView<'a> {
    /// Wrap a packed `u32` scene word slice.
    #[must_use]
    pub const fn new(words: &'a [u32]) -> Self {
        Self { words }
    }

    /// Number of resident chunks declared in the scene header.
    #[must_use]
    pub fn chunk_count(&self) -> u32 {
        self.words.first().copied().unwrap_or(0)
    }

    /// Whether the scene contains zero resident chunks.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chunk_count() == 0
    }

    const fn hash_capacity(&self) -> u32 {
        self.words[1]
    }

    const fn hash_base(&self) -> u32 {
        self.words[2]
    }

    const fn payload_base(&self) -> u32 {
        self.words[3]
    }

    /// One S64 word, reassembled from its low and high halves.
    const fn s64_word(&self, index: u32) -> u64 {
        self.read_pair(self.payload_base() / 2 + index)
    }

    const fn read_pair(&self, index: u32) -> u64 {
        let base = index * 2;
        let lo = self.words[base as usize] as u64;
        let hi = self.words[base as usize + 1] as u64;
        lo | (hi << 32)
    }

    /// Iterate over every resident chunk coordinate in the packed scene buffer.
    pub fn for_each_chunk<F>(&self, mut visit: F)
    where
        F: FnMut(ChunkCoord, u32),
    {
        if self.is_empty() || self.words.len() < SCENE_HEADER_WORDS {
            return;
        }
        let capacity = self.hash_capacity() as usize;
        let hash_base = self.hash_base() as usize;
        for index in 0..capacity {
            let slot = hash_base + index * SCENE_HASH_SLOT_WORDS;
            if slot + 3 >= self.words.len() {
                break;
            }
            let biased = self.words[slot + 3];
            if biased == 0 {
                continue;
            }
            let coord = ChunkCoord {
                x: self.words[slot].cast_signed(),
                y: self.words[slot + 1].cast_signed(),
                z: self.words[slot + 2].cast_signed(),
            };
            visit(coord, biased - 1);
        }
    }

    /// Reconstruct a standalone [`crate::s64::S64`] tree from a resident chunk
    /// payload offset inside the packed scene buffer.
    ///
    /// # Panics
    ///
    /// Panics if the decoded payload word length overflows `u32` or indexes past
    /// the end of the scene buffer.
    #[must_use]
    pub fn extract_chunk_s64(&self, offset: u32) -> crate::s64::S64 {
        let header = self.s64_word(offset);
        let root_mask = (header & 0xFF) as u8;
        let branch_count = ((header >> 8) & 0xF) as usize;
        let leaf_count = ((header >> 12) & 0xFFF) as usize;
        let stored_lod = S64Lod::from_bits(((header >> 24) & 0x3) as u8);

        let total_u64 = match stored_lod {
            S64Lod::L0 => {
                if root_mask == 0 {
                    1
                } else {
                    3
                }
            }
            S64Lod::L1 => 1 + branch_count * 2 + leaf_count.div_ceil(4),
            S64Lod::L2 => {
                let leaves_start = 1 + branch_count * 2;
                let mut mixed_count = 0usize;
                for leaf_idx in 0..leaf_count {
                    let word_off =
                        u32::try_from(leaves_start + leaf_idx).expect("leaf offset fits in u32");
                    let desc = self.s64_word(offset + word_off);
                    if (desc & (1u64 << 63)) == 0 {
                        mixed_count += 1;
                    }
                }
                leaves_start + leaf_count + mixed_count * 16
            }
        };

        let mut words = Vec::with_capacity(total_u64);
        for i in 0..total_u64 {
            let word_off = u32::try_from(i).expect("s64 word index fits in u32");
            words.push(self.s64_word(offset + word_off));
        }
        crate::s64::S64::new(words.into_boxed_slice())
    }

    /// Payload word offset for `coord`, or [`NO_CHUNK`] when not resident.
    #[must_use]
    pub fn chunk_payload_offset(&self, coord: ChunkCoord) -> u32 {
        const SLOT_STRIDE: u32 = 4;
        const { assert!(SLOT_STRIDE as usize == SCENE_HASH_SLOT_WORDS) };
        let capacity = self.hash_capacity();
        if capacity == 0 {
            return NO_CHUNK;
        }
        let mask = capacity - 1;
        let mut index = chunk_hash(coord) & mask;
        for _ in 0..capacity {
            let slot = (self.hash_base() + index * SLOT_STRIDE) as usize;
            let biased = self.words[slot + 3];
            if biased == 0 {
                return NO_CHUNK;
            }
            if self.words[slot].cast_signed() == coord.x
                && self.words[slot + 1].cast_signed() == coord.y
                && self.words[slot + 2].cast_signed() == coord.z
            {
                return biased - 1;
            }
            index = (index + 1) & mask;
        }
        NO_CHUNK
    }

    /// Sample the scene at a world voxel position at full resident detail (`L2`
    /// where available, or the chunk's stored `L1`/`L0` level).
    ///
    /// Walks the S64 hierarchy and reports, along with the material, how large
    /// an empty aligned cube the position sits in so a ray march can skip it.
    #[must_use]
    pub fn sample(&self, world: [i64; 3]) -> SceneSample {
        self.sample_lod(world, S64Lod::L2)
    }

    /// Sample the scene at `world`, coarsening traversal to at least `min_lod`.
    ///
    /// Mirrors `sample_chunk_lod` in `assets/shaders/common/scene.wgsl`.
    #[must_use]
    pub fn sample_lod(&self, world: [i64; 3], min_lod: S64Lod) -> SceneSample {
        if self.is_empty() {
            return SceneSample::empty(CHUNK_AXIS);
        }
        #[expect(clippy::cast_possible_truncation, reason = "chunk coords fit in i32")]
        let coord = ChunkCoord {
            x: div_floor(world[0], i64::from(CHUNK_AXIS)) as i32,
            y: div_floor(world[1], i64::from(CHUNK_AXIS)) as i32,
            z: div_floor(world[2], i64::from(CHUNK_AXIS)) as i32,
        };
        let offset = self.chunk_payload_offset(coord);
        if offset == NO_CHUNK {
            return SceneSample::empty(CHUNK_AXIS);
        }

        let local = [
            rem_floor(world[0], CHUNK_AXIS),
            rem_floor(world[1], CHUNK_AXIS),
            rem_floor(world[2], CHUNK_AXIS),
        ];

        self.sample_leaf(self.resolve_leaf(offset, local, min_lod), local)
    }

    // One packed page per occupied 16 m branch. S64 stores the mixed
    // payloads consecutively, sixteen u64s per leaf. Only the dominant
    // material of a mixed leaf has a narrower field than in S64.
    pub(crate) fn compact_branch(&self, offset: u32, root: usize) -> Option<CompactBranch> {
        let header = self.s64_word(offset);
        let rank = (header & ((1 << root) - 1)).count_ones();
        let branch = offset + 1 + 2 * rank;
        let mask = self.s64_word(branch);
        let info = self.s64_word(branch + 1);
        let descriptors = offset + 1 + 2 * ((header >> 8) & 15) as u32;
        let mixed = self.payload_base() / 2 + descriptors + ((header >> 12) & 4095) as u32;
        let mut descriptor = descriptors + (info & 0xffff_ffff) as u32;
        let mut leaves = [0; 64];
        let mut base = None;
        for (index, entry) in leaves.iter_mut().enumerate() {
            if mask & (1 << index) == 0 {
                let leaf = ResolvedLeaf::empty_leaf(mask, i32::try_from(index).expect("leaf"));
                let span = leaf.0[1] & !UNIFORM_LEAF_FLAG_HI;
                *entry = UNIFORM_LEAF_FLAG_HI | (span << 16);
                continue;
            }
            let word = self.s64_word(descriptor);
            descriptor += 1;
            let high = (word >> 32) as u32;
            let low = (word & 0xffff_ffff) as u32;
            if high & UNIFORM_LEAF_FLAG_HI != 0 {
                *entry = UNIFORM_LEAF_FLAG_HI | (LEAF_AXIS.cast_unsigned() << 16) | (low & 0xffff);
                continue;
            }
            // 11 bits of material, 6 of relative payload, 8 uniform
            // octants and 6 slice bits. Never truncate a palette id.
            let relative = low.checked_sub(*base.get_or_insert(low))?;
            if high & 0x4000_f800 != 0 || relative >= 64 * 16 || !relative.is_multiple_of(16) {
                return None;
            }
            *entry = ((high & 0x3fff_0000) << 1) | ((relative / 16) << 11) | (high & 0x7ff);
        }
        Some(CompactBranch {
            dominant: ((info >> 32) & 0xffff) as MaterialId,
            payload: mixed + base.unwrap_or(0),
            leaves,
        })
    }

    pub(crate) fn resolved_chunk(&self, offset: u32) -> [ResolvedLeaf; LEAVES_PER_CHUNK] {
        const STRIDES: [usize; 3] = [1, LEAVES_PER_AXIS, LEAVES_PER_AXIS.pow(2)];
        std::array::from_fn(|index| {
            let local = STRIDES.map(|stride| {
                let cell = (index / stride) % LEAVES_PER_AXIS;
                i32::try_from(cell).expect("leaf coordinate") * LEAF_AXIS
            });
            self.resolve_leaf(offset, local, S64Lod::L2)
        })
    }

    fn resolve_leaf(&self, offset: u32, local: [i32; 3], min_lod: S64Lod) -> ResolvedLeaf {
        let header = self.s64_word(offset);
        let root_mask = (header & 0xFF) as u32;
        if root_mask == 0 {
            return ResolvedLeaf::AIR;
        }
        let branch_count = ((header >> 8) & 0xF) as u32;
        let leaf_count = ((header >> 12) & 0xFFF) as u32;
        let stored_lod = S64Lod::from_bits(((header >> 24) & 0x3) as u8);
        let effective_lod = stored_lod.max(min_lod);

        let root_index = (local[0] / ROOT_CHILD_AXIS)
            + (local[1] / ROOT_CHILD_AXIS) * 2
            + (local[2] / ROOT_CHILD_AXIS) * 4;
        if root_mask & (1 << root_index) == 0 {
            return ResolvedLeaf::constant(0, ROOT_CHILD_AXIS);
        }

        if effective_lod == S64Lod::L0 {
            let material = if stored_lod == S64Lod::L0 {
                let packed = self.s64_word(offset + 1 + (root_index / 4).cast_unsigned());
                let shift = ((root_index % 4) * 16).cast_unsigned();
                ((packed >> shift) & 0xFFFF) as MaterialId
            } else {
                let branch_rank = (root_mask & ((1u32 << root_index) - 1)).count_ones();
                let branch_info = self.s64_word(offset + 1 + branch_rank * 2 + 1);
                ((branch_info >> 32) & 0xFFFF) as MaterialId
            };
            return ResolvedLeaf::coarse(material, ROOT_CHILD_AXIS);
        }

        let branch_rank = (root_mask & ((1u32 << root_index) - 1)).count_ones();
        let branch_word = offset + 1 + branch_rank * 2;
        let branch_mask = self.s64_word(branch_word);

        let leaf_index = ((local[0] % ROOT_CHILD_AXIS) / LEAF_AXIS)
            + ((local[1] % ROOT_CHILD_AXIS) / LEAF_AXIS) * 4
            + ((local[2] % ROOT_CHILD_AXIS) / LEAF_AXIS) * 16;
        if branch_mask & (1u64 << leaf_index) == 0 {
            return ResolvedLeaf::empty_leaf(branch_mask, leaf_index);
        }
        let leaf_base = (self.s64_word(branch_word + 1) & 0xFFFF_FFFF) as u32;
        let prefix = (1u64 << leaf_index) - 1;
        let leaf_rank = (branch_mask & prefix).count_ones();

        let leaves_start = offset + 1 + branch_count * 2;
        if effective_lod == S64Lod::L1 {
            let material = if stored_lod == S64Lod::L1 {
                let global_leaf = leaf_base + leaf_rank;
                let packed = self.s64_word(leaves_start + global_leaf / 4);
                let shift = (global_leaf % 4) * 16;
                ((packed >> shift) & 0xFFFF) as MaterialId
            } else {
                let descriptor = self.s64_word(leaves_start + leaf_base + leaf_rank);
                ((descriptor >> 32) & 0xFFFF) as MaterialId
            };
            return ResolvedLeaf::coarse(material, LEAF_AXIS);
        }

        let descriptor = self.s64_word(leaves_start + leaf_base + leaf_rank);
        if (descriptor >> 32) as u32 & UNIFORM_LEAF_FLAG_HI != 0 {
            return ResolvedLeaf::constant((descriptor & 0xFFFF) as MaterialId, LEAF_AXIS);
        }

        let payload_start = leaves_start + leaf_count;
        let payload = self.payload_base() / 2 + payload_start + (descriptor & 0xFFFF_FFFF) as u32;
        ResolvedLeaf([payload, (descriptor >> 32) as u32])
    }

    fn sample_leaf(&self, leaf: ResolvedLeaf, local: [i32; 3]) -> SceneSample {
        let [value, high] = leaf.0;
        if high & UNIFORM_LEAF_FLAG_HI != 0 {
            return if value == 0 {
                SceneSample::empty((high & !UNIFORM_LEAF_FLAG_HI).cast_signed())
            } else {
                SceneSample::solid(MaterialId::try_from(value).expect("material id"))
            };
        }
        let voxel_index = (local[0] % LEAF_AXIS)
            + (local[1] % LEAF_AXIS) * LEAF_AXIS
            + (local[2] % LEAF_AXIS) * LEAF_AXIS * LEAF_AXIS;
        let packed = self.read_pair(value + (voxel_index / 4).cast_unsigned());
        let shift = ((voxel_index % 4) * 16).cast_unsigned();
        let material = ((packed >> shift) & 0xFFFF) as MaterialId;
        if material == 0 {
            let octant = ((local[0] >> 1) & 1) | (local[1] & 2) | ((local[2] & 2) << 1);
            let mask = high >> (crate::s64::UNIFORM_OCTANTS_SHIFT - u32::BITS);
            return SceneSample::empty(if mask & (1 << octant) == 0 { 1 } else { 2 });
        }
        SceneSample::solid(material)
    }

    /// Convenience wrapper matching the old occupancy query.
    #[must_use]
    pub fn is_occupied(&self, world: [i64; 3]) -> bool {
        self.sample(world).is_solid()
    }
}

const fn div_floor(value: i64, divisor: i64) -> i64 {
    value.div_euclid(divisor)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "remainder modulo 32 fits in 0..32"
)]
const fn rem_floor(value: i64, divisor: i32) -> i32 {
    value.rem_euclid(divisor as i64) as i32
}

/// Local position within a chunk, for cross-checking against [`crate::s64::S64`].
///
/// # Panics
///
/// Never panics because `rem_floor(world, 32)` is always in `0..32`.
#[must_use]
pub fn local_pos(world: [i64; 3]) -> LocalPos {
    LocalPos::new(
        u8::try_from(rem_floor(world[0], CHUNK_AXIS)).expect("local x fits in u8"),
        u8::try_from(rem_floor(world[1], CHUNK_AXIS)).expect("local y fits in u8"),
        u8::try_from(rem_floor(world[2], CHUNK_AXIS)).expect("local z fits in u8"),
    )
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};

    use super::{NO_CHUNK, SceneView, hash_capacity_for, local_pos, pack_scene_words};
    use crate::chunk_gpu::{ChunkGpuManager, ChunkUpload};
    use crate::s64::S64Builder;

    fn boxed_chunk(fill: u16) -> Box<[u16; CHUNK_VOLUME]> {
        vec![fill; CHUNK_VOLUME]
            .into_boxed_slice()
            .try_into()
            .expect("chunk volume matches")
    }

    /// Build a scene buffer from `(coord, materials)` pairs.
    fn scene_from(chunks: &[(ChunkCoord, Box<[u16; CHUNK_VOLUME]>)]) -> Vec<u32> {
        let mut builder = S64Builder::new();
        let mut manager = ChunkGpuManager::new();
        let uploads = chunks
            .iter()
            .map(|(coord, materials)| {
                let s64 = builder.build_for_chunk_material(materials);
                ChunkUpload {
                    coord: *coord,
                    s64_data: s64.data,
                }
            })
            .collect::<Vec<_>>();
        manager.apply_uploads(uploads);
        pack_scene_words(&manager)
    }

    fn world_of(coord: ChunkCoord, local: LocalPos) -> [i64; 3] {
        [
            i64::from(coord.x) * 32 + i64::from(local.x),
            i64::from(coord.y) * 32 + i64::from(local.y),
            i64::from(coord.z) * 32 + i64::from(local.z),
        ]
    }

    #[test]
    fn hash_capacity_is_at_least_double_the_chunk_count() {
        assert_eq!(hash_capacity_for(0), 0);
        assert_eq!(hash_capacity_for(1), 2);
        assert_eq!(hash_capacity_for(3), 8);
        assert_eq!(hash_capacity_for(8), 16);
        assert_eq!(hash_capacity_for(33), 128);
    }

    #[test]
    fn empty_scene_reports_no_chunks() {
        let words = scene_from(&[]);
        let view = SceneView::new(&words);
        assert!(view.is_empty());
        assert_eq!(
            view.chunk_payload_offset(ChunkCoord { x: 0, y: 0, z: 0 }),
            NO_CHUNK
        );
        // An empty scene still yields a chunk-sized skip so a ray does not
        // crawl through it one voxel at a time.
        assert_eq!(view.sample([0, 0, 0]).skip, 32);
        assert!(!view.sample([0, 0, 0]).is_solid());
    }

    #[test]
    fn uniform_chunk_round_trips_every_voxel() {
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let words = scene_from(&[(coord, boxed_chunk(7))]);
        let view = SceneView::new(&words);

        assert_eq!(view.chunk_count(), 1);
        for z in 0..32u8 {
            for y in 0..32u8 {
                for x in 0..32u8 {
                    let local = LocalPos::new(x, y, z);
                    let sample = view.sample(world_of(coord, local));
                    assert_eq!(sample.material, 7, "voxel {x},{y},{z}");
                    assert_eq!(sample.skip, 1);
                }
            }
        }
    }

    /// The decode must agree with `S64::query` for every voxel of a sparse
    /// chunk — this is the test that pins the shader transliteration.
    #[test]
    fn sparse_chunk_matches_s64_query_for_every_voxel() {
        let coord = ChunkCoord { x: -2, y: 1, z: 3 };
        let mut materials = boxed_chunk(0);
        // A mix of uniform leaves, mixed leaves, and empty regions.
        for (index, slot) in materials.iter_mut().enumerate() {
            let x = index % 32;
            let y = (index / 32) % 32;
            let z = index / 1024;
            if y < 4 {
                *slot = 1; // uniform floor leaves
            } else if y < 8 && x % 3 == 0 {
                *slot = u16::try_from(2 + (x + z) % 5).expect("material fits in u16");
            } else if x == 20 && z == 20 && y < 24 {
                *slot = 9; // a pillar, forcing mixed leaves
            }
        }

        let mut builder = S64Builder::new();
        let expected = builder.build_for_chunk_material(&materials);
        let words = scene_from(&[(coord, materials)]);
        let view = SceneView::new(&words);

        for z in 0..32u8 {
            for y in 0..32u8 {
                for x in 0..32u8 {
                    let local = LocalPos::new(x, y, z);
                    let world = world_of(coord, local);
                    assert_eq!(
                        view.sample(world).material,
                        expected.query(local),
                        "voxel {x},{y},{z}"
                    );
                    assert_eq!(local_pos(world), local);
                }
            }
        }
    }

    #[test]
    fn empty_regions_report_the_hierarchy_level_that_is_empty() {
        let coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let mut materials = boxed_chunk(0);
        // Fill only the leaf at local (0..4)^3, leaving the rest empty.
        for z in 0..4usize {
            for y in 0..4usize {
                for x in 0..4usize {
                    materials[x + y * 32 + z * 1024] = 5;
                }
            }
        }
        let words = scene_from(&[(coord, materials)]);
        let view = SceneView::new(&words);

        // Inside the filled leaf: solid, no skip.
        assert_eq!(view.sample([1, 1, 1]).skip, 1);
        assert!(view.sample([1, 1, 1]).is_solid());
        // A sibling leaf inside the same populated root child is leaf-sized.
        assert_eq!(view.sample([5, 1, 1]).skip, 4);
        // A different root child of the same chunk is root-child-sized.
        assert_eq!(view.sample([20, 1, 1]).skip, 16);
        let empty = scene_from(&[(coord, boxed_chunk(0))]);
        let loaded = SceneView::new(&empty);
        assert_eq!(loaded.chunk_count(), 1);
        assert_eq!(loaded.sample([20, 1, 1]).skip, 32);
        // A neighbouring chunk is absent entirely.
        assert_eq!(view.sample([40, 1, 1]).skip, 32);
    }

    #[test]
    fn empty_leaf_skips_eight_metres_only_with_seven_empty_siblings() {
        let coord = ChunkCoord { x: -1, y: 1, z: -1 };
        let corner = |i: u8| LocalPos::new(4 * (i % 4), 4 * (i / 4 % 4), 4 * (i / 16));
        let cube = |p: LocalPos| [p.x / 8, p.y / 8, p.z / 8];
        for occupied in (0..64).map(corner) {
            let mut cells = boxed_chunk(0);
            cells[occupied.to_index()] = 5;
            let words = scene_from(&[(coord, cells)]);
            let view = SceneView::new(&words);
            for point in (0..64).map(corner) {
                let sample = view.sample(world_of(coord, point));
                let expected = if point == occupied {
                    1
                } else if cube(point) == cube(occupied) {
                    4
                } else {
                    8
                };
                assert_eq!(sample.skip, expected, "{point:?}, occupied {occupied:?}");
            }
        }
    }

    #[test]
    fn mixed_leaves_skip_empty_octants_across_the_world_origin() {
        for x in [-1, 0] {
            let coord = ChunkCoord { x, y: -1, z: 0 };
            let mut cells = boxed_chunk(0);
            for z in 0..4 {
                for y in 0..4 {
                    for x in 0..4 {
                        // Leave just the octants off the diagonal empty.
                        if (x < 2) == (z < 2) && y % 2 == 0 {
                            cells[LocalPos::new(x, y, z).to_index()] = 5;
                        }
                    }
                }
            }
            let words = scene_from(&[(coord, cells)]);
            let view = SceneView::new(&words);
            for z in 0..4 {
                for y in 0..4 {
                    for x in 0..4 {
                        let local = LocalPos::new(x, y, z);
                        let sample = view.sample(world_of(coord, local));
                        assert_eq!(sample.skip, if (x < 2) == (z < 2) { 1 } else { 2 });
                    }
                }
            }
        }
    }

    #[test]
    fn many_chunks_all_resolve_through_the_hash_table() {
        let mut chunks = Vec::new();
        for x in -3..3i32 {
            for z in -3..3i32 {
                let mut materials = boxed_chunk(0);
                // Distinct material per chunk so a wrong slot is detectable.
                let material =
                    u16::try_from(((x + 3) * 6 + (z + 3)) + 1).expect("material fits in u16");
                materials[0] = material;
                chunks.push((ChunkCoord { x, y: 0, z }, materials));
            }
        }
        let words = scene_from(&chunks);
        let view = SceneView::new(&words);

        assert_eq!(view.chunk_count(), 36);
        for (coord, materials) in &chunks {
            let world = world_of(*coord, LocalPos::new(0, 0, 0));
            assert_eq!(
                view.sample(world).material,
                materials[0],
                "chunk {},{},{}",
                coord.x,
                coord.y,
                coord.z
            );
        }
        // A coordinate that was never inserted must miss.
        assert_eq!(
            view.chunk_payload_offset(ChunkCoord {
                x: 99,
                y: 99,
                z: 99
            }),
            NO_CHUNK
        );
    }

    #[test]
    fn negative_coordinates_use_floor_division() {
        let coord = ChunkCoord {
            x: -1,
            y: -1,
            z: -1,
        };
        let words = scene_from(&[(coord, boxed_chunk(3))]);
        let view = SceneView::new(&words);

        // World voxel -1 belongs to chunk -1 at local 31.
        assert_eq!(view.sample([-1, -1, -1]).material, 3);
        assert_eq!(view.sample([-32, -32, -32]).material, 3);
        // Voxel 0 is in chunk 0, which is not resident.
        assert!(!view.sample([0, 0, 0]).is_solid());
    }
}
