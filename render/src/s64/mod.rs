//! Sparse 64-Tree (`2^3 -> 4^3 -> 4^3`) builder, 512-bit partial rebuilds, and LOD extraction.

use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};
use cosmos_core::voxel::MaterialId;
use rayon::prelude::*;

const ROOT_AXIS_SPLIT: usize = 2;
const ROOT_CHILDREN: usize = ROOT_AXIS_SPLIT * ROOT_AXIS_SPLIT * ROOT_AXIS_SPLIT;
const LEAF_AXIS: usize = 4;
const LEAF_VOLUME: usize = LEAF_AXIS * LEAF_AXIS * LEAF_AXIS;
const MIXED_LEAF_WORDS: usize = LEAF_VOLUME / 4;
const UNIFORM_LEAF_FLAG: u64 = 1u64 << 63;

// Header word layout:
//   bits  0..8   root_mask (8 bits, one per 16^3 octant)
//   bits  8..12  branch_count (0..=8)
//   bits 12..24  leaf_count (0..=512)
//   bits 24..26  lod (0 = L2, 1 = L1, 2 = L0)
//   bits 32..48  chunk dominant MaterialId
const HEADER_ROOT_MASK_BITS: u32 = 8;
const HEADER_BRANCH_COUNT_BITS: u32 = 4;
const HEADER_LEAF_COUNT_BITS: u32 = 12;
const HEADER_LOD_BITS: u32 = 2;
const HEADER_BRANCH_COUNT_SHIFT: u32 = HEADER_ROOT_MASK_BITS;
const HEADER_LEAF_COUNT_SHIFT: u32 = HEADER_BRANCH_COUNT_SHIFT + HEADER_BRANCH_COUNT_BITS;
const HEADER_LOD_SHIFT: u32 = HEADER_LEAF_COUNT_SHIFT + HEADER_LEAF_COUNT_BITS;
const HEADER_DOMINANT_SHIFT: u32 = 32;
const HEADER_ROOT_MASK_MASK: u64 = (1u64 << HEADER_ROOT_MASK_BITS) - 1;
const HEADER_BRANCH_COUNT_MASK: u64 = (1u64 << HEADER_BRANCH_COUNT_BITS) - 1;
const HEADER_LEAF_COUNT_MASK: u64 = (1u64 << HEADER_LEAF_COUNT_BITS) - 1;
const HEADER_LOD_MASK: u64 = (1u64 << HEADER_LOD_BITS) - 1;
const DOMINANT_MATERIAL_SHIFT: u32 = 32;
/// Bits 48..56 of a mixed L2 descriptor mark the eight uniform 2 m octants.
pub(crate) const UNIFORM_OCTANTS_SHIFT: u32 = 48;
const DOMINANT_MATERIAL_MASK: u64 = 0xFFFF;

pub(crate) const fn occupied_root(header: u64) -> bool {
    header & HEADER_ROOT_MASK_MASK != 0
}

const ROOT_CHILD_AXIS: usize = 16;
const ROOT_CHILD_LEAF_AXIS: usize = ROOT_CHILD_AXIS / LEAF_AXIS;

/// 512-bit L1 dirty mask: one bit per `4x4x4` leaf (`8` octants x `64` leaves).
///
/// Indexing matches [`l1_root_index`] (word `0..8`) and [`l1_leaf_index`] (bit `0..64`).
pub type L1DirtyMask = [u64; 8];

/// Empty 512-bit dirty mask (no leaves dirty).
pub const L1_DIRTY_EMPTY: L1DirtyMask = [0u64; 8];

/// Full 512-bit dirty mask (all 512 leaves dirty, triggering a full rebuild).
pub const L1_DIRTY_ALL: L1DirtyMask = [u64::MAX; 8];

/// Level of detail encoded by an [`S64`] tree.
///
/// Ordered from finest (`L2`) to coarsest (`L0`) so `stored_lod.max(min_lod)`
/// selects the coarser effective sampling level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum S64Lod {
    /// Full 1 m voxel precision (`2^3 -> 4^3 -> 4^3` with mixed leaf payloads).
    L2 = 0,
    /// 4 m macro-voxels (`4^3` leaf occupancy + packed dominant `MaterialId`s).
    L1 = 1,
    /// 16 m octant silhouettes (`2^3` octant occupancy + 8 dominant `MaterialId`s).
    L0 = 2,
}

impl S64Lod {
    /// Decode a 2-bit LOD tag from an S64 header word.
    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        match bits {
            0 => Self::L2,
            1 => Self::L1,
            _ => Self::L0,
        }
    }

    /// Encode this LOD level as a 2-bit header field value.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self as u64
    }
}

/// Statistics produced by [`S64Builder::rebuild_partial_with_stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PartialRebuildStats {
    /// Number of `4x4x4` leaves sampled from the flat voxel array.
    pub rebuilt_leaves: usize,
    /// Number of non-empty `4x4x4` leaves copied directly from the previous S64 tree.
    pub reused_leaves: usize,
    /// Number of `16^3` octants copied wholesale without touching their leaves.
    pub reused_octants: usize,
}

/// Octant index (`0..8`) for a local voxel coordinate, indexing the word in [`L1DirtyMask`].
#[must_use]
pub const fn l1_root_index(local: LocalPos) -> usize {
    (local.x as usize / ROOT_CHILD_AXIS)
        + (local.y as usize / ROOT_CHILD_AXIS) * ROOT_AXIS_SPLIT
        + (local.z as usize / ROOT_CHILD_AXIS) * ROOT_AXIS_SPLIT * ROOT_AXIS_SPLIT
}

/// Leaf index (`0..64`) inside its `16^3` octant, indexing the bit in `L1DirtyMask[root_index]`.
#[must_use]
pub const fn l1_leaf_index(local: LocalPos) -> usize {
    ((local.x as usize % ROOT_CHILD_AXIS) / LEAF_AXIS)
        + (((local.y as usize % ROOT_CHILD_AXIS) / LEAF_AXIS) * ROOT_CHILD_LEAF_AXIS)
        + (((local.z as usize % ROOT_CHILD_AXIS) / LEAF_AXIS)
            * ROOT_CHILD_LEAF_AXIS
            * ROOT_CHILD_LEAF_AXIS)
}

/// Set the single dirty bit corresponding to `local` in `mask`.
pub const fn l1_mark_dirty(mask: &mut L1DirtyMask, local: LocalPos) {
    let root = l1_root_index(local);
    let leaf = l1_leaf_index(local);
    mask[root] |= 1u64 << leaf;
}

/// Count how many `4x4x4` leaves are marked dirty in `mask`.
#[must_use]
pub const fn l1_dirty_count(mask: &L1DirtyMask) -> u32 {
    mask[0].count_ones()
        + mask[1].count_ones()
        + mask[2].count_ones()
        + mask[3].count_ones()
        + mask[4].count_ones()
        + mask[5].count_ones()
        + mask[6].count_ones()
        + mask[7].count_ones()
}

/// Input item for [`rebuild_chunks_parallel`].
#[derive(Debug, Clone, Copy)]
pub struct ChunkRebuildInput<'a> {
    /// World chunk coordinate being rebuilt.
    pub coord: ChunkCoord,
    /// Previously encoded S64 tree for incremental leaf reuse, if resident.
    pub existing: Option<&'a S64>,
    /// Flat dense `32^3` chunk material array.
    pub material: &'a [MaterialId; CHUNK_VOLUME],
    /// 512-bit L1 dirty mask selecting which `4x4x4` leaves must be resampled.
    pub dirty_mask: L1DirtyMask,
    /// Target S64 LOD level to emit.
    pub target_lod: S64Lod,
}

/// Output item from [`rebuild_chunks_parallel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkRebuildResult {
    /// World chunk coordinate that was rebuilt.
    pub coord: ChunkCoord,
    /// Rebuilt S64 tree at the requested LOD.
    pub s64: S64,
    /// Leaf and octant reuse statistics from the build.
    pub stats: PartialRebuildStats,
}

/// Rebuild small batches inline and bulk uploads in parallel.
#[must_use]
pub fn rebuild_chunks_parallel(inputs: &[ChunkRebuildInput<'_>]) -> Vec<ChunkRebuildResult> {
    if inputs.len() <= rayon::current_num_threads() {
        let mut builder = S64Builder::new();
        return inputs
            .iter()
            .map(|input| rebuild_chunk(&mut builder, input))
            .collect();
    }
    inputs
        .par_iter()
        .map_init(S64Builder::new, rebuild_chunk)
        .collect()
}

fn rebuild_chunk(builder: &mut S64Builder, input: &ChunkRebuildInput<'_>) -> ChunkRebuildResult {
    let (s64, stats) = match input.target_lod {
        S64Lod::L2 => {
            builder.rebuild_partial_with_stats(input.existing, input.material, &input.dirty_mask)
        }
        S64Lod::L1 | S64Lod::L0 => {
            if let Some(prev) = input.existing.filter(|s| s.lod_level() == S64Lod::L2) {
                let (l2, stats) = builder.rebuild_partial_with_stats(
                    Some(prev),
                    input.material,
                    &input.dirty_mask,
                );
                (l2.to_lod(input.target_lod), stats)
            } else {
                let built = builder.build_for_chunk_lod(input.material, input.target_lod);
                let stats = PartialRebuildStats {
                    rebuilt_leaves: ROOT_CHILDREN * LEAF_VOLUME,
                    reused_leaves: 0,
                    reused_octants: 0,
                };
                (built, stats)
            }
        }
    };
    ChunkRebuildResult {
        coord: input.coord,
        s64,
        stats,
    }
}

/// Compressed 3-level hybrid Sparse 64-Tree (`2^3 -> 4^3 -> 4^3`) for one `32^3` chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct S64 {
    /// Packed `u64` S64 words (header, branches, leaf descriptors/dominant IDs, and mixed payloads).
    pub data: Box<[u64]>,
}

impl S64 {
    /// Wrap a pre-encoded S64 `u64` word slice.
    #[must_use]
    pub const fn new(data: Box<[u64]>) -> Self {
        Self { data }
    }

    /// The encoded level of detail of this tree.
    #[must_use]
    pub fn lod_level(&self) -> S64Lod {
        S64Layout::parse(&self.data).lod
    }

    /// Chunk-level L0 dominant non-empty `MaterialId`, or `0` if empty.
    #[must_use]
    pub fn dominant_material(&self) -> MaterialId {
        S64Layout::parse(&self.data).dominant_material
    }

    /// Byte size of the packed S64 payload.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.data.len() * std::mem::size_of::<u64>()
    }

    /// Dominant non-empty `MaterialId` for `16^3` octant `root_index` (`0..8`), or `0` if empty.
    ///
    /// # Panics
    ///
    /// Panics if `root_index >= 8`.
    #[must_use]
    pub fn octant_dominant_material(&self, root_index: usize) -> MaterialId {
        assert!(root_index < ROOT_CHILDREN, "octant index out of bounds");
        let layout = S64Layout::parse(&self.data);
        layout.octant_dominant_material(root_index)
    }

    /// Dominant non-empty `MaterialId` for `4^3` leaf `(root_index, leaf_index)`, or `0` if empty.
    ///
    /// On L0 trees, returns the containing octant's dominant material.
    ///
    /// # Panics
    ///
    /// Panics if `root_index >= 8` or `leaf_index >= 64`.
    #[must_use]
    pub fn leaf_dominant_material(&self, root_index: usize, leaf_index: usize) -> MaterialId {
        assert!(root_index < ROOT_CHILDREN, "octant index out of bounds");
        assert!(leaf_index < LEAF_VOLUME, "leaf index out of bounds");
        let layout = S64Layout::parse(&self.data);
        if layout.root_mask & (1u8 << root_index) == 0 {
            return 0;
        }
        if layout.lod == S64Lod::L0 {
            return layout.octant_dominant_material(root_index);
        }
        let branch_rank = rank_bits(u64::from(layout.root_mask), root_index);
        let branch = layout.branch(branch_rank);
        if branch.mask & (1u64 << leaf_index) == 0 {
            return 0;
        }
        let leaf_rank = rank_bits(branch.mask, leaf_index);
        layout.leaf_dominant_material(branch.leaf_base + leaf_rank)
    }

    /// Query the material at `local` at this tree's native LOD.
    #[must_use]
    pub fn query(&self, local: LocalPos) -> MaterialId {
        self.query_lod(local, self.lod_level())
    }

    /// Query the material at `local`, coarsening to at least `min_lod`.
    #[must_use]
    pub fn query_lod(&self, local: LocalPos, min_lod: S64Lod) -> MaterialId {
        let layout = S64Layout::parse(&self.data);
        let effective = layout.lod.max(min_lod);
        let root_index = l1_root_index(local);
        if layout.root_mask & (1u8 << root_index) == 0 {
            return 0;
        }

        if effective == S64Lod::L0 {
            return layout.octant_dominant_material(root_index);
        }

        let branch_rank = rank_bits(u64::from(layout.root_mask), root_index);
        let branch = layout.branch(branch_rank);
        let leaf_index = l1_leaf_index(local);
        if branch.mask & (1u64 << leaf_index) == 0 {
            return 0;
        }

        let leaf_rank = rank_bits(branch.mask, leaf_index);
        if effective == S64Lod::L1 {
            return layout.leaf_dominant_material(branch.leaf_base + leaf_rank);
        }

        layout.leaf_material(branch.leaf_base + leaf_rank, local)
    }

    /// Test the materials available to distant rays. A coarsened L1
    /// tree can still be read at L0, using the original octant votes.
    pub(crate) fn any_dominant_material(&self, matches: impl Fn(MaterialId) -> bool) -> bool {
        let layout = S64Layout::parse(&self.data);
        (0..ROOT_CHILDREN).any(|i| matches(layout.octant_dominant_material(i)))
            || (layout.lod != S64Lod::L0
                && (0..layout.leaf_count).any(|i| matches(layout.leaf_dominant_material(i))))
    }

    /// Derive a compact L1 (4 m macro-voxel) S64 tree from an L2 or L1 tree.
    #[must_use]
    pub fn to_l1(&self) -> Self {
        let layout = S64Layout::parse(&self.data);
        if layout.lod == S64Lod::L1 {
            return self.clone();
        }
        if layout.lod == S64Lod::L0 {
            // Cannot invent L1 leaf detail from L0; return L0 unchanged.
            return self.clone();
        }
        let packed_leaf_words = layout.leaf_count.div_ceil(4);
        let mut out = Vec::with_capacity(1 + layout.branch_count * 2 + packed_leaf_words);
        out.push(pack_header(
            layout.root_mask,
            layout.branch_count,
            layout.leaf_count,
            S64Lod::L1,
            layout.dominant_material,
        ));
        for branch_idx in 0..layout.branch_count {
            let branch = layout.branch(branch_idx);
            out.push(branch.mask);
            out.push(pack_branch_info(branch.leaf_base, branch.dominant_material));
        }
        let mut word = 0u64;
        for leaf_idx in 0..layout.leaf_count {
            let dominant = layout.leaf_dominant_material(leaf_idx);
            let lane = leaf_idx % 4;
            word |= u64::from(dominant) << (lane * 16);
            if lane == 3 || leaf_idx + 1 == layout.leaf_count {
                out.push(word);
                word = 0;
            }
        }
        Self::new(out.into_boxed_slice())
    }

    /// Derive a compact L0 (16 m octant silhouette, 8–24 bytes) S64 tree.
    #[must_use]
    pub fn to_l0(&self) -> Self {
        let layout = S64Layout::parse(&self.data);
        if layout.lod == S64Lod::L0 {
            return self.clone();
        }
        let mut octants = [0u16; ROOT_CHILDREN];
        for (root_idx, slot) in octants.iter_mut().enumerate() {
            *slot = layout.octant_dominant_material(root_idx);
        }
        pack_l0_words(layout.root_mask, layout.dominant_material, &octants)
    }

    /// Convert this tree to `target_lod` (coarsening only).
    #[must_use]
    pub fn to_lod(&self, target_lod: S64Lod) -> Self {
        match target_lod {
            S64Lod::L2 => self.clone(),
            S64Lod::L1 => self.to_l1(),
            S64Lod::L0 => self.to_l0(),
        }
    }

    /// Visit every non-empty `4x4x4` leaf of an `L2` tree without scanning
    /// empty octants or empty leaves.
    ///
    /// Uniform `4x4x4` leaves are reported with `is_uniform = true` and `local`
    /// set to the leaf's minimum corner; mixed-leaf voxels are reported with
    /// `is_uniform = false` and `local` set to each non-empty voxel's position.
    /// Non-L2 trees return immediately without visiting anything.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "local voxel coordinates inside a 32^3 chunk always fit in 0..32 (u8)"
    )]
    pub fn visit_l2_occupied<F>(&self, mut visit: F)
    where
        F: FnMut(LocalPos, MaterialId, bool),
    {
        let layout = S64Layout::parse(&self.data);
        if layout.lod != S64Lod::L2 || layout.root_mask == 0 {
            return;
        }
        let payload_base = layout.payload_base();
        let mut root_bits = layout.root_mask;
        let mut branch_rank = 0usize;
        while root_bits != 0 {
            let root_index = root_bits.trailing_zeros() as usize;
            root_bits &= root_bits - 1;
            let root_base = root_child_base(root_index);
            let branch = layout.branch(branch_rank);
            branch_rank += 1;

            let mut leaf_bits = branch.mask;
            let mut leaf_rank = 0usize;
            while leaf_bits != 0 {
                let leaf_index = leaf_bits.trailing_zeros() as usize;
                leaf_bits &= leaf_bits - 1;
                let global_leaf = branch.leaf_base + leaf_rank;
                leaf_rank += 1;

                let leaf_origin = [
                    (root_base[0] + (leaf_index % ROOT_CHILD_LEAF_AXIS) * LEAF_AXIS) as u8,
                    (root_base[1]
                        + ((leaf_index / ROOT_CHILD_LEAF_AXIS) % ROOT_CHILD_LEAF_AXIS) * LEAF_AXIS)
                        as u8,
                    (root_base[2]
                        + (leaf_index / (ROOT_CHILD_LEAF_AXIS * ROOT_CHILD_LEAF_AXIS)) * LEAF_AXIS)
                        as u8,
                ];

                let descriptor = layout.raw_leaf_descriptor(global_leaf);
                if descriptor & UNIFORM_LEAF_FLAG != 0 {
                    let mat = (descriptor & 0xFFFF) as MaterialId;
                    if mat != 0 {
                        visit(
                            LocalPos::new(leaf_origin[0], leaf_origin[1], leaf_origin[2]),
                            mat,
                            true,
                        );
                    }
                } else {
                    let payload_offset = payload_base + (descriptor & 0xFFFF_FFFF) as usize;
                    for word_idx in 0..MIXED_LEAF_WORDS {
                        let word = layout.words[payload_offset + word_idx];
                        if word == 0 {
                            continue;
                        }
                        for lane in 0..4usize {
                            let mat = ((word >> (lane * 16)) & 0xFFFF) as MaterialId;
                            if mat == 0 {
                                continue;
                            }
                            let voxel_idx = word_idx * 4 + lane;
                            let lx = (voxel_idx % LEAF_AXIS) as u8;
                            let ly = ((voxel_idx / LEAF_AXIS) % LEAF_AXIS) as u8;
                            let lz = (voxel_idx / (LEAF_AXIS * LEAF_AXIS)) as u8;
                            visit(
                                LocalPos::new(
                                    leaf_origin[0] + lx,
                                    leaf_origin[1] + ly,
                                    leaf_origin[2] + lz,
                                ),
                                mat,
                                false,
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Reusable scratch workspace for full and 512-bit incremental [`S64`] builds.
#[derive(Debug, Default)]
pub struct S64Builder {
    buffer: Vec<u64>,
    branches: Vec<BranchRecord>,
    leaves: Vec<LeafDescriptor>,
    payload: Vec<u64>,
}

impl S64Builder {
    /// Allocate an empty reusable [`S64Builder`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Build a full L2 S64 tree from a dense `32^3` chunk material array.
    pub fn build_for_chunk_material(&mut self, material: &[MaterialId; CHUNK_VOLUME]) -> S64 {
        let (s64, _) = self.rebuild_partial_with_stats(None, material, &L1_DIRTY_ALL);
        s64
    }

    /// Build a chunk directly at `target_lod` (`L2`, `L1`, or `L0`).
    pub fn build_for_chunk_lod(
        &mut self,
        material: &[MaterialId; CHUNK_VOLUME],
        target_lod: S64Lod,
    ) -> S64 {
        match target_lod {
            S64Lod::L2 => self.build_for_chunk_material(material),
            S64Lod::L1 => self.build_l1_direct(material),
            S64Lod::L0 => build_l0_direct(material),
        }
    }

    /// Partially rebuild an L2 S64 tree using a 512-bit L1 dirty mask, touching
    /// only the `4x4x4` leaves whose bits are set in `dirty_mask`.
    pub fn rebuild_partial(
        &mut self,
        existing: Option<&S64>,
        material: &[MaterialId; CHUNK_VOLUME],
        dirty_mask: &L1DirtyMask,
    ) -> S64 {
        self.rebuild_partial_with_stats(existing, material, dirty_mask)
            .0
    }

    /// Like [`Self::rebuild_partial`], also returning leaf/octant reuse statistics.
    ///
    /// # Panics
    ///
    /// Panics if `existing` contains a malformed S64 header or out-of-bounds leaf offsets.
    pub fn rebuild_partial_with_stats(
        &mut self,
        existing: Option<&S64>,
        material: &[MaterialId; CHUNK_VOLUME],
        dirty_mask: &L1DirtyMask,
    ) -> (S64, PartialRebuildStats) {
        let reusable = existing
            .map(|tree| S64Layout::parse(&tree.data))
            .filter(|layout| layout.lod == S64Lod::L2);

        if let Some(prev) = reusable
            && *dirty_mask == L1_DIRTY_EMPTY
        {
            return (
                S64::new(prev.words.to_vec().into_boxed_slice()),
                PartialRebuildStats {
                    rebuilt_leaves: 0,
                    reused_leaves: prev.leaf_count,
                    reused_octants: ROOT_CHILDREN,
                },
            );
        }

        self.branches.clear();
        self.leaves.clear();
        self.payload.clear();

        let mut stats = PartialRebuildStats::default();
        // A newly streamed chunk often contains just air or rock. A single
        // contiguous scan replaces gathering and counting all 512 leaves.
        // Partial edits must honour the previous tree outside the dirty mask.
        if reusable.is_none()
            && let Some(id) = uniform_material(material)
        {
            stats.rebuilt_leaves = ROOT_CHILDREN * LEAF_VOLUME;
            let mask = if id == 0 {
                0
            } else {
                self.branches
                    .extend((0..ROOT_CHILDREN).map(|root| BranchRecord {
                        mask: u64::MAX,
                        leaf_base: root * LEAF_VOLUME,
                        dominant_material: id,
                    }));
                self.leaves.resize(
                    stats.rebuilt_leaves,
                    LeafDescriptor::Uniform { material: id },
                );
                u8::MAX
            };
            return (self.serialize_l2_buffer(mask, id), stats);
        }

        let mut root_mask = 0u8;
        let mut octant_dominants = [0u16; ROOT_CHILDREN];

        for (root_index, octant_slot) in octant_dominants.iter_mut().enumerate() {
            let octant_dirty = dirty_mask[root_index];
            let prev_branch = reusable.and_then(|layout| layout.branch_for_root(root_index));
            if let Some(dominant) = self.rebuild_or_reuse_octant(
                root_index,
                octant_dirty,
                reusable,
                prev_branch,
                material,
                &mut stats,
            ) {
                root_mask |= 1u8 << root_index;
                *octant_slot = dominant;
            }
        }

        let chunk_dominant = dominant_material_of(&octant_dominants);
        (self.serialize_l2_buffer(root_mask, chunk_dominant), stats)
    }

    fn rebuild_or_reuse_octant(
        &mut self,
        root_index: usize,
        octant_dirty: u64,
        reusable: Option<S64Layout<'_>>,
        prev_branch: Option<BranchRecord>,
        material: &[MaterialId; CHUNK_VOLUME],
        stats: &mut PartialRebuildStats,
    ) -> Option<MaterialId> {
        if let Some(prev_layout) = reusable
            && octant_dirty == 0
        {
            stats.reused_octants += 1;
            let prev_branch = prev_branch?;
            let leaf_base = self.leaves.len();
            let count = prev_branch.mask.count_ones() as usize;
            stats.reused_leaves += count;
            for offset in 0..count {
                self.copy_leaf_from_layout(prev_layout, prev_branch.leaf_base + offset);
            }
            self.branches.push(BranchRecord {
                mask: prev_branch.mask,
                leaf_base,
                dominant_material: prev_branch.dominant_material,
            });
            return Some(prev_branch.dominant_material);
        }

        let root_base = root_child_base(root_index);
        let mut branch_mask = 0u64;
        let leaf_base = self.leaves.len();
        let mut leaf_dominants = [0u16; LEAF_VOLUME];
        let mut leaf_dominant_count = 0usize;

        for leaf_index in 0..LEAF_VOLUME {
            let leaf_bit = 1u64 << leaf_index;
            let is_dirty = reusable.is_none() || (octant_dirty & leaf_bit) != 0;

            if !is_dirty {
                if let (Some(prev_layout), Some(prev_branch)) = (reusable, prev_branch)
                    && prev_branch.mask & leaf_bit != 0
                {
                    let prev_rank = rank_bits(prev_branch.mask, leaf_index);
                    let dominant =
                        self.copy_leaf_from_layout(prev_layout, prev_branch.leaf_base + prev_rank);
                    branch_mask |= leaf_bit;
                    leaf_dominants[leaf_dominant_count] = dominant;
                    leaf_dominant_count += 1;
                    stats.reused_leaves += 1;
                }
                continue;
            }

            stats.rebuilt_leaves += 1;
            let leaf_materials = sample_leaf(material, root_base, leaf_index);
            let dominant = match uniform_material(&leaf_materials) {
                Some(0) => continue,
                Some(material) => {
                    self.leaves.push(LeafDescriptor::Uniform { material });
                    material
                }
                None => {
                    // A mixed leaf has at least one non-empty voxel.
                    let dominant_material = dominant_material_of(&leaf_materials);
                    let rows = pack_materials(&leaf_materials);
                    self.leaves.push(LeafDescriptor::Mixed {
                        uniform_regions: u16::from(uniform_octants(&rows))
                            | (u16::from(uniform_slabs(&rows)) << 8),
                        payload_offset: self.payload.len(),
                        dominant_material,
                    });
                    self.payload.extend(rows);
                    dominant_material
                }
            };
            branch_mask |= leaf_bit;
            leaf_dominants[leaf_dominant_count] = dominant;
            leaf_dominant_count += 1;
        }

        if branch_mask == 0 {
            return None;
        }
        let octant_dominant = dominant_material_of(&leaf_dominants[..leaf_dominant_count]);
        self.branches.push(BranchRecord {
            mask: branch_mask,
            leaf_base,
            dominant_material: octant_dominant,
        });
        Some(octant_dominant)
    }

    fn serialize_l2_buffer(&mut self, root_mask: u8, chunk_dominant: MaterialId) -> S64 {
        self.buffer.clear();
        self.buffer
            .reserve(1 + self.branches.len() * 2 + self.leaves.len() + self.payload.len());
        self.buffer.push(pack_header(
            root_mask,
            self.branches.len(),
            self.leaves.len(),
            S64Lod::L2,
            chunk_dominant,
        ));
        for branch in &self.branches {
            self.buffer.push(branch.mask);
            self.buffer
                .push(pack_branch_info(branch.leaf_base, branch.dominant_material));
        }
        for leaf in &self.leaves {
            self.buffer.push(match leaf {
                LeafDescriptor::Uniform { material } => {
                    UNIFORM_LEAF_FLAG
                        | u64::from(*material)
                        | (u64::from(*material) << DOMINANT_MATERIAL_SHIFT)
                }
                LeafDescriptor::Mixed {
                    uniform_regions,
                    payload_offset,
                    dominant_material,
                } => {
                    (u64::from(*uniform_regions) << UNIFORM_OCTANTS_SHIFT)
                        | u64::try_from(*payload_offset)
                            .expect("leaf payload offset overflowed u64")
                        | (u64::from(*dominant_material) << DOMINANT_MATERIAL_SHIFT)
                }
            });
        }
        self.buffer.extend_from_slice(&self.payload);
        S64::new(self.buffer.clone().into_boxed_slice())
    }

    fn copy_leaf_from_layout(
        &mut self,
        layout: S64Layout<'_>,
        global_leaf_index: usize,
    ) -> MaterialId {
        let descriptor = layout.raw_leaf_descriptor(global_leaf_index);
        if descriptor & UNIFORM_LEAF_FLAG != 0 {
            let material = (descriptor & 0xFFFF) as MaterialId;
            self.leaves.push(LeafDescriptor::Uniform { material });
            material
        } else {
            let dominant =
                ((descriptor >> DOMINANT_MATERIAL_SHIFT) & DOMINANT_MATERIAL_MASK) as MaterialId;
            let src_offset = layout.payload_base() + (descriptor & 0xFFFF_FFFF) as usize;
            let dst_offset = self.payload.len();
            self.payload
                .extend_from_slice(&layout.words[src_offset..src_offset + MIXED_LEAF_WORDS]);
            self.leaves.push(LeafDescriptor::Mixed {
                uniform_regions: u16::try_from(descriptor >> UNIFORM_OCTANTS_SHIFT)
                    .expect("upper sixteen bits"),
                payload_offset: dst_offset,
                dominant_material: dominant,
            });
            dominant
        }
    }

    fn build_l1_direct(&mut self, material: &[MaterialId; CHUNK_VOLUME]) -> S64 {
        self.branches.clear();
        let mut leaf_dominants_all = Vec::with_capacity(ROOT_CHILDREN * LEAF_VOLUME);
        let mut root_mask = 0u8;
        let mut octant_dominants = [0u16; ROOT_CHILDREN];

        for (root_index, octant_slot) in octant_dominants.iter_mut().enumerate() {
            let root_base = root_child_base(root_index);
            let mut branch_mask = 0u64;
            let leaf_base = leaf_dominants_all.len();
            let mut octant_leaves = [0u16; LEAF_VOLUME];
            let mut octant_leaf_count = 0usize;

            for leaf_index in 0..LEAF_VOLUME {
                let leaf_materials = sample_leaf(material, root_base, leaf_index);
                let dominant = dominant_material_of(&leaf_materials);
                if dominant == 0 {
                    continue;
                }
                branch_mask |= 1u64 << leaf_index;
                leaf_dominants_all.push(dominant);
                octant_leaves[octant_leaf_count] = dominant;
                octant_leaf_count += 1;
            }

            if branch_mask != 0 {
                let octant_dominant = dominant_material_of(&octant_leaves[..octant_leaf_count]);
                root_mask |= 1u8 << root_index;
                *octant_slot = octant_dominant;
                self.branches.push(BranchRecord {
                    mask: branch_mask,
                    leaf_base,
                    dominant_material: octant_dominant,
                });
            }
        }

        let chunk_dominant = dominant_material_of(&octant_dominants);
        let packed_leaf_words = leaf_dominants_all.len().div_ceil(4);
        self.buffer.clear();
        self.buffer
            .reserve(1 + self.branches.len() * 2 + packed_leaf_words);
        self.buffer.push(pack_header(
            root_mask,
            self.branches.len(),
            leaf_dominants_all.len(),
            S64Lod::L1,
            chunk_dominant,
        ));
        for branch in &self.branches {
            self.buffer.push(branch.mask);
            self.buffer
                .push(pack_branch_info(branch.leaf_base, branch.dominant_material));
        }
        let mut word = 0u64;
        for (idx, &dominant) in leaf_dominants_all.iter().enumerate() {
            let lane = idx % 4;
            word |= u64::from(dominant) << (lane * 16);
            if lane == 3 || idx + 1 == leaf_dominants_all.len() {
                self.buffer.push(word);
                word = 0;
            }
        }
        S64::new(self.buffer.clone().into_boxed_slice())
    }
}

fn build_l0_direct(material: &[MaterialId; CHUNK_VOLUME]) -> S64 {
    let mut root_mask = 0u8;
    let mut octant_dominants = [0u16; ROOT_CHILDREN];

    for (root_index, octant_slot) in octant_dominants.iter_mut().enumerate() {
        let root_base = root_child_base(root_index);
        let mut octant_leaves = [0u16; LEAF_VOLUME];
        let mut octant_leaf_count = 0usize;
        for leaf_index in 0..LEAF_VOLUME {
            let leaf_materials = sample_leaf(material, root_base, leaf_index);
            let dominant = dominant_material_of(&leaf_materials);
            if dominant != 0 {
                octant_leaves[octant_leaf_count] = dominant;
                octant_leaf_count += 1;
            }
        }
        if octant_leaf_count > 0 {
            root_mask |= 1u8 << root_index;
            *octant_slot = dominant_material_of(&octant_leaves[..octant_leaf_count]);
        }
    }

    let chunk_dominant = dominant_material_of(&octant_dominants);
    pack_l0_words(root_mask, chunk_dominant, &octant_dominants)
}

fn pack_l0_words(
    root_mask: u8,
    chunk_dominant: MaterialId,
    octant_dominants: &[MaterialId; ROOT_CHILDREN],
) -> S64 {
    let header = pack_header(root_mask, 0, 0, S64Lod::L0, chunk_dominant);
    if root_mask == 0 {
        return S64::new(Box::new([header]));
    }
    let lo = u64::from(octant_dominants[0])
        | (u64::from(octant_dominants[1]) << 16)
        | (u64::from(octant_dominants[2]) << 32)
        | (u64::from(octant_dominants[3]) << 48);
    let hi = u64::from(octant_dominants[4])
        | (u64::from(octant_dominants[5]) << 16)
        | (u64::from(octant_dominants[6]) << 32)
        | (u64::from(octant_dominants[7]) << 48);
    S64::new(Box::new([header, lo, hi]))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BranchRecord {
    mask: u64,
    leaf_base: usize,
    dominant_material: MaterialId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeafDescriptor {
    Uniform {
        material: MaterialId,
    },
    Mixed {
        uniform_regions: u16,
        payload_offset: usize,
        dominant_material: MaterialId,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct S64Layout<'a> {
    root_mask: u8,
    branch_count: usize,
    leaf_count: usize,
    lod: S64Lod,
    dominant_material: MaterialId,
    words: &'a [u64],
}

impl<'a> S64Layout<'a> {
    fn parse(words: &'a [u64]) -> Self {
        let header = *words.first().expect("s64 data must contain a header");
        let root_mask = (header & HEADER_ROOT_MASK_MASK) as u8;
        let branch_count =
            unpack_header_field(header, HEADER_BRANCH_COUNT_SHIFT, HEADER_BRANCH_COUNT_MASK);
        let leaf_count =
            unpack_header_field(header, HEADER_LEAF_COUNT_SHIFT, HEADER_LEAF_COUNT_MASK);
        let lod = S64Lod::from_bits(
            u8::try_from((header >> HEADER_LOD_SHIFT) & HEADER_LOD_MASK).expect("lod fits in u8"),
        );
        let dominant_material =
            ((header >> HEADER_DOMINANT_SHIFT) & DOMINANT_MATERIAL_MASK) as MaterialId;

        let minimum_words = match lod {
            S64Lod::L0 => {
                if root_mask == 0 {
                    1
                } else {
                    3
                }
            }
            S64Lod::L1 => 1 + branch_count * 2 + leaf_count.div_ceil(4),
            S64Lod::L2 => 1 + branch_count * 2 + leaf_count,
        };
        assert!(
            words.len() >= minimum_words,
            "s64 data shorter than declared header sections"
        );
        Self {
            root_mask,
            branch_count,
            leaf_count,
            lod,
            dominant_material,
            words,
        }
    }

    fn branch_for_root(self, root_index: usize) -> Option<BranchRecord> {
        if self.lod == S64Lod::L0 || self.root_mask & (1u8 << root_index) == 0 {
            return None;
        }
        let rank = rank_bits(u64::from(self.root_mask), root_index);
        Some(self.branch(rank))
    }

    fn branch(self, index: usize) -> BranchRecord {
        assert!(index < self.branch_count, "branch index out of bounds");
        let word_index = 1 + index * 2;
        let info = self.words[word_index + 1];
        BranchRecord {
            mask: self.words[word_index],
            leaf_base: (info & 0xFFFF_FFFF) as usize,
            dominant_material: ((info >> DOMINANT_MATERIAL_SHIFT) & DOMINANT_MATERIAL_MASK)
                as MaterialId,
        }
    }

    fn octant_dominant_material(self, root_index: usize) -> MaterialId {
        if self.root_mask & (1u8 << root_index) == 0 {
            return 0;
        }
        if self.lod == S64Lod::L0 {
            let word = self.words[1 + root_index / 4];
            let shift = (root_index % 4) * 16;
            return ((word >> shift) & 0xFFFF) as MaterialId;
        }
        let branch_rank = rank_bits(u64::from(self.root_mask), root_index);
        self.branch(branch_rank).dominant_material
    }

    fn raw_leaf_descriptor(self, index: usize) -> u64 {
        assert!(
            self.lod == S64Lod::L2,
            "raw leaf descriptor requires L2 tree"
        );
        assert!(index < self.leaf_count, "leaf index out of bounds");
        self.words[1 + self.branch_count * 2 + index]
    }

    fn leaf_dominant_material(self, index: usize) -> MaterialId {
        assert!(index < self.leaf_count, "leaf index out of bounds");
        let leaves_start = 1 + self.branch_count * 2;
        match self.lod {
            S64Lod::L2 => {
                let descriptor = self.words[leaves_start + index];
                ((descriptor >> DOMINANT_MATERIAL_SHIFT) & DOMINANT_MATERIAL_MASK) as MaterialId
            }
            S64Lod::L1 => {
                let word = self.words[leaves_start + index / 4];
                let shift = (index % 4) * 16;
                ((word >> shift) & 0xFFFF) as MaterialId
            }
            S64Lod::L0 => self.dominant_material,
        }
    }

    fn leaf_material(self, index: usize, local: LocalPos) -> MaterialId {
        let descriptor = self.raw_leaf_descriptor(index);
        if descriptor & UNIFORM_LEAF_FLAG != 0 {
            return (descriptor & 0xFFFF) as MaterialId;
        }

        let payload_index = self.payload_base() + (descriptor & 0xFFFF_FFFF) as usize;
        let voxel_index = leaf_voxel_index(local);
        let word = self.words[payload_index + voxel_index / 4];
        let shift = (voxel_index % 4) * 16;
        ((word >> shift) & 0xFFFF) as MaterialId
    }

    const fn payload_base(self) -> usize {
        1 + self.branch_count * 2 + self.leaf_count
    }
}

/// Deterministic mode of non-empty (`!= 0`) materials in `slice`, breaking ties
/// in favour of the smaller `MaterialId`. Returns `0` if every entry is `0`.
fn dominant_material_of(slice: &[MaterialId]) -> MaterialId {
    debug_assert!(slice.len() <= LEAF_VOLUME);
    let mut counts: [(MaterialId, u16); LEAF_VOLUME] = [(0, 0); LEAF_VOLUME];
    let mut distinct = 0usize;

    for &mat in slice {
        if mat == 0 {
            continue;
        }
        let mut found = false;
        for entry in &mut counts[..distinct] {
            if entry.0 == mat {
                entry.1 += 1;
                found = true;
                break;
            }
        }
        if !found {
            counts[distinct] = (mat, 1);
            distinct += 1;
        }
    }

    let mut best_mat = 0u16;
    let mut best_count = 0u16;
    for &(mat, count) in &counts[..distinct] {
        if count > best_count || (count == best_count && mat < best_mat) {
            best_mat = mat;
            best_count = count;
        }
    }
    best_mat
}

fn sample_leaf(
    material: &[MaterialId; CHUNK_VOLUME],
    root_base: [usize; 3],
    leaf_index: usize,
) -> [MaterialId; LEAF_VOLUME] {
    let leaf_base = [
        root_base[0] + (leaf_index % ROOT_CHILD_LEAF_AXIS) * LEAF_AXIS,
        root_base[1] + ((leaf_index / ROOT_CHILD_LEAF_AXIS) % ROOT_CHILD_LEAF_AXIS) * LEAF_AXIS,
        root_base[2] + (leaf_index / (ROOT_CHILD_LEAF_AXIS * ROOT_CHILD_LEAF_AXIS)) * LEAF_AXIS,
    ];
    let mut leaf_materials = [0; LEAF_VOLUME];
    let x = u8::try_from(leaf_base[0]).expect("leaf x overflowed u8");
    for (row, values) in leaf_materials
        .as_chunks_mut::<LEAF_AXIS>()
        .0
        .iter_mut()
        .enumerate()
    {
        let first = LocalPos::new(
            x,
            u8::try_from(leaf_base[1] + row % LEAF_AXIS).expect("leaf y overflowed u8"),
            u8::try_from(leaf_base[2] + row / LEAF_AXIS).expect("leaf z overflowed u8"),
        )
        .to_index();
        values.copy_from_slice(&material[first..first + LEAF_AXIS]);
    }
    leaf_materials
}

const fn root_child_base(root_index: usize) -> [usize; 3] {
    [
        (root_index % ROOT_AXIS_SPLIT) * ROOT_CHILD_AXIS,
        ((root_index / ROOT_AXIS_SPLIT) % ROOT_AXIS_SPLIT) * ROOT_CHILD_AXIS,
        (root_index / (ROOT_AXIS_SPLIT * ROOT_AXIS_SPLIT)) * ROOT_CHILD_AXIS,
    ]
}

const fn leaf_voxel_index(local: LocalPos) -> usize {
    (local.x as usize % LEAF_AXIS)
        + ((local.y as usize % LEAF_AXIS) * LEAF_AXIS)
        + ((local.z as usize % LEAF_AXIS) * LEAF_AXIS * LEAF_AXIS)
}

const fn rank_bits(mask: u64, child_index: usize) -> usize {
    let prefix_mask = if child_index == 0 {
        0
    } else {
        (1u64 << child_index) - 1
    };
    (mask & prefix_mask).count_ones() as usize
}

// Compare adjacent IDs as overlapping slices so the entire test can use
// a vectorised equality comparison without constructing a second array.
fn uniform_material<const N: usize>(materials: &[MaterialId; N]) -> Option<MaterialId> {
    (materials[1..] == materials[..N - 1]).then_some(materials[0])
}

/// A row packs four adjacent x values. Each pair of x lanes spans
/// half a row and an octant takes the same half of four rows in y,z.
fn uniform_octants(rows: &[u64; MIXED_LEAF_WORDS]) -> u8 {
    let mut mask = 0;
    for base in [0, 2, 8, 10] {
        let row = rows[base];
        let other = (row ^ rows[base + 1]) | (row ^ rows[base + 4]) | (row ^ rows[base + 5]);
        let unequal = other | ((row ^ (row >> 16)) & 0x0000_ffff_0000_ffff);
        let index = (base & 2) | ((base & 8) >> 1);
        mask |= u8::from(unequal.trailing_zeros() >= 32) << index;
        mask |= u8::from(unequal.leading_zeros() >= 32) << (index + 1);
    }
    mask
}

/// Bits 56..60 mark uniform 4×4 layers. Store the axis with the most
/// uniform layers in bits 60..62. Packed rows run along X, four per Z.
fn uniform_slabs(rows: &[u64; MIXED_LEAF_WORDS]) -> u8 {
    let mut masks = [0u8; 3];
    // Repeating the first material in each of the four u16 lanes
    // gives the only possible constant row.
    let constant = |row: u64| row == (row & 0xffff) * 0x0001_0001_0001_0001;
    for i in 0..LEAF_AXIS {
        let lane = 0xffffu64 << (16 * i);
        let x = rows[1..].iter().all(|r| (r ^ rows[0]) & lane == 0);
        let y = constant(rows[i]) && (1..LEAF_AXIS).all(|z| rows[LEAF_AXIS * z + i] == rows[i]);
        let plane = &rows[LEAF_AXIS * i..LEAF_AXIS * (i + 1)];
        let z = constant(plane[0]) && plane[1..] == plane[..LEAF_AXIS - 1];
        masks[0] |= u8::from(x) << i;
        masks[1] |= u8::from(y) << i;
        masks[2] |= u8::from(z) << i;
    }
    let (axis, mask) = (0u8..)
        .zip(masks)
        .max_by_key(|(_, mask)| mask.count_ones())
        .expect("three axes");
    mask | (axis << LEAF_AXIS)
}

fn pack_materials(materials: &[MaterialId; LEAF_VOLUME]) -> [u64; MIXED_LEAF_WORDS] {
    let mut words = [0u64; MIXED_LEAF_WORDS];
    for (index, material) in materials.iter().copied().enumerate() {
        let word_index = index / 4;
        let shift = (index % 4) * 16;
        words[word_index] |= u64::from(material) << shift;
    }
    words
}

fn pack_branch_info(leaf_base: usize, dominant_material: MaterialId) -> u64 {
    u64::try_from(leaf_base).expect("branch leaf base overflowed u64")
        | (u64::from(dominant_material) << DOMINANT_MATERIAL_SHIFT)
}

fn pack_header(
    root_mask: u8,
    branch_count: usize,
    leaf_count: usize,
    lod: S64Lod,
    dominant_material: MaterialId,
) -> u64 {
    debug_assert!(branch_count <= ROOT_CHILDREN);
    debug_assert!(leaf_count <= ROOT_CHILDREN * LEAF_VOLUME);
    u64::from(root_mask)
        | (u64::try_from(branch_count).expect("branch count overflowed u64")
            << HEADER_BRANCH_COUNT_SHIFT)
        | (u64::try_from(leaf_count).expect("leaf count overflowed u64") << HEADER_LEAF_COUNT_SHIFT)
        | (lod.as_u64() << HEADER_LOD_SHIFT)
        | (u64::from(dominant_material) << HEADER_DOMINANT_SHIFT)
}

fn unpack_header_field(header: u64, shift: u32, mask: u64) -> usize {
    usize::try_from((header >> shift) & mask).expect("header field overflowed usize")
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{CHUNK_SIZE, ChunkCoord, LocalPos};

    use super::{
        ChunkRebuildInput, L1_DIRTY_EMPTY, LEAF_VOLUME, MIXED_LEAF_WORDS, ROOT_CHILDREN,
        S64Builder, S64Lod, l1_dirty_count, l1_leaf_index, l1_mark_dirty, l1_root_index,
        rebuild_chunks_parallel,
    };

    fn boxed_chunk(fill: u16) -> Box<[u16; super::CHUNK_VOLUME]> {
        vec![fill; super::CHUNK_VOLUME]
            .into_boxed_slice()
            .try_into()
            .expect("chunk volume matches")
    }

    #[test]
    fn empty_chunk_compresses_to_header_only() {
        let mut builder = S64Builder::new();
        let materials = boxed_chunk(0);

        let s64 = builder.build_for_chunk_material(&materials);

        assert_eq!(s64.data.len(), 1);
        assert_eq!(s64.dominant_material(), 0);
        assert_eq!(s64.query(LocalPos::new(0, 0, 0)), 0);
        assert_eq!(
            s64.query(LocalPos::new(
                u8::try_from(CHUNK_SIZE - 1).expect("max x fits in u8"),
                u8::try_from(CHUNK_SIZE - 1).expect("max y fits in u8"),
                u8::try_from(CHUNK_SIZE - 1).expect("max z fits in u8"),
            )),
            0
        );
    }

    #[test]
    fn uniform_solid_chunk_uses_uniform_leaf_records() {
        let mut builder = S64Builder::new();
        let materials = boxed_chunk(7);

        let s64 = builder.build_for_chunk_material(&materials);

        let expected_words = 1 + ROOT_CHILDREN * 2 + (ROOT_CHILDREN * LEAF_VOLUME);
        assert_eq!(s64.data.len(), expected_words);
        assert_eq!(s64.dominant_material(), 7);
        for octant in 0..ROOT_CHILDREN {
            assert_eq!(s64.octant_dominant_material(octant), 7);
        }
        assert_eq!(s64.query(LocalPos::new(0, 0, 0)), 7);
        assert_eq!(s64.query(LocalPos::new(31, 31, 31)), 7);
    }

    #[test]
    fn streamed_uniform_chunks_match_a_rebuilt_last_leaf() {
        let mut builder = S64Builder::new();
        let last = LocalPos::new(31, 31, 31);
        let mut mask = L1_DIRTY_EMPTY;
        l1_mark_dirty(&mut mask, last);
        for id in [0, 0x103, u16::MAX] {
            let mut grid = boxed_chunk(id);
            grid[last.to_index()] ^= 0x100;
            let mixed = builder.build_for_chunk_material(&grid);
            assert_eq!(mixed.query(last), id ^ 0x100);
            grid[last.to_index()] = id;
            let edited = builder.rebuild_partial(Some(&mixed), &grid, &mask);
            let (fresh, stats) =
                builder.rebuild_partial_with_stats(None, &grid, &super::L1_DIRTY_ALL);
            assert_eq!(fresh, edited);
            assert_eq!(stats.rebuilt_leaves, ROOT_CHILDREN * LEAF_VOLUME);
        }
    }

    #[test]
    fn a_changed_voxel_breaks_only_its_two_metre_octant() {
        // Distinct material per octant, including both bytes of the id.
        let octant = |i: usize| (i / 2 % 2) | ((i / 8 % 2) << 1) | ((i / 32) << 2);
        let uniform = std::array::from_fn(|i| u16::try_from(octant(i)).unwrap() * 0x101);
        let mask =
            |cells: &[u16; LEAF_VOLUME]| super::uniform_octants(&super::pack_materials(cells));
        assert_eq!(mask(&uniform), u8::MAX);
        for i in 0..LEAF_VOLUME {
            for bit in [0x0001, 0x8000] {
                let mut changed = uniform;
                changed[i] ^= bit;
                assert_eq!(mask(&changed), u8::MAX ^ (1 << octant(i)), "voxel {i}");
            }
        }
    }

    #[test]
    fn a_layer_is_skippable_only_when_every_voxel_matches() {
        // Rotate the same four distinct layers through all three axes.
        let mask = |cells: &[u16; LEAF_VOLUME]| super::uniform_slabs(&super::pack_materials(cells));
        for axis in 0..3u8 {
            let layer = |i: usize| (i >> (2 * axis)) & 3;
            let grid = std::array::from_fn(|i| u16::try_from(layer(i)).unwrap() * 0x101);
            let full = (axis << 4) | 0b1111;
            assert_eq!(mask(&grid), full);
            for i in 0..LEAF_VOLUME {
                for bit in [1, 0x8000] {
                    let mut edited = grid;
                    edited[i] ^= bit;
                    assert_eq!(
                        mask(&edited),
                        full ^ (1 << layer(i)),
                        "axis {axis}, voxel {i}"
                    );
                }
            }
        }
    }

    #[test]
    fn mixed_leaf_serialization_round_trips_materials() {
        let mut builder = S64Builder::new();
        let mut materials = boxed_chunk(0);
        for z in 0..4 {
            for y in 0..4 {
                for x in 0..4 {
                    let local = LocalPos::new(x, y, z);
                    materials[local.to_index()] =
                        u16::from(x) + u16::from(y) * 4 + u16::from(z) * 16 + 1;
                }
            }
        }

        let s64 = builder.build_for_chunk_material(&materials);

        let minimum_words = 1 + 2 + 1 + MIXED_LEAF_WORDS;
        assert_eq!(s64.data.len(), minimum_words);
        assert_eq!(s64.query(LocalPos::new(0, 0, 0)), 1);
        assert_eq!(s64.query(LocalPos::new(3, 0, 0)), 4);
        assert_eq!(s64.query(LocalPos::new(0, 1, 0)), 5);
        assert_eq!(s64.query(LocalPos::new(3, 3, 3)), 64);
        assert_eq!(s64.query(LocalPos::new(8, 8, 8)), 0);
    }

    #[test]
    fn sparse_materials_query_match_flat_chunk() {
        let mut builder = S64Builder::new();
        let mut materials = boxed_chunk(0);
        let samples = [
            (LocalPos::new(1, 2, 3), 9u16),
            (LocalPos::new(15, 15, 15), 4u16),
            (LocalPos::new(16, 16, 16), 5u16),
            (LocalPos::new(31, 1, 30), 6u16),
        ];
        for (local, material) in samples {
            materials[local.to_index()] = material;
        }

        let s64 = builder.build_for_chunk_material(&materials);

        for z in 0..CHUNK_SIZE {
            for y in 0..CHUNK_SIZE {
                for x in 0..CHUNK_SIZE {
                    let local = LocalPos::new(
                        u8::try_from(x).expect("x fits in u8"),
                        u8::try_from(y).expect("y fits in u8"),
                        u8::try_from(z).expect("z fits in u8"),
                    );
                    assert_eq!(s64.query(local), materials[local.to_index()]);
                }
            }
        }
    }

    #[test]
    fn dominant_materials_stored_on_l0_and_l1_nodes() {
        let mut builder = S64Builder::new();
        let mut materials = boxed_chunk(0);

        // Octant 0 (0..16)^3: mostly material 3, with a few voxels of material 9
        for z in 0..16u8 {
            for y in 0..16u8 {
                for x in 0..16u8 {
                    let local = LocalPos::new(x, y, z);
                    materials[local.to_index()] = if x < 4 && y < 4 && z < 4 { 9 } else { 3 };
                }
            }
        }
        // In leaf (0..4)^3, put 50 voxels of 9 and 14 voxels of 2 -> leaf dominant is 9.
        for i in 0..14u8 {
            let local = LocalPos::new(i % 4, (i / 4) % 4, 0);
            materials[local.to_index()] = 2;
        }
        // Octant 7 (16..32)^3: solid material 11
        for z in 16..32u8 {
            for y in 16..32u8 {
                for x in 16..32u8 {
                    materials[LocalPos::new(x, y, z).to_index()] = 11;
                }
            }
        }

        let l2 = builder.build_for_chunk_material(&materials);
        assert_eq!(l2.octant_dominant_material(0), 3);
        assert_eq!(l2.octant_dominant_material(7), 11);
        assert_eq!(l2.octant_dominant_material(1), 0);
        assert_eq!(l2.leaf_dominant_material(0, 0), 9);
        assert_eq!(l2.leaf_dominant_material(0, 1), 3);
        // Tie between octant 0 (3) and octant 7 (11) breaks deterministically to smaller MaterialId (3).
        assert_eq!(l2.dominant_material(), 3);

        // Derived L1 and direct L1 match bit-for-bit.
        let l1_from_l2 = l2.to_l1();
        let l1_direct = builder.build_for_chunk_lod(&materials, S64Lod::L1);
        assert_eq!(l1_from_l2, l1_direct);
        assert_eq!(l1_from_l2.lod_level(), S64Lod::L1);
        assert!(l1_from_l2.byte_len() <= 1200, "L1 must stay compact");
        assert_eq!(l1_from_l2.query(LocalPos::new(0, 0, 0)), 9);
        assert_eq!(l1_from_l2.query(LocalPos::new(5, 0, 0)), 3);
        assert_eq!(l1_from_l2.query(LocalPos::new(20, 20, 20)), 11);
        assert_eq!(l1_from_l2.query(LocalPos::new(20, 0, 0)), 0);

        // Derived L0 and direct L0 match bit-for-bit and take only 24 bytes.
        let l0_from_l2 = l2.to_l0();
        let l0_from_l1 = l1_from_l2.to_l0();
        let l0_direct = builder.build_for_chunk_lod(&materials, S64Lod::L0);
        assert_eq!(l0_from_l2, l0_from_l1);
        assert_eq!(l0_from_l2, l0_direct);
        assert_eq!(l0_from_l2.byte_len(), 24);
        assert_eq!(l0_from_l2.query(LocalPos::new(0, 0, 0)), 3);
        assert_eq!(l0_from_l2.query(LocalPos::new(20, 20, 20)), 11);
        assert_eq!(l0_from_l2.query(LocalPos::new(20, 0, 0)), 0);
    }

    #[test]
    fn partial_rebuild_single_voxel_touches_one_leaf_and_matches_full_build() {
        let mut builder = S64Builder::new();
        let mut materials = boxed_chunk(4);
        // Carve a mixed pattern in multiple octants so we exercise mixed & uniform reuse.
        for x in 0..32u8 {
            materials[LocalPos::new(x, 12, 5).to_index()] = 0;
            materials[LocalPos::new(x, 20, 25).to_index()] = 8;
        }
        let initial = builder.build_for_chunk_material(&materials);

        // Edit a single voxel in octant 5, leaf (1, 2, 0).
        let edit_pos = LocalPos::new(21, 9, 17);
        materials[edit_pos.to_index()] = 15;
        let mut dirty = L1_DIRTY_EMPTY;
        l1_mark_dirty(&mut dirty, edit_pos);
        assert_eq!(l1_dirty_count(&dirty), 1);

        let (partial, stats) =
            builder.rebuild_partial_with_stats(Some(&initial), &materials, &dirty);
        let full = builder.build_for_chunk_material(&materials);

        assert_eq!(stats.rebuilt_leaves, 1, "only 1 4x4x4 leaf should rebuild");
        assert_eq!(
            stats.reused_octants, 7,
            "7 untouched octants should copy wholesale"
        );
        assert_eq!(
            partial, full,
            "partial rebuild must be bit-for-bit identical to full rebuild"
        );
        assert_eq!(partial.query(edit_pos), 15);
    }

    #[test]
    fn partial_rebuild_can_empty_and_repopulate_leaves_and_octants() {
        let mut builder = S64Builder::new();
        let mut materials = boxed_chunk(0);
        let p1 = LocalPos::new(2, 2, 2);
        let p2 = LocalPos::new(30, 30, 30);
        materials[p1.to_index()] = 6;
        let s1 = builder.build_for_chunk_material(&materials);

        // Clear p1 and set p2 -> octant 0 becomes empty, octant 7 becomes non-empty.
        materials[p1.to_index()] = 0;
        materials[p2.to_index()] = 12;
        let mut dirty = L1_DIRTY_EMPTY;
        l1_mark_dirty(&mut dirty, p1);
        l1_mark_dirty(&mut dirty, p2);

        let (s2, stats) = builder.rebuild_partial_with_stats(Some(&s1), &materials, &dirty);
        let full = builder.build_for_chunk_material(&materials);
        assert_eq!(stats.rebuilt_leaves, 2);
        assert_eq!(stats.reused_octants, 6);
        assert_eq!(s2, full);
        assert_eq!(s2.query(p1), 0);
        assert_eq!(s2.query(p2), 12);
        assert_eq!(s2.dominant_material(), 12);
    }

    #[test]
    fn parallel_partial_rebuild_matches_sequential_builds() {
        let mut builder = S64Builder::new();
        let mut chunks: Vec<(ChunkCoord, Box<[u16; super::CHUNK_VOLUME]>, super::S64)> = (0..12)
            .map(|i| {
                let mut mats = boxed_chunk(u16::try_from(i % 5 + 1).expect("mat"));
                mats[LocalPos::new(3, 3, 3).to_index()] = 0;
                let s64 = builder.build_for_chunk_material(&mats);
                (ChunkCoord { x: i, y: 0, z: -i }, mats, s64)
            })
            .collect();

        let mut masks = Vec::new();
        for (idx, (_, mats, _)) in chunks.iter_mut().enumerate() {
            let pos = LocalPos::new(
                u8::try_from((idx * 5) % 32).expect("x"),
                u8::try_from((idx * 7) % 32).expect("y"),
                u8::try_from((idx * 11) % 32).expect("z"),
            );
            mats[pos.to_index()] = 21;
            let mut mask = L1_DIRTY_EMPTY;
            l1_mark_dirty(&mut mask, pos);
            masks.push(mask);
        }

        let inputs: Vec<_> = chunks
            .iter()
            .zip(&masks)
            .map(|((coord, mats, prev), &dirty_mask)| ChunkRebuildInput {
                coord: *coord,
                existing: Some(prev),
                material: mats,
                dirty_mask,
                target_lod: S64Lod::L2,
            })
            .collect();

        let results = rebuild_chunks_parallel(&inputs);
        assert_eq!(results.len(), chunks.len());
        for (input, result) in inputs.iter().zip(&results) {
            assert_eq!(
                rebuild_chunks_parallel(std::slice::from_ref(input)),
                std::slice::from_ref(result)
            );
        }
        for (result, (coord, mats, _)) in results.iter().zip(&chunks) {
            assert_eq!(result.coord, *coord);
            assert_eq!(result.stats.rebuilt_leaves, 1);
            assert_eq!(result.s64, builder.build_for_chunk_material(mats));
        }

        // Verify l1_root_index / l1_leaf_index agree with bit positions.
        let sample = LocalPos::new(17, 6, 29);
        assert_eq!(l1_root_index(sample), 1 + 4);
        assert_eq!(l1_leaf_index(sample), 4 + 3 * 16);
    }
}
