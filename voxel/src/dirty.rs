//! 512-bit L1 sub-block dirty masks for incremental S64 subtree rebuilds.
//!
//! Each `32x32x32` chunk splits into 8 L0 root children (`16x16x16` voxels each),
//! and each root child splits into 64 L1 leaf blocks (`4x4x4` voxels each), giving
//! `8 * 64 = 512` dirty bits stored in `[u64; 8]`. Bit indexing matches
//! `cosmos-render`'s S64 hierarchy (`root_child_index` in `0..8` and
//! `branch_leaf_index` in `0..64`).

use cosmos_core::coord::LocalPos;

/// Number of L0 root children (`2x2x2`) in a `32x32x32` chunk.
pub const L1_ROOT_CHILDREN: usize = 8;

/// Number of `4x4x4` L1 leaf blocks (`4x4x4`) per `16x16x16` L0 root child.
pub const L1_LEAVES_PER_ROOT: usize = 64;

/// Total number of `4x4x4` L1 sub-blocks tracked by a 512-bit dirty mask.
pub const L1_TOTAL_SUBBLOCKS: usize = L1_ROOT_CHILDREN * L1_LEAVES_PER_ROOT;

/// 512-bit L1 dirty mask (8 words of 64 bits, one bit per `4x4x4` sub-block).
pub type L1DirtyMask = [u64; L1_ROOT_CHILDREN];

/// Clean L1 dirty mask with no sub-blocks marked dirty.
pub const L1_DIRTY_EMPTY: L1DirtyMask = [0; L1_ROOT_CHILDREN];

/// Fully dirty L1 mask with all 512 sub-blocks marked dirty.
pub const L1_DIRTY_ALL: L1DirtyMask = [u64::MAX; L1_ROOT_CHILDREN];

/// Returns the L0 root child word index (`0..8`) containing `local`.
#[must_use]
pub const fn l1_root_index(local: LocalPos) -> usize {
    ((local.x as usize) >> 4) + (((local.y as usize) >> 4) << 1) + (((local.z as usize) >> 4) << 2)
}

/// Returns the L1 leaf bit index (`0..64`) within its L0 root child for `local`.
#[must_use]
pub const fn l1_leaf_index(local: LocalPos) -> usize {
    (((local.x as usize) & 0x0F) >> 2)
        + ((((local.y as usize) & 0x0F) >> 2) << 2)
        + ((((local.z as usize) & 0x0F) >> 2) << 4)
}

/// Marks the `4x4x4` L1 sub-block containing `local` as dirty.
pub const fn l1_set_dirty(mask: &mut L1DirtyMask, local: LocalPos) {
    mask[l1_root_index(local)] |= 1u64 << l1_leaf_index(local);
}

/// Clears the dirty bit for the `4x4x4` L1 sub-block containing `local`.
pub const fn l1_clear_dirty(mask: &mut L1DirtyMask, local: LocalPos) {
    mask[l1_root_index(local)] &= !(1u64 << l1_leaf_index(local));
}

/// Returns whether the `4x4x4` L1 sub-block containing `local` is marked dirty.
#[must_use]
pub const fn l1_is_dirty(mask: &L1DirtyMask, local: LocalPos) -> bool {
    (mask[l1_root_index(local)] & (1u64 << l1_leaf_index(local))) != 0
}

/// Bitwise-ORs all dirty bits from `src` into `dst`.
pub const fn l1_merge(dst: &mut L1DirtyMask, src: &L1DirtyMask) {
    let mut i = 0;
    while i < L1_ROOT_CHILDREN {
        dst[i] |= src[i];
        i += 1;
    }
}

/// Returns `true` if no L1 sub-blocks are marked dirty.
#[must_use]
pub const fn l1_is_empty(mask: &L1DirtyMask) -> bool {
    (mask[0] | mask[1] | mask[2] | mask[3] | mask[4] | mask[5] | mask[6] | mask[7]) == 0
}

/// Returns the number of dirty `4x4x4` L1 sub-blocks in `mask` (`0..=512`).
#[must_use]
pub const fn l1_count_dirty(mask: &L1DirtyMask) -> u32 {
    mask[0].count_ones()
        + mask[1].count_ones()
        + mask[2].count_ones()
        + mask[3].count_ones()
        + mask[4].count_ones()
        + mask[5].count_ones()
        + mask[6].count_ones()
        + mask[7].count_ones()
}

/// Iterates over all dirty `(root_index, leaf_index)` pairs in ascending order.
pub fn l1_iter_dirty_indices(mask: &L1DirtyMask) -> impl Iterator<Item = (usize, usize)> + '_ {
    mask.iter()
        .enumerate()
        .flat_map(|(root_index, &word)| DirtyBitIter { root_index, word })
}

struct DirtyBitIter {
    root_index: usize,
    word: u64,
}

impl Iterator for DirtyBitIter {
    type Item = (usize, usize);

    fn next(&mut self) -> Option<Self::Item> {
        if self.word == 0 {
            return None;
        }
        let leaf_index = self.word.trailing_zeros() as usize;
        self.word &= self.word - 1;
        Some((self.root_index, leaf_index))
    }
}
