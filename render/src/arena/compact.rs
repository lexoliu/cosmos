//! Direct S64 lookup when all resident leaves fit the camera index.
//! Two shared pages encode missing chunks and missing 16 m branches.
//! Next come eight (page, payload) pairs per chunk in the resident box.
//! The remaining pages each cover the 64 leaves of one occupied branch.

use cosmos_core::coord::ChunkCoord;

use super::{ArenaSlot, DirtyWordRange, NearField, SCENE_HEADER_WORDS, SceneArena, SceneView};

const PAGE: usize = 64;
const CHUNK: usize = 8 * 2;
const ROOTS: usize = SCENE_HEADER_WORDS + 2 * PAGE;
const END: usize = NearField::WORDS / PAGE;

// One page per nonempty 16 m branch. If an L1 dominant does not
// fit, only replacing or removing that chunk can make packing possible.
#[derive(Debug, Default)]
pub(super) struct Coverage {
    pages: usize,
    unencodable: Option<ChunkCoord>,
}

impl Coverage {
    pub(super) fn update(&mut self, coord: ChunkCoord, old: u8, new: u8) {
        self.pages -= old.count_ones() as usize;
        self.pages += new.count_ones() as usize;
        if self.unencodable == Some(coord) {
            self.unencodable = None;
        }
    }
}

#[derive(Debug)]
pub(super) struct Directory {
    first: [i32; 3],
    stride: [usize; 3],
    start: usize,
    free: Vec<u16>,
}

impl Directory {
    fn address(&self, coord: ChunkCoord) -> usize {
        let index: usize = [coord.x, coord.y, coord.z]
            .into_iter()
            .zip(self.first)
            .zip(self.stride)
            .map(|((x, lo), stride)| usize::try_from(x - lo).expect("resident chunk") * stride)
            .sum();
        ROOTS + index * CHUNK
    }

    // Return the old pages first. A replacement can relocate the payload
    // or move the only occupied branch even when the directory is full.
    fn replace(
        &mut self,
        words: &mut [u32],
        coord: ChunkCoord,
        slot: Option<ArenaSlot>,
        mut dirty: impl FnMut(DirtyWordRange),
    ) -> Option<()> {
        let start = self.address(coord);
        for pair in words[start..start + CHUNK].rchunks_exact(2) {
            let page = (pair[0] & 0xffff) as u16;
            if page >= 2 {
                self.free.push(page);
            }
        }
        let mut roots = [0; CHUNK];
        if let Some(slot) = slot.filter(|s| s.roots != 0) {
            for (root, pair) in roots.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                if slot.roots & (1 << root) == 0 {
                    pair[0] = 1;
                    continue;
                }
                let branch = SceneView::new(words).compact_branch(slot.offset_u64, root)?;
                let page = self
                    .free
                    .pop()
                    .expect("resident branches fit the directory");
                pair[0] = u32::from(page) | (u32::from(branch.dominant) << 16);
                pair[1] = branch.payload;
                let offset = SCENE_HEADER_WORDS + usize::from(page) * PAGE;
                write(words, offset, &branch.leaves, &mut dirty);
            }
        }
        write(words, start, &roots, &mut dirty);
        Some(())
    }
}

fn write(words: &mut [u32], start: usize, data: &[u32], dirty: &mut impl FnMut(DirtyWordRange)) {
    let end = start + data.len();
    if words[start..end] != *data {
        words[start..end].copy_from_slice(data);
        dirty(DirtyWordRange {
            start_u32: start,
            end_u32: end,
        });
    }
}

impl SceneArena {
    // Check admission without allocating or overwriting the current
    // window. This also lets streaming return to the full directory.
    fn directory_layout(&self) -> Option<Directory> {
        if self.lod_counts.l2 != self.len() || self.coverage.unencodable.is_some() {
            return None;
        }
        let (first, [x, y, z]) = self.bounds.chunk_box()?;
        let xy = x.checked_mul(y)?;
        let entries = xy.checked_mul(z)?.checked_mul(CHUNK)?;
        let start = 2 + entries.div_ceil(PAGE);
        (start + self.coverage.pages <= END).then_some(Directory {
            first,
            stride: [1, x, xy],
            start,
            free: Vec::new(),
        })
    }

    pub(super) fn pack_directory(&mut self) -> Option<Directory> {
        let mut directory = self.directory_layout()?;
        let start = directory.start;
        directory.free = (start..END)
            .rev()
            .map(|p| u16::try_from(p).expect("page id"))
            .collect();
        for (page, skip) in self.words[SCENE_HEADER_WORDS..ROOTS]
            .as_chunks_mut::<PAGE>()
            .0
            .iter_mut()
            .zip([32, 16])
        {
            page.fill(0x8000_0000 | (skip << 16));
        }
        self.words[ROOTS..SCENE_HEADER_WORDS + start * PAGE].fill(0);
        self.record_dirty(
            SCENE_HEADER_WORDS,
            SCENE_HEADER_WORDS + (start + self.coverage.pages) * PAGE,
        );
        for (&coord, &slot) in &self.slots {
            if slot.roots != 0
                && directory
                    .replace(&mut self.words, coord, Some(slot), |_| {})
                    .is_none()
            {
                self.coverage.unencodable = Some(coord);
                return None;
            }
        }
        Some(directory)
    }

    pub(super) fn refresh_directory(&mut self, coord: ChunkCoord, resized: bool) {
        let Some(field) = self.near_field else {
            return;
        };
        if let Some(directory) = &mut self.compact {
            if !resized
                && self.lod_counts.l2 == self.slots.len()
                && directory.start + self.coverage.pages <= END
            {
                let slot = self.slots.get(&coord).copied();
                if directory
                    .replace(&mut self.words, coord, slot, |range| {
                        self.dirty_ranges.push(range);
                    })
                    .is_some()
                {
                    return;
                }
                self.coverage.unencodable = Some(coord);
            }
            self.compact = None;
        } else if self.directory_layout().is_none() {
            if field.contains(coord) {
                self.update_page(coord);
            }
            return;
        }
        // Select the layout once at the end of this batch of edits.
        self.near_field = None;
    }
}

#[cfg(test)]
mod tests {
    use super::SceneArena;
    use crate::s64::{S64Builder, S64Lod};
    use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos};

    #[test]
    fn packed_pages_preserve_s64_payloads_masks_and_dominants() {
        // All 64 mixed offsets, all eight branches, empty leaves and
        // entire 16-bit constants. World coordinates span negative axes.
        let cells = std::array::from_fn(|i| {
            let v = LocalPos::from_index(i);
            match (v.x, v.y, v.z) {
                (16.., 16.., 16..) | (0..8, 0..8, 16..) => 0,
                (0..4, 16..20, 0..4) => u16::MAX,
                _ if v.x % 4 == 0 => 2047,
                _ => 2,
            }
        });
        let chunk = S64Builder::new().build_for_chunk_material(&cells);
        let coord = ChunkCoord { x: -2, y: 3, z: -7 };
        let mut arena = SceneArena::for_camera();
        arena.upsert_chunk(coord, &chunk).unwrap();
        arena
            .upsert_chunk(ChunkCoord { x: 0, y: 5, z: -6 }, &chunk)
            .unwrap();
        assert!(arena.position_index([-49, 96, -220]));
        let directory = arena.compact.as_ref().unwrap();
        let first = directory.address(coord);
        let absent = directory.address(ChunkCoord { x: -1, ..coord });
        assert_eq!(arena.words[absent], 0);
        for (index, resolved) in arena.view().resolved_chunk(0).into_iter().enumerate() {
            let p = LocalPos::new(
                u8::try_from(index % 8 * 4).unwrap(),
                u8::try_from(index / 8 % 8 * 4).unwrap(),
                u8::try_from(index / 64 * 4).unwrap(),
            );
            let root = first + 2 * crate::s64::l1_root_index(p);
            let header = arena.words[root];
            let page = (header & 0xffff) as usize;
            assert_eq!(header >> 16, u32::from(chunk.query_lod(p, S64Lod::L0)));
            let word =
                arena.words[super::SCENE_HEADER_WORDS + 64 * page + crate::s64::l1_leaf_index(p)];
            let [address, flags]: [u32; 2] = bytemuck::cast(resolved);
            if word >> 31 != 0 {
                assert_eq!(word & 0xffff, address);
                assert_eq!((word >> 16) & 63, flags & 63);
                assert_ne!(flags >> 31, 0);
            } else {
                assert_eq!(arena.words[root + 1] + 16 * ((word >> 11) & 63), address);
                assert_eq!(word >> 17, flags >> 16);
                assert_eq!(word & 2047, u32::from(chunk.query_lod(p, S64Lod::L1)));
            }
        }
    }

    #[test]
    fn a_full_directory_recovers_after_a_branch_is_removed() {
        let mut builder = S64Builder::new();
        let mut arena = SceneArena::for_camera();
        let here = ChunkCoord { x: 0, y: 0, z: 0 };
        // A sparse box whose headers leave room for exactly two
        // occupied branches in addition to the two shared air pages.
        let width = (super::END - 4) * super::PAGE / super::CHUNK;
        let far = ChunkCoord {
            x: i32::try_from(width - 1).unwrap(),
            ..here
        };
        let single = builder.build_for_chunk_material(&std::array::from_fn(|i| u16::from(i == 0)));
        let last = builder
            .build_for_chunk_material(&std::array::from_fn(|i| u16::from(i == CHUNK_VOLUME - 1)));
        let both = builder.build_for_chunk_material(&std::array::from_fn(|i| {
            u16::from(i == 0 || i == CHUNK_VOLUME - 1)
        }));
        for coord in [here, far] {
            arena.upsert_chunk(coord, &single).unwrap();
        }
        assert!(arena.position_index([0; 3]));
        assert_eq!(arena.compact.as_ref().unwrap().free, [] as [u16; 0]);
        // A full replacement must recycle before claiming a new page.
        arena.upsert_chunk(here, &last).unwrap();
        assert!(!arena.position_index([0; 3]));
        assert_eq!(arena.compact.as_ref().unwrap().free, [] as [u16; 0]);
        arena.upsert_chunk(here, &both).unwrap();
        assert!(arena.position_index([0; 3]));
        assert!(arena.compact.is_none());
        arena.upsert_chunk(here, &single).unwrap();
        assert!(arena.position_index([0; 3]));
        assert_eq!(arena.compact.as_ref().unwrap().free, [] as [u16; 0]);
    }

    #[test]
    fn packed_pages_recycle_on_edits_and_decline_unrepresentable_scenes() {
        let mut builder = S64Builder::new();
        let mut arena = SceneArena::for_camera();
        let here = ChunkCoord { x: 0, y: 0, z: 0 };
        let mut cells: Box<[u16; CHUNK_VOLUME]> =
            vec![0; CHUNK_VOLUME].into_boxed_slice().try_into().unwrap();
        cells[0] = 1;
        let small = builder.build_for_chunk_material(&cells);
        arena.upsert_chunk(here, &small).unwrap();
        assert!(arena.position_index([0; 3]));
        assert!(arena.take_full_sync_needed());
        cells[0] = 0;
        cells[CHUNK_VOLUME - 1] = 2;
        arena
            .upsert_chunk(here, &builder.build_for_chunk_material(&cells))
            .unwrap();
        assert!(arena.compact.is_some());
        let dirty = arena.take_dirty_ranges();
        assert!(dirty.iter().map(|r| r.byte_len()).sum::<usize>() < 1024);
        // A mixed dominant that cannot fit in eleven bits must retain
        // its full value through the general traversal.
        cells[CHUNK_VOLUME - 1] = 2048;
        arena
            .upsert_chunk(here, &builder.build_for_chunk_material(&cells))
            .unwrap();
        assert!(arena.position_index([0; 3]));
        assert!(arena.compact.is_none());
        assert_eq!(arena.view().sample_lod([31; 3], S64Lod::L1).material, 2048);
        assert_eq!(arena.coverage.unencodable, Some(here));
        arena.upsert_chunk(here, &small).unwrap();
        assert!(arena.position_index([0; 3]));
        assert!(arena.compact.is_some());
        let distant = ChunkCoord { x: 1 << 20, ..here };
        arena.upsert_chunk(distant, &small).unwrap();
        assert!(arena.position_index([0; 3]));
        assert!(arena.compact.is_none());
        assert_eq!(arena.view().sample([0; 3]).material, 1);
        assert!(arena.remove_chunk(distant));
        assert!(arena.position_index([0; 3]));
        assert!(arena.compact.is_some());
        arena.upsert_chunk(here, &small.to_l1()).unwrap();
        assert!(arena.position_index([0; 3]));
        assert!(arena.compact.is_none());
        arena.upsert_chunk(here, &small).unwrap();
        assert!(arena.position_index([0; 3]));
        assert!(arena.compact.is_some());
        assert_eq!(arena.coverage.pages, 1);
        arena.clear();
        assert_eq!(arena.coverage.pages, 0);
    }
}
