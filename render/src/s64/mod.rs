use cosmos_core::coord::{CHUNK_VOLUME, LocalPos};
use cosmos_core::voxel::MaterialId;

const ROOT_AXIS_SPLIT: usize = 2;
const ROOT_CHILDREN: usize = ROOT_AXIS_SPLIT * ROOT_AXIS_SPLIT * ROOT_AXIS_SPLIT;
const LEAF_AXIS: usize = 4;
const LEAF_VOLUME: usize = LEAF_AXIS * LEAF_AXIS * LEAF_AXIS;
const MIXED_LEAF_WORDS: usize = LEAF_VOLUME / 4;
const UNIFORM_LEAF_FLAG: u64 = 1u64 << 63;
const HEADER_ROOT_MASK_BITS: u32 = 8;
const HEADER_BRANCH_COUNT_BITS: u32 = 24;
const HEADER_LEAF_COUNT_BITS: u32 = 24;
const HEADER_BRANCH_COUNT_SHIFT: u32 = HEADER_ROOT_MASK_BITS;
const HEADER_LEAF_COUNT_SHIFT: u32 = HEADER_BRANCH_COUNT_SHIFT + HEADER_BRANCH_COUNT_BITS;
const HEADER_ROOT_MASK_MASK: u64 = (1u64 << HEADER_ROOT_MASK_BITS) - 1;
const HEADER_BRANCH_COUNT_MASK: u64 = (1u64 << HEADER_BRANCH_COUNT_BITS) - 1;
const HEADER_LEAF_COUNT_MASK: u64 = (1u64 << HEADER_LEAF_COUNT_BITS) - 1;
const ROOT_CHILD_AXIS: usize = 16;
const ROOT_CHILD_LEAF_AXIS: usize = ROOT_CHILD_AXIS / LEAF_AXIS;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct S64 {
    pub data: Box<[u64]>,
}

impl S64 {
    #[must_use]
    pub fn new(data: Box<[u64]>) -> Self {
        Self { data }
    }

    #[must_use]
    pub fn query(&self, local: LocalPos) -> MaterialId {
        let layout = S64Layout::parse(&self.data);
        let root_index = root_child_index(local);
        if layout.root_mask & (1u8 << root_index) == 0 {
            return 0;
        }

        let branch_rank = rank_bits(u64::from(layout.root_mask), root_index);
        let branch = layout.branch(branch_rank);
        let leaf_index = branch_leaf_index(local);
        if branch.mask & (1u64 << leaf_index) == 0 {
            return 0;
        }

        let leaf_rank = rank_bits(branch.mask, leaf_index);
        layout.leaf_material(branch.leaf_base + leaf_rank, local)
    }
}

#[derive(Debug, Default)]
pub struct S64Builder {
    buffer: Vec<u64>,
    branches: Vec<BranchRecord>,
    leaves: Vec<LeafDescriptor>,
    payload: Vec<u64>,
}

impl S64Builder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn build_for_chunk_material(&mut self, material: &[MaterialId; CHUNK_VOLUME]) -> S64 {
        self.branches.clear();
        self.leaves.clear();
        self.payload.clear();

        let mut root_mask = 0u8;
        for root_index in 0..ROOT_CHILDREN {
            let branch = build_branch(material, root_index);
            if branch.mask == 0 {
                continue;
            }
            root_mask |= 1u8 << root_index;
            self.branches.push(BranchRecord {
                mask: branch.mask,
                leaf_base: self.leaves.len(),
            });
            for leaf in branch.leaves {
                match leaf {
                    LeafBuild::Uniform { material } => {
                        self.leaves.push(LeafDescriptor::Uniform { material });
                    }
                    LeafBuild::Mixed { materials } => {
                        let payload_offset = self.payload.len();
                        self.payload.extend(pack_materials(&materials));
                        self.leaves.push(LeafDescriptor::Mixed {
                            payload_offset,
                        });
                    }
                }
            }
        }

        self.buffer.clear();
        self.buffer.reserve(
            1 + self.branches.len() * 2 + self.leaves.len() + self.payload.len(),
        );
        self.buffer.push(pack_header(
            root_mask,
            self.branches.len(),
            self.leaves.len(),
        ));
        for branch in &self.branches {
            self.buffer.push(branch.mask);
            self.buffer.push(
                u64::try_from(branch.leaf_base).expect("branch leaf base overflowed u64"),
            );
        }
        for leaf in &self.leaves {
            self.buffer.push(match leaf {
                LeafDescriptor::Uniform { material } => UNIFORM_LEAF_FLAG | u64::from(*material),
                LeafDescriptor::Mixed { payload_offset } => {
                    u64::try_from(*payload_offset).expect("leaf payload offset overflowed u64")
                }
            });
        }
        self.buffer.extend_from_slice(&self.payload);
        S64::new(self.buffer.clone().into_boxed_slice())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BranchRecord {
    mask: u64,
    leaf_base: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BuiltBranch {
    mask: u64,
    leaves: Vec<LeafBuild>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LeafDescriptor {
    Uniform { material: MaterialId },
    Mixed { payload_offset: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LeafBuild {
    Uniform { material: MaterialId },
    Mixed { materials: [MaterialId; LEAF_VOLUME] },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct S64Layout<'a> {
    root_mask: u8,
    branch_count: usize,
    leaf_count: usize,
    words: &'a [u64],
}

impl<'a> S64Layout<'a> {
    fn parse(words: &'a [u64]) -> Self {
        let header = *words.first().expect("s64 data must contain a header");
        let branch_count = unpack_header_field(
            header,
            HEADER_BRANCH_COUNT_SHIFT,
            HEADER_BRANCH_COUNT_MASK,
        );
        let leaf_count = unpack_header_field(header, HEADER_LEAF_COUNT_SHIFT, HEADER_LEAF_COUNT_MASK);
        let minimum_words = 1 + branch_count * 2 + leaf_count;
        assert!(
            words.len() >= minimum_words,
            "s64 data shorter than declared header sections"
        );
        Self {
            root_mask: (header & HEADER_ROOT_MASK_MASK) as u8,
            branch_count,
            leaf_count,
            words,
        }
    }

    fn branch(self, index: usize) -> BranchRecord {
        assert!(index < self.branch_count, "branch index out of bounds");
        let word_index = 1 + index * 2;
        BranchRecord {
            mask: self.words[word_index],
            leaf_base: usize::try_from(self.words[word_index + 1])
                .expect("branch leaf base overflowed usize"),
        }
    }

    fn leaf_material(self, index: usize, local: LocalPos) -> MaterialId {
        assert!(index < self.leaf_count, "leaf index out of bounds");
        let descriptor_index = 1 + self.branch_count * 2 + index;
        let descriptor = self.words[descriptor_index];
        if descriptor & UNIFORM_LEAF_FLAG != 0 {
            return descriptor as MaterialId;
        }

        let payload_index = self.payload_base()
            + usize::try_from(descriptor).expect("mixed leaf payload offset overflowed usize");
        let voxel_index = leaf_voxel_index(local);
        let word = self.words[payload_index + voxel_index / 4];
        let shift = (voxel_index % 4) * 16;
        ((word >> shift) & 0xFFFF) as MaterialId
    }

    fn payload_base(self) -> usize {
        1 + self.branch_count * 2 + self.leaf_count
    }
}

fn build_branch(material: &[MaterialId; CHUNK_VOLUME], root_index: usize) -> BuiltBranch {
    let root_base = root_child_base(root_index);
    let mut mask = 0u64;
    let mut leaves = Vec::new();
    for leaf_index in 0..LEAF_VOLUME {
        let leaf_materials = sample_leaf(material, root_base, leaf_index);
        if leaf_materials.iter().all(|&material| material == 0) {
            continue;
        }
        mask |= 1u64 << leaf_index;
        if let Some(uniform) = uniform_material(&leaf_materials) {
            leaves.push(LeafBuild::Uniform { material: uniform });
        } else {
            leaves.push(LeafBuild::Mixed {
                materials: leaf_materials,
            });
        }
    }
    BuiltBranch { mask, leaves }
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
    for z in 0..LEAF_AXIS {
        for y in 0..LEAF_AXIS {
            for x in 0..LEAF_AXIS {
                let index = x + y * LEAF_AXIS + z * LEAF_AXIS * LEAF_AXIS;
                let local = LocalPos::new(
                    u8::try_from(leaf_base[0] + x).expect("leaf x overflowed u8"),
                    u8::try_from(leaf_base[1] + y).expect("leaf y overflowed u8"),
                    u8::try_from(leaf_base[2] + z).expect("leaf z overflowed u8"),
                );
                leaf_materials[index] = material[local.to_index()];
            }
        }
    }
    leaf_materials
}

fn root_child_base(root_index: usize) -> [usize; 3] {
    [
        (root_index % ROOT_AXIS_SPLIT) * ROOT_CHILD_AXIS,
        ((root_index / ROOT_AXIS_SPLIT) % ROOT_AXIS_SPLIT) * ROOT_CHILD_AXIS,
        (root_index / (ROOT_AXIS_SPLIT * ROOT_AXIS_SPLIT)) * ROOT_CHILD_AXIS,
    ]
}

fn root_child_index(local: LocalPos) -> usize {
    (usize::from(local.x) / ROOT_CHILD_AXIS)
        + (usize::from(local.y) / ROOT_CHILD_AXIS) * ROOT_AXIS_SPLIT
        + (usize::from(local.z) / ROOT_CHILD_AXIS) * ROOT_AXIS_SPLIT * ROOT_AXIS_SPLIT
}

fn branch_leaf_index(local: LocalPos) -> usize {
    ((usize::from(local.x) % ROOT_CHILD_AXIS) / LEAF_AXIS)
        + (((usize::from(local.y) % ROOT_CHILD_AXIS) / LEAF_AXIS) * ROOT_CHILD_LEAF_AXIS)
        + (((usize::from(local.z) % ROOT_CHILD_AXIS) / LEAF_AXIS)
            * ROOT_CHILD_LEAF_AXIS
            * ROOT_CHILD_LEAF_AXIS)
}

fn leaf_voxel_index(local: LocalPos) -> usize {
    (usize::from(local.x) % LEAF_AXIS)
        + ((usize::from(local.y) % LEAF_AXIS) * LEAF_AXIS)
        + ((usize::from(local.z) % LEAF_AXIS) * LEAF_AXIS * LEAF_AXIS)
}

fn rank_bits(mask: u64, child_index: usize) -> usize {
    let prefix_mask = if child_index == 0 {
        0
    } else {
        (1u64 << child_index) - 1
    };
    (mask & prefix_mask).count_ones() as usize
}

fn uniform_material(materials: &[MaterialId; LEAF_VOLUME]) -> Option<MaterialId> {
    let candidate = materials[0];
    materials.iter().all(|&material| material == candidate).then_some(candidate)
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

fn pack_header(root_mask: u8, branch_count: usize, leaf_count: usize) -> u64 {
    u64::from(root_mask)
        | (u64::try_from(branch_count).expect("branch count overflowed u64")
            << HEADER_BRANCH_COUNT_SHIFT)
        | (u64::try_from(leaf_count).expect("leaf count overflowed u64")
            << HEADER_LEAF_COUNT_SHIFT)
}

fn unpack_header_field(header: u64, shift: u32, mask: u64) -> usize {
    usize::try_from((header >> shift) & mask).expect("header field overflowed usize")
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{CHUNK_SIZE, LocalPos};

    use super::{LEAF_VOLUME, MIXED_LEAF_WORDS, ROOT_CHILDREN, S64Builder};

    #[test]
    fn empty_chunk_compresses_to_header_only() {
        let mut builder = S64Builder::new();
        let materials = [0u16; super::CHUNK_VOLUME];

        let s64 = builder.build_for_chunk_material(&materials);

        assert_eq!(s64.data.len(), 1);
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
        let materials = [7u16; super::CHUNK_VOLUME];

        let s64 = builder.build_for_chunk_material(&materials);

        let expected_words = 1 + ROOT_CHILDREN * 2 + (ROOT_CHILDREN * LEAF_VOLUME);
        assert_eq!(s64.data.len(), expected_words);
        assert_eq!(s64.query(LocalPos::new(0, 0, 0)), 7);
        assert_eq!(s64.query(LocalPos::new(31, 31, 31)), 7);
    }

    #[test]
    fn mixed_leaf_serialization_round_trips_materials() {
        let mut builder = S64Builder::new();
        let mut materials = [0u16; super::CHUNK_VOLUME];
        for z in 0..4 {
            for y in 0..4 {
                for x in 0..4 {
                    let local = LocalPos::new(x, y, z);
                    materials[local.to_index()] = u16::from(x) + u16::from(y) * 4 + u16::from(z) * 16 + 1;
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
        let mut materials = [0u16; super::CHUNK_VOLUME];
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
}
