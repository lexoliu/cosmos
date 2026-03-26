use bitcode::{Decode, Encode};
use serde::{Deserialize, Serialize};

pub const CHUNK_SIZE: usize = 32;
pub const CHUNK_VOLUME: usize = CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE;
pub const CHUNK_SIZE_I64: i64 = CHUNK_SIZE as i64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub struct WorldPos {
    pub x: i64,
    pub y: i64,
    pub z: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub struct ChunkCoord {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub struct LocalPos {
    pub x: u8,
    pub y: u8,
    pub z: u8,
}

impl WorldPos {
    #[must_use]
    pub fn to_chunk_and_local(self) -> (ChunkCoord, LocalPos) {
        let chunk_x = self.x.div_euclid(CHUNK_SIZE_I64);
        let chunk_y = self.y.div_euclid(CHUNK_SIZE_I64);
        let chunk_z = self.z.div_euclid(CHUNK_SIZE_I64);
        let local_x = self.x.rem_euclid(CHUNK_SIZE_I64);
        let local_y = self.y.rem_euclid(CHUNK_SIZE_I64);
        let local_z = self.z.rem_euclid(CHUNK_SIZE_I64);

        (
            ChunkCoord {
                x: i32::try_from(chunk_x).expect("world x chunk coordinate overflowed i32"),
                y: i32::try_from(chunk_y).expect("world y chunk coordinate overflowed i32"),
                z: i32::try_from(chunk_z).expect("world z chunk coordinate overflowed i32"),
            },
            LocalPos::new(
                u8::try_from(local_x).expect("local x overflowed u8"),
                u8::try_from(local_y).expect("local y overflowed u8"),
                u8::try_from(local_z).expect("local z overflowed u8"),
            ),
        )
    }
}

impl ChunkCoord {
    #[must_use]
    pub fn to_world_pos(self, local: LocalPos) -> WorldPos {
        WorldPos {
            x: i64::from(self.x) * CHUNK_SIZE_I64 + i64::from(local.x),
            y: i64::from(self.y) * CHUNK_SIZE_I64 + i64::from(local.y),
            z: i64::from(self.z) * CHUNK_SIZE_I64 + i64::from(local.z),
        }
    }
}

impl LocalPos {
    #[must_use]
    pub fn new(x: u8, y: u8, z: u8) -> Self {
        assert!(usize::from(x) < CHUNK_SIZE, "local x out of range");
        assert!(usize::from(y) < CHUNK_SIZE, "local y out of range");
        assert!(usize::from(z) < CHUNK_SIZE, "local z out of range");
        Self { x, y, z }
    }

    #[must_use]
    pub fn to_index(self) -> usize {
        usize::from(self.x)
            + usize::from(self.y) * CHUNK_SIZE
            + usize::from(self.z) * CHUNK_SIZE * CHUNK_SIZE
    }

    #[must_use]
    pub fn from_index(index: usize) -> Self {
        assert!(index < CHUNK_VOLUME, "local voxel index out of range");
        let x = index % CHUNK_SIZE;
        let y = (index / CHUNK_SIZE) % CHUNK_SIZE;
        let z = index / (CHUNK_SIZE * CHUNK_SIZE);
        Self::new(
            u8::try_from(x).expect("x index overflowed u8"),
            u8::try_from(y).expect("y index overflowed u8"),
            u8::try_from(z).expect("z index overflowed u8"),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{CHUNK_SIZE_I64, CHUNK_VOLUME, LocalPos, WorldPos};
    use proptest::prelude::*;

    const MIN_WORLD_COMPONENT: i64 = i32::MIN as i64 * CHUNK_SIZE_I64;
    const MAX_WORLD_COMPONENT: i64 = i32::MAX as i64 * CHUNK_SIZE_I64 + (CHUNK_SIZE_I64 - 1);

    proptest! {
        #[test]
        fn world_pos_round_trips_through_chunk_and_local(
            x in MIN_WORLD_COMPONENT..=MAX_WORLD_COMPONENT,
            y in MIN_WORLD_COMPONENT..=MAX_WORLD_COMPONENT,
            z in MIN_WORLD_COMPONENT..=MAX_WORLD_COMPONENT,
        ) {
            let original = WorldPos { x, y, z };
            let (chunk, local) = original.to_chunk_and_local();
            prop_assert_eq!(chunk.to_world_pos(local), original);
        }

        #[test]
        fn local_pos_index_round_trips(index in 0usize..CHUNK_VOLUME) {
            let local = LocalPos::from_index(index);
            prop_assert_eq!(local.to_index(), index);
        }
    }
}
