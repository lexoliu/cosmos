use bitcode::{Decode, Encode};
use serde::{Deserialize, Serialize};

/// Edge length of a cubic voxel chunk in voxels (metres).
pub const CHUNK_SIZE: usize = 32;
/// Total number of voxels in a single cubic chunk (`32^3`).
pub const CHUNK_VOLUME: usize = CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE;
/// Signed 64-bit chunk edge length in voxels (metres).
#[allow(
    clippy::cast_possible_wrap,
    reason = "CHUNK_SIZE (32) fits cleanly in i64"
)]
pub const CHUNK_SIZE_I64: i64 = CHUNK_SIZE as i64;

/// Absolute integer voxel coordinate in the shared `1 m` world grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub struct WorldPos {
    /// Global X coordinate in metres.
    pub x: i64,
    /// Global Y coordinate in metres.
    pub y: i64,
    /// Global Z coordinate in metres.
    pub z: i64,
}

/// Integer chunk coordinate indexing the `32 m` chunk lattice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub struct ChunkCoord {
    /// Chunk X index.
    pub x: i32,
    /// Chunk Y index.
    pub y: i32,
    /// Chunk Z index.
    pub z: i32,
}

/// Voxel offset within a `32 × 32 × 32` chunk (`0..32` on each axis).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub struct LocalPos {
    /// Local X offset (`0..32`).
    pub x: u8,
    /// Local Y offset (`0..32`).
    pub y: u8,
    /// Local Z offset (`0..32`).
    pub z: u8,
}

impl WorldPos {
    /// Visit the cells crossed by a segment in order, with each interval
    /// expressed as a fraction of the segment. The start is relative to this
    /// voxel, in [0, 1) on each axis. Coincident boundary crossings advance
    /// together so merely grazing an edge never enters a neighbouring cell.
    pub fn ray_intervals(
        self,
        offset: [f64; 3],
        delta: [f64; 3],
    ) -> impl Iterator<Item = (Self, std::ops::Range<f64>)> {
        let mut cell = [self.x, self.y, self.z];
        let step = delta.map(|d| if d < 0.0 { -1 } else { 1 });
        let stride = delta.map(|d| d.abs().recip());
        let mut crossing: [f64; 3] = std::array::from_fn(|i| {
            if delta[i] > 0.0 {
                (1.0 - offset[i]) / delta[i]
            } else if delta[i] < 0.0 {
                -offset[i] / delta[i]
            } else {
                f64::INFINITY
            }
        });
        let mut next_entry = Some(0.0);
        std::iter::from_fn(move || {
            while let Some(enter) = next_entry.take() {
                let [x, y, z] = cell;
                let leave = crossing[0].min(crossing[1]).min(crossing[2]).min(1.0);
                let span = enter..leave;
                if leave < 1.0 {
                    next_entry = Some(leave);
                    for i in 0..3 {
                        if crossing[i] <= leave {
                            cell[i] += step[i];
                            crossing[i] += stride[i];
                        }
                    }
                }
                if !span.is_empty() {
                    return Some((Self { x, y, z }, span));
                }
            }
            None
        })
    }

    /// Splits this global voxel position into its containing [`ChunkCoord`] and [`LocalPos`].
    ///
    /// # Panics
    ///
    /// Panics if the resulting chunk coordinate exceeds the `i32` range.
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
    /// Combines this chunk coordinate with a [`LocalPos`] into a global [`WorldPos`].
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
    /// Creates a [`LocalPos`] after validating that each axis is less than [`CHUNK_SIZE`].
    ///
    /// # Panics
    ///
    /// Panics if `x`, `y`, or `z` is `>= CHUNK_SIZE`.
    #[must_use]
    pub fn new(x: u8, y: u8, z: u8) -> Self {
        assert!(usize::from(x) < CHUNK_SIZE, "local x out of range");
        assert!(usize::from(y) < CHUNK_SIZE, "local y out of range");
        assert!(usize::from(z) < CHUNK_SIZE, "local z out of range");
        Self { x, y, z }
    }

    /// Converts this local coordinate to its linear X-major chunk array index.
    #[must_use]
    pub fn to_index(self) -> usize {
        usize::from(self.x)
            + usize::from(self.y) * CHUNK_SIZE
            + usize::from(self.z) * CHUNK_SIZE * CHUNK_SIZE
    }

    /// Reconstructs a [`LocalPos`] from a linear chunk array index in `0..CHUNK_VOLUME`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= CHUNK_VOLUME`.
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

    #[test]
    fn ray_intervals_cross_edges_and_negative_boundary_starts_without_side_cells() {
        let origin = WorldPos {
            x: 1_i64 << 55,
            y: -2,
            z: 0,
        };
        let ray = origin
            .ray_intervals([0.5, 0.5, 0.0], [2.0, -2.0, -1.0])
            .collect::<Vec<_>>();
        assert_eq!(ray.len(), 3);
        for ((cell, span), (i, expected)) in
            ray.into_iter()
                .zip([(0, 0.0..0.25), (1, 0.25..0.75), (2, 0.75..1.0)])
        {
            assert_eq!(
                cell,
                WorldPos {
                    x: origin.x + i,
                    y: origin.y - i,
                    z: -1
                }
            );
            assert_eq!(span, expected);
        }
        let straight = origin
            .ray_intervals([0.0; 3], [1.0, 0.0, 0.0])
            .collect::<Vec<_>>();
        assert_eq!(straight, [(origin, 0.0..1.0)]);
    }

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
