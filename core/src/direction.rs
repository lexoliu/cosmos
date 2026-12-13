use bitcode::{Decode, Encode};
use serde::{Deserialize, Serialize};

/// Six axis-aligned unit directions in voxel space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Encode, Decode)]
pub enum Direction {
    /// Positive X (`+X`).
    PosX,
    /// Negative X (`-X`).
    NegX,
    /// Positive Y (`+Y`).
    PosY,
    /// Negative Y (`-Y`).
    NegY,
    /// Positive Z (`+Z`).
    PosZ,
    /// Negative Z (`-Z`).
    NegZ,
}

impl Direction {
    /// Returns the integer unit voxel offset `(dx, dy, dz)` for this direction.
    #[must_use]
    pub const fn offset(self) -> (i32, i32, i32) {
        match self {
            Self::PosX => (1, 0, 0),
            Self::NegX => (-1, 0, 0),
            Self::PosY => (0, 1, 0),
            Self::NegY => (0, -1, 0),
            Self::PosZ => (0, 0, 1),
            Self::NegZ => (0, 0, -1),
        }
    }

    /// Returns all six cardinal directions in fixed canonical order.
    #[must_use]
    pub const fn all() -> [Self; 6] {
        [
            Self::PosX,
            Self::NegX,
            Self::PosY,
            Self::NegY,
            Self::PosZ,
            Self::NegZ,
        ]
    }
}
