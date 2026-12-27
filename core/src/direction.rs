use crate::coord::WorldPos;
use bitcode::{Decode, Encode};
use serde::{Deserialize, Serialize};

/// Planetary north, tilted from +Z toward +Y. Weather and terrain must
/// measure latitude in the same frame.
#[must_use]
pub fn spin_axis(tilt_radians: f32) -> [f64; 3] {
    let (sin, cos) = f64::from(tilt_radians).sin_cos();
    [0.0, sin, cos]
}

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

    /// Dominant outward axis. Ties follow the terrain generator's X, Y, Z order.
    #[must_use]
    pub const fn radial_up(center: WorldPos, pos: WorldPos) -> Self {
        let dx = pos.x.saturating_sub(center.x);
        let dy = pos.y.saturating_sub(center.y);
        let dz = pos.z.saturating_sub(center.z);
        let ax = dx.unsigned_abs();
        let ay = dy.unsigned_abs();
        let az = dz.unsigned_abs();
        if ax == 0 && ay == 0 && az == 0 {
            return Self::PosY;
        }
        if ax >= ay && ax >= az {
            if dx >= 0 { Self::PosX } else { Self::NegX }
        } else if ay >= az {
            if dy >= 0 { Self::PosY } else { Self::NegY }
        } else if dz >= 0 {
            Self::PosZ
        } else {
            Self::NegZ
        }
    }

    /// Map a local east/up/north axis to the voxel grid, using this direction as up.
    #[must_use]
    pub const fn surface_direction(self, local: Self) -> Self {
        match local {
            Self::PosY => self,
            Self::NegY => self.opposite(),
            Self::PosX if matches!(self, Self::PosX | Self::NegX) => Self::PosY,
            Self::NegX if matches!(self, Self::PosX | Self::NegX) => Self::NegY,
            Self::PosZ if matches!(self, Self::PosZ | Self::NegZ) => Self::PosY,
            Self::NegZ if matches!(self, Self::PosZ | Self::NegZ) => Self::NegY,
            other => other,
        }
    }

    /// Direction along the same axis in reverse.
    #[must_use]
    pub const fn opposite(self) -> Self {
        match self {
            Self::PosX => Self::NegX,
            Self::NegX => Self::PosX,
            Self::PosY => Self::NegY,
            Self::NegY => Self::PosY,
            Self::PosZ => Self::NegZ,
            Self::NegZ => Self::PosZ,
        }
    }

    /// Move by a local east/up/north displacement in metres on a voxel surface.
    #[must_use]
    pub fn surface_offset(self, pos: WorldPos, east: i64, height: i64, north: i64) -> WorldPos {
        let (x, y, z) = self.offset();
        let (dx, dy, dz) = if x != 0 {
            (height * i64::from(x), east, north)
        } else if y != 0 {
            (east, height * i64::from(y), north)
        } else {
            (east, north, height * i64::from(z))
        };
        WorldPos {
            x: pos.x + dx,
            y: pos.y + dy,
            z: pos.z + dz,
        }
    }

    /// Tangent components of the displacement from one voxel to another.
    #[must_use]
    pub const fn surface_delta(self, from: WorldPos, to: WorldPos) -> (i64, i64) {
        let (x, y, z) = (to.x - from.x, to.y - from.y, to.z - from.z);
        match self {
            Self::PosX | Self::NegX => (y, z),
            Self::PosY | Self::NegY => (x, z),
            Self::PosZ | Self::NegZ => (x, y),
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
