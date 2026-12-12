//! Temporary compatibility shims for `cosmos-core` (#15) and `cosmos-voxel` (#16).
//!
//! Isolates fixed-point SI voxel accessors and the 512-bit L1 dirty mask so `cosmos-engine`
//! can switch directly onto `cosmos_core::voxel` and `cosmos_voxel::dirty` in a single-file
//! pass once #15 and #16 land on `main`.

use cosmos_core::coord::LocalPos;
use cosmos_core::voxel::{MaterialId, Voxel};

/// 512-bit L1 dirty mask aligned with `cosmos-voxel`'s `L1DirtyMask` (`[u64; 8]`).
pub type L1DirtyMask = [u64; 8];

/// Empty L1 dirty mask (no 4x4x4 leaves dirty).
pub const L1_DIRTY_EMPTY: L1DirtyMask = [0; 8];

/// Full L1 dirty mask (all 512 4x4x4 leaves dirty).
pub const L1_DIRTY_ALL: L1DirtyMask = [u64::MAX; 8];

/// Ambient reference temperature in kelvin (SI).
pub const DEFAULT_TEMPERATURE_KELVIN: f32 = 293.0;

/// Standard sea-level atmospheric pressure in pascals (SI).
pub const STANDARD_ATMOSPHERE_PASCAL: f32 = 101_325.0;

/// Computes the octant root index (`0..8`) for a local voxel coordinate, matching
/// `render/src/s64/mod.rs` and `cosmos-voxel` #16.
#[must_use]
pub const fn l1_root_index(local: LocalPos) -> usize {
    ((local.x >> 4) as usize) + (((local.y >> 4) as usize) << 1) + (((local.z >> 4) as usize) << 2)
}

/// Computes the 4x4x4 leaf bit index (`0..64`) inside its octant, matching
/// `render/src/s64/mod.rs` and `cosmos-voxel` #16.
#[must_use]
pub const fn l1_leaf_index(local: LocalPos) -> usize {
    (((local.x & 15) >> 2) as usize)
        + ((((local.y & 15) >> 2) as usize) << 2)
        + ((((local.z & 15) >> 2) as usize) << 4)
}

/// Marks the 4x4x4 leaf containing `local` as dirty in `mask`.
pub const fn l1_set_dirty(mask: &mut L1DirtyMask, local: LocalPos) {
    let root = l1_root_index(local);
    let leaf = l1_leaf_index(local);
    mask[root] |= 1_u64 << leaf;
}

/// Returns `true` when `mask` has no dirty bits set.
#[must_use]
pub const fn l1_is_empty(mask: &L1DirtyMask) -> bool {
    (mask[0] | mask[1] | mask[2] | mask[3] | mask[4] | mask[5] | mask[6] | mask[7]) == 0
}

/// Reads the voxel's temperature in SI kelvin.
#[must_use]
pub fn voxel_temperature_kelvin(voxel: Voxel) -> f32 {
    f32::from(voxel.temperature)
}

/// Reads the voxel's gas pressure in SI pascals.
///
/// Current `origin/main` stores pressure in raw `u16` (1 unit ≈ 16 Pa when scaled to
/// standard atmosphere); once #15 lands, this delegates directly to `Voxel::pressure_pascal()`.
#[must_use]
pub fn voxel_pressure_pascal(voxel: Voxel) -> f32 {
    f32::from(voxel.pressure) * 16.0
}

/// Constructs a solid voxel at ambient temperature (`DEFAULT_TEMPERATURE_KELVIN`).
#[must_use]
pub const fn solid_voxel(material: MaterialId) -> Voxel {
    Voxel {
        material,
        fluid_type: 0,
        fluid_level: 0,
        temperature: 293,
        pressure: 0,
    }
}
