use rand_pcg::rand_core::{Rng, SeedableRng};

use crate::coord::ChunkCoord;

pub use rand_pcg::{Pcg64, rand_core};

/// Domain-separation salt for deterministic per-chunk simulation and generation RNGs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum SimSalt {
    /// Radial fluid thermal convection swap sampling.
    Convection = 0x0001,
    /// Granular diagonal slide tie-breaking.
    GranularSlide = 0x0002,
    /// Combustion spread sampling.
    CombustionSpread = 0x0003,
    /// Cave decoration (lakes, ore clusters, speleothems, fungi).
    CaveDecor = 0x0004,
    /// Deterministic Poisson-disk tree anchor placement.
    TreePlacement = 0x0005,
    /// L-system and canopy growth stochastic branches.
    LSystem = 0x0006,
    /// Creature spawning rolls.
    CreatureSpawn = 0x0007,
    /// Creature morphological and color variation.
    CreatureVariation = 0x0008,
    /// Point-of-interest placement and ruin decay.
    PoiPlacement = 0x0009,
    /// Authoritative weather precipitation and turbulence.
    WeatherPrecipitation = 0x000A,
    /// Deterministic processor script `random` capability.
    ScriptRandom = 0x000B,
    /// Fluid tie-breaking and droplet dispersion.
    FluidFlow = 0x000C,
    /// Phase-change nucleation or overflow tie-breaking.
    PhaseChange = 0x000D,
    /// Chemical reaction tie-breaking.
    Chemistry = 0x000E,
    /// Material yields from a creature in its death tick.
    CreatureDrops = 0x000F,
}

impl SimSalt {
    /// Returns the fixed compile-time `u64` salt discriminator.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self as u64
    }
}

/// Derives a deterministic, platform-independent `Pcg64` generator from
/// `(world_seed, coord, tick, salt)`.
///
/// The 256-bit PCG seed (128-bit state + 128-bit stream) is produced by hashing
/// the little-endian encoding of all inputs with `blake3`, ensuring strong
/// avalanche across neighbouring chunks, ticks, and salts without depending on
/// wall-clock time or thread scheduling.
#[must_use]
pub fn chunk_rng(world_seed: u64, coord: ChunkCoord, tick: u64, salt: SimSalt) -> Pcg64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"cosmos:chunk_rng:v1");
    hasher.update(&world_seed.to_le_bytes());
    hasher.update(&coord.x.to_le_bytes());
    hasher.update(&coord.y.to_le_bytes());
    hasher.update(&coord.z.to_le_bytes());
    hasher.update(&tick.to_le_bytes());
    hasher.update(&salt.as_u64().to_le_bytes());
    let seed: [u8; 32] = *hasher.finalize().as_bytes();
    Pcg64::from_seed(seed)
}

/// Draws a deterministic uniform `f32` in `[0.0, 1.0)` from `rng`.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "24-bit values fit exactly in IEEE 754 f32 significand"
)]
pub fn next_unit_f32(rng: &mut Pcg64) -> f32 {
    const SCALE: f32 = 1.0 / ((1u32 << 24) as f32);
    (rng.next_u32() >> 8) as f32 * SCALE
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use rand_pcg::rand_core::Rng;

    use crate::coord::ChunkCoord;

    use super::{SimSalt, chunk_rng, next_unit_f32};

    #[test]
    fn chunk_rng_is_deterministic_for_identical_inputs() {
        let coord = ChunkCoord { x: -3, y: 7, z: 42 };
        let mut a = chunk_rng(0xDEAD_BEEF, coord, 1024, SimSalt::Convection);
        let mut b = chunk_rng(0xDEAD_BEEF, coord, 1024, SimSalt::Convection);
        for _ in 0..32 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn chunk_rng_diverges_across_seed_coord_tick_and_salt() {
        let base_coord = ChunkCoord { x: 0, y: 0, z: 0 };
        let base = chunk_rng(1, base_coord, 10, SimSalt::Convection).next_u64();
        let diff_seed = chunk_rng(2, base_coord, 10, SimSalt::Convection).next_u64();
        let diff_coord =
            chunk_rng(1, ChunkCoord { x: 1, y: 0, z: 0 }, 10, SimSalt::Convection).next_u64();
        let diff_tick = chunk_rng(1, base_coord, 11, SimSalt::Convection).next_u64();
        let diff_salt = chunk_rng(1, base_coord, 10, SimSalt::GranularSlide).next_u64();

        assert_ne!(base, diff_seed);
        assert_ne!(base, diff_coord);
        assert_ne!(base, diff_tick);
        assert_ne!(base, diff_salt);
    }

    #[test]
    fn next_unit_f32_stays_within_half_open_unit_interval() {
        let mut rng = chunk_rng(7, ChunkCoord { x: 2, y: -5, z: 9 }, 0, SimSalt::CaveDecor);
        for _ in 0..1024 {
            let value = next_unit_f32(&mut rng);
            assert!((0.0..1.0).contains(&value), "value out of [0, 1): {value}");
        }
    }

    proptest! {
        #[test]
        fn chunk_rng_reproduces_identical_sequence_for_any_inputs(
            world_seed in any::<u64>(),
            x in any::<i32>(),
            y in any::<i32>(),
            z in any::<i32>(),
            tick in any::<u64>(),
        ) {
            let coord = ChunkCoord { x, y, z };
            let mut a = chunk_rng(world_seed, coord, tick, SimSalt::TreePlacement);
            let mut b = chunk_rng(world_seed, coord, tick, SimSalt::TreePlacement);
            prop_assert_eq!(a.next_u64(), b.next_u64());
            prop_assert_eq!(a.next_u64(), b.next_u64());
        }
    }
}
