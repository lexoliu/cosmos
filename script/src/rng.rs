use cosmos_core::coord::WorldPos;
use cosmos_core::sim::rand_core::{Rng, SeedableRng};
use cosmos_core::sim::{Pcg64, SimSalt, next_unit_f32};

/// Deterministic `Pcg64` PRNG seeded by `(world_seed, processor_pos, tick, SimSalt::ScriptRandom)`.
///
/// Both `RustPython` and `Wasmtime` route `random.next_u64` / `random.next_f32` through this
/// single `cosmos_core::sim::Pcg64` implementation so identical inputs yield identical streams on
/// both runtimes and across thread counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptRng {
    inner: Pcg64,
}

impl ScriptRng {
    /// Seeds a deterministic `Pcg64` stream from `(world_seed, processor_pos, tick)`.
    #[must_use]
    pub fn from_tick(world_seed: u64, processor_pos: WorldPos, tick: u64) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"cosmos:script_rng:v1");
        hasher.update(&world_seed.to_le_bytes());
        hasher.update(&processor_pos.x.to_le_bytes());
        hasher.update(&processor_pos.y.to_le_bytes());
        hasher.update(&processor_pos.z.to_le_bytes());
        hasher.update(&tick.to_le_bytes());
        hasher.update(&SimSalt::ScriptRandom.as_u64().to_le_bytes());
        let seed: [u8; 32] = *hasher.finalize().as_bytes();
        Self {
            inner: Pcg64::from_seed(seed),
        }
    }

    /// Generates the next deterministic `u64` value.
    #[must_use]
    pub fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }

    /// Generates the next deterministic `f32` in `[0.0, 1.0)`.
    #[must_use]
    pub fn next_f32(&mut self) -> f32 {
        next_unit_f32(&mut self.inner)
    }
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::WorldPos;

    use super::ScriptRng;

    #[test]
    fn rng_is_deterministic_and_varies_with_inputs() {
        let pos = WorldPos {
            x: 10,
            y: -3,
            z: 42,
        };
        let mut a = ScriptRng::from_tick(12345, pos, 7);
        let mut b = ScriptRng::from_tick(12345, pos, 7);
        let mut next_tick = ScriptRng::from_tick(12345, pos, 8);
        let mut other_pos = ScriptRng::from_tick(
            12345,
            WorldPos {
                x: 11,
                y: -3,
                z: 42,
            },
            7,
        );

        for _ in 0..8 {
            assert_eq!(a.next_u64(), b.next_u64());
            let f = a.next_f32();
            assert_eq!(f, b.next_f32());
            assert!((0.0..1.0).contains(&f));
        }

        let mut a2 = ScriptRng::from_tick(12345, pos, 7);
        assert_ne!(a2.next_u64(), next_tick.next_u64());
        let mut a3 = ScriptRng::from_tick(12345, pos, 7);
        assert_ne!(a3.next_u64(), other_pos.next_u64());
    }
}
