use cosmos_core::coord::WorldPos;

/// Deterministic PCG64 (PCG-XSL-RR-128/64) PRNG seeded by `(world_seed, processor_pos, tick)`.
///
/// Both `RustPython` and `Wasmtime` route `random.next_u64` / `random.next_f32` through this single
/// implementation so identical inputs yield identical streams on both runtimes and across
/// thread counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScriptRng {
    state: u128,
    increment: u128,
}

impl ScriptRng {
    const MULTIPLIER: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

    /// Seeds a deterministic PCG64 stream from `(world_seed, processor_pos, tick)`.
    ///
    /// # Panics
    /// Cannot panic; `blake3::Hash` is always 32 bytes.
    #[must_use]
    pub fn from_tick(world_seed: u64, processor_pos: WorldPos, tick: u64) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"cosmos-script-pcg64-v1");
        hasher.update(&world_seed.to_le_bytes());
        hasher.update(&processor_pos.x.to_le_bytes());
        hasher.update(&processor_pos.y.to_le_bytes());
        hasher.update(&processor_pos.z.to_le_bytes());
        hasher.update(&tick.to_le_bytes());
        let hash = hasher.finalize();
        let bytes = hash.as_bytes();
        let init_state = u128::from_le_bytes(bytes[0..16].try_into().expect("16-byte state slice"));
        let init_stream =
            u128::from_le_bytes(bytes[16..32].try_into().expect("16-byte stream slice"));
        Self::from_seed(init_state, init_stream)
    }

    #[must_use]
    const fn from_seed(init_state: u128, init_stream: u128) -> Self {
        let increment = (init_stream << 1) | 1;
        let mut rng = Self {
            state: 0,
            increment,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(init_state);
        rng.step();
        rng
    }

    #[inline]
    const fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(Self::MULTIPLIER)
            .wrapping_add(self.increment);
    }

    /// Generates the next deterministic `u64` value.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn next_u64(&mut self) -> u64 {
        self.step();
        let high = (self.state >> 64) as u64;
        let low = self.state as u64;
        let rot = (self.state >> 122) as u32;
        (high ^ low).rotate_right(rot)
    }

    /// Generates the next deterministic `f32` in `[0.0, 1.0)`.
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn next_f32(&mut self) -> f32 {
        // Use the top 24 bits for an exact uniform dyadic float in [0.0, 1.0).
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0 / ((1u32 << 24) as f32))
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
