//! Compatibility shims bridging pre-SI `cosmos-core` / `cosmos-voxel` APIs.
//!
//! All helpers in this module map one-to-one onto the canonical SI `Voxel`,
//! `MaterialDef`, `SimSalt` / `chunk_rng`, and `ChunkData::latent_heat_j` APIs
//! defined in specs 03 and 04 so integration after upstream core/voxel PRs land
//! is confined to this single file.

use cosmos_core::coord::ChunkCoord;
use cosmos_core::material::{MaterialDef, MaterialRegistry, Phase};
use cosmos_core::voxel::{MaterialId, Voxel};

/// Standard atmospheric pressure in pascals (1 atm).
pub const STANDARD_PRESSURE_PA: f32 = 101_325.0;

/// Maximum temperature encodable in a `Voxel` (K).
///
/// Matches the `u16` fixed-point ceiling (`u16::MAX / 16.0` once SI fixed-point
/// encoding lands, and stays safely within raw `u16` before then).
pub const MAX_ENCODABLE_TEMPERATURE_K: f32 = 4095.9375;

/// Maximum pressure encodable in a `Voxel` (Pa).
pub const MAX_ENCODABLE_PRESSURE_PA: f32 = 1_048_560.0;

/// Compile-time salt domains for deterministic chunk-seeded RNG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum SimSalt {
    /// Thermal radial buoyancy convection sampling.
    Convection = 0x434F_4E56_4543_5401,
}

impl SimSalt {
    /// Returns the stable `u64` salt discriminator for this simulation domain.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self as u64
    }
}

/// Deterministic PCG-XSL-RR-128/64 PRNG seeded by `(world_seed, coord, tick, salt)`.
///
/// Mirrors `Pcg64` semantics until `cosmos_core::sim::chunk_rng` is available.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkRng {
    state: u128,
    inc: u128,
}

impl ChunkRng {
    const MULTIPLIER: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

    /// Constructs a seeded generator from the canonical `(world_seed, coord, tick, salt)` tuple.
    #[must_use]
    pub fn seeded_from(world_seed: u64, coord: ChunkCoord, tick: u64, salt: u64) -> Self {
        let lo = splitmix64(
            world_seed
                ^ (u64::from(coord.x as u32) << 32)
                ^ u64::from(coord.y as u32)
                ^ salt.rotate_left(17),
        );
        let hi = splitmix64(
            tick ^ (u64::from(coord.z as u32) << 32)
                ^ world_seed.rotate_right(23)
                ^ salt.rotate_right(31),
        );
        let stream_lo = splitmix64(salt ^ u64::from(coord.x as u32).wrapping_mul(0x9E37_79B9));
        let stream_hi = splitmix64(
            u64::from(coord.y as u32) ^ (u64::from(coord.z as u32) << 32) ^ 0xBF58_476D_1CE4_E5B9,
        );

        let seed = (u128::from(hi) << 64) | u128::from(lo);
        let inc = (((u128::from(stream_hi) << 64) | u128::from(stream_lo)) << 1) | 1;

        let mut rng = Self { state: 0, inc };
        let _ = rng.next_u64();
        rng.state = rng.state.wrapping_add(seed);
        let _ = rng.next_u64();
        rng
    }

    /// Generates the next uniform `u64`.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(Self::MULTIPLIER)
            .wrapping_add(self.inc);
        let xored = ((self.state >> 64) ^ self.state) as u64;
        let rot = (self.state >> 122) as u32;
        xored.rotate_right(rot)
    }

    /// Generates a uniform `f32` in `[0.0, 1.0)`.
    pub fn next_f32(&mut self) -> f32 {
        // Use the top 24 bits for exact IEEE-754 single-precision mantissa spacing.
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Returns a deterministic RNG seeded by `(world_seed, coord, tick, salt)`.
#[must_use]
pub fn chunk_rng(world_seed: u64, coord: ChunkCoord, tick: u64, salt: SimSalt) -> ChunkRng {
    ChunkRng::seeded_from(world_seed, coord, tick, salt.as_u64())
}

/// Reads voxel temperature in kelvin.
#[must_use]
pub fn voxel_temperature_k(voxel: &Voxel) -> f32 {
    f32::from(voxel.temperature)
}

/// Writes voxel temperature in kelvin, clamping to the encodable fixed-point range.
pub fn set_voxel_temperature_k(voxel: &mut Voxel, kelvin: f32) {
    let clamped = kelvin.clamp(0.0, MAX_ENCODABLE_TEMPERATURE_K);
    voxel.temperature = clamped.round() as u16;
}

/// Reads voxel pressure in pascals.
///
/// Current pre-#15 `Voxel::pressure` stores `round(Pa / 16.0)` when scaled or
/// raw `u16` in legacy tests; we decode using the spec 03 `16 Pa/unit` scale
/// (`Pa = raw * 16.0`) and encode symmetrically (`round(Pa / 16.0)`).
#[must_use]
pub fn voxel_pressure_pa(voxel: &Voxel) -> f32 {
    f32::from(voxel.pressure) * 16.0
}

/// Writes voxel pressure in pascals using the spec 03 `16 Pa/unit` encoding.
pub fn set_voxel_pressure_pa(voxel: &mut Voxel, pascals: f32) {
    let scaled = (pascals.clamp(0.0, MAX_ENCODABLE_PRESSURE_PA) / 16.0).round();
    voxel.pressure = scaled.clamp(0.0, f32::from(u16::MAX)) as u16;
}

/// Reads the mobile fluid/gas material ID (`u16`).
#[must_use]
pub fn voxel_fluid_type(voxel: &Voxel) -> MaterialId {
    MaterialId::from(voxel.fluid_type)
}

/// Writes the mobile fluid/gas material ID (widened to `MaterialId` in #15).
pub fn set_voxel_fluid_type(voxel: &mut Voxel, material: MaterialId) {
    voxel.fluid_type = u8::try_from(material).unwrap_or(u8::MAX);
}

/// Resolves Stefan-Boltzmann emissivity (`0.0..=1.0`) for a material.
///
/// Replaced by `def.emissivity` once #15 lands.
#[must_use]
pub fn material_emissivity(def: &MaterialDef) -> f32 {
    if def.density <= 0.0 {
        return 0.0;
    }
    if def.phase_at_293k == Phase::Gas {
        return 0.0;
    }
    // Physical fallback: dielectrics have high thermal emissivity (~0.90),
    // bare metals lower (~0.15–0.35) depending on metallic factor.
    (0.92 - 0.72 * def.optical.metallic.clamp(0.0, 1.0)).clamp(0.05, 0.98)
}

/// Resolves molar mass (`kg/mol`) for a material.
///
/// Replaced by `def.molar_mass` once #15 lands.
#[must_use]
pub fn material_molar_mass(def: &MaterialDef, id: MaterialId, materials: &MaterialRegistry) -> f32 {
    let _ = def;
    match materials.name_of(id).unwrap_or_default() {
        "water" | "ice" | "snow" => 0.018_015_28,
        "air" => 0.028_97,
        "oxygen" => 0.031_999,
        "carbon_dioxide" => 0.044_01,
        "iron" | "iron_ore" | "steel" => 0.055_845,
        "copper" | "copper_ore" => 0.063_546,
        "stone" | "sand" | "glass" => 0.060_08,
        _ => 0.028_97,
    }
}

/// Resolves latent heat of vaporisation (`J/kg`).
#[must_use]
pub const fn material_latent_heat_vaporisation(def: &MaterialDef) -> f32 {
    def.latent_heat_vaporization
}
