//! Sign-biased 3D Morton ordering for deterministic spatial traversal.

use cosmos_core::coord::{CHUNK_SIZE, ChunkCoord, LocalPos, WorldPos};

/// Computes a sign-biased 96-bit 3D Morton key for a [`ChunkCoord`].
///
/// Adding `0x8000_0000` (via XOR with `i32::MIN as u32`) maps `i32::MIN..=i32::MAX`
/// monotonically into `0..=u32::MAX` before bit-interleaving, preserving spatial
/// locality across negative and positive coordinates.
#[must_use]
pub const fn chunk_morton_key(coord: ChunkCoord) -> u128 {
    let x = coord.x.cast_unsigned() ^ i32::MIN.cast_unsigned();
    let y = coord.y.cast_unsigned() ^ i32::MIN.cast_unsigned();
    let z = coord.z.cast_unsigned() ^ i32::MIN.cast_unsigned();
    interleave_u32_3(x, y, z)
}

/// Encodes a [`LocalPos`] (`0..32` per axis) into a 15-bit 3D Morton index.
#[must_use]
pub const fn local_morton_encode(local: LocalPos) -> u16 {
    let x = expand_5_bits(local.x);
    let y = expand_5_bits(local.y);
    let z = expand_5_bits(local.z);
    x | (y << 1) | (z << 2)
}

/// Decodes a 15-bit 3D Morton index (`0..32_768`) into a [`LocalPos`].
///
/// # Panics
///
/// Panics if `code >= 32_768`.
#[must_use]
pub fn local_morton_decode(code: u16) -> LocalPos {
    debug_assert!(
        usize::from(code) < CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE,
        "local Morton code out of chunk bounds"
    );
    let x = compact_5_bits(code);
    let y = compact_5_bits(code >> 1);
    let z = compact_5_bits(code >> 2);
    LocalPos::new(x, y, z)
}

/// Computes a total, bijective, sign-biased 3D Morton sort key for a [`WorldPos`].
#[must_use]
pub fn world_morton_key(pos: WorldPos) -> (u128, u16) {
    let (chunk, local) = pos.to_chunk_and_local();
    (chunk_morton_key(chunk), local_morton_encode(local))
}

const fn interleave_u32_3(x: u32, y: u32, z: u32) -> u128 {
    expand_32_bits(x) | (expand_32_bits(y) << 1) | (expand_32_bits(z) << 2)
}

const fn expand_32_bits(v: u32) -> u128 {
    let mut out = 0u128;
    let mut bit = 0u32;
    while bit < 32 {
        let shifted = ((v as u128) >> bit) & 1;
        out |= shifted << (bit * 3);
        bit += 1;
    }
    out
}

const fn expand_5_bits(v: u8) -> u16 {
    let b = (v & 0x1F) as u16;
    let b0 = b & 1;
    let b1 = (b >> 1) & 1;
    let b2 = (b >> 2) & 1;
    let b3 = (b >> 3) & 1;
    let b4 = (b >> 4) & 1;
    b0 | (b1 << 3) | (b2 << 6) | (b3 << 9) | (b4 << 12)
}

#[allow(clippy::cast_possible_truncation)]
const fn compact_5_bits(code: u16) -> u8 {
    let b0 = code & 1;
    let b1 = (code >> 3) & 1;
    let b2 = (code >> 6) & 1;
    let b3 = (code >> 9) & 1;
    let b4 = (code >> 12) & 1;
    (b0 | (b1 << 1) | (b2 << 2) | (b3 << 3) | (b4 << 4)) as u8
}

#[cfg(test)]
mod tests {
    use cosmos_core::coord::{CHUNK_VOLUME, ChunkCoord, LocalPos, WorldPos};

    use super::{chunk_morton_key, local_morton_decode, local_morton_encode, world_morton_key};

    #[test]
    fn local_morton_bijection_covers_chunk_volume() {
        for code in 0..CHUNK_VOLUME {
            let code_u16 = u16::try_from(code).expect("fits u16");
            let local = local_morton_decode(code_u16);
            assert_eq!(local_morton_encode(local), code_u16);
        }
        let pos = LocalPos::new(13, 27, 5);
        assert_eq!(local_morton_decode(local_morton_encode(pos)), pos);
    }

    #[test]
    fn chunk_morton_is_sign_biased_monotonic() {
        let neg = chunk_morton_key(ChunkCoord { x: -1, y: 0, z: 0 });
        let zero = chunk_morton_key(ChunkCoord { x: 0, y: 0, z: 0 });
        let pos = chunk_morton_key(ChunkCoord { x: 1, y: 0, z: 0 });
        assert!(neg < zero);
        assert!(zero < pos);

        let a = world_morton_key(WorldPos {
            x: -33,
            y: -1,
            z: 0,
        });
        let b = world_morton_key(WorldPos {
            x: -32,
            y: -1,
            z: 0,
        });
        assert_ne!(a, b);
    }
}
