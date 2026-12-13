//! Bounded run-length encoding pre-pass for voxel chunk payloads.
//!
//! Chunk arrays (material IDs, fluids, temperature, pressure) are highly
//! spatially coherent, so RLE collapses uniform regions before `lz4_flex`
//! compression while strictly bounding output length during decode.

use crate::protocol::ProtocolError;

/// Encodes a slice of `u16` values into a deterministic `(run_len: u16 LE, value: u16 LE)` stream.
#[must_use]
pub fn rle_encode_u16(values: &[u16]) -> Vec<u8> {
    if values.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(values.len().min(4096));
    let mut current = values[0];
    let mut run_len: u16 = 1;

    for &value in &values[1..] {
        if value == current && run_len < u16::MAX {
            run_len += 1;
        } else {
            out.extend_from_slice(&run_len.to_le_bytes());
            out.extend_from_slice(&current.to_le_bytes());
            current = value;
            run_len = 1;
        }
    }
    out.extend_from_slice(&run_len.to_le_bytes());
    out.extend_from_slice(&current.to_le_bytes());
    out
}

/// Decodes a `u16` RLE byte stream into an exact-length vector without unbounded allocation.
///
/// Rejects zero-length runs, truncated pairs, and streams whose total decoded length
/// does not equal `expected_len`.
///
/// # Errors
/// Returns [`ProtocolError::InvalidRleStream`] on malformed, truncated, or overflowing RLE input.
pub fn rle_decode_u16(bytes: &[u8], expected_len: usize) -> Result<Vec<u16>, ProtocolError> {
    if bytes.is_empty() {
        return if expected_len == 0 {
            Ok(Vec::new())
        } else {
            Err(ProtocolError::InvalidRleStream(format!(
                "empty RLE u16 stream, expected {expected_len} elements"
            )))
        };
    }
    if !bytes.len().is_multiple_of(4) {
        return Err(ProtocolError::InvalidRleStream(format!(
            "RLE u16 stream byte length {} is not a multiple of 4",
            bytes.len()
        )));
    }

    let mut out = Vec::with_capacity(expected_len);
    for pair in bytes.as_chunks::<4>().0 {
        let run_len = usize::from(u16::from_le_bytes([pair[0], pair[1]]));
        if run_len == 0 {
            return Err(ProtocolError::InvalidRleStream(
                "RLE u16 stream contains zero-length run".to_owned(),
            ));
        }
        let next_len = out.len().saturating_add(run_len);
        if next_len > expected_len {
            return Err(ProtocolError::InvalidRleStream(format!(
                "RLE u16 decoded length exceeds expected {expected_len}"
            )));
        }
        let value = u16::from_le_bytes([pair[2], pair[3]]);
        out.resize(next_len, value);
    }

    if out.len() != expected_len {
        return Err(ProtocolError::InvalidRleStream(format!(
            "RLE u16 decoded length mismatch: expected {expected_len}, got {}",
            out.len()
        )));
    }
    Ok(out)
}

/// Encodes a slice of `u8` values into a deterministic `(run_len: u16 LE, value: u8)` stream.
#[must_use]
pub fn rle_encode_u8(values: &[u8]) -> Vec<u8> {
    if values.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(values.len().min(4096));
    let mut current = values[0];
    let mut run_len: u16 = 1;

    for &value in &values[1..] {
        if value == current && run_len < u16::MAX {
            run_len += 1;
        } else {
            out.extend_from_slice(&run_len.to_le_bytes());
            out.push(current);
            current = value;
            run_len = 1;
        }
    }
    out.extend_from_slice(&run_len.to_le_bytes());
    out.push(current);
    out
}

/// Decodes a `u8` RLE byte stream into an exact-length vector without unbounded allocation.
///
/// Rejects zero-length runs, truncated triples, and streams whose total decoded length
/// does not equal `expected_len`.
///
/// # Errors
/// Returns [`ProtocolError::InvalidRleStream`] on malformed, truncated, or overflowing RLE input.
pub fn rle_decode_u8(bytes: &[u8], expected_len: usize) -> Result<Vec<u8>, ProtocolError> {
    if bytes.is_empty() {
        return if expected_len == 0 {
            Ok(Vec::new())
        } else {
            Err(ProtocolError::InvalidRleStream(format!(
                "empty RLE u8 stream, expected {expected_len} elements"
            )))
        };
    }
    if !bytes.len().is_multiple_of(3) {
        return Err(ProtocolError::InvalidRleStream(format!(
            "RLE u8 stream byte length {} is not a multiple of 3",
            bytes.len()
        )));
    }

    let mut out = Vec::with_capacity(expected_len);
    for triple in bytes.as_chunks::<3>().0 {
        let run_len = usize::from(u16::from_le_bytes([triple[0], triple[1]]));
        if run_len == 0 {
            return Err(ProtocolError::InvalidRleStream(
                "RLE u8 stream contains zero-length run".to_owned(),
            ));
        }
        let next_len = out.len().saturating_add(run_len);
        if next_len > expected_len {
            return Err(ProtocolError::InvalidRleStream(format!(
                "RLE u8 decoded length exceeds expected {expected_len}"
            )));
        }
        out.resize(next_len, triple[2]);
    }

    if out.len() != expected_len {
        return Err(ProtocolError::InvalidRleStream(format!(
            "RLE u8 decoded length mismatch: expected {expected_len}, got {}",
            out.len()
        )));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::{rle_decode_u8, rle_decode_u16, rle_encode_u8, rle_encode_u16};

    #[test]
    fn uniform_chunk_u16_compresses_to_four_bytes() {
        let uniform = vec![42_u16; 32_768];
        let encoded = rle_encode_u16(&uniform);
        assert_eq!(encoded.len(), 4);
        let decoded = rle_decode_u16(&encoded, uniform.len()).expect("decode uniform u16");
        assert_eq!(decoded, uniform);
    }

    #[test]
    fn rejects_zero_length_and_overflow_runs() {
        // Zero run length
        assert!(rle_decode_u16(&[0, 0, 1, 0], 1).is_err());
        assert!(rle_decode_u8(&[0, 0, 1], 1).is_err());

        // Overflow run length (65535 > expected 16)
        assert!(rle_decode_u16(&[0xff, 0xff, 7, 0], 16).is_err());
        assert!(rle_decode_u8(&[0xff, 0xff, 7], 16).is_err());

        // Truncated trailing bytes
        assert!(rle_decode_u16(&[1, 0, 2], 1).is_err());
        assert!(rle_decode_u8(&[1, 0], 1).is_err());
    }

    proptest! {
        #[test]
        fn rle_u16_round_trips(values in proptest::collection::vec(any::<u16>(), 0..512)) {
            let encoded = rle_encode_u16(&values);
            let decoded = rle_decode_u16(&encoded, values.len()).expect("round-trip u16");
            prop_assert_eq!(decoded, values);
        }

        #[test]
        fn rle_u8_round_trips(values in proptest::collection::vec(any::<u8>(), 0..512)) {
            let encoded = rle_encode_u8(&values);
            let decoded = rle_decode_u8(&encoded, values.len()).expect("round-trip u8");
            prop_assert_eq!(decoded, values);
        }

        #[test]
        fn arbitrary_bytes_never_panic_rle_decoders(
            bytes in proptest::collection::vec(any::<u8>(), 0..256),
            expected_len in 0_usize..128,
        ) {
            let _ = rle_decode_u16(&bytes, expected_len);
            let _ = rle_decode_u8(&bytes, expected_len);
        }
    }
}
