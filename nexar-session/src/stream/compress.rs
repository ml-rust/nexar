//! Pure-Rust per-chunk compression and bounded decompression for verified streaming.

use nexar_core::{CompressionFlags, NexarError, Result};

use crate::stream::merkle::VERIFIED_CHUNK_BYTES;

/// Maximum accepted Zstandard window size in bytes (128 KiB).
///
/// `ruzstd 0.9.1`'s `FrameCompressor::new(CompressionLevel::Fastest)` hardcodes a
/// 128 KiB matcher window (`MatchGeneratorDriver::new` is crate-private). Capping
/// the decoder window at 128 KiB accepts all frames produced here while blocking
/// the 128 MiB default window DoS vector by 1024x.
#[cfg(feature = "compress-zstd")]
const MAX_ZSTD_WINDOW_BYTES: u64 = 128 * 1024;

/// Per-chunk wire compression algorithm.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CompressionAlg {
    /// Raw uncompressed payload.
    #[default]
    None = 0,
    /// Pure-Rust LZ4 block compression (`compress-lz4` feature).
    Lz4 = 1,
    /// Pure-Rust Zstandard compression (`compress-zstd` feature).
    Zstd = 2,
}

impl CompressionAlg {
    /// Encodes this algorithm as its wire byte.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        self as u8
    }

    /// Decodes a wire byte into a [`CompressionAlg`].
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::None),
            1 => Some(Self::Lz4),
            2 => Some(Self::Zstd),
            _ => None,
        }
    }

    /// Maps this algorithm to its [`CompressionFlags`] capability bit.
    #[must_use]
    pub const fn to_flag(self) -> u16 {
        match self {
            Self::None => CompressionFlags::NONE,
            Self::Lz4 => CompressionFlags::LZ4,
            Self::Zstd => CompressionFlags::ZSTD,
        }
    }

    /// Returns `true` if support for this algorithm is compiled into this build.
    #[must_use]
    pub const fn is_compiled(self) -> bool {
        match self {
            Self::None => true,
            Self::Lz4 => cfg!(feature = "compress-lz4"),
            Self::Zstd => cfg!(feature = "compress-zstd"),
        }
    }
}

/// Resolves `requested` against the peer-negotiated [`CompressionFlags`] mask.
///
/// Falls back to [`CompressionAlg::None`] if the algorithm is uncompiled or absent
/// from `negotiated_mask`.
#[must_use]
pub const fn negotiate_compression(
    requested: CompressionAlg,
    negotiated_mask: u16,
) -> CompressionAlg {
    if requested.is_compiled() && (negotiated_mask & requested.to_flag()) != 0 {
        requested
    } else {
        CompressionAlg::None
    }
}

/// Compresses `raw` into the reused `out_buf` and returns the effective wire algorithm.
///
/// Returns [`CompressionAlg::None`] (with `raw` copied into `out_buf`) whenever compression
/// is disabled, input is empty, or compressed output is not strictly smaller than `raw`.
///
/// # Errors
///
/// Returns [`NexarError::FrameTooLarge`] if `raw.len() > VERIFIED_CHUNK_BYTES`,
/// [`NexarError::Unsupported`] if `alg` is not compiled in, or
/// [`NexarError::EncodeFailed`] on encoder error.
pub fn compress_chunk(
    alg: CompressionAlg,
    raw: &[u8],
    out_buf: &mut Vec<u8>,
) -> Result<CompressionAlg> {
    if raw.len() > VERIFIED_CHUNK_BYTES {
        return Err(NexarError::FrameTooLarge {
            len: raw.len() as u64,
            max: VERIFIED_CHUNK_BYTES as u64,
        });
    }
    if raw.is_empty() {
        out_buf.clear();
        return Ok(CompressionAlg::None);
    }
    match alg {
        CompressionAlg::None => {
            out_buf.clear();
            out_buf.extend_from_slice(raw);
            Ok(CompressionAlg::None)
        }
        CompressionAlg::Lz4 => compress_lz4(raw, out_buf),
        CompressionAlg::Zstd => compress_zstd(raw, out_buf),
    }
}

/// Decompresses `payload` into the reused `out_buf`, enforcing `expected_raw_len`.
///
/// Rejects `expected_raw_len > VERIFIED_CHUNK_BYTES` before allocating and rejects any
/// output whose byte length differs from `expected_raw_len`.
///
/// # Errors
///
/// Returns [`NexarError::DecodeFailed`] on oversized `expected_raw_len`, corrupted input,
/// zip-bomb expansion, or length mismatch, and [`NexarError::Unsupported`] if `alg` is
/// not compiled in.
pub fn decompress_chunk(
    alg: CompressionAlg,
    payload: &[u8],
    expected_raw_len: usize,
    out_buf: &mut Vec<u8>,
) -> Result<()> {
    if expected_raw_len > VERIFIED_CHUNK_BYTES {
        return Err(NexarError::DecodeFailed(format!(
            "expected raw chunk length {expected_raw_len} exceeds max {VERIFIED_CHUNK_BYTES}"
        )));
    }
    match alg {
        CompressionAlg::None => {
            if payload.len() != expected_raw_len {
                return Err(NexarError::DecodeFailed(format!(
                    "raw payload length {} does not match expected {expected_raw_len}",
                    payload.len()
                )));
            }
            out_buf.clear();
            out_buf.extend_from_slice(payload);
            Ok(())
        }
        CompressionAlg::Lz4 => decompress_lz4(payload, expected_raw_len, out_buf),
        CompressionAlg::Zstd => decompress_zstd(payload, expected_raw_len, out_buf),
    }
}

#[cfg(feature = "compress-lz4")]
fn compress_lz4(raw: &[u8], out_buf: &mut Vec<u8>) -> Result<CompressionAlg> {
    let max_len = lz4_flex::block::get_maximum_output_size(raw.len());
    out_buf.resize(max_len, 0);
    let written = lz4_flex::block::compress_into(raw, out_buf.as_mut_slice())
        .map_err(|err| NexarError::EncodeFailed(format!("lz4 compress failed: {err}")))?;
    out_buf.truncate(written);
    if out_buf.len() >= raw.len() {
        out_buf.clear();
        out_buf.extend_from_slice(raw);
        return Ok(CompressionAlg::None);
    }
    Ok(CompressionAlg::Lz4)
}

#[cfg(not(feature = "compress-lz4"))]
fn compress_lz4(_raw: &[u8], _out_buf: &mut Vec<u8>) -> Result<CompressionAlg> {
    Err(NexarError::Unsupported {
        feature: "compress-lz4",
    })
}

#[cfg(feature = "compress-lz4")]
fn decompress_lz4(payload: &[u8], expected_raw_len: usize, out_buf: &mut Vec<u8>) -> Result<()> {
    out_buf.resize(expected_raw_len, 0);
    let written = match lz4_flex::block::decompress_into(payload, out_buf.as_mut_slice()) {
        Ok(n) => n,
        Err(err) => {
            out_buf.clear();
            return Err(NexarError::DecodeFailed(format!(
                "lz4 decompress failed: {err}"
            )));
        }
    };
    if written != expected_raw_len {
        out_buf.clear();
        return Err(NexarError::DecodeFailed(format!(
            "lz4 decompressed length {written} does not match expected {expected_raw_len}"
        )));
    }
    out_buf.truncate(written);
    Ok(())
}

#[cfg(not(feature = "compress-lz4"))]
fn decompress_lz4(_payload: &[u8], _expected_raw_len: usize, _out_buf: &mut Vec<u8>) -> Result<()> {
    Err(NexarError::Unsupported {
        feature: "compress-lz4",
    })
}

#[cfg(feature = "compress-zstd")]
fn compress_zstd(raw: &[u8], out_buf: &mut Vec<u8>) -> Result<CompressionAlg> {
    out_buf.clear();
    // Only CompressionLevel::Fastest is implemented in ruzstd 0.9.1.
    let mut compressor =
        ruzstd::encoding::FrameCompressor::new(ruzstd::encoding::CompressionLevel::Fastest);
    compressor.set_source(raw);
    compressor.set_drain(&mut *out_buf);
    compressor.compress();
    if out_buf.len() >= raw.len() {
        out_buf.clear();
        out_buf.extend_from_slice(raw);
        return Ok(CompressionAlg::None);
    }
    Ok(CompressionAlg::Zstd)
}

#[cfg(not(feature = "compress-zstd"))]
fn compress_zstd(_raw: &[u8], _out_buf: &mut Vec<u8>) -> Result<CompressionAlg> {
    Err(NexarError::Unsupported {
        feature: "compress-zstd",
    })
}

#[cfg(feature = "compress-zstd")]
fn decompress_zstd(payload: &[u8], expected_raw_len: usize, out_buf: &mut Vec<u8>) -> Result<()> {
    use std::io::Read as _;

    let mut decoder = ruzstd::decoding::StreamingDecoder::new_with_max_window_size(
        payload,
        MAX_ZSTD_WINDOW_BYTES,
    )
    .map_err(|err| NexarError::DecodeFailed(format!("zstd header decode failed: {err}")))?;
    let limit = (expected_raw_len as u64).saturating_add(1);
    out_buf.clear();
    if let Err(err) = (&mut decoder).take(limit).read_to_end(out_buf) {
        out_buf.clear();
        return Err(NexarError::DecodeFailed(format!(
            "zstd decompress failed: {err}"
        )));
    }
    if out_buf.len() != expected_raw_len {
        let actual = out_buf.len();
        out_buf.clear();
        return Err(NexarError::DecodeFailed(format!(
            "zstd decompressed length {actual} does not match expected {expected_raw_len}"
        )));
    }
    let remaining = decoder.into_inner();
    if !remaining.is_empty() {
        out_buf.clear();
        return Err(NexarError::DecodeFailed(format!(
            "zstd frame has {} trailing bytes",
            remaining.len()
        )));
    }
    Ok(())
}

#[cfg(not(feature = "compress-zstd"))]
fn decompress_zstd(
    _payload: &[u8],
    _expected_raw_len: usize,
    _out_buf: &mut Vec<u8>,
) -> Result<()> {
    Err(NexarError::Unsupported {
        feature: "compress-zstd",
    })
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    use super::*;

    #[test]
    fn none_roundtrip_and_negotiation_fallback() {
        assert_eq!(
            negotiate_compression(CompressionAlg::None, CompressionFlags::NONE),
            CompressionAlg::None
        );
        assert_eq!(
            negotiate_compression(CompressionAlg::Lz4, CompressionFlags::NONE),
            CompressionAlg::None
        );
        assert_eq!(
            negotiate_compression(CompressionAlg::Zstd, CompressionFlags::NONE),
            CompressionAlg::None
        );

        let raw = b"nexar-stream-test-payload";
        let mut comp = Vec::new();
        let mut decomp = Vec::new();
        let used = compress_chunk(CompressionAlg::None, raw, &mut comp).unwrap();
        assert_eq!(used, CompressionAlg::None);
        decompress_chunk(used, &comp, raw.len(), &mut decomp).unwrap();
        assert_eq!(decomp, raw);

        let oversized = decompress_chunk(
            CompressionAlg::None,
            &[],
            VERIFIED_CHUNK_BYTES + 1,
            &mut decomp,
        );
        assert!(matches!(oversized, Err(NexarError::DecodeFailed(_))));
    }

    #[cfg(feature = "compress-lz4")]
    #[test]
    fn lz4_roundtrip_and_incompressible_fallback() {
        let compressible = vec![0x42u8; VERIFIED_CHUNK_BYTES];
        let mut comp = Vec::new();
        let mut decomp = Vec::new();
        let used = compress_chunk(CompressionAlg::Lz4, &compressible, &mut comp).unwrap();
        assert_eq!(used, CompressionAlg::Lz4);
        assert!(comp.len() < compressible.len());
        decompress_chunk(used, &comp, compressible.len(), &mut decomp).unwrap();
        assert_eq!(decomp, compressible);

        // Wrong expected length must fail.
        assert!(matches!(
            decompress_chunk(used, &comp, compressible.len() - 1, &mut decomp),
            Err(NexarError::DecodeFailed(_))
        ));

        // Pseudo-random incompressible bytes fall back to None.
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let random: Vec<u8> = (0..4096)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        let used_r = compress_chunk(CompressionAlg::Lz4, &random, &mut comp).unwrap();
        assert_eq!(used_r, CompressionAlg::None);
        assert_eq!(comp, random);
    }

    #[cfg(feature = "compress-zstd")]
    #[test]
    fn zstd_roundtrip_and_bomb_rejection() {
        let compressible = vec![0x24u8; VERIFIED_CHUNK_BYTES];
        let mut comp = Vec::new();
        let mut decomp = Vec::new();
        let used = compress_chunk(CompressionAlg::Zstd, &compressible, &mut comp).unwrap();
        assert_eq!(used, CompressionAlg::Zstd);
        assert!(comp.len() < compressible.len());
        decompress_chunk(used, &comp, compressible.len(), &mut decomp).unwrap();
        assert_eq!(decomp, compressible);

        // Claim smaller raw length than compressed stream actually produces.
        let bomb = decompress_chunk(used, &comp, 1024, &mut decomp);
        assert!(matches!(bomb, Err(NexarError::DecodeFailed(_))));
    }
}
