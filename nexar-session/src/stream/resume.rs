//! Chunk completion bitmap for offset-based and sparse verified-stream resume.

use nexar_core::{NexarError, Result};

use crate::stream::merkle::{VERIFIED_CHUNK_BYTES, total_chunks_for};

/// Maximum permitted encoded bitmap size in bytes (1 MiB, covering 512 GiB at 64 KiB chunks).
pub const MAX_BITMAP_BYTES: usize = 1024 * 1024;

/// Computes the exact byte length required to encode `total_chunks` completion bits.
///
/// # Errors
///
/// Returns [`NexarError::ResourceLimitExceeded`] if the required length exceeds
/// [`MAX_BITMAP_BYTES`].
pub fn expected_bitmap_len(total_chunks: u64) -> Result<usize> {
    let bytes_u64 = total_chunks.div_ceil(8);
    if bytes_u64 > MAX_BITMAP_BYTES as u64 {
        return Err(NexarError::ResourceLimitExceeded {
            limit: "chunk_bitmap_bytes",
            max: MAX_BITMAP_BYTES as u64,
            actual: bytes_u64,
        });
    }
    usize::try_from(bytes_u64).map_err(|_| NexarError::ResourceLimitExceeded {
        limit: "chunk_bitmap_bytes",
        max: MAX_BITMAP_BYTES as u64,
        actual: bytes_u64,
    })
}

/// Bitset tracking which 64 KiB chunks have passed Merkle verification and persistence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkBitmap {
    total_bytes: u64,
    total_chunks: u64,
    bytes: Vec<u8>,
    verified_count: u64,
}

impl ChunkBitmap {
    /// Creates an empty bitmap covering `total_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::ResourceLimitExceeded`] if the encoded bitmap exceeds
    /// [`MAX_BITMAP_BYTES`].
    pub fn new(total_bytes: u64) -> Result<Self> {
        let total_chunks = total_chunks_for(total_bytes);
        let len = expected_bitmap_len(total_chunks)?;
        Ok(Self {
            total_bytes,
            total_chunks,
            bytes: vec![0u8; len],
            verified_count: 0,
        })
    }

    /// Creates a bitmap with contiguous chunks `0..(offset_bytes / 65_536)` marked verified.
    ///
    /// Partial trailing chunks are left unset so the receiver fetches and checks them.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `offset_bytes > total_bytes`, or
    /// [`NexarError::ResourceLimitExceeded`] if the encoded bitmap exceeds [`MAX_BITMAP_BYTES`].
    pub fn from_offset(total_bytes: u64, offset_bytes: u64) -> Result<Self> {
        if offset_bytes > total_bytes {
            return Err(NexarError::InvalidConfig(format!(
                "resume offset {offset_bytes} exceeds total_bytes {total_bytes}"
            )));
        }
        let mut bitmap = Self::new(total_bytes)?;
        let complete_chunks = offset_bytes / (VERIFIED_CHUNK_BYTES as u64);
        let capped = complete_chunks.min(bitmap.total_chunks);
        let full_bytes = usize::try_from(capped / 8).unwrap_or(bitmap.bytes.len());
        if let Some(prefix) = bitmap.bytes.get_mut(..full_bytes) {
            prefix.fill(0xFF);
        }
        let rem_bits = capped % 8;
        if rem_bits > 0
            && let Some(slot) = bitmap.bytes.get_mut(full_bytes)
        {
            *slot = (1u8 << rem_bits) - 1;
        }
        bitmap.verified_count = capped;
        Ok(bitmap)
    }

    /// Decodes a wire bitmap for `total_bytes`, rejecting wrong lengths and non-zero unused bits.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::ResourceLimitExceeded`] if the expected size exceeds
    /// [`MAX_BITMAP_BYTES`], or [`NexarError::DecodeFailed`] on length mismatch or
    /// non-zero trailing unused bits.
    pub fn from_wire(total_bytes: u64, bytes: Vec<u8>) -> Result<Self> {
        let total_chunks = total_chunks_for(total_bytes);
        let expected_len = expected_bitmap_len(total_chunks)?;
        if bytes.len() != expected_len {
            return Err(NexarError::DecodeFailed(format!(
                "chunk bitmap length {} does not match expected {expected_len}",
                bytes.len()
            )));
        }
        let rem = total_chunks % 8;
        if rem != 0
            && let Some(&last) = bytes.last()
        {
            let unused_mask = !((1u8 << rem) - 1);
            if (last & unused_mask) != 0 {
                return Err(NexarError::DecodeFailed(
                    "chunk bitmap has non-zero trailing unused bits".into(),
                ));
            }
        }
        let verified_count = bytes.iter().map(|b| u64::from(b.count_ones())).sum();
        Ok(Self {
            total_bytes,
            total_chunks,
            bytes,
            verified_count,
        })
    }

    /// Returns the raw little-endian packed bitmap bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns `true` if chunk `idx` is within range and marked verified.
    #[must_use]
    pub fn is_set(&self, idx: u64) -> bool {
        if idx >= self.total_chunks {
            return false;
        }
        let Ok(byte_idx) = usize::try_from(idx / 8) else {
            return false;
        };
        let mask = 1u8 << (idx % 8);
        self.bytes.get(byte_idx).is_some_and(|b| (b & mask) != 0)
    }

    /// Marks chunk `idx` as verified.
    ///
    /// Returns `true` if the bit transitioned from unset to set, or `false` if already set
    /// or out of range.
    pub fn mark_verified(&mut self, idx: u64) -> bool {
        if idx >= self.total_chunks {
            return false;
        }
        let Ok(byte_idx) = usize::try_from(idx / 8) else {
            return false;
        };
        let mask = 1u8 << (idx % 8);
        let Some(slot) = self.bytes.get_mut(byte_idx) else {
            return false;
        };
        if (*slot & mask) != 0 {
            return false;
        }
        *slot |= mask;
        self.verified_count = self.verified_count.saturating_add(1);
        true
    }

    /// Returns `true` if every chunk in the stream is marked verified.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.verified_count == self.total_chunks
    }

    /// Returns the number of chunks marked verified.
    #[must_use]
    pub const fn verified_count(&self) -> u64 {
        self.verified_count
    }

    /// Returns the number of chunks not yet marked verified.
    #[must_use]
    pub const fn missing_count(&self) -> u64 {
        self.total_chunks.saturating_sub(self.verified_count)
    }

    /// Returns the total number of chunks tracked by this bitmap.
    #[must_use]
    pub const fn total_chunks(&self) -> u64 {
        self.total_chunks
    }

    /// Returns the total byte length of the stream tracked by this bitmap.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }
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
    fn offset_resume_marks_only_full_chunks() {
        let total = (VERIFIED_CHUNK_BYTES as u64) * 10 + 500;
        let offset = (VERIFIED_CHUNK_BYTES as u64) * 3 + 999;
        let bm = ChunkBitmap::from_offset(total, offset).unwrap();
        assert_eq!(bm.total_chunks(), 11);
        assert_eq!(bm.verified_count(), 3);
        assert_eq!(bm.missing_count(), 8);
        assert!(bm.is_set(0));
        assert!(bm.is_set(2));
        assert!(!bm.is_set(3));
        assert!(!bm.is_complete());
        assert!(ChunkBitmap::from_offset(total, total + 1).is_err());
    }

    #[test]
    fn wire_rejects_wrong_length_and_trailing_bits() {
        let total = (VERIFIED_CHUNK_BYTES as u64) * 10;
        assert!(ChunkBitmap::from_wire(total, vec![0]).is_err());
        assert!(ChunkBitmap::from_wire(total, vec![0, 0, 0]).is_err());
        // 10 chunks -> top 6 bits of byte 1 must be zero.
        assert!(ChunkBitmap::from_wire(total, vec![0, 0b0000_0100]).is_err());
        let ok = ChunkBitmap::from_wire(total, vec![0b0000_0101, 0b0000_0010]).unwrap();
        assert_eq!(ok.verified_count(), 3);
        assert!(ok.is_set(0));
        assert!(ok.is_set(2));
        assert!(ok.is_set(9));
        assert!(!ok.is_set(1));
    }

    #[test]
    fn mark_verified_tracks_completion_and_bounds() {
        let mut bm = ChunkBitmap::new(0).unwrap();
        assert_eq!(bm.total_chunks(), 1);
        assert!(!bm.is_complete());
        assert!(!bm.mark_verified(1));
        assert!(bm.mark_verified(0));
        assert!(!bm.mark_verified(0));
        assert!(bm.is_complete());
        assert_eq!(bm.missing_count(), 0);
    }

    #[test]
    fn huge_total_bytes_exceeding_max_bitmap_is_rejected() {
        let over_limit = (MAX_BITMAP_BYTES as u64) * 8 * (VERIFIED_CHUNK_BYTES as u64) + 1;
        assert!(matches!(
            ChunkBitmap::new(over_limit),
            Err(NexarError::ResourceLimitExceeded { .. })
        ));
    }
}
