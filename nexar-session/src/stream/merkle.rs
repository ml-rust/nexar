//! Domain-separated BLAKE3 Merkle tree and inclusion proofs for 64 KiB verified chunks.

use std::fmt;

use cyphr_core::ct_eq;
use cyphr_primitives::blake3_bao::{BAO_CHUNK_LEN, Blake3Hasher};
use nexar_core::{NexarError, Result};

use crate::stream::io::ChunkSource;
use crate::stream::resume::expected_bitmap_len;

/// Fixed chunk size in bytes for verified streaming (64 KiB).
pub const VERIFIED_CHUNK_BYTES: usize = BAO_CHUNK_LEN;

/// Maximum permitted number of sibling steps in a [`MerkleProof`].
pub const MAX_PROOF_STEPS: usize = 64;

const LEAF_DOMAIN: &[u8] = b"nexar-bao-v1-leaf";
const NODE_DOMAIN: &[u8] = b"nexar-bao-v1-node";
const ROOT_DOMAIN: &[u8] = b"nexar-bao-v1-root";

/// 32-byte BLAKE3 Merkle root authenticating stream length and all chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContentRoot(pub [u8; 32]);

impl ContentRoot {
    /// Returns the raw 32-byte root digest.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Display for ContentRoot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in &self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// Position of a sibling hash relative to the running accumulator in a [`MerkleProof`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProofSide {
    /// Sibling hash is concatenated on the left of the current node.
    Left = 0,
    /// Sibling hash is concatenated on the right of the current node.
    Right = 1,
}

impl ProofSide {
    /// Encodes this side as its wire byte.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        self as u8
    }

    /// Decodes a wire byte into a [`ProofSide`].
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Left),
            1 => Some(Self::Right),
            _ => None,
        }
    }
}

/// Single sibling hash step in a [`MerkleProof`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProofStep {
    /// Relative position of `hash` when hashing with the current node.
    pub side: ProofSide,
    /// 32-byte sibling digest.
    pub hash: [u8; 32],
}

/// Inclusion proof authenticating one 64 KiB chunk against a [`ContentRoot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MerkleProof {
    /// Ordered sibling steps from leaf level to root.
    pub steps: Vec<ProofStep>,
}

/// Returns the number of leaf chunks required for `total_bytes`.
///
/// Empty content (`0` bytes) yields `1` empty leaf chunk.
#[must_use]
pub const fn total_chunks_for(total_bytes: u64) -> u64 {
    if total_bytes == 0 {
        1
    } else {
        total_bytes.div_ceil(VERIFIED_CHUNK_BYTES as u64)
    }
}

/// Returns the exact expected byte length of `chunk_idx` for a stream of `total_bytes`.
///
/// # Errors
///
/// Returns [`NexarError::IntegrityMismatch`] if `chunk_idx >= total_chunks_for(total_bytes)`.
pub fn expected_chunk_len(total_bytes: u64, chunk_idx: u64) -> Result<usize> {
    let total_chunks = total_chunks_for(total_bytes);
    if chunk_idx >= total_chunks {
        return Err(NexarError::IntegrityMismatch {
            chunk_index: chunk_idx,
        });
    }
    if total_bytes == 0 {
        return Ok(0);
    }
    let start = chunk_idx.saturating_mul(VERIFIED_CHUNK_BYTES as u64);
    let remaining = total_bytes.saturating_sub(start);
    let len = remaining.min(VERIFIED_CHUNK_BYTES as u64);
    usize::try_from(len).map_err(|_| NexarError::IntegrityMismatch {
        chunk_index: chunk_idx,
    })
}

/// Computes the domain-separated BLAKE3 leaf digest for a chunk.
#[must_use]
pub fn hash_leaf(chunk_idx: u64, chunk_data: &[u8]) -> [u8; 32] {
    let mut hasher = Blake3Hasher::new();
    hasher.update(LEAF_DOMAIN);
    hasher.update(&chunk_idx.to_le_bytes());
    let chunk_len = u32::try_from(chunk_data.len()).unwrap_or(u32::MAX);
    hasher.update(&chunk_len.to_le_bytes());
    hasher.update(chunk_data);
    hasher.finalize()
}

/// Computes the domain-separated BLAKE3 parent node digest.
#[must_use]
pub fn hash_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut hasher = Blake3Hasher::new();
    hasher.update(NODE_DOMAIN);
    hasher.update(left);
    hasher.update(right);
    hasher.finalize()
}

/// Computes the domain-separated BLAKE3 [`ContentRoot`] committing total byte length.
#[must_use]
pub fn hash_root(total_bytes: u64, top: &[u8; 32]) -> ContentRoot {
    let mut hasher = Blake3Hasher::new();
    hasher.update(ROOT_DOMAIN);
    hasher.update(&total_bytes.to_le_bytes());
    hasher.update(top);
    ContentRoot(hasher.finalize())
}

/// Binary BLAKE3 Merkle tree over 64 KiB stream chunks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MerkleTree {
    total_bytes: u64,
    total_chunks: u64,
    levels: Vec<Vec<[u8; 32]>>,
    root: ContentRoot,
}

impl MerkleTree {
    /// Builds a [`MerkleTree`] from precomputed chunk leaf hashes.
    ///
    /// Lone trailing nodes at odd levels promote unchanged to the next level.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `leaves.len()` does not match
    /// [`total_chunks_for`].
    pub fn from_chunk_hashes(total_bytes: u64, leaves: Vec<[u8; 32]>) -> Result<Self> {
        let total_chunks = total_chunks_for(total_bytes);
        let actual_chunks = u64::try_from(leaves.len()).unwrap_or(u64::MAX);
        if actual_chunks != total_chunks {
            return Err(NexarError::InvalidConfig(format!(
                "leaf count {actual_chunks} does not match expected {total_chunks} for {total_bytes} bytes"
            )));
        }

        let mut levels = vec![leaves];
        while let Some(current) = levels.last() {
            if current.len() <= 1 {
                break;
            }
            let mut next = Vec::with_capacity(current.len().div_ceil(2));
            for pair in current.chunks(2) {
                match pair {
                    [left, right] => next.push(hash_node(left, right)),
                    [only] => next.push(*only),
                    _ => {}
                }
            }
            levels.push(next);
        }

        let top = levels
            .last()
            .and_then(|level| level.first().copied())
            .ok_or_else(|| NexarError::InvalidConfig("merkle tree has no top node".into()))?;
        let root = hash_root(total_bytes, &top);

        Ok(Self {
            total_bytes,
            total_chunks,
            levels,
            root,
        })
    }

    /// Streams chunks from `source` using one reused 64 KiB buffer and builds the tree.
    ///
    /// # Errors
    ///
    /// Returns source read errors, or [`NexarError::IntegrityMismatch`] if a read chunk
    /// length does not match [`expected_chunk_len`].
    pub async fn build_from_source(source: &mut dyn ChunkSource) -> Result<Self> {
        let (total_bytes, leaves) = hash_source_leaves(source).await?;
        Self::from_chunk_hashes(total_bytes, leaves)
    }

    /// Returns the authenticated [`ContentRoot`].
    #[must_use]
    pub const fn root(&self) -> ContentRoot {
        self.root
    }

    /// Returns the total byte length committed by this tree.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Returns the number of leaf chunks in this tree.
    #[must_use]
    pub const fn total_chunks(&self) -> u64 {
        self.total_chunks
    }

    /// Produces the [`MerkleProof`] for `chunk_idx`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::IntegrityMismatch`] if `chunk_idx >= self.total_chunks()`.
    pub fn proof_for_chunk(&self, chunk_idx: u64) -> Result<MerkleProof> {
        if chunk_idx >= self.total_chunks {
            return Err(NexarError::IntegrityMismatch {
                chunk_index: chunk_idx,
            });
        }
        let mut idx = usize::try_from(chunk_idx).map_err(|_| NexarError::IntegrityMismatch {
            chunk_index: chunk_idx,
        })?;
        let mut steps = Vec::with_capacity(self.levels.len());

        for level in &self.levels {
            if level.len() <= 1 {
                break;
            }
            if idx.is_multiple_of(2) {
                if let Some(right) = idx.checked_add(1).and_then(|pos| level.get(pos)) {
                    steps.push(ProofStep {
                        side: ProofSide::Right,
                        hash: *right,
                    });
                }
            } else if let Some(left) = idx.checked_sub(1).and_then(|pos| level.get(pos)) {
                steps.push(ProofStep {
                    side: ProofSide::Left,
                    hash: *left,
                });
            }
            idx /= 2;
        }

        Ok(MerkleProof { steps })
    }
}

pub(crate) async fn hash_source_leaves(
    source: &mut dyn ChunkSource,
) -> Result<(u64, Vec<[u8; 32]>)> {
    let total_bytes = source.total_bytes();
    let total_chunks = total_chunks_for(total_bytes);
    let _ = expected_bitmap_len(total_chunks)?;
    let capacity =
        usize::try_from(total_chunks).map_err(|_| NexarError::ResourceLimitExceeded {
            limit: "merkle_chunks",
            max: usize::MAX as u64,
            actual: total_chunks,
        })?;
    let mut leaves = Vec::new();
    leaves
        .try_reserve_exact(capacity)
        .map_err(|_| NexarError::ResourceLimitExceeded {
            limit: "merkle_leaves",
            max: capacity as u64,
            actual: total_chunks,
        })?;
    let mut buf = Vec::with_capacity(VERIFIED_CHUNK_BYTES);
    for chunk_idx in 0..total_chunks {
        source.read_chunk_into(chunk_idx, &mut buf).await?;
        let expected = expected_chunk_len(total_bytes, chunk_idx)?;
        if buf.len() != expected {
            return Err(NexarError::IntegrityMismatch {
                chunk_index: chunk_idx,
            });
        }
        leaves.push(hash_leaf(chunk_idx, &buf));
    }
    Ok((total_bytes, leaves))
}

/// Checks `chunk_data` and `proof` against `root` and `total_bytes` in constant time.
///
/// Rejects out-of-range indices, wrong chunk lengths, oversized proofs, wrong sibling
/// directions, missing or extra steps, and any digest mismatch.
///
/// # Errors
///
/// Returns [`NexarError::IntegrityMismatch`] on any check failure.
pub fn verify_chunk(
    root: ContentRoot,
    total_bytes: u64,
    chunk_idx: u64,
    chunk_data: &[u8],
    proof: &MerkleProof,
) -> Result<()> {
    let total_chunks = total_chunks_for(total_bytes);
    if chunk_idx >= total_chunks {
        return Err(NexarError::IntegrityMismatch {
            chunk_index: chunk_idx,
        });
    }
    let expected_len = expected_chunk_len(total_bytes, chunk_idx)?;
    if chunk_data.len() != expected_len {
        return Err(NexarError::IntegrityMismatch {
            chunk_index: chunk_idx,
        });
    }
    if proof.steps.len() > MAX_PROOF_STEPS {
        return Err(NexarError::IntegrityMismatch {
            chunk_index: chunk_idx,
        });
    }

    let mut level_len = total_chunks;
    let mut idx = chunk_idx;
    let mut step_iter = proof.steps.iter();
    let mut acc = hash_leaf(chunk_idx, chunk_data);

    while level_len > 1 {
        let expected_side = if idx.is_multiple_of(2) {
            if idx.saturating_add(1) < level_len {
                Some(ProofSide::Right)
            } else {
                None
            }
        } else {
            Some(ProofSide::Left)
        };
        if let Some(side) = expected_side {
            let Some(step) = step_iter.next() else {
                return Err(NexarError::IntegrityMismatch {
                    chunk_index: chunk_idx,
                });
            };
            if step.side != side {
                return Err(NexarError::IntegrityMismatch {
                    chunk_index: chunk_idx,
                });
            }
            acc = match side {
                ProofSide::Left => hash_node(&step.hash, &acc),
                ProofSide::Right => hash_node(&acc, &step.hash),
            };
        }
        level_len = level_len.div_ceil(2);
        idx /= 2;
    }

    if step_iter.next().is_some() {
        return Err(NexarError::IntegrityMismatch {
            chunk_index: chunk_idx,
        });
    }

    let computed = hash_root(total_bytes, &acc);
    if ct_eq(computed.as_bytes(), root.as_bytes()) {
        Ok(())
    } else {
        Err(NexarError::IntegrityMismatch {
            chunk_index: chunk_idx,
        })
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
    use crate::stream::io::SliceChunkSource;
    use bytes::Bytes;

    #[test]
    fn empty_stream_uses_single_empty_leaf() {
        assert_eq!(total_chunks_for(0), 1);
        assert_eq!(expected_chunk_len(0, 0).unwrap(), 0);
        assert!(expected_chunk_len(0, 1).is_err());

        let tree = MerkleTree::from_chunk_hashes(0, vec![hash_leaf(0, &[])]).unwrap();
        let proof = tree.proof_for_chunk(0).unwrap();
        assert!(proof.steps.is_empty());
        verify_chunk(tree.root(), 0, 0, &[], &proof).unwrap();
        assert!(verify_chunk(tree.root(), 1, 0, &[], &proof).is_err());
    }

    #[tokio::test]
    async fn tree_verifies_odd_chunk_count_and_rejects_bad_proofs() {
        let len = VERIFIED_CHUNK_BYTES * 4 + 17;
        let data: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(31) % 251) as u8).collect();
        let mut src = SliceChunkSource::new(Bytes::from(data.clone()));
        let tree = MerkleTree::build_from_source(&mut src).await.unwrap();
        assert_eq!(tree.total_chunks(), 5);
        assert_eq!(tree.total_bytes(), len as u64);

        for idx in 0..5u64 {
            let start = (idx as usize) * VERIFIED_CHUNK_BYTES;
            let end = (start + VERIFIED_CHUNK_BYTES).min(len);
            let chunk = &data[start..end];
            let proof = tree.proof_for_chunk(idx).unwrap();
            verify_chunk(tree.root(), len as u64, idx, chunk, &proof).unwrap();
        }

        // Flip proof side on chunk 0.
        let mut swapped = tree.proof_for_chunk(0).unwrap();
        swapped.steps[0].side = ProofSide::Left;
        let err = verify_chunk(
            tree.root(),
            len as u64,
            0,
            &data[..VERIFIED_CHUNK_BYTES],
            &swapped,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            NexarError::IntegrityMismatch { chunk_index: 0 }
        ));

        // Extra trailing step must fail.
        let mut extra = tree.proof_for_chunk(4).unwrap();
        extra.steps.push(ProofStep {
            side: ProofSide::Left,
            hash: [0xAB; 32],
        });
        assert!(matches!(
            verify_chunk(
                tree.root(),
                len as u64,
                4,
                &data[4 * VERIFIED_CHUNK_BYTES..],
                &extra
            ),
            Err(NexarError::IntegrityMismatch { chunk_index: 4 })
        ));

        // Total bytes mismatch must fail.
        let p4 = tree.proof_for_chunk(4).unwrap();
        assert!(matches!(
            verify_chunk(
                tree.root(),
                (len + 1) as u64,
                4,
                &data[4 * VERIFIED_CHUNK_BYTES..],
                &p4
            ),
            Err(NexarError::IntegrityMismatch { chunk_index: 4 })
        ));
    }

    #[test]
    fn root_display_is_64_lowercase_hex_chars() {
        let root = ContentRoot([0x0a; 32]);
        let s = root.to_string();
        assert_eq!(s.len(), 64);
        assert!(s.chars().all(|c| c == '0' || c == 'a'));
    }
}
