//! Wire framing types and encoders for verified, resumable, compressed chunk streaming.

use bytes::{BufMut, Bytes, BytesMut};
use nexar_core::{NexarError, Result, SendStream};

use crate::stream::compress::CompressionAlg;
use crate::stream::merkle::{ContentRoot, MAX_PROOF_STEPS, MerkleProof, VERIFIED_CHUNK_BYTES};
use crate::stream::resume::{ChunkBitmap, MAX_BITMAP_BYTES};

#[path = "wire_decode.rs"]
mod decode;

pub use decode::read_stream_frame;

/// Four-byte magic prefix identifying a verified-stream frame.
pub const STREAM_MAGIC: [u8; 4] = *b"NXVS";

/// Current verified-stream wire format version.
pub const STREAM_WIRE_VERSION: u8 = 1;

/// Fixed prefix length: `magic[4] || version[1] || kind[1] || body_len[u32 LE]`.
pub const STREAM_PREFIX_LEN: usize = 10;

/// Maximum permitted wire payload bytes per chunk frame (64 KiB + 4 KiB overhead).
pub const MAX_WIRE_CHUNK_BYTES: usize = VERIFIED_CHUNK_BYTES + 4096;

/// Maximum permitted UTF-8 reason length inside [`StreamAbort`].
pub const MAX_ABORT_REASON_BYTES: usize = 512;

/// Bytes per serialized [`crate::stream::merkle::ProofStep`]: `side[1] || hash[32]`.
pub(super) const PROOF_STEP_BYTES: usize = 33;

/// Fixed header inside [`StreamResumeRequest`]: `root[32] || total_bytes[8] || alg[1] || bitmap_len[4]`.
pub(super) const RESUME_FIXED_LEN: usize = 45;

/// Fixed body length of [`StreamAccept`]: `root[32] || total_bytes[8] || chunk_size[4] || alg[1]`.
pub(super) const ACCEPT_BODY_LEN: usize = 45;

/// Fixed header inside [`ChunkFrame`]: `chunk_idx[8] || alg[1] || raw_len[4] || proof_len[1]`.
pub(super) const CHUNK_FIXED_LEN: usize = 14;

/// Maximum permitted body length of a [`ChunkFrame`].
pub const MAX_CHUNK_FRAME_BODY_BYTES: usize =
    CHUNK_FIXED_LEN + (MAX_PROOF_STEPS * PROOF_STEP_BYTES) + 4 + MAX_WIRE_CHUNK_BYTES;

pub(super) const KIND_RESUME_REQUEST: u8 = 1;
pub(super) const KIND_ACCEPT: u8 = 2;
pub(super) const KIND_CHUNK: u8 = 3;
pub(super) const KIND_COMPLETE: u8 = 4;
pub(super) const KIND_ABORT: u8 = 5;

/// Initial request sent by the receiver advertising expected root, length, compression, and bitmap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamResumeRequest {
    /// Expected content Merkle root.
    pub root: ContentRoot,
    /// Expected total byte length of the stream.
    pub total_bytes: u64,
    /// Preferred compression algorithm.
    pub requested_compression: CompressionAlg,
    /// Completion bitmap of already verified chunks.
    pub bitmap: ChunkBitmap,
}

/// Sender reply confirming content metadata, chunk size, and effective compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamAccept {
    /// Confirmed content Merkle root.
    pub root: ContentRoot,
    /// Confirmed total byte length of the stream.
    pub total_bytes: u64,
    /// Fixed chunk size in bytes (must equal [`VERIFIED_CHUNK_BYTES`]).
    pub chunk_size: u32,
    /// Selected compression algorithm for this transfer.
    pub compression: CompressionAlg,
}

/// Single chunk payload accompanied by its Merkle inclusion proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkFrame {
    /// Zero-based chunk index.
    pub chunk_idx: u64,
    /// Compression algorithm applied to `payload` (may be [`CompressionAlg::None`]).
    pub frame_alg: CompressionAlg,
    /// Expected uncompressed byte length of this chunk.
    pub raw_len: u32,
    /// Merkle inclusion proof authenticating the decompressed chunk bytes.
    pub proof: MerkleProof,
    /// Wire payload bytes (compressed or raw).
    pub payload: Bytes,
}

/// Abort notification carrying a bounded UTF-8 diagnostic reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamAbort {
    /// Bounded UTF-8 abort reason.
    pub reason: String,
}

/// Protocol frame transmitted on a verified-stream bidirectional stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamFrame {
    /// Receiver resume request.
    ResumeRequest(StreamResumeRequest),
    /// Sender accept reply.
    Accept(StreamAccept),
    /// Chunk payload with inclusion proof.
    Chunk(ChunkFrame),
    /// Receiver completion confirmation.
    Complete,
    /// Transfer abort signal.
    Abort(StreamAbort),
}

/// Encodes and writes a [`StreamFrame`] to `send`.
///
/// # Errors
///
/// Returns [`NexarError::EncodeFailed`] on length limit violations, or stream write errors.
pub async fn write_stream_frame(send: &mut dyn SendStream, frame: &StreamFrame) -> Result<()> {
    match frame {
        StreamFrame::ResumeRequest(req) => {
            let bitmap_bytes = req.bitmap.as_bytes();
            if bitmap_bytes.len() > MAX_BITMAP_BYTES {
                return Err(NexarError::EncodeFailed(format!(
                    "bitmap length {} exceeds max {MAX_BITMAP_BYTES}",
                    bitmap_bytes.len()
                )));
            }
            let bitmap_len_u32 = u32::try_from(bitmap_bytes.len())
                .map_err(|_| NexarError::EncodeFailed("bitmap length overflows u32".into()))?;
            let body_len = RESUME_FIXED_LEN
                .checked_add(bitmap_bytes.len())
                .ok_or_else(|| NexarError::EncodeFailed("resume frame length overflow".into()))?;
            let body_len_u32 = u32::try_from(body_len)
                .map_err(|_| NexarError::EncodeFailed("resume frame overflows u32".into()))?;

            let mut buf = BytesMut::with_capacity(STREAM_PREFIX_LEN + body_len);
            write_prefix(&mut buf, KIND_RESUME_REQUEST, body_len_u32);
            buf.put_slice(req.root.as_bytes());
            buf.put_u64_le(req.total_bytes);
            buf.put_u8(req.requested_compression.to_u8());
            buf.put_u32_le(bitmap_len_u32);
            buf.put_slice(bitmap_bytes);
            send.write_chunk(buf.freeze()).await
        }
        StreamFrame::Accept(accept) => {
            let body_len_u32 = u32::try_from(ACCEPT_BODY_LEN)
                .map_err(|_| NexarError::EncodeFailed("accept length overflows u32".into()))?;
            let mut buf = BytesMut::with_capacity(STREAM_PREFIX_LEN + ACCEPT_BODY_LEN);
            write_prefix(&mut buf, KIND_ACCEPT, body_len_u32);
            buf.put_slice(accept.root.as_bytes());
            buf.put_u64_le(accept.total_bytes);
            buf.put_u32_le(accept.chunk_size);
            buf.put_u8(accept.compression.to_u8());
            send.write_chunk(buf.freeze()).await
        }
        StreamFrame::Chunk(chunk) => {
            write_chunk_frame_borrowed(
                send,
                chunk.chunk_idx,
                chunk.frame_alg,
                chunk.raw_len,
                &chunk.proof,
                &chunk.payload,
            )
            .await
        }
        StreamFrame::Complete => {
            let mut buf = BytesMut::with_capacity(STREAM_PREFIX_LEN);
            write_prefix(&mut buf, KIND_COMPLETE, 0);
            send.write_chunk(buf.freeze()).await
        }
        StreamFrame::Abort(abort) => {
            let reason = truncate_utf8(&abort.reason, MAX_ABORT_REASON_BYTES);
            let reason_len_u16 = u16::try_from(reason.len())
                .map_err(|_| NexarError::EncodeFailed("abort reason overflows u16".into()))?;
            let body_len = 2usize
                .checked_add(reason.len())
                .ok_or_else(|| NexarError::EncodeFailed("abort frame length overflow".into()))?;
            let body_len_u32 = u32::try_from(body_len)
                .map_err(|_| NexarError::EncodeFailed("abort frame overflows u32".into()))?;

            let mut buf = BytesMut::with_capacity(STREAM_PREFIX_LEN + body_len);
            write_prefix(&mut buf, KIND_ABORT, body_len_u32);
            buf.put_u16_le(reason_len_u16);
            buf.put_slice(reason.as_bytes());
            send.write_chunk(buf.freeze()).await
        }
    }
}

/// Encodes and writes a chunk frame directly from a borrowed payload slice.
///
/// # Errors
///
/// Returns [`NexarError::EncodeFailed`] if `raw_len`, `proof.steps.len()`, or `payload.len()`
/// exceed protocol bounds, or stream write errors.
pub async fn write_chunk_frame_borrowed(
    send: &mut dyn SendStream,
    chunk_idx: u64,
    frame_alg: CompressionAlg,
    raw_len: u32,
    proof: &MerkleProof,
    payload: &[u8],
) -> Result<()> {
    if raw_len as usize > VERIFIED_CHUNK_BYTES {
        return Err(NexarError::EncodeFailed(format!(
            "chunk raw_len {raw_len} exceeds max {VERIFIED_CHUNK_BYTES}"
        )));
    }
    if proof.steps.len() > MAX_PROOF_STEPS {
        return Err(NexarError::EncodeFailed(format!(
            "proof step count {} exceeds max {MAX_PROOF_STEPS}",
            proof.steps.len()
        )));
    }
    if payload.len() > MAX_WIRE_CHUNK_BYTES {
        return Err(NexarError::EncodeFailed(format!(
            "chunk wire payload length {} exceeds max {MAX_WIRE_CHUNK_BYTES}",
            payload.len()
        )));
    }
    let proof_len_u8 = u8::try_from(proof.steps.len())
        .map_err(|_| NexarError::EncodeFailed("proof step count overflows u8".into()))?;
    let payload_len_u32 = u32::try_from(payload.len())
        .map_err(|_| NexarError::EncodeFailed("chunk payload length overflows u32".into()))?;
    let proof_bytes_len = proof
        .steps
        .len()
        .checked_mul(PROOF_STEP_BYTES)
        .ok_or_else(|| NexarError::EncodeFailed("proof length overflow".into()))?;
    let body_len = CHUNK_FIXED_LEN
        .checked_add(proof_bytes_len)
        .and_then(|n| n.checked_add(4))
        .and_then(|n| n.checked_add(payload.len()))
        .ok_or_else(|| NexarError::EncodeFailed("chunk frame length overflow".into()))?;
    let body_len_u32 = u32::try_from(body_len)
        .map_err(|_| NexarError::EncodeFailed("chunk frame overflows u32".into()))?;

    let mut buf = BytesMut::with_capacity(STREAM_PREFIX_LEN + body_len);
    write_prefix(&mut buf, KIND_CHUNK, body_len_u32);
    buf.put_u64_le(chunk_idx);
    buf.put_u8(frame_alg.to_u8());
    buf.put_u32_le(raw_len);
    buf.put_u8(proof_len_u8);
    for step in &proof.steps {
        buf.put_u8(step.side.to_u8());
        buf.put_slice(&step.hash);
    }
    buf.put_u32_le(payload_len_u32);
    buf.put_slice(payload);
    send.write_chunk(buf.freeze()).await
}

fn write_prefix(buf: &mut BytesMut, kind: u8, body_len: u32) {
    buf.put_slice(&STREAM_MAGIC);
    buf.put_u8(STREAM_WIRE_VERSION);
    buf.put_u8(kind);
    buf.put_u32_le(body_len);
}

fn truncate_utf8(input: &str, max_bytes: usize) -> &str {
    if input.len() <= max_bytes {
        return input;
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    input.get(..end).unwrap_or("")
}
