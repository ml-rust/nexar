//! Wire frame decoding helpers with strict pre-allocation length bounds.

use bytes::Bytes;
use nexar_core::{NexarError, RecvStream, Result};

use crate::stream::compress::CompressionAlg;
use crate::stream::merkle::{
    ContentRoot, MAX_PROOF_STEPS, MerkleProof, ProofSide, ProofStep, VERIFIED_CHUNK_BYTES,
    total_chunks_for,
};
use crate::stream::resume::{ChunkBitmap, MAX_BITMAP_BYTES, expected_bitmap_len};
use crate::stream::wire::{
    ACCEPT_BODY_LEN, CHUNK_FIXED_LEN, ChunkFrame, KIND_ABORT, KIND_ACCEPT, KIND_CHUNK,
    KIND_COMPLETE, KIND_RESUME_REQUEST, MAX_ABORT_REASON_BYTES, MAX_CHUNK_FRAME_BODY_BYTES,
    MAX_WIRE_CHUNK_BYTES, PROOF_STEP_BYTES, RESUME_FIXED_LEN, STREAM_MAGIC, STREAM_PREFIX_LEN,
    STREAM_WIRE_VERSION, StreamAbort, StreamAccept, StreamFrame, StreamResumeRequest,
};

/// Reads and strictly checks one [`StreamFrame`] from `recv`.
///
/// Enforces length bounds on bitmaps, proof step counts, uncompressed lengths, wire payloads,
/// and abort reasons before allocating variable-sized buffers.
///
/// # Errors
///
/// Returns [`NexarError::DecodeFailed`] on malformed frames or limit violations, or stream
/// read errors.
pub async fn read_stream_frame(recv: &mut dyn RecvStream) -> Result<StreamFrame> {
    let prefix = recv.read_exact(STREAM_PREFIX_LEN).await?;
    let (magic, rest) = split_array::<4>(&prefix, "stream_magic")?;
    if magic != STREAM_MAGIC {
        return Err(NexarError::DecodeFailed(
            "invalid verified-stream magic; expected NXVS".into(),
        ));
    }
    let ([version], rest) = split_array::<1>(rest, "stream_version")?;
    if version != STREAM_WIRE_VERSION {
        return Err(NexarError::DecodeFailed(format!(
            "unsupported verified-stream version {version}; expected {STREAM_WIRE_VERSION}"
        )));
    }
    let ([kind], rest) = split_array::<1>(rest, "frame_kind")?;
    let (body_len_bytes, rest) = split_array::<4>(rest, "body_len")?;
    if !rest.is_empty() {
        return Err(NexarError::DecodeFailed(
            "unexpected trailing bytes in stream prefix".into(),
        ));
    }
    let body_len = usize::try_from(u32::from_le_bytes(body_len_bytes))
        .map_err(|_| NexarError::DecodeFailed("frame body_len overflows usize".into()))?;

    match kind {
        KIND_RESUME_REQUEST => read_resume_request(recv, body_len).await,
        KIND_ACCEPT => read_accept(recv, body_len).await,
        KIND_CHUNK => read_chunk(recv, body_len).await,
        KIND_COMPLETE => {
            if body_len != 0 {
                return Err(NexarError::DecodeFailed(format!(
                    "StreamComplete must have zero body length, got {body_len}"
                )));
            }
            Ok(StreamFrame::Complete)
        }
        KIND_ABORT => read_abort(recv, body_len).await,
        other => Err(NexarError::DecodeFailed(format!(
            "unknown verified-stream frame kind {other}"
        ))),
    }
}

async fn read_resume_request(recv: &mut dyn RecvStream, body_len: usize) -> Result<StreamFrame> {
    let max_body = RESUME_FIXED_LEN.saturating_add(MAX_BITMAP_BYTES);
    if body_len < RESUME_FIXED_LEN || body_len > max_body {
        return Err(NexarError::DecodeFailed(format!(
            "StreamResumeRequest body_len {body_len} outside {RESUME_FIXED_LEN}..={max_body}"
        )));
    }
    let hdr = recv.read_exact(RESUME_FIXED_LEN).await?;
    let (root_bytes, rest) = split_array::<32>(&hdr, "resume_root")?;
    let (total_bytes_arr, rest) = split_array::<8>(rest, "resume_total_bytes")?;
    let ([alg_byte], rest) = split_array::<1>(rest, "resume_alg")?;
    let (bm_len_arr, rest) = split_array::<4>(rest, "resume_bitmap_len")?;
    if !rest.is_empty() {
        return Err(NexarError::DecodeFailed(
            "unexpected trailing bytes in resume header".into(),
        ));
    }

    let total_bytes = u64::from_le_bytes(total_bytes_arr);
    let requested_compression = CompressionAlg::from_u8(alg_byte)
        .ok_or_else(|| NexarError::DecodeFailed(format!("unknown compression alg {alg_byte}")))?;
    let bitmap_len = usize::try_from(u32::from_le_bytes(bm_len_arr))
        .map_err(|_| NexarError::DecodeFailed("bitmap_len overflows usize".into()))?;
    if bitmap_len > MAX_BITMAP_BYTES {
        return Err(NexarError::DecodeFailed(format!(
            "bitmap_len {bitmap_len} exceeds max {MAX_BITMAP_BYTES}"
        )));
    }
    let expected_body = RESUME_FIXED_LEN
        .checked_add(bitmap_len)
        .ok_or_else(|| NexarError::DecodeFailed("resume body length overflow".into()))?;
    if body_len != expected_body {
        return Err(NexarError::DecodeFailed(format!(
            "StreamResumeRequest body_len {body_len} != expected {expected_body}"
        )));
    }
    let expected_bm = expected_bitmap_len(total_chunks_for(total_bytes))?;
    if bitmap_len != expected_bm {
        return Err(NexarError::DecodeFailed(format!(
            "bitmap_len {bitmap_len} != expected {expected_bm} for {total_bytes} bytes"
        )));
    }

    let bm_bytes = recv.read_exact(bitmap_len).await?.to_vec();
    let bitmap = ChunkBitmap::from_wire(total_bytes, bm_bytes)?;
    Ok(StreamFrame::ResumeRequest(StreamResumeRequest {
        root: ContentRoot(root_bytes),
        total_bytes,
        requested_compression,
        bitmap,
    }))
}

async fn read_accept(recv: &mut dyn RecvStream, body_len: usize) -> Result<StreamFrame> {
    if body_len != ACCEPT_BODY_LEN {
        return Err(NexarError::DecodeFailed(format!(
            "StreamAccept body_len {body_len} != expected {ACCEPT_BODY_LEN}"
        )));
    }
    let raw = recv.read_exact(ACCEPT_BODY_LEN).await?;
    let (root_bytes, rest) = split_array::<32>(&raw, "accept_root")?;
    let (total_bytes_arr, rest) = split_array::<8>(rest, "accept_total_bytes")?;
    let (chunk_size_arr, rest) = split_array::<4>(rest, "accept_chunk_size")?;
    let ([alg_byte], rest) = split_array::<1>(rest, "accept_alg")?;
    if !rest.is_empty() {
        return Err(NexarError::DecodeFailed(
            "unexpected trailing bytes in accept frame".into(),
        ));
    }
    let compression = CompressionAlg::from_u8(alg_byte)
        .ok_or_else(|| NexarError::DecodeFailed(format!("unknown compression alg {alg_byte}")))?;
    Ok(StreamFrame::Accept(StreamAccept {
        root: ContentRoot(root_bytes),
        total_bytes: u64::from_le_bytes(total_bytes_arr),
        chunk_size: u32::from_le_bytes(chunk_size_arr),
        compression,
    }))
}

async fn read_chunk(recv: &mut dyn RecvStream, body_len: usize) -> Result<StreamFrame> {
    let min_body = CHUNK_FIXED_LEN + 4;
    if body_len < min_body || body_len > MAX_CHUNK_FRAME_BODY_BYTES {
        return Err(NexarError::DecodeFailed(format!(
            "ChunkFrame body_len {body_len} outside {min_body}..={MAX_CHUNK_FRAME_BODY_BYTES}"
        )));
    }
    let hdr = recv.read_exact(CHUNK_FIXED_LEN).await?;
    let (idx_arr, rest) = split_array::<8>(&hdr, "chunk_idx")?;
    let ([alg_byte], rest) = split_array::<1>(rest, "frame_alg")?;
    let (raw_len_arr, rest) = split_array::<4>(rest, "raw_len")?;
    let ([proof_len_u8], rest) = split_array::<1>(rest, "proof_len")?;
    if !rest.is_empty() {
        return Err(NexarError::DecodeFailed(
            "unexpected trailing bytes in chunk header".into(),
        ));
    }

    let chunk_idx = u64::from_le_bytes(idx_arr);
    let frame_alg = CompressionAlg::from_u8(alg_byte)
        .ok_or_else(|| NexarError::DecodeFailed(format!("unknown compression alg {alg_byte}")))?;
    let raw_len = u32::from_le_bytes(raw_len_arr);
    if raw_len as usize > VERIFIED_CHUNK_BYTES {
        return Err(NexarError::DecodeFailed(format!(
            "chunk raw_len {raw_len} exceeds max {VERIFIED_CHUNK_BYTES}"
        )));
    }
    let proof_len = usize::from(proof_len_u8);
    if proof_len > MAX_PROOF_STEPS {
        return Err(NexarError::DecodeFailed(format!(
            "chunk proof_len {proof_len} exceeds max {MAX_PROOF_STEPS}"
        )));
    }
    let proof_bytes_len = proof_len
        .checked_mul(PROOF_STEP_BYTES)
        .ok_or_else(|| NexarError::DecodeFailed("proof length overflow".into()))?;
    let proof_plus_hdr = CHUNK_FIXED_LEN
        .checked_add(proof_bytes_len)
        .and_then(|n| n.checked_add(4))
        .ok_or_else(|| NexarError::DecodeFailed("chunk header length overflow".into()))?;
    if body_len < proof_plus_hdr {
        return Err(NexarError::DecodeFailed(
            "ChunkFrame body_len shorter than proof + payload_len".into(),
        ));
    }

    let proof_and_len = recv.read_exact(proof_bytes_len + 4).await?;
    let (mut proof_slice, len_slice) = proof_and_len
        .split_at_checked(proof_bytes_len)
        .ok_or_else(|| NexarError::DecodeFailed("truncated chunk proof bytes".into()))?;
    let mut steps = Vec::with_capacity(proof_len);
    for _ in 0..proof_len {
        let ([side_byte], next) = split_array::<1>(proof_slice, "proof_side")?;
        let side = ProofSide::from_u8(side_byte)
            .ok_or_else(|| NexarError::DecodeFailed(format!("invalid proof side {side_byte}")))?;
        let (hash, next) = split_array::<32>(next, "proof_hash")?;
        steps.push(ProofStep { side, hash });
        proof_slice = next;
    }

    let (payload_len_arr, tail) = split_array::<4>(len_slice, "payload_len")?;
    if !tail.is_empty() {
        return Err(NexarError::DecodeFailed(
            "unexpected trailing bytes after payload_len".into(),
        ));
    }
    let payload_len = usize::try_from(u32::from_le_bytes(payload_len_arr))
        .map_err(|_| NexarError::DecodeFailed("payload_len overflows usize".into()))?;
    if payload_len > MAX_WIRE_CHUNK_BYTES {
        return Err(NexarError::DecodeFailed(format!(
            "chunk wire payload_len {payload_len} exceeds max {MAX_WIRE_CHUNK_BYTES}"
        )));
    }
    let expected_body = proof_plus_hdr
        .checked_add(payload_len)
        .ok_or_else(|| NexarError::DecodeFailed("chunk body_len overflow".into()))?;
    if body_len != expected_body {
        return Err(NexarError::DecodeFailed(format!(
            "ChunkFrame body_len {body_len} != expected {expected_body}"
        )));
    }
    let payload = if payload_len == 0 {
        Bytes::new()
    } else {
        recv.read_exact(payload_len).await?
    };

    Ok(StreamFrame::Chunk(ChunkFrame {
        chunk_idx,
        frame_alg,
        raw_len,
        proof: MerkleProof { steps },
        payload,
    }))
}

async fn read_abort(recv: &mut dyn RecvStream, body_len: usize) -> Result<StreamFrame> {
    let max_body = 2 + MAX_ABORT_REASON_BYTES;
    if body_len < 2 || body_len > max_body {
        return Err(NexarError::DecodeFailed(format!(
            "StreamAbort body_len {body_len} outside 2..={max_body}"
        )));
    }
    let raw = recv.read_exact(body_len).await?;
    let (len_arr, reason_bytes) = split_array::<2>(&raw, "abort_reason_len")?;
    let reason_len = usize::from(u16::from_le_bytes(len_arr));
    if reason_len > MAX_ABORT_REASON_BYTES || reason_bytes.len() != reason_len {
        return Err(NexarError::DecodeFailed(format!(
            "StreamAbort reason_len {reason_len} mismatch with body bytes {}",
            reason_bytes.len()
        )));
    }
    let reason = String::from_utf8(reason_bytes.to_vec())
        .map_err(|_| NexarError::DecodeFailed("StreamAbort reason is not valid UTF-8".into()))?;
    Ok(StreamFrame::Abort(StreamAbort { reason }))
}

fn split_array<'a, const N: usize>(input: &'a [u8], field: &str) -> Result<([u8; N], &'a [u8])> {
    let (head, tail) = input
        .split_at_checked(N)
        .ok_or_else(|| NexarError::DecodeFailed(format!("truncated bytes reading {field}")))?;
    let arr: [u8; N] = head
        .try_into()
        .map_err(|_| NexarError::DecodeFailed(format!("invalid length reading {field}")))?;
    Ok((arr, tail))
}
