//! Pipelined ring allreduce for large tensors.
//!
//! When the total transfer size exceeds `PIPELINE_THRESHOLD_BYTES`, the
//! scatter-reduce and allgather phases are segmented so that reduction
//! overlaps with network I/O across pipeline stages.

use crate::client::NexarClient;
use crate::collective::helpers::{
    ChunkLayout, CollectiveTag, collective_recv, collective_send, segment_tag,
};
use crate::error::{NexarError, Result};
use crate::reduce::reduce_slice;
use crate::types::{DataType, ReduceOp};

// Note: the dispatch threshold for pipelining is defined in `allreduce.rs`
// as `LARGE_MSG_BYTES` (8 MiB). This module only contains the pipeline
// segment size used within the algorithm.

// Segment size is read from client.config().pipeline_segment_bytes at runtime.

/// The `(offset, length)`, in elements, of segment `seg` of a chunk.
///
/// The `num_segs` segments of a chunk cover it exactly, and their lengths
/// differ by at most one.
fn segment_range(
    chunk_off: usize,
    chunk_len: usize,
    seg: usize,
    num_segs: usize,
) -> (usize, usize) {
    debug_assert!(num_segs > 0, "num_segs must be > 0");
    debug_assert!(seg < num_segs, "segment index {seg} >= num_segs {num_segs}");

    let base = chunk_len / num_segs;
    let extra = chunk_len % num_segs;
    let off = chunk_off + base * seg + seg.min(extra);
    (off, base + usize::from(seg < extra))
}

/// The segments every chunk of `layout` is cut into.
///
/// It comes from the longest chunk, so all ranks agree on it in every round,
/// whichever chunks they hold. A tag has 16 bits for the segment index.
fn segment_count(layout: &ChunkLayout, elem_size: usize, segment_bytes: usize) -> usize {
    (layout.chunk_count(0) * elem_size)
        .div_ceil(segment_bytes.max(1))
        .clamp(1, usize::from(u16::MAX))
}

/// Pipelined ring allreduce.
///
/// # Safety
/// `ptr` must be valid for at least `count * dtype.size_in_bytes()` bytes.
pub(crate) async unsafe fn pipelined_ring_allreduce(
    client: &NexarClient,
    ptr: u64,
    count: usize,
    dtype: DataType,
    op: ReduceOp,
    tag: CollectiveTag,
) -> Result<()> {
    let world = client.world_size() as usize;
    let rank = client.rank() as usize;

    if world <= 1 {
        return Ok(());
    }

    let elem_size = dtype.size_in_bytes();
    let total_bytes = count * elem_size;
    let pipeline_segment_bytes = client.config().pipeline_segment_bytes;

    let data = unsafe { client.adapter().stage_for_send(ptr, total_bytes)? };
    let mut buf = data;

    let layout = ChunkLayout::new(count, world);
    let num_segs = segment_count(&layout, elem_size, pipeline_segment_bytes);

    let next = (rank + 1) % world;
    let prev = (rank + world - 1) % world;

    // Phase 1: Pipelined scatter-reduce (N-1 rounds).
    for step in 0..(world - 1) {
        let send_idx = (rank + world - step) % world;
        let send_off = layout.offsets[send_idx];
        let send_count = layout.chunk_count(send_idx);
        let send_bytes = send_count * elem_size;

        let recv_idx = (rank + world - step - 1) % world;
        let recv_off = layout.offsets[recv_idx];
        let recv_count = layout.chunk_count(recv_idx);
        let recv_bytes = recv_count * elem_size;

        if num_segs <= 1 {
            // No benefit from pipelining for this chunk.
            let send_byte_off = send_off * elem_size;
            let send_data = buf[send_byte_off..send_byte_off + send_bytes].to_vec();
            let step_tag = segment_tag(tag, step, 0);

            let (_, received) = tokio::try_join!(
                collective_send(client, next as u32, &send_data, "allreduce", step_tag),
                collective_recv(client, prev as u32, "allreduce", step_tag),
            )?;

            if received.len() != recv_bytes {
                return Err(NexarError::BufferSizeMismatch {
                    expected: recv_bytes,
                    actual: received.len(),
                });
            }
            let recv_byte_off = recv_off * elem_size;
            let dst_slice = &mut buf[recv_byte_off..recv_byte_off + recv_bytes];
            reduce_slice(dst_slice, &received, recv_count, dtype, op)?;
            continue;
        }

        // --- Pipelined path ---

        // Prime: send+recv segment 0.
        let (s0_off, s0_len) = segment_range(send_off, send_count, 0, num_segs);
        let s0_byte_off = s0_off * elem_size;
        let s0_byte_len = s0_len * elem_size;
        let send_data_0 = buf[s0_byte_off..s0_byte_off + s0_byte_len].to_vec();
        let tag_0 = segment_tag(tag, step, 0);

        let (_, mut prev_received) = tokio::try_join!(
            collective_send(client, next as u32, &send_data_0, "allreduce", tag_0),
            collective_recv(client, prev as u32, "allreduce", tag_0),
        )?;

        // Pipeline loop: reduce seg[k-1] while sending/receiving seg[k].
        for seg in 1..num_segs {
            // Reduce previous segment.
            let (pr_off, pr_len) = segment_range(recv_off, recv_count, seg - 1, num_segs);
            let pr_byte_off = pr_off * elem_size;
            let pr_byte_len = pr_len * elem_size;

            if prev_received.len() != pr_byte_len {
                return Err(NexarError::BufferSizeMismatch {
                    expected: pr_byte_len,
                    actual: prev_received.len(),
                });
            }
            reduce_slice(
                &mut buf[pr_byte_off..pr_byte_off + pr_byte_len],
                &prev_received,
                pr_len,
                dtype,
                op,
            )?;

            // Send+recv current segment.
            let (sk_off, sk_len) = segment_range(send_off, send_count, seg, num_segs);
            let sk_byte_off = sk_off * elem_size;
            let sk_byte_len = sk_len * elem_size;
            let send_data_k = buf[sk_byte_off..sk_byte_off + sk_byte_len].to_vec();
            let tag_k = segment_tag(tag, step, seg);

            let (_, r) = tokio::try_join!(
                collective_send(client, next as u32, &send_data_k, "allreduce", tag_k,),
                collective_recv(client, prev as u32, "allreduce", tag_k),
            )?;
            prev_received = r;
        }

        // Drain: reduce final segment.
        let (fr_off, fr_len) = segment_range(recv_off, recv_count, num_segs - 1, num_segs);
        let fr_byte_off = fr_off * elem_size;
        let fr_byte_len = fr_len * elem_size;

        if prev_received.len() != fr_byte_len {
            return Err(NexarError::BufferSizeMismatch {
                expected: fr_byte_len,
                actual: prev_received.len(),
            });
        }
        reduce_slice(
            &mut buf[fr_byte_off..fr_byte_off + fr_byte_len],
            &prev_received,
            fr_len,
            dtype,
            op,
        )?;
    }

    // Phase 2: Pipelined allgather (N-1 rounds).
    for step in 0..(world - 1) {
        let send_idx = (rank + world + 1 - step) % world;
        let send_off = layout.offsets[send_idx];
        let send_count_s = layout.chunk_count(send_idx);
        let send_bytes = send_count_s * elem_size;

        let recv_idx = (rank + world - step) % world;
        let recv_off = layout.offsets[recv_idx];
        let recv_count_r = layout.chunk_count(recv_idx);
        let recv_bytes = recv_count_r * elem_size;

        if num_segs <= 1 {
            let send_byte_off = send_off * elem_size;
            let send_data = buf[send_byte_off..send_byte_off + send_bytes].to_vec();
            let step_tag = segment_tag(tag, world - 1 + step, 0);

            let (_, received) = tokio::try_join!(
                collective_send(client, next as u32, &send_data, "allreduce", step_tag),
                collective_recv(client, prev as u32, "allreduce", step_tag),
            )?;

            if received.len() != recv_bytes {
                return Err(NexarError::BufferSizeMismatch {
                    expected: recv_bytes,
                    actual: received.len(),
                });
            }
            let recv_byte_off = recv_off * elem_size;
            buf[recv_byte_off..recv_byte_off + recv_bytes].copy_from_slice(&received);
            continue;
        }

        // Pipelined allgather: send/recv segment by segment, copy on arrival.
        for seg in 0..num_segs {
            let (sk_off, sk_len) = segment_range(send_off, send_count_s, seg, num_segs);
            let sk_byte_off = sk_off * elem_size;
            let sk_byte_len = sk_len * elem_size;
            let send_data = buf[sk_byte_off..sk_byte_off + sk_byte_len].to_vec();
            let tag_k = segment_tag(tag, world - 1 + step, seg);

            let (_, received) = tokio::try_join!(
                collective_send(client, next as u32, &send_data, "allreduce", tag_k),
                collective_recv(client, prev as u32, "allreduce", tag_k),
            )?;

            let (rk_off, rk_len) = segment_range(recv_off, recv_count_r, seg, num_segs);
            let rk_byte_off = rk_off * elem_size;
            let rk_byte_len = rk_len * elem_size;

            if received.len() != rk_byte_len {
                return Err(NexarError::BufferSizeMismatch {
                    expected: rk_byte_len,
                    actual: received.len(),
                });
            }
            buf[rk_byte_off..rk_byte_off + rk_byte_len].copy_from_slice(&received);
        }
    }

    unsafe { client.adapter().receive_to_device(&buf, ptr)? };

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_cover_a_chunk_exactly() {
        for chunk_len in [0, 1, 7, 25, 1000] {
            for num_segs in [1, 2, 3, 7, 40] {
                let mut next = 100;
                for seg in 0..num_segs {
                    let (off, len) = segment_range(100, chunk_len, seg, num_segs);
                    assert_eq!(off, next, "{chunk_len} in {num_segs}, segment {seg}");
                    next += len;
                }
                assert_eq!(next, 100 + chunk_len, "{chunk_len} in {num_segs}");
            }
        }
    }
}
