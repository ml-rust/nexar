//! Compressed allreduce via allgather-then-reduce.
//!
//! Each rank compresses its data (with error feedback into `residual`),
//! broadcasts the compressed representation to all peers, then locally
//! decompresses and reduces all contributions. This avoids the
//! accumulation-of-sums problem that a naive ring approach would have
//! with compression.
//!
//! # Identical results
//!
//! Floating-point sums depend on their order, so every rank reduces the
//! contributions in rank order. All ranks end with the same bits, and model
//! replicas stay in step.
//!
//! # Memory complexity
//!
//! A rank holds every compressed contribution, one dense accumulator and one
//! dense buffer: `O(world * compressed_size + tensor_size)`.

use crate::client::NexarClient;
use crate::collective::helpers::{CollectiveTag, collective_recv, collective_send, step_tag};
use crate::compression::{CompressedTensor, Compressor};
use crate::error::{NexarError, Result};
use crate::reduce::reduce_slice;
use crate::types::{DataType, Rank, ReduceOp};

/// Check that `chunk` is a well-formed contribution of `count` elements, and
/// that `op` can reduce what it leaves out.
fn check_chunk(chunk: &CompressedTensor, op: ReduceOp, rank: Rank) -> Result<()> {
    let failed = |reason: String| NexarError::CollectiveFailed {
        operation: "allreduce_compressed",
        rank,
        reason,
    };
    let count = chunk.original_count;
    let k = chunk.k();
    let bytes = 4 + k * (4 + chunk.dtype.size_in_bytes());
    if chunk.data.len() != bytes {
        return Err(failed(format!(
            "a contribution of {k} elements takes {bytes} bytes, got {}",
            chunk.data.len()
        )));
    }
    if let Some(index) = chunk
        .decode_indices()
        .iter()
        .find(|&&i| i as usize >= count)
    {
        return Err(failed(format!(
            "a contribution names element {index} of a tensor of {count}"
        )));
    }
    if op != ReduceOp::Sum && k < count {
        return Err(failed(format!(
            "{op:?} needs every element and the compressor kept {k} of {count}. \
             Only Sum can leave elements out"
        )));
    }
    Ok(())
}

/// Compressed allreduce via allgather-then-reduce.
///
/// # Safety
/// - `ptr` must be valid for at least `count * dtype.size_in_bytes()` bytes.
/// - `residual` must be valid for at least `count * dtype.size_in_bytes()` bytes.
// The raw-pointer allreduce arguments, plus the compressor, its residual, and the tag.
#[allow(clippy::too_many_arguments)]
pub async unsafe fn ring_allreduce_compressed(
    client: &NexarClient,
    ptr: u64,
    count: usize,
    dtype: DataType,
    op: ReduceOp,
    compressor: &dyn Compressor,
    residual: &mut [u8],
    tag: CollectiveTag,
) -> Result<()> {
    let world = client.world_size() as usize;

    if world <= 1 {
        return Ok(());
    }

    let elem_size = dtype.size_in_bytes();
    let total_bytes = count * elem_size;

    // Memory guard: worst-case the algorithm holds world × total_bytes
    // for compressed chunks plus world × total_bytes for decompression.
    let max_bytes = client.config().compressed_allreduce_max_bytes;
    if max_bytes > 0 {
        let estimated = world.saturating_mul(total_bytes).saturating_mul(2);
        if estimated > max_bytes {
            return Err(NexarError::CollectiveFailed {
                operation: "allreduce_compressed",
                rank: client.rank(),
                reason: format!(
                    "estimated memory {estimated} bytes ({world} ranks × {total_bytes} bytes × 2) \
                     exceeds compressed_allreduce_max_bytes limit ({max_bytes} bytes). \
                     Use uncompressed ring allreduce or nexar-nccl's hierarchical allreduce instead, \
                     or raise the limit via NEXAR_COMPRESSED_ALLREDUCE_MAX_BYTES"
                ),
            });
        }
    }

    let data = unsafe { client.adapter().stage_for_send(ptr, total_bytes)? };

    // Compress local data with error feedback.
    let my_rank = client.rank() as usize;
    let mut chunks: Vec<Option<CompressedTensor>> = (0..world).map(|_| None).collect();
    let mine = compressor.compress(&data, count, dtype, residual);
    check_chunk(&mine, op, client.rank())?;
    chunks[my_rank] = Some(mine);

    // Forward the contributions around the ring: N-1 steps. Each step sends
    // the one the last step brought in.
    let next = ((my_rank + 1) % world) as Rank;
    let prev = ((my_rank + world - 1) % world) as Rank;
    for step in 0..(world - 1) {
        let round_tag = step_tag(tag, step);
        let outgoing = chunks[(my_rank + world - step) % world]
            .as_ref()
            .map_or(&[][..], |chunk| &chunk.data);
        let (_, received) = tokio::try_join!(
            collective_send(client, next, outgoing, "allreduce_compressed", round_tag),
            collective_recv(client, prev, "allreduce_compressed", round_tag),
        )?;
        let origin = (my_rank + world - step - 1) % world;
        let chunk = CompressedTensor {
            data: received.to_vec(),
            original_count: count,
            dtype,
        };
        check_chunk(&chunk, op, origin as Rank)?;
        chunks[origin] = Some(chunk);
    }

    // Reduce in rank order, so every rank rounds the same way.
    let mut result = vec![0u8; total_bytes];
    let mut dense = vec![0u8; total_bytes];
    for (origin, chunk) in chunks.iter().flatten().enumerate() {
        if origin == 0 {
            compressor.decompress(chunk, &mut result);
            continue;
        }
        // Decompression writes only the elements the contribution holds.
        dense.fill(0);
        compressor.decompress(chunk, &mut dense);
        reduce_slice(&mut result, &dense, count, dtype, op)?;
    }

    // Write the final reduced result back to device.
    unsafe { client.adapter().receive_to_device(&result, ptr)? };

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(data: Vec<u8>) -> CompressedTensor {
        CompressedTensor {
            data,
            original_count: 4,
            dtype: DataType::F32,
        }
    }

    #[test]
    fn a_malformed_contribution_is_refused() {
        let good = CompressedTensor::encode(&[0, 3], &[0; 8], 4, DataType::F32).data;
        assert!(check_chunk(&chunk(good.clone()), ReduceOp::Sum, 1).is_ok());
        for cut in 0..good.len() {
            let short = chunk(good[..cut].to_vec());
            assert!(check_chunk(&short, ReduceOp::Sum, 1).is_err(), "{cut}");
        }
        let mut huge = good.clone();
        huge[..4].fill(0xFF);
        assert!(check_chunk(&chunk(huge), ReduceOp::Sum, 1).is_err());
        let mut outside = good;
        outside[8] = 4;
        assert!(check_chunk(&chunk(outside), ReduceOp::Sum, 1).is_err());
    }

    #[test]
    fn only_a_sum_can_leave_elements_out() {
        let some = CompressedTensor::encode(&[0, 3], &[0; 8], 4, DataType::F32);
        let all = CompressedTensor::encode(&[0, 1, 2, 3], &[0; 16], 4, DataType::F32);
        for op in [ReduceOp::Prod, ReduceOp::Min, ReduceOp::Max] {
            assert!(check_chunk(&some, op, 0).is_err(), "{op:?}");
            assert!(check_chunk(&all, op, 0).is_ok(), "{op:?}");
        }
    }
}
