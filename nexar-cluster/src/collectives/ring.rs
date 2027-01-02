//! Ring reduce-scatter, all-gather, all-reduce, reduce, and scatter-allgather broadcast.

use bytes::Bytes;
use nexar_core::{NexarError, Result};

use crate::collectives::config::{CollectiveCtx, check_recv_len, chunk_span_byte_range};
use crate::collectives::tree::{binomial_broadcast, binomial_reduce};
use crate::reduction::{DataType, ReduceOp, reduce_bytes, scale_by_inv_world_size};

/// Ring reduce-scatter + ring all-gather over arbitrary `N >= 1` and `count >= 0`.
pub(crate) async fn ring_all_reduce(
    ctx: &mut CollectiveCtx<'_>,
    send: &[u8],
    recv: &mut [u8],
    dtype: DataType,
    op: ReduceOp,
) -> Result<()> {
    let n = ctx.world_size;
    if send.is_empty() {
        return Ok(());
    }
    if n <= 1 {
        recv.copy_from_slice(send);
        return Ok(());
    }
    let elem_size = dtype.size_in_bytes();
    let total_elems = send.len() / elem_size;
    if total_elems < (n as usize) {
        return ring_all_reduce_small(ctx, send, recv, dtype, op).await;
    }

    let mut buf = send.to_vec();
    let owned =
        run_ring_reduce_scatter_uneven(ctx, &mut buf, total_elems, dtype, op.combine_op()).await?;

    if op == ReduceOp::Avg {
        let (s, e) = chunk_span_byte_range(owned, owned + 1, total_elems, n, elem_size);
        let owned_slice = buf
            .get_mut(s..e)
            .ok_or_else(|| NexarError::InvalidConfig("ring owned slice out of bounds".into()))?;
        scale_by_inv_world_size(owned_slice, dtype, n)?;
    }

    run_ring_all_gather_uneven(ctx, &mut buf, total_elems, owned, elem_size).await?;
    recv.copy_from_slice(&buf);
    Ok(())
}

/// Ring reduce-scatter followed by gather to `root` (falls back to tree when `count < N`).
pub(crate) async fn ring_reduce(
    ctx: &mut CollectiveCtx<'_>,
    send: &[u8],
    recv: &mut [u8],
    dtype: DataType,
    op: ReduceOp,
    root: u32,
) -> Result<()> {
    let n = ctx.world_size;
    if send.is_empty() || n <= 1 {
        if ctx.local_rank == root {
            recv.copy_from_slice(send);
        }
        return Ok(());
    }
    let elem_size = dtype.size_in_bytes();
    let total_elems = send.len() / elem_size;
    if total_elems < (n as usize) {
        return binomial_reduce(ctx, send, recv, dtype, op, root).await;
    }

    let mut buf = send.to_vec();
    let owned =
        run_ring_reduce_scatter_uneven(ctx, &mut buf, total_elems, dtype, op.combine_op()).await?;
    let (os, oe) = chunk_span_byte_range(owned, owned + 1, total_elems, n, elem_size);
    let step = ctx.next_step();

    if ctx.local_rank == root {
        let mut out = vec![0u8; send.len()];
        if let (Some(dst), Some(src)) = (out.get_mut(os..oe), buf.get(os..oe)) {
            dst.copy_from_slice(src);
        }
        for peer in 0..n {
            if peer == root {
                continue;
            }
            let peer_chunk = (peer + 1) % n;
            let (ps, pe) =
                chunk_span_byte_range(peer_chunk, peer_chunk + 1, total_elems, n, elem_size);
            let got = ctx.recv_step(peer, step).await?;
            check_recv_len(got.len(), pe - ps, "ring_reduce_gather")?;
            if let Some(dst) = out.get_mut(ps..pe) {
                dst.copy_from_slice(&got);
            }
        }
        if op == ReduceOp::Avg {
            scale_by_inv_world_size(&mut out, dtype, n)?;
        }
        recv.copy_from_slice(&out);
    } else {
        let slice = buf
            .get(os..oe)
            .ok_or_else(|| NexarError::InvalidConfig("ring owned slice out of bounds".into()))?;
        ctx.send_step(root, step, Bytes::copy_from_slice(slice))
            .await?;
    }
    Ok(())
}

/// Public ring reduce-scatter where each rank `r` receives exact equal chunk `r`.
pub(crate) async fn ring_reduce_scatter(
    ctx: &mut CollectiveCtx<'_>,
    send: &[u8],
    recv: &mut [u8],
    dtype: DataType,
    op: ReduceOp,
) -> Result<()> {
    let n = ctx.world_size;
    if recv.is_empty() {
        return Ok(());
    }
    if n <= 1 {
        recv.copy_from_slice(send);
        return Ok(());
    }
    let elem_size = dtype.size_in_bytes();
    let total_elems = send.len() / elem_size;
    let mut buf = send.to_vec();
    let owned =
        run_ring_reduce_scatter_uneven(ctx, &mut buf, total_elems, dtype, op.combine_op()).await?;

    // Rotate 1 step so rank `r` receives chunk `r` instead of `(r + 1) % N`.
    let (os, oe) = chunk_span_byte_range(owned, owned + 1, total_elems, n, elem_size);
    let send_slice = buf.get(os..oe).ok_or_else(|| {
        NexarError::InvalidConfig("ring reduce_scatter slice out of bounds".into())
    })?;
    let step = ctx.next_step();
    let next = (ctx.local_rank + 1) % n;
    let prev = (ctx.local_rank + n - 1) % n;
    let send_fut = ctx.send_step(next, step, Bytes::copy_from_slice(send_slice));
    let recv_fut = ctx.recv_step(prev, step);
    let ((), mut got_vec) = tokio::try_join!(send_fut, recv_fut).map(|((), b)| ((), b.to_vec()))?;
    check_recv_len(got_vec.len(), recv.len(), "ring_reduce_scatter")?;
    if op == ReduceOp::Avg {
        scale_by_inv_world_size(&mut got_vec, dtype, n)?;
    }
    recv.copy_from_slice(&got_vec);
    Ok(())
}

/// Public ring all-gather where rank `r` initially supplies equal chunk `r`.
pub(crate) async fn ring_all_gather(
    ctx: &mut CollectiveCtx<'_>,
    send: &[u8],
    recv: &mut [u8],
) -> Result<()> {
    let n = ctx.world_size;
    if send.is_empty() {
        return Ok(());
    }
    if n <= 1 {
        recv.copy_from_slice(send);
        return Ok(());
    }
    let chunk_bytes = send.len();
    let r = ctx.local_rank;
    let start = (r as usize).saturating_mul(chunk_bytes);
    if let Some(dst) = recv.get_mut(start..start + chunk_bytes) {
        dst.copy_from_slice(send);
    }
    run_ring_all_gather_uneven(ctx, recv, n as usize, r, chunk_bytes).await
}

/// Scatter-then-ring-allgather broadcast for large payloads (falls back to tree if `count < N`).
pub(crate) async fn scatter_allgather_broadcast(
    ctx: &mut CollectiveCtx<'_>,
    buf: &mut [u8],
    root: u32,
    elem_size: usize,
) -> Result<()> {
    let n = ctx.world_size;
    if n <= 1 || buf.is_empty() {
        return Ok(());
    }
    let total_elems = buf.len() / elem_size;
    if total_elems < (n as usize) {
        return binomial_broadcast(ctx, buf, root).await;
    }

    let r = ctx.local_rank;
    let step = ctx.next_step();
    if r == root {
        for dst in 0..n {
            if dst == root {
                continue;
            }
            let (s, e) = chunk_span_byte_range(dst, dst + 1, total_elems, n, elem_size);
            let slice = buf.get(s..e).ok_or_else(|| {
                NexarError::InvalidConfig("broadcast scatter range invalid".into())
            })?;
            ctx.send_step(dst, step, Bytes::copy_from_slice(slice))
                .await?;
        }
    } else {
        let (s, e) = chunk_span_byte_range(r, r + 1, total_elems, n, elem_size);
        let got = ctx.recv_step(root, step).await?;
        check_recv_len(got.len(), e - s, "broadcast_scatter")?;
        if let Some(dst) = buf.get_mut(s..e) {
            dst.copy_from_slice(&got);
        }
    }

    run_ring_all_gather_uneven(ctx, buf, total_elems, r, elem_size).await
}

/// Runs `N - 1` ring reduce-scatter rounds; returns the chunk index owned by `local_rank`.
async fn run_ring_reduce_scatter_uneven(
    ctx: &mut CollectiveCtx<'_>,
    buf: &mut [u8],
    total_elems: usize,
    dtype: DataType,
    combine: ReduceOp,
) -> Result<u32> {
    let n = ctx.world_size;
    let r = ctx.local_rank;
    let elem_size = dtype.size_in_bytes();
    let next = (r + 1) % n;
    let prev = (r + n - 1) % n;

    for step_idx in 0..(n - 1) {
        let send_chunk = (r + n - step_idx) % n;
        let recv_chunk = (r + n - step_idx - 1) % n;
        let (ss, se) = chunk_span_byte_range(send_chunk, send_chunk + 1, total_elems, n, elem_size);
        let (rs, re) = chunk_span_byte_range(recv_chunk, recv_chunk + 1, total_elems, n, elem_size);
        let send_bytes = buf
            .get(ss..se)
            .map(Bytes::copy_from_slice)
            .ok_or_else(|| NexarError::InvalidConfig("ring send chunk out of bounds".into()))?;
        let step = ctx.next_step();
        let send_fut = ctx.send_step(next, step, send_bytes);
        let recv_fut = ctx.recv_step(prev, step);
        let ((), peer) = tokio::try_join!(send_fut, recv_fut)?;
        check_recv_len(peer.len(), re - rs, "ring_reduce_scatter")?;
        let dst_slice = buf
            .get_mut(rs..re)
            .ok_or_else(|| NexarError::InvalidConfig("ring recv chunk out of bounds".into()))?;
        reduce_bytes(dst_slice, &peer, dtype, combine)?;
    }

    Ok((r + 1) % n)
}

/// Runs `N - 1` ring all-gather rounds starting from `owned_chunk` already filled in `buf`.
async fn run_ring_all_gather_uneven(
    ctx: &mut CollectiveCtx<'_>,
    buf: &mut [u8],
    total_elems: usize,
    owned_chunk: u32,
    elem_size: usize,
) -> Result<()> {
    let n = ctx.world_size;
    let r = ctx.local_rank;
    let next = (r + 1) % n;
    let prev = (r + n - 1) % n;

    for step_idx in 0..(n - 1) {
        let send_chunk = (owned_chunk + n - step_idx) % n;
        let recv_chunk = (owned_chunk + n - step_idx - 1) % n;
        let (ss, se) = chunk_span_byte_range(send_chunk, send_chunk + 1, total_elems, n, elem_size);
        let (rs, re) = chunk_span_byte_range(recv_chunk, recv_chunk + 1, total_elems, n, elem_size);
        let send_bytes = buf
            .get(ss..se)
            .map(Bytes::copy_from_slice)
            .ok_or_else(|| NexarError::InvalidConfig("ring gather send out of bounds".into()))?;
        let step = ctx.next_step();
        let send_fut = ctx.send_step(next, step, send_bytes);
        let recv_fut = ctx.recv_step(prev, step);
        let ((), peer) = tokio::try_join!(send_fut, recv_fut)?;
        check_recv_len(peer.len(), re - rs, "ring_all_gather")?;
        if let Some(dst) = buf.get_mut(rs..re) {
            dst.copy_from_slice(&peer);
        }
    }
    Ok(())
}

async fn ring_all_reduce_small(
    ctx: &mut CollectiveCtx<'_>,
    send: &[u8],
    recv: &mut [u8],
    dtype: DataType,
    op: ReduceOp,
) -> Result<()> {
    binomial_reduce(ctx, send, recv, dtype, op, 0).await?;
    binomial_broadcast(ctx, recv, 0).await
}
