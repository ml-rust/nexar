//! Dissemination barrier, binomial tree broadcast/reduce, and prefix scans.

use bytes::Bytes;
use nexar_core::Result;

use crate::collectives::config::{CollectiveCtx, check_recv_len, highest_pow2_le};
use crate::reduction::{
    DataType, ReduceOp, identity_buffer, reduce_bytes, scale_by_inv_world_size,
};

/// Dissemination barrier completing in `ceil(log2(N))` rounds for any `N >= 1`.
pub(crate) async fn dissemination_barrier(ctx: &mut CollectiveCtx<'_>) -> Result<()> {
    let n = ctx.world_size;
    if n <= 1 {
        return Ok(());
    }
    let r = ctx.local_rank;
    let mut dist = 1u32;
    while dist < n {
        let dst = (r + dist) % n;
        let src = (r + n - dist) % n;
        let step = ctx.next_step();
        let send_fut = ctx.send_step(dst, step, Bytes::new());
        let recv_fut = ctx.recv_step(src, step);
        let ((), payload) = tokio::try_join!(send_fut, recv_fut)?;
        check_recv_len(payload.len(), 0, "barrier")?;
        dist <<= 1;
    }
    Ok(())
}

/// Binomial tree broadcast from `root` supporting arbitrary `N >= 1` and `root`.
pub(crate) async fn binomial_broadcast(
    ctx: &mut CollectiveCtx<'_>,
    buf: &mut [u8],
    root: u32,
) -> Result<()> {
    let n = ctx.world_size;
    if n <= 1 || buf.is_empty() {
        return Ok(());
    }
    let v = (ctx.local_rank + n - root) % n;
    let mut mask = 1u32;
    while mask < n {
        let step = ctx.next_step();
        if v < mask {
            if let Some(target_v) = v.checked_add(mask)
                && target_v < n
            {
                let dst = (root + target_v) % n;
                ctx.send_step(dst, step, Bytes::copy_from_slice(buf))
                    .await?;
            }
        } else if v < mask.saturating_mul(2) {
            let src = (root + (v - mask)) % n;
            let got = ctx.recv_step(src, step).await?;
            check_recv_len(got.len(), buf.len(), "binomial_broadcast")?;
            buf.copy_from_slice(&got);
        }
        mask = mask.saturating_mul(2);
    }
    Ok(())
}

/// Binomial tree reduction to `root` supporting arbitrary `N >= 1` and `root`.
pub(crate) async fn binomial_reduce(
    ctx: &mut CollectiveCtx<'_>,
    send: &[u8],
    recv: &mut [u8],
    dtype: DataType,
    op: ReduceOp,
    root: u32,
) -> Result<()> {
    let n = ctx.world_size;
    if send.is_empty() {
        return Ok(());
    }
    if n <= 1 {
        recv.copy_from_slice(send);
        return Ok(());
    }

    let combine = op.combine_op();
    let v = (ctx.local_rank + n - root) % n;
    let mut acc = send.to_vec();
    let mut mask = highest_pow2_le(n - 1);
    let mut done = false;

    loop {
        let step = ctx.next_step();
        if !done {
            if v >= mask && v < mask.saturating_mul(2) {
                let dst = (root + (v - mask)) % n;
                ctx.send_step(dst, step, Bytes::from(std::mem::take(&mut acc)))
                    .await?;
                done = true;
            } else if v < mask
                && let Some(src_v) = v.checked_add(mask)
                && src_v < n
            {
                let src = (root + src_v) % n;
                let got = ctx.recv_step(src, step).await?;
                check_recv_len(got.len(), acc.len(), "binomial_reduce")?;
                reduce_bytes(&mut acc, &got, dtype, combine)?;
            }
        }
        if mask == 1 {
            break;
        }
        mask >>= 1;
    }

    if !done && v == 0 {
        if op == ReduceOp::Avg {
            scale_by_inv_world_size(&mut acc, dtype, n)?;
        }
        recv.copy_from_slice(&acc);
    }
    Ok(())
}

/// Inclusive prefix scan (Hillis-Steele) preserving strict left-to-right operand order.
pub(crate) async fn inclusive_scan(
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
    let mut acc = send.to_vec();
    if n > 1 {
        run_hillis_steele(ctx, &mut acc, dtype, op.combine_op()).await?;
    }
    if op == ReduceOp::Avg {
        scale_by_inv_world_size(&mut acc, dtype, ctx.local_rank.saturating_add(1))?;
    }
    recv.copy_from_slice(&acc);
    Ok(())
}

/// Exclusive prefix scan seeded with `op`'s identity on rank 0.
pub(crate) async fn exclusive_scan(
    ctx: &mut CollectiveCtx<'_>,
    send: &[u8],
    recv: &mut [u8],
    dtype: DataType,
    op: ReduceOp,
) -> Result<()> {
    let n = ctx.world_size;
    let elem_size = dtype.size_in_bytes();
    let count = send.len() / elem_size;
    if send.is_empty() {
        return Ok(());
    }
    if n <= 1 {
        let id = identity_buffer(count, dtype, op)?;
        recv.copy_from_slice(&id);
        return Ok(());
    }

    let mut acc = send.to_vec();
    run_hillis_steele(ctx, &mut acc, dtype, op.combine_op()).await?;

    let step = ctx.next_step();
    let r = ctx.local_rank;
    if r == 0 {
        ctx.send_step(1, step, Bytes::from(acc)).await?;
        let id = identity_buffer(count, dtype, op)?;
        recv.copy_from_slice(&id);
    } else if r + 1 < n {
        let send_fut = ctx.send_step(r + 1, step, Bytes::from(acc));
        let recv_fut = ctx.recv_step(r - 1, step);
        let ((), mut prev) = tokio::try_join!(send_fut, recv_fut)?;
        check_recv_len(prev.len(), send.len(), "exclusive_scan")?;
        if op == ReduceOp::Avg {
            let mut tmp = prev.to_vec();
            scale_by_inv_world_size(&mut tmp, dtype, r)?;
            prev = Bytes::from(tmp);
        }
        recv.copy_from_slice(&prev);
    } else {
        let mut prev = ctx.recv_step(r - 1, step).await?;
        check_recv_len(prev.len(), send.len(), "exclusive_scan")?;
        if op == ReduceOp::Avg {
            let mut tmp = prev.to_vec();
            scale_by_inv_world_size(&mut tmp, dtype, r)?;
            prev = Bytes::from(tmp);
        }
        recv.copy_from_slice(&prev);
    }
    Ok(())
}

async fn run_hillis_steele(
    ctx: &mut CollectiveCtx<'_>,
    acc: &mut Vec<u8>,
    dtype: DataType,
    combine: ReduceOp,
) -> Result<()> {
    let n = ctx.world_size;
    let r = ctx.local_rank;
    let mut offset = 1u32;
    while offset < n {
        let step = ctx.next_step();
        let send_to = r.checked_add(offset).filter(|&d| d < n);
        let recv_from = r.checked_sub(offset);
        let received = match (send_to, recv_from) {
            (Some(dst), Some(src)) => {
                let send_fut = ctx.send_step(dst, step, Bytes::copy_from_slice(acc));
                let recv_fut = ctx.recv_step(src, step);
                let ((), data) = tokio::try_join!(send_fut, recv_fut)?;
                Some(data)
            }
            (Some(dst), None) => {
                ctx.send_step(dst, step, Bytes::copy_from_slice(acc))
                    .await?;
                None
            }
            (None, Some(src)) => Some(ctx.recv_step(src, step).await?),
            (None, None) => None,
        };
        if let Some(peer) = received {
            check_recv_len(peer.len(), acc.len(), "scan")?;
            let mut combined = peer.to_vec();
            reduce_bytes(&mut combined, acc, dtype, combine)?;
            *acc = combined;
        }
        offset = offset.saturating_mul(2);
    }
    Ok(())
}
