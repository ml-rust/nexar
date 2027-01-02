//! Recursive halving-doubling all-reduce, variable all-gather, scatter, gather, and all-to-all.

use bytes::Bytes;
use nexar_core::{NexarError, Result};

use crate::collectives::config::{
    CollectiveCtx, check_recv_len, chunk_span_byte_range, highest_pow2_le,
};
use crate::collectives::ring::{ring_all_gather, ring_reduce_scatter};
use crate::reduction::{DataType, ReduceOp, reduce_bytes, scale_by_inv_world_size};

/// Rabenseifner recursive halving-doubling all-reduce with non-power-of-2 fold/unfold.
pub(crate) async fn rhd_all_reduce(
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

    let combine = op.combine_op();
    let elem_size = dtype.size_in_bytes();
    let total_elems = send.len() / elem_size;
    let p = highest_pow2_le(n);
    let rem = n - p;
    let r = ctx.local_rank;

    let mut buf = send.to_vec();

    // Reserve fold/unfold steps before active/inactive branch so all ranks match wire tags.
    let fold_step = ctx.next_step();
    let unfold_step = ctx.next_step();

    let is_folded_odd = r < rem.saturating_mul(2) && !r.is_multiple_of(2);
    if is_folded_odd {
        ctx.send_step(r - 1, fold_step, Bytes::from(buf)).await?;
        let unfolded = ctx.recv_step(r - 1, unfold_step).await?;
        check_recv_len(unfolded.len(), recv.len(), "rhd_unfold")?;
        recv.copy_from_slice(&unfolded);
        return Ok(());
    }

    let is_folded_even = r < rem.saturating_mul(2) && r.is_multiple_of(2);
    if is_folded_even {
        let peer = ctx.recv_step(r + 1, fold_step).await?;
        check_recv_len(peer.len(), buf.len(), "rhd_fold")?;
        reduce_bytes(&mut buf, &peer, dtype, combine)?;
    }

    let v = if r < rem.saturating_mul(2) {
        r / 2
    } else {
        r - rem
    };
    let v_to_phys = |virt: u32| -> u32 { if virt < rem { virt * 2 } else { virt + rem } };

    if p > 1 {
        if total_elems < (p as usize) {
            let mut mask = 1u32;
            while mask < p {
                let peer_phys = v_to_phys(v ^ mask);
                let step = ctx.next_step();
                let peer = ctx
                    .exchange_step(peer_phys, step, Bytes::copy_from_slice(&buf))
                    .await?;
                check_recv_len(peer.len(), buf.len(), "rhd_doubling")?;
                reduce_bytes(&mut buf, &peer, dtype, combine)?;
                mask <<= 1;
            }
        } else {
            rhd_power_of_two(ctx, &mut buf, total_elems, p, v, v_to_phys, dtype, combine).await?;
        }
    }

    if op == ReduceOp::Avg {
        scale_by_inv_world_size(&mut buf, dtype, n)?;
    }
    if is_folded_even {
        ctx.send_step(r + 1, unfold_step, Bytes::copy_from_slice(&buf))
            .await?;
    }
    recv.copy_from_slice(&buf);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn rhd_power_of_two<F>(
    ctx: &mut CollectiveCtx<'_>,
    buf: &mut [u8],
    total_elems: usize,
    p: u32,
    v: u32,
    v_to_phys: F,
    dtype: DataType,
    combine: ReduceOp,
) -> Result<()>
where
    F: Fn(u32) -> u32,
{
    let elem_size = dtype.size_in_bytes();
    let mut c_start = 0u32;
    let mut c_count = p;

    // Recursive halving reduce-scatter.
    let mut mask = p >> 1;
    while mask > 0 {
        let half = c_count / 2;
        let mid = c_start + half;
        let c_end = c_start + c_count;
        let (ls, le) = chunk_span_byte_range(c_start, mid, total_elems, p, elem_size);
        let (rs, re) = chunk_span_byte_range(mid, c_end, total_elems, p, elem_size);

        let keep_left = (v & mask) == 0;
        let (send_s, send_e, keep_s, keep_e) = if keep_left {
            (rs, re, ls, le)
        } else {
            (ls, le, rs, re)
        };
        let send_bytes = buf
            .get(send_s..send_e)
            .map(Bytes::copy_from_slice)
            .ok_or_else(|| NexarError::InvalidConfig("rhd send slice out of bounds".into()))?;
        let step = ctx.next_step();
        let peer_bytes = ctx
            .exchange_step(v_to_phys(v ^ mask), step, send_bytes)
            .await?;
        check_recv_len(peer_bytes.len(), keep_e - keep_s, "rhd_reduce_scatter")?;
        let dst_slice = buf
            .get_mut(keep_s..keep_e)
            .ok_or_else(|| NexarError::InvalidConfig("rhd keep slice out of bounds".into()))?;
        reduce_bytes(dst_slice, &peer_bytes, dtype, combine)?;

        if keep_left {
            c_count = half;
        } else {
            c_start = mid;
            c_count = half;
        }
        mask >>= 1;
    }

    // Recursive doubling all-gather.
    let mut g_mask = 1u32;
    while g_mask < p {
        let peer_start = c_start ^ g_mask;
        let (ss, se) = chunk_span_byte_range(c_start, c_start + c_count, total_elems, p, elem_size);
        let (rs, re) =
            chunk_span_byte_range(peer_start, peer_start + c_count, total_elems, p, elem_size);
        let send_bytes = buf
            .get(ss..se)
            .map(Bytes::copy_from_slice)
            .ok_or_else(|| NexarError::InvalidConfig("rhd gather send out of bounds".into()))?;
        let step = ctx.next_step();
        let peer_bytes = ctx
            .exchange_step(v_to_phys(v ^ g_mask), step, send_bytes)
            .await?;
        check_recv_len(peer_bytes.len(), re - rs, "rhd_all_gather")?;
        if let Some(dst) = buf.get_mut(rs..re) {
            dst.copy_from_slice(&peer_bytes);
        }
        c_start = c_start.min(peer_start);
        c_count *= 2;
        g_mask <<= 1;
    }
    Ok(())
}

/// Recursive halving reduce-scatter for power-of-2 `N`; falls back to ring otherwise.
pub(crate) async fn recursive_halving_reduce_scatter(
    ctx: &mut CollectiveCtx<'_>,
    send: &[u8],
    recv: &mut [u8],
    dtype: DataType,
    op: ReduceOp,
) -> Result<()> {
    let n = ctx.world_size;
    if !n.is_power_of_two() || n <= 1 || recv.is_empty() {
        return ring_reduce_scatter(ctx, send, recv, dtype, op).await;
    }
    let elem_size = dtype.size_in_bytes();
    let total_elems = send.len() / elem_size;
    let mut buf = send.to_vec();
    let combine = op.combine_op();
    let v = ctx.local_rank;
    let mut c_start = 0u32;
    let mut c_count = n;
    let mut mask = n >> 1;

    while mask > 0 {
        let half = c_count / 2;
        let mid = c_start + half;
        let (ls, le) = chunk_span_byte_range(c_start, mid, total_elems, n, elem_size);
        let (rs, re) = chunk_span_byte_range(mid, c_start + c_count, total_elems, n, elem_size);
        let keep_left = (v & mask) == 0;
        let (send_s, send_e, keep_s, keep_e) = if keep_left {
            (rs, re, ls, le)
        } else {
            (ls, le, rs, re)
        };
        let send_bytes = buf
            .get(send_s..send_e)
            .map(Bytes::copy_from_slice)
            .ok_or_else(|| NexarError::InvalidConfig("reduce_scatter send invalid".into()))?;
        let step = ctx.next_step();
        let peer_bytes = ctx.exchange_step(v ^ mask, step, send_bytes).await?;
        check_recv_len(peer_bytes.len(), keep_e - keep_s, "rh_reduce_scatter")?;
        let dst = buf
            .get_mut(keep_s..keep_e)
            .ok_or_else(|| NexarError::InvalidConfig("reduce_scatter keep invalid".into()))?;
        reduce_bytes(dst, &peer_bytes, dtype, combine)?;
        if keep_left {
            c_count = half;
        } else {
            c_start = mid;
            c_count = half;
        }
        mask >>= 1;
    }

    let (os, oe) = chunk_span_byte_range(c_start, c_start + 1, total_elems, n, elem_size);
    let owned = buf
        .get(os..oe)
        .ok_or_else(|| NexarError::InvalidConfig("reduce_scatter output invalid".into()))?;
    recv.copy_from_slice(owned);
    if op == ReduceOp::Avg {
        scale_by_inv_world_size(recv, dtype, n)?;
    }
    Ok(())
}

/// Recursive doubling all-gather for power-of-2 `N`; falls back to ring otherwise.
pub(crate) async fn recursive_doubling_all_gather(
    ctx: &mut CollectiveCtx<'_>,
    send: &[u8],
    recv: &mut [u8],
) -> Result<()> {
    let n = ctx.world_size;
    if !n.is_power_of_two() || n <= 1 || send.is_empty() {
        return ring_all_gather(ctx, send, recv).await;
    }
    let chunk_bytes = send.len();
    let r = ctx.local_rank;
    let init_s = (r as usize).saturating_mul(chunk_bytes);
    if let Some(dst) = recv.get_mut(init_s..init_s + chunk_bytes) {
        dst.copy_from_slice(send);
    }
    let mut c_start = r;
    let mut c_count = 1u32;
    let mut mask = 1u32;
    while mask < n {
        let peer_start = c_start ^ mask;
        let ss = (c_start as usize).saturating_mul(chunk_bytes);
        let se = ss.saturating_add((c_count as usize).saturating_mul(chunk_bytes));
        let rs = (peer_start as usize).saturating_mul(chunk_bytes);
        let re = rs.saturating_add((c_count as usize).saturating_mul(chunk_bytes));
        let send_bytes = recv
            .get(ss..se)
            .map(Bytes::copy_from_slice)
            .ok_or_else(|| NexarError::InvalidConfig("rd all_gather send invalid".into()))?;
        let step = ctx.next_step();
        let peer_bytes = ctx.exchange_step(r ^ mask, step, send_bytes).await?;
        check_recv_len(peer_bytes.len(), re - rs, "rd_all_gather")?;
        if let Some(dst) = recv.get_mut(rs..re) {
            dst.copy_from_slice(&peer_bytes);
        }
        c_start = c_start.min(peer_start);
        c_count *= 2;
        mask <<= 1;
    }
    Ok(())
}

/// Variable-length all-gather across arbitrary `N >= 1`, returning one `Bytes` per rank.
pub(crate) async fn all_gather_var(
    ctx: &mut CollectiveCtx<'_>,
    local: Bytes,
) -> Result<Vec<Bytes>> {
    let n = ctx.world_size;
    if n <= 1 {
        return Ok(vec![local]);
    }
    let local_len_u64 = u64::try_from(local.len())
        .map_err(|_| NexarError::InvalidConfig("all_gather_var length overflow".into()))?;
    let local_len_bytes = local_len_u64.to_le_bytes();
    let mut all_len_bytes = vec![0u8; (n as usize).saturating_mul(8)];
    ring_all_gather(ctx, &local_len_bytes, &mut all_len_bytes).await?;

    let mut lengths = Vec::with_capacity(n as usize);
    for &arr in all_len_bytes.as_chunks::<8>().0 {
        let len_u64 = u64::from_le_bytes(arr);
        if len_u64 > ctx.root.max_message_bytes {
            return Err(NexarError::FrameTooLarge {
                len: len_u64,
                max: ctx.root.max_message_bytes,
            });
        }
        let len = usize::try_from(len_u64).map_err(|_| {
            NexarError::DecodeFailed("all_gather_var payload length exceeds usize".into())
        })?;
        lengths.push(len);
    }

    let r = ctx.local_rank;
    let mut out = vec![Bytes::new(); n as usize];
    if let Some(slot) = out.get_mut(r as usize) {
        *slot = local.clone();
    }

    for offset in 1..n {
        let dst = (r + offset) % n;
        let src = (r + n - offset) % n;
        let step = ctx.next_step();
        let src_len = lengths.get(src as usize).copied().unwrap_or(0);
        let send_fut = ctx.send_step(dst, step, local.clone());
        let recv_fut = ctx.recv_step(src, step);
        let ((), got) = tokio::try_join!(send_fut, recv_fut)?;
        check_recv_len(got.len(), src_len, "all_gather_var")?;
        if let Some(slot) = out.get_mut(src as usize) {
            *slot = got;
        }
    }
    Ok(out)
}

/// Root distributes equal per-rank slices to every member.
pub(crate) async fn scatter_bytes(
    ctx: &mut CollectiveCtx<'_>,
    send: &[u8],
    recv: &mut [u8],
    root: u32,
) -> Result<()> {
    let n = ctx.world_size;
    let chunk_bytes = recv.len();
    if chunk_bytes == 0 {
        return Ok(());
    }
    let step = ctx.next_step();
    if ctx.local_rank == root {
        let self_s = (root as usize).saturating_mul(chunk_bytes);
        if let Some(src) = send.get(self_s..self_s + chunk_bytes) {
            recv.copy_from_slice(src);
        }
        for dst in 0..n {
            if dst == root {
                continue;
            }
            let s = (dst as usize).saturating_mul(chunk_bytes);
            let slice = send.get(s..s + chunk_bytes).ok_or_else(|| {
                NexarError::InvalidConfig("scatter send slice out of bounds".into())
            })?;
            ctx.send_step(dst, step, Bytes::copy_from_slice(slice))
                .await?;
        }
    } else {
        let got = ctx.recv_step(root, step).await?;
        check_recv_len(got.len(), chunk_bytes, "scatter")?;
        recv.copy_from_slice(&got);
    }
    Ok(())
}

/// All ranks send equal slices to `root`.
pub(crate) async fn gather_bytes(
    ctx: &mut CollectiveCtx<'_>,
    send: &[u8],
    recv: &mut [u8],
    root: u32,
) -> Result<()> {
    let n = ctx.world_size;
    let chunk_bytes = send.len();
    if chunk_bytes == 0 {
        return Ok(());
    }
    let step = ctx.next_step();
    if ctx.local_rank == root {
        let self_s = (root as usize).saturating_mul(chunk_bytes);
        if let Some(dst) = recv.get_mut(self_s..self_s + chunk_bytes) {
            dst.copy_from_slice(send);
        }
        for src in 0..n {
            if src == root {
                continue;
            }
            let got = ctx.recv_step(src, step).await?;
            check_recv_len(got.len(), chunk_bytes, "gather")?;
            let s = (src as usize).saturating_mul(chunk_bytes);
            if let Some(dst) = recv.get_mut(s..s + chunk_bytes) {
                dst.copy_from_slice(&got);
            }
        }
    } else {
        ctx.send_step(root, step, Bytes::copy_from_slice(send))
            .await?;
    }
    Ok(())
}

/// Pairwise all-to-all exchange of equal per-rank slices across any `N >= 1`.
pub(crate) async fn all_to_all_bytes(
    ctx: &mut CollectiveCtx<'_>,
    send: &[u8],
    recv: &mut [u8],
    chunk_bytes: usize,
) -> Result<()> {
    let n = ctx.world_size;
    if chunk_bytes == 0 {
        return Ok(());
    }
    let r = ctx.local_rank;
    let self_s = (r as usize).saturating_mul(chunk_bytes);
    if let (Some(dst), Some(src)) = (
        recv.get_mut(self_s..self_s + chunk_bytes),
        send.get(self_s..self_s + chunk_bytes),
    ) {
        dst.copy_from_slice(src);
    }
    for offset in 1..n {
        let dst = (r + offset) % n;
        let src = (r + n - offset) % n;
        let ss = (dst as usize).saturating_mul(chunk_bytes);
        let rs = (src as usize).saturating_mul(chunk_bytes);
        let send_bytes = send
            .get(ss..ss + chunk_bytes)
            .map(Bytes::copy_from_slice)
            .ok_or_else(|| {
                NexarError::InvalidConfig("all_to_all send slice out of bounds".into())
            })?;
        let step = ctx.next_step();
        let send_fut = ctx.send_step(dst, step, send_bytes);
        let recv_fut = ctx.recv_step(src, step);
        let ((), got) = tokio::try_join!(send_fut, recv_fut)?;
        check_recv_len(got.len(), chunk_bytes, "all_to_all")?;
        if let Some(slot) = recv.get_mut(rs..rs + chunk_bytes) {
            slot.copy_from_slice(&got);
        }
    }
    Ok(())
}
