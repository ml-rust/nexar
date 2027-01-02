//! Two-level hierarchical exchange collectives (`all_gather`, `reduce_scatter`).

use bytes::Bytes;
use nexar_cluster::{
    CpuAdapter, DataType, DeviceAdapter, Rank, ReduceOp, checked_byte_len, reduce_bytes,
    scale_by_inv_world_size,
};
use nexar_core::{NexarError, Result};

use crate::collectives::scale_device_avg;
use crate::comm::HierarchicalComm;

const REDUCE_SCATTER_TAG_BASE: u64 = 0x4E43_0000_0000_0000;
const REDUCE_SCATTER_SEQ_MASK: u64 = 0x0000_7FFF_FFFF_FFFF;

#[must_use]
const fn reduce_scatter_tags(seq: u64) -> (u64, u64) {
    let base = REDUCE_SCATTER_TAG_BASE | ((seq & REDUCE_SCATTER_SEQ_MASK) << 1);
    (base, base | 1)
}

fn permute_node_order_to_global(
    src: &[u8],
    nodes: &[Vec<Rank>],
    local_ws: usize,
    chunk_bytes: usize,
) -> Result<Vec<u8>> {
    let mut out = vec![0u8; src.len()];
    for (node_idx, group) in nodes.iter().enumerate() {
        for (local_idx, &global_rank) in group.iter().enumerate() {
            let src_slot = node_idx
                .checked_mul(local_ws)
                .and_then(|base| base.checked_add(local_idx))
                .ok_or_else(|| NexarError::InvalidConfig("all_gather src slot overflow".into()))?;
            let src_start = src_slot.checked_mul(chunk_bytes).ok_or_else(|| {
                NexarError::InvalidConfig("all_gather src offset overflow".into())
            })?;
            let src_end = src_start
                .checked_add(chunk_bytes)
                .ok_or_else(|| NexarError::InvalidConfig("all_gather src end overflow".into()))?;
            let dst_slot = global_rank.as_usize()?;
            let dst_start = dst_slot.checked_mul(chunk_bytes).ok_or_else(|| {
                NexarError::InvalidConfig("all_gather dst offset overflow".into())
            })?;
            let dst_end = dst_start
                .checked_add(chunk_bytes)
                .ok_or_else(|| NexarError::InvalidConfig("all_gather dst end overflow".into()))?;
            let src_slice = src.get(src_start..src_end).ok_or_else(|| {
                NexarError::InvalidConfig("all_gather source slot out of bounds".into())
            })?;
            let dst_slice = out.get_mut(dst_start..dst_end).ok_or_else(|| {
                NexarError::InvalidConfig("all_gather destination slot out of bounds".into())
            })?;
            dst_slice.copy_from_slice(src_slice);
        }
    }
    Ok(out)
}

fn chunk_slice(buf: &[u8], rank: Rank, chunk_bytes: usize) -> Result<&[u8]> {
    let start = rank
        .as_usize()?
        .checked_mul(chunk_bytes)
        .ok_or_else(|| NexarError::InvalidConfig("reduce_scatter offset overflow".into()))?;
    let end = start
        .checked_add(chunk_bytes)
        .ok_or_else(|| NexarError::InvalidConfig("reduce_scatter end overflow".into()))?;
    buf.get(start..end)
        .ok_or_else(|| NexarError::InvalidConfig("reduce_scatter chunk out of bounds".into()))
}

impl HierarchicalComm {
    /// Hierarchical all-gather across uniform nodes ordered by global [`Rank`].
    ///
    /// # Safety
    ///
    /// When `count > 0`, `send_ptr` must hold `count` elements and `recv_ptr` must hold
    /// `count * world_size` elements until the returned future completes.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] on non-uniform node sizes or any backend/rail error.
    #[allow(unsafe_code)]
    pub async unsafe fn all_gather(
        &self,
        send_ptr: u64,
        recv_ptr: u64,
        count: usize,
        dtype: DataType,
        adapter: &dyn DeviceAdapter,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        if self.is_single_node() {
            // SAFETY: Forwarded pointer contract from caller.
            return unsafe {
                self.gpu()
                    .all_gather(send_ptr, recv_ptr, count, dtype)
                    .await
            };
        }
        if !self.topology().is_uniform() {
            return Err(NexarError::InvalidConfig(
                "hierarchical all_gather requires uniform node sizes".into(),
            ));
        }

        // SAFETY: Forwarded pointer contract from caller.
        unsafe {
            self.gpu()
                .all_gather(send_ptr, recv_ptr, count, dtype)
                .await?;
        }
        self.gpu().synchronize()?;

        let world_usize = usize::try_from(self.world_size())
            .map_err(|_| NexarError::InvalidConfig("world_size does not fit in usize".into()))?;
        let total_count = count
            .checked_mul(world_usize)
            .ok_or_else(|| NexarError::InvalidConfig("all_gather count overflow".into()))?;

        if self.is_lead() {
            let rail = self.require_lead_rail()?;
            let local_ws = self.local_world_size();
            let local_count = count
                .checked_mul(local_ws)
                .ok_or_else(|| NexarError::InvalidConfig("local all_gather overflow".into()))?;
            let chunk_bytes = checked_byte_len(count, dtype)?;
            let local_bytes = checked_byte_len(local_count, dtype)?;
            let global_bytes = checked_byte_len(total_count, dtype)?;
            let mut local_buf = vec![0u8; local_bytes];
            // SAFETY: Caller guarantees `recv_ptr` holds `global_bytes >= local_bytes`.
            unsafe {
                adapter.stage_to_host(recv_ptr as *const u8, local_count, dtype, &mut local_buf)?;
            }
            let mut global_buf = vec![0u8; global_bytes];
            // SAFETY: Host slices match `local_count` and `local_count * num_nodes == total_count`.
            unsafe {
                rail.all_gather_raw(
                    local_buf.as_ptr(),
                    global_buf.as_mut_ptr(),
                    local_count,
                    dtype,
                    &CpuAdapter,
                )
                .await?;
            }
            let ordered = permute_node_order_to_global(
                &global_buf,
                &self.topology().nodes,
                local_ws,
                chunk_bytes,
            )?;
            // SAFETY: Caller guarantees `recv_ptr` holds `global_bytes`.
            unsafe {
                adapter.scatter_from_host(&ordered, recv_ptr as *mut u8, total_count, dtype)?;
            }
        }

        // SAFETY: Forwarded pointer contract from caller.
        unsafe {
            self.gpu()
                .broadcast(recv_ptr, total_count, dtype, 0)
                .await?;
        }
        self.gpu().synchronize()
    }

    /// Hierarchical reduce-scatter writing this rank's chunk of `count` elements to `recv_ptr`
    /// without mutating `send_ptr`.
    ///
    /// # Safety
    ///
    /// When `count > 0`, `send_ptr` must hold `count * world_size` elements and `recv_ptr` must
    /// hold `count` elements until the returned future completes.
    ///
    /// # Errors
    ///
    /// Returns config, device, closed, timeout, or transport errors.
    #[allow(unsafe_code)]
    pub async unsafe fn reduce_scatter(
        &self,
        send_ptr: u64,
        recv_ptr: u64,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
        adapter: &dyn DeviceAdapter,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let combine = op.combine_op();
        if self.is_single_node() {
            // SAFETY: Forwarded pointer contract from caller.
            unsafe {
                self.gpu()
                    .reduce_scatter(send_ptr, recv_ptr, count, dtype, combine)
                    .await?;
            }
            self.gpu().synchronize()?;
            if op == ReduceOp::Avg {
                // SAFETY: Forwarded pointer contract from caller.
                unsafe {
                    scale_device_avg(recv_ptr, count, dtype, self.world_size(), adapter)?;
                }
            }
            return self.gpu().synchronize();
        }

        let world_usize = usize::try_from(self.world_size())
            .map_err(|_| NexarError::InvalidConfig("world_size does not fit in usize".into()))?;
        let total_count = count
            .checked_mul(world_usize)
            .ok_or_else(|| NexarError::InvalidConfig("reduce_scatter count overflow".into()))?;
        let total_bytes = checked_byte_len(total_count, dtype)?;
        let chunk_bytes = checked_byte_len(count, dtype)?;
        let mut local_buf = vec![0u8; total_bytes];
        // SAFETY: Caller guarantees `send_ptr` holds `total_bytes`; never written to.
        unsafe {
            adapter.stage_to_host(send_ptr as *const u8, total_count, dtype, &mut local_buf)?;
        }

        let (tag_up, tag_down) = reduce_scatter_tags(self.next_reduce_scatter_seq());
        let my_chunk = if self.is_lead() {
            let mut node_acc = local_buf;
            for &peer in self.topology().local_ranks.iter().skip(1) {
                let incoming = self.world().recv(peer, tag_up).await?;
                reduce_bytes(&mut node_acc, &incoming, dtype, combine)?;
            }
            let rail = self.require_lead_rail()?;
            let mut reduced = vec![0u8; total_bytes];
            // SAFETY: Both slices are host buffers of exact length `total_bytes`.
            unsafe {
                rail.all_reduce_raw(
                    node_acc.as_ptr(),
                    reduced.as_mut_ptr(),
                    total_count,
                    dtype,
                    combine,
                    &CpuAdapter,
                )
                .await?;
            }
            if op == ReduceOp::Avg {
                scale_by_inv_world_size(&mut reduced, dtype, self.world_size())?;
            }
            for &peer in self.topology().local_ranks.iter().skip(1) {
                let slice = chunk_slice(&reduced, peer, chunk_bytes)?;
                self.world()
                    .send(peer, tag_down, Bytes::copy_from_slice(slice))
                    .await?;
            }
            chunk_slice(&reduced, self.rank(), chunk_bytes)?.to_vec()
        } else {
            self.world()
                .send(self.topology().lead_rank, tag_up, Bytes::from(local_buf))
                .await?;
            let chunk = self
                .world()
                .recv(self.topology().lead_rank, tag_down)
                .await?;
            if chunk.len() != chunk_bytes {
                return Err(NexarError::DecodeFailed(format!(
                    "reduce_scatter chunk expected {chunk_bytes} bytes, got {}",
                    chunk.len()
                )));
            }
            chunk.to_vec()
        };

        // SAFETY: Caller guarantees `recv_ptr` holds `chunk_bytes`.
        unsafe {
            adapter.scatter_from_host(&my_chunk, recv_ptr as *mut u8, count, dtype)?;
        }
        self.gpu().synchronize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduce_scatter_tags_are_unique_and_namespaced() {
        let (up0, down0) = reduce_scatter_tags(0);
        let (up1, down1) = reduce_scatter_tags(1);
        let (up_max, down_max) = reduce_scatter_tags(REDUCE_SCATTER_SEQ_MASK);
        let (up_wrap, _) = reduce_scatter_tags(REDUCE_SCATTER_SEQ_MASK + 1);
        assert_ne!(up0, down0);
        assert_ne!(up0, up1);
        assert_ne!(down0, down1);
        assert_ne!(up_max, down_max);
        assert_eq!(up_wrap, up0);
        assert_eq!(up_max & 0xFFFF_0000_0000_0000, REDUCE_SCATTER_TAG_BASE);
        assert_eq!(down_max & 0xFFFF_0000_0000_0000, REDUCE_SCATTER_TAG_BASE);
    }
}
