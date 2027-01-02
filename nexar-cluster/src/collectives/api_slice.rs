//! Safe typed-slice and compressed collective methods on [`Communicator`].

use nexar_core::{NexarError, Result};

use crate::collectives::config::{
    AllReduceAlgorithm, BroadcastAlgorithm, CollectiveConfig, CollectiveCtx, DEFAULT_RHD_MAX_BYTES,
};
use crate::collectives::exchange::{
    all_gather_var, all_to_all_bytes, gather_bytes, recursive_doubling_all_gather,
    recursive_halving_reduce_scatter, rhd_all_reduce, scatter_bytes,
};
use crate::collectives::ring::{ring_all_reduce, ring_reduce, scatter_allgather_broadcast};
use crate::collectives::tree::{
    binomial_broadcast, binomial_reduce, dissemination_barrier, exclusive_scan, inclusive_scan,
};
use crate::comm::communicator::Communicator;
use crate::comm::wire::MsgKind;
use crate::compression::{CompressedTensor, GradientCompressor};
use crate::device::checked_byte_len;
use crate::rank::Rank;
use crate::reduction::{DataType, Element, ReduceOp, reduce_bytes, scale_by_inv_world_size};

impl Communicator {
    pub(super) fn open_collective_ctx(&self) -> Result<CollectiveCtx<'_>> {
        if self.is_closed() {
            return Err(NexarError::Closed);
        }
        let seq = self.next_collective_seq();
        CollectiveCtx::new(
            self.root_arc(),
            self.comm_id(),
            self.comm_members(),
            self.rank().get(),
            seq,
            self.io_timeout(),
            MsgKind::Collective,
        )
    }

    pub(super) fn validate_root(&self, root: Rank) -> Result<u32> {
        let _ = Rank::checked_new(root.get(), self.world_size())?;
        Ok(root.get())
    }

    fn check_equal_len(a: usize, b: usize, op: &str) -> Result<()> {
        if a != b {
            return Err(NexarError::InvalidConfig(format!(
                "{op} length mismatch: send {a} vs recv {b}"
            )));
        }
        Ok(())
    }

    fn check_world_mul(per_rank: usize, total: usize, world_size: u32, op: &str) -> Result<()> {
        let expected = per_rank
            .checked_mul(world_size as usize)
            .ok_or_else(|| NexarError::InvalidConfig(format!("{op} buffer size overflow")))?;
        if total != expected {
            return Err(NexarError::InvalidConfig(format!(
                "{op} expected {expected} elements for world_size {world_size}, got {total}"
            )));
        }
        Ok(())
    }

    /// Synchronizes all ranks in this communicator via a dissemination barrier.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`], [`NexarError::PeerDisconnected`], timeout, or transport errors.
    pub async fn barrier(&self) -> Result<()> {
        let _guard = self.collective_lock().lock().await;
        let mut ctx = self.open_collective_ctx()?;
        dissemination_barrier(&mut ctx).await
    }

    /// Broadcasts `buf` from `root` to every rank using default algorithm selection.
    ///
    /// # Errors
    ///
    /// Returns config, closed, disconnected, timeout, or transport errors.
    pub async fn broadcast_slice<T: Element>(&self, buf: &mut [T], root: Rank) -> Result<()> {
        self.broadcast_slice_with(buf, root, &CollectiveConfig::default())
            .await
    }

    /// Broadcasts `buf` from `root` using the algorithm policy in `cfg`.
    ///
    /// # Errors
    ///
    /// Returns config, closed, disconnected, timeout, or transport errors.
    pub async fn broadcast_slice_with<T: Element>(
        &self,
        buf: &mut [T],
        root: Rank,
        cfg: &CollectiveConfig,
    ) -> Result<()> {
        let root_r = self.validate_root(root)?;
        let _guard = self.collective_lock().lock().await;
        let mut ctx = self.open_collective_ctx()?;
        let mut raw = T::encode_slice(buf);
        match cfg.pick_broadcast(raw.len()) {
            BroadcastAlgorithm::BinomialTree | BroadcastAlgorithm::Auto => {
                binomial_broadcast(&mut ctx, &mut raw, root_r).await?;
            }
            BroadcastAlgorithm::ScatterAllgather => {
                scatter_allgather_broadcast(
                    &mut ctx,
                    &mut raw,
                    root_r,
                    T::DATA_TYPE.size_in_bytes(),
                )
                .await?;
            }
        }
        T::decode_slice_into(&raw, buf)
    }

    /// Reduces `send` across all ranks using `op`, storing the result in `recv` on `root`.
    ///
    /// # Errors
    ///
    /// Returns config, closed, disconnected, timeout, or transport errors.
    pub async fn reduce_slice<T: Element>(
        &self,
        send: &[T],
        recv: &mut [T],
        op: ReduceOp,
        root: Rank,
    ) -> Result<()> {
        let root_r = self.validate_root(root)?;
        Self::check_equal_len(send.len(), recv.len(), "reduce_slice")?;
        let _guard = self.collective_lock().lock().await;
        let mut ctx = self.open_collective_ctx()?;
        let send_raw = T::encode_slice(send);
        let mut recv_raw = vec![0u8; send_raw.len()];
        if send_raw.len() >= DEFAULT_RHD_MAX_BYTES && self.world_size() > 1 {
            ring_reduce(&mut ctx, &send_raw, &mut recv_raw, T::DATA_TYPE, op, root_r).await?;
        } else {
            binomial_reduce(&mut ctx, &send_raw, &mut recv_raw, T::DATA_TYPE, op, root_r).await?;
        }
        if self.rank().get() == root_r {
            T::decode_slice_into(&recv_raw, recv)?;
        }
        Ok(())
    }

    /// Reduces `send` across all ranks with `op` and writes the full result to `recv` on every rank.
    ///
    /// # Errors
    ///
    /// Returns config, closed, disconnected, timeout, or transport errors.
    pub async fn all_reduce_slice<T: Element>(
        &self,
        send: &[T],
        recv: &mut [T],
        op: ReduceOp,
    ) -> Result<()> {
        self.all_reduce_slice_with(send, recv, op, &CollectiveConfig::default())
            .await
    }

    /// Reduces `send` across all ranks using the algorithm policy in `cfg`.
    ///
    /// # Errors
    ///
    /// Returns config, closed, disconnected, timeout, or transport errors.
    pub async fn all_reduce_slice_with<T: Element>(
        &self,
        send: &[T],
        recv: &mut [T],
        op: ReduceOp,
        cfg: &CollectiveConfig,
    ) -> Result<()> {
        Self::check_equal_len(send.len(), recv.len(), "all_reduce_slice")?;
        let _guard = self.collective_lock().lock().await;
        let mut ctx = self.open_collective_ctx()?;
        let send_raw = T::encode_slice(send);
        let mut recv_raw = vec![0u8; send_raw.len()];
        match cfg.pick_all_reduce(send_raw.len()) {
            AllReduceAlgorithm::Ring => {
                ring_all_reduce(&mut ctx, &send_raw, &mut recv_raw, T::DATA_TYPE, op).await?;
            }
            AllReduceAlgorithm::RecursiveHalvingDoubling | AllReduceAlgorithm::Auto => {
                rhd_all_reduce(&mut ctx, &send_raw, &mut recv_raw, T::DATA_TYPE, op).await?;
            }
        }
        T::decode_slice_into(&recv_raw, recv)
    }

    /// Gathers `send` from every rank into `recv` (ordered by rank) on every rank.
    ///
    /// # Errors
    ///
    /// Returns config, closed, disconnected, timeout, or transport errors.
    pub async fn all_gather_slice<T: Element>(&self, send: &[T], recv: &mut [T]) -> Result<()> {
        Self::check_world_mul(
            send.len(),
            recv.len(),
            self.world_size(),
            "all_gather_slice",
        )?;
        let _guard = self.collective_lock().lock().await;
        let mut ctx = self.open_collective_ctx()?;
        let send_raw = T::encode_slice(send);
        let recv_len = checked_byte_len(recv.len(), T::DATA_TYPE)?;
        let mut recv_raw = vec![0u8; recv_len];
        recursive_doubling_all_gather(&mut ctx, &send_raw, &mut recv_raw).await?;
        T::decode_slice_into(&recv_raw, recv)
    }

    /// Reduces `send` across all ranks and scatters chunk `r` into `recv` on rank `r`.
    ///
    /// Requires `send.len() == recv.len() * world_size`.
    ///
    /// # Errors
    ///
    /// Returns config, closed, disconnected, timeout, or transport errors.
    pub async fn reduce_scatter_slice<T: Element>(
        &self,
        send: &[T],
        recv: &mut [T],
        op: ReduceOp,
    ) -> Result<()> {
        Self::check_world_mul(
            recv.len(),
            send.len(),
            self.world_size(),
            "reduce_scatter_slice",
        )?;
        let _guard = self.collective_lock().lock().await;
        let mut ctx = self.open_collective_ctx()?;
        let send_raw = T::encode_slice(send);
        let recv_len = checked_byte_len(recv.len(), T::DATA_TYPE)?;
        let mut recv_raw = vec![0u8; recv_len];
        recursive_halving_reduce_scatter(&mut ctx, &send_raw, &mut recv_raw, T::DATA_TYPE, op)
            .await?;
        T::decode_slice_into(&recv_raw, recv)
    }

    /// Scatters equal chunks from `send` on `root` into `recv` on each rank.
    ///
    /// # Errors
    ///
    /// Returns config, closed, disconnected, timeout, or transport errors.
    pub async fn scatter_slice<T: Element>(
        &self,
        send: &[T],
        recv: &mut [T],
        root: Rank,
    ) -> Result<()> {
        let root_r = self.validate_root(root)?;
        if self.rank().get() == root_r {
            Self::check_world_mul(recv.len(), send.len(), self.world_size(), "scatter_slice")?;
        }
        let _guard = self.collective_lock().lock().await;
        let mut ctx = self.open_collective_ctx()?;
        let send_raw = if self.rank().get() == root_r {
            T::encode_slice(send)
        } else {
            Vec::new()
        };
        let recv_len = checked_byte_len(recv.len(), T::DATA_TYPE)?;
        let mut recv_raw = vec![0u8; recv_len];
        scatter_bytes(&mut ctx, &send_raw, &mut recv_raw, root_r).await?;
        T::decode_slice_into(&recv_raw, recv)
    }

    /// Gathers `send` from every rank into `recv` on `root`.
    ///
    /// # Errors
    ///
    /// Returns config, closed, disconnected, timeout, or transport errors.
    pub async fn gather_slice<T: Element>(
        &self,
        send: &[T],
        recv: &mut [T],
        root: Rank,
    ) -> Result<()> {
        let root_r = self.validate_root(root)?;
        if self.rank().get() == root_r {
            Self::check_world_mul(send.len(), recv.len(), self.world_size(), "gather_slice")?;
        }
        let _guard = self.collective_lock().lock().await;
        let mut ctx = self.open_collective_ctx()?;
        let send_raw = T::encode_slice(send);
        let mut recv_raw = if self.rank().get() == root_r {
            vec![0u8; checked_byte_len(recv.len(), T::DATA_TYPE)?]
        } else {
            Vec::new()
        };
        gather_bytes(&mut ctx, &send_raw, &mut recv_raw, root_r).await?;
        if self.rank().get() == root_r {
            T::decode_slice_into(&recv_raw, recv)?;
        }
        Ok(())
    }

    /// Exchanges distinct equal-sized slices between every pair of ranks.
    ///
    /// # Errors
    ///
    /// Returns config, closed, disconnected, timeout, or transport errors.
    pub async fn all_to_all_slice<T: Element>(&self, send: &[T], recv: &mut [T]) -> Result<()> {
        Self::check_equal_len(send.len(), recv.len(), "all_to_all_slice")?;
        let n = self.world_size() as usize;
        if n == 0 || !send.len().is_multiple_of(n) {
            return Err(NexarError::InvalidConfig(format!(
                "all_to_all_slice length {} is not divisible by world_size {n}",
                send.len()
            )));
        }
        let _guard = self.collective_lock().lock().await;
        let mut ctx = self.open_collective_ctx()?;
        let send_raw = T::encode_slice(send);
        let mut recv_raw = vec![0u8; send_raw.len()];
        let chunk_bytes = checked_byte_len(send.len() / n, T::DATA_TYPE)?;
        all_to_all_bytes(&mut ctx, &send_raw, &mut recv_raw, chunk_bytes).await?;
        T::decode_slice_into(&recv_raw, recv)
    }

    /// Computes inclusive prefix reduction across ranks `0..=self.rank()`.
    ///
    /// # Errors
    ///
    /// Returns config, closed, disconnected, timeout, or transport errors.
    pub async fn scan_slice<T: Element>(
        &self,
        send: &[T],
        recv: &mut [T],
        op: ReduceOp,
    ) -> Result<()> {
        Self::check_equal_len(send.len(), recv.len(), "scan_slice")?;
        let _guard = self.collective_lock().lock().await;
        let mut ctx = self.open_collective_ctx()?;
        let send_raw = T::encode_slice(send);
        let mut recv_raw = vec![0u8; send_raw.len()];
        inclusive_scan(&mut ctx, &send_raw, &mut recv_raw, T::DATA_TYPE, op).await?;
        T::decode_slice_into(&recv_raw, recv)
    }

    /// Computes exclusive prefix reduction across ranks `0..self.rank()`, seeding rank 0 with identity.
    ///
    /// # Errors
    ///
    /// Returns config, closed, disconnected, timeout, or transport errors.
    pub async fn exclusive_scan_slice<T: Element>(
        &self,
        send: &[T],
        recv: &mut [T],
        op: ReduceOp,
    ) -> Result<()> {
        Self::check_equal_len(send.len(), recv.len(), "exclusive_scan_slice")?;
        let _guard = self.collective_lock().lock().await;
        let mut ctx = self.open_collective_ctx()?;
        let send_raw = T::encode_slice(send);
        let mut recv_raw = vec![0u8; send_raw.len()];
        exclusive_scan(&mut ctx, &send_raw, &mut recv_raw, T::DATA_TYPE, op).await?;
        T::decode_slice_into(&recv_raw, recv)
    }

    /// Compresses `input` with `compressor`, performs variable-length all-gather, and reduces
    /// all ranks' reconstructed tensors into `out` using `op`.
    ///
    /// # Errors
    ///
    /// Returns config, decode, closed, disconnected, timeout, or transport errors.
    pub async fn compressed_all_reduce(
        &self,
        input: &[f32],
        out: &mut [f32],
        op: ReduceOp,
        compressor: &mut dyn GradientCompressor,
    ) -> Result<()> {
        Self::check_equal_len(input.len(), out.len(), "compressed_all_reduce")?;
        let compressed = compressor.compress(input)?;
        let encoded = compressed.encode()?;
        let _guard = self.collective_lock().lock().await;
        let mut ctx = self.open_collective_ctx()?;
        let gathered = all_gather_var(&mut ctx, encoded).await?;
        if input.is_empty() {
            return Ok(());
        }
        let mut acc_f32 = vec![0.0_f32; input.len()];
        let mut acc_raw = Vec::new();
        let mut tmp_f32 = vec![0.0_f32; input.len()];
        let combine = op.combine_op();

        for (idx, payload) in gathered.iter().enumerate() {
            let tensor = CompressedTensor::decode(payload)?;
            if tensor.total_len != input.len() {
                return Err(NexarError::DecodeFailed(format!(
                    "compressed_all_reduce rank {idx} total_len {} != {}",
                    tensor.total_len,
                    input.len()
                )));
            }
            compressor.decompress(&tensor, &mut tmp_f32)?;
            let tmp_raw = f32::encode_slice(&tmp_f32);
            if idx == 0 {
                acc_raw = tmp_raw;
            } else {
                reduce_bytes(&mut acc_raw, &tmp_raw, DataType::F32, combine)?;
            }
        }
        if op == ReduceOp::Avg {
            scale_by_inv_world_size(&mut acc_raw, DataType::F32, self.world_size())?;
        }
        f32::decode_slice_into(&acc_raw, &mut acc_f32)?;
        out.copy_from_slice(&acc_f32);
        Ok(())
    }
}
