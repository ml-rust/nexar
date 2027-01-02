//! Collective algorithm selection configuration and internal execution context.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use nexar_core::{NexarError, Priority, Result, TrafficClass};

use crate::comm::forward::{CommRoot, OutboundFrame};
use crate::comm::wire::{MsgKind, pack_collective_tag};
use crate::rank::Rank;

/// Default payload threshold (256 KiB) below which `Auto` selects recursive halving-doubling.
pub const DEFAULT_RHD_MAX_BYTES: usize = 256 * 1024;

/// Default payload threshold (64 KiB) above which `Auto` broadcasts via scatter-allgather.
pub const DEFAULT_BROADCAST_SCATTER_MIN_BYTES: usize = 64 * 1024;

/// Algorithm strategy for [`crate::Communicator::all_reduce_slice_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AllReduceAlgorithm {
    /// Selects `RecursiveHalvingDoubling` for small/medium payloads and `Ring` for large payloads.
    #[default]
    Auto,
    /// Bandwidth-optimal ring reduce-scatter followed by ring all-gather.
    Ring,
    /// Latency-optimal recursive halving-doubling with non-power-of-2 fold/unfold.
    RecursiveHalvingDoubling,
}

/// Algorithm strategy for [`crate::Communicator::broadcast_slice_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BroadcastAlgorithm {
    /// Selects `BinomialTree` for small payloads and `ScatterAllgather` for large payloads.
    #[default]
    Auto,
    /// Latency-optimal binomial tree broadcast.
    BinomialTree,
    /// Bandwidth-optimal scatter followed by ring all-gather.
    ScatterAllgather,
}

/// Tuning thresholds and algorithm selection for cluster collectives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CollectiveConfig {
    /// Algorithm used by all-reduce.
    pub all_reduce_algorithm: AllReduceAlgorithm,
    /// Algorithm used by broadcast.
    pub broadcast_algorithm: BroadcastAlgorithm,
    /// Maximum byte length for `Auto` to pick recursive halving-doubling in all-reduce.
    pub rhd_max_bytes: usize,
    /// Minimum byte length for `Auto` to pick scatter-allgather in broadcast.
    pub broadcast_scatter_min_bytes: usize,
}

impl Default for CollectiveConfig {
    fn default() -> Self {
        Self {
            all_reduce_algorithm: AllReduceAlgorithm::Auto,
            broadcast_algorithm: BroadcastAlgorithm::Auto,
            rhd_max_bytes: DEFAULT_RHD_MAX_BYTES,
            broadcast_scatter_min_bytes: DEFAULT_BROADCAST_SCATTER_MIN_BYTES,
        }
    }
}

impl CollectiveConfig {
    /// Resolves the concrete all-reduce algorithm for `payload_bytes`.
    #[must_use]
    pub const fn pick_all_reduce(self, payload_bytes: usize) -> AllReduceAlgorithm {
        match self.all_reduce_algorithm {
            AllReduceAlgorithm::Auto => {
                if payload_bytes <= self.rhd_max_bytes {
                    AllReduceAlgorithm::RecursiveHalvingDoubling
                } else {
                    AllReduceAlgorithm::Ring
                }
            }
            explicit => explicit,
        }
    }

    /// Resolves the concrete broadcast algorithm for `payload_bytes`.
    #[must_use]
    pub const fn pick_broadcast(self, payload_bytes: usize) -> BroadcastAlgorithm {
        match self.broadcast_algorithm {
            BroadcastAlgorithm::Auto => {
                if payload_bytes >= self.broadcast_scatter_min_bytes {
                    BroadcastAlgorithm::ScatterAllgather
                } else {
                    BroadcastAlgorithm::BinomialTree
                }
            }
            explicit => explicit,
        }
    }
}

/// Per-invocation collective framing context with deterministic `(seq, step)` tags.
pub(crate) struct CollectiveCtx<'a> {
    pub(crate) root: &'a Arc<CommRoot>,
    pub(crate) comm_id: u64,
    pub(crate) members: &'a [Rank],
    pub(crate) local_rank: u32,
    pub(crate) world_size: u32,
    pub(crate) seq: u64,
    pub(crate) step_counter: u32,
    pub(crate) io_timeout: Duration,
    pub(crate) msg_kind: MsgKind,
}

impl<'a> CollectiveCtx<'a> {
    pub(crate) fn new(
        root: &'a Arc<CommRoot>,
        comm_id: u64,
        members: &'a [Rank],
        local_rank: u32,
        seq: u64,
        io_timeout: Duration,
        msg_kind: MsgKind,
    ) -> Result<Self> {
        let world_size = u32::try_from(members.len())
            .map_err(|_| NexarError::InvalidConfig("communicator world_size exceeds u32".into()))?;
        Ok(Self {
            root,
            comm_id,
            members,
            local_rank,
            world_size,
            seq,
            step_counter: 0,
            io_timeout,
            msg_kind,
        })
    }

    pub(crate) fn next_step(&mut self) -> u32 {
        let s = self.step_counter;
        self.step_counter = self.step_counter.wrapping_add(1);
        s
    }

    fn resolve_root_rank(&self, comm_rank: u32) -> Result<Rank> {
        let idx = usize::try_from(comm_rank).map_err(|_| {
            NexarError::InvalidConfig(format!("rank {comm_rank} does not fit in usize"))
        })?;
        self.members.get(idx).copied().ok_or_else(|| {
            NexarError::InvalidConfig(format!(
                "rank {comm_rank} out of bounds for world_size {}",
                self.world_size
            ))
        })
    }

    pub(crate) async fn send_step(
        &self,
        dst_comm_rank: u32,
        step: u32,
        payload: Bytes,
    ) -> Result<()> {
        let dst_root = self.resolve_root_rank(dst_comm_rank)?;
        let (class, priority) = self.msg_kind.transport_class_and_priority();
        self.root
            .send_frame(OutboundFrame {
                comm_id: self.comm_id,
                msg_kind: self.msg_kind,
                dst_rank: dst_root,
                tag: pack_collective_tag(self.seq, step),
                payload,
                class,
                priority,
            })
            .await
    }

    pub(crate) async fn recv_step(&self, src_comm_rank: u32, step: u32) -> Result<Bytes> {
        let src_root = self.resolve_root_rank(src_comm_rank)?;
        self.root
            .recv_frame_timeout(
                self.comm_id,
                self.msg_kind,
                src_root.get(),
                pack_collective_tag(self.seq, step),
                self.io_timeout,
            )
            .await
    }

    pub(crate) async fn exchange_step(
        &self,
        peer_comm_rank: u32,
        step: u32,
        payload: Bytes,
    ) -> Result<Bytes> {
        let send_fut = self.send_step(peer_comm_rank, step, payload);
        let recv_fut = self.recv_step(peer_comm_rank, step);
        let ((), received) = tokio::try_join!(send_fut, recv_fut)?;
        Ok(received)
    }

    #[allow(dead_code)]
    pub(crate) fn traffic_class(&self) -> (TrafficClass, Priority) {
        self.msg_kind.transport_class_and_priority()
    }
}

/// Computes the element range `(start, end)` for chunk `chunk_idx` in a contiguous uneven partition.
#[must_use]
pub(crate) fn chunk_elem_range(chunk_idx: u32, total_elems: usize, parts: u32) -> (usize, usize) {
    let p = usize::try_from(parts).unwrap_or(1).max(1);
    let idx = usize::try_from(chunk_idx).unwrap_or(0);
    let base = total_elems / p;
    let rem = total_elems % p;
    let start = idx * base + idx.min(rem);
    let len = base + usize::from(idx < rem);
    (start, start + len)
}

/// Computes the byte range `(start_byte, end_byte)` for a contiguous range of chunks `[c_start, c_end)`.
#[must_use]
pub(crate) fn chunk_span_byte_range(
    c_start: u32,
    c_end: u32,
    total_elems: usize,
    parts: u32,
    elem_size: usize,
) -> (usize, usize) {
    let (s, _) = chunk_elem_range(c_start, total_elems, parts);
    let (e, _) = chunk_elem_range(c_end, total_elems, parts);
    (s.saturating_mul(elem_size), e.saturating_mul(elem_size))
}

/// Returns the largest power of two less than or equal to `n` (for `n >= 1`).
#[must_use]
pub(crate) const fn highest_pow2_le(n: u32) -> u32 {
    if n <= 1 {
        1
    } else {
        1u32 << (31 - n.leading_zeros())
    }
}

/// Checks exact byte length of a received collective chunk.
pub(crate) fn check_recv_len(got: usize, expected: usize, op: &str) -> Result<()> {
    if got != expected {
        return Err(NexarError::DecodeFailed(format!(
            "{op} received {got} bytes, expected {expected}"
        )));
    }
    Ok(())
}
