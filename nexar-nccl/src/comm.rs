use std::sync::Arc;

use nexar::NexarClient;
use nexar::types::{DataType, Rank, ReduceOp};

use crate::error::{NcclCommError, Result};
use crate::group::{NcclGroup, run_blocking};
use crate::topology::NodeTopology;

/// Hierarchical communicator combining NCCL intra-node with nexar inter-node.
///
/// For single-node clusters, all operations delegate directly to NCCL.
/// For multi-node clusters, the 2D decomposition splits work between:
/// - NCCL for same-node GPU-GPU (NVLink/PCIe speed)
/// - nexar for cross-node (QUIC/RDMA)
///
/// # Cancellation
///
/// Dropping the future of a collective does not stop work that is already on
/// the GPU. Keep the buffers until every rank is done.
///
/// # Shutdown
///
/// [`NexarClient::shutdown`] needs sole ownership of the client. Drop this
/// communicator first, then take the client with [`Arc::into_inner`] and
/// call `shutdown` on every rank before exit.
pub struct HierarchicalComm {
    /// The full nexar client (all ranks).
    nexar: Arc<NexarClient>,
    /// The ranks of this local index, one per node with that many GPUs, by
    /// node index. `None` on single-node clusters.
    rail: Option<NexarClient>,
    /// Intra-node NCCL group.
    nccl: Arc<NcclGroup>,
    /// Topology information.
    topo: NodeTopology,
}

impl HierarchicalComm {
    pub(crate) fn new(
        nexar: Arc<NexarClient>,
        rail: Option<NexarClient>,
        nccl: NcclGroup,
        topo: NodeTopology,
    ) -> Self {
        Self {
            nexar,
            rail,
            nccl: Arc::new(nccl),
            topo,
        }
    }

    /// Global rank of this process.
    pub fn rank(&self) -> Rank {
        self.nexar.rank()
    }

    /// Global world size.
    pub fn world_size(&self) -> u32 {
        self.nexar.world_size()
    }

    /// Number of nodes in the cluster.
    pub fn num_nodes(&self) -> usize {
        self.topo.num_nodes
    }

    /// Number of GPUs on this node.
    pub fn local_world_size(&self) -> usize {
        self.topo.local_world_size()
    }

    /// This rank's local index on its node.
    pub fn local_rank(&self) -> usize {
        self.topo.local_rank_idx
    }

    /// Whether this rank is the lead for its node.
    pub fn is_lead(&self) -> bool {
        self.topo.is_lead()
    }

    /// Whether this is a single-node cluster.
    pub fn is_single_node(&self) -> bool {
        self.topo.is_single_node()
    }

    /// Reference to the NCCL group.
    pub fn nccl(&self) -> &NcclGroup {
        &self.nccl
    }

    /// Reference to the inter-node nexar client (only available on lead ranks).
    pub fn inter_node(&self) -> Option<&NexarClient> {
        self.rail.as_ref().filter(|_| self.is_lead())
    }

    /// The ranks of this local index on every node, by node index. `None` on
    /// single-node clusters.
    pub fn rail(&self) -> Option<&NexarClient> {
        self.rail.as_ref()
    }

    /// The node of a global rank, and its local index there.
    pub(crate) fn locate(&self, rank: Rank) -> Result<(usize, usize)> {
        self.topo.locate(rank).ok_or(NcclCommError::InvalidRank {
            rank,
            world_size: self.world_size(),
        })
    }

    /// Reference to the full nexar client.
    pub fn nexar(&self) -> &NexarClient {
        &self.nexar
    }

    /// Reference to the topology.
    pub fn topology(&self) -> &NodeTopology {
        &self.topo
    }

    /// Queue `work` on the GPU and wait until the stream has finished it.
    pub(crate) async fn on_gpu<T: Send + 'static>(
        &self,
        work: impl FnOnce(&NcclGroup) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let nccl = Arc::clone(&self.nccl);
        run_blocking(move || {
            let out = work(&nccl);
            // Also after an error: the GPU may still use the host buffers.
            nccl.synchronize()?;
            out
        })
        .await
    }

    /// Synchronize the CUDA stream.
    pub fn synchronize(&self) -> Result<()> {
        self.nccl.synchronize()
    }

    // ========================================================================
    // Collective operations
    // ========================================================================

    /// Hierarchical allreduce in-place.
    ///
    /// # Safety
    /// `ptr` must be a valid GPU device pointer for `count * dtype.size_in_bytes()` bytes.
    pub async unsafe fn allreduce(
        &self,
        ptr: u64,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
    ) -> Result<()> {
        unsafe { crate::collective::hierarchical_allreduce(self, ptr, count, dtype, op).await }
    }

    /// Hierarchical broadcast from a global root rank.
    ///
    /// # Safety
    /// `ptr` must be a valid GPU device pointer for `count * dtype.size_in_bytes()` bytes.
    pub async unsafe fn broadcast(
        &self,
        ptr: u64,
        count: usize,
        dtype: DataType,
        root: Rank,
    ) -> Result<()> {
        unsafe { crate::collective::hierarchical_broadcast(self, ptr, count, dtype, root).await }
    }

    /// Hierarchical allgather.
    ///
    /// # Safety
    /// - `send_ptr`: `count * dtype.size_in_bytes()` bytes.
    /// - `recv_ptr`: `count * world_size * dtype.size_in_bytes()` bytes.
    pub async unsafe fn allgather(
        &self,
        send_ptr: u64,
        recv_ptr: u64,
        count: usize,
        dtype: DataType,
    ) -> Result<()> {
        unsafe {
            crate::collective::hierarchical_allgather(self, send_ptr, recv_ptr, count, dtype).await
        }
    }

    /// Hierarchical reduce to a global root rank.
    ///
    /// # Safety
    /// `ptr` must be a valid GPU device pointer for `count * dtype.size_in_bytes()` bytes.
    pub async unsafe fn reduce(
        &self,
        ptr: u64,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
        root: Rank,
    ) -> Result<()> {
        unsafe { crate::collective::hierarchical_reduce(self, ptr, count, dtype, op, root).await }
    }

    /// Hierarchical reduce-scatter: rank `i` receives the `i`-th chunk.
    /// `send_ptr` holds the whole reduction afterwards.
    ///
    /// # Safety
    /// - `send_ptr`: `count * world_size * dtype.size_in_bytes()` bytes.
    /// - `recv_ptr`: `count * dtype.size_in_bytes()` bytes.
    /// - The two must not overlap.
    pub async unsafe fn reduce_scatter(
        &self,
        send_ptr: u64,
        recv_ptr: u64,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
    ) -> Result<()> {
        unsafe {
            crate::collective::hierarchical_reduce_scatter(
                self, send_ptr, recv_ptr, count, dtype, op,
            )
            .await
        }
    }

    /// Hierarchical barrier.
    pub async fn barrier(&self) -> Result<()> {
        crate::collective::hierarchical_barrier(self).await
    }
}
