//! Hierarchical 2D communicator combining intra-node GPU collectives with `nexar-cluster`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use nexar_cluster::{Communicator, Rank};
use nexar_core::{NexarError, Result};

use crate::backend::GpuCollectiveBackend;
use crate::topology::{NodeTopology, discover_topology};

/// Hierarchical communicator using a [`GpuCollectiveBackend`] inside each node and
/// [`Communicator`] across node leads.
pub struct HierarchicalComm {
    world: Arc<Communicator>,
    rail: Option<Communicator>,
    gpu: Arc<dyn GpuCollectiveBackend>,
    topo: NodeTopology,
    reduce_scatter_seq: AtomicU64,
}

/// Forms a [`HierarchicalComm`] by discovering node topology and splitting an inter-node rail.
///
/// Every rank in `world` must call this collectively.
///
/// # Errors
///
/// Returns [`NexarError::InvalidConfig`] when `gpu`'s local rank or group size mismatches the
/// discovered topology, or any discovery/split error from `nexar-cluster`.
pub async fn form_hierarchical_comm(
    world: Arc<Communicator>,
    node_name: &str,
    gpu: Arc<dyn GpuCollectiveBackend>,
) -> Result<HierarchicalComm> {
    let topo = discover_topology(&world, node_name).await?;
    if gpu.local_rank() != topo.local_rank_idx {
        return Err(NexarError::InvalidConfig(format!(
            "GPU local_rank {} does not match topology local_rank_idx {}",
            gpu.local_rank(),
            topo.local_rank_idx
        )));
    }
    if gpu.local_world_size() != topo.local_world_size() {
        return Err(NexarError::InvalidConfig(format!(
            "GPU local_world_size {} does not match topology local_world_size {}",
            gpu.local_world_size(),
            topo.local_world_size()
        )));
    }

    let rail = if topo.is_single_node() {
        None
    } else {
        let color = u32::try_from(topo.local_rank_idx)
            .map_err(|_| NexarError::InvalidConfig("local_rank_idx exceeds u32".into()))?;
        let key = i32::try_from(topo.node_idx)
            .map_err(|_| NexarError::InvalidConfig("node_idx exceeds i32".into()))?;
        world.split(Some(color), key).await?
    };

    Ok(HierarchicalComm {
        world,
        rail,
        gpu,
        topo,
        reduce_scatter_seq: AtomicU64::new(0),
    })
}

impl HierarchicalComm {
    /// Returns this process's global rank in the world communicator.
    #[must_use]
    pub fn rank(&self) -> Rank {
        self.world.rank()
    }

    /// Returns the total number of ranks across all nodes.
    #[must_use]
    pub fn world_size(&self) -> u32 {
        self.world.world_size()
    }

    /// Returns the number of nodes in the cluster.
    #[must_use]
    pub const fn num_nodes(&self) -> usize {
        self.topo.num_nodes
    }

    /// Returns the number of local GPUs on this node.
    #[must_use]
    pub fn local_world_size(&self) -> usize {
        self.topo.local_world_size()
    }

    /// Returns this rank's local GPU index on its node.
    #[must_use]
    pub const fn local_rank(&self) -> usize {
        self.topo.local_rank_idx
    }

    /// Returns `true` when this rank is the lead rank for its node.
    #[must_use]
    pub fn is_lead(&self) -> bool {
        self.topo.is_lead()
    }

    /// Returns `true` when all ranks reside on a single node.
    #[must_use]
    pub fn is_single_node(&self) -> bool {
        self.topo.is_single_node()
    }

    /// Returns the intra-node GPU backend handle.
    #[must_use]
    pub fn gpu(&self) -> &Arc<dyn GpuCollectiveBackend> {
        &self.gpu
    }

    /// Returns the cross-node rail communicator for lead ranks, if multi-node.
    #[must_use]
    pub fn inter_node(&self) -> Option<&Communicator> {
        self.rail.as_ref().filter(|_| self.is_lead())
    }

    /// Returns the rail communicator shared by ranks with the same `local_rank`, if multi-node.
    #[must_use]
    pub fn rail(&self) -> Option<&Communicator> {
        self.rail.as_ref()
    }

    /// Returns the underlying world communicator.
    #[must_use]
    pub fn world(&self) -> &Arc<Communicator> {
        &self.world
    }

    /// Returns the discovered [`NodeTopology`].
    #[must_use]
    pub fn topology(&self) -> &NodeTopology {
        &self.topo
    }

    /// Synchronizes the intra-node GPU backend.
    ///
    /// # Errors
    ///
    /// Returns backend synchronization errors when applicable.
    pub fn synchronize(&self) -> Result<()> {
        self.gpu.synchronize()
    }

    pub(crate) fn locate(&self, rank: Rank) -> Result<(usize, usize)> {
        self.topo.locate(rank).ok_or_else(|| {
            NexarError::InvalidConfig(format!(
                "rank {rank} is out of bounds for world_size {}",
                self.world_size()
            ))
        })
    }

    pub(crate) fn require_lead_rail(&self) -> Result<&Communicator> {
        self.rail
            .as_ref()
            .ok_or_else(|| NexarError::InvalidConfig("missing inter-node rail communicator".into()))
    }

    pub(crate) fn next_reduce_scatter_seq(&self) -> u64 {
        self.reduce_scatter_seq.fetch_add(1, Ordering::Relaxed)
    }
}
