use crate::comm::HierarchicalComm;
use crate::error::{NcclCommError, Result};

/// Hierarchical barrier: finish the work queued on this GPU, then wait for
/// every rank of the cluster.
pub async fn hierarchical_barrier(comm: &HierarchicalComm) -> Result<()> {
    comm.on_gpu(|_| Ok(())).await?;
    comm.nexar().barrier().await.map_err(NcclCommError::Nexar)
}
