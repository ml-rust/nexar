use nexar::types::{DataType, Rank, ReduceOp};

use super::host;
use crate::comm::HierarchicalComm;
use crate::error::{NcclCommError, Result};

/// Hierarchical reduce to a single global root rank.
///
/// Each node reduces to its lead, the leads reduce to the lead of the root's
/// node, and that node broadcasts the result when its lead is not the root.
/// Only the root's buffer holds the result. The other buffers are scratch.
///
/// # Safety
/// `ptr` must be a valid GPU device pointer for `count * dtype.size_in_bytes()` bytes.
pub async unsafe fn hierarchical_reduce(
    comm: &HierarchicalComm,
    ptr: u64,
    count: usize,
    dtype: DataType,
    op: ReduceOp,
    root: Rank,
) -> Result<()> {
    let (root_node, root_local) = comm.locate(root)?;
    if comm.is_single_node() {
        return comm
            .on_gpu(move |nccl| unsafe { nccl.reduce_inplace(ptr, count, dtype, op, root_local) })
            .await;
    }

    let lead = comm.is_lead();
    let bytes = if lead {
        count * dtype.size_in_bytes()
    } else {
        0
    };
    let mut data = comm
        .on_gpu(move |nccl| unsafe {
            nccl.reduce_inplace(ptr, count, dtype, op, 0)?;
            host::read(nccl, ptr, bytes)
        })
        .await?;
    if lead {
        let rail = host::rail(comm)?;
        unsafe {
            rail.reduce(
                data.as_mut_ptr() as u64,
                count,
                dtype,
                op,
                root_node as Rank,
            )
        }
        .await
        .map_err(NcclCommError::Nexar)?;
    }
    if root_node == comm.topology().node_idx {
        comm.on_gpu(move |nccl| unsafe {
            host::write(nccl, ptr, &data)?;
            if root_local != 0 {
                nccl.broadcast_inplace(ptr, count, dtype, 0)?;
            }
            Ok(())
        })
        .await?;
    }
    Ok(())
}
