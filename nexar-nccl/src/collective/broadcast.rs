use nexar::types::{DataType, Rank};

use super::host;
use crate::comm::HierarchicalComm;
use crate::error::{NcclCommError, Result};

/// Hierarchical broadcast from a global root rank.
///
/// The root's node broadcasts to its own GPUs, its lead sends to the other
/// leads, and those broadcast to their GPUs.
///
/// # Safety
/// `ptr` must be a valid GPU device pointer for `count * dtype.size_in_bytes()` bytes.
pub async unsafe fn hierarchical_broadcast(
    comm: &HierarchicalComm,
    ptr: u64,
    count: usize,
    dtype: DataType,
    root: Rank,
) -> Result<()> {
    let (root_node, root_local) = comm.locate(root)?;
    let has_data = root_node == comm.topology().node_idx;
    let sends = comm.is_lead() && !comm.is_single_node();
    let bytes = if sends {
        count * dtype.size_in_bytes()
    } else {
        0
    };

    let mut data = vec![0u8; bytes];
    if has_data {
        data = comm
            .on_gpu(move |nccl| unsafe {
                nccl.broadcast_inplace(ptr, count, dtype, root_local)?;
                host::read(nccl, ptr, bytes)
            })
            .await?;
    }
    if sends {
        let rail = host::rail(comm)?;
        unsafe { rail.broadcast(data.as_mut_ptr() as u64, count, dtype, root_node as Rank) }
            .await
            .map_err(NcclCommError::Nexar)?;
    }
    if !has_data {
        comm.on_gpu(move |nccl| unsafe {
            host::write(nccl, ptr, &data)?;
            nccl.broadcast_inplace(ptr, count, dtype, 0)
        })
        .await?;
    }
    Ok(())
}
