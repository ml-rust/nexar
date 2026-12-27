use nexar::types::{DataType, ReduceOp};

use super::host;
use crate::comm::HierarchicalComm;
use crate::error::{NcclCommError, Result};

/// From this many bytes on, every local GPU carries a share of the exchange
/// between nodes.
const SMALL_MSG_THRESHOLD: usize = 256 * 1024;

/// Hierarchical allreduce: NCCL within a node, nexar between nodes.
///
/// - One node: NCCL allreduce.
/// - Small message: NCCL allreduce, nexar allreduce between the leads, NCCL
///   broadcast.
/// - Large message: NCCL reduce-scatter, then each GPU runs a nexar allreduce
///   of its chunk with the GPUs of its local index on the other nodes, then
///   NCCL allgather. This needs as many GPUs on every node, and a count they
///   divide. Other large messages take the path of a small one.
///
/// # Safety
/// `ptr` must be a valid GPU device pointer for `count * dtype.size_in_bytes()` bytes.
pub async unsafe fn hierarchical_allreduce(
    comm: &HierarchicalComm,
    ptr: u64,
    count: usize,
    dtype: DataType,
    op: ReduceOp,
) -> Result<()> {
    if comm.is_single_node() {
        return comm
            .on_gpu(move |nccl| unsafe { nccl.allreduce_inplace(ptr, count, dtype, op) })
            .await;
    }

    let elem_size = dtype.size_in_bytes();
    let local_world = comm.local_world_size();
    // Every rank must take the same path, so this looks only at what all
    // nodes have in common.
    let share = count * elem_size >= SMALL_MSG_THRESHOLD
        && comm.topology().is_uniform()
        && count.is_multiple_of(local_world);

    if share {
        let chunk = count / local_world;
        let own = ptr + (comm.local_rank() * chunk * elem_size) as u64;
        let bytes = chunk * elem_size;
        let mut data = comm
            .on_gpu(move |nccl| unsafe {
                nccl.reduce_scatter(ptr, own, chunk, dtype, op)?;
                host::read(nccl, own, bytes)
            })
            .await?;
        exchange(comm, &mut data, chunk, dtype, op).await?;
        comm.on_gpu(move |nccl| unsafe {
            host::write(nccl, own, &data)?;
            nccl.allgather(own, ptr, chunk, dtype)
        })
        .await
    } else {
        let lead = comm.is_lead();
        let mut data = comm
            .on_gpu(move |nccl| unsafe {
                nccl.allreduce_inplace(ptr, count, dtype, op)?;
                host::read(nccl, ptr, if lead { count * elem_size } else { 0 })
            })
            .await?;
        if lead {
            exchange(comm, &mut data, count, dtype, op).await?;
        }
        comm.on_gpu(move |nccl| unsafe {
            host::write(nccl, ptr, &data)?;
            nccl.broadcast_inplace(ptr, count, dtype, 0)
        })
        .await
    }
}

/// Allreduce with the ranks of this local index on the other nodes.
async fn exchange(
    comm: &HierarchicalComm,
    data: &mut [u8],
    count: usize,
    dtype: DataType,
    op: ReduceOp,
) -> Result<()> {
    debug_assert_eq!(data.len(), count * dtype.size_in_bytes());
    let rail = host::rail(comm)?;
    // SAFETY: `data` holds `count` elements.
    unsafe { rail.all_reduce(data.as_mut_ptr() as u64, count, dtype, op) }
        .await
        .map_err(NcclCommError::Nexar)
}
