use cudarc::driver::result::memcpy_dtod_async;
use nexar::types::{DataType, ReduceOp};

use super::hierarchical_allreduce;
use crate::comm::HierarchicalComm;
use crate::error::Result;

/// Hierarchical reduce-scatter: rank `i` receives the `i`-th chunk of the
/// reduction. `send_ptr` holds the whole reduction afterwards.
///
/// # Safety
/// - `send_ptr`: `count * world_size * dtype.size_in_bytes()` bytes.
/// - `recv_ptr`: `count * dtype.size_in_bytes()` bytes.
/// - The two must not overlap.
pub async unsafe fn hierarchical_reduce_scatter(
    comm: &HierarchicalComm,
    send_ptr: u64,
    recv_ptr: u64,
    count: usize,
    dtype: DataType,
    op: ReduceOp,
) -> Result<()> {
    let total = count * comm.world_size() as usize;
    let bytes = count * dtype.size_in_bytes();
    let own = send_ptr + u64::from(comm.rank()) * bytes as u64;
    unsafe { hierarchical_allreduce(comm, send_ptr, total, dtype, op) }.await?;
    comm.on_gpu(move |nccl| {
        nccl.bind()?;
        let stream = nccl.stream().cu_stream();
        unsafe { memcpy_dtod_async(recv_ptr, own, bytes, stream)? };
        Ok(())
    })
    .await
}
