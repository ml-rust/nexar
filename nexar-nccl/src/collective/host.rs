//! Copies between a GPU and the host memory that nexar sends from.
//!
//! The nexar client of a hierarchical communicator works on host memory. Every
//! exchange between nodes copies its data here first, so no collective hands
//! nexar a device pointer.

use cudarc::driver::result::{memcpy_dtoh_async, memcpy_htod_async};
use nexar::NexarClient;

use crate::comm::HierarchicalComm;
use crate::error::{NcclCommError, Result};
use crate::group::NcclGroup;

/// The `bytes` bytes at `ptr`, complete once the stream is synchronized.
///
/// # Safety
/// `ptr` must be a valid device pointer for `bytes` bytes.
pub(super) unsafe fn read(nccl: &NcclGroup, ptr: u64, bytes: usize) -> Result<Vec<u8>> {
    let mut host = vec![0u8; bytes];
    if bytes > 0 {
        nccl.bind()?;
        unsafe { memcpy_dtoh_async(&mut host, ptr, nccl.stream().cu_stream())? };
        // The copy fills `host`, so it must be done before `host` moves on.
        nccl.synchronize()?;
    }
    Ok(host)
}

/// Copy `host` to `ptr`.
///
/// # Safety
/// `ptr` must be a valid device pointer for `host.len()` bytes.
pub(super) unsafe fn write(nccl: &NcclGroup, ptr: u64, host: &[u8]) -> Result<()> {
    if !host.is_empty() {
        nccl.bind()?;
        unsafe { memcpy_htod_async(ptr, host, nccl.stream().cu_stream())? };
        nccl.synchronize()?;
    }
    Ok(())
}

/// The link of this rank to the ranks of its local index on the other nodes.
pub(super) fn rail(comm: &HierarchicalComm) -> Result<&NexarClient> {
    comm.rail().ok_or_else(|| NcclCommError::Topology {
        reason: "a cluster of one node has no link between nodes".into(),
    })
}
