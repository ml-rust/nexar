//! Intra-node GPU collective backend abstraction.

use nexar_cluster::{DataType, ReduceOp};
use nexar_core::{BoxFuture, Result};

/// Dyn-compatible intra-node collective backend (for example NCCL or an in-memory mock).
pub trait GpuCollectiveBackend: Send + Sync {
    /// Returns this device's zero-based rank within the local node group.
    fn local_rank(&self) -> usize;

    /// Returns the number of GPUs participating in the local node group.
    fn local_world_size(&self) -> usize;

    /// Performs an in-place intra-node all-reduce on `ptr`.
    ///
    /// # Safety
    ///
    /// When `count > 0`, `ptr` must address a valid buffer of `count * dtype.size_in_bytes()`
    /// bytes until the returned future completes.
    #[allow(unsafe_code)]
    unsafe fn all_reduce<'a>(
        &'a self,
        ptr: u64,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
    ) -> BoxFuture<'a, Result<()>>;

    /// Broadcasts `ptr` from `local_root` to every rank in the local node group.
    ///
    /// # Safety
    ///
    /// When `count > 0`, `ptr` must address a valid buffer of `count * dtype.size_in_bytes()`
    /// bytes until the returned future completes.
    #[allow(unsafe_code)]
    unsafe fn broadcast<'a>(
        &'a self,
        ptr: u64,
        count: usize,
        dtype: DataType,
        local_root: usize,
    ) -> BoxFuture<'a, Result<()>>;

    /// Gathers `send_count` elements from `send_ptr` on every local rank into `recv_ptr`.
    ///
    /// # Safety
    ///
    /// When `send_count > 0`, `send_ptr` must hold `send_count` elements and `recv_ptr` must hold
    /// `send_count * local_world_size` elements until the returned future completes.
    #[allow(unsafe_code)]
    unsafe fn all_gather<'a>(
        &'a self,
        send_ptr: u64,
        recv_ptr: u64,
        send_count: usize,
        dtype: DataType,
    ) -> BoxFuture<'a, Result<()>>;

    /// Reduces `ptr` across the local node group into `local_root`.
    ///
    /// # Safety
    ///
    /// When `count > 0`, `ptr` must address a valid buffer of `count * dtype.size_in_bytes()`
    /// bytes until the returned future completes.
    #[allow(unsafe_code)]
    unsafe fn reduce<'a>(
        &'a self,
        ptr: u64,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
        local_root: usize,
    ) -> BoxFuture<'a, Result<()>>;

    /// Reduces `recv_count * local_world_size` elements from `send_ptr` and writes this rank's
    /// slice of `recv_count` elements to `recv_ptr`.
    ///
    /// # Safety
    ///
    /// When `recv_count > 0`, `send_ptr` must hold `recv_count * local_world_size` elements and
    /// `recv_ptr` must hold `recv_count` elements until the returned future completes.
    #[allow(unsafe_code)]
    unsafe fn reduce_scatter<'a>(
        &'a self,
        send_ptr: u64,
        recv_ptr: u64,
        recv_count: usize,
        dtype: DataType,
        op: ReduceOp,
    ) -> BoxFuture<'a, Result<()>>;

    /// Synchronizes local execution on this GPU backend.
    ///
    /// Implementations document whether synchronization spans all local ranks or only the local
    /// device stream.
    fn barrier(&self) -> BoxFuture<'_, Result<()>>;

    /// Blocks until queued device operations on this backend complete.
    ///
    /// # Errors
    ///
    /// Returns device synchronization errors when applicable.
    fn synchronize(&self) -> Result<()>;
}
