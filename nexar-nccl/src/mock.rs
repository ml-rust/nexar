//! Deterministic in-memory [`GpuCollectiveBackend`] for unit and simulation tests.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use nexar_cluster::{DataType, ReduceOp, checked_byte_len, reduce_bytes, scale_by_inv_world_size};
use nexar_core::{BoxFuture, NexarError, Result};
use tokio::sync::Barrier;

use crate::backend::GpuCollectiveBackend;

struct MockGpuShared {
    local_world_size: usize,
    barrier: Barrier,
    slots: Mutex<Vec<Vec<u8>>>,
    all_reduce_calls: AtomicU64,
    broadcast_calls: AtomicU64,
    all_gather_calls: AtomicU64,
    reduce_calls: AtomicU64,
    reduce_scatter_calls: AtomicU64,
    barrier_calls: AtomicU64,
}

/// Shared coordinator constructing paired [`MockGpuBackend`] instances for one simulated node.
#[derive(Clone)]
pub struct MockGpuCluster {
    shared: Arc<MockGpuShared>,
}

impl MockGpuCluster {
    /// Creates a simulated intra-node GPU group containing `local_world_size` ranks.
    #[must_use]
    pub fn new(local_world_size: usize) -> Self {
        let slots = vec![Vec::new(); local_world_size];
        Self {
            shared: Arc::new(MockGpuShared {
                local_world_size,
                barrier: Barrier::new(local_world_size.max(1)),
                slots: Mutex::new(slots),
                all_reduce_calls: AtomicU64::new(0),
                broadcast_calls: AtomicU64::new(0),
                all_gather_calls: AtomicU64::new(0),
                reduce_calls: AtomicU64::new(0),
                reduce_scatter_calls: AtomicU64::new(0),
                barrier_calls: AtomicU64::new(0),
            }),
        }
    }

    /// Returns a [`MockGpuBackend`] handle bound to `local_rank`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] when `local_rank >= local_world_size`.
    pub fn backend(&self, local_rank: usize) -> Result<Arc<MockGpuBackend>> {
        if local_rank >= self.shared.local_world_size {
            return Err(NexarError::InvalidConfig(format!(
                "local_rank {local_rank} out of bounds for local_world_size {}",
                self.shared.local_world_size
            )));
        }
        Ok(Arc::new(MockGpuBackend {
            local_rank,
            shared: Arc::clone(&self.shared),
        }))
    }

    /// Total `all_reduce` invocations observed across this simulated node.
    #[must_use]
    pub fn all_reduce_calls(&self) -> u64 {
        self.shared.all_reduce_calls.load(Ordering::Acquire)
    }

    /// Total `broadcast` invocations observed across this simulated node.
    #[must_use]
    pub fn broadcast_calls(&self) -> u64 {
        self.shared.broadcast_calls.load(Ordering::Acquire)
    }

    /// Total `all_gather` invocations observed across this simulated node.
    #[must_use]
    pub fn all_gather_calls(&self) -> u64 {
        self.shared.all_gather_calls.load(Ordering::Acquire)
    }

    /// Total `reduce` invocations observed across this simulated node.
    #[must_use]
    pub fn reduce_calls(&self) -> u64 {
        self.shared.reduce_calls.load(Ordering::Acquire)
    }

    /// Total `reduce_scatter` invocations observed across this simulated node.
    #[must_use]
    pub fn reduce_scatter_calls(&self) -> u64 {
        self.shared.reduce_scatter_calls.load(Ordering::Acquire)
    }

    /// Total `barrier` invocations observed across this simulated node.
    #[must_use]
    pub fn barrier_calls(&self) -> u64 {
        self.shared.barrier_calls.load(Ordering::Acquire)
    }
}

/// Simulated intra-node GPU collective rank backed by [`MockGpuCluster`].
pub struct MockGpuBackend {
    local_rank: usize,
    shared: Arc<MockGpuShared>,
}

impl MockGpuBackend {
    fn write_slot(&self, data: Vec<u8>) {
        let mut slots = self
            .shared
            .slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(slot) = slots.get_mut(self.local_rank) {
            *slot = data;
        }
    }

    fn read_slot(&self, rank: usize) -> Result<Vec<u8>> {
        let slots = self
            .shared
            .slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        slots
            .get(rank)
            .cloned()
            .ok_or_else(|| NexarError::InvalidConfig(format!("mock GPU slot {rank} out of bounds")))
    }

    fn reduce_all_slots(&self, dtype: DataType, op: ReduceOp) -> Result<Vec<u8>> {
        let combine = op.combine_op();
        let slots = self
            .shared
            .slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut acc = slots
            .first()
            .cloned()
            .ok_or_else(|| NexarError::InvalidConfig("mock GPU group is empty".into()))?;
        for slot in slots.iter().skip(1) {
            reduce_bytes(&mut acc, slot, dtype, combine)?;
        }
        drop(slots);
        if op == ReduceOp::Avg {
            let divisor = u32::try_from(self.shared.local_world_size)
                .map_err(|_| NexarError::InvalidConfig("local_world_size exceeds u32".into()))?;
            scale_by_inv_world_size(&mut acc, dtype, divisor)?;
        }
        Ok(acc)
    }

    fn gather_all_slots(&self) -> Vec<u8> {
        let slots = self
            .shared
            .slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let total_len: usize = slots.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total_len);
        for slot in slots.iter() {
            out.extend_from_slice(slot);
        }
        out
    }

    fn check_root(&self, local_root: usize) -> Result<()> {
        if local_root >= self.shared.local_world_size {
            return Err(NexarError::InvalidConfig(format!(
                "local_root {local_root} out of bounds for local_world_size {}",
                self.shared.local_world_size
            )));
        }
        Ok(())
    }
}

#[allow(unsafe_code)]
fn read_bytes_from_ptr(addr: u64, byte_len: usize) -> Result<Vec<u8>> {
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    if addr == 0 {
        return Err(NexarError::InvalidConfig(
            "mock GPU received null pointer with non-zero byte length".into(),
        ));
    }
    let ptr = addr as *const u8;
    let mut out = vec![0u8; byte_len];
    // SAFETY: Caller guarantees `addr` is valid for reads of `byte_len` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), byte_len);
    }
    Ok(out)
}

#[allow(unsafe_code)]
fn write_bytes_to_ptr(addr: u64, src: &[u8]) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    if addr == 0 {
        return Err(NexarError::InvalidConfig(
            "mock GPU received null destination pointer with non-zero byte length".into(),
        ));
    }
    let ptr = addr as *mut u8;
    // SAFETY: Caller guarantees `addr` is valid for writes of `src.len()` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, src.len());
    }
    Ok(())
}

impl GpuCollectiveBackend for MockGpuBackend {
    fn local_rank(&self) -> usize {
        self.local_rank
    }

    fn local_world_size(&self) -> usize {
        self.shared.local_world_size
    }

    #[allow(unsafe_code)]
    unsafe fn all_reduce<'a>(
        &'a self,
        ptr: u64,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
    ) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            self.shared.all_reduce_calls.fetch_add(1, Ordering::AcqRel);
            let byte_len = checked_byte_len(count, dtype)?;
            let local = read_bytes_from_ptr(ptr, byte_len)?;
            self.write_slot(local);
            let _ = self.shared.barrier.wait().await;
            let reduced = self.reduce_all_slots(dtype, op)?;
            write_bytes_to_ptr(ptr, &reduced)?;
            let _ = self.shared.barrier.wait().await;
            Ok(())
        })
    }

    #[allow(unsafe_code)]
    unsafe fn broadcast<'a>(
        &'a self,
        ptr: u64,
        count: usize,
        dtype: DataType,
        local_root: usize,
    ) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            self.shared.broadcast_calls.fetch_add(1, Ordering::AcqRel);
            self.check_root(local_root)?;
            let byte_len = checked_byte_len(count, dtype)?;
            if self.local_rank == local_root {
                let local = read_bytes_from_ptr(ptr, byte_len)?;
                self.write_slot(local);
            }
            let _ = self.shared.barrier.wait().await;
            let root_data = self.read_slot(local_root)?;
            write_bytes_to_ptr(ptr, &root_data)?;
            let _ = self.shared.barrier.wait().await;
            Ok(())
        })
    }

    #[allow(unsafe_code)]
    unsafe fn all_gather<'a>(
        &'a self,
        send_ptr: u64,
        recv_ptr: u64,
        send_count: usize,
        dtype: DataType,
    ) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            self.shared.all_gather_calls.fetch_add(1, Ordering::AcqRel);
            let send_bytes = checked_byte_len(send_count, dtype)?;
            let local = read_bytes_from_ptr(send_ptr, send_bytes)?;
            self.write_slot(local);
            let _ = self.shared.barrier.wait().await;
            {
                let slots = self
                    .shared
                    .slots
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                for (rank, slot) in slots.iter().enumerate() {
                    if slot.len() != send_bytes {
                        return Err(NexarError::InvalidConfig(format!(
                            "mock all_gather slot {rank} length {} does not match expected {send_bytes}",
                            slot.len()
                        )));
                    }
                }
            }
            let gathered = self.gather_all_slots();
            write_bytes_to_ptr(recv_ptr, &gathered)?;
            let _ = self.shared.barrier.wait().await;
            Ok(())
        })
    }

    #[allow(unsafe_code)]
    unsafe fn reduce<'a>(
        &'a self,
        ptr: u64,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
        local_root: usize,
    ) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            self.shared.reduce_calls.fetch_add(1, Ordering::AcqRel);
            self.check_root(local_root)?;
            let byte_len = checked_byte_len(count, dtype)?;
            let local = read_bytes_from_ptr(ptr, byte_len)?;
            self.write_slot(local);
            let _ = self.shared.barrier.wait().await;
            if self.local_rank == local_root {
                let reduced = self.reduce_all_slots(dtype, op)?;
                write_bytes_to_ptr(ptr, &reduced)?;
            }
            let _ = self.shared.barrier.wait().await;
            Ok(())
        })
    }

    #[allow(unsafe_code)]
    unsafe fn reduce_scatter<'a>(
        &'a self,
        send_ptr: u64,
        recv_ptr: u64,
        recv_count: usize,
        dtype: DataType,
        op: ReduceOp,
    ) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            self.shared
                .reduce_scatter_calls
                .fetch_add(1, Ordering::AcqRel);
            let total_count = recv_count
                .checked_mul(self.shared.local_world_size)
                .ok_or_else(|| {
                    NexarError::InvalidConfig("mock reduce_scatter count overflow".into())
                })?;
            let send_bytes = checked_byte_len(total_count, dtype)?;
            let chunk_bytes = checked_byte_len(recv_count, dtype)?;
            let local = read_bytes_from_ptr(send_ptr, send_bytes)?;
            self.write_slot(local);
            let _ = self.shared.barrier.wait().await;
            let reduced = self.reduce_all_slots(dtype, op)?;
            let start = self.local_rank.checked_mul(chunk_bytes).ok_or_else(|| {
                NexarError::InvalidConfig("mock reduce_scatter offset overflow".into())
            })?;
            let end = start.checked_add(chunk_bytes).ok_or_else(|| {
                NexarError::InvalidConfig("mock reduce_scatter end overflow".into())
            })?;
            let chunk = reduced.get(start..end).ok_or_else(|| {
                NexarError::InvalidConfig("mock reduce_scatter chunk out of bounds".into())
            })?;
            write_bytes_to_ptr(recv_ptr, chunk)?;
            let _ = self.shared.barrier.wait().await;
            Ok(())
        })
    }

    fn barrier(&self) -> BoxFuture<'_, Result<()>> {
        Box::pin(async move {
            self.shared.barrier_calls.fetch_add(1, Ordering::AcqRel);
            let _ = self.shared.barrier.wait().await;
            Ok(())
        })
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
}
