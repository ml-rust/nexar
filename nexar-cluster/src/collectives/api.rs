//! `unsafe` raw-pointer collective wrappers on [`Communicator`] backed by [`DeviceAdapter`].

use std::future::Future;

use nexar_core::{NexarError, Result};

use crate::collectives::exchange::{
    all_to_all_bytes, gather_bytes, recursive_doubling_all_gather,
    recursive_halving_reduce_scatter, rhd_all_reduce, scatter_bytes,
};
use crate::collectives::tree::{
    binomial_broadcast, binomial_reduce, exclusive_scan, inclusive_scan,
};
use crate::comm::communicator::Communicator;
use crate::device::{DeviceAdapter, checked_byte_len};
use crate::rank::Rank;
use crate::reduction::{DataType, ReduceOp};

/// Strict-provenance wrapper allowing `*mut u8` to cross `.await` inside `Send` futures.
#[derive(Clone, Copy)]
struct SendMutPtr(*mut u8);

impl SendMutPtr {
    const fn as_ptr(self) -> *mut u8 {
        self.0
    }
}

// SAFETY: Callers of `unsafe fn *_raw` guarantee exclusive validity of the target buffer
// across the lifetime of the returned future, and pointers are only dereferenced on completion.
#[allow(unsafe_code)]
unsafe impl Send for SendMutPtr {}

#[allow(unsafe_code)]
unsafe fn stage_checked(
    src_ptr: *const u8,
    count: usize,
    dtype: DataType,
    adapter: &dyn DeviceAdapter,
) -> Result<Vec<u8>> {
    let byte_len = checked_byte_len(count, dtype)?;
    let mut buf = vec![0u8; byte_len];
    // SAFETY: Caller of `*_raw` guarantees `src_ptr` validity when `count > 0`;
    // `adapter` rejects null pointers with non-zero count and skips dereference when `count == 0`.
    unsafe { adapter.stage_to_host(src_ptr, count, dtype, &mut buf)? };
    Ok(buf)
}

#[allow(unsafe_code)]
impl Communicator {
    /// Raw-pointer all-reduce staged through `adapter`.
    ///
    /// # Safety
    ///
    /// When `count > 0`, `send_ptr` must be valid for reads and `recv_ptr` valid for writes
    /// of `count * dtype.size_in_bytes()` bytes without aliasing host staging buffers, and
    /// `recv_ptr` must remain valid until the returned future completes.
    ///
    /// # Errors
    ///
    /// Returns config, pointer validation, closed, disconnected, timeout, or transport errors.
    pub unsafe fn all_reduce_raw(
        &self,
        send_ptr: *const u8,
        recv_ptr: *mut u8,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
        adapter: &dyn DeviceAdapter,
    ) -> impl Future<Output = Result<()>> + Send {
        // SAFETY: Forwarded pointer contract from caller; staged synchronously before `.await`.
        let staged = unsafe { stage_checked(send_ptr, count, dtype, adapter) };
        let recv = SendMutPtr(recv_ptr);
        async move {
            let send_buf = staged?;
            let mut recv_buf = vec![0u8; send_buf.len()];
            let _guard = self.collective_lock().lock().await;
            let mut ctx = self.open_collective_ctx()?;
            rhd_all_reduce(&mut ctx, &send_buf, &mut recv_buf, dtype, op).await?;
            // SAFETY: Forwarded pointer contract from caller; `adapter` checks null/overflow/zero-count.
            unsafe { adapter.scatter_from_host(&recv_buf, recv.as_ptr(), count, dtype)? };
            adapter.synchronize()
        }
    }

    /// Raw-pointer broadcast staged through `adapter`.
    ///
    /// # Safety
    ///
    /// When `count > 0`, `buf_ptr` must be valid for reads/writes of `count * dtype.size_in_bytes()`
    /// bytes until the returned future completes.
    ///
    /// # Errors
    ///
    /// Returns config, pointer validation, closed, disconnected, timeout, or transport errors.
    pub unsafe fn broadcast_raw(
        &self,
        buf_ptr: *mut u8,
        count: usize,
        dtype: DataType,
        root: Rank,
        adapter: &dyn DeviceAdapter,
    ) -> impl Future<Output = Result<()>> + Send {
        let prep: Result<_> = (|| {
            let root_r = self.validate_root(root)?;
            let byte_len = checked_byte_len(count, dtype)?;
            let buf = if self.rank().get() == root_r {
                // SAFETY: Forwarded pointer contract from caller; staged before `.await`.
                unsafe { stage_checked(buf_ptr, count, dtype, adapter)? }
            } else {
                vec![0u8; byte_len]
            };
            Ok((root_r, buf))
        })();
        let dst = SendMutPtr(buf_ptr);
        async move {
            let (root_r, mut buf) = prep?;
            let _guard = self.collective_lock().lock().await;
            let mut ctx = self.open_collective_ctx()?;
            binomial_broadcast(&mut ctx, &mut buf, root_r).await?;
            // SAFETY: Forwarded pointer contract from caller.
            unsafe { adapter.scatter_from_host(&buf, dst.as_ptr(), count, dtype)? };
            adapter.synchronize()
        }
    }

    /// Raw-pointer reduce to `root` staged through `adapter`.
    ///
    /// # Safety
    ///
    /// When `count > 0`, `send_ptr` (all ranks) and `recv_ptr` (`root`) must be valid for
    /// `count * dtype.size_in_bytes()` bytes until the returned future completes.
    ///
    /// # Errors
    ///
    /// Returns config, pointer validation, closed, disconnected, timeout, or transport errors.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn reduce_raw(
        &self,
        send_ptr: *const u8,
        recv_ptr: *mut u8,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
        root: Rank,
        adapter: &dyn DeviceAdapter,
    ) -> impl Future<Output = Result<()>> + Send {
        let prep: Result<_> = (|| {
            let root_r = self.validate_root(root)?;
            // SAFETY: Forwarded pointer contract from caller; staged before `.await`.
            let send_buf = unsafe { stage_checked(send_ptr, count, dtype, adapter)? };
            Ok((root_r, send_buf))
        })();
        let recv = SendMutPtr(recv_ptr);
        async move {
            let (root_r, send_buf) = prep?;
            let mut recv_buf = vec![0u8; send_buf.len()];
            let _guard = self.collective_lock().lock().await;
            let mut ctx = self.open_collective_ctx()?;
            binomial_reduce(&mut ctx, &send_buf, &mut recv_buf, dtype, op, root_r).await?;
            if self.rank().get() == root_r {
                // SAFETY: Forwarded pointer contract from caller.
                unsafe { adapter.scatter_from_host(&recv_buf, recv.as_ptr(), count, dtype)? };
            }
            adapter.synchronize()
        }
    }

    /// Raw-pointer all-gather staged through `adapter`.
    ///
    /// # Safety
    ///
    /// When `send_count > 0`, `send_ptr` must hold `send_count` elements and `recv_ptr`
    /// `send_count * world_size` elements until the returned future completes.
    ///
    /// # Errors
    ///
    /// Returns config, pointer validation, closed, disconnected, timeout, or transport errors.
    pub unsafe fn all_gather_raw(
        &self,
        send_ptr: *const u8,
        recv_ptr: *mut u8,
        send_count: usize,
        dtype: DataType,
        adapter: &dyn DeviceAdapter,
    ) -> impl Future<Output = Result<()>> + Send {
        let prep: Result<_> = (|| {
            let recv_count = send_count
                .checked_mul(self.world_size() as usize)
                .ok_or_else(|| NexarError::InvalidConfig("all_gather_raw count overflow".into()))?;
            let recv_len = checked_byte_len(recv_count, dtype)?;
            // SAFETY: Forwarded pointer contract from caller; staged before `.await`.
            let send_buf = unsafe { stage_checked(send_ptr, send_count, dtype, adapter)? };
            Ok((recv_count, recv_len, send_buf))
        })();
        let recv = SendMutPtr(recv_ptr);
        async move {
            let (recv_count, recv_len, send_buf) = prep?;
            let mut recv_buf = vec![0u8; recv_len];
            let _guard = self.collective_lock().lock().await;
            let mut ctx = self.open_collective_ctx()?;
            recursive_doubling_all_gather(&mut ctx, &send_buf, &mut recv_buf).await?;
            // SAFETY: Forwarded pointer contract from caller.
            unsafe { adapter.scatter_from_host(&recv_buf, recv.as_ptr(), recv_count, dtype)? };
            adapter.synchronize()
        }
    }

    /// Raw-pointer reduce-scatter staged through `adapter`.
    ///
    /// # Safety
    ///
    /// When `recv_count > 0`, `send_ptr` must hold `recv_count * world_size` elements and
    /// `recv_ptr` `recv_count` elements until the returned future completes.
    ///
    /// # Errors
    ///
    /// Returns config, pointer validation, closed, disconnected, timeout, or transport errors.
    pub unsafe fn reduce_scatter_raw(
        &self,
        send_ptr: *const u8,
        recv_ptr: *mut u8,
        recv_count: usize,
        dtype: DataType,
        op: ReduceOp,
        adapter: &dyn DeviceAdapter,
    ) -> impl Future<Output = Result<()>> + Send {
        let prep: Result<_> = (|| {
            let send_count = recv_count
                .checked_mul(self.world_size() as usize)
                .ok_or_else(|| {
                    NexarError::InvalidConfig("reduce_scatter_raw count overflow".into())
                })?;
            let recv_len = checked_byte_len(recv_count, dtype)?;
            // SAFETY: Forwarded pointer contract from caller; staged before `.await`.
            let send_buf = unsafe { stage_checked(send_ptr, send_count, dtype, adapter)? };
            Ok((recv_len, send_buf))
        })();
        let recv = SendMutPtr(recv_ptr);
        async move {
            let (recv_len, send_buf) = prep?;
            let mut recv_buf = vec![0u8; recv_len];
            let _guard = self.collective_lock().lock().await;
            let mut ctx = self.open_collective_ctx()?;
            recursive_halving_reduce_scatter(&mut ctx, &send_buf, &mut recv_buf, dtype, op).await?;
            // SAFETY: Forwarded pointer contract from caller.
            unsafe { adapter.scatter_from_host(&recv_buf, recv.as_ptr(), recv_count, dtype)? };
            adapter.synchronize()
        }
    }

    /// Raw-pointer scatter from `root` staged through `adapter`.
    ///
    /// # Safety
    ///
    /// When `recv_count > 0`, `send_ptr` on `root` must hold `recv_count * world_size` elements
    /// and `recv_ptr` `recv_count` elements until the returned future completes.
    ///
    /// # Errors
    ///
    /// Returns config, pointer validation, closed, disconnected, timeout, or transport errors.
    pub unsafe fn scatter_raw(
        &self,
        send_ptr: *const u8,
        recv_ptr: *mut u8,
        recv_count: usize,
        dtype: DataType,
        root: Rank,
        adapter: &dyn DeviceAdapter,
    ) -> impl Future<Output = Result<()>> + Send {
        let prep: Result<_> = (|| {
            let root_r = self.validate_root(root)?;
            let send_count = recv_count
                .checked_mul(self.world_size() as usize)
                .ok_or_else(|| NexarError::InvalidConfig("scatter_raw count overflow".into()))?;
            let recv_len = checked_byte_len(recv_count, dtype)?;
            let send_buf = if self.rank().get() == root_r {
                // SAFETY: Forwarded pointer contract from caller; staged before `.await`.
                unsafe { stage_checked(send_ptr, send_count, dtype, adapter)? }
            } else {
                Vec::new()
            };
            Ok((root_r, recv_len, send_buf))
        })();
        let recv = SendMutPtr(recv_ptr);
        async move {
            let (root_r, recv_len, send_buf) = prep?;
            let mut recv_buf = vec![0u8; recv_len];
            let _guard = self.collective_lock().lock().await;
            let mut ctx = self.open_collective_ctx()?;
            scatter_bytes(&mut ctx, &send_buf, &mut recv_buf, root_r).await?;
            // SAFETY: Forwarded pointer contract from caller.
            unsafe { adapter.scatter_from_host(&recv_buf, recv.as_ptr(), recv_count, dtype)? };
            adapter.synchronize()
        }
    }

    /// Raw-pointer gather to `root` staged through `adapter`.
    ///
    /// # Safety
    ///
    /// When `send_count > 0`, `send_ptr` must hold `send_count` elements and `recv_ptr` on `root`
    /// `send_count * world_size` elements until the returned future completes.
    ///
    /// # Errors
    ///
    /// Returns config, pointer validation, closed, disconnected, timeout, or transport errors.
    pub unsafe fn gather_raw(
        &self,
        send_ptr: *const u8,
        recv_ptr: *mut u8,
        send_count: usize,
        dtype: DataType,
        root: Rank,
        adapter: &dyn DeviceAdapter,
    ) -> impl Future<Output = Result<()>> + Send {
        let prep: Result<_> = (|| {
            let root_r = self.validate_root(root)?;
            let recv_count = send_count
                .checked_mul(self.world_size() as usize)
                .ok_or_else(|| NexarError::InvalidConfig("gather_raw count overflow".into()))?;
            let recv_len = if self.rank().get() == root_r {
                checked_byte_len(recv_count, dtype)?
            } else {
                0
            };
            // SAFETY: Forwarded pointer contract from caller; staged before `.await`.
            let send_buf = unsafe { stage_checked(send_ptr, send_count, dtype, adapter)? };
            Ok((root_r, recv_count, recv_len, send_buf))
        })();
        let recv = SendMutPtr(recv_ptr);
        async move {
            let (root_r, recv_count, recv_len, send_buf) = prep?;
            let mut recv_buf = vec![0u8; recv_len];
            let _guard = self.collective_lock().lock().await;
            let mut ctx = self.open_collective_ctx()?;
            gather_bytes(&mut ctx, &send_buf, &mut recv_buf, root_r).await?;
            if self.rank().get() == root_r {
                // SAFETY: Forwarded pointer contract from caller.
                unsafe { adapter.scatter_from_host(&recv_buf, recv.as_ptr(), recv_count, dtype)? };
            }
            adapter.synchronize()
        }
    }

    /// Raw-pointer pairwise all-to-all staged through `adapter`.
    ///
    /// # Safety
    ///
    /// When `count_per_rank > 0`, both pointers must hold `count_per_rank * world_size` elements
    /// until the returned future completes.
    ///
    /// # Errors
    ///
    /// Returns config, pointer validation, closed, disconnected, timeout, or transport errors.
    pub unsafe fn all_to_all_raw(
        &self,
        send_ptr: *const u8,
        recv_ptr: *mut u8,
        count_per_rank: usize,
        dtype: DataType,
        adapter: &dyn DeviceAdapter,
    ) -> impl Future<Output = Result<()>> + Send {
        let prep: Result<_> = (|| {
            let total_count = count_per_rank
                .checked_mul(self.world_size() as usize)
                .ok_or_else(|| NexarError::InvalidConfig("all_to_all_raw count overflow".into()))?;
            let chunk_bytes = checked_byte_len(count_per_rank, dtype)?;
            // SAFETY: Forwarded pointer contract from caller; staged before `.await`.
            let send_buf = unsafe { stage_checked(send_ptr, total_count, dtype, adapter)? };
            Ok((total_count, chunk_bytes, send_buf))
        })();
        let recv = SendMutPtr(recv_ptr);
        async move {
            let (total_count, chunk_bytes, send_buf) = prep?;
            let mut recv_buf = vec![0u8; send_buf.len()];
            let _guard = self.collective_lock().lock().await;
            let mut ctx = self.open_collective_ctx()?;
            all_to_all_bytes(&mut ctx, &send_buf, &mut recv_buf, chunk_bytes).await?;
            // SAFETY: Forwarded pointer contract from caller.
            unsafe { adapter.scatter_from_host(&recv_buf, recv.as_ptr(), total_count, dtype)? };
            adapter.synchronize()
        }
    }

    /// Raw-pointer inclusive prefix scan staged through `adapter`.
    ///
    /// # Safety
    ///
    /// When `count > 0`, `send_ptr` and `recv_ptr` must hold `count` elements of `dtype`
    /// until the returned future completes.
    ///
    /// # Errors
    ///
    /// Returns config, pointer validation, closed, disconnected, timeout, or transport errors.
    pub unsafe fn scan_raw(
        &self,
        send_ptr: *const u8,
        recv_ptr: *mut u8,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
        adapter: &dyn DeviceAdapter,
    ) -> impl Future<Output = Result<()>> + Send {
        // SAFETY: Forwarded pointer contract from caller; staged synchronously before `.await`.
        let staged = unsafe { stage_checked(send_ptr, count, dtype, adapter) };
        let recv = SendMutPtr(recv_ptr);
        async move {
            let send_buf = staged?;
            let mut recv_buf = vec![0u8; send_buf.len()];
            let _guard = self.collective_lock().lock().await;
            let mut ctx = self.open_collective_ctx()?;
            inclusive_scan(&mut ctx, &send_buf, &mut recv_buf, dtype, op).await?;
            // SAFETY: Forwarded pointer contract from caller.
            unsafe { adapter.scatter_from_host(&recv_buf, recv.as_ptr(), count, dtype)? };
            adapter.synchronize()
        }
    }

    /// Raw-pointer exclusive prefix scan staged through `adapter`.
    ///
    /// # Safety
    ///
    /// When `count > 0`, `send_ptr` and `recv_ptr` must hold `count` elements of `dtype`
    /// until the returned future completes.
    ///
    /// # Errors
    ///
    /// Returns config, pointer validation, closed, disconnected, timeout, or transport errors.
    pub unsafe fn exclusive_scan_raw(
        &self,
        send_ptr: *const u8,
        recv_ptr: *mut u8,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
        adapter: &dyn DeviceAdapter,
    ) -> impl Future<Output = Result<()>> + Send {
        // SAFETY: Forwarded pointer contract from caller; staged synchronously before `.await`.
        let staged = unsafe { stage_checked(send_ptr, count, dtype, adapter) };
        let recv = SendMutPtr(recv_ptr);
        async move {
            let send_buf = staged?;
            let mut recv_buf = vec![0u8; send_buf.len()];
            let _guard = self.collective_lock().lock().await;
            let mut ctx = self.open_collective_ctx()?;
            exclusive_scan(&mut ctx, &send_buf, &mut recv_buf, dtype, op).await?;
            // SAFETY: Forwarded pointer contract from caller.
            unsafe { adapter.scatter_from_host(&recv_buf, recv.as_ptr(), count, dtype)? };
            adapter.synchronize()
        }
    }
}
