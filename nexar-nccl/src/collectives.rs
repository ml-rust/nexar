//! Two-level hierarchical collective methods (`all_reduce`, `broadcast`, `reduce`, `barrier`).

use nexar_cluster::{
    DataType, DeviceAdapter, Rank, ReduceOp, checked_byte_len, scale_by_inv_world_size,
};
use nexar_core::{NexarError, Result};

use crate::comm::HierarchicalComm;

#[allow(unsafe_code)]
pub(crate) unsafe fn scale_device_avg(
    ptr: u64,
    count: usize,
    dtype: DataType,
    divisor: u32,
    adapter: &dyn DeviceAdapter,
) -> Result<()> {
    let byte_len = checked_byte_len(count, dtype)?;
    let mut host = vec![0u8; byte_len];
    // SAFETY: Caller guarantees `ptr` is valid for reads/writes of `byte_len` bytes.
    unsafe {
        adapter.stage_to_host(ptr as *const u8, count, dtype, &mut host)?;
    }
    scale_by_inv_world_size(&mut host, dtype, divisor)?;
    // SAFETY: Caller guarantees `ptr` is valid for writes of `byte_len` bytes.
    unsafe {
        adapter.scatter_from_host(&host, ptr as *mut u8, count, dtype)?;
    }
    Ok(())
}

impl HierarchicalComm {
    /// Hierarchical in-place all-reduce using `gpu` intra-node and `rail` across node leads.
    ///
    /// # Safety
    ///
    /// When `count > 0`, `ptr` must address a valid buffer of `count * dtype.size_in_bytes()`
    /// bytes until the returned future completes.
    ///
    /// # Errors
    ///
    /// Returns config, device, closed, timeout, or transport errors.
    #[allow(unsafe_code)]
    pub async unsafe fn all_reduce(
        &self,
        ptr: u64,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
        adapter: &dyn DeviceAdapter,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let combine = op.combine_op();
        if self.is_single_node() {
            // SAFETY: Forwarded pointer contract from caller.
            unsafe {
                self.gpu().all_reduce(ptr, count, dtype, combine).await?;
            }
            self.gpu().synchronize()?;
            if op == ReduceOp::Avg {
                // SAFETY: Forwarded pointer contract from caller.
                unsafe {
                    scale_device_avg(ptr, count, dtype, self.world_size(), adapter)?;
                }
            }
            return self.gpu().synchronize();
        }

        // SAFETY: Forwarded pointer contract from caller.
        unsafe {
            self.gpu().reduce(ptr, count, dtype, combine, 0).await?;
        }
        self.gpu().synchronize()?;

        if self.is_lead() {
            let rail = self.require_lead_rail()?;
            // SAFETY: Forwarded pointer contract from caller; `all_reduce_raw` stages before `.await`.
            unsafe {
                rail.all_reduce_raw(
                    ptr as *const u8,
                    ptr as *mut u8,
                    count,
                    dtype,
                    combine,
                    adapter,
                )
                .await?;
            }
            if op == ReduceOp::Avg {
                // SAFETY: Forwarded pointer contract from caller.
                unsafe {
                    scale_device_avg(ptr, count, dtype, self.world_size(), adapter)?;
                }
            }
        }

        // SAFETY: Forwarded pointer contract from caller.
        unsafe {
            self.gpu().broadcast(ptr, count, dtype, 0).await?;
        }
        self.gpu().synchronize()
    }

    /// Hierarchical broadcast from global `root`.
    ///
    /// # Safety
    ///
    /// When `count > 0`, `ptr` must address a valid buffer of `count * dtype.size_in_bytes()`
    /// bytes until the returned future completes.
    ///
    /// # Errors
    ///
    /// Returns config, device, closed, timeout, or transport errors.
    #[allow(unsafe_code)]
    pub async unsafe fn broadcast(
        &self,
        ptr: u64,
        count: usize,
        dtype: DataType,
        root: Rank,
        adapter: &dyn DeviceAdapter,
    ) -> Result<()> {
        let (root_node, root_local) = self.locate(root)?;
        if count == 0 {
            return Ok(());
        }
        if self.is_single_node() {
            // SAFETY: Forwarded pointer contract from caller.
            return unsafe { self.gpu().broadcast(ptr, count, dtype, root_local).await };
        }

        if self.topology().node_idx == root_node && root_local != 0 {
            // SAFETY: Forwarded pointer contract from caller.
            unsafe {
                self.gpu().broadcast(ptr, count, dtype, root_local).await?;
            }
            self.gpu().synchronize()?;
        }
        if self.is_lead() {
            let rail = self.require_lead_rail()?;
            let rail_root = Rank(
                u32::try_from(root_node)
                    .map_err(|_| NexarError::InvalidConfig("root_node exceeds u32".into()))?,
            );
            // SAFETY: Caller guarantees `ptr` validity for `count * dtype.size_in_bytes()` bytes.
            unsafe {
                rail.broadcast_raw(ptr as *mut u8, count, dtype, rail_root, adapter)
                    .await?;
            }
        }
        // SAFETY: Forwarded pointer contract from caller.
        unsafe {
            self.gpu().broadcast(ptr, count, dtype, 0).await?;
        }
        self.gpu().synchronize()
    }

    /// Hierarchical reduce to global `root`.
    ///
    /// # Safety
    ///
    /// When `count > 0`, `ptr` must address a valid buffer of `count * dtype.size_in_bytes()`
    /// bytes until the returned future completes.
    ///
    /// # Errors
    ///
    /// Returns config, device, closed, timeout, or transport errors.
    #[allow(unsafe_code)]
    pub async unsafe fn reduce(
        &self,
        ptr: u64,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
        root: Rank,
        adapter: &dyn DeviceAdapter,
    ) -> Result<()> {
        let (root_node, root_local) = self.locate(root)?;
        if count == 0 {
            return Ok(());
        }
        let combine = op.combine_op();
        if self.is_single_node() {
            // SAFETY: Forwarded pointer contract from caller.
            unsafe {
                self.gpu()
                    .reduce(ptr, count, dtype, combine, root_local)
                    .await?;
            }
            self.gpu().synchronize()?;
            if op == ReduceOp::Avg && self.local_rank() == root_local {
                // SAFETY: Forwarded pointer contract from caller.
                unsafe {
                    scale_device_avg(ptr, count, dtype, self.world_size(), adapter)?;
                }
            }
            return self.gpu().synchronize();
        }

        // SAFETY: Forwarded pointer contract from caller.
        unsafe {
            self.gpu().reduce(ptr, count, dtype, combine, 0).await?;
        }
        self.gpu().synchronize()?;

        if self.is_lead() {
            let rail = self.require_lead_rail()?;
            let rail_root = Rank(
                u32::try_from(root_node)
                    .map_err(|_| NexarError::InvalidConfig("root_node exceeds u32".into()))?,
            );
            // SAFETY: Caller guarantees `ptr` validity; `reduce_raw` stages before `.await`.
            unsafe {
                rail.reduce_raw(
                    ptr as *const u8,
                    ptr as *mut u8,
                    count,
                    dtype,
                    combine,
                    rail_root,
                    adapter,
                )
                .await?;
            }
            if op == ReduceOp::Avg && self.topology().node_idx == root_node {
                // SAFETY: Forwarded pointer contract from caller.
                unsafe {
                    scale_device_avg(ptr, count, dtype, self.world_size(), adapter)?;
                }
            }
        }

        if self.topology().node_idx == root_node && root_local != 0 {
            // SAFETY: Forwarded pointer contract from caller.
            unsafe {
                self.gpu().broadcast(ptr, count, dtype, 0).await?;
            }
        }
        self.gpu().synchronize()
    }

    /// Two-level barrier across local GPU ranks and inter-node leads.
    ///
    /// # Errors
    ///
    /// Returns backend or rail communicator errors.
    pub async fn barrier(&self) -> Result<()> {
        self.gpu().barrier().await?;
        self.gpu().synchronize()?;
        if !self.is_single_node() {
            if self.is_lead() {
                let rail = self.require_lead_rail()?;
                rail.barrier().await?;
            }
            self.gpu().barrier().await?;
            self.gpu().synchronize()?;
        }
        Ok(())
    }
}
