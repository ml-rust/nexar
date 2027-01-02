//! RDMA device trait and port/queue-pair handle descriptors.

use bytes::Bytes;
use nexar_core::Result;

use crate::state::{CqEntry, MrHandle, QpState, RdmaEndpointInfo};

/// Attributes reported for an RDMA physical or virtual port.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PortInfo {
    /// One-based port index on the device.
    pub port_num: u8,
    /// InfiniBand local identifier (`0` for RoCEv2).
    pub lid: u16,
    /// 128-bit Global Identifier (GID).
    pub gid: [u8; 16],
    /// Maximum transfer unit in bytes.
    pub mtu: u32,
    /// `true` when the port link state is active.
    pub active: bool,
}

/// Opaque handle representing a device-managed Queue Pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QpHandle {
    /// Device-local handle identifier.
    pub id: u64,
    /// Wire-visible queue pair number.
    pub qp_num: u32,
}

/// Abstract RDMA verbs device backend used by [`crate::accelerator::RdmaBulkAccelerator`].
pub trait RdmaDevice: Send + Sync {
    /// Returns the human-readable device name.
    fn device_name(&self) -> &str;

    /// Queries link attributes for `port_num`.
    ///
    /// # Errors
    ///
    /// Returns an error if the port does not exist or cannot be queried.
    fn query_port(&self, port_num: u8) -> Result<PortInfo>;

    /// Registers a memory region spanning `len` bytes.
    ///
    /// # Errors
    ///
    /// Returns an error if the device is closed or registration fails.
    fn register_mr(&self, len: usize) -> Result<MrHandle>;

    /// Deregisters a previously registered memory region.
    ///
    /// # Errors
    ///
    /// Returns an error if `mr` is unknown to this device.
    fn deregister_mr(&self, mr: MrHandle) -> Result<()>;

    /// Allocates a new Queue Pair in [`QpState::Reset`].
    ///
    /// # Errors
    ///
    /// Returns an error if the device is closed or allocation fails.
    fn create_qp(&self) -> Result<QpHandle>;

    /// Transitions `qp` to `target`, using `remote` when entering [`QpState::Rtr`] or [`QpState::Rts`].
    ///
    /// # Errors
    ///
    /// Returns an error if `qp` is unknown, `remote` is missing, or the transition is invalid.
    fn transition_qp(
        &self,
        qp: QpHandle,
        target: QpState,
        remote: Option<&RdmaEndpointInfo>,
    ) -> Result<QpState>;

    /// Posts a tagged send work request on `qp` using `mr`.
    ///
    /// Returns the work request identifier reported in the completion queue.
    ///
    /// # Errors
    ///
    /// Returns an error if the device is closed, `qp` is not ready to send, or `mr` is invalid.
    fn post_send(&self, qp: QpHandle, mr: MrHandle, tag: u64, data: Bytes) -> Result<u64>;

    /// Posts a tagged receive work request on `qp` using `mr` bounded by `max_len`.
    ///
    /// Returns the work request identifier reported in the completion queue.
    ///
    /// # Errors
    ///
    /// Returns an error if the device is closed, `qp` cannot receive, or `mr` is invalid.
    fn post_recv(&self, qp: QpHandle, mr: MrHandle, tag: u64, max_len: usize) -> Result<u64>;

    /// Polls the completion queue associated with `qp` without blocking.
    ///
    /// Returns `Ok(None)` when no completion entry is ready.
    ///
    /// # Errors
    ///
    /// Returns an error if `qp` is unknown or polling fails.
    fn poll_cq(&self, qp: QpHandle) -> Result<Option<CqEntry>>;

    /// Closes this device handle and releases associated resources.
    ///
    /// # Errors
    ///
    /// Returns an error if shutdown fails.
    fn shutdown(&self) -> Result<()>;
}
