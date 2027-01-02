//! RDMA mesh bootstrap exchanging [`RdmaEndpointInfo`] over a [`Communicator`].

use std::sync::Arc;

use nexar_cluster::{Communicator, Rank};
use nexar_core::{NexarError, Result};
use tracing::debug;

use crate::accelerator::RdmaBulkAccelerator;
use crate::device::RdmaDevice;
use crate::state::{MrHandle, QpState, RdmaEndpointInfo};

/// Default base message tag reserved for RDMA endpoint exchange.
pub const DEFAULT_RDMA_BOOTSTRAP_TAG_BASE: u64 = 0x5244_4D41_0000_0000;

const DEFAULT_PORT_NUM: u8 = 1;
const DEFAULT_MAX_MSG_BYTES: usize = 1024 * 1024;
const PSN_MASK_24_BIT: u32 = 0x00FF_FFFF;

/// Configuration governing [`establish_rdma_mesh`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RdmaMeshConfig {
    /// One-based RDMA port number to query on each device.
    pub port_num: u8,
    /// Maximum bulk transfer size in bytes (sizes registered send/recv regions).
    pub max_msg_bytes: usize,
    /// Message tag used for point-to-point endpoint descriptor exchange.
    pub tag_base: u64,
}

impl Default for RdmaMeshConfig {
    fn default() -> Self {
        Self {
            port_num: DEFAULT_PORT_NUM,
            max_msg_bytes: DEFAULT_MAX_MSG_BYTES,
            tag_base: DEFAULT_RDMA_BOOTSTRAP_TAG_BASE,
        }
    }
}

impl RdmaMeshConfig {
    /// Validates mesh bootstrap parameters.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] when `port_num == 0` or `max_msg_bytes == 0`.
    pub fn validate(&self) -> Result<()> {
        if self.port_num == 0 {
            return Err(NexarError::InvalidConfig(
                "RdmaMeshConfig port_num must be greater than zero".into(),
            ));
        }
        if self.max_msg_bytes == 0 {
            return Err(NexarError::InvalidConfig(
                "RdmaMeshConfig max_msg_bytes must be greater than zero".into(),
            ));
        }
        Ok(())
    }
}

struct BootstrapGuard<D: RdmaDevice> {
    device: Arc<D>,
    send_mr: Option<MrHandle>,
    recv_mr: Option<MrHandle>,
    armed: bool,
}

impl<D: RdmaDevice> BootstrapGuard<D> {
    fn new(device: Arc<D>) -> Self {
        Self {
            device,
            send_mr: None,
            recv_mr: None,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl<D: RdmaDevice> Drop for BootstrapGuard<D> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Some(mr) = self.send_mr.take() {
            let _ = self.device.deregister_mr(mr);
        }
        if let Some(mr) = self.recv_mr.take() {
            let _ = self.device.deregister_mr(mr);
        }
        let _ = self.device.shutdown();
    }
}

/// Establishes per-peer RDMA Queue Pairs and attaches typed [`RdmaBulkAccelerator`] handles.
///
/// Every rank calls this collectively on `comm`. Endpoint metadata is exchanged in ascending
/// peer rank order with lower-rank-first send ordering to prevent deadlocks. If setup fails or
/// is cancelled before attachment, registered memory regions are deregistered and the device
/// handle is shut down.
///
/// Returns the number of peer accelerators attached on this rank.
///
/// # Errors
///
/// Returns config, decode, device, closed, or communicator transport errors.
pub async fn establish_rdma_mesh<D, F>(
    comm: &Communicator,
    config: RdmaMeshConfig,
    mut make_device: F,
) -> Result<usize>
where
    D: RdmaDevice + 'static,
    F: FnMut(Rank) -> Result<Arc<D>>,
{
    config.validate()?;
    let my_rank = comm.rank();
    let world_size = comm.world_size();
    let mut attached = 0usize;

    for raw_peer in 0..world_size {
        let peer = Rank(raw_peer);
        if peer == my_rank {
            continue;
        }
        let device = make_device(peer)?;
        let mut guard = BootstrapGuard::new(Arc::clone(&device));
        let port = device.query_port(config.port_num)?;
        let send_mr = device.register_mr(config.max_msg_bytes)?;
        guard.send_mr = Some(send_mr);
        let recv_mr = device.register_mr(config.max_msg_bytes)?;
        guard.recv_mr = Some(recv_mr);
        let qp = device.create_qp()?;
        let _ = device.transition_qp(qp, QpState::Init, None)?;

        let local_info = RdmaEndpointInfo {
            qp_num: qp.qp_num,
            lid: port.lid,
            gid: port.gid,
            psn: my_rank.get().wrapping_mul(17).wrapping_add(1) & PSN_MASK_24_BIT,
            rkey: recv_mr.rkey,
            vaddr: recv_mr.id,
            mtu: port.mtu,
        };
        let encoded = local_info.encode();

        let remote_bytes = if my_rank < peer {
            comm.send(peer, config.tag_base, encoded).await?;
            comm.recv(peer, config.tag_base).await?
        } else {
            let incoming = comm.recv(peer, config.tag_base).await?;
            comm.send(peer, config.tag_base, encoded).await?;
            incoming
        };
        let remote_info = RdmaEndpointInfo::decode(&remote_bytes)?;

        let _ = device.transition_qp(qp, QpState::Rtr, Some(&remote_info))?;
        let _ = device.transition_qp(qp, QpState::Rts, Some(&remote_info))?;

        let accel = Arc::new(RdmaBulkAccelerator::new(
            device,
            qp,
            send_mr,
            recv_mr,
            config.max_msg_bytes,
        )?);
        comm.attach_accelerator(peer, accel)?;
        guard.disarm();
        attached = attached.saturating_add(1);
        debug!(rank = %my_rank, peer = %peer, "attached RDMA bulk accelerator");
    }

    Ok(attached)
}
