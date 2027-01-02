//! Elastic membership transitions (`Join` / `Leave`) with checkpoint barriers.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use cyphr_core::ct_eq;
use cyphr_primitives::blake3_bao::Blake3Hasher;
use nexar_core::{NexarError, Result, Transport};
use nexar_transport::TlsConfig;

use crate::collectives::config::CollectiveCtx;
use crate::comm::communicator::Communicator;
use crate::comm::config::ClusterConfig;
use crate::comm::wire::MsgKind;
use crate::discovery::{ClusterMembership, PeerDescriptor};
use crate::rank::Rank;
use crate::recovery::{Checkpoint, hash_peer_descriptor};

const ELASTIC_DOMAIN: &[u8] = b"nexar-cluster-elastic-v1\0";
const SHUTDOWN_DRAIN_GRACE: Duration = Duration::from_millis(50);

/// Requested elastic membership transition coordinated on [`MsgKind::Elastic`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ElasticMembershipChange {
    /// Append a new member at rank `world_size`, growing the cluster to `N + 1`.
    Join(PeerDescriptor),
    /// Gracefully remove an existing rank and renumber survivors to `0..(N - 1)`.
    Leave(Rank),
}

impl ElasticMembershipChange {
    /// Computes a canonical 32-byte BLAKE3 commitment to `epoch` and this change.
    #[must_use]
    pub fn commitment(&self, epoch: u64) -> [u8; 32] {
        let mut hasher = Blake3Hasher::new();
        hasher.update(ELASTIC_DOMAIN);
        hasher.update(&epoch.to_le_bytes());
        match self {
            Self::Join(peer) => {
                hasher.update(&[1]);
                hash_peer_descriptor(&mut hasher, peer);
            }
            Self::Leave(rank) => {
                hasher.update(&[2]);
                hasher.update(&rank.get().to_le_bytes());
            }
        }
        hasher.finalize()
    }
}

/// Coordinates elastic `Join` and `Leave` transitions with `MsgKind::Elastic` barriers.
#[derive(Debug, Clone, Copy)]
pub struct ElasticController {
    io_timeout: Duration,
}

/// Convenience alias matching coordinator terminology.
pub type ElasticCoordinator = ElasticController;

impl ElasticController {
    /// Creates an [`ElasticController`] with the given barrier timeout.
    #[must_use]
    pub const fn new(io_timeout: Duration) -> Self {
        Self { io_timeout }
    }

    /// Runs a dissemination barrier over [`MsgKind::Elastic`] verifying every rank agrees on
    /// `(epoch, change)`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::IntegrityMismatch`] if peers propose conflicting transitions, or
    /// closed, disconnected, timeout, and transport errors.
    pub async fn checkpoint_barrier(
        &self,
        comm: &Communicator,
        epoch: u64,
        change: &ElasticMembershipChange,
    ) -> Result<()> {
        if comm.is_closed() {
            return Err(NexarError::Closed);
        }
        let n = comm.world_size();
        if n <= 1 {
            return Ok(());
        }
        let digest = change.commitment(epoch);
        let payload = Bytes::copy_from_slice(&digest);
        let mut ctx = CollectiveCtx::new(
            comm.root_arc(),
            comm.comm_id(),
            comm.comm_members(),
            comm.rank().get(),
            epoch,
            self.io_timeout,
            MsgKind::Elastic,
        )?;
        let r = ctx.local_rank;
        let mut dist = 1u32;
        while dist < n {
            let dst = (r + dist) % n;
            let src = (r + n - dist) % n;
            let step = ctx.next_step();
            let send_fut = ctx.send_step(dst, step, payload.clone());
            let recv_fut = ctx.recv_step(src, step);
            let ((), got) = tokio::try_join!(send_fut, recv_fut)?;
            if got.len() != 32 || !ct_eq(&got, &digest) {
                return Err(NexarError::IntegrityMismatch { chunk_index: 0 });
            }
            dist <<= 1;
        }
        Ok(())
    }

    /// Executes an elastic membership change across an existing communicator.
    ///
    /// Existing ranks run an [`MsgKind::Elastic`] checkpoint barrier, immediately close their
    /// old local endpoint/sessions, and form a rebuilt [`Communicator`] at `epoch + 1`.
    /// A rank matching [`ElasticMembershipChange::Leave`] receives `Ok(None)`.
    ///
    /// # Errors
    ///
    /// Returns config, integrity mismatch, timeout, closed, or formation errors.
    #[allow(clippy::too_many_arguments)]
    pub async fn transition(
        &self,
        comm: &Communicator,
        transport: Arc<dyn Transport>,
        tls_config: Arc<TlsConfig>,
        config: ClusterConfig,
        change: ElasticMembershipChange,
        checkpoint: Option<&Checkpoint>,
    ) -> Result<Option<Communicator>> {
        if !comm.is_root_comm() {
            return Err(NexarError::InvalidConfig(
                "elastic transition is only supported on root communicator".into(),
            ));
        }
        if let Some(cp) = checkpoint {
            cp.verify()?;
        }
        let current_epoch = comm.epoch();
        let next_epoch = current_epoch.saturating_add(1);
        let cluster_id = comm.cluster_id().to_owned();
        let local_peer_id = comm.peer_id(comm.rank()).ok_or_else(|| {
            NexarError::InvalidConfig("local peer_id missing from communicator".into())
        })?;
        let snapshot = comm.membership_snapshot();
        let world_size = comm.world_size();

        let (new_peers, is_leaving) = match &change {
            ElasticMembershipChange::Join(new_peer) => {
                if snapshot.iter().any(|p| p.peer_id == new_peer.peer_id) {
                    return Err(NexarError::InvalidConfig(format!(
                        "joining peer_id {} is already a cluster member",
                        new_peer.peer_id
                    )));
                }
                let mut peers = snapshot;
                let mut appended = new_peer.clone();
                appended.rank = Rank(world_size);
                peers.push(appended);
                (peers, false)
            }
            ElasticMembershipChange::Leave(leave_rank) => {
                let _ = Rank::checked_new(leave_rank.get(), world_size)?;
                if world_size <= 1 {
                    return Err(NexarError::InvalidConfig(
                        "cannot leave a single-rank communicator".into(),
                    ));
                }
                let leaving_self = comm.rank() == *leave_rank;
                let mut peers = Vec::with_capacity(snapshot.len().saturating_sub(1));
                for mut peer in snapshot {
                    if peer.rank == *leave_rank {
                        continue;
                    }
                    let new_rank = u32::try_from(peers.len()).map_err(|_| {
                        NexarError::InvalidConfig("survivor count exceeds u32".into())
                    })?;
                    peer.rank = Rank(new_rank);
                    peers.push(peer);
                }
                (peers, leaving_self)
            }
        };

        self.checkpoint_barrier(comm, current_epoch, &change)
            .await?;
        if world_size > 1 {
            tokio::time::sleep(SHUTDOWN_DRAIN_GRACE).await;
        }
        comm.close_local_now();

        if is_leaving {
            return Ok(None);
        }

        let new_world_size = u32::try_from(new_peers.len())
            .map_err(|_| NexarError::InvalidConfig("new world_size exceeds u32".into()))?;
        let new_local_rank = new_peers
            .iter()
            .find(|p| p.peer_id == local_peer_id)
            .map(|p| p.rank)
            .ok_or_else(|| {
                NexarError::InvalidConfig("local peer missing after elastic transition".into())
            })?;
        let membership = ClusterMembership::new(
            cluster_id,
            new_world_size,
            new_local_rank,
            new_peers,
            tls_config,
        )?;
        let rebuilt =
            Communicator::form_with_epoch(transport, membership, config, next_epoch).await?;
        Ok(Some(rebuilt))
    }

    /// Joins a newly added member at rank `existing_peers.len()` into an elastic cluster.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] on duplicate `peer_id` or formation errors.
    #[allow(clippy::too_many_arguments)]
    pub async fn join_new_member(
        &self,
        transport: Arc<dyn Transport>,
        tls_config: Arc<TlsConfig>,
        config: ClusterConfig,
        cluster_id: impl Into<String>,
        mut existing_peers: Vec<PeerDescriptor>,
        mut new_peer: PeerDescriptor,
        new_epoch: u64,
    ) -> Result<Communicator> {
        if existing_peers.iter().any(|p| p.peer_id == new_peer.peer_id) {
            return Err(NexarError::InvalidConfig(format!(
                "joining peer_id {} is already present in existing_peers",
                new_peer.peer_id
            )));
        }
        let join_rank = u32::try_from(existing_peers.len())
            .map_err(|_| NexarError::InvalidConfig("existing_peers length exceeds u32".into()))?;
        new_peer.rank = Rank(join_rank);
        existing_peers.push(new_peer);
        let new_world_size = join_rank
            .checked_add(1)
            .ok_or_else(|| NexarError::InvalidConfig("world_size overflow on join".into()))?;
        let membership = ClusterMembership::new(
            cluster_id,
            new_world_size,
            Rank(join_rank),
            existing_peers,
            tls_config,
        )?;
        Communicator::form_with_epoch(transport, membership, config, new_epoch).await
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use cyphr_identity::PeerId;
    use nexar_core::DialTarget;

    #[test]
    fn elastic_commitment_distinguishes_epoch_and_change() {
        let p = PeerDescriptor {
            rank: Rank(3),
            peer_id: PeerId::from_spki_sha256([9u8; 32]),
            addr: DialTarget::Sim("node-3".into()),
            server_name: None,
        };
        let join_e0 = ElasticMembershipChange::Join(p.clone()).commitment(0);
        let join_e1 = ElasticMembershipChange::Join(p).commitment(1);
        let leave_e0 = ElasticMembershipChange::Leave(Rank(3)).commitment(0);
        assert_ne!(join_e0, join_e1);
        assert_ne!(join_e0, leave_e0);
    }
}
