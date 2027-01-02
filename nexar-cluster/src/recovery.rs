//! Failure detection, BLAKE3-verified checkpoints, and cluster fault recovery.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use bytes::Bytes;
use cyphr_core::ct_eq;
use cyphr_primitives::blake3_bao::Blake3Hasher;
use nexar_core::{DialTarget, NexarError, Priority, Result, TrafficClass, Transport};
use nexar_transport::TlsConfig;
use tokio::task::JoinSet;

use crate::comm::communicator::Communicator;
use crate::comm::config::ClusterConfig;
use crate::comm::forward::OutboundFrame;
use crate::comm::wire::MsgKind;
use crate::discovery::{ClusterMembership, PeerDescriptor};
use crate::rank::Rank;

const CHECKPOINT_DOMAIN: &[u8] = b"nexar-cluster-checkpoint-v1\0";
const HEARTBEAT_PING: &[u8] = b"PING";
const HEARTBEAT_PONG: &[u8] = b"PONG";

/// Policy selecting how [`Communicator::recover_from_failure`] responds to failed ranks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecoveryPolicy {
    /// Abort recovery and return [`NexarError::PeerDisconnected`].
    Abort,
    /// Exclude failed ranks, renumber survivors `0..M`, and shrink the cluster.
    ExcludeAndShrink,
    /// Substitute failed ranks with standby spare descriptors while preserving world size.
    ReplaceSpare {
        /// Ordered standby peer descriptors available to replace failed ranks.
        spares: Vec<PeerDescriptor>,
    },
}

/// Integrity-protected cluster checkpoint authenticated by a BLAKE3 digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Checkpoint {
    /// Membership epoch associated with this checkpoint.
    pub epoch: u64,
    /// Member descriptors active when the checkpoint was captured.
    pub members: Vec<PeerDescriptor>,
    /// Opaque application state snapshot payload.
    pub payload: Bytes,
    /// BLAKE3 digest committing to `epoch`, `members`, and `payload`.
    pub blake3_digest: [u8; 32],
}

impl Checkpoint {
    /// Captures a new [`Checkpoint`] and computes its canonical BLAKE3 digest.
    #[must_use]
    pub fn new(epoch: u64, members: Vec<PeerDescriptor>, payload: Bytes) -> Self {
        let blake3_digest = compute_checkpoint_digest(epoch, &members, &payload);
        Self {
            epoch,
            members,
            payload,
            blake3_digest,
        }
    }

    /// Recomputes the BLAKE3 digest and compares in constant time against [`Self::blake3_digest`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::IntegrityMismatch`] when any field has been modified.
    pub fn verify(&self) -> Result<()> {
        let computed = compute_checkpoint_digest(self.epoch, &self.members, &self.payload);
        if ct_eq(&computed, &self.blake3_digest) {
            Ok(())
        } else {
            Err(NexarError::IntegrityMismatch { chunk_index: 0 })
        }
    }
}

/// Computes the canonical BLAKE3 digest over checkpoint epoch, members, and payload.
pub(crate) fn compute_checkpoint_digest(
    epoch: u64,
    members: &[PeerDescriptor],
    payload: &[u8],
) -> [u8; 32] {
    let mut hasher = Blake3Hasher::new();
    hasher.update(CHECKPOINT_DOMAIN);
    hasher.update(&epoch.to_le_bytes());
    let member_count = u64::try_from(members.len()).unwrap_or(u64::MAX);
    hasher.update(&member_count.to_le_bytes());
    for peer in members {
        hash_peer_descriptor(&mut hasher, peer);
    }
    let payload_len = u64::try_from(payload.len()).unwrap_or(u64::MAX);
    hasher.update(&payload_len.to_le_bytes());
    hasher.update(payload);
    hasher.finalize()
}

/// Feeds a canonical encoding of `peer` into `hasher`.
pub(crate) fn hash_peer_descriptor(hasher: &mut Blake3Hasher, peer: &PeerDescriptor) {
    hasher.update(&peer.rank.get().to_le_bytes());
    hasher.update(peer.peer_id.as_bytes());
    match &peer.addr {
        DialTarget::Socket { addr, server_name } => {
            hasher.update(&[1]);
            let s = addr.to_string();
            hasher.update(&(s.len() as u64).to_le_bytes());
            hasher.update(s.as_bytes());
            hash_opt_str(hasher, Some(server_name.as_str()));
        }
        DialTarget::Unix(path) => {
            hasher.update(&[2]);
            let bytes = path.as_os_str().as_encoded_bytes();
            hasher.update(&(bytes.len() as u64).to_le_bytes());
            hasher.update(bytes);
        }
        DialTarget::Sim(name) => {
            hasher.update(&[3]);
            hasher.update(&(name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
        }
        DialTarget::Host { host, port } => {
            hasher.update(&[4]);
            hasher.update(&(host.len() as u64).to_le_bytes());
            hasher.update(host.as_bytes());
            hasher.update(&port.to_le_bytes());
        }
    }
    hash_opt_str(hasher, peer.server_name.as_deref());
}

fn hash_opt_str(hasher: &mut Blake3Hasher, opt: Option<&str>) {
    match opt {
        Some(s) => {
            hasher.update(&[1]);
            hasher.update(&(s.len() as u64).to_le_bytes());
            hasher.update(s.as_bytes());
        }
        None => hasher.update(&[0]),
    }
}

/// Active heartbeat and passive closed-neighbor failure detector.
pub struct FailureDetector {
    probe_timeout: Duration,
    seq: AtomicU64,
}

impl FailureDetector {
    /// Creates a [`FailureDetector`] waiting up to `probe_timeout` for each heartbeat pong.
    #[must_use]
    pub const fn new(probe_timeout: Duration) -> Self {
        Self {
            probe_timeout,
            seq: AtomicU64::new(1),
        }
    }

    /// Detects failed ranks by inspecting closed neighbors and issuing concurrent heartbeat pings.
    ///
    /// Probes run in parallel so worst-case detection latency is bounded by one `probe_timeout`.
    /// Returns failed ranks sorted in ascending order with duplicates removed.
    pub async fn detect_failures(&self, comm: &Communicator) -> Vec<Rank> {
        let mut failed: BTreeSet<Rank> = comm.closed_neighbors().into_iter().collect();
        let local = comm.rank();
        let world_size = comm.world_size();
        let probe_tag = self.seq.fetch_add(1, Ordering::AcqRel);
        let timeout = self.probe_timeout;

        let mut set = JoinSet::new();
        for r in 0..world_size {
            let target = Rank(r);
            if target == local || failed.contains(&target) {
                continue;
            }
            let Ok(target_root) = comm.resolve_root_rank(target) else {
                failed.insert(target);
                continue;
            };
            let root_ref = Arc::clone(comm.root_arc());
            let comm_id = comm.comm_id();
            set.spawn(async move {
                let alive =
                    probe_rank_root(&root_ref, comm_id, target_root, probe_tag, timeout).await;
                (target, alive)
            });
        }
        while let Some(res) = set.join_next().await {
            if let Ok((target, false)) = res {
                failed.insert(target);
            }
        }
        failed.into_iter().collect()
    }
}

async fn probe_rank_root(
    root: &Arc<crate::comm::forward::CommRoot>,
    comm_id: u64,
    target_root: Rank,
    tag: u64,
    timeout: Duration,
) -> bool {
    let send_res = root
        .send_frame(OutboundFrame {
            comm_id,
            msg_kind: MsgKind::Heartbeat,
            dst_rank: target_root,
            tag,
            payload: Bytes::from_static(HEARTBEAT_PING),
            class: TrafficClass::Control,
            priority: Priority::CONTROL,
        })
        .await;
    if send_res.is_err() {
        return false;
    }
    let recv_res = root
        .recv_frame_timeout(comm_id, MsgKind::Heartbeat, target_root.get(), tag, timeout)
        .await;
    matches!(recv_res, Ok(payload) if payload.as_ref() == HEARTBEAT_PONG)
}

impl Communicator {
    /// Closes this communicator locally, removes `failed` ranks, renumbers survivors `0..M`,
    /// increments `epoch`, and forms a fresh live [`Communicator`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `failed` includes the local rank, leaves zero
    /// survivors, or contains an out-of-bounds rank, plus any formation error.
    pub async fn shrink_excluding(
        &self,
        transport: Arc<dyn Transport>,
        tls_config: Arc<TlsConfig>,
        config: ClusterConfig,
        failed: &[Rank],
    ) -> Result<Self> {
        if !self.is_root_comm() {
            return Err(NexarError::InvalidConfig(
                "shrink_excluding is only supported on root communicator".into(),
            ));
        }
        let world_size = self.world_size();
        let failed_set: BTreeSet<Rank> = failed.iter().copied().collect();
        for &rank in &failed_set {
            let _ = Rank::checked_new(rank.get(), world_size)?;
        }
        if failed_set.contains(&self.rank()) {
            return Err(NexarError::InvalidConfig(format!(
                "local rank {} cannot exclude itself during shrink",
                self.rank()
            )));
        }

        let snapshot = self.membership_snapshot();
        let local_peer_id = self.peer_id(self.rank()).ok_or_else(|| {
            NexarError::InvalidConfig("local peer_id missing from communicator".into())
        })?;
        let mut survivors = Vec::with_capacity(snapshot.len().saturating_sub(failed_set.len()));
        for mut peer in snapshot {
            if failed_set.contains(&peer.rank) {
                continue;
            }
            let new_rank = u32::try_from(survivors.len())
                .map_err(|_| NexarError::InvalidConfig("survivor count exceeds u32".into()))?;
            peer.rank = Rank(new_rank);
            survivors.push(peer);
        }
        let new_world_size = u32::try_from(survivors.len())
            .map_err(|_| NexarError::InvalidConfig("survivor count exceeds u32".into()))?;
        if new_world_size == 0 {
            return Err(NexarError::InvalidConfig(
                "shrink_excluding leaves zero surviving ranks".into(),
            ));
        }
        let new_local_rank = survivors
            .iter()
            .find(|p| p.peer_id == local_peer_id)
            .map(|p| p.rank)
            .ok_or_else(|| {
                NexarError::InvalidConfig("local peer missing from survivor membership".into())
            })?;

        let cluster_id = self.cluster_id().to_owned();
        let next_epoch = self.epoch().saturating_add(1);
        let membership = ClusterMembership::new(
            cluster_id,
            new_world_size,
            new_local_rank,
            survivors,
            tls_config,
        )?;
        self.close_local_now();
        Self::form_with_epoch(transport, membership, config, next_epoch).await
    }

    /// Recovers from `failed` ranks according to `policy` after verifying any `checkpoint`.
    ///
    /// When `checkpoint` is provided, [`Checkpoint::verify`] checks BLAKE3 integrity; callers
    /// must also enforce monotonicity against rollback by comparing `checkpoint.epoch` against
    /// their durable last-committed epoch.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::IntegrityMismatch`] if checkpoint verification fails,
    /// [`NexarError::PeerDisconnected`] for [`RecoveryPolicy::Abort`], or config/formation errors.
    pub async fn recover_from_failure(
        &self,
        transport: Arc<dyn Transport>,
        tls_config: Arc<TlsConfig>,
        config: ClusterConfig,
        policy: &RecoveryPolicy,
        failed: &[Rank],
        checkpoint: Option<&Checkpoint>,
    ) -> Result<Self> {
        if !self.is_root_comm() {
            return Err(NexarError::InvalidConfig(
                "recover_from_failure is only supported on root communicator".into(),
            ));
        }
        if let Some(cp) = checkpoint {
            cp.verify()?;
        }
        match policy {
            RecoveryPolicy::Abort => Err(NexarError::PeerDisconnected {
                reason: format!("aborting cluster recovery for failed ranks {failed:?}"),
            }),
            RecoveryPolicy::ExcludeAndShrink => {
                self.shrink_excluding(transport, tls_config, config, failed)
                    .await
            }
            RecoveryPolicy::ReplaceSpare { spares } => {
                let world_size = self.world_size();
                let failed_set: BTreeSet<Rank> = failed.iter().copied().collect();
                for &rank in &failed_set {
                    let _ = Rank::checked_new(rank.get(), world_size)?;
                }
                if failed_set.contains(&self.rank()) {
                    return Err(NexarError::InvalidConfig(format!(
                        "local rank {} cannot be replaced by a spare",
                        self.rank()
                    )));
                }
                if spares.len() < failed_set.len() {
                    return Err(NexarError::InvalidConfig(format!(
                        "need {} spares to replace failed ranks, got {}",
                        failed_set.len(),
                        spares.len()
                    )));
                }
                let local_peer_id = self.peer_id(self.rank()).ok_or_else(|| {
                    NexarError::InvalidConfig("local peer_id missing from communicator".into())
                })?;
                let mut peers = self.membership_snapshot();
                let mut spare_iter = spares.iter();
                for peer in &mut peers {
                    if failed_set.contains(&peer.rank)
                        && let Some(spare) = spare_iter.next()
                    {
                        let kept_rank = peer.rank;
                        *peer = spare.clone();
                        peer.rank = kept_rank;
                    }
                }
                let new_local_rank = peers
                    .iter()
                    .find(|p| p.peer_id == local_peer_id)
                    .map(|p| p.rank)
                    .ok_or_else(|| {
                        NexarError::InvalidConfig("local peer missing after spare swap".into())
                    })?;
                let cluster_id = self.cluster_id().to_owned();
                let next_epoch = self.epoch().saturating_add(1);
                let membership = ClusterMembership::new(
                    cluster_id,
                    world_size,
                    new_local_rank,
                    peers,
                    tls_config,
                )?;
                self.close_local_now();
                Self::form_with_epoch(transport, membership, config, next_epoch).await
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use cyphr_identity::PeerId;

    fn sample_peers() -> Vec<PeerDescriptor> {
        (0..3u32)
            .map(|r| PeerDescriptor {
                rank: Rank(r),
                peer_id: PeerId::from_spki_sha256([r as u8; 32]),
                addr: DialTarget::Sim(format!("node-{r}")),
                server_name: None,
            })
            .collect()
    }

    #[test]
    fn checkpoint_blake3_verify_and_tamper_rejection() {
        let cp = Checkpoint::new(2, sample_peers(), Bytes::from_static(b"weights-v2"));
        cp.verify().unwrap();

        let mut bad_payload = cp.clone();
        bad_payload.payload = Bytes::from_static(b"weights-v3");
        assert!(matches!(
            bad_payload.verify(),
            Err(NexarError::IntegrityMismatch { chunk_index: 0 })
        ));

        let mut bad_epoch = cp.clone();
        bad_epoch.epoch = 3;
        assert!(matches!(
            bad_epoch.verify(),
            Err(NexarError::IntegrityMismatch { chunk_index: 0 })
        ));

        let mut bad_member = cp.clone();
        bad_member.members[1].addr = DialTarget::Sim("evil-node".into());
        assert!(matches!(
            bad_member.verify(),
            Err(NexarError::IntegrityMismatch { chunk_index: 0 })
        ));

        let mut bad_digest = cp;
        bad_digest.blake3_digest[0] ^= 0x01;
        assert!(matches!(
            bad_digest.verify(),
            Err(NexarError::IntegrityMismatch { chunk_index: 0 })
        ));
    }
}
