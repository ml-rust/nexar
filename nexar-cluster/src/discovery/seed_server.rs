//! Seed coordinator server authenticating workers and issuing ephemeral leaf certs.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use cyphr_core::SecretBytes;
use cyphr_identity::PeerId;
use cyphr_primitives::digest::sha256;
use nexar_core::{DialTarget, NexarError, Result};
use tokio::sync::watch;

use crate::discovery::bootstrap::{
    BootstrapAuthInput, BootstrapTrust, ClusterBootstrapCa, CommitAuthInput, clone_secret_bytes,
    compute_commit_hmac, generate_cluster_nonce, validate_bootstrap_token, verify_bootstrap_hmac,
};
use crate::discovery::seed_codec::encode_wire_peers;
use crate::discovery::seed_wire::{
    BootstrapChannel, SeedMessage, WirePeer, parse_dial_target, read_seed_message,
    write_seed_message,
};
use crate::rank::Rank;

const DEFAULT_IO_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_FORMATION_TIMEOUT: Duration = Duration::from_secs(30);

/// Configuration for [`SeedServer`].
pub struct SeedServerConfig {
    /// Logical cluster identifier that joining workers must match.
    pub cluster_id: String,
    /// Number of workers required before membership commits.
    pub expected_world_size: u32,
    /// Bootstrap trust configuration (must be [`BootstrapTrust::InsecureBootstrapToken`]).
    pub trust: BootstrapTrust,
    /// Per-frame read/write timeout during bootstrap exchanges.
    pub io_timeout: Duration,
    /// Maximum total duration to wait for all expected workers to join.
    pub formation_timeout: Duration,
}

impl SeedServerConfig {
    /// Builds a [`SeedServerConfig`] with default I/O and formation timeouts.
    #[must_use]
    pub fn new(
        cluster_id: impl Into<String>,
        expected_world_size: u32,
        trust: BootstrapTrust,
    ) -> Self {
        Self {
            cluster_id: cluster_id.into(),
            expected_world_size,
            trust,
            io_timeout: DEFAULT_IO_TIMEOUT,
            formation_timeout: DEFAULT_FORMATION_TIMEOUT,
        }
    }
}

struct SeedState {
    used_ranks: BTreeSet<u32>,
    seen_peers: BTreeSet<PeerId>,
    peers: BTreeMap<u32, WirePeer>,
    committed: bool,
}

/// RAII guard that releases a rank reservation if the join fails or cancels before commit.
struct RankReservationGuard<'a> {
    server: &'a SeedServer,
    rank: Rank,
    peer_id: PeerId,
    active: bool,
}

impl<'a> RankReservationGuard<'a> {
    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for RankReservationGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.server.release_if_uncommitted(self.rank, self.peer_id);
        }
    }
}

/// Seed coordinator that authenticates workers and issues ephemeral leaf certificates.
pub struct SeedServer {
    pub(crate) expected_world_size: u32,
    pub(crate) io_timeout: Duration,
    pub(crate) formation_timeout: Duration,
    cluster_id: String,
    token: SecretBytes,
    ca: ClusterBootstrapCa,
    state: Mutex<SeedState>,
    commit_tx: watch::Sender<Option<Vec<WirePeer>>>,
    pub(crate) commit_rx: watch::Receiver<Option<Vec<WirePeer>>>,
    issued_certs: AtomicU64,
    rejected_auth: AtomicU64,
}

impl SeedServer {
    /// Validates `config`, generates an ephemeral [`ClusterCa`](cyphr_pki::ClusterCa), and
    /// initializes a [`SeedServer`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] or [`NexarError::AuthFailed`] on invalid config.
    pub fn new(config: SeedServerConfig) -> Result<Self> {
        if config.cluster_id.is_empty() {
            return Err(NexarError::InvalidConfig(
                "seed cluster_id must not be empty".into(),
            ));
        }
        if config.expected_world_size == 0 {
            return Err(NexarError::InvalidConfig(
                "seed expected_world_size must be greater than zero".into(),
            ));
        }
        if config.io_timeout.is_zero() || config.formation_timeout.is_zero() {
            return Err(NexarError::InvalidConfig(
                "seed timeouts must be greater than zero".into(),
            ));
        }
        let (token, ca_cn, key_alg, validity_secs) = match &config.trust {
            BootstrapTrust::InsecureBootstrapToken {
                token,
                ca_cn,
                key_alg,
                validity_secs,
            } => (
                clone_secret_bytes(token),
                ca_cn.clone(),
                *key_alg,
                *validity_secs,
            ),
            BootstrapTrust::ExplicitCa { .. } | BootstrapTrust::PinnedSpki { .. } => {
                return Err(NexarError::InvalidConfig(
                    "SeedServer requires BootstrapTrust::InsecureBootstrapToken".into(),
                ));
            }
        };
        validate_bootstrap_token(&token)?;
        let ca = ClusterBootstrapCa::generate(&ca_cn, key_alg, validity_secs)?;
        let (commit_tx, commit_rx) = watch::channel(None);
        Ok(Self {
            expected_world_size: config.expected_world_size,
            io_timeout: config.io_timeout,
            formation_timeout: config.formation_timeout,
            cluster_id: config.cluster_id,
            token,
            ca,
            state: Mutex::new(SeedState {
                used_ranks: BTreeSet::new(),
                seen_peers: BTreeSet::new(),
                peers: BTreeMap::new(),
                committed: false,
            }),
            commit_tx,
            commit_rx,
            issued_certs: AtomicU64::new(0),
            rejected_auth: AtomicU64::new(0),
        })
    }

    /// Returns the public DER-encoded certificate of the ephemeral cluster CA.
    #[must_use]
    pub fn ca_cert_der(&self) -> Vec<u8> {
        self.ca.ca_cert_der()
    }

    /// Returns the number of leaf certificates issued to authenticated workers.
    #[must_use]
    pub fn issued_certs_count(&self) -> u64 {
        self.issued_certs.load(Ordering::Acquire)
    }

    /// Returns the number of join attempts rejected for invalid bootstrap authentication.
    #[must_use]
    pub fn rejected_auth_count(&self) -> u64 {
        self.rejected_auth.load(Ordering::Acquire)
    }

    /// Handles one incoming worker connection over any [`BootstrapChannel`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::AuthFailed`] if HMAC verification fails, or timeout/I/O errors.
    pub async fn handle_channel(
        self: Arc<Self>,
        mut channel: Box<dyn BootstrapChannel>,
    ) -> Result<()> {
        let cluster_nonce = generate_cluster_nonce()?;
        let ca_cert_der = self.ca.ca_cert_der();
        write_seed_message(
            &mut channel,
            &SeedMessage::Challenge {
                cluster_id: self.cluster_id.clone(),
                cluster_nonce,
                expected_world_size: self.expected_world_size,
                ca_cert_der: ca_cert_der.clone(),
            },
            self.io_timeout,
        )
        .await?;

        let SeedMessage::JoinRequest {
            cluster_id,
            worker_nonce,
            rank_hint,
            advertise_addr,
            server_name,
            key_alg,
            spki_der,
            auth_tag,
        } = read_seed_message(&mut channel, self.io_timeout).await?
        else {
            self.send_reject(&mut channel, "expected JoinRequest").await;
            return Err(NexarError::DecodeFailed(
                "expected JoinRequest from worker".into(),
            ));
        };

        if cluster_id != self.cluster_id {
            self.rejected_auth.fetch_add(1, Ordering::AcqRel);
            let reason = format!(
                "cluster_id mismatch: expected '{}', got '{cluster_id}'",
                self.cluster_id
            );
            self.send_reject(&mut channel, &reason).await;
            return Err(NexarError::AuthFailed(reason));
        }

        let auth_input = BootstrapAuthInput {
            cluster_id: &cluster_id,
            cluster_nonce: &cluster_nonce,
            worker_nonce: &worker_nonce,
            ca_cert_der: &ca_cert_der,
            worker_spki_der: &spki_der,
            rank_hint,
            advertise_addr: &advertise_addr,
            server_name: &server_name,
            key_alg,
        };
        if let Err(err) = verify_bootstrap_hmac(&self.token, auth_input, &auth_tag) {
            self.rejected_auth.fetch_add(1, Ordering::AcqRel);
            self.send_reject(&mut channel, "bootstrap authentication failed")
                .await;
            return Err(err);
        }

        let peer_addr = match parse_dial_target(&advertise_addr, &server_name) {
            Ok(addr) => addr,
            Err(err) => {
                self.send_reject(&mut channel, &err.to_string()).await;
                return Err(err);
            }
        };
        let peer_id = PeerId::from_spki_sha256(sha256(&spki_der));
        let assigned_rank = match self.reserve_rank(rank_hint, peer_id) {
            Ok(rank) => rank,
            Err(err) => {
                self.send_reject(&mut channel, &err.to_string()).await;
                return Err(err);
            }
        };
        let mut guard = RankReservationGuard {
            server: self.as_ref(),
            rank: assigned_rank,
            peer_id,
            active: true,
        };

        let cn = if server_name.is_empty() {
            format!("rank-{}", assigned_rank.get())
        } else {
            server_name.clone()
        };
        let ip_san = match &peer_addr {
            DialTarget::Socket { addr, .. } => Some(addr.ip().to_string()),
            _ => None,
        };
        let leaf_cert_der = match self.ca.issue_worker_cert_for_spki(
            &cn,
            &server_name,
            ip_san.as_deref(),
            key_alg,
            &spki_der,
        ) {
            Ok(der) => der,
            Err(err) => {
                self.send_reject(&mut channel, &format!("certificate issuance failed: {err}"))
                    .await;
                return Err(err);
            }
        };
        self.issued_certs.fetch_add(1, Ordering::AcqRel);

        self.commit_peer(WirePeer {
            rank: assigned_rank,
            peer_id,
            addr: peer_addr,
            server_name: (!server_name.is_empty()).then_some(server_name),
        });

        let peers = self.wait_for_commit().await?;
        guard.disarm();
        let encoded_peers = encode_wire_peers(&peers)?;
        let commit_mac = compute_commit_hmac(
            &self.token,
            CommitAuthInput {
                cluster_id: &self.cluster_id,
                cluster_nonce: &cluster_nonce,
                worker_nonce: &worker_nonce,
                assigned_rank: assigned_rank.get(),
                world_size: self.expected_world_size,
                ca_cert_der: &ca_cert_der,
                leaf_cert_der: &leaf_cert_der,
                encoded_peers: &encoded_peers,
            },
        )?;
        write_seed_message(
            &mut channel,
            &SeedMessage::JoinCommit {
                assigned_rank,
                world_size: self.expected_world_size,
                leaf_cert_der,
                ca_cert_der,
                peers,
                commit_mac,
            },
            self.io_timeout,
        )
        .await
    }

    async fn send_reject(&self, channel: &mut Box<dyn BootstrapChannel>, reason: &str) {
        let _ = write_seed_message(
            channel,
            &SeedMessage::JoinReject {
                reason: reason.to_owned(),
            },
            self.io_timeout,
        )
        .await;
    }

    fn reserve_rank(&self, rank_hint: Option<u32>, peer_id: PeerId) -> Result<Rank> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.seen_peers.contains(&peer_id) {
            return Err(NexarError::InvalidConfig(format!(
                "duplicate peer_id {peer_id} attempted to join seed"
            )));
        }
        let max_len = usize::try_from(self.expected_world_size).unwrap_or(usize::MAX);
        if state.used_ranks.len() >= max_len {
            return Err(NexarError::ResourceLimitExceeded {
                limit: "cluster_world_size",
                max: u64::from(self.expected_world_size),
                actual: u64::try_from(state.used_ranks.len()).unwrap_or(u64::MAX),
            });
        }
        let chosen = match rank_hint {
            Some(hint) if hint < self.expected_world_size && !state.used_ranks.contains(&hint) => {
                hint
            }
            _ => (0..self.expected_world_size)
                .find(|r| !state.used_ranks.contains(r))
                .ok_or_else(|| NexarError::InvalidConfig("no available ranks left".into()))?,
        };
        state.used_ranks.insert(chosen);
        state.seen_peers.insert(peer_id);
        Ok(Rank(chosen))
    }

    fn release_if_uncommitted(&self, rank: Rank, peer_id: PeerId) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.committed {
            return;
        }
        state.used_ranks.remove(&rank.get());
        state.seen_peers.remove(&peer_id);
        state.peers.remove(&rank.get());
    }

    fn commit_peer(&self, peer: WirePeer) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.peers.insert(peer.rank.get(), peer);
        let expected = usize::try_from(self.expected_world_size).unwrap_or(usize::MAX);
        if state.peers.len() == expected {
            state.committed = true;
            let list: Vec<WirePeer> = state.peers.values().cloned().collect();
            let _ = self.commit_tx.send(Some(list));
        }
    }

    async fn wait_for_commit(&self) -> Result<Vec<WirePeer>> {
        let mut rx = self.commit_rx.clone();
        let timeout = self.formation_timeout;
        let result = tokio::time::timeout(timeout, async move {
            loop {
                if let Some(peers) = rx.borrow().clone() {
                    return Ok(peers);
                }
                if rx.changed().await.is_err() {
                    return Err(NexarError::Closed);
                }
            }
        })
        .await;
        match result {
            Ok(inner) => inner,
            Err(_) => Err(NexarError::Timeout {
                stage: "seed_formation",
                timeout_ms: u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
            }),
        }
    }
}
