//! Core cluster discovery traits, request/response records, and membership validation.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use nexar_core::{BoxFuture, DialTarget, NexarError, PeerAddr, PeerId, Result};
use nexar_transport::TlsConfig;

use crate::rank::Rank;

/// Request passed to [`DiscoveryProvider::discover`].
#[derive(Debug, Clone)]
pub struct DiscoveryRequest {
    /// Logical cluster identifier shared by all participating ranks.
    pub cluster_id: String,
    /// Authenticated peer identifier for the local node.
    pub local_peer_id: PeerId,
    /// Local address advertised to peers for data-plane dialing.
    pub local_addr: PeerAddr,
    /// Expected number of cluster members (`0` accepts provider default).
    pub expected_world_size: u32,
    /// Optional preferred rank hint.
    pub preferred_rank: Option<Rank>,
    /// Upper bound on total discovery duration.
    pub timeout: Duration,
}

/// Reachability and identity record for one cluster member.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerDescriptor {
    /// Contiguous logical rank in `0..world_size`.
    pub rank: Rank,
    /// Cryptographic peer identifier derived from the member's SPKI SHA-256.
    pub peer_id: PeerId,
    /// Dial target used by lower-rank neighbors to connect to this member.
    pub addr: DialTarget,
    /// Optional TLS server name (SNI and certificate verification).
    pub server_name: Option<String>,
}

/// Validated snapshot of cluster membership paired with the data-plane [`TlsConfig`].
#[derive(Clone)]
pub struct ClusterMembership {
    /// Logical cluster identifier.
    pub cluster_id: String,
    /// Total number of members in this cluster.
    pub world_size: u32,
    /// Local member's assigned rank.
    pub local_rank: Rank,
    /// Member descriptors sorted strictly by ascending [`Rank`].
    pub peers: Vec<PeerDescriptor>,
    /// Data-plane TLS 1.3 mTLS configuration for neighbor connections.
    pub tls_config: Arc<TlsConfig>,
}

impl fmt::Debug for ClusterMembership {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClusterMembership")
            .field("cluster_id", &self.cluster_id)
            .field("world_size", &self.world_size)
            .field("local_rank", &self.local_rank)
            .field("peer_count", &self.peers.len())
            .finish()
    }
}

impl ClusterMembership {
    /// Validates invariants, sorts `peers` by rank, and constructs [`ClusterMembership`].
    ///
    /// Enforces non-empty `cluster_id`, `world_size > 0`, `local_rank < world_size`,
    /// contiguous unique ranks `0..world_size`, and unique [`PeerId`] values.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if any membership invariant fails.
    pub fn new(
        cluster_id: impl Into<String>,
        world_size: u32,
        local_rank: Rank,
        mut peers: Vec<PeerDescriptor>,
        tls_config: Arc<TlsConfig>,
    ) -> Result<Self> {
        let cluster_id = cluster_id.into();
        if cluster_id.is_empty() {
            return Err(NexarError::InvalidConfig(
                "cluster_id must not be empty".into(),
            ));
        }
        if world_size == 0 {
            return Err(NexarError::InvalidConfig(
                "world_size must be greater than zero".into(),
            ));
        }
        let _ = Rank::checked_new(local_rank.get(), world_size)?;
        let expected_len = usize::try_from(world_size).map_err(|_| {
            NexarError::InvalidConfig(format!("world_size {world_size} does not fit in usize"))
        })?;
        if peers.len() != expected_len {
            return Err(NexarError::InvalidConfig(format!(
                "expected {expected_len} peer descriptors for world_size {world_size}, got {}",
                peers.len()
            )));
        }

        let mut seen_ranks = BTreeSet::new();
        let mut seen_peers = BTreeSet::new();
        for peer in &peers {
            let _ = Rank::checked_new(peer.rank.get(), world_size)?;
            if !seen_ranks.insert(peer.rank) {
                return Err(NexarError::InvalidConfig(format!(
                    "duplicate rank {} in cluster membership",
                    peer.rank
                )));
            }
            if !seen_peers.insert(peer.peer_id) {
                return Err(NexarError::InvalidConfig(format!(
                    "duplicate peer_id {} in cluster membership",
                    peer.peer_id
                )));
            }
        }
        for r in 0..world_size {
            if !seen_ranks.contains(&Rank(r)) {
                return Err(NexarError::InvalidConfig(format!(
                    "missing rank {r} in cluster membership for world_size {world_size}"
                )));
            }
        }
        if !seen_ranks.contains(&local_rank) {
            return Err(NexarError::InvalidConfig(format!(
                "local_rank {local_rank} is absent from cluster membership"
            )));
        }

        peers.sort_by_key(|p| p.rank);
        Ok(Self {
            cluster_id,
            world_size,
            local_rank,
            peers,
            tls_config,
        })
    }

    /// Returns the descriptor for `rank`, if present.
    #[must_use]
    pub fn peer(&self, rank: Rank) -> Option<&PeerDescriptor> {
        let idx = rank.as_usize().ok()?;
        self.peers.get(idx).filter(|p| p.rank == rank)
    }

    /// Returns the rank bound to `peer_id`, if present.
    #[must_use]
    pub fn rank_of(&self, peer_id: &PeerId) -> Option<Rank> {
        self.peers
            .iter()
            .find(|p| &p.peer_id == peer_id)
            .map(|p| p.rank)
    }

    /// Returns the descriptor for `self.local_rank`, if present.
    #[must_use]
    pub fn local_peer(&self) -> Option<&PeerDescriptor> {
        self.peer(self.local_rank)
    }
}

/// Asynchronous provider that resolves cluster membership and data-plane TLS config.
pub trait DiscoveryProvider: Send + Sync {
    /// Discovers peers for `req` and returns a validated [`ClusterMembership`].
    fn discover<'a>(
        &'a self,
        req: &'a DiscoveryRequest,
    ) -> BoxFuture<'a, Result<ClusterMembership>>;
}
