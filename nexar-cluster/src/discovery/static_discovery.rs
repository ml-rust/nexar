//! Pre-provisioned static cluster discovery backed by caller-supplied TLS config.

use std::sync::Arc;

use nexar_core::{BoxFuture, NexarError, Result};
use nexar_transport::TlsConfig;

use crate::discovery::provider::{
    ClusterMembership, DiscoveryProvider, DiscoveryRequest, PeerDescriptor,
};
use crate::rank::Rank;

/// Static [`DiscoveryProvider`] constructed from an explicit peer table and [`TlsConfig`].
#[derive(Clone)]
pub struct StaticDiscovery {
    cluster_id: String,
    world_size: u32,
    local_rank: Rank,
    peers: Vec<PeerDescriptor>,
    tls_config: Arc<TlsConfig>,
}

impl std::fmt::Debug for StaticDiscovery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StaticDiscovery")
            .field("cluster_id", &self.cluster_id)
            .field("world_size", &self.world_size)
            .field("local_rank", &self.local_rank)
            .field("peer_count", &self.peers.len())
            .finish()
    }
}

impl StaticDiscovery {
    /// Creates a [`StaticDiscovery`] from pre-provisioned descriptors and [`TlsConfig`].
    ///
    /// Membership invariants are checked when [`DiscoveryProvider::discover`] runs.
    #[must_use]
    pub fn new(
        cluster_id: impl Into<String>,
        world_size: u32,
        local_rank: Rank,
        peers: Vec<PeerDescriptor>,
        tls_config: Arc<TlsConfig>,
    ) -> Self {
        Self {
            cluster_id: cluster_id.into(),
            world_size,
            local_rank,
            peers,
            tls_config,
        }
    }
}

impl DiscoveryProvider for StaticDiscovery {
    fn discover<'a>(
        &'a self,
        req: &'a DiscoveryRequest,
    ) -> BoxFuture<'a, Result<ClusterMembership>> {
        Box::pin(async move {
            if !req.cluster_id.is_empty() && req.cluster_id != self.cluster_id {
                return Err(NexarError::InvalidConfig(format!(
                    "discovery cluster_id '{}' does not match static cluster_id '{}'",
                    req.cluster_id, self.cluster_id
                )));
            }
            if req.expected_world_size != 0 && req.expected_world_size != self.world_size {
                return Err(NexarError::InvalidConfig(format!(
                    "discovery expected_world_size {} does not match static world_size {}",
                    req.expected_world_size, self.world_size
                )));
            }
            ClusterMembership::new(
                self.cluster_id.clone(),
                self.world_size,
                self.local_rank,
                self.peers.clone(),
                Arc::clone(&self.tls_config),
            )
        })
    }
}
