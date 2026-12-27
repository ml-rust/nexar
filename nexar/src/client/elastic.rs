use crate::cluster::sparse::recompute_routing_table;
use crate::error::{NexarError, Result};
use crate::rpc::registry::RpcRegistry;
use crate::transport::PeerConnection;
use crate::transport::router::{PeerRouter, RouterLimits};
use crate::types::Rank;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::RwLock;

use super::NexarClient;
use super::hash::fnv1a_comm_id;

impl NexarClient {
    /// Rebuild adding new peer connections (elastic grow).
    ///
    /// New ranks are appended after the existing world (no remapping of existing ranks).
    /// Returns a new `NexarClient` with `world_size += new_peers.len()`.
    ///
    /// Each entry pairs the peer's rank in the new communicator with its connection. The
    /// connection's own rank is the one the seed gave the node, and stays unique when
    /// other nodes have left and the ranks were renumbered.
    ///
    /// The new client shares the parent's QUIC connections and routers. Its
    /// own comm_id keeps its receive keys apart from the parent's.
    ///
    /// For sparse topologies, relay infrastructure is inherited from the parent for
    /// existing peers and set up for new peers automatically.
    pub async fn rebuild_adding(
        &self,
        new_peers: Vec<(Rank, Arc<PeerConnection>)>,
    ) -> Result<NexarClient> {
        if new_peers.is_empty() {
            return Err(NexarError::Elastic("no new peers to add".into()));
        }
        let ranks: Vec<Rank> = new_peers.iter().map(|&(rank, _)| rank).collect();
        let comm_id = self.next_grown_comm_id(&ranks);
        let client = self.adding(new_peers, comm_id).await;
        client.watch_joined(&ranks);
        Ok(client)
    }

    /// The comm_id of a communicator grown by `ranks`, the same on every rank.
    pub(super) fn next_grown_comm_id(&self, ranks: &[Rank]) -> u64 {
        let rebuild_gen = self.split_generation.fetch_add(1, Ordering::Relaxed);
        let mut parts: Vec<Vec<u8>> = vec![
            self.comm_id.to_le_bytes().to_vec(),
            rebuild_gen.to_le_bytes().to_vec(),
        ];
        parts.extend(ranks.iter().map(|rank| rank.to_le_bytes().to_vec()));
        fnv1a_comm_id(&parts)
    }

    /// This client with `new_peers` added, as the communicator `new_comm_id`.
    pub(super) async fn adding(
        &self,
        new_peers: Vec<(Rank, Arc<PeerConnection>)>,
        new_comm_id: u64,
    ) -> NexarClient {
        let new_world_size = self.world_size + new_peers.len() as u32;

        // Merge existing peers + new peers.
        let mut merged_peers = HashMap::new();
        // Existing ranks keep their number; their routers are shared.
        let mut rank_map: HashMap<_, _> = (0..self.world_size)
            .map(|rank| (rank, self.resolve_rank(rank)))
            .collect();
        let mut routers = HashMap::new();

        // Keep existing peers (keyed by their current rank, which stays the same).
        for (&peer_rank, peer) in &self.peers {
            merged_peers.insert(peer_rank, Arc::clone(peer));
            let global = self.resolve_rank(peer_rank);
            if let Some(router) = self.routers.get(&global) {
                routers.insert(global, Arc::clone(router));
            }
        }

        // Add new peers and spawn routers for them.
        let mut new_router_handles = Vec::new();
        for (rank, peer) in new_peers {
            let original = peer.rank;
            let conn_clone = peer.conn.clone();
            self.mesh.add_conn(peer.conn.clone());
            let (router, handle) = PeerRouter::spawn_with_limits(
                original,
                conn_clone,
                Arc::clone(&self._pool),
                RouterLimits::from(&*self.config),
            );
            routers.insert(original, Arc::new(router));
            rank_map.insert(rank, original);
            new_router_handles.push(handle);
            merged_peers.insert(rank, peer);
        }

        let routing_table =
            recompute_routing_table(&self.config.topology, self.rank, new_world_size);

        // Inherit parent's relay deliveries for existing peers. For sparse topologies,
        // new peer routers also need relay listeners set up below.
        let relay_deliveries = self.relay_deliveries.clone();

        let mut client = NexarClient {
            rank: self.rank,
            world_size: new_world_size,
            comm_id: new_comm_id,
            peers: merged_peers,
            routers,
            _router_handles: new_router_handles,
            adapter: Arc::clone(&self.adapter),
            _pool: Arc::clone(&self._pool),
            barrier_epoch: AtomicU64::new(0),
            rpc_registry: Arc::new(RwLock::new(RpcRegistry::new())),
            rpc_req_id: AtomicU64::new(0),
            split_generation: AtomicU64::new(0),
            rank_map,
            collective_tag: AtomicU64::new(1),
            config: Arc::clone(&self.config),
            failure_tx: Arc::clone(&self.failure_tx),
            failure_rx: self.failure_rx.clone(),
            routing_table: routing_table.clone(),
            relay_deliveries,
            _relay_handles: Vec::new(),
            mesh: Arc::clone(&self.mesh),
        };

        // Set up relay listeners for new peer routers in sparse topologies.
        if let Some(rt) = routing_table {
            client.setup_relay(rt).await;
        }

        client
    }
}
