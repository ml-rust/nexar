use crate::cluster::HealthMonitor;
use crate::cluster::sparse::RoutingTable;
use crate::config::NexarConfig;
use crate::device::DeviceAdapter;
use crate::error::{NexarError, Result};
use crate::rpc::RpcDispatcher;
use crate::rpc::registry::{RpcHandler, RpcRegistry};
use crate::transport::PeerConnection;
use crate::transport::buffer_pool::{BufferPool, PoolProfile};
use crate::transport::relay::RelayDeliveries;
use crate::transport::router::{PeerRouter, RouterLimits};
use crate::types::Rank;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::{RwLock, watch};

/// The main async API for nexar distributed communication.
///
/// Holds peer connections (for sending) and per-peer routers (for receiving).
/// The routers run as background tasks that demultiplex incoming QUIC streams
/// by receive key. A receive takes only messages of its own key: its
/// communicator, its lane, and its tag. Messages of one key from one peer
/// arrive in send order. See [`PeerRouter`] for the exact guarantees.
///
/// # Example
///
/// ```no_run
/// use nexar::client::NexarClient;
/// use nexar::device::CpuAdapter;
/// use std::sync::Arc;
///
/// # async fn example() -> nexar::error::Result<()> {
/// let adapter = Arc::new(CpuAdapter::new());
/// let clients = NexarClient::bootstrap_local(4, adapter).await?;
///
/// // Each client has a unique rank in [0, world_size).
/// assert_eq!(clients[0].rank(), 0);
/// assert_eq!(clients[0].world_size(), 4);
/// # Ok(())
/// # }
/// ```
pub struct NexarClient {
    pub(super) rank: Rank,
    pub(super) world_size: u32,
    /// Communicator ID. 0 = default (root) communicator.
    pub(super) comm_id: u64,
    /// Sending side: one `PeerConnection` per remote rank.
    pub(crate) peers: HashMap<Rank, Arc<PeerConnection>>,
    /// Receiving side: one `PeerRouter` per remote rank, keyed by original
    /// rank. Split and rebuilt clients share the parent's routers.
    pub(super) routers: HashMap<Rank, Arc<PeerRouter>>,
    /// Background tasks; kept alive for the lifetime of this client.
    pub(super) _router_handles: Vec<tokio::task::JoinHandle<Result<()>>>,
    pub(super) adapter: Arc<dyn DeviceAdapter>,
    /// Shared buffer pool for router read buffers.
    pub(super) _pool: Arc<BufferPool>,
    pub(super) barrier_epoch: AtomicU64,
    pub(super) rpc_registry: Arc<RwLock<RpcRegistry>>,
    pub(super) rpc_req_id: AtomicU64,
    /// Per-client split generation counter.
    pub(super) split_generation: AtomicU64,
    /// Global rank mapping: new_rank -> original_rank (for split clients).
    pub(super) rank_map: HashMap<Rank, Rank>,
    /// Counter for generating unique collective tags.
    pub(super) collective_tag: AtomicU64,
    /// Runtime configuration (timeouts, thresholds).
    pub(crate) config: Arc<NexarConfig>,
    /// Sender for failure notifications (health monitor writes here).
    pub(super) failure_tx: Arc<watch::Sender<Vec<Rank>>>,
    /// Receiver for failure notifications (application reads here).
    pub(super) failure_rx: watch::Receiver<Vec<Rank>>,
    /// Routing table for sparse topologies (None for full mesh).
    pub(crate) routing_table: Option<Arc<RoutingTable>>,
    /// Relay delivery channels for messages arriving via intermediate hops.
    pub(crate) relay_deliveries: Option<Arc<RelayDeliveries>>,
    /// Background relay listener task handles.
    pub(super) _relay_handles: Vec<tokio::task::JoinHandle<()>>,
    /// Connections and endpoints shared with every client derived from this
    /// one. The last owner to drop closes them.
    pub(crate) mesh: Arc<super::shutdown::MeshOwner>,
}

impl NexarClient {
    /// Create a client from pre-established peer connections.
    pub fn new(
        rank: Rank,
        world_size: u32,
        peers: HashMap<Rank, PeerConnection>,
        adapter: Arc<dyn DeviceAdapter>,
    ) -> Self {
        Self::new_with_config(
            rank,
            world_size,
            peers,
            adapter,
            PoolProfile::Training,
            NexarConfig::from_env(),
        )
    }

    /// Create a client with a specific buffer pool profile.
    pub fn new_with_profile(
        rank: Rank,
        world_size: u32,
        peers: HashMap<Rank, PeerConnection>,
        adapter: Arc<dyn DeviceAdapter>,
        profile: PoolProfile,
    ) -> Self {
        Self::new_with_config(
            rank,
            world_size,
            peers,
            adapter,
            profile,
            NexarConfig::from_env(),
        )
    }

    /// Create a client with a specific buffer pool profile and config.
    pub fn new_with_config(
        rank: Rank,
        world_size: u32,
        peers: HashMap<Rank, PeerConnection>,
        adapter: Arc<dyn DeviceAdapter>,
        profile: PoolProfile,
        config: NexarConfig,
    ) -> Self {
        let pool = BufferPool::with_profile(profile);
        Self::build(rank, world_size, peers, adapter, pool, config)
    }

    /// Create a client with a user-supplied buffer pool.
    ///
    /// Use this to share a single pool across multiple clients, or to pass
    /// a pool built with [`crate::PoolBuilder`] for custom tier sizing.
    pub fn new_with_pool(
        rank: Rank,
        world_size: u32,
        peers: HashMap<Rank, PeerConnection>,
        adapter: Arc<dyn DeviceAdapter>,
        pool: Arc<BufferPool>,
    ) -> Self {
        Self::new_with_pool_and_config(
            rank,
            world_size,
            peers,
            adapter,
            pool,
            NexarConfig::from_env(),
        )
    }

    /// Create a client with a user-supplied buffer pool and config.
    pub fn new_with_pool_and_config(
        rank: Rank,
        world_size: u32,
        peers: HashMap<Rank, PeerConnection>,
        adapter: Arc<dyn DeviceAdapter>,
        pool: Arc<BufferPool>,
        config: NexarConfig,
    ) -> Self {
        Self::build(rank, world_size, peers, adapter, pool, config)
    }

    /// Shared constructor logic for all `new_*` variants.
    fn build(
        rank: Rank,
        world_size: u32,
        peers: HashMap<Rank, PeerConnection>,
        adapter: Arc<dyn DeviceAdapter>,
        pool: Arc<BufferPool>,
        config: NexarConfig,
    ) -> Self {
        let mut peer_arcs: HashMap<Rank, Arc<PeerConnection>> = HashMap::new();
        let mut routers: HashMap<Rank, Arc<PeerRouter>> = HashMap::new();
        let mut handles = Vec::new();

        let mesh = Arc::new(super::shutdown::MeshOwner::default());
        for (peer_rank, peer_conn) in peers {
            let conn_clone = peer_conn.conn.clone();
            mesh.add_conn(peer_conn.conn.clone());
            let (router, handle) = PeerRouter::spawn_with_limits(
                peer_rank,
                conn_clone,
                Arc::clone(&pool),
                RouterLimits::from(&config),
            );
            peer_arcs.insert(peer_rank, Arc::new(peer_conn));
            routers.insert(peer_rank, Arc::new(router));
            handles.push(handle);
        }

        let (failure_tx, failure_rx) = watch::channel(Vec::new());
        let failure_tx = Arc::new(failure_tx);
        let watched = peer_arcs.values().cloned().collect();
        spawn_monitor(&config, watched, &failure_tx, &mesh);

        Self {
            rank,
            world_size,
            comm_id: 0,
            peers: peer_arcs,
            routers,
            _router_handles: handles,
            adapter,
            _pool: pool,
            barrier_epoch: AtomicU64::new(0),
            rpc_registry: Arc::new(RwLock::new(RpcRegistry::new())),
            rpc_req_id: AtomicU64::new(0),
            split_generation: AtomicU64::new(0),
            rank_map: HashMap::new(),
            collective_tag: AtomicU64::new(1),
            config: Arc::new(config),
            failure_tx,
            failure_rx,
            routing_table: None,
            relay_deliveries: None,
            _relay_handles: Vec::new(),
            mesh,
        }
    }

    /// Watch the heartbeats of `ranks`, which joined after the root client was built.
    pub(super) fn watch_joined(&self, ranks: &[Rank]) {
        let joined = ranks
            .iter()
            .filter_map(|rank| self.peers.get(rank).cloned())
            .collect();
        spawn_monitor(&self.config, joined, &self.failure_tx, &self.mesh);
    }

    /// The device adapter, to share it with another client.
    pub(crate) fn shared_adapter(&self) -> Arc<dyn DeviceAdapter> {
        Arc::clone(&self.adapter)
    }

    /// Get the next barrier epoch (per-client counter).
    pub(crate) fn next_barrier_epoch(&self) -> u64 {
        self.barrier_epoch.fetch_add(1, Ordering::Relaxed)
    }

    /// Register an RPC handler for a function ID.
    pub async fn register_rpc(&self, fn_id: u16, handler: RpcHandler) {
        let mut reg = self.rpc_registry.write().await;
        reg.register(fn_id, handler);
    }

    /// Get a reference to the RPC dispatcher for this client.
    pub fn rpc_dispatcher(&self) -> RpcDispatcher {
        RpcDispatcher::new(Arc::clone(&self.rpc_registry))
    }

    /// This client's rank within its communicator group (0-indexed).
    pub fn rank(&self) -> Rank {
        self.rank
    }

    /// Total number of ranks in the communicator group.
    pub fn world_size(&self) -> u32 {
        self.world_size
    }

    /// The communicator ID (0 = root communicator).
    pub fn comm_id(&self) -> u64 {
        self.comm_id
    }

    /// Reference to the device adapter used for memory staging.
    pub fn adapter(&self) -> &dyn DeviceAdapter {
        self.adapter.as_ref()
    }

    /// Runtime configuration.
    pub fn config(&self) -> &NexarConfig {
        &self.config
    }

    /// Get a reference to a peer connection (for sending).
    pub fn peer(&self, rank: Rank) -> Result<&Arc<PeerConnection>> {
        self.peers
            .get(&rank)
            .ok_or(NexarError::UnknownPeer { rank })
    }

    /// Resolve a rank in this communicator to the original (global) rank.
    /// For the root communicator, this is identity.
    pub(crate) fn resolve_rank(&self, rank: Rank) -> Rank {
        self.rank_map.get(&rank).copied().unwrap_or(rank)
    }

    /// The ranks in this communicator of the nodes with the given `original` ranks.
    ///
    /// A node that is not part of this communicator has none, so an earlier rebuild has
    /// already dealt with it.
    pub fn current_ranks(&self, original: &[Rank]) -> Vec<Rank> {
        (0..self.world_size)
            .filter(|&rank| original.contains(&self.resolve_rank(rank)))
            .collect()
    }

    /// Get a receiver that notifies when peers are detected as failed.
    ///
    /// The receiver yields the list of every peer that failed so far, whenever it changes.
    /// The list holds ranks of the original communicator. On a client that a rebuild or a
    /// split returned, pass it to [`current_ranks`](Self::current_ranks) first.
    /// Use `.changed().await` to wait for the next failure event.
    pub fn failure_watch(&self) -> watch::Receiver<Vec<Rank>> {
        self.failure_rx.clone()
    }

    /// The tag of the next collective, the same on every rank.
    pub(crate) fn next_collective_tag(&self) -> u64 {
        crate::collective::helpers::base_tag(self.collective_tag.fetch_add(1, Ordering::Relaxed))
    }

    /// Close all peer connections immediately.
    ///
    /// This sends a QUIC `CONNECTION_CLOSE` frame to every peer, causing
    /// their in-flight sends/recvs to fail promptly. Useful for graceful
    /// shutdown and fault-injection testing.
    pub fn close(&self) {
        for peer in self.peers.values() {
            peer.conn.close(0u32.into(), b"closed");
        }
    }

    /// Returns true if `rank` is a direct peer (has a QUIC connection).
    pub fn has_direct_peer(&self, rank: Rank) -> bool {
        self.peers.contains_key(&rank)
    }

    /// Returns true if the topology is sparse (not full mesh).
    pub fn is_sparse(&self) -> bool {
        self.routing_table.is_some()
    }
}

/// Send heartbeats to `peers` and report the ones that fail, by their original rank, until
/// `mesh` closes.
fn spawn_monitor(
    config: &NexarConfig,
    peers: Vec<Arc<PeerConnection>>,
    failure_tx: &Arc<watch::Sender<Vec<Rank>>>,
    mesh: &super::shutdown::MeshOwner,
) {
    let monitor = HealthMonitor::with_timeout(config.heartbeat_interval, config.heartbeat_timeout);
    let peers = peers.into_iter().map(|peer| (peer.rank, peer)).collect();
    let task = monitor.start_monitoring(peers, Arc::clone(failure_tx));
    mesh.add_monitor(task.abort_handle());
}
