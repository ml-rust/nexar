//! Elastic scaling: dynamic grow/shrink of a running nexar cluster.
//!
//! The `ElasticManager` wraps a `NexarClient` and coordinates resize operations
//! at explicit checkpoint boundaries called by the training loop.

use crate::client::NexarClient;
use crate::cluster::seed::PendingJoin;
use crate::cluster::topology::ClusterMap;
use crate::cluster::worker::NodeCredentials;
use crate::cluster::{ClusterConfig, JoiningNode};
use crate::config::NexarConfig;
use crate::error::{NexarError, Result};
use crate::protocol::NexarMessage;
use crate::transport::lane::ControlKey;
use crate::types::{Priority, Rank};
use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use tokio::sync::{Mutex, broadcast};

/// Configuration for elastic scaling.
#[derive(Debug, Clone)]
pub struct ElasticConfig {
    pub enabled: bool,
    pub min_world_size: u32,
    pub max_world_size: u32,
}

impl Default for ElasticConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_world_size: 1,
            max_world_size: 0,
        }
    }
}

/// The changes of one checkpoint: the seed's rank and address of each joining node, and
/// the current ranks of the leaving ones.
#[derive(Debug, Clone, Default)]
struct Resize {
    joining: Vec<(Rank, String)>,
    leaving: Vec<Rank>,
}

/// Event emitted after a resize completes.
#[derive(Debug, Clone)]
pub struct ElasticEvent {
    pub old_world_size: u32,
    pub new_world_size: u32,
    /// This node's rank after the resize. A node that left keeps its old one.
    pub new_rank: Rank,
    /// Ranks after the resize of the nodes that joined.
    pub joined: Vec<Rank>,
    /// Ranks before the resize of the nodes that left. A node that finds its own rank
    /// here must stop using its client.
    pub left: Vec<Rank>,
}

/// Result of [`NexarClient::bootstrap_elastic`].
///
/// Contains one `ElasticManager` per initial rank and the seed address
/// for adding nodes later. The seed's `accept_elastic()` loop runs as
/// a background tokio task tied to the `Arc<SeedNode>` lifetime.
pub struct ElasticBootstrap {
    pub managers: Vec<ElasticManager>,
    pub seed_addr: SocketAddr,
}

/// Manages elastic scaling for a single rank.
///
/// Wraps a `NexarClient` and coordinates cooperative resize barriers.
/// The training loop calls `elastic_checkpoint()` between steps to allow
/// pending joins/leaves to take effect.
pub struct ElasticManager {
    client: Arc<Mutex<NexarClient>>,
    pending_joins: Arc<StdMutex<Vec<PendingJoin>>>,
    pending_leaves: Arc<StdMutex<Vec<Rank>>>,
    checkpoint_epoch: Arc<AtomicU64>,
    event_tx: broadcast::Sender<ElasticEvent>,
    config: ElasticConfig,
    nexar_config: Arc<NexarConfig>,
    /// TLS credentials for establishing mesh connections to new peers.
    credentials: NodeCredentials,
    /// The seed's map of present nodes, when the seed runs in this process.
    cluster_map: Option<Arc<StdMutex<ClusterMap>>>,
    /// Seed address for add_nodes testing helper.
    seed_addr: Option<SocketAddr>,
}

impl Clone for ElasticManager {
    fn clone(&self) -> Self {
        Self {
            client: Arc::clone(&self.client),
            pending_joins: Arc::clone(&self.pending_joins),
            pending_leaves: Arc::clone(&self.pending_leaves),
            checkpoint_epoch: Arc::clone(&self.checkpoint_epoch),
            event_tx: self.event_tx.clone(),
            config: self.config.clone(),
            nexar_config: Arc::clone(&self.nexar_config),
            credentials: self.credentials.clone(),
            cluster_map: self.cluster_map.clone(),
            seed_addr: self.seed_addr,
        }
    }
}

impl ElasticManager {
    /// Create a new elastic manager wrapping the given client.
    ///
    /// `credentials` are this rank's mesh mTLS credentials from the seed.
    pub fn new(
        client: NexarClient,
        config: ElasticConfig,
        nexar_config: NexarConfig,
        credentials: NodeCredentials,
        pending_joins: Arc<StdMutex<Vec<PendingJoin>>>,
        seed_addr: Option<SocketAddr>,
    ) -> Self {
        let (event_tx, _) = broadcast::channel(16);
        Self {
            client: Arc::new(Mutex::new(client)),
            pending_joins,
            pending_leaves: Arc::new(StdMutex::new(Vec::new())),
            checkpoint_epoch: Arc::new(AtomicU64::new(0)),
            event_tx,
            config,
            nexar_config: Arc::new(nexar_config),
            credentials,
            cluster_map: None,
            seed_addr,
        }
    }

    /// Lets the seed learn which nodes left, so that it can give their places away.
    pub(crate) fn with_cluster_map(mut self, map: Arc<StdMutex<ClusterMap>>) -> Self {
        self.cluster_map = Some(map);
        self
    }

    /// Starts at the checkpoint `epoch`, which the running nodes come to next.
    pub(crate) fn at_epoch(self, epoch: u64) -> Self {
        self.checkpoint_epoch.store(epoch, Ordering::Relaxed);
        self
    }

    /// Subscribe to elastic events.
    pub fn subscribe(&self) -> broadcast::Receiver<ElasticEvent> {
        self.event_tx.subscribe()
    }

    /// Get a reference to the underlying client.
    pub fn client(&self) -> Arc<Mutex<NexarClient>> {
        Arc::clone(&self.client)
    }

    /// Cooperative elastic checkpoint.
    ///
    /// All ranks must call this between training steps. Rank 0 collects the join and
    /// leave requests of every rank and tells all of them the result, so a request on one
    /// rank is enough. Without a request, this acts as a regular barrier.
    ///
    /// A joining node that does not respond is left out with a warning.
    ///
    /// Requests that would leave fewer than `min_world_size` ranks are dropped with a
    /// warning on rank 0.
    ///
    /// Returns `Ok(Some(event))` if a resize occurred, `Ok(None)` otherwise.
    pub async fn elastic_checkpoint(&self) -> Result<Option<ElasticEvent>> {
        let requested = self.take_requests();
        let resize = match self.agree_on_resize(&requested).await {
            Ok(resize) => resize,
            Err(e) => {
                self.restore_requests(requested);
                return Err(e);
            }
        };
        if resize.joining.is_empty() && resize.leaving.is_empty() {
            return Ok(None);
        }
        let event = self.apply_resize(&resize).await?;
        if event.joined.is_empty() && event.left.is_empty() {
            return Ok(None);
        }
        let _ = self.event_tx.send(event.clone());
        Ok(Some(event))
    }

    fn take_requests(&self) -> Resize {
        let mut joins = self.pending_joins.lock().unwrap_or_else(|p| p.into_inner());
        let mut leaves = self
            .pending_leaves
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        Resize {
            joining: std::mem::take(&mut *joins)
                .into_iter()
                .map(|join| (join.rank, join.listen_addr))
                .collect(),
            leaving: std::mem::take(&mut *leaves),
        }
    }

    /// Queues the requests of a failed checkpoint again.
    fn restore_requests(&self, requested: Resize) {
        for (rank, listen_addr) in requested.joining {
            let mut joins = self.pending_joins.lock().unwrap_or_else(|p| p.into_inner());
            joins.push(PendingJoin { rank, listen_addr });
        }
        for rank in requested.leaving {
            self.remove_node(rank);
        }
    }

    /// Exchanges the requests of every rank. Returns the same resize on all of them.
    async fn agree_on_resize(&self, requested: &Resize) -> Result<Resize> {
        let client = self.client.lock().await;
        let epoch = self.checkpoint_epoch.fetch_add(1, Ordering::Relaxed);
        if client.rank() == 0 {
            self.coordinate_as_rank0(&client, epoch, requested).await
        } else {
            self.participate_as_follower(&client, epoch, requested)
                .await
        }
    }

    /// Receives the control message `key` from `src`, up to the checkpoint timeout.
    async fn recv_checkpoint(
        &self,
        client: &NexarClient,
        src: Rank,
        epoch: u64,
        key: ControlKey,
    ) -> Result<NexarMessage> {
        let timeout = self.nexar_config.elastic_checkpoint_timeout;
        tokio::time::timeout(timeout, client.recv_control_from(src, key))
            .await
            .map_err(|_| NexarError::ElasticTimeout {
                epoch,
                timeout_ms: timeout.as_millis() as u64,
            })?
    }

    /// Rank 0: collect the requests of all peers and broadcast the resize.
    async fn coordinate_as_rank0(
        &self,
        client: &NexarClient,
        epoch: u64,
        requested: &Resize,
    ) -> Result<Resize> {
        let old_world_size = client.world_size();
        let mut joining: BTreeMap<Rank, String> = requested.joining.iter().cloned().collect();
        let mut leaving: BTreeSet<Rank> = requested.leaving.iter().copied().collect();

        for src in 1..old_world_size {
            let key = ControlKey::ElasticCheckpoint { epoch };
            match self.recv_checkpoint(client, src, epoch, key).await? {
                NexarMessage::ElasticCheckpoint {
                    joining: joins,
                    leaving: leaves,
                    ..
                } => {
                    joining.extend(joins);
                    leaving.extend(leaves);
                }
                other => {
                    return Err(NexarError::Elastic(format!(
                        "expected ElasticCheckpoint(epoch={epoch}), got {other:?}"
                    )));
                }
            }
        }

        leaving.retain(|&rank| rank < old_world_size);
        let mut new_world_size = old_world_size + joining.len() as u32 - leaving.len() as u32;
        let minimum = self.config.min_world_size.max(1);
        if !leaving.is_empty() && new_world_size < minimum {
            tracing::warn!(?leaving, minimum, "elastic: too few ranks would stay");
            new_world_size += leaving.len() as u32;
            leaving.clear();
        }

        let resize = Resize {
            joining: joining.into_iter().collect(),
            leaving: leaving.into_iter().collect(),
        };
        // The leaving ranks need the answer too: it tells them that they are out.
        let ack = NexarMessage::ElasticCheckpointAck {
            epoch,
            joining: resize.joining.clone(),
            leaving: resize.leaving.clone(),
            new_world_size,
        };
        for dest in 1..old_world_size {
            client
                .send_message_to(dest, &ack, Priority::Critical)
                .await?;
        }
        Ok(resize)
    }

    /// Non-rank-0: send this rank's requests to rank 0 and wait for the resize.
    async fn participate_as_follower(
        &self,
        client: &NexarClient,
        epoch: u64,
        requested: &Resize,
    ) -> Result<Resize> {
        let checkpoint = NexarMessage::ElasticCheckpoint {
            epoch,
            joining: requested.joining.clone(),
            leaving: requested.leaving.clone(),
        };
        client
            .send_message_to(0, &checkpoint, Priority::Critical)
            .await?;

        let key = ControlKey::ElasticCheckpointAck { epoch };
        match self.recv_checkpoint(client, 0, epoch, key).await? {
            NexarMessage::ElasticCheckpointAck {
                joining, leaving, ..
            } => Ok(Resize { joining, leaving }),
            other => Err(NexarError::Elastic(format!(
                "expected ElasticCheckpointAck(epoch={epoch}), got {other:?}"
            ))),
        }
    }

    /// Apply resize: rebuild the client with the new topology and swap it in.
    ///
    /// A leaving rank keeps its client as it is.
    async fn apply_resize(&self, resize: &Resize) -> Result<ElasticEvent> {
        let Resize {
            joining: joined,
            leaving: left,
        } = resize;
        let mut client = self.client.lock().await;
        let old_world_size = client.world_size();
        let staying = old_world_size - left.len() as u32;
        let new_world_size = staying + joined.len() as u32;
        let mut event = ElasticEvent {
            old_world_size,
            new_world_size,
            new_rank: client.rank(),
            joined: (staying..new_world_size).collect(),
            left: left.clone(),
        };
        // The seed knows nodes by the rank it gave them.
        self.forget(left.iter().map(|&rank| client.resolve_rank(rank)));
        if left.contains(&client.rank()) {
            return Ok(event);
        }

        if !left.is_empty() {
            let rebuilt = client.rebuild_excluding(left).await?;
            *client = rebuilt;
        }
        event.new_rank = client.rank();

        if !joined.is_empty() {
            let epoch = self.checkpoint_epoch.load(Ordering::Relaxed);
            match client.grow(joined, epoch, &self.credentials).await {
                Ok(grown) => *client = grown,
                Err(e) => {
                    tracing::warn!(?joined, "elastic: went on without the joining nodes: {e}");
                    self.forget(joined.iter().map(|&(rank, _)| rank));
                    event.joined.clear();
                    event.new_world_size = staying;
                }
            }
        }
        Ok(event)
    }

    /// Tells the seed that the nodes with these seed-assigned ranks are gone.
    fn forget(&self, ranks: impl Iterator<Item = Rank>) {
        if let Some(map) = &self.cluster_map {
            let mut map = map.lock().unwrap_or_else(|p| p.into_inner());
            for rank in ranks {
                map.remove_peer(rank);
            }
        }
    }

    /// Queue a graceful departure for the given rank, at the next checkpoint.
    ///
    /// Any rank can ask, for itself or for another.
    pub fn remove_node(&self, rank: Rank) {
        self.pending_leaves
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(rank);
    }

    /// Start `count` new nodes in this process (testing helper).
    ///
    /// They join at the next checkpoint. Run [`JoiningNode::joined`] of each at the same
    /// time as that checkpoint. Another process joins with [`JoiningNode::connect`].
    pub async fn add_nodes(&self, count: u32) -> Result<Vec<JoiningNode>> {
        let seed_addr = self.seed_addr.ok_or_else(|| {
            NexarError::Elastic("no seed address configured for add_nodes".into())
        })?;
        let loopback: IpAddr = if seed_addr.is_ipv4() {
            Ipv4Addr::LOCALHOST.into()
        } else {
            Ipv6Addr::LOCALHOST.into()
        };
        let cfg = ClusterConfig::new(1)
            .with_bind_addr(SocketAddr::new(loopback, 0))
            .with_nexar(NexarConfig::clone(&self.nexar_config));
        let adapter = self.client.lock().await.shared_adapter();
        let mut nodes = Vec::new();
        for _ in 0..count {
            let elastic = self.config.clone();
            let adapter = Arc::clone(&adapter);
            nodes.push(JoiningNode::connect(seed_addr, &cfg, elastic, adapter).await?);
        }
        Ok(nodes)
    }
}
