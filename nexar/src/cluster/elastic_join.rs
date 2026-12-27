//! A process that joins a running elastic cluster.

use crate::client::elastic_join::JoinPoint;
use crate::cluster::elastic::{ElasticConfig, ElasticManager};
use crate::cluster::worker::{JoinRequest, WorkerNode};
use crate::cluster::{ClusterConfig, NodeCredentials};
use crate::device::DeviceAdapter;
use crate::error::Result;
use crate::types::Rank;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

/// A node that the seed accepted and that waits for the next elastic checkpoint.
///
/// Dropping it gives up the join. The checkpoint then goes on without the node, once
/// [`NexarConfig::elastic_checkpoint_timeout`](crate::NexarConfig) has passed.
pub struct JoiningNode {
    seed_rank: Rank,
    seed_addr: SocketAddr,
    point: JoinPoint,
    credentials: NodeCredentials,
    elastic: ElasticConfig,
    cfg: ClusterConfig,
    adapter: Arc<dyn DeviceAdapter>,
}

impl JoiningNode {
    /// Ask the seed at `seed_addr` for a place in its cluster.
    ///
    /// `seed_addr` is [`ElasticBootstrap::seed_addr`](crate::ElasticBootstrap). `cfg` needs
    /// the topology and transport settings of the running nodes. Its `world_size` and
    /// `requested_rank` have no effect. Returns once the seed has queued this node, or an
    /// error when the cluster is full.
    pub async fn connect(
        seed_addr: SocketAddr,
        cfg: &ClusterConfig,
        elastic: ElasticConfig,
        adapter: Arc<dyn DeviceAdapter>,
    ) -> Result<Self> {
        let request = JoinRequest {
            token: cfg.checked_token(seed_addr)?,
            requested_rank: None,
            advertise_host: cfg.advertise_host(),
            timeout: cfg.join_timeout,
        };
        let mut worker = WorkerNode::join(seed_addr, &request).await?;
        let point = JoinPoint::open(&mut worker, cfg).await;
        worker.close().await;
        Ok(Self {
            seed_rank: worker.rank,
            seed_addr,
            point: point?,
            credentials: worker.credentials(),
            elastic,
            cfg: cfg.clone(),
            adapter,
        })
    }

    /// The number that the seed gave this node. The rank in the communicator can be lower.
    pub fn seed_rank(&self) -> Rank {
        self.seed_rank
    }

    /// Wait for the running nodes to reach [`ElasticManager::elastic_checkpoint`], and join.
    ///
    /// The wait has no limit of its own, as the time to the next checkpoint is up to the
    /// running nodes. From then on, this node has to call `elastic_checkpoint` with them.
    pub async fn joined(self) -> Result<ElasticManager> {
        let (client, epoch) = self.point.join(self.adapter).await?;
        let manager = ElasticManager::new(
            client,
            self.elastic,
            self.cfg.nexar,
            self.credentials,
            Arc::new(Mutex::new(Vec::new())),
            Some(self.seed_addr),
        );
        Ok(manager.at_epoch(epoch))
    }
}
