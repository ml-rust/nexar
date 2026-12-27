//! Growing a running communicator: what its members and the joining nodes do.
//!
//! 1. A joining node opens its mesh listener, tells the seed its address, and waits.
//! 2. At the next elastic checkpoint, rank 0 sends each joining node the [`GrowPlan`].
//! 3. Lower seed-assigned ranks dial higher ones, as in the bootstrap. A joining node always
//!    has a higher rank than the members, so the members dial it.
//! 4. All of them meet in a barrier of the new communicator. The members keep the old one
//!    until then, so a node that cannot join costs them nothing.

use crate::client::NexarClient;
use crate::client::bootstrap_mesh::{MeshAddrs, advertised_addr};
use crate::client::bootstrap_peer::{Arrivals, Links, MeshPlan, connect_links};
use crate::client::bootstrap_sidecar::Sidecar;
use crate::cluster::control::write_final;
use crate::cluster::sparse::recompute_routing_table;
use crate::cluster::worker::unspecified_for;
use crate::cluster::{ClusterConfig, NodeCredentials, WorkerNode};
use crate::config::NexarConfig;
use crate::device::DeviceAdapter;
use crate::error::{NexarError, Result};
use crate::protocol::NexarMessage;
use crate::transport::buffer_pool::PoolProfile;
use crate::transport::tls::make_client_config_mtls;
use crate::transport::{PeerConnection, TaggedBulkTransport, TransportListener};
use crate::types::Rank;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use std::collections::HashMap;
use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;

/// The communicator that a checkpoint grows to.
struct GrowPlan {
    /// The epoch of the next elastic checkpoint.
    epoch: u64,
    comm_id: u64,
    /// Seed-assigned rank of every node, in the order of the new ranks.
    ranks: Vec<Rank>,
    /// Mesh address of every joining node, by its seed-assigned rank.
    joining: HashMap<Rank, SocketAddr>,
}

impl GrowPlan {
    fn new(epoch: u64, comm_id: u64, ranks: Vec<Rank>, joining: &[(Rank, String)]) -> Result<Self> {
        let joining = joining
            .iter()
            .map(|(rank, addr)| {
                let parsed = addr.parse().map_err(|e| {
                    NexarError::Elastic(format!("invalid address '{addr}' of rank {rank}: {e}"))
                })?;
                Ok((*rank, parsed))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            epoch,
            comm_id,
            ranks,
            joining,
        })
    }

    /// The rank in the new communicator of the node with the seed-assigned rank `original`.
    fn rank_of(&self, original: Rank) -> Result<Rank> {
        self.ranks
            .iter()
            .position(|&rank| rank == original)
            .map(|index| index as Rank)
            .ok_or_else(|| NexarError::Elastic(format!("the plan leaves out rank {original}")))
    }
}

/// The certificate, key and CA of a node.
type NodeTls = (
    CertificateDer<'static>,
    PrivateKeyDer<'static>,
    CertificateDer<'static>,
);

fn node_tls(creds: &NodeCredentials) -> Result<NodeTls> {
    let key = PrivateKeyDer::try_from(creds.node_key.clone())
        .map_err(|e| NexarError::Tls(format!("parse node key: {e}")))?;
    Ok((
        CertificateDer::from(creds.node_cert.clone()),
        key,
        CertificateDer::from(creds.ca_cert.clone()),
    ))
}

/// Run `join` for at most the checkpoint timeout.
async fn in_time<T>(
    config: &NexarConfig,
    epoch: u64,
    join: impl Future<Output = Result<T>>,
) -> Result<T> {
    let timeout = config.elastic_checkpoint_timeout;
    tokio::time::timeout(timeout, join)
        .await
        .map_err(|_| NexarError::ElasticTimeout {
            epoch,
            timeout_ms: timeout.as_millis() as u64,
        })?
}

/// The peers behind `links`, by seed-assigned rank, with warm streams and their sidecars.
async fn into_peers(links: Links) -> Result<HashMap<Rank, PeerConnection>> {
    let peers: HashMap<Rank, PeerConnection> = links
        .conns
        .into_iter()
        .map(|(rank, conn)| (rank, PeerConnection::new(rank, conn)))
        .collect();
    futures::future::join_all(peers.values().map(|peer| peer.warm_stream_pool())).await;
    for (rank, transport) in links.sidecars {
        if let Some(peer) = peers.get(&rank) {
            peer.add_extension(Arc::new(transport) as Arc<dyn TaggedBulkTransport>)?;
        }
    }
    Ok(peers)
}

impl NexarClient {
    /// This communicator with the `joining` nodes added after its last rank.
    ///
    /// Every member calls it with the same nodes, given by seed-assigned rank and address.
    /// `epoch` is the one of the next checkpoint. On an error this client stays usable.
    pub(crate) async fn grow(
        &self,
        joining: &[(Rank, String)],
        epoch: u64,
        creds: &NodeCredentials,
    ) -> Result<NexarClient> {
        let added: Vec<Rank> = (self.world_size..).take(joining.len()).collect();
        let comm_id = self.next_grown_comm_id(&added);
        let members = (0..self.world_size).map(|rank| self.resolve_rank(rank));
        let ranks = members.chain(joining.iter().map(|&(rank, _)| rank));
        let plan = GrowPlan::new(epoch, comm_id, ranks.collect(), joining)?;

        let client = in_time(&self.config, epoch, self.connect_joining(&plan, creds)).await?;
        if let Err(e) = in_time(&self.config, epoch, client.barrier()).await {
            for peer in added.iter().filter_map(|rank| client.peers.get(rank)) {
                peer.conn.close(0u32.into(), b"join failed");
            }
            return Err(e);
        }
        client.watch_joined(&added);
        Ok(client)
    }

    async fn connect_joining(
        &self,
        plan: &GrowPlan,
        creds: &NodeCredentials,
    ) -> Result<NexarClient> {
        let mut higher: Vec<Rank> = plan.joining.keys().copied().collect();
        higher.sort();
        let Some(&first) = plan.joining.values().next() else {
            return Err(NexarError::Elastic("no new peers to add".into()));
        };
        let bind = unspecified_for(first);
        let endpoint = quinn::Endpoint::client(bind)
            .map_err(|e| NexarError::transport_with_source("bind client for new peers", e))?;
        let (cert, key, ca) = node_tls(creds)?;
        // The joining nodes learn this node's address from the connection.
        let sidecar = Sidecar::prepare(&self.config, bind, bind, true, (&cert, &key, &ca)).await?;
        let quic_client = make_client_config_mtls(cert, key, &ca)?;

        if self.rank == 0 {
            let sends = plan
                .joining
                .iter()
                .map(|(&rank, &addr)| send_plan(plan, &endpoint, &quic_client, rank, addr));
            futures::future::try_join_all(sends).await?;
        }
        let mesh = MeshPlan {
            rank: self.resolve_rank(self.rank),
            table: &plan.joining,
            lower: &[],
            higher: &higher,
            quic_client,
            sidecar: &sidecar,
        };
        let links = connect_links(&mesh, &endpoint, Arrivals::default()).await?;
        let mut new_peers = Vec::with_capacity(higher.len());
        for (original, peer) in into_peers(links).await? {
            new_peers.push((plan.rank_of(original)?, Arc::new(peer)));
        }
        let client = self.adding(new_peers, plan.comm_id).await;
        client.mesh.add_endpoint(endpoint);
        Ok(client)
    }
}

/// Send `plan` to the joining node `rank` at `addr`, on a connection of its own.
async fn send_plan(
    plan: &GrowPlan,
    endpoint: &quinn::Endpoint,
    quic_client: &quinn::ClientConfig,
    rank: Rank,
    addr: SocketAddr,
) -> Result<()> {
    let fail = |reason: String| NexarError::ConnectionFailed { rank, reason };
    let conn = endpoint
        .connect_with(quic_client.clone(), addr, &addr.ip().to_string())
        .map_err(|e| fail(format!("dial {addr}: {e}")))?
        .await
        .map_err(|e| fail(format!("mTLS handshake with {addr}: {e}")))?;
    let (mut send, _recv) = conn
        .open_bi()
        .await
        .map_err(|e| fail(format!("open plan stream to {addr}: {e}")))?;
    let joining = plan.joining.iter();
    let message = NexarMessage::ElasticPlan {
        epoch: plan.epoch,
        comm_id: plan.comm_id,
        ranks: plan.ranks.clone(),
        joining: joining.map(|(&r, a)| (r, a.to_string())).collect(),
    };
    write_final(&mut send, &message).await
}

/// The open mesh listener of a node that waits for the members to take it in.
pub(crate) struct JoinPoint {
    rank: Rank,
    listener: TransportListener,
    sidecar: Sidecar,
    quic_client: quinn::ClientConfig,
    config: NexarConfig,
}

impl JoinPoint {
    /// Open the listener of `worker` and have the seed queue it for the next checkpoint.
    pub(crate) async fn open(worker: &mut WorkerNode, cfg: &ClusterConfig) -> Result<Self> {
        let (cert, key, ca) = node_tls(&worker.credentials())?;
        let listener =
            TransportListener::bind_with_mtls(cfg.bind_addr, cert.clone(), key.clone_key(), &ca)?;
        let addrs = MeshAddrs {
            bind: cfg.bind_addr,
            advertise: cfg.advertise_addr,
        };
        let advertised = advertised_addr(&addrs, listener.local_addr(), worker)?;
        let creds = (&cert, &key, &ca);
        let sidecar = Sidecar::prepare(&cfg.nexar, cfg.bind_addr, advertised, true, creds).await?;
        let point = Self {
            rank: worker.rank,
            listener,
            sidecar,
            quic_client: make_client_config_mtls(cert, key, &ca)?,
            config: cfg.nexar.clone(),
        };
        worker.announce_elastic(advertised.to_string()).await?;
        Ok(point)
    }

    /// Wait for the plan and join its communicator. Also returns the epoch of the next
    /// checkpoint.
    pub(crate) async fn join(self, adapter: Arc<dyn DeviceAdapter>) -> Result<(NexarClient, u64)> {
        let mut arrivals = Arrivals::default();
        let plan = match arrivals.plan(self.listener.endpoint()).await? {
            NexarMessage::ElasticPlan {
                epoch,
                comm_id,
                ranks,
                joining,
            } => GrowPlan::new(epoch, comm_id, ranks, &joining)?,
            other => {
                return Err(NexarError::DecodeFailed(format!(
                    "expected ElasticPlan, got {other:?}"
                )));
            }
        };
        let client = in_time(&self.config, plan.epoch, async {
            let client = self.connect(&plan, arrivals, adapter).await?;
            client.barrier().await?;
            Ok(client)
        })
        .await?;
        Ok((client, plan.epoch))
    }

    async fn connect(
        &self,
        plan: &GrowPlan,
        arrivals: Arrivals,
        adapter: Arc<dyn DeviceAdapter>,
    ) -> Result<NexarClient> {
        let new_rank = plan.rank_of(self.rank)?;
        let side = |keep: fn(&Rank, &Rank) -> bool| -> Vec<Rank> {
            let ranks = plan.ranks.iter().copied();
            ranks.filter(|rank| keep(rank, &self.rank)).collect()
        };
        let (lower, higher) = (side(Rank::lt), side(Rank::gt));
        let mesh = MeshPlan {
            rank: self.rank,
            table: &plan.joining,
            lower: &lower,
            higher: &higher,
            quic_client: self.quic_client.clone(),
            sidecar: &self.sidecar,
        };
        let endpoint = self.listener.endpoint();
        let links = connect_links(&mesh, endpoint, arrivals).await?;
        let world_size = plan.ranks.len() as u32;
        let mut client = NexarClient::new_with_config(
            new_rank,
            world_size,
            into_peers(links).await?,
            adapter,
            PoolProfile::Training,
            self.config.clone(),
        );
        // The constructor takes the seed-assigned ranks, which the routers and the
        // heartbeats keep. The peers go by their rank in the communicator.
        client.comm_id = plan.comm_id;
        client.rank_map = (0..).zip(plan.ranks.iter().copied()).collect();
        let peers = std::mem::take(&mut client.peers);
        for (original, peer) in peers {
            client.peers.insert(plan.rank_of(original)?, peer);
        }
        // The mesh is complete: refuse further inbound connections on this endpoint.
        endpoint.set_server_config(None);
        client.mesh.add_endpoint(endpoint.clone());
        if let Some(table) = recompute_routing_table(&self.config.topology, new_rank, world_size) {
            client.setup_relay(table).await;
        }
        Ok(client)
    }
}
