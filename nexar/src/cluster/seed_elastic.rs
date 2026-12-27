//! Post-formation join loop for elastic scaling.

use crate::cluster::control::{read_control, send_abort, write_control, write_final};
use crate::cluster::seed_join::check_hello;
use crate::cluster::topology::ClusterMap;
use crate::cluster::{PendingJoin, SeedNode};
use crate::error::{NexarError, Result};
use crate::protocol::{AbortReason, NexarMessage};
use crate::transport::tls::ClusterCa;
use crate::types::Rank;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// What the seed shares with the elastic managers of its process.
struct Admission {
    ca: Arc<ClusterCa>,
    next_rank: Arc<AtomicU32>,
    max_world_size: u32,
    pending_joins: Arc<Mutex<Vec<PendingJoin>>>,
    cluster_map: Arc<Mutex<ClusterMap>>,
}

impl SeedNode {
    /// Background loop accepting new Hello messages from joining nodes after formation.
    ///
    /// Assigns new ranks, issues certs, sends Welcome, learns the mesh address of the node,
    /// and pushes a `PendingJoin` for the `ElasticManager` to process at the next checkpoint.
    pub async fn accept_elastic(
        &self,
        ca: Arc<ClusterCa>,
        next_rank: Arc<AtomicU32>,
        max_world_size: u32,
        pending_joins: Arc<Mutex<Vec<PendingJoin>>>,
        cluster_map: Arc<Mutex<ClusterMap>>,
    ) -> Result<()> {
        let admission = Admission {
            ca,
            next_rank,
            max_world_size,
            pending_joins,
            cluster_map,
        };
        loop {
            let conn = match self.listener.accept().await {
                Ok(conn) => conn,
                Err(e) => {
                    tracing::warn!("elastic accept error: {e}");
                    continue;
                }
            };
            // Joins run one at a time, so a silent connection must not hold up the next.
            let opened = tokio::time::timeout(self.hello_timeout, async {
                let (send, mut recv) = conn
                    .accept_bi()
                    .await
                    .map_err(|e| NexarError::transport_with_source("accept control stream", e))?;
                let hello = read_control(&mut recv).await;
                Ok::<_, NexarError>((send, recv, hello))
            });
            let (mut send, mut recv, hello) = match opened.await {
                Ok(Ok(opened)) => opened,
                Ok(Err(e)) => {
                    tracing::warn!("elastic join: dropped a connection: {e}");
                    continue;
                }
                Err(_) => {
                    tracing::warn!("elastic join: dropped a connection that sent no hello in time");
                    continue;
                }
            };

            let advertised = match check_hello(hello, self.token().as_deref()) {
                Ok((_, advertised)) => advertised,
                Err(reason) => {
                    tracing::warn!("elastic join: rejected a hello: {reason:?}");
                    send_abort(&mut send, reason).await;
                    continue;
                }
            };
            let Some(rank) = admission.reserve(conn.remote_address()) else {
                let max = admission.max_world_size;
                tracing::warn!("elastic join rejected: max world size {max} reached");
                let detail = format!("the cluster already has its {max} nodes (max_world_size)");
                send_abort(&mut send, AbortReason::Malformed { detail }).await;
                continue;
            };

            let observed = conn.remote_address().ip();
            let mut names = vec!["localhost".to_string(), observed.to_string()];
            names.extend(advertised.map(|ip| ip.to_string()));
            names.sort();
            names.dedup();
            let queued = tokio::time::timeout(self.hello_timeout, async {
                let welcome = admission.welcome(rank, &names, observed.to_string())?;
                write_control(&mut send, &welcome).await?;
                match read_control(&mut recv).await? {
                    NexarMessage::MeshListen { addr, .. } => Ok(addr),
                    other => Err(NexarError::DecodeFailed(format!(
                        "expected MeshListen, got {other:?}"
                    ))),
                }
            });
            let result = queued
                .await
                .unwrap_or_else(|_| Err(NexarError::transport("no mesh address in time")));
            match result {
                Ok(addr) => {
                    // The connection closes after this, which would discard an undelivered
                    // message.
                    let peers = admission.queue(rank, addr);
                    let _ = write_final(&mut send, &NexarMessage::PeerTable { peers }).await;
                    tracing::info!("elastic join: rank {rank} queued for next checkpoint");
                }
                Err(e) => {
                    tracing::warn!("elastic join: rank {rank} did not finish: {e}");
                    admission.map().remove_peer(rank);
                }
            }
        }
    }
}

impl Admission {
    fn map(&self) -> MutexGuard<'_, ClusterMap> {
        self.cluster_map.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The rank of a new node, or `None` when the cluster is full.
    ///
    /// Ranks are never reused, so only the map tells how many nodes are present.
    fn reserve(&self, observed: SocketAddr) -> Option<Rank> {
        let mut map = self.map();
        if self.max_world_size > 0 && map.num_alive() >= self.max_world_size as usize {
            return None;
        }
        let rank = self.next_rank.fetch_add(1, Ordering::Relaxed);
        map.add_peer(rank, observed.to_string());
        Some(rank)
    }

    fn welcome(&self, rank: Rank, names: &[String], observed_addr: String) -> Result<NexarMessage> {
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let (node_cert, node_key) = self.ca.issue_cert_multi(&names)?;
        Ok(NexarMessage::Welcome {
            rank,
            world_size: rank + 1, // Temporary; real world size set at checkpoint
            peers: Vec::new(),
            ca_cert: self.ca.cert_der().to_vec(),
            node_cert: node_cert.to_vec(),
            node_key: node_key.secret_der().to_vec(),
            observed_addr,
        })
    }

    /// Queue the node for the next checkpoint. Returns the nodes present.
    fn queue(&self, rank: Rank, listen_addr: String) -> Vec<(Rank, String)> {
        let peers = {
            let mut map = self.map();
            map.add_peer(rank, listen_addr.clone());
            map.alive_peers()
        };
        let mut joins = self.pending_joins.lock().unwrap_or_else(|p| p.into_inner());
        joins.push(PendingJoin { rank, listen_addr });
        peers
    }
}
