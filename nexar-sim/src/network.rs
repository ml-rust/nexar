//! In-memory simulation network, transport factory, and listening endpoint.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use nexar_core::{
    BindAddr, BoxFuture, Connection, DialTarget, Endpoint, NexarError, NodeId, PeerAddr,
    PeerClaims, PeerId, Result, Transport, TransportKind, TransportProfile,
};
use tokio::sync::{Mutex as AsyncMutex, mpsc, watch};

use crate::connection::SimConnection;
use crate::fault::FaultController;
use crate::rng::SimRng;

const ENDPOINT_ACCEPT_CAPACITY: usize = 64;

struct EndpointEntry {
    claims: PeerClaims,
    tx: mpsc::Sender<Arc<dyn Connection>>,
    closed_rx: watch::Receiver<bool>,
}

struct ActiveConn {
    node_a: String,
    node_b: String,
    conn_a: Weak<SimConnection>,
    conn_b: Weak<SimConnection>,
}

struct SimNetworkInner {
    faults: FaultController,
    endpoints: Mutex<HashMap<String, EndpointEntry>>,
    connections: Mutex<Vec<ActiveConn>>,
}

impl SimNetworkInner {
    fn lock_endpoints(&self) -> MutexGuard<'_, HashMap<String, EndpointEntry>> {
        self.endpoints
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn lock_connections(&self) -> MutexGuard<'_, Vec<ActiveConn>> {
        self.connections
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn remove_endpoint(&self, name: &str) {
        self.lock_endpoints().remove(name);
    }

    fn record_connection(
        &self,
        node_a: String,
        node_b: String,
        conn_a: &Arc<SimConnection>,
        conn_b: &Arc<SimConnection>,
    ) {
        let mut conns = self.lock_connections();
        conns.retain(|entry| entry.conn_a.strong_count() > 0 || entry.conn_b.strong_count() > 0);
        conns.push(ActiveConn {
            node_a,
            node_b,
            conn_a: Arc::downgrade(conn_a),
            conn_b: Arc::downgrade(conn_b),
        });
    }
}

/// Shared deterministic in-memory simulation network.
#[derive(Clone)]
pub struct SimNetwork {
    inner: Arc<SimNetworkInner>,
}

impl SimNetwork {
    /// Creates a new simulation network seeded deterministically from `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            inner: Arc::new(SimNetworkInner {
                faults: FaultController::new(seed),
                endpoints: Mutex::new(HashMap::new()),
                connections: Mutex::new(Vec::new()),
            }),
        }
    }

    /// Returns a handle to the shared [`FaultController`].
    #[must_use]
    pub fn faults(&self) -> FaultController {
        self.inner.faults.clone()
    }

    /// Creates a [`SimTransport`] for `node_name` with deterministic [`PeerClaims`].
    #[must_use]
    pub fn transport(&self, node_name: impl Into<String>) -> SimTransport {
        let name = node_name.into();
        let peer_id = deterministic_peer_id(&name);
        let mut claims = PeerClaims::from_peer_id(peer_id);
        if let Ok(node_id) = NodeId::new(&name) {
            claims = claims.with_node_id(node_id);
        }
        SimTransport {
            network: self.clone(),
            node_name: name,
            claims,
        }
    }

    /// Creates a [`SimTransport`] for `node_name` using explicit [`PeerClaims`].
    #[must_use]
    pub fn transport_with_claims(
        &self,
        node_name: impl Into<String>,
        claims: PeerClaims,
    ) -> SimTransport {
        SimTransport {
            network: self.clone(),
            node_name: node_name.into(),
            claims,
        }
    }

    /// Closes all active connections touching `node_name` and prunes dead entries.
    pub fn kill_node_connections(&self, node_name: &str) {
        let mut to_close = Vec::new();
        {
            let mut conns = self.inner.lock_connections();
            conns.retain(|entry| {
                let alive = entry.conn_a.strong_count() > 0 || entry.conn_b.strong_count() > 0;
                if !alive {
                    return false;
                }
                if entry.node_a == node_name || entry.node_b == node_name {
                    if let Some(conn) = entry.conn_a.upgrade() {
                        to_close.push(conn);
                    }
                    if let Some(conn) = entry.conn_b.upgrade() {
                        to_close.push(conn);
                    }
                    return false;
                }
                true
            });
        }

        for conn in to_close {
            conn.close(1, "node killed");
        }
    }
}

/// Simulated [`Transport`] bound to a single node within a [`SimNetwork`].
#[derive(Clone)]
pub struct SimTransport {
    network: SimNetwork,
    node_name: String,
    claims: PeerClaims,
}

impl SimTransport {
    /// Returns the node name associated with this transport.
    #[must_use]
    pub fn node_name(&self) -> &str {
        &self.node_name
    }

    /// Returns the local [`PeerClaims`] advertised to remote peers.
    #[must_use]
    pub fn claims(&self) -> &PeerClaims {
        &self.claims
    }
}

impl Transport for SimTransport {
    fn kind(&self) -> TransportKind {
        TransportKind::Sim
    }

    fn bind<'a>(
        &'a self,
        addr: BindAddr,
        profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Box<dyn Endpoint>>> {
        Box::pin(async move {
            profile.tuning().validate()?;
            let name = match addr {
                BindAddr::Sim(name) => name,
                other => {
                    return Err(NexarError::InvalidConfig(format!(
                        "SimTransport only supports BindAddr::Sim, got {other}"
                    )));
                }
            };

            let (tx, rx) = mpsc::channel(ENDPOINT_ACCEPT_CAPACITY);
            let (closed_tx, closed_rx) = watch::channel(false);

            {
                let mut endpoints = self.network.inner.lock_endpoints();
                if endpoints.contains_key(&name) {
                    return Err(NexarError::InvalidConfig(format!(
                        "simulation endpoint sim://{name} is already bound"
                    )));
                }
                endpoints.insert(
                    name.clone(),
                    EndpointEntry {
                        claims: self.claims.clone(),
                        tx,
                        closed_rx: closed_rx.clone(),
                    },
                );
            }

            Ok(Box::new(SimEndpoint {
                network: self.network.clone(),
                name,
                rx: AsyncMutex::new(rx),
                closed_tx,
                closed_rx,
            }) as Box<dyn Endpoint>)
        })
    }

    fn dial<'a>(
        &'a self,
        target: DialTarget,
        profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Arc<dyn Connection>>> {
        Box::pin(async move {
            profile.tuning().validate()?;
            let remote_name = match target {
                DialTarget::Sim(name) => name,
                other => {
                    return Err(NexarError::InvalidConfig(format!(
                        "SimTransport only supports DialTarget::Sim, got {other}"
                    )));
                }
            };

            let faults = &self.network.inner.faults;
            if faults.is_blocked(&self.node_name, &remote_name)
                || faults.is_blocked(&remote_name, &self.node_name)
            {
                return Err(NexarError::ConnectionFailed {
                    target: format!("sim://{remote_name}"),
                    message: format!("link blocked between {} and {remote_name}", self.node_name),
                });
            }

            let (server_tx, server_claims, mut endpoint_closed_rx) = {
                let endpoints = self.network.inner.lock_endpoints();
                let Some(entry) = endpoints.get(&remote_name) else {
                    return Err(NexarError::ConnectionFailed {
                        target: format!("sim://{remote_name}"),
                        message: "endpoint not bound".to_owned(),
                    });
                };
                (
                    entry.tx.clone(),
                    entry.claims.clone(),
                    entry.closed_rx.clone(),
                )
            };

            let (client_conn, server_conn) = SimConnection::create_pair(
                self.node_name.clone(),
                remote_name.clone(),
                self.claims.clone(),
                server_claims,
                self.network.inner.faults.clone(),
            );

            self.network.inner.record_connection(
                self.node_name.clone(),
                remote_name.clone(),
                &client_conn,
                &server_conn,
            );

            let server_dyn: Arc<dyn Connection> = Arc::clone(&server_conn) as Arc<dyn Connection>;
            let delivered = tokio::select! {
                biased;
                _ = endpoint_closed_rx.wait_for(|&closed| closed) => false,
                res = server_tx.send(server_dyn) => res.is_ok(),
            };
            if !delivered {
                client_conn.close(1, "endpoint closed");
                return Err(NexarError::ConnectionFailed {
                    target: format!("sim://{remote_name}"),
                    message: "endpoint closed".to_owned(),
                });
            }

            Ok(client_conn as Arc<dyn Connection>)
        })
    }
}

/// Listening endpoint bound within a [`SimNetwork`].
pub struct SimEndpoint {
    network: SimNetwork,
    name: String,
    rx: AsyncMutex<mpsc::Receiver<Arc<dyn Connection>>>,
    closed_tx: watch::Sender<bool>,
    closed_rx: watch::Receiver<bool>,
}

impl Endpoint for SimEndpoint {
    fn transport_kind(&self) -> TransportKind {
        TransportKind::Sim
    }

    fn local_addr(&self) -> PeerAddr {
        PeerAddr::Sim(self.name.clone())
    }

    fn accept(&self) -> BoxFuture<'_, Result<Arc<dyn Connection>>> {
        Box::pin(async move {
            let mut rx = self.rx.lock().await;
            let mut closed_rx = self.closed_rx.clone();
            tokio::select! {
                biased;
                msg = rx.recv() => msg.ok_or(NexarError::Closed),
                _ = closed_rx.wait_for(|&closed| closed) => Err(NexarError::Closed),
            }
        })
    }

    fn close(&self) {
        let changed = self.closed_tx.send_if_modified(|closed| {
            if !*closed {
                *closed = true;
                true
            } else {
                false
            }
        });
        if changed {
            self.network.inner.remove_endpoint(&self.name);
        }
    }
}

impl Drop for SimEndpoint {
    fn drop(&mut self) {
        self.close();
    }
}

fn deterministic_peer_id(node_name: &str) -> PeerId {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in node_name.as_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut rng = SimRng::new(hash);
    let [a0, a1, a2, a3, a4, a5, a6, a7] = rng.next_u64().to_le_bytes();
    let [b0, b1, b2, b3, b4, b5, b6, b7] = rng.next_u64().to_le_bytes();
    let [c0, c1, c2, c3, c4, c5, c6, c7] = rng.next_u64().to_le_bytes();
    let [d0, d1, d2, d3, d4, d5, d6, d7] = rng.next_u64().to_le_bytes();
    PeerId::from_spki_sha256([
        a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7, c0, c1, c2, c3, c4, c5, c6,
        c7, d0, d1, d2, d3, d4, d5, d6, d7,
    ])
}
