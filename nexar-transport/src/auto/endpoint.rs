//! Composite listening endpoint binding QUIC (UDP) and one TCP-based fallback on one port.

use std::io::ErrorKind;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use nexar_core::{
    BindAddr, BoxFuture, Connection, Endpoint, NexarError, PeerAddr, Result, Transport,
    TransportKind, TransportProfile,
};
use tokio::sync::{Notify, mpsc};
use tokio::task::JoinHandle;

const ACCEPT_QUEUE_CAPACITY: usize = 64;
const EPHEMERAL_PORT_RETRIES: usize = 16;
const FORWARDER_BACKOFF_INITIAL: Duration = Duration::from_millis(1);
const FORWARDER_BACKOFF_MAX: Duration = Duration::from_millis(100);

/// Composite [`Endpoint`] multiplexing accepted connections from its bound child endpoints.
pub struct AutoEndpoint {
    local_addr: SocketAddr,
    primary_kind: TransportKind,
    children: Vec<Arc<dyn Endpoint>>,
    closed: AtomicBool,
    close_notify: Arc<Notify>,
    accept_rx: tokio::sync::Mutex<mpsc::Receiver<Result<Arc<dyn Connection>>>>,
    drivers: Mutex<Vec<JoinHandle<()>>>,
}

impl std::fmt::Debug for AutoEndpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AutoEndpoint")
            .field("local_addr", &self.local_addr)
            .field("primary_kind", &self.primary_kind)
            .field("bound_kinds", &self.bound_kinds())
            .field("closed", &self.closed.load(Ordering::Acquire))
            .finish()
    }
}

impl AutoEndpoint {
    /// Returns the [`TransportKind`] of each bound child endpoint.
    #[must_use]
    pub fn bound_kinds(&self) -> Vec<TransportKind> {
        self.children.iter().map(|c| c.transport_kind()).collect()
    }

    /// Accepts the next authenticated incoming connection from any bound child endpoint.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`] after [`Endpoint::close`], or the authentication/transport
    /// error reported by the child endpoint.
    pub async fn accept_auto(&self) -> Result<Arc<dyn Connection>> {
        let notified = self.close_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self.closed.load(Ordering::Acquire) {
            return Err(NexarError::Closed);
        }
        let mut rx = self.accept_rx.lock().await;
        if self.closed.load(Ordering::Acquire) {
            return Err(NexarError::Closed);
        }
        tokio::select! {
            biased;
            () = &mut notified => Err(NexarError::Closed),
            res = rx.recv() => res.unwrap_or(Err(NexarError::Closed)),
        }
    }
}

impl Endpoint for AutoEndpoint {
    fn transport_kind(&self) -> TransportKind {
        self.primary_kind
    }

    fn local_addr(&self) -> PeerAddr {
        PeerAddr::Socket(self.local_addr)
    }

    fn accept(&self) -> BoxFuture<'_, Result<Arc<dyn Connection>>> {
        Box::pin(async move { self.accept_auto().await })
    }

    fn close(&self) {
        let handles = {
            let mut drivers = self.drivers.lock().unwrap_or_else(PoisonError::into_inner);
            std::mem::take(&mut *drivers)
        };
        for handle in handles {
            handle.abort();
        }
        for child in &self.children {
            child.close();
        }
        self.closed.store(true, Ordering::Release);
        self.close_notify.notify_waiters();
    }
}

impl Drop for AutoEndpoint {
    fn drop(&mut self) {
        self.close();
    }
}

/// Binds socket-capable candidates on `addr` and returns a multiplexed [`AutoEndpoint`].
///
/// Deduplicates TCP-port collisions by preferring `TcpTls` over `Http2Tunnel` when both exist.
/// When `addr.port() == 0` and both TCP and UDP (`Quic`) transports are selected, binds TCP first
/// and retries binding UDP on the OS-assigned port up to 16 times on `AddrInUse`.
///
/// # Errors
///
/// Returns [`NexarError::Unsupported`] if no socket-bindable candidate is present, or the bind
/// error after closing any already-bound child endpoints.
pub async fn bind_auto(
    candidates: &[Arc<dyn Transport>],
    addr: SocketAddr,
    profile: TransportProfile,
) -> Result<AutoEndpoint> {
    let selected = select_bind_candidates(candidates);
    if selected.is_empty() {
        return Err(NexarError::Unsupported {
            feature: "socket bind on AutoTransport candidates",
        });
    }

    let bound = if addr.port() == 0 && has_udp_and_tcp(&selected) {
        bind_ephemeral_pair(&selected, addr, profile).await?
    } else {
        bind_fixed(&selected, addr, profile).await?
    };

    let Some(first) = bound.first() else {
        return Err(NexarError::Unsupported {
            feature: "socket bind on AutoTransport candidates",
        });
    };
    let primary_kind = first.transport_kind();
    let PeerAddr::Socket(local_addr) = first.local_addr() else {
        close_all(&bound);
        return Err(NexarError::InvalidConfig(
            "bound AutoEndpoint child returned a non-socket local address".into(),
        ));
    };

    let (tx, rx) = mpsc::channel(ACCEPT_QUEUE_CAPACITY);
    let drivers = bound
        .iter()
        .map(|child| spawn_forwarder(Arc::clone(child), tx.clone()))
        .collect();

    Ok(AutoEndpoint {
        local_addr,
        primary_kind,
        children: bound,
        closed: AtomicBool::new(false),
        close_notify: Arc::new(Notify::new()),
        accept_rx: tokio::sync::Mutex::new(rx),
        drivers: Mutex::new(drivers),
    })
}

fn select_bind_candidates(candidates: &[Arc<dyn Transport>]) -> Vec<Arc<dyn Transport>> {
    let has_tcp_tls = candidates.iter().any(|t| t.kind() == TransportKind::TcpTls);
    let mut seen_quic = false;
    let mut seen_tcp = false;
    let mut selected = Vec::new();

    for candidate in candidates {
        match candidate.kind() {
            TransportKind::Quic if !seen_quic => {
                seen_quic = true;
                selected.push(Arc::clone(candidate));
            }
            TransportKind::TcpTls if !seen_tcp => {
                seen_tcp = true;
                selected.push(Arc::clone(candidate));
            }
            TransportKind::Http2Tunnel if !has_tcp_tls && !seen_tcp => {
                seen_tcp = true;
                selected.push(Arc::clone(candidate));
            }
            _ => {}
        }
    }
    selected
}

fn has_udp_and_tcp(selected: &[Arc<dyn Transport>]) -> bool {
    let has_udp = selected.iter().any(|t| t.kind() == TransportKind::Quic);
    let has_tcp = selected
        .iter()
        .any(|t| matches!(t.kind(), TransportKind::TcpTls | TransportKind::Http2Tunnel));
    has_udp && has_tcp
}

async fn bind_ephemeral_pair(
    selected: &[Arc<dyn Transport>],
    addr: SocketAddr,
    profile: TransportProfile,
) -> Result<Vec<Arc<dyn Endpoint>>> {
    let Some(udp) = selected.iter().find(|t| t.kind() == TransportKind::Quic) else {
        return bind_fixed(selected, addr, profile).await;
    };
    let Some(tcp) = selected
        .iter()
        .find(|t| matches!(t.kind(), TransportKind::TcpTls | TransportKind::Http2Tunnel))
    else {
        return bind_fixed(selected, addr, profile).await;
    };

    let mut last_err: Option<NexarError> = None;
    for _ in 0..EPHEMERAL_PORT_RETRIES {
        let tcp_ep: Arc<dyn Endpoint> = Arc::from(tcp.bind(BindAddr::Socket(addr), profile).await?);
        let PeerAddr::Socket(tcp_addr) = tcp_ep.local_addr() else {
            tcp_ep.close();
            return Err(NexarError::InvalidConfig(
                "TCP child endpoint returned a non-socket local address".into(),
            ));
        };
        let udp_target = SocketAddr::new(addr.ip(), tcp_addr.port());
        match udp.bind(BindAddr::Socket(udp_target), profile).await {
            Ok(udp_ep) => {
                let udp_ep: Arc<dyn Endpoint> = Arc::from(udp_ep);
                let ordered = selected
                    .iter()
                    .map(|t| {
                        if t.kind() == TransportKind::Quic {
                            Arc::clone(&udp_ep)
                        } else {
                            Arc::clone(&tcp_ep)
                        }
                    })
                    .collect();
                return Ok(ordered);
            }
            Err(err) if is_addr_in_use(&err) => {
                tcp_ep.close();
                last_err = Some(err);
            }
            Err(err) => {
                tcp_ep.close();
                return Err(err);
            }
        }
    }

    Err(last_err.unwrap_or_else(|| {
        NexarError::Io(std::io::Error::new(
            ErrorKind::AddrInUse,
            "failed to bind matching ephemeral TCP and UDP ports",
        ))
    }))
}

async fn bind_fixed(
    selected: &[Arc<dyn Transport>],
    addr: SocketAddr,
    profile: TransportProfile,
) -> Result<Vec<Arc<dyn Endpoint>>> {
    let mut bound: Vec<Arc<dyn Endpoint>> = Vec::with_capacity(selected.len());
    for candidate in selected {
        match candidate.bind(BindAddr::Socket(addr), profile).await {
            Ok(ep) => bound.push(Arc::from(ep)),
            Err(err) => {
                close_all(&bound);
                return Err(err);
            }
        }
    }
    Ok(bound)
}

fn close_all(endpoints: &[Arc<dyn Endpoint>]) {
    for ep in endpoints {
        ep.close();
    }
}

fn is_addr_in_use(err: &NexarError) -> bool {
    matches!(err, NexarError::Io(io_err) if io_err.kind() == ErrorKind::AddrInUse)
}

fn spawn_forwarder(
    child: Arc<dyn Endpoint>,
    tx: mpsc::Sender<Result<Arc<dyn Connection>>>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut backoff = FORWARDER_BACKOFF_INITIAL;
        loop {
            match child.accept().await {
                Ok(conn) => {
                    backoff = FORWARDER_BACKOFF_INITIAL;
                    if tx.send(Ok(conn)).await.is_err() {
                        break;
                    }
                }
                Err(NexarError::Closed) => break,
                Err(err) => {
                    if tx.send(Err(err)).await.is_err() {
                        break;
                    }
                    tokio::time::sleep(backoff).await;
                    backoff = backoff.saturating_mul(2).min(FORWARDER_BACKOFF_MAX);
                }
            }
        }
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    struct StubTransport(TransportKind);

    impl Transport for StubTransport {
        fn kind(&self) -> TransportKind {
            self.0
        }
        fn bind<'a>(
            &'a self,
            _addr: BindAddr,
            _profile: TransportProfile,
        ) -> BoxFuture<'a, Result<Box<dyn Endpoint>>> {
            Box::pin(async { Err(NexarError::Closed) })
        }
        fn dial<'a>(
            &'a self,
            _target: DialTarget,
            _profile: TransportProfile,
        ) -> BoxFuture<'a, Result<Arc<dyn Connection>>> {
            Box::pin(async { Err(NexarError::Closed) })
        }
    }

    use nexar_core::DialTarget;

    #[test]
    fn select_bind_candidates_deduplicates_tcp_port_collisions() {
        let kinds = |ts: Vec<Arc<dyn Transport>>| -> Vec<TransportKind> {
            ts.into_iter().map(|t| t.kind()).collect()
        };

        let all: Vec<Arc<dyn Transport>> = vec![
            Arc::new(StubTransport(TransportKind::Quic)),
            Arc::new(StubTransport(TransportKind::TcpTls)),
            Arc::new(StubTransport(TransportKind::Http2Tunnel)),
            Arc::new(StubTransport(TransportKind::Ipc)),
        ];
        assert_eq!(
            kinds(select_bind_candidates(&all)),
            vec![TransportKind::Quic, TransportKind::TcpTls]
        );

        let quic_h2: Vec<Arc<dyn Transport>> = vec![
            Arc::new(StubTransport(TransportKind::Quic)),
            Arc::new(StubTransport(TransportKind::Http2Tunnel)),
        ];
        assert_eq!(
            kinds(select_bind_candidates(&quic_h2)),
            vec![TransportKind::Quic, TransportKind::Http2Tunnel]
        );

        let ipc_only: Vec<Arc<dyn Transport>> = vec![Arc::new(StubTransport(TransportKind::Ipc))];
        assert!(select_bind_candidates(&ipc_only).is_empty());
    }
}
