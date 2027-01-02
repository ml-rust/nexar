//! QUIC transport factory, concurrent listening endpoint, and client session cache.

use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use cyphr_core::OsCsprng;
use cyphr_pki::VerificationPurpose;
use cyphr_quic::quinn_client_config_with_policy;
use nexar_core::{
    BindAddr, BoxFuture, Connection, DialTarget, Endpoint, NexarError, PeerAddr, Result, Transport,
    TransportKind, TransportProfile,
};
use quinn::{TransportErrorCode, VarInt};
use tokio::sync::{Notify, Semaphore, mpsc};
use tokio::task::{JoinHandle, JoinSet};

use crate::quic::connection::{QuicConnection, QuicCounters, verify_and_wrap_connection};
use crate::quic::early::{EarlyQuicConnection, EarlyState, ZeroRttState};
use crate::quic::tuning::build_transport_config;
use crate::tls::{
    ALPN_NEXAR_QUIC, TlsConfig, build_quic_endpoint_config, build_quinn_server_config,
};

const MAX_CONCURRENT_HANDSHAKES: usize = 64;
const ACCEPT_QUEUE_CAPACITY: usize = 64;
const CRYPTO_ERROR_MIN: u64 = 0x0100;
const CRYPTO_ERROR_MAX: u64 = 0x01ff;

#[derive(Default)]
struct ClientCache {
    rustls_client: Option<Arc<rustls::ClientConfig>>,
    ep_v4: Option<(quinn::Endpoint, SocketAddr)>,
    ep_v6: Option<(quinn::Endpoint, SocketAddr)>,
}

/// Pure-Rust QUIC transport factory backed by `quinn` and `cyphr-quic`.
///
/// Cloned handles share the client `rustls::ClientConfig` (preserving its session ticket store
/// across dials when resumption is enabled) and reusable IPv4/IPv6 client UDP endpoints.
#[derive(Clone)]
pub struct QuicTransport {
    tls: TlsConfig,
    client_cache: Arc<Mutex<ClientCache>>,
}

impl std::fmt::Debug for QuicTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuicTransport")
            .field("tls", &self.tls)
            .finish_non_exhaustive()
    }
}

impl QuicTransport {
    /// Creates a [`QuicTransport`] using `tls`.
    ///
    /// Defaults ALPN to [`ALPN_NEXAR_QUIC`] when `tls.alpn_protocols()` is empty.
    #[must_use]
    pub fn new(tls: TlsConfig) -> Self {
        let tls = if tls.alpn_protocols().is_empty() {
            tls.with_alpn_protocols(vec![ALPN_NEXAR_QUIC.to_vec()])
        } else {
            tls
        };
        Self {
            tls,
            client_cache: Arc::new(Mutex::new(ClientCache::default())),
        }
    }

    /// Returns the effective [`TlsConfig`] used for endpoints and dials.
    #[must_use]
    pub const fn tls(&self) -> &TlsConfig {
        &self.tls
    }

    /// Binds a concrete [`QuicEndpoint`] on `sock_addr` using `profile`.
    ///
    /// Spawns a bounded background accept driver on the active Tokio runtime so a stalled client
    /// handshake cannot block other incoming peers from completing.
    ///
    /// # Errors
    ///
    /// Returns config, TLS, entropy, or UDP socket bind errors.
    pub fn bind_quic(
        &self,
        sock_addr: SocketAddr,
        profile: TransportProfile,
    ) -> Result<QuicEndpoint> {
        let transport_cfg = build_transport_config(&profile)?;
        let mut srv_cfg = build_quinn_server_config(&self.tls, &OsCsprng)?;
        srv_cfg.transport_config(transport_cfg);
        let ep_cfg = build_quic_endpoint_config(self.tls.policy(), &OsCsprng)?;
        let std_sock = UdpSocket::bind(sock_addr)?;
        let local_addr = std_sock.local_addr()?;
        let runtime: Arc<dyn quinn::Runtime> = Arc::new(quinn::TokioRuntime);
        let endpoint = quinn::Endpoint::new(ep_cfg, Some(srv_cfg), std_sock, runtime)?;
        let (tx, rx) = mpsc::channel(ACCEPT_QUEUE_CAPACITY);
        let driver = spawn_accept_driver(endpoint.clone(), self.tls.clone(), local_addr, tx);
        Ok(QuicEndpoint {
            endpoint,
            local_addr,
            closed: AtomicBool::new(false),
            close_notify: Arc::new(Notify::new()),
            accept_rx: tokio::sync::Mutex::new(rx),
            driver: Mutex::new(Some(driver)),
        })
    }

    /// Dials a peer over 1-RTT QUIC and returns the concrete [`QuicConnection`].
    ///
    /// # Errors
    ///
    /// Returns config, connect, handshake, revocation, or peer verification errors.
    pub async fn dial_quic(
        &self,
        target: DialTarget,
        profile: TransportProfile,
    ) -> Result<Arc<QuicConnection>> {
        let (addr, server_name) = resolve_target(target).await?;
        let (client_cfg, ep, local_addr) = self.client_config_and_endpoint(&profile, addr)?;
        let connecting = ep
            .connect_with(client_cfg, addr, &server_name)
            .map_err(|err| NexarError::ConnectionFailed {
                target: format!("{addr} ({server_name})"),
                message: err.to_string(),
            })?;
        let conn = connecting.await.map_err(map_handshake_err)?;
        let purpose = VerificationPurpose::Server {
            server_name: Some(&server_name),
        };
        verify_and_wrap_connection(conn, &self.tls, purpose, local_addr, None)
    }

    /// Explicitly dials with optional 0-RTT early data when session resumption is enabled.
    ///
    /// Normal [`Transport::dial`] always uses 1-RTT for replay safety. Callers using this helper
    /// must only transmit idempotent payloads before [`EarlyQuicConnection::finish_handshake`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::PolicyViolation`] if `self.tls().disable_resumption()` is `true`, or
    /// config, connect, or handshake errors.
    pub async fn dial_early(
        &self,
        target: DialTarget,
        profile: TransportProfile,
    ) -> Result<EarlyQuicConnection> {
        if self.tls.disable_resumption() {
            return Err(NexarError::PolicyViolation(
                "0-RTT dial requires session resumption enabled in TlsConfig".into(),
            ));
        }
        let (addr, server_name) = resolve_target(target).await?;
        let (client_cfg, ep, local_addr) = self.client_config_and_endpoint(&profile, addr)?;
        let connecting = ep
            .connect_with(client_cfg, addr, &server_name)
            .map_err(|err| NexarError::ConnectionFailed {
                target: format!("{addr} ({server_name})"),
                message: err.to_string(),
            })?;
        match connecting.into_0rtt() {
            Ok((conn, accepted)) => {
                let remote_addr = PeerAddr::Socket(conn.remote_address());
                Ok(EarlyQuicConnection::new(EarlyState::ZeroRtt(Box::new(
                    ZeroRttState {
                        conn,
                        accepted,
                        local_addr,
                        remote_addr,
                        server_name,
                        tls: self.tls.clone(),
                        counters: Arc::new(QuicCounters::default()),
                    },
                ))))
            }
            Err(connecting) => {
                let conn = connecting.await.map_err(map_handshake_err)?;
                let purpose = VerificationPurpose::Server {
                    server_name: Some(&server_name),
                };
                let qc = verify_and_wrap_connection(conn, &self.tls, purpose, local_addr, None)?;
                Ok(EarlyQuicConnection::new(EarlyState::OneRtt(qc)))
            }
        }
    }

    fn client_config_and_endpoint(
        &self,
        profile: &TransportProfile,
        remote: SocketAddr,
    ) -> Result<(quinn::ClientConfig, quinn::Endpoint, SocketAddr)> {
        let transport_cfg = build_transport_config(profile)?;
        let (rustls_cfg, ep, local_addr) = {
            let mut cache = self
                .client_cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let rustls_cfg = match &cache.rustls_client {
                Some(cfg) => Arc::clone(cfg),
                None => {
                    let cfg = self.tls.build_client_config()?;
                    cache.rustls_client = Some(Arc::clone(&cfg));
                    cfg
                }
            };
            let slot = if remote.is_ipv6() {
                &mut cache.ep_v6
            } else {
                &mut cache.ep_v4
            };
            let (ep, local_addr) = match slot {
                Some((ep, addr)) => (ep.clone(), *addr),
                None => {
                    let created = create_client_endpoint(&self.tls, remote.is_ipv6())?;
                    *slot = Some((created.0.clone(), created.1));
                    created
                }
            };
            (rustls_cfg, ep, local_addr)
        };
        let mut client_cfg = quinn_client_config_with_policy(rustls_cfg, self.tls.policy())
            .map_err(NexarError::from)?;
        client_cfg.transport_config(transport_cfg);
        Ok((client_cfg, ep, local_addr))
    }
}

impl Transport for QuicTransport {
    fn kind(&self) -> TransportKind {
        TransportKind::Quic
    }

    fn bind<'a>(
        &'a self,
        addr: BindAddr,
        profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Box<dyn Endpoint>>> {
        Box::pin(async move {
            let BindAddr::Socket(sock_addr) = addr else {
                return Err(NexarError::Unsupported {
                    feature: "non-socket bind address for QUIC",
                });
            };
            Ok(Box::new(self.bind_quic(sock_addr, profile)?) as Box<dyn Endpoint>)
        })
    }

    fn dial<'a>(
        &'a self,
        target: DialTarget,
        profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Arc<dyn Connection>>> {
        Box::pin(async move {
            let conn = self.dial_quic(target, profile).await?;
            Ok(conn as Arc<dyn Connection>)
        })
    }
}

/// Listening QUIC endpoint implementing [`Endpoint`].
pub struct QuicEndpoint {
    endpoint: quinn::Endpoint,
    local_addr: SocketAddr,
    closed: AtomicBool,
    close_notify: Arc<Notify>,
    accept_rx: tokio::sync::Mutex<mpsc::Receiver<Result<Arc<QuicConnection>>>>,
    driver: Mutex<Option<JoinHandle<()>>>,
}

impl QuicEndpoint {
    /// Accepts the next authenticated incoming connection as a concrete [`QuicConnection`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`] after [`Endpoint::close`], or authentication/revocation
    /// errors when a peer fails TLS handshake or post-handshake verification.
    pub async fn accept_quic(&self) -> Result<Arc<QuicConnection>> {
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

impl Endpoint for QuicEndpoint {
    fn transport_kind(&self) -> TransportKind {
        TransportKind::Quic
    }

    fn local_addr(&self) -> PeerAddr {
        PeerAddr::Socket(self.local_addr)
    }

    fn accept(&self) -> BoxFuture<'_, Result<Arc<dyn Connection>>> {
        Box::pin(async move {
            let conn = self.accept_quic().await?;
            Ok(conn as Arc<dyn Connection>)
        })
    }

    fn close(&self) {
        self.endpoint.close(VarInt::from_u32(0), b"endpoint closed");
        if let Some(handle) = self
            .driver
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            handle.abort();
        }
        self.closed.store(true, Ordering::Release);
        self.close_notify.notify_waiters();
    }
}

impl Drop for QuicEndpoint {
    fn drop(&mut self) {
        if let Some(handle) = self
            .driver
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            handle.abort();
        }
    }
}

fn spawn_accept_driver(
    endpoint: quinn::Endpoint,
    tls: TlsConfig,
    local_addr: SocketAddr,
    tx: mpsc::Sender<Result<Arc<QuicConnection>>>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let sem = Arc::new(Semaphore::new(MAX_CONCURRENT_HANDSHAKES));
        let mut handshakes = JoinSet::new();
        loop {
            tokio::select! {
                incoming = endpoint.accept() => {
                    let Some(incoming) = incoming else {
                        break;
                    };
                    let Ok(permit) = Arc::clone(&sem).acquire_owned().await else {
                        break;
                    };
                    let tx = tx.clone();
                    let tls = tls.clone();
                    handshakes.spawn(async move {
                        let _permit = permit;
                        let res = accept_one(incoming, &tls, local_addr).await;
                        let _ = tx.send(res).await;
                    });
                }
                _ = handshakes.join_next(), if !handshakes.is_empty() => {}
            }
        }
    })
}

async fn accept_one(
    incoming: quinn::Incoming,
    tls: &TlsConfig,
    local_addr: SocketAddr,
) -> Result<Arc<QuicConnection>> {
    let conn = incoming.await.map_err(map_handshake_err)?;
    verify_and_wrap_connection(conn, tls, VerificationPurpose::Client, local_addr, None)
}

fn create_client_endpoint(tls: &TlsConfig, ipv6: bool) -> Result<(quinn::Endpoint, SocketAddr)> {
    let ep_cfg = build_quic_endpoint_config(tls.policy(), &OsCsprng)?;
    let bind_addr = if ipv6 {
        SocketAddr::from((Ipv6Addr::UNSPECIFIED, 0))
    } else {
        SocketAddr::from((Ipv4Addr::UNSPECIFIED, 0))
    };
    let sock = UdpSocket::bind(bind_addr)?;
    let local_addr = sock.local_addr()?;
    let runtime: Arc<dyn quinn::Runtime> = Arc::new(quinn::TokioRuntime);
    let ep = quinn::Endpoint::new(ep_cfg, None, sock, runtime)?;
    Ok((ep, local_addr))
}

async fn resolve_target(target: DialTarget) -> Result<(SocketAddr, String)> {
    match target {
        DialTarget::Socket { addr, server_name } => {
            if server_name.is_empty() {
                return Err(NexarError::InvalidConfig(
                    "QUIC DialTarget::Socket requires a non-empty server_name".into(),
                ));
            }
            Ok((addr, server_name))
        }
        DialTarget::Host { host, port } => {
            if host.is_empty() {
                return Err(NexarError::InvalidConfig(
                    "QUIC DialTarget::Host requires a non-empty host".into(),
                ));
            }
            let addr = tokio::net::lookup_host((host.as_str(), port))
                .await?
                .next()
                .ok_or_else(|| NexarError::ConnectionFailed {
                    target: format!("{host}:{port}"),
                    message: "DNS lookup returned no addresses".into(),
                })?;
            Ok((addr, host))
        }
        DialTarget::Unix(_) | DialTarget::Sim(_) => Err(NexarError::Unsupported {
            feature: "non-socket dial target for QUIC",
        }),
    }
}

pub(crate) fn map_handshake_err(err: quinn::ConnectionError) -> NexarError {
    match err {
        quinn::ConnectionError::LocallyClosed => NexarError::Closed,
        quinn::ConnectionError::ConnectionClosed(ref frame)
            if is_crypto_error(frame.error_code) =>
        {
            NexarError::AuthFailed(err.to_string())
        }
        quinn::ConnectionError::TransportError(ref te) if is_crypto_error(te.code) => {
            NexarError::AuthFailed(err.to_string())
        }
        other => NexarError::ConnectionFailed {
            target: "quic".into(),
            message: other.to_string(),
        },
    }
}

fn is_crypto_error(code: TransportErrorCode) -> bool {
    let raw = u64::from(code);
    (CRYPTO_ERROR_MIN..=CRYPTO_ERROR_MAX).contains(&raw)
}
