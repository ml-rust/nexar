//! TLS 1.3 mTLS over TCP transport factory and concurrent listening endpoint.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use cyphr_pki::VerificationPurpose;
use nexar_core::{
    BindAddr, BoxFuture, Connection, DialTarget, Endpoint, NexarError, PeerAddr, Result, Transport,
    TransportKind, TransportProfile, TransportTuning,
};
use rustls_pki_types::ServerName;
use tokio::io::AsyncWriteExt;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, mpsc};
use tokio::task::{JoinHandle, JoinSet};
use tokio_rustls::TlsAcceptor;

use crate::mux::MuxConnection;
use crate::tls::{
    ALPN_NEXAR_TCP, TlsConfig, current_unix_secs, extract_peer_claims_rustls_with_limits,
};

const MAX_CONCURRENT_HANDSHAKES: usize = 64;
const ACCEPT_QUEUE_CAPACITY: usize = 64;
const ACCEPT_ERROR_BACKOFF: Duration = Duration::from_millis(50);

fn is_fatal_accept_error(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::InvalidInput
            | std::io::ErrorKind::BrokenPipe
            | std::io::ErrorKind::NotConnected
    )
}

/// Default timeout applied to incoming and outgoing TLS handshakes.
pub const DEFAULT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// Pure-Rust TLS 1.3 mTLS transport over TCP using [`MuxConnection`] stream multiplexing.
#[derive(Clone)]
pub struct TcpTlsTransport {
    tls: TlsConfig,
    handshake_timeout: Duration,
}

impl std::fmt::Debug for TcpTlsTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TcpTlsTransport")
            .field("tls", &self.tls)
            .field("handshake_timeout", &self.handshake_timeout)
            .finish()
    }
}

impl TcpTlsTransport {
    /// Creates a [`TcpTlsTransport`] using `tls`.
    ///
    /// Defaults ALPN to [`ALPN_NEXAR_TCP`] when `tls.alpn_protocols()` is empty and handshake
    /// timeout to [`DEFAULT_HANDSHAKE_TIMEOUT`].
    #[must_use]
    pub fn new(tls: TlsConfig) -> Self {
        let tls = if tls.alpn_protocols().is_empty() {
            tls.with_alpn_protocols(vec![ALPN_NEXAR_TCP.to_vec()])
        } else {
            tls
        };
        Self {
            tls,
            handshake_timeout: DEFAULT_HANDSHAKE_TIMEOUT,
        }
    }

    /// Sets the maximum duration allowed for an incoming or outgoing TLS handshake.
    ///
    /// Durations shorter than 1 ms are clamped to 1 ms.
    #[must_use]
    pub fn with_handshake_timeout(mut self, timeout: Duration) -> Self {
        self.handshake_timeout = timeout.max(Duration::from_millis(1));
        self
    }

    /// Returns the configured TLS handshake timeout.
    #[must_use]
    pub const fn handshake_timeout(&self) -> Duration {
        self.handshake_timeout
    }

    /// Returns the effective [`TlsConfig`] used for endpoints and dials.
    #[must_use]
    pub const fn tls(&self) -> &TlsConfig {
        &self.tls
    }

    /// Binds a concrete [`TcpTlsEndpoint`] on `sock_addr` using `profile`.
    ///
    /// Spawns a bounded background accept driver on the active Tokio runtime so a stalled peer
    /// handshake cannot block other incoming connections.
    ///
    /// # Errors
    ///
    /// Returns config, TLS, or TCP listener bind errors.
    pub async fn bind_tcp(
        &self,
        sock_addr: SocketAddr,
        profile: TransportProfile,
    ) -> Result<TcpTlsEndpoint> {
        let tuning = profile.tuning();
        tuning.validate()?;
        let acceptor = self.tls.build_tcp_acceptor()?;
        let listener = TcpListener::bind(sock_addr).await?;
        let local_addr = listener.local_addr()?;
        let (tx, rx) = mpsc::channel(ACCEPT_QUEUE_CAPACITY);
        let driver = spawn_accept_driver(
            listener,
            acceptor,
            self.tls.clone(),
            local_addr,
            tuning,
            self.handshake_timeout,
            tx,
        );
        Ok(TcpTlsEndpoint {
            local_addr,
            closed: AtomicBool::new(false),
            close_notify: Arc::new(Notify::new()),
            accept_rx: tokio::sync::Mutex::new(rx),
            driver: Mutex::new(Some(driver)),
        })
    }

    /// Dials a peer over TLS 1.3 mTLS TCP and returns the authenticated [`MuxConnection`].
    ///
    /// # Errors
    ///
    /// Returns config, connect, handshake, revocation, or peer verification errors.
    pub async fn dial_tcp(
        &self,
        target: DialTarget,
        profile: TransportProfile,
    ) -> Result<Arc<MuxConnection>> {
        let tuning = profile.tuning();
        tuning.validate()?;
        let (addr, server_name) = resolve_target(target).await?;
        let sni = ServerName::try_from(server_name.clone()).map_err(|err| {
            NexarError::InvalidConfig(format!("invalid TLS server_name '{server_name}': {err}"))
        })?;
        let connector = self.tls.build_tcp_connector()?;
        let tcp = TcpStream::connect(addr)
            .await
            .map_err(|err| NexarError::ConnectionFailed {
                target: format!("{addr} ({server_name})"),
                message: err.to_string(),
            })?;
        tcp.set_nodelay(true)?;
        let local_addr = tcp.local_addr()?;
        let remote_addr = tcp.peer_addr().unwrap_or(addr);
        let timeout_ms = u64::try_from(self.handshake_timeout.as_millis()).unwrap_or(u64::MAX);
        let mut tls_stream =
            tokio::time::timeout(self.handshake_timeout, connector.connect(sni, tcp))
                .await
                .map_err(|_| NexarError::Timeout {
                    stage: "tcp_tls_dial_handshake",
                    timeout_ms,
                })?
                .map_err(|err| NexarError::Tls(err.to_string()))?;
        let purpose = VerificationPurpose::Server {
            server_name: Some(&server_name),
        };
        let claims = match extract_peer_claims_rustls_with_limits(
            tls_stream.get_ref().1,
            self.tls.verifier(),
            self.tls.revocation(),
            purpose,
            current_unix_secs(),
            self.tls.limits(),
        ) {
            Ok(claims) => claims,
            Err(err) => {
                let _ = tls_stream.shutdown().await;
                return Err(err);
            }
        };
        MuxConnection::new(
            tls_stream,
            claims,
            TransportKind::TcpTls,
            PeerAddr::Socket(local_addr),
            PeerAddr::Socket(remote_addr),
            &tuning,
            true,
        )
    }
}

impl Transport for TcpTlsTransport {
    fn kind(&self) -> TransportKind {
        TransportKind::TcpTls
    }

    fn bind<'a>(
        &'a self,
        addr: BindAddr,
        profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Box<dyn Endpoint>>> {
        Box::pin(async move {
            let BindAddr::Socket(sock_addr) = addr else {
                return Err(NexarError::Unsupported {
                    feature: "non-socket bind address for TCP/TLS",
                });
            };
            Ok(Box::new(self.bind_tcp(sock_addr, profile).await?) as Box<dyn Endpoint>)
        })
    }

    fn dial<'a>(
        &'a self,
        target: DialTarget,
        profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Arc<dyn Connection>>> {
        Box::pin(async move {
            let conn = self.dial_tcp(target, profile).await?;
            Ok(conn as Arc<dyn Connection>)
        })
    }
}

/// Listening TLS-over-TCP endpoint implementing [`Endpoint`].
pub struct TcpTlsEndpoint {
    local_addr: SocketAddr,
    closed: AtomicBool,
    close_notify: Arc<Notify>,
    accept_rx: tokio::sync::Mutex<mpsc::Receiver<Result<Arc<MuxConnection>>>>,
    driver: Mutex<Option<JoinHandle<()>>>,
}

impl TcpTlsEndpoint {
    /// Accepts the next authenticated incoming connection as a concrete [`MuxConnection`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`] after [`Endpoint::close`], or authentication/revocation
    /// errors when a peer fails TLS handshake or post-handshake verification.
    pub async fn accept_tcp(&self) -> Result<Arc<MuxConnection>> {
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

impl Endpoint for TcpTlsEndpoint {
    fn transport_kind(&self) -> TransportKind {
        TransportKind::TcpTls
    }

    fn local_addr(&self) -> PeerAddr {
        PeerAddr::Socket(self.local_addr)
    }

    fn accept(&self) -> BoxFuture<'_, Result<Arc<dyn Connection>>> {
        Box::pin(async move {
            let conn = self.accept_tcp().await?;
            Ok(conn as Arc<dyn Connection>)
        })
    }

    fn close(&self) {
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

impl Drop for TcpTlsEndpoint {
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
    listener: TcpListener,
    acceptor: TlsAcceptor,
    tls: TlsConfig,
    local_addr: SocketAddr,
    tuning: TransportTuning,
    handshake_timeout: Duration,
    tx: mpsc::Sender<Result<Arc<MuxConnection>>>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut handshakes = JoinSet::new();
        loop {
            tokio::select! {
                () = tx.closed() => break,
                incoming = listener.accept(), if handshakes.len() < MAX_CONCURRENT_HANDSHAKES => {
                    let (tcp, remote_addr) = match incoming {
                        Ok(pair) => pair,
                        Err(err) => {
                            if is_fatal_accept_error(&err) || tx.is_closed() {
                                break;
                            }
                            tracing::warn!(error = %err, "transient TCP accept error; backing off");
                            tokio::select! {
                                () = tx.closed() => break,
                                () = tokio::time::sleep(ACCEPT_ERROR_BACKOFF) => {}
                            }
                            continue;
                        }
                    };
                    let acceptor = acceptor.clone();
                    let tls = tls.clone();
                    let tx = tx.clone();
                    handshakes.spawn(async move {
                        let res = accept_one(
                            tcp,
                            remote_addr,
                            &acceptor,
                            &tls,
                            local_addr,
                            &tuning,
                            handshake_timeout,
                        )
                        .await;
                        if res.is_ok() {
                            let _ = tx.send(res).await;
                        } else {
                            let _ = tx.try_send(res);
                        }
                    });
                }
                _ = handshakes.join_next(), if !handshakes.is_empty() => {}
            }
        }
    })
}

async fn accept_one(
    tcp: TcpStream,
    remote_addr: SocketAddr,
    acceptor: &TlsAcceptor,
    tls: &TlsConfig,
    local_addr: SocketAddr,
    tuning: &TransportTuning,
    handshake_timeout: Duration,
) -> Result<Arc<MuxConnection>> {
    tcp.set_nodelay(true)?;
    let timeout_ms = u64::try_from(handshake_timeout.as_millis()).unwrap_or(u64::MAX);
    let mut tls_stream = tokio::time::timeout(handshake_timeout, acceptor.accept(tcp))
        .await
        .map_err(|_| NexarError::Timeout {
            stage: "tcp_tls_accept_handshake",
            timeout_ms,
        })?
        .map_err(|err| NexarError::Tls(err.to_string()))?;
    let claims = match extract_peer_claims_rustls_with_limits(
        tls_stream.get_ref().1,
        tls.verifier(),
        tls.revocation(),
        VerificationPurpose::Client,
        current_unix_secs(),
        tls.limits(),
    ) {
        Ok(claims) => claims,
        Err(err) => {
            let _ = tls_stream.shutdown().await;
            return Err(err);
        }
    };
    MuxConnection::new(
        tls_stream,
        claims,
        TransportKind::TcpTls,
        PeerAddr::Socket(local_addr),
        PeerAddr::Socket(remote_addr),
        tuning,
        false,
    )
}

async fn resolve_target(target: DialTarget) -> Result<(SocketAddr, String)> {
    match target {
        DialTarget::Socket { addr, server_name } => {
            if server_name.is_empty() {
                return Err(NexarError::InvalidConfig(
                    "TCP/TLS DialTarget::Socket requires a non-empty server_name".into(),
                ));
            }
            Ok((addr, server_name))
        }
        DialTarget::Host { host, port } => {
            if host.is_empty() {
                return Err(NexarError::InvalidConfig(
                    "TCP/TLS DialTarget::Host requires a non-empty host".into(),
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
            feature: "non-socket dial target for TCP/TLS",
        }),
    }
}
