//! HTTP/2 tunnel transport factory and concurrent listening endpoint.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use nexar_core::{
    BindAddr, BoxFuture, Connection, DialTarget, Endpoint, NexarError, PeerAddr, Result, Transport,
    TransportKind, TransportProfile,
};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, mpsc};
use tokio::task::JoinHandle;

use crate::h2::handshake::{
    complete_client_h2, deadline_from, duration_ms, remaining, spawn_accept_driver,
};
use crate::h2::proxy::{HttpProxyConfig, connect_via_proxy};
use crate::mux::MuxConnection;
use crate::tls::{ALPN_NEXAR_H2, TlsConfig};

/// HTTP/2 request path used to establish a Nexar bidirectional tunnel stream.
pub const TUNNEL_PATH: &str = "/nexar/v1/tunnel";

/// Default timeout applied to incoming and outgoing HTTP/2 tunnel handshakes.
pub const DEFAULT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

const ACCEPT_QUEUE_CAPACITY: usize = 64;

/// Pure-Rust HTTP/2 tunnel transport over TLS 1.3 mTLS using [`MuxConnection`] multiplexing.
#[derive(Clone)]
pub struct Http2TunnelTransport {
    tls: TlsConfig,
    proxy: Option<HttpProxyConfig>,
    handshake_timeout: Duration,
}

impl std::fmt::Debug for Http2TunnelTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Http2TunnelTransport")
            .field("tls", &self.tls)
            .field("proxy", &self.proxy)
            .field("handshake_timeout", &self.handshake_timeout)
            .finish()
    }
}

impl Http2TunnelTransport {
    /// Creates an [`Http2TunnelTransport`] using `tls`.
    ///
    /// Defaults ALPN to [`ALPN_NEXAR_H2`] when `tls.alpn_protocols()` is empty and handshake
    /// timeout to [`DEFAULT_HANDSHAKE_TIMEOUT`]. Both [`bind_h2`](Self::bind_h2) and
    /// [`dial_h2`](Self::dial_h2) require [`ALPN_NEXAR_H2`] in `tls.alpn_protocols()` and enforce
    /// negotiated ALPN `"h2"` per RFC 9113 §3.2.
    #[must_use]
    pub fn new(tls: TlsConfig) -> Self {
        let tls = if tls.alpn_protocols().is_empty() {
            tls.with_alpn_protocols(vec![ALPN_NEXAR_H2.to_vec()])
        } else {
            tls
        };
        Self {
            tls,
            proxy: None,
            handshake_timeout: DEFAULT_HANDSHAKE_TIMEOUT,
        }
    }

    /// Configures an HTTP `CONNECT` forward proxy for outbound dials.
    #[must_use]
    pub fn with_proxy(mut self, proxy: HttpProxyConfig) -> Self {
        self.proxy = Some(proxy);
        self
    }

    /// Sets the maximum duration allowed for TCP, proxy, TLS, and HTTP/2 tunnel setup.
    ///
    /// Durations shorter than 1 ms are clamped to 1 ms.
    #[must_use]
    pub fn with_handshake_timeout(mut self, timeout: Duration) -> Self {
        self.handshake_timeout = timeout.max(Duration::from_millis(1));
        self
    }

    /// Returns the configured handshake timeout.
    #[must_use]
    pub const fn handshake_timeout(&self) -> Duration {
        self.handshake_timeout
    }

    /// Returns the effective [`TlsConfig`] used for endpoints and dials.
    #[must_use]
    pub const fn tls(&self) -> &TlsConfig {
        &self.tls
    }

    /// Returns the configured HTTP `CONNECT` proxy, if any.
    #[must_use]
    pub const fn proxy(&self) -> Option<&HttpProxyConfig> {
        self.proxy.as_ref()
    }

    /// Binds a concrete [`Http2TunnelEndpoint`] on `sock_addr` using `profile`.
    ///
    /// # Errors
    ///
    /// Returns config, TLS, or TCP listener bind errors.
    pub async fn bind_h2(
        &self,
        sock_addr: SocketAddr,
        profile: TransportProfile,
    ) -> Result<Http2TunnelEndpoint> {
        let tuning = profile.tuning();
        tuning.validate()?;
        ensure_h2_alpn_configured(&self.tls)?;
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
        Ok(Http2TunnelEndpoint {
            local_addr,
            closed: AtomicBool::new(false),
            close_notify: Arc::new(Notify::new()),
            accept_rx: tokio::sync::Mutex::new(rx),
            driver: Mutex::new(Some(driver)),
        })
    }

    /// Dials a peer over HTTP/2 tunnel inside TLS 1.3 mTLS and returns the [`MuxConnection`].
    ///
    /// When a proxy is configured, [`DialTarget::Host`] is sent directly as the HTTP `CONNECT`
    /// authority without local DNS resolution, and the returned connection's
    /// [`Connection::remote_addr`] reflects the proxy socket address.
    ///
    /// # Errors
    ///
    /// Returns config, proxy, connect, timeout, TLS, HTTP/2, or peer verification errors.
    pub async fn dial_h2(
        &self,
        target: DialTarget,
        profile: TransportProfile,
    ) -> Result<Arc<MuxConnection>> {
        let tuning = profile.tuning();
        tuning.validate()?;
        ensure_h2_alpn_configured(&self.tls)?;
        let timeout_ms = duration_ms(self.handshake_timeout);
        let deadline = deadline_from(self.handshake_timeout);
        let connector = self.tls.build_tcp_connector()?;

        if let Some(proxy) = &self.proxy {
            let (authority, server_name) = target_to_authority(&target)?;
            let proxy_budget = remaining(deadline, "http2_dial_proxy", timeout_ms)?;
            let effective_proxy = proxy
                .clone()
                .with_timeout(proxy.timeout().min(proxy_budget));
            let prefixed = connect_via_proxy(&effective_proxy, &authority).await?;
            let local_addr = prefixed.get_ref().local_addr()?;
            let remote_addr = prefixed
                .get_ref()
                .peer_addr()
                .unwrap_or_else(|_| proxy.proxy_addr());
            complete_client_h2(
                prefixed,
                &connector,
                &self.tls,
                &server_name,
                &authority,
                local_addr,
                remote_addr,
                &tuning,
                deadline,
                timeout_ms,
            )
            .await
        } else {
            let (addr, server_name, authority) =
                resolve_direct_target(target, deadline, timeout_ms).await?;
            let tcp = tokio::time::timeout(
                remaining(deadline, "http2_dial_tcp", timeout_ms)?,
                TcpStream::connect(addr),
            )
            .await
            .map_err(|_| NexarError::Timeout {
                stage: "http2_dial_tcp",
                timeout_ms,
            })?
            .map_err(|err| NexarError::ConnectionFailed {
                target: format!("{addr} ({server_name})"),
                message: err.to_string(),
            })?;
            tcp.set_nodelay(true)?;
            let local_addr = tcp.local_addr()?;
            let remote_addr = tcp.peer_addr().unwrap_or(addr);
            complete_client_h2(
                tcp,
                &connector,
                &self.tls,
                &server_name,
                &authority,
                local_addr,
                remote_addr,
                &tuning,
                deadline,
                timeout_ms,
            )
            .await
        }
    }
}

impl Transport for Http2TunnelTransport {
    fn kind(&self) -> TransportKind {
        TransportKind::Http2Tunnel
    }

    fn bind<'a>(
        &'a self,
        addr: BindAddr,
        profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Box<dyn Endpoint>>> {
        Box::pin(async move {
            let BindAddr::Socket(sock_addr) = addr else {
                return Err(NexarError::Unsupported {
                    feature: "non-socket bind address for HTTP/2 tunnel",
                });
            };
            Ok(Box::new(self.bind_h2(sock_addr, profile).await?) as Box<dyn Endpoint>)
        })
    }

    fn dial<'a>(
        &'a self,
        target: DialTarget,
        profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Arc<dyn Connection>>> {
        Box::pin(async move {
            let conn = self.dial_h2(target, profile).await?;
            Ok(conn as Arc<dyn Connection>)
        })
    }
}

/// Listening HTTP/2-tunnel-over-TLS endpoint implementing [`Endpoint`].
pub struct Http2TunnelEndpoint {
    local_addr: SocketAddr,
    closed: AtomicBool,
    close_notify: Arc<Notify>,
    accept_rx: tokio::sync::Mutex<mpsc::Receiver<Result<Arc<MuxConnection>>>>,
    driver: Mutex<Option<JoinHandle<()>>>,
}

impl Http2TunnelEndpoint {
    /// Accepts the next authenticated incoming HTTP/2 tunnel as a concrete [`MuxConnection`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`] after [`Endpoint::close`], or authentication/protocol
    /// errors when a peer fails TLS handshake, peer verification, or tunnel negotiation.
    pub async fn accept_h2(&self) -> Result<Arc<MuxConnection>> {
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

impl Endpoint for Http2TunnelEndpoint {
    fn transport_kind(&self) -> TransportKind {
        TransportKind::Http2Tunnel
    }

    fn local_addr(&self) -> PeerAddr {
        PeerAddr::Socket(self.local_addr)
    }

    fn accept(&self) -> BoxFuture<'_, Result<Arc<dyn Connection>>> {
        Box::pin(async move {
            let conn = self.accept_h2().await?;
            Ok(conn as Arc<dyn Connection>)
        })
    }

    fn close(&self) {
        abort_driver(&self.driver);
        self.closed.store(true, Ordering::Release);
        self.close_notify.notify_waiters();
    }
}

impl Drop for Http2TunnelEndpoint {
    fn drop(&mut self) {
        abort_driver(&self.driver);
    }
}

fn abort_driver(driver: &Mutex<Option<JoinHandle<()>>>) {
    if let Some(handle) = driver.lock().unwrap_or_else(PoisonError::into_inner).take() {
        handle.abort();
    }
}

fn ensure_h2_alpn_configured(tls: &TlsConfig) -> Result<()> {
    if !tls
        .alpn_protocols()
        .iter()
        .any(|p| p.as_slice() == ALPN_NEXAR_H2)
    {
        return Err(NexarError::InvalidConfig(
            "HTTP/2 tunnel TlsConfig must include 'h2' ALPN protocol".into(),
        ));
    }
    Ok(())
}

fn normalize_host(host: &str) -> Result<&str> {
    if host.is_empty() {
        return Err(NexarError::InvalidConfig(
            "HTTP/2 DialTarget::Host requires a non-empty host".into(),
        ));
    }
    if host.starts_with('[') || host.ends_with(']') {
        return host
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .filter(|inner| !inner.is_empty())
            .ok_or_else(|| {
                NexarError::InvalidConfig(format!(
                    "HTTP/2 DialTarget::Host has unmatched brackets: '{host}'"
                ))
            });
    }
    Ok(host)
}

fn format_host_port(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

fn target_to_authority(target: &DialTarget) -> Result<(String, String)> {
    match target {
        DialTarget::Socket { addr, server_name } => {
            if server_name.is_empty() {
                return Err(NexarError::InvalidConfig(
                    "HTTP/2 DialTarget::Socket requires a non-empty server_name".into(),
                ));
            }
            Ok((addr.to_string(), server_name.clone()))
        }
        DialTarget::Host { host, port } => {
            let clean_host = normalize_host(host)?;
            Ok((format_host_port(clean_host, *port), clean_host.to_owned()))
        }
        DialTarget::Unix(_) | DialTarget::Sim(_) => Err(NexarError::Unsupported {
            feature: "non-socket dial target for HTTP/2 tunnel",
        }),
    }
}

async fn resolve_direct_target(
    target: DialTarget,
    deadline: Instant,
    timeout_ms: u64,
) -> Result<(SocketAddr, String, String)> {
    match target {
        DialTarget::Socket { addr, server_name } => {
            if server_name.is_empty() {
                return Err(NexarError::InvalidConfig(
                    "HTTP/2 DialTarget::Socket requires a non-empty server_name".into(),
                ));
            }
            Ok((addr, server_name, addr.to_string()))
        }
        DialTarget::Host { host, port } => {
            let clean_host = normalize_host(&host)?;
            let addr = tokio::time::timeout(
                remaining(deadline, "http2_dial_dns", timeout_ms)?,
                tokio::net::lookup_host((clean_host, port)),
            )
            .await
            .map_err(|_| NexarError::Timeout {
                stage: "http2_dial_dns",
                timeout_ms,
            })??
            .next()
            .ok_or_else(|| NexarError::ConnectionFailed {
                target: format!("{clean_host}:{port}"),
                message: "DNS lookup returned no addresses".into(),
            })?;
            let authority = format_host_port(clean_host, port);
            Ok((addr, clean_host.to_owned(), authority))
        }
        DialTarget::Unix(_) | DialTarget::Sim(_) => Err(NexarError::Unsupported {
            feature: "non-socket dial target for HTTP/2 tunnel",
        }),
    }
}
