//! Automatic transport factory combining Happy Eyeballs racing, caching, and QUIC re-probing.

use std::sync::Arc;
use std::time::{Duration, Instant};

use nexar_core::{
    BindAddr, BoxFuture, Connection, DialTarget, Endpoint, NexarError, Result, Transport,
    TransportKind, TransportProfile,
};

use crate::auto::cache::{CacheKey, EndpointCache};
use crate::auto::config::AutoTransportConfig;
use crate::auto::endpoint::bind_auto;
use crate::auto::race::race_candidates_staggered;
#[cfg(feature = "http-tunnel")]
use crate::h2::{Http2TunnelTransport, HttpProxyConfig};
#[cfg(feature = "ipc")]
use crate::ipc::IpcTransport;
use crate::quic::QuicTransport;
use crate::tcp::TcpTlsTransport;
#[cfg(feature = "http-tunnel")]
use crate::tls::ALPN_NEXAR_H2;
use crate::tls::{ALPN_NEXAR_QUIC, ALPN_NEXAR_TCP, TlsConfig};

#[derive(Clone)]
struct AutoTransportInner {
    candidates: Vec<Arc<dyn Transport>>,
    cache: EndpointCache,
    config: AutoTransportConfig,
    #[cfg(feature = "http-tunnel")]
    tls: Option<TlsConfig>,
    #[cfg(feature = "ipc")]
    ipc: Option<Arc<IpcTransport>>,
}

/// Clonable transport factory performing Happy Eyeballs racing across ordered backends.
///
/// Caches the winning [`TransportKind`] per endpoint, periodically re-probes the primary transport
/// (normally QUIC) when a fallback is cached, and delegates Unix socket targets to IPC when
/// enabled.
#[derive(Clone)]
pub struct AutoTransport {
    inner: Arc<AutoTransportInner>,
}

impl std::fmt::Debug for AutoTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AutoTransport")
            .field("candidate_kinds", &self.candidate_kinds())
            .field("config", &self.inner.config)
            .field("cache_len", &self.inner.cache.len())
            .finish()
    }
}

impl AutoTransport {
    /// Creates an [`AutoTransport`] racing [`QuicTransport`] then [`TcpTlsTransport`].
    ///
    /// Preserves `tls` so `with_http_proxy` (under the `http-tunnel` feature) can append an HTTP/2
    /// fallback configured with `ALPN_NEXAR_H2`. Under the `ipc` feature, initializes a default
    /// `IpcTransport` for `Unix` targets.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `config.validate()` fails.
    pub fn new(tls: TlsConfig, config: AutoTransportConfig) -> Result<Self> {
        config.validate()?;
        let quic = Arc::new(QuicTransport::new(
            tls.clone()
                .with_alpn_protocols(vec![ALPN_NEXAR_QUIC.to_vec()]),
        ));
        let tcp = Arc::new(TcpTlsTransport::new(
            tls.clone()
                .with_alpn_protocols(vec![ALPN_NEXAR_TCP.to_vec()]),
        ));
        let cache = EndpointCache::new(config.max_cache_entries, config.cache_ttl);
        Ok(Self {
            inner: Arc::new(AutoTransportInner {
                candidates: vec![quic, tcp],
                cache,
                config,
                #[cfg(feature = "http-tunnel")]
                tls: Some(tls),
                #[cfg(feature = "ipc")]
                ipc: Some(Arc::new(IpcTransport::new())),
            }),
        })
    }

    /// Creates an [`AutoTransport`] from an explicit ordered list of candidate transports.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `config` is invalid or `candidates` is empty.
    pub fn from_transports(
        candidates: Vec<Arc<dyn Transport>>,
        config: AutoTransportConfig,
    ) -> Result<Self> {
        config.validate()?;
        if candidates.is_empty() {
            return Err(NexarError::InvalidConfig(
                "AutoTransport requires at least one candidate transport".into(),
            ));
        }
        let cache = EndpointCache::new(config.max_cache_entries, config.cache_ttl);
        Ok(Self {
            inner: Arc::new(AutoTransportInner {
                candidates,
                cache,
                config,
                #[cfg(feature = "http-tunnel")]
                tls: None,
                #[cfg(feature = "ipc")]
                ipc: None,
            }),
        })
    }

    /// Appends an [`Http2TunnelTransport`] as a fallback candidate.
    #[cfg(feature = "http-tunnel")]
    #[must_use]
    pub fn with_http2_tunnel(mut self, h2: Http2TunnelTransport) -> Self {
        Arc::make_mut(&mut self.inner).candidates.push(Arc::new(h2));
        self
    }

    /// Appends an [`Http2TunnelTransport`] configured with `proxy` and [`ALPN_NEXAR_H2`].
    ///
    /// No-op if this instance was constructed via [`Self::from_transports`] without a [`TlsConfig`].
    #[cfg(feature = "http-tunnel")]
    #[must_use]
    pub fn with_http_proxy(self, proxy: HttpProxyConfig) -> Self {
        let Some(tls) = self.inner.tls.clone() else {
            return self;
        };
        let h2 = Http2TunnelTransport::new(tls.with_alpn_protocols(vec![ALPN_NEXAR_H2.to_vec()]))
            .with_proxy(proxy);
        self.with_http2_tunnel(h2)
    }

    /// Sets the [`IpcTransport`] used for `BindAddr::Unix` and `DialTarget::Unix`.
    #[cfg(feature = "ipc")]
    #[must_use]
    pub fn with_ipc(mut self, ipc: IpcTransport) -> Self {
        Arc::make_mut(&mut self.inner).ipc = Some(Arc::new(ipc));
        self
    }

    /// Returns the active [`AutoTransportConfig`].
    #[must_use]
    pub fn config(&self) -> &AutoTransportConfig {
        &self.inner.config
    }

    /// Returns the ordered [`TransportKind`] list for configured socket candidates.
    #[must_use]
    pub fn candidate_kinds(&self) -> Vec<TransportKind> {
        self.inner.candidates.iter().map(|t| t.kind()).collect()
    }

    /// Returns the currently cached [`TransportKind`] for `target`, if any and unexpired.
    #[must_use]
    pub fn cached_transport(&self, target: &DialTarget) -> Option<TransportKind> {
        let key = CacheKey::from_target(target)?;
        self.inner.cache.lookup(&key, Instant::now())
    }

    /// Returns the number of entries currently stored in the endpoint cache.
    ///
    /// Count can include expired entries not yet lazily evicted.
    #[must_use]
    pub fn cache_len(&self) -> usize {
        self.inner.cache.len()
    }

    async fn dial_inner(
        &self,
        target: DialTarget,
        profile: TransportProfile,
    ) -> Result<Arc<dyn Connection>> {
        match &target {
            DialTarget::Unix(_) => return self.dial_unix(target, profile).await,
            DialTarget::Sim(_) => {
                return Err(NexarError::Unsupported {
                    feature: "sim target on AutoTransport",
                });
            }
            DialTarget::Socket { .. } | DialTarget::Host { .. } => {}
        }

        let inner = &self.inner;
        let Some(primary_kind) = inner.candidates.first().map(|t| t.kind()) else {
            return Err(NexarError::InvalidConfig(
                "AutoTransport has no candidate transports".into(),
            ));
        };
        let config = inner.config;
        let cache_key = CacheKey::from_target(&target);
        let now = Instant::now();
        let cached_kind = cache_key
            .as_ref()
            .and_then(|key| inner.cache.lookup(key, now));

        if let Some(kind) = cached_kind {
            if kind == primary_kind {
                let plan = build_cached_plan(&inner.candidates, 0, config.fallback_delay);
                return self
                    .run_plan(
                        &plan,
                        cache_key,
                        Some(primary_kind),
                        target,
                        profile,
                        config.dial_timeout,
                    )
                    .await;
            }
            if let Some(cached_idx) = inner
                .candidates
                .iter()
                .enumerate()
                .skip(1)
                .find(|(_, t)| t.kind() == kind)
                .map(|(idx, _)| idx)
            {
                let probe_guard = cache_key.as_ref().and_then(|key| {
                    inner
                        .cache
                        .try_begin_probe(key, now, config.reprobe_interval)
                });
                let plan = if probe_guard.is_some() {
                    build_reprobe_plan(
                        &inner.candidates,
                        cached_idx,
                        config.reprobe_grace,
                        config.fallback_delay,
                    )
                } else {
                    build_cached_plan(&inner.candidates, cached_idx, config.fallback_delay)
                };
                return self
                    .run_plan(
                        &plan,
                        cache_key,
                        Some(kind),
                        target,
                        profile,
                        config.dial_timeout,
                    )
                    .await;
            }
        }

        let plan = build_cold_plan(&inner.candidates, config.fallback_delay);
        self.run_plan(&plan, cache_key, None, target, profile, config.dial_timeout)
            .await
    }

    async fn run_plan(
        &self,
        plan: &[(Arc<dyn Transport>, Duration)],
        cache_key: Option<CacheKey>,
        invalidate_kind_on_err: Option<TransportKind>,
        target: DialTarget,
        profile: TransportProfile,
        dial_timeout: Duration,
    ) -> Result<Arc<dyn Connection>> {
        match race_candidates_staggered(plan, target, profile, dial_timeout).await {
            Ok((winner, conn)) => {
                if let Some(key) = cache_key {
                    self.inner.cache.record(key, winner, Instant::now());
                }
                Ok(conn)
            }
            Err(err) => {
                if !err.is_auth_error()
                    && let (Some(key), Some(expected)) = (cache_key, invalidate_kind_on_err)
                {
                    self.inner.cache.invalidate_if(&key, expected);
                }
                Err(err)
            }
        }
    }

    async fn dial_unix(
        &self,
        target: DialTarget,
        profile: TransportProfile,
    ) -> Result<Arc<dyn Connection>> {
        #[cfg(feature = "ipc")]
        if let Some(ipc) = &self.inner.ipc {
            return ipc.dial(target, profile).await;
        }
        let _ = (target, profile);
        Err(NexarError::Unsupported {
            feature: "ipc transport",
        })
    }

    async fn bind_unix(
        &self,
        addr: BindAddr,
        profile: TransportProfile,
    ) -> Result<Box<dyn Endpoint>> {
        #[cfg(feature = "ipc")]
        if let Some(ipc) = &self.inner.ipc {
            return ipc.bind(addr, profile).await;
        }
        let _ = (addr, profile);
        Err(NexarError::Unsupported {
            feature: "ipc transport",
        })
    }
}

fn build_cold_plan(
    candidates: &[Arc<dyn Transport>],
    fallback_delay: Duration,
) -> Vec<(Arc<dyn Transport>, Duration)> {
    candidates
        .iter()
        .enumerate()
        .map(|(idx, transport)| {
            let delay = if idx == 0 {
                Duration::ZERO
            } else {
                fallback_delay
            };
            (Arc::clone(transport), delay)
        })
        .collect()
}

fn build_cached_plan(
    candidates: &[Arc<dyn Transport>],
    cached_idx: usize,
    fallback_delay: Duration,
) -> Vec<(Arc<dyn Transport>, Duration)> {
    let mut plan = Vec::with_capacity(candidates.len());
    if let Some(cached) = candidates.get(cached_idx) {
        plan.push((Arc::clone(cached), Duration::ZERO));
    }
    for (idx, transport) in candidates.iter().enumerate() {
        if idx != cached_idx {
            plan.push((Arc::clone(transport), fallback_delay));
        }
    }
    plan
}

fn build_reprobe_plan(
    candidates: &[Arc<dyn Transport>],
    cached_idx: usize,
    reprobe_grace: Duration,
    fallback_delay: Duration,
) -> Vec<(Arc<dyn Transport>, Duration)> {
    let mut plan = Vec::with_capacity(candidates.len());
    if let Some(primary) = candidates.first() {
        plan.push((Arc::clone(primary), Duration::ZERO));
    }
    if let Some(cached) = candidates.get(cached_idx) {
        plan.push((Arc::clone(cached), reprobe_grace));
    }
    for (idx, transport) in candidates.iter().enumerate() {
        if idx != 0 && idx != cached_idx {
            plan.push((Arc::clone(transport), fallback_delay));
        }
    }
    plan
}

impl Transport for AutoTransport {
    fn kind(&self) -> TransportKind {
        self.inner
            .candidates
            .first()
            .map_or(TransportKind::Quic, |t| t.kind())
    }

    fn bind<'a>(
        &'a self,
        addr: BindAddr,
        profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Box<dyn Endpoint>>> {
        Box::pin(async move {
            match addr {
                BindAddr::Unix(_) => self.bind_unix(addr, profile).await,
                BindAddr::Socket(sock_addr) => {
                    let ep = bind_auto(&self.inner.candidates, sock_addr, profile).await?;
                    Ok(Box::new(ep) as Box<dyn Endpoint>)
                }
                BindAddr::Sim(_) => Err(NexarError::Unsupported {
                    feature: "sim bind on AutoTransport",
                }),
            }
        })
    }

    fn dial<'a>(
        &'a self,
        target: DialTarget,
        profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Arc<dyn Connection>>> {
        Box::pin(async move { self.dial_inner(target, profile).await })
    }
}
