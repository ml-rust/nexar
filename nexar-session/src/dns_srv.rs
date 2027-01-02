//! Pure-Rust RFC 1035 / RFC 2782 DNS SRV endpoint resolver.

use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6};
use std::sync::Arc;
use std::time::Duration;

use nexar_core::{BoxFuture, NexarError, Result};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpStream, UdpSocket};
use tokio::time::Instant;

#[path = "dns_srv_wire.rs"]
mod wire;

use crate::backoff::{OsRandomSource, RandomSource};
use crate::resolver::{EndpointResolver, ResolvedEndpoint, SrvRecord, order_srv_records};

/// Default timeout for a single DNS SRV UDP or TCP query.
pub const DEFAULT_DNS_QUERY_TIMEOUT: Duration = Duration::from_secs(3);

const MAX_UDP_DNS_BYTES: usize = 4_096;
const MAX_TCP_DNS_BYTES: usize = 16_384;
const MAX_SAFE_TIMEOUT: Duration = Duration::from_secs(86_400 * 365);

/// Configuration for [`DnsSrvResolver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DnsSrvConfig {
    /// Fully qualified SRV domain name (for example `_nexar._tcp.cluster.local`).
    pub service_name: String,
    /// Ordered DNS nameservers; when empty, `nameserver` entries from `/etc/resolv.conf` are read.
    pub nameservers: Vec<SocketAddr>,
    /// Timeout applied across UDP (and TCP fallback) per nameserver attempt.
    pub query_timeout: Duration,
    /// Optional TLS server name override applied to glue-resolved `DialTarget::Socket` entries.
    pub tls_server_name: Option<String>,
}

impl DnsSrvConfig {
    /// Creates a new DNS SRV configuration using system `/etc/resolv.conf` nameservers.
    #[must_use]
    pub fn new(service_name: impl Into<String>) -> Self {
        Self {
            service_name: service_name.into(),
            nameservers: Vec::new(),
            query_timeout: DEFAULT_DNS_QUERY_TIMEOUT,
            tls_server_name: None,
        }
    }

    /// Sets explicit DNS nameserver addresses.
    #[must_use]
    pub fn with_nameservers(mut self, nameservers: Vec<SocketAddr>) -> Self {
        self.nameservers = nameservers;
        self
    }

    /// Sets the per-nameserver query timeout.
    #[must_use]
    pub const fn with_query_timeout(mut self, timeout: Duration) -> Self {
        self.query_timeout = timeout;
        self
    }

    /// Sets an explicit TLS server name for glue-resolved socket targets.
    #[must_use]
    pub fn with_tls_server_name(mut self, server_name: impl Into<String>) -> Self {
        self.tls_server_name = Some(server_name.into());
        self
    }

    /// Checks configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `service_name` is invalid or `query_timeout` is zero.
    pub fn validate(&self) -> Result<()> {
        if self.query_timeout.is_zero() {
            return Err(NexarError::InvalidConfig(
                "DNS query_timeout must be greater than zero".into(),
            ));
        }
        let _ = wire::normalize_query_name(&self.service_name)?;
        Ok(())
    }
}

/// Pure-Rust DNS SRV resolver supporting UDP, TCP fallback on truncation, and RFC 2782 ordering.
pub struct DnsSrvResolver {
    config: DnsSrvConfig,
    rng: Arc<dyn RandomSource>,
}

impl DnsSrvResolver {
    /// Creates a new DNS SRV resolver after validating `config`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `config` fails validation.
    pub fn new(config: DnsSrvConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            rng: Arc::new(OsRandomSource),
        })
    }

    /// Replaces the randomness source used for DNS transaction IDs and RFC 2782 weighting.
    #[must_use]
    pub fn with_rng(mut self, rng: Arc<dyn RandomSource>) -> Self {
        self.rng = rng;
        self
    }

    async fn resolve_inner(&self) -> Result<Vec<ResolvedEndpoint>> {
        let nameservers = if self.config.nameservers.is_empty() {
            load_system_nameservers().await?
        } else {
            self.config.nameservers.clone()
        };
        if nameservers.is_empty() {
            return Err(NexarError::ConnectionFailed {
                target: self.config.service_name.clone(),
                message: "no DNS nameservers configured".into(),
            });
        }

        let timeout = self.config.query_timeout.min(MAX_SAFE_TIMEOUT);
        let mut last_err = None;

        for ns in nameservers {
            let txid = (self.rng.next_u64() & 0xFFFF) as u16;
            let query = wire::encode_srv_query(&self.config.service_name, txid)?;
            match query_nameserver(ns, &query, txid, timeout, &self.config).await {
                Ok(records) if !records.is_empty() => {
                    return Ok(order_srv_records(&records, self.rng.as_ref()));
                }
                Ok(_) => {
                    last_err = Some(NexarError::ConnectionFailed {
                        target: self.config.service_name.clone(),
                        message: format!("DNS nameserver {ns} returned no SRV records"),
                    });
                }
                Err(err) => {
                    last_err = Some(err);
                }
            }
        }

        Err(last_err.unwrap_or_else(|| NexarError::ConnectionFailed {
            target: self.config.service_name.clone(),
            message: "DNS SRV resolution produced no endpoints".into(),
        }))
    }
}

impl EndpointResolver for DnsSrvResolver {
    fn resolve(&self) -> BoxFuture<'_, Result<Vec<ResolvedEndpoint>>> {
        Box::pin(self.resolve_inner())
    }
}

async fn query_nameserver(
    ns: SocketAddr,
    query: &[u8],
    txid: u16,
    timeout: Duration,
    config: &DnsSrvConfig,
) -> Result<Vec<SrvRecord>> {
    let deadline = Instant::now()
        .checked_add(timeout)
        .unwrap_or_else(|| Instant::now() + MAX_SAFE_TIMEOUT);
    let (records, truncated) =
        query_udp_matching(ns, query, txid, deadline, timeout, config).await?;
    if !truncated {
        return Ok(records);
    }

    let tcp_pkt = query_tcp(ns, query, deadline, timeout, &config.service_name).await?;
    let (tcp_records, still_truncated) = wire::parse_srv_response(
        &tcp_pkt,
        txid,
        &config.service_name,
        config.tls_server_name.as_deref(),
        &config.service_name,
    )?;
    if still_truncated {
        return Err(NexarError::ConnectionFailed {
            target: config.service_name.clone(),
            message: format!("DNS TCP response from {ns} remained truncated"),
        });
    }
    Ok(tcp_records)
}

async fn query_udp_matching(
    ns: SocketAddr,
    query: &[u8],
    txid: u16,
    deadline: Instant,
    timeout: Duration,
    config: &DnsSrvConfig,
) -> Result<(Vec<SrvRecord>, bool)> {
    let bind_addr = match ns {
        SocketAddr::V4(_) => SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0)),
        SocketAddr::V6(_) => SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::UNSPECIFIED, 0, 0, 0)),
    };
    let socket = UdpSocket::bind(bind_addr).await?;
    socket.connect(ns).await?;
    socket
        .send(query)
        .await
        .map_err(|err| NexarError::ConnectionFailed {
            target: config.service_name.clone(),
            message: format!("DNS UDP send to {ns} failed: {err}"),
        })?;

    let mut recv_buf = vec![0u8; MAX_UDP_DNS_BYTES];
    loop {
        let n = tokio::time::timeout_at(deadline, socket.recv(&mut recv_buf))
            .await
            .map_err(|_| NexarError::Timeout {
                stage: "dns_srv_udp",
                timeout_ms: timeout.as_millis() as u64,
            })?
            .map_err(|err| NexarError::ConnectionFailed {
                target: config.service_name.clone(),
                message: format!("DNS UDP recv from {ns} failed: {err}"),
            })?;

        let Some(packet) = recv_buf.get(..n) else {
            continue;
        };
        if let Ok(hdr) = wire::parse_header(packet)
            && hdr.txid != txid
        {
            continue;
        }
        return wire::parse_srv_response(
            packet,
            txid,
            &config.service_name,
            config.tls_server_name.as_deref(),
            &config.service_name,
        );
    }
}

async fn query_tcp(
    ns: SocketAddr,
    query: &[u8],
    deadline: Instant,
    timeout: Duration,
    target_label: &str,
) -> Result<Vec<u8>> {
    let query_len = u16::try_from(query.len()).map_err(|_| {
        NexarError::InvalidConfig("DNS query exceeds 16-bit TCP length prefix".into())
    })?;

    tokio::time::timeout_at(deadline, async {
        let mut stream = TcpStream::connect(ns).await?;
        stream.write_all(&query_len.to_be_bytes()).await?;
        stream.write_all(query).await?;
        let mut len_buf = [0u8; 2];
        stream.read_exact(&mut len_buf).await?;
        let resp_len = usize::from(u16::from_be_bytes(len_buf));
        if resp_len == 0 || resp_len > MAX_TCP_DNS_BYTES {
            return Err(NexarError::DecodeFailed(format!(
                "DNS TCP response length {resp_len} out of range 1..={MAX_TCP_DNS_BYTES}"
            )));
        }
        let mut body = vec![0u8; resp_len];
        stream.read_exact(&mut body).await?;
        Ok(body)
    })
    .await
    .map_err(|_| NexarError::Timeout {
        stage: "dns_srv_tcp",
        timeout_ms: timeout.as_millis() as u64,
    })?
    .map_err(|err: NexarError| NexarError::ConnectionFailed {
        target: target_label.into(),
        message: format!("DNS TCP query to {ns} failed: {err}"),
    })
}

async fn load_system_nameservers() -> Result<Vec<SocketAddr>> {
    let text = tokio::fs::read_to_string("/etc/resolv.conf").await?;
    Ok(wire::parse_resolv_conf(&text))
}
