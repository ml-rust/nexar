//! Encrypted QUIC and TLS transport layer for Nexar.

#![cfg_attr(not(all(feature = "ipc", unix)), forbid(unsafe_code))]
#![cfg_attr(all(feature = "ipc", unix), deny(unsafe_code))]

pub mod auto;
#[cfg(feature = "http-tunnel")]
pub mod h2;
#[cfg(feature = "ipc")]
pub mod ipc;
pub mod memory;
pub mod mux;
pub mod quic;
pub mod tcp;
pub mod tls;

pub use auto::{AutoEndpoint, AutoTransport, AutoTransportConfig};
#[cfg(feature = "http-tunnel")]
pub use h2::{Http2TunnelEndpoint, Http2TunnelTransport, HttpProxyConfig, ProxyAuth};
#[cfg(feature = "ipc")]
pub use ipc::{IpcEndpoint, IpcPeerCred, IpcPeerPolicy, IpcTransport};
#[cfg(all(feature = "ipc", unix))]
pub use ipc::{ShmBulkAccelerator, ShmRing, ShmRole};

pub use memory::{
    BudgetGuard, BufferPool, ByteBudget, PoolBuilder, PoolProfile, PooledBuf, PooledStats,
    ScopedBudget, ScopedBudgetGuard, TierConfig,
};
pub use mux::MuxConnection;
pub use quic::{QuicConnection, QuicEndpoint, QuicTransport};
pub use tcp::{TcpTlsEndpoint, TcpTlsTransport};
pub use tls::{
    ALPN_NEXAR_H2, ALPN_NEXAR_QUIC, ALPN_NEXAR_TCP, PolicyBoundResolver, RevocationHub,
    RevocationNotice, RevokingClientCertVerifier, RevokingServerCertVerifier, TlsConfig,
    TlsIdentity, build_quic_endpoint_config, build_quinn_client_config, build_quinn_server_config,
    current_unix_secs, extract_peer_claims_from_chain, extract_peer_claims_from_chain_with_limits,
    extract_peer_claims_quinn, extract_peer_claims_quinn_with_limits, extract_peer_claims_rustls,
    extract_peer_claims_rustls_with_limits, extract_quic_posture,
};
