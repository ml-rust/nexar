//! Encrypted QUIC and TLS transport layer for Nexar.

#![forbid(unsafe_code)]

pub mod tls;

pub use tls::{
    ALPN_NEXAR_H2, ALPN_NEXAR_QUIC, ALPN_NEXAR_TCP, PolicyBoundResolver, RevocationHub,
    RevocationNotice, RevokingClientCertVerifier, RevokingServerCertVerifier, TlsConfig,
    TlsIdentity, build_quic_endpoint_config, build_quinn_client_config, build_quinn_server_config,
    current_unix_secs, extract_peer_claims_from_chain, extract_peer_claims_from_chain_with_limits,
    extract_peer_claims_quinn, extract_peer_claims_rustls, extract_quic_posture,
};
