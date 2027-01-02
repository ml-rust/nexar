//! Pure-Rust PQ-hybrid TLS 1.3, QUIC crypto, identity rotation, and live revocation.

pub mod config;
pub mod identity;
pub mod policy_resolver;
pub mod quic;
pub mod revocation;
pub mod verifier;

pub use config::{ALPN_NEXAR_H2, ALPN_NEXAR_QUIC, ALPN_NEXAR_TCP, TlsConfig};
pub use identity::{
    TlsIdentity, current_unix_secs, extract_peer_claims_from_chain,
    extract_peer_claims_from_chain_with_limits, extract_peer_claims_quinn,
    extract_peer_claims_quinn_with_limits, extract_peer_claims_rustls,
    extract_peer_claims_rustls_with_limits,
};
pub use policy_resolver::PolicyBoundResolver;
pub use quic::{
    build_quic_endpoint_config, build_quinn_client_config, build_quinn_server_config,
    extract_quic_posture,
};
pub use revocation::{RevocationHub, RevocationNotice};
pub use verifier::{RevokingClientCertVerifier, RevokingServerCertVerifier};
