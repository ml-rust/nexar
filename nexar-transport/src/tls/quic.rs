//! Pure-Rust QUIC crypto config builders and handshake posture extraction.

use cyphr_core::{CryptoPolicy, EntropySource};
use cyphr_quic::{
    CyphrHandshakeData, quic_endpoint_config_with_policy, quinn_client_config_with_policy,
    quinn_server_config_with_policy,
};
use nexar_core::{NexarError, Result};

use crate::tls::config::TlsConfig;

/// Builds a `quinn::ServerConfig` backed by `cyphr-quic` and `tls`.
///
/// # Errors
/// Returns [`NexarError::InvalidConfig`] if `tls.alpn_protocols()` is empty, or policy/TLS/entropy
/// errors if building the underlying configs fails.
pub fn build_quinn_server_config(
    tls: &TlsConfig,
    rng: &dyn EntropySource,
) -> Result<quinn::ServerConfig> {
    if tls.alpn_protocols().is_empty() {
        return Err(NexarError::InvalidConfig(
            "QUIC server TLS config requires at least one ALPN protocol".into(),
        ));
    }
    let server_tls = tls.build_server_config()?;
    quinn_server_config_with_policy(server_tls, tls.policy(), rng).map_err(NexarError::from)
}

/// Builds a `quinn::ClientConfig` backed by `cyphr-quic` and `tls`.
///
/// # Errors
/// Returns [`NexarError::InvalidConfig`] if `tls.alpn_protocols()` is empty, or policy/TLS errors
/// if building the underlying configs fails.
pub fn build_quinn_client_config(tls: &TlsConfig) -> Result<quinn::ClientConfig> {
    if tls.alpn_protocols().is_empty() {
        return Err(NexarError::InvalidConfig(
            "QUIC client TLS config requires at least one ALPN protocol".into(),
        ));
    }
    let client_tls = tls.build_client_config()?;
    quinn_client_config_with_policy(client_tls, tls.policy()).map_err(NexarError::from)
}

/// Builds a `quinn_proto::EndpointConfig` enforcing `policy` with a pure-Rust reset HMAC key.
///
/// # Errors
/// Returns [`NexarError::Crypto`] if `policy` forbids QUIC primitives or `rng` fails.
pub fn build_quic_endpoint_config(
    policy: &CryptoPolicy,
    rng: &dyn EntropySource,
) -> Result<quinn_proto::EndpointConfig> {
    quic_endpoint_config_with_policy(policy, rng).map_err(NexarError::from)
}

/// Extracts the negotiated [`CyphrHandshakeData`] from an established `quinn` connection.
#[must_use]
pub fn extract_quic_posture(conn: &quinn::Connection) -> Option<CyphrHandshakeData> {
    conn.handshake_data()?
        .downcast::<CyphrHandshakeData>()
        .ok()
        .map(|data| *data)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    use std::sync::Arc;

    use cyphr_core::{OsCsprng, ResourceLimits};
    use cyphr_identity::{PeerIdentityVerifier, TrustPolicy};
    use cyphr_keys::KeyAlgorithm;
    use cyphr_pki::{ClusterCa, LeafCertRequest};

    use crate::tls::config::ALPN_NEXAR_QUIC;
    use crate::tls::identity::TlsIdentity;
    use crate::tls::revocation::RevocationHub;

    use super::*;

    #[test]
    fn quic_builders_require_alpn_and_succeed_with_hybrid_policy() {
        let now = 1_760_000_000i64;
        let ca = ClusterCa::generate(
            "q-ca",
            KeyAlgorithm::Ed25519,
            now - 60,
            now + 3600,
            &OsCsprng,
        )
        .unwrap();
        let req = LeafCertRequest::new("q.local", now - 60, now + 3600)
            .with_dns_san("q.local")
            .with_server_auth(true)
            .with_client_auth(true);
        let leaf = ca
            .issue_leaf(&req, KeyAlgorithm::Ed25519, &OsCsprng)
            .unwrap();
        let id = Arc::new(
            TlsIdentity::from_pkcs8(
                vec![leaf.cert.der().to_vec()],
                leaf.key_pkcs8_der.as_ref().unwrap(),
            )
            .unwrap(),
        );
        let pv = Arc::new(
            PeerIdentityVerifier::new(
                TrustPolicy::PrivateCa {
                    anchors: vec![ca.trust_anchor()],
                },
                ResourceLimits::default(),
            )
            .unwrap(),
        );
        let hub = Arc::new(RevocationHub::empty());

        let no_alpn = TlsConfig::new(id, pv, hub);
        assert!(matches!(
            build_quinn_server_config(&no_alpn, &OsCsprng),
            Err(NexarError::InvalidConfig(_))
        ));
        assert!(matches!(
            build_quinn_client_config(&no_alpn),
            Err(NexarError::InvalidConfig(_))
        ));

        let with_alpn = no_alpn.with_alpn_protocols(vec![ALPN_NEXAR_QUIC.to_vec()]);
        assert!(build_quinn_server_config(&with_alpn, &OsCsprng).is_ok());
        assert!(build_quinn_client_config(&with_alpn).is_ok());
        assert!(build_quic_endpoint_config(&CryptoPolicy::hybrid_preferred(), &OsCsprng).is_ok());
    }
}
