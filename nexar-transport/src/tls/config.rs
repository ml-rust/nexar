//! Policy-scoped TLS 1.3 mTLS configuration builders for TCP and QUIC transports.

use std::fmt;
use std::sync::Arc;

use cyphr_core::{CryptoPolicy, CyphrError, ResourceLimits, TlsVersion};
use cyphr_identity::PeerIdentityVerifier;
use cyphr_tls::{CyphrClientCertVerifier, CyphrServerCertVerifier, provider_for_policy};
use nexar_core::{NexarError, Result};
use rustls::client::Resumption;
use rustls::server::{NoServerSessionStorage, ServerSessionMemoryCache};
use rustls::{ClientConfig, ServerConfig, version};
use tokio_rustls::{TlsAcceptor, TlsConnector};

use crate::tls::identity::TlsIdentity;
use crate::tls::policy_resolver::PolicyBoundResolver;
use crate::tls::revocation::RevocationHub;
use crate::tls::verifier::{RevokingClientCertVerifier, RevokingServerCertVerifier};

/// ALPN identifier for Nexar QUIC connections.
pub const ALPN_NEXAR_QUIC: &[u8] = b"nexar/2";

/// ALPN identifier for Nexar TLS-over-TCP connections.
pub const ALPN_NEXAR_TCP: &[u8] = b"nexar-tcp/2";

/// ALPN identifier for HTTP/2 connections.
pub const ALPN_NEXAR_H2: &[u8] = b"h2";

const ISOLATED_SESSION_CACHE_SIZE: usize = 64;

/// Clonable builder producing policy-scoped TLS 1.3 mTLS configs with live revocation checks.
#[derive(Clone)]
pub struct TlsConfig {
    policy: CryptoPolicy,
    identity: Arc<TlsIdentity>,
    verifier: Arc<PeerIdentityVerifier>,
    revocation: Arc<RevocationHub>,
    alpn_protocols: Vec<Vec<u8>>,
    root_hint_subjects: Vec<Vec<u8>>,
    disable_resumption: bool,
    limits: ResourceLimits,
}

impl fmt::Debug for TlsConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TlsConfig")
            .field("policy_profile", &self.policy.profile())
            .field("identity", &self.identity)
            .field("revocation", &self.revocation)
            .field("alpn_count", &self.alpn_protocols.len())
            .field("root_hint_count", &self.root_hint_subjects.len())
            .field("disable_resumption", &self.disable_resumption)
            .finish()
    }
}

impl TlsConfig {
    /// Creates a [`TlsConfig`] defaulting to `CryptoPolicy::hybrid_preferred()` with resumption disabled.
    #[must_use]
    pub fn new(
        identity: Arc<TlsIdentity>,
        verifier: Arc<PeerIdentityVerifier>,
        revocation: Arc<RevocationHub>,
    ) -> Self {
        Self {
            policy: CryptoPolicy::hybrid_preferred(),
            identity,
            verifier,
            revocation,
            alpn_protocols: Vec::new(),
            root_hint_subjects: Vec::new(),
            disable_resumption: true,
            limits: ResourceLimits::default(),
        }
    }

    /// Sets the runtime [`CryptoPolicy`].
    #[must_use]
    pub fn with_policy(mut self, policy: CryptoPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Sets ordered ALPN protocol identifiers.
    #[must_use]
    pub fn with_alpn_protocols(mut self, protocols: Vec<Vec<u8>>) -> Self {
        self.alpn_protocols = protocols;
        self
    }

    /// Sets DER-encoded issuer DN hints advertised to clients during mTLS.
    #[must_use]
    pub fn with_root_hint_subjects(mut self, subjects: Vec<Vec<u8>>) -> Self {
        self.root_hint_subjects = subjects;
        self
    }

    /// Controls whether session resumption and TLS 1.3 tickets are disabled.
    ///
    /// **Warning:** Setting `false` enables TLS 1.3 session resumption (in-memory cache and
    /// stateless tickets) and 0-RTT early data (`max_early_data_size = u32::MAX` and
    /// `enable_early_data = true`). Resumed sessions bypass per-handshake
    /// `RevokingClientCertVerifier` and `RevokingServerCertVerifier` CRL and `PeerId` checks until
    /// cached sessions or tickets expire. 0-RTT early data is vulnerable to replay attacks for
    /// non-idempotent requests. Keep `true` (the default) whenever immediate revocation or replay
    /// protection is required.
    #[must_use]
    pub const fn with_resumption_disabled(mut self, disabled: bool) -> Self {
        self.disable_resumption = disabled;
        self
    }

    /// Sets the [`ResourceLimits`] enforced when parsing certificates for live revocation checks.
    #[must_use]
    pub const fn with_limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Returns the configured [`CryptoPolicy`].
    #[must_use]
    pub const fn policy(&self) -> &CryptoPolicy {
        &self.policy
    }

    /// Returns the configured [`TlsIdentity`].
    #[must_use]
    pub const fn identity(&self) -> &Arc<TlsIdentity> {
        &self.identity
    }

    /// Returns the configured [`PeerIdentityVerifier`].
    #[must_use]
    pub const fn verifier(&self) -> &Arc<PeerIdentityVerifier> {
        &self.verifier
    }

    /// Returns the configured [`RevocationHub`].
    #[must_use]
    pub const fn revocation(&self) -> &Arc<RevocationHub> {
        &self.revocation
    }

    /// Returns configured ALPN protocol identifiers.
    #[must_use]
    pub fn alpn_protocols(&self) -> &[Vec<u8>] {
        &self.alpn_protocols
    }

    /// Returns configured client-auth root hint subjects.
    #[must_use]
    pub fn root_hint_subjects(&self) -> &[Vec<u8>] {
        &self.root_hint_subjects
    }

    /// Returns `true` when session resumption is disabled.
    #[must_use]
    pub const fn disable_resumption(&self) -> bool {
        self.disable_resumption
    }

    /// Returns the configured [`ResourceLimits`].
    #[must_use]
    pub const fn limits(&self) -> &ResourceLimits {
        &self.limits
    }

    /// Builds a mandatory-mTLS [`ServerConfig`] enforcing `self.policy` and live revocations.
    ///
    /// # Errors
    /// Returns [`NexarError::Crypto`] if `self.policy` rejects TLS 1.3 or required suites, or
    /// [`NexarError::Tls`] if `rustls` rejects the config.
    pub fn build_server_config(&self) -> Result<Arc<ServerConfig>> {
        let provider = provider_for_policy(&self.policy)?;
        check_tls13_policy(&self.policy)?;
        let inner_verifier = CyphrClientCertVerifier::new_with_policy(
            Arc::clone(&self.verifier),
            self.root_hint_subjects.clone(),
            self.policy.clone(),
        );
        let verifier = Arc::new(
            RevokingClientCertVerifier::new(inner_verifier, Arc::clone(&self.revocation))
                .with_limits(self.limits),
        );
        let resolver = Arc::new(PolicyBoundResolver::new(
            self.identity.provider(),
            self.policy.clone(),
            self.limits,
        ));
        let mut config = ServerConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&version::TLS13])
            .map_err(|err| NexarError::Tls(format!("failed to set TLS server versions: {err}")))?
            .with_client_cert_verifier(verifier)
            .with_cert_resolver(resolver);
        config.alpn_protocols = self.alpn_protocols.clone();
        if self.disable_resumption {
            config.session_storage = Arc::new(NoServerSessionStorage {});
            config.send_tls13_tickets = 0;
        } else {
            config.session_storage = ServerSessionMemoryCache::new(ISOLATED_SESSION_CACHE_SIZE);
            config.max_early_data_size = u32::MAX;
        }
        Ok(Arc::new(config))
    }

    /// Builds an mTLS [`ClientConfig`] enforcing `self.policy` and live revocations.
    ///
    /// # Errors
    /// Returns [`NexarError::Crypto`] if `self.policy` rejects TLS 1.3 or required suites, or
    /// [`NexarError::Tls`] if `rustls` rejects the config.
    pub fn build_client_config(&self) -> Result<Arc<ClientConfig>> {
        let provider = provider_for_policy(&self.policy)?;
        check_tls13_policy(&self.policy)?;
        let inner_verifier = CyphrServerCertVerifier::new_with_policy(
            Arc::clone(&self.verifier),
            self.policy.clone(),
        );
        let verifier = Arc::new(
            RevokingServerCertVerifier::new(inner_verifier, Arc::clone(&self.revocation))
                .with_limits(self.limits),
        );
        let resolver = Arc::new(PolicyBoundResolver::new(
            self.identity.provider(),
            self.policy.clone(),
            self.limits,
        ));
        let mut config = ClientConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&version::TLS13])
            .map_err(|err| NexarError::Tls(format!("failed to set TLS client versions: {err}")))?
            .dangerous()
            .with_custom_certificate_verifier(verifier)
            .with_client_cert_resolver(resolver);
        config.alpn_protocols = self.alpn_protocols.clone();
        if self.disable_resumption {
            config.resumption = Resumption::disabled();
        } else {
            config.resumption = Resumption::in_memory_sessions(ISOLATED_SESSION_CACHE_SIZE);
            config.enable_early_data = true;
        }
        Ok(Arc::new(config))
    }

    /// Builds a `tokio-rustls` [`TlsAcceptor`] for TLS-over-TCP listeners.
    ///
    /// # Errors
    /// Returns any error from [`Self::build_server_config`].
    pub fn build_tcp_acceptor(&self) -> Result<TlsAcceptor> {
        Ok(TlsAcceptor::from(self.build_server_config()?))
    }

    /// Builds a `tokio-rustls` [`TlsConnector`] for TLS-over-TCP dialers.
    ///
    /// # Errors
    /// Returns any error from [`Self::build_client_config`].
    pub fn build_tcp_connector(&self) -> Result<TlsConnector> {
        Ok(TlsConnector::from(self.build_client_config()?))
    }
}

fn check_tls13_policy(policy: &CryptoPolicy) -> Result<()> {
    let Err(tls13_err) = policy.check_tls_version(TlsVersion::Tls13) else {
        return Ok(());
    };
    if policy.check_tls_version(TlsVersion::Tls12).is_ok() {
        return Err(NexarError::from(CyphrError::Unsupported {
            feature: "tls12",
        }));
    }
    Err(NexarError::from(tls13_err))
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    use cyphr_core::OsCsprng;
    use cyphr_identity::TrustPolicy;
    use cyphr_keys::KeyAlgorithm;
    use cyphr_pki::{ClusterCa, LeafCertRequest};

    use super::*;

    #[test]
    fn defaults_and_policy_validation() {
        let now = 1_760_000_000i64;
        let ca = ClusterCa::generate(
            "cfg-ca",
            KeyAlgorithm::Ed25519,
            now - 60,
            now + 3600,
            &OsCsprng,
        )
        .unwrap();
        let req = LeafCertRequest::new("cfg.local", now - 60, now + 3600)
            .with_dns_san("cfg.local")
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

        let cfg = TlsConfig::new(id, pv, hub).with_alpn_protocols(vec![ALPN_NEXAR_TCP.to_vec()]);
        assert!(cfg.disable_resumption());
        assert_eq!(cfg.alpn_protocols(), &[ALPN_NEXAR_TCP.to_vec()]);

        let srv = cfg.build_server_config().unwrap();
        assert_eq!(srv.send_tls13_tickets, 0);
        assert_eq!(srv.alpn_protocols, vec![ALPN_NEXAR_TCP.to_vec()]);
        assert!(cfg.build_client_config().is_ok());
        assert!(cfg.build_tcp_acceptor().is_ok());
        assert!(cfg.build_tcp_connector().is_ok());

        let pq_auth = cfg.clone().with_policy(CryptoPolicy::post_quantum_auth());
        assert!(pq_auth.build_server_config().is_err());
        assert!(pq_auth.build_client_config().is_err());
    }
}
