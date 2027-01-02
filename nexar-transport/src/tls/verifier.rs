//! Handshake-time TLS certificate verifiers enforcing live [`RevocationHub`] checks.

use std::fmt;
use std::sync::Arc;

use cyphr_core::ResourceLimits;
use cyphr_tls::{CyphrClientCertVerifier, CyphrServerCertVerifier};
use nexar_core::NexarError;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::{CertificateError, DigitallySignedStruct, DistinguishedName, Error, SignatureScheme};
use rustls_pki_types::{CertificateDer, ServerName, UnixTime};

use crate::tls::revocation::RevocationHub;

/// Mandatory-mTLS client certificate verifier enforcing live CRL and `PeerId` revocation.
pub struct RevokingClientCertVerifier {
    inner: CyphrClientCertVerifier,
    revocation: Arc<RevocationHub>,
    limits: ResourceLimits,
}

impl fmt::Debug for RevokingClientCertVerifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RevokingClientCertVerifier")
            .field("inner", &self.inner)
            .field("revocation", &self.revocation)
            .finish()
    }
}

impl RevokingClientCertVerifier {
    /// Wraps `inner` with live handshake-time checks against `revocation`.
    #[must_use]
    pub fn new(inner: CyphrClientCertVerifier, revocation: Arc<RevocationHub>) -> Self {
        Self {
            inner,
            revocation,
            limits: ResourceLimits::default(),
        }
    }

    /// Overrides the [`ResourceLimits`] used when parsing certificates for revocation checks.
    #[must_use]
    pub const fn with_limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = limits;
        self
    }
}

impl ClientCertVerifier for RevokingClientCertVerifier {
    fn client_auth_mandatory(&self) -> bool {
        true
    }

    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        self.inner.root_hint_subjects()
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        now: UnixTime,
    ) -> core::result::Result<ClientCertVerified, Error> {
        let verified = self
            .inner
            .verify_client_cert(end_entity, intermediates, now)?;
        check_chain_revocation(end_entity, intermediates, &self.revocation, &self.limits)?;
        Ok(verified)
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> core::result::Result<HandshakeSignatureValid, Error> {
        self.inner.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> core::result::Result<HandshakeSignatureValid, Error> {
        self.inner.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.inner.supported_verify_schemes()
    }
}

/// Server certificate verifier enforcing live CRL and `PeerId` revocation during handshake.
pub struct RevokingServerCertVerifier {
    inner: CyphrServerCertVerifier,
    revocation: Arc<RevocationHub>,
    limits: ResourceLimits,
}

impl fmt::Debug for RevokingServerCertVerifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RevokingServerCertVerifier")
            .field("inner", &self.inner)
            .field("revocation", &self.revocation)
            .finish()
    }
}

impl RevokingServerCertVerifier {
    /// Wraps `inner` with live handshake-time checks against `revocation`.
    #[must_use]
    pub fn new(inner: CyphrServerCertVerifier, revocation: Arc<RevocationHub>) -> Self {
        Self {
            inner,
            revocation,
            limits: ResourceLimits::default(),
        }
    }

    /// Overrides the [`ResourceLimits`] used when parsing certificates for revocation checks.
    #[must_use]
    pub const fn with_limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = limits;
        self
    }
}

impl ServerCertVerifier for RevokingServerCertVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        server_name: &ServerName<'_>,
        ocsp_response: &[u8],
        now: UnixTime,
    ) -> core::result::Result<ServerCertVerified, Error> {
        let verified = self.inner.verify_server_cert(
            end_entity,
            intermediates,
            server_name,
            ocsp_response,
            now,
        )?;
        check_chain_revocation(end_entity, intermediates, &self.revocation, &self.limits)?;
        Ok(verified)
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> core::result::Result<HandshakeSignatureValid, Error> {
        self.inner.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> core::result::Result<HandshakeSignatureValid, Error> {
        self.inner.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.inner.supported_verify_schemes()
    }
}

fn check_chain_revocation(
    end_entity: &CertificateDer<'_>,
    intermediates: &[CertificateDer<'_>],
    revocation: &RevocationHub,
    limits: &ResourceLimits,
) -> core::result::Result<(), Error> {
    let mut chain = Vec::with_capacity(intermediates.len().saturating_add(1));
    chain.push(CertificateDer::from(end_entity.as_ref()));
    chain.extend(
        intermediates
            .iter()
            .map(|cert| CertificateDer::from(cert.as_ref())),
    );
    revocation
        .check_chain_revocation_der(&chain, limits)
        .map_err(|err| match err {
            NexarError::PeerRevoked { .. } => Error::InvalidCertificate(CertificateError::Revoked),
            _ => Error::InvalidCertificate(CertificateError::BadEncoding),
        })
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    use std::time::Duration;

    use cyphr_core::OsCsprng;
    use cyphr_identity::{PeerId, PeerIdentityVerifier, TrustPolicy};
    use cyphr_keys::KeyAlgorithm;
    use cyphr_pki::{ClusterCa, LeafCertRequest};

    use super::*;

    #[test]
    fn verifiers_reject_live_revoked_peer_ids_and_malformed_der() {
        let now = 1_760_000_000i64;
        let unix = UnixTime::since_unix_epoch(Duration::from_secs(now as u64));
        let ca = ClusterCa::generate(
            "ver-ca",
            KeyAlgorithm::Ed25519,
            now - 60,
            now + 3600,
            &OsCsprng,
        )
        .unwrap();
        let req = LeafCertRequest::new("node.local", now - 60, now + 3600)
            .with_dns_san("node.local")
            .with_server_auth(true)
            .with_client_auth(true);
        let leaf = ca
            .issue_leaf(&req, KeyAlgorithm::Ed25519, &OsCsprng)
            .unwrap();
        let peer_id = PeerId::from_spki_sha256(leaf.cert.spki_sha256());
        let cert_der = CertificateDer::from(leaf.cert.der());
        let sn = ServerName::try_from("node.local").unwrap();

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

        let cv = RevokingClientCertVerifier::new(
            CyphrClientCertVerifier::new(Arc::clone(&pv), Vec::new()),
            Arc::clone(&hub),
        );
        let sv =
            RevokingServerCertVerifier::new(CyphrServerCertVerifier::new(pv), Arc::clone(&hub));

        assert!(cv.client_auth_mandatory());
        assert!(cv.verify_client_cert(&cert_der, &[], unix).is_ok());
        assert!(
            sv.verify_server_cert(&cert_der, &[], &sn, &[], unix)
                .is_ok()
        );

        let garbage = CertificateDer::from(b"not-a-cert".as_slice());
        assert!(cv.verify_client_cert(&garbage, &[], unix).is_err());
        assert!(
            sv.verify_server_cert(&garbage, &[], &sn, &[], unix)
                .is_err()
        );

        hub.revoke_peer(peer_id);
        assert!(matches!(
            cv.verify_client_cert(&cert_der, &[], unix),
            Err(Error::InvalidCertificate(CertificateError::Revoked))
        ));
        assert!(matches!(
            sv.verify_server_cert(&cert_der, &[], &sn, &[], unix),
            Err(Error::InvalidCertificate(CertificateError::Revoked))
        ));
    }
}
