//! Hot-reloadable TLS identities and peer claims extraction.

use std::fmt;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use cyphr_core::{CryptoPolicy, ResourceLimits, SecretBytes};
use cyphr_identity::PeerIdentityVerifier;
use cyphr_keys::Signer;
use cyphr_pki::VerificationPurpose;
use cyphr_tls::{IdentityProvider, certified_key_from_pkcs8};
use nexar_core::{NexarError, PeerClaims, Result};
use rustls::ConnectionCommon;
use rustls_pki_types::CertificateDer;

use crate::tls::policy_resolver::validate_certified_key;
use crate::tls::revocation::RevocationHub;

/// Lock-free hot-reloadable TLS certificate chain and signing key handle.
#[derive(Clone)]
pub struct TlsIdentity {
    provider: Arc<IdentityProvider>,
}

impl fmt::Debug for TlsIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TlsIdentity")
            .field("generation", &self.generation())
            .finish()
    }
}

impl TlsIdentity {
    /// Creates a [`TlsIdentity`] from a DER certificate chain and zeroized PKCS#8 private key.
    ///
    /// # Errors
    /// Returns [`NexarError::Crypto`] if the chain is empty or the PKCS#8 key fails to load.
    pub fn from_pkcs8(cert_chain_der: Vec<Vec<u8>>, pkcs8_der: &SecretBytes) -> Result<Self> {
        let provider = IdentityProvider::from_pkcs8(cert_chain_der, pkcs8_der)?;
        Ok(Self {
            provider: Arc::new(provider),
        })
    }

    /// Creates a [`TlsIdentity`] from a DER certificate chain and managed [`Signer`].
    ///
    /// # Errors
    /// Returns [`NexarError::Crypto`] if the chain is empty or signing key setup fails.
    pub fn from_signer(cert_chain_der: Vec<Vec<u8>>, signer: Arc<dyn Signer>) -> Result<Self> {
        let provider = IdentityProvider::from_signer(cert_chain_der, signer)?;
        Ok(Self {
            provider: Arc::new(provider),
        })
    }

    /// Atomically rotates the active leaf certificate and PKCS#8 private key.
    ///
    /// Returns the new monotonic identity generation. Existing connections stay active.
    ///
    /// # Errors
    /// Returns [`NexarError::Crypto`] if the replacement fails to load; the previous identity stays active.
    pub fn rotate_pkcs8(
        &self,
        cert_chain_der: Vec<Vec<u8>>,
        pkcs8_der: &SecretBytes,
    ) -> Result<u64> {
        let next = certified_key_from_pkcs8(cert_chain_der, pkcs8_der)?;
        let generation = self.provider.reload(next);
        tracing::debug!(generation, "rotated TLS identity from PKCS#8 key");
        Ok(generation)
    }

    /// Atomically rotates the active leaf certificate and managed [`Signer`].
    ///
    /// Returns the new monotonic identity generation. Existing connections stay active.
    ///
    /// # Errors
    /// Returns [`NexarError::Crypto`] if the replacement fails to load; the previous identity stays active.
    pub fn rotate_signer(
        &self,
        cert_chain_der: Vec<Vec<u8>>,
        signer: Arc<dyn Signer>,
    ) -> Result<u64> {
        let generation = self.provider.reload_from_signer(cert_chain_der, signer)?;
        tracing::debug!(generation, "rotated TLS identity from signer");
        Ok(generation)
    }

    /// Validates the currently active certificate chain and leaf key against `policy` and `limits`.
    ///
    /// # Errors
    /// Returns [`NexarError::Tls`] if the chain is empty or malformed, or [`NexarError::Crypto`] if
    /// it exceeds `limits` or violates `policy`.
    pub fn validate_against_policy(
        &self,
        policy: &CryptoPolicy,
        limits: &ResourceLimits,
    ) -> Result<()> {
        let current = self.provider.current();
        validate_certified_key(&current, policy, limits)
    }

    /// Returns the monotonic generation counter starting at `1`.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.provider.generation()
    }

    /// Returns a cloned handle to the underlying [`IdentityProvider`].
    #[must_use]
    pub fn provider(&self) -> Arc<IdentityProvider> {
        Arc::clone(&self.provider)
    }
}

/// Verifies a DER certificate chain using default [`ResourceLimits`] and returns [`PeerClaims`].
///
/// # Errors
/// Returns [`NexarError::AuthFailed`] if `certs` is empty, [`NexarError::PeerRevoked`] if any
/// certificate in the chain is revoked, [`NexarError::Tls`] on malformed DER, or
/// [`NexarError::Crypto`] if chain verification fails.
pub fn extract_peer_claims_from_chain(
    certs: &[CertificateDer<'_>],
    verifier: &PeerIdentityVerifier,
    revocation: &RevocationHub,
    purpose: VerificationPurpose<'_>,
    now_unix: i64,
) -> Result<PeerClaims> {
    extract_peer_claims_from_chain_with_limits(
        certs,
        verifier,
        revocation,
        purpose,
        now_unix,
        &ResourceLimits::default(),
    )
}

/// Verifies a DER certificate chain enforcing custom `limits` and returns [`PeerClaims`].
///
/// # Errors
/// Returns [`NexarError::AuthFailed`] if `certs` is empty, [`NexarError::PeerRevoked`] if any
/// certificate in the chain is revoked, [`NexarError::Tls`] on malformed DER, or
/// [`NexarError::Crypto`] if limit or chain verification fails.
pub fn extract_peer_claims_from_chain_with_limits(
    certs: &[CertificateDer<'_>],
    verifier: &PeerIdentityVerifier,
    revocation: &RevocationHub,
    purpose: VerificationPurpose<'_>,
    now_unix: i64,
    limits: &ResourceLimits,
) -> Result<PeerClaims> {
    let (end_entity, intermediates) = certs
        .split_first()
        .ok_or_else(|| NexarError::AuthFailed("peer presented empty certificate chain".into()))?;
    let inter_slices: Vec<&[u8]> = intermediates.iter().map(AsRef::as_ref).collect();
    let identity = verifier.verify_peer(end_entity.as_ref(), &inter_slices, purpose, now_unix)?;
    revocation.check_chain_revocation_der(certs, limits)?;
    let cert_chain_der = certs
        .iter()
        .map(|cert| Bytes::copy_from_slice(cert.as_ref()))
        .collect();
    Ok(PeerClaims::from(&identity).with_cert_chain_der(cert_chain_der))
}

/// Extracts verified [`PeerClaims`] from an established `rustls` connection.
///
/// # Errors
/// Returns [`NexarError::AuthFailed`] if no peer certificate chain is available, or any error
/// from [`extract_peer_claims_from_chain`].
pub fn extract_peer_claims_rustls<D>(
    conn: &ConnectionCommon<D>,
    verifier: &PeerIdentityVerifier,
    revocation: &RevocationHub,
    purpose: VerificationPurpose<'_>,
    now_unix: i64,
) -> Result<PeerClaims> {
    extract_peer_claims_rustls_with_limits(
        conn,
        verifier,
        revocation,
        purpose,
        now_unix,
        &ResourceLimits::default(),
    )
}

/// Extracts verified [`PeerClaims`] from an established `rustls` connection using custom `limits`.
///
/// # Errors
/// Returns [`NexarError::AuthFailed`] if no peer certificate chain is available, or any error
/// from [`extract_peer_claims_from_chain_with_limits`].
pub fn extract_peer_claims_rustls_with_limits<D>(
    conn: &ConnectionCommon<D>,
    verifier: &PeerIdentityVerifier,
    revocation: &RevocationHub,
    purpose: VerificationPurpose<'_>,
    now_unix: i64,
    limits: &ResourceLimits,
) -> Result<PeerClaims> {
    let certs = conn.peer_certificates().ok_or_else(|| {
        NexarError::AuthFailed("no peer certificates available on TLS connection".into())
    })?;
    extract_peer_claims_from_chain_with_limits(
        certs, verifier, revocation, purpose, now_unix, limits,
    )
}

/// Extracts verified [`PeerClaims`] from an established `quinn` connection.
///
/// # Errors
/// Returns [`NexarError::AuthFailed`] if no certificate identity is present or has an unexpected
/// type, or any error from [`extract_peer_claims_from_chain`].
pub fn extract_peer_claims_quinn(
    conn: &quinn::Connection,
    verifier: &PeerIdentityVerifier,
    revocation: &RevocationHub,
    purpose: VerificationPurpose<'_>,
    now_unix: i64,
) -> Result<PeerClaims> {
    extract_peer_claims_quinn_with_limits(
        conn,
        verifier,
        revocation,
        purpose,
        now_unix,
        &ResourceLimits::default(),
    )
}

/// Extracts verified [`PeerClaims`] from an established `quinn` connection using custom `limits`.
///
/// # Errors
/// Returns [`NexarError::AuthFailed`] if no certificate identity is present or has an unexpected
/// type, or any error from [`extract_peer_claims_from_chain_with_limits`].
pub fn extract_peer_claims_quinn_with_limits(
    conn: &quinn::Connection,
    verifier: &PeerIdentityVerifier,
    revocation: &RevocationHub,
    purpose: VerificationPurpose<'_>,
    now_unix: i64,
    limits: &ResourceLimits,
) -> Result<PeerClaims> {
    let identity = conn.peer_identity().ok_or_else(|| {
        NexarError::AuthFailed("no peer identity available on QUIC connection".into())
    })?;
    let certs = identity
        .downcast::<Vec<CertificateDer<'static>>>()
        .map_err(|_| NexarError::AuthFailed("unexpected QUIC peer identity type".into()))?;
    extract_peer_claims_from_chain_with_limits(
        certs.as_slice(),
        verifier,
        revocation,
        purpose,
        now_unix,
        limits,
    )
}

/// Returns the current system wall-clock timestamp in Unix seconds without panicking.
#[must_use]
pub fn current_unix_secs() -> i64 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs());
    i64::try_from(secs).unwrap_or(i64::MAX)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    use cyphr_core::{OsCsprng, PqProfile, SignatureAlg};
    use cyphr_identity::{PeerId, TrustPolicy, WorkloadId};
    use cyphr_keys::KeyAlgorithm;
    use cyphr_pki::{ClusterCa, LeafCertRequest};

    use super::*;

    #[test]
    fn identity_rotation_and_policy_validation() {
        let now = 1_760_000_000i64;
        let ca = ClusterCa::generate(
            "id-ca",
            KeyAlgorithm::Ed25519,
            now - 60,
            now + 3600,
            &OsCsprng,
        )
        .unwrap();
        let req = LeafCertRequest::new("svc.local", now - 60, now + 3600)
            .with_dns_san("svc.local")
            .with_server_auth(true);
        let leaf1 = ca
            .issue_leaf(&req, KeyAlgorithm::Ed25519, &OsCsprng)
            .unwrap();
        let leaf2 = ca
            .issue_leaf(&req, KeyAlgorithm::EcdsaP256, &OsCsprng)
            .unwrap();
        let ed_only = CryptoPolicy::from_profile(PqProfile::HybridPreferred)
            .sign_algs([SignatureAlg::Ed25519])
            .build()
            .unwrap();
        let limits = ResourceLimits::default();

        let id = TlsIdentity::from_pkcs8(
            vec![leaf1.cert.der().to_vec()],
            leaf1.key_pkcs8_der.as_ref().unwrap(),
        )
        .unwrap();
        assert_eq!(id.generation(), 1);
        assert!(id.validate_against_policy(&ed_only, &limits).is_ok());

        let next_gen = id
            .rotate_pkcs8(
                vec![leaf2.cert.der().to_vec()],
                leaf2.key_pkcs8_der.as_ref().unwrap(),
            )
            .unwrap();
        assert_eq!(next_gen, 2);
        assert!(id.validate_against_policy(&ed_only, &limits).is_err());

        assert!(
            id.rotate_pkcs8(Vec::new(), leaf2.key_pkcs8_der.as_ref().unwrap())
                .is_err()
        );
        assert_eq!(id.generation(), 2);
    }

    #[test]
    fn extract_peer_claims_validates_chain_and_revocation() {
        let now = 1_760_000_000i64;
        let spiffe = "spiffe://cluster.local/ns/default/sa/worker";
        let ca = ClusterCa::generate(
            "cl-ca",
            KeyAlgorithm::Ed25519,
            now - 60,
            now + 3600,
            &OsCsprng,
        )
        .unwrap();
        let req = LeafCertRequest::new("worker.local", now - 60, now + 3600)
            .with_dns_san("worker.local")
            .with_spiffe_id(spiffe)
            .with_client_auth(true);
        let leaf = ca
            .issue_leaf(&req, KeyAlgorithm::Ed25519, &OsCsprng)
            .unwrap();
        let peer_id = PeerId::from_spki_sha256(leaf.cert.spki_sha256());

        let verifier = PeerIdentityVerifier::new(
            TrustPolicy::PrivateCa {
                anchors: vec![ca.trust_anchor()],
            },
            ResourceLimits::default(),
        )
        .unwrap();
        let hub = RevocationHub::empty();

        assert!(
            extract_peer_claims_from_chain(&[], &verifier, &hub, VerificationPurpose::Client, now)
                .is_err()
        );

        let chain = [CertificateDer::from(leaf.cert.der())];
        let claims = extract_peer_claims_from_chain(
            &chain,
            &verifier,
            &hub,
            VerificationPurpose::Client,
            now,
        )
        .unwrap();
        assert_eq!(claims.peer_id, peer_id);
        assert_eq!(claims.workload_id, Some(WorkloadId::parse(spiffe).unwrap()));
        assert_eq!(claims.sans, vec!["worker.local"]);
        assert_eq!(claims.cert_chain_der.len(), 1);
        assert_eq!(claims.cert_chain_der[0].as_ref(), leaf.cert.der());

        hub.revoke_peer(peer_id);
        let err = extract_peer_claims_from_chain(
            &chain,
            &verifier,
            &hub,
            VerificationPurpose::Client,
            now,
        )
        .unwrap_err();
        assert!(err.is_revoked());
        assert!(current_unix_secs() > 0);
    }
}
