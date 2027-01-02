//! Live CRL and `PeerId` revocation coordination hub.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;
use std::sync::{Mutex, PoisonError};

use arc_swap::ArcSwap;
use cyphr_core::ResourceLimits;
use cyphr_identity::PeerId;
use cyphr_pki::{CrlFreshnessPolicy, CrlStore, ParsedCertificate, RevocationEvent, TrustAnchor};
use nexar_core::{NexarError, PeerClaims, Result};
use rustls_pki_types::CertificateDer;
use tokio::sync::broadcast;

const REVOCATION_CHANNEL_CAPACITY: usize = 256;

/// Event emitted when live revocation state changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RevocationNotice {
    /// An issuer-scoped X.509 CRL snapshot update was ingested.
    CrlUpdated(RevocationEvent),
    /// A peer identifier was added to the live blocklist.
    PeerRevoked(PeerId),
    /// A peer identifier was removed from the live blocklist.
    PeerUnrevoked(PeerId),
}

/// Shared coordinator for issuer-scoped CRL updates and live `PeerId` revocation.
///
/// Construct one [`RevocationHub`] per [`CrlStore`]. Registering multiple hubs on the same
/// [`CrlStore`] attaches duplicate update callbacks. Entries added via
/// [`Self::revoke_peer`] remain in memory until removed with [`Self::unrevoke_peer`]; callers
/// with unbounded ephemeral peer turnover should prune stale entries.
pub struct RevocationHub {
    crl: Arc<CrlStore>,
    revoked_peers: ArcSwap<BTreeSet<PeerId>>,
    write_lock: Mutex<()>,
    notices: broadcast::Sender<RevocationNotice>,
}

impl fmt::Debug for RevocationHub {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RevocationHub")
            .field("crl_generation", &self.crl.snapshot().generation())
            .field("revoked_peer_count", &self.revoked_peers.load().len())
            .finish()
    }
}

impl Default for RevocationHub {
    fn default() -> Self {
        Self::empty()
    }
}

impl RevocationHub {
    /// Creates a [`RevocationHub`] backed by `crl` and forwards CRL updates to subscribers.
    ///
    /// Use one [`RevocationHub`] per [`CrlStore`] to avoid duplicate update callbacks.
    #[must_use]
    pub fn new(crl: Arc<CrlStore>) -> Self {
        let (notices, _rx) = broadcast::channel(REVOCATION_CHANNEL_CAPACITY);
        let tx = notices.clone();
        crl.on_update(move |event| {
            tracing::debug!(
                generation = event.generation,
                crl_number = event.crl_number,
                revoked_count = event.revoked_count,
                "CRL snapshot updated"
            );
            let _ = tx.send(RevocationNotice::CrlUpdated(event.clone()));
        });
        Self {
            crl,
            revoked_peers: ArcSwap::from_pointee(BTreeSet::new()),
            write_lock: Mutex::new(()),
            notices,
        }
    }

    /// Creates a [`RevocationHub`] with a fresh empty [`CrlStore`].
    #[must_use]
    pub fn empty() -> Self {
        Self::new(Arc::new(CrlStore::new()))
    }

    /// Returns a cloned handle to the underlying issuer-scoped [`CrlStore`].
    #[must_use]
    pub fn crl_store(&self) -> Arc<CrlStore> {
        Arc::clone(&self.crl)
    }

    /// Subscribes to live [`RevocationNotice`] broadcasts.
    ///
    /// The broadcast channel retains 256 events. Subscribers that receive
    /// `tokio::sync::broadcast::error::RecvError::Lagged` must re-sync revocation state from
    /// [`Self::crl_store`] and [`Self::is_peer_revoked`].
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<RevocationNotice> {
        self.notices.subscribe()
    }

    /// Atomically adds `peer_id` to the live blocklist and notifies subscribers if newly added.
    ///
    /// Serializes state mutation with broadcast dispatch to preserve event ordering.
    /// Revoked entries persist in memory until [`Self::unrevoke_peer`] removes them.
    pub fn revoke_peer(&self, peer_id: PeerId) {
        let _guard = self
            .write_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.revoked_peers.load();
        if current.contains(&peer_id) {
            return;
        }
        let mut next = (**current).clone();
        next.insert(peer_id);
        self.revoked_peers.store(Arc::new(next));
        tracing::warn!(peer_id = %peer_id, "peer revoked in live blocklist");
        let _ = self.notices.send(RevocationNotice::PeerRevoked(peer_id));
    }

    /// Atomically removes `peer_id` from the live blocklist and notifies subscribers if removed.
    ///
    /// Serializes state mutation with broadcast dispatch to preserve event ordering.
    pub fn unrevoke_peer(&self, peer_id: &PeerId) {
        let _guard = self
            .write_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.revoked_peers.load();
        if !current.contains(peer_id) {
            return;
        }
        let mut next = (**current).clone();
        next.remove(peer_id);
        self.revoked_peers.store(Arc::new(next));
        tracing::debug!(peer_id = %peer_id, "peer removed from live blocklist");
        let _ = self.notices.send(RevocationNotice::PeerUnrevoked(*peer_id));
    }

    /// Returns `true` if `peer_id` is currently present in the live blocklist.
    #[must_use]
    pub fn is_peer_revoked(&self, peer_id: &PeerId) -> bool {
        self.revoked_peers.load().contains(peer_id)
    }

    /// Returns the number of peers currently in the live blocklist.
    #[must_use]
    pub fn revoked_peer_count(&self) -> usize {
        self.revoked_peers.load().len()
    }

    /// Verifies and ingests a DER-encoded X.509 v2 CRL into the underlying [`CrlStore`].
    ///
    /// # Errors
    /// Returns [`NexarError::Crypto`] if the CRL fails signature, freshness, rollback, or limit checks.
    pub fn ingest_crl_der(
        &self,
        crl_der: &[u8],
        issuer: &TrustAnchor,
        now_unix: i64,
        freshness: CrlFreshnessPolicy,
        limits: &ResourceLimits,
    ) -> Result<RevocationEvent> {
        self.crl
            .ingest_crl_der(crl_der, issuer, now_unix, freshness, limits)
            .map_err(NexarError::from)
    }

    /// Verifies and ingests a PEM-encoded X.509 v2 CRL into the underlying [`CrlStore`].
    ///
    /// # Errors
    /// Returns [`NexarError::Crypto`] if PEM decoding or CRL ingestion fails.
    pub fn ingest_crl_pem(
        &self,
        crl_pem: &str,
        issuer: &TrustAnchor,
        now_unix: i64,
        freshness: CrlFreshnessPolicy,
        limits: &ResourceLimits,
    ) -> Result<RevocationEvent> {
        self.crl
            .ingest_crl_pem(crl_pem, issuer, now_unix, freshness, limits)
            .map_err(NexarError::from)
    }

    /// Returns `true` if `claims` is revoked by the live `PeerId` blocklist or CRL store using
    /// default [`ResourceLimits`].
    ///
    /// Fails closed (returns `true`) if any stored DER certificate fails to parse or the chain
    /// exceeds default limits.
    #[must_use]
    pub fn is_claims_revoked(&self, claims: &PeerClaims) -> bool {
        self.is_claims_revoked_with_limits(claims, &ResourceLimits::default())
    }

    /// Returns `true` if `claims` is revoked by the live `PeerId` blocklist or CRL store under
    /// `limits`.
    ///
    /// Fails closed (returns `true`) if any stored DER certificate fails to parse or the chain
    /// exceeds `limits`.
    #[must_use]
    pub fn is_claims_revoked_with_limits(
        &self,
        claims: &PeerClaims,
        limits: &ResourceLimits,
    ) -> bool {
        if self.is_peer_revoked(&claims.peer_id) {
            return true;
        }
        if claims.cert_chain_der.is_empty() {
            return false;
        }
        if limits
            .check_cert_chain_depth(claims.cert_chain_der.len())
            .is_err()
        {
            return true;
        }
        for cert_der in &claims.cert_chain_der {
            let Ok(parsed) = ParsedCertificate::parse_der(cert_der.as_ref(), limits) else {
                return true;
            };
            let peer_id = PeerId::from_spki_sha256(parsed.spki_sha256());
            if self.is_peer_revoked(&peer_id) || self.crl.is_revoked(&parsed) {
                return true;
            }
        }
        false
    }

    /// Checks every certificate in `certs` against `limits`, the live CRL store, and `PeerId` blocklist.
    ///
    /// Returns [`NexarError::PeerRevoked`] naming the exact revoked certificate's `PeerId`
    /// (leaf or intermediate), or [`NexarError::Tls`] if any certificate DER is malformed.
    pub(crate) fn check_chain_revocation_der(
        &self,
        certs: &[CertificateDer<'_>],
        limits: &ResourceLimits,
    ) -> Result<()> {
        limits.check_cert_chain_depth(certs.len())?;
        for cert_der in certs {
            let parsed = ParsedCertificate::parse_der(cert_der.as_ref(), limits)
                .map_err(|err| NexarError::Tls(format!("invalid certificate DER: {err}")))?;
            let peer_id = PeerId::from_spki_sha256(parsed.spki_sha256());
            if self.is_peer_revoked(&peer_id) || self.crl.is_revoked(&parsed) {
                tracing::warn!(peer_id = %peer_id, "rejecting revoked certificate");
                return Err(NexarError::PeerRevoked {
                    peer_id: peer_id.to_string(),
                });
            }
        }
        Ok(())
    }

    /// Returns `true` if `cert` is revoked by either the live CRL store or the `PeerId` blocklist.
    #[cfg(test)]
    pub(crate) fn is_cert_revoked(&self, cert: &ParsedCertificate) -> bool {
        let peer_id = PeerId::from_spki_sha256(cert.spki_sha256());
        self.is_peer_revoked(&peer_id) || self.crl.is_revoked(cert)
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    use bytes::Bytes;
    use cyphr_core::OsCsprng;
    use cyphr_keys::KeyAlgorithm;
    use cyphr_pki::{ClusterCa, LeafCertRequest};

    use super::*;

    #[test]
    fn revoke_and_unrevoke_broadcast_only_on_transitions() {
        let hub = RevocationHub::empty();
        let mut rx = hub.subscribe();
        let peer = PeerId::from_spki_sha256([0x11; 32]);

        assert!(!hub.is_peer_revoked(&peer));
        assert_eq!(hub.revoked_peer_count(), 0);

        hub.revoke_peer(peer);
        assert!(hub.is_peer_revoked(&peer));
        assert_eq!(hub.revoked_peer_count(), 1);
        assert_eq!(rx.try_recv().unwrap(), RevocationNotice::PeerRevoked(peer));

        hub.revoke_peer(peer);
        assert!(rx.try_recv().is_err());

        hub.unrevoke_peer(&peer);
        assert!(!hub.is_peer_revoked(&peer));
        assert_eq!(hub.revoked_peer_count(), 0);
        assert_eq!(
            rx.try_recv().unwrap(),
            RevocationNotice::PeerUnrevoked(peer)
        );

        hub.unrevoke_peer(&peer);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn ingest_crl_and_check_chain_revocation_report_exact_peer_id() {
        let now = 1_760_000_000i64;
        let limits = ResourceLimits::default();
        let ca = ClusterCa::generate(
            "hub-ca",
            KeyAlgorithm::Ed25519,
            now - 60,
            now + 3600,
            &OsCsprng,
        )
        .unwrap();
        let req = LeafCertRequest::new("client.local", now - 60, now + 3600)
            .with_dns_san("client.local")
            .with_client_auth(true);
        let leaf = ca
            .issue_leaf(&req, KeyAlgorithm::Ed25519, &OsCsprng)
            .unwrap();
        let leaf_peer = PeerId::from_spki_sha256(leaf.cert.spki_sha256());
        let crl_der = ca
            .issue_crl_der(
                1,
                &[(leaf.cert.serial_bytes().to_vec(), now - 10)],
                now - 60,
                now + 60,
            )
            .unwrap();

        let hub = RevocationHub::empty();
        let mut rx = hub.subscribe();
        assert!(!hub.is_cert_revoked(&leaf.cert));

        let ev = hub
            .ingest_crl_der(
                &crl_der,
                &ca.trust_anchor(),
                now,
                CrlFreshnessPolicy::Strict,
                &limits,
            )
            .unwrap();
        assert_eq!(ev.crl_number, 1);
        assert!(hub.is_cert_revoked(&leaf.cert));
        assert_eq!(rx.try_recv().unwrap(), RevocationNotice::CrlUpdated(ev));

        let chain = [CertificateDer::from(leaf.cert.der())];
        let err = hub.check_chain_revocation_der(&chain, &limits).unwrap_err();
        assert!(matches!(
            err,
            NexarError::PeerRevoked { peer_id } if peer_id == leaf_peer.to_string()
        ));

        let bad = [CertificateDer::from(b"not-valid-der".as_slice())];
        assert!(matches!(
            hub.check_chain_revocation_der(&bad, &limits),
            Err(NexarError::Tls(_))
        ));

        let claims = PeerClaims::from_peer_id(leaf_peer)
            .with_cert_chain_der(vec![Bytes::copy_from_slice(leaf.cert.der())]);
        assert!(hub.is_claims_revoked(&claims));

        let other_peer = PeerId::from_spki_sha256([0x99; 32]);
        let clean_claims = PeerClaims::from_peer_id(other_peer);
        assert!(!hub.is_claims_revoked(&clean_claims));

        let malformed_claims = PeerClaims::from_peer_id(other_peer)
            .with_cert_chain_der(vec![Bytes::from_static(b"not-valid-der")]);
        assert!(hub.is_claims_revoked(&malformed_claims));

        let deep_claims = PeerClaims::from_peer_id(other_peer).with_cert_chain_der(
            (0..64)
                .map(|_| Bytes::copy_from_slice(leaf.cert.der()))
                .collect(),
        );
        let shallow = ResourceLimits {
            max_cert_chain_depth: 2,
            ..ResourceLimits::default()
        };
        assert!(hub.is_claims_revoked_with_limits(&deep_claims, &shallow));
    }
}
