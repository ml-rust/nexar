//! Shared ephemeral private CA and mTLS transport builders for loopback benchmarks.

#![allow(dead_code)]

use std::sync::Arc;

use cyphr_core::{OsCsprng, ResourceLimits};
use cyphr_identity::{PeerId, PeerIdentityVerifier, TrustPolicy};
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::{ClusterCa, LeafCertRequest};
#[cfg(feature = "http-tunnel")]
use nexar::transport::{ALPN_NEXAR_H2, Http2TunnelTransport};
use nexar::transport::{
    ALPN_NEXAR_QUIC, ALPN_NEXAR_TCP, QuicTransport, RevocationHub, TcpTlsTransport, TlsConfig,
    TlsIdentity, current_unix_secs,
};

use super::helpers::{BenchResult, SERVER_DNS};

/// Shared ephemeral private CA and mTLS identities for loopback benchmarks.
pub struct BenchTls {
    ca: ClusterCa,
    now: i64,
    revocation: Arc<RevocationHub>,
    verifier: Arc<PeerIdentityVerifier>,
    server_id: Arc<TlsIdentity>,
    client_id: Arc<TlsIdentity>,
}

impl BenchTls {
    /// Generates a fresh Ed25519 cluster CA plus server and client leaf identities.
    ///
    /// # Errors
    ///
    /// Returns an error if CA generation, verifier setup, or leaf issuance fails.
    pub fn new(ca_name: &str) -> BenchResult<Self> {
        let now = current_unix_secs();
        let ca = ClusterCa::generate(
            ca_name,
            KeyAlgorithm::Ed25519,
            now - 10_800,
            now + 10_800,
            &OsCsprng,
        )?;
        let revocation = Arc::new(RevocationHub::empty());
        let trust = TrustPolicy::PrivateCa {
            anchors: vec![ca.trust_anchor()],
        };
        let verifier = Arc::new(
            PeerIdentityVerifier::new(trust, ResourceLimits::default())?
                .with_crl_store(revocation.crl_store()),
        );
        let (server_id, _) = issue_identity(&ca, SERVER_DNS, now)?;
        let (client_id, _) = issue_identity(&ca, "client.nexar.local", now)?;
        Ok(Self {
            ca,
            now,
            revocation,
            verifier,
            server_id,
            client_id,
        })
    }

    /// Issues an additional peer identity valid for both server and client auth.
    ///
    /// # Errors
    ///
    /// Returns an error if certificate signing or PKCS#8 decoding fails.
    pub fn issue_peer(&self, dns: &str) -> BenchResult<(Arc<TlsIdentity>, PeerId)> {
        issue_identity(&self.ca, dns, self.now)
    }

    /// Builds a server [`TlsConfig`] advertising `alpn`.
    #[must_use]
    pub fn server_tls(&self, alpn: &[u8]) -> TlsConfig {
        self.peer_tls(Arc::clone(&self.server_id), alpn)
    }

    /// Builds a client [`TlsConfig`] advertising `alpn`.
    #[must_use]
    pub fn client_tls(&self, alpn: &[u8]) -> TlsConfig {
        self.peer_tls(Arc::clone(&self.client_id), alpn)
    }

    /// Builds a [`TlsConfig`] for an explicit `identity` advertising `alpn`.
    #[must_use]
    pub fn peer_tls(&self, identity: Arc<TlsIdentity>, alpn: &[u8]) -> TlsConfig {
        TlsConfig::new(
            identity,
            Arc::clone(&self.verifier),
            Arc::clone(&self.revocation),
        )
        .with_alpn_protocols(vec![alpn.to_vec()])
    }

    /// Builds a server-side [`QuicTransport`].
    #[must_use]
    pub fn quic_server(&self) -> QuicTransport {
        QuicTransport::new(self.server_tls(ALPN_NEXAR_QUIC))
    }

    /// Builds a client-side [`QuicTransport`].
    #[must_use]
    pub fn quic_client(&self) -> QuicTransport {
        QuicTransport::new(self.client_tls(ALPN_NEXAR_QUIC))
    }

    /// Builds a server-side [`TcpTlsTransport`].
    #[must_use]
    pub fn tcp_server(&self) -> TcpTlsTransport {
        TcpTlsTransport::new(self.server_tls(ALPN_NEXAR_TCP))
    }

    /// Builds a client-side [`TcpTlsTransport`].
    #[must_use]
    pub fn tcp_client(&self) -> TcpTlsTransport {
        TcpTlsTransport::new(self.client_tls(ALPN_NEXAR_TCP))
    }

    /// Builds a server-side [`Http2TunnelTransport`].
    #[cfg(feature = "http-tunnel")]
    #[must_use]
    pub fn h2_server(&self) -> Http2TunnelTransport {
        Http2TunnelTransport::new(self.server_tls(ALPN_NEXAR_H2))
    }

    /// Builds a client-side [`Http2TunnelTransport`].
    #[cfg(feature = "http-tunnel")]
    #[must_use]
    pub fn h2_client(&self) -> Http2TunnelTransport {
        Http2TunnelTransport::new(self.client_tls(ALPN_NEXAR_H2))
    }
}

fn issue_identity(ca: &ClusterCa, dns: &str, now: i64) -> BenchResult<(Arc<TlsIdentity>, PeerId)> {
    let req = LeafCertRequest::new(dns, now - 3_600, now + 3_600)
        .with_dns_san(dns)
        .with_server_auth(true)
        .with_client_auth(true);
    let leaf = ca.issue_leaf(&req, KeyAlgorithm::Ed25519, &OsCsprng)?;
    let key_der = leaf
        .key_pkcs8_der
        .as_ref()
        .ok_or("issued leaf certificate is missing PKCS#8 private key")?;
    let identity = Arc::new(TlsIdentity::from_pkcs8(
        vec![leaf.cert.der().to_vec()],
        key_der,
    )?);
    let peer_id = PeerId::from_spki_sha256(leaf.cert.spki_sha256());
    Ok((identity, peer_id))
}
