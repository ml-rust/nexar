//! Shared fixtures and helpers for `nexar-transport` TLS/QUIC integration tests.

#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::net::{Ipv4Addr, SocketAddr, UdpSocket};
use std::sync::Arc;
use std::time::Duration;

use cyphr_core::{CryptoPolicy, OsCsprng, ResourceLimits};
use cyphr_identity::{PeerId, PeerIdentityVerifier, TrustPolicy};
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::{ClusterCa, IssuedCertificate, LeafCertRequest, VerificationPurpose};
use nexar_transport::{
    RevocationHub, TlsConfig, TlsIdentity, build_quic_endpoint_config, build_quinn_client_config,
    build_quinn_server_config, current_unix_secs,
};
use rustls_pki_types::ServerName;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

pub const SERVER_DNS: &str = "server.nexar.local";
pub const CLIENT_DNS: &str = "client.nexar.local";
pub const CLIENT_SPIFFE: &str = "spiffe://cluster.local/ns/default/sa/worker";
pub const TEST_TIMEOUT: Duration = Duration::from_secs(10);

pub struct TestFixture {
    pub ca: ClusterCa,
    pub now: i64,
    pub server_id: Arc<TlsIdentity>,
    pub client_id: Arc<TlsIdentity>,
    pub server_peer_id: PeerId,
    pub client_peer_id: PeerId,
    pub client_serial: Vec<u8>,
    pub server_verifier: Arc<PeerIdentityVerifier>,
    pub client_verifier: Arc<PeerIdentityVerifier>,
    pub server_revocation: Arc<RevocationHub>,
    pub client_revocation: Arc<RevocationHub>,
}

impl TestFixture {
    pub fn new() -> Self {
        let now = current_unix_secs();
        let limits = ResourceLimits::default();
        let ca = ClusterCa::generate(
            "nexar-test-ca",
            KeyAlgorithm::Ed25519,
            now - 7200,
            now + 7200,
            &OsCsprng,
        )
        .unwrap();
        let server_leaf = issue_leaf(&ca, SERVER_DNS, None, now);
        let client_leaf = issue_leaf(&ca, CLIENT_DNS, Some(CLIENT_SPIFFE), now);
        let server_revocation = Arc::new(RevocationHub::empty());
        let client_revocation = Arc::new(RevocationHub::empty());
        let trust = TrustPolicy::PrivateCa {
            anchors: vec![ca.trust_anchor()],
        };
        let server_verifier = Arc::new(
            PeerIdentityVerifier::new(trust.clone(), limits)
                .unwrap()
                .with_crl_store(server_revocation.crl_store()),
        );
        let client_verifier = Arc::new(
            PeerIdentityVerifier::new(trust, limits)
                .unwrap()
                .with_crl_store(client_revocation.crl_store()),
        );
        Self {
            ca,
            now,
            server_peer_id: PeerId::from_spki_sha256(server_leaf.cert.spki_sha256()),
            client_peer_id: PeerId::from_spki_sha256(client_leaf.cert.spki_sha256()),
            client_serial: client_leaf.cert.serial_bytes().to_vec(),
            server_id: leaf_identity(&server_leaf),
            client_id: leaf_identity(&client_leaf),
            server_verifier,
            client_verifier,
            server_revocation,
            client_revocation,
        }
    }

    pub fn server_cfg(&self, alpn: &[u8]) -> TlsConfig {
        TlsConfig::new(
            Arc::clone(&self.server_id),
            Arc::clone(&self.server_verifier),
            Arc::clone(&self.server_revocation),
        )
        .with_alpn_protocols(vec![alpn.to_vec()])
    }

    pub fn client_cfg(&self, alpn: &[u8]) -> TlsConfig {
        TlsConfig::new(
            Arc::clone(&self.client_id),
            Arc::clone(&self.client_verifier),
            Arc::clone(&self.client_revocation),
        )
        .with_alpn_protocols(vec![alpn.to_vec()])
    }
}

pub fn leaf_identity(leaf: &IssuedCertificate) -> Arc<TlsIdentity> {
    Arc::new(
        TlsIdentity::from_pkcs8(
            vec![leaf.cert.der().to_vec()],
            leaf.key_pkcs8_der.as_ref().unwrap(),
        )
        .unwrap(),
    )
}

pub fn issue_leaf(ca: &ClusterCa, dns: &str, spiffe: Option<&str>, now: i64) -> IssuedCertificate {
    issue_leaf_alg(ca, dns, spiffe, now, KeyAlgorithm::Ed25519)
}

pub fn issue_leaf_alg(
    ca: &ClusterCa,
    dns: &str,
    spiffe: Option<&str>,
    now: i64,
    alg: KeyAlgorithm,
) -> IssuedCertificate {
    let mut req = LeafCertRequest::new(dns, now - 3600, now + 3600)
        .with_dns_san(dns)
        .with_server_auth(true)
        .with_client_auth(true);
    if let Some(id) = spiffe {
        req = req.with_spiffe_id(id);
    }
    ca.issue_leaf(&req, alg, &OsCsprng).unwrap()
}

pub fn server_name() -> ServerName<'static> {
    ServerName::try_from(SERVER_DNS).unwrap()
}

pub fn server_purpose() -> VerificationPurpose<'static> {
    VerificationPurpose::Server {
        server_name: Some(SERVER_DNS),
    }
}

pub fn spawn_quic_endpoints(
    srv_tls: &TlsConfig,
    cli_tls: &TlsConfig,
) -> (quinn::Endpoint, quinn::Endpoint, SocketAddr) {
    let policy = CryptoPolicy::hybrid_preferred();
    let srv_cfg = build_quinn_server_config(srv_tls, &OsCsprng).unwrap();
    let cli_cfg = build_quinn_client_config(cli_tls).unwrap();
    let bind = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
    let srv_sock = UdpSocket::bind(bind).unwrap();
    let cli_sock = UdpSocket::bind(bind).unwrap();
    let srv_addr = srv_sock.local_addr().unwrap();
    let runtime: Arc<dyn quinn::Runtime> = Arc::new(quinn::TokioRuntime);
    let srv_ep = quinn::Endpoint::new(
        build_quic_endpoint_config(&policy, &OsCsprng).unwrap(),
        Some(srv_cfg),
        srv_sock,
        Arc::clone(&runtime),
    )
    .unwrap();
    let mut cli_ep = quinn::Endpoint::new(
        build_quic_endpoint_config(&policy, &OsCsprng).unwrap(),
        None,
        cli_sock,
        runtime,
    )
    .unwrap();
    cli_ep.set_default_client_config(cli_cfg);
    (srv_ep, cli_ep, srv_addr)
}

pub async fn quic_bi_echo(conn: &quinn::Connection, payload: &[u8]) {
    let (mut send, mut recv) = conn.open_bi().await.unwrap();
    send.write_all(payload).await.unwrap();
    send.finish().unwrap();
    assert_eq!(recv.read_to_end(1024).await.unwrap().as_slice(), payload);
}

pub async fn quic_accept_echo(conn: &quinn::Connection) {
    let (mut send, mut recv) = conn.accept_bi().await.unwrap();
    let data = recv.read_to_end(1024).await.unwrap();
    send.write_all(&data).await.unwrap();
    send.finish().unwrap();
}

pub async fn tcp_echo<S: AsyncReadExt + AsyncWriteExt + Unpin>(stream: &mut S, len: usize) {
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf).await.unwrap();
    stream.write_all(&buf).await.unwrap();
}

pub async fn assert_quic_rejected(
    res: std::result::Result<quinn::Connection, quinn::ConnectionError>,
) {
    match res {
        Err(_) => {}
        Ok(conn) => {
            let err = tokio::time::timeout(TEST_TIMEOUT, conn.closed())
                .await
                .expect("client must observe server QUIC close after rejected client cert");
            assert!(
                matches!(err, quinn::ConnectionError::ConnectionClosed(_)),
                "expected TLS-alert ConnectionClosed, got {err:?}"
            );
        }
    }
}
