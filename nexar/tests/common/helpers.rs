//! Shared PKI, session, RPC, and verified-stream helpers for integration tests.

#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use bytes::{Bytes, BytesMut};
use cyphr_core::{OsCsprng, ResourceLimits};
use cyphr_identity::{PeerId, PeerIdentityVerifier, TrustPolicy};
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::{ClusterCa, LeafCertRequest};
use nexar::core::{
    Capabilities, CodecFlags, CompressionFlags, DialTarget, Endpoint, FeatureFlags,
    PROTOCOL_VERSION, PeerAddr, SessionId, TrafficClass, Transport, TransportProfile,
};
use nexar::session::{
    AdmissionConfig, ChunkBitmap, HubEvent, MerkleTree, RateLimitConfig, RpcCallOptions, RpcClient,
    RpcRouter, Session, SessionConfig, SessionEvent, SliceChunkSource, StreamConfig, VecChunkSink,
    VerifiedReceiver, VerifiedSender,
};
use nexar::transport::{
    ALPN_NEXAR_QUIC, ALPN_NEXAR_TCP, QuicTransport, RevocationHub, TcpTlsEndpoint, TcpTlsTransport,
    TlsConfig, TlsIdentity, current_unix_secs,
};
use tokio::net::UdpSocket;
use tokio::sync::broadcast;
use tokio::task::JoinHandle;

pub const TEST_TIMEOUT: Duration = Duration::from_secs(8);
pub const SERVER_DNS: &str = "hub.nexar.local";
pub const CLIENT_DNS: &str = "peer.nexar.local";

pub const METHOD_UNARY: u32 = 1;
pub const METHOD_SERVER_STREAM: u32 = 2;
pub const METHOD_CLIENT_STREAM: u32 = 3;
pub const METHOD_BIDI_STREAM: u32 = 4;

pub fn test_caps(transport_mask: u32) -> Capabilities {
    Capabilities {
        protocol_min: 1,
        protocol_max: PROTOCOL_VERSION,
        feature_flags: FeatureFlags::DATAGRAMS | FeatureFlags::CLASS_ISOLATION,
        max_frame_bytes: 4 * 1024 * 1024,
        max_concurrent_streams: 128,
        max_datagram_bytes: 1200,
        traffic_class: TrafficClass::Control,
        transport_mask,
        codec_mask: CodecFlags::RAW_BYTES,
        compression_mask: CompressionFlags::NONE,
    }
}

pub fn unlimited_admission() -> AdmissionConfig {
    AdmissionConfig {
        global: RateLimitConfig::disabled(),
        per_ip: RateLimitConfig::disabled(),
        per_peer: RateLimitConfig::disabled(),
        max_inflight_handshakes: 256,
        max_sessions: 1024,
        max_sessions_per_peer: 16,
        ..AdmissionConfig::default()
    }
}

pub fn loopback_zero() -> SocketAddr {
    SocketAddr::from((Ipv4Addr::LOCALHOST, 0))
}

pub fn socket_addr(peer: &PeerAddr) -> SocketAddr {
    match peer {
        PeerAddr::Socket(addr) => *addr,
        other => panic!("expected socket peer addr, got {other:?}"),
    }
}

pub fn target_for(addr: SocketAddr) -> DialTarget {
    DialTarget::Socket {
        addr,
        server_name: SERVER_DNS.to_owned(),
    }
}

pub struct IssuedIdentity {
    pub identity: Arc<TlsIdentity>,
    pub peer_id: PeerId,
    pub serial: Vec<u8>,
}

pub struct TlsCluster {
    pub now: i64,
    pub ca: ClusterCa,
    pub server_revocation: Arc<RevocationHub>,
    pub client_revocation: Arc<RevocationHub>,
    pub server_verifier: Arc<PeerIdentityVerifier>,
    pub client_verifier: Arc<PeerIdentityVerifier>,
    pub server_id: Arc<TlsIdentity>,
    pub client: IssuedIdentity,
}

impl TlsCluster {
    pub fn new(ca_name: &str) -> Self {
        let now = current_unix_secs();
        let limits = ResourceLimits::default();
        let ca = ClusterCa::generate(
            ca_name,
            KeyAlgorithm::Ed25519,
            now - 10_800,
            now + 10_800,
            &OsCsprng,
        )
        .unwrap();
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
        let server = issue_from_ca(&ca, SERVER_DNS, now - 3600, now + 3600);
        let client = issue_from_ca(&ca, CLIENT_DNS, now - 3600, now + 3600);
        Self {
            now,
            ca,
            server_revocation,
            client_revocation,
            server_verifier,
            client_verifier,
            server_id: server.identity,
            client,
        }
    }

    pub fn issue_client(&self, dns: &str, not_before: i64, not_after: i64) -> IssuedIdentity {
        issue_from_ca(&self.ca, dns, not_before, not_after)
    }

    pub fn issue_client_with_extra_chain(
        &self,
        leaf_dns: &str,
        extra_dns: &str,
    ) -> (IssuedIdentity, PeerId) {
        let leaf = self
            .ca
            .issue_leaf(
                &LeafCertRequest::new(leaf_dns, self.now - 3600, self.now + 3600)
                    .with_dns_san(leaf_dns)
                    .with_client_auth(true),
                KeyAlgorithm::Ed25519,
                &OsCsprng,
            )
            .unwrap();
        let extra = self
            .ca
            .issue_leaf(
                &LeafCertRequest::new(extra_dns, self.now - 3600, self.now + 3600)
                    .with_dns_san(extra_dns)
                    .with_client_auth(true),
                KeyAlgorithm::Ed25519,
                &OsCsprng,
            )
            .unwrap();
        let identity = Arc::new(
            TlsIdentity::from_pkcs8(
                vec![leaf.cert.der().to_vec(), extra.cert.der().to_vec()],
                leaf.key_pkcs8_der.as_ref().unwrap(),
            )
            .unwrap(),
        );
        let leaf_peer_id = PeerId::from_spki_sha256(leaf.cert.spki_sha256());
        let extra_peer_id = PeerId::from_spki_sha256(extra.cert.spki_sha256());
        (
            IssuedIdentity {
                identity,
                peer_id: leaf_peer_id,
                serial: leaf.cert.serial_bytes().to_vec(),
            },
            extra_peer_id,
        )
    }

    pub fn server_tls(&self, alpn: &[u8]) -> TlsConfig {
        TlsConfig::new(
            Arc::clone(&self.server_id),
            Arc::clone(&self.server_verifier),
            Arc::clone(&self.server_revocation),
        )
        .with_alpn_protocols(vec![alpn.to_vec()])
    }

    pub fn client_tls(&self, identity: Arc<TlsIdentity>, alpn: &[u8]) -> TlsConfig {
        TlsConfig::new(
            identity,
            Arc::clone(&self.client_verifier),
            Arc::clone(&self.client_revocation),
        )
        .with_alpn_protocols(vec![alpn.to_vec()])
    }

    pub fn tcp_server(&self) -> TcpTlsTransport {
        TcpTlsTransport::new(self.server_tls(ALPN_NEXAR_TCP))
    }

    pub fn tcp_client(&self, identity: Arc<TlsIdentity>) -> TcpTlsTransport {
        TcpTlsTransport::new(self.client_tls(identity, ALPN_NEXAR_TCP))
    }

    pub fn quic_server(&self) -> QuicTransport {
        QuicTransport::new(self.server_tls(ALPN_NEXAR_QUIC))
    }

    pub fn quic_client(&self, identity: Arc<TlsIdentity>) -> QuicTransport {
        QuicTransport::new(self.client_tls(identity, ALPN_NEXAR_QUIC))
    }
}

pub fn issue_from_ca(ca: &ClusterCa, dns: &str, not_before: i64, not_after: i64) -> IssuedIdentity {
    let req = LeafCertRequest::new(dns, not_before, not_after)
        .with_dns_san(dns)
        .with_server_auth(true)
        .with_client_auth(true);
    let leaf = ca
        .issue_leaf(&req, KeyAlgorithm::Ed25519, &OsCsprng)
        .unwrap();
    let identity = Arc::new(
        TlsIdentity::from_pkcs8(
            vec![leaf.cert.der().to_vec()],
            leaf.key_pkcs8_der.as_ref().unwrap(),
        )
        .unwrap(),
    );
    IssuedIdentity {
        identity,
        peer_id: PeerId::from_spki_sha256(leaf.cert.spki_sha256()),
        serial: leaf.cert.serial_bytes().to_vec(),
    }
}

pub fn register_echo_router() -> RpcRouter {
    let mut router = RpcRouter::new();
    router.register_unary(METHOD_UNARY, |_ctx, req| async move { Ok(req) });
    router.register_server_stream(METHOD_SERVER_STREAM, |_ctx, req, writer| async move {
        for idx in 0u8..3 {
            let mut msg = BytesMut::with_capacity(req.len() + 1);
            msg.extend_from_slice(&req);
            msg.extend_from_slice(&[idx]);
            writer
                .send_bytes(msg.freeze())
                .await
                .map_err(|e| nexar::session::RpcStatusError::internal(e.to_string()))?;
        }
        Ok(())
    });
    router.register_client_stream(METHOD_CLIENT_STREAM, |_ctx, mut recv| async move {
        let mut acc = BytesMut::new();
        while let Some(chunk) = recv
            .recv_bytes()
            .await
            .map_err(|e| nexar::session::RpcStatusError::internal(e.to_string()))?
        {
            acc.extend_from_slice(&chunk);
        }
        Ok(acc.freeze())
    });
    router.register_bidi_stream(METHOD_BIDI_STREAM, |_ctx, mut recv, writer| async move {
        while let Some(chunk) = recv
            .recv_bytes()
            .await
            .map_err(|e| nexar::session::RpcStatusError::internal(e.to_string()))?
        {
            writer
                .send_bytes(chunk)
                .await
                .map_err(|e| nexar::session::RpcStatusError::internal(e.to_string()))?;
        }
        Ok(())
    });
    router
}

pub async fn exercise_all_rpc_modes(client: &RpcClient, opts: RpcCallOptions) {
    // Unary
    let unary = client
        .call_unary(METHOD_UNARY, Bytes::from_static(b"hello-wan"), opts.clone())
        .await
        .unwrap();
    assert_eq!(unary.as_ref(), b"hello-wan");

    // Server-stream
    let mut s_recv = client
        .call_server_stream(
            METHOD_SERVER_STREAM,
            Bytes::from_static(b"srv"),
            opts.clone(),
        )
        .await
        .unwrap();
    let mut got = Vec::new();
    while let Some(frame) = s_recv.recv_bytes().await.unwrap() {
        got.push(frame);
    }
    assert_eq!(got.len(), 3);
    assert_eq!(got[0].as_ref(), b"srv\x00");
    assert_eq!(got[1].as_ref(), b"srv\x01");
    assert_eq!(got[2].as_ref(), b"srv\x02");

    // Client-stream
    let (mut c_send, c_reply) = client
        .call_client_stream(METHOD_CLIENT_STREAM, opts.clone())
        .await
        .unwrap();
    c_send
        .send_bytes(Bytes::from_static(b"one-"))
        .await
        .unwrap();
    c_send
        .send_bytes(Bytes::from_static(b"two-"))
        .await
        .unwrap();
    c_send
        .send_bytes(Bytes::from_static(b"three"))
        .await
        .unwrap();
    c_send.finish().await.unwrap();
    assert_eq!(
        c_reply.recv_bytes().await.unwrap().as_ref(),
        b"one-two-three"
    );

    // Bidi-stream
    let (mut b_send, mut b_recv) = client
        .call_bidi_stream(METHOD_BIDI_STREAM, opts)
        .await
        .unwrap();
    for msg in [b"a1".as_slice(), b"b2".as_slice(), b"c3".as_slice()] {
        b_send
            .send_bytes(Bytes::copy_from_slice(msg))
            .await
            .unwrap();
        let echoed = b_recv.recv_bytes().await.unwrap().unwrap();
        assert_eq!(echoed.as_ref(), msg);
    }
    b_send.finish().await.unwrap();
    assert!(b_recv.recv_bytes().await.unwrap().is_none());
}

pub async fn run_verified_transfer(
    sender_session: &Arc<Session>,
    receiver_session: &Arc<Session>,
    payload: &[u8],
    cfg: &StreamConfig,
) {
    let data = Bytes::copy_from_slice(payload);
    let mut build_src = SliceChunkSource::new(data.clone());
    let tree = MerkleTree::build_from_source(&mut build_src).await.unwrap();
    let root = tree.root();
    let total = payload.len() as u64;
    let send_sess = Arc::clone(sender_session);
    let recv_sess = Arc::clone(receiver_session);
    let send_cfg = *cfg;
    let recv_cfg = *cfg;

    let sender = tokio::spawn(async move {
        let mut src = SliceChunkSource::new(data);
        VerifiedSender::serve_on_session(&send_sess, &tree, &mut src, &send_cfg).await
    });
    let mut bitmap = ChunkBitmap::new(total).unwrap();
    let mut sink = VecChunkSink::new(total).unwrap();
    let recv_report = VerifiedReceiver::receive_on_session(
        &recv_sess,
        root,
        total,
        &mut bitmap,
        &mut sink,
        &recv_cfg,
    )
    .await
    .unwrap();
    let send_report = sender.await.unwrap().unwrap();
    assert_eq!(send_report.root, root);
    assert_eq!(recv_report.root, root);
    assert_eq!(sink.as_slice(), payload);
}

pub async fn dial_primary(
    transport: &dyn Transport,
    target: DialTarget,
    sid: u128,
    caps: &Capabilities,
    cfg: SessionConfig,
) -> nexar::core::Result<Arc<Session>> {
    let conn = transport.dial(target, TransportProfile::default()).await?;
    Session::dial_single(conn, SessionId(sid), caps, cfg).await
}

pub async fn next_hub_event(
    rx: &mut broadcast::Receiver<HubEvent>,
    pred: impl Fn(&HubEvent) -> bool,
) -> HubEvent {
    tokio::time::timeout(TEST_TIMEOUT, async {
        loop {
            match rx.recv().await {
                Ok(ev) if pred(&ev) => return ev,
                Ok(_) | Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(err) => panic!("hub event channel closed: {err}"),
            }
        }
    })
    .await
    .expect("timed out waiting for HubEvent")
}

pub async fn next_session_event(
    rx: &mut broadcast::Receiver<SessionEvent>,
    pred: impl Fn(&SessionEvent) -> bool,
) -> SessionEvent {
    tokio::time::timeout(TEST_TIMEOUT, async {
        loop {
            match rx.recv().await {
                Ok(ev) if pred(&ev) => return ev,
                Ok(_) | Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(err) => panic!("session event channel closed: {err}"),
            }
        }
    })
    .await
    .expect("timed out waiting for SessionEvent")
}

pub async fn spawn_udp_blackhole(
    addr: SocketAddr,
) -> std::io::Result<(SocketAddr, JoinHandle<()>)> {
    let sock = UdpSocket::bind(addr).await?;
    let local = sock.local_addr()?;
    let handle = tokio::spawn(async move {
        let mut buf = vec![0u8; 2048];
        while sock.recv_from(&mut buf).await.is_ok() {}
    });
    Ok((local, handle))
}

pub async fn bind_tcp_and_udp_blackhole(
    tcp: &TcpTlsTransport,
    profile: TransportProfile,
) -> (TcpTlsEndpoint, SocketAddr, JoinHandle<()>) {
    for _ in 0..16 {
        let tcp_ep = tcp.bind_tcp(loopback_zero(), profile).await.unwrap();
        let addr = socket_addr(&tcp_ep.local_addr());
        match spawn_udp_blackhole(addr).await {
            Ok((udp_addr, handle)) => {
                assert_eq!(addr, udp_addr);
                return (tcp_ep, addr, handle);
            }
            Err(err) if err.kind() == std::io::ErrorKind::AddrInUse => {
                tcp_ep.close();
            }
            Err(err) => panic!("unexpected UDP blackhole bind error: {err}"),
        }
    }
    panic!("failed to bind matching TCP/TLS endpoint and UDP blackhole port");
}
