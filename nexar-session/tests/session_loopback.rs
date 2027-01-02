//! Loopback QUIC and TCP/TLS physical `TrafficClass` isolation integration tests.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use cyphr_core::{OsCsprng, ResourceLimits};
use cyphr_identity::{PeerIdentityVerifier, TrustPolicy};
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::{ClusterCa, IssuedCertificate, LeafCertRequest};
use nexar_core::{
    Capabilities, CodecFlags, CompressionFlags, Connection, DialTarget, Endpoint, FeatureFlags,
    PROTOCOL_VERSION, Priority, SessionId, TrafficClass, Transport, TransportKind,
    TransportProfile,
};
use nexar_session::{
    Session, SessionConfig, SessionConnRole, SessionMode, handshake_dialer, handshake_listener,
};
use nexar_transport::{
    ALPN_NEXAR_QUIC, ALPN_NEXAR_TCP, QuicTransport, RevocationHub, TcpTlsTransport, TlsConfig,
    TlsIdentity, current_unix_secs,
};

const SERVER_DNS: &str = "server.nexar.local";
const CLIENT_DNS: &str = "client.nexar.local";
const TEST_TIMEOUT: Duration = Duration::from_secs(10);
const ECHO_SAMPLES: usize = 64;
const BULK_CHUNK_BYTES: usize = 256 * 1024;

struct TlsFixture {
    server_id: Arc<TlsIdentity>,
    client_id: Arc<TlsIdentity>,
    verifier: Arc<PeerIdentityVerifier>,
    revocation: Arc<RevocationHub>,
}

impl TlsFixture {
    fn new() -> Self {
        let now = current_unix_secs();
        let ca = ClusterCa::generate(
            "nexar-session-test-ca",
            KeyAlgorithm::Ed25519,
            now - 7200,
            now + 7200,
            &OsCsprng,
        )
        .unwrap();
        let server_leaf = issue_leaf(&ca, SERVER_DNS, now);
        let client_leaf = issue_leaf(&ca, CLIENT_DNS, now);
        let revocation = Arc::new(RevocationHub::empty());
        let trust = TrustPolicy::PrivateCa {
            anchors: vec![ca.trust_anchor()],
        };
        let verifier = Arc::new(
            PeerIdentityVerifier::new(trust, ResourceLimits::default())
                .unwrap()
                .with_crl_store(revocation.crl_store()),
        );
        Self {
            server_id: to_tls_identity(&server_leaf),
            client_id: to_tls_identity(&client_leaf),
            verifier,
            revocation,
        }
    }

    fn server_cfg(&self, alpn: &[u8]) -> TlsConfig {
        TlsConfig::new(
            Arc::clone(&self.server_id),
            Arc::clone(&self.verifier),
            Arc::clone(&self.revocation),
        )
        .with_alpn_protocols(vec![alpn.to_vec()])
    }

    fn client_cfg(&self, alpn: &[u8]) -> TlsConfig {
        TlsConfig::new(
            Arc::clone(&self.client_id),
            Arc::clone(&self.verifier),
            Arc::clone(&self.revocation),
        )
        .with_alpn_protocols(vec![alpn.to_vec()])
    }
}

fn issue_leaf(ca: &ClusterCa, dns: &str, now: i64) -> IssuedCertificate {
    let req = LeafCertRequest::new(dns, now - 3600, now + 3600)
        .with_dns_san(dns)
        .with_server_auth(true)
        .with_client_auth(true);
    ca.issue_leaf(&req, KeyAlgorithm::Ed25519, &OsCsprng)
        .unwrap()
}

fn to_tls_identity(leaf: &IssuedCertificate) -> Arc<TlsIdentity> {
    Arc::new(
        TlsIdentity::from_pkcs8(
            vec![leaf.cert.der().to_vec()],
            leaf.key_pkcs8_der.as_ref().unwrap(),
        )
        .unwrap(),
    )
}

fn test_caps(transport_mask: u32) -> Capabilities {
    Capabilities {
        protocol_min: 1,
        protocol_max: PROTOCOL_VERSION,
        feature_flags: FeatureFlags::DATAGRAMS | FeatureFlags::CLASS_ISOLATION,
        max_frame_bytes: 16 * 1024 * 1024,
        max_concurrent_streams: 256,
        max_datagram_bytes: 1200,
        traffic_class: TrafficClass::Control,
        transport_mask,
        codec_mask: CodecFlags::RAW_BYTES,
        compression_mask: CompressionFlags::NONE,
    }
}

fn loopback_zero() -> SocketAddr {
    SocketAddr::from((Ipv4Addr::LOCALHOST, 0))
}

fn dial_target(addr: SocketAddr) -> DialTarget {
    DialTarget::Socket {
        addr,
        server_name: SERVER_DNS.to_string(),
    }
}

fn socket_addr(ep: &dyn Endpoint) -> SocketAddr {
    match ep.local_addr() {
        nexar_core::PeerAddr::Socket(addr) => addr,
        other => panic!("expected socket address, got {other:?}"),
    }
}

async fn establish_multiclass_pair(
    srv_primary: Arc<dyn Connection>,
    cli_primary: Arc<dyn Connection>,
    srv_bulk: Arc<dyn Connection>,
    cli_bulk: Arc<dyn Connection>,
    caps: &Capabilities,
    sid: SessionId,
) -> (Arc<Session>, Arc<Session>) {
    let cfg = SessionConfig {
        mode: SessionMode::MultiClass,
        ..SessionConfig::default()
    };
    let (srv_sess, cli_sess) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            Session::accept_single(srv_primary, caps, cfg),
            Session::dial_single(cli_primary, sid, caps, cfg),
        )
    })
    .await
    .unwrap();
    let (srv_sess, cli_sess) = (srv_sess.unwrap(), cli_sess.unwrap());

    let (srv_h, cli_h) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            handshake_listener(srv_bulk.as_ref(), caps, cfg.handshake_timeout),
            handshake_dialer(
                cli_bulk.as_ref(),
                sid,
                TrafficClass::Bulk,
                SessionConnRole::Secondary,
                caps,
                cfg.handshake_timeout,
            ),
        )
    })
    .await
    .unwrap();
    assert_eq!(srv_h.unwrap().traffic_class, TrafficClass::Bulk);
    assert_eq!(cli_h.unwrap().traffic_class, TrafficClass::Bulk);

    srv_sess
        .attach_connection(TrafficClass::Bulk, srv_bulk)
        .unwrap();
    cli_sess
        .attach_connection(TrafficClass::Bulk, cli_bulk)
        .unwrap();
    (srv_sess, cli_sess)
}

async fn run_physical_isolation_benchmark(srv: Arc<Session>, cli: Arc<Session>, label: &str) {
    assert!(cli.is_class_isolated(TrafficClass::Control));
    assert!(cli.is_class_isolated(TrafficClass::Bulk));

    let stop_bulk = Arc::new(AtomicBool::new(false));
    let srv_accept_loop = {
        let srv = Arc::clone(&srv);
        tokio::spawn(async move {
            while let Ok(incoming) = srv.accept_bi().await {
                tokio::spawn(async move {
                    let (mut send, mut recv) = incoming.stream.split();
                    while let Ok(chunk) = recv.read_exact(16).await {
                        if send.write_chunk(chunk).await.is_err() {
                            break;
                        }
                    }
                });
            }
        })
    };
    let srv_uni_drain = {
        let srv = Arc::clone(&srv);
        tokio::spawn(async move {
            while let Ok(mut incoming) = srv.accept_uni().await {
                tokio::spawn(async move {
                    while let Ok(Some(_)) = incoming.stream.read_chunk(BULK_CHUNK_BYTES).await {}
                });
            }
        })
    };

    // Saturate the Bulk connection continuously with multi-MiB chunks.
    let mut bulk_senders = Vec::new();
    for _ in 0..2 {
        let cli_c = Arc::clone(&cli);
        let stop_c = Arc::clone(&stop_bulk);
        bulk_senders.push(tokio::spawn(async move {
            let chunk = Bytes::from(vec![0xABu8; BULK_CHUNK_BYTES]);
            let mut s = cli_c
                .open_uni(TrafficClass::Bulk, Priority::BULK)
                .await
                .unwrap();
            while !stop_c.load(Ordering::Relaxed) {
                if s.write_chunk(chunk.clone()).await.is_err() {
                    break;
                }
            }
            let _ = s.finish().await;
        }));
    }

    tokio::time::sleep(Duration::from_millis(30)).await;

    let ctrl_stream = cli
        .open_bi(TrafficClass::Control, Priority::CRITICAL)
        .await
        .unwrap();
    let (mut ctrl_send, mut ctrl_recv) = ctrl_stream.split();
    let probe = Bytes::from_static(b"0123456789abcdef");

    for _ in 0..4 {
        ctrl_send.write_chunk(probe.clone()).await.unwrap();
        let reply = ctrl_recv.read_exact(16).await.unwrap();
        assert_eq!(reply, probe);
    }

    let mut samples = Vec::with_capacity(ECHO_SAMPLES);
    for _ in 0..ECHO_SAMPLES {
        let start = Instant::now();
        ctrl_send.write_chunk(probe.clone()).await.unwrap();
        let reply = ctrl_recv.read_exact(16).await.unwrap();
        samples.push(start.elapsed());
        assert_eq!(reply, probe);
    }
    let _ = ctrl_send.finish().await;
    stop_bulk.store(true, Ordering::Relaxed);
    for h in bulk_senders {
        let _ = h.await;
    }

    samples.sort();
    let p99_idx = ((samples.len() - 1) * 99) / 100;
    let p99 = samples[p99_idx];
    assert!(
        p99 < Duration::from_millis(10),
        "{label} control p99 latency {p99:?} exceeded 10ms under bulk saturation (samples max {:?})",
        samples[samples.len() - 1]
    );

    cli.close(0, "done");
    srv.close(0, "done");
    srv_accept_loop.abort();
    srv_uni_drain.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn quic_physical_class_isolation() {
    let fixture = TlsFixture::new();
    let srv_t = QuicTransport::new(fixture.server_cfg(ALPN_NEXAR_QUIC));
    let cli_t = QuicTransport::new(fixture.client_cfg(ALPN_NEXAR_QUIC));
    let ep = srv_t
        .bind_quic(loopback_zero(), TransportProfile::Datacenter)
        .unwrap();
    let target = dial_target(socket_addr(&ep));
    let caps = test_caps(TransportKind::Quic.bit());

    let (sp, cp) = tokio::join!(
        ep.accept(),
        cli_t.dial(target.clone(), TransportProfile::Datacenter)
    );
    let (sb, cb) = tokio::join!(
        ep.accept(),
        cli_t.dial(target, TransportProfile::Datacenter)
    );
    let (srv, cli) = establish_multiclass_pair(
        sp.unwrap(),
        cp.unwrap(),
        sb.unwrap(),
        cb.unwrap(),
        &caps,
        SessionId(11),
    )
    .await;
    run_physical_isolation_benchmark(srv, cli, "QUIC").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tcp_tls_physical_class_isolation() {
    let fixture = TlsFixture::new();
    let srv_t = TcpTlsTransport::new(fixture.server_cfg(ALPN_NEXAR_TCP));
    let cli_t = TcpTlsTransport::new(fixture.client_cfg(ALPN_NEXAR_TCP));
    let ep = srv_t
        .bind_tcp(loopback_zero(), TransportProfile::Datacenter)
        .await
        .unwrap();
    let target = dial_target(socket_addr(&ep));
    let caps = test_caps(TransportKind::TcpTls.bit());

    let (sp, cp) = tokio::join!(
        ep.accept(),
        cli_t.dial(target.clone(), TransportProfile::Datacenter)
    );
    let (sb, cb) = tokio::join!(
        ep.accept(),
        cli_t.dial(target, TransportProfile::Datacenter)
    );
    let (srv, cli) = establish_multiclass_pair(
        sp.unwrap(),
        cp.unwrap(),
        sb.unwrap(),
        cb.unwrap(),
        &caps,
        SessionId(12),
    )
    .await;
    run_physical_isolation_benchmark(srv, cli, "TCP/TLS").await;
}
