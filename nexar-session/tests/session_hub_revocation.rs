//! Live `PeerId` and CRL revocation eviction tests for [`SessionHub`].

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use cyphr_core::{OsCsprng, ResourceLimits};
use cyphr_identity::{PeerId, PeerIdentityVerifier, TrustPolicy};
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::{ClusterCa, CrlFreshnessPolicy, LeafCertRequest};
use nexar_core::{
    AtomicMetrics, BindAddr, Capabilities, CodecFlags, CompressionFlags, DialTarget, FeatureFlags,
    PROTOCOL_VERSION, PeerAddr, PeerClaims, SessionId, TrafficClass, Transport, TransportProfile,
};
use nexar_session::{
    AdmissionConfig, BackoffPolicy, HubEvent, REVOKED_CLOSE_CODE, RateLimitConfig, Session,
    SessionClient, SessionClientConfig, SessionConfig, SessionEvent, SessionHub, SessionHubConfig,
    StaticEndpointResolver,
};
use nexar_sim::SimNetwork;
use nexar_transport::{
    ALPN_NEXAR_QUIC, ALPN_NEXAR_TCP, QuicTransport, RevocationHub, TcpTlsTransport, TlsConfig,
    TlsIdentity, current_unix_secs,
};
use tokio::sync::broadcast;

const TEST_TIMEOUT: Duration = Duration::from_secs(10);
const SERVER_DNS: &str = "hub.nexar.local";
const CLIENT_DNS: &str = "node.nexar.local";

fn caps() -> Capabilities {
    Capabilities {
        protocol_min: 1,
        protocol_max: PROTOCOL_VERSION,
        feature_flags: FeatureFlags::DATAGRAMS | FeatureFlags::CLASS_ISOLATION,
        max_frame_bytes: 4 * 1024 * 1024,
        max_concurrent_streams: 64,
        max_datagram_bytes: 1200,
        traffic_class: TrafficClass::Control,
        transport_mask: u32::MAX,
        codec_mask: CodecFlags::RAW_BYTES,
        compression_mask: CompressionFlags::NONE,
    }
}

fn unlimited_admission() -> AdmissionConfig {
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

async fn dial_primary(
    transport: &dyn Transport,
    target: DialTarget,
    sid: u128,
) -> nexar_core::Result<Arc<Session>> {
    let conn = transport.dial(target, TransportProfile::default()).await?;
    Session::dial_single(conn, SessionId(sid), &caps(), SessionConfig::fleet()).await
}

async fn next_event(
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

struct TlsFixture {
    now: i64,
    ca: ClusterCa,
    rev: Arc<RevocationHub>,
    srv_tx: TcpTlsTransport,
    cli_tx: TcpTlsTransport,
    cli_peer_id: PeerId,
    cli_serial: Vec<u8>,
}

fn build_tls_fixture() -> TlsFixture {
    let now = current_unix_secs();
    let ca = ClusterCa::generate(
        "hub-test-ca",
        KeyAlgorithm::Ed25519,
        now - 3600,
        now + 3600,
        &OsCsprng,
    )
    .unwrap();
    let issue = |dns: &str| {
        let req = LeafCertRequest::new(dns, now - 1800, now + 1800)
            .with_dns_san(dns)
            .with_server_auth(true)
            .with_client_auth(true);
        ca.issue_leaf(&req, KeyAlgorithm::Ed25519, &OsCsprng)
            .unwrap()
    };
    let srv_leaf = issue(SERVER_DNS);
    let cli_leaf = issue(CLIENT_DNS);
    let cli_peer_id = PeerId::from_spki_sha256(cli_leaf.cert.spki_sha256());
    let cli_serial = cli_leaf.cert.serial_bytes().to_vec();

    let srv_id = Arc::new(
        TlsIdentity::from_pkcs8(
            vec![srv_leaf.cert.der().to_vec()],
            srv_leaf.key_pkcs8_der.as_ref().unwrap(),
        )
        .unwrap(),
    );
    let cli_id = Arc::new(
        TlsIdentity::from_pkcs8(
            vec![cli_leaf.cert.der().to_vec()],
            cli_leaf.key_pkcs8_der.as_ref().unwrap(),
        )
        .unwrap(),
    );
    let rev = Arc::new(RevocationHub::empty());
    let ver = Arc::new(
        PeerIdentityVerifier::new(
            TrustPolicy::PrivateCa {
                anchors: vec![ca.trust_anchor()],
            },
            ResourceLimits::default(),
        )
        .unwrap()
        .with_crl_store(rev.crl_store()),
    );
    let srv_tls = TlsConfig::new(srv_id, Arc::clone(&ver), Arc::clone(&rev))
        .with_alpn_protocols(vec![ALPN_NEXAR_TCP.to_vec()]);
    let cli_tls = TlsConfig::new(cli_id, ver, Arc::clone(&rev))
        .with_alpn_protocols(vec![ALPN_NEXAR_TCP.to_vec()]);

    TlsFixture {
        now,
        ca,
        rev,
        srv_tx: TcpTlsTransport::new(srv_tls),
        cli_tx: TcpTlsTransport::new(cli_tls),
        cli_peer_id,
        cli_serial,
    }
}

#[tokio::test]
async fn live_peer_and_crl_revocation_evict_under_100ms() {
    // Part 0: SimTransport live PeerId revocation.
    let net = SimNetwork::new(9);
    let sim_rev = Arc::new(RevocationHub::empty());
    let sim_ep = net
        .transport("sim-rev")
        .bind(BindAddr::Sim("sim-rev".into()), TransportProfile::default())
        .await
        .unwrap();
    let mut sim_cfg = SessionHubConfig::new(caps());
    sim_cfg.admission = unlimited_admission();
    sim_cfg.revocation = Some(Arc::clone(&sim_rev));
    let sim_hub = SessionHub::start(sim_ep, sim_cfg).unwrap();
    let mut sim_events = sim_hub.subscribe_events();
    let sim_peer_id = PeerId::from_spki_sha256([0x55; 32]);
    let sim_cli = net.transport_with_claims("sim-cli", PeerClaims::from_peer_id(sim_peer_id));
    let sim_s = dial_primary(&sim_cli, DialTarget::Sim("sim-rev".into()), 50)
        .await
        .unwrap();
    next_event(&mut sim_events, |e| {
        matches!(e, HubEvent::SessionOpened { .. })
    })
    .await;
    let sim_hub_s = sim_hub.primary_session(&sim_peer_id).unwrap();
    let t_sim = Instant::now();
    sim_rev.revoke_peer(sim_peer_id);
    assert!(
        tokio::time::timeout(Duration::from_millis(100), sim_hub_s.closed())
            .await
            .unwrap()
            .is_revoked()
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(100), sim_s.closed())
            .await
            .unwrap()
            .to_string()
            .contains(&REVOKED_CLOSE_CODE.to_string())
    );
    assert!(t_sim.elapsed() < Duration::from_millis(100));
    assert!(
        dial_primary(&sim_cli, DialTarget::Sim("sim-rev".into()), 51)
            .await
            .is_err()
    );
    sim_hub.drain(Duration::from_secs(1)).await;

    // Part A & B: Real TcpTlsTransport live PeerId and CRL revocation.
    let f = build_tls_fixture();
    let ep = f
        .srv_tx
        .bind(
            BindAddr::Socket(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))),
            TransportProfile::default(),
        )
        .await
        .unwrap();
    let PeerAddr::Socket(addr) = ep.local_addr() else {
        panic!("expected socket addr");
    };
    let metrics = Arc::new(AtomicMetrics::new());
    let mut cfg = SessionHubConfig::new(caps());
    cfg.admission = unlimited_admission();
    cfg.revocation = Some(Arc::clone(&f.rev));
    cfg.metrics = metrics.clone();
    let hub = SessionHub::start(ep, cfg).unwrap();
    let mut events = hub.subscribe_events();
    let target = DialTarget::Socket {
        addr,
        server_name: SERVER_DNS.into(),
    };

    let s1 = dial_primary(&f.cli_tx, target.clone(), 100).await.unwrap();
    next_event(&mut events, |e| matches!(e, HubEvent::SessionOpened { .. })).await;
    let hub_s1 = hub.primary_session(&f.cli_peer_id).unwrap();
    let t0 = Instant::now();
    f.rev.revoke_peer(f.cli_peer_id);
    assert!(
        tokio::time::timeout(Duration::from_millis(100), hub_s1.closed())
            .await
            .expect("PeerId eviction > 100ms")
            .is_revoked()
    );
    let _ = tokio::time::timeout(Duration::from_millis(100), s1.closed())
        .await
        .expect("client close > 100ms");
    assert!(t0.elapsed() < Duration::from_millis(100));
    // Reconnect via dial_primary so the session handshake observes the server's TLS 1.3 alert.
    assert!(dial_primary(&f.cli_tx, target.clone(), 102).await.is_err());

    f.rev.unrevoke_peer(&f.cli_peer_id);
    let s2 = dial_primary(&f.cli_tx, target.clone(), 101).await.unwrap();
    next_event(&mut events, |e| matches!(e, HubEvent::SessionOpened { .. })).await;
    let hub_s2 = hub.primary_session(&f.cli_peer_id).unwrap();
    let crl_der =
        f.ca.issue_crl_der(1, &[(f.cli_serial, f.now - 10)], f.now - 60, f.now + 60)
            .unwrap();
    let t1 = Instant::now();
    f.rev
        .ingest_crl_der(
            &crl_der,
            &f.ca.trust_anchor(),
            f.now,
            CrlFreshnessPolicy::Strict,
            &ResourceLimits::default(),
        )
        .unwrap();
    assert!(
        tokio::time::timeout(Duration::from_millis(100), hub_s2.closed())
            .await
            .expect("CRL eviction > 100ms")
            .is_revoked()
    );
    let _ = tokio::time::timeout(Duration::from_millis(100), s2.closed())
        .await
        .expect("client CRL close > 100ms");
    assert!(t1.elapsed() < Duration::from_millis(100));
    assert!(dial_primary(&f.cli_tx, target, 103).await.is_err());
    assert!(metrics.snapshot().revocations >= 2);
    hub.drain(Duration::from_secs(1)).await;
    assert_eq!(metrics.snapshot().active_sessions, 0);
}

#[tokio::test]
async fn intermediate_cert_peer_revocation_evicts_under_100ms() {
    let now = current_unix_secs();
    let ca = ClusterCa::generate(
        "inter-test-ca",
        KeyAlgorithm::Ed25519,
        now - 3600,
        now + 3600,
        &OsCsprng,
    )
    .unwrap();
    let leaf = ca
        .issue_leaf(
            &LeafCertRequest::new("leaf.nexar.local", now - 1800, now + 1800)
                .with_dns_san("leaf.nexar.local")
                .with_client_auth(true),
            KeyAlgorithm::Ed25519,
            &OsCsprng,
        )
        .unwrap();
    let inter = ca
        .issue_leaf(
            &LeafCertRequest::new("inter.nexar.local", now - 1800, now + 1800)
                .with_dns_san("inter.nexar.local")
                .with_client_auth(true),
            KeyAlgorithm::Ed25519,
            &OsCsprng,
        )
        .unwrap();
    let leaf_peer_id = PeerId::from_spki_sha256(leaf.cert.spki_sha256());
    let inter_peer_id = PeerId::from_spki_sha256(inter.cert.spki_sha256());
    let claims = PeerClaims::from_peer_id(leaf_peer_id).with_cert_chain_der(vec![
        Bytes::copy_from_slice(leaf.cert.der()),
        Bytes::copy_from_slice(inter.cert.der()),
    ]);

    let net = SimNetwork::new(42);
    let rev = Arc::new(RevocationHub::empty());
    let ep = net
        .transport("inter-hub")
        .bind(
            BindAddr::Sim("inter-hub".into()),
            TransportProfile::default(),
        )
        .await
        .unwrap();
    let metrics = Arc::new(AtomicMetrics::new());
    let mut cfg = SessionHubConfig::new(caps());
    cfg.admission = unlimited_admission();
    cfg.revocation = Some(Arc::clone(&rev));
    cfg.metrics = metrics.clone();
    let hub = SessionHub::start(ep, cfg).unwrap();
    let mut events = hub.subscribe_events();

    let cli = net.transport_with_claims("leaf-cli", claims);
    let cli_s = dial_primary(&cli, DialTarget::Sim("inter-hub".into()), 300)
        .await
        .unwrap();
    next_event(&mut events, |e| matches!(e, HubEvent::SessionOpened { .. })).await;
    let hub_s = hub.primary_session(&leaf_peer_id).unwrap();

    let t0 = Instant::now();
    rev.revoke_peer(inter_peer_id);
    assert!(
        tokio::time::timeout(Duration::from_millis(100), hub_s.closed())
            .await
            .expect("intermediate revocation > 100ms")
            .is_revoked()
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(100), cli_s.closed())
            .await
            .expect("client close > 100ms")
            .to_string()
            .contains(&REVOKED_CLOSE_CODE.to_string())
    );
    assert!(t0.elapsed() < Duration::from_millis(100));
    assert_eq!(hub.session_count(), 0);
    assert_eq!(metrics.snapshot().active_sessions, 0);
    assert!(
        dial_primary(&cli, DialTarget::Sim("inter-hub".into()), 301)
            .await
            .is_err()
    );
    hub.drain(Duration::from_secs(1)).await;
}

#[tokio::test]
async fn quic_session_client_stops_on_revoked_cert_without_retry() {
    let now = current_unix_secs();
    let ca = ClusterCa::generate(
        "quic-rev-ca",
        KeyAlgorithm::Ed25519,
        now - 3600,
        now + 3600,
        &OsCsprng,
    )
    .unwrap();
    let issue = |dns: &str| {
        let req = LeafCertRequest::new(dns, now - 1800, now + 1800)
            .with_dns_san(dns)
            .with_server_auth(true)
            .with_client_auth(true);
        ca.issue_leaf(&req, KeyAlgorithm::Ed25519, &OsCsprng)
            .unwrap()
    };
    let srv_leaf = issue(SERVER_DNS);
    let cli_leaf = issue(CLIENT_DNS);
    let cli_peer_id = PeerId::from_spki_sha256(cli_leaf.cert.spki_sha256());

    let mk_id = |leaf: &cyphr_pki::IssuedCertificate| {
        Arc::new(
            TlsIdentity::from_pkcs8(
                vec![leaf.cert.der().to_vec()],
                leaf.key_pkcs8_der.as_ref().unwrap(),
            )
            .unwrap(),
        )
    };
    let srv_id = mk_id(&srv_leaf);
    let cli_id = mk_id(&cli_leaf);
    let rev = Arc::new(RevocationHub::empty());
    let ver = Arc::new(
        PeerIdentityVerifier::new(
            TrustPolicy::PrivateCa {
                anchors: vec![ca.trust_anchor()],
            },
            ResourceLimits::default(),
        )
        .unwrap()
        .with_crl_store(rev.crl_store()),
    );
    let srv_tls = TlsConfig::new(srv_id, Arc::clone(&ver), Arc::clone(&rev))
        .with_alpn_protocols(vec![ALPN_NEXAR_QUIC.to_vec()]);
    let cli_tls = TlsConfig::new(cli_id, ver, Arc::clone(&rev))
        .with_alpn_protocols(vec![ALPN_NEXAR_QUIC.to_vec()]);

    let srv_tx = QuicTransport::new(srv_tls);
    let cli_tx: Arc<dyn Transport> = Arc::new(QuicTransport::new(cli_tls));

    let ep = srv_tx
        .bind(
            BindAddr::Socket(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))),
            TransportProfile::default(),
        )
        .await
        .unwrap();
    let PeerAddr::Socket(addr) = ep.local_addr() else {
        panic!("expected socket addr");
    };
    let mut hub_cfg = SessionHubConfig::new(caps());
    hub_cfg.admission = unlimited_admission();
    hub_cfg.revocation = Some(Arc::clone(&rev));
    let hub = SessionHub::start(ep, hub_cfg).unwrap();

    // Revoke client before it connects.
    rev.revoke_peer(cli_peer_id);

    let resolver = Arc::new(StaticEndpointResolver::from_targets(vec![
        DialTarget::Socket {
            addr,
            server_name: SERVER_DNS.into(),
        },
    ]));
    let metrics = Arc::new(AtomicMetrics::new());
    let client_cfg = SessionClientConfig {
        session: SessionConfig::fleet(),
        backoff: BackoffPolicy {
            stop_on_auth_error: true,
            ..BackoffPolicy::default()
        },
        metrics: metrics.clone(),
        ..SessionClientConfig::default()
    };
    let client = SessionClient::start_active(cli_tx, resolver, caps(), client_cfg).unwrap();
    let mut events = client.subscribe_events();

    let mut saw_auth_rejected = false;
    let mut saw_backoff = false;
    let mut saw_stopped = false;
    tokio::time::timeout(TEST_TIMEOUT, async {
        loop {
            match events.recv().await {
                Ok(SessionEvent::AuthRejected { .. }) => saw_auth_rejected = true,
                Ok(SessionEvent::BackoffScheduled { .. }) => saw_backoff = true,
                Ok(SessionEvent::Stopped) => {
                    saw_stopped = true;
                    break;
                }
                Ok(_) | Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(err) => panic!("client event channel closed: {err}"),
            }
        }
    })
    .await
    .expect("SessionClient must fail fast on revoked QUIC cert");

    assert!(saw_auth_rejected, "expected SessionEvent::AuthRejected");
    assert!(saw_stopped, "expected SessionEvent::Stopped");
    assert!(
        !saw_backoff,
        "expected no backoff retry on fatal auth error"
    );
    assert!(metrics.snapshot().auth_errors >= 1);

    client.shutdown_wait().await;
    hub.drain(Duration::from_secs(1)).await;
}
