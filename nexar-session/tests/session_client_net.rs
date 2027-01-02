//! Loopback `TcpTlsTransport` reconnect, backoff, and shutdown regression tests for `SessionClient`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cyphr_core::{OsCsprng, ResourceLimits};
use cyphr_identity::{PeerIdentityVerifier, TrustPolicy};
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::{ClusterCa, LeafCertRequest};
use nexar_core::{
    AtomicMetrics, BindAddr, Capabilities, CodecFlags, CompressionFlags, DialTarget, Endpoint,
    FeatureFlags, NexarError, PROTOCOL_VERSION, PeerAddr, TrafficClass, Transport,
    TransportProfile,
};
use nexar_session::{
    BackoffPolicy, Session, SessionClient, SessionClientConfig, SessionConfig, SessionConnRole,
    SessionEvent, SessionMode, StaticEndpointResolver, handshake_listener_with_validator,
};
use nexar_sim::SimNetwork;
use nexar_transport::{
    ALPN_NEXAR_TCP, RevocationHub, TcpTlsTransport, TlsConfig, TlsIdentity, current_unix_secs,
};
use tokio::sync::broadcast;
use tokio::task::JoinHandle;

const TEST_TIMEOUT: Duration = Duration::from_secs(10);
const SERVER_DNS: &str = "server.nexar.local";
const CLIENT_DNS: &str = "client.nexar.local";

struct AcceptGuard {
    task: JoinHandle<()>,
    sessions: Arc<Mutex<Vec<Arc<Session>>>>,
}

impl AcceptGuard {
    fn spawn(ep: Box<dyn Endpoint>, caps: Capabilities, mode: SessionMode) -> Self {
        let sessions = Arc::new(Mutex::new(Vec::new()));
        let store = Arc::clone(&sessions);
        let task = tokio::spawn(async move {
            let cfg = SessionConfig {
                mode,
                ..SessionConfig::default()
            };
            while let Ok(conn) = ep.accept().await {
                let s = Arc::clone(&store);
                tokio::spawn(async move {
                    if let Ok(sess) = Session::accept_single(conn, &caps, cfg).await {
                        s.lock().unwrap().push(sess);
                    }
                });
            }
            ep.close();
        });
        Self { task, sessions }
    }

    async fn stop(self) {
        self.task.abort();
        let _ = self.task.await;
        let drained: Vec<Arc<Session>> = std::mem::take(&mut *self.sessions.lock().unwrap());
        for sess in drained {
            sess.close(0, "server restart");
        }
    }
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

fn fast_client_config() -> SessionClientConfig {
    SessionClientConfig {
        backoff: BackoffPolicy {
            initial: Duration::from_millis(20),
            max: Duration::from_millis(100),
            multiplier: 2,
            reset_after: Duration::from_millis(50),
            stop_on_auth_error: false,
        },
        liveness_interval: Duration::ZERO,
        ..SessionClientConfig::default()
    }
}

async fn next_event_matching(
    rx: &mut broadcast::Receiver<SessionEvent>,
    pred: impl Fn(&SessionEvent) -> bool,
) -> SessionEvent {
    tokio::time::timeout(TEST_TIMEOUT, async {
        loop {
            match rx.recv().await {
                Ok(ev) if pred(&ev) => return ev,
                Ok(_) => {}
                Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(err) => panic!("event stream closed before match: {err}"),
            }
        }
    })
    .await
    .expect("timed out waiting for matching SessionEvent")
}

#[tokio::test]
async fn tcp_tls_loopback_reconnect_and_shutdown_wakes_waiter() {
    let now = current_unix_secs();
    let ca = ClusterCa::generate(
        "nexar-test-ca",
        KeyAlgorithm::Ed25519,
        now - 3600,
        now + 3600,
        &OsCsprng,
    )
    .unwrap();
    let mk = |dns: &str| {
        let req = LeafCertRequest::new(dns, now - 1800, now + 1800)
            .with_dns_san(dns)
            .with_server_auth(true)
            .with_client_auth(true);
        let leaf = ca
            .issue_leaf(&req, KeyAlgorithm::Ed25519, &OsCsprng)
            .unwrap();
        Arc::new(
            TlsIdentity::from_pkcs8(
                vec![leaf.cert.der().to_vec()],
                leaf.key_pkcs8_der.as_ref().unwrap(),
            )
            .unwrap(),
        )
    };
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
    let srv_tls = TlsConfig::new(mk(SERVER_DNS), ver.clone(), rev.clone())
        .with_alpn_protocols(vec![ALPN_NEXAR_TCP.to_vec()]);
    let cli_tls =
        TlsConfig::new(mk(CLIENT_DNS), ver, rev).with_alpn_protocols(vec![ALPN_NEXAR_TCP.to_vec()]);
    let srv_tx = TcpTlsTransport::new(srv_tls);
    let cli_tx = Arc::new(TcpTlsTransport::new(cli_tls));

    let ep = srv_tx
        .bind(
            BindAddr::Socket(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))),
            TransportProfile::default(),
        )
        .await
        .unwrap();
    let addr = match ep.local_addr() {
        PeerAddr::Socket(a) => a,
        other => panic!("expected socket addr, got {other:?}"),
    };
    let ep_guard = AcceptGuard::spawn(ep, test_caps(u32::MAX), SessionMode::Single);

    let resolver = Arc::new(StaticEndpointResolver::from_targets(vec![
        DialTarget::Socket {
            addr,
            server_name: SERVER_DNS.into(),
        },
    ]));
    let client = SessionClient::start(
        cli_tx.clone(),
        resolver,
        test_caps(u32::MAX),
        fast_client_config(),
    )
    .unwrap();
    let mut events = client.subscribe_events();
    let s1 = tokio::time::timeout(TEST_TIMEOUT, client.wait_connected())
        .await
        .unwrap()
        .unwrap();
    let id1 = s1.session_id();

    ep_guard.stop().await;
    s1.close(0, "restart");
    let ep2 = srv_tx
        .bind(BindAddr::Socket(addr), TransportProfile::default())
        .await
        .unwrap();
    let _ep2_guard = AcceptGuard::spawn(ep2, test_caps(u32::MAX), SessionMode::Single);
    next_event_matching(
        &mut events,
        |e| matches!(e, SessionEvent::Connected { session_id, .. } if *session_id != id1),
    )
    .await;
    client.shutdown_wait().await;

    let dead_resolver = Arc::new(StaticEndpointResolver::from_targets(vec![]));
    let idle = SessionClient::start(
        cli_tx,
        dead_resolver,
        test_caps(u32::MAX),
        fast_client_config(),
    )
    .unwrap();
    idle.shutdown();
    let res = tokio::time::timeout(TEST_TIMEOUT, idle.wait_connected())
        .await
        .unwrap();
    assert!(matches!(res, Err(NexarError::Closed)));
    idle.shutdown_wait().await;
}

#[tokio::test]
async fn immediate_disconnect_schedules_backoff_and_force_reconnect_refreshes_session() {
    let net = SimNetwork::new(20);
    let ep = net
        .transport("srv")
        .bind(BindAddr::Sim("drop".into()), TransportProfile::default())
        .await
        .unwrap();
    let caps = test_caps(u32::MAX);
    let drop_srv = tokio::spawn(async move {
        if let Ok(conn) = ep.accept().await
            && let Ok(sess) = Session::accept_single(conn, &caps, SessionConfig::default()).await
        {
            sess.close(0, "instant drop");
        }
    });
    let mut drop_cfg = fast_client_config();
    drop_cfg.backoff.reset_after = Duration::from_secs(30);
    drop_cfg.backoff.initial = Duration::from_millis(80);
    drop_cfg.backoff.max = Duration::from_millis(200);
    let client = SessionClient::start(
        Arc::new(net.transport("cli")),
        Arc::new(StaticEndpointResolver::from_targets(vec![DialTarget::Sim(
            "drop".into(),
        )])),
        caps,
        drop_cfg,
    )
    .unwrap();
    let mut ev = client.subscribe_events();
    next_event_matching(&mut ev, |e| {
        matches!(
            e,
            SessionEvent::BackoffScheduled {
                auth_error: false,
                ..
            }
        )
    })
    .await;
    client.shutdown_wait().await;
    drop_srv.abort();

    let ep2 = net
        .transport("srv")
        .bind(BindAddr::Sim("ok".into()), TransportProfile::default())
        .await
        .unwrap();
    let srv2 = AcceptGuard::spawn(ep2, caps, SessionMode::Single);
    let mut max_cfg = fast_client_config();
    max_cfg.liveness_interval = Duration::MAX;
    max_cfg.liveness_timeout = Duration::MAX;
    let client2 = SessionClient::start(
        Arc::new(net.transport("cli")),
        Arc::new(StaticEndpointResolver::from_targets(vec![DialTarget::Sim(
            "ok".into(),
        )])),
        caps,
        max_cfg,
    )
    .unwrap();
    let mut ev2 = client2.subscribe_events();
    let id1 = tokio::time::timeout(TEST_TIMEOUT, client2.wait_connected())
        .await
        .unwrap()
        .unwrap()
        .session_id();
    client2.force_reconnect();
    next_event_matching(
        &mut ev2,
        |e| matches!(e, SessionEvent::Connected { session_id, .. } if *session_id != id1),
    )
    .await;
    client2.shutdown_wait().await;
    srv2.stop().await;
}

#[tokio::test]
async fn shutdown_during_secondary_attach_completes_promptly_and_clears_gauge() {
    let net = SimNetwork::new(21);
    let ep = net
        .transport("srv")
        .bind(BindAddr::Sim("mc".into()), TransportProfile::default())
        .await
        .unwrap();
    let caps = test_caps(u32::MAX);
    let sessions = Arc::new(Mutex::new(Vec::new()));
    let store = Arc::clone(&sessions);
    let srv = tokio::spawn(async move {
        while let Ok(conn) = ep.accept().await {
            let s = Arc::clone(&store);
            tokio::spawn(async move {
                let res = handshake_listener_with_validator(
                    conn.as_ref(),
                    &caps,
                    Duration::from_secs(10),
                    |hello| {
                        if hello.role == SessionConnRole::Secondary {
                            Err((nexar_session::RejectCode::Internal, "stall".into()))
                        } else {
                            Ok(())
                        }
                    },
                );
                if let Ok(outcome) = res.await
                    && let Ok(sess) = Session::new_primary(
                        outcome.session_id,
                        conn,
                        outcome.negotiated,
                        SessionConfig {
                            mode: SessionMode::MultiClass,
                            ..SessionConfig::default()
                        },
                    )
                {
                    s.lock().unwrap().push(sess);
                }
            });
        }
    });
    let metrics = Arc::new(AtomicMetrics::new());
    let mut cfg = fast_client_config();
    cfg.metrics = metrics.clone();
    cfg.session.mode = SessionMode::MultiClass;
    cfg.secondary_classes = vec![
        TrafficClass::Bulk,
        TrafficClass::Data,
        TrafficClass::Telemetry,
    ];
    let client = SessionClient::start(
        Arc::new(net.transport("cli")),
        Arc::new(StaticEndpointResolver::from_targets(vec![DialTarget::Sim(
            "mc".into(),
        )])),
        caps,
        cfg,
    )
    .unwrap();
    let _ = tokio::time::timeout(TEST_TIMEOUT, client.wait_connected())
        .await
        .unwrap()
        .unwrap();
    tokio::time::timeout(Duration::from_secs(1), client.shutdown_wait())
        .await
        .unwrap();
    assert_eq!(metrics.snapshot().active_sessions, 0);
    srv.abort();
}
