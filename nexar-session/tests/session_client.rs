//! Integration tests for `SessionClient` on `SimNetwork` (recovery, failover, liveness, auth, multiclass).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nexar_core::{
    AtomicMetrics, BindAddr, BoxFuture, Capabilities, CodecFlags, CompressionFlags, Connection,
    DialTarget, Endpoint, FeatureFlags, NexarError, PROTOCOL_VERSION, Result, TrafficClass,
    Transport, TransportKind, TransportProfile,
};
use nexar_session::{
    BackoffPolicy, LivenessProbe, RejectCode, SeededRng, Session, SessionClient,
    SessionClientConfig, SessionConfig, SessionConnRole, SessionEvent, SessionMode,
    StaticEndpointResolver, handshake_listener_with_validator,
};
use nexar_sim::SimNetwork;
use tokio::sync::broadcast;
use tokio::task::JoinHandle;

const TEST_TIMEOUT: Duration = Duration::from_secs(10);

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
async fn sim_link_kill_and_recovery_reconnects_with_fresh_session_id() {
    let net = SimNetwork::new(1);
    let srv_ep = net
        .transport("server")
        .bind(BindAddr::Sim("srv".into()), TransportProfile::default())
        .await
        .unwrap();
    let _srv = AcceptGuard::spawn(srv_ep, test_caps(u32::MAX), SessionMode::Single);

    let metrics = Arc::new(AtomicMetrics::new());
    let mut cfg = fast_client_config();
    cfg.metrics = metrics.clone();
    let resolver = Arc::new(StaticEndpointResolver::from_targets(vec![DialTarget::Sim(
        "srv".into(),
    )]));
    let client = SessionClient::start(
        Arc::new(net.transport("client")),
        resolver,
        test_caps(u32::MAX),
        cfg,
    )
    .unwrap();
    let mut events = client.subscribe_events();

    let id1 = tokio::time::timeout(TEST_TIMEOUT, client.wait_connected())
        .await
        .unwrap()
        .unwrap()
        .session_id();
    net.faults().partition("client", "server");
    net.kill_node_connections("client");
    next_event_matching(
        &mut events,
        |e| matches!(e, SessionEvent::Disconnected { session_id, .. } if *session_id == id1),
    )
    .await;

    net.faults().heal("client", "server");
    let ev = next_event_matching(
        &mut events,
        |e| matches!(e, SessionEvent::Connected { session_id, .. } if *session_id != id1),
    )
    .await;
    assert!(matches!(ev, SessionEvent::Connected { session_id, .. } if session_id != id1));
    assert!(metrics.snapshot().reconnects >= 1);
    client.shutdown_wait().await;
}

#[tokio::test]
async fn endpoint_restart_reconnects_cleanly() {
    let net = SimNetwork::new(2);
    let srv_tx = net.transport("srv");
    let ep1 = srv_tx
        .bind(BindAddr::Sim("a".into()), TransportProfile::default())
        .await
        .unwrap();
    let srv1 = AcceptGuard::spawn(ep1, test_caps(u32::MAX), SessionMode::Single);

    let resolver = Arc::new(StaticEndpointResolver::from_targets(vec![DialTarget::Sim(
        "a".into(),
    )]));
    let client = SessionClient::start(
        Arc::new(net.transport("cli")),
        resolver,
        test_caps(u32::MAX),
        fast_client_config(),
    )
    .unwrap();
    let mut events = client.subscribe_events();

    let id1 = tokio::time::timeout(TEST_TIMEOUT, client.wait_connected())
        .await
        .unwrap()
        .unwrap()
        .session_id();
    srv1.stop().await;
    net.kill_node_connections("srv");
    next_event_matching(&mut events, |e| {
        matches!(e, SessionEvent::Disconnected { .. })
    })
    .await;

    let ep2 = srv_tx
        .bind(BindAddr::Sim("a".into()), TransportProfile::default())
        .await
        .unwrap();
    let _srv2 = AcceptGuard::spawn(ep2, test_caps(u32::MAX), SessionMode::Single);
    next_event_matching(
        &mut events,
        |e| matches!(e, SessionEvent::Connected { session_id, .. } if *session_id != id1),
    )
    .await;
    client.shutdown_wait().await;
}

#[tokio::test]
async fn multi_endpoint_failover_connects_within_single_cycle_before_backoff() {
    let net = SimNetwork::new(3);
    let ep_b = net
        .transport("srv-b")
        .bind(BindAddr::Sim("b".into()), TransportProfile::default())
        .await
        .unwrap();
    let _srv_b = AcceptGuard::spawn(ep_b, test_caps(u32::MAX), SessionMode::Single);

    let mut cfg = fast_client_config();
    cfg.backoff.initial = Duration::from_secs(30);
    cfg.backoff.max = Duration::from_secs(60);
    let resolver = Arc::new(StaticEndpointResolver::from_targets(vec![
        DialTarget::Sim("missing-a".into()),
        DialTarget::Sim("b".into()),
    ]));
    let client = SessionClient::start(
        Arc::new(net.transport("cli")),
        resolver,
        test_caps(u32::MAX),
        cfg,
    )
    .unwrap();
    let mut events = client.subscribe_events();

    assert!(
        !tokio::time::timeout(Duration::from_secs(2), client.wait_connected())
            .await
            .unwrap()
            .unwrap()
            .is_closed()
    );
    let ev =
        next_event_matching(&mut events, |e| matches!(e, SessionEvent::Connected { .. })).await;
    assert!(matches!(
        ev,
        SessionEvent::Connected {
            endpoint: DialTarget::Sim(ref name),
            ..
        } if name == "b"
    ));
    client.shutdown_wait().await;
}

struct MockFailProbe {
    fail: AtomicBool,
    calls: AtomicUsize,
}

impl LivenessProbe for MockFailProbe {
    fn probe<'a>(&'a self, _session: &'a Arc<Session>) -> BoxFuture<'a, Result<Duration>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let should_fail = self.fail.load(Ordering::Relaxed);
        Box::pin(async move {
            if should_fail {
                Err(NexarError::transport("synthetic probe failure"))
            } else {
                Ok(Duration::from_millis(1))
            }
        })
    }
}

#[tokio::test]
async fn liveness_failure_triggers_disconnect_and_reconnect() {
    let net = SimNetwork::new(4);
    let ep = net
        .transport("srv")
        .bind(BindAddr::Sim("srv".into()), TransportProfile::default())
        .await
        .unwrap();
    let _srv = AcceptGuard::spawn(ep, test_caps(u32::MAX), SessionMode::Single);

    let mut cfg = fast_client_config();
    cfg.liveness_interval = Duration::from_millis(25);
    cfg.liveness_timeout = Duration::from_millis(50);
    cfg.max_missed_probes = 2;

    let probe = Arc::new(MockFailProbe {
        fail: AtomicBool::new(true),
        calls: AtomicUsize::new(0),
    });
    let resolver = Arc::new(StaticEndpointResolver::from_targets(vec![DialTarget::Sim(
        "srv".into(),
    )]));
    let client = SessionClient::start_with_probe_and_rng(
        Arc::new(net.transport("cli")),
        resolver,
        test_caps(u32::MAX),
        cfg,
        probe.clone(),
        Arc::new(SeededRng::new(11)),
    )
    .unwrap();
    let mut events = client.subscribe_events();

    let id1 = tokio::time::timeout(TEST_TIMEOUT, client.wait_connected())
        .await
        .unwrap()
        .unwrap()
        .session_id();
    next_event_matching(&mut events, |e| {
        matches!(
            e,
            SessionEvent::LivenessFailed {
                missed_probes: 2,
                ..
            }
        )
    })
    .await;
    probe.fail.store(false, Ordering::Relaxed);

    next_event_matching(
        &mut events,
        |e| matches!(e, SessionEvent::Connected { session_id, .. } if *session_id != id1),
    )
    .await;
    client.shutdown_wait().await;
}

struct AuthRejectTransport;

impl Transport for AuthRejectTransport {
    fn kind(&self) -> TransportKind {
        TransportKind::TcpTls
    }

    fn bind<'a>(
        &'a self,
        _addr: BindAddr,
        _profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Box<dyn Endpoint>>> {
        Box::pin(async { Err(NexarError::Unsupported { feature: "bind" }) })
    }

    fn dial<'a>(
        &'a self,
        _target: DialTarget,
        _profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Arc<dyn Connection>>> {
        Box::pin(async { Err(NexarError::AuthFailed("bad cert".into())) })
    }
}

#[tokio::test]
async fn auth_rejection_stop_and_retry_modes() {
    let resolver = Arc::new(StaticEndpointResolver::from_targets(vec![DialTarget::Sim(
        "auth".into(),
    )]));

    let mut stop_cfg = fast_client_config();
    stop_cfg.backoff.stop_on_auth_error = true;
    let client_stop = SessionClient::start(
        Arc::new(AuthRejectTransport),
        resolver.clone(),
        test_caps(u32::MAX),
        stop_cfg,
    )
    .unwrap();
    let mut events = client_stop.subscribe_events();
    let wait_res = tokio::time::timeout(TEST_TIMEOUT, client_stop.wait_connected())
        .await
        .unwrap();
    assert!(matches!(wait_res, Err(NexarError::Closed)));
    next_event_matching(&mut events, |e| {
        matches!(e, SessionEvent::AuthRejected { .. })
    })
    .await;
    client_stop.shutdown_wait().await;

    let mut retry_cfg = fast_client_config();
    retry_cfg.backoff.stop_on_auth_error = false;
    let client_retry = SessionClient::start(
        Arc::new(AuthRejectTransport),
        resolver,
        test_caps(u32::MAX),
        retry_cfg,
    )
    .unwrap();
    let mut retry_events = client_retry.subscribe_events();
    next_event_matching(&mut retry_events, |e| {
        matches!(
            e,
            SessionEvent::BackoffScheduled {
                auth_error: true,
                ..
            }
        )
    })
    .await;
    client_retry.shutdown_wait().await;
}

#[tokio::test]
async fn multiclass_secondary_failure_keeps_primary_alive() {
    let net = SimNetwork::new(5);
    let ep = net
        .transport("srv")
        .bind(BindAddr::Sim("srv".into()), TransportProfile::default())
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
                    Duration::from_secs(5),
                    |hello| {
                        if hello.role == SessionConnRole::Secondary {
                            Err((
                                RejectCode::InvalidSessionBinding,
                                "secondary rejected".into(),
                            ))
                        } else {
                            Ok(())
                        }
                    },
                )
                .await;
                if let Ok(outcome) = res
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

    let mut cfg = fast_client_config();
    cfg.session.mode = SessionMode::MultiClass;
    cfg.secondary_classes = vec![TrafficClass::Bulk];
    let resolver = Arc::new(StaticEndpointResolver::from_targets(vec![DialTarget::Sim(
        "srv".into(),
    )]));
    let client = SessionClient::start(Arc::new(net.transport("cli")), resolver, caps, cfg).unwrap();
    let mut events = client.subscribe_events();

    let session = tokio::time::timeout(TEST_TIMEOUT, client.wait_connected())
        .await
        .unwrap()
        .unwrap();
    next_event_matching(&mut events, |e| {
        matches!(
            e,
            SessionEvent::SecondaryAttachFailed {
                class: TrafficClass::Bulk,
                ..
            }
        )
    })
    .await;
    assert!(!session.is_closed());
    client.shutdown_wait().await;
    srv.abort();
}
