//! Integration tests for [`SessionHub`] routing, rate limits, and graceful drain.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::sync::Arc;
use std::time::Duration;

use cyphr_identity::PeerId;
use nexar_core::{
    AtomicMetrics, BindAddr, Capabilities, CodecFlags, CompressionFlags, DialTarget, FeatureFlags,
    NexarError, PROTOCOL_VERSION, PeerClaims, SessionId, TrafficClass, Transport, TransportProfile,
};
use nexar_session::{
    AdmissionConfig, DRAIN_CLOSE_CODE, HubEvent, PerPeerLimitPolicy, REPLACED_CLOSE_CODE,
    RateLimitConfig, Session, SessionConfig, SessionConnRole, SessionHub, SessionHubConfig,
    SessionMode, handshake_dialer,
};
use nexar_sim::SimNetwork;
use tokio::sync::broadcast;

const TEST_TIMEOUT: Duration = Duration::from_secs(10);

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

#[tokio::test]
async fn multiclass_secondary_routing_and_hijack_rejection() {
    let net = SimNetwork::new(1);
    let hub_ep = net
        .transport("hub")
        .bind(BindAddr::Sim("hub".into()), TransportProfile::default())
        .await
        .unwrap();
    let metrics = Arc::new(AtomicMetrics::new());
    let mut cfg = SessionHubConfig::new(caps());
    cfg.session_config = SessionConfig {
        mode: SessionMode::MultiClass,
        ..SessionConfig::fleet()
    };
    cfg.admission = unlimited_admission();
    cfg.metrics = metrics.clone();
    let hub = SessionHub::start(hub_ep, cfg).unwrap();
    let mut events = hub.subscribe_events();

    let owner = net.transport_with_claims(
        "owner",
        PeerClaims::from_peer_id(PeerId::from_spki_sha256([0x11; 32])),
    );
    let attacker = net.transport_with_claims(
        "attacker",
        PeerClaims::from_peer_id(PeerId::from_spki_sha256([0x22; 32])),
    );

    let sid = SessionId(42);
    let c_ctrl = owner
        .dial(DialTarget::Sim("hub".into()), TransportProfile::default())
        .await
        .unwrap();
    let cli_session = Session::dial_single(
        c_ctrl,
        sid,
        &caps(),
        SessionConfig {
            mode: SessionMode::MultiClass,
            ..SessionConfig::fleet()
        },
    )
    .await
    .unwrap();
    next_event(
        &mut events,
        |e| matches!(e, HubEvent::SessionOpened { session_id, .. } if *session_id == sid),
    )
    .await;

    let c_bulk = owner
        .dial(DialTarget::Sim("hub".into()), TransportProfile::default())
        .await
        .unwrap();
    handshake_dialer(
        c_bulk.as_ref(),
        sid,
        TrafficClass::Bulk,
        SessionConnRole::Secondary,
        &caps(),
        Duration::from_secs(5),
    )
    .await
    .unwrap();
    next_event(&mut events, |e| {
        matches!(
            e,
            HubEvent::SecondaryAttached {
                session_id,
                traffic_class: TrafficClass::Bulk,
                ..
            } if *session_id == sid
        )
    })
    .await;
    assert!(
        hub.get_session(sid)
            .unwrap()
            .is_class_isolated(TrafficClass::Bulk)
    );

    // Different PeerId trying to hijack the existing session ID must be rejected.
    let hijack_conn = attacker
        .dial(DialTarget::Sim("hub".into()), TransportProfile::default())
        .await
        .unwrap();
    let err = handshake_dialer(
        hijack_conn.as_ref(),
        sid,
        TrafficClass::Data,
        SessionConnRole::Secondary,
        &caps(),
        Duration::from_secs(5),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, NexarError::IdentityMismatch(_)));
    assert_eq!(metrics.snapshot().auth_errors, 1);

    cli_session.close(0, "done");
    hub.drain(Duration::from_secs(2)).await;
    assert_eq!(hub.session_count(), 0);
    assert_eq!(metrics.snapshot().active_sessions, 0);
}

#[tokio::test]
async fn admission_rate_limits_and_per_peer_policies() {
    let net = SimNetwork::new(2);
    let ep_ip = net
        .transport("ip-hub")
        .bind(BindAddr::Sim("ip-hub".into()), TransportProfile::default())
        .await
        .unwrap();
    let mut cfg_ip = SessionHubConfig::new(caps());
    cfg_ip.admission = AdmissionConfig {
        global: RateLimitConfig::disabled(),
        per_ip: RateLimitConfig {
            rate_per_sec: 1,
            burst: 1,
        },
        per_peer: RateLimitConfig::disabled(),
        max_sessions: 10,
        max_sessions_per_peer: 4,
        ..AdmissionConfig::default()
    };
    let hub_ip = SessionHub::start(ep_ip, cfg_ip).unwrap();
    let mut ev_ip = hub_ip.subscribe_events();
    let s_ip = dial_primary(&net.transport("i1"), DialTarget::Sim("ip-hub".into()), 99)
        .await
        .unwrap();
    let _c_ip = net
        .transport("i2")
        .dial(
            DialTarget::Sim("ip-hub".into()),
            TransportProfile::default(),
        )
        .await
        .unwrap();
    next_event(&mut ev_ip, |e| {
        matches!(
            e,
            HubEvent::AdmissionRejected {
                reason: "per_ip_rate_limit",
                ..
            }
        )
    })
    .await;
    s_ip.close(0, "done");
    hub_ip.drain(Duration::from_secs(1)).await;

    let hub_ep = net
        .transport("rl-hub")
        .bind(BindAddr::Sim("rl-hub".into()), TransportProfile::default())
        .await
        .unwrap();
    let mut cfg = SessionHubConfig::new(caps());
    cfg.admission = AdmissionConfig {
        global: RateLimitConfig {
            rate_per_sec: 1,
            burst: 2,
        },
        per_ip: RateLimitConfig::disabled(),
        per_peer: RateLimitConfig::disabled(),
        max_sessions: 10,
        max_sessions_per_peer: 1,
        per_peer_policy: PerPeerLimitPolicy::RejectNew,
        ..AdmissionConfig::default()
    };
    let hub = SessionHub::start(hub_ep, cfg).unwrap();
    let mut events = hub.subscribe_events();
    let (n1, n2, n3) = (
        net.transport("n1"),
        net.transport("n2"),
        net.transport("n3"),
    );

    let s1 = dial_primary(&n1, DialTarget::Sim("rl-hub".into()), 1)
        .await
        .unwrap();
    let dup = dial_primary(&n1, DialTarget::Sim("rl-hub".into()), 2).await;
    assert!(matches!(dup, Err(NexarError::ResourceLimitExceeded { .. })));
    let _c3 = n2
        .dial(
            DialTarget::Sim("rl-hub".into()),
            TransportProfile::default(),
        )
        .await
        .unwrap();
    next_event(&mut events, |e| {
        matches!(
            e,
            HubEvent::AdmissionRejected {
                reason: "global_rate_limit",
                ..
            }
        )
    })
    .await;
    s1.close(0, "done");
    hub.drain(Duration::from_secs(1)).await;

    // Verify ReplaceOldest policy and per_peer + max_sessions caps.
    let ep2 = net
        .transport("rep-hub")
        .bind(BindAddr::Sim("rep-hub".into()), TransportProfile::default())
        .await
        .unwrap();
    let metrics = Arc::new(AtomicMetrics::new());
    let mut cfg2 = SessionHubConfig::new(caps());
    cfg2.metrics = metrics.clone();
    cfg2.admission = AdmissionConfig {
        global: RateLimitConfig::disabled(),
        per_ip: RateLimitConfig::disabled(),
        per_peer: RateLimitConfig {
            rate_per_sec: 1,
            burst: 2,
        },
        max_sessions: 1,
        max_sessions_per_peer: 1,
        per_peer_policy: PerPeerLimitPolicy::ReplaceOldest,
        ..AdmissionConfig::default()
    };
    let hub2 = SessionHub::start(ep2, cfg2).unwrap();
    let old_s = dial_primary(&n3, DialTarget::Sim("rep-hub".into()), 10)
        .await
        .unwrap();
    let new_s = dial_primary(&n3, DialTarget::Sim("rep-hub".into()), 11)
        .await
        .unwrap();
    let evicted_err = tokio::time::timeout(TEST_TIMEOUT, old_s.closed())
        .await
        .unwrap();
    assert!(
        evicted_err
            .to_string()
            .contains(&REPLACED_CLOSE_CODE.to_string())
    );
    assert_eq!(hub2.session_count(), 1);
    assert_eq!(metrics.snapshot().active_sessions, 1);
    assert!(
        dial_primary(&n3, DialTarget::Sim("rep-hub".into()), 12)
            .await
            .is_err()
    );
    new_s.close(0, "done");
    hub2.drain(Duration::from_secs(1)).await;
    assert_eq!(metrics.snapshot().active_sessions, 0);
}

#[tokio::test]
async fn graceful_drain_rejects_new_dials_and_closes_stragglers() {
    let net = SimNetwork::new(3);
    let ep = net
        .transport("drain-hub")
        .bind(
            BindAddr::Sim("drain-hub".into()),
            TransportProfile::default(),
        )
        .await
        .unwrap();
    let metrics = Arc::new(AtomicMetrics::new());
    let mut cfg = SessionHubConfig::new(caps());
    cfg.admission = unlimited_admission();
    cfg.metrics = metrics.clone();
    let hub = SessionHub::start(ep, cfg).unwrap();

    let straggler = dial_primary(
        &net.transport("d1"),
        DialTarget::Sim("drain-hub".into()),
        201,
    )
    .await
    .unwrap();
    hub.drain(Duration::from_millis(80)).await;
    assert!(hub.is_draining());
    assert_eq!(hub.session_count(), 0);
    assert_eq!(metrics.snapshot().active_sessions, 0);
    let closed_err = tokio::time::timeout(TEST_TIMEOUT, straggler.closed())
        .await
        .unwrap();
    assert!(
        closed_err
            .to_string()
            .contains(&DRAIN_CLOSE_CODE.to_string())
    );
    assert!(
        net.transport("late")
            .dial(
                DialTarget::Sim("drain-hub".into()),
                TransportProfile::default()
            )
            .await
            .is_err()
    );
}
