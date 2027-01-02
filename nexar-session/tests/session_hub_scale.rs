//! Scale tests for [`SessionHub`]: 10,000 idle sessions RSS and 10,000 reconnect storm.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use nexar_core::{
    AtomicMetrics, BindAddr, Capabilities, CodecFlags, CompressionFlags, DialTarget, FeatureFlags,
    PROTOCOL_VERSION, SessionId, TrafficClass, Transport, TransportProfile,
};
use nexar_session::{
    AdmissionConfig, HubEvent, RateLimitConfig, Session, SessionConfig, SessionHub,
    SessionHubConfig,
};
use nexar_sim::SimNetwork;
use tokio::sync::Semaphore;

const SESSION_COUNT: usize = 10_000;
const STORM_COUNT: usize = 10_000;

fn fleet_caps() -> Capabilities {
    Capabilities {
        protocol_min: 1,
        protocol_max: PROTOCOL_VERSION,
        feature_flags: FeatureFlags::DATAGRAMS,
        max_frame_bytes: 1024 * 1024,
        max_concurrent_streams: 16,
        max_datagram_bytes: 1200,
        traffic_class: TrafficClass::Control,
        transport_mask: u32::MAX,
        codec_mask: CodecFlags::RAW_BYTES,
        compression_mask: CompressionFlags::NONE,
    }
}

#[cfg(target_os = "linux")]
fn read_vm_rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kib = rest.split_whitespace().next()?;
            return kib.parse::<u64>().ok();
        }
    }
    None
}

async fn wait_for_counts(hub: &SessionHub, metrics: &AtomicMetrics, expected: usize) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while hub.session_count() != expected
            || metrics.snapshot().active_sessions != expected as u64
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("timed out waiting for hub session count convergence");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ten_thousand_idle_sessions_rss_under_64_kib_each() {
    let net = SimNetwork::new(100);
    let ep = net
        .transport("fleet-hub")
        .bind(
            BindAddr::Sim("fleet-hub".into()),
            TransportProfile::default(),
        )
        .await
        .unwrap();
    let metrics = Arc::new(AtomicMetrics::new());
    let mut cfg = SessionHubConfig::new(fleet_caps());
    cfg.session_config = SessionConfig::fleet();
    cfg.admission = AdmissionConfig {
        global: RateLimitConfig::disabled(),
        per_ip: RateLimitConfig::disabled(),
        per_peer: RateLimitConfig::disabled(),
        max_inflight_handshakes: 512,
        max_sessions: SESSION_COUNT,
        max_sessions_per_peer: 1,
        ..AdmissionConfig::default()
    };
    cfg.metrics = metrics.clone();
    let hub = SessionHub::start(ep, cfg).unwrap();
    let caps = fleet_caps();
    let session_cfg = SessionConfig::fleet();

    #[cfg(target_os = "linux")]
    let rss_before_kib = read_vm_rss_kib().unwrap_or(0);

    let sem = Arc::new(Semaphore::new(256));
    let mut handles = Vec::with_capacity(SESSION_COUNT);
    for idx in 0..SESSION_COUNT {
        let permit = Arc::clone(&sem).acquire_owned().await.unwrap();
        let node = net.transport(format!("n-{idx}"));
        handles.push(tokio::spawn(async move {
            let _permit = permit;
            let conn = node
                .dial(
                    DialTarget::Sim("fleet-hub".into()),
                    TransportProfile::default(),
                )
                .await
                .unwrap();
            Session::dial_single(conn, SessionId(idx as u128 + 1), &caps, session_cfg)
                .await
                .unwrap()
        }));
    }

    let mut sessions = Vec::with_capacity(SESSION_COUNT);
    for handle in handles {
        sessions.push(handle.await.unwrap());
    }

    wait_for_counts(&hub, &metrics, SESSION_COUNT).await;
    assert_eq!(hub.peer_count(), SESSION_COUNT);

    #[cfg(target_os = "linux")]
    if let Some(rss_after_kib) = read_vm_rss_kib() {
        let delta_kib = rss_after_kib.saturating_sub(rss_before_kib);
        let kib_per_session = delta_kib as f64 / SESSION_COUNT as f64;
        println!(
            "10,000 idle sessions VmRSS delta: {delta_kib} KiB ({kib_per_session:.2} KiB/session)"
        );
        assert!(
            kib_per_session < 64.0,
            "idle session RSS exceeded 64 KiB/session: {kib_per_session:.2} KiB"
        );
    }

    drop(sessions);
    hub.drain(Duration::from_secs(5)).await;
    assert_eq!(hub.session_count(), 0);
    assert_eq!(metrics.snapshot().active_sessions, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ten_thousand_reconnect_storm_rate_limited_and_responsive() {
    let net = SimNetwork::new(200);
    let ep = net
        .transport("storm-hub")
        .bind(
            BindAddr::Sim("storm-hub".into()),
            TransportProfile::default(),
        )
        .await
        .unwrap();
    let metrics = Arc::new(AtomicMetrics::new());
    let mut cfg = SessionHubConfig::new(fleet_caps());
    cfg.session_config = SessionConfig::fleet();
    cfg.event_capacity = 4096;
    cfg.admission = AdmissionConfig {
        global: RateLimitConfig {
            rate_per_sec: 1_000,
            burst: 250,
        },
        per_ip: RateLimitConfig::disabled(),
        per_peer: RateLimitConfig::disabled(),
        max_inflight_handshakes: 128,
        max_sessions: STORM_COUNT,
        max_sessions_per_peer: 1,
        ..AdmissionConfig::default()
    };
    cfg.metrics = metrics.clone();
    let hub = SessionHub::start(ep, cfg).unwrap();
    let mut events = hub.subscribe_events();

    let rejected_events = Arc::new(AtomicUsize::new(0));
    let rejected_counter = Arc::clone(&rejected_events);
    let ev_task = tokio::spawn(async move {
        loop {
            match events.recv().await {
                Ok(HubEvent::AdmissionRejected { .. }) => {
                    rejected_counter.fetch_add(1, Ordering::Relaxed);
                }
                Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            }
        }
    });

    let caps = fleet_caps();
    let session_cfg = SessionConfig::fleet();
    let ok_count = Arc::new(AtomicUsize::new(0));
    let fail_count = Arc::new(AtomicUsize::new(0));
    let mut tasks = Vec::with_capacity(STORM_COUNT);

    for idx in 0..STORM_COUNT {
        let node = net.transport(format!("s-{idx}"));
        let ok = Arc::clone(&ok_count);
        let fail = Arc::clone(&fail_count);
        tasks.push(tokio::spawn(async move {
            let Ok(conn) = node
                .dial(
                    DialTarget::Sim("storm-hub".into()),
                    TransportProfile::default(),
                )
                .await
            else {
                fail.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            match Session::dial_single(conn, SessionId(idx as u128 + 1), &caps, session_cfg).await {
                Ok(session) => {
                    ok.fetch_add(1, Ordering::Relaxed);
                    Some(session)
                }
                Err(_) => {
                    fail.fetch_add(1, Ordering::Relaxed);
                    None
                }
            }
        }));
    }

    let mut active = Vec::new();
    for task in tasks {
        if let Some(session) = task.await.unwrap() {
            active.push(session);
        }
    }

    let admitted = ok_count.load(Ordering::Relaxed);
    let rejected = fail_count.load(Ordering::Relaxed);
    let snap = metrics.snapshot();
    println!(
        "storm wave: admitted={admitted}, rejected={rejected}, active_sessions={}, rejected_events={}",
        snap.active_sessions,
        rejected_events.load(Ordering::Relaxed)
    );
    assert!(admitted > 0, "expected burst of sessions to be admitted");
    assert!(
        rejected > 0,
        "expected rate limiting to reject excess storm attempts"
    );
    wait_for_counts(&hub, &metrics, admitted).await;

    // After burst refills, legitimate probes still connect cleanly.
    tokio::time::sleep(Duration::from_millis(50)).await;
    let probe_node = net.transport("probe-node");
    let probe = tokio::time::timeout(
        Duration::from_secs(5),
        Session::dial_single(
            probe_node
                .dial(
                    DialTarget::Sim("storm-hub".into()),
                    TransportProfile::default(),
                )
                .await
                .unwrap(),
            SessionId(99_999),
            &caps,
            session_cfg,
        ),
    )
    .await
    .expect("hub unresponsive after storm")
    .expect("probe node failed to connect after refill");
    active.push(probe);

    drop(active);
    hub.drain(Duration::from_secs(5)).await;
    ev_task.abort();
    assert_eq!(hub.session_count(), 0);
    assert_eq!(metrics.snapshot().active_sessions, 0);
}
