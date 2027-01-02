//! Simulated WAN impairment, partition liveness, and shared-link priority preemption tests.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use common::{
    METHOD_CLIENT_STREAM, METHOD_UNARY, TEST_TIMEOUT, TlsCluster, dial_primary,
    exercise_all_rpc_modes, loopback_zero, next_hub_event, next_session_event,
    register_echo_router, run_verified_transfer, socket_addr, target_for, test_caps,
    unlimited_admission,
};
use nexar::core::{
    BindAddr, BoxFuture, DialTarget, Priority, Result, TrafficClass, Transport, TransportProfile,
};
use nexar::session::{
    BackoffPolicy, HubEvent, LivenessProbe, OsRandomSource, RpcCallOptions, RpcClient, RpcServer,
    RpcServerConfig, Session, SessionClient, SessionClientConfig, SessionConfig, SessionEvent,
    SessionHub, SessionHubConfig, StaticEndpointResolver, StreamConfig,
};
use nexar_sim::{LinkProfile, SimNetwork};
use tokio::sync::{oneshot, watch};

struct WireEchoProbe;

impl LivenessProbe for WireEchoProbe {
    fn probe<'a>(&'a self, session: &'a Arc<Session>) -> BoxFuture<'a, Result<Duration>> {
        Box::pin(async move {
            let start = Instant::now();
            let opts = RpcCallOptions::default()
                .with_class(TrafficClass::Control)
                .with_priority(Priority::CRITICAL)
                .with_deadline(Duration::from_millis(150));
            let reply = RpcClient::new(Arc::clone(session))
                .call_unary(METHOD_UNARY, Bytes::from_static(b"ping"), opts)
                .await
                .map_err(|e| nexar::core::NexarError::PeerDisconnected {
                    reason: e.to_string(),
                })?;
            if reply.as_ref() != b"ping" {
                return Err(nexar::core::NexarError::PeerDisconnected {
                    reason: "unexpected probe reply".into(),
                });
            }
            Ok(start.elapsed())
        })
    }
}

#[tokio::test]
async fn sim_wan_impairment_rpc_and_verified_stream() {
    let net = SimNetwork::new(0xC0A5_0001);
    net.faults().set_default_link(LinkProfile {
        base_latency: Duration::from_millis(25),
        jitter: Duration::from_millis(15),
        loss_rate: 0.05,
        reorder_rate: 0.05,
        ..LinkProfile::default()
    });
    let caps = test_caps(u32::MAX);
    let hub_ep = net
        .transport("hub")
        .bind(BindAddr::Sim("wan-hub".into()), TransportProfile::Wan)
        .await
        .unwrap();
    let mut hub_cfg = SessionHubConfig::new(caps);
    hub_cfg.admission = unlimited_admission();
    let hub = SessionHub::start(hub_ep, hub_cfg).unwrap();
    let mut hub_events = hub.subscribe_events();

    let cli_tx = net.transport("cli");
    let cli_peer_id = cli_tx.claims().peer_id;
    let mut cli_cfg = SessionClientConfig {
        profile: TransportProfile::Wan,
        liveness_interval: Duration::ZERO,
        ..SessionClientConfig::default()
    };
    cli_cfg.session.handshake_timeout = Duration::from_secs(4);
    let resolver = Arc::new(StaticEndpointResolver::from_targets(vec![DialTarget::Sim(
        "wan-hub".into(),
    )]));
    let client = SessionClient::start(Arc::new(cli_tx), resolver, caps, cli_cfg).unwrap();

    let cli_sess = tokio::time::timeout(TEST_TIMEOUT, client.wait_connected())
        .await
        .unwrap()
        .unwrap();
    next_hub_event(
        &mut hub_events,
        |e| matches!(e, HubEvent::SessionOpened { peer_id, .. } if *peer_id == cli_peer_id),
    )
    .await;
    let hub_sess = hub.primary_session(&cli_peer_id).unwrap();

    let rpc_srv = RpcServer::new(register_echo_router(), RpcServerConfig::default()).unwrap();
    let rpc_handle = rpc_srv.serve_session(Arc::clone(&hub_sess));
    let opts = RpcCallOptions::default().with_deadline(Duration::from_secs(4));
    tokio::time::timeout(
        TEST_TIMEOUT,
        exercise_all_rpc_modes(&RpcClient::new(Arc::clone(&cli_sess)), opts),
    )
    .await
    .unwrap();
    rpc_handle.shutdown();
    rpc_handle.wait().await;

    let payload: Vec<u8> = (0..(200 * 1024)).map(|i| (i % 251) as u8).collect();
    let stream_cfg = StreamConfig {
        class: TrafficClass::Control,
        priority: Priority::BULK,
        handshake_timeout: Duration::from_secs(4),
        chunk_timeout: Duration::from_secs(4),
        ..StreamConfig::default()
    };
    tokio::time::timeout(
        TEST_TIMEOUT,
        run_verified_transfer(&hub_sess, &cli_sess, &payload, &stream_cfg),
    )
    .await
    .unwrap();

    client.shutdown_wait().await;
    hub.drain(Duration::from_secs(1)).await;
}

#[tokio::test]
async fn sim_asymmetric_partition_liveness_reconnect() {
    let net = SimNetwork::new(0xC0A5_0002);
    let faults = net.faults();
    let caps = test_caps(u32::MAX);
    let hub_ep = net
        .transport("hub")
        .bind(BindAddr::Sim("part-hub".into()), TransportProfile::Wan)
        .await
        .unwrap();
    let mut hub_cfg = SessionHubConfig::new(caps);
    hub_cfg.admission = unlimited_admission();
    let hub = Arc::new(SessionHub::start(hub_ep, hub_cfg).unwrap());
    let mut hub_events = hub.subscribe_events();
    let rpc_srv = RpcServer::new(register_echo_router(), RpcServerConfig::default()).unwrap();
    let (stop_tx, mut stop_rx) = watch::channel(false);
    let (attached_tx, mut attached_rx) = watch::channel(0usize);
    let srv_hub = Arc::clone(&hub);
    let srv_task = tokio::spawn(async move {
        let mut handles = Vec::new();
        loop {
            tokio::select! {
                biased;
                _ = stop_rx.changed() => break,
                res = hub_events.recv() => match res {
                    Ok(HubEvent::SessionOpened { peer_id, .. }) => {
                        if let Some(sess) = srv_hub.primary_session(&peer_id) {
                            handles.push(rpc_srv.serve_session(sess));
                            attached_tx.send_modify(|n| *n += 1);
                        }
                    }
                    Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                },
            }
        }
        for h in &handles {
            h.shutdown();
        }
        for h in handles {
            h.wait().await;
        }
    });

    let cli_cfg = SessionClientConfig {
        profile: TransportProfile::Wan,
        backoff: BackoffPolicy {
            initial: Duration::from_millis(40),
            max: Duration::from_millis(120),
            multiplier: 2,
            reset_after: Duration::from_secs(60),
            stop_on_auth_error: false,
        },
        liveness_interval: Duration::from_millis(100),
        liveness_timeout: Duration::from_millis(200),
        max_missed_probes: 2,
        ..SessionClientConfig::default()
    };
    let client = SessionClient::start_with_probe_and_rng(
        Arc::new(net.transport("cli")),
        Arc::new(StaticEndpointResolver::from_targets(vec![DialTarget::Sim(
            "part-hub".into(),
        )])),
        caps,
        cli_cfg,
        Arc::new(WireEchoProbe),
        Arc::new(OsRandomSource),
    )
    .unwrap();
    let mut cli_events = client.subscribe_events();

    let s1 = tokio::time::timeout(TEST_TIMEOUT, client.wait_connected())
        .await
        .unwrap()
        .unwrap();
    let sid1 = s1.session_id();
    tokio::time::timeout(TEST_TIMEOUT, attached_rx.wait_for(|&n| n >= 1))
        .await
        .unwrap()
        .unwrap();
    let opts = RpcCallOptions::default().with_class(TrafficClass::Control);
    let before = RpcClient::new(s1)
        .call_unary(METHOD_UNARY, Bytes::from_static(b"before"), opts.clone())
        .await
        .unwrap();
    assert_eq!(before.as_ref(), b"before");

    faults.partition_one_way("cli", "part-hub");
    assert!(faults.is_blocked("cli", "part-hub"));
    assert!(!faults.is_blocked("part-hub", "cli"));
    next_session_event(
        &mut cli_events,
        |e| matches!(e, SessionEvent::LivenessFailed { session_id, .. } if *session_id == sid1),
    )
    .await;
    next_session_event(
        &mut cli_events,
        |e| matches!(e, SessionEvent::Disconnected { session_id, .. } if *session_id == sid1),
    )
    .await;
    next_session_event(&mut cli_events, |e| {
        matches!(e, SessionEvent::BackoffScheduled { .. })
    })
    .await;

    faults.heal("cli", "part-hub");
    let ev = next_session_event(
        &mut cli_events,
        |e| matches!(e, SessionEvent::Connected { session_id, .. } if *session_id != sid1),
    )
    .await;
    let SessionEvent::Connected {
        session_id: sid2, ..
    } = ev
    else {
        panic!("expected Connected");
    };
    assert_ne!(sid1, sid2);
    tokio::time::timeout(TEST_TIMEOUT, attached_rx.wait_for(|&n| n >= 2))
        .await
        .unwrap()
        .unwrap();
    let s2 = tokio::time::timeout(TEST_TIMEOUT, client.wait_connected())
        .await
        .unwrap()
        .unwrap();
    let after = RpcClient::new(s2)
        .call_unary(METHOD_UNARY, Bytes::from_static(b"after"), opts)
        .await
        .unwrap();
    assert_eq!(after.as_ref(), b"after");

    client.shutdown_wait().await;
    let _ = stop_tx.send(true);
    hub.drain(Duration::from_secs(1)).await;
    srv_task.await.unwrap();
}

/// Verifies P0 (`Priority::CRITICAL`) preemption under concurrent P4 (`Priority::BULK`)
/// saturation over one shared loopback `TcpTlsTransport` socket and priority mux.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sim_bandwidth_cap_p0_preemption_under_p4_bulk() {
    let cluster = TlsCluster::new("chaos-prio-ca");
    let ep = cluster
        .tcp_server()
        .bind(
            BindAddr::Socket(loopback_zero()),
            TransportProfile::default(),
        )
        .await
        .unwrap();
    let target = target_for(socket_addr(&ep.local_addr()));
    let caps = test_caps(u32::MAX);
    let mut hub_cfg = SessionHubConfig::new(caps);
    hub_cfg.admission = unlimited_admission();
    let hub = SessionHub::start(ep, hub_cfg).unwrap();
    let mut hub_events = hub.subscribe_events();

    let cli_tx = cluster.tcp_client(Arc::clone(&cluster.client.identity));
    let cli_sess = dial_primary(&cli_tx, target, 500, &caps, SessionConfig::fleet())
        .await
        .unwrap();
    next_hub_event(&mut hub_events, |e| {
        matches!(e, HubEvent::SessionOpened { peer_id, .. } if *peer_id == cluster.client.peer_id)
    })
    .await;
    let hub_sess = hub.primary_session(&cluster.client.peer_id).unwrap();
    let rpc_srv = RpcServer::new(register_echo_router(), RpcServerConfig::default()).unwrap();
    let rpc_handle = rpc_srv.serve_session(hub_sess);
    let rpc_cli = RpcClient::new(cli_sess);

    let (started_tx, started_rx) = oneshot::channel();
    let mut started_tx = Some(started_tx);
    let bulk_cli = rpc_cli.clone();
    let bulk_chunks = 64usize;
    let chunk_size = 32 * 1024usize;
    let bulk_task = tokio::spawn(async move {
        let opts = RpcCallOptions::default()
            .with_class(TrafficClass::Control)
            .with_priority(Priority::BULK);
        let (mut send, reply) = bulk_cli
            .call_client_stream(METHOD_CLIENT_STREAM, opts)
            .await
            .unwrap();
        let chunk = Bytes::from(vec![0xABu8; chunk_size]);
        for idx in 0..bulk_chunks {
            send.send_bytes(chunk.clone()).await.unwrap();
            if idx == 3
                && let Some(tx) = started_tx.take()
            {
                let _ = tx.send(());
            }
        }
        send.finish().await.unwrap();
        assert_eq!(
            reply.recv_bytes().await.unwrap().len(),
            bulk_chunks * chunk_size
        );
    });

    tokio::time::timeout(TEST_TIMEOUT, started_rx)
        .await
        .unwrap()
        .unwrap();
    for i in 0..10u8 {
        let payload = Bytes::from(vec![i; 16]);
        let opts = RpcCallOptions::default()
            .with_class(TrafficClass::Control)
            .with_priority(Priority::CRITICAL);
        let t0 = Instant::now();
        let reply = tokio::time::timeout(
            Duration::from_millis(100),
            rpc_cli.call_unary(METHOD_UNARY, payload.clone(), opts),
        )
        .await
        .expect("P0 control ping stalled behind P4 bulk on shared TCP/TLS mux")
        .unwrap();
        assert_eq!(reply, payload);
        assert!(t0.elapsed() < Duration::from_millis(100));
    }

    tokio::time::timeout(TEST_TIMEOUT, bulk_task)
        .await
        .unwrap()
        .unwrap();
    rpc_handle.shutdown();
    rpc_handle.wait().await;
    hub.drain(Duration::from_secs(1)).await;
}
