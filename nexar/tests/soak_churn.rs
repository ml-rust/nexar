//! Real loopback connection-churn soak tests checking session cleanup, FD count, and RSS.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use common::{
    METHOD_UNARY, TEST_TIMEOUT, TlsCluster, dial_primary, loopback_zero, next_hub_event,
    register_echo_router, run_verified_transfer, socket_addr, target_for, test_caps,
    unlimited_admission,
};
use nexar::core::{BindAddr, Capabilities, Priority, TrafficClass, Transport, TransportProfile};
use nexar::session::{
    HubEvent, RpcCallOptions, RpcClient, RpcServer, RpcServerConfig, SessionConfig, SessionHub,
    SessionHubConfig, StreamConfig,
};

const WARMUP_CYCLES: usize = 10;
const CHURN_CYCLES: usize = 100;
const VERIFIED_TRANSFER_EVERY: usize = 10;
const VERIFIED_PAYLOAD_BYTES: usize = 128 * 1024;
const MAX_FD_DELTA: isize = 8;
const MAX_RSS_GROWTH_KIB: isize = 16 * 1024;
const SETTLE_DELAY: Duration = Duration::from_millis(100);

#[cfg(target_os = "linux")]
fn open_fd_count() -> usize {
    std::fs::read_dir("/proc/self/fd")
        .unwrap()
        .filter_map(Result::ok)
        .count()
}

#[cfg(target_os = "linux")]
fn vm_rss_kib() -> usize {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb = rest.split_whitespace().next().unwrap();
            return kb.parse::<usize>().unwrap();
        }
    }
    panic!("VmRSS line missing from /proc/self/status");
}

async fn wait_for_zero_sessions(hub: &SessionHub) {
    tokio::time::timeout(TEST_TIMEOUT, async {
        while hub.session_count() != 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("timed out waiting for hub.session_count() == 0");
}

async fn run_churn_phase(
    hub: &SessionHub,
    client_tx: &dyn Transport,
    addr: SocketAddr,
    caps: &Capabilities,
    rpc_srv: &RpcServer,
    payload: &[u8],
    cycles: std::ops::Range<usize>,
) {
    let mut hub_events = hub.subscribe_events();
    let rpc_opts = RpcCallOptions::default().with_deadline(Duration::from_secs(4));
    let stream_cfg = StreamConfig {
        class: TrafficClass::Control,
        priority: Priority::BULK,
        handshake_timeout: Duration::from_secs(4),
        ..StreamConfig::default()
    };

    for cycle in cycles {
        let sid = (cycle as u128) + 1;
        let cli_sess = tokio::time::timeout(
            TEST_TIMEOUT,
            dial_primary(
                client_tx,
                target_for(addr),
                sid,
                caps,
                SessionConfig::default(),
            ),
        )
        .await
        .unwrap()
        .unwrap();

        let opened = next_hub_event(
            &mut hub_events,
            |ev| matches!(ev, HubEvent::SessionOpened { session_id, .. } if session_id.0 == sid),
        )
        .await;
        let peer_id = match opened {
            HubEvent::SessionOpened { peer_id, .. } => peer_id,
            _ => unreachable!(),
        };

        let hub_sess = hub
            .sessions_for_peer(&peer_id)
            .into_iter()
            .find(|s| s.session_id().0 == sid)
            .expect("hub session missing after SessionOpened");

        let rpc_handle = rpc_srv.serve_session(Arc::clone(&hub_sess));
        let echo_req = Bytes::from(format!("cycle-{cycle}"));
        let echo_resp = tokio::time::timeout(
            TEST_TIMEOUT,
            RpcClient::new(Arc::clone(&cli_sess)).call_unary(
                METHOD_UNARY,
                echo_req.clone(),
                rpc_opts.clone(),
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(echo_resp, echo_req);

        if cycle % VERIFIED_TRANSFER_EVERY == 0 {
            tokio::time::timeout(
                TEST_TIMEOUT,
                run_verified_transfer(&cli_sess, &hub_sess, payload, &stream_cfg),
            )
            .await
            .unwrap();
        }

        rpc_handle.shutdown();
        rpc_handle.wait().await;

        cli_sess.close(0, "churn cycle complete");
        let _ = tokio::time::timeout(TEST_TIMEOUT, hub_sess.closed())
            .await
            .expect("timed out waiting for hub session close");
        drop(hub_sess);
        drop(cli_sess);
    }
}

async fn run_soak_scenario(ca_name: &str, server_tx: &dyn Transport, client_tx: &dyn Transport) {
    let _ = ca_name;
    let caps = test_caps(u32::MAX);
    let ep = server_tx
        .bind(
            BindAddr::Socket(loopback_zero()),
            TransportProfile::default(),
        )
        .await
        .unwrap();
    let addr = socket_addr(&ep.local_addr());

    let mut hub_cfg = SessionHubConfig::new(caps);
    hub_cfg.admission = unlimited_admission();
    let hub = SessionHub::start(ep, hub_cfg).unwrap();
    let rpc_srv = RpcServer::new(register_echo_router(), RpcServerConfig::default()).unwrap();
    let payload: Vec<u8> = (0..VERIFIED_PAYLOAD_BYTES)
        .map(|i| (i % 251) as u8)
        .collect();

    run_churn_phase(
        &hub,
        client_tx,
        addr,
        &caps,
        &rpc_srv,
        &payload,
        0..WARMUP_CYCLES,
    )
    .await;
    wait_for_zero_sessions(&hub).await;
    tokio::time::sleep(SETTLE_DELAY).await;
    assert_eq!(hub.session_count(), 0);

    #[cfg(target_os = "linux")]
    let (base_fds, base_rss_kib) = (open_fd_count(), vm_rss_kib());

    run_churn_phase(
        &hub,
        client_tx,
        addr,
        &caps,
        &rpc_srv,
        &payload,
        WARMUP_CYCLES..(WARMUP_CYCLES + CHURN_CYCLES),
    )
    .await;
    wait_for_zero_sessions(&hub).await;
    tokio::time::sleep(SETTLE_DELAY).await;
    assert_eq!(hub.session_count(), 0);

    #[cfg(target_os = "linux")]
    {
        let post_fds = open_fd_count();
        let post_rss_kib = vm_rss_kib();
        let fd_delta = (post_fds as isize) - (base_fds as isize);
        let rss_delta_kib = (post_rss_kib as isize) - (base_rss_kib as isize);
        assert!(
            fd_delta <= MAX_FD_DELTA,
            "{ca_name}: open FD delta {fd_delta} exceeded {MAX_FD_DELTA} (base={base_fds}, post={post_fds})"
        );
        assert!(
            rss_delta_kib <= MAX_RSS_GROWTH_KIB,
            "{ca_name}: VmRSS growth {rss_delta_kib} KiB exceeded {MAX_RSS_GROWTH_KIB} KiB (base={base_rss_kib}, post={post_rss_kib})"
        );
    }

    tokio::time::timeout(TEST_TIMEOUT, hub.drain(Duration::from_secs(2)))
        .await
        .expect("timed out draining hub");
    assert_eq!(hub.session_count(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn soak_quic_session_churn_flat_fds_and_rss() {
    let cluster = TlsCluster::new("soak-quic-ca");
    let server = cluster.quic_server();
    let client = cluster.quic_client(Arc::clone(&cluster.client.identity));
    run_soak_scenario("quic", &server, &client).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn soak_tcp_tls_session_churn_flat_fds_and_rss() {
    let cluster = TlsCluster::new("soak-tcp-tls-ca");
    let server = cluster.tcp_server();
    let client = cluster.tcp_client(Arc::clone(&cluster.client.identity));
    run_soak_scenario("tcp-tls", &server, &client).await;
}
