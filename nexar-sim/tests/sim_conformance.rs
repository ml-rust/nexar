//! Integration tests for `nexar-sim` transport conformance, faults, and virtual time.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use std::time::{Duration, Instant};

use bytes::Bytes;
use nexar_core::{BindAddr, DialTarget, Priority, Transport, TransportProfile};
use nexar_sim::{LinkProfile, STREAM_CHANNEL_CAPACITY, SimNetwork, run_transport_conformance};

async fn connect_pair(
    net: &SimNetwork,
    server_name: &str,
    client_name: &str,
) -> (
    std::sync::Arc<dyn nexar_core::Connection>,
    std::sync::Arc<dyn nexar_core::Connection>,
) {
    let srv_transport = net.transport(server_name);
    let cli_transport = net.transport(client_name);

    let endpoint = srv_transport
        .bind(BindAddr::Sim(server_name.to_owned()), TransportProfile::Wan)
        .await
        .unwrap();

    let (srv_res, cli_res) = tokio::join!(
        endpoint.accept(),
        cli_transport.dial(
            DialTarget::Sim(server_name.to_owned()),
            TransportProfile::Wan
        )
    );
    (srv_res.unwrap(), cli_res.unwrap())
}

#[tokio::test]
async fn sim_transport_passes_full_conformance_suite() {
    let net = SimNetwork::new(2027);
    let (server, client) = connect_pair(&net, "srv", "cli").await;
    run_transport_conformance(server, client).await.unwrap();
}

#[test]
fn deterministic_prng_reproducibility_across_networks() {
    let profile = LinkProfile {
        base_latency: Duration::from_millis(10),
        jitter: Duration::from_millis(5),
        loss_rate: 0.3,
        reorder_rate: 0.25,
        bandwidth_bps: Some(256 * 1024),
        blackhole: false,
    };

    let net_a = SimNetwork::new(0x5eed_1234);
    let net_b = SimNetwork::new(0x5eed_1234);
    net_a.faults().set_default_link(profile);
    net_b.faults().set_default_link(profile);

    let seq_a: Vec<_> = (0..128)
        .map(|i| net_a.faults().sample_delivery("a", "b", 256 + i * 7, true))
        .collect();
    let seq_b: Vec<_> = (0..128)
        .map(|i| net_b.faults().sample_delivery("a", "b", 256 + i * 7, true))
        .collect();

    assert_eq!(seq_a, seq_b);
}

#[tokio::test]
async fn asymmetric_partition_blocks_handshake_until_healed() {
    let net = SimNetwork::new(77);
    let srv_t = net.transport("srv");
    let cli_t = net.transport("cli");

    let srv_ep = srv_t
        .bind(
            BindAddr::Sim("srv".to_owned()),
            TransportProfile::Datacenter,
        )
        .await
        .unwrap();
    let cli_ep = cli_t
        .bind(
            BindAddr::Sim("cli".to_owned()),
            TransportProfile::Datacenter,
        )
        .await
        .unwrap();

    net.faults().partition_one_way("cli", "srv");

    let blocked_c2s = cli_t
        .dial(
            DialTarget::Sim("srv".to_owned()),
            TransportProfile::Datacenter,
        )
        .await;
    assert!(blocked_c2s.is_err());

    let blocked_s2c = srv_t
        .dial(
            DialTarget::Sim("cli".to_owned()),
            TransportProfile::Datacenter,
        )
        .await;
    assert!(blocked_s2c.is_err());

    net.faults().heal("cli", "srv");

    let (srv_accepted, cli_dialed) = tokio::join!(
        srv_ep.accept(),
        cli_t.dial(
            DialTarget::Sim("srv".to_owned()),
            TransportProfile::Datacenter
        )
    );
    assert!(srv_accepted.is_ok());
    assert!(cli_dialed.is_ok());

    let (cli_accepted, srv_dialed) = tokio::join!(
        cli_ep.accept(),
        srv_t.dial(
            DialTarget::Sim("cli".to_owned()),
            TransportProfile::Datacenter
        )
    );
    assert!(cli_accepted.is_ok());
    assert!(srv_dialed.is_ok());
}

#[tokio::test]
async fn kill_node_connections_wakes_closed_on_peers() {
    let net = SimNetwork::new(88);
    let (server, client) = connect_pair(&net, "srv", "cli").await;

    let server_closed = tokio::spawn(async move { server.closed().await });
    let client_closed = tokio::spawn(async move { client.closed().await });

    net.kill_node_connections("srv");

    let srv_err = tokio::time::timeout(Duration::from_secs(2), server_closed)
        .await
        .unwrap()
        .unwrap();
    let cli_err = tokio::time::timeout(Duration::from_secs(2), client_closed)
        .await
        .unwrap()
        .unwrap();

    assert!(srv_err.is_peer_closed());
    assert!(cli_err.is_peer_closed());
}

#[tokio::test(start_paused = true)]
async fn virtual_time_bandwidth_pacing_advances_without_wall_delay() {
    const TOTAL_BYTES: usize = 100 * 1024;
    const CHUNK_SIZE: usize = 10 * 1024;

    let net = SimNetwork::new(99);
    net.faults().set_link(
        "cli",
        "srv",
        LinkProfile {
            bandwidth_bps: Some(100 * 1024),
            ..LinkProfile::default()
        },
    );

    let (server, client) = connect_pair(&net, "srv", "cli").await;

    let wall_start = Instant::now();
    let v_start = tokio::time::Instant::now();

    let srv_task = tokio::spawn(async move {
        let mut recv = server.accept_uni().await.unwrap();
        let data = recv.read_exact(TOTAL_BYTES).await.unwrap();
        assert_eq!(data.len(), TOTAL_BYTES);
    });

    let cli_task = tokio::spawn(async move {
        let mut send = client.open_uni(Priority::BULK).await.unwrap();
        let chunk = Bytes::from(vec![0xab; CHUNK_SIZE]);
        for _ in 0..(TOTAL_BYTES / CHUNK_SIZE) {
            send.write_chunk(chunk.clone()).await.unwrap();
        }
        send.finish().await.unwrap();
    });

    srv_task.await.unwrap();
    cli_task.await.unwrap();

    let v_elapsed = v_start.elapsed();
    let wall_elapsed = wall_start.elapsed();

    assert!(
        v_elapsed >= Duration::from_millis(990) && v_elapsed <= Duration::from_millis(1010),
        "expected ~1s virtual elapsed, got {v_elapsed:?}"
    );
    assert!(
        wall_elapsed < Duration::from_millis(100),
        "expected fast wall clock under paused tokio time, got {wall_elapsed:?}"
    );
}

#[tokio::test]
async fn finish_on_full_channel_unblocks_when_receiver_stops() {
    let net = SimNetwork::new(101);
    let (server, client) = connect_pair(&net, "srv", "cli").await;

    let mut send = client.open_uni(Priority::BULK).await.unwrap();
    let mut recv = server.accept_uni().await.unwrap();

    for _ in 0..STREAM_CHANNEL_CAPACITY {
        send.write_chunk(Bytes::from_static(b"x")).await.unwrap();
    }

    let finish_task = tokio::spawn(async move { send.finish().await });
    tokio::task::yield_now().await;
    recv.stop(55).unwrap();

    let finish_res = tokio::time::timeout(Duration::from_secs(2), finish_task)
        .await
        .unwrap()
        .unwrap();
    assert!(finish_res.is_err());
}

#[tokio::test]
async fn endpoint_close_wakes_accept_and_allows_rebind() {
    let net = SimNetwork::new(102);
    let srv_t = net.transport("srv");

    let ep = srv_t
        .bind(BindAddr::Sim("srv".to_owned()), TransportProfile::Wan)
        .await
        .unwrap();
    let ep_arc = std::sync::Arc::new(ep);
    let ep_for_accept = std::sync::Arc::clone(&ep_arc);

    let accept_task = tokio::spawn(async move { ep_for_accept.accept().await });
    tokio::task::yield_now().await;
    ep_arc.close();

    let accept_res = tokio::time::timeout(Duration::from_secs(2), accept_task)
        .await
        .unwrap()
        .unwrap();
    assert!(accept_res.is_err());

    let rebound = srv_t
        .bind(BindAddr::Sim("srv".to_owned()), TransportProfile::Wan)
        .await;
    assert!(rebound.is_ok());
}

#[tokio::test(start_paused = true)]
async fn delayed_datagrams_cancel_on_connection_close() {
    let net = SimNetwork::new(103);
    net.faults().set_link(
        "cli",
        "srv",
        LinkProfile {
            base_latency: Duration::from_secs(5),
            ..LinkProfile::default()
        },
    );

    let (server, client) = connect_pair(&net, "srv", "cli").await;
    client
        .send_datagram(Bytes::from_static(b"delayed"))
        .unwrap();
    client.close(9, "cancel delayed datagram");

    let recv_res = server.recv_datagram().await;
    assert!(recv_res.is_err());
}
