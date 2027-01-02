//! Real loopback transport failover and NAT rebinding integration tests.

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
    METHOD_UNARY, TEST_TIMEOUT, TlsCluster, bind_tcp_and_udp_blackhole, dial_primary,
    loopback_zero, next_hub_event, register_echo_router, socket_addr, spawn_udp_blackhole,
    target_for, test_caps, unlimited_admission,
};
use nexar::core::{
    BindAddr, BoxFuture, Connection, DialTarget, Endpoint, Result, Transport, TransportKind,
    TransportProfile,
};
use nexar::session::{
    HubEvent, PerPeerLimitPolicy, RpcCallOptions, RpcClient, RpcServer, RpcServerConfig,
    SessionConfig, SessionHub, SessionHubConfig,
};
use nexar::transport::{
    ALPN_NEXAR_QUIC, ALPN_NEXAR_TCP, AutoTransport, AutoTransportConfig, TcpTlsTransport,
};

#[tokio::test]
async fn real_auto_transport_udp_blackhole_failover() {
    let cluster = TlsCluster::new("chaos-auto-ca");
    let tcp_srv = TcpTlsTransport::new(cluster.server_tls(ALPN_NEXAR_TCP));
    let (tcp_ep, addr, blackhole) =
        bind_tcp_and_udp_blackhole(&tcp_srv, TransportProfile::Wan).await;
    let target = target_for(addr);
    let cfg = AutoTransportConfig::default()
        .with_fallback_delay(Duration::from_millis(250))
        .with_reprobe_interval(Duration::from_secs(5))
        .with_dial_timeout(Duration::from_secs(2));
    let cli = AutoTransport::new(
        cluster.client_tls(Arc::clone(&cluster.client.identity), ALPN_NEXAR_QUIC),
        cfg,
    )
    .unwrap();

    let (srv1, cli1) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            tcp_ep.accept_tcp(),
            cli.dial(target.clone(), TransportProfile::Wan)
        )
    })
    .await
    .unwrap();
    assert_eq!(srv1.unwrap().transport_kind(), TransportKind::TcpTls);
    let cli1 = cli1.unwrap();
    assert_eq!(cli1.transport_kind(), TransportKind::TcpTls);
    assert_eq!(cli.cached_transport(&target), Some(TransportKind::TcpTls));
    cli1.close(0, "done-1");

    let t_cached = Instant::now();
    let (srv2, cli2) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            tcp_ep.accept_tcp(),
            cli.dial(target.clone(), TransportProfile::Wan)
        )
    })
    .await
    .unwrap();
    let cli2 = cli2.unwrap();
    assert_eq!(srv2.unwrap().transport_kind(), TransportKind::TcpTls);
    assert_eq!(cli2.transport_kind(), TransportKind::TcpTls);
    assert!(t_cached.elapsed() < Duration::from_millis(180));
    cli2.close(0, "done-2");
    tcp_ep.close();
    blackhole.abort();
    let _ = blackhole.await;

    #[cfg(feature = "http-tunnel")]
    verify_h2_failover(&cluster).await;
}

#[cfg(feature = "http-tunnel")]
async fn verify_h2_failover(cluster: &TlsCluster) {
    use nexar::transport::{ALPN_NEXAR_H2, Http2TunnelTransport, QuicTransport};

    struct Remap(Arc<dyn Transport>, std::net::SocketAddr);
    impl Transport for Remap {
        fn kind(&self) -> TransportKind {
            self.0.kind()
        }
        fn bind<'a>(
            &'a self,
            a: BindAddr,
            p: TransportProfile,
        ) -> BoxFuture<'a, Result<Box<dyn Endpoint>>> {
            self.0.bind(a, p)
        }
        fn dial<'a>(
            &'a self,
            t: DialTarget,
            p: TransportProfile,
        ) -> BoxFuture<'a, Result<Arc<dyn Connection>>> {
            let dest = self.1;
            let mapped = match t {
                DialTarget::Socket { server_name, .. } => DialTarget::Socket {
                    addr: dest,
                    server_name,
                },
                other => other,
            };
            self.0.dial(mapped, p)
        }
    }

    let h2_ep = Http2TunnelTransport::new(cluster.server_tls(ALPN_NEXAR_H2))
        .bind_h2(loopback_zero(), TransportProfile::Wan)
        .await
        .unwrap();
    let h2_addr = socket_addr(&h2_ep.local_addr());
    let (dead_addr, bh) = spawn_udp_blackhole(loopback_zero()).await.unwrap();
    let target = target_for(dead_addr);
    let cid = Arc::clone(&cluster.client.identity);
    let auto = AutoTransport::from_transports(
        vec![
            Arc::new(QuicTransport::new(
                cluster.client_tls(Arc::clone(&cid), ALPN_NEXAR_QUIC),
            )),
            Arc::new(cluster.tcp_client(Arc::clone(&cid))),
            Arc::new(Remap(
                Arc::new(Http2TunnelTransport::new(
                    cluster.client_tls(cid, ALPN_NEXAR_H2),
                )),
                h2_addr,
            )),
        ],
        AutoTransportConfig::default().with_fallback_delay(Duration::from_millis(60)),
    )
    .unwrap();
    let (srv, cli) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            h2_ep.accept_h2(),
            auto.dial(target.clone(), TransportProfile::Wan)
        )
    })
    .await
    .unwrap();
    assert_eq!(srv.unwrap().transport_kind(), TransportKind::Http2Tunnel);
    let cli = cli.unwrap();
    assert_eq!(cli.transport_kind(), TransportKind::Http2Tunnel);
    assert_eq!(
        auto.cached_transport(&target),
        Some(TransportKind::Http2Tunnel)
    );
    cli.close(0, "done-h2");
    h2_ep.close();
    bh.abort();
    let _ = bh.await;
}

#[tokio::test]
async fn real_nat_rebinding_replaces_old_session() {
    let cluster = TlsCluster::new("chaos-nat-ca");
    let ep = cluster
        .quic_server()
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
    hub_cfg.admission.max_sessions_per_peer = 1;
    hub_cfg.admission.per_peer_policy = PerPeerLimitPolicy::ReplaceOldest;
    let hub = SessionHub::start(ep, hub_cfg).unwrap();
    let mut events = hub.subscribe_events();
    let rpc_srv = RpcServer::new(register_echo_router(), RpcServerConfig::default()).unwrap();
    let cli_tx = cluster.quic_client(Arc::clone(&cluster.client.identity));

    let s1 = dial_primary(&cli_tx, target.clone(), 1001, &caps, SessionConfig::fleet())
        .await
        .unwrap();
    next_hub_event(&mut events, |e| matches!(e, HubEvent::SessionOpened { .. })).await;
    assert_eq!(hub.session_count(), 1);
    let hub_s1 = hub.primary_session(&cluster.client.peer_id).unwrap();
    let h1 = rpc_srv.serve_session(Arc::clone(&hub_s1));
    let r1 = RpcClient::new(Arc::clone(&s1))
        .call_unary(
            METHOD_UNARY,
            Bytes::from_static(b"p1"),
            RpcCallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(r1.as_ref(), b"p1");

    let s2 = dial_primary(&cli_tx, target, 1002, &caps, SessionConfig::fleet())
        .await
        .unwrap();
    next_hub_event(
        &mut events,
        |e| matches!(e, HubEvent::SessionOpened { session_id, .. } if session_id.0 == 1002),
    )
    .await;
    assert_eq!(hub.session_count(), 1);
    let _hub_closed = tokio::time::timeout(TEST_TIMEOUT, hub_s1.closed())
        .await
        .unwrap();
    assert!(hub_s1.is_closed());
    let s1_err = tokio::time::timeout(TEST_TIMEOUT, s1.closed())
        .await
        .unwrap()
        .to_string();
    assert!(
        s1_err.contains("session replaced"),
        "expected 'session replaced' on evicted client session, got: {s1_err}"
    );

    let hub_s2 = hub.primary_session(&cluster.client.peer_id).unwrap();
    assert_eq!(hub_s2.session_id().0, 1002);
    let h2 = rpc_srv.serve_session(hub_s2);
    let r2 = RpcClient::new(Arc::clone(&s2))
        .call_unary(
            METHOD_UNARY,
            Bytes::from_static(b"p2"),
            RpcCallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(r2.as_ref(), b"p2");
    s2.close(0, "done");
    h1.shutdown();
    h2.shutdown();
    h1.wait().await;
    h2.wait().await;
    hub.drain(Duration::from_secs(1)).await;
}
