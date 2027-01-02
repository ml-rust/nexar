//! Integration and conformance tests for `nexar-transport::auto` (`AutoTransport`).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use common::{SERVER_DNS, TEST_TIMEOUT, TestFixture};
use nexar_core::{
    BindAddr, BoxFuture, Connection, DialTarget, Endpoint, NexarError, PeerAddr, Result, Transport,
    TransportKind, TransportProfile,
};
use nexar_transport::{
    ALPN_NEXAR_QUIC, ALPN_NEXAR_TCP, AutoTransport, AutoTransportConfig, QuicTransport,
    TcpTlsEndpoint, TcpTlsTransport,
};
use tokio::net::UdpSocket;
use tokio::task::JoinHandle;

fn loopback_zero() -> SocketAddr {
    SocketAddr::from((Ipv4Addr::LOCALHOST, 0))
}

fn socket_addr(peer: &PeerAddr) -> SocketAddr {
    match peer {
        PeerAddr::Socket(addr) => *addr,
        other => panic!("expected socket peer address, got {other:?}"),
    }
}

fn target_for(addr: SocketAddr) -> DialTarget {
    DialTarget::Socket {
        addr,
        server_name: SERVER_DNS.to_string(),
    }
}

/// Spawns a UDP socket that drains and drops every incoming packet.
async fn spawn_udp_blackhole(addr: SocketAddr) -> std::io::Result<(SocketAddr, JoinHandle<()>)> {
    let sock = UdpSocket::bind(addr).await?;
    let local = sock.local_addr()?;
    let handle = tokio::spawn(async move {
        let mut buf = vec![0u8; 2048];
        loop {
            if sock.recv_from(&mut buf).await.is_err() {
                break;
            }
        }
    });
    Ok((local, handle))
}

/// Binds a TCP/TLS endpoint and a silent UDP blackhole on the same loopback port.
async fn bind_tcp_and_udp_blackhole(
    tcp: &TcpTlsTransport,
    profile: TransportProfile,
) -> (TcpTlsEndpoint, SocketAddr, JoinHandle<()>) {
    for _ in 0..16 {
        let tcp_ep = tcp.bind_tcp(loopback_zero(), profile).await.unwrap();
        let addr = socket_addr(&tcp_ep.local_addr());
        match spawn_udp_blackhole(addr).await {
            Ok((udp_addr, handle)) => {
                assert_eq!(addr, udp_addr);
                return (tcp_ep, addr, handle);
            }
            Err(err) if err.kind() == std::io::ErrorKind::AddrInUse => {
                tcp_ep.close();
            }
            Err(err) => panic!("unexpected UDP blackhole bind error: {err}"),
        }
    }
    panic!("failed to bind matching TCP/TLS endpoint and UDP blackhole port");
}

struct SpyTransport {
    kind: TransportKind,
    dials: Arc<AtomicUsize>,
}

impl Transport for SpyTransport {
    fn kind(&self) -> TransportKind {
        self.kind
    }

    fn bind<'a>(
        &'a self,
        _addr: BindAddr,
        _profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Box<dyn Endpoint>>> {
        Box::pin(async { Err(NexarError::Closed) })
    }

    fn dial<'a>(
        &'a self,
        _target: DialTarget,
        _profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Arc<dyn Connection>>> {
        self.dials.fetch_add(1, Ordering::SeqCst);
        Box::pin(async {
            Err(NexarError::ConnectionFailed {
                target: "spy".into(),
                message: "should not be dialed".into(),
            })
        })
    }
}

#[tokio::test]
async fn auto_conformance_negotiates_quic() {
    let fixture = TestFixture::new();
    let cfg = AutoTransportConfig::default();
    let srv_transport = AutoTransport::new(fixture.server_cfg(ALPN_NEXAR_QUIC), cfg).unwrap();
    let cli_transport = AutoTransport::new(fixture.client_cfg(ALPN_NEXAR_QUIC), cfg).unwrap();

    let ep = srv_transport
        .bind(BindAddr::from(loopback_zero()), TransportProfile::Wan)
        .await
        .unwrap();
    let addr = socket_addr(&ep.local_addr());
    let target = target_for(addr);

    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept(),
            cli_transport.dial(target.clone(), TransportProfile::Wan)
        )
    })
    .await
    .expect("auto QUIC handshake timed out");

    let srv_conn = srv_res.unwrap();
    let cli_conn = cli_res.unwrap();
    assert_eq!(srv_conn.transport_kind(), TransportKind::Quic);
    assert_eq!(cli_conn.transport_kind(), TransportKind::Quic);
    assert_eq!(
        cli_transport.cached_transport(&target),
        Some(TransportKind::Quic)
    );

    nexar_sim::run_transport_conformance(srv_conn, cli_conn)
        .await
        .unwrap();
    ep.close();
}

#[tokio::test]
async fn auto_udp_blackhole_failover_cache_and_quic_upgrade() {
    let fixture = TestFixture::new();
    let tcp_srv = TcpTlsTransport::new(fixture.server_cfg(ALPN_NEXAR_TCP));
    let quic_srv = QuicTransport::new(fixture.server_cfg(ALPN_NEXAR_QUIC));
    let (tcp_ep, addr, blackhole) =
        bind_tcp_and_udp_blackhole(&tcp_srv, TransportProfile::Wan).await;
    let target = target_for(addr);

    let cfg = AutoTransportConfig::default()
        .with_fallback_delay(Duration::from_millis(200))
        .with_reprobe_interval(Duration::from_millis(60))
        .with_reprobe_grace(Duration::from_millis(40));
    let cli_transport = AutoTransport::new(fixture.client_cfg(ALPN_NEXAR_QUIC), cfg).unwrap();

    // 1. Cold dial falls back to TCP/TLS after UDP blackhole delay.
    let start1 = Instant::now();
    let (srv1, cli1) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            tcp_ep.accept_tcp(),
            cli_transport.dial(target.clone(), TransportProfile::Wan)
        )
    })
    .await
    .expect("initial fallback dial timed out");
    let elapsed1 = start1.elapsed();
    let srv1 = srv1.unwrap();
    let cli1 = cli1.unwrap();
    assert_eq!(cli1.transport_kind(), TransportKind::TcpTls);
    assert_eq!(srv1.transport_kind(), TransportKind::TcpTls);
    assert!(
        elapsed1 < Duration::from_millis(300),
        "fallback dial took {elapsed1:?}, expected < 300ms"
    );
    assert_eq!(
        cli_transport.cached_transport(&target),
        Some(TransportKind::TcpTls)
    );
    cli1.close(0, "done-1");
    drop(srv1);
    drop(cli1);

    // 2. Cached dial uses TCP/TLS immediately without waiting for fallback_delay.
    let start2 = Instant::now();
    let (srv2, cli2) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            tcp_ep.accept_tcp(),
            cli_transport.dial(target.clone(), TransportProfile::Wan)
        )
    })
    .await
    .expect("cached TCP/TLS dial timed out");
    let elapsed2 = start2.elapsed();
    let srv2 = srv2.unwrap();
    let cli2 = cli2.unwrap();
    assert_eq!(cli2.transport_kind(), TransportKind::TcpTls);
    assert!(
        elapsed2 < Duration::from_millis(80),
        "cached dial took {elapsed2:?}, expected < 80ms"
    );
    cli2.close(0, "done-2");
    drop(srv2);
    drop(cli2);

    // 3. Remove UDP blackhole, bind real QUIC on the same port, wait past reprobe_interval.
    blackhole.abort();
    let _ = blackhole.await;
    let quic_ep = quic_srv.bind_quic(addr, TransportProfile::Wan).unwrap();
    tokio::time::sleep(Duration::from_millis(80)).await;

    let (srv3, cli3) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            quic_ep.accept_quic(),
            cli_transport.dial(target.clone(), TransportProfile::Wan)
        )
    })
    .await
    .expect("QUIC upgrade re-probe timed out");
    let srv3 = srv3.unwrap();
    let cli3 = cli3.unwrap();
    assert_eq!(cli3.transport_kind(), TransportKind::Quic);
    assert_eq!(srv3.transport_kind(), TransportKind::Quic);
    assert_eq!(
        cli_transport.cached_transport(&target),
        Some(TransportKind::Quic)
    );

    // Verify QUIC endpoint received exactly one connection (no spurious probe).
    let extra = tokio::time::timeout(Duration::from_millis(50), quic_ep.accept_quic()).await;
    assert!(extra.is_err(), "expected no spurious QUIC probe connection");

    cli3.close(0, "done-3");
    quic_ep.close();
    tcp_ep.close();
}

#[tokio::test]
async fn auto_auth_error_fails_fast_without_fallback() {
    let fixture = TestFixture::new();
    let quic_srv = QuicTransport::new(fixture.server_cfg(ALPN_NEXAR_QUIC));
    let ep = quic_srv
        .bind_quic(loopback_zero(), TransportProfile::Wan)
        .unwrap();
    let addr = socket_addr(&ep.local_addr());

    // Deterministically reject server certificate on candidate #0.
    fixture
        .client_revocation
        .revoke_peer(fixture.server_peer_id);
    let quic_cli: Arc<dyn Transport> =
        Arc::new(QuicTransport::new(fixture.client_cfg(ALPN_NEXAR_QUIC)));
    let spy_dials = Arc::new(AtomicUsize::new(0));
    let spy: Arc<dyn Transport> = Arc::new(SpyTransport {
        kind: TransportKind::TcpTls,
        dials: Arc::clone(&spy_dials),
    });

    let cfg = AutoTransportConfig::default().with_fallback_delay(Duration::from_millis(200));
    let auto = AutoTransport::from_transports(vec![quic_cli, spy], cfg).unwrap();

    let accept_task = tokio::spawn(async move { ep.accept_quic().await });
    let err = tokio::time::timeout(
        TEST_TIMEOUT,
        auto.dial(target_for(addr), TransportProfile::Wan),
    )
    .await
    .expect("auth fail-fast dial timed out")
    .err()
    .expect("revoked server must fail dial");
    assert!(err.is_auth_error(), "expected auth error, got {err:?}");
    assert_eq!(
        spy_dials.load(Ordering::SeqCst),
        0,
        "fallback must not be dialed on auth error"
    );
    accept_task.abort();
    let _ = accept_task.await;
}

#[cfg(feature = "http-tunnel")]
mod h2_fallback_tests {
    use nexar_transport::{ALPN_NEXAR_H2, Http2TunnelTransport};

    use super::*;

    struct RemapTransport {
        inner: Arc<dyn Transport>,
        dest: SocketAddr,
    }

    impl Transport for RemapTransport {
        fn kind(&self) -> TransportKind {
            self.inner.kind()
        }

        fn bind<'a>(
            &'a self,
            addr: BindAddr,
            profile: TransportProfile,
        ) -> BoxFuture<'a, Result<Box<dyn Endpoint>>> {
            self.inner.bind(addr, profile)
        }

        fn dial<'a>(
            &'a self,
            target: DialTarget,
            profile: TransportProfile,
        ) -> BoxFuture<'a, Result<Arc<dyn Connection>>> {
            let remapped = match target {
                DialTarget::Socket { server_name, .. } => DialTarget::Socket {
                    addr: self.dest,
                    server_name,
                },
                other => other,
            };
            self.inner.dial(remapped, profile)
        }
    }

    #[tokio::test]
    async fn auto_three_tier_fallback_to_h2() {
        let fixture = TestFixture::new();
        let h2_srv = Http2TunnelTransport::new(fixture.server_cfg(ALPN_NEXAR_H2));
        let h2_ep = h2_srv
            .bind_h2(loopback_zero(), TransportProfile::Wan)
            .await
            .unwrap();
        let h2_addr = socket_addr(&h2_ep.local_addr());

        // Find a port with a silent UDP blackhole and no TCP listener.
        let (dead_addr, blackhole) = spawn_udp_blackhole(loopback_zero()).await.unwrap();
        let target = target_for(dead_addr);

        let quic_cli: Arc<dyn Transport> =
            Arc::new(QuicTransport::new(fixture.client_cfg(ALPN_NEXAR_QUIC)));
        let tcp_cli: Arc<dyn Transport> =
            Arc::new(TcpTlsTransport::new(fixture.client_cfg(ALPN_NEXAR_TCP)));
        let h2_cli: Arc<dyn Transport> = Arc::new(RemapTransport {
            inner: Arc::new(Http2TunnelTransport::new(fixture.client_cfg(ALPN_NEXAR_H2))),
            dest: h2_addr,
        });

        let cfg = AutoTransportConfig::default().with_fallback_delay(Duration::from_millis(50));
        let auto = AutoTransport::from_transports(vec![quic_cli, tcp_cli, h2_cli], cfg).unwrap();

        let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
            tokio::join!(
                h2_ep.accept_h2(),
                auto.dial(target.clone(), TransportProfile::Wan)
            )
        })
        .await
        .expect("three-tier fallback to H2 timed out");

        let srv_conn = srv_res.unwrap();
        let cli_conn = cli_res.unwrap();
        assert_eq!(cli_conn.transport_kind(), TransportKind::Http2Tunnel);
        assert_eq!(srv_conn.transport_kind(), TransportKind::Http2Tunnel);
        assert_eq!(
            auto.cached_transport(&target),
            Some(TransportKind::Http2Tunnel)
        );

        cli_conn.close(0, "done");
        h2_ep.close();
        blackhole.abort();
        let _ = blackhole.await;
    }
}

#[tokio::test]
async fn auto_endpoint_close_wakes_blocked_accept() {
    let fixture = TestFixture::new();
    let cfg = AutoTransportConfig::default();
    let srv = AutoTransport::new(fixture.server_cfg(ALPN_NEXAR_QUIC), cfg).unwrap();
    let ep: Arc<dyn Endpoint> = Arc::from(
        srv.bind(BindAddr::from(loopback_zero()), TransportProfile::Wan)
            .await
            .unwrap(),
    );

    let acceptor = Arc::clone(&ep);
    let task = tokio::spawn(async move { acceptor.accept().await });
    tokio::time::sleep(Duration::from_millis(50)).await;
    ep.close();

    let res = tokio::time::timeout(TEST_TIMEOUT, task)
        .await
        .expect("accept task did not wake after AutoEndpoint::close")
        .unwrap();
    assert!(matches!(res, Err(NexarError::Closed)));
}

#[tokio::test]
async fn auto_config_validation_and_unix_bypass() {
    let fixture = TestFixture::new();
    let tls = fixture.server_cfg(ALPN_NEXAR_QUIC);

    assert!(matches!(
        AutoTransport::new(
            tls.clone(),
            AutoTransportConfig::default().with_fallback_delay(Duration::ZERO),
        ),
        Err(NexarError::InvalidConfig(_))
    ));
    assert!(matches!(
        AutoTransport::new(
            tls.clone(),
            AutoTransportConfig::default().with_max_cache_entries(0),
        ),
        Err(NexarError::InvalidConfig(_))
    ));
    assert!(matches!(
        AutoTransport::new(
            tls.clone(),
            AutoTransportConfig::default()
                .with_dial_timeout(Duration::from_millis(5))
                .with_reprobe_grace(Duration::from_millis(10)),
        ),
        Err(NexarError::InvalidConfig(_))
    ));
    assert!(matches!(
        AutoTransport::from_transports(Vec::new(), AutoTransportConfig::default()),
        Err(NexarError::InvalidConfig(_))
    ));

    let auto = AutoTransport::new(tls, AutoTransportConfig::default()).unwrap();
    assert!(matches!(
        auto.bind(BindAddr::Sim("sim-a".into()), TransportProfile::Wan)
            .await,
        Err(NexarError::Unsupported { .. })
    ));
    assert!(matches!(
        auto.dial(DialTarget::Sim("sim-a".into()), TransportProfile::Wan)
            .await,
        Err(NexarError::Unsupported { .. })
    ));

    #[cfg(all(feature = "ipc", unix))]
    {
        use std::sync::atomic::AtomicU64;

        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "nexar-auto-ipc-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let _guard = TempDirGuard(dir.clone());
        let sock_path = dir.join("auto.sock");

        let ep = auto
            .bind(BindAddr::Unix(sock_path.clone()), TransportProfile::Wan)
            .await
            .unwrap();
        let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
            tokio::join!(
                ep.accept(),
                auto.dial(DialTarget::Unix(sock_path), TransportProfile::Wan)
            )
        })
        .await
        .expect("auto Unix IPC handshake timed out");

        let srv_conn = srv_res.unwrap();
        let cli_conn = cli_res.unwrap();
        assert_eq!(srv_conn.transport_kind(), TransportKind::Ipc);
        assert_eq!(cli_conn.transport_kind(), TransportKind::Ipc);
        assert_eq!(
            auto.cache_len(),
            0,
            "Unix targets must bypass endpoint cache"
        );
        cli_conn.close(0, "done");
        ep.close();
    }
}
