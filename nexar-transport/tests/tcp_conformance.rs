//! Integration and conformance tests for `nexar-transport::tcp` and `nexar-transport::mux`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use common::{CLIENT_DNS, SERVER_DNS, TEST_TIMEOUT, TestFixture, issue_leaf, leaf_identity};
use cyphr_core::{OsCsprng, ResourceLimits};
use cyphr_identity::PeerId;
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::ClusterCa;
use nexar_core::{
    BindAddr, Connection, DialTarget, Endpoint, NexarError, PeerAddr, Priority, Transport,
    TransportKind, TransportProfile,
};
use nexar_transport::mux::MAX_MUX_CHUNK_BYTES;
use nexar_transport::{ALPN_NEXAR_TCP, TcpTlsTransport, TlsConfig};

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

#[tokio::test]
async fn tcp_wan_conformance_and_stream_symmetry() {
    let fixture = TestFixture::new();
    let default_srv_tls = TlsConfig::new(
        Arc::clone(&fixture.server_id),
        Arc::clone(&fixture.server_verifier),
        Arc::clone(&fixture.server_revocation),
    );
    let default_cli_tls = TlsConfig::new(
        Arc::clone(&fixture.client_id),
        Arc::clone(&fixture.client_verifier),
        Arc::clone(&fixture.client_revocation),
    );
    let srv_transport = TcpTlsTransport::new(default_srv_tls);
    let cli_transport = TcpTlsTransport::new(default_cli_tls);
    assert_eq!(
        srv_transport.tls().alpn_protocols(),
        &[ALPN_NEXAR_TCP.to_vec()]
    );
    assert_eq!(
        cli_transport.tls().alpn_protocols(),
        &[ALPN_NEXAR_TCP.to_vec()]
    );
    assert_eq!(srv_transport.kind(), TransportKind::TcpTls);

    let ep = srv_transport
        .bind_tcp(loopback_zero(), TransportProfile::Wan)
        .await
        .unwrap();
    let addr = socket_addr(&ep.local_addr());
    assert_ne!(addr.port(), 0);
    assert_eq!(ep.transport_kind(), TransportKind::TcpTls);

    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept_tcp(),
            cli_transport.dial_tcp(target_for(addr), TransportProfile::Wan)
        )
    })
    .await
    .expect("WAN TCP/TLS handshake timed out");

    let srv_conn: Arc<dyn Connection> = srv_res.unwrap();
    let cli_conn: Arc<dyn Connection> = cli_res.unwrap();

    assert_eq!(srv_conn.peer_claims().peer_id, fixture.client_peer_id);
    assert_eq!(cli_conn.peer_claims().peer_id, fixture.server_peer_id);
    assert_eq!(srv_conn.transport_kind(), TransportKind::TcpTls);
    assert_eq!(cli_conn.transport_kind(), TransportKind::TcpTls);
    assert_eq!(srv_conn.max_datagram_size(), Some(1200));

    // Confirm finish() after reset() returns Err(Closed) and double finish() is idempotent.
    let mut reset_send = cli_conn.open_uni(Priority::CONTROL).await.unwrap();
    reset_send.reset(42).unwrap();
    assert!(matches!(reset_send.finish().await, Err(NexarError::Closed)));
    drop(reset_send);

    let mut idemp_send = cli_conn.open_uni(Priority::NORMAL).await.unwrap();
    idemp_send.finish().await.unwrap();
    idemp_send.finish().await.unwrap();
    drop(idemp_send);

    // Accept the two uni streams on server side before running full conformance.
    let mut r1 = srv_conn.accept_uni().await.unwrap();
    let _ = r1.read_chunk(16).await;
    drop(r1);
    let mut r2 = srv_conn.accept_uni().await.unwrap();
    assert!(r2.read_chunk(16).await.unwrap().is_none());
    drop(r2);

    let srv_stats = srv_conn.stats();
    let cli_stats = cli_conn.stats();
    assert_eq!(srv_stats.streams_opened, srv_stats.streams_closed);
    assert_eq!(cli_stats.streams_opened, cli_stats.streams_closed);

    nexar_sim::run_transport_conformance(srv_conn, cli_conn)
        .await
        .unwrap();
    ep.close();
}

#[tokio::test]
async fn tcp_priority_preemption_critical_over_bulk() {
    const BULK_BYTES: usize = 4 * 1024 * 1024;
    const CHUNK_SIZE: usize = MAX_MUX_CHUNK_BYTES;
    const PING_COUNT: usize = 16;

    let fixture = TestFixture::new();
    let srv_transport = TcpTlsTransport::new(fixture.server_cfg(ALPN_NEXAR_TCP));
    let cli_transport = TcpTlsTransport::new(fixture.client_cfg(ALPN_NEXAR_TCP));

    let ep = srv_transport
        .bind_tcp(loopback_zero(), TransportProfile::Wan)
        .await
        .unwrap();
    let addr = socket_addr(&ep.local_addr());

    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept_tcp(),
            cli_transport.dial_tcp(target_for(addr), TransportProfile::Wan)
        )
    })
    .await
    .expect("TCP/TLS handshake timed out");

    let srv_conn: Arc<dyn Connection> = srv_res.unwrap();
    let cli_conn: Arc<dyn Connection> = cli_res.unwrap();

    let (bulk_started_tx, bulk_started_rx) = tokio::sync::oneshot::channel();
    let bulk_finished = Arc::new(AtomicBool::new(false));
    let srv_bulk = Arc::clone(&srv_conn);
    let srv_done = Arc::clone(&bulk_finished);
    let srv_bulk_task = tokio::spawn(async move {
        let mut recv = srv_bulk.accept_uni().await.unwrap();
        let (mut total, mut chunks) = (0usize, 0usize);
        while let Some(chunk) = recv.read_chunk(CHUNK_SIZE).await.unwrap() {
            total = total.saturating_add(chunk.len());
            chunks = chunks.saturating_add(1);
            if chunks.is_multiple_of(16) {
                tokio::time::sleep(Duration::from_millis(8)).await;
            }
        }
        assert_eq!(total, BULK_BYTES);
        srv_done.store(true, Ordering::Release);
    });

    let srv_ctrl = Arc::clone(&srv_conn);
    let srv_ctrl_task = tokio::spawn(async move {
        let (mut send, mut recv) = srv_ctrl.accept_bi().await.unwrap().split();
        for _ in 0..PING_COUNT {
            let msg = recv.read_exact(8).await.unwrap();
            send.write_chunk(msg).await.unwrap();
        }
        send.finish().await.unwrap();
        assert!(recv.read_chunk(16).await.unwrap().is_none());
    });

    let cli_bulk = Arc::clone(&cli_conn);
    let cli_bulk_task = tokio::spawn(async move {
        let mut send = cli_bulk.open_uni(Priority::BULK).await.unwrap();
        let chunk = Bytes::from(vec![0x3cu8; CHUNK_SIZE]);
        let (mut sent, mut signal) = (0usize, Some(bulk_started_tx));
        while sent < BULK_BYTES {
            let len = (BULK_BYTES - sent).min(CHUNK_SIZE);
            let part = if len == CHUNK_SIZE {
                chunk.clone()
            } else {
                chunk.slice(..len)
            };
            send.write_chunk(part).await.unwrap();
            sent = sent.saturating_add(len);
            if sent >= CHUNK_SIZE * 4
                && let Some(tx) = signal.take()
            {
                let _ = tx.send(());
            }
        }
        send.finish().await.unwrap();
    });

    let cli_ctrl = Arc::clone(&cli_conn);
    let latencies = tokio::time::timeout(TEST_TIMEOUT, async move {
        let _ = bulk_started_rx.await;
        let (mut send, mut recv) = cli_ctrl.open_bi(Priority::CRITICAL).await.unwrap().split();
        let mut samples = Vec::with_capacity(PING_COUNT);
        for seq in 0..PING_COUNT {
            let tag = Bytes::copy_from_slice(&(seq as u64).to_be_bytes());
            let started = Instant::now();
            send.write_chunk(tag.clone()).await.unwrap();
            assert_eq!(recv.read_exact(8).await.unwrap(), tag);
            samples.push(started.elapsed());
        }
        send.finish().await.unwrap();
        samples
    })
    .await
    .expect("priority-0 echo messages timed out behind bulk traffic");

    assert!(
        !bulk_finished.load(Ordering::Acquire),
        "all P0 echoes must complete while P5 bulk transfer is still in flight"
    );

    tokio::time::timeout(TEST_TIMEOUT, async {
        srv_bulk_task.await.unwrap();
        srv_ctrl_task.await.unwrap();
        cli_bulk_task.await.unwrap();
    })
    .await
    .expect("bulk or control tasks timed out");

    let mut sorted = latencies;
    sorted.sort();
    let p99 = sorted[sorted.len() - 1];
    assert!(
        p99 < Duration::from_millis(100),
        "critical P0 echo p99 latency {p99:?} exceeded 100 ms under bulk saturation"
    );

    cli_conn.close(0, "done");
    ep.close();
}

#[tokio::test]
async fn tcp_rejects_untrusted_revoked_and_oversized_cert_peers() {
    let fixture = TestFixture::new();
    let srv_transport = TcpTlsTransport::new(fixture.server_cfg(ALPN_NEXAR_TCP));
    let ep = srv_transport
        .bind(BindAddr::from(loopback_zero()), TransportProfile::Wan)
        .await
        .unwrap();
    let addr = socket_addr(&ep.local_addr());

    // Invalid custom tuning and empty server_name.
    let mut invalid = TransportProfile::Wan.tuning();
    invalid.stream_recv_window = invalid.conn_recv_window + 1;
    let bad_profile = TransportProfile::Custom(invalid);
    assert!(matches!(
        srv_transport
            .bind(BindAddr::from(loopback_zero()), bad_profile)
            .await,
        Err(NexarError::InvalidConfig(_))
    ));
    assert!(matches!(
        srv_transport.dial(target_for(addr), bad_profile).await,
        Err(NexarError::InvalidConfig(_))
    ));
    assert!(matches!(
        srv_transport
            .dial(
                DialTarget::Socket {
                    addr,
                    server_name: String::new(),
                },
                TransportProfile::Wan
            )
            .await,
        Err(NexarError::InvalidConfig(_))
    ));

    // Untrusted CA client.
    let rogue_ca = ClusterCa::generate(
        "rogue-tcp-ca",
        KeyAlgorithm::Ed25519,
        fixture.now - 7200,
        fixture.now + 7200,
        &OsCsprng,
    )
    .unwrap();
    let rogue_leaf = issue_leaf(&rogue_ca, CLIENT_DNS, None, fixture.now);
    let rogue_transport = TcpTlsTransport::new(TlsConfig::new(
        leaf_identity(&rogue_leaf),
        Arc::clone(&fixture.client_verifier),
        Arc::clone(&fixture.client_revocation),
    ));
    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept(),
            rogue_transport.dial(target_for(addr), TransportProfile::Wan)
        )
    })
    .await
    .expect("untrusted TCP peer rejection timed out");
    let srv_err = srv_res.err().expect("server must reject untrusted peer");
    assert!(srv_err.is_auth_error(), "unexpected error: {srv_err:?}");
    if let Ok(conn) = cli_res {
        let closed = tokio::time::timeout(TEST_TIMEOUT, conn.closed())
            .await
            .expect("untrusted client must observe server close");
        assert!(closed.is_peer_closed());
    }

    // Revoked peer.
    fixture
        .server_revocation
        .revoke_peer(fixture.client_peer_id);
    let revoked_transport = TcpTlsTransport::new(fixture.client_cfg(ALPN_NEXAR_TCP));
    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept(),
            revoked_transport.dial(target_for(addr), TransportProfile::Wan)
        )
    })
    .await
    .expect("revoked TCP peer rejection timed out");
    let srv_err = srv_res.err().expect("server must reject revoked peer");
    assert!(srv_err.is_auth_error(), "unexpected error: {srv_err:?}");
    if let Ok(conn) = cli_res {
        let closed = tokio::time::timeout(TEST_TIMEOUT, conn.closed())
            .await
            .expect("revoked client must observe server close");
        assert!(closed.is_peer_closed());
    }
    ep.close();

    // Tight ResourceLimits on TlsConfig enforced by server.
    let fixture2 = TestFixture::new();
    let tight_limits = ResourceLimits {
        max_cert_bytes: 32,
        ..ResourceLimits::default()
    };
    let tight_srv = TcpTlsTransport::new(
        fixture2
            .server_cfg(ALPN_NEXAR_TCP)
            .with_limits(tight_limits),
    );
    let ok_cli = TcpTlsTransport::new(fixture2.client_cfg(ALPN_NEXAR_TCP));
    let ep2 = tight_srv
        .bind_tcp(loopback_zero(), TransportProfile::Wan)
        .await
        .unwrap();
    let addr2 = socket_addr(&ep2.local_addr());
    let (srv_res, _cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep2.accept_tcp(),
            ok_cli.dial_tcp(target_for(addr2), TransportProfile::Wan)
        )
    })
    .await
    .expect("tight limits TCP handshake timed out");
    assert!(srv_res.is_err(), "server must enforce tls.limits()");
    ep2.close();
}

#[tokio::test]
async fn tcp_live_cert_rotation_keeps_active_connection_alive() {
    let fixture = TestFixture::new();
    let srv_transport = TcpTlsTransport::new(fixture.server_cfg(ALPN_NEXAR_TCP));
    let cli_transport = TcpTlsTransport::new(fixture.client_cfg(ALPN_NEXAR_TCP));

    let ep = srv_transport
        .bind_tcp(loopback_zero(), TransportProfile::Wan)
        .await
        .unwrap();
    let addr = socket_addr(&ep.local_addr());

    let (srv1, cli1) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept_tcp(),
            cli_transport.dial_tcp(target_for(addr), TransportProfile::Wan)
        )
    })
    .await
    .expect("first TCP/TLS handshake timed out");
    let srv1: Arc<dyn Connection> = srv1.unwrap();
    let cli1: Arc<dyn Connection> = cli1.unwrap();
    assert_eq!(cli1.peer_claims().peer_id, fixture.server_peer_id);

    // Rotate server certificate in place without rebinding endpoint.
    let next_leaf = issue_leaf(&fixture.ca, SERVER_DNS, None, fixture.now);
    let next_peer_id = PeerId::from_spki_sha256(next_leaf.cert.spki_sha256());
    assert_ne!(next_peer_id, fixture.server_peer_id);
    let next_gen = fixture
        .server_id
        .rotate_pkcs8(
            vec![next_leaf.cert.der().to_vec()],
            next_leaf.key_pkcs8_der.as_ref().unwrap(),
        )
        .unwrap();
    assert_eq!(next_gen, 2);

    // Existing active connection must continue serving bi-stream echoes after rotation.
    nexar_sim::assert_bi_stream_echo(&srv1, &cli1)
        .await
        .unwrap();

    // Subsequent handshake on the same endpoint must present the rotated certificate.
    let (srv2, cli2) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept_tcp(),
            cli_transport.dial_tcp(target_for(addr), TransportProfile::Wan)
        )
    })
    .await
    .expect("post-rotation TCP/TLS handshake timed out");
    let srv2: Arc<dyn Connection> = srv2.unwrap();
    let cli2: Arc<dyn Connection> = cli2.unwrap();
    assert_eq!(cli2.peer_claims().peer_id, next_peer_id);
    nexar_sim::assert_bi_stream_echo(&srv2, &cli2)
        .await
        .unwrap();

    cli1.close(0, "done1");
    cli2.close(0, "done2");
    ep.close();
}

#[tokio::test]
async fn tcp_endpoint_close_wakes_blocked_accept() {
    let fixture = TestFixture::new();
    let srv_transport = TcpTlsTransport::new(fixture.server_cfg(ALPN_NEXAR_TCP));
    let ep: Arc<dyn Endpoint> = Arc::from(
        srv_transport
            .bind(BindAddr::from(loopback_zero()), TransportProfile::Wan)
            .await
            .unwrap(),
    );

    let acceptor = Arc::clone(&ep);
    let accept_task = tokio::spawn(async move { acceptor.accept().await });
    tokio::time::sleep(Duration::from_millis(50)).await;
    ep.close();

    let res = tokio::time::timeout(TEST_TIMEOUT, accept_task)
        .await
        .expect("accept task did not wake after endpoint close")
        .unwrap();
    assert!(matches!(res, Err(NexarError::Closed)));
}
