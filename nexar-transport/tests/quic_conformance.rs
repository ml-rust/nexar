//! Integration and conformance tests for `nexar-transport::quic`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use common::{CLIENT_DNS, SERVER_DNS, TEST_TIMEOUT, TestFixture, issue_leaf, leaf_identity};
use cyphr_core::{OsCsprng, ResourceLimits};
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::ClusterCa;
use nexar_core::{
    BindAddr, Connection, DialTarget, Endpoint, NexarError, PeerAddr, Priority, Transport,
    TransportKind, TransportProfile,
};
use nexar_transport::{ALPN_NEXAR_QUIC, QuicTransport, TlsConfig};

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
async fn quic_wan_conformance_and_pq_posture() {
    let fixture = TestFixture::new();
    let srv_transport = QuicTransport::new(fixture.server_cfg(ALPN_NEXAR_QUIC));
    let cli_transport = QuicTransport::new(fixture.client_cfg(ALPN_NEXAR_QUIC));

    let ep = srv_transport
        .bind_quic(loopback_zero(), TransportProfile::Wan)
        .unwrap();
    let addr = socket_addr(&ep.local_addr());
    assert_ne!(addr.port(), 0);
    assert_eq!(ep.transport_kind(), TransportKind::Quic);
    assert_eq!(srv_transport.kind(), TransportKind::Quic);

    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept_quic(),
            cli_transport.dial_quic(target_for(addr), TransportProfile::Wan)
        )
    })
    .await
    .expect("WAN QUIC handshake timed out");

    let srv_conn = srv_res.unwrap();
    let cli_conn = cli_res.unwrap();

    assert_eq!(srv_conn.peer_claims().peer_id, fixture.client_peer_id);
    assert_eq!(cli_conn.peer_claims().peer_id, fixture.server_peer_id);
    assert_eq!(srv_conn.transport_kind(), TransportKind::Quic);
    assert_eq!(cli_conn.transport_kind(), TransportKind::Quic);

    let srv_posture = srv_conn
        .posture()
        .expect("server handshake posture missing");
    let cli_posture = cli_conn
        .posture()
        .expect("client handshake posture missing");
    assert!(
        srv_posture.posture.pq_kx,
        "server must negotiate PQ hybrid kx"
    );
    assert!(
        cli_posture.posture.pq_kx,
        "client must negotiate PQ hybrid kx"
    );
    assert_eq!(
        cli_posture.posture.kx_group.as_deref(),
        Some("X25519MLKEM768")
    );
    assert_eq!(srv_posture.protocol.as_deref(), Some(ALPN_NEXAR_QUIC));

    nexar_sim::run_transport_conformance(
        srv_conn as Arc<dyn Connection>,
        cli_conn as Arc<dyn Connection>,
    )
    .await
    .unwrap();
    ep.close();
}

#[tokio::test]
async fn quic_datacenter_and_edge_profiles_conformance() {
    for profile in [TransportProfile::Datacenter, TransportProfile::Edge] {
        let fixture = TestFixture::new();
        let srv_transport = QuicTransport::new(fixture.server_cfg(ALPN_NEXAR_QUIC));
        let cli_transport = QuicTransport::new(fixture.client_cfg(ALPN_NEXAR_QUIC));

        let ep = srv_transport.bind_quic(loopback_zero(), profile).unwrap();
        let addr = socket_addr(&ep.local_addr());

        let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
            tokio::join!(
                ep.accept_quic(),
                cli_transport.dial_quic(target_for(addr), profile)
            )
        })
        .await
        .expect("profile QUIC handshake timed out");

        let srv_conn = srv_res.unwrap();
        let cli_conn = cli_res.unwrap();
        nexar_sim::run_transport_conformance(
            srv_conn as Arc<dyn Connection>,
            cli_conn as Arc<dyn Connection>,
        )
        .await
        .unwrap();
        ep.close();
    }
}

#[tokio::test]
async fn quic_mismatched_profiles_and_stream_symmetry() {
    let fixture = TestFixture::new();
    let srv_transport = QuicTransport::new(fixture.server_cfg(ALPN_NEXAR_QUIC));
    let cli_transport = QuicTransport::new(fixture.client_cfg(ALPN_NEXAR_QUIC));

    let ep = srv_transport
        .bind_quic(loopback_zero(), TransportProfile::Edge)
        .unwrap();
    let addr = socket_addr(&ep.local_addr());

    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept_quic(),
            cli_transport.dial_quic(target_for(addr), TransportProfile::Datacenter)
        )
    })
    .await
    .expect("Datacenter->Edge handshake timed out");

    let srv_conn: Arc<dyn Connection> = srv_res.unwrap();
    let cli_conn: Arc<dyn Connection> = cli_res.unwrap();

    nexar_sim::assert_bi_stream_echo(&srv_conn, &cli_conn)
        .await
        .unwrap();
    nexar_sim::assert_uni_stream_ordering_and_eof(&srv_conn, &cli_conn)
        .await
        .unwrap();

    // Verify finish() after reset() returns Err(Closed) and double finish() is idempotent.
    let mut reset_send = cli_conn.open_uni(Priority::CONTROL).await.unwrap();
    reset_send.reset(42).unwrap();
    assert!(matches!(reset_send.finish().await, Err(NexarError::Closed)));
    drop(reset_send);

    let mut idemp_send = cli_conn.open_uni(Priority::NORMAL).await.unwrap();
    idemp_send.finish().await.unwrap();
    idemp_send.finish().await.unwrap();
    drop(idemp_send);

    let srv_stats = srv_conn.stats();
    let cli_stats = cli_conn.stats();
    assert_eq!(srv_stats.streams_opened, srv_stats.streams_closed);
    assert_eq!(cli_stats.streams_opened, cli_stats.streams_closed);
    assert!(cli_stats.streams_opened >= 6);

    cli_conn.close(0, "done");
    ep.close();
}

#[tokio::test]
async fn quic_endpoint_close_wakes_blocked_accept() {
    let fixture = TestFixture::new();
    let srv_transport = QuicTransport::new(fixture.server_cfg(ALPN_NEXAR_QUIC));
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

#[tokio::test]
async fn quic_rejects_invalid_custom_profile_and_empty_server_name() {
    let fixture = TestFixture::new();
    let transport = QuicTransport::new(fixture.server_cfg(ALPN_NEXAR_QUIC));

    let mut invalid = TransportProfile::Wan.tuning();
    invalid.stream_recv_window = invalid.conn_recv_window + 1;
    let bad_profile = TransportProfile::Custom(invalid);

    let bind_err = transport
        .bind(BindAddr::from(loopback_zero()), bad_profile)
        .await
        .err()
        .expect("bind must reject invalid custom tuning");
    assert!(matches!(bind_err, NexarError::InvalidConfig(_)));

    let dial_err = transport
        .dial(target_for(loopback_zero()), bad_profile)
        .await
        .err()
        .expect("dial must reject invalid custom tuning");
    assert!(matches!(dial_err, NexarError::InvalidConfig(_)));

    let empty_sni_err = transport
        .dial(
            DialTarget::Socket {
                addr: loopback_zero(),
                server_name: String::new(),
            },
            TransportProfile::Wan,
        )
        .await
        .err()
        .expect("dial must reject empty server_name");
    assert!(matches!(empty_sni_err, NexarError::InvalidConfig(_)));
}

#[tokio::test]
async fn quic_rejects_untrusted_revoked_and_oversized_cert_peers() {
    let fixture = TestFixture::new();
    let srv_transport = QuicTransport::new(fixture.server_cfg(ALPN_NEXAR_QUIC));
    let ep = srv_transport
        .bind(BindAddr::from(loopback_zero()), TransportProfile::Wan)
        .await
        .unwrap();
    let addr = socket_addr(&ep.local_addr());

    // Untrusted CA client.
    let rogue_ca = ClusterCa::generate(
        "rogue-ca",
        KeyAlgorithm::Ed25519,
        fixture.now - 7200,
        fixture.now + 7200,
        &OsCsprng,
    )
    .unwrap();
    let rogue_leaf = issue_leaf(&rogue_ca, CLIENT_DNS, None, fixture.now);
    let rogue_tls = TlsConfig::new(
        leaf_identity(&rogue_leaf),
        Arc::clone(&fixture.client_verifier),
        Arc::clone(&fixture.client_revocation),
    );
    let rogue_transport = QuicTransport::new(rogue_tls);

    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept(),
            rogue_transport.dial(target_for(addr), TransportProfile::Wan)
        )
    })
    .await
    .expect("untrusted peer rejection timed out");
    let srv_err = srv_res.err().expect("server must reject untrusted peer");
    assert!(srv_err.is_auth_error(), "unexpected error: {srv_err:?}");
    if let Ok(conn) = cli_res {
        let closed = tokio::time::timeout(TEST_TIMEOUT, conn.closed())
            .await
            .expect("untrusted client must observe server close");
        assert!(
            closed.is_auth_error(),
            "expected auth error, got: {closed:?}"
        );
        assert!(!closed.is_retryable());
    }

    // Revoked peer.
    fixture
        .server_revocation
        .revoke_peer(fixture.client_peer_id);
    let revoked_transport = QuicTransport::new(fixture.client_cfg(ALPN_NEXAR_QUIC));
    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept(),
            revoked_transport.dial(target_for(addr), TransportProfile::Wan)
        )
    })
    .await
    .expect("revoked peer rejection timed out");
    let srv_err = srv_res.err().expect("server must reject revoked peer");
    assert!(srv_err.is_auth_error(), "unexpected error: {srv_err:?}");
    if let Ok(conn) = cli_res {
        let closed = tokio::time::timeout(TEST_TIMEOUT, conn.closed())
            .await
            .expect("revoked client must observe server close");
        assert!(
            closed.is_auth_error(),
            "expected auth error, got: {closed:?}"
        );
        assert!(!closed.is_retryable());
    }
    ep.close();

    // Tight ResourceLimits on TlsConfig enforced by server.
    let fixture2 = TestFixture::new();
    let tight_limits = ResourceLimits {
        max_cert_bytes: 32,
        ..ResourceLimits::default()
    };
    let tight_srv = QuicTransport::new(
        fixture2
            .server_cfg(ALPN_NEXAR_QUIC)
            .with_limits(tight_limits),
    );
    let ok_cli = QuicTransport::new(fixture2.client_cfg(ALPN_NEXAR_QUIC));
    let ep2 = tight_srv
        .bind_quic(loopback_zero(), TransportProfile::Wan)
        .unwrap();
    let addr2 = socket_addr(&ep2.local_addr());
    let (srv_res, _cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep2.accept_quic(),
            ok_cli.dial_quic(target_for(addr2), TransportProfile::Wan)
        )
    })
    .await
    .expect("tight limits handshake timed out");
    assert!(srv_res.is_err(), "server must enforce tls.limits()");
    ep2.close();
}

#[tokio::test]
async fn quic_default_alpn_and_two_dial_zero_rtt() {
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
    let srv_transport = QuicTransport::new(default_srv_tls);
    let cli_transport = QuicTransport::new(default_cli_tls);
    assert_eq!(
        srv_transport.tls().alpn_protocols(),
        &[ALPN_NEXAR_QUIC.to_vec()]
    );
    assert_eq!(
        cli_transport.tls().alpn_protocols(),
        &[ALPN_NEXAR_QUIC.to_vec()]
    );

    let early_denied = cli_transport
        .dial_early(target_for(loopback_zero()), TransportProfile::Wan)
        .await
        .err()
        .expect("dial_early must fail when resumption is disabled");
    assert!(matches!(early_denied, NexarError::PolicyViolation(_)));

    let resumable_srv = QuicTransport::new(
        fixture
            .server_cfg(ALPN_NEXAR_QUIC)
            .with_resumption_disabled(false),
    );
    let resumable_cli = QuicTransport::new(
        fixture
            .client_cfg(ALPN_NEXAR_QUIC)
            .with_resumption_disabled(false),
    );
    let ep = resumable_srv
        .bind_quic(loopback_zero(), TransportProfile::Wan)
        .unwrap();
    let addr = socket_addr(&ep.local_addr());

    // First dial populates server/client session ticket cache.
    let (srv1, cli1) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept_quic(),
            resumable_cli.dial_quic(target_for(addr), TransportProfile::Wan)
        )
    })
    .await
    .expect("first resumable handshake timed out");
    let srv1: Arc<dyn Connection> = srv1.unwrap();
    let cli1: Arc<dyn Connection> = cli1.unwrap();
    nexar_sim::assert_bi_stream_echo(&srv1, &cli1)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    cli1.close(0, "ticket received");
    drop(srv1);
    drop(cli1);

    // Second dial attempts true 0-RTT using cached rustls ClientConfig + UDP endpoint.
    let (srv2_res, early_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept_quic(),
            resumable_cli.dial_early(target_for(addr), TransportProfile::Wan)
        )
    })
    .await
    .expect("second 0-RTT dial timed out");
    let early = early_res.unwrap();
    assert!(early.is_zero_rtt(), "second dial must enter 0-RTT mode");
    let mut early_send = early.open_early_uni(Priority::CONTROL).await.unwrap();
    let payload = Bytes::from_static(b"early-ping");
    early_send.write_chunk(payload.clone()).await.unwrap();
    early_send.finish().await.unwrap();
    drop(early_send);

    let (cli2, accepted) = early.finish_handshake().await.unwrap();
    assert!(accepted, "server must accept 0-RTT early data");
    assert_eq!(cli2.peer_claims().peer_id, fixture.server_peer_id);
    assert!(cli2.stats().bytes_sent >= payload.len() as u64);

    let srv2 = srv2_res.unwrap();
    let mut recv = srv2.accept_uni().await.unwrap();
    assert_eq!(recv.read_exact(payload.len()).await.unwrap(), payload);
    assert!(recv.read_chunk(8).await.unwrap().is_none());

    ep.close();
}
