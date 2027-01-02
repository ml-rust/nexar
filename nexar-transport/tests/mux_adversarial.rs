//! Adversarial and flow-control stress tests for `nexar-transport::mux` and `tcp`.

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
use common::{SERVER_DNS, TEST_TIMEOUT, TestFixture};
use nexar_core::{
    Connection, DialTarget, Endpoint, NexarError, PeerAddr, PeerClaims, PeerId, Priority,
    TransportKind, TransportProfile,
};
use nexar_transport::mux::{
    Frame, FrameHeader, FrameKind, MAX_MUX_CHUNK_BYTES, MAX_MUX_DATAGRAM_BYTES,
    MAX_MUX_GOAWAY_BYTES, MAX_MUX_PING_BYTES, read_frame, write_frame,
};
use nexar_transport::{ALPN_NEXAR_TCP, MuxConnection, TcpTlsTransport};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;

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

fn dummy_claims(byte: u8) -> PeerClaims {
    PeerClaims::from_peer_id(PeerId::from_spki_sha256([byte; 32]))
}

#[tokio::test]
async fn mux_read_frame_enforces_per_kind_caps_before_allocating() {
    let max_data: u64 = 16 * 1024;
    for (kind, len, expected_max) in [
        (
            FrameKind::Ping,
            (MAX_MUX_PING_BYTES + 1) as u32,
            MAX_MUX_PING_BYTES as u64,
        ),
        (
            FrameKind::Pong,
            (MAX_MUX_PING_BYTES + 1) as u32,
            MAX_MUX_PING_BYTES as u64,
        ),
        (
            FrameKind::Datagram,
            (MAX_MUX_DATAGRAM_BYTES + 1) as u32,
            MAX_MUX_DATAGRAM_BYTES as u64,
        ),
        (
            FrameKind::GoAway,
            (MAX_MUX_GOAWAY_BYTES + 1) as u32,
            MAX_MUX_GOAWAY_BYTES as u64,
        ),
        (FrameKind::Data, u32::MAX, max_data),
    ] {
        let hdr = FrameHeader {
            kind,
            priority: 1,
            flags: 0,
            stream_id: 0,
            len,
        };
        let (mut writer, mut reader) = tokio::io::duplex(64);
        writer.write_all(&hdr.encode()).await.unwrap();
        let err = tokio::time::timeout(
            Duration::from_millis(100),
            read_frame(&mut reader, max_data),
        )
        .await
        .expect("read_frame must not wait for oversized payload bytes")
        .expect_err("read_frame must reject oversized header");
        assert!(matches!(
            err,
            NexarError::FrameTooLarge { len: got, max }
                if got == u64::from(len) && max == expected_max
        ));
    }
}

#[tokio::test]
async fn mux_ping_flood_coalesces_pong_and_rejects_oversized_ping() {
    let tuning = TransportProfile::Edge.tuning();
    let (srv_io, mut cli_io) = tokio::io::duplex(256 * 1024);
    let srv_conn = MuxConnection::new(
        srv_io,
        dummy_claims(1),
        TransportKind::TcpTls,
        PeerAddr::Socket(loopback_zero()),
        PeerAddr::Socket(loopback_zero()),
        &tuning,
        false,
    )
    .unwrap();

    // Flood 64 valid 0-byte pings followed by 1 oversized ping.
    let ping0 = Frame::new(FrameKind::Ping, 1, 0, Bytes::new()).unwrap();
    for _ in 0..64 {
        write_frame(&mut cli_io, &ping0).await.unwrap();
    }
    let bad_hdr = FrameHeader {
        kind: FrameKind::Ping,
        priority: 1,
        flags: 0,
        stream_id: 0,
        len: (MAX_MUX_PING_BYTES + 1) as u32,
    };
    cli_io.write_all(&bad_hdr.encode()).await.unwrap();

    let closed_err = tokio::time::timeout(TEST_TIMEOUT, srv_conn.closed())
        .await
        .expect("server must close after oversized Ping");
    assert!(closed_err.is_peer_closed());

    // Drain any coalesced Pong replies and ensure no hang or panic.
    let mut pong_count = 0usize;
    while let Ok(Ok(Some(frame))) = tokio::time::timeout(
        Duration::from_millis(200),
        read_frame(&mut cli_io, 16 * 1024),
    )
    .await
    {
        if frame.header.kind == FrameKind::Pong {
            pong_count += 1;
        }
        if frame.header.kind == FrameKind::GoAway {
            break;
        }
    }
    assert!(pong_count <= 64);
}

#[tokio::test]
async fn mux_edge_five_concurrent_streams_replenish_conn_window() {
    let profile = TransportProfile::Edge;
    let tuning = profile.tuning();
    let per_stream = usize::try_from(tuning.stream_recv_window).unwrap();
    assert!(per_stream * 5 > usize::try_from(tuning.conn_recv_window).unwrap());

    let fixture = TestFixture::new();
    let srv_transport = TcpTlsTransport::new(fixture.server_cfg(ALPN_NEXAR_TCP));
    let cli_transport = TcpTlsTransport::new(fixture.client_cfg(ALPN_NEXAR_TCP));

    let ep = srv_transport
        .bind_tcp(loopback_zero(), profile)
        .await
        .unwrap();
    let addr = socket_addr(&ep.local_addr());

    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept_tcp(),
            cli_transport.dial_tcp(target_for(addr), profile)
        )
    })
    .await
    .expect("Edge handshake timed out");

    let srv_conn: Arc<dyn Connection> = srv_res.unwrap();
    let cli_conn: Arc<dyn Connection> = cli_res.unwrap();

    let srv_task = tokio::spawn(async move {
        let mut set = tokio::task::JoinSet::new();
        for _ in 0..5 {
            let mut recv = srv_conn.accept_uni().await.unwrap();
            set.spawn(async move {
                let mut total = 0usize;
                while let Some(chunk) = recv.read_chunk(MAX_MUX_CHUNK_BYTES).await.unwrap() {
                    total += chunk.len();
                }
                assert_eq!(total, per_stream);
            });
        }
        while let Some(res) = set.join_next().await {
            res.unwrap();
        }
    });

    let cli_sender = Arc::clone(&cli_conn);
    let cli_task = tokio::spawn(async move {
        let mut set = tokio::task::JoinSet::new();
        let payload = Bytes::from(vec![0x5au8; per_stream]);
        for _ in 0..5 {
            let conn = Arc::clone(&cli_sender);
            let data = payload.clone();
            set.spawn(async move {
                let mut send = conn.open_uni(Priority::NORMAL).await.unwrap();
                send.write_chunk(data).await.unwrap();
                send.finish().await.unwrap();
            });
        }
        while let Some(res) = set.join_next().await {
            res.unwrap();
        }
    });

    tokio::time::timeout(TEST_TIMEOUT, async {
        srv_task.await.unwrap();
        cli_task.await.unwrap();
    })
    .await
    .expect("5 concurrent Edge streams stalled on connection window");

    cli_conn.close(0, "done");
    ep.close();
}

#[tokio::test]
async fn mux_rejects_reused_peer_stream_id_after_close() {
    let tuning = TransportProfile::Edge.tuning();
    let (srv_io, mut cli_io) = tokio::io::duplex(64 * 1024);
    let srv_conn = MuxConnection::new(
        srv_io,
        dummy_claims(2),
        TransportKind::TcpTls,
        PeerAddr::Socket(loopback_zero()),
        PeerAddr::Socket(loopback_zero()),
        &tuning,
        false,
    )
    .unwrap();

    // Open client bi stream 0, finish it, and drain it on the server.
    write_frame(
        &mut cli_io,
        &Frame::new(FrameKind::OpenBi, 3, 0, Bytes::new()).unwrap(),
    )
    .await
    .unwrap();
    write_frame(
        &mut cli_io,
        &Frame::new(FrameKind::Fin, 3, 0, Bytes::new()).unwrap(),
    )
    .await
    .unwrap();
    let bi = tokio::time::timeout(TEST_TIMEOUT, srv_conn.accept_bi())
        .await
        .unwrap()
        .unwrap();
    let (mut send, mut recv) = bi.split();
    assert!(recv.read_chunk(16).await.unwrap().is_none());
    send.finish().await.unwrap();
    drop(send);
    drop(recv);

    // Reusing closed stream ID 0 must trigger a protocol error.
    write_frame(
        &mut cli_io,
        &Frame::new(FrameKind::OpenBi, 3, 0, Bytes::new()).unwrap(),
    )
    .await
    .unwrap();
    let err = tokio::time::timeout(TEST_TIMEOUT, srv_conn.closed())
        .await
        .expect("server must close connection on reused stream ID");
    assert!(err.is_peer_closed());
}

#[tokio::test]
async fn mux_write_chunk_cancellation_restores_credit() {
    let mut tuning = TransportProfile::Edge.tuning();
    tuning.stream_recv_window = 64 * 1024;
    tuning.conn_recv_window = 64 * 1024;
    let profile = TransportProfile::Custom(tuning);

    let fixture = TestFixture::new();
    let srv_transport = TcpTlsTransport::new(fixture.server_cfg(ALPN_NEXAR_TCP));
    let cli_transport = TcpTlsTransport::new(fixture.client_cfg(ALPN_NEXAR_TCP));

    let ep = srv_transport
        .bind_tcp(loopback_zero(), profile)
        .await
        .unwrap();
    let addr = socket_addr(&ep.local_addr());

    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept_tcp(),
            cli_transport.dial_tcp(target_for(addr), profile)
        )
    })
    .await
    .unwrap();
    let srv_conn: Arc<dyn Connection> = srv_res.unwrap();
    let cli_conn: Arc<dyn Connection> = cli_res.unwrap();

    let mut send = cli_conn.open_uni(Priority::NORMAL).await.unwrap();
    let mut recv = tokio::time::timeout(TEST_TIMEOUT, srv_conn.accept_uni())
        .await
        .unwrap()
        .unwrap();

    // Exhaust both stream and connection send windows without server reading.
    send.write_chunk(Bytes::from(vec![0x11u8; 64 * 1024]))
        .await
        .unwrap();

    // Next write blocks on credit; cancel it before server drains.
    let blocked = tokio::time::timeout(
        Duration::from_millis(80),
        send.write_chunk(Bytes::from(vec![0x22u8; 16 * 1024])),
    )
    .await;
    assert!(blocked.is_err(), "write_chunk must block when window is 0");

    // Drain initial 64 KiB on server to trigger both stream and conn WindowUpdates.
    let first = tokio::time::timeout(TEST_TIMEOUT, recv.read_exact(64 * 1024))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(first.len(), 64 * 1024);

    // Full 64 KiB must succeed cleanly with zero leaked credit.
    tokio::time::timeout(
        TEST_TIMEOUT,
        send.write_chunk(Bytes::from(vec![0x33u8; 64 * 1024])),
    )
    .await
    .expect("cancelled write leaked flow-control credit")
    .unwrap();
    send.finish().await.unwrap();

    let second = tokio::time::timeout(TEST_TIMEOUT, recv.read_exact(64 * 1024))
        .await
        .unwrap()
        .unwrap();
    assert!(second.iter().all(|&b| b == 0x33));
    assert!(recv.read_chunk(16).await.unwrap().is_none());

    cli_conn.close(0, "done");
    ep.close();
}

#[tokio::test]
async fn tcp_slowloris_idle_client_hits_handshake_timeout() {
    let fixture = TestFixture::new();
    let srv_transport = TcpTlsTransport::new(fixture.server_cfg(ALPN_NEXAR_TCP))
        .with_handshake_timeout(Duration::from_millis(150));
    let cli_transport = TcpTlsTransport::new(fixture.client_cfg(ALPN_NEXAR_TCP));

    let ep = srv_transport
        .bind_tcp(loopback_zero(), TransportProfile::Wan)
        .await
        .unwrap();
    let addr = socket_addr(&ep.local_addr());

    // Open an idle raw TCP socket that sends zero TLS bytes.
    let _idle = TcpStream::connect(addr).await.unwrap();

    // A healthy peer must still complete its handshake promptly.
    let healthy_dial = tokio::spawn(async move {
        cli_transport
            .dial_tcp(target_for(addr), TransportProfile::Wan)
            .await
    });

    let mut saw_timeout = false;
    let mut saw_healthy = false;
    for _ in 0..2 {
        let res = tokio::time::timeout(TEST_TIMEOUT, ep.accept_tcp())
            .await
            .expect("accept_tcp stalled on slowloris peer");
        match res {
            Err(NexarError::Timeout { stage, .. }) => {
                assert_eq!(stage, "tcp_tls_accept_handshake");
                saw_timeout = true;
            }
            Ok(conn) => {
                assert_eq!(conn.peer_claims().peer_id, fixture.client_peer_id);
                saw_healthy = true;
            }
            Err(other) => panic!("unexpected accept error: {other:?}"),
        }
    }
    assert!(
        saw_timeout,
        "slowloris client must trigger handshake timeout"
    );
    assert!(saw_healthy, "healthy client must succeed despite slowloris");

    let cli_conn = healthy_dial.await.unwrap().unwrap();
    cli_conn.close(0, "done");
    ep.close();
}

#[tokio::test]
async fn mux_allows_out_of_order_fresh_ids_and_rejects_reuse_or_gap() {
    let tuning = TransportProfile::Edge.tuning();
    let (srv_io, mut cli_io) = tokio::io::duplex(64 * 1024);
    let srv_conn = MuxConnection::new(
        srv_io,
        dummy_claims(3),
        TransportKind::TcpTls,
        PeerAddr::Socket(loopback_zero()),
        PeerAddr::Socket(loopback_zero()),
        &tuning,
        false,
    )
    .unwrap();

    // Higher-priority OpenBi(4) arriving before lower-priority OpenBi(0) must succeed.
    for (prio, id) in [(0u8, 4u32), (5, 0)] {
        write_frame(
            &mut cli_io,
            &Frame::new(FrameKind::OpenBi, prio, id, Bytes::new()).unwrap(),
        )
        .await
        .unwrap();
        write_frame(
            &mut cli_io,
            &Frame::new(FrameKind::Fin, prio, id, Bytes::new()).unwrap(),
        )
        .await
        .unwrap();
        let (mut send, mut recv) = tokio::time::timeout(TEST_TIMEOUT, srv_conn.accept_bi())
            .await
            .unwrap()
            .unwrap()
            .split();
        assert!(recv.read_chunk(16).await.unwrap().is_none());
        send.finish().await.unwrap();
    }

    // Reusing closed stream ID 0 or 4 must still be rejected.
    for reused in [0u32, 4u32] {
        let (io, mut cli) = tokio::io::duplex(16 * 1024);
        let conn = MuxConnection::new(
            io,
            dummy_claims(4),
            TransportKind::TcpTls,
            PeerAddr::Socket(loopback_zero()),
            PeerAddr::Socket(loopback_zero()),
            &tuning,
            false,
        )
        .unwrap();
        for id in [4u32, 0u32, reused] {
            write_frame(
                &mut cli,
                &Frame::new(FrameKind::OpenBi, 1, id, Bytes::new()).unwrap(),
            )
            .await
            .unwrap();
        }
        let err = tokio::time::timeout(TEST_TIMEOUT, conn.closed())
            .await
            .expect("reused stream ID must close connection");
        assert!(err.is_peer_closed());
    }

    // Jumping beyond max_gap (Edge max_bi_streams=64 => max_gap=1024; watermark=2) must close.
    let too_far = 1027u32 << 2;
    write_frame(
        &mut cli_io,
        &Frame::new(FrameKind::OpenBi, 1, too_far, Bytes::new()).unwrap(),
    )
    .await
    .unwrap();
    let err = tokio::time::timeout(TEST_TIMEOUT, srv_conn.closed())
        .await
        .expect("stream ID beyond max_gap must close connection");
    assert!(err.is_peer_closed());
}
