//! Integration and conformance tests for `nexar-transport::h2` (`Http2TunnelTransport`).

#![cfg(feature = "http-tunnel")]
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
use common::{SERVER_DNS, TEST_TIMEOUT, TestFixture};
use http::{Method, Request, StatusCode};
use nexar_core::{
    Connection, DialTarget, Endpoint, NexarError, PeerAddr, Priority, Transport, TransportKind,
    TransportProfile,
};
use nexar_transport::h2::proxy::{MAX_PROXY_RESPONSE_BYTES, connect_via_proxy};
use nexar_transport::mux::MAX_MUX_CHUNK_BYTES;
use nexar_transport::{ALPN_NEXAR_H2, Http2TunnelTransport, HttpProxyConfig, ProxyAuth, TlsConfig};
use rustls_pki_types::ServerName;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;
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

async fn read_connect_headers(stream: &mut TcpStream) -> (String, String) {
    let mut buf = Vec::with_capacity(512);
    let mut tmp = [0u8; 512];
    let end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        let n = stream.read(&mut tmp).await.unwrap();
        assert!(n > 0, "client closed before completing CONNECT request");
        buf.extend_from_slice(&tmp[..n]);
    };
    let text = String::from_utf8(buf[..end].to_vec()).unwrap();
    let first = text.lines().next().unwrap_or("");
    let authority = first.split_whitespace().nth(1).unwrap_or("").to_string();
    (authority, text)
}

fn spawn_mock_proxy(
    forward_to: SocketAddr,
    expected_auth: Option<String>,
) -> (SocketAddr, oneshot::Receiver<String>, JoinHandle<()>) {
    let (auth_tx, auth_rx) = oneshot::channel();
    let std_listener = std::net::TcpListener::bind(loopback_zero()).unwrap();
    std_listener.set_nonblocking(true).unwrap();
    let proxy_addr = std_listener.local_addr().unwrap();

    let handle = tokio::spawn(async move {
        let listener = TcpListener::from_std(std_listener).unwrap();
        let (mut client, _) = listener.accept().await.unwrap();
        let (authority, headers) = read_connect_headers(&mut client).await;
        let _ = auth_tx.send(authority);

        if let Some(expected) = expected_auth {
            let expected_line = format!("Proxy-Authorization: {expected}");
            if !headers.lines().any(|line| line == expected_line) {
                client
                    .write_all(b"HTTP/1.1 407 Proxy Authentication Required\r\n\r\n")
                    .await
                    .unwrap();
                return;
            }
        }

        let mut upstream = TcpStream::connect(forward_to).await.unwrap();
        client
            .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            .await
            .unwrap();
        let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
    });
    (proxy_addr, auth_rx, handle)
}

fn spawn_canned_proxy(response: Vec<u8>) -> (SocketAddr, JoinHandle<()>) {
    let std_listener = std::net::TcpListener::bind(loopback_zero()).unwrap();
    std_listener.set_nonblocking(true).unwrap();
    let proxy_addr = std_listener.local_addr().unwrap();

    let handle = tokio::spawn(async move {
        let listener = TcpListener::from_std(std_listener).unwrap();
        if let Ok((mut client, _)) = listener.accept().await {
            let _ = read_connect_headers(&mut client).await;
            let _ = client.write_all(&response).await;
        }
    });
    (proxy_addr, handle)
}

#[tokio::test]
async fn h2_direct_conformance() {
    let fixture = TestFixture::new();
    let srv_tls = TlsConfig::new(
        Arc::clone(&fixture.server_id),
        Arc::clone(&fixture.server_verifier),
        Arc::clone(&fixture.server_revocation),
    );
    let cli_tls = TlsConfig::new(
        Arc::clone(&fixture.client_id),
        Arc::clone(&fixture.client_verifier),
        Arc::clone(&fixture.client_revocation),
    );
    let srv_t = Http2TunnelTransport::new(srv_tls);
    let cli_t = Http2TunnelTransport::new(cli_tls);
    assert_eq!(srv_t.tls().alpn_protocols(), &[ALPN_NEXAR_H2.to_vec()]);
    assert_eq!(cli_t.tls().alpn_protocols(), &[ALPN_NEXAR_H2.to_vec()]);
    assert_eq!(srv_t.kind(), TransportKind::Http2Tunnel);

    let ep = srv_t
        .bind_h2(loopback_zero(), TransportProfile::Wan)
        .await
        .unwrap();
    let addr = socket_addr(&ep.local_addr());
    assert_eq!(ep.transport_kind(), TransportKind::Http2Tunnel);

    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept_h2(),
            cli_t.dial_h2(target_for(addr), TransportProfile::Wan)
        )
    })
    .await
    .expect("direct H2 tunnel handshake timed out");

    let srv_conn: Arc<dyn Connection> = srv_res.unwrap();
    let cli_conn: Arc<dyn Connection> = cli_res.unwrap();
    assert_eq!(srv_conn.peer_claims().peer_id, fixture.client_peer_id);
    assert_eq!(cli_conn.peer_claims().peer_id, fixture.server_peer_id);
    assert_eq!(srv_conn.transport_kind(), TransportKind::Http2Tunnel);
    assert_eq!(cli_conn.transport_kind(), TransportKind::Http2Tunnel);

    nexar_sim::run_transport_conformance(srv_conn, cli_conn)
        .await
        .unwrap();
    ep.close();
}

#[tokio::test]
async fn h2_proxy_conformance_passes_hostname_without_local_dns() {
    let fixture = TestFixture::new();
    let srv_t = Http2TunnelTransport::new(fixture.server_cfg(ALPN_NEXAR_H2));
    let ep = srv_t
        .bind_h2(loopback_zero(), TransportProfile::Wan)
        .await
        .unwrap();
    let srv_addr = socket_addr(&ep.local_addr());

    let (proxy_addr, seen_authority, proxy_task) = spawn_mock_proxy(srv_addr, None);
    let cli_t = Http2TunnelTransport::new(fixture.client_cfg(ALPN_NEXAR_H2))
        .with_proxy(HttpProxyConfig::new(proxy_addr));

    // SERVER_DNS ("server.nexar.local") is not resolvable via local DNS; proxy receives it directly.
    let target = DialTarget::Host {
        host: SERVER_DNS.to_string(),
        port: srv_addr.port(),
    };
    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(ep.accept_h2(), cli_t.dial_h2(target, TransportProfile::Wan))
    })
    .await
    .expect("proxied H2 tunnel handshake timed out");

    assert_eq!(
        seen_authority.await.unwrap(),
        format!("{SERVER_DNS}:{}", srv_addr.port())
    );
    nexar_sim::run_transport_conformance(srv_res.unwrap(), cli_res.unwrap())
        .await
        .unwrap();
    ep.close();
    let _ = proxy_task.await;
}

#[tokio::test]
async fn h2_proxy_auth_basic_bearer_and_407() {
    let fixture = TestFixture::new();
    let srv_t = Http2TunnelTransport::new(fixture.server_cfg(ALPN_NEXAR_H2));
    let ep = srv_t
        .bind_h2(loopback_zero(), TransportProfile::Wan)
        .await
        .unwrap();
    let srv_addr = socket_addr(&ep.local_addr());

    // Valid Basic auth ("alice:secret" -> "YWxpY2U6c2VjcmV0")
    let (proxy_ok, _, task_ok) = spawn_mock_proxy(srv_addr, Some("Basic YWxpY2U6c2VjcmV0".into()));
    let cli_basic = Http2TunnelTransport::new(fixture.client_cfg(ALPN_NEXAR_H2)).with_proxy(
        HttpProxyConfig::new(proxy_ok).with_auth(ProxyAuth::Basic {
            username: "alice".into(),
            password: "secret".into(),
        }),
    );
    let (srv_res, cli_res) = tokio::join!(
        ep.accept_h2(),
        cli_basic.dial_h2(target_for(srv_addr), TransportProfile::Wan)
    );
    let (s, c) = (srv_res.unwrap(), cli_res.unwrap());
    c.close(0, "ok");
    s.close(0, "ok");
    let _ = task_ok.await;

    // Invalid Basic auth -> 407 -> NexarError::AuthFailed
    let (proxy_407, _, task_407) =
        spawn_mock_proxy(srv_addr, Some("Basic YWxpY2U6c2VjcmV0".into()));
    let cli_bad = Http2TunnelTransport::new(fixture.client_cfg(ALPN_NEXAR_H2)).with_proxy(
        HttpProxyConfig::new(proxy_407).with_auth(ProxyAuth::Basic {
            username: "alice".into(),
            password: "wrong".into(),
        }),
    );
    let err = cli_bad
        .dial_h2(target_for(srv_addr), TransportProfile::Wan)
        .await
        .err()
        .expect("expected 407 AuthFailed error");
    assert!(
        matches!(err, NexarError::AuthFailed(_)),
        "expected AuthFailed on 407, got {err:?}"
    );
    let _ = task_407.await;

    // Valid Bearer auth
    let (proxy_b, _, task_b) = spawn_mock_proxy(srv_addr, Some("Bearer tok-123".into()));
    let cli_bearer = Http2TunnelTransport::new(fixture.client_cfg(ALPN_NEXAR_H2))
        .with_proxy(HttpProxyConfig::new(proxy_b).with_auth(ProxyAuth::Bearer("tok-123".into())));
    let (srv_res, cli_res) = tokio::join!(
        ep.accept_h2(),
        cli_bearer.dial_h2(target_for(srv_addr), TransportProfile::Wan)
    );
    let (s, c) = (srv_res.unwrap(), cli_res.unwrap());
    c.close(0, "ok");
    s.close(0, "ok");
    ep.close();
    let _ = task_b.await;
}

#[tokio::test]
async fn h2_proxy_rejects_502_oversized_tarpit_and_injection() {
    // 502 Bad Gateway
    let (addr_502, t1) = spawn_canned_proxy(b"HTTP/1.1 502 Bad Gateway\r\n\r\n".to_vec());
    let err = connect_via_proxy(&HttpProxyConfig::new(addr_502), "example.com:443")
        .await
        .unwrap_err();
    assert!(matches!(err, NexarError::Transport { .. }), "got {err:?}");
    let _ = t1.await;

    // Oversized response (> MAX_PROXY_RESPONSE_BYTES without terminator)
    let oversized = vec![b'A'; MAX_PROXY_RESPONSE_BYTES + 256];
    let (addr_big, t2) = spawn_canned_proxy(oversized);
    let err = connect_via_proxy(&HttpProxyConfig::new(addr_big), "example.com:443")
        .await
        .unwrap_err();
    assert!(matches!(err, NexarError::Transport { .. }), "got {err:?}");
    let _ = t2.await;

    // Tarpit proxy hits configured timeout
    let std_listener = std::net::TcpListener::bind(loopback_zero()).unwrap();
    std_listener.set_nonblocking(true).unwrap();
    let addr_tarpit = std_listener.local_addr().unwrap();
    let t3 = tokio::spawn(async move {
        let listener = TcpListener::from_std(std_listener).unwrap();
        let (_sock, _) = listener.accept().await.unwrap();
        tokio::time::sleep(Duration::from_secs(5)).await;
    });
    let err = connect_via_proxy(
        &HttpProxyConfig::new(addr_tarpit).with_timeout(Duration::from_millis(80)),
        "example.com:443",
    )
    .await
    .unwrap_err();
    assert!(matches!(err, NexarError::Timeout { .. }), "got {err:?}");
    t3.abort();

    // CRLF and colon injection rejected before network write
    let err_crlf = connect_via_proxy(
        &HttpProxyConfig::new(addr_502),
        "example.com:443\r\nX-Inject: 1",
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_crlf, NexarError::InvalidConfig(_)),
        "got {err_crlf:?}"
    );
    let err_colon = connect_via_proxy(
        &HttpProxyConfig::new(addr_502).with_auth(ProxyAuth::Basic {
            username: "bad:user".into(),
            password: "pw".into(),
        }),
        "example.com:443",
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_colon, NexarError::InvalidConfig(_)),
        "got {err_colon:?}"
    );
}

#[tokio::test]
async fn h2_priority_preemption_critical_over_bulk() {
    const BULK_BYTES: usize = 4 * 1024 * 1024;
    const CHUNK_SIZE: usize = MAX_MUX_CHUNK_BYTES;
    const PING_COUNT: usize = 16;

    let fixture = TestFixture::new();
    let srv_t = Http2TunnelTransport::new(fixture.server_cfg(ALPN_NEXAR_H2));
    let cli_t = Http2TunnelTransport::new(fixture.client_cfg(ALPN_NEXAR_H2));
    let ep = srv_t
        .bind_h2(loopback_zero(), TransportProfile::Wan)
        .await
        .unwrap();
    let addr = socket_addr(&ep.local_addr());

    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept_h2(),
            cli_t.dial_h2(target_for(addr), TransportProfile::Wan)
        )
    })
    .await
    .expect("H2 handshake timed out");

    let srv_conn: Arc<dyn Connection> = srv_res.unwrap();
    let cli_conn: Arc<dyn Connection> = cli_res.unwrap();

    let (bulk_started_tx, bulk_started_rx) = oneshot::channel();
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
        let chunk = Bytes::from(vec![0x5au8; CHUNK_SIZE]);
        let (mut sent, mut signal) = (0usize, Some(bulk_started_tx));
        while sent < BULK_BYTES {
            let len = (BULK_BYTES - sent).min(CHUNK_SIZE);
            send.write_chunk(chunk.slice(..len)).await.unwrap();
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
    let mut latencies = tokio::time::timeout(TEST_TIMEOUT, async move {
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
    .expect("priority-0 echoes timed out behind bulk stream");

    assert!(!bulk_finished.load(Ordering::Acquire));
    srv_bulk_task.await.unwrap();
    srv_ctrl_task.await.unwrap();
    cli_bulk_task.await.unwrap();

    latencies.sort();
    let p99 = latencies[latencies.len() - 1];
    assert!(
        p99 < Duration::from_millis(100),
        "critical P0 echo p99 latency {p99:?} exceeded 100 ms"
    );
    cli_conn.close(0, "done");
    ep.close();
}

#[tokio::test]
async fn h2_invalid_request_rejected_without_crashing_server() {
    let fixture = TestFixture::new();
    let srv_t = Http2TunnelTransport::new(fixture.server_cfg(ALPN_NEXAR_H2));
    let cli_tls = fixture.client_cfg(ALPN_NEXAR_H2);
    let ep = srv_t
        .bind_h2(loopback_zero(), TransportProfile::Wan)
        .await
        .unwrap();
    let addr = socket_addr(&ep.local_addr());

    // Raw H2 client sends GET /wrong
    let connector = cli_tls.build_tcp_connector().unwrap();
    let tcp = TcpStream::connect(addr).await.unwrap();
    let sni = ServerName::try_from(SERVER_DNS.to_string()).unwrap();
    let tls = connector.connect(sni, tcp).await.unwrap();
    let (mut send_req, conn) = h2::client::handshake(tls).await.unwrap();
    let driver = tokio::spawn(async move {
        let _ = conn.await;
    });
    let req = Request::builder()
        .method(Method::GET)
        .uri(format!("https://{addr}/wrong"))
        .body(())
        .unwrap();
    let (resp_fut, _) = send_req.send_request(req, true).unwrap();
    let resp = tokio::time::timeout(TEST_TIMEOUT, resp_fut)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
    driver.abort();

    // Server returns error for invalid request and keeps accepting valid connections.
    assert!(ep.accept_h2().await.is_err());

    let cli_t = Http2TunnelTransport::new(cli_tls);
    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept_h2(),
            cli_t.dial_h2(target_for(addr), TransportProfile::Wan)
        )
    })
    .await
    .unwrap();
    let (s, c) = (srv_res.unwrap(), cli_res.unwrap());
    c.close(0, "ok");
    s.close(0, "ok");
    ep.close();
}
