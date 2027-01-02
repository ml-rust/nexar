//! Adversarial and edge-case tests for `nexar-transport::h2` proxy and ALPN enforcement.

#![cfg(feature = "http-tunnel")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::net::{Ipv4Addr, SocketAddr};
use std::time::Duration;

use common::{SERVER_DNS, TEST_TIMEOUT, TestFixture};
use nexar_core::{DialTarget, Endpoint, NexarError, PeerAddr, TransportProfile};
use nexar_transport::h2::proxy::connect_via_proxy;
use nexar_transport::{ALPN_NEXAR_H2, Http2TunnelTransport, HttpProxyConfig, ProxyAuth};
use rustls_pki_types::ServerName;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

fn loopback_zero() -> SocketAddr {
    SocketAddr::from((Ipv4Addr::LOCALHOST, 0))
}

fn socket_addr(peer: &PeerAddr) -> SocketAddr {
    match peer {
        PeerAddr::Socket(addr) => *addr,
        other => panic!("expected socket peer address, got {other:?}"),
    }
}

async fn read_connect_headers(stream: &mut TcpStream) {
    let mut buf = Vec::with_capacity(512);
    let mut tmp = [0u8; 512];
    loop {
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            return;
        }
        let n = stream.read(&mut tmp).await.unwrap();
        assert!(n > 0, "client closed before completing CONNECT request");
        buf.extend_from_slice(&tmp[..n]);
    }
}

fn bind_std_listener() -> (std::net::TcpListener, SocketAddr) {
    let l = std::net::TcpListener::bind(loopback_zero()).unwrap();
    l.set_nonblocking(true).unwrap();
    let addr = l.local_addr().unwrap();
    (l, addr)
}

#[tokio::test]
async fn proxy_handles_one_byte_header_segments() {
    let (std_l, proxy_addr) = bind_std_listener();
    let server = tokio::spawn(async move {
        let listener = TcpListener::from_std(std_l).unwrap();
        let (mut client, _) = listener.accept().await.unwrap();
        read_connect_headers(&mut client).await;
        for &byte in b"HTTP/1.1 200 OK\r\nX-Split: yes\r\n\r\n" {
            client.write_all(&[byte]).await.unwrap();
            client.flush().await.unwrap();
            tokio::task::yield_now().await;
        }
        client.write_all(b"after-connect").await.unwrap();
    });

    let mut io = connect_via_proxy(&HttpProxyConfig::new(proxy_addr), "example.com:443")
        .await
        .unwrap();
    let mut out = [0u8; 13];
    io.read_exact(&mut out).await.unwrap();
    assert_eq!(&out, b"after-connect");
    server.await.unwrap();
}

#[tokio::test]
async fn proxy_preserves_trailing_early_tls_bytes_in_same_segment() {
    let fixture = TestFixture::new();
    let (std_l, proxy_addr) = bind_std_listener();
    let proxy_task = tokio::spawn(async move {
        let listener = TcpListener::from_std(std_l).unwrap();
        let (mut client, _) = listener.accept().await.unwrap();
        read_connect_headers(&mut client).await;

        // Send fake early bytes right after `\r\n\r\n` in a single TCP write.
        let combined = b"HTTP/1.1 200 Connection Established\r\n\r\nNOT_TLS_MAGIC";
        client.write_all(combined).await.unwrap();
        client.flush().await.unwrap();
    });

    // 1. Confirm PrefixedIo surfaces trailing bytes intact.
    let mut prefixed = connect_via_proxy(&HttpProxyConfig::new(proxy_addr), "example.com:443")
        .await
        .unwrap();
    let mut magic = [0u8; 13];
    prefixed.read_exact(&mut magic).await.unwrap();
    assert_eq!(&magic, b"NOT_TLS_MAGIC");
    drop(prefixed);
    tokio::time::timeout(TEST_TIMEOUT, proxy_task)
        .await
        .expect("proxy task timed out")
        .unwrap();

    // 2. Confirm tokio-rustls reads the buffered trailing bytes from PrefixedIo and rejects them.
    let (std_l2, proxy_addr2) = bind_std_listener();
    let proxy_task2 = tokio::spawn(async move {
        let listener = TcpListener::from_std(std_l2).unwrap();
        let (mut client, _) = listener.accept().await.unwrap();
        read_connect_headers(&mut client).await;
        client
            .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\nNOT_TLS_MAGIC")
            .await
            .unwrap();
        client.flush().await.unwrap();
    });
    let prefixed2 = connect_via_proxy(&HttpProxyConfig::new(proxy_addr2), "example.com:443")
        .await
        .unwrap();
    let connector = fixture
        .client_cfg(ALPN_NEXAR_H2)
        .build_tcp_connector()
        .unwrap();
    let sni = ServerName::try_from(SERVER_DNS.to_string()).unwrap();
    let tls_err = tokio::time::timeout(TEST_TIMEOUT, connector.connect(sni, prefixed2))
        .await
        .expect("TLS handshake over PrefixedIo timed out")
        .expect_err("expected TLS error when PrefixedIo delivers NOT_TLS_MAGIC");
    assert!(!tls_err.to_string().is_empty());
    tokio::time::timeout(TEST_TIMEOUT, proxy_task2)
        .await
        .expect("proxy task 2 timed out")
        .unwrap();
}

#[tokio::test]
async fn proxy_rejects_invalid_authorities_and_bearer_tokens() {
    let proxy = HttpProxyConfig::new("127.0.0.1:1".parse().unwrap());
    let bad_authorities = [
        "",
        ":443",
        "example.com",
        "example.com:0",
        "example.com:notaport",
        "user@example.com:443",
        "example.com:443/path",
        "[::1:443",
        "example.com:443\x01",
        "example.com:443\x7f",
        "exa mple.com:443",
    ];
    for auth in bad_authorities {
        let err = connect_via_proxy(&proxy, auth)
            .await
            .expect_err("expected InvalidConfig for invalid authority");
        assert!(
            matches!(err, NexarError::InvalidConfig(_)),
            "authority '{auth:?}' returned {err:?}"
        );
    }

    let bad_tokens = [
        "",
        "has space",
        "has\ttab",
        "has\r\ncrlf",
        "has\x01ctl",
        "has\x7fdel",
    ];
    for token in bad_tokens {
        let cfg = proxy.clone().with_auth(ProxyAuth::Bearer(token.into()));
        let err = connect_via_proxy(&cfg, "example.com:443")
            .await
            .expect_err("expected InvalidConfig for invalid bearer token");
        assert!(
            matches!(err, NexarError::InvalidConfig(_)),
            "token '{token:?}' returned {err:?}"
        );
    }
}

#[tokio::test]
async fn h2_server_rejects_peer_without_h2_alpn() {
    let fixture = TestFixture::new();
    let srv_t = Http2TunnelTransport::new(fixture.server_cfg(ALPN_NEXAR_H2));
    let ep = srv_t
        .bind_h2(loopback_zero(), TransportProfile::Wan)
        .await
        .unwrap();
    let addr = socket_addr(&ep.local_addr());

    // Client offers no ALPN protocol at all.
    let no_alpn_tls = nexar_transport::TlsConfig::new(
        std::sync::Arc::clone(&fixture.client_id),
        std::sync::Arc::clone(&fixture.client_verifier),
        std::sync::Arc::clone(&fixture.client_revocation),
    );
    let connector = no_alpn_tls.build_tcp_connector().unwrap();
    let tcp = TcpStream::connect(addr).await.unwrap();
    let sni = ServerName::try_from(SERVER_DNS.to_string()).unwrap();

    let (srv_res, _cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(ep.accept_h2(), connector.connect(sni, tcp))
    })
    .await
    .expect("ALPN rejection timed out");

    let err = srv_res.err().expect("expected TLS error for missing ALPN");
    assert!(
        matches!(err, NexarError::Tls(_)),
        "expected NexarError::Tls, got {err:?}"
    );
    ep.close();
}

#[tokio::test]
async fn duration_max_timeout_does_not_panic() {
    let fixture = TestFixture::new();
    let srv_t = Http2TunnelTransport::new(fixture.server_cfg(ALPN_NEXAR_H2))
        .with_handshake_timeout(Duration::MAX);
    let ep = srv_t
        .bind_h2(loopback_zero(), TransportProfile::Wan)
        .await
        .unwrap();
    let addr = socket_addr(&ep.local_addr());

    let cli_t = Http2TunnelTransport::new(fixture.client_cfg(ALPN_NEXAR_H2))
        .with_handshake_timeout(Duration::MAX)
        .with_proxy(
            HttpProxyConfig::new("127.0.0.1:1".parse().unwrap()).with_timeout(Duration::MAX),
        );

    // Must return an error cleanly without overflowing Instant::now() + timeout.
    let err = cli_t
        .dial_h2(
            DialTarget::Socket {
                addr,
                server_name: SERVER_DNS.to_string(),
            },
            TransportProfile::Wan,
        )
        .await
        .err()
        .expect("expected connect error to closed proxy port");
    assert!(
        matches!(err, NexarError::ConnectionFailed { .. }),
        "unexpected error: {err:?}"
    );
    ep.close();
}
