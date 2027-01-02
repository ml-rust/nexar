//! Loopback UDP and TCP fallback integration tests for `DnsSrvResolver`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use nexar_core::{DialTarget, NexarError};
use nexar_session::{DnsSrvConfig, DnsSrvResolver, EndpointResolver, SeededRng};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, UdpSocket};

#[tokio::test]
async fn dns_srv_resolver_loopback_glue_priority_and_nxdomain() {
    let sock = UdpSocket::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
        .await
        .unwrap();
    let dns_addr = sock.local_addr().unwrap();
    let nxdomain = Arc::new(AtomicBool::new(false));
    let nx_flag = Arc::clone(&nxdomain);

    let srv_task = tokio::spawn(async move {
        let mut buf = [0u8; 512];
        loop {
            let Ok((n, peer)) = sock.recv_from(&mut buf).await else {
                break;
            };
            if n < 12 {
                continue;
            }
            let mut resp = Vec::new();
            resp.extend_from_slice(&buf[0..2]); // TXID
            let is_nx = nx_flag.load(Ordering::Relaxed);
            let flags: u16 = if is_nx { 0x8003 } else { 0x8000 };
            resp.extend_from_slice(&flags.to_be_bytes());
            resp.extend_from_slice(&1u16.to_be_bytes()); // QDCOUNT
            if is_nx {
                resp.extend_from_slice(&0u16.to_be_bytes()); // ANCOUNT
                resp.extend_from_slice(&0u16.to_be_bytes()); // NSCOUNT
                resp.extend_from_slice(&0u16.to_be_bytes()); // ARCOUNT
                resp.extend_from_slice(&buf[12..n]);
            } else {
                resp.extend_from_slice(&1u16.to_be_bytes()); // ANCOUNT
                resp.extend_from_slice(&0u16.to_be_bytes()); // NSCOUNT
                resp.extend_from_slice(&1u16.to_be_bytes()); // ARCOUNT
                resp.extend_from_slice(&buf[12..n]); // echo question
                resp.extend_from_slice(&[0xC0, 0x0C]); // compressed owner
                resp.extend_from_slice(&33u16.to_be_bytes()); // SRV
                resp.extend_from_slice(&1u16.to_be_bytes()); // IN
                resp.extend_from_slice(&30u32.to_be_bytes()); // TTL
                let target = b"\x02n1\x05local\x00";
                resp.extend_from_slice(&((6 + target.len()) as u16).to_be_bytes());
                resp.extend_from_slice(&10u16.to_be_bytes()); // priority
                resp.extend_from_slice(&5u16.to_be_bytes()); // weight
                resp.extend_from_slice(&7443u16.to_be_bytes()); // port
                let target_off = resp.len();
                resp.extend_from_slice(target);
                resp.extend_from_slice(&(0xC000u16 | target_off as u16).to_be_bytes());
                resp.extend_from_slice(&1u16.to_be_bytes()); // A
                resp.extend_from_slice(&1u16.to_be_bytes()); // IN
                resp.extend_from_slice(&30u32.to_be_bytes());
                resp.extend_from_slice(&4u16.to_be_bytes());
                resp.extend_from_slice(&[127, 0, 0, 1]);
            }
            let _ = sock.send_to(&resp, peer).await;
        }
    });

    let cfg = DnsSrvConfig::new("_nexar._tcp.local")
        .with_nameservers(vec![dns_addr])
        .with_query_timeout(Duration::from_secs(2))
        .with_tls_server_name("svc.local");
    let resolver = DnsSrvResolver::new(cfg)
        .unwrap()
        .with_rng(Arc::new(SeededRng::new(5)));
    let eps = resolver.resolve().await.unwrap();
    assert_eq!(eps.len(), 1);
    assert_eq!(
        eps[0].target,
        DialTarget::Socket {
            addr: "127.0.0.1:7443".parse().unwrap(),
            server_name: "svc.local".into(),
        }
    );

    nxdomain.store(true, Ordering::Relaxed);
    assert!(matches!(
        resolver.resolve().await,
        Err(NexarError::ConnectionFailed { .. })
    ));
    srv_task.abort();
}

#[tokio::test]
async fn dns_srv_tcp_fallback_on_truncated_udp_response() {
    let udp = UdpSocket::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
        .await
        .unwrap();
    let dns_addr = udp.local_addr().unwrap();
    let tcp = TcpListener::bind(dns_addr).await.unwrap();

    let udp_task = tokio::spawn(async move {
        let mut buf = [0u8; 512];
        if let Ok((n, peer)) = udp.recv_from(&mut buf).await
            && n >= 12
        {
            let mut resp = Vec::from(&buf[0..2]);
            resp.extend_from_slice(&0x8200u16.to_be_bytes()); // QR=1, TC=1
            resp.extend_from_slice(&[0u8; 8]);
            let _ = udp.send_to(&resp, peer).await;
        }
    });
    let tcp_task = tokio::spawn(async move {
        let Ok((mut stream, _)) = tcp.accept().await else {
            return;
        };
        let mut len_buf = [0u8; 2];
        stream.read_exact(&mut len_buf).await.unwrap();
        let qlen = usize::from(u16::from_be_bytes(len_buf));
        let mut q = vec![0u8; qlen];
        stream.read_exact(&mut q).await.unwrap();
        let mut resp = Vec::from(&q[0..2]);
        resp.extend_from_slice(&0x8000u16.to_be_bytes()); // QR=1, TC=0
        resp.extend_from_slice(&1u16.to_be_bytes()); // QDCOUNT
        resp.extend_from_slice(&1u16.to_be_bytes()); // ANCOUNT
        resp.extend_from_slice(&0u16.to_be_bytes());
        resp.extend_from_slice(&0u16.to_be_bytes());
        resp.extend_from_slice(&q[12..]); // echo question
        resp.extend_from_slice(&[0xC0, 0x0C, 0, 33, 0, 1, 0, 0, 0, 30, 0, 14]);
        resp.extend_from_slice(&[0, 5, 0, 10, 0x1D, 0x13]); // prio=5, weight=10, port=7443
        resp.extend_from_slice(b"\x04node\x01a\x00");
        let rlen = u16::try_from(resp.len()).unwrap();
        stream.write_all(&rlen.to_be_bytes()).await.unwrap();
        stream.write_all(&resp).await.unwrap();
    });

    let cfg = DnsSrvConfig::new("_nexar._tcp.local")
        .with_nameservers(vec![dns_addr])
        .with_query_timeout(Duration::from_secs(2));
    let resolver = DnsSrvResolver::new(cfg)
        .unwrap()
        .with_rng(Arc::new(SeededRng::new(3)));
    let eps = resolver.resolve().await.unwrap();
    assert_eq!(eps.len(), 1);
    assert_eq!(
        eps[0].target,
        DialTarget::Host {
            host: "node.a".into(),
            port: 7443
        }
    );
    udp_task.abort();
    tcp_task.abort();
}
