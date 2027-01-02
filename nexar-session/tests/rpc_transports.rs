//! Cross-transport 4-mode RPC matrix (`Sim`, `Quic`, `TcpTls`, `Http2Tunnel`, `Ipc`).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::net::{Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use bytes::Bytes;
use cyphr_core::{OsCsprng, ResourceLimits};
use cyphr_identity::{PeerIdentityVerifier, TrustPolicy};
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::{ClusterCa, IssuedCertificate, LeafCertRequest};
use nexar_core::{
    BindAddr, Capabilities, CodecFlags, CompressionFlags, Connection, DialTarget, Endpoint,
    FeatureFlags, PROTOCOL_VERSION, PeerAddr, SessionId, TrafficClass, Transport, TransportKind,
    TransportProfile,
};
use nexar_session::rpc::{
    RpcCallOptions, RpcClient, RpcRouter, RpcServer, RpcServerConfig, RpcStatusError,
};
use nexar_session::{Session, SessionConfig, SessionMode};
use nexar_sim::SimNetwork;
use nexar_transport::{
    ALPN_NEXAR_H2, ALPN_NEXAR_QUIC, ALPN_NEXAR_TCP, Http2TunnelTransport, IpcTransport,
    QuicTransport, RevocationHub, TcpTlsTransport, TlsConfig, TlsIdentity, current_unix_secs,
};

const SERVER_DNS: &str = "server.nexar.local";
const CLIENT_DNS: &str = "client.nexar.local";
const TEST_TIMEOUT: Duration = Duration::from_secs(10);

const METHOD_UNARY: u32 = 1;
const METHOD_SERVER_STREAM: u32 = 2;
const METHOD_CLIENT_STREAM: u32 = 3;
const METHOD_BIDI: u32 = 4;

struct TlsFixture {
    server_id: Arc<TlsIdentity>,
    client_id: Arc<TlsIdentity>,
    verifier: Arc<PeerIdentityVerifier>,
    revocation: Arc<RevocationHub>,
}

impl TlsFixture {
    fn new() -> Self {
        let now = current_unix_secs();
        let ca = ClusterCa::generate(
            "nexar-rpc-test-ca",
            KeyAlgorithm::Ed25519,
            now - 7200,
            now + 7200,
            &OsCsprng,
        )
        .unwrap();
        let server_leaf = issue_leaf(&ca, SERVER_DNS, now);
        let client_leaf = issue_leaf(&ca, CLIENT_DNS, now);
        let revocation = Arc::new(RevocationHub::empty());
        let trust = TrustPolicy::PrivateCa {
            anchors: vec![ca.trust_anchor()],
        };
        let verifier = Arc::new(
            PeerIdentityVerifier::new(trust, ResourceLimits::default())
                .unwrap()
                .with_crl_store(revocation.crl_store()),
        );
        Self {
            server_id: to_tls_identity(&server_leaf),
            client_id: to_tls_identity(&client_leaf),
            verifier,
            revocation,
        }
    }

    fn server_cfg(&self, alpn: &[u8]) -> TlsConfig {
        TlsConfig::new(
            Arc::clone(&self.server_id),
            Arc::clone(&self.verifier),
            Arc::clone(&self.revocation),
        )
        .with_alpn_protocols(vec![alpn.to_vec()])
    }

    fn client_cfg(&self, alpn: &[u8]) -> TlsConfig {
        TlsConfig::new(
            Arc::clone(&self.client_id),
            Arc::clone(&self.verifier),
            Arc::clone(&self.revocation),
        )
        .with_alpn_protocols(vec![alpn.to_vec()])
    }
}

fn issue_leaf(ca: &ClusterCa, dns: &str, now: i64) -> IssuedCertificate {
    let req = LeafCertRequest::new(dns, now - 3600, now + 3600)
        .with_dns_san(dns)
        .with_server_auth(true)
        .with_client_auth(true);
    ca.issue_leaf(&req, KeyAlgorithm::Ed25519, &OsCsprng)
        .unwrap()
}

fn to_tls_identity(leaf: &IssuedCertificate) -> Arc<TlsIdentity> {
    Arc::new(
        TlsIdentity::from_pkcs8(
            vec![leaf.cert.der().to_vec()],
            leaf.key_pkcs8_der.as_ref().unwrap(),
        )
        .unwrap(),
    )
}

#[cfg(unix)]
struct TempDirGuard(PathBuf);

#[cfg(unix)]
impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{seq}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

#[cfg(unix)]
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn loopback_zero() -> SocketAddr {
    SocketAddr::from((Ipv4Addr::LOCALHOST, 0))
}

fn socket_addr(peer: &PeerAddr) -> SocketAddr {
    match peer {
        PeerAddr::Socket(addr) => *addr,
        other => panic!("expected socket addr, got {other:?}"),
    }
}

fn test_caps(transport_mask: u32) -> Capabilities {
    Capabilities {
        protocol_min: 1,
        protocol_max: PROTOCOL_VERSION,
        feature_flags: FeatureFlags::DATAGRAMS | FeatureFlags::CLASS_ISOLATION,
        max_frame_bytes: 16 * 1024 * 1024,
        max_concurrent_streams: 256,
        max_datagram_bytes: 1200,
        traffic_class: TrafficClass::Control,
        transport_mask,
        codec_mask: CodecFlags::RAW_BYTES,
        compression_mask: CompressionFlags::NONE,
    }
}

fn build_router() -> RpcRouter {
    let mut router = RpcRouter::new();
    router
        .register_unary(METHOD_UNARY, |_ctx, req| async move {
            Ok(Bytes::from(req.to_ascii_uppercase()))
        })
        .register_server_stream(METHOD_SERVER_STREAM, |_ctx, req, writer| async move {
            let count = usize::from(*req.first().unwrap_or(&0));
            for i in 0..count {
                writer
                    .send_bytes(Bytes::from(format!("chunk-{i}")))
                    .await
                    .map_err(|_| RpcStatusError::cancelled("stopped"))?;
            }
            Ok(())
        })
        .register_client_stream(METHOD_CLIENT_STREAM, |_ctx, mut recv| async move {
            let mut total = 0u64;
            while let Some(chunk) = recv
                .recv_bytes()
                .await
                .map_err(|e| RpcStatusError::internal(e.to_string()))?
            {
                total += chunk.len() as u64;
            }
            Ok(Bytes::copy_from_slice(&total.to_le_bytes()))
        })
        .register_bidi_stream(METHOD_BIDI, |_ctx, mut recv, writer| async move {
            while let Some(chunk) = recv
                .recv_bytes()
                .await
                .map_err(|e| RpcStatusError::internal(e.to_string()))?
            {
                writer
                    .send_bytes(chunk)
                    .await
                    .map_err(|_| RpcStatusError::cancelled("stopped"))?;
            }
            Ok(())
        });
    router
}

async fn run_four_mode_suite(
    srv_conn: Arc<dyn Connection>,
    cli_conn: Arc<dyn Connection>,
    kind: TransportKind,
    sid: u128,
) {
    let caps = test_caps(kind.bit());
    let cfg = SessionConfig {
        mode: SessionMode::Single,
        ..SessionConfig::default()
    };
    let (srv_sess, cli_sess) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            Session::accept_single(srv_conn, &caps, cfg),
            Session::dial_single(cli_conn, SessionId(sid), &caps, cfg),
        )
    })
    .await
    .unwrap();
    let (srv_sess, cli_sess) = (srv_sess.unwrap(), cli_sess.unwrap());

    let server = RpcServer::new(build_router(), RpcServerConfig::default()).unwrap();
    let handle = server.serve_session(Arc::clone(&srv_sess));
    let client = RpcClient::new(Arc::clone(&cli_sess));

    tokio::time::timeout(TEST_TIMEOUT, async {
        // Unary
        let u = client
            .call_unary(
                METHOD_UNARY,
                Bytes::from_static(b"hello"),
                RpcCallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(u, Bytes::from_static(b"HELLO"));

        // ServerStream
        let mut s_recv = client
            .call_server_stream(
                METHOD_SERVER_STREAM,
                Bytes::from_static(&[4]),
                RpcCallOptions::default(),
            )
            .await
            .unwrap();
        let mut count = 0usize;
        while let Some(chunk) = s_recv.recv_bytes().await.unwrap() {
            assert_eq!(chunk, Bytes::from(format!("chunk-{count}")));
            count += 1;
        }
        assert_eq!(count, 4);

        // ClientStream
        let (mut c_send, c_reply) = client
            .call_client_stream(METHOD_CLIENT_STREAM, RpcCallOptions::default())
            .await
            .unwrap();
        c_send.send_bytes(Bytes::from(vec![1u8; 64])).await.unwrap();
        c_send.send_bytes(Bytes::from(vec![2u8; 36])).await.unwrap();
        c_send.finish().await.unwrap();
        let total = u64::from_le_bytes(
            c_reply
                .recv_bytes()
                .await
                .unwrap()
                .as_ref()
                .try_into()
                .unwrap(),
        );
        assert_eq!(total, 100);

        // BidiStream
        let (mut b_send, mut b_recv) = client
            .call_bidi_stream(METHOD_BIDI, RpcCallOptions::default())
            .await
            .unwrap();
        for msg in [b"one".as_slice(), b"two".as_slice(), b"three".as_slice()] {
            b_send
                .send_bytes(Bytes::copy_from_slice(msg))
                .await
                .unwrap();
            let got = b_recv.recv_bytes().await.unwrap().unwrap();
            assert_eq!(got, Bytes::copy_from_slice(msg));
        }
        b_send.finish().await.unwrap();
        assert!(b_recv.recv_bytes().await.unwrap().is_none());
    })
    .await
    .unwrap_or_else(|_| panic!("4-mode RPC suite timed out on {kind:?}"));

    handle.shutdown();
    handle.wait().await;
    cli_sess.close(0, "done");
    srv_sess.close(0, "done");
}

#[tokio::test]
async fn rpc_four_modes_over_sim() {
    let net = SimNetwork::new(42);
    let srv_t = net.transport("srv.nexar.local");
    let cli_t = net.transport("cli.nexar.local");
    let ep = srv_t
        .bind(
            BindAddr::Sim("srv.nexar.local".into()),
            TransportProfile::Datacenter,
        )
        .await
        .unwrap();
    let (s, c) = tokio::join!(
        ep.accept(),
        cli_t.dial(
            DialTarget::Sim("srv.nexar.local".into()),
            TransportProfile::Datacenter
        ),
    );
    run_four_mode_suite(s.unwrap(), c.unwrap(), TransportKind::Sim, 101).await;
    ep.close();
}

#[tokio::test]
async fn rpc_four_modes_over_quic() {
    let fixture = TlsFixture::new();
    let srv_t = QuicTransport::new(fixture.server_cfg(ALPN_NEXAR_QUIC));
    let cli_t = QuicTransport::new(fixture.client_cfg(ALPN_NEXAR_QUIC));
    let ep = srv_t
        .bind_quic(loopback_zero(), TransportProfile::Datacenter)
        .unwrap();
    let target = DialTarget::Socket {
        addr: socket_addr(&ep.local_addr()),
        server_name: SERVER_DNS.to_string(),
    };
    let (s, c) = tokio::join!(
        ep.accept(),
        cli_t.dial(target, TransportProfile::Datacenter)
    );
    run_four_mode_suite(s.unwrap(), c.unwrap(), TransportKind::Quic, 102).await;
    ep.close();
}

#[tokio::test]
async fn rpc_four_modes_over_tcp_tls() {
    let fixture = TlsFixture::new();
    let srv_t = TcpTlsTransport::new(fixture.server_cfg(ALPN_NEXAR_TCP));
    let cli_t = TcpTlsTransport::new(fixture.client_cfg(ALPN_NEXAR_TCP));
    let ep = srv_t
        .bind_tcp(loopback_zero(), TransportProfile::Datacenter)
        .await
        .unwrap();
    let target = DialTarget::Socket {
        addr: socket_addr(&ep.local_addr()),
        server_name: SERVER_DNS.to_string(),
    };
    let (s, c) = tokio::join!(
        ep.accept(),
        cli_t.dial(target, TransportProfile::Datacenter)
    );
    run_four_mode_suite(s.unwrap(), c.unwrap(), TransportKind::TcpTls, 103).await;
    ep.close();
}

#[tokio::test]
async fn rpc_four_modes_over_http2_tunnel() {
    let fixture = TlsFixture::new();
    let srv_t = Http2TunnelTransport::new(fixture.server_cfg(ALPN_NEXAR_H2));
    let cli_t = Http2TunnelTransport::new(fixture.client_cfg(ALPN_NEXAR_H2));
    let ep = srv_t
        .bind_h2(loopback_zero(), TransportProfile::Wan)
        .await
        .unwrap();
    let target = DialTarget::Socket {
        addr: socket_addr(&ep.local_addr()),
        server_name: SERVER_DNS.to_string(),
    };
    let (s, c) = tokio::join!(ep.accept_h2(), cli_t.dial_h2(target, TransportProfile::Wan));
    run_four_mode_suite(s.unwrap(), c.unwrap(), TransportKind::Http2Tunnel, 104).await;
    ep.close();
}

#[cfg(unix)]
#[tokio::test]
async fn rpc_four_modes_over_ipc() {
    let dir = TempDirGuard::new("nexar-rpc-ipc");
    let sock = dir.path().join("rpc.sock");
    let transport = IpcTransport::new();
    let ep = transport
        .bind(BindAddr::Unix(sock.clone()), TransportProfile::Datacenter)
        .await
        .unwrap();
    let (s, c) = tokio::join!(
        ep.accept(),
        transport.dial(DialTarget::Unix(sock), TransportProfile::Datacenter),
    );
    run_four_mode_suite(s.unwrap(), c.unwrap(), TransportKind::Ipc, 105).await;
    ep.close();
}
