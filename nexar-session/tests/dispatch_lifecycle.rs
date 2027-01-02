//! Integration tests for `SessionDispatcher` disconnect auto-close and RPC hot restart.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use cyphr_core::{OsCsprng, ResourceLimits};
use cyphr_identity::{PeerIdentityVerifier, TrustPolicy};
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::{ClusterCa, IssuedCertificate, LeafCertRequest};
use nexar_core::{
    Capabilities, CodecFlags, CompressionFlags, Connection, DialTarget, Endpoint, FeatureFlags,
    NexarError, PROTOCOL_VERSION, PeerAddr, SessionId, TrafficClass, Transport, TransportKind,
    TransportProfile,
};
use nexar_session::rpc::{
    RpcCallOptions, RpcClient, RpcError, RpcRouter, RpcServer, RpcServerConfig,
};
use nexar_session::{
    DispatcherConfig, Session, SessionConfig, SessionDispatcher, SessionMode, VerifiedSender,
};
use nexar_transport::{
    ALPN_NEXAR_QUIC, ALPN_NEXAR_TCP, QuicTransport, RevocationHub, TcpTlsTransport, TlsConfig,
    TlsIdentity, current_unix_secs,
};

const SERVER_DNS: &str = "server.nexar.local";
const CLIENT_DNS: &str = "client.nexar.local";
const TIMEOUT: Duration = Duration::from_secs(10);
const METHOD_ECHO: u32 = 1;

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
            "nexar-lifecycle-ca",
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
            server_id: to_id(&server_leaf),
            client_id: to_id(&client_leaf),
            verifier,
            revocation,
        }
    }

    fn cfg(&self, server: bool, alpn: &[u8]) -> TlsConfig {
        let id = if server {
            &self.server_id
        } else {
            &self.client_id
        };
        TlsConfig::new(
            Arc::clone(id),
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

fn to_id(leaf: &IssuedCertificate) -> Arc<TlsIdentity> {
    Arc::new(
        TlsIdentity::from_pkcs8(
            vec![leaf.cert.der().to_vec()],
            leaf.key_pkcs8_der.as_ref().unwrap(),
        )
        .unwrap(),
    )
}

fn loopback_zero() -> SocketAddr {
    SocketAddr::from((Ipv4Addr::LOCALHOST, 0))
}

fn socket_addr(peer: &PeerAddr) -> SocketAddr {
    match peer {
        PeerAddr::Socket(a) => *a,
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

async fn pair_from_conns(
    sc: Arc<dyn Connection>,
    cc: Arc<dyn Connection>,
    mask: u32,
    sid: u128,
) -> (Arc<Session>, Arc<Session>) {
    let (caps, cfg) = (
        test_caps(mask),
        SessionConfig {
            mode: SessionMode::Single,
            ..SessionConfig::default()
        },
    );
    let (s, c) = tokio::time::timeout(TIMEOUT, async {
        tokio::join!(
            Session::accept_single(sc, &caps, cfg),
            Session::dial_single(cc, SessionId(sid), &caps, cfg)
        )
    })
    .await
    .unwrap();
    (s.unwrap(), c.unwrap())
}

fn echo_router() -> RpcRouter {
    let mut r = RpcRouter::new();
    r.register_unary(METHOD_ECHO, |_ctx, req| async move { Ok(req) });
    r
}

async fn assert_disconnect_auto_closes_consumers(srv: Arc<Session>, cli: Arc<Session>) {
    let disp = SessionDispatcher::start(Arc::clone(&srv), DispatcherConfig::default()).unwrap();
    let rpc_srv = RpcServer::new(echo_router(), RpcServerConfig::default()).unwrap();
    let rpc_handle = rpc_srv.serve_on_dispatcher(&disp, 16).unwrap();
    let mut vs_rx = VerifiedSender::serve_on_dispatcher(&disp, 8).unwrap();

    // Disconnect peer while both consumers are idle; retain disp and do not call shutdown().
    cli.close(0, "peer disconnect");

    let vs_res = tokio::time::timeout(TIMEOUT, async {
        let ((), vs_item) = tokio::join!(rpc_handle.wait(), vs_rx.recv());
        vs_item
    })
    .await
    .unwrap();
    assert!(vs_res.is_none());

    assert!(matches!(
        rpc_srv.serve_on_dispatcher(&disp, 8),
        Err(RpcError::Transport(NexarError::Closed))
    ));
    assert!(matches!(
        VerifiedSender::serve_on_dispatcher(&disp, 4),
        Err(NexarError::Closed)
    ));
    drop(disp);
}

#[tokio::test]
async fn quic_and_tcptls_disconnect_auto_close_idle_consumers() {
    let fx = TlsFixture::new();

    let q_srv = QuicTransport::new(fx.cfg(true, ALPN_NEXAR_QUIC));
    let q_cli = QuicTransport::new(fx.cfg(false, ALPN_NEXAR_QUIC));
    let q_ep = q_srv
        .bind_quic(loopback_zero(), TransportProfile::Datacenter)
        .unwrap();
    let q_tgt = DialTarget::Socket {
        addr: socket_addr(&q_ep.local_addr()),
        server_name: SERVER_DNS.into(),
    };
    let (qs, qc) = tokio::time::timeout(TIMEOUT, async {
        tokio::join!(
            q_ep.accept(),
            q_cli.dial(q_tgt, TransportProfile::Datacenter)
        )
    })
    .await
    .unwrap();
    let (srv, cli) = pair_from_conns(qs.unwrap(), qc.unwrap(), TransportKind::Quic.bit(), 10).await;
    assert_disconnect_auto_closes_consumers(srv, cli).await;
    q_ep.close();

    let t_srv = TcpTlsTransport::new(fx.cfg(true, ALPN_NEXAR_TCP));
    let t_cli = TcpTlsTransport::new(fx.cfg(false, ALPN_NEXAR_TCP));
    let t_ep = t_srv
        .bind_tcp(loopback_zero(), TransportProfile::Datacenter)
        .await
        .unwrap();
    let t_tgt = DialTarget::Socket {
        addr: socket_addr(&t_ep.local_addr()),
        server_name: SERVER_DNS.into(),
    };
    let (ts, tc) = tokio::time::timeout(TIMEOUT, async {
        tokio::join!(
            t_ep.accept(),
            t_cli.dial(t_tgt, TransportProfile::Datacenter)
        )
    })
    .await
    .unwrap();
    let (srv, cli) =
        pair_from_conns(ts.unwrap(), tc.unwrap(), TransportKind::TcpTls.bit(), 11).await;
    assert_disconnect_auto_closes_consumers(srv, cli).await;
    t_ep.close();
}

#[tokio::test]
async fn rpc_server_hot_restart_without_unregister() {
    let fx = TlsFixture::new();
    let q_srv = QuicTransport::new(fx.cfg(true, ALPN_NEXAR_QUIC));
    let q_cli = QuicTransport::new(fx.cfg(false, ALPN_NEXAR_QUIC));
    let q_ep = q_srv
        .bind_quic(loopback_zero(), TransportProfile::Datacenter)
        .unwrap();
    let q_tgt = DialTarget::Socket {
        addr: socket_addr(&q_ep.local_addr()),
        server_name: SERVER_DNS.into(),
    };
    let (qs, qc) = tokio::time::timeout(TIMEOUT, async {
        tokio::join!(
            q_ep.accept(),
            q_cli.dial(q_tgt, TransportProfile::Datacenter)
        )
    })
    .await
    .unwrap();
    let (srv, cli) = pair_from_conns(qs.unwrap(), qc.unwrap(), TransportKind::Quic.bit(), 12).await;

    let disp = SessionDispatcher::start(Arc::clone(&srv), DispatcherConfig::default()).unwrap();
    let rpc_srv = RpcServer::new(echo_router(), RpcServerConfig::default()).unwrap();
    let rpc_cli = RpcClient::new(Arc::clone(&cli));

    let handle1 = rpc_srv.serve_on_dispatcher(&disp, 16).unwrap();
    let got1 = tokio::time::timeout(
        TIMEOUT,
        rpc_cli.call_unary(
            METHOD_ECHO,
            Bytes::from_static(b"first"),
            RpcCallOptions::default(),
        ),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(got1, Bytes::from_static(b"first"));

    handle1.shutdown();
    tokio::time::timeout(TIMEOUT, handle1.wait()).await.unwrap();

    // Re-register without calling unregister_bi.
    let handle2 = rpc_srv.serve_on_dispatcher(&disp, 16).unwrap();
    let got2 = tokio::time::timeout(
        TIMEOUT,
        rpc_cli.call_unary(
            METHOD_ECHO,
            Bytes::from_static(b"second"),
            RpcCallOptions::default(),
        ),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(got2, Bytes::from_static(b"second"));

    handle2.shutdown();
    tokio::time::timeout(TIMEOUT, handle2.wait()).await.unwrap();
    disp.shutdown();
    q_ep.close();
}
