//! Acceptance tests for multiplexed `SessionDispatcher` and `ActiveLivenessProbe`.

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
    BindAddr, Capabilities, CodecFlags, CompressionFlags, Connection, DialTarget, Endpoint,
    FeatureFlags, PROTOCOL_VERSION, PeerAddr, SessionId, TrafficClass, Transport, TransportKind,
    TransportProfile,
};
use nexar_session::rpc::{RpcCallOptions, RpcClient, RpcRouter, RpcServer, RpcServerConfig};
use nexar_session::{
    ActiveLivenessProbe, ChunkBitmap, DispatcherConfig, LivenessProbe, MerkleTree, Session,
    SessionClient, SessionClientConfig, SessionConfig, SessionDispatcher, SessionEvent,
    SessionMode, SliceChunkSource, StaticEndpointResolver, StreamConfig, VecChunkSink,
    VerifiedReceiver, VerifiedSender,
};
use nexar_sim::SimNetwork;
use nexar_transport::{
    ALPN_NEXAR_QUIC, ALPN_NEXAR_TCP, AutoTransport, AutoTransportConfig, QuicTransport,
    RevocationHub, TcpTlsTransport, TlsConfig, TlsIdentity, current_unix_secs,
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
            "nexar-dispatch-ca",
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

    fn cfg(&self, server: bool, alpn: Option<&[u8]>) -> TlsConfig {
        let id = if server {
            &self.server_id
        } else {
            &self.client_id
        };
        let c = TlsConfig::new(
            Arc::clone(id),
            Arc::clone(&self.verifier),
            Arc::clone(&self.revocation),
        );
        match alpn {
            Some(p) => c.with_alpn_protocols(vec![p.to_vec()]),
            None => c,
        }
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

async fn run_multiplexed_suite(srv: Arc<Session>, cli: Arc<Session>) {
    let disp = SessionDispatcher::start(Arc::clone(&srv), DispatcherConfig::default()).unwrap();
    let rpc_srv = RpcServer::new(echo_router(), RpcServerConfig::default()).unwrap();
    let rpc_handle = rpc_srv.serve_on_dispatcher(&disp, 32).unwrap();
    let mut vs_rx = VerifiedSender::serve_on_dispatcher(&disp, 8).unwrap();

    let payload = Bytes::from(
        (0u32..(160 * 1024))
            .map(|i| (i.wrapping_mul(31) % 251) as u8)
            .collect::<Vec<_>>(),
    );
    let mut t_src = SliceChunkSource::new(payload.clone());
    let tree = Arc::new(MerkleTree::build_from_source(&mut t_src).await.unwrap());
    let (root, total_bytes, mask) = (
        tree.root(),
        tree.total_bytes(),
        srv.negotiated().compression_mask,
    );

    let vs_server = tokio::spawn({
        let (tree, payload) = (Arc::clone(&tree), payload.clone());
        async move {
            for _ in 0..2 {
                let inc = vs_rx.recv().await.unwrap();
                let (tree, payload) = (Arc::clone(&tree), payload.clone());
                tokio::spawn(async move {
                    let mut src = SliceChunkSource::new(payload);
                    VerifiedSender::serve_transfer(
                        inc.stream,
                        &tree,
                        &mut src,
                        mask,
                        &StreamConfig::default(),
                    )
                    .await
                    .unwrap();
                });
            }
        }
    });

    let (rpc_cli, probe) = (RpcClient::new(Arc::clone(&cli)), ActiveLivenessProbe::new());
    tokio::time::timeout(TIMEOUT, async {
        let (cli_a, cli_b) = (Arc::clone(&cli), Arc::clone(&cli));
        let rpc_task = tokio::spawn(async move {
            for i in 0u32..8 {
                let msg = Bytes::from(format!("rpc-{i}"));
                let got = rpc_cli
                    .call_unary(METHOD_ECHO, msg.clone(), RpcCallOptions::default())
                    .await
                    .unwrap();
                assert_eq!(got, msg);
            }
        });
        let vs_recv = |c: Arc<Session>| {
            tokio::spawn(async move {
                let mut bm = ChunkBitmap::new(total_bytes).unwrap();
                let mut sink = VecChunkSink::new(total_bytes).unwrap();
                VerifiedReceiver::receive_on_session(
                    &c,
                    root,
                    total_bytes,
                    &mut bm,
                    &mut sink,
                    &StreamConfig::default(),
                )
                .await
                .unwrap();
                sink.into_inner()
            })
        };
        let (vs_a, vs_b) = (vs_recv(cli_a), vs_recv(cli_b));
        let ping_task = tokio::spawn(async move {
            assert!(probe.probe(&cli).await.unwrap() < TIMEOUT);
            assert!(probe.probe(&cli).await.unwrap() < TIMEOUT);
        });
        let (r1, da, db, p1) = tokio::join!(rpc_task, vs_a, vs_b, ping_task);
        r1.unwrap();
        p1.unwrap();
        assert_eq!(da.unwrap(), payload.as_ref());
        assert_eq!(db.unwrap(), payload.as_ref());
        vs_server.await.unwrap();
    })
    .await
    .unwrap();

    tokio::time::timeout(Duration::from_secs(2), async {
        while disp.stats().routed < 10 || disp.stats().pings_answered < 2 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    let st = disp.stats();
    assert_eq!(
        (
            st.routed,
            st.pings_answered,
            st.unknown_protocol,
            st.queue_full
        ),
        (10, 2, 0, 0)
    );
    rpc_handle.shutdown();
    rpc_handle.wait().await;
    disp.shutdown();
}

#[tokio::test]
async fn multiplexed_over_quic_tcptls_and_auto_fallback() {
    let fx = TlsFixture::new();
    let q_srv = QuicTransport::new(fx.cfg(true, Some(ALPN_NEXAR_QUIC)));
    let q_cli = QuicTransport::new(fx.cfg(false, Some(ALPN_NEXAR_QUIC)));
    let q_ep = q_srv
        .bind_quic(loopback_zero(), TransportProfile::Datacenter)
        .unwrap();
    let q_tgt = DialTarget::Socket {
        addr: socket_addr(&q_ep.local_addr()),
        server_name: SERVER_DNS.into(),
    };
    let (qs, qc) = tokio::join!(
        q_ep.accept(),
        q_cli.dial(q_tgt, TransportProfile::Datacenter)
    );
    let (srv, cli) = pair_from_conns(qs.unwrap(), qc.unwrap(), TransportKind::Quic.bit(), 1).await;
    run_multiplexed_suite(srv, cli).await;
    q_ep.close();

    let t_srv = TcpTlsTransport::new(fx.cfg(true, Some(ALPN_NEXAR_TCP)));
    let t_cli = TcpTlsTransport::new(fx.cfg(false, Some(ALPN_NEXAR_TCP)));
    let t_ep = t_srv
        .bind_tcp(loopback_zero(), TransportProfile::Datacenter)
        .await
        .unwrap();
    let t_tgt = DialTarget::Socket {
        addr: socket_addr(&t_ep.local_addr()),
        server_name: SERVER_DNS.into(),
    };
    let (ts, tc) = tokio::join!(
        t_ep.accept(),
        t_cli.dial(t_tgt, TransportProfile::Datacenter)
    );
    let (srv, cli) =
        pair_from_conns(ts.unwrap(), tc.unwrap(), TransportKind::TcpTls.bit(), 2).await;
    run_multiplexed_suite(srv, cli).await;
    t_ep.close();

    // AutoTransport falls back from QUIC to TcpTls against a TCP-only listener.
    let a_ep = t_srv
        .bind_tcp(loopback_zero(), TransportProfile::Datacenter)
        .await
        .unwrap();
    let a_tgt = DialTarget::Socket {
        addr: socket_addr(&a_ep.local_addr()),
        server_name: SERVER_DNS.into(),
    };
    let auto_cli = AutoTransport::new(
        fx.cfg(false, None),
        AutoTransportConfig::default().with_fallback_delay(Duration::from_millis(50)),
    )
    .unwrap();
    let (as_c, ac_c) = tokio::join!(
        a_ep.accept(),
        auto_cli.dial(a_tgt, TransportProfile::Datacenter)
    );
    let ac_c = ac_c.unwrap();
    assert_eq!(ac_c.transport_kind(), TransportKind::TcpTls);
    let mask = TransportKind::Quic.bit() | TransportKind::TcpTls.bit();
    let (srv, cli) = pair_from_conns(as_c.unwrap(), ac_c, mask, 3).await;
    run_multiplexed_suite(srv, cli).await;
    a_ep.close();
}

#[tokio::test]
async fn active_probe_detects_unresponsive_peer() {
    let net = SimNetwork::new(50);
    let (srv_t, cli_t) = (
        net.transport("srv.nexar.local"),
        net.transport("cli.nexar.local"),
    );
    let ep = srv_t
        .bind(
            BindAddr::Sim("srv.nexar.local".into()),
            TransportProfile::Datacenter,
        )
        .await
        .unwrap();
    let caps = test_caps(TransportKind::Sim.bit());
    let server_task = tokio::spawn(async move {
        let conn = ep.accept().await.unwrap();
        let sess = Session::accept_single(conn, &caps, SessionConfig::default())
            .await
            .unwrap();
        let _ = sess.closed().await;
    });
    let cfg = SessionClientConfig {
        liveness_interval: Duration::from_millis(40),
        liveness_timeout: Duration::from_millis(80),
        max_missed_probes: 1,
        ..SessionClientConfig::default()
    };
    let resolver = Arc::new(StaticEndpointResolver::from_targets(vec![DialTarget::Sim(
        "srv.nexar.local".into(),
    )]));
    let client = SessionClient::start_active(
        Arc::new(cli_t),
        resolver,
        test_caps(TransportKind::Sim.bit()),
        cfg,
    )
    .unwrap();
    let mut events = client.subscribe_events();
    tokio::time::timeout(TIMEOUT, async {
        loop {
            if let Ok(SessionEvent::LivenessFailed { error, .. }) = events.recv().await
                && error.contains("timed out")
            {
                break;
            }
        }
    })
    .await
    .unwrap();
    client.shutdown_wait().await;
    let _ = server_task.await;
}
