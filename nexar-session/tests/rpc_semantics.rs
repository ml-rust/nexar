//! Acceptance tests for strict RPC completion semantics, remaining RPC deadline budget,
//! and `SessionDispatcher` fault isolation.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use nexar_core::{
    BiStream, BindAddr, BoxFuture, Capabilities, CodecFlags, CompressionFlags, Connection,
    ConnectionStats, DialTarget, FeatureFlags, PROTOCOL_VERSION, PeerAddr, PeerClaims, Priority,
    RecvStream, SendStream, SessionId, TrafficClass, Transport, TransportKind, TransportProfile,
};
use nexar_session::rpc::{
    CallHeader, CodecInfo, RawBytesCodec, RpcCallOptions, RpcClient, RpcError, RpcFrame, RpcMode,
    RpcRouter, RpcServer, RpcServerConfig, RpcStatus, RpcStatusError, read_call_header, read_frame,
    write_call_header, write_frame,
};
use nexar_session::{
    DispatcherConfig, Session, SessionConfig, SessionDispatcher, SessionMode, VerifiedSender,
};
use nexar_sim::SimNetwork;

const TIMEOUT: Duration = Duration::from_secs(10);
const METHOD_ECHO: u32 = 1;
const METHOD_STREAM: u32 = 2;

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

async fn sim_pair(seed: u64) -> (Arc<Session>, Arc<Session>) {
    let net = SimNetwork::new(seed);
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
    let (s, c) = tokio::join!(
        ep.accept(),
        cli_t.dial(
            DialTarget::Sim("srv.nexar.local".into()),
            TransportProfile::Datacenter
        )
    );
    pair_from_conns(
        s.unwrap(),
        c.unwrap(),
        TransportKind::Sim.bit(),
        seed as u128,
    )
    .await
}

fn echo_router() -> RpcRouter {
    let mut r = RpcRouter::new();
    r.register_unary(METHOD_ECHO, |_ctx, req| async move { Ok(req) })
        .register_server_stream(METHOD_STREAM, |_ctx, req, w| async move {
            for i in 0..usize::from(*req.first().unwrap_or(&0)) {
                w.send_bytes(Bytes::from(format!("s-{i}")))
                    .await
                    .map_err(|_| RpcStatusError::cancelled("stopped"))?;
            }
            Ok(())
        });
    r
}

#[tokio::test]
async fn strict_rpc_completion_rejects_missing_trailer_ok() {
    let (srv, cli) = sim_pair(61).await;
    let t = tokio::spawn(async move {
        let (mut s, mut r) = srv.accept_bi().await.unwrap().stream.split();
        let _ = (
            read_call_header(r.as_mut()).await.unwrap(),
            read_frame(r.as_mut(), 1024).await.unwrap(),
            read_frame(r.as_mut(), 1024).await.unwrap(),
        );
        write_frame(
            s.as_mut(),
            &RpcFrame::Message(Bytes::from_static(b"hi")),
            1024,
        )
        .await
        .unwrap();
        s.finish().await.unwrap();
    });
    let err = RpcClient::new(cli)
        .call_unary(
            METHOD_ECHO,
            Bytes::from_static(b"q"),
            RpcCallOptions::default(),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, RpcError::Incomplete(_)), "got {err:?}");
    t.await.unwrap();

    let (srv, cli) = sim_pair(62).await;
    let t = tokio::spawn(async move {
        let (mut s, mut r) = srv.accept_bi().await.unwrap().stream.split();
        let _ = (
            read_call_header(r.as_mut()).await.unwrap(),
            read_frame(r.as_mut(), 1024).await.unwrap(),
            read_frame(r.as_mut(), 1024).await.unwrap(),
        );
        write_frame(
            s.as_mut(),
            &RpcFrame::Message(Bytes::from_static(b"p1")),
            1024,
        )
        .await
        .unwrap();
        s.finish().await.unwrap();
    });
    let mut recv = RpcClient::new(cli)
        .call_server_stream(
            METHOD_STREAM,
            Bytes::from_static(&[1]),
            RpcCallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(
        recv.recv_bytes().await.unwrap(),
        Some(Bytes::from_static(b"p1"))
    );
    assert!(matches!(
        recv.recv_bytes().await.unwrap_err(),
        RpcError::Incomplete(_)
    ));
    t.await.unwrap();

    let (srv, cli) = sim_pair(63).await;
    let handle = RpcServer::new(echo_router(), RpcServerConfig::default())
        .unwrap()
        .serve_session(srv);
    let (mut s, mut r) = cli
        .open_bi(TrafficClass::Data, Priority::INTERACTIVE)
        .await
        .unwrap()
        .split();
    let hdr = CallHeader {
        mode: RpcMode::Unary,
        codec_id: RawBytesCodec::codec_id(),
        flags: 0,
        method_id: METHOD_ECHO,
        deadline_ms: 0,
        metadata: Bytes::new(),
    };
    write_call_header(s.as_mut(), &hdr).await.unwrap();
    write_frame(
        s.as_mut(),
        &RpcFrame::Message(Bytes::from_static(b"x")),
        1024,
    )
    .await
    .unwrap();
    s.finish().await.unwrap();
    match read_frame(r.as_mut(), 1024).await.unwrap() {
        Some(RpcFrame::TrailerError(st)) => assert_eq!(st.code, RpcStatus::InvalidArgument),
        other => panic!("expected InvalidArgument TrailerError, got {other:?}"),
    }
    handle.shutdown();
    handle.wait().await;
}

struct DelayedOpenConn {
    inner: Arc<dyn Connection>,
    delay: Duration,
}

impl Connection for DelayedOpenConn {
    fn peer_claims(&self) -> &PeerClaims {
        self.inner.peer_claims()
    }
    fn transport_kind(&self) -> TransportKind {
        self.inner.transport_kind()
    }
    fn remote_addr(&self) -> PeerAddr {
        self.inner.remote_addr()
    }
    fn local_addr(&self) -> PeerAddr {
        self.inner.local_addr()
    }
    fn open_bi(&self, p: Priority) -> BoxFuture<'_, nexar_core::Result<Box<dyn BiStream>>> {
        let d = self.delay;
        Box::pin(async move {
            tokio::time::sleep(d).await;
            self.inner.open_bi(p).await
        })
    }
    fn accept_bi(&self) -> BoxFuture<'_, nexar_core::Result<Box<dyn BiStream>>> {
        self.inner.accept_bi()
    }
    fn open_uni(&self, p: Priority) -> BoxFuture<'_, nexar_core::Result<Box<dyn SendStream>>> {
        self.inner.open_uni(p)
    }
    fn accept_uni(&self) -> BoxFuture<'_, nexar_core::Result<Box<dyn RecvStream>>> {
        self.inner.accept_uni()
    }
    fn stats(&self) -> ConnectionStats {
        self.inner.stats()
    }
    fn close(&self, code: u32, reason: &str) {
        self.inner.close(code, reason);
    }
    fn closed(&self) -> BoxFuture<'_, nexar_core::NexarError> {
        self.inner.closed()
    }
}

#[tokio::test]
async fn remaining_rpc_deadline_budget_and_dispatcher_isolation() {
    let net = SimNetwork::new(71);
    let (srv_t, cli_t) = (net.transport("srv"), net.transport("cli"));
    let ep = srv_t
        .bind(BindAddr::Sim("srv".into()), TransportProfile::Datacenter)
        .await
        .unwrap();
    let (sc, cc) = tokio::join!(
        ep.accept(),
        cli_t.dial(DialTarget::Sim("srv".into()), TransportProfile::Datacenter)
    );
    let delayed: Arc<dyn Connection> = Arc::new(DelayedOpenConn {
        inner: cc.unwrap(),
        delay: Duration::from_millis(120),
    });
    let (srv, cli) = pair_from_conns(sc.unwrap(), delayed, TransportKind::Sim.bit(), 71).await;
    let hdr_task = tokio::spawn(async move {
        let (mut s, mut r) = srv.accept_bi().await.unwrap().stream.split();
        let hdr = read_call_header(r.as_mut()).await.unwrap();
        let _ = write_frame(
            s.as_mut(),
            &RpcFrame::Message(Bytes::from_static(b"ok")),
            64,
        )
        .await;
        let _ = write_frame(s.as_mut(), &RpcFrame::TrailerOk, 64).await;
        let _ = s.finish().await;
        hdr.deadline_ms
    });
    let opts = RpcCallOptions::default().with_deadline(Duration::from_millis(300));
    let _ = RpcClient::new(cli)
        .call_unary(METHOD_ECHO, Bytes::from_static(b"a"), opts)
        .await
        .unwrap();
    let wire_ms = hdr_task.await.unwrap();
    assert!(
        wire_ms > 0 && wire_ms < 250,
        "expected shrunk deadline, got {wire_ms}ms"
    );

    let (srv, cli) = sim_pair(72).await;
    let disp = SessionDispatcher::start(Arc::clone(&srv), DispatcherConfig::default()).unwrap();
    let rpc_handle = RpcServer::new(echo_router(), RpcServerConfig::default())
        .unwrap()
        .serve_on_dispatcher(&disp, 8)
        .unwrap();
    let _vs_rx = VerifiedSender::serve_on_dispatcher(&disp, 1).unwrap();

    let (mut u_s, mut u_r) = cli
        .open_bi(TrafficClass::Data, Priority::BULK)
        .await
        .unwrap()
        .split();
    u_s.write_chunk(Bytes::from_static(b"XXXX1234"))
        .await
        .unwrap();
    u_s.finish().await.unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(1), u_r.read_chunk(1)).await;

    for _ in 0..2 {
        let (mut v_s, _v_r) = cli
            .open_bi(TrafficClass::Bulk, Priority::BULK)
            .await
            .unwrap()
            .split();
        v_s.write_chunk(Bytes::from_static(b"NXVSdata"))
            .await
            .unwrap();
        v_s.finish().await.unwrap();
    }
    tokio::time::timeout(Duration::from_secs(2), async {
        while disp.stats().unknown_protocol < 1 || disp.stats().queue_full < 1 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();

    let reply = RpcClient::new(cli)
        .call_unary(
            METHOD_ECHO,
            Bytes::from_static(b"alive"),
            RpcCallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(reply, Bytes::from_static(b"alive"));
    rpc_handle.shutdown();
    rpc_handle.wait().await;
    disp.shutdown();
}
