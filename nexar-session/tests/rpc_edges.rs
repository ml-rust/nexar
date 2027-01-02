//! Targeted edge-case regression tests for `nexar-session::rpc`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use nexar_core::{
    BindAddr, Capabilities, CodecFlags, CompressionFlags, DialTarget, FeatureFlags,
    PROTOCOL_VERSION, Priority, SessionId, TrafficClass, Transport, TransportKind,
    TransportProfile,
};
use nexar_session::rpc::{
    CallHeader, DEFAULT_MAX_MESSAGE_BYTES, RpcCallOptions, RpcClient, RpcError, RpcFrame, RpcMode,
    RpcRouter, RpcServer, RpcServerConfig, RpcStatus, read_frame, write_call_header,
};
use nexar_session::{Session, SessionConfig, SessionMode};
use nexar_sim::SimNetwork;
use tokio::sync::Notify;

const TEST_TIMEOUT: Duration = Duration::from_secs(5);
const CANCEL_SLA: Duration = Duration::from_millis(200);

const METHOD_UNARY: u32 = 1;
const METHOD_CLIENT_STREAM: u32 = 2;
const METHOD_BIDI: u32 = 3;
const METHOD_SLOW_FINISH: u32 = 4;

async fn sim_session_pair(codec_mask: u32) -> (Arc<Session>, Arc<Session>) {
    let net = SimNetwork::new(77);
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
            TransportProfile::Datacenter,
        ),
    );
    let caps = Capabilities {
        protocol_min: 1,
        protocol_max: PROTOCOL_VERSION,
        feature_flags: FeatureFlags::DATAGRAMS | FeatureFlags::CLASS_ISOLATION,
        max_frame_bytes: 16 * 1024 * 1024,
        max_concurrent_streams: 256,
        max_datagram_bytes: 1200,
        traffic_class: TrafficClass::Control,
        transport_mask: TransportKind::Sim.bit(),
        codec_mask,
        compression_mask: CompressionFlags::NONE,
    };
    let cfg = SessionConfig {
        mode: SessionMode::Single,
        ..SessionConfig::default()
    };
    let (srv_sess, cli_sess) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            Session::accept_single(s.unwrap(), &caps, cfg),
            Session::dial_single(c.unwrap(), SessionId(90), &caps, cfg),
        )
    })
    .await
    .unwrap();
    (srv_sess.unwrap(), cli_sess.unwrap())
}

#[tokio::test]
async fn client_stream_drop_cancels_server_within_sla() {
    let (srv_sess, cli_sess) = sim_session_pair(CodecFlags::RAW_BYTES).await;
    let started = Arc::new(Notify::new());
    let done = Arc::new(Notify::new());
    let (s_c, d_c) = (Arc::clone(&started), Arc::clone(&done));

    let mut router = RpcRouter::new();
    router.register_client_stream(METHOD_CLIENT_STREAM, move |ctx, _recv| {
        let (s, d) = (Arc::clone(&s_c), Arc::clone(&d_c));
        async move {
            s.notify_one();
            ctx.cancel.cancelled().await;
            d.notify_one();
            Ok(Bytes::new())
        }
    });
    let handle = RpcServer::new(router, RpcServerConfig::default())
        .unwrap()
        .serve_session(srv_sess);
    let client = RpcClient::new(cli_sess);

    let (send, reply) = client
        .call_client_stream(METHOD_CLIENT_STREAM, RpcCallOptions::default())
        .await
        .unwrap();
    tokio::time::timeout(TEST_TIMEOUT, started.notified())
        .await
        .unwrap();
    let t0 = Instant::now();
    drop((send, reply));
    tokio::time::timeout(CANCEL_SLA, done.notified())
        .await
        .expect("client-stream cancel token must fire < 200 ms");
    assert!(t0.elapsed() < CANCEL_SLA);

    handle.shutdown();
    handle.wait().await;
}

#[tokio::test]
async fn send_stream_and_bidi_enforce_deadline() {
    let (srv_sess, cli_sess) = sim_session_pair(CodecFlags::RAW_BYTES).await;
    let mut router = RpcRouter::new();
    router
        .register_unary(METHOD_UNARY, |_ctx, req| async move { Ok(req) })
        .register_client_stream(METHOD_CLIENT_STREAM, |ctx, _recv| async move {
            ctx.cancel.cancelled().await;
            Ok(Bytes::new())
        })
        .register_bidi_stream(METHOD_BIDI, |ctx, _recv, _writer| async move {
            ctx.cancel.cancelled().await;
            Ok(())
        });

    let handle = RpcServer::new(router, RpcServerConfig::default())
        .unwrap()
        .serve_session(srv_sess);
    let client = RpcClient::new(cli_sess);

    let (mut c_send, _c_reply) = client
        .call_client_stream(
            METHOD_CLIENT_STREAM,
            RpcCallOptions::default().with_deadline(Duration::from_millis(50)),
        )
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(75)).await;
    assert!(matches!(
        c_send.send_bytes(Bytes::from_static(b"late")).await,
        Err(RpcError::DeadlineExceeded)
    ));

    let (mut b_send, _b_recv) = client
        .call_bidi_stream(
            METHOD_BIDI,
            RpcCallOptions::default().with_deadline(Duration::from_millis(50)),
        )
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(75)).await;
    assert!(matches!(
        b_send.finish().await,
        Err(RpcError::DeadlineExceeded)
    ));

    // Session stays healthy for subsequent calls.
    assert_eq!(
        client
            .call_unary(
                METHOD_UNARY,
                Bytes::from_static(b"ok"),
                RpcCallOptions::default()
            )
            .await
            .unwrap(),
        Bytes::from_static(b"ok")
    );
    handle.shutdown();
    handle.wait().await;
}

#[tokio::test]
async fn wrong_mode_and_invalid_codec_rejected_preserving_session() {
    let (srv_sess, cli_sess) = sim_session_pair(CodecFlags::RAW_BYTES).await;
    let mut router = RpcRouter::new();
    router.register_unary(METHOD_UNARY, |_ctx, req| async move { Ok(req) });
    let handle = RpcServer::new(router, RpcServerConfig::default())
        .unwrap()
        .serve_session(srv_sess);
    let client = RpcClient::new(Arc::clone(&cli_sess));

    // Wrong mode: call a Unary method using ServerStream mode.
    let mut wrong_mode = client
        .call_server_stream(
            METHOD_UNARY,
            Bytes::from_static(b"x"),
            RpcCallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(
        wrong_mode.recv_bytes().await.unwrap_err().status_code(),
        Some(RpcStatus::InvalidArgument)
    );

    // Client rejects unknown and unnegotiated codec IDs locally.
    assert!(matches!(
        client
            .call_unary(
                METHOD_UNARY,
                Bytes::from_static(b"x"),
                RpcCallOptions::default().with_codec_id(99),
            )
            .await,
        Err(RpcError::Codec(_))
    ));
    assert!(matches!(
        client
            .call_unary(
                METHOD_UNARY,
                Bytes::from_static(b"x"),
                RpcCallOptions::default().with_codec_id(4),
            )
            .await,
        Err(RpcError::Codec(_))
    ));

    // Server rejects raw wire unknown codec_id=99 with Unimplemented.
    let (mut send, mut recv) = cli_sess
        .open_bi(TrafficClass::Data, Priority::INTERACTIVE)
        .await
        .unwrap()
        .split();
    write_call_header(
        send.as_mut(),
        &CallHeader {
            mode: RpcMode::Unary,
            codec_id: 99,
            flags: 0,
            method_id: METHOD_UNARY,
            deadline_ms: 0,
            metadata: Bytes::new(),
        },
    )
    .await
    .unwrap();
    let frame = read_frame(recv.as_mut(), DEFAULT_MAX_MESSAGE_BYTES)
        .await
        .unwrap()
        .unwrap();
    match frame {
        RpcFrame::TrailerError(err) => assert_eq!(err.code, RpcStatus::Unimplemented),
        other => panic!("expected TrailerError(Unimplemented), got {other:?}"),
    }

    // Server rejects raw wire unnegotiated codec_id=4 (JSON) with InvalidArgument.
    let (mut send2, mut recv2) = cli_sess
        .open_bi(TrafficClass::Data, Priority::INTERACTIVE)
        .await
        .unwrap()
        .split();
    write_call_header(
        send2.as_mut(),
        &CallHeader {
            mode: RpcMode::Unary,
            codec_id: 4,
            flags: 0,
            method_id: METHOD_UNARY,
            deadline_ms: 0,
            metadata: Bytes::new(),
        },
    )
    .await
    .unwrap();
    let frame2 = read_frame(recv2.as_mut(), DEFAULT_MAX_MESSAGE_BYTES)
        .await
        .unwrap()
        .unwrap();
    match frame2 {
        RpcFrame::TrailerError(err) => assert_eq!(err.code, RpcStatus::InvalidArgument),
        other => panic!("expected TrailerError(InvalidArgument), got {other:?}"),
    }

    // Session stays healthy.
    assert_eq!(
        client
            .call_unary(
                METHOD_UNARY,
                Bytes::from_static(b"alive"),
                RpcCallOptions::default()
            )
            .await
            .unwrap(),
        Bytes::from_static(b"alive")
    );
    handle.shutdown();
    handle.wait().await;
}

#[tokio::test]
async fn session_handle_wait_drains_inflight_handlers() {
    let (srv_sess, cli_sess) = sim_session_pair(CodecFlags::RAW_BYTES).await;
    let started = Arc::new(Notify::new());
    let finished = Arc::new(AtomicBool::new(false));
    let (s_c, f_c) = (Arc::clone(&started), Arc::clone(&finished));

    let mut router = RpcRouter::new();
    router.register_unary(METHOD_SLOW_FINISH, move |ctx, req| {
        let (s, f) = (Arc::clone(&s_c), Arc::clone(&f_c));
        async move {
            s.notify_one();
            ctx.cancel.cancelled().await;
            tokio::time::sleep(Duration::from_millis(15)).await;
            f.store(true, Ordering::SeqCst);
            Ok(req)
        }
    });
    let handle = RpcServer::new(router, RpcServerConfig::default())
        .unwrap()
        .serve_session(srv_sess);
    let client = RpcClient::new(cli_sess);

    let call = tokio::spawn(async move {
        let _ = client
            .call_unary(
                METHOD_SLOW_FINISH,
                Bytes::from_static(b"drain"),
                RpcCallOptions::default(),
            )
            .await;
    });
    tokio::time::timeout(TEST_TIMEOUT, started.notified())
        .await
        .unwrap();
    handle.shutdown();
    handle.wait().await;
    assert!(
        finished.load(Ordering::SeqCst),
        "handle.wait() must drain in-flight dispatch tasks before returning"
    );
    let _ = call.await;
}
