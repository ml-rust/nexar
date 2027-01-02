//! Integration tests for `nexar-session::rpc` modes, codecs, deadlines, cancellation, and caps.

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
    RpcCallOptions, RpcClient, RpcError, RpcRouter, RpcServer, RpcServerConfig, RpcStatus,
    RpcStatusError,
};
use nexar_session::{Session, SessionConfig, SessionMode};
use nexar_sim::SimNetwork;
use tokio::sync::{Notify, watch};

const TEST_TIMEOUT: Duration = Duration::from_secs(5);
const CANCEL_SLA: Duration = Duration::from_millis(200);

const METHOD_UNARY_ECHO: u32 = 1;
const METHOD_SERVER_STREAM: u32 = 2;
const METHOD_CLIENT_STREAM_SUM: u32 = 3;
const METHOD_BIDI_ECHO: u32 = 4;
const METHOD_SLOW: u32 = 10;
const METHOD_ERROR: u32 = 11;
const METHOD_HOLD: u32 = 12;
const METHOD_UNREGISTERED: u32 = 999;

fn sim_caps() -> Capabilities {
    Capabilities {
        protocol_min: 1,
        protocol_max: PROTOCOL_VERSION,
        feature_flags: FeatureFlags::DATAGRAMS | FeatureFlags::CLASS_ISOLATION,
        max_frame_bytes: 16 * 1024 * 1024,
        max_concurrent_streams: 256,
        max_datagram_bytes: 1200,
        traffic_class: TrafficClass::Control,
        transport_mask: TransportKind::Sim.bit(),
        codec_mask: CodecFlags::RAW_BYTES
            | CodecFlags::RKYV
            | CodecFlags::POSTCARD
            | CodecFlags::JSON,
        compression_mask: CompressionFlags::NONE,
    }
}

async fn sim_session_pair() -> (Arc<Session>, Arc<Session>) {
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
    let caps = sim_caps();
    let cfg = SessionConfig {
        mode: SessionMode::Single,
        ..SessionConfig::default()
    };
    let (srv_sess, cli_sess) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            Session::accept_single(s.unwrap(), &caps, cfg),
            Session::dial_single(c.unwrap(), SessionId(1), &caps, cfg),
        )
    })
    .await
    .unwrap();
    (srv_sess.unwrap(), cli_sess.unwrap())
}

#[tokio::test]
async fn all_four_modes_on_sim() {
    let (srv_sess, cli_sess) = sim_session_pair().await;
    let mut router = RpcRouter::new();
    router
        .register_unary(METHOD_UNARY_ECHO, |ctx, req| async move {
            assert_eq!(ctx.metadata, Bytes::from_static(b"meta-1"));
            Ok(req)
        })
        .register_server_stream(METHOD_SERVER_STREAM, |_ctx, req, writer| async move {
            let count = usize::from(*req.first().unwrap_or(&0));
            for i in 0..count {
                writer
                    .send_bytes(Bytes::from(format!("item-{i}")))
                    .await
                    .map_err(|_| RpcStatusError::cancelled("stopped"))?;
            }
            Ok(())
        })
        .register_client_stream(METHOD_CLIENT_STREAM_SUM, |_ctx, mut recv| async move {
            let mut sum = 0u32;
            while let Some(chunk) = recv
                .recv_bytes()
                .await
                .map_err(|e| RpcStatusError::internal(e.to_string()))?
            {
                if let Some(arr) = chunk.get(..4).and_then(|s| s.try_into().ok()) {
                    sum += u32::from_le_bytes(arr);
                }
            }
            Ok(Bytes::copy_from_slice(&sum.to_le_bytes()))
        })
        .register_bidi_stream(METHOD_BIDI_ECHO, |_ctx, mut recv, writer| async move {
            while let Some(chunk) = recv
                .recv_bytes()
                .await
                .map_err(|e| RpcStatusError::internal(e.to_string()))?
            {
                writer
                    .send_bytes(Bytes::from(chunk.to_ascii_uppercase()))
                    .await
                    .map_err(|_| RpcStatusError::cancelled("stopped"))?;
            }
            Ok(())
        });

    let server = RpcServer::new(router, RpcServerConfig::default()).unwrap();
    let handle = server.serve_session(srv_sess);
    let client = RpcClient::new(cli_sess);

    let opts = RpcCallOptions::default().with_metadata(Bytes::from_static(b"meta-1"));
    assert_eq!(
        client
            .call_unary(METHOD_UNARY_ECHO, Bytes::from_static(b"ping"), opts)
            .await
            .unwrap(),
        Bytes::from_static(b"ping")
    );

    let mut s_recv = client
        .call_server_stream(
            METHOD_SERVER_STREAM,
            Bytes::from_static(&[3]),
            RpcCallOptions::default(),
        )
        .await
        .unwrap();
    let mut items = Vec::new();
    while let Some(chunk) = s_recv.recv_bytes().await.unwrap() {
        items.push(chunk);
    }
    assert_eq!(
        items,
        vec![
            Bytes::from_static(b"item-0"),
            Bytes::from_static(b"item-1"),
            Bytes::from_static(b"item-2"),
        ]
    );

    let (mut c_send, c_reply) = client
        .call_client_stream(METHOD_CLIENT_STREAM_SUM, RpcCallOptions::default())
        .await
        .unwrap();
    for val in [10u32, 20, 30, 40] {
        c_send
            .send_bytes(Bytes::copy_from_slice(&val.to_le_bytes()))
            .await
            .unwrap();
    }
    c_send.finish().await.unwrap();
    assert_eq!(
        u32::from_le_bytes(
            c_reply
                .recv_bytes()
                .await
                .unwrap()
                .as_ref()
                .try_into()
                .unwrap()
        ),
        100
    );

    let (mut b_send, mut b_recv) = client
        .call_bidi_stream(METHOD_BIDI_ECHO, RpcCallOptions::default())
        .await
        .unwrap();
    for msg in ["alpha", "beta", "gamma"] {
        b_send
            .send_bytes(Bytes::from_static(msg.as_bytes()))
            .await
            .unwrap();
        assert_eq!(
            b_recv.recv_bytes().await.unwrap().unwrap(),
            Bytes::from(msg.to_ascii_uppercase())
        );
    }
    b_send.finish().await.unwrap();
    assert!(b_recv.recv_bytes().await.unwrap().is_none());

    handle.shutdown();
    handle.wait().await;
}

#[tokio::test]
async fn wire_deadline_cancels_slow_handler_and_preserves_session() {
    let (srv_sess, cli_sess) = sim_session_pair().await;
    let cancelled = Arc::new(AtomicBool::new(false));
    let cancelled_srv = Arc::clone(&cancelled);
    let mut router = RpcRouter::new();
    router
        .register_unary(METHOD_SLOW, move |ctx, _req| {
            let cancelled = Arc::clone(&cancelled_srv);
            async move {
                ctx.cancel.cancelled().await;
                cancelled.store(true, Ordering::SeqCst);
                Ok(Bytes::from_static(b"late"))
            }
        })
        .register_unary(METHOD_UNARY_ECHO, |_ctx, req| async move { Ok(req) });

    let handle = RpcServer::new(router, RpcServerConfig::default())
        .unwrap()
        .serve_session(srv_sess);
    let client = RpcClient::new(cli_sess);

    let err = client
        .call_unary(
            METHOD_SLOW,
            Bytes::from_static(b"wait"),
            RpcCallOptions::default().with_deadline(Duration::from_millis(50)),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, RpcError::DeadlineExceeded), "got {err:?}");

    let start = Instant::now();
    while !cancelled.load(Ordering::SeqCst) && start.elapsed() < CANCEL_SLA {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(cancelled.load(Ordering::SeqCst));
    assert_eq!(
        client
            .call_unary(
                METHOD_UNARY_ECHO,
                Bytes::from_static(b"after-deadline"),
                RpcCallOptions::default(),
            )
            .await
            .unwrap(),
        Bytes::from_static(b"after-deadline")
    );
    handle.shutdown();
    handle.wait().await;
}

#[tokio::test]
async fn client_drop_cancels_unary_server_stream_and_bidi() {
    let (srv_sess, cli_sess) = sim_session_pair().await;
    let (u_s, u_d) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    let (ss_s, ss_d) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    let (b_s, b_d) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    let (u_sc, u_dc) = (Arc::clone(&u_s), Arc::clone(&u_d));
    let (ss_sc, ss_dc) = (Arc::clone(&ss_s), Arc::clone(&ss_d));
    let (b_sc, b_dc) = (Arc::clone(&b_s), Arc::clone(&b_d));

    let mut router = RpcRouter::new();
    router
        .register_unary(METHOD_SLOW, move |ctx, _req| {
            let (s, d) = (Arc::clone(&u_sc), Arc::clone(&u_dc));
            async move {
                s.notify_one();
                ctx.cancel.cancelled().await;
                d.notify_one();
                Err(RpcStatusError::cancelled("dropped"))
            }
        })
        .register_server_stream(METHOD_SERVER_STREAM, move |ctx, _req, _w| {
            let (s, d) = (Arc::clone(&ss_sc), Arc::clone(&ss_dc));
            async move {
                s.notify_one();
                ctx.cancel.cancelled().await;
                d.notify_one();
                Ok(())
            }
        })
        .register_bidi_stream(METHOD_BIDI_ECHO, move |ctx, _r, _w| {
            let (s, d) = (Arc::clone(&b_sc), Arc::clone(&b_dc));
            async move {
                s.notify_one();
                ctx.cancel.cancelled().await;
                d.notify_one();
                Ok(())
            }
        });

    let handle = RpcServer::new(router, RpcServerConfig::default())
        .unwrap()
        .serve_session(srv_sess);
    let client = RpcClient::new(cli_sess);

    let c_clone = client.clone();
    let u_task = tokio::spawn(async move {
        let _ = c_clone
            .call_unary(
                METHOD_SLOW,
                Bytes::from_static(b"x"),
                RpcCallOptions::default(),
            )
            .await;
    });
    tokio::time::timeout(TEST_TIMEOUT, u_s.notified())
        .await
        .unwrap();
    let t0 = Instant::now();
    u_task.abort();
    let _ = u_task.await;
    tokio::time::timeout(CANCEL_SLA, u_d.notified())
        .await
        .expect("unary cancel < 200 ms");
    assert!(t0.elapsed() < CANCEL_SLA);

    let s_stream = client
        .call_server_stream(
            METHOD_SERVER_STREAM,
            Bytes::from_static(b"go"),
            RpcCallOptions::default(),
        )
        .await
        .unwrap();
    tokio::time::timeout(TEST_TIMEOUT, ss_s.notified())
        .await
        .unwrap();
    let t1 = Instant::now();
    drop(s_stream);
    tokio::time::timeout(CANCEL_SLA, ss_d.notified())
        .await
        .expect("server-stream cancel < 200 ms");
    assert!(t1.elapsed() < CANCEL_SLA);

    let (b_send, b_recv) = client
        .call_bidi_stream(METHOD_BIDI_ECHO, RpcCallOptions::default())
        .await
        .unwrap();
    tokio::time::timeout(TEST_TIMEOUT, b_s.notified())
        .await
        .unwrap();
    let t2 = Instant::now();
    drop((b_send, b_recv));
    tokio::time::timeout(CANCEL_SLA, b_d.notified())
        .await
        .expect("bidi cancel < 200 ms");
    assert!(t2.elapsed() < CANCEL_SLA);

    handle.shutdown();
    handle.wait().await;
}

#[tokio::test]
async fn per_peer_concurrency_cap_and_error_isolation() {
    let (srv_sess, cli_sess) = sim_session_pair().await;
    let (release_tx, release_rx) = watch::channel(false);
    let (entered_tx, mut entered_rx) = watch::channel(0usize);

    let mut router = RpcRouter::new();
    router
        .register_unary(METHOD_HOLD, move |_ctx, req| {
            let mut rx = release_rx.clone();
            let entered = entered_tx.clone();
            async move {
                entered.send_modify(|n| *n += 1);
                let _ = rx.wait_for(|&go| go).await;
                Ok(req)
            }
        })
        .register_unary(METHOD_ERROR, |_ctx, req| async move {
            match req.as_ref() {
                b"invalid" => Err(RpcStatusError::invalid_argument("bad input")),
                _ => Err(RpcStatusError::internal("boom")),
            }
        });

    let cfg = RpcServerConfig {
        max_concurrent_rpcs: 2,
        ..RpcServerConfig::default()
    };
    let handle = RpcServer::new(router, cfg).unwrap().serve_session(srv_sess);
    let client = RpcClient::new(cli_sess);
    client.set_method_route(METHOD_HOLD, TrafficClass::Control, Priority::CRITICAL);
    client.set_method_route(METHOD_ERROR, TrafficClass::Bulk, Priority::BULK);

    let (c1, c2) = (client.clone(), client.clone());
    let t1 = tokio::spawn(async move {
        c1.call_unary(
            METHOD_HOLD,
            Bytes::from_static(b"1"),
            RpcCallOptions::default(),
        )
        .await
    });
    let t2 = tokio::spawn(async move {
        c2.call_unary(
            METHOD_HOLD,
            Bytes::from_static(b"2"),
            RpcCallOptions::default(),
        )
        .await
    });
    tokio::time::timeout(TEST_TIMEOUT, entered_rx.wait_for(|&n| n >= 2))
        .await
        .unwrap()
        .unwrap();

    for payload in [b"3".as_slice(), b"4".as_slice()] {
        let res = client
            .call_unary(
                METHOD_HOLD,
                Bytes::from_static(payload),
                RpcCallOptions::default(),
            )
            .await;
        assert_eq!(
            res.unwrap_err().status_code(),
            Some(RpcStatus::ResourceExhausted)
        );
    }

    let _ = release_tx.send(true);
    assert_eq!(t1.await.unwrap().unwrap(), Bytes::from_static(b"1"));
    assert_eq!(t2.await.unwrap().unwrap(), Bytes::from_static(b"2"));

    assert_eq!(
        client
            .call_unary(
                METHOD_ERROR,
                Bytes::from_static(b"invalid"),
                RpcCallOptions::default()
            )
            .await
            .unwrap_err()
            .status_code(),
        Some(RpcStatus::InvalidArgument)
    );
    assert_eq!(
        client
            .call_unary(
                METHOD_ERROR,
                Bytes::from_static(b"other"),
                RpcCallOptions::default()
            )
            .await
            .unwrap_err()
            .status_code(),
        Some(RpcStatus::Internal)
    );
    assert_eq!(
        client
            .call_unary(METHOD_UNREGISTERED, Bytes::new(), RpcCallOptions::default())
            .await
            .unwrap_err()
            .status_code(),
        Some(RpcStatus::Unimplemented)
    );
    assert_eq!(
        client
            .call_unary(
                METHOD_HOLD,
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
