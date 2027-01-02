//! Regression tests for RPC defaults, error preservation, fairness, metadata checks, and hub accessors.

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
    BindAddr, Capabilities, CodecFlags, CompressionFlags, DialTarget, FeatureFlags, NexarError,
    PROTOCOL_VERSION, Priority, SessionId, TrafficClass, Transport, TransportKind,
    TransportProfile,
};
use nexar_session::rpc::{
    MAX_META_BYTES, RpcCallOptions, RpcClient, RpcError, RpcRouter, RpcServer, RpcServerConfig,
    RpcStatus, RpcStatusError,
};
use nexar_session::{Session, SessionConfig, SessionHub, SessionHubConfig, SessionMode};
use nexar_sim::SimNetwork;
use nexar_transport::RevocationHub;

const TEST_TIMEOUT: Duration = Duration::from_secs(5);

const METHOD_ECHO_META_UNARY: u32 = 1;
const METHOD_ECHO_META_SERVER_STREAM: u32 = 2;
const METHOD_ECHO_META_CLIENT_STREAM: u32 = 3;
const METHOD_ECHO_META_BIDI: u32 = 4;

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
        codec_mask: CodecFlags::RAW_BYTES,
        compression_mask: CompressionFlags::NONE,
    }
}

async fn sim_session_pair(mode: SessionMode) -> (Arc<Session>, Arc<Session>) {
    let net = SimNetwork::new(101);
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
    let caps = sim_caps();
    let cfg = SessionConfig {
        mode,
        ..SessionConfig::default()
    };
    let (srv_sess, cli_sess) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            Session::accept_single(s.unwrap(), &caps, cfg),
            Session::dial_single(c.unwrap(), SessionId(7), &caps, cfg),
        )
    })
    .await
    .unwrap();
    (srv_sess.unwrap(), cli_sess.unwrap())
}

async fn sim_multiclass_pair() -> (Arc<Session>, Arc<Session>) {
    let net = SimNetwork::new(202);
    let srv_t = net.transport("srv.nexar.local");
    let cli_t = net.transport("cli.nexar.local");
    let ep = srv_t
        .bind(
            BindAddr::Sim("srv.nexar.local".into()),
            TransportProfile::Datacenter,
        )
        .await
        .unwrap();
    let caps = sim_caps();
    let cfg = SessionConfig {
        mode: SessionMode::MultiClass,
        bi_accept_capacity: 64,
        datagram_accept_capacity: 64,
        ..SessionConfig::default()
    };

    let (s0, c0) = tokio::join!(
        ep.accept(),
        cli_t.dial(
            DialTarget::Sim("srv.nexar.local".into()),
            TransportProfile::Datacenter,
        ),
    );
    let (srv_sess, cli_sess) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            Session::accept_single(s0.unwrap(), &caps, cfg),
            Session::dial_single(c0.unwrap(), SessionId(8), &caps, cfg),
        )
    })
    .await
    .unwrap();
    let srv_sess = srv_sess.unwrap();
    let cli_sess = cli_sess.unwrap();

    for class in [
        TrafficClass::Data,
        TrafficClass::Bulk,
        TrafficClass::Telemetry,
    ] {
        let (s, c) = tokio::join!(
            ep.accept(),
            cli_t.dial(
                DialTarget::Sim("srv.nexar.local".into()),
                TransportProfile::Datacenter,
            ),
        );
        srv_sess.attach_connection(class, s.unwrap()).unwrap();
        cli_sess.attach_connection(class, c.unwrap()).unwrap();
    }
    (srv_sess, cli_sess)
}

#[tokio::test]
async fn rpc_client_default_options_convenience_methods_apply_defaults() {
    let (srv_sess, cli_sess) = sim_session_pair(SessionMode::Single).await;
    let mut router = RpcRouter::new();
    router
        .register_unary(METHOD_ECHO_META_UNARY, |ctx, _req| async move {
            Ok(ctx.metadata)
        })
        .register_server_stream(
            METHOD_ECHO_META_SERVER_STREAM,
            |ctx, _req, writer| async move {
                writer
                    .send_bytes(ctx.metadata)
                    .await
                    .map_err(|_| RpcStatusError::cancelled("stopped"))?;
                Ok(())
            },
        )
        .register_client_stream(METHOD_ECHO_META_CLIENT_STREAM, |ctx, mut recv| async move {
            let _ = recv.recv_bytes().await;
            Ok(ctx.metadata)
        })
        .register_bidi_stream(METHOD_ECHO_META_BIDI, |ctx, mut recv, writer| async move {
            let _ = recv.recv_bytes().await;
            writer
                .send_bytes(ctx.metadata)
                .await
                .map_err(|_| RpcStatusError::cancelled("stopped"))?;
            Ok(())
        });

    let handle = RpcServer::new(router, RpcServerConfig::default())
        .unwrap()
        .serve_session(srv_sess);
    let expected_meta = Bytes::from_static(b"default-meta");
    let client = RpcClient::new(cli_sess)
        .with_default_options(RpcCallOptions::default().with_metadata(expected_meta.clone()));

    let u = client
        .unary(METHOD_ECHO_META_UNARY, Bytes::from_static(b"a"))
        .await
        .unwrap();
    assert_eq!(u, expected_meta);

    let mut ss = client
        .server_stream(METHOD_ECHO_META_SERVER_STREAM, Bytes::from_static(b"b"))
        .await
        .unwrap();
    assert_eq!(ss.recv_bytes().await.unwrap().unwrap(), expected_meta);
    assert!(ss.recv_bytes().await.unwrap().is_none());

    let (mut cs_send, cs_reply) = client
        .client_stream(METHOD_ECHO_META_CLIENT_STREAM)
        .await
        .unwrap();
    cs_send.send_bytes(Bytes::from_static(b"c")).await.unwrap();
    cs_send.finish().await.unwrap();
    assert_eq!(cs_reply.recv_bytes().await.unwrap(), expected_meta);

    let (mut b_send, mut b_recv) = client.bidi_stream(METHOD_ECHO_META_BIDI).await.unwrap();
    b_send.send_bytes(Bytes::from_static(b"d")).await.unwrap();
    b_send.finish().await.unwrap();
    assert_eq!(b_recv.recv_bytes().await.unwrap().unwrap(), expected_meta);
    assert!(b_recv.recv_bytes().await.unwrap().is_none());

    handle.shutdown();
    handle.wait().await;
}

#[test]
fn peer_revoked_is_peer_closed_and_not_retryable() {
    let err = NexarError::PeerRevoked {
        peer_id: "revoked-peer".into(),
    };
    assert!(err.is_peer_closed());
    assert!(!err.is_retryable());
    assert!(err.is_revoked());
}

#[test]
fn rpc_from_status_error_preserves_deadline_and_cancelled_messages() {
    let dl = RpcError::from_status_error(RpcStatusError::deadline_exceeded("server budget spent"));
    assert!(dl.is_deadline_exceeded());
    assert_eq!(dl.status_code(), Some(RpcStatus::DeadlineExceeded));
    assert!(dl.to_string().contains("server budget spent"));

    let cx = RpcError::from_status_error(RpcStatusError::cancelled("peer aborted"));
    assert!(cx.is_cancelled());
    assert_eq!(cx.status_code(), Some(RpcStatus::Cancelled));
    assert!(cx.to_string().contains("peer aborted"));
}

#[tokio::test]
async fn oversized_metadata_fails_before_opening_stream() {
    let (_srv_sess, cli_sess) = sim_session_pair(SessionMode::Single).await;
    let before = cli_sess.stats().conn_stats[TrafficClass::Control.as_index()]
        .unwrap()
        .streams_opened;
    let client = RpcClient::new(Arc::clone(&cli_sess));
    let opts = RpcCallOptions::default().with_metadata(Bytes::from(vec![b'x'; MAX_META_BYTES + 1]));
    let err = client
        .call_unary(METHOD_ECHO_META_UNARY, Bytes::from_static(b"hi"), opts)
        .await
        .unwrap_err();
    assert!(matches!(err, RpcError::Codec(_)), "got {err:?}");
    let after = cli_sess.stats().conn_stats[TrafficClass::Control.as_index()]
        .unwrap()
        .streams_opened;
    assert_eq!(after, before);
}

#[tokio::test]
async fn accept_bi_and_recv_datagram_are_fair_across_classes() {
    let (srv_sess, cli_sess) = sim_multiclass_pair().await;

    // Seed continuous Control traffic plus one item in each lower class.
    for _ in 0..8 {
        let mut bi = cli_sess
            .open_bi(TrafficClass::Control, Priority::CRITICAL)
            .await
            .unwrap();
        bi.send_mut().finish().await.unwrap();
        cli_sess
            .send_datagram(TrafficClass::Control, Bytes::from_static(b"ctrl"))
            .unwrap();
    }
    for class in [
        TrafficClass::Data,
        TrafficClass::Bulk,
        TrafficClass::Telemetry,
    ] {
        let mut bi = cli_sess.open_bi(class, Priority::NORMAL).await.unwrap();
        bi.send_mut().finish().await.unwrap();
        cli_sess
            .send_datagram(class, Bytes::from_static(b"other"))
            .unwrap();
    }

    // Give forwarder tasks time to enqueue all classes before polling.
    tokio::time::sleep(Duration::from_millis(50)).await;

    let mut seen_bi = [false; TrafficClass::COUNT];
    let mut seen_dgram = [false; TrafficClass::COUNT];
    // In strictly biased Control-first order, 4 pulls could only ever return Control.
    for _ in 0..4 {
        let bi = tokio::time::timeout(TEST_TIMEOUT, srv_sess.accept_bi())
            .await
            .unwrap()
            .unwrap();
        seen_bi[bi.class.as_index()] = true;

        let dg = tokio::time::timeout(TEST_TIMEOUT, srv_sess.recv_datagram())
            .await
            .unwrap()
            .unwrap();
        seen_dgram[dg.class.as_index()] = true;
    }

    assert!(seen_bi.iter().all(|&s| s), "seen_bi={seen_bi:?}");
    assert!(seen_dgram.iter().all(|&s| s), "seen_dgram={seen_dgram:?}");
}

#[tokio::test]
async fn session_hub_revocation_accessor_returns_configured_hub() {
    let net = SimNetwork::new(303);
    let srv_t = net.transport("hub.nexar.local");

    let ep1 = srv_t
        .bind(
            BindAddr::Sim("hub1.nexar.local".into()),
            TransportProfile::Datacenter,
        )
        .await
        .unwrap();
    let rev = Arc::new(RevocationHub::empty());
    let mut cfg_with = SessionHubConfig::new(sim_caps());
    cfg_with.revocation = Some(Arc::clone(&rev));
    let hub_with = SessionHub::start(ep1, cfg_with).unwrap();
    assert!(Arc::ptr_eq(&hub_with.revocation().unwrap(), &rev));
    hub_with.shutdown();

    let ep2 = srv_t
        .bind(
            BindAddr::Sim("hub2.nexar.local".into()),
            TransportProfile::Datacenter,
        )
        .await
        .unwrap();
    let hub_without = SessionHub::start(ep2, SessionHubConfig::new(sim_caps())).unwrap();
    assert!(hub_without.revocation().is_none());
    hub_without.shutdown();
}
