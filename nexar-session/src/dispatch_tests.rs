//! Unit tests for [`SessionDispatcher`], [`DispatcherConfig`], and `NXPG` ping framing.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use nexar_core::{
    BindAddr, Capabilities, CodecFlags, CompressionFlags, DialTarget, FeatureFlags, NexarError,
    PROTOCOL_VERSION, Priority, SessionId, TrafficClass, Transport, TransportProfile,
};
use nexar_sim::SimNetwork;

use super::{
    DispatcherConfig, PING_FRAME_LEN, PING_MAGIC, PING_WIRE_VERSION, ProtocolId, SessionDispatcher,
    decode_ping_frame, encode_ping_frame,
};
use crate::session::Session;
use crate::session::SessionConfig;

fn test_caps() -> Capabilities {
    Capabilities {
        protocol_min: 1,
        protocol_max: PROTOCOL_VERSION,
        feature_flags: FeatureFlags::DATAGRAMS,
        max_frame_bytes: 1024 * 1024,
        max_concurrent_streams: 64,
        max_datagram_bytes: 1200,
        traffic_class: TrafficClass::Control,
        transport_mask: 0xffff,
        codec_mask: CodecFlags::RAW_BYTES,
        compression_mask: CompressionFlags::NONE,
    }
}

async fn sim_pair(seed: u64) -> (Arc<Session>, Arc<Session>) {
    let net = SimNetwork::new(seed);
    let srv_t = net.transport("srv");
    let cli_t = net.transport("cli");
    let ep = srv_t
        .bind(BindAddr::Sim("srv".into()), TransportProfile::default())
        .await
        .unwrap();
    let (s, c) = tokio::join!(
        ep.accept(),
        cli_t.dial(DialTarget::Sim("srv".into()), TransportProfile::default())
    );
    let caps = test_caps();
    let cfg = SessionConfig::default();
    let (ss, cs) = tokio::join!(
        Session::accept_single(s.unwrap(), &caps, cfg),
        Session::dial_single(c.unwrap(), SessionId(seed as u128), &caps, cfg)
    );
    (ss.unwrap(), cs.unwrap())
}

#[test]
fn protocol_ids_and_config_validation() {
    assert_eq!(ProtocolId::RPC.as_bytes(), *b"NXRP");
    assert_eq!(ProtocolId::VERIFIED_STREAM.as_bytes(), *b"NXVS");
    assert_eq!(ProtocolId::RELAY.as_bytes(), *b"NXRL");
    assert_eq!(ProtocolId::PING.as_bytes(), *b"NXPG");
    assert_eq!(ProtocolId::custom(*b"TEST").0, *b"TEST");

    assert!(DispatcherConfig::default().validate().is_ok());
    assert!(matches!(
        DispatcherConfig {
            peek_timeout: Duration::ZERO,
            ..DispatcherConfig::default()
        }
        .validate(),
        Err(NexarError::InvalidConfig(_))
    ));
    assert!(matches!(
        DispatcherConfig {
            max_inflight_peeks: 0,
            ..DispatcherConfig::default()
        }
        .validate(),
        Err(NexarError::InvalidConfig(_))
    ));
    assert!(matches!(
        DispatcherConfig {
            ping_timeout: Duration::ZERO,
            ..DispatcherConfig::default()
        }
        .validate(),
        Err(NexarError::InvalidConfig(_))
    ));
    assert!(matches!(
        DispatcherConfig {
            ping_concurrency: 0,
            ..DispatcherConfig::default()
        }
        .validate(),
        Err(NexarError::InvalidConfig(_))
    ));
    assert!(
        DispatcherConfig {
            enable_ping: false,
            ping_timeout: Duration::ZERO,
            ping_concurrency: 0,
            ..DispatcherConfig::default()
        }
        .validate()
        .is_ok()
    );
}

#[test]
fn ping_frame_codec_roundtrip_and_errors() {
    let raw = encode_ping_frame(0x0102_0304_0506_0708);
    assert_eq!(raw.len(), PING_FRAME_LEN);
    assert_eq!(&raw[..4], &PING_MAGIC);
    assert_eq!(raw[4], PING_WIRE_VERSION);
    assert_eq!(decode_ping_frame(&raw).unwrap(), 0x0102_0304_0506_0708);

    let mut bad_magic = raw;
    bad_magic[0] = b'Z';
    assert!(matches!(
        decode_ping_frame(&bad_magic),
        Err(NexarError::DecodeFailed(_))
    ));

    let mut bad_ver = raw;
    bad_ver[4] = 9;
    assert!(matches!(
        decode_ping_frame(&bad_ver),
        Err(NexarError::DecodeFailed(_))
    ));

    assert!(matches!(
        decode_ping_frame(&raw[..12]),
        Err(NexarError::DecodeFailed(_))
    ));
}

#[tokio::test]
async fn registration_guards_and_bi_uni_routing() {
    let (srv, cli) = sim_pair(1).await;
    let cfg = DispatcherConfig {
        enable_uni: true,
        ..DispatcherConfig::default()
    };
    let disp = SessionDispatcher::start(Arc::clone(&srv), cfg).unwrap();

    assert!(matches!(
        disp.register_bi(ProtocolId::RPC, 0),
        Err(NexarError::InvalidConfig(_))
    ));
    let mut bi_rx = disp.register_bi(ProtocolId::custom(*b"ECHO"), 4).unwrap();
    assert!(matches!(
        disp.register_bi(ProtocolId::custom(*b"ECHO"), 4),
        Err(NexarError::InvalidConfig(_))
    ));
    let mut uni_rx = disp.register_uni(ProtocolId::custom(*b"UNIS"), 4).unwrap();

    let (mut s, mut r) = cli
        .open_bi(TrafficClass::Data, Priority::INTERACTIVE)
        .await
        .unwrap()
        .split();
    s.write_chunk(Bytes::from_static(b"ECHOhello"))
        .await
        .unwrap();
    s.finish().await.unwrap();
    let inc = tokio::time::timeout(Duration::from_secs(2), bi_rx.recv())
        .await
        .unwrap()
        .unwrap();
    let (mut srv_s, mut srv_r) = inc.stream.split();
    assert_eq!(
        srv_r.read_exact(9).await.unwrap(),
        Bytes::from_static(b"ECHOhello")
    );
    srv_s.write_chunk(Bytes::from_static(b"ok")).await.unwrap();
    srv_s.finish().await.unwrap();
    assert_eq!(r.read_exact(2).await.unwrap(), Bytes::from_static(b"ok"));

    let mut us = cli
        .open_uni(TrafficClass::Data, Priority::INTERACTIVE)
        .await
        .unwrap();
    us.write_chunk(Bytes::from_static(b"UNISxyz"))
        .await
        .unwrap();
    us.finish().await.unwrap();
    let mut uinc = tokio::time::timeout(Duration::from_secs(2), uni_rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        uinc.stream.read_exact(7).await.unwrap(),
        Bytes::from_static(b"UNISxyz")
    );
    tokio::time::timeout(Duration::from_secs(2), async {
        while disp.stats().routed < 2 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(disp.stats().routed, 2);

    disp.unregister_bi(ProtocolId::custom(*b"ECHO"));
    disp.unregister_uni(ProtocolId::custom(*b"UNIS"));
    disp.shutdown();
}

#[tokio::test]
async fn peek_timeout_and_ping_bad_version_increment_peek_failed() {
    let (srv, cli) = sim_pair(2).await;
    let cfg = DispatcherConfig {
        peek_timeout: Duration::from_millis(60),
        ping_timeout: Duration::from_millis(200),
        ..DispatcherConfig::default()
    };
    let disp = SessionDispatcher::start(Arc::clone(&srv), cfg).unwrap();

    // Open a stream and send nothing so peek_timeout fires.
    let (_slow_s, mut slow_r) = cli
        .open_bi(TrafficClass::Data, Priority::INTERACTIVE)
        .await
        .unwrap()
        .split();
    let _ = tokio::time::timeout(Duration::from_secs(1), slow_r.read_chunk(1)).await;

    // Send a ping with bad version byte.
    let (mut bad_s, mut bad_r) = cli
        .open_bi(TrafficClass::Control, Priority::CONTROL)
        .await
        .unwrap()
        .split();
    let mut frame = encode_ping_frame(7);
    frame[4] = 2;
    bad_s
        .write_chunk(Bytes::copy_from_slice(&frame))
        .await
        .unwrap();
    bad_s.finish().await.unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(1), bad_r.read_chunk(1)).await;

    tokio::time::timeout(Duration::from_secs(2), async {
        while disp.stats().peek_failed < 2 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(disp.stats().pings_answered, 0);
    disp.shutdown();
}

#[tokio::test]
async fn register_uni_rejected_when_disabled_and_drop_stops_accept() {
    let (srv, _cli) = sim_pair(3).await;
    let disp = SessionDispatcher::start(Arc::clone(&srv), DispatcherConfig::default()).unwrap();
    assert!(matches!(
        disp.register_uni(ProtocolId::custom(*b"UNIS"), 2),
        Err(NexarError::InvalidConfig(_))
    ));
    drop(disp);
    srv.close(0, "done");
}

#[tokio::test]
async fn disconnect_unblocks_idle_bi_and_uni_and_closes_registration() {
    let (srv, cli) = sim_pair(4).await;
    let cfg = DispatcherConfig {
        enable_uni: true,
        ..DispatcherConfig::default()
    };
    let disp = SessionDispatcher::start(Arc::clone(&srv), cfg).unwrap();
    let mut bi_rx = disp.register_bi(ProtocolId::custom(*b"ECHO"), 4).unwrap();
    let mut uni_rx = disp.register_uni(ProtocolId::custom(*b"UNIS"), 4).unwrap();

    // Disconnect peer while dispatcher is retained and shutdown() is NOT called.
    cli.close(0, "peer gone");

    let (bi_res, uni_res) = tokio::time::timeout(Duration::from_secs(2), async {
        tokio::join!(bi_rx.recv(), uni_rx.recv())
    })
    .await
    .unwrap();
    assert!(bi_res.is_none());
    assert!(uni_res.is_none());

    assert!(matches!(
        disp.register_bi(ProtocolId::custom(*b"ECHO"), 4),
        Err(NexarError::Closed)
    ));
    assert!(matches!(
        disp.register_uni(ProtocolId::custom(*b"UNIS"), 4),
        Err(NexarError::Closed)
    ));
    drop(disp);
}

#[tokio::test]
async fn shutdown_rejects_post_close_registration() {
    let (srv, _cli) = sim_pair(5).await;
    let cfg = DispatcherConfig {
        enable_uni: true,
        ..DispatcherConfig::default()
    };
    let disp = SessionDispatcher::start(Arc::clone(&srv), cfg).unwrap();
    disp.shutdown();
    assert!(matches!(
        disp.register_bi(ProtocolId::custom(*b"ECHO"), 2),
        Err(NexarError::Closed)
    ));
    assert!(matches!(
        disp.register_uni(ProtocolId::custom(*b"UNIS"), 2),
        Err(NexarError::Closed)
    ));
}

#[tokio::test]
async fn dropped_consumer_allows_reregistration_without_unregister() {
    let (srv, cli) = sim_pair(6).await;
    let cfg = DispatcherConfig {
        enable_uni: true,
        ..DispatcherConfig::default()
    };
    let disp = SessionDispatcher::start(Arc::clone(&srv), cfg).unwrap();
    let bi_proto = ProtocolId::custom(*b"ECHO");
    let uni_proto = ProtocolId::custom(*b"UNIS");

    let bi_rx1 = disp.register_bi(bi_proto, 2).unwrap();
    assert!(matches!(
        disp.register_bi(bi_proto, 2),
        Err(NexarError::InvalidConfig(_))
    ));
    drop(bi_rx1);
    let mut bi_rx2 = disp.register_bi(bi_proto, 2).unwrap();

    let uni_rx1 = disp.register_uni(uni_proto, 2).unwrap();
    assert!(matches!(
        disp.register_uni(uni_proto, 2),
        Err(NexarError::InvalidConfig(_))
    ));
    drop(uni_rx1);
    let mut uni_rx2 = disp.register_uni(uni_proto, 2).unwrap();

    let (mut bs, _br) = cli
        .open_bi(TrafficClass::Data, Priority::INTERACTIVE)
        .await
        .unwrap()
        .split();
    bs.write_chunk(Bytes::from_static(b"ECHOok")).await.unwrap();
    bs.finish().await.unwrap();
    let binc = tokio::time::timeout(Duration::from_secs(2), bi_rx2.recv())
        .await
        .unwrap()
        .unwrap();
    let (_, mut br_in) = binc.stream.split();
    assert_eq!(
        br_in.read_exact(6).await.unwrap(),
        Bytes::from_static(b"ECHOok")
    );

    let mut us = cli
        .open_uni(TrafficClass::Data, Priority::INTERACTIVE)
        .await
        .unwrap();
    us.write_chunk(Bytes::from_static(b"UNISok")).await.unwrap();
    us.finish().await.unwrap();
    let mut uinc = tokio::time::timeout(Duration::from_secs(2), uni_rx2.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        uinc.stream.read_exact(6).await.unwrap(),
        Bytes::from_static(b"UNISok")
    );
    disp.shutdown();
}

#[tokio::test]
async fn incoming_stream_on_dropped_consumer_prunes_and_counts_unknown() {
    let (srv, cli) = sim_pair(7).await;
    let disp = SessionDispatcher::start(Arc::clone(&srv), DispatcherConfig::default()).unwrap();
    let proto = ProtocolId::custom(*b"ECHO");

    let rx = disp.register_bi(proto, 2).unwrap();
    drop(rx);

    let (mut s, mut r) = cli
        .open_bi(TrafficClass::Data, Priority::INTERACTIVE)
        .await
        .unwrap()
        .split();
    s.write_chunk(Bytes::from_static(b"ECHOhi")).await.unwrap();
    s.finish().await.unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(1), r.read_chunk(1)).await;

    tokio::time::timeout(Duration::from_secs(2), async {
        while disp.stats().unknown_protocol < 1 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(disp.stats().unknown_protocol, 1);

    // Re-registration succeeds after pruning.
    let mut rx2 = disp.register_bi(proto, 2).unwrap();
    let (mut s2, _r2) = cli
        .open_bi(TrafficClass::Data, Priority::INTERACTIVE)
        .await
        .unwrap()
        .split();
    s2.write_chunk(Bytes::from_static(b"ECHO2!")).await.unwrap();
    s2.finish().await.unwrap();
    let inc = tokio::time::timeout(Duration::from_secs(2), rx2.recv())
        .await
        .unwrap()
        .unwrap();
    let (_, mut srv_r) = inc.stream.split();
    assert_eq!(
        srv_r.read_exact(6).await.unwrap(),
        Bytes::from_static(b"ECHO2!")
    );
    disp.shutdown();
}
