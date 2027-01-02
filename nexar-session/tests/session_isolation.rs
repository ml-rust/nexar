//! Integration tests for `nexar-session` routing, mismatch rejection, hijack protection, and failure isolation.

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
    BindAddr, Capabilities, CodecFlags, CompressionFlags, Connection, DialTarget, FeatureFlags,
    NexarError, PROTOCOL_VERSION, Priority, SessionId, TrafficClass, Transport, TransportKind,
    TransportProfile,
};
use nexar_session::{
    Session, SessionConfig, SessionConnRole, SessionMode, handshake_dialer, handshake_listener,
};
use nexar_sim::SimNetwork;

const ROGUE_DNS: &str = "rogue.nexar.local";
const TEST_TIMEOUT: Duration = Duration::from_secs(10);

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

async fn establish_multiclass_pair(
    srv_primary: Arc<dyn Connection>,
    cli_primary: Arc<dyn Connection>,
    srv_bulk: Arc<dyn Connection>,
    cli_bulk: Arc<dyn Connection>,
    caps: &Capabilities,
    sid: SessionId,
) -> (Arc<Session>, Arc<Session>) {
    let cfg = SessionConfig {
        mode: SessionMode::MultiClass,
        ..SessionConfig::default()
    };
    let (srv_sess, cli_sess) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            Session::accept_single(srv_primary, caps, cfg),
            Session::dial_single(cli_primary, sid, caps, cfg),
        )
    })
    .await
    .unwrap();
    let (srv_sess, cli_sess) = (srv_sess.unwrap(), cli_sess.unwrap());

    let (srv_h, cli_h) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            handshake_listener(srv_bulk.as_ref(), caps, cfg.handshake_timeout),
            handshake_dialer(
                cli_bulk.as_ref(),
                sid,
                TrafficClass::Bulk,
                SessionConnRole::Secondary,
                caps,
                cfg.handshake_timeout,
            ),
        )
    })
    .await
    .unwrap();
    assert_eq!(srv_h.unwrap().traffic_class, TrafficClass::Bulk);
    assert_eq!(cli_h.unwrap().traffic_class, TrafficClass::Bulk);

    srv_sess
        .attach_connection(TrafficClass::Bulk, srv_bulk)
        .unwrap();
    cli_sess
        .attach_connection(TrafficClass::Bulk, cli_bulk)
        .unwrap();
    (srv_sess, cli_sess)
}

async fn assert_session_roundtrips(srv: &Session, cli: &Session, class: TrafficClass) {
    let (_srv_bi, cli_bi) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            async {
                let mut incoming_bi = srv.accept_bi().await.unwrap();
                assert_eq!(incoming_bi.class, class);
                let data = incoming_bi.stream.recv_mut().read_exact(7).await.unwrap();
                assert_eq!(data, Bytes::from_static(b"bi-ping"));
                incoming_bi
                    .stream
                    .send_mut()
                    .write_chunk(data)
                    .await
                    .unwrap();
                incoming_bi.stream.send_mut().finish().await.unwrap();
            },
            async {
                let mut s = cli.open_bi(class, Priority::CONTROL).await.unwrap();
                s.send_mut()
                    .write_chunk(Bytes::from_static(b"bi-ping"))
                    .await
                    .unwrap();
                s.send_mut().finish().await.unwrap();
                s.recv_mut().read_exact(7).await.unwrap()
            }
        )
    })
    .await
    .unwrap();
    assert_eq!(cli_bi, Bytes::from_static(b"bi-ping"));

    let (srv_uni, _) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(srv.accept_uni(), async {
            let mut s = cli.open_uni(class, Priority::NORMAL).await.unwrap();
            s.write_chunk(Bytes::from_static(b"uni-msg")).await.unwrap();
            s.finish().await.unwrap();
        })
    })
    .await
    .unwrap();
    let mut incoming_uni = srv_uni.unwrap();
    assert_eq!(incoming_uni.class, class);
    assert_eq!(
        incoming_uni.stream.read_exact(7).await.unwrap(),
        Bytes::from_static(b"uni-msg")
    );

    if cli.max_datagram_size(class).is_some() {
        cli.send_datagram(class, Bytes::from_static(b"dgram"))
            .unwrap();
        let dgram = tokio::time::timeout(TEST_TIMEOUT, srv.recv_datagram())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(dgram.class, class);
        assert_eq!(dgram.payload, Bytes::from_static(b"dgram"));
    }
}

#[tokio::test]
async fn sim_single_multiclass_hijack_and_degradation() {
    let net = SimNetwork::new(101);
    let srv_t = net.transport("srv");
    let cli_t = net.transport("cli");
    let rogue_t = net.transport(ROGUE_DNS);
    let ep = srv_t
        .bind(BindAddr::Sim("srv".into()), TransportProfile::default())
        .await
        .unwrap();
    let caps = test_caps(TransportKind::Sim.bit());

    // Single-mode roundtrip
    let (s1, c1) = tokio::join!(
        ep.accept(),
        cli_t.dial(DialTarget::Sim("srv".into()), TransportProfile::default())
    );
    let (srv_single, cli_single) = tokio::join!(
        Session::accept_single(s1.unwrap(), &caps, SessionConfig::default()),
        Session::dial_single(c1.unwrap(), SessionId(1), &caps, SessionConfig::default()),
    );
    let (srv_single, cli_single) = (srv_single.unwrap(), cli_single.unwrap());
    assert!(!cli_single.is_class_isolated(TrafficClass::Control));
    assert_session_roundtrips(&srv_single, &cli_single, TrafficClass::Control).await;

    // Capability mismatch rejection
    let (sm, cm) = tokio::join!(
        ep.accept(),
        cli_t.dial(DialTarget::Sim("srv".into()), TransportProfile::default())
    );
    let bad_caps = test_caps(TransportKind::Ipc.bit());
    let (_, cli_err) = tokio::join!(
        Session::accept_single(sm.unwrap(), &caps, SessionConfig::default()),
        Session::dial_single(
            cm.unwrap(),
            SessionId(2),
            &bad_caps,
            SessionConfig::default()
        ),
    );
    assert!(matches!(cli_err, Err(NexarError::InvalidCapabilities(_))));

    // Multi-class session + PeerId hijack rejection + secondary kill degradation + primary kill close
    let (sp, cp) = tokio::join!(
        ep.accept(),
        cli_t.dial(DialTarget::Sim("srv".into()), TransportProfile::default())
    );
    let (sb, cb) = tokio::join!(
        ep.accept(),
        cli_t.dial(DialTarget::Sim("srv".into()), TransportProfile::default())
    );
    let (sb, cb) = (sb.unwrap(), cb.unwrap());
    let (srv_mc, cli_mc) = establish_multiclass_pair(
        sp.unwrap(),
        cp.unwrap(),
        Arc::clone(&sb),
        Arc::clone(&cb),
        &caps,
        SessionId(3),
    )
    .await;
    assert_session_roundtrips(&srv_mc, &cli_mc, TrafficClass::Bulk).await;

    // Rogue peer cannot attach secondary connection to an existing session.
    let (sr, _cr) = tokio::join!(
        ep.accept(),
        rogue_t.dial(DialTarget::Sim("srv".into()), TransportProfile::default())
    );
    assert!(matches!(
        srv_mc.attach_connection(TrafficClass::Data, sr.unwrap()),
        Err(NexarError::IdentityMismatch(_))
    ));

    // Secondary kill degrades Bulk gracefully while Control stays healthy.
    cb.close(1, "bulk drop");
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(!cli_mc.is_closed());
    assert!(!cli_mc.is_class_isolated(TrafficClass::Bulk));
    assert!(cli_mc.is_class_isolated(TrafficClass::Control));
    assert_session_roundtrips(&srv_mc, &cli_mc, TrafficClass::Control).await;

    // Primary kill closes session and wakes all waiters.
    let accept_bi_wait = {
        let s = Arc::clone(&srv_mc);
        tokio::spawn(async move { s.accept_bi().await })
    };
    let closed_wait = {
        let s = Arc::clone(&srv_mc);
        tokio::spawn(async move { s.closed().await })
    };
    tokio::task::yield_now().await;
    cli_mc.close(7, "shutdown");
    assert!(
        tokio::time::timeout(TEST_TIMEOUT, accept_bi_wait)
            .await
            .unwrap()
            .unwrap()
            .is_err()
    );
    let _ = tokio::time::timeout(TEST_TIMEOUT, closed_wait)
        .await
        .unwrap()
        .unwrap();
    assert!(srv_mc.is_closed());
}
