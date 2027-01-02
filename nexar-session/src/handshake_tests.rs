//! Unit tests for stream-0 session capability handshake.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use std::sync::Arc;
use std::time::Duration;

use bytes::{BufMut, Bytes, BytesMut};
use nexar_core::{
    BindAddr, Capabilities, CodecFlags, CompressionFlags, Connection, DialTarget, FeatureFlags,
    NexarError, PROTOCOL_VERSION, Priority, SessionId, TrafficClass, Transport, TransportKind,
    TransportProfile,
};
use nexar_sim::SimNetwork;

use super::codec::{
    decode_accept, decode_hello, decode_reject, encode_accept, encode_hello, encode_reject,
};
use super::{
    HANDSHAKE_MAGIC, HANDSHAKE_WIRE_VERSION, MAX_HANDSHAKE_BYTES, RejectCode, SessionAccept,
    SessionConnRole, SessionHello, SessionReject, accept_handshake, handshake_dialer,
    handshake_dialer_with_ext, handshake_listener, handshake_listener_with_validator,
};

fn base_caps() -> Capabilities {
    Capabilities {
        protocol_min: 1,
        protocol_max: PROTOCOL_VERSION,
        feature_flags: FeatureFlags::DATAGRAMS | FeatureFlags::CLASS_ISOLATION,
        max_frame_bytes: 4 * 1024 * 1024,
        max_concurrent_streams: 128,
        max_datagram_bytes: 1200,
        traffic_class: TrafficClass::Control,
        transport_mask: TransportKind::Sim.bit() | TransportKind::Quic.bit(),
        codec_mask: CodecFlags::RAW_BYTES,
        compression_mask: CompressionFlags::NONE,
    }
}

async fn sim_pair(seed: u64) -> (Arc<dyn Connection>, Arc<dyn Connection>) {
    let net = SimNetwork::new(seed);
    let server = net.transport("server");
    let client = net.transport("client");
    let ep = server
        .bind(BindAddr::Sim("server".into()), TransportProfile::default())
        .await
        .unwrap();
    let (srv, cli) = tokio::join!(
        ep.accept(),
        client.dial(
            DialTarget::Sim("server".into()),
            TransportProfile::default()
        )
    );
    (srv.unwrap(), cli.unwrap())
}

#[test]
fn codec_roundtrip_and_error_cases() {
    let hello = SessionHello {
        session_id: SessionId(0xdead_beef_cafe_babe),
        traffic_class: TrafficClass::Bulk,
        role: SessionConnRole::Secondary,
        capabilities: base_caps(),
        extension: Bytes::from_static(b"ext-v1"),
    };
    let wire = encode_hello(&hello).unwrap();
    let decoded = decode_hello(&wire[10..]).unwrap();
    assert_eq!(decoded, hello);

    let accept = SessionAccept {
        session_id: hello.session_id,
        traffic_class: TrafficClass::Bulk,
        capabilities: base_caps(),
    };
    let accept_wire = encode_accept(&accept).unwrap();
    assert_eq!(decode_accept(&accept_wire[10..]).unwrap(), accept);

    let reject = SessionReject {
        code: RejectCode::InvalidSessionBinding,
        reason: "bad peer".into(),
    };
    let reject_wire = encode_reject(&reject).unwrap();
    assert_eq!(decode_reject(&reject_wire[10..]).unwrap(), reject);

    let mut trailing = wire[10..].to_vec();
    trailing.push(0xAA);
    assert!(decode_hello(&trailing).is_err());

    let mut bad_role = wire[10..].to_vec();
    bad_role[17] = 9;
    assert!(decode_hello(&bad_role).is_err());

    let mut oversized = hello;
    oversized.extension = Bytes::from(vec![0u8; MAX_HANDSHAKE_BYTES]);
    assert!(matches!(
        encode_hello(&oversized),
        Err(NexarError::FrameTooLarge { .. })
    ));
}

#[test]
fn reject_code_error_mapping() {
    let caps = base_caps();
    assert!(matches!(
        RejectCode::ProtocolMismatch.into_error(&caps, "ver".into()),
        NexarError::ProtocolMismatch { .. }
    ));
    assert!(matches!(
        RejectCode::IncompatibleCapabilities.into_error(&caps, "cap".into()),
        NexarError::InvalidCapabilities(_)
    ));
    assert!(matches!(
        RejectCode::InvalidSessionBinding.into_error(&caps, "bind".into()),
        NexarError::IdentityMismatch(_)
    ));
    assert!(matches!(
        RejectCode::SessionLimitReached.into_error(&caps, "lim".into()),
        NexarError::ResourceLimitExceeded { .. }
    ));
    assert!(matches!(
        RejectCode::Unauthorized.into_error(&caps, "auth".into()),
        NexarError::AuthFailed(_)
    ));
    assert!(matches!(
        RejectCode::Internal.into_error(&caps, "int".into()),
        NexarError::Transport { .. }
    ));
}

#[tokio::test]
async fn handshake_roundtrip_and_extension() {
    let (srv, cli) = sim_pair(1).await;
    let caps = base_caps();
    let sid = SessionId(42);
    let ext = Bytes::from_static(b"hello-ext");

    let (srv_res, cli_res) = tokio::join!(
        async {
            let responder = accept_handshake(srv.as_ref(), Duration::from_secs(5))
                .await
                .unwrap();
            assert_eq!(responder.hello().extension, ext);
            responder.accept(&caps).await
        },
        handshake_dialer_with_ext(
            cli.as_ref(),
            sid,
            TrafficClass::Control,
            SessionConnRole::Primary,
            &caps,
            ext.clone(),
            Duration::from_secs(5),
        )
    );

    let srv_out = srv_res.unwrap();
    let cli_out = cli_res.unwrap();
    assert_eq!(srv_out.session_id, sid);
    assert_eq!(cli_out.session_id, sid);
    assert_eq!(srv_out.negotiated, cli_out.negotiated);
}

#[tokio::test]
async fn handshake_rejects_oversized_header_before_allocating() {
    let (srv, cli) = sim_pair(2).await;
    let mut header = BytesMut::with_capacity(10);
    header.put_slice(&HANDSHAKE_MAGIC);
    header.put_u8(HANDSHAKE_WIRE_VERSION);
    header.put_u8(1);
    header.put_u32_le((MAX_HANDSHAKE_BYTES + 1) as u32);
    let raw = header.freeze();
    let caps = base_caps();

    let (srv_res, _) = tokio::join!(
        handshake_listener(srv.as_ref(), &caps, Duration::from_secs(5)),
        async {
            let stream = cli.open_bi(Priority::CRITICAL).await.unwrap();
            let (mut send, _recv) = stream.split();
            send.write_chunk(raw).await.unwrap();
            send.finish().await.unwrap();
        }
    );

    assert!(matches!(srv_res, Err(NexarError::FrameTooLarge { .. })));
}

#[tokio::test]
async fn handshake_validator_rejection_and_protocol_mismatch() {
    let (srv, cli) = sim_pair(3).await;
    let caps = base_caps();
    let (srv_res, cli_res) = tokio::join!(
        handshake_listener_with_validator(srv.as_ref(), &caps, Duration::from_secs(5), |_| {
            Err((RejectCode::InvalidSessionBinding, "wrong peer".into()))
        }),
        handshake_dialer(
            cli.as_ref(),
            SessionId(9),
            TrafficClass::Bulk,
            SessionConnRole::Secondary,
            &caps,
            Duration::from_secs(5),
        )
    );
    assert!(matches!(srv_res, Err(NexarError::IdentityMismatch(_))));
    assert!(matches!(cli_res, Err(NexarError::IdentityMismatch(_))));

    let (srv2, cli2) = sim_pair(4).await;
    let mut future_caps = base_caps();
    future_caps.protocol_min = 9;
    future_caps.protocol_max = 10;
    let (srv_res2, cli_res2) = tokio::join!(
        handshake_listener(srv2.as_ref(), &caps, Duration::from_secs(5)),
        handshake_dialer(
            cli2.as_ref(),
            SessionId(10),
            TrafficClass::Control,
            SessionConnRole::Primary,
            &future_caps,
            Duration::from_secs(5),
        )
    );
    assert!(matches!(srv_res2, Err(NexarError::ProtocolMismatch { .. })));
    assert!(matches!(cli_res2, Err(NexarError::ProtocolMismatch { .. })));
}

#[tokio::test]
async fn handshake_timeout_and_duration_max_clamp() {
    let (srv, _cli) = sim_pair(5).await;
    let err = handshake_listener(srv.as_ref(), &base_caps(), Duration::from_millis(25))
        .await
        .unwrap_err();
    assert!(matches!(
        err,
        NexarError::Timeout {
            stage: "session_handshake",
            ..
        }
    ));

    let (srv2, cli2) = sim_pair(6).await;
    let caps = base_caps();
    let (srv_res, cli_res) = tokio::join!(
        handshake_listener(srv2.as_ref(), &caps, Duration::MAX),
        handshake_dialer(
            cli2.as_ref(),
            SessionId(77),
            TrafficClass::Control,
            SessionConnRole::Primary,
            &caps,
            Duration::MAX,
        )
    );
    assert!(srv_res.is_ok());
    assert!(cli_res.is_ok());
}

#[tokio::test]
async fn dialer_rejects_mismatched_accept_session_id() {
    let (srv, cli) = sim_pair(7).await;
    let caps = base_caps();
    let (cli_res, _) = tokio::join!(
        handshake_dialer(
            cli.as_ref(),
            SessionId(100),
            TrafficClass::Control,
            SessionConnRole::Primary,
            &caps,
            Duration::from_secs(5),
        ),
        async {
            let stream = srv.accept_bi().await.unwrap();
            let (mut send, mut recv) = stream.split();
            let _ = recv.read_exact(10).await.unwrap();
            let _ = recv.read_exact(66).await.unwrap();
            let wrong = encode_accept(&SessionAccept {
                session_id: SessionId(999),
                traffic_class: TrafficClass::Control,
                capabilities: caps,
            })
            .unwrap();
            send.write_chunk(wrong).await.unwrap();
            send.finish().await.unwrap();
        }
    );
    assert!(matches!(cli_res, Err(NexarError::IdentityMismatch(_))));
}
