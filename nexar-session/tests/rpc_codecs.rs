//! Integration tests for RPC payload codecs (`RawBytes`, `Json`, `Postcard`, `Rkyv`).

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
    BindAddr, Capabilities, CodecFlags, CompressionFlags, DialTarget, FeatureFlags,
    PROTOCOL_VERSION, SessionId, TrafficClass, Transport, TransportKind, TransportProfile,
};
use nexar_session::rpc::{
    RawBytesCodec, RpcCallOptions, RpcClient, RpcRouter, RpcServer, RpcServerConfig,
};
#[cfg(any(
    feature = "codec-rkyv",
    feature = "codec-postcard",
    feature = "codec-json"
))]
use nexar_session::rpc::{RpcCodec, RpcError};
use nexar_session::{Session, SessionConfig, SessionMode};
use nexar_sim::SimNetwork;

const TEST_TIMEOUT: Duration = Duration::from_secs(5);
const METHOD_ECHO: u32 = 1;

#[cfg(any(
    feature = "codec-json",
    feature = "codec-postcard",
    feature = "codec-rkyv"
))]
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "codec-json", feature = "codec-postcard"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    feature = "codec-rkyv",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
struct SampleMsg {
    seq: u64,
    label: String,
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
    let caps = Capabilities {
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
    };
    let cfg = SessionConfig {
        mode: SessionMode::Single,
        ..SessionConfig::default()
    };
    let (srv_sess, cli_sess) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            Session::accept_single(s.unwrap(), &caps, cfg),
            Session::dial_single(c.unwrap(), SessionId(2), &caps, cfg),
        )
    })
    .await
    .unwrap();
    (srv_sess.unwrap(), cli_sess.unwrap())
}

#[tokio::test]
async fn all_four_codecs_roundtrip_and_decode_error_isolation() {
    let (srv_sess, cli_sess) = sim_session_pair().await;
    let mut router = RpcRouter::new();
    router.register_unary(METHOD_ECHO, |_ctx, req| async move { Ok(req) });
    let handle = RpcServer::new(router, RpcServerConfig::default())
        .unwrap()
        .serve_session(srv_sess);
    let client = RpcClient::new(cli_sess);

    let raw = Bytes::from_static(b"raw-payload");
    assert_eq!(
        client
            .call_unary_typed::<Bytes, Bytes, RawBytesCodec>(
                METHOD_ECHO,
                &raw,
                RpcCallOptions::default(),
            )
            .await
            .unwrap(),
        raw
    );

    #[cfg(any(
        feature = "codec-json",
        feature = "codec-postcard",
        feature = "codec-rkyv"
    ))]
    let msg = SampleMsg {
        seq: 77,
        label: "nexar".to_string(),
    };

    #[cfg(feature = "codec-json")]
    {
        let out: SampleMsg = client
            .call_unary_typed::<SampleMsg, SampleMsg, nexar_session::rpc::JsonCodec>(
                METHOD_ECHO,
                &msg,
                RpcCallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(out, msg);
        assert!(matches!(
            <nexar_session::rpc::JsonCodec as RpcCodec<SampleMsg>>::decode(b"{not-json"),
            Err(RpcError::Codec(_))
        ));
    }

    #[cfg(feature = "codec-postcard")]
    {
        let out: SampleMsg = client
            .call_unary_typed::<SampleMsg, SampleMsg, nexar_session::rpc::PostcardCodec>(
                METHOD_ECHO,
                &msg,
                RpcCallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(out, msg);
        assert!(matches!(
            <nexar_session::rpc::PostcardCodec as RpcCodec<SampleMsg>>::decode(&[0xFF, 0xFF]),
            Err(RpcError::Codec(_))
        ));
    }

    #[cfg(feature = "codec-rkyv")]
    {
        let out: SampleMsg = client
            .call_unary_typed::<SampleMsg, SampleMsg, nexar_session::rpc::RkyvCodec>(
                METHOD_ECHO,
                &msg,
                RpcCallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(out, msg);
        assert!(matches!(
            <nexar_session::rpc::RkyvCodec as RpcCodec<SampleMsg>>::decode(&[0xDE, 0xAD, 0xBE]),
            Err(RpcError::Codec(_))
        ));
    }

    assert_eq!(
        client
            .call_unary(
                METHOD_ECHO,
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
