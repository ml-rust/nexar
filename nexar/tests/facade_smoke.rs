//! Smoke tests verifying `nexar` facade re-exports for `fleet` and `cluster` feature sets.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::any::TypeId;

use nexar::prelude::*;

#[test]
fn fleet_prelude_surface_compiles_and_constructs() {
    let caps = Capabilities {
        protocol_min: nexar::core::PROTOCOL_VERSION,
        protocol_max: nexar::core::PROTOCOL_VERSION,
        feature_flags: 0,
        max_frame_bytes: 1024 * 1024,
        max_concurrent_streams: 64,
        max_datagram_bytes: 1200,
        traffic_class: TrafficClass::Data,
        transport_mask: TransportKind::Quic.bit(),
        codec_mask: nexar::core::CodecFlags::RAW_BYTES,
        compression_mask: nexar::core::CompressionFlags::NONE,
    };
    caps.validate().unwrap();
    assert_eq!(caps.protocol_min, nexar::core::PROTOCOL_VERSION);

    let prio = Priority::NORMAL;
    assert_eq!(prio.urgency(), 3);
    assert_eq!(TrafficClass::default(), TrafficClass::Data);
    assert_eq!(
        TransportProfile::Datacenter.tuning().validate().ok(),
        Some(())
    );

    let metrics = AtomicMetrics::new();
    let snap = metrics.snapshot();
    assert_eq!(snap.active_sessions, 0);

    let _backoff = BackoffPolicy::default();
    let _session_cfg = SessionConfig::default();
    let _client_cfg = SessionClientConfig::default();
    let _hub_cfg = SessionHubConfig::new(caps);
    let _rpc_opts = RpcCallOptions::default();
    let _stream_cfg = StreamConfig::default();
    let _bitmap = ChunkBitmap::new(16).unwrap();
    let _relay_cfg = RelayConfig::default();
    let _topic = Topic::parse("fleet/jobs/1").unwrap();
    let _filter = TopicFilter::parse("fleet/#").unwrap();
    let _cache = MemoryArtifactCache::new(1024 * 1024);
    let _auto_cfg = AutoTransportConfig::default();

    // Ensure key transport, session, RPC, stream, and relay types resolve via prelude.
    let _ = [
        TypeId::of::<PeerId>(),
        TypeId::of::<NodeId>(),
        TypeId::of::<WorkloadId>(),
        TypeId::of::<SessionId>(),
        TypeId::of::<CertifiedIdentity>(),
        TypeId::of::<PeerClaims>(),
        TypeId::of::<PeerIdentityVerifier>(),
        TypeId::of::<TrustPolicy>(),
        TypeId::of::<SpkiPin>(),
        TypeId::of::<NegotiatedCapabilities>(),
        TypeId::of::<TransportKind>(),
        TypeId::of::<BindAddr>(),
        TypeId::of::<DialTarget>(),
        TypeId::of::<NexarError>(),
        TypeId::of::<TlsConfig>(),
        TypeId::of::<TlsIdentity>(),
        TypeId::of::<RevocationHub>(),
        TypeId::of::<PolicyBoundResolver>(),
        TypeId::of::<QuicTransport>(),
        TypeId::of::<TcpTlsTransport>(),
        TypeId::of::<AutoTransport>(),
        TypeId::of::<Session>(),
        TypeId::of::<SessionClient>(),
        TypeId::of::<SessionHub>(),
        TypeId::of::<RpcClient>(),
        TypeId::of::<RpcRouter>(),
        TypeId::of::<RpcServer>(),
        TypeId::of::<VerifiedSender>(),
        TypeId::of::<VerifiedReceiver>(),
        TypeId::of::<ContentRoot>(),
        TypeId::of::<RelayRouter>(),
        TypeId::of::<RelayEnvelope>(),
        TypeId::of::<GatewayBridge>(),
        TypeId::of::<UpstreamFailover>(),
        TypeId::of::<CodecFlags>(),
        TypeId::of::<FeatureFlags>(),
        TypeId::of::<RpcError>(),
        TypeId::of::<RpcStatus>(),
        TypeId::of::<RpcContext>(),
        TypeId::of::<CancelToken>(),
        TypeId::of::<HubEvent>(),
        TypeId::of::<SessionEvent>(),
        TypeId::of::<StaticEndpointResolver>(),
    ];
    fn assert_sync<T: Sync + ?Sized>() {}
    assert_sync::<dyn nexar::core::SendStream>();
    assert_sync::<dyn nexar::core::RecvStream>();
    assert_sync::<Box<dyn nexar::core::SendStream>>();
    assert_sync::<Box<dyn nexar::core::RecvStream>>();
    let _ = nexar::session::MAX_META_BYTES;
    let _ = TypeId::of::<nexar::rpc::RpcClient>();
    let _ = TypeId::of::<nexar::stream::StreamConfig>();
    let _ = TypeId::of::<nexar::relay::RelayRouter>();

    #[cfg(feature = "http-tunnel")]
    let _ = TypeId::of::<Http2TunnelTransport>();

    #[cfg(feature = "ipc")]
    let _ = TypeId::of::<IpcTransport>();
}

#[cfg(feature = "cluster")]
#[test]
fn cluster_facade_surface_compiles_and_constructs() {
    let cfg = ClusterConfig::default();
    assert!(cfg.validate().is_ok());

    let rank = Rank::checked_new(0, 4).unwrap();
    assert!(rank.is_root());
    assert!(TopologyStrategy::Ring.validate(4).is_ok());

    let _adapter = CpuAdapter;
    let _ = nexar::cluster::Rank::ROOT;
    let _ = [
        TypeId::of::<Communicator>(),
        TypeId::of::<ClusterMembership>(),
        TypeId::of::<DiscoveryRequest>(),
        TypeId::of::<PeerDescriptor>(),
        TypeId::of::<StaticDiscovery>(),
        TypeId::of::<DataType>(),
        TypeId::of::<ReduceOp>(),
        TypeId::of::<CollectiveConfig>(),
        TypeId::of::<AllReduceAlgorithm>(),
        TypeId::of::<BroadcastAlgorithm>(),
        TypeId::of::<FailureDetector>(),
        TypeId::of::<RecoveryPolicy>(),
        TypeId::of::<Checkpoint>(),
        TypeId::of::<ElasticController>(),
        TypeId::of::<ElasticCoordinator>(),
        TypeId::of::<ElasticMembershipChange>(),
    ];
}
