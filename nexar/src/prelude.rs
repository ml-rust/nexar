//! Convenience re-exports for common Nexar types across enabled features.

pub use nexar_core::{
    AtomicMetrics, BindAddr, Capabilities, CertifiedIdentity, DialTarget, MetricsSink,
    MetricsSnapshot, NegotiatedCapabilities, NexarError, NodeId, PeerClaims, PeerId,
    PeerIdentityVerifier, Priority, Result, SessionId, SpkiPin, TrafficClass, TransportKind,
    TransportProfile, TrustPolicy, WorkloadId,
};

pub use nexar_transport::{
    AutoTransport, AutoTransportConfig, PolicyBoundResolver, QuicTransport, RevocationHub,
    TcpTlsTransport, TlsConfig, TlsIdentity,
};

#[cfg(feature = "http-tunnel")]
pub use nexar_transport::Http2TunnelTransport;

#[cfg(feature = "ipc")]
pub use nexar_transport::IpcTransport;

pub use nexar_session::{
    ActiveLivenessProbe, ArtifactCache, BackoffPolicy, ChunkBitmap, ContentRoot, DispatcherConfig,
    DispatcherStats, GatewayBridge, MemoryArtifactCache, PING_FRAME_LEN, PING_MAGIC,
    PING_WIRE_VERSION, PrefixedBiStream, PrefixedRecvStream, ProtocolId, RelayConfig,
    RelayEnvelope, RelayRouter, RpcCallOptions, RpcClient, RpcRouter, RpcServer, Session,
    SessionClient, SessionClientConfig, SessionConfig, SessionDispatcher, SessionHub,
    SessionHubConfig, StreamConfig, Topic, TopicFilter, UpstreamFailover, VerifiedReceiver,
    VerifiedSender,
};

#[cfg(feature = "cluster")]
pub use nexar_cluster::{
    AllReduceAlgorithm, BroadcastAlgorithm, Checkpoint, ClusterConfig, ClusterMembership,
    CollectiveConfig, Communicator, CpuAdapter, DataType, DeviceAdapter, DiscoveryProvider,
    DiscoveryRequest, ElasticController, ElasticCoordinator, ElasticMembershipChange, Element,
    FailureDetector, PeerDescriptor, Rank, RecoveryPolicy, ReduceOp, StaticDiscovery,
    TopologyStrategy,
};
