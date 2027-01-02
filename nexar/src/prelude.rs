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
    ArtifactCache, BackoffPolicy, ChunkBitmap, ContentRoot, GatewayBridge, MemoryArtifactCache,
    RelayConfig, RelayEnvelope, RelayRouter, RpcCallOptions, RpcClient, RpcRouter, RpcServer,
    Session, SessionClient, SessionClientConfig, SessionConfig, SessionHub, SessionHubConfig,
    StreamConfig, Topic, TopicFilter, UpstreamFailover, VerifiedReceiver, VerifiedSender,
};

#[cfg(feature = "cluster")]
pub use nexar_cluster::{
    AllReduceAlgorithm, BroadcastAlgorithm, Checkpoint, ClusterConfig, ClusterMembership,
    CollectiveConfig, Communicator, CpuAdapter, DataType, DeviceAdapter, DiscoveryProvider,
    DiscoveryRequest, ElasticController, ElasticCoordinator, ElasticMembershipChange, Element,
    FailureDetector, PeerDescriptor, Rank, RecoveryPolicy, ReduceOp, StaticDiscovery,
    TopologyStrategy,
};
