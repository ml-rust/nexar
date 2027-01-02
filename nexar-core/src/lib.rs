//! Core pure types, protocol definitions, and identity primitives for Nexar.

#![forbid(unsafe_code)]

pub mod accelerator;
pub mod addr;
pub mod capabilities;
pub mod error;
pub mod identity;
pub mod metrics;
pub mod priority;
pub mod profile;
pub mod stream;
pub mod transport;

pub use accelerator::BulkAccelerator;
pub use addr::{BindAddr, DialTarget, PeerAddr};
pub use capabilities::{
    CAPABILITIES_MAGIC, CAPABILITIES_WIRE_VERSION, Capabilities, CodecFlags, CompressionFlags,
    FeatureFlags, MAX_CAPABILITIES_WIRE_BYTES, NegotiatedCapabilities, PROTOCOL_VERSION,
};
pub use error::{NexarError, Result};
pub use identity::{
    CertificateId, CertifiedIdentity, NodeId, PeerClaims, PeerId, PeerIdentityVerifier, SessionId,
    SpkiPin, StreamId, TrustPolicy, WorkloadId,
};
pub use metrics::{AtomicMetrics, MetricsSink, MetricsSnapshot, NoopMetrics};
pub use priority::{MAX_URGENCY, Priority, TrafficClass};
pub use profile::{CongestionControl, TransportKind, TransportProfile, TransportTuning};
pub use stream::{BiStream, BoxFuture, RecvStream, SendStream, SplitBiStream};
pub use transport::{Connection, ConnectionStats, Endpoint, Transport};
