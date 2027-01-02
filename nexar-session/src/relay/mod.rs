//! Rank-free relay routing, end-to-end envelope security, verified artifact caching,
//! and multi-tier gateway failover.

pub mod cache;
pub mod cache_stream;
pub mod crypto;
pub mod dedup;
pub mod envelope;
pub mod gateway;
pub mod router;
pub mod router_types;
pub mod topic;

pub use cache::{ArtifactCache, ArtifactManifest, CacheStats, MemoryArtifactCache};
pub use cache_stream::{
    CachedChunkSource, CachingChunkSink, GatewayArtifactPuller, build_cached_bitmap,
};
pub use crypto::{
    MemoryKeyResolver, PeerKeyResolver, RELAY_E2EE_INFO, RelayIdentity, open_e2ee_envelope,
    seal_e2ee_envelope, seal_e2ee_envelope_with_rng, sign_envelope, verify_envelope,
};
pub use dedup::SeenCache;
pub use envelope::{
    E2EE_NONCE_LEN, E2EE_PUBLIC_KEY_LEN, E2eeHeader, ENVELOPE_ID_LEN, EnvelopeId, FLAG_E2EE,
    KNOWN_FLAGS_MASK, MAX_ENVELOPE_PAYLOAD_BYTES, MAX_ENVELOPE_WIRE_BYTES, MAX_VISITED_HOPS,
    RELAY_SIGN_DOMAIN, RELAY_SIGNATURE_LEN, RELAY_WIRE_MAGIC, RELAY_WIRE_VERSION, RelayEnvelope,
    RelayHeader, RelayTarget,
};
pub use gateway::{
    DEFAULT_ENVELOPE_TIMEOUT, GatewayBridge, InflightTracker, MAX_CONCURRENT_STREAM_READS,
    UpstreamFailover, current_time_ms, read_envelope_from_stream,
    read_envelope_from_stream_timeout, recv_envelope_on_session, send_envelope_on_session,
    send_envelope_on_session_timeout,
};
pub use router::RelayRouter;
pub use router_types::{
    DropReason, RelayConfig, RelayStats, RouteOutcome, SlowConsumerPolicy, SubscriptionId,
};
pub use topic::{MAX_TOPIC_BYTES, MAX_TOPIC_SEGMENTS, Topic, TopicFilter};
