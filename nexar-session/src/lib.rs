//! Session state, framing, and collective operation primitives for Nexar.

#![forbid(unsafe_code)]

pub mod admission;
pub mod backoff;
pub mod client;
pub mod client_types;
pub mod dns_srv;
pub mod handshake;
pub mod hub;
pub mod hub_registry;
pub mod hub_types;
pub mod lane;
pub mod resolver;
pub mod rpc;
pub mod scheduler;
pub mod session;
mod session_forward;
pub mod stream;

pub use admission::{
    AdmissionConfig, AdmissionController, IpRateKey, PerPeerLimitPolicy, RateLimitConfig,
};
pub use backoff::{
    BackoffPolicy, BackoffState, DEFAULT_BACKOFF_MULTIPLIER, DEFAULT_INITIAL_BACKOFF,
    DEFAULT_MAX_BACKOFF, DEFAULT_RESET_AFTER, OsRandomSource, RandomSource, SeededRng,
};
pub use client::SessionClient;
pub use client_types::{
    DEFAULT_EVENT_CAPACITY, DEFAULT_LIVENESS_INTERVAL, DEFAULT_LIVENESS_TIMEOUT,
    DEFAULT_MAX_MISSED_PROBES, LivenessProbe, SessionClientConfig, SessionEvent,
    TransportLivenessProbe,
};
pub use dns_srv::{DEFAULT_DNS_QUERY_TIMEOUT, DnsSrvConfig, DnsSrvResolver};
pub use handshake::{
    HANDSHAKE_MAGIC, HANDSHAKE_WIRE_VERSION, HandshakeOutcome, HandshakeResponder,
    MAX_HANDSHAKE_BYTES, RejectCode, SessionAccept, SessionConnRole, SessionHello, SessionReject,
    accept_handshake, handshake_dialer, handshake_dialer_with_ext, handshake_listener,
    handshake_listener_with_validator,
};
pub use hub::SessionHub;
pub use hub_registry::SessionRegistry;
pub use hub_types::{
    DEFAULT_HUB_EVENT_CAPACITY, DRAIN_CLOSE_CODE, HubEvent, REPLACED_CLOSE_CODE,
    REVOKED_CLOSE_CODE, SessionHubConfig,
};
pub use lane::{
    DEFAULT_MAX_BUFFERED_BYTES, DEFAULT_MAX_LANES, LANE_FRAME_MAGIC, LANE_FRAME_VERSION, LaneKey,
    MAX_REORDER_WINDOW, SeqFrame, SeqInbox, SeqSender,
};
pub use resolver::{
    EndpointResolver, ResolvedEndpoint, SrvRecord, StaticEndpointResolver, order_srv_records,
};
pub use rpc::{
    CancelToken, CodecInfo, RawBytesCodec, RpcCallOptions, RpcClient, RpcCodec, RpcContext,
    RpcError, RpcFrame, RpcMode, RpcRecvStream, RpcRouter, RpcSendStream, RpcServer,
    RpcServerConfig, RpcServerWriter, RpcSessionHandle, RpcStatus, RpcStatusError, RpcUnaryReply,
};
pub use scheduler::{
    DEFAULT_MAX_INFLIGHT_BYTES, OutboundPermit, OutboundScheduler, SchedulerConfig,
};
pub use session::{
    DEFAULT_ACCEPT_CAPACITY, DEFAULT_HANDSHAKE_TIMEOUT, IncomingBi, IncomingDatagram, IncomingUni,
    Session, SessionConfig, SessionMode, SessionStats,
};
pub use stream::{
    ChunkBitmap, ChunkFrame, ChunkSink, ChunkSource, CompressionAlg, ContentRoot, CountingSink,
    FileChunkSink, FileChunkSource, GeneratorChunkSource, MAX_ABORT_REASON_BYTES, MAX_BITMAP_BYTES,
    MAX_PROOF_STEPS, MAX_WIRE_CHUNK_BYTES, MerkleProof, MerkleTree, ProofSide, ProofStep,
    RatePacer, STREAM_MAGIC, STREAM_PREFIX_LEN, STREAM_WIRE_VERSION, SliceChunkSource, StreamAbort,
    StreamAccept, StreamConfig, StreamFrame, StreamResumeRequest, TransferReport,
    VERIFIED_CHUNK_BYTES, VecChunkSink, VerifiedReceiver, VerifiedSender,
};
