//! Cluster membership, topology, and coordination for Nexar.

#![forbid(unsafe_code)]

pub mod comm;
pub mod discovery;
pub mod rank;
pub mod topology;

pub use comm::{
    AcceleratorRegistry, CLUSTER_FRAME_MAGIC, CLUSTER_HEADER_LEN, CLUSTER_WIRE_VERSION,
    ClusterConfig, ClusterFrameHeader, Communicator, MAX_CONCURRENT_STREAM_READS,
    MAX_CONTROL_MESSAGES, MAX_GLOBAL_STREAM_READS, MAX_INBOX_MESSAGES, MsgKind, SPLIT_PAYLOAD_LEN,
    decode_split_payload, encode_split_payload, read_cluster_frame, write_cluster_frame,
};
pub use discovery::{
    BOOTSTRAP_HMAC_TAG_LEN, BootstrapAuthInput, BootstrapChannel, BootstrapConnector,
    BootstrapTrust, BoundSeedServer, CLUSTER_NONCE_LEN, ClusterMembership, CommitAuthInput,
    DiscoveryProvider, DiscoveryRequest, MAX_BOOTSTRAP_FRAME_BYTES, PeerDescriptor, SeedDiscovery,
    SeedServer, SeedServerConfig, StaticDiscovery, build_tls_config_from_explicit_ca,
    build_tls_config_from_pinned_spki, compute_bootstrap_hmac, compute_commit_hmac,
    generate_cluster_nonce, validate_bootstrap_token, verify_bootstrap_hmac, verify_commit_hmac,
};
pub use rank::Rank;
pub use topology::TopologyStrategy;
