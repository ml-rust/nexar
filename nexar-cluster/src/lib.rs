//! Cluster membership, topology, collectives, compression, recovery, and elastic scaling.

#![deny(unsafe_code)]

pub mod collectives;
pub mod comm;
pub mod compression;
pub mod device;
pub mod discovery;
pub mod elastic;
pub mod rank;
pub mod recovery;
pub mod reduction;
pub mod topology;

pub use collectives::{AllReduceAlgorithm, BroadcastAlgorithm, CollectiveConfig};
pub use comm::{
    AcceleratorRegistry, CLUSTER_FRAME_MAGIC, CLUSTER_HEADER_LEN, CLUSTER_WIRE_VERSION,
    COLLECTIVE_STEP_BITS, COLLECTIVE_STEP_MASK, ClusterConfig, ClusterFrameHeader, Communicator,
    MAX_CONCURRENT_STREAM_READS, MAX_CONTROL_MESSAGES, MAX_GLOBAL_STREAM_READS, MAX_INBOX_MESSAGES,
    MsgKind, SPLIT_PAYLOAD_LEN, decode_split_payload, encode_split_payload, pack_collective_tag,
    read_cluster_frame, write_cluster_frame,
};
pub use compression::{CompressedTensor, GradientCompressor, NoCompression, RandomK, TopK};
pub use device::{CpuAdapter, DeviceAdapter, checked_byte_len};
pub use discovery::{
    BOOTSTRAP_HMAC_TAG_LEN, BootstrapAuthInput, BootstrapChannel, BootstrapConnector,
    BootstrapTrust, BoundSeedServer, CLUSTER_NONCE_LEN, ClusterMembership, CommitAuthInput,
    DiscoveryProvider, DiscoveryRequest, MAX_BOOTSTRAP_FRAME_BYTES, PeerDescriptor, SeedDiscovery,
    SeedServer, SeedServerConfig, StaticDiscovery, build_tls_config_from_explicit_ca,
    build_tls_config_from_pinned_spki, compute_bootstrap_hmac, compute_commit_hmac,
    generate_cluster_nonce, validate_bootstrap_token, verify_bootstrap_hmac, verify_commit_hmac,
};
pub use elastic::{ElasticController, ElasticCoordinator, ElasticMembershipChange};
pub use rank::Rank;
pub use recovery::{Checkpoint, FailureDetector, RecoveryPolicy};
pub use reduction::{
    DataType, Element, ReduceOp, bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, identity_buffer,
    reduce_bytes, reduce_bytes_scalar, scale_by_inv_world_size,
};
pub use topology::TopologyStrategy;
