//! Cluster communicator, framing, forwarding, and accelerator registry.

pub mod accelerators;
pub mod communicator;
pub mod config;
mod coord;
mod formation;
pub mod forward;
mod forward_loop;
pub mod wire;

pub use accelerators::AcceleratorRegistry;
pub use communicator::Communicator;
pub use config::ClusterConfig;
pub use forward::{
    MAX_CONCURRENT_STREAM_READS, MAX_CONTROL_MESSAGES, MAX_GLOBAL_STREAM_READS, MAX_INBOX_MESSAGES,
};
pub use wire::{
    CLUSTER_FRAME_MAGIC, CLUSTER_HEADER_LEN, CLUSTER_WIRE_VERSION, COLLECTIVE_STEP_BITS,
    COLLECTIVE_STEP_MASK, ClusterFrameHeader, MsgKind, SPLIT_PAYLOAD_LEN, decode_split_payload,
    encode_split_payload, pack_collective_tag, read_cluster_frame, write_cluster_frame,
};
