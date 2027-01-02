//! Cluster peer discovery providers and bootstrap trust modes.

pub mod bootstrap;
pub mod provider;
pub mod seed;
mod seed_codec;
mod seed_listener;
pub mod seed_server;
mod seed_wire;
pub mod static_discovery;

pub use bootstrap::{
    BOOTSTRAP_HMAC_TAG_LEN, BootstrapAuthInput, BootstrapTrust, CLUSTER_NONCE_LEN, CommitAuthInput,
    build_tls_config_from_explicit_ca, build_tls_config_from_pinned_spki, compute_bootstrap_hmac,
    compute_commit_hmac, generate_cluster_nonce, validate_bootstrap_token, verify_bootstrap_hmac,
    verify_commit_hmac,
};
pub use provider::{ClusterMembership, DiscoveryProvider, DiscoveryRequest, PeerDescriptor};
pub use seed::{BootstrapConnector, SeedDiscovery};
pub use seed_listener::BoundSeedServer;
pub use seed_server::{SeedServer, SeedServerConfig};
pub use seed_wire::{
    BOOTSTRAP_WIRE_MAGIC, BOOTSTRAP_WIRE_VERSION, BootstrapChannel, MAX_BOOTSTRAP_FRAME_BYTES,
};
pub use static_discovery::StaticDiscovery;
