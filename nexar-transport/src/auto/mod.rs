//! Automatic Happy Eyeballs transport racing, caching, and live-dial QUIC re-probing.

pub mod cache;
pub mod config;
pub mod endpoint;
pub mod race;
pub mod transport;

pub use config::AutoTransportConfig;
pub use endpoint::AutoEndpoint;
pub use transport::AutoTransport;
