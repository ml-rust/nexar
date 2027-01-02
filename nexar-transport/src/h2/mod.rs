//! HTTP/2 tunnel transport over TLS 1.3 mTLS with optional HTTP `CONNECT` proxy support.

mod handshake;
pub mod io;
pub mod proxy;
pub mod transport;

pub use io::{H2TunnelIo, PrefixedIo};
pub use proxy::{HttpProxyConfig, ProxyAuth, connect_via_proxy};
pub use transport::{
    DEFAULT_HANDSHAKE_TIMEOUT, Http2TunnelEndpoint, Http2TunnelTransport, TUNNEL_PATH,
};
