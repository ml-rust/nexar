//! Address types for binding, dialing, and identifying Nexar peers.

use std::fmt;
use std::net::SocketAddr;
use std::path::PathBuf;

/// Local address passed to [`crate::Transport::bind`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum BindAddr {
    /// TCP, UDP, or QUIC socket address.
    Socket(SocketAddr),
    /// Unix domain socket path.
    Unix(PathBuf),
    /// In-memory simulation endpoint name.
    Sim(String),
}

impl From<SocketAddr> for BindAddr {
    fn from(addr: SocketAddr) -> Self {
        Self::Socket(addr)
    }
}

impl fmt::Display for BindAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Socket(addr) => write!(f, "{addr}"),
            Self::Unix(path) => write!(f, "unix://{}", path.display()),
            Self::Sim(name) => write!(f, "sim://{name}"),
        }
    }
}

/// Remote target passed to [`crate::Transport::dial`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum DialTarget {
    /// Pre-resolved socket address with explicit TLS server name.
    Socket {
        /// Destination socket address.
        addr: SocketAddr,
        /// TLS server name used for verification and SNI.
        server_name: String,
    },
    /// Hostname and port resolved by the transport.
    Host {
        /// Destination DNS name or IP literal.
        host: String,
        /// Destination port number.
        port: u16,
    },
    /// Unix domain socket path.
    Unix(PathBuf),
    /// In-memory simulation endpoint name.
    Sim(String),
}

impl DialTarget {
    /// Returns the non-empty TLS server name for targets that carry one.
    #[must_use]
    pub fn server_name(&self) -> Option<&str> {
        match self {
            Self::Socket { server_name, .. } => {
                (!server_name.is_empty()).then_some(server_name.as_str())
            }
            Self::Host { host, .. } => (!host.is_empty()).then_some(host.as_str()),
            Self::Unix(_) | Self::Sim(_) => None,
        }
    }
}

impl fmt::Display for DialTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Socket { addr, server_name } => {
                if server_name.is_empty() {
                    write!(f, "{addr}")
                } else {
                    write!(f, "{addr} ({server_name})")
                }
            }
            Self::Host { host, port } => write!(f, "{host}:{port}"),
            Self::Unix(path) => write!(f, "unix://{}", path.display()),
            Self::Sim(name) => write!(f, "sim://{name}"),
        }
    }
}

/// Observed local or remote address of an active connection or endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PeerAddr {
    /// TCP, UDP, or QUIC socket address.
    Socket(SocketAddr),
    /// Unix domain socket path, or `None` for unnamed peers.
    Unix(Option<PathBuf>),
    /// In-memory simulation endpoint name.
    Sim(String),
}

impl From<SocketAddr> for PeerAddr {
    fn from(addr: SocketAddr) -> Self {
        Self::Socket(addr)
    }
}

impl fmt::Display for PeerAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Socket(addr) => write!(f, "{addr}"),
            Self::Unix(Some(path)) => write!(f, "unix://{}", path.display()),
            Self::Unix(None) => write!(f, "unix://<unnamed>"),
            Self::Sim(name) => write!(f, "sim://{name}"),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn bind_addr_display_and_from_socket() {
        let sock: SocketAddr = "127.0.0.1:8080".parse().unwrap();
        let bind = BindAddr::from(sock);
        assert_eq!(bind, BindAddr::Socket(sock));
        assert_eq!(bind.to_string(), "127.0.0.1:8080");

        let unix = BindAddr::Unix(PathBuf::from("/tmp/nexar.sock"));
        assert_eq!(unix.to_string(), "unix:///tmp/nexar.sock");

        let sim = BindAddr::Sim("node-a".into());
        assert_eq!(sim.to_string(), "sim://node-a");
    }

    #[test]
    fn dial_target_display_and_server_name() {
        let sock: SocketAddr = "[::1]:4433".parse().unwrap();
        let with_sni = DialTarget::Socket {
            addr: sock,
            server_name: "peer.internal".into(),
        };
        assert_eq!(with_sni.server_name(), Some("peer.internal"));
        assert_eq!(with_sni.to_string(), "[::1]:4433 (peer.internal)");

        let no_sni = DialTarget::Socket {
            addr: sock,
            server_name: String::new(),
        };
        assert_eq!(no_sni.server_name(), None);
        assert_eq!(no_sni.to_string(), "[::1]:4433");

        let host = DialTarget::Host {
            host: "example.com".into(),
            port: 443,
        };
        assert_eq!(host.server_name(), Some("example.com"));
        assert_eq!(host.to_string(), "example.com:443");

        let empty_host = DialTarget::Host {
            host: String::new(),
            port: 443,
        };
        assert_eq!(empty_host.server_name(), None);

        let unix = DialTarget::Unix(PathBuf::from("/run/nexar.sock"));
        assert_eq!(unix.server_name(), None);
        assert_eq!(unix.to_string(), "unix:///run/nexar.sock");

        let sim = DialTarget::Sim("node-b".into());
        assert_eq!(sim.server_name(), None);
        assert_eq!(sim.to_string(), "sim://node-b");
    }

    #[test]
    fn peer_addr_display_from_socket_and_hash() {
        let sock: SocketAddr = "10.0.0.1:9000".parse().unwrap();
        let peer = PeerAddr::from(sock);
        assert_eq!(peer, PeerAddr::Socket(sock));
        assert_eq!(peer.to_string(), "10.0.0.1:9000");

        let named_unix = PeerAddr::Unix(Some(PathBuf::from("/tmp/peer.sock")));
        assert_eq!(named_unix.to_string(), "unix:///tmp/peer.sock");

        let unnamed_unix = PeerAddr::Unix(None);
        assert_eq!(unnamed_unix.to_string(), "unix://<unnamed>");

        let sim = PeerAddr::Sim("sim-1".into());
        assert_eq!(sim.to_string(), "sim://sim-1");

        let mut set = HashSet::new();
        set.insert(peer);
        set.insert(named_unix);
        set.insert(unnamed_unix);
        set.insert(sim);
        assert_eq!(set.len(), 4);
    }
}
