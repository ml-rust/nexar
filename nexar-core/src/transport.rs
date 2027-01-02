//! Runtime-agnostic async transport, endpoint, and connection traits.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;

use crate::{
    BiStream, BindAddr, BoxFuture, DialTarget, NexarError, PeerAddr, PeerClaims, Priority,
    RecvStream, Result, SendStream, TransportKind, TransportProfile,
};

/// Snapshot of transport-level counters for an active [`Connection`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ConnectionStats {
    /// Latest smoothed round-trip time estimate, if measured.
    pub rtt: Option<Duration>,
    /// Total payload bytes sent on this connection.
    pub bytes_sent: u64,
    /// Total payload bytes received on this connection.
    pub bytes_recv: u64,
    /// Total streams opened on this connection.
    pub streams_opened: u64,
    /// Total streams closed on this connection.
    pub streams_closed: u64,
    /// Total datagrams sent on this connection.
    pub datagrams_sent: u64,
    /// Total datagrams received on this connection.
    pub datagrams_recv: u64,
    /// Observed packet loss ratio in `0.0..=1.0`, if measured.
    pub packet_loss_ratio: Option<f32>,
}

/// Authenticated bidirectional session over a Nexar [`Transport`].
pub trait Connection: Send + Sync {
    /// Returns the authenticated identity claims for the remote peer.
    fn peer_claims(&self) -> &PeerClaims;

    /// Returns the transport kind backing this connection.
    fn transport_kind(&self) -> TransportKind;

    /// Returns the remote peer address.
    fn remote_addr(&self) -> PeerAddr;

    /// Returns the local address bound for this connection.
    fn local_addr(&self) -> PeerAddr;

    /// Opens a new bidirectional stream with the given scheduling `priority`.
    fn open_bi(&self, priority: Priority) -> BoxFuture<'_, Result<Box<dyn BiStream>>>;

    /// Accepts the next peer-initiated bidirectional stream.
    fn accept_bi(&self) -> BoxFuture<'_, Result<Box<dyn BiStream>>>;

    /// Opens a new unidirectional outbound stream with the given `priority`.
    fn open_uni(&self, priority: Priority) -> BoxFuture<'_, Result<Box<dyn SendStream>>>;

    /// Accepts the next peer-initiated unidirectional inbound stream.
    fn accept_uni(&self) -> BoxFuture<'_, Result<Box<dyn RecvStream>>>;

    /// Returns the maximum datagram payload size, or `None` if unsupported.
    fn max_datagram_size(&self) -> Option<usize> {
        None
    }

    /// Sends an unreliable datagram payload.
    fn send_datagram(&self, _payload: Bytes) -> Result<()> {
        Err(NexarError::Unsupported {
            feature: "datagrams",
        })
    }

    /// Receives the next unreliable datagram payload.
    fn recv_datagram(&self) -> BoxFuture<'_, Result<Bytes>> {
        Box::pin(async {
            Err(NexarError::Unsupported {
                feature: "datagrams",
            })
        })
    }

    /// Returns a snapshot of connection counters and RTT metrics.
    fn stats(&self) -> ConnectionStats;

    /// Closes the connection with an application `code` and `reason`.
    fn close(&self, code: u32, reason: &str);

    /// Resolves with the terminal error once the connection closes.
    fn closed(&self) -> BoxFuture<'_, NexarError>;
}

/// Listening transport endpoint that accepts incoming [`Connection`] instances.
pub trait Endpoint: Send + Sync {
    /// Returns the transport kind backing this endpoint.
    fn transport_kind(&self) -> TransportKind;

    /// Returns the local address this endpoint is bound to.
    fn local_addr(&self) -> PeerAddr;

    /// Accepts the next authenticated incoming connection.
    fn accept(&self) -> BoxFuture<'_, Result<Arc<dyn Connection>>>;

    /// Stops accepting new connections and releases endpoint resources.
    fn close(&self);
}

/// Factory for binding server [`Endpoint`]s and dialing outbound [`Connection`]s.
pub trait Transport: Send + Sync {
    /// Returns the transport kind implemented by this factory.
    fn kind(&self) -> TransportKind;

    /// Binds a listening endpoint on `addr` using `profile`.
    fn bind<'a>(
        &'a self,
        addr: BindAddr,
        profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Box<dyn Endpoint>>>;

    /// Dials a remote peer at `target` using `profile`.
    fn dial<'a>(
        &'a self,
        target: DialTarget,
        profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Arc<dyn Connection>>>;
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::net::SocketAddr;
    use std::task::{Context, Poll, Waker};

    use crate::PeerId;

    fn poll_ready<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => unreachable!("test future must resolve immediately"),
        }
    }

    struct DummyConn {
        claims: PeerClaims,
        addr: PeerAddr,
    }

    impl Connection for DummyConn {
        fn peer_claims(&self) -> &PeerClaims {
            &self.claims
        }

        fn transport_kind(&self) -> TransportKind {
            TransportKind::Quic
        }

        fn remote_addr(&self) -> PeerAddr {
            self.addr.clone()
        }

        fn local_addr(&self) -> PeerAddr {
            self.addr.clone()
        }

        fn open_bi(&self, _priority: Priority) -> BoxFuture<'_, Result<Box<dyn BiStream>>> {
            Box::pin(async { Err(NexarError::Closed) })
        }

        fn accept_bi(&self) -> BoxFuture<'_, Result<Box<dyn BiStream>>> {
            Box::pin(async { Err(NexarError::Closed) })
        }

        fn open_uni(&self, _priority: Priority) -> BoxFuture<'_, Result<Box<dyn SendStream>>> {
            Box::pin(async { Err(NexarError::Closed) })
        }

        fn accept_uni(&self) -> BoxFuture<'_, Result<Box<dyn RecvStream>>> {
            Box::pin(async { Err(NexarError::Closed) })
        }

        fn stats(&self) -> ConnectionStats {
            ConnectionStats::default()
        }

        fn close(&self, _code: u32, _reason: &str) {}

        fn closed(&self) -> BoxFuture<'_, NexarError> {
            Box::pin(async { NexarError::Closed })
        }
    }

    struct DummyEndpoint(PeerAddr);

    impl Endpoint for DummyEndpoint {
        fn transport_kind(&self) -> TransportKind {
            TransportKind::Quic
        }

        fn local_addr(&self) -> PeerAddr {
            self.0.clone()
        }

        fn accept(&self) -> BoxFuture<'_, Result<Arc<dyn Connection>>> {
            Box::pin(async { Err(NexarError::Closed) })
        }

        fn close(&self) {}
    }

    struct DummyTransport;

    impl Transport for DummyTransport {
        fn kind(&self) -> TransportKind {
            TransportKind::Quic
        }

        fn bind<'a>(
            &'a self,
            addr: BindAddr,
            _profile: TransportProfile,
        ) -> BoxFuture<'a, Result<Box<dyn Endpoint>>> {
            let local = match addr {
                BindAddr::Socket(s) => PeerAddr::Socket(s),
                BindAddr::Unix(p) => PeerAddr::Unix(Some(p)),
                BindAddr::Sim(s) => PeerAddr::Sim(s),
            };
            Box::pin(async move { Ok(Box::new(DummyEndpoint(local)) as Box<dyn Endpoint>) })
        }

        fn dial<'a>(
            &'a self,
            _target: DialTarget,
            _profile: TransportProfile,
        ) -> BoxFuture<'a, Result<Arc<dyn Connection>>> {
            Box::pin(async { Err(NexarError::Closed) })
        }
    }

    #[test]
    fn dyn_compatibility_and_default_datagrams() {
        let sock: SocketAddr = "127.0.0.1:4433".parse().unwrap();
        let conn: Arc<dyn Connection> = Arc::new(DummyConn {
            claims: PeerClaims::from_peer_id(PeerId::from_spki_sha256([1u8; 32])),
            addr: PeerAddr::from(sock),
        });
        assert_eq!(conn.max_datagram_size(), None);
        assert!(matches!(
            conn.send_datagram(Bytes::from_static(b"hi")),
            Err(NexarError::Unsupported {
                feature: "datagrams"
            })
        ));
        assert!(matches!(
            poll_ready(conn.recv_datagram()),
            Err(NexarError::Unsupported {
                feature: "datagrams"
            })
        ));
        assert_eq!(conn.stats(), ConnectionStats::default());

        let transport: Arc<dyn Transport> = Arc::new(DummyTransport);
        let endpoint: Box<dyn Endpoint> =
            poll_ready(transport.bind(BindAddr::from(sock), TransportProfile::default())).unwrap();
        assert_eq!(endpoint.local_addr(), PeerAddr::from(sock));
    }
}
