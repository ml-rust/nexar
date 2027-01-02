//! Unit tests for the Happy Eyeballs transport racing engine.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use nexar_core::{
    BiStream, BindAddr, BoxFuture, Connection, ConnectionStats, DialTarget, Endpoint, NexarError,
    PeerAddr, PeerClaims, PeerId, Priority, RecvStream, Result, SendStream, Transport,
    TransportKind, TransportProfile,
};

use super::{race_candidates, reprobe_cached};

struct FakeConn {
    kind: TransportKind,
    closed: Arc<AtomicBool>,
    claims: PeerClaims,
    addr: PeerAddr,
}

impl FakeConn {
    fn new(kind: TransportKind, closed: Arc<AtomicBool>) -> Arc<Self> {
        Arc::new(Self {
            kind,
            closed,
            claims: PeerClaims::from_peer_id(PeerId::from_spki_sha256([7u8; 32])),
            addr: PeerAddr::Socket(SocketAddr::from((Ipv4Addr::LOCALHOST, 4433))),
        })
    }
}

impl Connection for FakeConn {
    fn peer_claims(&self) -> &PeerClaims {
        &self.claims
    }
    fn transport_kind(&self) -> TransportKind {
        self.kind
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
    fn close(&self, _code: u32, _reason: &str) {
        self.closed.store(true, Ordering::Release);
    }
    fn closed(&self) -> BoxFuture<'_, NexarError> {
        Box::pin(async { NexarError::Closed })
    }
}

enum Behavior {
    OkAfter(Duration, Arc<AtomicBool>),
    ErrAfter(Duration, fn() -> NexarError),
}

struct FakeTransport {
    kind: TransportKind,
    dials: Arc<AtomicUsize>,
    behavior: Behavior,
}

impl Transport for FakeTransport {
    fn kind(&self) -> TransportKind {
        self.kind
    }
    fn bind<'a>(
        &'a self,
        _addr: BindAddr,
        _profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Box<dyn Endpoint>>> {
        Box::pin(async { Err(NexarError::Closed) })
    }
    fn dial<'a>(
        &'a self,
        _target: DialTarget,
        _profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Arc<dyn Connection>>> {
        self.dials.fetch_add(1, Ordering::SeqCst);
        let kind = self.kind;
        match &self.behavior {
            Behavior::OkAfter(delay, closed) => {
                let delay = *delay;
                let closed = Arc::clone(closed);
                Box::pin(async move {
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    Ok(FakeConn::new(kind, closed) as Arc<dyn Connection>)
                })
            }
            Behavior::ErrAfter(delay, mk_err) => {
                let delay = *delay;
                let err = mk_err();
                Box::pin(async move {
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    Err(err)
                })
            }
        }
    }
}

fn target() -> DialTarget {
    DialTarget::Socket {
        addr: SocketAddr::from((Ipv4Addr::LOCALHOST, 4433)),
        server_name: "peer.local".into(),
    }
}

#[tokio::test]
async fn fast_failure_launches_fallback_immediately() {
    let d0 = Arc::new(AtomicUsize::new(0));
    let d1 = Arc::new(AtomicUsize::new(0));
    let c1 = Arc::new(AtomicBool::new(false));
    let t0: Arc<dyn Transport> = Arc::new(FakeTransport {
        kind: TransportKind::Quic,
        dials: Arc::clone(&d0),
        behavior: Behavior::ErrAfter(Duration::ZERO, || NexarError::ConnectionFailed {
            target: "quic".into(),
            message: "refused".into(),
        }),
    });
    let t1: Arc<dyn Transport> = Arc::new(FakeTransport {
        kind: TransportKind::TcpTls,
        dials: Arc::clone(&d1),
        behavior: Behavior::OkAfter(Duration::ZERO, Arc::clone(&c1)),
    });

    let start = Instant::now();
    let (kind, _conn) = race_candidates(
        &[t0, t1],
        target(),
        TransportProfile::Wan,
        Duration::from_millis(500),
        Duration::from_secs(2),
    )
    .await
    .unwrap();
    assert_eq!(kind, TransportKind::TcpTls);
    assert!(start.elapsed() < Duration::from_millis(150));
    assert_eq!(d0.load(Ordering::SeqCst), 1);
    assert_eq!(d1.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn auth_error_fails_fast_without_launching_next() {
    let d0 = Arc::new(AtomicUsize::new(0));
    let d1 = Arc::new(AtomicUsize::new(0));
    let c1 = Arc::new(AtomicBool::new(false));
    let t0: Arc<dyn Transport> = Arc::new(FakeTransport {
        kind: TransportKind::Quic,
        dials: Arc::clone(&d0),
        behavior: Behavior::ErrAfter(Duration::ZERO, || NexarError::PeerRevoked {
            peer_id: "p1".into(),
        }),
    });
    let t1: Arc<dyn Transport> = Arc::new(FakeTransport {
        kind: TransportKind::TcpTls,
        dials: Arc::clone(&d1),
        behavior: Behavior::OkAfter(Duration::ZERO, c1),
    });

    let err = race_candidates(
        &[t0, t1],
        target(),
        TransportProfile::Wan,
        Duration::from_millis(100),
        Duration::from_secs(2),
    )
    .await
    .err()
    .expect("auth error must fail fast");
    assert!(err.is_revoked());
    assert_eq!(d1.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn reprobe_zero_grace_launches_both_concurrently() {
    let d0 = Arc::new(AtomicUsize::new(0));
    let d1 = Arc::new(AtomicUsize::new(0));
    let c0 = Arc::new(AtomicBool::new(false));
    let c1 = Arc::new(AtomicBool::new(false));
    let primary: Arc<dyn Transport> = Arc::new(FakeTransport {
        kind: TransportKind::Quic,
        dials: Arc::clone(&d0),
        behavior: Behavior::OkAfter(Duration::from_millis(100), c0),
    });
    let cached: Arc<dyn Transport> = Arc::new(FakeTransport {
        kind: TransportKind::TcpTls,
        dials: Arc::clone(&d1),
        behavior: Behavior::OkAfter(Duration::from_millis(5), c1),
    });

    let start = Instant::now();
    let (kind, _conn) = reprobe_cached(
        primary,
        cached,
        target(),
        TransportProfile::Wan,
        Duration::ZERO,
        Duration::from_secs(2),
    )
    .await
    .unwrap();
    assert_eq!(kind, TransportKind::TcpTls);
    assert!(start.elapsed() < Duration::from_millis(80));
    assert_eq!(d0.load(Ordering::SeqCst), 1);
    assert_eq!(d1.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn reprobe_positive_grace_lets_fast_primary_win_alone() {
    let d0 = Arc::new(AtomicUsize::new(0));
    let d1 = Arc::new(AtomicUsize::new(0));
    let primary: Arc<dyn Transport> = Arc::new(FakeTransport {
        kind: TransportKind::Quic,
        dials: Arc::clone(&d0),
        behavior: Behavior::OkAfter(Duration::from_millis(2), Arc::new(AtomicBool::new(false))),
    });
    let cached: Arc<dyn Transport> = Arc::new(FakeTransport {
        kind: TransportKind::TcpTls,
        dials: Arc::clone(&d1),
        behavior: Behavior::OkAfter(Duration::ZERO, Arc::new(AtomicBool::new(false))),
    });

    let (kind, _conn) = reprobe_cached(
        primary,
        cached,
        target(),
        TransportProfile::Wan,
        Duration::from_millis(80),
        Duration::from_secs(2),
    )
    .await
    .unwrap();
    assert_eq!(kind, TransportKind::Quic);
    assert_eq!(d0.load(Ordering::SeqCst), 1);
    assert_eq!(d1.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn error_priority_empty_candidates_and_timeout() {
    let err = race_candidates(
        &[],
        target(),
        TransportProfile::Wan,
        Duration::from_millis(10),
        Duration::from_millis(50),
    )
    .await
    .err()
    .unwrap();
    assert!(matches!(err, NexarError::InvalidConfig(_)));

    let t0: Arc<dyn Transport> = Arc::new(FakeTransport {
        kind: TransportKind::Quic,
        dials: Arc::new(AtomicUsize::new(0)),
        behavior: Behavior::ErrAfter(Duration::ZERO, || NexarError::ConnectionFailed {
            target: "q".into(),
            message: "down".into(),
        }),
    });
    let t1: Arc<dyn Transport> = Arc::new(FakeTransport {
        kind: TransportKind::TcpTls,
        dials: Arc::new(AtomicUsize::new(0)),
        behavior: Behavior::ErrAfter(Duration::ZERO, || NexarError::Timeout {
            stage: "tcp",
            timeout_ms: 10,
        }),
    });
    let t2: Arc<dyn Transport> = Arc::new(FakeTransport {
        kind: TransportKind::Http2Tunnel,
        dials: Arc::new(AtomicUsize::new(0)),
        behavior: Behavior::ErrAfter(Duration::ZERO, || NexarError::Closed),
    });
    let err = race_candidates(
        &[t0, t1, t2],
        target(),
        TransportProfile::Wan,
        Duration::from_millis(5),
        Duration::from_secs(1),
    )
    .await
    .err()
    .unwrap();
    assert!(matches!(err, NexarError::ConnectionFailed { .. }));

    let slow: Arc<dyn Transport> = Arc::new(FakeTransport {
        kind: TransportKind::Quic,
        dials: Arc::new(AtomicUsize::new(0)),
        behavior: Behavior::OkAfter(Duration::from_secs(5), Arc::new(AtomicBool::new(false))),
    });
    let timeout_err = race_candidates(
        &[slow],
        target(),
        TransportProfile::Wan,
        Duration::from_millis(5),
        Duration::from_millis(30),
    )
    .await
    .err()
    .unwrap();
    assert!(matches!(
        timeout_err,
        NexarError::Timeout {
            stage: "auto_dial",
            ..
        }
    ));

    // NexarError::Io ranks at priority 2 alongside ConnectionFailed/Transport, above Timeout.
    let io_t: Arc<dyn Transport> = Arc::new(FakeTransport {
        kind: TransportKind::Quic,
        dials: Arc::new(AtomicUsize::new(0)),
        behavior: Behavior::ErrAfter(Duration::ZERO, || {
            NexarError::Io(std::io::Error::new(
                std::io::ErrorKind::ConnectionRefused,
                "refused",
            ))
        }),
    });
    let timeout_t: Arc<dyn Transport> = Arc::new(FakeTransport {
        kind: TransportKind::TcpTls,
        dials: Arc::new(AtomicUsize::new(0)),
        behavior: Behavior::ErrAfter(Duration::ZERO, || NexarError::Timeout {
            stage: "tcp",
            timeout_ms: 10,
        }),
    });
    let err = race_candidates(
        &[io_t, timeout_t],
        target(),
        TransportProfile::Wan,
        Duration::from_millis(5),
        Duration::from_secs(1),
    )
    .await
    .err()
    .unwrap();
    assert!(matches!(err, NexarError::Io(_)));
}
