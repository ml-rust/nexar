//! Edge-case integration tests for `nexar-transport::auto` (`AutoTransport` and `AutoEndpoint`).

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
use nexar_transport::auto::race::race_candidates_staggered;
use nexar_transport::{AutoTransport, AutoTransportConfig};
use tokio::sync::{Barrier, Notify};

fn target() -> DialTarget {
    DialTarget::Socket {
        addr: SocketAddr::from((Ipv4Addr::LOCALHOST, 4433)),
        server_name: "edge.nexar.local".into(),
    }
}

struct CountingConn {
    kind: TransportKind,
    closes: Arc<AtomicUsize>,
    claims: PeerClaims,
    addr: PeerAddr,
}

impl CountingConn {
    fn new(kind: TransportKind, closes: Arc<AtomicUsize>) -> Arc<Self> {
        Arc::new(Self {
            kind,
            closes,
            claims: PeerClaims::from_peer_id(PeerId::from_spki_sha256([9u8; 32])),
            addr: PeerAddr::Socket(SocketAddr::from((Ipv4Addr::LOCALHOST, 4433))),
        })
    }
}

impl Connection for CountingConn {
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
        self.closes.fetch_add(1, Ordering::SeqCst);
    }
    fn closed(&self) -> BoxFuture<'_, NexarError> {
        Box::pin(async { NexarError::Closed })
    }
}

struct SwitchableTransport {
    kind: TransportKind,
    hang: Arc<AtomicBool>,
    dials: Arc<AtomicUsize>,
    delay: Duration,
}

impl SwitchableTransport {
    fn new(
        kind: TransportKind,
        hang: Arc<AtomicBool>,
        delay: Duration,
    ) -> (Arc<Self>, Arc<AtomicUsize>) {
        let dials = Arc::new(AtomicUsize::new(0));
        let t = Arc::new(Self {
            kind,
            hang,
            dials: Arc::clone(&dials),
            delay,
        });
        (t, dials)
    }
}

impl Transport for SwitchableTransport {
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
        let hang = self.hang.load(Ordering::Acquire);
        let delay = self.delay;
        Box::pin(async move {
            if hang {
                std::future::pending::<()>().await;
            }
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            Ok(CountingConn::new(kind, Arc::new(AtomicUsize::new(0))) as Arc<dyn Connection>)
        })
    }
}

struct BarrierTransport {
    kind: TransportKind,
    barrier: Arc<Barrier>,
    created: Arc<AtomicUsize>,
    closes: Arc<AtomicUsize>,
}

impl Transport for BarrierTransport {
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
        let kind = self.kind;
        let barrier = Arc::clone(&self.barrier);
        let created = Arc::clone(&self.created);
        let closes = Arc::clone(&self.closes);
        Box::pin(async move {
            barrier.wait().await;
            let conn = CountingConn::new(kind, closes);
            created.fetch_add(1, Ordering::SeqCst);
            Ok(conn as Arc<dyn Connection>)
        })
    }
}

struct ErrorThenCloseEndpoint {
    kind: TransportKind,
    addr: SocketAddr,
    remaining_errors: AtomicUsize,
    closed: AtomicBool,
    notify: Notify,
}

impl Endpoint for ErrorThenCloseEndpoint {
    fn transport_kind(&self) -> TransportKind {
        self.kind
    }
    fn local_addr(&self) -> PeerAddr {
        PeerAddr::Socket(self.addr)
    }
    fn accept(&self) -> BoxFuture<'_, Result<Arc<dyn Connection>>> {
        Box::pin(async move {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.closed.load(Ordering::Acquire) {
                return Err(NexarError::Closed);
            }
            let prev = self.remaining_errors.load(Ordering::Acquire);
            if prev > 0 {
                self.remaining_errors.store(prev - 1, Ordering::Release);
                return Err(NexarError::transport("transient accept failure"));
            }
            self.closed.store(true, Ordering::Release);
            Err(NexarError::Closed)
        })
    }
    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }
}

struct OneShotHealthyEndpoint {
    kind: TransportKind,
    addr: SocketAddr,
    sent: AtomicBool,
    closed: AtomicBool,
    notify: Notify,
}

impl Endpoint for OneShotHealthyEndpoint {
    fn transport_kind(&self) -> TransportKind {
        self.kind
    }
    fn local_addr(&self) -> PeerAddr {
        PeerAddr::Socket(self.addr)
    }
    fn accept(&self) -> BoxFuture<'_, Result<Arc<dyn Connection>>> {
        Box::pin(async move {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.closed.load(Ordering::Acquire) {
                return Err(NexarError::Closed);
            }
            if !self.sent.swap(true, Ordering::AcqRel) {
                tokio::time::sleep(Duration::from_millis(30)).await;
                return Ok(CountingConn::new(self.kind, Arc::new(AtomicUsize::new(0)))
                    as Arc<dyn Connection>);
            }
            notified.await;
            Err(NexarError::Closed)
        })
    }
    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }
}

struct MockBindTransport {
    kind: TransportKind,
    healthy: bool,
}

impl Transport for MockBindTransport {
    fn kind(&self) -> TransportKind {
        self.kind
    }
    fn bind<'a>(
        &'a self,
        addr: BindAddr,
        _profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Box<dyn Endpoint>>> {
        let kind = self.kind;
        let healthy = self.healthy;
        Box::pin(async move {
            let BindAddr::Socket(sock) = addr else {
                return Err(NexarError::Closed);
            };
            let local = SocketAddr::new(sock.ip(), 45000);
            if healthy {
                Ok(Box::new(OneShotHealthyEndpoint {
                    kind,
                    addr: local,
                    sent: AtomicBool::new(false),
                    closed: AtomicBool::new(false),
                    notify: Notify::new(),
                }) as Box<dyn Endpoint>)
            } else {
                Ok(Box::new(ErrorThenCloseEndpoint {
                    kind,
                    addr: local,
                    remaining_errors: AtomicUsize::new(3),
                    closed: AtomicBool::new(false),
                    notify: Notify::new(),
                }) as Box<dyn Endpoint>)
            }
        })
    }
    fn dial<'a>(
        &'a self,
        _target: DialTarget,
        _profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Arc<dyn Connection>>> {
        Box::pin(async { Err(NexarError::Closed) })
    }
}

#[tokio::test]
async fn cached_blackholed_primary_fails_over_within_fallback_delay() {
    let hang_q = Arc::new(AtomicBool::new(false));
    let hang_t = Arc::new(AtomicBool::new(false));
    let (quic, q_dials) =
        SwitchableTransport::new(TransportKind::Quic, Arc::clone(&hang_q), Duration::ZERO);
    let (tcp, t_dials) = SwitchableTransport::new(TransportKind::TcpTls, hang_t, Duration::ZERO);

    let cfg = AutoTransportConfig::default()
        .with_fallback_delay(Duration::from_millis(50))
        .with_dial_timeout(Duration::from_secs(5));
    let auto = AutoTransport::from_transports(vec![quic, tcp], cfg).unwrap();
    let target = target();

    // First dial caches QUIC.
    let c1 = auto
        .dial(target.clone(), TransportProfile::Wan)
        .await
        .unwrap();
    assert_eq!(c1.transport_kind(), TransportKind::Quic);
    assert_eq!(auto.cached_transport(&target), Some(TransportKind::Quic));

    // Blackhole QUIC and dial again: must fail over after ~fallback_delay, not dial_timeout.
    hang_q.store(true, Ordering::Release);
    let start = Instant::now();
    let c2 = auto
        .dial(target.clone(), TransportProfile::Wan)
        .await
        .unwrap();
    let elapsed = start.elapsed();
    assert_eq!(c2.transport_kind(), TransportKind::TcpTls);
    assert!(
        elapsed < Duration::from_millis(250),
        "blackholed cached primary took {elapsed:?}, expected < 250ms"
    );
    assert_eq!(auto.cached_transport(&target), Some(TransportKind::TcpTls));
    assert_eq!(q_dials.load(Ordering::SeqCst), 2);
    assert_eq!(t_dials.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn dial_timeout_max_does_not_panic() {
    let hang = Arc::new(AtomicBool::new(false));
    let (quic, _) = SwitchableTransport::new(TransportKind::Quic, hang, Duration::ZERO);
    let cfg = AutoTransportConfig::default().with_dial_timeout(Duration::MAX);
    let auto = AutoTransport::from_transports(vec![quic], cfg).unwrap();
    let conn = auto.dial(target(), TransportProfile::Wan).await.unwrap();
    assert_eq!(conn.transport_kind(), TransportKind::Quic);
}

#[tokio::test]
async fn reprobe_with_stalled_primary_and_cached_reaches_tier_three() {
    let hang_q = Arc::new(AtomicBool::new(true));
    let hang_t = Arc::new(AtomicBool::new(false));
    let hang_h = Arc::new(AtomicBool::new(false));
    let (quic, _) = SwitchableTransport::new(TransportKind::Quic, hang_q, Duration::ZERO);
    let (tcp, _) =
        SwitchableTransport::new(TransportKind::TcpTls, Arc::clone(&hang_t), Duration::ZERO);
    let (h2, _) = SwitchableTransport::new(TransportKind::Http2Tunnel, hang_h, Duration::ZERO);

    let cfg = AutoTransportConfig::default()
        .with_fallback_delay(Duration::from_millis(40))
        .with_reprobe_interval(Duration::from_millis(30))
        .with_reprobe_grace(Duration::from_millis(20))
        .with_dial_timeout(Duration::from_secs(2));
    let auto = AutoTransport::from_transports(vec![quic, tcp, h2], cfg).unwrap();
    let target = target();

    // First dial caches TcpTls (tier 1) while Quic (tier 0) hangs.
    let c1 = auto
        .dial(target.clone(), TransportProfile::Wan)
        .await
        .unwrap();
    assert_eq!(c1.transport_kind(), TransportKind::TcpTls);
    assert_eq!(auto.cached_transport(&target), Some(TransportKind::TcpTls));

    // Stall TcpTls too and wait past reprobe_interval.
    hang_t.store(true, Ordering::Release);
    tokio::time::sleep(Duration::from_millis(45)).await;

    let start = Instant::now();
    let c2 = auto
        .dial(target.clone(), TransportProfile::Wan)
        .await
        .unwrap();
    let elapsed = start.elapsed();
    assert_eq!(c2.transport_kind(), TransportKind::Http2Tunnel);
    assert!(
        elapsed < Duration::from_millis(400),
        "tier-3 reprobe fallback took {elapsed:?}, expected < 400ms"
    );
    assert_eq!(
        auto.cached_transport(&target),
        Some(TransportKind::Http2Tunnel)
    );
}

#[tokio::test]
async fn auto_endpoint_accepts_from_healthy_child_when_sibling_errors_and_closes() {
    let bad: Arc<dyn Transport> = Arc::new(MockBindTransport {
        kind: TransportKind::Quic,
        healthy: false,
    });
    let good: Arc<dyn Transport> = Arc::new(MockBindTransport {
        kind: TransportKind::TcpTls,
        healthy: true,
    });
    let auto =
        AutoTransport::from_transports(vec![bad, good], AutoTransportConfig::default()).unwrap();
    let ep = auto
        .bind(
            BindAddr::Socket(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))),
            TransportProfile::Wan,
        )
        .await
        .unwrap();

    let mut seen_errors = 0usize;
    let healthy_conn = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            match ep.accept().await {
                Ok(conn) => break conn,
                Err(_) => seen_errors += 1,
            }
        }
    })
    .await
    .expect("healthy child connection must be accepted");
    assert_eq!(healthy_conn.transport_kind(), TransportKind::TcpTls);
    assert_eq!(seen_errors, 3);
    ep.close();
}

#[tokio::test]
async fn concurrent_race_closes_losing_ready_connection() {
    for _ in 0..20 {
        let barrier = Arc::new(Barrier::new(2));
        let created0 = Arc::new(AtomicUsize::new(0));
        let created1 = Arc::new(AtomicUsize::new(0));
        let c0 = Arc::new(AtomicUsize::new(0));
        let c1 = Arc::new(AtomicUsize::new(0));
        let t0: Arc<dyn Transport> = Arc::new(BarrierTransport {
            kind: TransportKind::Quic,
            barrier: Arc::clone(&barrier),
            created: Arc::clone(&created0),
            closes: Arc::clone(&c0),
        });
        let t1: Arc<dyn Transport> = Arc::new(BarrierTransport {
            kind: TransportKind::TcpTls,
            barrier,
            created: Arc::clone(&created1),
            closes: Arc::clone(&c1),
        });
        let plan = [(t0, Duration::ZERO), (t1, Duration::ZERO)];
        let (winner, _conn) = race_candidates_staggered(
            &plan,
            target(),
            TransportProfile::Wan,
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        // Allow losing task to observe `done` if it completed after `finish_and_drain`.
        tokio::task::yield_now().await;
        tokio::time::sleep(Duration::from_millis(1)).await;
        let (win_closes, lose_created, lose_closes) = match winner {
            TransportKind::Quic => (
                c0.load(Ordering::SeqCst),
                created1.load(Ordering::SeqCst),
                c1.load(Ordering::SeqCst),
            ),
            _ => (
                c1.load(Ordering::SeqCst),
                created0.load(Ordering::SeqCst),
                c0.load(Ordering::SeqCst),
            ),
        };
        assert_eq!(win_closes, 0, "winning connection must not be closed");
        assert_eq!(
            lose_closes, lose_created,
            "every losing connection constructed must be closed"
        );
    }
}
