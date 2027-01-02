//! Unit tests for [`super::UpstreamFailover`], timeouts, and malformed-frame resilience.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use nexar_core::{
    BoxFuture, Capabilities, CodecFlags, CompressionFlags, Connection, ConnectionStats,
    FeatureFlags, NexarError, PROTOCOL_VERSION, PeerAddr, PeerClaims, PeerId, Priority, RecvStream,
    Result, SendStream, SessionId, TrafficClass, TransportKind,
};
use tokio::sync::mpsc;

use super::{
    GatewayBridge, UpstreamFailover, current_time_ms, read_envelope_from_stream,
    read_envelope_from_stream_timeout, recv_envelope_on_session, send_envelope_on_session,
};
use crate::dispatch::{DispatcherConfig, ProtocolId, SessionDispatcher};
use crate::relay::crypto::{MemoryKeyResolver, RelayIdentity, sign_envelope};
use crate::relay::envelope::{MAX_ENVELOPE_PAYLOAD_BYTES, RelayEnvelope, RelayHeader, RelayTarget};
use crate::relay::router::RelayRouter;
use crate::relay::router_types::RelayConfig;
use crate::relay::topic::{Topic, TopicFilter};
use crate::session::{Session, SessionConfig};

fn test_caps() -> Capabilities {
    Capabilities {
        protocol_min: 1,
        protocol_max: PROTOCOL_VERSION,
        feature_flags: FeatureFlags::DATAGRAMS,
        max_frame_bytes: 4 * 1024 * 1024,
        max_concurrent_streams: 64,
        max_datagram_bytes: 1200,
        traffic_class: TrafficClass::Control,
        transport_mask: u32::MAX,
        codec_mask: CodecFlags::RAW_BYTES,
        compression_mask: CompressionFlags::NONE,
    }
}

struct MockSend(mpsc::Sender<Bytes>);

impl SendStream for MockSend {
    fn write_chunk<'a>(&'a mut self, chunk: Bytes) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move { self.0.send(chunk).await.map_err(|_| NexarError::Closed) })
    }

    fn set_priority(&mut self, _priority: Priority) -> Result<()> {
        Ok(())
    }

    fn finish<'a>(&'a mut self) -> BoxFuture<'a, Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn reset(&mut self, _error_code: u32) -> Result<()> {
        Ok(())
    }

    fn stopped<'a>(&'a mut self) -> BoxFuture<'a, Result<Option<u32>>> {
        Box::pin(async { Ok(None) })
    }
}

struct MockRecv {
    rx: mpsc::Receiver<Bytes>,
    buf: Vec<u8>,
}

impl RecvStream for MockRecv {
    fn read_chunk<'a>(&'a mut self, max_len: usize) -> BoxFuture<'a, Result<Option<Bytes>>> {
        Box::pin(async move {
            if self.buf.is_empty() {
                match self.rx.recv().await {
                    Some(b) => self.buf.extend_from_slice(&b),
                    None => return Ok(None),
                }
            }
            let take = max_len.min(self.buf.len());
            let out = Bytes::copy_from_slice(&self.buf[..take]);
            self.buf.drain(..take);
            Ok(Some(out))
        })
    }

    fn stop(&mut self, _error_code: u32) -> Result<()> {
        Ok(())
    }
}

struct StalledRecv;

impl RecvStream for StalledRecv {
    fn read_chunk<'a>(&'a mut self, _max_len: usize) -> BoxFuture<'a, Result<Option<Bytes>>> {
        Box::pin(async {
            std::future::pending::<()>().await;
            Ok(None)
        })
    }

    fn stop(&mut self, _error_code: u32) -> Result<()> {
        Ok(())
    }
}

struct PipeConn {
    claims: PeerClaims,
    uni_tx: mpsc::Sender<Box<dyn RecvStream>>,
    uni_rx: tokio::sync::Mutex<mpsc::Receiver<Box<dyn RecvStream>>>,
    closed: bool,
}

impl PipeConn {
    fn pair(peer_a: PeerId, peer_b: PeerId) -> (Arc<Self>, Arc<Self>) {
        let (a_tx, a_rx) = mpsc::channel(64);
        let (b_tx, b_rx) = mpsc::channel(64);
        let a = Arc::new(Self {
            claims: PeerClaims::from_peer_id(peer_b),
            uni_tx: a_tx,
            uni_rx: tokio::sync::Mutex::new(b_rx),
            closed: false,
        });
        let b = Arc::new(Self {
            claims: PeerClaims::from_peer_id(peer_a),
            uni_tx: b_tx,
            uni_rx: tokio::sync::Mutex::new(a_rx),
            closed: false,
        });
        (a, b)
    }

    fn closed(peer: PeerId) -> Arc<Self> {
        let (tx, rx) = mpsc::channel(1);
        drop(tx);
        Arc::new(Self {
            claims: PeerClaims::from_peer_id(peer),
            uni_tx: mpsc::channel(1).0,
            uni_rx: tokio::sync::Mutex::new(rx),
            closed: true,
        })
    }
}

impl Connection for PipeConn {
    fn peer_claims(&self) -> &PeerClaims {
        &self.claims
    }
    fn transport_kind(&self) -> TransportKind {
        TransportKind::Sim
    }
    fn remote_addr(&self) -> PeerAddr {
        PeerAddr::Sim("remote".into())
    }
    fn local_addr(&self) -> PeerAddr {
        PeerAddr::Sim("local".into())
    }
    fn open_bi(&self, _p: Priority) -> BoxFuture<'_, Result<Box<dyn nexar_core::BiStream>>> {
        Box::pin(async { Err(NexarError::Closed) })
    }
    fn accept_bi(&self) -> BoxFuture<'_, Result<Box<dyn nexar_core::BiStream>>> {
        let closed = self.closed;
        Box::pin(async move {
            if !closed {
                std::future::pending::<()>().await;
            }
            Err(NexarError::Closed)
        })
    }
    fn open_uni(&self, _p: Priority) -> BoxFuture<'_, Result<Box<dyn SendStream>>> {
        Box::pin(async move {
            if self.closed {
                return Err(NexarError::Closed);
            }
            let (tx, rx) = mpsc::channel(8);
            self.uni_tx
                .send(Box::new(MockRecv {
                    rx,
                    buf: Vec::new(),
                }))
                .await
                .map_err(|_| NexarError::Closed)?;
            Ok(Box::new(MockSend(tx)) as Box<dyn SendStream>)
        })
    }
    fn accept_uni(&self) -> BoxFuture<'_, Result<Box<dyn RecvStream>>> {
        Box::pin(async move {
            self.uni_rx
                .lock()
                .await
                .recv()
                .await
                .ok_or(NexarError::Closed)
        })
    }
    fn max_datagram_size(&self) -> Option<usize> {
        None
    }
    fn send_datagram(&self, _payload: Bytes) -> Result<()> {
        Err(NexarError::Unsupported { feature: "dgram" })
    }
    fn recv_datagram(&self) -> BoxFuture<'_, Result<Bytes>> {
        let closed = self.closed;
        Box::pin(async move {
            if !closed {
                std::future::pending::<()>().await;
            }
            Err(NexarError::Closed)
        })
    }
    fn close(&self, _code: u32, _reason: &str) {}
    fn closed(&self) -> BoxFuture<'_, NexarError> {
        let closed = self.closed;
        Box::pin(async move {
            if !closed {
                std::future::pending::<()>().await;
            }
            NexarError::Closed
        })
    }
    fn stats(&self) -> ConnectionStats {
        ConnectionStats::default()
    }
}

fn make_session(conn: Arc<dyn Connection>, id: u128) -> Arc<Session> {
    let caps = test_caps();
    let neg = caps.negotiate(&caps).unwrap();
    Session::new_primary(SessionId(id), conn, neg, SessionConfig::default()).unwrap()
}

fn signed(origin: &RelayIdentity, topic: &str, payload: u8) -> RelayEnvelope {
    let now = current_time_ms();
    let hdr = RelayHeader::new(
        origin.peer_id(),
        RelayTarget::Topic(Topic::parse(topic).unwrap()),
        8,
        now,
        now + 60_000,
        Priority::CONTROL,
    )
    .unwrap();
    let mut env = RelayEnvelope::new_unsigned(hdr, Bytes::from(vec![payload]));
    sign_envelope(origin, &mut env).unwrap();
    env
}

#[tokio::test]
async fn stream_read_timeout_and_malformed_frame_does_not_drop_session() {
    let err = read_envelope_from_stream_timeout(Box::new(StalledRecv), Duration::from_millis(25))
        .await
        .unwrap_err();
    assert!(matches!(err, NexarError::Timeout { .. }));

    let p_a = PeerId::from_spki_sha256([1; 32]);
    let p_b = PeerId::from_spki_sha256([2; 32]);
    let (ca, cb) = PipeConn::pair(p_a, p_b);
    let sa = make_session(ca, 1);
    let sb = make_session(cb, 1);

    let origin = RelayIdentity::generate(p_a).unwrap();
    let resolver = Arc::new(MemoryKeyResolver::new());
    resolver.insert(p_a, origin.verifying_key());
    let router = Arc::new(RelayRouter::new(p_b, RelayConfig::default(), resolver).unwrap());
    let (_id, mut rx) = router.subscribe_local(TopicFilter::parse("ok/#").unwrap());
    let handle = GatewayBridge::spawn_peer_receiver(router, sb, p_a);

    // Send malformed frame on one stream, then a valid envelope on the next.
    let mut bad = sa
        .open_uni(TrafficClass::Control, Priority::CONTROL)
        .await
        .unwrap();
    bad.write_chunk(Bytes::from_static(&[0xDE, 0xAD, 0xBE, 0xEF]))
        .await
        .unwrap();
    bad.finish().await.unwrap();

    let env = signed(&origin, "ok/1", 7);
    send_envelope_on_session(&sa, &env).await.unwrap();
    let got = tokio::time::timeout(Duration::from_secs(2), rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(got.payload.as_ref(), &[7]);
    handle.abort();
}

#[tokio::test]
async fn upstream_failover_serializes_concurrent_callers_and_errors_when_all_down() {
    let p_orig = PeerId::from_spki_sha256([1; 32]);
    let gw1 = PeerId::from_spki_sha256([10; 32]);
    let gw2 = PeerId::from_spki_sha256([20; 32]);
    let origin = RelayIdentity::generate(p_orig).unwrap();

    // All gateways closed -> returns Err.
    let all_dead = UpstreamFailover::new(
        vec![
            (gw1, make_session(PipeConn::closed(gw1), 10)),
            (gw2, make_session(PipeConn::closed(gw2), 11)),
        ],
        8,
    )
    .unwrap();
    assert!(
        all_dead
            .send_with_failover(signed(&origin, "t/a", 1))
            .await
            .is_err()
    );

    // Dead primary + live backup with 8 concurrent callers.
    let (cli_live, srv_live) = PipeConn::pair(p_orig, gw2);
    let failover = Arc::new(
        UpstreamFailover::new(
            vec![
                (gw1, make_session(PipeConn::closed(gw1), 12)),
                (gw2, make_session(cli_live, 13)),
            ],
            16,
        )
        .unwrap(),
    );
    let srv_s = make_session(srv_live, 13);

    let mut handles = Vec::new();
    let mut expected = HashSet::new();
    for seq in 0..8u8 {
        let env = signed(&origin, "t/c", seq);
        expected.insert(env.header.id);
        let f = Arc::clone(&failover);
        handles.push(tokio::spawn(async move {
            f.send_with_failover(env).await.unwrap()
        }));
    }
    for h in handles {
        assert_eq!(h.await.unwrap(), gw2);
    }
    assert_eq!(failover.active_peer().unwrap(), gw2);

    let mut seen = HashSet::new();
    for _ in 0..8 {
        let got = tokio::time::timeout(Duration::from_secs(2), recv_envelope_on_session(&srv_s))
            .await
            .unwrap()
            .unwrap();
        seen.insert(got.header.id);
    }
    assert_eq!(seen, expected);
}

#[tokio::test]
async fn dispatcher_routes_uni_relay_envelope_end_to_end() {
    let p_a = PeerId::from_spki_sha256([1; 32]);
    let p_b = PeerId::from_spki_sha256([2; 32]);
    let (ca, cb) = PipeConn::pair(p_a, p_b);
    let sa = make_session(ca, 21);
    let sb = make_session(cb, 21);

    let cfg = DispatcherConfig {
        enable_uni: true,
        enable_ping: false,
        ..DispatcherConfig::default()
    };
    let dispatcher = SessionDispatcher::start(sb, cfg).unwrap();
    let mut relay_rx = dispatcher.register_uni(ProtocolId::RELAY, 4).unwrap();

    let origin = RelayIdentity::generate(p_a).unwrap();
    let env = signed(&origin, "dispatch/test", 42);
    send_envelope_on_session(&sa, &env).await.unwrap();

    let incoming = tokio::time::timeout(Duration::from_secs(2), relay_rx.recv())
        .await
        .unwrap()
        .unwrap();
    let got = read_envelope_from_stream(incoming.stream).await.unwrap();
    assert_eq!(got.header.id, env.header.id);
    assert_eq!(got.payload.as_ref(), &[42]);
    dispatcher.shutdown();
}

#[tokio::test]
async fn upstream_failover_drops_non_retryable_error_without_failover() {
    let p_orig = PeerId::from_spki_sha256([1; 32]);
    let gw1 = PeerId::from_spki_sha256([10; 32]);
    let gw2 = PeerId::from_spki_sha256([20; 32]);
    let origin = RelayIdentity::generate(p_orig).unwrap();

    let (cli1, srv1) = PipeConn::pair(p_orig, gw1);
    let (cli2, srv2) = PipeConn::pair(p_orig, gw2);
    let failover = UpstreamFailover::new(
        vec![(gw1, make_session(cli1, 31)), (gw2, make_session(cli2, 32))],
        8,
    )
    .unwrap();
    let srv1_s = make_session(srv1, 31);
    let srv2_s = make_session(srv2, 32);

    let now = current_time_ms();
    let hdr = RelayHeader::new(
        origin.peer_id(),
        RelayTarget::Topic(Topic::parse("big/err").unwrap()),
        8,
        now,
        now + 60_000,
        Priority::CONTROL,
    )
    .unwrap();
    let bad =
        RelayEnvelope::new_unsigned(hdr, Bytes::from(vec![0u8; MAX_ENVELOPE_PAYLOAD_BYTES + 1]));
    let err = failover.send_with_failover(bad).await.unwrap_err();
    assert!(matches!(err, NexarError::FrameTooLarge { .. }));
    assert_eq!(failover.active_peer().unwrap(), gw1);
    assert_eq!(failover.inflight_len(), 0);

    let good = signed(&origin, "ok/after", 9);
    assert_eq!(
        failover.send_with_failover(good.clone()).await.unwrap(),
        gw1
    );
    let got = tokio::time::timeout(Duration::from_secs(2), recv_envelope_on_session(&srv1_s))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(got.header.id, good.header.id);
    assert!(
        tokio::time::timeout(Duration::from_millis(50), recv_envelope_on_session(&srv2_s))
            .await
            .is_err()
    );
}
