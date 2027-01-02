//! Clock-skew, certificate expiry, replay/tamper, and seen-cache poison tests.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::{Bytes, BytesMut};
use common::{
    TEST_TIMEOUT, TlsCluster, dial_primary, loopback_zero, socket_addr, target_for, test_caps,
    unlimited_admission,
};
use nexar::core::{
    BiStream, BindAddr, BoxFuture, CompressionFlags, DialTarget, NexarError, PeerId, Priority,
    RecvStream, Result, SplitBiStream, Transport, TransportProfile,
};
use nexar::session::{
    ChunkBitmap, ChunkSink, DropReason, EnvelopeId, MemoryKeyResolver, MerkleTree, RelayConfig,
    RelayEnvelope, RelayHeader, RelayIdentity, RelayRouter, RelayTarget, SeenCache, SessionConfig,
    SessionHub, SessionHubConfig, SliceChunkSource, StreamConfig, Topic, TopicFilter, VecChunkSink,
    VerifiedReceiver, VerifiedSender, open_e2ee_envelope, seal_e2ee_envelope, sign_envelope,
};
use nexar_sim::SimNetwork;

#[tokio::test]
async fn clock_skew_expiry_and_seen_cache_monotonicity() {
    let local_peer = PeerId::from_spki_sha256([0x01; 32]);
    let origin = RelayIdentity::generate(PeerId::from_spki_sha256([0x02; 32])).unwrap();
    let resolver = Arc::new(MemoryKeyResolver::new());
    resolver.insert(origin.peer_id(), origin.verifying_key());
    let router = RelayRouter::new(local_peer, RelayConfig::default(), resolver).unwrap();
    let _sub = router.subscribe_local(TopicFilter::parse("clock/#").unwrap());
    let mk_env = |created: u64, expires: u64| {
        let mut env = RelayEnvelope {
            header: RelayHeader::new(
                origin.peer_id(),
                RelayTarget::Topic(Topic::parse("clock/tick").unwrap()),
                4,
                created,
                expires,
                Priority::NORMAL,
            )
            .unwrap(),
            e2ee: None,
            payload: Bytes::from_static(b"t"),
            origin_sig: [0u8; 64],
        };
        sign_envelope(&origin, &mut env).unwrap();
        env
    };
    assert_eq!(
        router
            .route_envelope(None, mk_env(100, 200), 201)
            .dropped_reason,
        Some(DropReason::Expired)
    );
    let fut = router.route_envelope(None, mk_env(50_000, 60_000), 1_000);
    assert_eq!(fut.dropped_reason, None);
    assert_eq!(fut.delivered_local, 1);

    let mut cache = SeenCache::new(4, 500).unwrap();
    let id1 = EnvelopeId::from_bytes([1u8; 16]);
    assert!(cache.check_and_insert(id1, 1_000));
    assert!(!cache.check_and_insert(id1, 500));
    assert!(cache.contains(&id1, 500));
    assert!(cache.check_and_insert(id1, 1_500));
    assert!(cache.contains(&id1, 1_550));
    let id2 = EnvelopeId::from_bytes([2u8; 16]);
    assert!(cache.check_and_insert_now(id2));
    assert!(cache.contains_now(&id2));
    assert!(!cache.check_and_insert_now(id2));

    let cluster = TlsCluster::new("adv-exp-ca");
    let expired = cluster.issue_client(
        "expired.nexar.local",
        cluster.now - 7200,
        cluster.now - 3600,
    );
    let caps = test_caps(u32::MAX);
    for use_quic in [false, true] {
        let ep = if use_quic {
            cluster
                .quic_server()
                .bind(
                    BindAddr::Socket(loopback_zero()),
                    TransportProfile::default(),
                )
                .await
                .unwrap()
        } else {
            cluster
                .tcp_server()
                .bind(
                    BindAddr::Socket(loopback_zero()),
                    TransportProfile::default(),
                )
                .await
                .unwrap()
        };
        let target = target_for(socket_addr(&ep.local_addr()));
        let mut hub_cfg = SessionHubConfig::new(caps);
        hub_cfg.admission = unlimited_admission();
        let hub = SessionHub::start(ep, hub_cfg).unwrap();
        let res = tokio::time::timeout(Duration::from_secs(3), async {
            if use_quic {
                dial_primary(
                    &cluster.quic_client(Arc::clone(&expired.identity)),
                    target,
                    9,
                    &caps,
                    SessionConfig::fleet(),
                )
                .await
            } else {
                dial_primary(
                    &cluster.tcp_client(Arc::clone(&expired.identity)),
                    target,
                    9,
                    &caps,
                    SessionConfig::fleet(),
                )
                .await
            }
        })
        .await
        .expect("expired cert dial timed out");
        let err = res.expect_err("expired cert must fail handshake");
        assert!(
            err.is_auth_error()
                || matches!(
                    err,
                    NexarError::AuthFailed(_)
                        | NexarError::Tls(_)
                        | NexarError::PeerDisconnected { .. }
                ),
            "unexpected expired cert error (quic={use_quic}): {err:?}"
        );
        hub.drain(Duration::from_secs(1)).await;
    }
}

struct FlipChunkRecv {
    inner: Box<dyn RecvStream>,
    buf: BytesMut,
    flipped: Arc<std::sync::atomic::AtomicBool>,
}

impl FlipChunkRecv {
    fn maybe_flip_chunk(&mut self) {
        if self.flipped.load(std::sync::atomic::Ordering::SeqCst) {
            return;
        }
        // Scan for the StreamFrame::Chunk prefix (NXVS, version 1, kind 3).
        let mut cur = 0usize;
        while cur + 10 <= self.buf.len() {
            if &self.buf[cur..cur + 4] == b"NXVS" && self.buf[cur + 4] == 1 {
                let kind = self.buf[cur + 5];
                let body =
                    u32::from_le_bytes(self.buf[cur + 6..cur + 10].try_into().unwrap()) as usize;
                let end = cur + 10 + body;
                if self.buf.len() < end {
                    break;
                }
                if kind == 3 && body > 14 {
                    let plen = self.buf[cur + 23] as usize;
                    let dstart = cur + 24 + plen * 33 + 4;
                    if dstart < end {
                        self.buf[dstart] ^= 0x01;
                        self.flipped
                            .store(true, std::sync::atomic::Ordering::SeqCst);
                        break;
                    }
                }
                cur = end;
            } else {
                cur += 1;
            }
        }
    }
}

impl RecvStream for FlipChunkRecv {
    fn read_chunk<'a>(&'a mut self, max_len: usize) -> BoxFuture<'a, Result<Option<Bytes>>> {
        Box::pin(async move {
            if max_len == 0 {
                return Ok(Some(Bytes::new()));
            }
            loop {
                if !self.buf.is_empty() {
                    self.maybe_flip_chunk();
                    let n = max_len.min(self.buf.len());
                    return Ok(Some(self.buf.split_to(n).freeze()));
                }
                match self.inner.read_chunk(256 * 1024).await? {
                    Some(chunk) => {
                        self.buf.extend_from_slice(&chunk);
                    }
                    None => return Ok(None),
                }
            }
        })
    }

    fn stop(&mut self, code: u32) -> Result<()> {
        self.inner.stop(code)
    }
}

struct CountedSink(VecChunkSink, Arc<Mutex<usize>>);
impl ChunkSink for CountedSink {
    fn write_chunk<'a>(&'a mut self, idx: u64, data: &'a [u8]) -> BoxFuture<'a, Result<()>> {
        *self.1.lock().unwrap() += 1;
        self.0.write_chunk(idx, data)
    }
    fn flush<'a>(&'a mut self) -> BoxFuture<'a, Result<()>> {
        self.0.flush()
    }
}

#[tokio::test]
async fn replay_tamper_and_seen_cache_poison_resistance() {
    let net = SimNetwork::new(0xAD00_0004);
    let ep = net
        .transport("s")
        .bind(BindAddr::Sim("flip".into()), TransportProfile::default())
        .await
        .unwrap();
    let cli_t = net.transport("c");
    let (sc, cc) = tokio::join!(
        ep.accept(),
        cli_t.dial(DialTarget::Sim("flip".into()), TransportProfile::default())
    );
    let sc = sc.unwrap();
    let cc = cc.unwrap();
    let (sb, cb) = tokio::join!(sc.accept_bi(), cc.open_bi(Priority::BULK));
    let payload = Bytes::from(vec![0x42u8; 4096]);
    let mut build_src = SliceChunkSource::new(payload.clone());
    let tree = MerkleTree::build_from_source(&mut build_src).await.unwrap();
    let root = tree.root();
    let cfg = StreamConfig::default();
    let send_data = payload.clone();
    let sender = tokio::spawn(async move {
        let mut src = SliceChunkSource::new(send_data);
        VerifiedSender::serve_transfer(sb.unwrap(), &tree, &mut src, CompressionFlags::NONE, &cfg)
            .await
    });
    let (cs, cr) = cb.unwrap().split();
    let flipped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let wrapped: Box<dyn BiStream> = Box::new(SplitBiStream::new(
        cs,
        Box::new(FlipChunkRecv {
            inner: cr,
            buf: BytesMut::new(),
            flipped: Arc::clone(&flipped),
        }),
    ));
    let writes = Arc::new(Mutex::new(0usize));
    let mut bitmap = ChunkBitmap::new(payload.len() as u64).unwrap();
    let mut sink = CountedSink(
        VecChunkSink::new(payload.len() as u64).unwrap(),
        Arc::clone(&writes),
    );
    let res = tokio::time::timeout(
        TEST_TIMEOUT,
        VerifiedReceiver::receive_transfer(
            wrapped,
            root,
            payload.len() as u64,
            &mut bitmap,
            &mut sink,
            CompressionFlags::NONE,
            &cfg,
        ),
    )
    .await
    .unwrap();
    assert!(flipped.load(std::sync::atomic::Ordering::SeqCst));
    assert!(matches!(res, Err(NexarError::IntegrityMismatch { .. })));
    assert_eq!(*writes.lock().unwrap(), 0);
    assert!(sender.await.unwrap().is_err());

    let origin = RelayIdentity::generate(PeerId::from_spki_sha256([0xAA; 32])).unwrap();
    let recipient = RelayIdentity::generate(PeerId::from_spki_sha256([0xBB; 32])).unwrap();
    let resolver = Arc::new(MemoryKeyResolver::new());
    resolver.insert(origin.peer_id(), origin.verifying_key());
    let router = RelayRouter::new(
        recipient.peer_id(),
        RelayConfig::default(),
        resolver.clone(),
    )
    .unwrap();
    let _inbox = router.register_local_peer_inbox(8);
    let header = RelayHeader::new(
        origin.peer_id(),
        RelayTarget::Peer(recipient.peer_id()),
        8,
        10,
        100_000,
        Priority::NORMAL,
    )
    .unwrap();
    let genuine = seal_e2ee_envelope(
        &origin,
        &recipient.encryption_public_key().unwrap(),
        header,
        b"secret-payload",
    )
    .unwrap();
    let mut forged = genuine.clone();
    forged.origin_sig[0] ^= 0x01;
    assert_eq!(
        router.route_envelope(None, forged, 20).dropped_reason,
        Some(DropReason::InvalidSignature)
    );
    assert_eq!(router.stats().dropped_invalid_sig, 1);
    let accepted = router.route_envelope(None, genuine.clone(), 20);
    assert_eq!(accepted.dropped_reason, None);
    assert_eq!(accepted.delivered_local, 1);
    assert_eq!(
        router
            .route_envelope(None, genuine.clone(), 20)
            .dropped_reason,
        Some(DropReason::Duplicate)
    );

    let mut forwarded = genuine.clone();
    forwarded.header.ttl -= 1;
    forwarded
        .header
        .visited_hops
        .push(PeerId::from_spki_sha256([0xCC; 32]));
    assert_eq!(
        open_e2ee_envelope(&recipient, &forwarded, resolver.as_ref())
            .unwrap()
            .as_ref(),
        b"secret-payload"
    );
    let mut bad_nonce = genuine.clone();
    bad_nonce.e2ee.as_mut().unwrap().nonce[0] ^= 0x01;
    assert!(open_e2ee_envelope(&recipient, &bad_nonce, resolver.as_ref()).is_err());
    let mut bad_pk = genuine.clone();
    bad_pk.e2ee.as_mut().unwrap().ephemeral_pubkey[0] ^= 0x01;
    assert!(open_e2ee_envelope(&recipient, &bad_pk, resolver.as_ref()).is_err());
    let mut bad_aad = genuine;
    bad_aad.header.expires_at_ms += 1;
    assert!(open_e2ee_envelope(&recipient, &bad_aad, resolver.as_ref()).is_err());
}
