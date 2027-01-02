//! Integration tests for verified, resumable, compressed, and rate-paced streaming.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::{Bytes, BytesMut};
use nexar_core::{
    BiStream, BindAddr, BoxFuture, CompressionFlags, DialTarget, NexarError, Priority, RecvStream,
    Result, SplitBiStream, Transport, TransportProfile,
};
use nexar_session::{
    ChunkBitmap, ChunkSink, CompressionAlg, CountingSink, MerkleTree, SliceChunkSource,
    StreamConfig, VERIFIED_CHUNK_BYTES, VecChunkSink, VerifiedReceiver, VerifiedSender,
};
use nexar_sim::SimNetwork;

const ALL_MASK: u16 = CompressionFlags::NONE | CompressionFlags::LZ4 | CompressionFlags::ZSTD;
const TEST_TIMEOUT: Duration = Duration::from_secs(60);

async fn open_sim_bi_pair(seed: u64) -> (Box<dyn BiStream>, Box<dyn BiStream>) {
    let net = SimNetwork::new(seed);
    let srv_t = net.transport("srv");
    let cli_t = net.transport("cli");
    let ep = srv_t
        .bind(BindAddr::Sim("vs-ep".into()), TransportProfile::Datacenter)
        .await
        .unwrap();
    let (srv_conn, cli_conn) = tokio::join!(
        ep.accept(),
        cli_t.dial(
            DialTarget::Sim("vs-ep".into()),
            TransportProfile::Datacenter
        )
    );
    let cli_conn = cli_conn.unwrap();
    let srv_conn = srv_conn.unwrap();
    let (cb, sb) = tokio::join!(cli_conn.open_bi(Priority::BULK), srv_conn.accept_bi());
    (cb.unwrap(), sb.unwrap())
}

struct TrackingSink {
    inner: VecChunkSink,
    written: Arc<Mutex<HashSet<u64>>>,
    fail_after: Option<usize>,
    writes: usize,
}

impl TrackingSink {
    fn new(total_bytes: u64, written: Arc<Mutex<HashSet<u64>>>) -> Self {
        Self {
            inner: VecChunkSink::new(total_bytes).unwrap(),
            written,
            fail_after: None,
            writes: 0,
        }
    }

    fn with_cut(mut self, after: usize) -> Self {
        self.fail_after = Some(after);
        self
    }
}

impl ChunkSink for TrackingSink {
    fn write_chunk<'a>(&'a mut self, idx: u64, data: &'a [u8]) -> BoxFuture<'a, Result<()>> {
        if self.fail_after == Some(self.writes) {
            return Box::pin(async { Err(NexarError::Closed) });
        }
        self.writes += 1;
        assert!(
            self.written.lock().unwrap().insert(idx),
            "duplicate chunk {idx}"
        );
        self.inner.write_chunk(idx, data)
    }

    fn flush<'a>(&'a mut self) -> BoxFuture<'a, Result<()>> {
        self.inner.flush()
    }
}

#[derive(Clone, Copy)]
enum CorruptMode {
    PayloadBit,
    ProofBit,
    TotalBytes,
    InflateRawLen,
}

struct CorruptRecv {
    inner: Box<dyn RecvStream>,
    buf: BytesMut,
    target: u64,
    mode: CorruptMode,
    done: bool,
}

impl CorruptRecv {
    fn tamper(&mut self) {
        if self.done {
            return;
        }
        let mut cur = 0usize;
        while self.buf.len().saturating_sub(cur) >= 10 && &self.buf[cur..cur + 4] == b"NXVS" {
            let kind = self.buf[cur + 5];
            let body = u32::from_le_bytes(self.buf[cur + 6..cur + 10].try_into().unwrap()) as usize;
            let end = cur + 10 + body;
            if self.buf.len() < end {
                break;
            }
            if kind == 2 && matches!(self.mode, CorruptMode::TotalBytes) {
                self.buf[cur + 10 + 32] ^= 0x01;
                self.done = true;
                return;
            }
            if kind == 3 {
                let idx = u64::from_le_bytes(self.buf[cur + 10..cur + 18].try_into().unwrap());
                if idx == self.target {
                    let plen = self.buf[cur + 23] as usize;
                    let pstart = cur + 24;
                    let dstart = pstart + plen * 33 + 4;
                    match self.mode {
                        CorruptMode::PayloadBit if dstart < end => self.buf[dstart] ^= 0x01,
                        CorruptMode::ProofBit if plen > 0 => self.buf[pstart + 1] ^= 0x01,
                        CorruptMode::InflateRawLen => {
                            let bad = ((VERIFIED_CHUNK_BYTES + 1) as u32).to_le_bytes();
                            self.buf[cur + 19..cur + 23].copy_from_slice(&bad);
                        }
                        _ => {}
                    }
                    self.done = true;
                    return;
                }
            }
            cur = end;
        }
    }
}

impl RecvStream for CorruptRecv {
    fn read_chunk<'a>(&'a mut self, max_len: usize) -> BoxFuture<'a, Result<Option<Bytes>>> {
        Box::pin(async move {
            if max_len == 0 {
                return Ok(Some(Bytes::new()));
            }
            if self.buf.is_empty() {
                match self.inner.read_chunk(256 * 1024).await? {
                    Some(b) => {
                        self.buf.extend_from_slice(&b);
                        self.tamper();
                    }
                    None => return Ok(None),
                }
            }
            Ok(Some(
                self.buf.split_to(max_len.min(self.buf.len())).freeze(),
            ))
        })
    }

    fn stop(&mut self, error_code: u32) -> Result<()> {
        self.inner.stop(error_code)
    }
}

fn pseudo_random(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect()
}

fn spawn_sender(
    srv_bi: Box<dyn BiStream>,
    tree: MerkleTree,
    src_bytes: Bytes,
    mask: u16,
    cfg: StreamConfig,
) -> tokio::task::JoinHandle<Result<nexar_session::TransferReport>> {
    tokio::spawn(async move {
        let mut src = SliceChunkSource::new(src_bytes);
        VerifiedSender::serve_transfer(srv_bi, &tree, &mut src, mask, &cfg).await
    })
}

#[tokio::test]
async fn integrity_rejects_one_bit_corruption_and_never_writes_corrupt_chunk() {
    let total_len = VERIFIED_CHUNK_BYTES * 4 + 321;
    let payload = Bytes::from(pseudo_random(total_len, 0xCAFE_BABE_1234_5678));
    let mut tsrc = SliceChunkSource::new(payload.clone());
    let tree = MerkleTree::build_from_source(&mut tsrc).await.unwrap();
    let cfg = StreamConfig::default();

    let cases = [
        (0u64, CorruptMode::PayloadBit, Some(0)),
        (2u64, CorruptMode::PayloadBit, Some(2)),
        (4u64, CorruptMode::PayloadBit, Some(4)),
        (1u64, CorruptMode::ProofBit, Some(1)),
        (0u64, CorruptMode::TotalBytes, Some(0)),
        (0u64, CorruptMode::InflateRawLen, None),
    ];

    for (i, (target, mode, expected_idx)) in cases.into_iter().enumerate() {
        let (cli_bi, srv_bi) = open_sim_bi_pair(100 + i as u64).await;
        let (s, r) = cli_bi.split();
        let cli_bi = Box::new(SplitBiStream::new(
            s,
            Box::new(CorruptRecv {
                inner: r,
                buf: BytesMut::new(),
                target,
                mode,
                done: false,
            }),
        ));
        let written = Arc::new(Mutex::new(HashSet::new()));
        let mut sink = TrackingSink::new(total_len as u64, Arc::clone(&written));
        let mut bm = ChunkBitmap::new(total_len as u64).unwrap();
        let srv = spawn_sender(srv_bi, tree.clone(), payload.clone(), ALL_MASK, cfg);

        let res = tokio::time::timeout(
            TEST_TIMEOUT,
            VerifiedReceiver::receive_transfer(
                cli_bi,
                tree.root(),
                total_len as u64,
                &mut bm,
                &mut sink,
                ALL_MASK,
                &cfg,
            ),
        )
        .await
        .unwrap();
        let _ = srv.await;

        match expected_idx {
            Some(idx) => {
                assert!(matches!(
                    res,
                    Err(NexarError::IntegrityMismatch { chunk_index }) if chunk_index == idx
                ));
                assert!(!written.lock().unwrap().contains(&idx));
                assert!(!bm.is_set(idx));
            }
            None => {
                assert!(matches!(res, Err(NexarError::DecodeFailed(_))));
                assert!(written.lock().unwrap().is_empty());
            }
        }
    }
}

#[tokio::test]
async fn five_mid_stream_disconnect_and_resume_cycles_offset_and_sparse() {
    let total_len = 40 * VERIFIED_CHUNK_BYTES + 1234;
    let payload = Bytes::from(pseudo_random(total_len, 0xDEAD_BEEF_0001_0002));
    let mut tsrc = SliceChunkSource::new(payload.clone());
    let tree = MerkleTree::build_from_source(&mut tsrc).await.unwrap();
    let cfg = StreamConfig::default();

    // Contiguous offset resume across 5 disconnect cycles.
    let written = Arc::new(Mutex::new(HashSet::new()));
    let mut assembled = vec![0u8; total_len];
    let mut offset = 0u64;
    for cycle in 0..5u64 {
        let mut bm = ChunkBitmap::from_offset(total_len as u64, offset).unwrap();
        let (cli_bi, srv_bi) = open_sim_bi_pair(200 + cycle).await;
        let mut sink = TrackingSink::new(total_len as u64, Arc::clone(&written)).with_cut(6);
        let srv = spawn_sender(srv_bi, tree.clone(), payload.clone(), ALL_MASK, cfg);
        let err = VerifiedReceiver::receive_transfer(
            cli_bi,
            tree.root(),
            total_len as u64,
            &mut bm,
            &mut sink,
            ALL_MASK,
            &cfg,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, NexarError::Closed));
        let _ = srv.await;
        let s = offset as usize;
        let e = s + 6 * VERIFIED_CHUNK_BYTES;
        assembled[s..e].copy_from_slice(&sink.inner.as_slice()[s..e]);
        offset += 6 * (VERIFIED_CHUNK_BYTES as u64);
    }

    let mut bm = ChunkBitmap::from_offset(total_len as u64, offset).unwrap();
    let (cli_bi, srv_bi) = open_sim_bi_pair(210).await;
    let mut sink = TrackingSink::new(total_len as u64, Arc::clone(&written));
    let srv = spawn_sender(srv_bi, tree.clone(), payload.clone(), ALL_MASK, cfg);
    let rep = VerifiedReceiver::receive_transfer(
        cli_bi,
        tree.root(),
        total_len as u64,
        &mut bm,
        &mut sink,
        ALL_MASK,
        &cfg,
    )
    .await
    .unwrap();
    let srv_rep = srv.await.unwrap().unwrap();
    assert_eq!((rep.chunks_skipped, rep.chunks_transferred), (30, 11));
    assert_eq!(
        (srv_rep.chunks_skipped, srv_rep.chunks_transferred),
        (30, 11)
    );
    assert_eq!(written.lock().unwrap().len(), 41);
    assembled[offset as usize..].copy_from_slice(&sink.inner.as_slice()[offset as usize..]);
    assert_eq!(assembled.as_slice(), payload.as_ref());

    // Sparse bitmap resume (even chunks already stored, odd chunks transferred).
    let mut s_bm = ChunkBitmap::new(total_len as u64).unwrap();
    let s_written = Arc::new(Mutex::new(HashSet::new()));
    let mut s_sink = TrackingSink::new(total_len as u64, Arc::clone(&s_written));
    for idx in (0..tree.total_chunks()).step_by(2) {
        let s = (idx as usize) * VERIFIED_CHUNK_BYTES;
        let e = (s + VERIFIED_CHUNK_BYTES).min(total_len);
        s_sink.write_chunk(idx, &payload[s..e]).await.unwrap();
        s_bm.mark_verified(idx);
    }
    let (cli_bi, srv_bi) = open_sim_bi_pair(220).await;
    let srv = spawn_sender(srv_bi, tree.clone(), payload.clone(), ALL_MASK, cfg);
    let s_rep = VerifiedReceiver::receive_transfer(
        cli_bi,
        tree.root(),
        total_len as u64,
        &mut s_bm,
        &mut s_sink,
        ALL_MASK,
        &cfg,
    )
    .await
    .unwrap();
    let _ = srv.await.unwrap().unwrap();
    assert_eq!((s_rep.chunks_skipped, s_rep.chunks_transferred), (21, 20));
    assert_eq!(s_sink.inner.as_slice(), payload.as_ref());
}

#[tokio::test]
async fn compression_roundtrip_all_algs_incompressible_and_empty() {
    let compressible = Bytes::from(
        (0..(VERIFIED_CHUNK_BYTES * 3 + 777))
            .map(|i| ((i / 64) % 4) as u8)
            .collect::<Vec<_>>(),
    );
    let incompressible = Bytes::from(pseudo_random(VERIFIED_CHUNK_BYTES * 2 + 55, 0x1357_9BDF));
    let empty = Bytes::new();

    for (label, data, shrinks) in [
        ("compressible", compressible, true),
        ("incompressible", incompressible, false),
        ("empty", empty, false),
    ] {
        let mut tsrc = SliceChunkSource::new(data.clone());
        let tree = MerkleTree::build_from_source(&mut tsrc).await.unwrap();

        let algs = [
            CompressionAlg::None,
            #[cfg(feature = "compress-lz4")]
            CompressionAlg::Lz4,
            #[cfg(feature = "compress-zstd")]
            CompressionAlg::Zstd,
        ];
        for alg in algs {
            let (cli_bi, srv_bi) = open_sim_bi_pair(300 + alg.to_u8() as u64).await;
            let mut sink = VecChunkSink::new(data.len() as u64).unwrap();
            let mut bm = ChunkBitmap::new(data.len() as u64).unwrap();
            let cfg = StreamConfig {
                compression: alg,
                ..StreamConfig::default()
            };
            let srv = spawn_sender(srv_bi, tree.clone(), data.clone(), ALL_MASK, cfg);
            let rep = VerifiedReceiver::receive_transfer(
                cli_bi,
                tree.root(),
                data.len() as u64,
                &mut bm,
                &mut sink,
                ALL_MASK,
                &cfg,
            )
            .await
            .unwrap();
            let _ = srv.await.unwrap().unwrap();
            assert_eq!(sink.as_slice(), data.as_ref(), "{label}/{alg:?}");
            assert_eq!(rep.compression, alg);
            if shrinks && alg != CompressionAlg::None {
                assert!(rep.wire_bytes_transferred < rep.raw_bytes_transferred);
            } else {
                assert_eq!(rep.wire_bytes_transferred, rep.raw_bytes_transferred);
            }
        }
    }
}

#[tokio::test]
async fn token_bucket_pacing_enforces_rate() {
    let total_len = 512 * 1024;
    let payload = Bytes::from(vec![0x33u8; total_len]);
    let mut tsrc = SliceChunkSource::new(payload.clone());
    let tree = MerkleTree::build_from_source(&mut tsrc).await.unwrap();
    let (cli_bi, srv_bi) = open_sim_bi_pair(400).await;
    let srv_cfg = StreamConfig {
        max_bytes_per_sec: Some(2 * 1024 * 1024),
        burst_bytes: 64 * 1024,
        ..StreamConfig::default()
    };
    let mut sink = CountingSink::new();
    let mut bm = ChunkBitmap::new(total_len as u64).unwrap();
    let start = Instant::now();
    let srv = spawn_sender(
        srv_bi,
        tree.clone(),
        payload,
        CompressionFlags::NONE,
        srv_cfg,
    );
    VerifiedReceiver::receive_transfer(
        cli_bi,
        tree.root(),
        total_len as u64,
        &mut bm,
        &mut sink,
        CompressionFlags::NONE,
        &StreamConfig::default(),
    )
    .await
    .unwrap();
    srv.await.unwrap().unwrap();
    assert!(start.elapsed() >= Duration::from_millis(150));
    assert_eq!(sink.bytes_written(), total_len as u64);
}
