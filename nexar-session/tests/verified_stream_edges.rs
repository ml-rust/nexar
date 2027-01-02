//! Edge-case integration tests for `nexar-session::stream`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use bytes::Bytes;
use nexar_core::{
    BiStream, BindAddr, BoxFuture, Capabilities, CodecFlags, CompressionFlags, DialTarget,
    FeatureFlags, NexarError, PROTOCOL_VERSION, Priority, Result, SessionId, TrafficClass,
    Transport, TransportKind, TransportProfile,
};
use nexar_session::stream::{read_stream_frame, write_chunk_frame_borrowed, write_stream_frame};
use nexar_session::{
    ChunkBitmap, ChunkSink, CompressionAlg, FileChunkSink, FileChunkSource, MerkleTree, Session,
    SessionConfig, SessionMode, SliceChunkSource, StreamAccept, StreamConfig, StreamFrame,
    VERIFIED_CHUNK_BYTES, VecChunkSink, VerifiedReceiver, VerifiedSender,
};
use nexar_sim::SimNetwork;

const TEST_TIMEOUT: Duration = Duration::from_secs(10);
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("{prefix}-{pid}-{id}"));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

async fn open_sim_bi_pair(seed: u64) -> (Box<dyn BiStream>, Box<dyn BiStream>) {
    let net = SimNetwork::new(seed);
    let srv_t = net.transport("srv");
    let cli_t = net.transport("cli");
    let ep = srv_t
        .bind(
            BindAddr::Sim("vs-edge-ep".into()),
            TransportProfile::Datacenter,
        )
        .await
        .unwrap();
    let (srv_conn, cli_conn) = tokio::join!(
        ep.accept(),
        cli_t.dial(
            DialTarget::Sim("vs-edge-ep".into()),
            TransportProfile::Datacenter
        )
    );
    let cli_conn = cli_conn.unwrap();
    let srv_conn = srv_conn.unwrap();
    let (cb, sb) = tokio::join!(cli_conn.open_bi(Priority::BULK), srv_conn.accept_bi());
    (cb.unwrap(), sb.unwrap())
}

fn sim_caps(compression_mask: u16) -> Capabilities {
    Capabilities {
        protocol_min: 1,
        protocol_max: PROTOCOL_VERSION,
        feature_flags: FeatureFlags::VERIFIED_STREAM,
        max_frame_bytes: 16 * 1024 * 1024,
        max_concurrent_streams: 64,
        max_datagram_bytes: 0,
        traffic_class: TrafficClass::Control,
        transport_mask: TransportKind::Sim.bit(),
        codec_mask: CodecFlags::RAW_BYTES,
        compression_mask,
    }
}

async fn sim_session_pair(seed: u64, compression_mask: u16) -> (Arc<Session>, Arc<Session>) {
    let net = SimNetwork::new(seed);
    let srv_t = net.transport("srv.edge");
    let cli_t = net.transport("cli.edge");
    let ep = srv_t
        .bind(
            BindAddr::Sim("srv.edge".into()),
            TransportProfile::Datacenter,
        )
        .await
        .unwrap();
    let (srv_conn, cli_conn) = tokio::join!(
        ep.accept(),
        cli_t.dial(
            DialTarget::Sim("srv.edge".into()),
            TransportProfile::Datacenter
        )
    );
    let caps = sim_caps(compression_mask);
    let cfg = SessionConfig {
        mode: SessionMode::Single,
        ..SessionConfig::default()
    };
    let (srv_sess, cli_sess) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            Session::accept_single(srv_conn.unwrap(), &caps, cfg),
            Session::dial_single(cli_conn.unwrap(), SessionId(77), &caps, cfg),
        )
    })
    .await
    .unwrap();
    (srv_sess.unwrap(), cli_sess.unwrap())
}

#[tokio::test]
async fn session_serve_and_receive_roundtrip() {
    let mask = CompressionFlags::NONE | CompressionFlags::LZ4 | CompressionFlags::ZSTD;
    let (srv, cli) = sim_session_pair(601, mask).await;
    let total_len = VERIFIED_CHUNK_BYTES * 2 + 555;
    let payload = Bytes::from(vec![0x7Au8; total_len]);
    let mut tsrc = SliceChunkSource::new(payload.clone());
    let tree = MerkleTree::build_from_source(&mut tsrc).await.unwrap();
    let cfg = StreamConfig::default();

    let srv_tree = tree.clone();
    let srv_payload = payload.clone();
    let srv_task = tokio::spawn(async move {
        let mut src = SliceChunkSource::new(srv_payload);
        VerifiedSender::serve_on_session(&srv, &srv_tree, &mut src, &cfg).await
    });

    let mut bm = ChunkBitmap::new(total_len as u64).unwrap();
    let mut sink = VecChunkSink::new(total_len as u64).unwrap();
    let rep = tokio::time::timeout(
        TEST_TIMEOUT,
        VerifiedReceiver::receive_on_session(
            &cli,
            tree.root(),
            total_len as u64,
            &mut bm,
            &mut sink,
            &cfg,
        ),
    )
    .await
    .unwrap()
    .unwrap();
    let srv_rep = srv_task.await.unwrap().unwrap();
    assert_eq!(rep.chunks_transferred, 3);
    assert_eq!(srv_rep.chunks_transferred, 3);
    assert_eq!(sink.as_slice(), payload.as_ref());
}

#[tokio::test]
async fn file_source_and_resume_sink_roundtrip_and_mismatch_rejected() {
    let dir = TempDirGuard::new("nexar-vs-file");
    let src_path = dir.path.join("src.bin");
    let dst_path = dir.path.join("dst.bin");
    let total_len = VERIFIED_CHUNK_BYTES * 2 + 333;
    let data: Vec<u8> = (0..total_len)
        .map(|i| (i.wrapping_mul(17) % 253) as u8)
        .collect();
    std::fs::write(&src_path, &data).unwrap();

    // Seed chunk 0 into dst via create, then resume remaining chunks via open_resume.
    let mut dst_init = FileChunkSink::create(&dst_path, total_len as u64)
        .await
        .unwrap();
    dst_init
        .write_chunk(0, &data[..VERIFIED_CHUNK_BYTES])
        .await
        .unwrap();
    dst_init.flush().await.unwrap();
    drop(dst_init);

    // Mismatched total_bytes on existing non-empty file must fail cleanly.
    let mismatch = FileChunkSink::open_resume(&dst_path, total_len as u64 + 1).await;
    assert!(matches!(mismatch, Err(NexarError::InvalidConfig(_))));
    assert_eq!(
        std::fs::metadata(&dst_path).unwrap().len(),
        total_len as u64
    );

    let mut tree_src = FileChunkSource::open(&src_path).await.unwrap();
    let tree = MerkleTree::build_from_source(&mut tree_src).await.unwrap();
    let mut bm = ChunkBitmap::from_offset(total_len as u64, VERIFIED_CHUNK_BYTES as u64).unwrap();
    let mut src = FileChunkSource::open(&src_path).await.unwrap();
    let mut dst = FileChunkSink::open_resume(&dst_path, total_len as u64)
        .await
        .unwrap();
    let (cli_bi, srv_bi) = open_sim_bi_pair(602).await;
    let cfg = StreamConfig::default();

    let srv_task = tokio::spawn({
        let tree = tree.clone();
        async move {
            VerifiedSender::serve_transfer(srv_bi, &tree, &mut src, CompressionFlags::NONE, &cfg)
                .await
        }
    });
    let rep = VerifiedReceiver::receive_transfer(
        cli_bi,
        tree.root(),
        total_len as u64,
        &mut bm,
        &mut dst,
        CompressionFlags::NONE,
        &cfg,
    )
    .await
    .unwrap();
    srv_task.await.unwrap().unwrap();
    assert_eq!((rep.chunks_skipped, rep.chunks_transferred), (1, 2));
    assert_eq!(std::fs::read(&dst_path).unwrap(), data);
}

#[tokio::test]
async fn duplicate_chunk_rejected() {
    let total_len = VERIFIED_CHUNK_BYTES + 100;
    let payload = Bytes::from(vec![0xABu8; total_len]);
    let mut tsrc = SliceChunkSource::new(payload.clone());
    let tree = MerkleTree::build_from_source(&mut tsrc).await.unwrap();
    let (cli_bi, srv_bi) = open_sim_bi_pair(603).await;

    let tree_c = tree.clone();
    let p0 = payload.slice(..VERIFIED_CHUNK_BYTES);
    let srv = tokio::spawn(async move {
        let (mut send, mut recv) = srv_bi.split();
        let _ = read_stream_frame(&mut *recv).await.unwrap();
        let accept = StreamFrame::Accept(StreamAccept {
            root: tree_c.root(),
            total_bytes: total_len as u64,
            chunk_size: VERIFIED_CHUNK_BYTES as u32,
            compression: CompressionAlg::None,
        });
        write_stream_frame(&mut *send, &accept).await.unwrap();
        let proof = tree_c.proof_for_chunk(0).unwrap();
        write_chunk_frame_borrowed(
            &mut *send,
            0,
            CompressionAlg::None,
            VERIFIED_CHUNK_BYTES as u32,
            &proof,
            &p0,
        )
        .await
        .unwrap();
        // Send chunk 0 a second time.
        let _ = write_chunk_frame_borrowed(
            &mut *send,
            0,
            CompressionAlg::None,
            VERIFIED_CHUNK_BYTES as u32,
            &proof,
            &p0,
        )
        .await;
    });

    let mut bm = ChunkBitmap::new(total_len as u64).unwrap();
    let mut sink = VecChunkSink::new(total_len as u64).unwrap();
    let res = VerifiedReceiver::receive_transfer(
        cli_bi,
        tree.root(),
        total_len as u64,
        &mut bm,
        &mut sink,
        CompressionFlags::NONE,
        &StreamConfig::default(),
    )
    .await;
    let _ = srv.await;
    assert!(matches!(res, Err(NexarError::DecodeFailed(_))));
}

#[tokio::test]
async fn disallowed_compression_accept_and_frame_rejected() {
    let total_len = 128usize;
    let payload = Bytes::from(vec![0x11u8; total_len]);
    let mut tsrc = SliceChunkSource::new(payload.clone());
    let tree = MerkleTree::build_from_source(&mut tsrc).await.unwrap();

    // Case A: sender replies with Lz4 when negotiated mask only allows NONE.
    let (cli_bi, srv_bi) = open_sim_bi_pair(604).await;
    let tree_a = tree.clone();
    let srv_a = tokio::spawn(async move {
        let (mut send, mut recv) = srv_bi.split();
        let _ = read_stream_frame(&mut *recv).await.unwrap();
        let accept = StreamFrame::Accept(StreamAccept {
            root: tree_a.root(),
            total_bytes: total_len as u64,
            chunk_size: VERIFIED_CHUNK_BYTES as u32,
            compression: CompressionAlg::Lz4,
        });
        write_stream_frame(&mut *send, &accept).await.unwrap();
    });
    let mut bm = ChunkBitmap::new(total_len as u64).unwrap();
    let mut sink = VecChunkSink::new(total_len as u64).unwrap();
    let res_a = VerifiedReceiver::receive_transfer(
        cli_bi,
        tree.root(),
        total_len as u64,
        &mut bm,
        &mut sink,
        CompressionFlags::NONE,
        &StreamConfig::default(),
    )
    .await;
    let _ = srv_a.await;
    assert!(matches!(res_a, Err(NexarError::DecodeFailed(_))));

    // Case B: sender accepts NONE then sends a chunk tagged Lz4.
    let (cli_bi, srv_bi) = open_sim_bi_pair(605).await;
    let tree_b = tree.clone();
    let srv_b = tokio::spawn(async move {
        let (mut send, mut recv) = srv_bi.split();
        let _ = read_stream_frame(&mut *recv).await.unwrap();
        let accept = StreamFrame::Accept(StreamAccept {
            root: tree_b.root(),
            total_bytes: total_len as u64,
            chunk_size: VERIFIED_CHUNK_BYTES as u32,
            compression: CompressionAlg::None,
        });
        write_stream_frame(&mut *send, &accept).await.unwrap();
        let proof = tree_b.proof_for_chunk(0).unwrap();
        let _ = write_chunk_frame_borrowed(
            &mut *send,
            0,
            CompressionAlg::Lz4,
            total_len as u32,
            &proof,
            &payload,
        )
        .await;
    });
    let mut bm_b = ChunkBitmap::new(total_len as u64).unwrap();
    let mut sink_b = VecChunkSink::new(total_len as u64).unwrap();
    let res_b = VerifiedReceiver::receive_transfer(
        cli_bi,
        tree.root(),
        total_len as u64,
        &mut bm_b,
        &mut sink_b,
        CompressionFlags::NONE,
        &StreamConfig::default(),
    )
    .await;
    let _ = srv_b.await;
    assert!(matches!(res_b, Err(NexarError::DecodeFailed(_))));
}

#[cfg(feature = "compress-zstd")]
#[test]
fn oversized_zstd_window_rejected() {
    // Minimal Zstd frame: magic (4), descriptor (0x00), window descriptor (exp=17 => 128 MiB),
    // empty final raw block (3 bytes).
    let frame: [u8; 9] = [0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x88, 0x01, 0x00, 0x00];
    let mut out = Vec::new();
    let err = nexar_session::stream::decompress_chunk(CompressionAlg::Zstd, &frame, 0, &mut out)
        .unwrap_err();
    assert!(matches!(err, NexarError::DecodeFailed(_)));
}

#[tokio::test]
async fn trailing_bytes_after_final_chunk_rejected() {
    let total_len = 64usize;
    let payload = Bytes::from(vec![0xCDu8; total_len]);
    let mut tsrc = SliceChunkSource::new(payload.clone());
    let tree = MerkleTree::build_from_source(&mut tsrc).await.unwrap();
    let (cli_bi, srv_bi) = open_sim_bi_pair(606).await;

    let tree_c = tree.clone();
    let srv = tokio::spawn(async move {
        let (mut send, mut recv) = srv_bi.split();
        let _ = read_stream_frame(&mut *recv).await.unwrap();
        let accept = StreamFrame::Accept(StreamAccept {
            root: tree_c.root(),
            total_bytes: total_len as u64,
            chunk_size: VERIFIED_CHUNK_BYTES as u32,
            compression: CompressionAlg::None,
        });
        write_stream_frame(&mut *send, &accept).await.unwrap();
        let proof = tree_c.proof_for_chunk(0).unwrap();
        write_chunk_frame_borrowed(
            &mut *send,
            0,
            CompressionAlg::None,
            total_len as u32,
            &proof,
            &payload,
        )
        .await
        .unwrap();
        send.write_chunk(Bytes::from_static(b"X")).await.unwrap();
        let _ = send.finish().await;
        // Keep recv alive until receiver sends abort/closes.
        let _ = read_stream_frame(&mut *recv).await;
    });

    let mut bm = ChunkBitmap::new(total_len as u64).unwrap();
    let mut sink = VecChunkSink::new(total_len as u64).unwrap();
    let res = VerifiedReceiver::receive_transfer(
        cli_bi,
        tree.root(),
        total_len as u64,
        &mut bm,
        &mut sink,
        CompressionFlags::NONE,
        &StreamConfig::default(),
    )
    .await;
    let _ = srv.await;
    assert!(matches!(res, Err(NexarError::DecodeFailed(_))));
}

struct FailingFlushSink {
    inner: VecChunkSink,
}

impl ChunkSink for FailingFlushSink {
    fn write_chunk<'a>(&'a mut self, idx: u64, data: &'a [u8]) -> BoxFuture<'a, Result<()>> {
        self.inner.write_chunk(idx, data)
    }

    fn flush<'a>(&'a mut self) -> BoxFuture<'a, Result<()>> {
        Box::pin(async {
            Err(NexarError::Io(std::io::Error::other(
                "simulated flush failure",
            )))
        })
    }
}

#[tokio::test]
async fn staged_bitmap_not_committed_when_flush_fails() {
    let total_len = 128usize;
    let payload = Bytes::from(vec![0x55u8; total_len]);
    let mut tsrc = SliceChunkSource::new(payload.clone());
    let tree = MerkleTree::build_from_source(&mut tsrc).await.unwrap();
    let (cli_bi, srv_bi) = open_sim_bi_pair(607).await;
    let cfg = StreamConfig::default();

    let srv_tree = tree.clone();
    let srv = tokio::spawn(async move {
        let mut src = SliceChunkSource::new(payload);
        VerifiedSender::serve_transfer(srv_bi, &srv_tree, &mut src, CompressionFlags::NONE, &cfg)
            .await
    });

    let mut bm = ChunkBitmap::new(total_len as u64).unwrap();
    let mut sink = FailingFlushSink {
        inner: VecChunkSink::new(total_len as u64).unwrap(),
    };
    let res = VerifiedReceiver::receive_transfer(
        cli_bi,
        tree.root(),
        total_len as u64,
        &mut bm,
        &mut sink,
        CompressionFlags::NONE,
        &cfg,
    )
    .await;
    let _ = srv.await;
    assert!(matches!(res, Err(NexarError::Io(_))));
    assert_eq!(bm.verified_count(), 0);
}
