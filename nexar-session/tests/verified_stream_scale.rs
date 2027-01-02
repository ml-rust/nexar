//! Streaming memory-bound integration test for `nexar-session::stream`.

#![cfg(target_os = "linux")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::time::Duration;

use nexar_core::{
    BiStream, BindAddr, CompressionFlags, DialTarget, Priority, TrafficClass, Transport,
    TransportProfile,
};
use nexar_session::{
    ChunkBitmap, CountingSink, GeneratorChunkSource, MerkleTree, StreamConfig, VerifiedReceiver,
    VerifiedSender,
};
use nexar_sim::SimNetwork;

const TEST_TIMEOUT: Duration = Duration::from_secs(60);

async fn open_sim_bi_pair(seed: u64) -> (Box<dyn BiStream>, Box<dyn BiStream>) {
    let net = SimNetwork::new(seed);
    let srv_t = net.transport("srv");
    let cli_t = net.transport("cli");
    let ep = srv_t
        .bind(
            BindAddr::Sim("vs-scale-ep".into()),
            TransportProfile::Datacenter,
        )
        .await
        .unwrap();
    let (srv_conn, cli_conn) = tokio::join!(
        ep.accept(),
        cli_t.dial(
            DialTarget::Sim("vs-scale-ep".into()),
            TransportProfile::Datacenter
        )
    );
    let cli_conn = cli_conn.unwrap();
    let srv_conn = srv_conn.unwrap();
    let (cb, sb) = tokio::join!(cli_conn.open_bi(Priority::BULK), srv_conn.accept_bi());
    (cb.unwrap(), sb.unwrap())
}

fn read_vm_rss_bytes() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    status
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:"))
        .and_then(|r| r.split_whitespace().next())
        .and_then(|n| n.parse::<u64>().ok())
        .expect("VmRSS line in /proc/self/status")
        * 1024
}

async fn stream_generated(seed: u64, total_bytes: u64, tree: &MerkleTree) -> CountingSink {
    let cfg = StreamConfig {
        class: TrafficClass::Bulk,
        priority: Priority::BULK,
        ..StreamConfig::default()
    };
    let (cli_bi, srv_bi) = open_sim_bi_pair(seed).await;
    let mut sink = CountingSink::new();
    let mut bm = ChunkBitmap::new(total_bytes).unwrap();
    let tree_c = tree.clone();
    let t = tokio::spawn(async move {
        let mut src = GeneratorChunkSource::new(total_bytes, 99);
        VerifiedSender::serve_transfer(srv_bi, &tree_c, &mut src, CompressionFlags::NONE, &cfg)
            .await
    });
    VerifiedReceiver::receive_transfer(
        cli_bi,
        tree.root(),
        total_bytes,
        &mut bm,
        &mut sink,
        CompressionFlags::NONE,
        &cfg,
    )
    .await
    .unwrap();
    t.await.unwrap().unwrap();
    sink
}

#[tokio::test]
async fn five_hundred_mb_streaming_rss_growth_under_8_mib() {
    const TOTAL: u64 = 500 * 1024 * 1024;
    let mut tree_src = GeneratorChunkSource::new(TOTAL, 99);
    let tree = MerkleTree::build_from_source(&mut tree_src).await.unwrap();
    let warmup = stream_generated(500, TOTAL, &tree).await;
    assert_eq!(warmup.bytes_written(), TOTAL);
    drop(warmup);

    let rss_before = read_vm_rss_bytes();
    let sink = tokio::time::timeout(TEST_TIMEOUT, stream_generated(501, TOTAL, &tree))
        .await
        .unwrap();
    let delta = read_vm_rss_bytes().saturating_sub(rss_before);
    assert_eq!(sink.bytes_written(), TOTAL);
    assert_eq!(sink.chunks_written(), 8000);
    assert!(
        delta < 8 * 1024 * 1024,
        "500 MiB streaming RSS grew by {delta} bytes (limit 8 MiB)"
    );
}
