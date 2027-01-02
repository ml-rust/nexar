//! Fleet SLO benchmark: idle RSS per session, P0-under-P4 tail latency, and VerifiedStream throughput.

mod support;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use nexar::core::{
    BindAddr, CompressionFlags, Connection, DialTarget, Priority, SessionId, Transport,
    TransportKind, TransportProfile,
};
use nexar::session::{
    AdmissionConfig, ChunkBitmap, CompressionAlg, CountingSink, GeneratorChunkSource, MerkleTree,
    RateLimitConfig, Session, SessionConfig, SessionHub, SessionHubConfig, StreamConfig,
    VerifiedReceiver, VerifiedSender,
};
use nexar_sim::SimNetwork;
use support::{
    BenchArgs, BenchResult, BenchTls, LatencyStats, bench_caps, extract_socket_addr,
    fmt_mib_per_sec, fmt_ms, loopback_zero, print_table, read_vm_rss_kib, target_for,
};
use tokio::sync::{Semaphore, oneshot};
use tokio::task::JoinSet;

const IDLE_DIAL_CONCURRENCY: usize = 32;
const P4_WRITERS: usize = 4;
const P4_CHUNK_BYTES: usize = 64 * 1024;
const P0_PING_BYTES: usize = 16;
const P0_WARMUP_ITERS: usize = 5;
const TAG_P0_PING: u8 = 0x00;
const TAG_P4_BULK: u8 = 0x04;
const GENERATOR_SEED: u64 = 0x4E45_5841_525F_4245;

async fn bench_idle_rss(session_count: usize) -> BenchResult<()> {
    let net = SimNetwork::new(0xF1EE_7001);
    let hub_transport = net.transport("fleet-hub");
    let ep = hub_transport
        .bind(
            BindAddr::Sim("fleet-hub".to_owned()),
            TransportProfile::Datacenter,
        )
        .await?;

    let caps = bench_caps(TransportKind::Sim.bit(), CompressionFlags::NONE);
    let mut hub_cfg = SessionHubConfig::new(caps);
    hub_cfg.session_config = SessionConfig::fleet();
    hub_cfg.admission = AdmissionConfig {
        global: RateLimitConfig::disabled(),
        per_ip: RateLimitConfig::disabled(),
        per_peer: RateLimitConfig::disabled(),
        max_inflight_handshakes: 256,
        max_sessions: session_count.saturating_add(16),
        max_sessions_per_peer: 4,
        ..AdmissionConfig::default()
    };
    let hub = SessionHub::start(ep, hub_cfg)?;

    let rss_before_kib = read_vm_rss_kib();
    let sem = Arc::new(Semaphore::new(IDLE_DIAL_CONCURRENCY));
    let mut join_set = JoinSet::new();
    let dial_start = Instant::now();

    for idx in 0..session_count {
        let permit = Arc::clone(&sem).acquire_owned().await?;
        let transport = net.transport(format!("peer-{idx}"));
        let client_caps = caps;
        join_set.spawn(async move {
            let _permit = permit;
            let conn = transport
                .dial(
                    DialTarget::Sim("fleet-hub".to_owned()),
                    TransportProfile::Datacenter,
                )
                .await?;
            let sid = SessionId((idx as u128).saturating_add(1));
            Session::dial_single(conn, sid, &client_caps, SessionConfig::fleet()).await
        });
    }

    let mut sessions = Vec::with_capacity(session_count);
    while let Some(res) = join_set.join_next().await {
        sessions.push(res??);
    }
    let dial_elapsed = dial_start.elapsed();

    let wait_deadline = Instant::now() + Duration::from_secs(10);
    while hub.session_count() < session_count && Instant::now() < wait_deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let active = hub.session_count();
    let rss_after_kib = read_vm_rss_kib();

    let (delta_str, per_sess_str) = match (rss_before_kib, rss_after_kib) {
        (Some(before), Some(after)) => {
            let delta = after.saturating_sub(before);
            let per = delta as f64 / active.max(1) as f64;
            (format!("{delta} KiB"), format!("{per:.2} KiB/session"))
        }
        _ => ("n/a".to_owned(), "n/a".to_owned()),
    };

    print_table(
        "Fleet Idle RSS per Session (combined client + hub + SimNetwork in one process, SessionConfig::fleet)",
        &["Target", "Active", "Dial ms", "VmRSS delta", "Per session"],
        &[vec![
            session_count.to_string(),
            active.to_string(),
            format!("{:.1}", dial_elapsed.as_secs_f64() * 1_000.0),
            delta_str,
            per_sess_str,
        ]],
    );

    for sess in sessions {
        sess.close(0, "bench complete");
    }
    hub.drain(Duration::from_secs(5)).await;
    Ok(())
}

async fn bench_p0_under_p4(
    name: &'static str,
    server_transport: Arc<dyn Transport>,
    client_transport: Arc<dyn Transport>,
    ping_iters: usize,
) -> BenchResult<Vec<String>> {
    let profile = TransportProfile::Datacenter;
    let endpoint = server_transport
        .bind(BindAddr::Socket(loopback_zero()), profile)
        .await?;
    let addr =
        extract_socket_addr(&endpoint.local_addr()).ok_or("expected loopback socket address")?;

    let server_task = tokio::spawn(async move {
        let conn = endpoint.accept().await?;
        serve_p0_p4_conn(conn).await?;
        endpoint.close();
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
    });

    let client_conn = client_transport.dial(target_for(addr), profile).await?;
    let stop = Arc::new(AtomicBool::new(false));
    let mut bulk_tasks = Vec::with_capacity(P4_WRITERS);

    for _ in 0..P4_WRITERS {
        let conn = Arc::clone(&client_conn);
        let stop_flag = Arc::clone(&stop);
        let (ready_tx, ready_rx) = oneshot::channel::<()>();
        let handle = tokio::spawn(async move { saturate_p4(conn, stop_flag, ready_tx).await });
        let _ = ready_rx.await;
        bulk_tasks.push(handle);
    }

    let ping_payload = Bytes::from(vec![0x11u8; P0_PING_BYTES]);
    let mut samples_ns = Vec::with_capacity(ping_iters);
    for iter in 0..(P0_WARMUP_ITERS + ping_iters) {
        let start = Instant::now();
        let stream = client_conn.open_bi(Priority::CRITICAL).await?;
        let (mut send, mut recv) = stream.split();
        let mut frame = Vec::with_capacity(1 + P0_PING_BYTES);
        frame.push(TAG_P0_PING);
        frame.extend_from_slice(&ping_payload);
        send.write_chunk(Bytes::from(frame)).await?;
        send.finish().await?;
        let echo = recv.read_exact(P0_PING_BYTES).await?;
        if echo.len() != P0_PING_BYTES {
            return Err("P0 ping echo length mismatch".into());
        }
        if iter >= P0_WARMUP_ITERS {
            samples_ns.push(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
        }
    }

    stop.store(true, Ordering::Release);
    for task in bulk_tasks {
        let _ = task.await;
    }
    client_conn.close(0, "p0-under-p4 complete");
    let _ = server_task.await;

    let stats = LatencyStats::from_samples(samples_ns).ok_or("no P0 latency samples collected")?;
    Ok(vec![
        name.to_owned(),
        ping_iters.to_string(),
        fmt_ms(stats.p50_ns),
        fmt_ms(stats.p95_ns),
        fmt_ms(stats.p99_ns),
        format!("{:.3}", stats.mean_ns / 1_000_000.0),
    ])
}

async fn serve_p0_p4_conn(conn: Arc<dyn Connection>) -> BenchResult<()> {
    let mut tasks = JoinSet::new();
    while let Ok(stream) = conn.accept_bi().await {
        tasks.spawn(async move {
            let (mut send, mut recv) = stream.split();
            let Ok(tag_buf) = recv.read_exact(1).await else {
                return;
            };
            let Some(&tag) = tag_buf.first() else {
                return;
            };
            if tag == TAG_P0_PING {
                if let Ok(payload) = recv.read_exact(P0_PING_BYTES).await {
                    let _ = send.write_chunk(payload).await;
                    let _ = send.finish().await;
                }
            } else if tag == TAG_P4_BULK {
                while let Ok(Some(_chunk)) = recv.read_chunk(P4_CHUNK_BYTES).await {}
                let _ = send.finish().await;
            }
        });
    }
    while tasks.join_next().await.is_some() {}
    Ok(())
}

async fn saturate_p4(
    conn: Arc<dyn Connection>,
    stop: Arc<AtomicBool>,
    ready_tx: oneshot::Sender<()>,
) -> BenchResult<()> {
    let stream = conn.open_bi(Priority::BULK).await?;
    let (mut send, _recv) = stream.split();
    send.write_chunk(Bytes::from_static(&[TAG_P4_BULK])).await?;
    let _ = ready_tx.send(());
    let payload = Bytes::from(vec![0xBBu8; P4_CHUNK_BYTES]);
    while !stop.load(Ordering::Acquire) {
        if send.write_chunk(payload.clone()).await.is_err() {
            break;
        }
    }
    let _ = send.finish().await;
    Ok(())
}

async fn bench_verified_stream(stream_mb: usize) -> BenchResult<()> {
    let total_bytes = (stream_mb as u64).saturating_mul(1024 * 1024);
    let mut tree_src = GeneratorChunkSource::new(total_bytes, GENERATOR_SEED);
    let tree = Arc::new(MerkleTree::build_from_source(&mut tree_src).await?);
    let root = tree.root();

    let modes = [
        ("NONE", CompressionAlg::None, CompressionFlags::NONE),
        ("LZ4", CompressionAlg::Lz4, CompressionFlags::LZ4),
        ("ZSTD", CompressionAlg::Zstd, CompressionFlags::ZSTD),
    ];

    let net = SimNetwork::new(0x57EA_AA01);
    let server_transport = net.transport("stream-sender");
    let client_transport = net.transport("stream-receiver");
    let ep = server_transport
        .bind(
            BindAddr::Sim("stream-sender".to_owned()),
            TransportProfile::Datacenter,
        )
        .await?;

    let mut rows = Vec::with_capacity(modes.len());
    for (label, alg, mask) in modes {
        let cfg = StreamConfig {
            compression: alg,
            ..StreamConfig::default()
        };
        let accept_fut = ep.accept();
        let dial_fut = client_transport.dial(
            DialTarget::Sim("stream-sender".to_owned()),
            TransportProfile::Datacenter,
        );
        let (server_conn_res, client_conn_res) = tokio::join!(accept_fut, dial_fut);
        let server_conn = server_conn_res?;
        let client_conn = client_conn_res?;

        let server_accept = server_conn.accept_bi();
        let client_open = client_conn.open_bi(Priority::BULK);
        let (server_stream_res, client_stream_res) = tokio::join!(server_accept, client_open);
        let server_stream = server_stream_res?;
        let client_stream = client_stream_res?;

        let rss_before_kib = read_vm_rss_kib();
        let tree_clone = Arc::clone(&tree);
        let start = Instant::now();

        let sender_task = tokio::spawn(async move {
            let mut src = GeneratorChunkSource::new(total_bytes, GENERATOR_SEED);
            VerifiedSender::serve_transfer(server_stream, &tree_clone, &mut src, mask, &cfg).await
        });

        let mut bitmap = ChunkBitmap::new(total_bytes)?;
        let mut sink = CountingSink::new();
        let recv_report = VerifiedReceiver::receive_transfer(
            client_stream,
            root,
            total_bytes,
            &mut bitmap,
            &mut sink,
            mask,
            &cfg,
        )
        .await?;
        let send_report = sender_task.await??;
        let elapsed = start.elapsed();
        let rss_after_kib = read_vm_rss_kib();

        if send_report.root != root
            || recv_report.root != root
            || sink.bytes_written() != total_bytes
        {
            return Err(format!("verified stream integrity mismatch for {label}").into());
        }

        let ratio = if recv_report.raw_bytes_transferred == 0 {
            1.0
        } else {
            recv_report.wire_bytes_transferred as f64 / recv_report.raw_bytes_transferred as f64
        };
        let rss_delta_mib = match (rss_before_kib, rss_after_kib) {
            (Some(before), Some(after)) => {
                format!("{:.2}", after.saturating_sub(before) as f64 / 1024.0)
            }
            _ => "n/a".to_owned(),
        };

        rows.push(vec![
            label.to_owned(),
            format!("{stream_mb} MiB"),
            fmt_mib_per_sec(total_bytes, elapsed),
            format!("{:.1}", elapsed.as_secs_f64() * 1_000.0),
            format!("{ratio:.3}"),
            rss_delta_mib,
        ]);

        client_conn.close(0, "stream complete");
        server_conn.close(0, "stream complete");
    }

    ep.close();
    print_table(
        "VerifiedStream Throughput & RSS Delta (SimNetwork)",
        &[
            "Compression",
            "Size",
            "MiB/s",
            "ms",
            "Wire ratio",
            "RSS delta MiB",
        ],
        &rows,
    );
    Ok(())
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> BenchResult<()> {
    let args = BenchArgs::parse();
    println!(
        "nexar fleet_slo benchmark (quick={}, sessions={}, stream_mb={}, ping_iters={})",
        args.quick,
        args.sessions,
        args.stream_mb,
        args.ping_iters()
    );

    bench_idle_rss(args.sessions).await?;

    let tls = BenchTls::new("nexar-fleet-slo-ca")?;
    let p0_rows = vec![
        bench_p0_under_p4(
            "TCP+TLS",
            Arc::new(tls.tcp_server()),
            Arc::new(tls.tcp_client()),
            args.ping_iters(),
        )
        .await?,
        bench_p0_under_p4(
            "QUIC",
            Arc::new(tls.quic_server()),
            Arc::new(tls.quic_client()),
            args.ping_iters(),
        )
        .await?,
    ];
    print_table(
        "P0-under-P4 Tail Latency (ms, shared loopback connection)",
        &["Transport", "Samples", "p50", "p95", "p99", "mean"],
        &p0_rows,
    );

    bench_verified_stream(args.stream_mb).await?;
    Ok(())
}
