//! Real-transport fleet benchmark: loopback QUIC and TCP+TLS idle RSS per session,
//! `VerifiedStream` throughput, and concurrent RPC + `VerifiedStream` over one `SessionDispatcher`.

mod support;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use nexar::core::{
    BindAddr, CompressionFlags, SessionId, Transport, TransportKind, TransportProfile,
};
use nexar::rpc::{RpcCallOptions, RpcClient, RpcRouter, RpcServer, RpcServerConfig};
use nexar::session::{
    AdmissionConfig, ChunkBitmap, CompressionAlg, CountingSink, DispatcherConfig,
    GeneratorChunkSource, MerkleTree, RateLimitConfig, Session, SessionConfig, SessionDispatcher,
    SessionHub, SessionHubConfig, StreamConfig, VerifiedReceiver, VerifiedSender,
};
use support::{
    BenchArgs, BenchResult, BenchTls, LatencyStats, bench_caps, extract_socket_addr,
    fmt_mib_per_sec, fmt_ms, loopback_zero, print_table, read_vm_rss_kib, target_for,
};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

const IDLE_DIAL_CONCURRENCY: usize = 16;
const GENERATOR_SEED: u64 = 0x5245_414C_5F46_4C54;
const METHOD_ECHO: u32 = 1;
const MIXED_RPC_BYTES: usize = 4 * 1024;

async fn bench_idle_rss_transport(
    label: &'static str,
    transport_kind: TransportKind,
    server_transport: Arc<dyn Transport>,
    client_transport: Arc<dyn Transport>,
    session_count: usize,
) -> BenchResult<Vec<String>> {
    let ep = server_transport
        .bind(
            BindAddr::Socket(loopback_zero()),
            TransportProfile::Datacenter,
        )
        .await?;
    let addr = extract_socket_addr(&ep.local_addr()).ok_or("expected loopback socket address")?;

    let caps = bench_caps(transport_kind.bit(), CompressionFlags::NONE);
    let mut hub_cfg = SessionHubConfig::new(caps);
    hub_cfg.session_config = SessionConfig::fleet();
    hub_cfg.admission = AdmissionConfig {
        global: RateLimitConfig::disabled(),
        per_ip: RateLimitConfig::disabled(),
        per_peer: RateLimitConfig::disabled(),
        max_inflight_handshakes: 128,
        max_sessions: session_count.saturating_add(16),
        max_sessions_per_peer: session_count.saturating_add(16),
        ..AdmissionConfig::default()
    };
    let hub = SessionHub::start(ep, hub_cfg)?;

    let rss_before_kib = read_vm_rss_kib();
    let sem = Arc::new(Semaphore::new(IDLE_DIAL_CONCURRENCY));
    let mut join_set = JoinSet::new();
    let dial_start = Instant::now();

    for idx in 0..session_count {
        let permit = Arc::clone(&sem).acquire_owned().await?;
        let client = Arc::clone(&client_transport);
        let client_caps = caps;
        join_set.spawn(async move {
            let _permit = permit;
            let conn = client
                .dial(target_for(addr), TransportProfile::Datacenter)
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

    // Close all client sessions and drain hub before next transport so FDs never accumulate.
    for sess in sessions {
        sess.close(0, "bench complete");
    }
    hub.drain(Duration::from_secs(5)).await;

    Ok(vec![
        label.to_owned(),
        active.to_string(),
        format!("{:.1}", dial_elapsed.as_secs_f64() * 1_000.0),
        delta_str,
        per_sess_str,
    ])
}

async fn bench_verified_stream_real(
    label: &'static str,
    transport_kind: TransportKind,
    server_transport: Arc<dyn Transport>,
    client_transport: Arc<dyn Transport>,
    stream_mb: usize,
) -> BenchResult<Vec<Vec<String>>> {
    let total_bytes = (stream_mb as u64).saturating_mul(1024 * 1024);
    let mut tree_src = GeneratorChunkSource::new(total_bytes, GENERATOR_SEED);
    let tree = Arc::new(MerkleTree::build_from_source(&mut tree_src).await?);
    let root = tree.root();

    let modes = [
        ("NONE", CompressionAlg::None, CompressionFlags::NONE),
        ("LZ4", CompressionAlg::Lz4, CompressionFlags::LZ4),
    ];

    let ep = server_transport
        .bind(
            BindAddr::Socket(loopback_zero()),
            TransportProfile::Datacenter,
        )
        .await?;
    let addr = extract_socket_addr(&ep.local_addr()).ok_or("expected loopback socket address")?;

    let mut rows = Vec::with_capacity(modes.len());
    for (mode_label, alg, mask) in modes {
        let caps = bench_caps(transport_kind.bit(), mask);
        let cfg = StreamConfig {
            compression: alg,
            ..StreamConfig::default()
        };
        let accept_fut = ep.accept();
        let dial_fut = client_transport.dial(target_for(addr), TransportProfile::Datacenter);
        let (server_conn_res, client_conn_res) = tokio::join!(accept_fut, dial_fut);
        let server_conn = server_conn_res?;
        let client_conn = client_conn_res?;

        let accept_sess = Session::accept_single(server_conn, &caps, SessionConfig::fleet());
        let dial_sess =
            Session::dial_single(client_conn, SessionId(1), &caps, SessionConfig::fleet());
        let (server_sess_res, client_sess_res) = tokio::join!(accept_sess, dial_sess);
        let server_sess = server_sess_res?;
        let client_sess = client_sess_res?;

        let rss_before_kib = read_vm_rss_kib();
        let tree_clone = Arc::clone(&tree);
        let start = Instant::now();

        let sender_task = tokio::spawn(async move {
            let mut src = GeneratorChunkSource::new(total_bytes, GENERATOR_SEED);
            VerifiedSender::serve_on_session(&server_sess, &tree_clone, &mut src, &cfg).await
        });

        let mut bitmap = ChunkBitmap::new(total_bytes)?;
        let mut sink = CountingSink::new();
        let recv_report = VerifiedReceiver::receive_on_session(
            &client_sess,
            root,
            total_bytes,
            &mut bitmap,
            &mut sink,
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
            return Err(
                format!("verified stream integrity mismatch for {label}/{mode_label}").into(),
            );
        }

        let rss_delta_mib = match (rss_before_kib, rss_after_kib) {
            (Some(before), Some(after)) => {
                format!("{:.2}", after.saturating_sub(before) as f64 / 1024.0)
            }
            _ => "n/a".to_owned(),
        };

        rows.push(vec![
            label.to_owned(),
            mode_label.to_owned(),
            format!("{stream_mb} MiB"),
            fmt_mib_per_sec(total_bytes, elapsed),
            format!("{:.1}", elapsed.as_secs_f64() * 1_000.0),
            rss_delta_mib,
        ]);

        client_sess.close(0, "stream complete");
    }

    ep.close();
    Ok(rows)
}

async fn bench_mixed_concurrent(
    label: &'static str,
    transport_kind: TransportKind,
    server_transport: Arc<dyn Transport>,
    client_transport: Arc<dyn Transport>,
    stream_mb: usize,
) -> BenchResult<Vec<String>> {
    let total_bytes = (stream_mb as u64).saturating_mul(1024 * 1024);
    let mut tree_src = GeneratorChunkSource::new(total_bytes, GENERATOR_SEED);
    let tree = Arc::new(MerkleTree::build_from_source(&mut tree_src).await?);
    let root = tree.root();

    let ep = server_transport
        .bind(
            BindAddr::Socket(loopback_zero()),
            TransportProfile::Datacenter,
        )
        .await?;
    let addr = extract_socket_addr(&ep.local_addr()).ok_or("expected loopback socket address")?;
    let caps = bench_caps(transport_kind.bit(), CompressionFlags::NONE);

    let accept_fut = ep.accept();
    let dial_fut = client_transport.dial(target_for(addr), TransportProfile::Datacenter);
    let (server_conn_res, client_conn_res) = tokio::join!(accept_fut, dial_fut);
    let server_conn = server_conn_res?;
    let client_conn = client_conn_res?;

    let accept_sess = Session::accept_single(server_conn, &caps, SessionConfig::fleet());
    let dial_sess = Session::dial_single(client_conn, SessionId(1), &caps, SessionConfig::fleet());
    let (server_sess_res, client_sess_res) = tokio::join!(accept_sess, dial_sess);
    let server_sess = server_sess_res?;
    let client_sess = client_sess_res?;

    let dispatcher =
        SessionDispatcher::start(Arc::clone(&server_sess), DispatcherConfig::default())?;
    let mut router = RpcRouter::new();
    router.register_unary(METHOD_ECHO, |_ctx, req| async move { Ok(req) });
    let rpc_handle =
        RpcServer::new(router, RpcServerConfig::default())?.serve_on_dispatcher(&dispatcher, 64)?;

    let stream_cfg = StreamConfig {
        compression: CompressionAlg::None,
        ..StreamConfig::default()
    };
    let mut stream_rx = VerifiedSender::serve_on_dispatcher(&dispatcher, 8)?;
    let comp_mask = server_sess.negotiated().compression_mask;
    let responder_tree = Arc::clone(&tree);
    let mut responder_task = Some(tokio::spawn(async move {
        let incoming = stream_rx
            .recv()
            .await
            .ok_or("verified stream route closed before transfer")?;
        let mut src = GeneratorChunkSource::new(total_bytes, GENERATOR_SEED);
        let report = VerifiedSender::serve_transfer(
            incoming.stream,
            &responder_tree,
            &mut src,
            comp_mask,
            &stream_cfg,
        )
        .await?;
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(report)
    }));

    let stop_rpc = Arc::new(AtomicBool::new(false));
    let rpc_stop_flag = Arc::clone(&stop_rpc);
    let rpc_client = RpcClient::new(Arc::clone(&client_sess));
    let mut rpc_task = Some(tokio::spawn(async move {
        let payload = Bytes::from(vec![0x5Au8; MIXED_RPC_BYTES]);
        let mut samples_ns = Vec::with_capacity(256);
        while !rpc_stop_flag.load(Ordering::Acquire) {
            let t0 = Instant::now();
            let reply = rpc_client
                .call_unary(METHOD_ECHO, payload.clone(), RpcCallOptions::default())
                .await?;
            if reply.len() != payload.len() {
                return Err::<_, Box<dyn std::error::Error + Send + Sync>>(
                    "mixed rpc echo length mismatch".into(),
                );
            }
            samples_ns.push(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
        }
        Ok(samples_ns)
    }));

    let result: BenchResult<Vec<String>> = async {
        let stream_start = Instant::now();
        let mut bitmap = ChunkBitmap::new(total_bytes)?;
        let mut sink = CountingSink::new();
        let recv_report = VerifiedReceiver::receive_on_session(
            &client_sess,
            root,
            total_bytes,
            &mut bitmap,
            &mut sink,
            &stream_cfg,
        )
        .await?;
        let stream_elapsed = stream_start.elapsed();
        stop_rpc.store(true, Ordering::Release);

        let send_report = responder_task
            .take()
            .ok_or("responder task missing")?
            .await??;
        let samples_ns = rpc_task.take().ok_or("rpc task missing")?.await??;
        if send_report.root != root
            || recv_report.root != root
            || sink.bytes_written() != total_bytes
        {
            return Err(format!("mixed workload integrity mismatch for {label}").into());
        }

        let routed = dispatcher.stats().routed;
        let rpc_count = samples_ns.len();
        let stats =
            LatencyStats::from_samples(samples_ns).ok_or("no mixed RPC samples collected")?;

        Ok(vec![
            label.to_owned(),
            rpc_count.to_string(),
            fmt_ms(stats.p50_ns),
            fmt_ms(stats.p95_ns),
            fmt_ms(stats.p99_ns),
            fmt_mib_per_sec(total_bytes, stream_elapsed),
            routed.to_string(),
        ])
    }
    .await;

    stop_rpc.store(true, Ordering::Release);
    dispatcher.shutdown();
    rpc_handle.shutdown();
    client_sess.close(0, "mixed complete");
    server_sess.close(0, "mixed complete");
    ep.close();
    if let Some(task) = rpc_task {
        task.abort();
        let _ = task.await;
    }
    if let Some(task) = responder_task {
        task.abort();
        let _ = task.await;
    }
    rpc_handle.wait().await;
    result
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> BenchResult<()> {
    let args = BenchArgs::parse();
    let real_sessions = args.real_sessions();
    let mixed_mb = if args.quick { 16 } else { 32 };
    println!(
        "nexar fleet_real benchmark (quick={}, real_sessions={}, stream_mb={}, mixed_mb={})",
        args.quick, real_sessions, args.stream_mb, mixed_mb
    );

    let tls = BenchTls::new("nexar-fleet-real-ca")?;

    let idle_rows = vec![
        bench_idle_rss_transport(
            "QUIC",
            TransportKind::Quic,
            Arc::new(tls.quic_server()),
            Arc::new(tls.quic_client()),
            real_sessions,
        )
        .await?,
        bench_idle_rss_transport(
            "TCP+TLS",
            TransportKind::TcpTls,
            Arc::new(tls.tcp_server()),
            Arc::new(tls.tcp_client()),
            real_sessions,
        )
        .await?,
    ];
    print_table(
        "Real-Transport Idle RSS per Session (combined client + hub, SessionConfig::fleet)",
        &[
            "Transport",
            "Active",
            "Dial ms",
            "VmRSS delta",
            "Per session",
        ],
        &idle_rows,
    );

    let mut stream_rows = bench_verified_stream_real(
        "QUIC",
        TransportKind::Quic,
        Arc::new(tls.quic_server()),
        Arc::new(tls.quic_client()),
        args.stream_mb,
    )
    .await?;
    stream_rows.extend(
        bench_verified_stream_real(
            "TCP+TLS",
            TransportKind::TcpTls,
            Arc::new(tls.tcp_server()),
            Arc::new(tls.tcp_client()),
            args.stream_mb,
        )
        .await?,
    );
    print_table(
        "Real-Transport VerifiedStream Throughput & RSS Delta (loopback)",
        &[
            "Transport",
            "Compression",
            "Size",
            "MiB/s",
            "ms",
            "RSS delta MiB",
        ],
        &stream_rows,
    );

    let mixed_rows = vec![
        bench_mixed_concurrent(
            "QUIC",
            TransportKind::Quic,
            Arc::new(tls.quic_server()),
            Arc::new(tls.quic_client()),
            mixed_mb,
        )
        .await?,
        bench_mixed_concurrent(
            "TCP+TLS",
            TransportKind::TcpTls,
            Arc::new(tls.tcp_server()),
            Arc::new(tls.tcp_client()),
            mixed_mb,
        )
        .await?,
    ];
    print_table(
        "Mixed Concurrent Workload (4 KiB unary RPC + VerifiedStream via SessionDispatcher)",
        &[
            "Transport",
            "RPCs",
            "p50 ms",
            "p95 ms",
            "p99 ms",
            "Stream MiB/s",
            "Routed",
        ],
        &mixed_rows,
    );

    Ok(())
}
