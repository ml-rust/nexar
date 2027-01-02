//! Transport matrix benchmark: loopback unary RPC latency and bulk stream throughput.

mod support;

use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use nexar::core::{
    BindAddr, CompressionFlags, Connection, DialTarget, Endpoint, Priority, SessionId, Transport,
    TransportKind, TransportProfile,
};
use nexar::session::{
    RpcCallOptions, RpcClient, RpcRouter, RpcServer, RpcServerConfig, Session, SessionConfig,
};
use support::{
    BenchArgs, BenchResult, BenchTls, LatencyStats, bench_caps, fmt_bytes, fmt_mib_per_sec, fmt_us,
    loopback_zero, print_table, target_for,
};

const METHOD_ECHO: u32 = 1;
const BULK_CHUNK_BYTES: usize = 64 * 1024;
const RPC_PAYLOAD_SIZES: [usize; 3] = [64, 4 * 1024, 64 * 1024];
const BULK_PAYLOAD_SIZES: [usize; 2] = [1024 * 1024, 16 * 1024 * 1024];
const RPC_WARMUP_ITERS: usize = 5;

struct TransportResult {
    name: &'static str,
    rpc_latencies: Vec<(usize, LatencyStats)>,
    bulk_throughputs: Vec<(usize, Duration)>,
}

async fn bench_transport(
    name: &'static str,
    server_transport: Arc<dyn Transport>,
    client_transport: Arc<dyn Transport>,
    bind_addr: BindAddr,
    kind: TransportKind,
    args: BenchArgs,
) -> BenchResult<TransportResult> {
    let profile = TransportProfile::Datacenter;
    let endpoint = server_transport.bind(bind_addr, profile).await?;
    let dial_target = dial_target_from_endpoint(endpoint.as_ref())?;
    let caps = bench_caps(kind.bit(), CompressionFlags::NONE);

    let (rpc_latencies, bulk_throughputs) =
        run_transport_phases(endpoint, client_transport, dial_target, profile, caps, args).await?;

    Ok(TransportResult {
        name,
        rpc_latencies,
        bulk_throughputs,
    })
}

fn dial_target_from_endpoint(endpoint: &dyn Endpoint) -> BenchResult<DialTarget> {
    match endpoint.local_addr() {
        nexar::core::PeerAddr::Socket(addr) => Ok(target_for(addr)),
        nexar::core::PeerAddr::Unix(Some(path)) => Ok(DialTarget::Unix(path)),
        nexar::core::PeerAddr::Unix(None) => Err("unnamed Unix loopback endpoint address".into()),
        other => Err(format!("unsupported loopback endpoint address: {other:?}").into()),
    }
}

async fn run_transport_phases(
    endpoint: Box<dyn Endpoint>,
    client_transport: Arc<dyn Transport>,
    dial_target: DialTarget,
    profile: TransportProfile,
    caps: nexar::core::Capabilities,
    args: BenchArgs,
) -> BenchResult<(Vec<(usize, LatencyStats)>, Vec<(usize, Duration)>)> {
    let server_caps = caps;
    let rpc_accept_task = tokio::spawn(async move {
        let conn = endpoint.accept().await?;
        let session = Session::accept_single(conn, &server_caps, SessionConfig::default()).await?;
        let mut router = RpcRouter::new();
        router.register_unary(METHOD_ECHO, |_ctx, req| async move { Ok(req) });
        let server = RpcServer::new(router, RpcServerConfig::default())?;
        let handle = server.serve_session(Arc::clone(&session));
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>((endpoint, session, handle))
    });

    let rpc_conn = client_transport.dial(dial_target.clone(), profile).await?;
    let client_session =
        Session::dial_single(rpc_conn, SessionId(1), &caps, SessionConfig::default()).await?;
    let (endpoint, server_session, server_handle) = rpc_accept_task.await??;

    let rpc_client = RpcClient::new(Arc::clone(&client_session));
    let rpc_latencies = measure_rpc_latencies(&rpc_client, args.rpc_iters()).await?;

    server_handle.shutdown();
    server_handle.wait().await;
    client_session.close(0, "rpc phase complete");
    server_session.close(0, "rpc phase complete");
    drop(rpc_client);
    drop(client_session);
    drop(server_session);

    let bulk_accept_task = tokio::spawn(async move {
        let conn = endpoint.accept().await?;
        serve_bulk_drain(conn).await?;
        endpoint.close();
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
    });

    let bulk_conn = client_transport.dial(dial_target, profile).await?;
    let bulk_throughputs = measure_bulk_throughputs(&bulk_conn, args.bulk_iters()).await?;
    bulk_conn.close(0, "bulk phase complete");
    bulk_accept_task.await??;

    Ok((rpc_latencies, bulk_throughputs))
}

async fn measure_rpc_latencies(
    client: &RpcClient,
    iters: usize,
) -> BenchResult<Vec<(usize, LatencyStats)>> {
    let mut results = Vec::with_capacity(RPC_PAYLOAD_SIZES.len());
    let opts = RpcCallOptions::default().with_deadline(Duration::from_secs(10));
    for size in RPC_PAYLOAD_SIZES {
        let payload = Bytes::from(vec![0x5Au8; size]);
        for _ in 0..RPC_WARMUP_ITERS {
            let reply = client
                .call_unary(METHOD_ECHO, payload.clone(), opts.clone())
                .await?;
            if reply.len() != size {
                return Err(format!("echo length mismatch: {} != {size}", reply.len()).into());
            }
        }
        let mut samples_ns = Vec::with_capacity(iters);
        for _ in 0..iters {
            let start = Instant::now();
            let reply = client
                .call_unary(METHOD_ECHO, payload.clone(), opts.clone())
                .await?;
            let elapsed = start.elapsed();
            if reply.len() != size {
                return Err(format!("echo length mismatch: {} != {size}", reply.len()).into());
            }
            samples_ns.push(u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX));
        }
        let stats =
            LatencyStats::from_samples(samples_ns).ok_or("no RPC latency samples collected")?;
        results.push((size, stats));
    }
    Ok(results)
}

async fn serve_bulk_drain(conn: Arc<dyn Connection>) -> BenchResult<()> {
    while let Ok(stream) = conn.accept_bi().await {
        let (mut send, mut recv) = stream.split();
        let mut total = 0u64;
        while let Some(chunk) = recv.read_chunk(BULK_CHUNK_BYTES).await? {
            total = total.saturating_add(chunk.len() as u64);
        }
        send.write_chunk(Bytes::copy_from_slice(&total.to_be_bytes()))
            .await?;
        send.finish().await?;
    }
    Ok(())
}

async fn measure_bulk_throughputs(
    conn: &Arc<dyn Connection>,
    iters: usize,
) -> BenchResult<Vec<(usize, Duration)>> {
    let chunk = Bytes::from(vec![0xA5u8; BULK_CHUNK_BYTES]);
    let mut results = Vec::with_capacity(BULK_PAYLOAD_SIZES.len());
    for total_bytes in BULK_PAYLOAD_SIZES {
        let mut best_elapsed = Duration::MAX;
        for _ in 0..iters {
            let start = Instant::now();
            let stream = conn.open_bi(Priority::BULK).await?;
            let (mut send, mut recv) = stream.split();
            let mut remaining = total_bytes;
            while remaining > 0 {
                let to_send = remaining.min(BULK_CHUNK_BYTES);
                let frame = if to_send == chunk.len() {
                    chunk.clone()
                } else {
                    chunk.slice(..to_send)
                };
                send.write_chunk(frame).await?;
                remaining -= to_send;
            }
            send.finish().await?;
            let ack = recv.read_exact(8).await?;
            let ack_bytes: [u8; 8] = ack
                .as_ref()
                .try_into()
                .map_err(|_| "invalid 8-byte bulk ack")?;
            let received = u64::from_be_bytes(ack_bytes);
            if received != total_bytes as u64 {
                return Err(format!(
                    "bulk byte count mismatch: got {received}, expected {total_bytes}"
                )
                .into());
            }
            let elapsed = start.elapsed();
            if elapsed < best_elapsed {
                best_elapsed = elapsed;
            }
        }
        results.push((total_bytes, best_elapsed));
    }
    Ok(results)
}

fn print_matrix_tables(results: &[TransportResult]) {
    let mut latency_rows = Vec::new();
    for res in results {
        for &(size, stats) in &res.rpc_latencies {
            latency_rows.push(vec![
                res.name.to_owned(),
                fmt_bytes(size),
                fmt_us(stats.p50_ns),
                fmt_us(stats.p95_ns),
                fmt_us(stats.p99_ns),
                format!("{:.1}", stats.mean_ns / 1_000.0),
            ]);
        }
    }
    print_table(
        "Unary RPC Roundtrip Latency (us, loopback Datacenter)",
        &["Transport", "Payload", "p50", "p95", "p99", "mean"],
        &latency_rows,
    );

    let mut bulk_rows = Vec::new();
    for res in results {
        for &(size, elapsed) in &res.bulk_throughputs {
            bulk_rows.push(vec![
                res.name.to_owned(),
                fmt_bytes(size),
                fmt_mib_per_sec(size as u64, elapsed),
                format!("{:.2}", elapsed.as_secs_f64() * 1_000.0),
            ]);
        }
    }
    print_table(
        "Bulk Stream Throughput (best run, loopback Datacenter)",
        &["Transport", "Payload", "MiB/s", "ms"],
        &bulk_rows,
    );
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> BenchResult<()> {
    let args = BenchArgs::parse();
    println!(
        "nexar transport_matrix benchmark (quick={}, rpc_iters={}, bulk_iters={})",
        args.quick,
        args.rpc_iters(),
        args.bulk_iters()
    );

    let tls = BenchTls::new("nexar-transport-matrix-ca")?;
    let mut results = Vec::new();

    results.push(
        bench_transport(
            "QUIC",
            Arc::new(tls.quic_server()),
            Arc::new(tls.quic_client()),
            BindAddr::Socket(loopback_zero()),
            TransportKind::Quic,
            args,
        )
        .await?,
    );

    results.push(
        bench_transport(
            "TCP+TLS",
            Arc::new(tls.tcp_server()),
            Arc::new(tls.tcp_client()),
            BindAddr::Socket(loopback_zero()),
            TransportKind::TcpTls,
            args,
        )
        .await?,
    );

    #[cfg(feature = "http-tunnel")]
    results.push(
        bench_transport(
            "HTTP/2",
            Arc::new(tls.h2_server()),
            Arc::new(tls.h2_client()),
            BindAddr::Socket(loopback_zero()),
            TransportKind::Http2Tunnel,
            args,
        )
        .await?,
    );

    #[cfg(all(feature = "ipc", unix))]
    {
        let sock_dir = support::TempSocketDir::new("nexar-ipc-bench")?;
        let sock_path = sock_dir.socket_path("matrix.sock");
        results.push(
            bench_transport(
                "IPC",
                Arc::new(nexar::transport::IpcTransport::new()),
                Arc::new(nexar::transport::IpcTransport::new()),
                BindAddr::Unix(sock_path),
                TransportKind::Ipc,
                args,
            )
            .await?,
        );
    }

    print_matrix_tables(&results);
    Ok(())
}
