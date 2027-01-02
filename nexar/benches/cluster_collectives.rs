//! Cluster collectives benchmark: SIMD reduction throughput and 4-rank loopback collectives.

mod support;

use std::sync::Arc;
use std::time::{Duration, Instant};

use nexar::cluster::{
    AllReduceAlgorithm, BroadcastAlgorithm, ClusterConfig, CollectiveConfig, Communicator,
    DataType, DiscoveryProvider, DiscoveryRequest, PeerDescriptor, Rank, ReduceOp, StaticDiscovery,
    TopologyStrategy, reduce_bytes, reduce_bytes_scalar,
};
use nexar::core::{BindAddr, DialTarget, Endpoint, PeerAddr, Transport, TransportProfile};
use nexar::transport::{ALPN_NEXAR_QUIC, QuicTransport};
use support::{
    BenchArgs, BenchResult, BenchTls, LatencyStats, extract_socket_addr, fmt_bytes, fmt_gb_per_sec,
    fmt_ms, loopback_zero, print_table,
};

const WORLD_SIZE: u32 = 4;
const REDUCE_WARMUP_ITERS: usize = 3;
const COLLECTIVE_WARMUP_ITERS: usize = 2;

fn bench_simd_reduction(quick: bool) -> BenchResult<()> {
    let sizes: &[usize] = if quick {
        &[64 * 1024, 1024 * 1024, 4 * 1024 * 1024]
    } else {
        &[64 * 1024, 1024 * 1024, 16 * 1024 * 1024]
    };
    let dtypes = [
        ("F32", DataType::F32),
        ("F64", DataType::F64),
        ("I32", DataType::I32),
    ];

    let mut rows = Vec::with_capacity(dtypes.len() * sizes.len());
    for (dtype_name, dtype) in dtypes {
        for &size in sizes {
            let iters = if size >= 16 * 1024 * 1024 {
                12
            } else if size >= 1024 * 1024 {
                40
            } else {
                200
            };
            let src = make_reduction_input(size, dtype);
            let mut dst_simd = vec![0u8; size];
            let mut dst_scalar = vec![0u8; size];

            for _ in 0..REDUCE_WARMUP_ITERS {
                reduce_bytes(&mut dst_simd, &src, dtype, ReduceOp::Sum)?;
                reduce_bytes_scalar(&mut dst_scalar, &src, dtype, ReduceOp::Sum)?;
            }

            let simd_start = Instant::now();
            for _ in 0..iters {
                reduce_bytes(
                    std::hint::black_box(&mut dst_simd),
                    std::hint::black_box(&src),
                    dtype,
                    ReduceOp::Sum,
                )?;
            }
            std::hint::black_box(&dst_simd);
            let simd_elapsed = simd_start.elapsed();

            let scalar_start = Instant::now();
            for _ in 0..iters {
                reduce_bytes_scalar(
                    std::hint::black_box(&mut dst_scalar),
                    std::hint::black_box(&src),
                    dtype,
                    ReduceOp::Sum,
                )?;
            }
            std::hint::black_box(&dst_scalar);
            let scalar_elapsed = scalar_start.elapsed();

            let total_bytes = (size as u64).saturating_mul(iters as u64);
            let simd_gbs = fmt_gb_per_sec(total_bytes, simd_elapsed);
            let scalar_gbs = fmt_gb_per_sec(total_bytes, scalar_elapsed);
            let speedup = if scalar_gbs > 0.0 {
                simd_gbs / scalar_gbs
            } else {
                0.0
            };

            rows.push(vec![
                dtype_name.to_owned(),
                fmt_bytes(size),
                iters.to_string(),
                format!("{simd_gbs:.2}"),
                format!("{scalar_gbs:.2}"),
                format!("{speedup:.2}x"),
            ]);
        }
    }

    print_table(
        "SIMD vs Scalar Reduction Throughput (ReduceOp::Sum)",
        &[
            "DType",
            "Size",
            "Iters",
            "SIMD GB/s",
            "Scalar GB/s",
            "Speedup",
        ],
        &rows,
    );
    Ok(())
}

fn make_reduction_input(size: usize, dtype: DataType) -> Vec<u8> {
    match dtype {
        DataType::F32 => {
            let mut out = Vec::with_capacity(size);
            for i in 0..(size / 4) {
                let val = ((i % 251) as f32) * 0.25 + 1.0;
                out.extend_from_slice(&val.to_le_bytes());
            }
            out
        }
        DataType::F64 => {
            let mut out = Vec::with_capacity(size);
            for i in 0..(size / 8) {
                let val = ((i % 251) as f64) * 0.25 + 1.0;
                out.extend_from_slice(&val.to_le_bytes());
            }
            out
        }
        DataType::I32 => {
            let mut out = Vec::with_capacity(size);
            for i in 0..(size / 4) {
                let val = (i % 1024) as i32;
                out.extend_from_slice(&val.to_le_bytes());
            }
            out
        }
        _ => vec![1u8; size],
    }
}

async fn form_four_rank_quic_cluster() -> BenchResult<Vec<Arc<Communicator>>> {
    let tls = BenchTls::new("nexar-cluster-bench-ca")?;
    let profile = TransportProfile::Datacenter;

    let mut transports: Vec<Arc<QuicTransport>> = Vec::with_capacity(WORLD_SIZE as usize);
    let mut endpoints: Vec<Box<dyn Endpoint>> = Vec::with_capacity(WORLD_SIZE as usize);
    let mut peers: Vec<PeerDescriptor> = Vec::with_capacity(WORLD_SIZE as usize);
    let mut tls_configs = Vec::with_capacity(WORLD_SIZE as usize);

    for r in 0..WORLD_SIZE {
        let dns = format!("rank-{r}.nexar.local");
        let (identity, peer_id) = tls.issue_peer(&dns)?;
        let tls_cfg = Arc::new(tls.peer_tls(identity, ALPN_NEXAR_QUIC));
        let transport = Arc::new(QuicTransport::new((*tls_cfg).clone()));
        let endpoint = transport
            .bind(BindAddr::Socket(loopback_zero()), profile)
            .await?;
        let sock_addr = extract_socket_addr(&endpoint.local_addr())
            .ok_or("expected loopback socket address for rank endpoint")?;

        peers.push(PeerDescriptor {
            rank: Rank::checked_new(r, WORLD_SIZE)?,
            peer_id,
            addr: DialTarget::Socket {
                addr: sock_addr,
                server_name: dns.clone(),
            },
            server_name: Some(dns),
        });
        transports.push(transport);
        endpoints.push(endpoint);
        tls_configs.push(tls_cfg);
    }

    let mut form_handles = Vec::with_capacity(WORLD_SIZE as usize);
    for (r, ((transport, endpoint), tls_cfg)) in transports
        .into_iter()
        .zip(endpoints)
        .zip(tls_configs)
        .enumerate()
    {
        let local_rank = Rank::checked_new(u32::try_from(r)?, WORLD_SIZE)?;
        let local_peer = peers.get(r).ok_or("missing local peer descriptor")?.clone();
        let local_addr = match &local_peer.addr {
            DialTarget::Socket { addr, .. } => PeerAddr::Socket(*addr),
            other => return Err(format!("expected socket dial target, got {other:?}").into()),
        };
        let discovery = StaticDiscovery::new(
            "nexar-bench-cluster",
            WORLD_SIZE,
            local_rank,
            peers.clone(),
            tls_cfg,
        );
        let req = DiscoveryRequest {
            cluster_id: "nexar-bench-cluster".to_owned(),
            local_peer_id: local_peer.peer_id,
            local_addr,
            expected_world_size: WORLD_SIZE,
            preferred_rank: Some(local_rank),
            timeout: Duration::from_secs(10),
        };
        let cfg = ClusterConfig {
            topology: TopologyStrategy::FullMesh,
            transport_profile: profile,
            ..ClusterConfig::default()
        };
        form_handles.push(tokio::spawn(async move {
            let membership = discovery.discover(&req).await?;
            let comm =
                Communicator::form_with_endpoint(transport, endpoint, membership, cfg).await?;
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(Arc::new(comm))
        }));
    }

    let mut comms = Vec::with_capacity(WORLD_SIZE as usize);
    for handle in form_handles {
        comms.push(handle.await??);
    }
    Ok(comms)
}

async fn run_all_reduce(
    comms: &[Arc<Communicator>],
    elem_count: usize,
    alg: AllReduceAlgorithm,
) -> BenchResult<Duration> {
    let cfg = CollectiveConfig {
        all_reduce_algorithm: alg,
        ..CollectiveConfig::default()
    };
    let start = Instant::now();
    let mut handles = Vec::with_capacity(comms.len());
    for (r, comm) in comms.iter().enumerate() {
        let comm = Arc::clone(comm);
        let send = vec![(r + 1) as f32; elem_count];
        handles.push(tokio::spawn(async move {
            let mut recv = vec![0.0f32; elem_count];
            comm.all_reduce_slice_with(&send, &mut recv, ReduceOp::Sum, &cfg)
                .await
        }));
    }
    for handle in handles {
        handle.await??;
    }
    Ok(start.elapsed())
}

async fn run_broadcast(
    comms: &[Arc<Communicator>],
    elem_count: usize,
    alg: BroadcastAlgorithm,
) -> BenchResult<Duration> {
    let cfg = CollectiveConfig {
        broadcast_algorithm: alg,
        ..CollectiveConfig::default()
    };
    let root = Rank::ROOT;
    let start = Instant::now();
    let mut handles = Vec::with_capacity(comms.len());
    for (r, comm) in comms.iter().enumerate() {
        let comm = Arc::clone(comm);
        let mut buf = if r == 0 {
            vec![1.5f32; elem_count]
        } else {
            vec![0.0f32; elem_count]
        };
        handles.push(tokio::spawn(async move {
            comm.broadcast_slice_with(&mut buf, root, &cfg).await
        }));
    }
    for handle in handles {
        handle.await??;
    }
    Ok(start.elapsed())
}

async fn run_all_gather(comms: &[Arc<Communicator>], total_elems: usize) -> BenchResult<Duration> {
    let per_rank = total_elems / WORLD_SIZE as usize;
    let start = Instant::now();
    let mut handles = Vec::with_capacity(comms.len());
    for (r, comm) in comms.iter().enumerate() {
        let comm = Arc::clone(comm);
        let send = vec![(r + 1) as f32; per_rank];
        handles.push(tokio::spawn(async move {
            let mut recv = vec![0.0f32; total_elems];
            comm.all_gather_slice(&send, &mut recv).await
        }));
    }
    for handle in handles {
        handle.await??;
    }
    Ok(start.elapsed())
}

fn push_collective_row(
    rows: &mut Vec<Vec<String>>,
    op: &str,
    alg: &str,
    size: usize,
    samples_ns: Vec<u64>,
    eff_bytes: f64,
) -> BenchResult<()> {
    let stats =
        LatencyStats::from_samples(samples_ns).ok_or("no collective latency samples collected")?;
    let p50_secs = stats.p50_ns as f64 / 1_000_000_000.0;
    let eff_mib_s = if p50_secs > 0.0 {
        (eff_bytes / (1024.0 * 1024.0)) / p50_secs
    } else {
        0.0
    };
    rows.push(vec![
        op.to_owned(),
        alg.to_owned(),
        fmt_bytes(size),
        fmt_ms(stats.p50_ns),
        fmt_ms(stats.p95_ns),
        fmt_ms(stats.p99_ns),
        format!("{eff_mib_s:.2}"),
    ]);
    Ok(())
}

async fn bench_four_rank_collectives(args: BenchArgs) -> BenchResult<()> {
    let sizes: &[usize] = if args.quick {
        &[4 * 1024, 64 * 1024, 256 * 1024]
    } else {
        &[4 * 1024, 64 * 1024, 1024 * 1024]
    };
    let iters = args.collective_iters();
    let comms = form_four_rank_quic_cluster().await?;
    let n = f64::from(WORLD_SIZE);
    let mut rows = Vec::new();

    for &size in sizes {
        let elems = size / std::mem::size_of::<f32>();
        let all_reduce_eff = 2.0 * ((n - 1.0) / n) * size as f64;
        for (alg_name, alg) in [
            ("Ring", AllReduceAlgorithm::Ring),
            ("RHD", AllReduceAlgorithm::RecursiveHalvingDoubling),
        ] {
            for _ in 0..COLLECTIVE_WARMUP_ITERS {
                let _ = run_all_reduce(&comms, elems, alg).await?;
            }
            let mut samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                let d = run_all_reduce(&comms, elems, alg).await?;
                samples.push(u64::try_from(d.as_nanos()).unwrap_or(u64::MAX));
            }
            push_collective_row(
                &mut rows,
                "AllReduce",
                alg_name,
                size,
                samples,
                all_reduce_eff,
            )?;
        }

        let bcast_eff = size as f64;
        for (alg_name, alg) in [
            ("BinomialTree", BroadcastAlgorithm::BinomialTree),
            ("ScatterAllgather", BroadcastAlgorithm::ScatterAllgather),
        ] {
            for _ in 0..COLLECTIVE_WARMUP_ITERS {
                let _ = run_broadcast(&comms, elems, alg).await?;
            }
            let mut samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                let d = run_broadcast(&comms, elems, alg).await?;
                samples.push(u64::try_from(d.as_nanos()).unwrap_or(u64::MAX));
            }
            push_collective_row(&mut rows, "Broadcast", alg_name, size, samples, bcast_eff)?;
        }

        let allgather_eff = ((n - 1.0) / n) * size as f64;
        for _ in 0..COLLECTIVE_WARMUP_ITERS {
            let _ = run_all_gather(&comms, elems).await?;
        }
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let d = run_all_gather(&comms, elems).await?;
            samples.push(u64::try_from(d.as_nanos()).unwrap_or(u64::MAX));
        }
        push_collective_row(
            &mut rows,
            "AllGather",
            "RecursiveDoubling",
            size,
            samples,
            allgather_eff,
        )?;
    }

    print_table(
        "4-Rank Loopback Collectives (QUIC, Datacenter, ms / Eff. BW at p50)",
        &[
            "Collective",
            "Algorithm",
            "Size",
            "p50",
            "p95",
            "p99",
            "Eff. BW MiB/s",
        ],
        &rows,
    );

    let mut shutdown_handles = Vec::with_capacity(comms.len());
    for comm in comms {
        shutdown_handles.push(tokio::spawn(async move { comm.shutdown().await }));
    }
    for handle in shutdown_handles {
        let _ = handle.await?;
    }
    Ok(())
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> BenchResult<()> {
    let args = BenchArgs::parse();
    println!(
        "nexar cluster_collectives benchmark (quick={}, collective_iters={})",
        args.quick,
        args.collective_iters()
    );
    bench_simd_reduction(args.quick)?;
    bench_four_rank_collectives(args).await?;
    Ok(())
}
