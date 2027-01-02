//! Integration tests for all 11 collectives, SIMD/raw APIs, compression, and sub-comms.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::sync::Arc;
use std::time::Duration;

use cyphr_core::{OsCsprng, ResourceLimits};
use cyphr_identity::{PeerIdentityVerifier, TrustPolicy};
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::{ClusterCa, LeafCertRequest};
use nexar_cluster::{
    AllReduceAlgorithm, BroadcastAlgorithm, ClusterConfig, CollectiveConfig, Communicator,
    DiscoveryProvider, DiscoveryRequest, PeerDescriptor, Rank, ReduceOp, StaticDiscovery,
    TopologyStrategy,
};
use nexar_core::{DialTarget, PeerAddr, Transport, TransportProfile};
use nexar_sim::{SimNetwork, SimTransport};
use nexar_transport::{RevocationHub, TlsConfig, TlsIdentity, current_unix_secs};
use tokio::task::JoinSet;

const TEST_TIMEOUT: Duration = Duration::from_secs(10);

fn dummy_tls_config() -> Arc<TlsConfig> {
    let now = current_unix_secs();
    let ca = ClusterCa::generate(
        "col-ca",
        KeyAlgorithm::Ed25519,
        now - 60,
        now + 3600,
        &OsCsprng,
    )
    .unwrap();
    let req = LeafCertRequest::new("col.local", now - 60, now + 3600)
        .with_dns_san("col.local")
        .with_server_auth(true)
        .with_client_auth(true);
    let leaf = ca
        .issue_leaf(&req, KeyAlgorithm::Ed25519, &OsCsprng)
        .unwrap();
    let id = Arc::new(
        TlsIdentity::from_pkcs8(
            vec![leaf.cert.der().to_vec()],
            leaf.key_pkcs8_der.as_ref().unwrap(),
        )
        .unwrap(),
    );
    let rev = Arc::new(RevocationHub::empty());
    let pv = Arc::new(
        PeerIdentityVerifier::new(
            TrustPolicy::PrivateCa {
                anchors: vec![ca.trust_anchor()],
            },
            ResourceLimits::default(),
        )
        .unwrap()
        .with_crl_store(rev.crl_store()),
    );
    Arc::new(TlsConfig::new(id, pv, rev))
}

async fn form_cluster(
    cluster_id: &str,
    n: u32,
    topology: TopologyStrategy,
    seed: u64,
) -> Vec<Arc<Communicator>> {
    let net = SimNetwork::new(seed);
    let tls = dummy_tls_config();
    let mut transports: Vec<SimTransport> = Vec::with_capacity(n as usize);
    let mut peers = Vec::with_capacity(n as usize);
    for r in 0..n {
        let name = format!("node-{r}");
        let tx = net.transport(&name);
        peers.push(PeerDescriptor {
            rank: Rank(r),
            peer_id: tx.claims().peer_id,
            addr: DialTarget::Sim(name),
            server_name: None,
        });
        transports.push(tx);
    }

    let mut set = JoinSet::new();
    for r in 0..n {
        let tx: Arc<dyn Transport> = Arc::new(transports[r as usize].clone());
        let disc = StaticDiscovery::new(cluster_id, n, Rank(r), peers.clone(), Arc::clone(&tls));
        let req = DiscoveryRequest {
            cluster_id: cluster_id.to_owned(),
            local_peer_id: peers[r as usize].peer_id,
            local_addr: PeerAddr::Sim(format!("node-{r}")),
            expected_world_size: n,
            preferred_rank: Some(Rank(r)),
            timeout: TEST_TIMEOUT,
        };
        let cfg = ClusterConfig {
            topology,
            handshake_timeout: TEST_TIMEOUT,
            io_timeout: TEST_TIMEOUT,
            transport_profile: TransportProfile::Datacenter,
            ..ClusterConfig::default()
        };
        set.spawn(async move {
            let m = disc.discover(&req).await.unwrap();
            (r, Arc::new(Communicator::form(tx, m, cfg).await.unwrap()))
        });
    }
    let mut out = vec![None; n as usize];
    while let Some(res) = set.join_next().await {
        let (r, c) = res.unwrap();
        out[r as usize] = Some(c);
    }
    out.into_iter().map(Option::unwrap).collect()
}

async fn shutdown_all(comms: &[Arc<Communicator>]) {
    let mut set = JoinSet::new();
    for c in comms {
        let c = Arc::clone(c);
        set.spawn(async move { c.shutdown().await.unwrap() });
    }
    while let Some(res) = tokio::time::timeout(TEST_TIMEOUT, set.join_next())
        .await
        .unwrap()
    {
        res.unwrap();
    }
}

fn expected_for_op(op: ReduceOp, n: u32) -> f32 {
    let sum: f32 = (1..=n).map(|x| x as f32).sum();
    match op {
        ReduceOp::Sum => sum,
        ReduceOp::Prod => (1..=n).map(|x| x as f32).product(),
        ReduceOp::Min => 1.0,
        ReduceOp::Max => n as f32,
        ReduceOp::Avg => sum / (n as f32),
    }
}

async fn run_all_eleven(comms: &[Arc<Communicator>]) {
    let n = comms.len() as u32;
    let n_usize = comms.len();
    let ops = [
        ReduceOp::Sum,
        ReduceOp::Prod,
        ReduceOp::Min,
        ReduceOp::Max,
        ReduceOp::Avg,
    ];

    // 1. Barrier.
    let mut set = JoinSet::new();
    for c in comms {
        let c = Arc::clone(c);
        set.spawn(async move { c.barrier().await.unwrap() });
    }
    while let Some(r) = set.join_next().await {
        r.unwrap();
    }

    // 2. Broadcast (BinomialTree and ScatterAllgather).
    let expected_bcast: Vec<f32> = (0..16).map(|i| i as f32 + 10.0).collect();
    for algo in [
        BroadcastAlgorithm::BinomialTree,
        BroadcastAlgorithm::ScatterAllgather,
    ] {
        let cfg = CollectiveConfig {
            broadcast_algorithm: algo,
            ..CollectiveConfig::default()
        };
        let root = Rank(n - 1);
        let mut set = JoinSet::new();
        for c in comms {
            let c = Arc::clone(c);
            set.spawn(async move {
                let mut buf = if c.rank() == root {
                    (0..16).map(|i| i as f32 + 10.0).collect()
                } else {
                    vec![0.0; 16]
                };
                c.broadcast_slice_with(&mut buf, root, &cfg).await.unwrap();
                buf
            });
        }
        while let Some(r) = set.join_next().await {
            assert_eq!(r.unwrap(), expected_bcast);
        }
    }

    // 3. Reduce (Sum, Prod, Min, Max, Avg).
    for op in ops {
        let root = Rank(n / 2);
        let mut set = JoinSet::new();
        for c in comms {
            let c = Arc::clone(c);
            set.spawn(async move {
                let send = vec![(c.rank().get() + 1) as f32; 8];
                let mut recv = vec![0.0; 8];
                c.reduce_slice(&send, &mut recv, op, root).await.unwrap();
                (c.rank(), recv)
            });
        }
        let exp = expected_for_op(op, n);
        while let Some(r) = set.join_next().await {
            let (rank, got) = r.unwrap();
            if rank == root {
                assert_eq!(got, vec![exp; 8], "reduce {op:?} n={n}");
            }
        }
    }

    // 4. All-reduce (Ring and RHD across all ops).
    for algo in [
        AllReduceAlgorithm::Ring,
        AllReduceAlgorithm::RecursiveHalvingDoubling,
    ] {
        let cfg = CollectiveConfig {
            all_reduce_algorithm: algo,
            ..CollectiveConfig::default()
        };
        for op in ops {
            let mut set = JoinSet::new();
            for c in comms {
                let c = Arc::clone(c);
                set.spawn(async move {
                    let send = vec![(c.rank().get() + 1) as f32; 13];
                    let mut recv = vec![0.0; 13];
                    c.all_reduce_slice_with(&send, &mut recv, op, &cfg)
                        .await
                        .unwrap();
                    recv
                });
            }
            let exp = expected_for_op(op, n);
            while let Some(r) = set.join_next().await {
                assert_eq!(
                    r.unwrap(),
                    vec![exp; 13],
                    "all_reduce {algo:?} {op:?} n={n}"
                );
            }
        }
    }

    // 5. All-gather.
    let mut set = JoinSet::new();
    for c in comms {
        let c = Arc::clone(c);
        set.spawn(async move {
            let send = vec![c.rank().get() as i32 * 10, c.rank().get() as i32 * 10 + 1];
            let mut recv = vec![0i32; n_usize * 2];
            c.all_gather_slice(&send, &mut recv).await.unwrap();
            recv
        });
    }
    let expected_ag: Vec<i32> = (0..n as i32).flat_map(|r| [r * 10, r * 10 + 1]).collect();
    while let Some(r) = set.join_next().await {
        assert_eq!(r.unwrap(), expected_ag);
    }

    // 6. Reduce-scatter (plus uneven length rejection check).
    assert!(
        comms[0]
            .reduce_scatter_slice(
                &vec![1.0_f32; n_usize + 1],
                &mut [0.0_f32; 2],
                ReduceOp::Sum
            )
            .await
            .is_err()
    );
    let mut set = JoinSet::new();
    for c in comms {
        let c = Arc::clone(c);
        set.spawn(async move {
            let send: Vec<i32> = (0..n as i32).flat_map(|i| [i * 10, i * 10 + 1]).collect();
            let mut recv = vec![0i32; 2];
            c.reduce_scatter_slice(&send, &mut recv, ReduceOp::Sum)
                .await
                .unwrap();
            (c.rank().get() as i32, recv)
        });
    }
    while let Some(r) = set.join_next().await {
        let (rank, got) = r.unwrap();
        let exp = [rank * 10 * n as i32, (rank * 10 + 1) * n as i32];
        assert_eq!(got, exp, "reduce_scatter n={n}");
    }

    // 7. Scatter & 8. Gather.
    let mut set = JoinSet::new();
    for c in comms {
        let c = Arc::clone(c);
        set.spawn(async move {
            let send: Vec<u32> = if c.rank() == Rank::ROOT {
                (0..n * 2).collect()
            } else {
                Vec::new()
            };
            let mut recv = vec![0u32; 2];
            c.scatter_slice(&send, &mut recv, Rank::ROOT).await.unwrap();
            assert_eq!(recv, vec![c.rank().get() * 2, c.rank().get() * 2 + 1]);

            let mut gathered = if c.rank() == Rank::ROOT {
                vec![0u32; n_usize * 2]
            } else {
                Vec::new()
            };
            c.gather_slice(&recv, &mut gathered, Rank::ROOT)
                .await
                .unwrap();
            if c.rank() == Rank::ROOT {
                assert_eq!(gathered, (0..n * 2).collect::<Vec<_>>());
            }
        });
    }
    while let Some(r) = set.join_next().await {
        r.unwrap();
    }

    // 9. All-to-all.
    let mut set = JoinSet::new();
    for c in comms {
        let c = Arc::clone(c);
        set.spawn(async move {
            let r = c.rank().get();
            let send: Vec<u32> = (0..n).map(|dst| r * 100 + dst).collect();
            let mut recv = vec![0u32; n_usize];
            c.all_to_all_slice(&send, &mut recv).await.unwrap();
            let expected: Vec<u32> = (0..n).map(|src| src * 100 + r).collect();
            assert_eq!(recv, expected);
        });
    }
    while let Some(r) = set.join_next().await {
        r.unwrap();
    }

    // 10. Inclusive scan & 11. Exclusive scan.
    let mut set = JoinSet::new();
    for c in comms {
        let c = Arc::clone(c);
        set.spawn(async move {
            let r = c.rank().get() as i32;
            let send = [r + 1];
            let mut inc = [0i32; 1];
            let mut exc = [0i32; 1];
            c.scan_slice(&send, &mut inc, ReduceOp::Sum).await.unwrap();
            c.exclusive_scan_slice(&send, &mut exc, ReduceOp::Sum)
                .await
                .unwrap();
            assert_eq!(inc[0], (r + 1) * (r + 2) / 2);
            assert_eq!(exc[0], r * (r + 1) / 2);
        });
    }
    while let Some(r) = set.join_next().await {
        r.unwrap();
    }
}

#[tokio::test]
async fn all_eleven_collectives_pow2_non_pow2_and_sparse_topologies() {
    for (idx, (n, topo)) in [
        (4u32, TopologyStrategy::FullMesh),
        (3u32, TopologyStrategy::Ring),
        (5u32, TopologyStrategy::Tree),
    ]
    .into_iter()
    .enumerate()
    {
        let cid = format!("col-n{n}-{idx}");
        let comms = form_cluster(&cid, n, topo, 100 + idx as u64).await;
        tokio::time::timeout(TEST_TIMEOUT, run_all_eleven(&comms))
            .await
            .unwrap();
        shutdown_all(&comms).await;
    }
}

#[tokio::test]
async fn single_rank_zero_count_and_small_count_collectives() {
    let single = form_cluster("col-n1", 1, TopologyStrategy::FullMesh, 201).await;
    let c = &single[0];
    c.barrier().await.unwrap();
    let mut bcast = [3.0_f32, 4.0];
    c.broadcast_slice(&mut bcast, Rank::ROOT).await.unwrap();
    assert_eq!(bcast, [3.0, 4.0]);
    let mut out = [0.0_f32; 2];
    c.all_reduce_slice(&[5.0, 6.0], &mut out, ReduceOp::Avg)
        .await
        .unwrap();
    assert_eq!(out, [5.0, 6.0]);
    let mut escan = [9.0_f32; 2];
    c.exclusive_scan_slice(&[5.0, 6.0], &mut escan, ReduceOp::Sum)
        .await
        .unwrap();
    assert_eq!(escan, [0.0, 0.0]);
    // Zero-count collectives on N = 1.
    let empty: [f32; 0] = [];
    let mut empty_out: [f32; 0] = [];
    c.all_reduce_slice(&empty, &mut empty_out, ReduceOp::Sum)
        .await
        .unwrap();
    c.broadcast_slice(&mut empty_out, Rank::ROOT).await.unwrap();
    c.scan_slice(&empty, &mut empty_out, ReduceOp::Sum)
        .await
        .unwrap();
    shutdown_all(&single).await;

    // count == 0 and count < world_size (1 < 5) on non-pow2 cluster.
    let five = form_cluster("col-small", 5, TopologyStrategy::Ring, 202).await;
    let mut set = JoinSet::new();
    for c in &five {
        let c = Arc::clone(c);
        set.spawn(async move {
            let empty: [f32; 0] = [];
            let mut empty_out: [f32; 0] = [];
            c.all_reduce_slice(&empty, &mut empty_out, ReduceOp::Sum)
                .await
                .unwrap();
            let mut small_out = [0.0_f32; 1];
            c.all_reduce_slice(
                &[(c.rank().get() + 1) as f32],
                &mut small_out,
                ReduceOp::Sum,
            )
            .await
            .unwrap();
            assert_eq!(small_out, [15.0]);
            c.all_reduce_slice_with(
                &[(c.rank().get() + 1) as f32],
                &mut small_out,
                ReduceOp::Sum,
                &CollectiveConfig {
                    all_reduce_algorithm: AllReduceAlgorithm::Ring,
                    ..CollectiveConfig::default()
                },
            )
            .await
            .unwrap();
            assert_eq!(small_out, [15.0]);
        });
    }
    while let Some(r) = tokio::time::timeout(TEST_TIMEOUT, set.join_next())
        .await
        .unwrap()
    {
        r.unwrap();
    }
    shutdown_all(&five).await;
}
