//! Integration tests for `nexar-nccl` single-node and multi-node hierarchical collectives.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    unsafe_code
)]

use std::sync::Arc;
use std::time::Duration;

use cyphr_core::{OsCsprng, ResourceLimits};
use cyphr_identity::{PeerIdentityVerifier, TrustPolicy};
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::{ClusterCa, LeafCertRequest};
use nexar_cluster::{
    ClusterConfig, Communicator, CpuAdapter, DataType, DiscoveryProvider, DiscoveryRequest,
    PeerDescriptor, Rank, ReduceOp, StaticDiscovery, TopologyStrategy,
};
use nexar_core::{DialTarget, PeerAddr, Transport, TransportProfile};
use nexar_nccl::{HierarchicalComm, MockGpuCluster, form_hierarchical_comm};
use nexar_sim::{SimNetwork, SimTransport};
use nexar_transport::{RevocationHub, TlsConfig, TlsIdentity, current_unix_secs};
use tokio::task::JoinSet;

const TEST_TIMEOUT: Duration = Duration::from_secs(10);

fn dummy_tls_config() -> Arc<TlsConfig> {
    let now = current_unix_secs();
    let ca = ClusterCa::generate(
        "nccl-sim-ca",
        KeyAlgorithm::Ed25519,
        now - 60,
        now + 3600,
        &OsCsprng,
    )
    .unwrap();
    let req = LeafCertRequest::new("sim.local", now - 60, now + 3600)
        .with_dns_san("sim.local")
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

async fn form_sim_cluster(cluster_id: &str, n: u32) -> Vec<Arc<Communicator>> {
    let net = SimNetwork::new(2027);
    let tls = dummy_tls_config();
    let mut transports: Vec<SimTransport> = Vec::with_capacity(n as usize);
    let mut peers: Vec<PeerDescriptor> = Vec::with_capacity(n as usize);
    for r in 0..n {
        let name = format!("nccl-node-{r}");
        let tx = net.transport(&name);
        let peer_id = tx.claims().peer_id;
        peers.push(PeerDescriptor {
            rank: Rank(r),
            peer_id,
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
            local_addr: PeerAddr::Sim(format!("nccl-node-{r}")),
            expected_world_size: n,
            preferred_rank: Some(Rank(r)),
            timeout: TEST_TIMEOUT,
        };
        let cfg = ClusterConfig {
            topology: TopologyStrategy::FullMesh,
            handshake_timeout: TEST_TIMEOUT,
            io_timeout: TEST_TIMEOUT,
            transport_profile: TransportProfile::Datacenter,
            ..ClusterConfig::default()
        };
        set.spawn(async move {
            let membership = disc.discover(&req).await.unwrap();
            let comm = Communicator::form(tx, membership, cfg).await.unwrap();
            (r, Arc::new(comm))
        });
    }

    let mut out = vec![None; n as usize];
    while let Some(res) = tokio::time::timeout(TEST_TIMEOUT, set.join_next())
        .await
        .unwrap()
    {
        let (r, comm) = res.unwrap();
        out[r as usize] = Some(comm);
    }
    out.into_iter().map(Option::unwrap).collect()
}

async fn shutdown_worlds(worlds: &[Arc<Communicator>]) {
    let mut set = JoinSet::new();
    for world in worlds {
        let w = Arc::clone(world);
        set.spawn(async move {
            w.shutdown().await.unwrap();
        });
    }
    while let Some(res) = tokio::time::timeout(TEST_TIMEOUT, set.join_next())
        .await
        .unwrap()
    {
        res.unwrap();
    }
}

#[tokio::test]
async fn single_node_dispatches_directly_to_gpu_backend() {
    let worlds = form_sim_cluster("nccl-single", 2).await;
    let node_gpu = MockGpuCluster::new(2);

    let mut form_set = JoinSet::new();
    for (r, world) in worlds.iter().enumerate() {
        let w = Arc::clone(world);
        let gpu = node_gpu.backend(r).unwrap();
        form_set.spawn(async move {
            let hc = form_hierarchical_comm(w, "single-host", gpu).await.unwrap();
            (r, Arc::new(hc))
        });
    }
    let mut comms = vec![None; 2];
    while let Some(res) = tokio::time::timeout(TEST_TIMEOUT, form_set.join_next())
        .await
        .unwrap()
    {
        let (r, hc) = res.unwrap();
        comms[r] = Some(hc);
    }
    let comms: Vec<Arc<HierarchicalComm>> = comms.into_iter().map(Option::unwrap).collect();
    assert!(comms[0].is_single_node());
    assert!(comms[0].rail().is_none());
    assert!(comms[1].inter_node().is_none());

    let mut set = JoinSet::new();
    for (r, comm) in comms.iter().enumerate() {
        let c = Arc::clone(comm);
        set.spawn(async move {
            let adapter = CpuAdapter;
            let mut sum_buf = [r as f32 + 1.0, (r as f32 + 1.0) * 10.0];
            // SAFETY: Valid stack slice held across the collective await.
            unsafe {
                c.all_reduce(
                    sum_buf.as_mut_ptr() as u64,
                    sum_buf.len(),
                    DataType::F32,
                    ReduceOp::Sum,
                    &adapter,
                )
                .await
                .unwrap();
            }
            assert_eq!(sum_buf, [3.0, 30.0]);

            let mut bcast_buf = if r == 1 { [42.0_f32, 99.0] } else { [0.0, 0.0] };
            // SAFETY: Valid stack slice held across the collective await.
            unsafe {
                c.broadcast(
                    bcast_buf.as_mut_ptr() as u64,
                    bcast_buf.len(),
                    DataType::F32,
                    Rank(1),
                    &adapter,
                )
                .await
                .unwrap();
            }
            assert_eq!(bcast_buf, [42.0, 99.0]);

            let mut avg_buf = [r as f32 + 1.0, (r as f32 + 1.0) * 10.0];
            // SAFETY: Valid stack slice held across the collective await.
            unsafe {
                c.all_reduce(
                    avg_buf.as_mut_ptr() as u64,
                    avg_buf.len(),
                    DataType::F32,
                    ReduceOp::Avg,
                    &adapter,
                )
                .await
                .unwrap();
            }
            assert_eq!(avg_buf, [1.5, 15.0]);

            let mut red_avg = [r as f32 + 1.0, (r as f32 + 1.0) * 10.0];
            // SAFETY: Valid stack slice held across the collective await.
            unsafe {
                c.reduce(
                    red_avg.as_mut_ptr() as u64,
                    red_avg.len(),
                    DataType::F32,
                    ReduceOp::Avg,
                    Rank(0),
                    &adapter,
                )
                .await
                .unwrap();
            }
            if r == 0 {
                assert_eq!(red_avg, [1.5, 15.0]);
            }

            let rs_send = [
                r as f32 + 1.0,
                r as f32 + 2.0,
                r as f32 + 3.0,
                r as f32 + 4.0,
            ];
            let rs_orig = rs_send;
            let mut rs_recv = [0.0_f32; 2];
            // SAFETY: Valid stack slices held across the collective await.
            unsafe {
                c.reduce_scatter(
                    rs_send.as_ptr() as u64,
                    rs_recv.as_mut_ptr() as u64,
                    2,
                    DataType::F32,
                    ReduceOp::Avg,
                    &adapter,
                )
                .await
                .unwrap();
            }
            assert_eq!(rs_send, rs_orig);
            if r == 0 {
                assert_eq!(rs_recv, [1.5, 2.5]);
            } else {
                assert_eq!(rs_recv, [3.5, 4.5]);
            }

            c.barrier().await.unwrap();
        });
    }
    while let Some(res) = tokio::time::timeout(TEST_TIMEOUT, set.join_next())
        .await
        .unwrap()
    {
        res.unwrap();
    }

    assert_eq!(node_gpu.all_reduce_calls(), 4);
    assert_eq!(node_gpu.reduce_calls(), 2);
    assert_eq!(node_gpu.reduce_scatter_calls(), 2);
    assert_eq!(node_gpu.broadcast_calls(), 2);
    assert_eq!(node_gpu.barrier_calls(), 2);

    drop(comms);
    shutdown_worlds(&worlds).await;
}

#[tokio::test]
async fn multi_node_hierarchical_collectives_coordinate_gpu_and_rail() {
    let worlds = form_sim_cluster("nccl-multi", 4).await;
    let node0_gpu = MockGpuCluster::new(2);
    let node1_gpu = MockGpuCluster::new(2);

    let mut form_set = JoinSet::new();
    for (r, world) in worlds.iter().enumerate() {
        let w = Arc::clone(world);
        let node_name = if r < 2 { "node-0" } else { "node-1" };
        let gpu = if r < 2 {
            node0_gpu.backend(r).unwrap()
        } else {
            node1_gpu.backend(r - 2).unwrap()
        };
        form_set.spawn(async move {
            let hc = form_hierarchical_comm(w, node_name, gpu).await.unwrap();
            (r, Arc::new(hc))
        });
    }
    let mut comms = vec![None; 4];
    while let Some(res) = tokio::time::timeout(TEST_TIMEOUT, form_set.join_next())
        .await
        .unwrap()
    {
        let (r, hc) = res.unwrap();
        comms[r] = Some(hc);
    }
    let comms: Vec<Arc<HierarchicalComm>> = comms.into_iter().map(Option::unwrap).collect();

    assert_eq!(comms[0].num_nodes(), 2);
    assert_eq!(comms[0].local_world_size(), 2);
    assert!(comms[0].is_lead());
    assert!(!comms[1].is_lead());
    assert!(comms[2].is_lead());
    assert!(!comms[3].is_lead());
    assert_eq!(comms[0].inter_node().unwrap().world_size(), 2);
    assert!(comms[1].inter_node().is_none());

    let mut set = JoinSet::new();
    for (r, comm) in comms.iter().enumerate() {
        let c = Arc::clone(comm);
        set.spawn(async move {
            let adapter = CpuAdapter;

            // Hierarchical Sum all_reduce: (1 + 2 + 3 + 4) = 10, (2 + 4 + 6 + 8) = 20.
            let base = (r + 1) as f32;
            let mut sum_buf = [base, base * 2.0];
            // SAFETY: Valid stack slice held across the collective await.
            unsafe {
                c.all_reduce(
                    sum_buf.as_mut_ptr() as u64,
                    sum_buf.len(),
                    DataType::F32,
                    ReduceOp::Sum,
                    &adapter,
                )
                .await
                .unwrap();
            }
            assert_eq!(sum_buf, [10.0, 20.0]);

            // Hierarchical Avg all_reduce: (10, 20) / 4 = (2.5, 5.0).
            let mut avg_buf = [base, base * 2.0];
            // SAFETY: Valid stack slice held across the collective await.
            unsafe {
                c.all_reduce(
                    avg_buf.as_mut_ptr() as u64,
                    avg_buf.len(),
                    DataType::F32,
                    ReduceOp::Avg,
                    &adapter,
                )
                .await
                .unwrap();
            }
            assert_eq!(avg_buf, [2.5, 5.0]);

            // Hierarchical broadcast from non-lead rank 3 on node-1.
            let mut bcast_buf = if r == 3 {
                [77.0_f32, 88.0, 99.0]
            } else {
                [0.0; 3]
            };
            // SAFETY: Valid stack slice held across the collective await.
            unsafe {
                c.broadcast(
                    bcast_buf.as_mut_ptr() as u64,
                    bcast_buf.len(),
                    DataType::F32,
                    Rank(3),
                    &adapter,
                )
                .await
                .unwrap();
            }
            assert_eq!(bcast_buf, [77.0, 88.0, 99.0]);

            // Hierarchical reduce to non-lead rank 1 on node-0.
            let mut red_buf = [base, base * 3.0];
            // SAFETY: Valid stack slice held across the collective await.
            unsafe {
                c.reduce(
                    red_buf.as_mut_ptr() as u64,
                    red_buf.len(),
                    DataType::F32,
                    ReduceOp::Sum,
                    Rank(1),
                    &adapter,
                )
                .await
                .unwrap();
            }
            if r == 1 {
                assert_eq!(red_buf, [10.0, 30.0]);
            }

            // Hierarchical all_gather across uniform 2x2 cluster.
            let send = [r as i32 * 10 + 1, r as i32 * 10 + 2];
            let mut gathered = [0i32; 8];
            // SAFETY: Valid stack slices held across the collective await.
            unsafe {
                c.all_gather(
                    send.as_ptr() as u64,
                    gathered.as_mut_ptr() as u64,
                    send.len(),
                    DataType::I32,
                    &adapter,
                )
                .await
                .unwrap();
            }
            assert_eq!(gathered, [1, 2, 11, 12, 21, 22, 31, 32]);

            // Two-level barrier.
            c.barrier().await.unwrap();
        });
    }
    while let Some(res) = tokio::time::timeout(TEST_TIMEOUT, set.join_next())
        .await
        .unwrap()
    {
        res.unwrap();
    }

    assert!(node0_gpu.reduce_calls() > 0);
    assert!(node0_gpu.broadcast_calls() > 0);
    assert!(node0_gpu.all_gather_calls() > 0);
    assert!(node0_gpu.barrier_calls() > 0);
    assert!(node1_gpu.reduce_calls() > 0);
    assert!(node1_gpu.broadcast_calls() > 0);

    drop(comms);
    shutdown_worlds(&worlds).await;
}
