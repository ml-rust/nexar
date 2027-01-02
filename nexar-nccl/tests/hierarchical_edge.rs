//! Edge-case integration tests for `nexar-nccl` topology ordering and `reduce_scatter`.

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
use nexar_core::{DialTarget, NexarError, PeerAddr, Transport, TransportProfile};
use nexar_nccl::{HierarchicalComm, MockGpuCluster, form_hierarchical_comm};
use nexar_sim::{SimNetwork, SimTransport};
use nexar_transport::{RevocationHub, TlsConfig, TlsIdentity, current_unix_secs};
use tokio::task::JoinSet;

const TEST_TIMEOUT: Duration = Duration::from_secs(10);

fn dummy_tls_config() -> Arc<TlsConfig> {
    let now = current_unix_secs();
    let ca = ClusterCa::generate(
        "nccl-edge-ca",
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
    let net = SimNetwork::new(4041);
    let tls = dummy_tls_config();
    let mut transports: Vec<SimTransport> = Vec::with_capacity(n as usize);
    let mut peers: Vec<PeerDescriptor> = Vec::with_capacity(n as usize);
    for r in 0..n {
        let name = format!("nccl-edge-{r}");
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
            local_addr: PeerAddr::Sim(format!("nccl-edge-{r}")),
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
async fn non_contiguous_uniform_all_gather_and_non_mutating_reduce_scatter() {
    // Interleaved nodes: node-a holds ranks [0, 2], node-b holds ranks [1, 3].
    let worlds = form_sim_cluster("nccl-interleaved", 4).await;
    let node_a = MockGpuCluster::new(2);
    let node_b = MockGpuCluster::new(2);

    let mut form_set = JoinSet::new();
    for (r, world) in worlds.iter().enumerate() {
        let w = Arc::clone(world);
        let (node_name, gpu) = if r % 2 == 0 {
            ("node-a", node_a.backend(r / 2).unwrap())
        } else {
            ("node-b", node_b.backend(r / 2).unwrap())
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

    let mut set = JoinSet::new();
    for (r, comm) in comms.iter().enumerate() {
        let c = Arc::clone(comm);
        set.spawn(async move {
            let adapter = CpuAdapter;

            // Global rank ordering must be [0, 1, 2, 3], not [0, 2, 1, 3].
            let send = [r as i32 * 100 + 1, r as i32 * 100 + 2];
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
            assert_eq!(gathered, [1, 2, 101, 102, 201, 202, 301, 302]);

            // Multi-node reduce_scatter (Sum and Avg) must not mutate send_buf.
            let base = (r + 1) as f32;
            let rs_send = [base, base * 2.0, base * 3.0, base * 4.0];
            let rs_orig = rs_send;
            let mut rs_recv = [0.0_f32; 1];
            // SAFETY: Valid stack slices held across the collective await.
            unsafe {
                c.reduce_scatter(
                    rs_send.as_ptr() as u64,
                    rs_recv.as_mut_ptr() as u64,
                    1,
                    DataType::F32,
                    ReduceOp::Sum,
                    &adapter,
                )
                .await
                .unwrap();
            }
            assert_eq!(rs_send, rs_orig);
            assert_eq!(rs_recv, [10.0 * (r + 1) as f32]);

            let mut rs_avg = [0.0_f32; 1];
            // SAFETY: Valid stack slices held across the collective await.
            unsafe {
                c.reduce_scatter(
                    rs_send.as_ptr() as u64,
                    rs_avg.as_mut_ptr() as u64,
                    1,
                    DataType::F32,
                    ReduceOp::Avg,
                    &adapter,
                )
                .await
                .unwrap();
            }
            assert_eq!(rs_send, rs_orig);
            assert_eq!(rs_avg, [2.5 * (r + 1) as f32]);
        });
    }
    while let Some(res) = tokio::time::timeout(TEST_TIMEOUT, set.join_next())
        .await
        .unwrap()
    {
        res.unwrap();
    }

    drop(comms);
    shutdown_worlds(&worlds).await;
}

#[tokio::test]
async fn non_uniform_all_gather_returns_invalid_config() {
    // Non-uniform: node-0 has ranks [0, 1], node-1 has rank [2].
    let worlds = form_sim_cluster("nccl-nonuniform", 3).await;
    let node0 = MockGpuCluster::new(2);
    let node1 = MockGpuCluster::new(1);

    let mut form_set = JoinSet::new();
    for (r, world) in worlds.iter().enumerate() {
        let w = Arc::clone(world);
        let (node_name, gpu) = if r < 2 {
            ("node-0", node0.backend(r).unwrap())
        } else {
            ("node-1", node1.backend(0).unwrap())
        };
        form_set.spawn(async move {
            let hc = form_hierarchical_comm(w, node_name, gpu).await.unwrap();
            (r, Arc::new(hc))
        });
    }
    let mut comms = vec![None; 3];
    while let Some(res) = tokio::time::timeout(TEST_TIMEOUT, form_set.join_next())
        .await
        .unwrap()
    {
        let (r, hc) = res.unwrap();
        comms[r] = Some(hc);
    }
    let comms: Vec<Arc<HierarchicalComm>> = comms.into_iter().map(Option::unwrap).collect();

    let adapter = CpuAdapter;
    let send = [1i32];
    let mut recv = [0i32; 3];
    // SAFETY: Valid stack slices; call returns InvalidConfig before touching buffers.
    let err = unsafe {
        comms[0]
            .all_gather(
                send.as_ptr() as u64,
                recv.as_mut_ptr() as u64,
                1,
                DataType::I32,
                &adapter,
            )
            .await
            .unwrap_err()
    };
    assert!(matches!(err, NexarError::InvalidConfig(_)));

    drop(comms);
    shutdown_worlds(&worlds).await;
}
