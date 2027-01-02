//! Integration tests for raw-pointer APIs, compressed all-reduce, and concurrent splits.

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
    ClusterConfig, Communicator, CpuAdapter, DataType, DiscoveryProvider, DiscoveryRequest,
    NoCompression, PeerDescriptor, RandomK, Rank, ReduceOp, StaticDiscovery, TopK,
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
        "colex-ca",
        KeyAlgorithm::Ed25519,
        now - 60,
        now + 3600,
        &OsCsprng,
    )
    .unwrap();
    let req = LeafCertRequest::new("colex.local", now - 60, now + 3600)
        .with_dns_san("colex.local")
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

#[tokio::test]
async fn raw_pointer_apis_and_compressed_all_reduce() {
    let comms = form_cluster("col-raw-comp", 4, TopologyStrategy::Ring, 77).await;

    let mut set = JoinSet::new();
    for c in &comms {
        let c = Arc::clone(c);
        set.spawn(async move {
            let adapter = CpuAdapter;
            let r = c.rank().get();
            let send_ar = [(r + 1) as f32; 4];
            let mut recv_ar = vec![0.0_f32; 4];
            let mut bcast = if r == 0 { [7.0_f64, 8.0] } else { [0.0, 0.0] };
            let red_in = [(r + 1) as i32];
            let mut red_out = [0_i32; 1];
            let ag_in = [r];
            let mut ag_out = [0u32; 4];
            let mut rs_out = [0u32; 1];
            let mut sc_out = [0u32; 1];
            let mut ga_out = [0u32; 4];
            let a2a_in = [r * 10, r * 10 + 1, r * 10 + 2, r * 10 + 3];
            let mut a2a_out = [0u32; 4];
            let mut scan_out = [0u32; 1];
            let mut escan_out = [0u32; 1];
            // SAFETY: Valid stack-owned buffers with exact lengths for world_size = 4.
            unsafe {
                c.all_reduce_raw(
                    send_ar.as_ptr().cast(),
                    recv_ar.as_mut_ptr().cast(),
                    4,
                    DataType::F32,
                    ReduceOp::Sum,
                    &adapter,
                )
                .await
                .unwrap();
                c.broadcast_raw(
                    bcast.as_mut_ptr().cast(),
                    2,
                    DataType::F64,
                    Rank::ROOT,
                    &adapter,
                )
                .await
                .unwrap();
                c.reduce_raw(
                    red_in.as_ptr().cast(),
                    red_out.as_mut_ptr().cast(),
                    1,
                    DataType::I32,
                    ReduceOp::Sum,
                    Rank::ROOT,
                    &adapter,
                )
                .await
                .unwrap();
                c.all_gather_raw(
                    ag_in.as_ptr().cast(),
                    ag_out.as_mut_ptr().cast(),
                    1,
                    DataType::U32,
                    &adapter,
                )
                .await
                .unwrap();
                c.reduce_scatter_raw(
                    ag_out.as_ptr().cast(),
                    rs_out.as_mut_ptr().cast(),
                    1,
                    DataType::U32,
                    ReduceOp::Sum,
                    &adapter,
                )
                .await
                .unwrap();
                c.scatter_raw(
                    ag_out.as_ptr().cast(),
                    sc_out.as_mut_ptr().cast(),
                    1,
                    DataType::U32,
                    Rank::ROOT,
                    &adapter,
                )
                .await
                .unwrap();
                c.gather_raw(
                    ag_in.as_ptr().cast(),
                    ga_out.as_mut_ptr().cast(),
                    1,
                    DataType::U32,
                    Rank::ROOT,
                    &adapter,
                )
                .await
                .unwrap();
                c.all_to_all_raw(
                    a2a_in.as_ptr().cast(),
                    a2a_out.as_mut_ptr().cast(),
                    1,
                    DataType::U32,
                    &adapter,
                )
                .await
                .unwrap();
                c.scan_raw(
                    ag_in.as_ptr().cast(),
                    scan_out.as_mut_ptr().cast(),
                    1,
                    DataType::U32,
                    ReduceOp::Sum,
                    &adapter,
                )
                .await
                .unwrap();
                c.exclusive_scan_raw(
                    ag_in.as_ptr().cast(),
                    escan_out.as_mut_ptr().cast(),
                    1,
                    DataType::U32,
                    ReduceOp::Sum,
                    &adapter,
                )
                .await
                .unwrap();
            }
            assert_eq!(recv_ar, vec![10.0_f32; 4]);
            assert_eq!(bcast, [7.0, 8.0]);
            if r == 0 {
                assert_eq!(red_out[0], 10);
                assert_eq!(ga_out, [0, 1, 2, 3]);
            }
            assert_eq!(ag_out, [0, 1, 2, 3]);
            assert_eq!(rs_out, [r * 4]);
            assert_eq!(sc_out, [r]);
            assert_eq!(a2a_out, [r, 10 + r, 20 + r, 30 + r]);
            assert_eq!(scan_out, [r * (r + 1) / 2]);
            assert_eq!(escan_out, [if r == 0 { 0 } else { (r - 1) * r / 2 }]);
        });
    }
    while let Some(r) = set.join_next().await {
        r.unwrap();
    }

    for kind in 0..3u8 {
        let mut set = JoinSet::new();
        for c in &comms {
            let c = Arc::clone(c);
            set.spawn(async move {
                let input = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
                let mut out = vec![0.0_f32; input.len()];
                match kind {
                    0 => c
                        .compressed_all_reduce(&input, &mut out, ReduceOp::Sum, &mut NoCompression)
                        .await
                        .unwrap(),
                    1 => c
                        .compressed_all_reduce(
                            &input,
                            &mut out,
                            ReduceOp::Sum,
                            &mut TopK::new(0.25).unwrap(),
                        )
                        .await
                        .unwrap(),
                    _ => c
                        .compressed_all_reduce(
                            &input,
                            &mut out,
                            ReduceOp::Avg,
                            &mut RandomK::new(0.5, 42).unwrap(),
                        )
                        .await
                        .unwrap(),
                }
                out
            });
        }
        let mut first = None;
        while let Some(r) = set.join_next().await {
            let got = r.unwrap();
            match &first {
                None => {
                    if kind == 0 {
                        assert_eq!(got, vec![4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0]);
                    }
                    first = Some(got);
                }
                Some(prev) => assert_eq!(&got, prev),
            }
        }
    }

    shutdown_all(&comms).await;
}

#[tokio::test]
async fn sub_communicator_concurrent_collectives_do_not_interfere() {
    let comms = form_cluster("col-split", 4, TopologyStrategy::Ring, 91).await;
    let mut split_set = JoinSet::new();
    for c in &comms {
        let c = Arc::clone(c);
        split_set.spawn(async move {
            let r = c.rank().get();
            let sub = c.split(Some(r % 2), r as i32).await.unwrap().unwrap();
            (r, Arc::new(sub))
        });
    }
    let mut subs = vec![None; 4];
    while let Some(res) = split_set.join_next().await {
        let (r, s) = res.unwrap();
        subs[r as usize] = Some(s);
    }
    let subs: Vec<Arc<Communicator>> = subs.into_iter().map(Option::unwrap).collect();

    let mut run_set = JoinSet::new();
    for (global_r, sub) in subs.into_iter().enumerate() {
        run_set.spawn(async move {
            let color = global_r % 2;
            let val = if color == 0 { 10.0_f32 } else { 100.0_f32 };
            for _ in 0..8 {
                let mut out = [0.0_f32; 4];
                sub.all_reduce_slice(&[val; 4], &mut out, ReduceOp::Sum)
                    .await
                    .unwrap();
                assert_eq!(out, [val * 2.0; 4]);
            }
        });
    }
    while let Some(r) = tokio::time::timeout(TEST_TIMEOUT, run_set.join_next())
        .await
        .unwrap()
    {
        r.unwrap();
    }

    shutdown_all(&comms).await;
}

#[tokio::test]
async fn sub_comm_rejects_shrink_and_elastic_transition() {
    let net = SimNetwork::new(92);
    let tls = dummy_tls_config();
    let tx0 = net.transport("sub-0");
    let tx1 = net.transport("sub-1");
    let peers = vec![
        PeerDescriptor {
            rank: Rank(0),
            peer_id: tx0.claims().peer_id,
            addr: DialTarget::Sim("sub-0".into()),
            server_name: None,
        },
        PeerDescriptor {
            rank: Rank(1),
            peer_id: tx1.claims().peer_id,
            addr: DialTarget::Sim("sub-1".into()),
            server_name: None,
        },
    ];
    let cfg = ClusterConfig {
        topology: TopologyStrategy::FullMesh,
        handshake_timeout: TEST_TIMEOUT,
        io_timeout: TEST_TIMEOUT,
        transport_profile: TransportProfile::Datacenter,
        ..ClusterConfig::default()
    };
    let d0 = StaticDiscovery::new("sub-guard", 2, Rank(0), peers.clone(), Arc::clone(&tls));
    let d1 = StaticDiscovery::new("sub-guard", 2, Rank(1), peers.clone(), Arc::clone(&tls));
    let r0 = DiscoveryRequest {
        cluster_id: "sub-guard".into(),
        local_peer_id: peers[0].peer_id,
        local_addr: PeerAddr::Sim("sub-0".into()),
        expected_world_size: 2,
        preferred_rank: Some(Rank(0)),
        timeout: TEST_TIMEOUT,
    };
    let r1 = DiscoveryRequest {
        cluster_id: "sub-guard".into(),
        local_peer_id: peers[1].peer_id,
        local_addr: PeerAddr::Sim("sub-1".into()),
        expected_world_size: 2,
        preferred_rank: Some(Rank(1)),
        timeout: TEST_TIMEOUT,
    };
    let (c0, c1) = tokio::join!(
        async {
            Communicator::form(Arc::new(tx0.clone()), d0.discover(&r0).await.unwrap(), cfg)
                .await
                .unwrap()
        },
        async {
            Communicator::form(Arc::new(tx1), d1.discover(&r1).await.unwrap(), cfg)
                .await
                .unwrap()
        },
    );
    let (s0, _s1) = tokio::join!(c0.split(Some(7), 0), c1.split(Some(7), 0));
    let sub0 = s0.unwrap().unwrap();
    let tx0_dyn: Arc<dyn Transport> = Arc::new(tx0);
    assert!(
        sub0.shrink_excluding(Arc::clone(&tx0_dyn), Arc::clone(&tls), cfg, &[Rank(1)])
            .await
            .is_err()
    );
    assert!(
        nexar_cluster::ElasticController::new(TEST_TIMEOUT)
            .transition(
                &sub0,
                tx0_dyn,
                tls,
                cfg,
                nexar_cluster::ElasticMembershipChange::Leave(Rank(1)),
                None
            )
            .await
            .is_err()
    );
    let _ = tokio::join!(c0.shutdown(), c1.shutdown());
}
