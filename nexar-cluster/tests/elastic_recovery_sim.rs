//! Integration tests for fault recovery and elastic join/leave transitions on `nexar-sim`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use cyphr_core::{OsCsprng, ResourceLimits};
use cyphr_identity::{PeerIdentityVerifier, TrustPolicy};
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::{ClusterCa, LeafCertRequest};
use nexar_cluster::{
    Checkpoint, ClusterConfig, Communicator, DiscoveryProvider, DiscoveryRequest,
    ElasticController, ElasticMembershipChange, FailureDetector, PeerDescriptor, Rank,
    RecoveryPolicy, ReduceOp, StaticDiscovery, TopologyStrategy,
};
use nexar_core::{DialTarget, PeerAddr, Transport, TransportProfile};
use nexar_sim::{SimNetwork, SimTransport};
use nexar_transport::{RevocationHub, TlsConfig, TlsIdentity, current_unix_secs};
use tokio::task::JoinSet;

const TEST_TIMEOUT: Duration = Duration::from_secs(10);

fn dummy_tls_config() -> Arc<TlsConfig> {
    let now = current_unix_secs();
    let ca = ClusterCa::generate(
        "elastic-ca",
        KeyAlgorithm::Ed25519,
        now - 60,
        now + 3600,
        &OsCsprng,
    )
    .unwrap();
    let req = LeafCertRequest::new("elastic.local", now - 60, now + 3600)
        .with_dns_san("elastic.local")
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

fn cluster_cfg(topology: TopologyStrategy) -> ClusterConfig {
    ClusterConfig {
        topology,
        handshake_timeout: TEST_TIMEOUT,
        io_timeout: TEST_TIMEOUT,
        transport_profile: TransportProfile::Datacenter,
        ..ClusterConfig::default()
    }
}

async fn setup_cluster(
    cluster_id: &str,
    n: u32,
    topology: TopologyStrategy,
    seed: u64,
) -> (
    SimNetwork,
    Arc<TlsConfig>,
    Vec<SimTransport>,
    Vec<PeerDescriptor>,
    Vec<Arc<Communicator>>,
) {
    let net = SimNetwork::new(seed);
    let tls = dummy_tls_config();
    let mut transports = Vec::with_capacity(n as usize);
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

    let cfg = cluster_cfg(topology);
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
        set.spawn(async move {
            let m = disc.discover(&req).await.unwrap();
            (r, Arc::new(Communicator::form(tx, m, cfg).await.unwrap()))
        });
    }
    let mut comms = vec![None; n as usize];
    while let Some(res) = set.join_next().await {
        let (r, c) = res.unwrap();
        comms[r as usize] = Some(c);
    }
    let comms = comms.into_iter().map(Option::unwrap).collect();
    (net, tls, transports, peers, comms)
}

async fn verify_all_reduce_sum(comms: &[Arc<Communicator>], expected_sum: f32) {
    let mut set = JoinSet::new();
    for c in comms {
        let c = Arc::clone(c);
        set.spawn(async move {
            let send = vec![(c.rank().get() + 1) as f32; 8];
            let mut recv = vec![0.0_f32; 8];
            c.all_reduce_slice(&send, &mut recv, ReduceOp::Sum)
                .await
                .unwrap();
            recv
        });
    }
    while let Some(res) = tokio::time::timeout(TEST_TIMEOUT, set.join_next())
        .await
        .unwrap()
    {
        assert_eq!(res.unwrap(), vec![expected_sum; 8]);
    }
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
async fn fault_recovery_detects_dead_rank_verifies_checkpoint_and_shrinks() {
    let (net, tls, transports, _peers, comms) =
        setup_cluster("recover-4to3", 4, TopologyStrategy::FullMesh, 301).await;

    // Simulate crash of rank 2.
    net.kill_node_connections("node-2");
    comms[2].close_local_now();
    tokio::time::sleep(Duration::from_millis(30)).await;

    // Every survivor detects Rank(2) via FailureDetector.
    let detector = FailureDetector::new(Duration::from_millis(250));
    for r in [0usize, 1, 3] {
        let failed = detector.detect_failures(&comms[r]).await;
        assert_eq!(failed, vec![Rank(2)], "survivor {r} failed list mismatch");
    }

    let checkpoint = Checkpoint::new(
        comms[0].epoch(),
        comms[0].membership_snapshot(),
        Bytes::from_static(b"model-step-42"),
    );
    checkpoint.verify().unwrap();

    // Survivors recover via ExcludeAndShrink -> fresh 3-rank cluster at epoch 1.
    let cfg = cluster_cfg(TopologyStrategy::FullMesh);
    let mut set = JoinSet::new();
    for r in [0usize, 1, 3] {
        let old = Arc::clone(&comms[r]);
        let tx: Arc<dyn Transport> = Arc::new(transports[r].clone());
        let tls_ref = Arc::clone(&tls);
        let cp = checkpoint.clone();
        set.spawn(async move {
            let rebuilt = old
                .recover_from_failure(
                    tx,
                    tls_ref,
                    cfg,
                    &RecoveryPolicy::ExcludeAndShrink,
                    &[Rank(2)],
                    Some(&cp),
                )
                .await
                .unwrap();
            Arc::new(rebuilt)
        });
    }
    let mut survivors = Vec::with_capacity(3);
    while let Some(res) = tokio::time::timeout(TEST_TIMEOUT, set.join_next())
        .await
        .unwrap()
    {
        let c = res.unwrap();
        assert_eq!(c.world_size(), 3);
        assert_eq!(c.epoch(), 1);
        survivors.push(c);
    }

    verify_all_reduce_sum(&survivors, 6.0).await;
    shutdown_all(&survivors).await;
}

#[tokio::test]
async fn elastic_join_grows_cluster_from_three_to_four_ranks() {
    let (net, tls, transports, peers, comms) =
        setup_cluster("elastic-join", 3, TopologyStrategy::FullMesh, 302).await;

    let tx3 = net.transport("node-3");
    let peer3 = PeerDescriptor {
        rank: Rank(3),
        peer_id: tx3.claims().peer_id,
        addr: DialTarget::Sim("node-3".into()),
        server_name: None,
    };
    let cp = Checkpoint::new(0, peers.clone(), Bytes::from_static(b"ckpt-before-join"));
    let controller = ElasticController::new(TEST_TIMEOUT);
    let cfg = cluster_cfg(TopologyStrategy::FullMesh);

    let mut set = JoinSet::new();
    for r in 0..3usize {
        let old = Arc::clone(&comms[r]);
        let tx: Arc<dyn Transport> = Arc::new(transports[r].clone());
        let tls_ref = Arc::clone(&tls);
        let change = ElasticMembershipChange::Join(peer3.clone());
        let cp_ref = cp.clone();
        set.spawn(async move {
            let rebuilt = controller
                .transition(&old, tx, tls_ref, cfg, change, Some(&cp_ref))
                .await
                .unwrap()
                .unwrap();
            Arc::new(rebuilt)
        });
    }

    let join_tx: Arc<dyn Transport> = Arc::new(tx3);
    let join_tls = Arc::clone(&tls);
    set.spawn(async move {
        let joined = controller
            .join_new_member(join_tx, join_tls, cfg, "elastic-join", peers, peer3, 1)
            .await
            .unwrap();
        Arc::new(joined)
    });

    let mut next_comms = Vec::with_capacity(4);
    while let Some(res) = tokio::time::timeout(TEST_TIMEOUT, set.join_next())
        .await
        .unwrap()
    {
        let c = res.unwrap();
        assert_eq!(c.world_size(), 4);
        assert_eq!(c.epoch(), 1);
        next_comms.push(c);
    }

    verify_all_reduce_sum(&next_comms, 10.0).await;
    shutdown_all(&next_comms).await;
}

#[tokio::test]
async fn elastic_graceful_leave_shrinks_cluster_from_four_to_three_ranks() {
    let (_net, tls, transports, peers, comms) =
        setup_cluster("elastic-leave", 4, TopologyStrategy::FullMesh, 303).await;

    let cp = Checkpoint::new(0, peers, Bytes::from_static(b"ckpt-before-leave"));
    let controller = ElasticController::new(TEST_TIMEOUT);
    let cfg = cluster_cfg(TopologyStrategy::FullMesh);

    let mut set = JoinSet::new();
    for r in 0..4usize {
        let old = Arc::clone(&comms[r]);
        let tx: Arc<dyn Transport> = Arc::new(transports[r].clone());
        let tls_ref = Arc::clone(&tls);
        let cp_ref = cp.clone();
        set.spawn(async move {
            let res = controller
                .transition(
                    &old,
                    tx,
                    tls_ref,
                    cfg,
                    ElasticMembershipChange::Leave(Rank(3)),
                    Some(&cp_ref),
                )
                .await
                .unwrap();
            (r, res.map(Arc::new))
        });
    }

    let mut survivors = Vec::with_capacity(3);
    while let Some(res) = tokio::time::timeout(TEST_TIMEOUT, set.join_next())
        .await
        .unwrap()
    {
        let (r, maybe_comm) = res.unwrap();
        if r == 3 {
            assert!(maybe_comm.is_none());
        } else {
            let c = maybe_comm.unwrap();
            assert_eq!(c.world_size(), 3);
            assert_eq!(c.epoch(), 1);
            survivors.push(c);
        }
    }

    verify_all_reduce_sum(&survivors, 6.0).await;
    shutdown_all(&survivors).await;
}

#[tokio::test]
async fn fault_recovery_replace_spare_preserves_world_size() {
    let (net, tls, transports, _peers, comms) =
        setup_cluster("recover-spare", 3, TopologyStrategy::FullMesh, 304).await;

    let spare_tx = net.transport("spare-node");
    let spare_peer = PeerDescriptor {
        rank: Rank(0),
        peer_id: spare_tx.claims().peer_id,
        addr: DialTarget::Sim("spare-node".into()),
        server_name: None,
    };

    // Crash rank 1.
    net.kill_node_connections("node-1");
    comms[1].close_local_now();
    tokio::time::sleep(Duration::from_millis(30)).await;

    let mut new_peers = comms[0].membership_snapshot();
    let mut replaced = spare_peer.clone();
    replaced.rank = Rank(1);
    new_peers[1] = replaced;

    let cfg = cluster_cfg(TopologyStrategy::FullMesh);
    let mut set = JoinSet::new();
    for r in [0usize, 2] {
        let old = Arc::clone(&comms[r]);
        let tx: Arc<dyn Transport> = Arc::new(transports[r].clone());
        let tls_ref = Arc::clone(&tls);
        let policy = RecoveryPolicy::ReplaceSpare {
            spares: vec![spare_peer.clone()],
        };
        set.spawn(async move {
            let rebuilt = old
                .recover_from_failure(tx, tls_ref, cfg, &policy, &[Rank(1)], None)
                .await
                .unwrap();
            Arc::new(rebuilt)
        });
    }
    let spare_dyn: Arc<dyn Transport> = Arc::new(spare_tx);
    let spare_tls = Arc::clone(&tls);
    set.spawn(async move {
        let m = nexar_cluster::ClusterMembership::new(
            "recover-spare",
            3,
            Rank(1),
            new_peers,
            spare_tls,
        )
        .unwrap();
        Arc::new(
            Communicator::form_with_epoch(spare_dyn, m, cfg, 1)
                .await
                .unwrap(),
        )
    });

    let mut rebuilt = Vec::with_capacity(3);
    while let Some(res) = tokio::time::timeout(TEST_TIMEOUT, set.join_next())
        .await
        .unwrap()
    {
        let c = res.unwrap();
        assert_eq!(c.world_size(), 3);
        assert_eq!(c.epoch(), 1);
        rebuilt.push(c);
    }

    verify_all_reduce_sum(&rebuilt, 6.0).await;
    shutdown_all(&rebuilt).await;
}
