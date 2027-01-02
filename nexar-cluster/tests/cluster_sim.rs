//! In-memory simulation integration tests for `nexar-cluster`.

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
    ClusterConfig, ClusterMembership, Communicator, DiscoveryProvider, DiscoveryRequest,
    PeerDescriptor, Rank, StaticDiscovery, TopologyStrategy,
};
use nexar_core::{
    BoxFuture, BulkAccelerator, DialTarget, NexarError, PeerAddr, Result, Transport,
    TransportProfile,
};
use nexar_sim::{SimNetwork, SimTransport};
use nexar_transport::{RevocationHub, TlsConfig, TlsIdentity, current_unix_secs};
use tokio::task::JoinSet;

const TEST_TIMEOUT: Duration = Duration::from_secs(10);

struct MockAccelerator(&'static str);

impl BulkAccelerator for MockAccelerator {
    fn name(&self) -> &'static str {
        self.0
    }

    fn send_bulk<'a>(&'a self, _tag: u64, _data: Bytes) -> BoxFuture<'a, Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn recv_bulk<'a>(&'a self, _tag: u64, _max_len: usize) -> BoxFuture<'a, Result<Bytes>> {
        Box::pin(async { Ok(Bytes::from_static(b"accel")) })
    }
}

fn dummy_tls_config() -> Arc<TlsConfig> {
    let now = current_unix_secs();
    let ca = ClusterCa::generate(
        "sim-ca",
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

fn sim_peers(net: &SimNetwork, n: u32) -> (Vec<SimTransport>, Vec<PeerDescriptor>) {
    let mut transports = Vec::with_capacity(n as usize);
    let mut peers = Vec::with_capacity(n as usize);
    for r in 0..n {
        let name = format!("node-{r}");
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
    (transports, peers)
}

async fn form_sim_cluster(
    cluster_id: &str,
    n: u32,
    topology: TopologyStrategy,
) -> Vec<Arc<Communicator>> {
    let net = SimNetwork::new(42);
    let tls = dummy_tls_config();
    let (transports, peers) = sim_peers(&net, n);
    let mut set = JoinSet::new();

    for r in 0..n {
        let tx: Arc<dyn Transport> = Arc::new(transports[r as usize].clone());
        let disc = StaticDiscovery::new(cluster_id, n, Rank(r), peers.clone(), Arc::clone(&tls));
        let cid = cluster_id.to_owned();
        let req = DiscoveryRequest {
            cluster_id: cid,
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
            let membership = disc.discover(&req).await.unwrap();
            let comm = Communicator::form(tx, membership, cfg).await.unwrap();
            (r, Arc::new(comm))
        });
    }

    let mut out = vec![None; n as usize];
    while let Some(res) = set.join_next().await {
        let (r, comm) = res.unwrap();
        out[r as usize] = Some(comm);
    }
    out.into_iter().map(Option::unwrap).collect()
}

async fn shutdown_all(comms: &[Arc<Communicator>]) {
    let mut set = JoinSet::new();
    for comm in comms {
        let c = Arc::clone(comm);
        set.spawn(async move {
            c.shutdown().await.unwrap();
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
async fn static_discovery_validates_membership_invariants() {
    let net = SimNetwork::new(7);
    let tls = dummy_tls_config();
    let (_, peers) = sim_peers(&net, 3);
    let req = DiscoveryRequest {
        cluster_id: "c-static".into(),
        local_peer_id: peers[0].peer_id,
        local_addr: PeerAddr::Sim("node-0".into()),
        expected_world_size: 3,
        preferred_rank: Some(Rank(0)),
        timeout: TEST_TIMEOUT,
    };

    let valid = StaticDiscovery::new("c-static", 3, Rank(0), peers.clone(), Arc::clone(&tls));
    let m = valid.discover(&req).await.unwrap();
    assert_eq!(m.world_size, 3);
    assert_eq!(m.local_rank, Rank(0));

    // Duplicate rank.
    let mut dup_rank = peers.clone();
    dup_rank[2].rank = Rank(1);
    assert!(ClusterMembership::new("c", 3, Rank(0), dup_rank, Arc::clone(&tls)).is_err());

    // Duplicate PeerId.
    let mut dup_peer = peers.clone();
    dup_peer[2].peer_id = dup_peer[0].peer_id;
    assert!(ClusterMembership::new("c", 3, Rank(0), dup_peer, Arc::clone(&tls)).is_err());

    // Non-contiguous ranks.
    let mut gap = peers.clone();
    gap[2].rank = Rank(5);
    assert!(ClusterMembership::new("c", 3, Rank(0), gap, Arc::clone(&tls)).is_err());

    // Missing local rank / out-of-bounds.
    assert!(ClusterMembership::new("c", 3, Rank(3), peers.clone(), Arc::clone(&tls)).is_err());
    assert!(ClusterMembership::new("c", 0, Rank(0), Vec::new(), Arc::clone(&tls)).is_err());
    assert!(ClusterMembership::new("", 3, Rank(0), peers, tls).is_err());
}

#[tokio::test]
async fn all_topologies_form_sparse_sessions_and_route_multi_hop() {
    let n = 6u32;
    let topologies = [
        TopologyStrategy::FullMesh,
        TopologyStrategy::KRegular { degree: 2 },
        TopologyStrategy::Hypercube,
        TopologyStrategy::Ring,
        TopologyStrategy::Tree,
    ];

    for (idx, topo) in topologies.into_iter().enumerate() {
        let cid = format!("topo-{idx}");
        let comms = form_sim_cluster(&cid, n, topo).await;
        assert_eq!(comms.len(), n as usize);

        for comm in &comms {
            let expected_deg = topo.neighbors(comm.rank(), n).unwrap().len();
            assert_eq!(comm.neighbor_count(), expected_deg);
            if matches!(
                topo,
                TopologyStrategy::Ring | TopologyStrategy::Tree | TopologyStrategy::Hypercube
            ) {
                assert!(
                    comm.neighbor_count() < (n - 1) as usize,
                    "expected sparse degree for {topo:?}"
                );
            }
        }

        // Send multi-hop payload from rank 0 -> rank 3 and rank 3 -> rank 0.
        let payload_fwd = Bytes::from(format!("hello-from-0-{idx}"));
        let payload_rev = Bytes::from(format!("reply-from-3-{idx}"));
        let c0 = Arc::clone(&comms[0]);
        let c3 = Arc::clone(&comms[3]);
        let pf = payload_fwd.clone();
        let pr = payload_rev.clone();

        tokio::time::timeout(TEST_TIMEOUT, async move {
            let send_a = c0.send(Rank(3), 77, pf.clone());
            let recv_a = c3.recv(Rank(0), 77);
            let (send_res_a, got_a) = tokio::join!(send_a, recv_a);
            send_res_a.unwrap();
            assert_eq!(got_a.unwrap(), pf);

            let send_b = c3.send_to_rank(Rank(0), 88, pr.clone());
            let recv_b = c0.recv_from_rank(Rank(3), 88);
            let (send_res_b, got_b) = tokio::join!(send_b, recv_b);
            send_res_b.unwrap();
            assert_eq!(got_b.unwrap(), pr);
        })
        .await
        .unwrap();

        // Verify typed BulkAccelerator registry without Any downcasting.
        comms[0]
            .attach_accelerator(Rank(3), Arc::new(MockAccelerator("mock-shm")))
            .unwrap();
        assert_eq!(
            comms[0].accelerator_for(Rank(3)).unwrap().name(),
            "mock-shm"
        );
        assert!(comms[0].accelerator_for(Rank(2)).is_none());

        shutdown_all(&comms).await;
    }
}

#[tokio::test]
async fn split_ordering_exclusion_sequential_epochs_and_shutdown_wakeup() {
    let comms = form_sim_cluster("split-ring", 5, TopologyStrategy::Ring).await;

    // Color 0: ranks 0, 2, 4 with reversed key ordering (key = -(rank)).
    // Color 1: ranks 1, 3.
    // Rank 2 excluded in second split via None.
    let mut set = JoinSet::new();
    for comm in &comms {
        let c = Arc::clone(comm);
        set.spawn(async move {
            let r = c.rank().get();
            let color = Some(r % 2);
            let key = -(r as i32);
            let sub = c.split(color, key).await.unwrap().unwrap();
            (r, sub)
        });
    }
    let mut subs = vec![None; 5];
    while let Some(res) = set.join_next().await {
        let (r, sub) = res.unwrap();
        subs[r as usize] = Some(Arc::new(sub));
    }
    let subs: Vec<Arc<Communicator>> = subs.into_iter().map(Option::unwrap).collect();

    // Verify reversed ordering in color 0: global 4->0, 2->1, 0->2.
    assert_eq!(subs[4].world_size(), 3);
    assert_eq!(subs[4].rank(), Rank(0));
    assert_eq!(subs[2].rank(), Rank(1));
    assert_eq!(subs[0].rank(), Rank(2));
    assert_eq!(subs[1].world_size(), 2);
    assert_eq!(subs[3].rank(), Rank(0));
    assert_eq!(subs[1].rank(), Rank(1));

    // Concurrent traffic on both sub-comms sharing the same root Ring sessions.
    let s4 = Arc::clone(&subs[4]);
    let s0 = Arc::clone(&subs[0]);
    let s3 = Arc::clone(&subs[3]);
    let s1 = Arc::clone(&subs[1]);
    tokio::time::timeout(TEST_TIMEOUT, async move {
        let t1 = tokio::spawn(async move {
            s4.send(Rank(2), 0, Bytes::from_static(b"color0-msg"))
                .await
                .unwrap();
        });
        let t2 = tokio::spawn(async move {
            let got = s0.recv(Rank(0), 0).await.unwrap();
            assert_eq!(got, Bytes::from_static(b"color0-msg"));
        });
        let t3 = tokio::spawn(async move {
            s3.send(Rank(1), 0, Bytes::from_static(b"color1-msg"))
                .await
                .unwrap();
        });
        let t4 = tokio::spawn(async move {
            let got = s1.recv(Rank(0), 0).await.unwrap();
            assert_eq!(got, Bytes::from_static(b"color1-msg"));
        });
        t1.await.unwrap();
        t2.await.unwrap();
        t3.await.unwrap();
        t4.await.unwrap();
    })
    .await
    .unwrap();

    // Sequential split on root with None exclusion for rank 2.
    let mut set2 = JoinSet::new();
    for comm in &comms {
        let c = Arc::clone(comm);
        set2.spawn(async move {
            let color = if c.rank() == Rank(2) { None } else { Some(9) };
            (
                c.rank().get(),
                c.split(color, c.rank().get() as i32).await.unwrap(),
            )
        });
    }
    let mut included = 0usize;
    while let Some(res) = set2.join_next().await {
        let (r, maybe_sub) = res.unwrap();
        if r == 2 {
            assert!(maybe_sub.is_none());
        } else {
            let sub = maybe_sub.unwrap();
            assert_eq!(sub.world_size(), 4);
            included += 1;
        }
    }
    assert_eq!(included, 4);

    // Blocked recv wakes with NexarError::Closed on coordinated shutdown.
    let waiter_comm = Arc::clone(&comms[1]);
    let waiter = tokio::spawn(async move { waiter_comm.recv(Rank(4), 12345).await });
    tokio::time::sleep(Duration::from_millis(20)).await;
    shutdown_all(&comms).await;
    let err = waiter.await.unwrap().unwrap_err();
    assert!(
        matches!(err, NexarError::Closed),
        "expected Closed, got {err:?}"
    );
}
