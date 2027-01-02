//! End-to-end integration tests for `nexar-rdma` mesh bootstrap over `nexar-sim`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use cyphr_core::{OsCsprng, ResourceLimits};
use cyphr_identity::{PeerIdentityVerifier, TrustPolicy};
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::{ClusterCa, LeafCertRequest};
use nexar_cluster::{
    ClusterConfig, Communicator, DiscoveryProvider, DiscoveryRequest, PeerDescriptor, Rank,
    StaticDiscovery, TopologyStrategy,
};
use nexar_core::{DialTarget, NexarError, PeerAddr, Transport, TransportProfile};
use nexar_rdma::{
    LoopbackRdmaDevice, RdmaMeshConfig, discover_devices, establish_rdma_mesh, loopback_pair,
};
use nexar_sim::{SimNetwork, SimTransport};
use nexar_transport::{RevocationHub, TlsConfig, TlsIdentity, current_unix_secs};
use tokio::task::JoinSet;

const TEST_TIMEOUT: Duration = Duration::from_secs(10);

fn dummy_tls_config() -> Arc<TlsConfig> {
    let now = current_unix_secs();
    let ca = ClusterCa::generate(
        "rdma-sim-ca",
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
    let net = SimNetwork::new(99);
    let tls = dummy_tls_config();
    let mut transports: Vec<SimTransport> = Vec::with_capacity(n as usize);
    let mut peers: Vec<PeerDescriptor> = Vec::with_capacity(n as usize);
    for r in 0..n {
        let name = format!("rdma-node-{r}");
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
            local_addr: PeerAddr::Sim(format!("rdma-node-{r}")),
            expected_world_size: n,
            preferred_rank: Some(Rank(r)),
            timeout: TEST_TIMEOUT,
        };
        let cfg = ClusterConfig {
            topology: TopologyStrategy::Ring,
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

fn build_loopback_matrix(n: u32) -> Vec<BTreeMap<Rank, Arc<LoopbackRdmaDevice>>> {
    let mut maps: Vec<BTreeMap<Rank, Arc<LoopbackRdmaDevice>>> =
        (0..n).map(|_| BTreeMap::new()).collect();
    for i in 0..n {
        for j in (i + 1)..n {
            let (dev_i, dev_j) = loopback_pair(format!("rdma-{i}-{j}"), format!("rdma-{j}-{i}"));
            maps[i as usize].insert(Rank(j), Arc::new(dev_i));
            maps[j as usize].insert(Rank(i), Arc::new(dev_j));
        }
    }
    maps
}

#[tokio::test]
async fn establish_rdma_mesh_transfers_bulk_and_shuts_down() {
    let _ = discover_devices();

    let n = 3u32;
    let comms = form_sim_cluster("rdma-mesh", n).await;
    let mut device_maps = build_loopback_matrix(n);

    let cfg = RdmaMeshConfig {
        port_num: 1,
        max_msg_bytes: 64 * 1024,
        ..RdmaMeshConfig::default()
    };

    let mut join = JoinSet::new();
    for r in 0..n {
        let comm = Arc::clone(&comms[r as usize]);
        let mut map = std::mem::take(&mut device_maps[r as usize]);
        join.spawn(async move {
            let count = establish_rdma_mesh(&comm, cfg, |peer| {
                map.remove(&peer)
                    .ok_or_else(|| NexarError::InvalidConfig(format!("missing device for {peer}")))
            })
            .await
            .unwrap();
            assert_eq!(count, (n - 1) as usize);
        });
    }
    while let Some(res) = tokio::time::timeout(TEST_TIMEOUT, join.join_next())
        .await
        .unwrap()
    {
        res.unwrap();
    }

    // Verify typed BulkAccelerator registration without Any downcasting.
    let accel_0_to_2 = comms[0].accelerator_for(Rank(2)).unwrap();
    let accel_2_to_0 = comms[2].accelerator_for(Rank(0)).unwrap();
    assert_eq!(accel_0_to_2.name(), "rdma");
    assert!(accel_0_to_2.supports_zero_copy());
    assert_eq!(accel_2_to_0.name(), "rdma");

    // Bidirectional and out-of-order tagged bulk transfers.
    let payload_a = Bytes::from(vec![0xABu8; 4096]);
    let payload_b = Bytes::from_static(b"reply-over-rdma");
    let payload_empty = Bytes::new();

    let tx_a = Arc::clone(&accel_0_to_2);
    let rx_a = Arc::clone(&accel_2_to_0);
    let pa = payload_a.clone();
    let pb = payload_b.clone();
    let pe = payload_empty.clone();

    tokio::time::timeout(TEST_TIMEOUT, async move {
        tx_a.send_bulk(200, pa.clone()).await.unwrap();
        tx_a.send_bulk(100, pe.clone()).await.unwrap();
        let got_empty = rx_a.recv_bulk(100, 64).await.unwrap();
        let got_large = rx_a.recv_bulk(200, 8192).await.unwrap();
        assert_eq!(got_empty, pe);
        assert_eq!(got_large, pa);

        let (s_res, r_res) = tokio::join!(rx_a.send_bulk(300, pb.clone()), tx_a.recv_bulk(300, 64));
        s_res.unwrap();
        assert_eq!(r_res.unwrap(), pb);
    })
    .await
    .unwrap();

    // Oversized send is rejected with FrameTooLarge.
    let err = accel_0_to_2
        .send_bulk(999, Bytes::from(vec![0u8; 64 * 1024 + 1]))
        .await
        .unwrap_err();
    assert!(err.is_frame_too_large());

    // Coordinated communicator shutdown also shuts down attached accelerators.
    let mut shut = JoinSet::new();
    for comm in &comms {
        let c = Arc::clone(comm);
        shut.spawn(async move {
            c.shutdown().await.unwrap();
        });
    }
    while let Some(res) = tokio::time::timeout(TEST_TIMEOUT, shut.join_next())
        .await
        .unwrap()
    {
        res.unwrap();
    }

    let post_err = accel_0_to_2
        .send_bulk(1, Bytes::from_static(b"after-close"))
        .await
        .unwrap_err();
    assert!(matches!(post_err, NexarError::Closed));
}
