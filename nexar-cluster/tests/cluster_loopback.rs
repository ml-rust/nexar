//! Loopback QUIC and TCP/TLS integration tests for `nexar-cluster`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::net::{Ipv4Addr, SocketAddr, UdpSocket};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use cyphr_core::{OsCsprng, SecretBytes};
use cyphr_identity::{SpkiPin, TrustPolicy};
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::{ClusterCa, LeafCertRequest};
use nexar_cluster::{
    BootstrapTrust, BoundSeedServer, ClusterConfig, Communicator, DiscoveryProvider,
    DiscoveryRequest, PeerDescriptor, Rank, SeedDiscovery, SeedServerConfig, StaticDiscovery,
    TopologyStrategy, build_tls_config_from_explicit_ca, build_tls_config_from_pinned_spki,
};
use nexar_core::{DialTarget, NexarError, PeerAddr, Transport, TransportProfile};
use nexar_transport::{
    QuicTransport, RevocationHub, TcpTlsTransport, TlsIdentity, current_unix_secs,
};
use tokio::task::JoinSet;

const TEST_TIMEOUT: Duration = Duration::from_secs(15);

fn reserve_distinct_udp_ports(count: usize) -> Vec<SocketAddr> {
    let sockets: Vec<UdpSocket> = (0..count)
        .map(|_| UdpSocket::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))).unwrap())
        .collect();
    sockets.iter().map(|s| s.local_addr().unwrap()).collect()
}

#[tokio::test]
async fn seed_discovery_quic_ring_rejects_bad_token_and_routes_multi_hop() {
    let world_size = 4u32;
    let good_token = b"nexar-cluster-test-token-32bytes";
    let bad_token = b"unauthorized-wrong-token-32bytes";

    let server_trust = BootstrapTrust::InsecureBootstrapToken {
        token: SecretBytes::from_slice(good_token),
        ca_cn: "loopback-cluster-ca".into(),
        key_alg: KeyAlgorithm::Ed25519,
        validity_secs: 3600,
    };
    let seed_cfg = SeedServerConfig::new("quic-ring", world_size, server_trust);
    let bound = BoundSeedServer::bind_tcp(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), seed_cfg)
        .await
        .unwrap();
    let seed_addr = bound.local_addr();
    let seed_state = bound.server();
    let seed_task = tokio::spawn(async move { bound.serve().await });

    // Unauthorized bootstrap attempt must fail with AuthFailed and issue zero certs.
    let bad_trust = BootstrapTrust::InsecureBootstrapToken {
        token: SecretBytes::from_slice(bad_token),
        ca_cn: "loopback-cluster-ca".into(),
        key_alg: KeyAlgorithm::Ed25519,
        validity_secs: 3600,
    };
    let bad_disc =
        SeedDiscovery::tcp(seed_addr, &bad_trust, "rogue.nexar.local", TEST_TIMEOUT).unwrap();
    let bad_req = DiscoveryRequest {
        cluster_id: "quic-ring".into(),
        local_peer_id: cyphr_identity::PeerId::from_spki_sha256([0xAA; 32]),
        local_addr: PeerAddr::Socket(SocketAddr::from((Ipv4Addr::LOCALHOST, 9999))),
        expected_world_size: world_size,
        preferred_rank: Some(Rank(0)),
        timeout: TEST_TIMEOUT,
    };
    let err = bad_disc.discover(&bad_req).await.unwrap_err();
    assert!(
        matches!(err, NexarError::AuthFailed(_)),
        "expected AuthFailed, got {err:?}"
    );
    assert_eq!(seed_state.rejected_auth_count(), 1);
    assert_eq!(seed_state.issued_certs_count(), 0);

    // Legitimate 4-rank discovery over TCP seed coordinator.
    let addrs = reserve_distinct_udp_ports(world_size as usize);
    let mut disc_set = JoinSet::new();
    for r in 0..world_size {
        let trust = BootstrapTrust::InsecureBootstrapToken {
            token: SecretBytes::from_slice(good_token),
            ca_cn: "loopback-cluster-ca".into(),
            key_alg: KeyAlgorithm::Ed25519,
            validity_secs: 3600,
        };
        let disc = SeedDiscovery::tcp(
            seed_addr,
            &trust,
            format!("rank-{r}.nexar.local"),
            TEST_TIMEOUT,
        )
        .unwrap();
        let req = DiscoveryRequest {
            cluster_id: "quic-ring".into(),
            local_peer_id: cyphr_identity::PeerId::from_spki_sha256([r as u8; 32]),
            local_addr: PeerAddr::Socket(addrs[r as usize]),
            expected_world_size: world_size,
            preferred_rank: Some(Rank(r)),
            timeout: TEST_TIMEOUT,
        };
        disc_set.spawn(async move {
            let membership = disc.discover(&req).await.unwrap();
            (membership.local_rank.get(), membership)
        });
    }

    let mut memberships = vec![None; world_size as usize];
    while let Some(res) = disc_set.join_next().await {
        let (r, m) = res.unwrap();
        memberships[r as usize] = Some(m);
    }
    seed_task.await.unwrap().unwrap();
    assert_eq!(seed_state.issued_certs_count(), u64::from(world_size));

    // Form 4-rank Ring over real loopback QuicTransport with PQ-hybrid mTLS 1.3.
    let mut form_set = JoinSet::new();
    for m in memberships.into_iter().map(Option::unwrap) {
        let r = m.local_rank.get();
        let tx: Arc<dyn Transport> = Arc::new(QuicTransport::new((*m.tls_config).clone()));
        let cfg = ClusterConfig {
            topology: TopologyStrategy::Ring,
            handshake_timeout: TEST_TIMEOUT,
            io_timeout: TEST_TIMEOUT,
            transport_profile: TransportProfile::Datacenter,
            ..ClusterConfig::default()
        };
        form_set.spawn(async move {
            let comm = Communicator::form(tx, m, cfg).await.unwrap();
            (r, Arc::new(comm))
        });
    }
    let mut comms = vec![None; world_size as usize];
    while let Some(res) = form_set.join_next().await {
        let (r, comm) = res.unwrap();
        comms[r as usize] = Some(comm);
    }
    let comms: Vec<Arc<Communicator>> = comms.into_iter().map(Option::unwrap).collect();
    for comm in &comms {
        assert_eq!(comm.neighbor_count(), 2);
    }

    // Multi-hop send/recv between non-adjacent ranks 0 <-> 2.
    let c0 = Arc::clone(&comms[0]);
    let c2 = Arc::clone(&comms[2]);
    tokio::time::timeout(TEST_TIMEOUT, async move {
        let (send_res, got) = tokio::join!(
            c0.send(Rank(2), 10, Bytes::from_static(b"quic-ring-hop")),
            c2.recv(Rank(0), 10)
        );
        send_res.unwrap();
        assert_eq!(got.unwrap(), Bytes::from_static(b"quic-ring-hop"));

        let (send_rev, got_rev) = tokio::join!(
            c2.send(Rank(0), 11, Bytes::from_static(b"quic-ring-reply")),
            c0.recv(Rank(2), 11)
        );
        send_rev.unwrap();
        assert_eq!(got_rev.unwrap(), Bytes::from_static(b"quic-ring-reply"));
    })
    .await
    .unwrap();

    // Split into even/odd sub-communicators sharing QUIC sessions.
    let mut split_set = JoinSet::new();
    for comm in &comms {
        let c = Arc::clone(comm);
        split_set.spawn(async move {
            let color = Some(c.rank().get() % 2);
            let sub = c
                .split(color, c.rank().get() as i32)
                .await
                .unwrap()
                .unwrap();
            (c.rank().get(), Arc::new(sub))
        });
    }
    let mut subs = vec![None; world_size as usize];
    while let Some(res) = split_set.join_next().await {
        let (r, s) = res.unwrap();
        subs[r as usize] = Some(s);
    }
    let subs: Vec<Arc<Communicator>> = subs.into_iter().map(Option::unwrap).collect();
    let s0 = Arc::clone(&subs[0]);
    let s2 = Arc::clone(&subs[2]);
    tokio::time::timeout(TEST_TIMEOUT, async move {
        let (send_res, got) = tokio::join!(
            s0.send(Rank(1), 5, Bytes::from_static(b"subcomm-quic")),
            s2.recv(Rank(0), 5)
        );
        send_res.unwrap();
        assert_eq!(got.unwrap(), Bytes::from_static(b"subcomm-quic"));
    })
    .await
    .unwrap();

    // Coordinated two-phase shutdown.
    let mut down_set = JoinSet::new();
    for comm in &comms {
        let c = Arc::clone(comm);
        down_set.spawn(async move {
            c.shutdown().await.unwrap();
        });
    }
    while let Some(res) = tokio::time::timeout(TEST_TIMEOUT, down_set.join_next())
        .await
        .unwrap()
    {
        res.unwrap();
    }
}

#[tokio::test]
async fn static_discovery_tcp_tls_explicit_ca_and_pinned_spki() {
    let now = current_unix_secs();
    let ca = ClusterCa::generate(
        "tcp-cluster-ca",
        KeyAlgorithm::Ed25519,
        now - 60,
        now + 3600,
        &OsCsprng,
    )
    .unwrap();
    let issue = |dns: &str| {
        let req = LeafCertRequest::new(dns, now - 60, now + 3600)
            .with_dns_san(dns)
            .with_server_auth(true)
            .with_client_auth(true);
        ca.issue_leaf(&req, KeyAlgorithm::Ed25519, &OsCsprng)
            .unwrap()
    };
    let leaf0 = issue("r0.tcp.local");
    let leaf1 = issue("r1.tcp.local");
    let id0 = Arc::new(
        TlsIdentity::from_pkcs8(
            vec![leaf0.cert.der().to_vec()],
            leaf0.key_pkcs8_der.as_ref().unwrap(),
        )
        .unwrap(),
    );
    let id1 = Arc::new(
        TlsIdentity::from_pkcs8(
            vec![leaf1.cert.der().to_vec()],
            leaf1.key_pkcs8_der.as_ref().unwrap(),
        )
        .unwrap(),
    );
    let rev0 = Arc::new(RevocationHub::empty());
    let rev1 = Arc::new(RevocationHub::empty());

    // ExplicitCa helper builds verified TlsConfig and rejects non-CA cert.
    let ca_policy = TrustPolicy::PrivateCa {
        anchors: vec![ca.trust_anchor()],
    };
    let tls0 = build_tls_config_from_explicit_ca(
        ca.ca_cert().der(),
        &ca_policy,
        Arc::clone(&id0),
        Arc::clone(&rev0),
    )
    .unwrap();
    assert!(
        build_tls_config_from_explicit_ca(
            leaf0.cert.der(),
            &ca_policy,
            Arc::clone(&id0),
            Arc::clone(&rev0),
        )
        .is_err()
    );

    // PinnedSpki helper accepts matching pin policy and rejects empty/mismatched pins.
    let pin0 = SpkiPin::from_sha256(leaf0.cert.spki_sha256());
    let pin1 = SpkiPin::from_sha256(leaf1.cert.spki_sha256());
    let pin_policy = TrustPolicy::ExplicitPinnedSpki {
        allowed_pins: vec![pin0, pin1],
    };
    let tls1 =
        build_tls_config_from_pinned_spki(&[pin0, pin1], &pin_policy, Arc::clone(&id1), rev1)
            .unwrap();
    assert!(
        build_tls_config_from_pinned_spki(&[], &pin_policy, id1, Arc::new(RevocationHub::empty()))
            .is_err()
    );

    let p0_id = cyphr_identity::PeerId::from_spki_sha256(leaf0.cert.spki_sha256());
    let p1_id = cyphr_identity::PeerId::from_spki_sha256(leaf1.cert.spki_sha256());
    let l0 = std::net::TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))).unwrap();
    let l1 = std::net::TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))).unwrap();
    let addr0 = l0.local_addr().unwrap();
    let addr1 = l1.local_addr().unwrap();
    drop((l0, l1));

    let peers = vec![
        PeerDescriptor {
            rank: Rank(0),
            peer_id: p0_id,
            addr: DialTarget::Socket {
                addr: addr0,
                server_name: "r0.tcp.local".into(),
            },
            server_name: Some("r0.tcp.local".into()),
        },
        PeerDescriptor {
            rank: Rank(1),
            peer_id: p1_id,
            addr: DialTarget::Socket {
                addr: addr1,
                server_name: "r1.tcp.local".into(),
            },
            server_name: Some("r1.tcp.local".into()),
        },
    ];

    let disc0 = StaticDiscovery::new("tcp-2", 2, Rank(0), peers.clone(), Arc::clone(&tls0));
    let disc1 = StaticDiscovery::new("tcp-2", 2, Rank(1), peers, Arc::clone(&tls1));
    let m0 = disc0
        .discover(&DiscoveryRequest {
            cluster_id: "tcp-2".into(),
            local_peer_id: p0_id,
            local_addr: PeerAddr::Socket(addr0),
            expected_world_size: 2,
            preferred_rank: Some(Rank(0)),
            timeout: TEST_TIMEOUT,
        })
        .await
        .unwrap();
    let m1 = disc1
        .discover(&DiscoveryRequest {
            cluster_id: "tcp-2".into(),
            local_peer_id: p1_id,
            local_addr: PeerAddr::Socket(addr1),
            expected_world_size: 2,
            preferred_rank: Some(Rank(1)),
            timeout: TEST_TIMEOUT,
        })
        .await
        .unwrap();

    let tx0: Arc<dyn Transport> = Arc::new(TcpTlsTransport::new((*tls0).clone()));
    let tx1: Arc<dyn Transport> = Arc::new(TcpTlsTransport::new((*tls1).clone()));
    let cfg = ClusterConfig {
        topology: TopologyStrategy::FullMesh,
        handshake_timeout: TEST_TIMEOUT,
        io_timeout: TEST_TIMEOUT,
        ..ClusterConfig::default()
    };

    let (c0, c1) = tokio::try_join!(
        Communicator::form(tx0, m0, cfg),
        Communicator::form(tx1, m1, cfg)
    )
    .unwrap();
    let (send_res, got) = tokio::join!(
        c0.send(Rank(1), 42, Bytes::from_static(b"tcp-mtls-ok")),
        c1.recv(Rank(0), 42)
    );
    send_res.unwrap();
    assert_eq!(got.unwrap(), Bytes::from_static(b"tcp-mtls-ok"));
    let (r0, r1) = tokio::join!(c0.shutdown(), c1.shutdown());
    r0.unwrap();
    r1.unwrap();
}
