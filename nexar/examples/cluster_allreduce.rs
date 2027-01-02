//! Runnable 4-rank loopback cluster example: `BoundSeedServer`, `SeedDiscovery`,
//! `TopologyStrategy::Ring` `Communicator`, `all_reduce_slice` (`Sum` and `Avg`),
//! `split(color, key)`, and coordinated `shutdown`.

use std::net::{Ipv4Addr, SocketAddr, UdpSocket};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use cyphr_core::SecretBytes;
use cyphr_identity::PeerId;
use cyphr_keys::KeyAlgorithm;
use nexar::cluster::{
    BootstrapTrust, BoundSeedServer, ClusterConfig, Communicator, DiscoveryProvider,
    DiscoveryRequest, Rank, ReduceOp, SeedDiscovery, SeedServerConfig, TopologyStrategy,
};
use nexar::core::{PeerAddr, Transport, TransportProfile};
use nexar::transport::QuicTransport;
use tokio::task::JoinSet;

type ExampleResult<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

const WORLD_SIZE: u32 = 4;
const ELEM_COUNT: usize = 8;
const TIMEOUT: Duration = Duration::from_secs(15);

fn reserve_loopback_udp_ports(count: usize) -> ExampleResult<Vec<SocketAddr>> {
    let mut sockets = Vec::with_capacity(count);
    let mut addrs = Vec::with_capacity(count);
    for _ in 0..count {
        let sock = UdpSocket::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))?;
        addrs.push(sock.local_addr()?);
        sockets.push(sock);
    }
    Ok(addrs)
}

#[tokio::main]
async fn main() -> ExampleResult<()> {
    let bootstrap_token = b"nexar-example-cluster-token-32b!";
    let server_trust = BootstrapTrust::InsecureBootstrapToken {
        token: SecretBytes::from_slice(bootstrap_token),
        ca_cn: "nexar-example-cluster-ca".into(),
        key_alg: KeyAlgorithm::Ed25519,
        validity_secs: 3_600,
    };
    let seed_cfg = SeedServerConfig::new("example-ring", WORLD_SIZE, server_trust);
    let bound =
        BoundSeedServer::bind_tcp(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), seed_cfg).await?;
    let seed_addr = bound.local_addr();
    let seed_task = tokio::spawn(async move { bound.serve().await });
    println!("seed server listening on {seed_addr}");

    let addrs = reserve_loopback_udp_ports(WORLD_SIZE as usize)?;
    let mut disc_set = JoinSet::new();
    for (idx, addr) in addrs.into_iter().enumerate() {
        let rank = u32::try_from(idx)?;
        let trust = BootstrapTrust::InsecureBootstrapToken {
            token: SecretBytes::from_slice(bootstrap_token),
            ca_cn: "nexar-example-cluster-ca".into(),
            key_alg: KeyAlgorithm::Ed25519,
            validity_secs: 3_600,
        };
        let disc = SeedDiscovery::tcp(
            seed_addr,
            &trust,
            format!("rank-{rank}.nexar.local"),
            TIMEOUT,
        )?;
        let req = DiscoveryRequest {
            cluster_id: "example-ring".into(),
            local_peer_id: PeerId::from_spki_sha256([u8::try_from(rank)?; 32]),
            local_addr: PeerAddr::Socket(addr),
            expected_world_size: WORLD_SIZE,
            preferred_rank: Some(Rank(rank)),
            timeout: TIMEOUT,
        };
        disc_set.spawn(async move {
            let membership = disc.discover(&req).await?;
            ExampleResult::Ok(membership)
        });
    }

    let mut memberships = Vec::with_capacity(WORLD_SIZE as usize);
    while let Some(res) = disc_set.join_next().await {
        memberships.push(res??);
    }
    seed_task.await??;
    println!("discovered {WORLD_SIZE} ranks via seed server");

    // Form a 4-rank Ring communicator over loopback QUIC with mTLS 1.3.
    let mut form_set = JoinSet::new();
    for membership in memberships {
        let tx: Arc<dyn Transport> = Arc::new(QuicTransport::new((*membership.tls_config).clone()));
        let cfg = ClusterConfig {
            topology: TopologyStrategy::Ring,
            handshake_timeout: TIMEOUT,
            io_timeout: TIMEOUT,
            transport_profile: TransportProfile::Datacenter,
            ..ClusterConfig::default()
        };
        form_set.spawn(async move {
            let comm = Communicator::form(tx, membership, cfg).await?;
            ExampleResult::Ok(Arc::new(comm))
        });
    }

    let mut comms = Vec::with_capacity(WORLD_SIZE as usize);
    while let Some(res) = form_set.join_next().await {
        comms.push(res??);
    }
    comms.sort_by_key(|c| c.rank().get());
    println!("formed {WORLD_SIZE}-rank QUIC ring topology");

    // Run all_reduce_slice with ReduceOp::Sum across all ranks.
    // Rank values are 1, 2, 3, 4 -> sum is 10.0.
    let mut sum_set = JoinSet::new();
    for comm in &comms {
        let c = Arc::clone(comm);
        sum_set.spawn(async move {
            let val = (c.rank().get() + 1) as f32;
            let send = vec![val; ELEM_COUNT];
            let mut recv = vec![0.0f32; ELEM_COUNT];
            c.all_reduce_slice(&send, &mut recv, ReduceOp::Sum).await?;
            ExampleResult::Ok((c.rank().get(), recv.first().copied().unwrap_or(0.0)))
        });
    }
    while let Some(res) = sum_set.join_next().await {
        let (rank, first) = res??;
        println!("rank {rank} all_reduce Sum -> {first:.1} (expected 10.0)");
    }

    // Run all_reduce_slice with ReduceOp::Avg across all ranks -> 2.5.
    let mut avg_set = JoinSet::new();
    for comm in &comms {
        let c = Arc::clone(comm);
        avg_set.spawn(async move {
            let val = (c.rank().get() + 1) as f32;
            let send = vec![val; ELEM_COUNT];
            let mut recv = vec![0.0f32; ELEM_COUNT];
            c.all_reduce_slice(&send, &mut recv, ReduceOp::Avg).await?;
            ExampleResult::Ok((c.rank().get(), recv.first().copied().unwrap_or(0.0)))
        });
    }
    while let Some(res) = avg_set.join_next().await {
        let (rank, first) = res??;
        println!("rank {rank} all_reduce Avg -> {first:.1} (expected 2.5)");
    }

    // Split into even/odd sub-communicators sharing the existing QUIC sessions.
    let mut split_set = JoinSet::new();
    for comm in &comms {
        let c = Arc::clone(comm);
        split_set.spawn(async move {
            let color = Some(c.rank().get() % 2);
            let sub = c
                .split(color, i32::try_from(c.rank().get())?)
                .await?
                .ok_or("expected non-empty sub-communicator")?;
            ExampleResult::Ok((c.rank().get(), Arc::new(sub)))
        });
    }
    let mut subs = Vec::with_capacity(WORLD_SIZE as usize);
    while let Some(res) = split_set.join_next().await {
        subs.push(res??);
    }
    subs.sort_by_key(|(orig_rank, _)| *orig_rank);

    let sub0 = subs
        .iter()
        .find(|(r, _)| *r == 0)
        .map(|(_, s)| Arc::clone(s))
        .ok_or("missing even sub-comm rank 0")?;
    let sub2 = subs
        .iter()
        .find(|(r, _)| *r == 2)
        .map(|(_, s)| Arc::clone(s))
        .ok_or("missing even sub-comm rank 2")?;
    let (send_res, recv_res) = tokio::time::timeout(TIMEOUT, async move {
        tokio::join!(
            sub0.send(Rank(1), 7, Bytes::from_static(b"even-group-hello")),
            sub2.recv(Rank(0), 7),
        )
    })
    .await?;
    send_res?;
    let got = recv_res?;
    println!(
        "split sub-communicator exchange ok: {}",
        String::from_utf8_lossy(&got)
    );

    // Coordinated two-phase shutdown across all ranks.
    let mut down_set = JoinSet::new();
    for comm in comms {
        down_set.spawn(async move { comm.shutdown().await });
    }
    tokio::time::timeout(TIMEOUT, async {
        while let Some(res) = down_set.join_next().await {
            res??;
        }
        ExampleResult::Ok(())
    })
    .await??;
    println!("coordinated cluster shutdown complete");
    Ok(())
}
