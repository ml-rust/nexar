<div align="center">

# nexar

<h3>Pure-Rust encrypted networking, RPC, verified streaming, and distributed collectives.</h3>

<p>
Built with post-quantum hybrid TLS 1.3 and QUIC. Zero C or C++ cryptography or compression dependencies, even with all features enabled.
</p>

<p>
  <a href="https://docs.rs/nexar"><strong>Docs</strong></a>
  ·
  <a href="https://crates.io/crates/nexar"><strong>Crate</strong></a>
  ·
  <a href="#workspace"><strong>Workspace</strong></a>
  ·
  <a href="#transports"><strong>Transports</strong></a>
  ·
  <a href="#quick-start"><strong>Quick Start</strong></a>
  ·
  <a href="#benchmarks"><strong>Benchmarks</strong></a>
</p>

<p>
  <a href="https://github.com/mata-my/nexar/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/mata-my/nexar/ci.yml?branch=main&label=ci" alt="CI status">
  </a>
  <a href="https://crates.io/crates/nexar">
    <img src="https://img.shields.io/crates/v/nexar" alt="crates.io">
  </a>
  <a href="https://docs.rs/nexar">
    <img src="https://img.shields.io/docsrs/nexar" alt="docs.rs">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/crates/l/nexar" alt="License">
  </a>
</p>

</div>

Nexar is a pure-Rust networking stack for encrypted communication between services, devices, and compute nodes. It builds cleanly without a C compiler, system TLS library, or native compression library.

Choose the profile that matches your workload:

- **Fleet communication (default):** For many agents, servers, or edge devices talking to central hubs. Gives you long-lived mutual TLS sessions, connection-storm protection, live certificate revocation, four-mode async RPC, resumable verified file streaming, and topic-based message relay with caching.
- **Distributed compute clusters (opt-in):** For training jobs and multi-node compute. Adds peer discovery, mesh and sparse topologies, eleven collective operations, SIMD reductions, gradient compression, automatic fault recovery, and elastic node join and leave.

The source repository lives at [github.com/mata-my/nexar](https://github.com/mata-my/nexar).

## Why Pure Rust

C and C++ cryptography and compression dependencies slow down cross-compilation, complicate security audits, and require system libraries on every build target. Nexar uses pure-Rust post-quantum hybrid TLS 1.3, QUIC, hashing, and compression across its entire default and full feature sets. You get memory safety and reproducible builds with a single Cargo command.

## Workspace

| Crate | Purpose | Published |
| --- | --- | --- |
| `nexar-core` | Shared data types, wire constants, identity claims, capability negotiation, and transport traits | Yes |
| `nexar-transport` | Encrypted QUIC, TCP with TLS, HTTP/2 proxy tunnel, local IPC, and automatic transport selection | Yes |
| `nexar-session` | Authenticated sessions, hubs, persistent clients, async RPC, verified streaming, relay routing, and artifact caching | Yes |
| `nexar-cluster` | Peer discovery, topologies, eleven collectives, SIMD reductions, gradient compression, fault recovery, and elastic membership | Yes |
| `nexar-rdma` | Pure-Rust Linux InfiniBand device discovery and typed bulk accelerator adapter | Yes |
| `nexar-nccl` | Hierarchical GPU collective communicator over an intra-node backend and cluster mesh | Yes |
| `nexar` | Main facade crate exposing feature-gated profiles | Yes |
| `nexar-sim` | Deterministic in-memory network simulator for tests and benchmarks | No |

## Transports

| Transport | How it connects | Best for |
| --- | --- | --- |
| QUIC over UDP | Multiplexed encrypted streams and datagrams with post-quantum hybrid mutual TLS 1.3 | Low-latency RPC and general peer links |
| TCP with TLS | Priority-scheduled framed streams with post-quantum hybrid mutual TLS 1.3 | Firewalls or networks that block UDP |
| HTTP/2 proxy tunnel | CONNECT tunnel with optional proxy authentication and TLS | Outbound links behind corporate HTTP proxies |
| Local Unix sockets and shared memory | Same-host socket handshake with peer credential checks and a shared-memory ring buffer | High-throughput transfers between processes on one machine |
| Automatic transport selection | Races configured transports and picks the first path that connects | Mixed networks that need reliable fallback |

## Feature Profiles

| Feature | What it includes |
| --- | --- |
| `default` | Enables the fleet profile with HTTP/2 proxy tunnel support |
| `fleet` | Sessions, RPC, verified streaming, relay, and HTTP/2 proxy tunnel (excludes cluster, RDMA, and GPU crates) |
| `cluster` | Everything in fleet plus peer discovery, topologies, collectives, fault recovery, and elastic scaling |
| `ipc` | Adds local Unix sockets and shared-memory bulk transfer |
| `http-tunnel` | Adds HTTP/2 proxy tunnel support |
| `full` | Enables fleet, cluster, local IPC, and HTTP/2 proxy tunnel, still 100% pure Rust |

Add Nexar to your project:

```bash
cargo add nexar
cargo add nexar --features cluster
cargo add nexar --features full
```

## Quick Start

### Fleet: hub, client, RPC, and verified streaming

This snippet starts a local QUIC hub, connects a persistent client, registers an echo RPC handler, sends one request, and shuts down cleanly:

```rust
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use nexar::core::{
    BindAddr, Capabilities, CodecFlags, CompressionFlags, DialTarget, FeatureFlags,
    PROTOCOL_VERSION, TrafficClass, Transport, TransportKind, TransportProfile,
};
use nexar::rpc::{RpcCallOptions, RpcClient, RpcRouter, RpcServer, RpcServerConfig};
use nexar::session::{
    SessionClient, SessionClientConfig, SessionConfig, SessionHub, SessionHubConfig,
    StaticEndpointResolver,
};
use nexar::transport::{QuicTransport, TlsConfig};

async fn run_fleet(server_tls: TlsConfig, client_tls: TlsConfig) -> nexar::core::Result<()> {
    let caps = Capabilities {
        protocol_min: 1,
        protocol_max: PROTOCOL_VERSION,
        feature_flags: FeatureFlags::DATAGRAMS | FeatureFlags::CLASS_ISOLATION,
        max_frame_bytes: 16 * 1024 * 1024,
        max_concurrent_streams: 256,
        max_datagram_bytes: 1200,
        traffic_class: TrafficClass::Data,
        transport_mask: TransportKind::Quic.bit(),
        codec_mask: CodecFlags::RAW_BYTES,
        compression_mask: CompressionFlags::NONE,
    };

    let server_transport = QuicTransport::new(server_tls);
    let ep = server_transport
        .bind(
            BindAddr::Socket(std::net::SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, 0))),
            TransportProfile::Datacenter,
        )
        .await?;
    let addr = ep.local_addr();

    let mut hub_cfg = SessionHubConfig::new(caps);
    hub_cfg.session_config = SessionConfig::fleet();
    let hub = SessionHub::start(ep, hub_cfg)?;

    let client_transport: Arc<dyn Transport> = Arc::new(QuicTransport::new(client_tls));
    let resolver = Arc::new(StaticEndpointResolver::from_targets(vec![
        DialTarget::Socket {
            addr: match addr {
                nexar::core::PeerAddr::Socket(sock) => sock,
                _ => return Err(nexar::core::NexarError::InvalidConfig("expected socket addr".into())),
            },
            server_name: "localhost".to_owned(),
        },
    ]));
    let client = SessionClient::start(
        client_transport,
        resolver,
        caps,
        SessionClientConfig::default(),
    )?;

    let session = client.wait_connected().await?;
    let mut router = RpcRouter::new();
    router.register_unary(1, |_ctx, req| async move { Ok(req) });
    let _server = RpcServer::new(router, RpcServerConfig::default())
        .map_err(|e| nexar::core::NexarError::InvalidConfig(e.to_string()))?
        .serve_session(
            hub.peer_ids()
                .first()
                .and_then(|peer| hub.primary_session(peer))
                .ok_or(nexar::core::NexarError::Closed)?,
        );

    let rpc = RpcClient::new(session);
    let reply = rpc
        .call_unary(1, Bytes::from_static(b"ping"), RpcCallOptions::default())
        .await
        .map_err(|e| nexar::core::NexarError::Transport(e.to_string()))?;
    assert_eq!(reply, Bytes::from_static(b"ping"));

    client.shutdown_wait().await;
    hub.drain(Duration::from_secs(2)).await;
    Ok(())
}
```

For a complete runnable version with server-streaming RPC and BLAKE3-verified streaming, run:

```bash
cargo run -p nexar --example fleet_rpc_and_stream
```

### Cluster: typed collectives across ranks

Enable the `cluster` feature to form a peer mesh and run typed slice collectives without raw pointers:

```rust
use nexar::cluster::{Communicator, ReduceOp};

async fn sum_across_ranks(comm: &Communicator) -> nexar::core::Result<Vec<f32>> {
    let local = vec![(comm.rank().get() + 1) as f32; 16];
    let mut reduced = vec![0.0f32; 16];
    comm.all_reduce_slice(&local, &mut reduced, ReduceOp::Sum).await?;
    Ok(reduced)
}
```

For a runnable four-rank loopback ring with seed discovery, sum and average reductions, communicator splitting, and clean shutdown, run:

```bash
cargo run -p nexar --features cluster --example cluster_allreduce
```

## Examples

| Example | Features | What it shows |
| --- | --- | --- |
| [fleet_rpc_and_stream](nexar/examples/fleet_rpc_and_stream.rs) | default (`fleet`) | Loopback QUIC hub and client running simultaneous unary and server-streaming RPC, concurrent BLAKE3-verified file streaming, and active ping/pong liveness over one session |
| [cluster_allreduce](nexar/examples/cluster_allreduce.rs) | `cluster` | Four-rank loopback QUIC ring with seed discovery, sum and average all-reduce, communicator splitting, and coordinated shutdown |

## Benchmarks

Short loopback release-mode measurements (`--quick`) on a single host.

### Real Transport (loopback, single host)

| Workload | What was measured | Result |
| --- | --- | --- |
| QUIC transport | Median latency for a 64-byte unary RPC | 50.6 µs |
| Local IPC | Shared-memory bulk throughput | 3.81 GiB/s |
| TCP with TLS | Combined idle memory per session (client + hub, 100 sessions) | 65.1 KiB/session |
| QUIC transport | Combined idle memory per session (client + hub, 100 sessions) | 441.2 KiB/session |
| TCP with TLS | High-priority control latency under bulk saturation (99th percentile) | 2.44 ms |
| Verified streaming (TCP with TLS) | Uncompressed throughput | 596.5 MiB/s |
| Verified streaming (QUIC) | Uncompressed throughput | 511.5 MiB/s |
| Verified streaming (TCP with TLS) | Pure-Rust LZ4 throughput | 521.4 MiB/s |
| Verified streaming (QUIC) | Pure-Rust LZ4 throughput | 506.8 MiB/s |
| Mixed 4 KiB RPC + streaming (TCP with TLS) | Concurrent RPC latency and streaming throughput | 0.31 ms p50, 0.70 ms p95, 0.86 ms p99 at 452.8 MiB/s |
| Mixed 4 KiB RPC + streaming (QUIC) | Concurrent RPC latency and streaming throughput | 0.071 ms p50, 10.56 ms p95, 27.20 ms p99 at 410.7 MiB/s |

Idle memory figures are measured sequentially in a single process, so allocator arena reuse applies across runs.

### Simulated (in-memory network simulator)

| Workload | What was measured | Result |
| --- | --- | --- |
| Fleet memory | Combined idle memory per session (client + hub) | 59.4 KiB/session |
| Verified streaming | Uncompressed throughput | 1.88 GiB/s |
| Verified streaming | Pure-Rust LZ4 throughput | 1.58 GiB/s |

Results vary by CPU, kernel, and network hardware. The cluster collectives benchmark measures a four-rank loopback QUIC ring and can be run with the command below.

## Common Commands

Run tests:

```bash
cargo nextest run --workspace
cargo nextest run -p nexar --no-default-features --features fleet
cargo nextest run -p nexar --features full
cargo test --doc --workspace
```

Run benchmarks:

```bash
cargo bench -p nexar --bench transport_matrix -- --quick
cargo bench -p nexar --bench fleet_real -- --quick
cargo bench -p nexar --bench fleet_slo -- --quick
cargo bench -p nexar --features cluster --bench cluster_collectives -- --quick
```

Check that no C or C++ crypto or compression dependencies are pulled in:

```bash
bash scripts/ci/check_purity.sh --include-facade
```

## Requirements

- Rust 1.95 or later (edition 2024).
- No system C libraries are required for `nexar --features full`, `nexar-rdma`, or default `nexar-nccl` builds.
- Optional GPU execution in `nexar-nccl` requires the `nccl` feature along with CUDA and NCCL runtimes.

## License

Licensed under Apache-2.0. See [LICENSE](LICENSE).
