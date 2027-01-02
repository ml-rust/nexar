<div align="center">

# nexar

<h3>Pure-Rust encrypted transport, sessions, RPC, verified streaming, and distributed collectives.</h3>

<p>
Built on <code>cyphr 0.1.1</code> with post-quantum hybrid TLS 1.3 and QUIC. Zero C/C++ crypto or compression dependencies in <code>nexar --features full</code>.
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

Nexar `0.4.0` is a clean-slate Rust distributed networking stack (edition `2024`, MSRV `1.95`). It serves two workloads from one layered workspace:

- **Fleet communication (`fleet`, default):** persistent mTLS sessions, storm-protected hubs, 4-mode async RPC, BLAKE3 Merkle-verified streaming, and topic-routed relay with artifact caching.
- **Cluster collectives (`cluster`, opt-in):** seed-coordinated peer meshes, 11 collective operations, SIMD reductions, gradient compression, fault recovery, and elastic join/leave.

Zero C/C++ crypto or compression crates are linked under `nexar --features full`. The repository lives at [github.com/mata-my/nexar](https://github.com/mata-my/nexar).

## Workspace

| Crate | Purpose | Publish |
| --- | --- | --- |
| `nexar-core` | Pure types, wire constants, identity claims, capability negotiation, and transport traits | yes |
| `nexar-transport` | Encrypted QUIC, TCP+TLS, HTTP/2 tunnel, local IPC, and Happy Eyeballs transports | yes |
| `nexar-session` | `Session`, `SessionHub`, `SessionClient`, 4-mode RPC, `VerifiedStream`, `RelayRouter`, and `ArtifactCache` | yes |
| `nexar-cluster` | Discovery, topology, 11 collectives, SIMD reductions, TopK/RandomK, recovery, and elastic membership | yes |
| `nexar-rdma` | Pure-Rust Linux `uverbs` discovery boundary and `RdmaBulkAccelerator` adapter | yes |
| `nexar-nccl` | Hierarchical GPU communicator combining an intra-node backend with `nexar-cluster` | yes |
| `nexar` | Thin umbrella facade exposing feature-gated profiles | yes |
| `nexar-sim` | Deterministic in-memory simulation network for tests and benchmarks | no |

## Transports

| Transport | Wire / Medium | Notes |
| --- | --- | --- |
| `QuicTransport` | QUIC over UDP (`quinn` + `cyphr-quic`) | Native multiplexed streams, datagrams, and PQ-hybrid mTLS 1.3 |
| `TcpTlsTransport` | Framed TCP over `tokio-rustls` + `cyphr-tls` | Priority-scheduled multiplexed streams with PQ-hybrid mTLS 1.3 |
| `Http2TunnelTransport` | HTTP/2 CONNECT tunnel (`http-tunnel` feature) | Proxy traversal with optional proxy auth and TLS |
| `IpcTransport` | Unix domain socket + shared-memory ring (`ipc` feature) | Same-host peer credentials and `ShmBulkAccelerator` |
| `AutoTransport` | Happy Eyeballs race across configured transports | Picks the first working path with fallback order |

## Feature Profiles

| Feature | Enables | Notes |
| --- | --- | --- |
| `default` | `["fleet"]` | Fleet profile with HTTP/2 tunnel support |
| `fleet` | `["http-tunnel"]` | Excludes `nexar-cluster`, `nexar-rdma`, and `nexar-nccl` |
| `cluster` | `["fleet", "dep:nexar-cluster"]` | Adds discovery, topologies, collectives, recovery, and elastic scaling |
| `ipc` | `["nexar-transport/ipc"]` | Adds Unix IPC transport and shared-memory bulk ring |
| `http-tunnel` | `["nexar-transport/http-tunnel"]` | Adds HTTP/2 tunnel transport |
| `full` | `["fleet", "cluster", "ipc", "http-tunnel"]` | Enables every facade feature, still pure Rust |

Install with:

```bash
cargo add nexar
cargo add nexar --features cluster
cargo add nexar --features full
```

## Quick Start

### Fleet: `SessionHub`, `SessionClient`, RPC, and `VerifiedStream`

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

For a complete runnable version including server-streaming RPC and BLAKE3 `VerifiedSender`/`VerifiedReceiver`, run `cargo run -p nexar --example fleet_rpc_and_stream`.

### Cluster: `Communicator` and `all_reduce_slice`

Enable the `cluster` feature to form a peer mesh and run typed collectives without raw pointers:

```rust
use nexar::cluster::{Communicator, ReduceOp};

async fn sum_across_ranks(comm: &Communicator) -> nexar::core::Result<Vec<f32>> {
    let local = vec![(comm.rank().get() + 1) as f32; 16];
    let mut reduced = vec![0.0f32; 16];
    comm.all_reduce_slice(&local, &mut reduced, ReduceOp::Sum).await?;
    Ok(reduced)
}
```

For a complete runnable 4-rank loopback ring example with `BoundSeedServer`, `SeedDiscovery`, `all_reduce_slice` (`Sum` and `Avg`), `split`, and coordinated `shutdown`, run `cargo run -p nexar --features cluster --example cluster_allreduce`.

## Examples

| Example | Features | Description |
| --- | --- | --- |
| [`fleet_rpc_and_stream`](nexar/examples/fleet_rpc_and_stream.rs) | default (`fleet`) | Loopback QUIC `SessionHub` + `SessionClient`, unary and server-streaming RPC, and BLAKE3 `VerifiedStream` |
| [`cluster_allreduce`](nexar/examples/cluster_allreduce.rs) | `cluster` | 4-rank loopback QUIC ring with `SeedDiscovery`, `all_reduce_slice` (`Sum`/`Avg`), `split`, and `shutdown` |

## Benchmarks

Recorded loopback release-mode `--quick` measurements:

| Benchmark | Metric | Recorded Value |
| --- | --- | --- |
| `transport_matrix` | QUIC 64 B RPC p50 | `50.6 µs` |
| `transport_matrix` | IPC bulk throughput | `3.81 GiB/s` |
| `fleet_slo` | Combined client + hub idle RSS | `59.4 KiB/session` |
| `fleet_slo` | TCP+TLS P0-under-P4 p99 | `2.44 ms` |
| `fleet_slo` | `VerifiedStream` (NONE) | `1.88 GiB/s` |
| `fleet_slo` | `VerifiedStream` (LZ4) | `1.58 GiB/s` |
| `cluster_collectives` | 4-rank QUIC ring collectives | Recorded via `--bench cluster_collectives` |

Numbers reflect single-host loopback release builds with `--quick` and vary by CPU, kernel, and NIC.

## Commands

Run tests:

```bash
cargo nextest run --workspace
cargo nextest run -p nexar --no-default-features --features fleet
cargo nextest run -p nexar --features full
cargo test --doc --workspace
```

Run examples:

```bash
cargo run -p nexar --example fleet_rpc_and_stream
cargo run -p nexar --features cluster --example cluster_allreduce
```

Run benchmarks:

```bash
cargo bench -p nexar --bench transport_matrix -- --quick
cargo bench -p nexar --bench fleet_slo -- --quick
cargo bench -p nexar --features cluster --bench cluster_collectives -- --quick
```

Run the pure-Rust dependency gate:

```bash
bash scripts/ci/check_purity.sh --include-facade
```

## Requirements

- Rust `1.95` or later (edition `2024`).
- No system C libraries are required for `nexar --features full`, `nexar-rdma`, or `nexar-nccl` default builds.
- Optional GPU execution in `nexar-nccl` requires `--features nccl` plus CUDA and NCCL runtimes.

## License

Licensed under Apache-2.0. See [LICENSE](LICENSE).
