# nexar-nccl

Hierarchical GPU collective communicator combining an intra-node GPU backend with [nexar-cluster](https://crates.io/crates/nexar-cluster).

Version `0.4.0` builds in pure Rust by default against the `GpuCollectiveBackend` trait and `MockGpuBackend`. Enabling the optional `nccl` feature compiles `NcclGpuBackend` via `cudarc`.

## How It Works

Each node elects a lead rank. Collectives run in two or three phases:

1. **Intra-node:** `GpuCollectiveBackend` reduces across local GPUs.
2. **Inter-node:** `nexar-cluster::Communicator` exchanges across node lead ranks (or rail ranks for large partitioned operations).
3. **Intra-node:** `GpuCollectiveBackend` broadcasts or distributes results back to local GPUs.

## Features

| Feature | What it enables | Extra dependencies |
| --- | --- | --- |
| *(default)* | `HierarchicalComm`, `GpuCollectiveBackend`, `MockGpuBackend`, `MockGpuCluster` | None (pure Rust) |
| `nccl` | `NcclGpuBackend` and NCCL dtype/op conversions | `cudarc` (dynamic-loading CUDA + NCCL runtime) |

## Usage

```toml
[dependencies]
nexar-nccl = "0.4"

# Optional NCCL runtime backend:
# nexar-nccl = { version = "0.4", features = ["nccl"] }
```

```rust
use std::sync::Arc;
use nexar_cluster::Communicator;
use nexar_nccl::{GpuCollectiveBackend, HierarchicalComm, form_hierarchical_comm};

async fn setup_hierarchical(
    comm: Arc<Communicator>,
    backend: Arc<dyn GpuCollectiveBackend>,
    node_name: &str,
) -> nexar_core::Result<HierarchicalComm> {
    form_hierarchical_comm(comm, backend, node_name).await
}
```

## Building

```bash
# Pure-Rust default build (no CUDA/NCCL required)
cargo build -p nexar-nccl --release

# With NCCL backend
cargo build -p nexar-nccl --release --features nccl
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../LICENSE) for details.
