# nexar-nccl

Hierarchical GPU collective communicator that pairs an intra-node GPU backend with [nexar-cluster](https://crates.io/crates/nexar-cluster).

By default, this crate builds in pure Rust with a pluggable GPU backend trait and a mock backend for CPU-only testing. CUDA and NCCL support is optional and disabled by default.

## How It Works

Each node elects a lead rank. Collective operations run in two or three phases:

1. **Inside each node:** The GPU backend reduces data across the local GPUs.
2. **Across nodes:** Nexar's cluster communicator exchanges data between node lead ranks (or matching rail ranks for large partitioned operations).
3. **Inside each node:** The GPU backend broadcasts or scatters the result back to the local GPUs.

## Optional Features

| Feature | What it adds | Extra requirements |
| --- | --- | --- |
| Default | Hierarchical communicator, GPU backend trait, and mock backend | None (pure Rust) |
| nccl | Dynamic-loaded NCCL GPU backend and data-type conversions | CUDA and NCCL runtimes at runtime |

## Adding It to Your Project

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
    node_name: &str,
    backend: Arc<dyn GpuCollectiveBackend>,
) -> nexar_core::Result<HierarchicalComm> {
    form_hierarchical_comm(comm, node_name, backend).await
}
```

## Building

Build in pure Rust with no GPU toolchain required:

```bash
cargo build -p nexar-nccl --release
```

Build with optional NCCL runtime support:

```bash
cargo build -p nexar-nccl --release --features nccl
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../LICENSE) for details.
