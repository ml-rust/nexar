# nexar-rdma

Pure-Rust Linux `uverbs` discovery boundary and typed `BulkAccelerator` adapter for [nexar](https://crates.io/crates/nexar).

Version `0.4.0` removes all C, `libibverbs`, `libclang`, and `bindgen` build dependencies. The crate compiles in pure Rust with `#![forbid(unsafe_code)]`.

## Capabilities

- **Device discovery:** `discover_devices` scans Linux `/sys/class/infiniband` and returns typed `UverbsDeviceInfo` records.
- **Transport boundary:** `RdmaDevice` defines the queue-pair, memory-region, and completion-queue trait implemented by `LoopbackRdmaDevice` for tests and future kernel-bypass backends.
- **Bulk adapter:** `RdmaBulkAccelerator` implements `nexar_core::BulkAccelerator` over `RdmaDevice`.
- **Cluster bootstrap:** `establish_rdma_mesh` exchanges `RdmaEndpointInfo` frames over a `nexar-cluster::Communicator` and registers the resulting accelerators.

## Usage

```toml
[dependencies]
nexar-rdma = "0.4"
```

```rust
use std::sync::Arc;
use nexar_cluster::Communicator;
use nexar_rdma::{RdmaDevice, RdmaMeshConfig, establish_rdma_mesh};

async fn setup_rdma(
    comm: &Communicator,
    device: Arc<dyn RdmaDevice>,
) -> nexar_core::Result<()> {
    let _accels = establish_rdma_mesh(comm, device, RdmaMeshConfig::default()).await?;
    Ok(())
}
```

## Building

No system headers or native libraries are required:

```bash
cargo build -p nexar-rdma --release
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../LICENSE) for details.
