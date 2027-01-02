# nexar-rdma

Pure-Rust Linux InfiniBand device discovery and bulk accelerator adapter for [nexar](https://crates.io/crates/nexar).

This crate removes all C headers, native InfiniBand libraries, and binding-generator build dependencies. It compiles in pure Rust with no unsafe code.

## What It Does

- **Device discovery:** Scans Linux InfiniBand device metadata in sysfs and returns structured device records.
- **RDMA boundary:** Defines a trait covering queue pairs, memory regions, and completion queues, with a loopback implementation for tests and future kernel-bypass backends.
- **Bulk transfer adapter:** Wraps an RDMA device behind Nexar's standard bulk accelerator interface.
- **Cluster mesh setup:** Exchanges RDMA endpoint details over a cluster communicator and registers the resulting accelerators.

## Adding It to Your Project

```toml
[dependencies]
nexar-rdma = "0.4"
```

```rust
use std::sync::Arc;
use nexar_cluster::Communicator;
use nexar_rdma::{RdmaDevice, RdmaMeshConfig, establish_rdma_mesh};

async fn setup_rdma<D: RdmaDevice + 'static>(
    comm: &Communicator,
    device: Arc<D>,
) -> nexar_core::Result<usize> {
    let connected_peers =
        establish_rdma_mesh(comm, RdmaMeshConfig::default(), |_peer| {
            Ok(Arc::clone(&device))
        })
        .await?;
    Ok(connected_peers)
}
```

## Building

No system headers or native libraries are required:

```bash
cargo build -p nexar-rdma --release
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../LICENSE) for details.
