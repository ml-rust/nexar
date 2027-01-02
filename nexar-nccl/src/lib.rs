//! Hierarchical GPU collective communicator combining an intra-node backend with `nexar-cluster`.
//!
//! `unsafe` is isolated to raw-pointer device staging across [`DeviceAdapter`] boundaries
//! and optional NCCL FFI calls behind the `nccl` feature.
//!
//! [`DeviceAdapter`]: nexar_cluster::DeviceAdapter

#![deny(unsafe_code)]

pub mod backend;
pub mod collectives;
pub mod collectives_exchange;
pub mod comm;
pub mod mock;
#[cfg(feature = "nccl")]
pub mod nccl_backend;
pub mod topology;

pub use backend::GpuCollectiveBackend;
pub use comm::{HierarchicalComm, form_hierarchical_comm};
pub use mock::{MockGpuBackend, MockGpuCluster};
#[cfg(feature = "nccl")]
pub use nccl_backend::{NcclGpuBackend, id_from_bytes, id_to_bytes, to_nccl_dtype, try_to_nccl_op};
pub use topology::{DEFAULT_TOPOLOGY_TAG_BASE, NodeTopology, discover_topology};
