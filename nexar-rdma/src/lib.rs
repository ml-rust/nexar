//! Pure-Rust Linux `uverbs` discovery boundary and typed [`nexar_core::BulkAccelerator`] adapter for RDMA.

#![forbid(unsafe_code)]

pub mod accelerator;
pub mod bootstrap;
pub mod device;
pub mod mock;
pub mod state;
pub mod uverbs;

pub use accelerator::RdmaBulkAccelerator;
pub use bootstrap::{DEFAULT_RDMA_BOOTSTRAP_TAG_BASE, RdmaMeshConfig, establish_rdma_mesh};
pub use device::{PortInfo, QpHandle, RdmaDevice};
pub use mock::{LoopbackRdmaDevice, loopback_pair};
pub use state::{
    CqEntry, CqStatus, MrHandle, QpState, RDMA_ENDPOINT_MAGIC, RDMA_ENDPOINT_VERSION,
    RDMA_ENDPOINT_WIRE_LEN, RdmaEndpointInfo,
};
pub use uverbs::{UverbsDevice, UverbsDeviceInfo, discover_devices};
