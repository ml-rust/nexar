//! Local Unix domain socket IPC transport and shared-memory bulk accelerator.

#[cfg(unix)]
mod cred;
#[cfg(unix)]
mod shm;
#[cfg(unix)]
mod shm_fd;
#[cfg(unix)]
mod shm_mem;
#[cfg(unix)]
mod transport;
#[cfg(not(unix))]
mod unsupported;

#[cfg(unix)]
pub use cred::{IpcPeerCred, IpcPeerPolicy, claims_from_peer_cred, extract_peer_cred};
#[cfg(unix)]
pub use shm::{ShmBulkAccelerator, ShmRing, ShmRole};
#[cfg(unix)]
pub use transport::{IpcEndpoint, IpcTransport};
#[cfg(not(unix))]
pub use unsupported::{IpcEndpoint, IpcPeerCred, IpcPeerPolicy, IpcTransport};
