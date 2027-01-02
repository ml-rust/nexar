//! Stub IPC transport types for non-Unix targets.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use nexar_core::{
    BindAddr, BoxFuture, Connection, DialTarget, Endpoint, NexarError, PeerAddr, Result, Transport,
    TransportKind, TransportProfile,
};

use crate::mux::MuxConnection;

/// OS credentials extracted from a local IPC peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IpcPeerCred {
    /// Peer effective user ID.
    pub uid: u32,
    /// Peer effective group ID.
    pub gid: u32,
    /// Peer process ID, if reported by the OS.
    pub pid: Option<u32>,
}

/// Authorization policy applied to local IPC peers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum IpcPeerPolicy {
    /// Permit only peers running under the same effective UID as the local process.
    #[default]
    SameUid,
    /// Permit only peers whose effective UID is in the allowlist.
    AllowUids(Vec<u32>),
    /// Permit only peers whose effective GID is in the allowlist.
    AllowGids(Vec<u32>),
    /// Permit any local peer allowed to open the socket path.
    Any,
}

impl IpcPeerPolicy {
    /// Checks `cred` against this policy using `local_uid` for [`Self::SameUid`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::AuthFailed`] when `cred` does not satisfy the policy.
    pub fn check(&self, cred: IpcPeerCred, local_uid: u32) -> Result<()> {
        match self {
            Self::SameUid => {
                if cred.uid == local_uid {
                    Ok(())
                } else {
                    Err(NexarError::AuthFailed(format!(
                        "IPC peer uid {} does not match local uid {local_uid}",
                        cred.uid
                    )))
                }
            }
            Self::AllowUids(uids) => {
                if uids.contains(&cred.uid) {
                    Ok(())
                } else {
                    Err(NexarError::AuthFailed(format!(
                        "IPC peer uid {} is not in AllowUids policy",
                        cred.uid
                    )))
                }
            }
            Self::AllowGids(gids) => {
                if gids.contains(&cred.gid) {
                    Ok(())
                } else {
                    Err(NexarError::AuthFailed(format!(
                        "IPC peer gid {} is not in AllowGids policy",
                        cred.gid
                    )))
                }
            }
            Self::Any => Ok(()),
        }
    }
}

/// Stub Unix domain socket transport returning [`NexarError::Unsupported`] on non-Unix targets.
#[derive(Debug, Clone, Default)]
pub struct IpcTransport {
    policy: IpcPeerPolicy,
    socket_mode: u32,
    remove_stale: bool,
}

impl IpcTransport {
    /// Creates an [`IpcTransport`] with default policy (`SameUid`), mode (`0o600`), and stale cleanup.
    #[must_use]
    pub fn new() -> Self {
        Self {
            policy: IpcPeerPolicy::SameUid,
            socket_mode: 0o600,
            remove_stale: true,
        }
    }

    /// Sets the peer credential authorization policy.
    #[must_use]
    pub fn with_policy(mut self, policy: IpcPeerPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Sets the file mode applied to newly bound socket paths.
    #[must_use]
    pub const fn with_socket_mode(mut self, mode: u32) -> Self {
        self.socket_mode = mode;
        self
    }

    /// Controls whether a stale socket file is unlinked before binding.
    #[must_use]
    pub const fn with_remove_stale(mut self, remove_stale: bool) -> Self {
        self.remove_stale = remove_stale;
        self
    }

    /// Returns the configured peer credential policy.
    #[must_use]
    pub const fn policy(&self) -> &IpcPeerPolicy {
        &self.policy
    }

    /// Returns the configured socket file mode.
    #[must_use]
    pub const fn socket_mode(&self) -> u32 {
        self.socket_mode
    }

    /// Returns whether stale socket files are removed on bind.
    #[must_use]
    pub const fn remove_stale(&self) -> bool {
        self.remove_stale
    }

    /// Always returns [`NexarError::Unsupported`] on non-Unix targets.
    pub async fn bind_unix(
        &self,
        _path: impl AsRef<Path>,
        _profile: TransportProfile,
    ) -> Result<IpcEndpoint> {
        Err(NexarError::Unsupported {
            feature: "ipc transport on non-unix targets",
        })
    }

    /// Always returns [`NexarError::Unsupported`] on non-Unix targets.
    pub async fn dial_unix(
        &self,
        _path: impl AsRef<Path>,
        _profile: TransportProfile,
    ) -> Result<Arc<MuxConnection>> {
        Err(NexarError::Unsupported {
            feature: "ipc transport on non-unix targets",
        })
    }
}

impl Transport for IpcTransport {
    fn kind(&self) -> TransportKind {
        TransportKind::Ipc
    }

    fn bind<'a>(
        &'a self,
        _addr: BindAddr,
        _profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Box<dyn Endpoint>>> {
        Box::pin(async {
            Err(NexarError::Unsupported {
                feature: "ipc transport on non-unix targets",
            })
        })
    }

    fn dial<'a>(
        &'a self,
        _target: DialTarget,
        _profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Arc<dyn Connection>>> {
        Box::pin(async {
            Err(NexarError::Unsupported {
                feature: "ipc transport on non-unix targets",
            })
        })
    }
}

/// Stub listening IPC endpoint for non-Unix targets.
#[derive(Debug)]
pub struct IpcEndpoint {
    path: PathBuf,
}

impl IpcEndpoint {
    /// Returns the filesystem path associated with this endpoint.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Always returns [`NexarError::Unsupported`] on non-Unix targets.
    pub async fn accept_ipc(&self) -> Result<Arc<MuxConnection>> {
        Err(NexarError::Unsupported {
            feature: "ipc transport on non-unix targets",
        })
    }
}

impl Endpoint for IpcEndpoint {
    fn transport_kind(&self) -> TransportKind {
        TransportKind::Ipc
    }

    fn local_addr(&self) -> PeerAddr {
        PeerAddr::Unix(None)
    }

    fn accept(&self) -> BoxFuture<'_, Result<Arc<dyn Connection>>> {
        Box::pin(async {
            Err(NexarError::Unsupported {
                feature: "ipc transport on non-unix targets",
            })
        })
    }

    fn close(&self) {}
}
