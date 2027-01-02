//! OS peer credential extraction, authorization policy, and `PeerClaims` derivation for IPC.

use cyphr_primitives::digest::Sha256;
use nexar_core::{NexarError, PeerClaims, PeerId, Result, WorkloadId};
use tokio::net::UnixStream;

const IPC_IDENTITY_DOMAIN: &[u8] = b"nexar-ipc-v1";

/// OS credentials extracted from a connected Unix domain socket peer via `SO_PEERCRED`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IpcPeerCred {
    /// Peer effective user ID.
    pub uid: u32,
    /// Peer effective group ID.
    pub gid: u32,
    /// Peer process ID, if reported by the OS.
    pub pid: Option<u32>,
}

/// Mutual authorization policy applied to local Unix domain socket peers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum IpcPeerPolicy {
    /// Permit only peers whose effective UID equals the local effective UID.
    #[default]
    SameUid,
    /// Permit only peers whose effective UID appears in the allowlist.
    AllowUids(Vec<u32>),
    /// Permit only peers whose effective GID appears in the allowlist.
    AllowGids(Vec<u32>),
    /// Permit any local peer allowed by filesystem permissions on the socket.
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

/// Extracts OS credentials from a connected [`UnixStream`].
///
/// # Errors
///
/// Returns [`NexarError::Io`] if the underlying `peer_cred` syscall fails.
pub fn extract_peer_cred(stream: &UnixStream) -> Result<IpcPeerCred> {
    let cred = stream.peer_cred()?;
    Ok(IpcPeerCred {
        uid: cred.uid(),
        gid: cred.gid(),
        pid: cred.pid().and_then(|pid| u32::try_from(pid).ok()),
    })
}

/// Derives deterministic [`PeerClaims`] from verified OS peer credentials.
///
/// Hashes `b"nexar-ipc-v1" || uid.to_le_bytes() || gid.to_le_bytes()` with SHA-256 to form the
/// [`PeerId`], attaches OS credential metadata, and assigns a local SPIFFE [`WorkloadId`] when
/// valid.
#[must_use]
pub fn claims_from_peer_cred(cred: IpcPeerCred) -> PeerClaims {
    let mut hasher = Sha256::new();
    hasher.update(IPC_IDENTITY_DOMAIN);
    hasher.update(&cred.uid.to_le_bytes());
    hasher.update(&cred.gid.to_le_bytes());
    let digest = hasher.finalize();

    let mut claims = PeerClaims::from_peer_id(PeerId::from_spki_sha256(digest))
        .with_os_creds(cred.uid, cred.gid, cred.pid);

    let spiffe = format!("spiffe://local/ipc/uid/{}/gid/{}", cred.uid, cred.gid);
    if let Ok(workload_id) = WorkloadId::parse(&spiffe) {
        claims = claims.with_workload_id(workload_id);
    }
    claims
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    fn sample_cred(uid: u32, gid: u32, pid: Option<u32>) -> IpcPeerCred {
        IpcPeerCred { uid, gid, pid }
    }

    #[test]
    fn policy_same_uid() {
        let policy = IpcPeerPolicy::default();
        assert_eq!(policy, IpcPeerPolicy::SameUid);
        assert!(
            policy
                .check(sample_cred(1000, 1000, Some(42)), 1000)
                .is_ok()
        );
        assert!(matches!(
            policy.check(sample_cred(1001, 1000, Some(42)), 1000),
            Err(NexarError::AuthFailed(_))
        ));
    }

    #[test]
    fn policy_allow_uids_gids_and_any() {
        let uid_policy = IpcPeerPolicy::AllowUids(vec![500, 1000]);
        assert!(uid_policy.check(sample_cred(1000, 10, None), 0).is_ok());
        assert!(matches!(
            uid_policy.check(sample_cred(2000, 10, None), 0),
            Err(NexarError::AuthFailed(_))
        ));

        let gid_policy = IpcPeerPolicy::AllowGids(vec![20, 30]);
        assert!(gid_policy.check(sample_cred(1000, 20, None), 0).is_ok());
        assert!(matches!(
            gid_policy.check(sample_cred(1000, 40, None), 0),
            Err(NexarError::AuthFailed(_))
        ));

        let any_policy = IpcPeerPolicy::Any;
        assert!(any_policy.check(sample_cred(9999, 9999, None), 0).is_ok());
    }

    #[test]
    fn claims_derivation_is_deterministic_and_ignores_pid_for_peer_id() {
        let c1 = claims_from_peer_cred(sample_cred(1000, 1001, Some(10)));
        let c2 = claims_from_peer_cred(sample_cred(1000, 1001, Some(99)));
        let c3 = claims_from_peer_cred(sample_cred(1000, 1002, Some(10)));

        assert_eq!(c1.peer_id, c2.peer_id);
        assert_ne!(c1.peer_id, c3.peer_id);
        assert_eq!(c1.os_uid, Some(1000));
        assert_eq!(c1.os_gid, Some(1001));
        assert_eq!(c1.os_pid, Some(10));
        assert_eq!(c2.os_pid, Some(99));
        assert_eq!(
            c1.workload_id.as_ref().map(ToString::to_string).as_deref(),
            Some("spiffe://local/ipc/uid/1000/gid/1001")
        );
    }
}
