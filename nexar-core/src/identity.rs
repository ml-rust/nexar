//! Identity re-exports, uniform peer claims, and session/stream identifiers.

use std::fmt;

use bytes::Bytes;
pub use cyphr_identity::{
    CertificateId, CertifiedIdentity, NodeId, PeerId, PeerIdentityVerifier, SpkiPin, TrustPolicy,
    WorkloadId,
};

/// Uniform verified peer claims across mTLS X.509, UDS `SO_PEERCRED`, and `nexar-sim`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerClaims {
    /// Cryptographic peer identifier derived from SPKI or transport identity.
    pub peer_id: PeerId,
    /// Optional logical node identifier preserved across certificate rotation.
    pub node_id: Option<NodeId>,
    /// Optional SPIFFE workload identifier.
    pub workload_id: Option<WorkloadId>,
    /// Optional SHA-256 SPKI pin.
    pub spki_pin: Option<SpkiPin>,
    /// Subject Alternative Names extracted from the peer credential.
    pub sans: Vec<String>,
    /// OS user ID from UDS `SO_PEERCRED`, if available.
    pub os_uid: Option<u32>,
    /// OS group ID from UDS `SO_PEERCRED`, if available.
    pub os_gid: Option<u32>,
    /// OS process ID from UDS `SO_PEERCRED`, if available.
    pub os_pid: Option<u32>,
    /// DER-encoded peer certificate chain captured during TLS authentication.
    pub cert_chain_der: Vec<Bytes>,
}

impl PeerClaims {
    /// Creates [`PeerClaims`] populated with only the given [`PeerId`].
    #[must_use]
    pub const fn from_peer_id(peer_id: PeerId) -> Self {
        Self {
            peer_id,
            node_id: None,
            workload_id: None,
            spki_pin: None,
            sans: Vec::new(),
            os_uid: None,
            os_gid: None,
            os_pid: None,
            cert_chain_der: Vec::new(),
        }
    }

    /// Sets the logical [`NodeId`].
    #[must_use]
    pub fn with_node_id(mut self, node_id: NodeId) -> Self {
        self.node_id = Some(node_id);
        self
    }

    /// Sets the SPIFFE [`WorkloadId`].
    #[must_use]
    pub fn with_workload_id(mut self, workload_id: WorkloadId) -> Self {
        self.workload_id = Some(workload_id);
        self
    }

    /// Sets the SHA-256 [`SpkiPin`].
    #[must_use]
    pub const fn with_spki_pin(mut self, spki_pin: SpkiPin) -> Self {
        self.spki_pin = Some(spki_pin);
        self
    }

    /// Sets the extracted Subject Alternative Names.
    #[must_use]
    pub fn with_sans(mut self, sans: Vec<String>) -> Self {
        self.sans = sans;
        self
    }

    /// Sets OS peer credentials obtained from a local IPC transport.
    #[must_use]
    pub const fn with_os_creds(mut self, uid: u32, gid: u32, pid: Option<u32>) -> Self {
        self.os_uid = Some(uid);
        self.os_gid = Some(gid);
        self.os_pid = pid;
        self
    }

    /// Sets the DER-encoded peer certificate chain for live CRL re-checking.
    #[must_use]
    pub fn with_cert_chain_der(mut self, cert_chain_der: Vec<Bytes>) -> Self {
        self.cert_chain_der = cert_chain_der;
        self
    }
}

impl From<&CertifiedIdentity> for PeerClaims {
    fn from(identity: &CertifiedIdentity) -> Self {
        let mut sans = Vec::with_capacity(
            identity
                .dns_sans()
                .len()
                .saturating_add(identity.ip_sans().len()),
        );
        sans.extend(identity.dns_sans().iter().cloned());
        sans.extend(identity.ip_sans().iter().cloned());

        let peer_id = identity.peer_id();
        let spki_pin = SpkiPin::from_sha256(*peer_id.as_bytes());

        Self {
            peer_id,
            node_id: identity.node_id().cloned(),
            workload_id: identity.workload_id().cloned(),
            spki_pin: Some(spki_pin),
            sans,
            os_uid: None,
            os_gid: None,
            os_pid: None,
            cert_chain_der: Vec::new(),
        }
    }
}

/// Unique identifier for a Nexar session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SessionId(pub u128);

impl SessionId {
    /// Returns the raw 128-bit session identifier.
    #[must_use]
    pub const fn get(self) -> u128 {
        self.0
    }
}

impl fmt::Display for SessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

/// Unique identifier for a stream within a Nexar session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StreamId(pub u64);

impl StreamId {
    /// Returns the raw 64-bit stream identifier.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for StreamId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn peer_claims_builder_sets_all_fields() {
        let peer_id = PeerId::from_spki_sha256([0x42; 32]);
        let node_id = NodeId::new("node-1").unwrap();
        let workload_id = WorkloadId::parse("spiffe://cluster.local/ns/default/sa/app").unwrap();
        let pin = SpkiPin::from_sha256([0x42; 32]);

        let claims = PeerClaims::from_peer_id(peer_id)
            .with_node_id(node_id.clone())
            .with_workload_id(workload_id.clone())
            .with_spki_pin(pin)
            .with_sans(vec!["node-1.local".into()])
            .with_os_creds(1000, 1000, Some(4242))
            .with_cert_chain_der(vec![Bytes::from_static(b"der")]);

        assert_eq!(claims.peer_id, peer_id);
        assert_eq!(claims.node_id, Some(node_id));
        assert_eq!(claims.workload_id, Some(workload_id));
        assert_eq!(claims.spki_pin, Some(pin));
        assert_eq!(claims.sans, vec!["node-1.local"]);
        assert_eq!(claims.os_uid, Some(1000));
        assert_eq!(claims.os_gid, Some(1000));
        assert_eq!(claims.os_pid, Some(4242));
        assert_eq!(claims.cert_chain_der, vec![Bytes::from_static(b"der")]);
    }

    #[test]
    fn session_and_stream_id_display_and_order() {
        let s1 = SessionId(1);
        let s2 = SessionId(2);
        assert!(s1 < s2);
        assert_eq!(s1.get(), 1);
        assert_eq!(s1.to_string(), "00000000000000000000000000000001");

        let st1 = StreamId(7);
        let st2 = StreamId(42);
        assert!(st1 < st2);
        assert_eq!(st1.get(), 7);
        assert_eq!(st2.to_string(), "42");
    }
}
