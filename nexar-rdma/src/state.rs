//! Queue pair state machine, memory region handles, completions, and endpoint wire codec.

use bytes::{BufMut, Bytes, BytesMut};
use nexar_core::{NexarError, Result};

/// Four-byte magic prefix identifying a canonical [`RdmaEndpointInfo`] frame.
pub const RDMA_ENDPOINT_MAGIC: [u8; 4] = *b"NXRD";

/// Current canonical wire format version for [`RdmaEndpointInfo`].
pub const RDMA_ENDPOINT_VERSION: u16 = 1;

/// Exact encoded byte length of [`RdmaEndpointInfo`].
pub const RDMA_ENDPOINT_WIRE_LEN: usize = 48;

/// InfiniBand/RoCE Queue Pair (QP) lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QpState {
    /// Initial state after creation or reset.
    Reset,
    /// Bound to a local port and protection domain; accepts receive work requests.
    Init,
    /// Ready to receive packets from a configured remote endpoint.
    Rtr,
    /// Ready to send and receive packets.
    Rts,
    /// Terminal error state until explicitly reset.
    Error,
}

impl QpState {
    /// Returns `true` if transitioning from `self` to `target` is valid.
    #[must_use]
    pub const fn can_transition_to(self, target: Self) -> bool {
        matches!(
            (self, target),
            (Self::Reset, Self::Reset | Self::Init | Self::Error)
                | (Self::Init, Self::Reset | Self::Rtr | Self::Error)
                | (Self::Rtr, Self::Reset | Self::Rts | Self::Error)
                | (Self::Rts, Self::Reset | Self::Error)
                | (Self::Error, Self::Reset | Self::Error)
        )
    }

    /// Validates and returns the next QP state.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] when the transition is invalid.
    pub fn transition_to(self, target: Self) -> Result<Self> {
        if !self.can_transition_to(target) {
            return Err(NexarError::InvalidConfig(format!(
                "invalid QP state transition from {self:?} to {target:?}"
            )));
        }
        Ok(target)
    }

    /// Returns `true` if the QP accepts send work requests.
    #[must_use]
    pub const fn is_ready_to_send(self) -> bool {
        matches!(self, Self::Rts)
    }

    /// Returns `true` if the QP accepts receive work requests.
    #[must_use]
    pub const fn is_ready_to_recv(self) -> bool {
        matches!(self, Self::Init | Self::Rtr | Self::Rts)
    }
}

/// Opaque handle representing a registered RDMA memory region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MrHandle {
    /// Device-unique region identifier.
    pub id: u64,
    /// Local access key used for local work requests.
    pub lkey: u32,
    /// Remote access key exchanged with peers for remote access.
    pub rkey: u32,
    /// Registered buffer length in bytes.
    pub len: usize,
}

/// Completion queue entry status code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CqStatus {
    /// Work request completed successfully.
    Success,
    /// Work request was flushed during QP reset or shutdown.
    Flushed,
    /// Incoming message exceeded the posted receive buffer length.
    LengthError,
    /// Remote peer or transport reported an error.
    RemoteError,
}

/// Completion record returned by [`crate::device::RdmaDevice::poll_cq`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CqEntry {
    /// Caller-visible work request identifier.
    pub wr_id: u64,
    /// Application message tag.
    pub tag: u64,
    /// Completion outcome.
    pub status: CqStatus,
    /// Number of bytes transferred or received.
    pub byte_len: usize,
    /// Received payload bytes for successful receive completions.
    pub payload: Option<Bytes>,
}

/// Wire-serializable remote endpoint descriptor exchanged during RDMA mesh setup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RdmaEndpointInfo {
    /// Remote queue pair number.
    pub qp_num: u32,
    /// InfiniBand local identifier (`0` for RoCEv2).
    pub lid: u16,
    /// 128-bit Global Identifier (GID).
    pub gid: [u8; 16],
    /// Initial Packet Sequence Number (PSN).
    pub psn: u32,
    /// Remote memory region key advertised by the peer.
    pub rkey: u32,
    /// Remote buffer virtual address or opaque handle identifier.
    pub vaddr: u64,
    /// Path MTU in bytes (must be non-zero).
    pub mtu: u32,
}

impl RdmaEndpointInfo {
    /// Encodes this descriptor into canonical little-endian wire bytes.
    #[must_use]
    pub fn encode(&self) -> Bytes {
        let mut buf = BytesMut::with_capacity(RDMA_ENDPOINT_WIRE_LEN);
        buf.put_slice(&RDMA_ENDPOINT_MAGIC);
        buf.put_u16_le(RDMA_ENDPOINT_VERSION);
        buf.put_u32_le(self.qp_num);
        buf.put_u16_le(self.lid);
        buf.put_slice(&self.gid);
        buf.put_u32_le(self.psn);
        buf.put_u32_le(self.rkey);
        buf.put_u64_le(self.vaddr);
        buf.put_u32_le(self.mtu);
        buf.freeze()
    }

    /// Decodes and validates a canonical [`RdmaEndpointInfo`] frame.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::DecodeFailed`] on bad length, magic, version, or zero MTU.
    pub fn decode(raw: &[u8]) -> Result<Self> {
        if raw.len() != RDMA_ENDPOINT_WIRE_LEN {
            return Err(NexarError::DecodeFailed(format!(
                "RdmaEndpointInfo expected {RDMA_ENDPOINT_WIRE_LEN} bytes, got {}",
                raw.len()
            )));
        }
        let (magic, rest) = split_exact::<4>(raw, "magic")?;
        if magic != RDMA_ENDPOINT_MAGIC {
            return Err(NexarError::DecodeFailed(
                "RdmaEndpointInfo magic mismatch".into(),
            ));
        }
        let (ver_bytes, rest) = split_exact::<2>(rest, "version")?;
        let version = u16::from_le_bytes(ver_bytes);
        if version != RDMA_ENDPOINT_VERSION {
            return Err(NexarError::DecodeFailed(format!(
                "RdmaEndpointInfo unsupported version {version}"
            )));
        }
        let (qp_bytes, rest) = split_exact::<4>(rest, "qp_num")?;
        let (lid_bytes, rest) = split_exact::<2>(rest, "lid")?;
        let (gid, rest) = split_exact::<16>(rest, "gid")?;
        let (psn_bytes, rest) = split_exact::<4>(rest, "psn")?;
        let (rkey_bytes, rest) = split_exact::<4>(rest, "rkey")?;
        let (vaddr_bytes, rest) = split_exact::<8>(rest, "vaddr")?;
        let (mtu_bytes, rest) = split_exact::<4>(rest, "mtu")?;
        if !rest.is_empty() {
            return Err(NexarError::DecodeFailed(
                "RdmaEndpointInfo trailing bytes".into(),
            ));
        }
        let mtu = u32::from_le_bytes(mtu_bytes);
        if mtu == 0 {
            return Err(NexarError::DecodeFailed(
                "RdmaEndpointInfo mtu must be greater than zero".into(),
            ));
        }
        Ok(Self {
            qp_num: u32::from_le_bytes(qp_bytes),
            lid: u16::from_le_bytes(lid_bytes),
            gid,
            psn: u32::from_le_bytes(psn_bytes),
            rkey: u32::from_le_bytes(rkey_bytes),
            vaddr: u64::from_le_bytes(vaddr_bytes),
            mtu,
        })
    }
}

fn split_exact<'a, const N: usize>(input: &'a [u8], field: &str) -> Result<([u8; N], &'a [u8])> {
    let (head, tail) = input.split_at_checked(N).ok_or_else(|| {
        NexarError::DecodeFailed(format!("RdmaEndpointInfo truncated reading {field}"))
    })?;
    let arr: [u8; N] = head.try_into().map_err(|_| {
        NexarError::DecodeFailed(format!("RdmaEndpointInfo invalid width for {field}"))
    })?;
    Ok((arr, tail))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn qp_state_transitions_enforce_lifecycle() {
        let mut st = QpState::Reset;
        assert!(!st.is_ready_to_send());
        assert!(!st.is_ready_to_recv());

        assert!(st.transition_to(QpState::Rtr).is_err());
        assert!(st.transition_to(QpState::Rts).is_err());

        st = st.transition_to(QpState::Init).unwrap();
        assert!(!st.is_ready_to_send());
        assert!(st.is_ready_to_recv());
        assert!(st.transition_to(QpState::Rts).is_err());

        st = st.transition_to(QpState::Rtr).unwrap();
        assert!(!st.is_ready_to_send());
        assert!(st.is_ready_to_recv());

        st = st.transition_to(QpState::Rts).unwrap();
        assert!(st.is_ready_to_send());
        assert!(st.is_ready_to_recv());
        assert!(st.transition_to(QpState::Init).is_err());

        st = st.transition_to(QpState::Error).unwrap();
        assert!(!st.is_ready_to_send());
        assert!(!st.is_ready_to_recv());
        assert!(st.transition_to(QpState::Init).is_err());

        st = st.transition_to(QpState::Reset).unwrap();
        assert_eq!(st, QpState::Reset);
    }

    #[test]
    fn endpoint_info_wire_roundtrip_and_validation() {
        let info = RdmaEndpointInfo {
            qp_num: 0x1234_5678,
            lid: 42,
            gid: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            psn: 777,
            rkey: 0xDEAD_BEEF,
            vaddr: 0x0000_7FFF_1234_5678,
            mtu: 4096,
        };
        let encoded = info.encode();
        assert_eq!(encoded.len(), RDMA_ENDPOINT_WIRE_LEN);
        assert_eq!(RdmaEndpointInfo::decode(&encoded).unwrap(), info);

        assert!(RdmaEndpointInfo::decode(&encoded[..10]).is_err());

        let mut bad_magic = encoded.to_vec();
        bad_magic[0] = b'X';
        assert!(RdmaEndpointInfo::decode(&bad_magic).is_err());

        let mut bad_ver = encoded.to_vec();
        bad_ver[4] = 9;
        assert!(RdmaEndpointInfo::decode(&bad_ver).is_err());

        let mut zero_mtu = encoded.to_vec();
        zero_mtu[44..48].copy_from_slice(&0u32.to_le_bytes());
        assert!(RdmaEndpointInfo::decode(&zero_mtu).is_err());
    }
}
