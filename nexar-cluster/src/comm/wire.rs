//! Cluster overlay frame header, split payload codec, and timed stream I/O.

use std::time::Duration;

use bytes::{BufMut, Bytes, BytesMut};
use nexar_core::{NexarError, Priority, RecvStream, Result, TrafficClass};
use nexar_session::Session;

/// Magic header bytes identifying a cluster overlay frame.
pub const CLUSTER_FRAME_MAGIC: [u8; 4] = *b"NXCL";

/// Current wire format version for cluster overlay frames.
pub const CLUSTER_WIRE_VERSION: u8 = 1;

/// Exact encoded byte length of [`ClusterFrameHeader`].
pub const CLUSTER_HEADER_LEN: usize = 41;

/// Exact encoded byte length of a [`MsgKind::Split`] payload.
pub const SPLIT_PAYLOAD_LEN: usize = 21;

/// Wire message category carried in [`ClusterFrameHeader::msg_kind`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MsgKind {
    /// Application point-to-point data message.
    Data = 1,
    /// Communicator `split` coordination vote (isolated from user tags).
    Split = 2,
    /// Phase-1 coordinated shutdown acknowledgment sent to communicator root.
    ShutdownAck = 3,
    /// Phase-2 coordinated shutdown completion broadcast from communicator root.
    ShutdownDone = 4,
    /// Collective data message accounted under the data inbox quota.
    Collective = 5,
    /// Heartbeat ping/pong control message.
    Heartbeat = 6,
    /// Fault recovery control message.
    Recovery = 7,
    /// Elastic membership barrier control message.
    Elastic = 8,
}

impl MsgKind {
    /// Parses a wire byte into a [`MsgKind`].
    #[must_use]
    pub const fn try_from_u8(value: u8) -> Option<Self> {
        match value {
            1 => Some(Self::Data),
            2 => Some(Self::Split),
            3 => Some(Self::ShutdownAck),
            4 => Some(Self::ShutdownDone),
            5 => Some(Self::Collective),
            6 => Some(Self::Heartbeat),
            7 => Some(Self::Recovery),
            8 => Some(Self::Elastic),
            _ => None,
        }
    }

    /// Returns `true` when frames of this kind share the data byte/message inbox quota.
    #[must_use]
    pub const fn uses_data_quota(self) -> bool {
        matches!(self, Self::Data | Self::Collective)
    }

    /// Returns the default [`TrafficClass`] and [`Priority`] for forwarding this kind.
    #[must_use]
    pub const fn transport_class_and_priority(self) -> (TrafficClass, Priority) {
        match self {
            Self::Data | Self::Collective => (TrafficClass::Data, Priority::NORMAL),
            Self::Split
            | Self::ShutdownAck
            | Self::ShutdownDone
            | Self::Heartbeat
            | Self::Recovery
            | Self::Elastic => (TrafficClass::Control, Priority::CONTROL),
        }
    }
}

/// Bit width reserved for the per-collective step field inside packed wire tags.
pub const COLLECTIVE_STEP_BITS: u32 = 20;

/// Maximum per-collective step index encodable by [`pack_collective_tag`].
pub const COLLECTIVE_STEP_MASK: u64 = (1u64 << COLLECTIVE_STEP_BITS) - 1;

/// Packs a collective sequence number and step index into a single 64-bit wire tag.
#[must_use]
pub const fn pack_collective_tag(seq: u64, step: u32) -> u64 {
    (seq << COLLECTIVE_STEP_BITS) | ((step as u64) & COLLECTIVE_STEP_MASK)
}

/// Fixed 41-byte framing header prepended to every cluster overlay message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClusterFrameHeader {
    /// Message category isolating control traffic from user data tags.
    pub msg_kind: MsgKind,
    /// Reserved flags byte (currently `0`).
    pub flags: u8,
    /// Remaining forwarding hop budget (must be `>= 1`).
    pub hop_ttl: u16,
    /// Communicator identifier (`0` for root, derived non-zero for splits).
    pub comm_id: u64,
    /// Originating global root rank.
    pub src_rank: u32,
    /// Destination global root rank.
    pub dst_rank: u32,
    /// Caller-assigned message tag or split epoch.
    pub tag: u64,
    /// Payload length in bytes following this header.
    pub payload_len: u64,
}

impl ClusterFrameHeader {
    /// Encodes this header after checking `hop_ttl > 0` and `payload_len <= max_message_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::DecodeFailed`] if `hop_ttl == 0` or
    /// [`NexarError::FrameTooLarge`] if `payload_len > max_message_bytes`.
    pub fn encode(&self, max_message_bytes: u64) -> Result<[u8; CLUSTER_HEADER_LEN]> {
        if self.hop_ttl == 0 {
            return Err(NexarError::DecodeFailed(
                "hop_ttl must be greater than zero".into(),
            ));
        }
        if self.payload_len > max_message_bytes {
            return Err(NexarError::FrameTooLarge {
                len: self.payload_len,
                max: max_message_bytes,
            });
        }
        let mut buf = BytesMut::with_capacity(CLUSTER_HEADER_LEN);
        buf.put_slice(&CLUSTER_FRAME_MAGIC);
        buf.put_u8(CLUSTER_WIRE_VERSION);
        buf.put_u8(self.msg_kind as u8);
        buf.put_u8(self.flags);
        buf.put_u16_le(self.hop_ttl);
        buf.put_u64_le(self.comm_id);
        buf.put_u32_le(self.src_rank);
        buf.put_u32_le(self.dst_rank);
        buf.put_u64_le(self.tag);
        buf.put_u64_le(self.payload_len);
        buf.as_ref()
            .try_into()
            .map_err(|_| NexarError::EncodeFailed("invalid cluster header length".into()))
    }

    /// Decodes a 41-byte header safely, rejecting bad magic/version, zero TTL, or oversized length.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::DecodeFailed`] or [`NexarError::FrameTooLarge`].
    pub fn decode(buf: &[u8], max_message_bytes: u64) -> Result<Self> {
        let mut cur = buf;
        let magic = take_array::<4>(&mut cur)?;
        if magic != CLUSTER_FRAME_MAGIC {
            return Err(NexarError::DecodeFailed(
                "invalid cluster frame magic; expected NXCL".into(),
            ));
        }
        let version = take_u8(&mut cur)?;
        if version != CLUSTER_WIRE_VERSION {
            return Err(NexarError::DecodeFailed(format!(
                "unsupported cluster wire version {version}; expected {CLUSTER_WIRE_VERSION}"
            )));
        }
        let raw_kind = take_u8(&mut cur)?;
        let msg_kind = MsgKind::try_from_u8(raw_kind).ok_or_else(|| {
            NexarError::DecodeFailed(format!("unknown cluster message kind {raw_kind}"))
        })?;
        let flags = take_u8(&mut cur)?;
        let hop_ttl = take_u16(&mut cur)?;
        if hop_ttl == 0 {
            return Err(NexarError::DecodeFailed(
                "cluster frame rejected with hop_ttl == 0".into(),
            ));
        }
        let comm_id = take_u64(&mut cur)?;
        let src_rank = take_u32(&mut cur)?;
        let dst_rank = take_u32(&mut cur)?;
        let tag = take_u64(&mut cur)?;
        let payload_len = take_u64(&mut cur)?;
        if !cur.is_empty() {
            return Err(NexarError::DecodeFailed(format!(
                "cluster header has {} unexpected trailing bytes",
                cur.len()
            )));
        }
        if payload_len > max_message_bytes {
            return Err(NexarError::FrameTooLarge {
                len: payload_len,
                max: max_message_bytes,
            });
        }
        Ok(Self {
            msg_kind,
            flags,
            hop_ttl,
            comm_id,
            src_rank,
            dst_rank,
            tag,
            payload_len,
        })
    }
}

/// Encodes a split coordination vote into a fixed 21-byte payload.
#[must_use]
pub fn encode_split_payload(
    epoch: u64,
    root_rank: u32,
    color: Option<u32>,
    key: i32,
) -> [u8; SPLIT_PAYLOAD_LEN] {
    let mut out = [0u8; SPLIT_PAYLOAD_LEN];
    if let Some(dst) = out.get_mut(0..8) {
        dst.copy_from_slice(&epoch.to_le_bytes());
    }
    if let Some(dst) = out.get_mut(8..12) {
        dst.copy_from_slice(&root_rank.to_le_bytes());
    }
    match color {
        Some(c) => {
            if let Some(flag) = out.get_mut(12) {
                *flag = 1;
            }
            if let Some(dst) = out.get_mut(13..17) {
                dst.copy_from_slice(&c.to_le_bytes());
            }
        }
        None => {
            if let Some(flag) = out.get_mut(12) {
                *flag = 0;
            }
        }
    }
    if let Some(dst) = out.get_mut(17..21) {
        dst.copy_from_slice(&key.to_le_bytes());
    }
    out
}

/// Decodes a 21-byte split coordination payload into `(epoch, root_rank, color, key)`.
///
/// # Errors
///
/// Returns [`NexarError::DecodeFailed`] on wrong length or invalid color flag.
pub fn decode_split_payload(bytes: &[u8]) -> Result<(u64, u32, Option<u32>, i32)> {
    let mut cur = bytes;
    let epoch = take_u64(&mut cur)?;
    let root_rank = take_u32(&mut cur)?;
    let has_color = take_u8(&mut cur)?;
    let raw_color = take_u32(&mut cur)?;
    let key = i32::from_le_bytes(take_array::<4>(&mut cur)?);
    if !cur.is_empty() {
        return Err(NexarError::DecodeFailed(
            "split payload has unexpected trailing bytes".into(),
        ));
    }
    let color = match has_color {
        0 => None,
        1 => Some(raw_color),
        _ => {
            return Err(NexarError::DecodeFailed(
                "invalid has_color byte in split payload".into(),
            ));
        }
    };
    Ok((epoch, root_rank, color, key))
}

/// Writes one framed cluster message on a fresh unidirectional stream with timeout.
///
/// # Errors
///
/// Returns encoding, limit, timeout, or transport errors.
pub async fn write_cluster_frame(
    session: &Session,
    class: TrafficClass,
    priority: Priority,
    header: &ClusterFrameHeader,
    payload: Bytes,
    max_message_bytes: u64,
    io_timeout: Duration,
) -> Result<()> {
    let encoded = header.encode(max_message_bytes)?;
    let fut = async move {
        let mut send = session.open_uni(class, priority).await?;
        send.write_chunk(Bytes::copy_from_slice(&encoded)).await?;
        if !payload.is_empty() {
            send.write_chunk(payload).await?;
        }
        send.finish().await
    };
    tokio::time::timeout(io_timeout, fut)
        .await
        .map_err(|_| NexarError::Timeout {
            stage: "cluster_frame_write",
            timeout_ms: u64::try_from(io_timeout.as_millis()).unwrap_or(u64::MAX),
        })?
}

/// Reads and validates one framed cluster message from `stream` with timeout.
///
/// Enforces `max_message_bytes` before allocating the payload buffer.
///
/// # Errors
///
/// Returns decode, frame-size, timeout, or transport errors.
pub async fn read_cluster_frame(
    stream: &mut dyn RecvStream,
    max_message_bytes: u64,
    io_timeout: Duration,
) -> Result<(ClusterFrameHeader, Bytes)> {
    let fut = async move {
        let hdr_bytes = stream.read_exact(CLUSTER_HEADER_LEN).await?;
        let header = ClusterFrameHeader::decode(&hdr_bytes, max_message_bytes)?;
        let payload_len =
            usize::try_from(header.payload_len).map_err(|_| NexarError::FrameTooLarge {
                len: header.payload_len,
                max: u64::try_from(usize::MAX).unwrap_or(u64::MAX),
            })?;
        let payload = stream.read_exact(payload_len).await?;
        Ok((header, payload))
    };
    tokio::time::timeout(io_timeout, fut)
        .await
        .map_err(|_| NexarError::Timeout {
            stage: "cluster_frame_read",
            timeout_ms: u64::try_from(io_timeout.as_millis()).unwrap_or(u64::MAX),
        })?
}

fn take_array<const N: usize>(cur: &mut &[u8]) -> Result<[u8; N]> {
    let (head, tail) = cur
        .split_at_checked(N)
        .ok_or_else(|| NexarError::DecodeFailed("truncated cluster frame".into()))?;
    *cur = tail;
    head.try_into()
        .map_err(|_| NexarError::DecodeFailed("invalid fixed-size field in cluster frame".into()))
}

fn take_u8(cur: &mut &[u8]) -> Result<u8> {
    let [b] = take_array::<1>(cur)?;
    Ok(b)
}

fn take_u16(cur: &mut &[u8]) -> Result<u16> {
    Ok(u16::from_le_bytes(take_array::<2>(cur)?))
}

fn take_u32(cur: &mut &[u8]) -> Result<u32> {
    Ok(u32::from_le_bytes(take_array::<4>(cur)?))
}

fn take_u64(cur: &mut &[u8]) -> Result<u64> {
    Ok(u64::from_le_bytes(take_array::<8>(cur)?))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn header_roundtrip_and_rejections() {
        let hdr = ClusterFrameHeader {
            msg_kind: MsgKind::Data,
            flags: 0,
            hop_ttl: 8,
            comm_id: 42,
            src_rank: 1,
            dst_rank: 3,
            tag: 999,
            payload_len: 128,
        };
        let encoded = hdr.encode(1024).unwrap();
        assert_eq!(encoded.len(), CLUSTER_HEADER_LEN);
        let decoded = ClusterFrameHeader::decode(&encoded, 1024).unwrap();
        assert_eq!(decoded, hdr);

        let mut bad_magic = encoded;
        bad_magic[0] = b'Z';
        assert!(matches!(
            ClusterFrameHeader::decode(&bad_magic, 1024),
            Err(NexarError::DecodeFailed(_))
        ));

        let mut bad_ver = encoded;
        bad_ver[4] = 9;
        assert!(matches!(
            ClusterFrameHeader::decode(&bad_ver, 1024),
            Err(NexarError::DecodeFailed(_))
        ));

        let mut bad_kind = encoded;
        bad_kind[5] = 250;
        assert!(matches!(
            ClusterFrameHeader::decode(&bad_kind, 1024),
            Err(NexarError::DecodeFailed(_))
        ));

        let mut zero_ttl = encoded;
        zero_ttl[7] = 0;
        zero_ttl[8] = 0;
        assert!(matches!(
            ClusterFrameHeader::decode(&zero_ttl, 1024),
            Err(NexarError::DecodeFailed(_))
        ));

        assert!(matches!(
            ClusterFrameHeader::decode(&encoded, 64),
            Err(NexarError::FrameTooLarge { len: 128, max: 64 })
        ));
        assert!(ClusterFrameHeader::decode(&encoded[..10], 1024).is_err());
    }

    #[test]
    fn split_payload_roundtrip_and_validation() {
        let encoded = encode_split_payload(7, 2, Some(11), -5);
        assert_eq!(
            decode_split_payload(&encoded).unwrap(),
            (7, 2, Some(11), -5)
        );

        let excluded = encode_split_payload(8, 3, None, 4);
        assert_eq!(decode_split_payload(&excluded).unwrap(), (8, 3, None, 4));

        let mut bad = encoded;
        bad[12] = 2;
        assert!(matches!(
            decode_split_payload(&bad),
            Err(NexarError::DecodeFailed(_))
        ));
        assert!(decode_split_payload(&encoded[..5]).is_err());
    }

    #[test]
    fn extended_msg_kinds_and_collective_tag_packing() {
        for (raw, kind) in [
            (1, MsgKind::Data),
            (2, MsgKind::Split),
            (3, MsgKind::ShutdownAck),
            (4, MsgKind::ShutdownDone),
            (5, MsgKind::Collective),
            (6, MsgKind::Heartbeat),
            (7, MsgKind::Recovery),
            (8, MsgKind::Elastic),
        ] {
            assert_eq!(MsgKind::try_from_u8(raw), Some(kind));
        }
        assert!(MsgKind::Data.uses_data_quota());
        assert!(MsgKind::Collective.uses_data_quota());
        assert!(!MsgKind::Heartbeat.uses_data_quota());
        assert!(!MsgKind::Recovery.uses_data_quota());
        assert!(!MsgKind::Elastic.uses_data_quota());
        assert_eq!(pack_collective_tag(3, 7) >> COLLECTIVE_STEP_BITS, 3);
        assert_eq!(pack_collective_tag(3, 7) & COLLECTIVE_STEP_MASK, 7);
    }
}
