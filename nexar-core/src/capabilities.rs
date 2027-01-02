//! Deterministic capability exchange codec and negotiation logic.

use bytes::{BufMut, Bytes, BytesMut};

use crate::error::{NexarError, Result};
use crate::priority::TrafficClass;

/// Magic header bytes identifying a Nexar capabilities frame.
pub const CAPABILITIES_MAGIC: [u8; 4] = *b"NXCP";

/// Current wire format version for encoded [`Capabilities`].
pub const CAPABILITIES_WIRE_VERSION: u8 = 1;

/// Current Nexar protocol version.
pub const PROTOCOL_VERSION: u16 = 2;

/// Maximum permitted encoded byte length for a capabilities payload.
pub const MAX_CAPABILITIES_WIRE_BYTES: usize = 256;

/// Exact encoded byte length for [`CAPABILITIES_WIRE_VERSION`] `1`.
const ENCODED_LEN_V1: usize = 44;

/// Bit flags describing optional session features.
pub struct FeatureFlags;

impl FeatureFlags {
    /// Supports unreliable datagrams.
    pub const DATAGRAMS: u64 = 1 << 0;
    /// Supports 0-RTT connection resumption.
    pub const ZERO_RTT: u64 = 1 << 1;
    /// Supports chunk-verified streaming.
    pub const VERIFIED_STREAM: u64 = 1 << 2;
    /// Supports relay forwarding.
    pub const RELAY: u64 = 1 << 3;
    /// Supports per-traffic-class stream isolation.
    pub const CLASS_ISOLATION: u64 = 1 << 4;
    /// Supports post-quantum hybrid TLS key exchange.
    pub const PQ_TLS: u64 = 1 << 5;
}

/// Bit flags describing supported payload codecs.
pub struct CodecFlags;

impl CodecFlags {
    /// Unframed raw byte payloads.
    pub const RAW_BYTES: u32 = 1 << 0;
    /// Zero-copy `rkyv` archived payloads.
    pub const RKYV: u32 = 1 << 1;
    /// Compact `postcard` binary serialization.
    pub const POSTCARD: u32 = 1 << 2;
    /// UTF-8 JSON serialization.
    pub const JSON: u32 = 1 << 3;
}

/// Bit flags describing supported payload compression algorithms.
pub struct CompressionFlags;

impl CompressionFlags {
    /// No compression.
    pub const NONE: u16 = 1 << 0;
    /// LZ4 frame/block compression.
    pub const LZ4: u16 = 1 << 1;
    /// Zstandard compression.
    pub const ZSTD: u16 = 1 << 2;
}

/// Peer capabilities exchanged during session setup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities {
    /// Minimum supported protocol version.
    pub protocol_min: u16,
    /// Maximum supported protocol version.
    pub protocol_max: u16,
    /// Bitmask of [`FeatureFlags`].
    pub feature_flags: u64,
    /// Maximum permitted frame payload size in bytes.
    pub max_frame_bytes: u64,
    /// Maximum concurrent streams permitted.
    pub max_concurrent_streams: u32,
    /// Maximum datagram payload size in bytes (`0` if disabled).
    pub max_datagram_bytes: u32,
    /// Default traffic class preferred for the session.
    pub traffic_class: TrafficClass,
    /// Bitmask of [`crate::profile::TransportKind::bit`] values.
    pub transport_mask: u32,
    /// Bitmask of [`CodecFlags`].
    pub codec_mask: u32,
    /// Bitmask of [`CompressionFlags`].
    pub compression_mask: u16,
}

/// Effective capabilities agreed upon after negotiation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NegotiatedCapabilities {
    /// Selected common protocol version (highest overlap).
    pub protocol_version: u16,
    /// Intersection of local and peer feature flags.
    pub feature_flags: u64,
    /// Minimum of local and peer max frame sizes.
    pub max_frame_bytes: u64,
    /// Minimum of local and peer concurrent stream limits.
    pub max_concurrent_streams: u32,
    /// Minimum of local and peer datagram size limits.
    pub max_datagram_bytes: u32,
    /// Intersection of local and peer transport masks.
    pub transport_mask: u32,
    /// Intersection of local and peer codec masks.
    pub codec_mask: u32,
    /// Intersection of local and peer compression masks.
    pub compression_mask: u16,
}

impl Capabilities {
    /// Checks structural invariants on this capability set.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidCapabilities`] if any invariant fails.
    pub fn validate(&self) -> Result<()> {
        if self.protocol_min > self.protocol_max {
            return Err(NexarError::InvalidCapabilities(format!(
                "protocol_min ({}) exceeds protocol_max ({})",
                self.protocol_min, self.protocol_max
            )));
        }
        if self.max_frame_bytes == 0 {
            return Err(NexarError::InvalidCapabilities(
                "max_frame_bytes must be greater than zero".into(),
            ));
        }
        if self.max_concurrent_streams == 0 {
            return Err(NexarError::InvalidCapabilities(
                "max_concurrent_streams must be greater than zero".into(),
            ));
        }
        Ok(())
    }

    /// Encodes capabilities into a deterministic little-endian wire buffer.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidCapabilities`] if `self` fails validation.
    pub fn encode(&self) -> Result<Bytes> {
        self.validate()?;
        let mut buf = BytesMut::with_capacity(ENCODED_LEN_V1);
        buf.put_slice(&CAPABILITIES_MAGIC);
        buf.put_u8(CAPABILITIES_WIRE_VERSION);
        buf.put_u16_le(self.protocol_min);
        buf.put_u16_le(self.protocol_max);
        buf.put_u64_le(self.feature_flags);
        buf.put_u64_le(self.max_frame_bytes);
        buf.put_u32_le(self.max_concurrent_streams);
        buf.put_u32_le(self.max_datagram_bytes);
        buf.put_u8(self.traffic_class as u8);
        buf.put_u32_le(self.transport_mask);
        buf.put_u32_le(self.codec_mask);
        buf.put_u16_le(self.compression_mask);
        Ok(buf.freeze())
    }

    /// Decodes a little-endian capabilities frame without panicking or unchecked indexing.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidCapabilities`] if magic, version, length, trailing
    /// bytes, traffic class, or invariants are invalid.
    pub fn decode(buf: &[u8]) -> Result<Self> {
        if buf.len() > MAX_CAPABILITIES_WIRE_BYTES {
            return Err(NexarError::InvalidCapabilities(format!(
                "capabilities frame length {} exceeds max {MAX_CAPABILITIES_WIRE_BYTES}",
                buf.len()
            )));
        }
        let (magic, rest) = split_bytes::<4>(buf, "magic")?;
        if magic != CAPABILITIES_MAGIC {
            return Err(NexarError::InvalidCapabilities(
                "invalid capabilities magic header; expected NXCP".into(),
            ));
        }
        let (wire_version, rest) = read_u8(rest, "wire_version")?;
        if wire_version != CAPABILITIES_WIRE_VERSION {
            return Err(NexarError::InvalidCapabilities(format!(
                "unsupported capabilities wire version {wire_version}; expected {CAPABILITIES_WIRE_VERSION}"
            )));
        }
        let (protocol_min, rest) = read_u16_le(rest, "protocol_min")?;
        let (protocol_max, rest) = read_u16_le(rest, "protocol_max")?;
        let (feature_flags, rest) = read_u64_le(rest, "feature_flags")?;
        let (max_frame_bytes, rest) = read_u64_le(rest, "max_frame_bytes")?;
        let (max_concurrent_streams, rest) = read_u32_le(rest, "max_concurrent_streams")?;
        let (max_datagram_bytes, rest) = read_u32_le(rest, "max_datagram_bytes")?;
        let (raw_class, rest) = read_u8(rest, "traffic_class")?;
        let traffic_class = TrafficClass::try_from_u8(raw_class).ok_or_else(|| {
            NexarError::InvalidCapabilities(format!("unknown traffic_class byte {raw_class}"))
        })?;
        let (transport_mask, rest) = read_u32_le(rest, "transport_mask")?;
        let (codec_mask, rest) = read_u32_le(rest, "codec_mask")?;
        let (compression_mask, rest) = read_u16_le(rest, "compression_mask")?;

        if !rest.is_empty() {
            return Err(NexarError::InvalidCapabilities(format!(
                "capabilities frame has {} unexpected trailing bytes",
                rest.len()
            )));
        }

        let caps = Self {
            protocol_min,
            protocol_max,
            feature_flags,
            max_frame_bytes,
            max_concurrent_streams,
            max_datagram_bytes,
            traffic_class,
            transport_mask,
            codec_mask,
            compression_mask,
        };
        caps.validate()?;
        Ok(caps)
    }

    /// Negotiates effective session capabilities against a peer's advertised set.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::ProtocolMismatch`] when protocol ranges do not overlap,
    /// or [`NexarError::InvalidCapabilities`] when inputs are invalid or share no transport.
    pub fn negotiate(&self, peer: &Self) -> Result<NegotiatedCapabilities> {
        self.validate()?;
        peer.validate()?;

        let min_common = self.protocol_min.max(peer.protocol_min);
        let max_common = self.protocol_max.min(peer.protocol_max);
        if min_common > max_common {
            return Err(NexarError::ProtocolMismatch {
                local_min: self.protocol_min,
                local_max: self.protocol_max,
                peer_min: peer.protocol_min,
                peer_max: peer.protocol_max,
            });
        }

        let transport_mask = self.transport_mask & peer.transport_mask;
        if transport_mask == 0 {
            return Err(NexarError::InvalidCapabilities(
                "no common transport between local and peer capabilities".into(),
            ));
        }

        let codec_mask = self.codec_mask & peer.codec_mask;
        if codec_mask == 0 {
            return Err(NexarError::InvalidCapabilities(
                "no common codec between local and peer capabilities".into(),
            ));
        }

        let compression_mask = self.compression_mask & peer.compression_mask;
        if compression_mask == 0 {
            return Err(NexarError::InvalidCapabilities(
                "no common compression between local and peer capabilities".into(),
            ));
        }

        let feature_flags = self.feature_flags & peer.feature_flags;
        let max_datagram_bytes = if feature_flags & FeatureFlags::DATAGRAMS == 0 {
            0
        } else {
            self.max_datagram_bytes.min(peer.max_datagram_bytes)
        };

        Ok(NegotiatedCapabilities {
            protocol_version: max_common,
            feature_flags,
            max_frame_bytes: self.max_frame_bytes.min(peer.max_frame_bytes),
            max_concurrent_streams: self.max_concurrent_streams.min(peer.max_concurrent_streams),
            max_datagram_bytes,
            transport_mask,
            codec_mask,
            compression_mask,
        })
    }
}

fn split_bytes<'a, const N: usize>(input: &'a [u8], field: &str) -> Result<([u8; N], &'a [u8])> {
    let (head, tail) = input.split_at_checked(N).ok_or_else(|| {
        NexarError::InvalidCapabilities(format!(
            "truncated capabilities frame while reading {field}"
        ))
    })?;
    let arr: [u8; N] = head.try_into().map_err(|_| {
        NexarError::InvalidCapabilities(format!("invalid slice length while reading {field}"))
    })?;
    Ok((arr, tail))
}

fn read_u8<'a>(input: &'a [u8], field: &str) -> Result<(u8, &'a [u8])> {
    let ([byte], rest) = split_bytes::<1>(input, field)?;
    Ok((byte, rest))
}

fn read_u16_le<'a>(input: &'a [u8], field: &str) -> Result<(u16, &'a [u8])> {
    let (bytes, rest) = split_bytes::<2>(input, field)?;
    Ok((u16::from_le_bytes(bytes), rest))
}

fn read_u32_le<'a>(input: &'a [u8], field: &str) -> Result<(u32, &'a [u8])> {
    let (bytes, rest) = split_bytes::<4>(input, field)?;
    Ok((u32::from_le_bytes(bytes), rest))
}

fn read_u64_le<'a>(input: &'a [u8], field: &str) -> Result<(u64, &'a [u8])> {
    let (bytes, rest) = split_bytes::<8>(input, field)?;
    Ok((u64::from_le_bytes(bytes), rest))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::profile::TransportKind;

    fn sample_caps() -> Capabilities {
        Capabilities {
            protocol_min: 1,
            protocol_max: PROTOCOL_VERSION,
            feature_flags: FeatureFlags::DATAGRAMS | FeatureFlags::CLASS_ISOLATION,
            max_frame_bytes: 16 * 1024 * 1024,
            max_concurrent_streams: 256,
            max_datagram_bytes: 1200,
            traffic_class: TrafficClass::Data,
            transport_mask: TransportKind::Quic.bit() | TransportKind::TcpTls.bit(),
            codec_mask: CodecFlags::RAW_BYTES | CodecFlags::RKYV,
            compression_mask: CompressionFlags::NONE | CompressionFlags::LZ4,
        }
    }

    #[test]
    fn roundtrip_encode_decode() {
        let caps = sample_caps();
        let encoded = caps.encode().unwrap();
        assert_eq!(encoded.len(), ENCODED_LEN_V1);
        let decoded = Capabilities::decode(&encoded).unwrap();
        assert_eq!(decoded, caps);
    }

    #[test]
    fn decode_rejects_malformed_frames() {
        let valid = sample_caps().encode().unwrap();

        let mut bad_magic = valid.to_vec();
        bad_magic[0] = b'X';
        assert!(Capabilities::decode(&bad_magic).is_err());

        let mut bad_ver = valid.to_vec();
        bad_ver[4] = 99;
        assert!(Capabilities::decode(&bad_ver).is_err());

        let mut bad_class = valid.to_vec();
        bad_class[33] = 250;
        assert!(Capabilities::decode(&bad_class).is_err());

        let mut trailing = valid.to_vec();
        trailing.push(0);
        assert!(Capabilities::decode(&trailing).is_err());

        assert!(Capabilities::decode(&valid[..10]).is_err());
        assert!(Capabilities::decode(&vec![0u8; MAX_CAPABILITIES_WIRE_BYTES + 1]).is_err());
    }

    #[test]
    fn negotiate_picks_max_common_and_min_limits() {
        let local = sample_caps();
        let peer = Capabilities {
            protocol_min: 2,
            protocol_max: 3,
            feature_flags: FeatureFlags::CLASS_ISOLATION | FeatureFlags::PQ_TLS,
            max_frame_bytes: 4 * 1024 * 1024,
            max_concurrent_streams: 512,
            max_datagram_bytes: 1000,
            traffic_class: TrafficClass::Control,
            transport_mask: TransportKind::TcpTls.bit() | TransportKind::Ipc.bit(),
            codec_mask: CodecFlags::RAW_BYTES,
            compression_mask: CompressionFlags::NONE | CompressionFlags::ZSTD,
        };

        let neg = local.negotiate(&peer).unwrap();
        assert_eq!(neg.protocol_version, 2);
        assert_eq!(neg.feature_flags, FeatureFlags::CLASS_ISOLATION);
        assert_eq!(neg.max_frame_bytes, 4 * 1024 * 1024);
        assert_eq!(neg.max_concurrent_streams, 256);
        assert_eq!(neg.max_datagram_bytes, 0);
        assert_eq!(neg.transport_mask, TransportKind::TcpTls.bit());
        assert_eq!(neg.codec_mask, CodecFlags::RAW_BYTES);
        assert_eq!(neg.compression_mask, CompressionFlags::NONE);
    }

    #[test]
    fn negotiate_fails_on_disjoint_protocol_or_transport() {
        let local = sample_caps();
        let mut disjoint_proto = sample_caps();
        disjoint_proto.protocol_min = 5;
        disjoint_proto.protocol_max = 6;
        assert!(matches!(
            local.negotiate(&disjoint_proto),
            Err(NexarError::ProtocolMismatch { .. })
        ));

        let mut disjoint_transport = sample_caps();
        disjoint_transport.transport_mask = TransportKind::Ipc.bit();
        assert!(matches!(
            local.negotiate(&disjoint_transport),
            Err(NexarError::InvalidCapabilities(_))
        ));

        let mut disjoint_codec = sample_caps();
        disjoint_codec.codec_mask = CodecFlags::JSON;
        assert!(matches!(
            local.negotiate(&disjoint_codec),
            Err(NexarError::InvalidCapabilities(_))
        ));

        let mut disjoint_compression = sample_caps();
        disjoint_compression.compression_mask = CompressionFlags::ZSTD;
        assert!(matches!(
            local.negotiate(&disjoint_compression),
            Err(NexarError::InvalidCapabilities(_))
        ));
    }
}
