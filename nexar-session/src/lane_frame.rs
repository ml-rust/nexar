//! Binary wire framing for rank-free ordered sequence lanes.

use std::fmt;

use bytes::{BufMut, Bytes, BytesMut};
use nexar_core::{NexarError, RecvStream, Result, SendStream};

/// Magic header bytes identifying a lane frame on the wire.
pub const LANE_FRAME_MAGIC: [u8; 4] = *b"NXLN";

/// Current wire version for [`SeqFrame`] headers.
pub const LANE_FRAME_VERSION: u8 = 1;

const PREFIX_LEN: usize = 6; // magic (4) + version (1) + kind (1)
const DATA_META_LEN: usize = 20; // lane (8) + seq (8) + payload_len (4)
const SKIP_META_LEN: usize = 24; // lane (8) + from_seq (8) + to_seq (8)
const KIND_DATA: u8 = 1;
const KIND_SKIP: u8 = 2;

/// Opaque, rank-free logical lane identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LaneKey(pub u64);

impl LaneKey {
    /// Returns the raw 64-bit lane key value.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for LaneKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Wire frame carried over a logical sequence lane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SeqFrame {
    /// Ordered payload message at `seq` on `lane`.
    Data {
        /// Target lane identifier.
        lane: LaneKey,
        /// Zero-based monotonic sequence number within `lane`.
        seq: u64,
        /// Frame payload bytes.
        payload: Bytes,
    },
    /// Half-open skip range `[from_seq, to_seq)` declaring sequences intentionally omitted.
    Skip {
        /// Target lane identifier.
        lane: LaneKey,
        /// Inclusive start sequence number.
        from_seq: u64,
        /// Exclusive end sequence number.
        to_seq: u64,
    },
}

impl SeqFrame {
    /// Encodes this frame into a deterministic little-endian byte buffer.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::FrameTooLarge`] if a `Data` payload exceeds `max_frame_bytes` or
    /// `u32::MAX`, or [`NexarError::InvalidConfig`] if a `Skip` has `to_seq < from_seq`.
    pub fn encode(&self, max_frame_bytes: usize) -> Result<Bytes> {
        match self {
            Self::Data { lane, seq, payload } => {
                if payload.len() > max_frame_bytes {
                    return Err(NexarError::FrameTooLarge {
                        len: payload.len() as u64,
                        max: max_frame_bytes as u64,
                    });
                }
                let payload_len =
                    u32::try_from(payload.len()).map_err(|_| NexarError::FrameTooLarge {
                        len: payload.len() as u64,
                        max: u64::from(u32::MAX),
                    })?;
                let mut buf = BytesMut::with_capacity(PREFIX_LEN + DATA_META_LEN + payload.len());
                buf.put_slice(&LANE_FRAME_MAGIC);
                buf.put_u8(LANE_FRAME_VERSION);
                buf.put_u8(KIND_DATA);
                buf.put_u64_le(lane.get());
                buf.put_u64_le(*seq);
                buf.put_u32_le(payload_len);
                buf.put_slice(payload);
                Ok(buf.freeze())
            }
            Self::Skip {
                lane,
                from_seq,
                to_seq,
            } => {
                if to_seq < from_seq {
                    return Err(NexarError::InvalidConfig(format!(
                        "skip range to_seq ({to_seq}) is less than from_seq ({from_seq})"
                    )));
                }
                let mut buf = BytesMut::with_capacity(PREFIX_LEN + SKIP_META_LEN);
                buf.put_slice(&LANE_FRAME_MAGIC);
                buf.put_u8(LANE_FRAME_VERSION);
                buf.put_u8(KIND_SKIP);
                buf.put_u64_le(lane.get());
                buf.put_u64_le(*from_seq);
                buf.put_u64_le(*to_seq);
                Ok(buf.freeze())
            }
        }
    }

    /// Decodes a single [`SeqFrame`] from `buf`, rejecting oversized payloads and trailing bytes.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::FrameTooLarge`] or [`NexarError::DecodeFailed`].
    pub fn decode(buf: &[u8], max_frame_bytes: usize) -> Result<Self> {
        let (prefix, rest) = split_bytes::<PREFIX_LEN>(buf, "lane frame prefix")?;
        let kind = parse_prefix(&prefix)?;
        match kind {
            KIND_DATA => {
                let (meta, rest) = split_bytes::<DATA_META_LEN>(rest, "lane data metadata")?;
                let (lane, seq, payload_len) = parse_data_meta(&meta, max_frame_bytes)?;
                let (payload, tail) = rest.split_at_checked(payload_len).ok_or_else(|| {
                    NexarError::DecodeFailed("truncated lane data payload".into())
                })?;
                if !tail.is_empty() {
                    return Err(NexarError::DecodeFailed(format!(
                        "lane data frame has {} unexpected trailing bytes",
                        tail.len()
                    )));
                }
                Ok(Self::Data {
                    lane,
                    seq,
                    payload: Bytes::copy_from_slice(payload),
                })
            }
            KIND_SKIP => {
                let (meta, tail) = split_bytes::<SKIP_META_LEN>(rest, "lane skip metadata")?;
                if !tail.is_empty() {
                    return Err(NexarError::DecodeFailed(format!(
                        "lane skip frame has {} unexpected trailing bytes",
                        tail.len()
                    )));
                }
                let (lane, from_seq, to_seq) = parse_skip_meta(&meta)?;
                Ok(Self::Skip {
                    lane,
                    from_seq,
                    to_seq,
                })
            }
            other => Err(NexarError::DecodeFailed(format!(
                "unknown lane frame kind {other}"
            ))),
        }
    }

    /// Encodes and writes this frame onto `send`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError`] on encoding limits or stream write error.
    pub async fn write_frame(
        &self,
        send: &mut dyn SendStream,
        max_frame_bytes: usize,
    ) -> Result<()> {
        let encoded = self.encode(max_frame_bytes)?;
        send.write_chunk(encoded).await
    }

    /// Reads the next [`SeqFrame`] from `recv`, returning `Ok(None)` on clean EOF at a frame boundary.
    ///
    /// Enforces `max_frame_bytes` before allocating the payload receive buffer.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::FrameTooLarge`], [`NexarError::DecodeFailed`],
    /// [`NexarError::PeerDisconnected`], or transport error.
    pub async fn read_frame(
        recv: &mut dyn RecvStream,
        max_frame_bytes: usize,
    ) -> Result<Option<Self>> {
        let Some(prefix) = read_prefix_or_eof(recv).await? else {
            return Ok(None);
        };
        let kind = parse_prefix(&prefix)?;
        match kind {
            KIND_DATA => {
                let meta_buf = recv.read_exact(DATA_META_LEN).await?;
                let (meta, _) = split_bytes::<DATA_META_LEN>(&meta_buf, "lane data metadata")?;
                let (lane, seq, payload_len) = parse_data_meta(&meta, max_frame_bytes)?;
                let payload = recv.read_exact(payload_len).await?;
                Ok(Some(Self::Data { lane, seq, payload }))
            }
            KIND_SKIP => {
                let meta_buf = recv.read_exact(SKIP_META_LEN).await?;
                let (meta, _) = split_bytes::<SKIP_META_LEN>(&meta_buf, "lane skip metadata")?;
                let (lane, from_seq, to_seq) = parse_skip_meta(&meta)?;
                Ok(Some(Self::Skip {
                    lane,
                    from_seq,
                    to_seq,
                }))
            }
            other => Err(NexarError::DecodeFailed(format!(
                "unknown lane frame kind {other}"
            ))),
        }
    }
}

async fn read_prefix_or_eof(recv: &mut dyn RecvStream) -> Result<Option<[u8; PREFIX_LEN]>> {
    let mut prefix = [0u8; PREFIX_LEN];
    let mut filled = 0usize;
    while filled < PREFIX_LEN {
        let remaining = PREFIX_LEN - filled;
        match recv.read_chunk(remaining).await? {
            None if filled == 0 => return Ok(None),
            None => {
                return Err(NexarError::PeerDisconnected {
                    reason: format!(
                        "premature EOF after {filled} of {PREFIX_LEN} lane prefix bytes"
                    ),
                });
            }
            Some(chunk) if chunk.is_empty() => {
                return Err(NexarError::DecodeFailed(
                    "read_chunk returned empty chunk while reading lane prefix".into(),
                ));
            }
            Some(chunk) if chunk.len() > remaining => {
                return Err(NexarError::DecodeFailed(format!(
                    "read_chunk returned {} bytes, exceeding requested {remaining}",
                    chunk.len()
                )));
            }
            Some(chunk) => {
                let end = filled + chunk.len();
                if let Some(dst) = prefix.get_mut(filled..end) {
                    dst.copy_from_slice(&chunk);
                }
                filled = end;
            }
        }
    }
    Ok(Some(prefix))
}

fn parse_prefix(prefix: &[u8; PREFIX_LEN]) -> Result<u8> {
    let (magic, rest) = split_bytes::<4>(prefix, "lane magic")?;
    if magic != LANE_FRAME_MAGIC {
        return Err(NexarError::DecodeFailed(
            "invalid lane frame magic header; expected NXLN".into(),
        ));
    }
    let ([version], rest) = split_bytes::<1>(rest, "lane wire version")?;
    if version != LANE_FRAME_VERSION {
        return Err(NexarError::DecodeFailed(format!(
            "unsupported lane frame version {version}; expected {LANE_FRAME_VERSION}"
        )));
    }
    let ([kind], _) = split_bytes::<1>(rest, "lane frame kind")?;
    Ok(kind)
}

fn parse_data_meta(
    meta: &[u8; DATA_META_LEN],
    max_frame_bytes: usize,
) -> Result<(LaneKey, u64, usize)> {
    let (lane_bytes, rest) = split_bytes::<8>(meta, "lane key")?;
    let (seq_bytes, rest) = split_bytes::<8>(rest, "lane seq")?;
    let (len_bytes, _) = split_bytes::<4>(rest, "lane payload len")?;
    let payload_len = u32::from_le_bytes(len_bytes);
    if u64::from(payload_len) > max_frame_bytes as u64 {
        return Err(NexarError::FrameTooLarge {
            len: u64::from(payload_len),
            max: max_frame_bytes as u64,
        });
    }
    let len_usize = usize::try_from(payload_len).map_err(|_| NexarError::FrameTooLarge {
        len: u64::from(payload_len),
        max: max_frame_bytes as u64,
    })?;
    Ok((
        LaneKey(u64::from_le_bytes(lane_bytes)),
        u64::from_le_bytes(seq_bytes),
        len_usize,
    ))
}

fn parse_skip_meta(meta: &[u8; SKIP_META_LEN]) -> Result<(LaneKey, u64, u64)> {
    let (lane_bytes, rest) = split_bytes::<8>(meta, "lane key")?;
    let (from_bytes, rest) = split_bytes::<8>(rest, "lane skip from_seq")?;
    let (to_bytes, _) = split_bytes::<8>(rest, "lane skip to_seq")?;
    let from_seq = u64::from_le_bytes(from_bytes);
    let to_seq = u64::from_le_bytes(to_bytes);
    if to_seq < from_seq {
        return Err(NexarError::DecodeFailed(format!(
            "lane skip range to_seq ({to_seq}) is less than from_seq ({from_seq})"
        )));
    }
    Ok((LaneKey(u64::from_le_bytes(lane_bytes)), from_seq, to_seq))
}

fn split_bytes<'a, const N: usize>(input: &'a [u8], field: &str) -> Result<([u8; N], &'a [u8])> {
    let (head, tail) = input.split_at_checked(N).ok_or_else(|| {
        NexarError::DecodeFailed(format!("truncated frame while reading {field}"))
    })?;
    let arr: [u8; N] = head
        .try_into()
        .map_err(|_| NexarError::DecodeFailed(format!("invalid length while reading {field}")))?;
    Ok((arr, tail))
}
