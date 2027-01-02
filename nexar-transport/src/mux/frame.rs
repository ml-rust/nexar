//! Wire framing primitives for the Nexar stream multiplexer.

use bytes::{Bytes, BytesMut};
use nexar_core::{MAX_URGENCY, NexarError, Result};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// Fixed encoded header length in bytes.
pub const FRAME_HEADER_LEN: usize = 12;

/// Maximum payload length for a single multiplexed stream `Data` frame (16 KiB).
pub const MAX_MUX_CHUNK_BYTES: usize = 16 * 1024;

/// Maximum payload length for a multiplexed unreliable `Datagram` frame.
pub const MAX_MUX_DATAGRAM_BYTES: usize = 1200;

/// Maximum payload length for `Ping` and `Pong` frames.
pub const MAX_MUX_PING_BYTES: usize = 16;

/// Maximum UTF-8 reason byte length carried in a `GoAway` frame.
pub const MAX_MUX_GOAWAY_REASON_BYTES: usize = 1024;

/// Maximum total payload length for a `GoAway` frame (4-byte code + reason).
pub const MAX_MUX_GOAWAY_BYTES: usize = 4 + MAX_MUX_GOAWAY_REASON_BYTES;

const READ_SCRATCH_BYTES: usize = 16 * 1024;
pub(crate) const MAX_DIRECT_ALLOC_BYTES: usize = 64 * 1024;

/// Multiplexer frame kind encoded as a single byte in [`FrameHeader`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FrameKind {
    /// Opens a new bidirectional stream.
    OpenBi = 1,
    /// Opens a new unidirectional stream.
    OpenUni = 2,
    /// Carries payload bytes for an open stream.
    Data = 3,
    /// Signals graceful end-of-stream from sender.
    Fin = 4,
    /// Abruptly resets the send side with a 4-byte LE error code.
    Reset = 5,
    /// Requests the sender stop sending with a 4-byte LE error code.
    StopSending = 6,
    /// Grants per-stream receive flow-control credit with a 4-byte LE increment.
    WindowUpdate = 7,
    /// Carries an unreliable datagram payload.
    Datagram = 8,
    /// Initiates graceful connection close (optional 4-byte LE code + UTF-8 reason).
    GoAway = 9,
    /// Keepalive / RTT probe frame.
    Ping = 10,
    /// Reply echoing a `Ping` payload.
    Pong = 11,
    /// Grants connection-level receive flow-control credit with a 4-byte LE increment.
    ConnWindowUpdate = 12,
}

impl FrameKind {
    /// Converts a raw wire byte into a [`FrameKind`], or `None` if unknown.
    #[must_use]
    pub const fn try_from_u8(value: u8) -> Option<Self> {
        match value {
            1 => Some(Self::OpenBi),
            2 => Some(Self::OpenUni),
            3 => Some(Self::Data),
            4 => Some(Self::Fin),
            5 => Some(Self::Reset),
            6 => Some(Self::StopSending),
            7 => Some(Self::WindowUpdate),
            8 => Some(Self::Datagram),
            9 => Some(Self::GoAway),
            10 => Some(Self::Ping),
            11 => Some(Self::Pong),
            12 => Some(Self::ConnWindowUpdate),
            _ => None,
        }
    }
}

/// Fixed 12-byte little-endian multiplexer frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    /// Frame type tag.
    pub kind: FrameKind,
    /// Scheduling urgency in `0..=7` (`0` highest, `7` lowest).
    pub priority: u8,
    /// Reserved flags field; must be `0`.
    pub flags: u16,
    /// QUIC-style collision-free stream identifier (`0` for connection-level frames).
    pub stream_id: u32,
    /// Payload length in bytes following this header.
    pub len: u32,
}

impl FrameHeader {
    /// Encodes this header into a 12-byte little-endian array.
    #[must_use]
    pub const fn encode(&self) -> [u8; FRAME_HEADER_LEN] {
        let [f0, f1] = self.flags.to_le_bytes();
        let [s0, s1, s2, s3] = self.stream_id.to_le_bytes();
        let [l0, l1, l2, l3] = self.len.to_le_bytes();
        [
            self.kind as u8,
            self.priority,
            f0,
            f1,
            s0,
            s1,
            s2,
            s3,
            l0,
            l1,
            l2,
            l3,
        ]
    }

    /// Decodes a 12-byte little-endian header, rejecting unknown kinds, invalid priority, and
    /// non-zero flags.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::DecodeFailed`] if `kind` is unknown, `priority > 7`, or `flags != 0`.
    pub fn decode(buf: &[u8; FRAME_HEADER_LEN]) -> Result<Self> {
        let [k, priority, f0, f1, s0, s1, s2, s3, l0, l1, l2, l3] = *buf;
        let kind = FrameKind::try_from_u8(k)
            .ok_or_else(|| NexarError::DecodeFailed(format!("unknown mux frame kind: {k}")))?;
        if priority > MAX_URGENCY {
            return Err(NexarError::DecodeFailed(format!(
                "mux frame priority {priority} exceeds max {MAX_URGENCY}"
            )));
        }
        let flags = u16::from_le_bytes([f0, f1]);
        if flags != 0 {
            return Err(NexarError::DecodeFailed(format!(
                "mux frame flags must be 0, got {flags:#06x}"
            )));
        }
        Ok(Self {
            kind,
            priority,
            flags,
            stream_id: u32::from_le_bytes([s0, s1, s2, s3]),
            len: u32::from_le_bytes([l0, l1, l2, l3]),
        })
    }
}

/// Complete decoded multiplexer frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    /// Decoded 12-byte header.
    pub header: FrameHeader,
    /// Frame payload bytes.
    pub payload: Bytes,
}

impl Frame {
    /// Constructs a validated frame with zero flags and `header.len == payload.len()`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `priority > 7` or [`NexarError::FrameTooLarge`]
    /// if `payload.len() > u32::MAX`.
    pub fn new(kind: FrameKind, priority: u8, stream_id: u32, payload: Bytes) -> Result<Self> {
        if priority > MAX_URGENCY {
            return Err(NexarError::InvalidConfig(format!(
                "mux frame priority {priority} exceeds max {MAX_URGENCY}"
            )));
        }
        let len = u32::try_from(payload.len()).map_err(|_| NexarError::FrameTooLarge {
            len: u64::try_from(payload.len()).unwrap_or(u64::MAX),
            max: u64::from(u32::MAX),
        })?;
        Ok(Self {
            header: FrameHeader {
                kind,
                priority,
                flags: 0,
                stream_id,
                len,
            },
            payload,
        })
    }

    pub(crate) fn empty(kind: FrameKind, priority: u8, stream_id: u32) -> Self {
        Self {
            header: FrameHeader {
                kind,
                priority: priority.min(MAX_URGENCY),
                flags: 0,
                stream_id,
                len: 0,
            },
            payload: Bytes::new(),
        }
    }

    pub(crate) fn u32_payload(kind: FrameKind, priority: u8, stream_id: u32, value: u32) -> Self {
        let bytes = value.to_le_bytes();
        Self {
            header: FrameHeader {
                kind,
                priority: priority.min(MAX_URGENCY),
                flags: 0,
                stream_id,
                len: 4,
            },
            payload: Bytes::copy_from_slice(&bytes),
        }
    }

    pub(crate) fn reset(stream_id: u32, code: u32) -> Self {
        Self::u32_payload(FrameKind::Reset, 1, stream_id, code)
    }

    pub(crate) fn stop_sending(stream_id: u32, code: u32) -> Self {
        Self::u32_payload(FrameKind::StopSending, 1, stream_id, code)
    }

    pub(crate) fn go_away(code: u32, reason: &str) -> Self {
        let clamped_len = reason.floor_char_boundary(MAX_MUX_GOAWAY_REASON_BYTES);
        let mut buf = BytesMut::with_capacity(4 + clamped_len);
        buf.extend_from_slice(&code.to_le_bytes());
        if let Some(slice) = reason.as_bytes().get(..clamped_len) {
            buf.extend_from_slice(slice);
        }
        let payload = buf.freeze();
        let len = u32::try_from(payload.len()).unwrap_or(4);
        Self {
            header: FrameHeader {
                kind: FrameKind::GoAway,
                priority: 0,
                flags: 0,
                stream_id: 0,
                len,
            },
            payload,
        }
    }

    pub(crate) fn decode_u32_payload(&self) -> Result<u32> {
        let bytes: [u8; 4] = self.payload.as_ref().try_into().map_err(|_| {
            NexarError::DecodeFailed(format!(
                "{:?} frame requires 4-byte payload, got {}",
                self.header.kind,
                self.payload.len()
            ))
        })?;
        Ok(u32::from_le_bytes(bytes))
    }
}

/// Returns `true` when `id` was initiated by the client (`bit 0 == 0`).
#[must_use]
pub const fn is_client_initiated(id: u32) -> bool {
    (id & 1) == 0
}

/// Returns `true` when `id` identifies a unidirectional stream (`bit 1 == 1`).
#[must_use]
pub const fn is_uni(id: u32) -> bool {
    (id & 2) != 0
}

/// Returns `true` when `id` identifies a bidirectional stream (`bit 1 == 0`).
#[must_use]
pub const fn is_bi(id: u32) -> bool {
    (id & 2) == 0
}

/// Returns the first bidirectional stream ID for the given endpoint role.
#[must_use]
pub const fn initial_bi_stream_id(is_client: bool) -> u32 {
    if is_client { 0 } else { 1 }
}

/// Returns the first unidirectional stream ID for the given endpoint role.
#[must_use]
pub const fn initial_uni_stream_id(is_client: bool) -> u32 {
    if is_client { 2 } else { 3 }
}

/// Enforces per-kind payload length caps before allocating any payload buffer.
fn validate_frame_len(kind: FrameKind, len: u32, max_frame_bytes: u64) -> Result<()> {
    let declared = u64::from(len);
    match kind {
        FrameKind::OpenBi | FrameKind::OpenUni | FrameKind::Fin => {
            if len != 0 {
                return Err(NexarError::DecodeFailed(format!(
                    "{kind:?} frame must have empty payload, got {len} bytes"
                )));
            }
        }
        FrameKind::Reset
        | FrameKind::StopSending
        | FrameKind::WindowUpdate
        | FrameKind::ConnWindowUpdate => {
            if len != 4 {
                return Err(NexarError::DecodeFailed(format!(
                    "{kind:?} frame requires 4-byte payload, got {len} bytes"
                )));
            }
        }
        FrameKind::Ping | FrameKind::Pong => {
            let max = MAX_MUX_PING_BYTES as u64;
            if declared > max {
                return Err(NexarError::FrameTooLarge { len: declared, max });
            }
        }
        FrameKind::Datagram => {
            let max = MAX_MUX_DATAGRAM_BYTES as u64;
            if declared > max {
                return Err(NexarError::FrameTooLarge { len: declared, max });
            }
        }
        FrameKind::GoAway => {
            let max = MAX_MUX_GOAWAY_BYTES as u64;
            if declared > max {
                return Err(NexarError::FrameTooLarge { len: declared, max });
            }
        }
        FrameKind::Data => {
            if declared > max_frame_bytes {
                return Err(NexarError::FrameTooLarge {
                    len: declared,
                    max: max_frame_bytes,
                });
            }
        }
    }
    Ok(())
}

/// Reads a single multiplexer frame from `reader`, enforcing per-kind payload caps before
/// allocating any payload buffer.
///
/// Returns `Ok(None)` on clean EOF at the frame boundary (0 bytes read). Returns
/// [`NexarError::PeerDisconnected`] on EOF mid-header or mid-payload, [`NexarError::DecodeFailed`]
/// on fixed-size control frame length mismatch, and [`NexarError::FrameTooLarge`] immediately if
/// `header.len` exceeds the applicable cap.
///
/// # Errors
///
/// Returns decode, frame-size, disconnect, or I/O errors.
pub async fn read_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
    max_frame_bytes: u64,
) -> Result<Option<Frame>> {
    let mut hdr_buf = [0u8; FRAME_HEADER_LEN];
    let mut filled = 0usize;
    while filled < FRAME_HEADER_LEN {
        let Some(dst) = hdr_buf.get_mut(filled..) else {
            return Err(NexarError::DecodeFailed(
                "frame header offset overflow".into(),
            ));
        };
        match reader.read(dst).await {
            Ok(0) if filled == 0 => return Ok(None),
            Ok(0) => {
                return Err(NexarError::PeerDisconnected {
                    reason: format!(
                        "EOF mid-frame header after {filled} of {FRAME_HEADER_LEN} bytes"
                    ),
                });
            }
            Ok(n) => filled = filled.saturating_add(n),
            Err(err) => return Err(NexarError::Io(err)),
        }
    }

    let header = FrameHeader::decode(&hdr_buf)?;
    validate_frame_len(header.kind, header.len, max_frame_bytes)?;

    if header.len == 0 {
        return Ok(Some(Frame {
            header,
            payload: Bytes::new(),
        }));
    }

    let total_len = usize::try_from(header.len).map_err(|_| NexarError::FrameTooLarge {
        len: u64::from(header.len),
        max: max_frame_bytes,
    })?;
    let payload = read_bounded_payload(reader, total_len).await?;
    Ok(Some(Frame { header, payload }))
}

async fn read_bounded_payload<R: AsyncRead + Unpin>(
    reader: &mut R,
    total_len: usize,
) -> Result<Bytes> {
    if total_len <= MAX_DIRECT_ALLOC_BYTES {
        let mut buf = vec![0u8; total_len];
        read_exact_slice(reader, &mut buf, "payload").await?;
        return Ok(Bytes::from(buf));
    }
    let mut out = BytesMut::with_capacity(total_len.min(MAX_DIRECT_ALLOC_BYTES));
    let mut scratch = [0u8; READ_SCRATCH_BYTES];
    while out.len() < total_len {
        let want = (total_len - out.len()).min(READ_SCRATCH_BYTES);
        let Some(dst) = scratch.get_mut(..want) else {
            return Err(NexarError::DecodeFailed(
                "frame scratch slice overflow".into(),
            ));
        };
        match reader.read(dst).await {
            Ok(0) => {
                return Err(NexarError::PeerDisconnected {
                    reason: format!(
                        "EOF mid-frame payload after {} of {total_len} bytes",
                        out.len()
                    ),
                });
            }
            Ok(n) => {
                let Some(chunk) = scratch.get(..n) else {
                    return Err(NexarError::DecodeFailed(
                        "frame read length exceeded scratch buffer".into(),
                    ));
                };
                out.extend_from_slice(chunk);
            }
            Err(err) => return Err(NexarError::Io(err)),
        }
    }
    Ok(out.freeze())
}

async fn read_exact_slice<R: AsyncRead + Unpin>(
    reader: &mut R,
    buf: &mut [u8],
    stage: &str,
) -> Result<()> {
    let total = buf.len();
    let mut offset = 0usize;
    while offset < total {
        let Some(dst) = buf.get_mut(offset..) else {
            return Err(NexarError::DecodeFailed(format!(
                "frame {stage} offset overflow"
            )));
        };
        match reader.read(dst).await {
            Ok(0) => {
                return Err(NexarError::PeerDisconnected {
                    reason: format!("EOF mid-frame {stage} after {offset} of {total} bytes"),
                });
            }
            Ok(n) => offset = offset.saturating_add(n),
            Err(err) => return Err(NexarError::Io(err)),
        }
    }
    Ok(())
}

pub(crate) async fn write_frame_unflushed<W: AsyncWrite + Unpin>(
    writer: &mut W,
    frame: &Frame,
) -> Result<()> {
    let payload_len =
        u32::try_from(frame.payload.len()).map_err(|_| NexarError::FrameTooLarge {
            len: u64::try_from(frame.payload.len()).unwrap_or(u64::MAX),
            max: u64::from(u32::MAX),
        })?;
    if payload_len != frame.header.len {
        return Err(NexarError::EncodeFailed(format!(
            "frame header len {} does not match payload len {}",
            frame.header.len, payload_len
        )));
    }
    writer.write_all(&frame.header.encode()).await?;
    if !frame.payload.is_empty() {
        writer.write_all(&frame.payload).await?;
    }
    Ok(())
}

/// Writes and flushes a single multiplexer frame to `writer`.
///
/// # Errors
///
/// Returns encode, frame-size, or I/O errors.
pub async fn write_frame<W: AsyncWrite + Unpin>(writer: &mut W, frame: &Frame) -> Result<()> {
    write_frame_unflushed(writer, frame).await?;
    writer.flush().await?;
    Ok(())
}

#[cfg(test)]
#[path = "frame_tests.rs"]
mod tests;
