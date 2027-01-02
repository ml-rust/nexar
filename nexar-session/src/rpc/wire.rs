//! Wire framing for RPC call headers, messages, and trailers.

use bytes::{BufMut, Bytes, BytesMut};
use nexar_core::{NexarError, RecvStream, SendStream};

use crate::rpc::error::{RpcError, RpcStatus, RpcStatusError};

/// Magic header prefix identifying an RPC stream.
pub const RPC_MAGIC: [u8; 4] = *b"NXRP";

/// Current RPC wire format version.
pub const RPC_WIRE_VERSION: u8 = 1;

/// Stream reset / stop-sending error code emitted on RPC cancellation.
pub const RPC_CANCEL_CODE: u32 = 4100;

/// Maximum permitted opaque call metadata length in bytes.
pub const MAX_META_BYTES: usize = 1024;

/// Maximum permitted UTF-8 error message length in bytes inside `TrailerError`.
pub const MAX_ERROR_MSG_BYTES: usize = 4096;

/// Default maximum permitted RPC message payload length (16 MiB).
pub const DEFAULT_MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

/// Fixed byte prefix length for an encoded [`CallHeader`].
pub const CALL_HEADER_FIXED_LEN: usize = 22;

/// Fixed byte prefix length for an encoded [`RpcFrame`].
pub const FRAME_PREFIX_LEN: usize = 5;

const FRAME_KIND_MESSAGE: u8 = 1;
const FRAME_KIND_TRAILER_OK: u8 = 2;
const FRAME_KIND_TRAILER_ERROR: u8 = 3;
const INLINE_WRITE_THRESHOLD: usize = 64 * 1024;

/// RPC stream cardinality mode encoded in [`CallHeader`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RpcMode {
    /// Single request message, single response message.
    Unary = 0,
    /// Single request message, stream of response messages.
    ServerStream = 1,
    /// Stream of request messages, single response message.
    ClientStream = 2,
    /// Concurrent streams of request and response messages.
    BidiStream = 3,
}

impl RpcMode {
    /// Decodes a wire byte into an [`RpcMode`].
    #[must_use]
    pub const fn try_from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Unary),
            1 => Some(Self::ServerStream),
            2 => Some(Self::ClientStream),
            3 => Some(Self::BidiStream),
            _ => None,
        }
    }

    /// Encodes this mode as its wire byte.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Header sent once at the start of every client-initiated RPC stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallHeader {
    /// Call streaming mode.
    pub mode: RpcMode,
    /// Payload codec identifier (`CodecInfo::codec_id`).
    pub codec_id: u8,
    /// Reserved bit flags for future wire extensions.
    pub flags: u8,
    /// Numeric method identifier.
    pub method_id: u32,
    /// Relative call deadline in milliseconds (`0` means no deadline).
    pub deadline_ms: u64,
    /// Opaque call metadata (at most [`MAX_META_BYTES`] bytes).
    pub metadata: Bytes,
}

/// Framed item carried on an RPC stream after [`CallHeader`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RpcFrame {
    /// Encoded request or response payload.
    Message(Bytes),
    /// Clean end-of-stream trailer with OK status.
    TrailerOk,
    /// Terminal error trailer carrying status code and message.
    TrailerError(RpcStatusError),
}

/// Writes an encoded [`CallHeader`] to `send`.
///
/// # Errors
///
/// Returns [`RpcError::Codec`] if metadata exceeds [`MAX_META_BYTES`], or
/// [`RpcError::Transport`] on stream write failure.
pub async fn write_call_header(
    send: &mut dyn SendStream,
    header: &CallHeader,
) -> Result<(), RpcError> {
    if header.metadata.len() > MAX_META_BYTES {
        return Err(RpcError::Codec(format!(
            "call metadata length {} exceeds max {MAX_META_BYTES}",
            header.metadata.len()
        )));
    }
    let meta_len = u16::try_from(header.metadata.len())
        .map_err(|_| RpcError::Codec("call metadata length overflows u16".into()))?;
    let mut buf = BytesMut::with_capacity(CALL_HEADER_FIXED_LEN + header.metadata.len());
    buf.put_slice(&RPC_MAGIC);
    buf.put_u8(RPC_WIRE_VERSION);
    buf.put_u8(header.mode.as_u8());
    buf.put_u8(header.codec_id);
    buf.put_u8(header.flags);
    buf.put_u32_le(header.method_id);
    buf.put_u64_le(header.deadline_ms);
    buf.put_u16_le(meta_len);
    buf.put_slice(&header.metadata);
    send.write_chunk(buf.freeze()).await?;
    Ok(())
}

/// Reads and checks a [`CallHeader`] from `recv`, bounding `meta_len` before allocation.
///
/// # Errors
///
/// Returns [`RpcError::Codec`] on invalid magic, version, mode, or oversized metadata,
/// or [`RpcError::Transport`] on stream read failure.
pub async fn read_call_header(recv: &mut dyn RecvStream) -> Result<CallHeader, RpcError> {
    let raw = recv.read_exact(CALL_HEADER_FIXED_LEN).await?;
    let (magic, rest) = split_array::<4>(&raw, "magic")?;
    if magic != RPC_MAGIC {
        return Err(RpcError::Codec(
            "invalid rpc header magic; expected NXRP".into(),
        ));
    }
    let ([version], rest) = split_array::<1>(rest, "version")?;
    if version != RPC_WIRE_VERSION {
        return Err(RpcError::Codec(format!(
            "unsupported rpc wire version {version}; expected {RPC_WIRE_VERSION}"
        )));
    }
    let ([raw_mode], rest) = split_array::<1>(rest, "mode")?;
    let mode = RpcMode::try_from_u8(raw_mode)
        .ok_or_else(|| RpcError::Codec(format!("unknown rpc mode byte {raw_mode}")))?;
    let ([codec_id], rest) = split_array::<1>(rest, "codec_id")?;
    let ([flags], rest) = split_array::<1>(rest, "flags")?;
    let (method_bytes, rest) = split_array::<4>(rest, "method_id")?;
    let (deadline_bytes, rest) = split_array::<8>(rest, "deadline_ms")?;
    let (meta_len_bytes, rest) = split_array::<2>(rest, "meta_len")?;
    if !rest.is_empty() {
        return Err(RpcError::Codec(
            "unexpected trailing bytes in header".into(),
        ));
    }

    let method_id = u32::from_le_bytes(method_bytes);
    let deadline_ms = u64::from_le_bytes(deadline_bytes);
    let meta_len = usize::from(u16::from_le_bytes(meta_len_bytes));
    if meta_len > MAX_META_BYTES {
        return Err(RpcError::Codec(format!(
            "call metadata length {meta_len} exceeds max {MAX_META_BYTES}"
        )));
    }
    let metadata = if meta_len == 0 {
        Bytes::new()
    } else {
        recv.read_exact(meta_len).await?
    };
    Ok(CallHeader {
        mode,
        codec_id,
        flags,
        method_id,
        deadline_ms,
        metadata,
    })
}

/// Writes an [`RpcFrame`] to `send`, rejecting oversized messages before writing.
///
/// Error trailer messages longer than [`MAX_ERROR_MSG_BYTES`] are truncated on a
/// UTF-8 character boundary so error reporting stays bounded.
///
/// # Errors
///
/// Returns [`RpcError::Codec`] if a message exceeds `max_message_bytes` or `u32::MAX`,
/// or [`RpcError::Transport`] on stream write failure.
pub async fn write_frame(
    send: &mut dyn SendStream,
    frame: &RpcFrame,
    max_message_bytes: usize,
) -> Result<(), RpcError> {
    match frame {
        RpcFrame::Message(payload) => {
            if payload.len() > max_message_bytes {
                return Err(RpcError::Codec(format!(
                    "rpc message length {} exceeds max {max_message_bytes}",
                    payload.len()
                )));
            }
            let len_u32 = u32::try_from(payload.len())
                .map_err(|_| RpcError::Codec("rpc message length overflows u32".into()))?;
            if payload.is_empty() {
                let mut prefix = BytesMut::with_capacity(FRAME_PREFIX_LEN);
                prefix.put_u8(FRAME_KIND_MESSAGE);
                prefix.put_u32_le(0);
                send.write_chunk(prefix.freeze()).await?;
            } else if payload.len() <= INLINE_WRITE_THRESHOLD {
                let mut buf = BytesMut::with_capacity(FRAME_PREFIX_LEN + payload.len());
                buf.put_u8(FRAME_KIND_MESSAGE);
                buf.put_u32_le(len_u32);
                buf.put_slice(payload);
                send.write_chunk(buf.freeze()).await?;
            } else {
                let mut prefix = BytesMut::with_capacity(FRAME_PREFIX_LEN);
                prefix.put_u8(FRAME_KIND_MESSAGE);
                prefix.put_u32_le(len_u32);
                let chunks = [prefix.freeze(), payload.clone()];
                send.write_chunks(&chunks).await?;
            }
        }
        RpcFrame::TrailerOk => {
            let mut buf = BytesMut::with_capacity(FRAME_PREFIX_LEN);
            buf.put_u8(FRAME_KIND_TRAILER_OK);
            buf.put_u32_le(0);
            send.write_chunk(buf.freeze()).await?;
        }
        RpcFrame::TrailerError(status_err) => {
            let msg = truncate_utf8(&status_err.message, MAX_ERROR_MSG_BYTES);
            let body_len = 2usize
                .checked_add(msg.len())
                .ok_or_else(|| RpcError::Codec("error trailer length overflow".into()))?;
            let len_u32 = u32::try_from(body_len)
                .map_err(|_| RpcError::Codec("error trailer length overflows u32".into()))?;
            let mut buf = BytesMut::with_capacity(FRAME_PREFIX_LEN + body_len);
            buf.put_u8(FRAME_KIND_TRAILER_ERROR);
            buf.put_u32_le(len_u32);
            buf.put_u16_le(status_err.code.to_u16());
            buf.put_slice(msg.as_bytes());
            send.write_chunk(buf.freeze()).await?;
        }
    }
    Ok(())
}

/// Reads the next [`RpcFrame`] from `recv`, returning `Ok(None)` on clean EOF at a frame boundary.
///
/// Checks declared frame length against `max_message_bytes` (or `2 + MAX_ERROR_MSG_BYTES`
/// for error trailers) before allocating the body buffer.
///
/// # Errors
///
/// Returns [`RpcError::Codec`] on malformed frames or oversized lengths, or
/// [`RpcError::Transport`] on stream read error or mid-frame EOF.
pub async fn read_frame(
    recv: &mut dyn RecvStream,
    max_message_bytes: usize,
) -> Result<Option<RpcFrame>, RpcError> {
    let Some(prefix) = read_exact_or_eof(recv, FRAME_PREFIX_LEN).await? else {
        return Ok(None);
    };
    let ([kind], rest) = split_array::<1>(&prefix, "frame_kind")?;
    let (len_bytes, rest) = split_array::<4>(rest, "frame_len")?;
    if !rest.is_empty() {
        return Err(RpcError::Codec(
            "unexpected trailing bytes in frame prefix".into(),
        ));
    }
    let body_len = usize::try_from(u32::from_le_bytes(len_bytes))
        .map_err(|_| RpcError::Codec("frame length overflows usize".into()))?;

    match kind {
        FRAME_KIND_MESSAGE => {
            if body_len > max_message_bytes {
                return Err(RpcError::Codec(format!(
                    "rpc message length {body_len} exceeds max {max_message_bytes}"
                )));
            }
            let payload = if body_len == 0 {
                Bytes::new()
            } else {
                recv.read_exact(body_len).await?
            };
            Ok(Some(RpcFrame::Message(payload)))
        }
        FRAME_KIND_TRAILER_OK => {
            if body_len != 0 {
                return Err(RpcError::Codec(format!(
                    "TrailerOk frame must have zero length, got {body_len}"
                )));
            }
            Ok(Some(RpcFrame::TrailerOk))
        }
        FRAME_KIND_TRAILER_ERROR => {
            let max_err_len = 2 + MAX_ERROR_MSG_BYTES;
            if body_len < 2 || body_len > max_err_len {
                return Err(RpcError::Codec(format!(
                    "TrailerError length {body_len} outside valid range 2..={max_err_len}"
                )));
            }
            let body = recv.read_exact(body_len).await?;
            let (code_bytes, msg_bytes) = split_array::<2>(&body, "status_code")?;
            let code = RpcStatus::from_u16(u16::from_le_bytes(code_bytes));
            let message = String::from_utf8(msg_bytes.to_vec())
                .map_err(|_| RpcError::Codec("TrailerError message is not valid UTF-8".into()))?;
            Ok(Some(RpcFrame::TrailerError(RpcStatusError {
                code,
                message,
            })))
        }
        other => Err(RpcError::Codec(format!("unknown rpc frame kind {other}"))),
    }
}

async fn read_exact_or_eof(
    recv: &mut dyn RecvStream,
    len: usize,
) -> Result<Option<Bytes>, RpcError> {
    match recv.read_chunk(len).await? {
        None => Ok(None),
        Some(chunk) if chunk.is_empty() => Err(RpcError::Transport(NexarError::DecodeFailed(
            "read_chunk returned empty chunk while reading frame prefix".into(),
        ))),
        Some(chunk) if chunk.len() > len => {
            Err(RpcError::Transport(NexarError::DecodeFailed(format!(
                "read_chunk returned {} bytes, exceeding requested {len}",
                chunk.len()
            ))))
        }
        Some(chunk) if chunk.len() == len => Ok(Some(chunk)),
        Some(chunk) => {
            let rest = recv.read_exact(len - chunk.len()).await?;
            let mut buf = BytesMut::with_capacity(len);
            buf.extend_from_slice(&chunk);
            buf.extend_from_slice(&rest);
            Ok(Some(buf.freeze()))
        }
    }
}

fn split_array<'a, const N: usize>(
    input: &'a [u8],
    field: &str,
) -> Result<([u8; N], &'a [u8]), RpcError> {
    let (head, tail) = input
        .split_at_checked(N)
        .ok_or_else(|| RpcError::Codec(format!("truncated rpc bytes while reading {field}")))?;
    let arr: [u8; N] = head
        .try_into()
        .map_err(|_| RpcError::Codec(format!("invalid length while reading {field}")))?;
    Ok((arr, tail))
}

fn truncate_utf8(input: &str, max_bytes: usize) -> &str {
    if input.len() <= max_bytes {
        return input;
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    input.get(..end).unwrap_or("")
}

#[cfg(test)]
#[path = "wire_tests.rs"]
mod tests;
