//! Wire codec helpers for stream-0 session handshake frames.

use bytes::{BufMut, Bytes, BytesMut};
use nexar_core::{Capabilities, NexarError, RecvStream, Result, SessionId, TrafficClass};

use crate::handshake::{
    HANDSHAKE_MAGIC, HANDSHAKE_WIRE_VERSION, MAX_HANDSHAKE_BYTES, RejectCode, SessionAccept,
    SessionConnRole, SessionHello, SessionReject,
};

/// Fixed frame header length: magic (4) + version (1) + kind (1) + payload_len (4).
pub(crate) const HEADER_LEN: usize = 10;

pub(crate) const FRAME_HELLO: u8 = 1;
pub(crate) const FRAME_ACCEPT: u8 = 2;
pub(crate) const FRAME_REJECT: u8 = 3;

pub(crate) async fn read_frame(recv: &mut dyn RecvStream) -> Result<(u8, Bytes)> {
    let header = recv.read_exact(HEADER_LEN).await?;
    let (magic, rest) = split_bytes::<4>(&header, "handshake magic")?;
    if magic != HANDSHAKE_MAGIC {
        return Err(NexarError::DecodeFailed(
            "invalid handshake magic header; expected NXSH".into(),
        ));
    }
    let ([wire_version], rest) = split_bytes::<1>(rest, "handshake wire_version")?;
    if wire_version != HANDSHAKE_WIRE_VERSION {
        return Err(NexarError::DecodeFailed(format!(
            "unsupported handshake wire version {wire_version}; expected {HANDSHAKE_WIRE_VERSION}"
        )));
    }
    let ([kind], rest) = split_bytes::<1>(rest, "handshake frame_kind")?;
    let (len_bytes, _) = split_bytes::<4>(rest, "handshake payload_len")?;
    let payload_len = u32::from_le_bytes(len_bytes);
    if u64::from(payload_len) > MAX_HANDSHAKE_BYTES as u64 {
        return Err(NexarError::FrameTooLarge {
            len: u64::from(payload_len),
            max: MAX_HANDSHAKE_BYTES as u64,
        });
    }
    let len_usize = usize::try_from(payload_len).map_err(|_| NexarError::FrameTooLarge {
        len: u64::from(payload_len),
        max: MAX_HANDSHAKE_BYTES as u64,
    })?;
    let payload = recv.read_exact(len_usize).await?;
    Ok((kind, payload))
}

fn wrap_frame(kind: u8, payload: &[u8]) -> Result<Bytes> {
    if payload.len() > MAX_HANDSHAKE_BYTES {
        return Err(NexarError::FrameTooLarge {
            len: payload.len() as u64,
            max: MAX_HANDSHAKE_BYTES as u64,
        });
    }
    let payload_len = u32::try_from(payload.len()).map_err(|_| NexarError::FrameTooLarge {
        len: payload.len() as u64,
        max: MAX_HANDSHAKE_BYTES as u64,
    })?;
    let mut buf = BytesMut::with_capacity(HEADER_LEN + payload.len());
    buf.put_slice(&HANDSHAKE_MAGIC);
    buf.put_u8(HANDSHAKE_WIRE_VERSION);
    buf.put_u8(kind);
    buf.put_u32_le(payload_len);
    buf.put_slice(payload);
    Ok(buf.freeze())
}

pub(crate) fn encode_hello(hello: &SessionHello) -> Result<Bytes> {
    let caps = hello.capabilities.encode()?;
    let caps_len = u16::try_from(caps.len()).map_err(|_| {
        NexarError::EncodeFailed("encoded capabilities length exceeds u16::MAX".into())
    })?;
    let ext_len = u16::try_from(hello.extension.len()).map_err(|_| NexarError::FrameTooLarge {
        len: hello.extension.len() as u64,
        max: MAX_HANDSHAKE_BYTES as u64,
    })?;
    let payload_len = 22usize
        .saturating_add(caps.len())
        .saturating_add(hello.extension.len());
    if payload_len > MAX_HANDSHAKE_BYTES {
        return Err(NexarError::FrameTooLarge {
            len: payload_len as u64,
            max: MAX_HANDSHAKE_BYTES as u64,
        });
    }
    let mut payload = BytesMut::with_capacity(payload_len);
    payload.put_u128_le(hello.session_id.get());
    payload.put_u8(hello.traffic_class as u8);
    payload.put_u8(hello.role as u8);
    payload.put_u16_le(caps_len);
    payload.put_slice(&caps);
    payload.put_u16_le(ext_len);
    payload.put_slice(&hello.extension);
    wrap_frame(FRAME_HELLO, &payload)
}

pub(crate) fn decode_hello(buf: &[u8]) -> Result<SessionHello> {
    let (sid_bytes, rest) = split_bytes::<16>(buf, "session_id")?;
    let ([raw_class], rest) = split_bytes::<1>(rest, "traffic_class")?;
    let traffic_class = TrafficClass::try_from_u8(raw_class).ok_or_else(|| {
        NexarError::DecodeFailed(format!("unknown traffic_class byte {raw_class}"))
    })?;
    let ([raw_role], rest) = split_bytes::<1>(rest, "role")?;
    let role = SessionConnRole::try_from_u8(raw_role)
        .ok_or_else(|| NexarError::DecodeFailed(format!("unknown role byte {raw_role}")))?;
    let (caps_bytes, rest) = read_len_prefixed(rest, "capabilities")?;
    let capabilities = Capabilities::decode(caps_bytes)?;
    let (ext_bytes, rest) = read_len_prefixed(rest, "extension")?;
    if !rest.is_empty() {
        return Err(NexarError::DecodeFailed(format!(
            "SessionHello has {} unexpected trailing bytes",
            rest.len()
        )));
    }
    Ok(SessionHello {
        session_id: SessionId(u128::from_le_bytes(sid_bytes)),
        traffic_class,
        role,
        capabilities,
        extension: Bytes::copy_from_slice(ext_bytes),
    })
}

pub(crate) fn encode_accept(accept: &SessionAccept) -> Result<Bytes> {
    let caps = accept.capabilities.encode()?;
    let caps_len = u16::try_from(caps.len()).map_err(|_| {
        NexarError::EncodeFailed("encoded capabilities length exceeds u16::MAX".into())
    })?;
    let mut payload = BytesMut::with_capacity(19usize.saturating_add(caps.len()));
    payload.put_u128_le(accept.session_id.get());
    payload.put_u8(accept.traffic_class as u8);
    payload.put_u16_le(caps_len);
    payload.put_slice(&caps);
    wrap_frame(FRAME_ACCEPT, &payload)
}

pub(crate) fn decode_accept(buf: &[u8]) -> Result<SessionAccept> {
    let (sid_bytes, rest) = split_bytes::<16>(buf, "session_id")?;
    let ([raw_class], rest) = split_bytes::<1>(rest, "traffic_class")?;
    let traffic_class = TrafficClass::try_from_u8(raw_class).ok_or_else(|| {
        NexarError::DecodeFailed(format!("unknown traffic_class byte {raw_class}"))
    })?;
    let (caps_bytes, rest) = read_len_prefixed(rest, "capabilities")?;
    let capabilities = Capabilities::decode(caps_bytes)?;
    if !rest.is_empty() {
        return Err(NexarError::DecodeFailed(format!(
            "SessionAccept has {} unexpected trailing bytes",
            rest.len()
        )));
    }
    Ok(SessionAccept {
        session_id: SessionId(u128::from_le_bytes(sid_bytes)),
        traffic_class,
        capabilities,
    })
}

pub(crate) fn encode_reject(reject: &SessionReject) -> Result<Bytes> {
    let reason_bytes = reject.reason.as_bytes();
    let reason_len = u16::try_from(reason_bytes.len()).map_err(|_| NexarError::FrameTooLarge {
        len: reason_bytes.len() as u64,
        max: MAX_HANDSHAKE_BYTES as u64,
    })?;
    let mut payload = BytesMut::with_capacity(3usize.saturating_add(reason_bytes.len()));
    payload.put_u8(reject.code as u8);
    payload.put_u16_le(reason_len);
    payload.put_slice(reason_bytes);
    wrap_frame(FRAME_REJECT, &payload)
}

pub(crate) fn decode_reject(buf: &[u8]) -> Result<SessionReject> {
    let ([raw_code], rest) = split_bytes::<1>(buf, "reject code")?;
    let code = RejectCode::try_from_u8(raw_code)
        .ok_or_else(|| NexarError::DecodeFailed(format!("unknown reject code byte {raw_code}")))?;
    let (reason_bytes, rest) = read_len_prefixed(rest, "reject reason")?;
    if !rest.is_empty() {
        return Err(NexarError::DecodeFailed(format!(
            "SessionReject has {} unexpected trailing bytes",
            rest.len()
        )));
    }
    let reason = String::from_utf8(reason_bytes.to_vec())
        .map_err(|_| NexarError::DecodeFailed("reject reason is not valid UTF-8".into()))?;
    Ok(SessionReject { code, reason })
}

pub(crate) fn truncate_utf8(input: &str, max_bytes: usize) -> String {
    if input.len() <= max_bytes {
        return input.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    input.get(..end).unwrap_or("").to_string()
}

fn split_bytes<'a, const N: usize>(input: &'a [u8], field: &str) -> Result<([u8; N], &'a [u8])> {
    let (head, tail) = input.split_at_checked(N).ok_or_else(|| {
        NexarError::DecodeFailed(format!("truncated handshake while reading {field}"))
    })?;
    let arr: [u8; N] = head
        .try_into()
        .map_err(|_| NexarError::DecodeFailed(format!("invalid length while reading {field}")))?;
    Ok((arr, tail))
}

fn read_len_prefixed<'a>(input: &'a [u8], field: &str) -> Result<(&'a [u8], &'a [u8])> {
    let (len_bytes, rest) = split_bytes::<2>(input, field)?;
    let len = usize::from(u16::from_le_bytes(len_bytes));
    rest.split_at_checked(len).ok_or_else(|| {
        NexarError::DecodeFailed(format!("truncated handshake while reading {field}"))
    })
}
