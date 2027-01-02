//! Wire codec and responder for `NXPG` active liveness ping streams.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use bytes::Bytes;
use nexar_core::{NexarError, RecvStream, Result, SendStream};
use tokio::sync::watch;
use tokio::time::Instant;

/// Four-byte magic prefix identifying an active liveness ping stream.
pub const PING_MAGIC: [u8; 4] = *b"NXPG";

/// Current active liveness ping wire format version.
pub const PING_WIRE_VERSION: u8 = 1;

/// Fixed byte length of a ping or pong frame: `magic[4] || version[1] || nonce[8 LE]`.
pub const PING_FRAME_LEN: usize = 13;

/// Remaining ping payload bytes after the 4-byte protocol magic.
pub(crate) const PING_TAIL_LEN: usize = PING_FRAME_LEN - 4;

/// Stream reset / stop-sending code emitted when the dispatcher rejects a stream.
pub(crate) const DISPATCH_REJECT_CODE: u32 = 4200;

/// Atomic counters backing [`DispatcherStats`](crate::dispatch::DispatcherStats).
#[derive(Default)]
pub(crate) struct AtomicDispatcherStats {
    pub(crate) routed: AtomicU64,
    pub(crate) unknown_protocol: AtomicU64,
    pub(crate) queue_full: AtomicU64,
    pub(crate) peek_failed: AtomicU64,
    pub(crate) pings_answered: AtomicU64,
}

impl AtomicDispatcherStats {
    pub(crate) fn inc_routed(&self) {
        self.routed.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn inc_unknown_protocol(&self) {
        self.unknown_protocol.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn inc_queue_full(&self) {
        self.queue_full.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn inc_peek_failed(&self) {
        self.peek_failed.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn inc_pings_answered(&self) {
        self.pings_answered.fetch_add(1, Ordering::Relaxed);
    }
}

/// Encodes a 13-byte `NXPG` ping or pong frame with `nonce` in little-endian order.
#[must_use]
pub(crate) fn encode_ping_frame(nonce: u64) -> [u8; PING_FRAME_LEN] {
    let [m0, m1, m2, m3] = PING_MAGIC;
    let [n0, n1, n2, n3, n4, n5, n6, n7] = nonce.to_le_bytes();
    [
        m0,
        m1,
        m2,
        m3,
        PING_WIRE_VERSION,
        n0,
        n1,
        n2,
        n3,
        n4,
        n5,
        n6,
        n7,
    ]
}

/// Decodes and checks a full 13-byte `NXPG` ping or pong frame, returning its nonce.
pub(crate) fn decode_ping_frame(raw: &[u8]) -> Result<u64> {
    if raw.len() != PING_FRAME_LEN {
        return Err(NexarError::DecodeFailed(format!(
            "invalid ping frame length {}; expected {PING_FRAME_LEN}",
            raw.len()
        )));
    }
    let (magic, rest) = raw
        .split_at_checked(4)
        .ok_or_else(|| NexarError::DecodeFailed("truncated ping magic".into()))?;
    if magic != PING_MAGIC {
        return Err(NexarError::DecodeFailed(
            "invalid ping magic; expected NXPG".into(),
        ));
    }
    decode_ping_tail(rest)
}

/// Decodes and checks the 9 bytes following `NXPG` (`version[1] || nonce[8 LE]`).
pub(crate) fn decode_ping_tail(tail: &[u8]) -> Result<u64> {
    if tail.len() != PING_TAIL_LEN {
        return Err(NexarError::DecodeFailed(format!(
            "invalid ping tail length {}; expected {PING_TAIL_LEN}",
            tail.len()
        )));
    }
    let (ver, nonce_bytes) = tail
        .split_at_checked(1)
        .ok_or_else(|| NexarError::DecodeFailed("truncated ping version".into()))?;
    let version = ver
        .first()
        .copied()
        .ok_or_else(|| NexarError::DecodeFailed("missing ping version".into()))?;
    if version != PING_WIRE_VERSION {
        return Err(NexarError::DecodeFailed(format!(
            "unsupported ping wire version {version}; expected {PING_WIRE_VERSION}"
        )));
    }
    let nonce_arr: [u8; 8] = nonce_bytes
        .try_into()
        .map_err(|_| NexarError::DecodeFailed("invalid ping nonce length".into()))?;
    Ok(u64::from_le_bytes(nonce_arr))
}

/// Handles one `NXPG` ping stream after its 4-byte magic has already been read.
pub(crate) async fn handle_ping_stream(
    mut send: Box<dyn SendStream>,
    mut recv: Box<dyn RecvStream>,
    ping_timeout: Duration,
    shutdown_rx: &mut watch::Receiver<bool>,
    stats: &AtomicDispatcherStats,
) {
    let Some(deadline) = Instant::now().checked_add(ping_timeout) else {
        abort_bi(send.as_mut(), recv.as_mut());
        stats.inc_peek_failed();
        return;
    };
    let tail = tokio::select! {
        biased;
        _ = wait_shutdown(shutdown_rx) => {
            abort_bi(send.as_mut(), recv.as_mut());
            return;
        }
        res = tokio::time::timeout_at(deadline, recv.read_exact(PING_TAIL_LEN)) => match res {
            Ok(Ok(bytes)) => bytes,
            _ => {
                abort_bi(send.as_mut(), recv.as_mut());
                stats.inc_peek_failed();
                return;
            }
        },
    };
    let Ok(nonce) = decode_ping_tail(&tail) else {
        abort_bi(send.as_mut(), recv.as_mut());
        stats.inc_peek_failed();
        return;
    };
    let pong = Bytes::copy_from_slice(&encode_ping_frame(nonce));
    let write_res = tokio::select! {
        biased;
        _ = wait_shutdown(shutdown_rx) => {
            abort_bi(send.as_mut(), recv.as_mut());
            return;
        }
        res = tokio::time::timeout_at(deadline, async {
            send.write_chunk(pong).await?;
            send.finish().await
        }) => res,
    };
    if matches!(write_res, Ok(Ok(()))) {
        stats.inc_pings_answered();
    } else {
        abort_bi(send.as_mut(), recv.as_mut());
        stats.inc_peek_failed();
    }
}

pub(crate) async fn wait_shutdown(rx: &mut watch::Receiver<bool>) {
    let _ = rx.wait_for(|&stopped| stopped).await;
}

pub(crate) fn abort_bi(send: &mut dyn SendStream, recv: &mut dyn RecvStream) {
    let _ = send.reset(DISPATCH_REJECT_CODE);
    let _ = recv.stop(DISPATCH_REJECT_CODE);
}

pub(crate) fn stop_uni(recv: &mut dyn RecvStream) {
    let _ = recv.stop(DISPATCH_REJECT_CODE);
}
