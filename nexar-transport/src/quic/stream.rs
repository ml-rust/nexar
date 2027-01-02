//! `quinn` send and receive stream adapters implementing `nexar_core` stream traits.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use nexar_core::{
    BiStream, BoxFuture, NexarError, Priority, RecvStream, Result, SendStream, SplitBiStream,
};
use quinn::{TransportErrorCode, VarInt};

pub(crate) const CRYPTO_ERROR_MIN: u64 = 0x0100;
pub(crate) const CRYPTO_ERROR_MAX: u64 = 0x01ff;

pub(crate) fn is_crypto_error(code: TransportErrorCode) -> bool {
    let raw = u64::from(code);
    (CRYPTO_ERROR_MIN..=CRYPTO_ERROR_MAX).contains(&raw)
}

/// Outbound QUIC stream adapter tracking bytes sent and close accounting.
pub struct QuicSendStream {
    inner: quinn::SendStream,
    bytes_sent: Arc<AtomicU64>,
    streams_closed: Arc<AtomicU64>,
    closed_counted: bool,
    announced: bool,
    finished: bool,
    reset: bool,
}

impl QuicSendStream {
    pub(crate) fn new(
        inner: quinn::SendStream,
        bytes_sent: Arc<AtomicU64>,
        streams_closed: Arc<AtomicU64>,
    ) -> Self {
        Self {
            inner,
            bytes_sent,
            streams_closed,
            closed_counted: false,
            announced: false,
            finished: false,
            reset: false,
        }
    }

    fn mark_closed(&mut self) {
        if !self.closed_counted {
            self.closed_counted = true;
            self.streams_closed.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl SendStream for QuicSendStream {
    fn write_chunk<'a>(&'a mut self, chunk: Bytes) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            if chunk.is_empty() {
                return Ok(());
            }
            let len = u64::try_from(chunk.len()).unwrap_or(u64::MAX);
            match self.inner.write_chunk(chunk).await {
                Ok(()) => {
                    self.announced = true;
                    self.bytes_sent.fetch_add(len, Ordering::Relaxed);
                    Ok(())
                }
                Err(err @ quinn::WriteError::Stopped(_)) => {
                    self.announced = true;
                    Err(map_write_err(err))
                }
                Err(err) => Err(map_write_err(err)),
            }
        })
    }

    fn write_chunks<'a>(&'a mut self, chunks: &'a [Bytes]) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let mut non_empty: Vec<Bytes> = Vec::with_capacity(chunks.len());
            let mut total: u64 = 0;
            for chunk in chunks {
                if !chunk.is_empty() {
                    total = total.saturating_add(u64::try_from(chunk.len()).unwrap_or(u64::MAX));
                    non_empty.push(chunk.clone());
                }
            }
            if non_empty.is_empty() {
                return Ok(());
            }
            match self.inner.write_all_chunks(&mut non_empty).await {
                Ok(()) => {
                    self.announced = true;
                    self.bytes_sent.fetch_add(total, Ordering::Relaxed);
                    Ok(())
                }
                Err(err @ quinn::WriteError::Stopped(_)) => {
                    self.announced = true;
                    Err(map_write_err(err))
                }
                Err(err) => Err(map_write_err(err)),
            }
        })
    }

    fn set_priority(&mut self, priority: Priority) -> Result<()> {
        self.inner
            .set_priority(priority.to_quinn_priority())
            .map_err(map_closed_stream)
    }

    fn finish<'a>(&'a mut self) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            if self.reset {
                return Err(NexarError::Closed);
            }
            if self.finished {
                return Ok(());
            }
            match self.inner.finish() {
                Ok(()) => {
                    self.announced = true;
                    self.finished = true;
                    self.mark_closed();
                    Ok(())
                }
                Err(_) => {
                    self.mark_closed();
                    Err(NexarError::Closed)
                }
            }
        })
    }

    fn reset(&mut self, error_code: u32) -> Result<()> {
        self.announced = true;
        self.reset = true;
        let res = self.inner.reset(VarInt::from_u32(error_code));
        self.mark_closed();
        res.map_err(map_closed_stream)
    }

    fn stopped<'a>(&'a mut self) -> BoxFuture<'a, Result<Option<u32>>> {
        Box::pin(async move {
            if !self.announced {
                match self.inner.write(&[]).await {
                    Ok(_) | Err(quinn::WriteError::ClosedStream) => {
                        self.announced = true;
                    }
                    Err(quinn::WriteError::Stopped(code)) => {
                        self.announced = true;
                        return Ok(Some(varint_to_u32(code)));
                    }
                    Err(err) => return Err(map_write_err(err)),
                }
            }
            match self.inner.stopped().await {
                Ok(Some(code)) => Ok(Some(varint_to_u32(code))),
                Ok(None) => Ok(None),
                Err(quinn::StoppedError::ConnectionLost(err)) => Err(map_conn_err(err)),
                Err(quinn::StoppedError::ZeroRttRejected) => Err(NexarError::PeerDisconnected {
                    reason: "0-RTT data rejected by peer".into(),
                }),
            }
        })
    }
}

impl Drop for QuicSendStream {
    fn drop(&mut self) {
        self.mark_closed();
    }
}

/// Inbound QUIC stream adapter tracking bytes received and close accounting.
pub struct QuicRecvStream {
    inner: quinn::RecvStream,
    bytes_recv: Arc<AtomicU64>,
    streams_closed: Arc<AtomicU64>,
    closed_counted: bool,
    eof: bool,
    stopped: bool,
}

impl QuicRecvStream {
    pub(crate) fn new(
        inner: quinn::RecvStream,
        bytes_recv: Arc<AtomicU64>,
        streams_closed: Arc<AtomicU64>,
    ) -> Self {
        Self {
            inner,
            bytes_recv,
            streams_closed,
            closed_counted: false,
            eof: false,
            stopped: false,
        }
    }

    fn mark_closed(&mut self) {
        if !self.closed_counted {
            self.closed_counted = true;
            self.streams_closed.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl RecvStream for QuicRecvStream {
    fn read_chunk<'a>(&'a mut self, max_len: usize) -> BoxFuture<'a, Result<Option<Bytes>>> {
        Box::pin(async move {
            if max_len == 0 {
                return Ok(Some(Bytes::new()));
            }
            if self.stopped {
                return Err(NexarError::Closed);
            }
            if self.eof {
                return Ok(None);
            }
            loop {
                match self.inner.read_chunk(max_len, true).await {
                    Ok(Some(chunk)) if chunk.bytes.is_empty() => continue,
                    Ok(Some(chunk)) => {
                        let len = u64::try_from(chunk.bytes.len()).unwrap_or(u64::MAX);
                        self.bytes_recv.fetch_add(len, Ordering::Relaxed);
                        return Ok(Some(chunk.bytes));
                    }
                    Ok(None) => {
                        self.eof = true;
                        self.mark_closed();
                        return Ok(None);
                    }
                    Err(err) => {
                        self.mark_closed();
                        return Err(map_read_err(err));
                    }
                }
            }
        })
    }

    fn stop(&mut self, error_code: u32) -> Result<()> {
        if self.eof || self.stopped {
            return Ok(());
        }
        self.stopped = true;
        self.mark_closed();
        self.inner
            .stop(VarInt::from_u32(error_code))
            .map_err(map_closed_stream)
    }
}

impl Drop for QuicRecvStream {
    fn drop(&mut self) {
        self.mark_closed();
    }
}

pub(crate) fn make_bi_stream(
    send: quinn::SendStream,
    recv: quinn::RecvStream,
    bytes_sent: Arc<AtomicU64>,
    bytes_recv: Arc<AtomicU64>,
    streams_closed: Arc<AtomicU64>,
) -> Box<dyn BiStream> {
    let send_half = QuicSendStream::new(send, bytes_sent, Arc::clone(&streams_closed));
    let recv_half = QuicRecvStream::new(recv, bytes_recv, streams_closed);
    Box::new(SplitBiStream::new(Box::new(send_half), Box::new(recv_half)))
}

pub(crate) fn map_conn_err(err: quinn::ConnectionError) -> NexarError {
    match err {
        quinn::ConnectionError::ConnectionClosed(ref frame)
            if is_crypto_error(frame.error_code) =>
        {
            NexarError::AuthFailed(err.to_string())
        }
        quinn::ConnectionError::TransportError(ref te) if is_crypto_error(te.code) => {
            NexarError::AuthFailed(err.to_string())
        }
        other => NexarError::PeerDisconnected {
            reason: other.to_string(),
        },
    }
}

pub(crate) fn map_closed_stream(_err: quinn::ClosedStream) -> NexarError {
    NexarError::Closed
}

fn map_write_err(err: quinn::WriteError) -> NexarError {
    match err {
        quinn::WriteError::Stopped(code) => NexarError::PeerDisconnected {
            reason: format!("stream stopped by peer with code {code}"),
        },
        quinn::WriteError::ConnectionLost(err) => map_conn_err(err),
        quinn::WriteError::ClosedStream => NexarError::Closed,
        quinn::WriteError::ZeroRttRejected => NexarError::PeerDisconnected {
            reason: "0-RTT data rejected by peer".into(),
        },
    }
}

fn map_read_err(err: quinn::ReadError) -> NexarError {
    match err {
        quinn::ReadError::Reset(code) => NexarError::PeerDisconnected {
            reason: format!("stream reset by peer with code {code}"),
        },
        quinn::ReadError::ConnectionLost(err) => map_conn_err(err),
        quinn::ReadError::ClosedStream => NexarError::Closed,
        quinn::ReadError::IllegalOrderedRead => {
            NexarError::transport("illegal ordered read after unordered read")
        }
        quinn::ReadError::ZeroRttRejected => NexarError::PeerDisconnected {
            reason: "0-RTT data rejected by peer".into(),
        },
    }
}

fn varint_to_u32(code: VarInt) -> u32 {
    u32::try_from(code.into_inner()).unwrap_or(u32::MAX)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn error_mappers_preserve_peer_closed_semantics() {
        let conn_err = map_conn_err(quinn::ConnectionError::Reset);
        assert!(conn_err.is_peer_closed());

        let write_stopped = map_write_err(quinn::WriteError::Stopped(VarInt::from_u32(7)));
        assert!(write_stopped.is_peer_closed());

        let write_closed = map_write_err(quinn::WriteError::ClosedStream);
        assert!(matches!(write_closed, NexarError::Closed));

        let read_reset = map_read_err(quinn::ReadError::Reset(VarInt::from_u32(9)));
        assert!(read_reset.is_peer_closed());

        assert_eq!(varint_to_u32(VarInt::from_u32(99)), 99);
        assert_eq!(varint_to_u32(VarInt::MAX), u32::MAX);
    }

    #[test]
    fn map_conn_err_classifies_crypto_errors_as_auth_failed() {
        let crypto_code = TransportErrorCode::crypto(0x2a); // TLS alert 42 (bad_certificate)
        assert!(is_crypto_error(crypto_code));
        assert!(is_crypto_error(TransportErrorCode::crypto(0x00)));
        assert!(is_crypto_error(TransportErrorCode::crypto(0xff)));
        assert!(!is_crypto_error(TransportErrorCode::INTERNAL_ERROR));

        let closed_crypto = map_conn_err(quinn::ConnectionError::ConnectionClosed(
            quinn_proto::ConnectionClose {
                error_code: crypto_code,
                frame_type: None,
                reason: Bytes::from_static(b"bad cert"),
            },
        ));
        assert!(matches!(closed_crypto, NexarError::AuthFailed(_)));
        assert!(closed_crypto.is_auth_error());
        assert!(!closed_crypto.is_retryable());

        let transport_crypto = map_conn_err(quinn::ConnectionError::TransportError(
            quinn_proto::TransportError {
                code: crypto_code,
                frame: None,
                reason: "tls alert".into(),
            },
        ));
        assert!(matches!(transport_crypto, NexarError::AuthFailed(_)));
        assert!(transport_crypto.is_auth_error());
        assert!(!transport_crypto.is_retryable());

        let closed_non_crypto = map_conn_err(quinn::ConnectionError::ConnectionClosed(
            quinn_proto::ConnectionClose {
                error_code: TransportErrorCode::NO_ERROR,
                frame_type: None,
                reason: Bytes::from_static(b"bye"),
            },
        ));
        assert!(matches!(
            closed_non_crypto,
            NexarError::PeerDisconnected { .. }
        ));
        assert!(!closed_non_crypto.is_auth_error());

        let transport_non_crypto = map_conn_err(quinn::ConnectionError::TransportError(
            quinn_proto::TransportError {
                code: TransportErrorCode::INTERNAL_ERROR,
                frame: None,
                reason: "internal".into(),
            },
        ));
        assert!(matches!(
            transport_non_crypto,
            NexarError::PeerDisconnected { .. }
        ));
        assert!(!transport_non_crypto.is_auth_error());
    }
}
