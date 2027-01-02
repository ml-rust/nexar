//! Runtime-agnostic async stream traits and boxed future alias.

use std::future::Future;
use std::pin::Pin;

use bytes::{Bytes, BytesMut};

use crate::{NexarError, Priority, Result};

/// Heap-allocated, `Send` future alias used by dyn-compatible async traits.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Unidirectional or half of a bidirectional outbound stream.
pub trait SendStream: Send + Sync {
    /// Writes a single chunk to the stream.
    fn write_chunk<'a>(&'a mut self, chunk: Bytes) -> BoxFuture<'a, Result<()>>;

    /// Writes each non-empty chunk sequentially via [`SendStream::write_chunk`].
    ///
    /// On error, earlier non-empty chunks have already been written to the stream.
    fn write_chunks<'a>(&'a mut self, chunks: &'a [Bytes]) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            for chunk in chunks {
                if chunk.is_empty() {
                    continue;
                }
                self.write_chunk(chunk.clone()).await?;
            }
            Ok(())
        })
    }

    /// Updates the stream scheduling priority.
    fn set_priority(&mut self, priority: Priority) -> Result<()>;

    /// Gracefully finishes the outbound stream, flushing buffered bytes.
    fn finish<'a>(&'a mut self) -> BoxFuture<'a, Result<()>>;

    /// Abruptly resets the outbound stream with `error_code`.
    fn reset(&mut self, error_code: u32) -> Result<()>;

    /// Waits for the peer to stop reading, returning its error code if sent.
    fn stopped<'a>(&'a mut self) -> BoxFuture<'a, Result<Option<u32>>>;
}

/// Unidirectional or half of a bidirectional inbound stream.
pub trait RecvStream: Send + Sync {
    /// Reads up to `max_len` bytes from the stream.
    ///
    /// Returns `Ok(None)` on clean EOF. When `max_len == 0`, returns
    /// `Ok(Some(Bytes::new()))` without blocking. For `max_len > 0`,
    /// implementations must return non-empty bytes or `Ok(None)` on EOF.
    fn read_chunk<'a>(&'a mut self, max_len: usize) -> BoxFuture<'a, Result<Option<Bytes>>>;

    /// Reads exactly `len` bytes into a single [`Bytes`] buffer.
    ///
    /// Returns [`NexarError::PeerDisconnected`] on premature EOF and
    /// [`NexarError::DecodeFailed`] if an implementation returns an empty chunk
    /// while bytes remain or more bytes than requested.
    fn read_exact<'a>(&'a mut self, len: usize) -> BoxFuture<'a, Result<Bytes>> {
        Box::pin(async move {
            if len == 0 {
                return Ok(Bytes::new());
            }
            let mut buf = BytesMut::with_capacity(len.min(64 * 1024));
            while buf.len() < len {
                let remaining = len - buf.len();
                match self.read_chunk(remaining).await? {
                    Some(chunk) if chunk.is_empty() => {
                        return Err(NexarError::DecodeFailed(
                            "read_chunk returned empty chunk while bytes remain".into(),
                        ));
                    }
                    Some(chunk) if chunk.len() > remaining => {
                        return Err(NexarError::DecodeFailed(format!(
                            "read_chunk returned {} bytes, exceeding requested {remaining}",
                            chunk.len()
                        )));
                    }
                    Some(chunk) => {
                        buf.extend_from_slice(&chunk);
                    }
                    None => {
                        return Err(NexarError::PeerDisconnected {
                            reason: format!("premature EOF after {} of {len} bytes", buf.len()),
                        });
                    }
                }
            }
            Ok(buf.freeze())
        })
    }

    /// Requests that the peer stop sending on this stream with `error_code`.
    fn stop(&mut self, error_code: u32) -> Result<()>;
}

/// Bidirectional stream combining a [`SendStream`] and a [`RecvStream`].
pub trait BiStream: Send {
    /// Consumes the bidirectional stream and returns its send and receive halves.
    fn split(self: Box<Self>) -> (Box<dyn SendStream>, Box<dyn RecvStream>);

    /// Returns a mutable reference to the outbound half.
    fn send_mut(&mut self) -> &mut dyn SendStream;

    /// Returns a mutable reference to the inbound half.
    fn recv_mut(&mut self) -> &mut dyn RecvStream;
}

/// Concrete [`BiStream`] wrapper over separate send and receive halves.
pub struct SplitBiStream {
    send: Box<dyn SendStream>,
    recv: Box<dyn RecvStream>,
}

impl SplitBiStream {
    /// Wraps a send half and a receive half as a [`BiStream`].
    #[must_use]
    pub fn new(send: Box<dyn SendStream>, recv: Box<dyn RecvStream>) -> Self {
        Self { send, recv }
    }
}

impl BiStream for SplitBiStream {
    fn split(self: Box<Self>) -> (Box<dyn SendStream>, Box<dyn RecvStream>) {
        (self.send, self.recv)
    }

    fn send_mut(&mut self) -> &mut dyn SendStream {
        self.send.as_mut()
    }

    fn recv_mut(&mut self) -> &mut dyn RecvStream {
        self.recv.as_mut()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::task::{Context, Poll, Waker};

    fn poll_ready<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => unreachable!("test future must resolve immediately"),
        }
    }

    #[derive(Default)]
    struct MockSend {
        chunks: Vec<Bytes>,
        fail_after: Option<usize>,
        priority: Option<Priority>,
        finished: bool,
        reset_code: Option<u32>,
    }

    impl SendStream for MockSend {
        fn write_chunk<'a>(&'a mut self, chunk: Bytes) -> BoxFuture<'a, Result<()>> {
            if self.fail_after == Some(self.chunks.len()) {
                return Box::pin(async { Err(NexarError::Closed) });
            }
            self.chunks.push(chunk);
            Box::pin(async { Ok(()) })
        }

        fn set_priority(&mut self, priority: Priority) -> Result<()> {
            self.priority = Some(priority);
            Ok(())
        }

        fn finish<'a>(&'a mut self) -> BoxFuture<'a, Result<()>> {
            self.finished = true;
            Box::pin(async { Ok(()) })
        }

        fn reset(&mut self, error_code: u32) -> Result<()> {
            self.reset_code = Some(error_code);
            Ok(())
        }

        fn stopped<'a>(&'a mut self) -> BoxFuture<'a, Result<Option<u32>>> {
            let code = self.reset_code;
            Box::pin(async move { Ok(code) })
        }
    }

    struct MockRecv {
        chunks: VecDeque<Bytes>,
        stop_code: Option<u32>,
    }

    impl RecvStream for MockRecv {
        fn read_chunk<'a>(&'a mut self, max_len: usize) -> BoxFuture<'a, Result<Option<Bytes>>> {
            if max_len == 0 {
                return Box::pin(async { Ok(Some(Bytes::new())) });
            }
            let next = self.chunks.pop_front();
            Box::pin(async move { Ok(next) })
        }

        fn stop(&mut self, error_code: u32) -> Result<()> {
            self.stop_code = Some(error_code);
            Ok(())
        }
    }

    #[test]
    fn dyn_compatibility_for_stream_traits() {
        let send: Box<dyn SendStream> = Box::new(MockSend::default());
        let recv: Box<dyn RecvStream> = Box::new(MockRecv {
            chunks: VecDeque::new(),
            stop_code: None,
        });
        let bi: Box<dyn BiStream> = Box::new(SplitBiStream::new(send, recv));
        let (_s, _r) = bi.split();
    }

    #[test]
    fn send_stream_write_chunks_forwards_sequentially() {
        let mut send = MockSend::default();
        let batch = vec![
            Bytes::from_static(b"one"),
            Bytes::from_static(b"two"),
            Bytes::from_static(b"three"),
        ];
        poll_ready(send.write_chunks(&batch)).unwrap();
        assert_eq!(send.chunks, batch);
    }

    #[test]
    fn recv_stream_read_exact_multi_chunk_and_zero() {
        let mut recv = MockRecv {
            chunks: VecDeque::from([Bytes::from_static(b"he"), Bytes::from_static(b"llo")]),
            stop_code: None,
        };
        assert_eq!(poll_ready(recv.read_exact(0)).unwrap(), Bytes::new());
        assert_eq!(
            poll_ready(recv.read_exact(5)).unwrap(),
            Bytes::from_static(b"hello")
        );
    }

    #[test]
    fn recv_stream_read_exact_premature_eof() {
        let mut recv = MockRecv {
            chunks: VecDeque::from([Bytes::from_static(b"ab")]),
            stop_code: None,
        };
        let err = poll_ready(recv.read_exact(5)).unwrap_err();
        assert!(matches!(err, NexarError::PeerDisconnected { .. }));
    }

    #[test]
    fn recv_stream_read_exact_rejects_overshoot() {
        let mut recv = MockRecv {
            chunks: VecDeque::from([Bytes::from_static(b"toolong")]),
            stop_code: None,
        };
        let err = poll_ready(recv.read_exact(4)).unwrap_err();
        assert!(matches!(err, NexarError::DecodeFailed(_)));
    }

    #[test]
    fn recv_stream_read_exact_rejects_empty_chunk() {
        let mut recv = MockRecv {
            chunks: VecDeque::from([Bytes::new()]),
            stop_code: None,
        };
        let err = poll_ready(recv.read_exact(4)).unwrap_err();
        assert!(matches!(err, NexarError::DecodeFailed(_)));
    }

    #[test]
    fn recv_stream_read_exact_huge_len_premature_eof() {
        let mut recv = MockRecv {
            chunks: VecDeque::from([Bytes::from_static(b"ab")]),
            stop_code: None,
        };
        let err = poll_ready(recv.read_exact(usize::MAX)).unwrap_err();
        assert!(matches!(err, NexarError::PeerDisconnected { .. }));
    }

    #[test]
    fn send_stream_write_chunks_skips_empty_and_propagates_error() {
        let mut send = MockSend {
            fail_after: Some(1),
            ..MockSend::default()
        };
        let batch = vec![
            Bytes::new(),
            Bytes::from_static(b"one"),
            Bytes::new(),
            Bytes::from_static(b"two"),
        ];
        let err = poll_ready(send.write_chunks(&batch)).unwrap_err();
        assert!(matches!(err, NexarError::Closed));
        assert_eq!(send.chunks, vec![Bytes::from_static(b"one")]);
    }

    #[test]
    fn split_bi_stream_access_and_split() {
        let send = Box::new(MockSend::default());
        let recv = Box::new(MockRecv {
            chunks: VecDeque::from([Bytes::from_static(b"ok")]),
            stop_code: None,
        });
        let mut bi: Box<dyn BiStream> = Box::new(SplitBiStream::new(send, recv));

        poll_ready(bi.send_mut().write_chunk(Bytes::from_static(b"ping"))).unwrap();
        let data = poll_ready(bi.recv_mut().read_chunk(2)).unwrap();
        assert_eq!(data, Some(Bytes::from_static(b"ok")));

        let (mut s, mut r) = bi.split();
        poll_ready(s.finish()).unwrap();
        r.stop(7).unwrap();
    }
}
