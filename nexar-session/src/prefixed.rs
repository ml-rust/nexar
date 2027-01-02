//! Stream adapters that replay an already-peeked byte prefix before delegating.

use bytes::Bytes;
use nexar_core::{BiStream, BoxFuture, RecvStream, Result, SendStream};

/// [`RecvStream`] wrapper that yields an initial `prefix` before reading from `inner`.
pub struct PrefixedRecvStream {
    prefix: Bytes,
    inner: Box<dyn RecvStream>,
}

impl PrefixedRecvStream {
    /// Creates a [`PrefixedRecvStream`] replaying `prefix` ahead of `inner`.
    #[must_use]
    pub fn new(prefix: Bytes, inner: Box<dyn RecvStream>) -> Self {
        Self { prefix, inner }
    }

    /// Returns the number of unread prefix bytes remaining.
    #[must_use]
    pub fn remaining_prefix(&self) -> usize {
        self.prefix.len()
    }
}

impl RecvStream for PrefixedRecvStream {
    fn read_chunk<'a>(&'a mut self, max_len: usize) -> BoxFuture<'a, Result<Option<Bytes>>> {
        if max_len == 0 {
            return Box::pin(async { Ok(Some(Bytes::new())) });
        }
        if !self.prefix.is_empty() {
            let take = self.prefix.len().min(max_len);
            let chunk = self.prefix.split_to(take);
            return Box::pin(async move { Ok(Some(chunk)) });
        }
        self.inner.read_chunk(max_len)
    }

    fn stop(&mut self, error_code: u32) -> Result<()> {
        self.inner.stop(error_code)
    }
}

/// [`BiStream`] wrapper pairing a [`SendStream`] with a [`PrefixedRecvStream`].
pub struct PrefixedBiStream {
    send: Box<dyn SendStream>,
    recv: PrefixedRecvStream,
}

impl PrefixedBiStream {
    /// Creates a [`PrefixedBiStream`] from `send` and `recv`.
    #[must_use]
    pub fn new(send: Box<dyn SendStream>, recv: PrefixedRecvStream) -> Self {
        Self { send, recv }
    }
}

impl BiStream for PrefixedBiStream {
    fn split(self: Box<Self>) -> (Box<dyn SendStream>, Box<dyn RecvStream>) {
        (self.send, Box::new(self.recv))
    }

    fn send_mut(&mut self) -> &mut dyn SendStream {
        self.send.as_mut()
    }

    fn recv_mut(&mut self) -> &mut dyn RecvStream {
        &mut self.recv
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use nexar_core::Priority;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    struct MockRecv {
        chunks: VecDeque<Bytes>,
        stop_code: Arc<Mutex<Option<u32>>>,
    }

    impl RecvStream for MockRecv {
        fn read_chunk<'a>(&'a mut self, max_len: usize) -> BoxFuture<'a, Result<Option<Bytes>>> {
            if max_len == 0 {
                return Box::pin(async { Ok(Some(Bytes::new())) });
            }
            let next = self
                .chunks
                .pop_front()
                .map(|mut b| b.split_to(b.len().min(max_len)));
            Box::pin(async move { Ok(next) })
        }

        fn stop(&mut self, error_code: u32) -> Result<()> {
            *self.stop_code.lock().unwrap() = Some(error_code);
            Ok(())
        }
    }

    struct MockSend;

    impl SendStream for MockSend {
        fn write_chunk<'a>(&'a mut self, _c: Bytes) -> BoxFuture<'a, Result<()>> {
            Box::pin(async { Ok(()) })
        }
        fn set_priority(&mut self, _p: Priority) -> Result<()> {
            Ok(())
        }
        fn finish<'a>(&'a mut self) -> BoxFuture<'a, Result<()>> {
            Box::pin(async { Ok(()) })
        }
        fn reset(&mut self, _code: u32) -> Result<()> {
            Ok(())
        }
        fn stopped<'a>(&'a mut self) -> BoxFuture<'a, Result<Option<u32>>> {
            Box::pin(async { Ok(None) })
        }
    }

    #[tokio::test]
    async fn replays_prefix_then_delegates_and_handles_zero_len() {
        let stop_code = Arc::new(Mutex::new(None));
        let inner = MockRecv {
            chunks: VecDeque::from([Bytes::from_static(b"tail")]),
            stop_code: Arc::clone(&stop_code),
        };
        let mut stream = PrefixedRecvStream::new(Bytes::from_static(b"NXRP"), Box::new(inner));
        assert_eq!(stream.remaining_prefix(), 4);
        assert_eq!(stream.read_chunk(0).await.unwrap(), Some(Bytes::new()));
        assert_eq!(
            stream.read_chunk(2).await.unwrap(),
            Some(Bytes::from_static(b"NX"))
        );
        assert_eq!(stream.remaining_prefix(), 2);
        assert_eq!(
            stream.read_exact(6).await.unwrap(),
            Bytes::from_static(b"RPtail")
        );
        assert_eq!(stream.remaining_prefix(), 0);
        assert_eq!(stream.read_chunk(4).await.unwrap(), None);
        stream.stop(77).unwrap();
        assert_eq!(*stop_code.lock().unwrap(), Some(77));
    }

    #[tokio::test]
    async fn prefixed_bi_stream_split_preserves_prefix() {
        let inner = MockRecv {
            chunks: VecDeque::from([Bytes::from_static(b"body")]),
            stop_code: Arc::new(Mutex::new(None)),
        };
        let bi: Box<dyn BiStream> = Box::new(PrefixedBiStream::new(
            Box::new(MockSend),
            PrefixedRecvStream::new(Bytes::from_static(b"NXVS"), Box::new(inner)),
        ));
        let (_send, mut recv) = bi.split();
        assert_eq!(
            recv.read_exact(8).await.unwrap(),
            Bytes::from_static(b"NXVSbody")
        );
    }
}
