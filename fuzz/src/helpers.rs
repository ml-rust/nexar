//! In-memory stream adapter and synchronous future poller for fuzz targets.

use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

use bytes::Bytes;
use nexar_core::{BoxFuture, RecvStream, Result};

/// Synchronous in-memory [`RecvStream`] backed by a borrowed byte slice.
pub struct SliceRecvStream<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SliceRecvStream<'a> {
    /// Creates a stream yielding bytes from `data`.
    #[must_use]
    pub const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
}

impl RecvStream for SliceRecvStream<'_> {
    fn read_chunk<'a>(&'a mut self, max_len: usize) -> BoxFuture<'a, Result<Option<Bytes>>> {
        Box::pin(async move {
            if max_len == 0 {
                return Ok(Some(Bytes::new()));
            }
            let Some(remaining) = self.data.get(self.pos..) else {
                return Ok(None);
            };
            if remaining.is_empty() {
                return Ok(None);
            }
            let take = max_len.min(remaining.len());
            let Some(chunk) = remaining.get(..take) else {
                return Ok(None);
            };
            self.pos = self.pos.saturating_add(take);
            Ok(Some(Bytes::copy_from_slice(chunk)))
        })
    }

    fn stop(&mut self, _error_code: u32) -> Result<()> {
        Ok(())
    }
}

/// Polls an immediately-ready future once using a no-op waker.
///
/// Returns `None` if the future yields [`Poll::Pending`].
pub fn poll_now<F: Future>(future: F) -> Option<F::Output> {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let pinned = pin!(future);
    match pinned.poll(&mut cx) {
        Poll::Ready(out) => Some(out),
        Poll::Pending => None,
    }
}
