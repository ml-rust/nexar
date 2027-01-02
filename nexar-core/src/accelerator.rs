//! Bulk data-plane accelerator trait for high-throughput transfers.

use bytes::Bytes;

use crate::{BoxFuture, Result};

/// Optional high-throughput bulk transfer backend (for example RDMA or collective IPC).
pub trait BulkAccelerator: Send + Sync {
    /// Returns the static identifier of this accelerator backend.
    fn name(&self) -> &'static str;

    /// Returns `true` if this backend supports zero-copy payload transfers.
    fn supports_zero_copy(&self) -> bool {
        false
    }

    /// Sends `data` associated with the caller-assigned `tag`.
    fn send_bulk<'a>(&'a self, tag: u64, data: Bytes) -> BoxFuture<'a, Result<()>>;

    /// Receives up to `max_len` bytes associated with the caller-assigned `tag`.
    fn recv_bulk<'a>(&'a self, tag: u64, max_len: usize) -> BoxFuture<'a, Result<Bytes>>;

    /// Shuts down the accelerator backend and releases resources.
    fn shutdown(&self) -> BoxFuture<'_, Result<()>> {
        Box::pin(async { Ok(()) })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::sync::Arc;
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

    struct DummyAccelerator;

    impl BulkAccelerator for DummyAccelerator {
        fn name(&self) -> &'static str {
            "dummy"
        }

        fn send_bulk<'a>(&'a self, _tag: u64, _data: Bytes) -> BoxFuture<'a, Result<()>> {
            Box::pin(async { Ok(()) })
        }

        fn recv_bulk<'a>(&'a self, _tag: u64, _max_len: usize) -> BoxFuture<'a, Result<Bytes>> {
            Box::pin(async { Ok(Bytes::from_static(b"bulk")) })
        }
    }

    #[test]
    fn dyn_compatibility_and_defaults() {
        let accel: Arc<dyn BulkAccelerator> = Arc::new(DummyAccelerator);
        assert_eq!(accel.name(), "dummy");
        assert!(!accel.supports_zero_copy());
        poll_ready(accel.send_bulk(42, Bytes::from_static(b"payload"))).unwrap();
        assert_eq!(
            poll_ready(accel.recv_bulk(42, 64)).unwrap(),
            Bytes::from_static(b"bulk")
        );
        poll_ready(accel.shutdown()).unwrap();
    }
}
