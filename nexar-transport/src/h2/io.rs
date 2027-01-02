//! Async I/O adapters for HTTP `CONNECT` prefixes and HTTP/2 bidirectional tunnel streams.

use std::io;
use std::pin::Pin;
use std::task::{Context, Poll, ready};

use bytes::{Buf, Bytes};
use h2::{Reason, RecvStream, SendStream};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

/// Async stream adapter that yields buffered prefix bytes before reading from `S`.
///
/// Used after an HTTP `CONNECT` handshake so any trailing bytes received past `\r\n\r\n`
/// (for example an early TLS record) are delivered intact to the inner TLS layer.
pub struct PrefixedIo<S> {
    prefix: Bytes,
    inner: S,
}

impl<S> std::fmt::Debug for PrefixedIo<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefixedIo")
            .field("prefix_remaining", &self.prefix.len())
            .finish_non_exhaustive()
    }
}

impl<S> PrefixedIo<S> {
    /// Creates a [`PrefixedIo`] that drains `prefix` before delegating reads to `inner`.
    #[must_use]
    pub const fn new(prefix: Bytes, inner: S) -> Self {
        Self { prefix, inner }
    }

    /// Returns a shared reference to the underlying stream.
    #[must_use]
    pub const fn get_ref(&self) -> &S {
        &self.inner
    }

    /// Returns a mutable reference to the underlying stream.
    pub const fn get_mut(&mut self) -> &mut S {
        &mut self.inner
    }

    /// Consumes the adapter and returns any unread prefix bytes and the underlying stream.
    #[must_use]
    pub fn into_inner(self) -> (Bytes, S) {
        (self.prefix, self.inner)
    }
}

impl<S: AsyncRead + Unpin> AsyncRead for PrefixedIo<S> {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        if !this.prefix.is_empty() && buf.remaining() > 0 {
            let n = this.prefix.len().min(buf.remaining());
            if let Some(chunk) = this.prefix.get(..n) {
                buf.put_slice(chunk);
                this.prefix.advance(n);
            }
            return Poll::Ready(Ok(()));
        }
        Pin::new(&mut this.inner).poll_read(cx, buf)
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for PrefixedIo<S> {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.get_mut().inner).poll_write(cx, buf)
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().inner).poll_flush(cx)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().inner).poll_shutdown(cx)
    }
}

/// Async byte-stream adapter over a single bidirectional HTTP/2 request/response body.
///
/// Releases HTTP/2 receive flow-control capacity as bytes are copied into caller buffers.
/// Aborts the attached connection driver task on abrupt [`Drop`], or signals it to perform
/// a bounded graceful drain after [`AsyncWrite::poll_shutdown`].
pub struct H2TunnelIo {
    send: SendStream<Bytes>,
    recv: RecvStream,
    pending_recv: Bytes,
    reserved: bool,
    shutdown_sent: bool,
    graceful_draining: bool,
    driver: Option<JoinHandle<()>>,
    shutdown_tx: Option<oneshot::Sender<()>>,
}

impl std::fmt::Debug for H2TunnelIo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("H2TunnelIo")
            .field("pending_recv_len", &self.pending_recv.len())
            .field("reserved", &self.reserved)
            .field("shutdown_sent", &self.shutdown_sent)
            .field("graceful_draining", &self.graceful_draining)
            .field("has_driver", &self.driver.is_some())
            .finish_non_exhaustive()
    }
}

impl H2TunnelIo {
    /// Creates an [`H2TunnelIo`] from an HTTP/2 send/receive stream pair and optional driver task.
    #[must_use]
    pub const fn new(
        send: SendStream<Bytes>,
        recv: RecvStream,
        driver: Option<JoinHandle<()>>,
    ) -> Self {
        Self {
            send,
            recv,
            pending_recv: Bytes::new(),
            reserved: false,
            shutdown_sent: false,
            graceful_draining: false,
            driver,
            shutdown_tx: None,
        }
    }

    /// Creates an [`H2TunnelIo`] with a graceful-shutdown signal wired to the driver task.
    #[must_use]
    pub const fn with_shutdown(
        send: SendStream<Bytes>,
        recv: RecvStream,
        driver: Option<JoinHandle<()>>,
        shutdown_tx: Option<oneshot::Sender<()>>,
    ) -> Self {
        Self {
            send,
            recv,
            pending_recv: Bytes::new(),
            reserved: false,
            shutdown_sent: false,
            graceful_draining: false,
            driver,
            shutdown_tx,
        }
    }
}

impl Drop for H2TunnelIo {
    fn drop(&mut self) {
        if !self.graceful_draining
            && let Some(handle) = self.driver.take()
        {
            handle.abort();
        }
    }
}

impl AsyncRead for H2TunnelIo {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        if buf.remaining() == 0 {
            return Poll::Ready(Ok(()));
        }
        if !this.pending_recv.is_empty() {
            let n = this.pending_recv.len().min(buf.remaining());
            if let Some(chunk) = this.pending_recv.get(..n) {
                buf.put_slice(chunk);
                this.pending_recv.advance(n);
                let _ = this.recv.flow_control().release_capacity(n);
            }
            return Poll::Ready(Ok(()));
        }
        loop {
            match ready!(this.recv.poll_data(cx)) {
                None => return Poll::Ready(Ok(())),
                Some(Err(err)) => return Poll::Ready(Err(h2_to_io_error(err))),
                Some(Ok(chunk)) => {
                    if chunk.is_empty() {
                        continue;
                    }
                    let n = chunk.len().min(buf.remaining());
                    if let Some(slice) = chunk.get(..n) {
                        buf.put_slice(slice);
                        let _ = this.recv.flow_control().release_capacity(n);
                    }
                    if n < chunk.len() {
                        this.pending_recv = chunk.slice(n..);
                    }
                    return Poll::Ready(Ok(()));
                }
            }
        }
    }
}

impl AsyncWrite for H2TunnelIo {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        if buf.is_empty() {
            return Poll::Ready(Ok(0));
        }
        if this.shutdown_sent {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "h2 tunnel send stream already shut down",
            )));
        }

        let avail = match this.send.capacity() {
            cap if cap > 0 => {
                this.reserved = false;
                cap
            }
            _ => {
                if !this.reserved {
                    this.send.reserve_capacity(buf.len());
                    this.reserved = true;
                }
                let mut re_reserved = false;
                loop {
                    match ready!(this.send.poll_capacity(cx)) {
                        Some(Ok(0)) => {
                            if !re_reserved && this.send.capacity() == 0 {
                                this.send.reserve_capacity(buf.len());
                                re_reserved = true;
                                continue;
                            }
                            return Poll::Pending;
                        }
                        Some(Ok(cap)) => {
                            this.reserved = false;
                            break cap;
                        }
                        Some(Err(err)) => {
                            this.reserved = false;
                            return Poll::Ready(Err(h2_to_io_error(err)));
                        }
                        None => {
                            this.reserved = false;
                            return Poll::Ready(Err(io::Error::new(
                                io::ErrorKind::BrokenPipe,
                                "h2 tunnel send stream closed",
                            )));
                        }
                    }
                }
            }
        };

        let to_send = buf.len().min(avail);
        let Some(slice) = buf.get(..to_send) else {
            return Poll::Ready(Ok(0));
        };
        let chunk = Bytes::copy_from_slice(slice);
        if let Err(err) = this.send.send_data(chunk, false) {
            return Poll::Ready(Err(h2_to_io_error(err)));
        }
        Poll::Ready(Ok(to_send))
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        if !this.shutdown_sent {
            this.shutdown_sent = true;
            if let Err(err) = this.send.send_data(Bytes::new(), true) {
                let already_closed = err.is_reset()
                    || err.reason() == Some(Reason::STREAM_CLOSED)
                    || err.reason() == Some(Reason::CANCEL);
                if !already_closed {
                    return Poll::Ready(Err(h2_to_io_error(err)));
                }
            }
            if let Some(tx) = this.shutdown_tx.take() {
                this.graceful_draining = true;
                let _ = tx.send(());
            }
        }
        Poll::Ready(Ok(()))
    }
}

fn h2_to_io_error(err: h2::Error) -> io::Error {
    if err.is_io() {
        return err
            .into_io()
            .unwrap_or_else(|| io::Error::other("h2 i/o error"));
    }
    if err.is_reset() {
        return io::Error::new(io::ErrorKind::ConnectionReset, err.to_string());
    }
    io::Error::other(err.to_string())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn prefixed_io_drains_prefix_before_inner() {
        let (mut client, server) = tokio::io::duplex(64);
        let mut prefixed = PrefixedIo::new(Bytes::from_static(b"hello-"), server);

        let writer = tokio::spawn(async move {
            client.write_all(b"world").await.unwrap();
        });

        let mut out = vec![0u8; 11];
        prefixed.read_exact(&mut out).await.unwrap();
        writer.await.unwrap();
        assert_eq!(&out, b"hello-world");
    }

    #[tokio::test]
    async fn prefixed_io_handles_empty_prefix() {
        let (mut client, server) = tokio::io::duplex(64);
        let mut prefixed = PrefixedIo::new(Bytes::new(), server);
        client.write_all(b"abc").await.unwrap();

        let mut out = [0u8; 3];
        prefixed.read_exact(&mut out).await.unwrap();
        assert_eq!(&out, b"abc");
    }
}
