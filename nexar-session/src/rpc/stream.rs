//! RPC cancellation token and drop-guarded streaming handles.

use std::fmt;

use bytes::Bytes;
use nexar_core::{RecvStream, SendStream};
use tokio::sync::{mpsc, watch};
use tokio::time::Instant;

use crate::rpc::codec::RpcCodec;
use crate::rpc::error::RpcError;
use crate::rpc::wire::{RPC_CANCEL_CODE, RpcFrame, read_frame, write_frame};

/// Cooperative cancellation token shared across an RPC call and its tasks.
#[derive(Clone)]
pub struct CancelToken {
    tx: watch::Sender<bool>,
    rx: watch::Receiver<bool>,
}

impl CancelToken {
    /// Creates an active, uncancelled token.
    #[must_use]
    pub fn new() -> Self {
        let (tx, rx) = watch::channel(false);
        Self { tx, rx }
    }

    /// Triggers cancellation and wakes all current and future waiters.
    pub fn cancel(&self) {
        self.tx.send_if_modified(|cancelled| {
            if *cancelled {
                false
            } else {
                *cancelled = true;
                true
            }
        });
    }

    /// Returns `true` if [`CancelToken::cancel`] has been called.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        *self.rx.borrow()
    }

    /// Waits until cancellation is triggered. Returns immediately if already cancelled.
    pub async fn cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        let mut rx = self.rx.clone();
        let _ = rx.wait_for(|&cancelled| cancelled).await;
    }
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for CancelToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CancelToken")
            .field("cancelled", &self.is_cancelled())
            .finish()
    }
}

/// Client outbound stream for `ClientStream` and `BidiStream` calls.
///
/// Dropping this handle before [`RpcSendStream::finish`] resets the stream with
/// [`RPC_CANCEL_CODE`] to cancel the server handler.
pub struct RpcSendStream {
    send: Option<Box<dyn SendStream>>,
    max_message_bytes: usize,
    deadline: Option<Instant>,
    finished: bool,
}

impl RpcSendStream {
    pub(crate) fn new(
        send: Box<dyn SendStream>,
        max_message_bytes: usize,
        deadline: Option<Instant>,
    ) -> Self {
        Self {
            send: Some(send),
            max_message_bytes,
            deadline,
            finished: false,
        }
    }

    /// Writes a raw payload frame to the stream.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError::DeadlineExceeded`] if the call deadline expired,
    /// [`RpcError::Cancelled`] if already finished, [`RpcError::Codec`] if oversized,
    /// or [`RpcError::Transport`] on write error.
    pub async fn send_bytes(&mut self, payload: Bytes) -> Result<(), RpcError> {
        if self.finished {
            return Err(RpcError::Cancelled);
        }
        if self.deadline_expired() {
            self.abort_with_reset();
            return Err(RpcError::DeadlineExceeded);
        }
        let Some(send) = self.send.as_mut() else {
            return Err(RpcError::Cancelled);
        };
        let frame = RpcFrame::Message(payload);
        let write_fut = write_frame(send.as_mut(), &frame, self.max_message_bytes);
        let res = match self.deadline {
            Some(dl) => tokio::time::timeout_at(dl, write_fut)
                .await
                .unwrap_or(Err(RpcError::DeadlineExceeded)),
            None => write_fut.await,
        };
        if let Err(err) = res {
            self.abort_with_reset();
            return Err(err);
        }
        Ok(())
    }

    /// Encodes `value` with codec `C` and writes it as a message frame.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError::Codec`] on encode failure, or any error from [`Self::send_bytes`].
    pub async fn send<T, C: RpcCodec<T>>(&mut self, value: &T) -> Result<(), RpcError> {
        let payload = C::encode(value)?;
        self.send_bytes(payload).await
    }

    /// Writes `TrailerOk` and gracefully half-closes the outbound stream.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError::DeadlineExceeded`] if the call deadline expired, or
    /// [`RpcError`] if writing the trailer or finishing the stream fails.
    pub async fn finish(&mut self) -> Result<(), RpcError> {
        if self.finished {
            return Ok(());
        }
        if self.deadline_expired() {
            self.abort_with_reset();
            return Err(RpcError::DeadlineExceeded);
        }
        let Some(mut send) = self.send.take() else {
            return Ok(());
        };
        let max_msg = self.max_message_bytes;
        let finish_fut = async {
            write_frame(send.as_mut(), &RpcFrame::TrailerOk, max_msg).await?;
            send.finish().await.map_err(RpcError::Transport)
        };
        let res = match self.deadline {
            Some(dl) => tokio::time::timeout_at(dl, finish_fut)
                .await
                .unwrap_or(Err(RpcError::DeadlineExceeded)),
            None => finish_fut.await,
        };
        self.finished = true;
        if let Err(err) = res {
            let _ = send.reset(RPC_CANCEL_CODE);
            return Err(err);
        }
        Ok(())
    }

    fn deadline_expired(&self) -> bool {
        self.deadline.is_some_and(|dl| Instant::now() >= dl)
    }

    fn abort_with_reset(&mut self) {
        self.finished = true;
        if let Some(mut send) = self.send.take() {
            let _ = send.reset(RPC_CANCEL_CODE);
        }
    }
}

impl Drop for RpcSendStream {
    fn drop(&mut self) {
        if !self.finished
            && let Some(mut send) = self.send.take()
        {
            let _ = send.reset(RPC_CANCEL_CODE);
        }
    }
}

/// Inbound RPC message stream with automatic cancellation on early drop.
pub struct RpcRecvStream {
    recv: Option<Box<dyn RecvStream>>,
    cancel_send: Option<Box<dyn SendStream>>,
    max_message_bytes: usize,
    eof: bool,
    deadline: Option<Instant>,
}

impl RpcRecvStream {
    pub(crate) fn new(
        recv: Box<dyn RecvStream>,
        cancel_send: Option<Box<dyn SendStream>>,
        max_message_bytes: usize,
        deadline: Option<Instant>,
    ) -> Self {
        Self {
            recv: Some(recv),
            cancel_send,
            max_message_bytes,
            eof: false,
            deadline,
        }
    }

    /// Reads the next raw message frame.
    ///
    /// Returns `Ok(None)` only after receiving a terminal `TrailerOk`.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError::DeadlineExceeded`], [`RpcError::Cancelled`], [`RpcError::Status`],
    /// [`RpcError::Codec`], [`RpcError::Incomplete`], or [`RpcError::Transport`].
    pub async fn recv_bytes(&mut self) -> Result<Option<Bytes>, RpcError> {
        if self.eof {
            return Ok(None);
        }
        let Some(recv) = self.recv.as_mut() else {
            self.eof = true;
            return Ok(None);
        };
        let frame_res =
            read_frame_with_deadline(recv.as_mut(), self.max_message_bytes, self.deadline).await;
        match frame_res {
            Ok(Some(RpcFrame::Message(payload))) => Ok(Some(payload)),
            Ok(Some(RpcFrame::TrailerOk)) => {
                self.eof = true;
                Ok(None)
            }
            Ok(None) => {
                self.eof = true;
                self.abort_stream();
                Err(RpcError::Incomplete(
                    "unexpected EOF before RPC TrailerOk".into(),
                ))
            }
            Ok(Some(RpcFrame::TrailerError(status_err))) => {
                self.eof = true;
                Err(RpcError::from_status_error(status_err))
            }
            Err(err) => {
                self.eof = true;
                self.abort_stream();
                Err(err)
            }
        }
    }

    /// Reads the next message frame and decodes it with codec `C`.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError::Codec`] on decode failure, or any error from [`Self::recv_bytes`].
    pub async fn recv<T, C: RpcCodec<T>>(&mut self) -> Result<Option<T>, RpcError> {
        let Some(bytes) = self.recv_bytes().await? else {
            return Ok(None);
        };
        C::decode(&bytes).map(Some)
    }

    fn abort_stream(&mut self) {
        if let Some(mut recv) = self.recv.take() {
            let _ = recv.stop(RPC_CANCEL_CODE);
        }
        if let Some(mut send) = self.cancel_send.take() {
            let _ = send.reset(RPC_CANCEL_CODE);
        }
    }
}

impl Drop for RpcRecvStream {
    fn drop(&mut self) {
        if !self.eof {
            self.abort_stream();
        }
    }
}

/// Handle awaiting a single server response message for `ClientStream` (and internal `Unary`) calls.
///
/// Dropping this handle before receiving the reply sends `STOP_SENDING` with [`RPC_CANCEL_CODE`].
pub struct RpcUnaryReply {
    recv: Option<Box<dyn RecvStream>>,
    max_message_bytes: usize,
    deadline: Option<Instant>,
    done: bool,
}

impl RpcUnaryReply {
    pub(crate) fn new(
        recv: Box<dyn RecvStream>,
        max_message_bytes: usize,
        deadline: Option<Instant>,
    ) -> Self {
        Self {
            recv: Some(recv),
            max_message_bytes,
            deadline,
            done: false,
        }
    }

    /// Awaits the single response payload and terminal `TrailerOk`.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError::DeadlineExceeded`], [`RpcError::Cancelled`], [`RpcError::Status`],
    /// [`RpcError::Codec`], [`RpcError::Incomplete`], or [`RpcError::Transport`].
    pub async fn recv_bytes(mut self) -> Result<Bytes, RpcError> {
        let max_msg = self.max_message_bytes;
        let deadline = self.deadline;
        let Some(recv) = self.recv.as_deref_mut() else {
            self.done = true;
            return Err(RpcError::Cancelled);
        };
        let first = read_frame_with_deadline(&mut *recv, max_msg, deadline).await;
        match first {
            Ok(Some(RpcFrame::Message(payload))) => {
                let trailer = read_frame_with_deadline(&mut *recv, max_msg, deadline).await;
                match trailer {
                    Ok(Some(RpcFrame::TrailerOk)) => {
                        self.done = true;
                        Ok(payload)
                    }
                    Ok(None) => {
                        self.done = true;
                        Err(RpcError::Incomplete(
                            "unexpected EOF before RPC TrailerOk".into(),
                        ))
                    }
                    Ok(Some(RpcFrame::TrailerError(status_err))) => {
                        self.done = true;
                        Err(RpcError::from_status_error(status_err))
                    }
                    Ok(Some(RpcFrame::Message(_))) => Err(RpcError::Codec(
                        "expected trailer after single unary reply".into(),
                    )),
                    Err(err) => Err(err),
                }
            }
            Ok(Some(RpcFrame::TrailerError(status_err))) => {
                self.done = true;
                Err(RpcError::from_status_error(status_err))
            }
            Ok(Some(RpcFrame::TrailerOk)) => {
                self.done = true;
                Err(RpcError::Codec(
                    "missing unary reply message before trailer".into(),
                ))
            }
            Ok(None) => {
                self.done = true;
                Err(RpcError::Incomplete(
                    "unexpected EOF before unary reply message and TrailerOk".into(),
                ))
            }
            Err(err) => Err(err),
        }
    }

    /// Awaits the single response payload and decodes it with codec `C`.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError::Codec`] on decode failure, or any error from [`Self::recv_bytes`].
    pub async fn recv<T, C: RpcCodec<T>>(self) -> Result<T, RpcError> {
        let bytes = self.recv_bytes().await?;
        C::decode(&bytes)
    }
}

impl Drop for RpcUnaryReply {
    fn drop(&mut self) {
        if !self.done
            && let Some(mut recv) = self.recv.take()
        {
            let _ = recv.stop(RPC_CANCEL_CODE);
        }
    }
}

/// Bounded outbound writer passed to `ServerStream` and `BidiStream` handlers.
///
/// Backed by a background writer task that polls `send.stopped()` even when the handler
/// is idle so client drops trigger [`CancelToken::cancel`] immediately.
pub struct RpcServerWriter {
    tx: mpsc::Sender<Bytes>,
    max_message_bytes: usize,
    cancel: CancelToken,
}

impl RpcServerWriter {
    pub(crate) fn channel(
        capacity: usize,
        max_message_bytes: usize,
        cancel: CancelToken,
    ) -> (Self, mpsc::Receiver<Bytes>) {
        let (tx, rx) = mpsc::channel(capacity);
        (
            Self {
                tx,
                max_message_bytes,
                cancel,
            },
            rx,
        )
    }

    /// Queues a raw response message for transmission.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError::Codec`] if `payload` exceeds the stream message limit, or
    /// [`RpcError::Cancelled`] if the call has been cancelled or the writer stopped.
    pub async fn send_bytes(&self, payload: Bytes) -> Result<(), RpcError> {
        if payload.len() > self.max_message_bytes {
            return Err(RpcError::Codec(format!(
                "rpc message length {} exceeds max {}",
                payload.len(),
                self.max_message_bytes
            )));
        }
        tokio::select! {
            biased;
            _ = self.cancel.cancelled() => Err(RpcError::Cancelled),
            res = self.tx.send(payload) => res.map_err(|_| RpcError::Cancelled),
        }
    }

    /// Encodes `value` with codec `C` and queues it for transmission.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError::Codec`] on encode failure, or any error from [`Self::send_bytes`].
    pub async fn send<T, C: RpcCodec<T>>(&self, value: &T) -> Result<(), RpcError> {
        let payload = C::encode(value)?;
        self.send_bytes(payload).await
    }

    /// Returns `true` if the underlying RPC call has been cancelled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }
}

pub(crate) async fn read_frame_with_deadline(
    recv: &mut dyn RecvStream,
    max_message_bytes: usize,
    deadline: Option<Instant>,
) -> Result<Option<RpcFrame>, RpcError> {
    match deadline {
        Some(dl) => match tokio::time::timeout_at(dl, read_frame(recv, max_message_bytes)).await {
            Ok(res) => res,
            Err(_) => Err(RpcError::DeadlineExceeded),
        },
        None => read_frame(recv, max_message_bytes).await,
    }
}

#[cfg(test)]
#[path = "stream_tests.rs"]
mod tests;
