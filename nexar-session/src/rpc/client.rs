//! Client-side 4-mode async [`RpcClient`] with per-method routing and deadlines.

use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use bytes::Bytes;
use nexar_core::{Priority, RecvStream, SendStream, TrafficClass};
use tokio::time::Instant;

use crate::rpc::codec::{CodecInfo, RawBytesCodec, RpcCodec, codec_flag_for_id};
use crate::rpc::error::RpcError;
use crate::rpc::stream::{RpcRecvStream, RpcSendStream, RpcUnaryReply};
use crate::rpc::wire::{
    CallHeader, DEFAULT_MAX_MESSAGE_BYTES, MAX_META_BYTES, RPC_CANCEL_CODE, RpcFrame, RpcMode,
    write_call_header, write_frame,
};
use crate::session::Session;

const MAX_SAFE_TIMEOUT: Duration = Duration::from_secs(86_400 * 365);

/// Per-call configuration for [`RpcClient`] invocations.
#[derive(Debug, Clone)]
pub struct RpcCallOptions {
    /// Traffic class used to route the RPC stream.
    pub class: TrafficClass,
    /// RFC 9218 stream scheduling priority.
    pub priority: Priority,
    /// Optional relative deadline encoded on the wire and enforced locally.
    pub deadline: Option<Duration>,
    /// Optional opaque metadata bytes attached to [`CallHeader`].
    pub metadata: Bytes,
    /// Maximum permitted frame payload length in bytes.
    pub max_message_bytes: usize,
    /// Wire codec identifier advertised in [`CallHeader`].
    pub codec_id: u8,
}

impl Default for RpcCallOptions {
    fn default() -> Self {
        Self {
            class: TrafficClass::Data,
            priority: Priority::INTERACTIVE,
            deadline: None,
            metadata: Bytes::new(),
            max_message_bytes: DEFAULT_MAX_MESSAGE_BYTES,
            codec_id: RawBytesCodec::codec_id(),
        }
    }
}

impl RpcCallOptions {
    /// Sets the [`TrafficClass`] for this call.
    #[must_use]
    pub const fn with_class(mut self, class: TrafficClass) -> Self {
        self.class = class;
        self
    }

    /// Sets the stream [`Priority`] for this call.
    #[must_use]
    pub const fn with_priority(mut self, priority: Priority) -> Self {
        self.priority = priority;
        self
    }

    /// Sets the relative call deadline.
    #[must_use]
    pub const fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Sets opaque call metadata bytes.
    #[must_use]
    pub fn with_metadata(mut self, metadata: Bytes) -> Self {
        self.metadata = metadata;
        self
    }

    /// Sets the maximum frame payload size in bytes.
    #[must_use]
    pub const fn with_max_message_bytes(mut self, max_message_bytes: usize) -> Self {
        self.max_message_bytes = max_message_bytes;
        self
    }

    /// Sets the advertised codec identifier.
    #[must_use]
    pub const fn with_codec_id(mut self, codec_id: u8) -> Self {
        self.codec_id = codec_id;
        self
    }
}

/// 4-mode async RPC client operating over an authenticated [`Session`].
#[derive(Clone)]
pub struct RpcClient {
    session: Arc<Session>,
    default_options: RpcCallOptions,
    method_routes: Arc<RwLock<HashMap<u32, (TrafficClass, Priority)>>>,
}

impl RpcClient {
    /// Creates an [`RpcClient`] bound to `session` with default call options.
    #[must_use]
    pub fn new(session: Arc<Session>) -> Self {
        Self {
            session,
            default_options: RpcCallOptions::default(),
            method_routes: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Overrides default call options used when callers pass [`Self::default_options`].
    #[must_use]
    pub fn with_default_options(mut self, opts: RpcCallOptions) -> Self {
        self.default_options = opts;
        self
    }

    /// Returns a clone of the client's default [`RpcCallOptions`].
    #[must_use]
    pub fn default_options(&self) -> RpcCallOptions {
        self.default_options.clone()
    }

    /// Registers a per-method `(TrafficClass, Priority)` routing override.
    pub fn set_method_route(&self, method_id: u32, class: TrafficClass, priority: Priority) {
        let mut routes = self
            .method_routes
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        routes.insert(method_id, (class, priority));
    }

    /// Executes a unary RPC call with raw byte payloads.
    ///
    /// Dropping the returned future before completion emits `RESET_STREAM` and `STOP_SENDING`
    /// with [`RPC_CANCEL_CODE`] to cancel the server handler.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError`] on deadline expiry, cancellation, status error, codec error, or
    /// transport error.
    pub async fn call_unary(
        &self,
        method_id: u32,
        request: Bytes,
        opts: RpcCallOptions,
    ) -> Result<Bytes, RpcError> {
        let max_msg = opts.max_message_bytes;
        let (send, recv, deadline) = self.open_call(RpcMode::Unary, method_id, &opts).await?;
        let mut send_guard = CancelSendGuard::new(send);
        let reply = RpcUnaryReply::new(recv, max_msg, deadline);

        let send_res = run_with_deadline(deadline, async {
            let send = send_guard.as_mut_stream()?;
            write_frame(send, &RpcFrame::Message(request), max_msg).await?;
            write_frame(send, &RpcFrame::TrailerOk, max_msg).await?;
            send.finish().await?;
            Ok::<(), RpcError>(())
        })
        .await;
        send_res?;
        send_guard.mark_finished();
        reply.recv_bytes().await
    }

    /// Executes a typed unary RPC call using codec `C`.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError::Codec`] on encode or decode failure, or any error from
    /// [`Self::call_unary`].
    pub async fn call_unary_typed<Req, Resp, C>(
        &self,
        method_id: u32,
        request: &Req,
        mut opts: RpcCallOptions,
    ) -> Result<Resp, RpcError>
    where
        C: RpcCodec<Req> + RpcCodec<Resp>,
    {
        opts.codec_id = <C as CodecInfo>::codec_id();
        let req_bytes = <C as RpcCodec<Req>>::encode(request)?;
        let resp_bytes = self.call_unary(method_id, req_bytes, opts).await?;
        <C as RpcCodec<Resp>>::decode(&resp_bytes)
    }

    /// Executes a server-streaming RPC call with a raw byte request.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError`] on deadline expiry, cancellation, codec error, or transport error.
    pub async fn call_server_stream(
        &self,
        method_id: u32,
        request: Bytes,
        opts: RpcCallOptions,
    ) -> Result<RpcRecvStream, RpcError> {
        let max_msg = opts.max_message_bytes;
        let (send, recv, deadline) = self
            .open_call(RpcMode::ServerStream, method_id, &opts)
            .await?;
        let mut send_guard = CancelSendGuard::new(send);
        let recv_guard = CancelRecvGuard::new(recv);

        let send_res = run_with_deadline(deadline, async {
            let send = send_guard.as_mut_stream()?;
            write_frame(send, &RpcFrame::Message(request), max_msg).await?;
            write_frame(send, &RpcFrame::TrailerOk, max_msg).await?;
            send.finish().await?;
            Ok::<(), RpcError>(())
        })
        .await;
        send_res?;
        let send = send_guard.take().ok_or(RpcError::Cancelled)?;
        let recv = recv_guard.take().ok_or(RpcError::Cancelled)?;
        Ok(RpcRecvStream::new(recv, Some(send), max_msg, deadline))
    }

    /// Executes a typed server-streaming RPC call using codec `C`.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError::Codec`] on encode failure, or any error from
    /// [`Self::call_server_stream`].
    pub async fn call_server_stream_typed<Req, C>(
        &self,
        method_id: u32,
        request: &Req,
        mut opts: RpcCallOptions,
    ) -> Result<RpcRecvStream, RpcError>
    where
        C: RpcCodec<Req>,
    {
        opts.codec_id = <C as CodecInfo>::codec_id();
        let req_bytes = <C as RpcCodec<Req>>::encode(request)?;
        self.call_server_stream(method_id, req_bytes, opts).await
    }

    /// Opens a client-streaming RPC call returning `(send_stream, unary_reply)`.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError`] on deadline expiry, cancellation, codec error, or transport error.
    pub async fn call_client_stream(
        &self,
        method_id: u32,
        opts: RpcCallOptions,
    ) -> Result<(RpcSendStream, RpcUnaryReply), RpcError> {
        let max_msg = opts.max_message_bytes;
        let (send, recv, deadline) = self
            .open_call(RpcMode::ClientStream, method_id, &opts)
            .await?;
        Ok((
            RpcSendStream::new(send, max_msg, deadline),
            RpcUnaryReply::new(recv, max_msg, deadline),
        ))
    }

    /// Opens a bidirectional streaming RPC call returning `(send_stream, recv_stream)`.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError`] on deadline expiry, cancellation, codec error, or transport error.
    pub async fn call_bidi_stream(
        &self,
        method_id: u32,
        opts: RpcCallOptions,
    ) -> Result<(RpcSendStream, RpcRecvStream), RpcError> {
        let max_msg = opts.max_message_bytes;
        let (send, recv, deadline) = self
            .open_call(RpcMode::BidiStream, method_id, &opts)
            .await?;
        Ok((
            RpcSendStream::new(send, max_msg, deadline),
            RpcRecvStream::new(recv, None, max_msg, deadline),
        ))
    }

    fn resolve_route(&self, method_id: u32, opts: &RpcCallOptions) -> (TrafficClass, Priority) {
        let routes = self
            .method_routes
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        routes
            .get(&method_id)
            .copied()
            .unwrap_or((opts.class, opts.priority))
    }

    async fn open_call(
        &self,
        mode: RpcMode,
        method_id: u32,
        opts: &RpcCallOptions,
    ) -> Result<(Box<dyn SendStream>, Box<dyn RecvStream>, Option<Instant>), RpcError> {
        let Some(codec_flag) = codec_flag_for_id(opts.codec_id) else {
            return Err(RpcError::Codec(format!(
                "unknown rpc codec_id {}",
                opts.codec_id
            )));
        };
        if self.session.negotiated().codec_mask & codec_flag == 0 {
            return Err(RpcError::Codec(format!(
                "rpc codec_id {} (flag {codec_flag:#x}) was not negotiated for this session",
                opts.codec_id
            )));
        }
        if opts.metadata.len() > MAX_META_BYTES {
            return Err(RpcError::Codec(format!(
                "call metadata length {} exceeds max {MAX_META_BYTES}",
                opts.metadata.len()
            )));
        }
        let deadline = compute_deadline(opts.deadline)?;
        let (class, priority) = self.resolve_route(method_id, opts);
        let stream = run_with_deadline(deadline, async {
            self.session
                .open_bi(class, priority)
                .await
                .map_err(RpcError::Transport)
        })
        .await?;
        let (send, recv) = stream.split();
        let mut send_guard = CancelSendGuard::new(send);
        let recv_guard = CancelRecvGuard::new(recv);

        let deadline_ms = match deadline {
            None => 0,
            Some(dl) => {
                let remaining = dl
                    .checked_duration_since(Instant::now())
                    .ok_or(RpcError::DeadlineExceeded)?;
                if remaining.is_zero() {
                    return Err(RpcError::DeadlineExceeded);
                }
                u64::try_from(remaining.as_millis())
                    .unwrap_or(u64::MAX)
                    .max(1)
            }
        };

        let header = CallHeader {
            mode,
            codec_id: opts.codec_id,
            flags: 0,
            method_id,
            deadline_ms,
            metadata: opts.metadata.clone(),
        };
        run_with_deadline(deadline, async {
            let send = send_guard.as_mut_stream()?;
            write_call_header(send, &header).await
        })
        .await?;

        let send = send_guard.take().ok_or(RpcError::Cancelled)?;
        let recv = recv_guard.take().ok_or(RpcError::Cancelled)?;
        Ok((send, recv, deadline))
    }
}

fn compute_deadline(deadline: Option<Duration>) -> Result<Option<Instant>, RpcError> {
    let Some(dur) = deadline else {
        return Ok(None);
    };
    if dur.is_zero() {
        return Err(RpcError::DeadlineExceeded);
    }
    let clamped = dur.min(MAX_SAFE_TIMEOUT);
    Ok(Instant::now().checked_add(clamped))
}

async fn run_with_deadline<F, T>(deadline: Option<Instant>, fut: F) -> Result<T, RpcError>
where
    F: Future<Output = Result<T, RpcError>>,
{
    match deadline {
        Some(dl) => match tokio::time::timeout_at(dl, fut).await {
            Ok(res) => res,
            Err(_) => Err(RpcError::DeadlineExceeded),
        },
        None => fut.await,
    }
}

struct CancelSendGuard {
    send: Option<Box<dyn SendStream>>,
    finished: bool,
}

impl CancelSendGuard {
    fn new(send: Box<dyn SendStream>) -> Self {
        Self {
            send: Some(send),
            finished: false,
        }
    }

    fn as_mut_stream(&mut self) -> Result<&mut (dyn SendStream + 'static), RpcError> {
        self.send.as_deref_mut().ok_or(RpcError::Cancelled)
    }

    fn mark_finished(&mut self) {
        self.finished = true;
    }

    fn take(mut self) -> Option<Box<dyn SendStream>> {
        self.finished = true;
        self.send.take()
    }
}

impl Drop for CancelSendGuard {
    fn drop(&mut self) {
        if !self.finished
            && let Some(mut send) = self.send.take()
        {
            let _ = send.reset(RPC_CANCEL_CODE);
        }
    }
}

struct CancelRecvGuard {
    recv: Option<Box<dyn RecvStream>>,
}

impl CancelRecvGuard {
    fn new(recv: Box<dyn RecvStream>) -> Self {
        Self { recv: Some(recv) }
    }

    fn take(mut self) -> Option<Box<dyn RecvStream>> {
        self.recv.take()
    }
}

impl Drop for CancelRecvGuard {
    fn drop(&mut self) {
        if let Some(mut recv) = self.recv.take() {
            let _ = recv.stop(RPC_CANCEL_CODE);
        }
    }
}
