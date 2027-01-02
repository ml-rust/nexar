//! Server-side RPC router, configuration, and per-session accept loop.

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use nexar_core::{BoxFuture, PeerClaims, SessionId, TrafficClass};
use tokio::sync::Semaphore;
use tokio::task::JoinHandle;
use tokio::time::Instant;

use crate::rpc::error::{RpcError, RpcStatusError};
use crate::rpc::server_exec::{dispatch_call, reject_resource_exhausted};
use crate::rpc::stream::{CancelToken, RpcRecvStream, RpcServerWriter};
use crate::rpc::wire::{DEFAULT_MAX_MESSAGE_BYTES, RPC_CANCEL_CODE, RpcMode};
use crate::session::Session;

/// Default maximum concurrent in-flight RPC calls per session.
pub const DEFAULT_MAX_CONCURRENT_RPCS: usize = 256;

/// Default timeout waiting for the initial [`CallHeader`](crate::rpc::wire::CallHeader).
pub const DEFAULT_HEADER_TIMEOUT: Duration = Duration::from_secs(5);

/// Default maximum concurrent overflow rejection writer tasks per session.
pub const DEFAULT_MAX_REJECT_TASKS: usize = 64;

/// Context passed to every server RPC handler invocation.
#[derive(Clone)]
pub struct RpcContext {
    /// Authenticated identity claims of the remote peer.
    pub peer_claims: PeerClaims,
    /// Logical session identifier.
    pub session_id: SessionId,
    /// Numeric method identifier invoked by the peer.
    pub method_id: u32,
    /// Traffic class of the connection that carried this stream.
    pub traffic_class: TrafficClass,
    /// Wire codec identifier advertised in the call header.
    pub codec_id: u8,
    /// Optional absolute deadline computed from the relative wire deadline.
    pub deadline: Option<Instant>,
    /// Opaque call metadata bytes.
    pub metadata: Bytes,
    /// Cooperative cancellation token fired on client drop, deadline expiry, or shutdown.
    pub cancel: CancelToken,
}

/// Configuration for [`RpcServer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RpcServerConfig {
    /// Maximum concurrent active RPC calls allowed per session.
    pub max_concurrent_rpcs: usize,
    /// Default maximum message payload size in bytes.
    pub max_message_bytes: usize,
    /// Timeout waiting for a new stream's call header.
    pub header_timeout: Duration,
    /// Bounded concurrency budget for sending `ResourceExhausted` trailers when full.
    pub max_reject_tasks: usize,
}

impl Default for RpcServerConfig {
    fn default() -> Self {
        Self {
            max_concurrent_rpcs: DEFAULT_MAX_CONCURRENT_RPCS,
            max_message_bytes: DEFAULT_MAX_MESSAGE_BYTES,
            header_timeout: DEFAULT_HEADER_TIMEOUT,
            max_reject_tasks: DEFAULT_MAX_REJECT_TASKS,
        }
    }
}

impl RpcServerConfig {
    /// Checks all server configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError::Codec`] if any limit or timeout is zero, or if concurrency caps
    /// exceed `u32::MAX`.
    pub fn validate(&self) -> Result<(), RpcError> {
        if self.max_concurrent_rpcs == 0 || u32::try_from(self.max_concurrent_rpcs).is_err() {
            return Err(RpcError::Codec(
                "max_concurrent_rpcs must be in 1..=u32::MAX".into(),
            ));
        }
        if self.max_message_bytes == 0 {
            return Err(RpcError::Codec(
                "max_message_bytes must be greater than zero".into(),
            ));
        }
        if self.header_timeout.is_zero() {
            return Err(RpcError::Codec(
                "header_timeout must be greater than zero".into(),
            ));
        }
        if self.max_reject_tasks == 0 || u32::try_from(self.max_reject_tasks).is_err() {
            return Err(RpcError::Codec(
                "max_reject_tasks must be in 1..=u32::MAX".into(),
            ));
        }
        Ok(())
    }
}

/// Boxed handler function for unary RPC methods.
pub type UnaryHandler = Arc<
    dyn Fn(RpcContext, Bytes) -> BoxFuture<'static, Result<Bytes, RpcStatusError>> + Send + Sync,
>;

/// Boxed handler function for server-streaming RPC methods.
pub type ServerStreamHandler = Arc<
    dyn Fn(RpcContext, Bytes, RpcServerWriter) -> BoxFuture<'static, Result<(), RpcStatusError>>
        + Send
        + Sync,
>;

/// Boxed handler function for client-streaming RPC methods.
pub type ClientStreamHandler = Arc<
    dyn Fn(RpcContext, RpcRecvStream) -> BoxFuture<'static, Result<Bytes, RpcStatusError>>
        + Send
        + Sync,
>;

/// Boxed handler function for bidirectional streaming RPC methods.
pub type BidiStreamHandler = Arc<
    dyn Fn(
            RpcContext,
            RpcRecvStream,
            RpcServerWriter,
        ) -> BoxFuture<'static, Result<(), RpcStatusError>>
        + Send
        + Sync,
>;

#[derive(Clone)]
pub(crate) enum RouteHandler {
    Unary(UnaryHandler),
    ServerStream(ServerStreamHandler),
    ClientStream(ClientStreamHandler),
    BidiStream(BidiStreamHandler),
}

impl RouteHandler {
    pub(crate) const fn mode(&self) -> RpcMode {
        match self {
            Self::Unary(_) => RpcMode::Unary,
            Self::ServerStream(_) => RpcMode::ServerStream,
            Self::ClientStream(_) => RpcMode::ClientStream,
            Self::BidiStream(_) => RpcMode::BidiStream,
        }
    }
}

#[derive(Clone)]
pub(crate) struct RouteEntry {
    pub(crate) handler: RouteHandler,
    pub(crate) max_message_bytes: Option<usize>,
}

/// Registry mapping numeric method IDs to RPC handlers.
#[derive(Clone, Default)]
pub struct RpcRouter {
    routes: HashMap<u32, RouteEntry>,
}

impl RpcRouter {
    /// Creates an empty [`RpcRouter`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            routes: HashMap::new(),
        }
    }

    /// Registers a unary handler for `method_id`.
    pub fn register_unary<F, Fut>(&mut self, method_id: u32, handler: F) -> &mut Self
    where
        F: Fn(RpcContext, Bytes) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Bytes, RpcStatusError>> + Send + 'static,
    {
        self.routes.insert(
            method_id,
            RouteEntry {
                handler: RouteHandler::Unary(Arc::new(move |ctx, req| Box::pin(handler(ctx, req)))),
                max_message_bytes: None,
            },
        );
        self
    }

    /// Registers a unary handler for `method_id` with a per-method message size cap
    /// (clamped to at least `1` byte).
    pub fn register_unary_with_limit<F, Fut>(
        &mut self,
        method_id: u32,
        max_message_bytes: usize,
        handler: F,
    ) -> &mut Self
    where
        F: Fn(RpcContext, Bytes) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Bytes, RpcStatusError>> + Send + 'static,
    {
        self.routes.insert(
            method_id,
            RouteEntry {
                handler: RouteHandler::Unary(Arc::new(move |ctx, req| Box::pin(handler(ctx, req)))),
                max_message_bytes: Some(max_message_bytes.max(1)),
            },
        );
        self
    }

    /// Registers a server-streaming handler for `method_id`.
    pub fn register_server_stream<F, Fut>(&mut self, method_id: u32, handler: F) -> &mut Self
    where
        F: Fn(RpcContext, Bytes, RpcServerWriter) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), RpcStatusError>> + Send + 'static,
    {
        self.routes.insert(
            method_id,
            RouteEntry {
                handler: RouteHandler::ServerStream(Arc::new(move |ctx, req, writer| {
                    Box::pin(handler(ctx, req, writer))
                })),
                max_message_bytes: None,
            },
        );
        self
    }

    /// Registers a server-streaming handler for `method_id` with a per-method message size cap
    /// (clamped to at least `1` byte).
    pub fn register_server_stream_with_limit<F, Fut>(
        &mut self,
        method_id: u32,
        max_message_bytes: usize,
        handler: F,
    ) -> &mut Self
    where
        F: Fn(RpcContext, Bytes, RpcServerWriter) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), RpcStatusError>> + Send + 'static,
    {
        self.routes.insert(
            method_id,
            RouteEntry {
                handler: RouteHandler::ServerStream(Arc::new(move |ctx, req, writer| {
                    Box::pin(handler(ctx, req, writer))
                })),
                max_message_bytes: Some(max_message_bytes.max(1)),
            },
        );
        self
    }

    /// Registers a client-streaming handler for `method_id`.
    pub fn register_client_stream<F, Fut>(&mut self, method_id: u32, handler: F) -> &mut Self
    where
        F: Fn(RpcContext, RpcRecvStream) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Bytes, RpcStatusError>> + Send + 'static,
    {
        self.routes.insert(
            method_id,
            RouteEntry {
                handler: RouteHandler::ClientStream(Arc::new(move |ctx, req| {
                    Box::pin(handler(ctx, req))
                })),
                max_message_bytes: None,
            },
        );
        self
    }

    /// Registers a client-streaming handler for `method_id` with a per-method message size cap
    /// (clamped to at least `1` byte).
    pub fn register_client_stream_with_limit<F, Fut>(
        &mut self,
        method_id: u32,
        max_message_bytes: usize,
        handler: F,
    ) -> &mut Self
    where
        F: Fn(RpcContext, RpcRecvStream) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Bytes, RpcStatusError>> + Send + 'static,
    {
        self.routes.insert(
            method_id,
            RouteEntry {
                handler: RouteHandler::ClientStream(Arc::new(move |ctx, req| {
                    Box::pin(handler(ctx, req))
                })),
                max_message_bytes: Some(max_message_bytes.max(1)),
            },
        );
        self
    }

    /// Registers a bidirectional streaming handler for `method_id`.
    pub fn register_bidi_stream<F, Fut>(&mut self, method_id: u32, handler: F) -> &mut Self
    where
        F: Fn(RpcContext, RpcRecvStream, RpcServerWriter) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), RpcStatusError>> + Send + 'static,
    {
        self.routes.insert(
            method_id,
            RouteEntry {
                handler: RouteHandler::BidiStream(Arc::new(move |ctx, req, writer| {
                    Box::pin(handler(ctx, req, writer))
                })),
                max_message_bytes: None,
            },
        );
        self
    }

    /// Registers a bidirectional streaming handler for `method_id` with a per-method message size
    /// cap (clamped to at least `1` byte).
    pub fn register_bidi_stream_with_limit<F, Fut>(
        &mut self,
        method_id: u32,
        max_message_bytes: usize,
        handler: F,
    ) -> &mut Self
    where
        F: Fn(RpcContext, RpcRecvStream, RpcServerWriter) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), RpcStatusError>> + Send + 'static,
    {
        self.routes.insert(
            method_id,
            RouteEntry {
                handler: RouteHandler::BidiStream(Arc::new(move |ctx, req, writer| {
                    Box::pin(handler(ctx, req, writer))
                })),
                max_message_bytes: Some(max_message_bytes.max(1)),
            },
        );
        self
    }

    pub(crate) fn lookup(&self, method_id: u32) -> Option<RouteEntry> {
        self.routes.get(&method_id).cloned()
    }
}

/// Handle controlling a running [`RpcServer`] accept loop on one [`Session`].
///
/// Dropping this handle cancels active calls and aborts the accept task.
pub struct RpcSessionHandle {
    shutdown: CancelToken,
    accept_task: Option<JoinHandle<()>>,
    rpc_sem: Arc<Semaphore>,
    reject_sem: Arc<Semaphore>,
    max_concurrent_rpcs: u32,
    max_reject_tasks: u32,
}

impl RpcSessionHandle {
    /// Signals the accept loop and active handlers to stop.
    pub fn shutdown(&self) {
        self.shutdown.cancel();
    }

    /// Waits for the accept loop and all spawned RPC and reject tasks to exit.
    pub async fn wait(mut self) {
        if let Some(task) = self.accept_task.take() {
            let _ = task.await;
        }
        // Drain every semaphore permit so all in-flight dispatch and reject tasks have completed.
        let _ = self.rpc_sem.acquire_many(self.max_concurrent_rpcs).await;
        let _ = self.reject_sem.acquire_many(self.max_reject_tasks).await;
    }
}

impl Drop for RpcSessionHandle {
    fn drop(&mut self) {
        self.shutdown.cancel();
        if let Some(task) = self.accept_task.take() {
            task.abort();
        }
    }
}

/// Concurrency-capped RPC server dispatching calls from [`Session::accept_bi`].
#[derive(Clone)]
pub struct RpcServer {
    router: Arc<RpcRouter>,
    config: RpcServerConfig,
}

impl RpcServer {
    /// Creates an [`RpcServer`] after validating `config`.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError::Codec`] if `config` fails validation.
    pub fn new(router: RpcRouter, config: RpcServerConfig) -> Result<Self, RpcError> {
        config.validate()?;
        Ok(Self {
            router: Arc::new(router),
            config,
        })
    }

    /// Starts accepting and dispatching RPC calls on `session`.
    #[must_use]
    pub fn serve_session(&self, session: Arc<Session>) -> RpcSessionHandle {
        let router = Arc::clone(&self.router);
        let config = self.config;
        let shutdown = CancelToken::new();
        let loop_shutdown = shutdown.clone();
        let rpc_sem = Arc::new(Semaphore::new(config.max_concurrent_rpcs));
        let reject_sem = Arc::new(Semaphore::new(config.max_reject_tasks));
        let task_rpc_sem = Arc::clone(&rpc_sem);
        let task_reject_sem = Arc::clone(&reject_sem);
        let max_concurrent_rpcs = u32::try_from(config.max_concurrent_rpcs).unwrap_or(u32::MAX);
        let max_reject_tasks = u32::try_from(config.max_reject_tasks).unwrap_or(u32::MAX);

        let accept_task = tokio::spawn(async move {
            loop {
                let incoming = tokio::select! {
                    biased;
                    _ = loop_shutdown.cancelled() => break,
                    res = session.accept_bi() => match res {
                        Ok(inc) => inc,
                        Err(_) => break,
                    },
                };

                if let Ok(permit) = Arc::clone(&task_rpc_sem).try_acquire_owned() {
                    let sess = Arc::clone(&session);
                    let rtr = Arc::clone(&router);
                    let sd = loop_shutdown.clone();
                    tokio::spawn(async move {
                        let _permit = permit;
                        dispatch_call(sess, incoming, rtr, config, sd).await;
                    });
                } else if let Ok(reject_permit) = Arc::clone(&task_reject_sem).try_acquire_owned() {
                    tokio::spawn(async move {
                        let _reject_permit = reject_permit;
                        reject_resource_exhausted(incoming.stream).await;
                    });
                } else {
                    // Reject budget is also saturated: reset inline so accept_bi() never blocks.
                    let (mut send, mut recv) = incoming.stream.split();
                    let _ = send.reset(RPC_CANCEL_CODE);
                    let _ = recv.stop(RPC_CANCEL_CODE);
                }
            }
        });

        RpcSessionHandle {
            shutdown,
            accept_task: Some(accept_task),
            rpc_sem,
            reject_sem,
            max_concurrent_rpcs,
            max_reject_tasks,
        }
    }
}
