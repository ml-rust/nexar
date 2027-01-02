//! Per-stream RPC dispatch, codec negotiation checks, and unary execution.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use nexar_core::{BiStream, BoxFuture, RecvStream, SendStream};
use tokio::sync::Semaphore;
use tokio::time::Instant;

use crate::rpc::codec::codec_flag_for_id;
use crate::rpc::error::{RpcError, RpcStatusError};
use crate::rpc::server::{RouteHandler, RpcContext, RpcRouter, RpcServerConfig};
use crate::rpc::server_stream::run_stream_call;
use crate::rpc::stream::{CancelToken, RpcRecvStream, RpcServerWriter, read_frame_with_deadline};
use crate::rpc::wire::{RPC_CANCEL_CODE, RpcFrame, read_call_header, write_frame};
use crate::session::{IncomingBi, Session};

const MAX_SAFE_TIMEOUT: Duration = Duration::from_secs(86_400 * 365);
const REJECT_TIMEOUT: Duration = Duration::from_secs(1);
pub(crate) const ERROR_WRITE_TIMEOUT: Duration = Duration::from_secs(1);
const CANCEL_GRACE: Duration = Duration::from_millis(25);
const WRITER_QUEUE_CAP: usize = 32;

pub(crate) enum StopKind {
    Completed,
    Deadline,
    Cancelled,
}

pub(crate) fn spawn_incoming_call(
    session: &Arc<Session>,
    incoming: IncomingBi,
    router: &Arc<RpcRouter>,
    config: RpcServerConfig,
    shutdown: &CancelToken,
    rpc_sem: &Arc<Semaphore>,
    reject_sem: &Arc<Semaphore>,
) {
    if let Ok(permit) = Arc::clone(rpc_sem).try_acquire_owned() {
        let (sess, rtr, sd) = (Arc::clone(session), Arc::clone(router), shutdown.clone());
        tokio::spawn(async move {
            let _permit = permit;
            dispatch_call(sess, incoming, rtr, config, sd).await;
        });
    } else if let Ok(reject_permit) = Arc::clone(reject_sem).try_acquire_owned() {
        tokio::spawn(async move {
            let _reject_permit = reject_permit;
            reject_resource_exhausted(incoming.stream).await;
        });
    } else {
        // Reject budget is also saturated: reset inline so accept loops never block.
        let (mut send, mut recv) = incoming.stream.split();
        let _ = send.reset(RPC_CANCEL_CODE);
        let _ = recv.stop(RPC_CANCEL_CODE);
    }
}

pub(crate) async fn reject_resource_exhausted(stream: Box<dyn BiStream>) {
    let (mut send, mut recv) = stream.split();
    let status = RpcStatusError::resource_exhausted("per-peer concurrency cap reached");
    let frame = RpcFrame::TrailerError(status);
    let write_res = tokio::time::timeout(REJECT_TIMEOUT, async {
        write_frame(send.as_mut(), &frame, 0).await?;
        send.finish().await?;
        Ok::<(), RpcError>(())
    })
    .await;
    if !matches!(write_res, Ok(Ok(()))) {
        let _ = send.reset(RPC_CANCEL_CODE);
    }
    let _ = recv.stop(RPC_CANCEL_CODE);
}

pub(crate) async fn dispatch_call(
    session: Arc<Session>,
    incoming: IncomingBi,
    router: Arc<RpcRouter>,
    config: RpcServerConfig,
    shutdown: CancelToken,
) {
    let traffic_class = incoming.class;
    let (mut send, mut recv) = incoming.stream.split();

    let header = tokio::select! {
        biased;
        _ = shutdown.cancelled() => {
            abort_pair(send.as_mut(), recv.as_mut());
            return;
        }
        res = tokio::time::timeout(config.header_timeout, read_call_header(recv.as_mut())) => {
            match res {
                Ok(Ok(hdr)) => hdr,
                _ => {
                    abort_pair(send.as_mut(), recv.as_mut());
                    return;
                }
            }
        }
    };

    let deadline = if header.deadline_ms == 0 {
        None
    } else {
        Instant::now().checked_add(Duration::from_millis(header.deadline_ms).min(MAX_SAFE_TIMEOUT))
    };

    let Some(codec_flag) = codec_flag_for_id(header.codec_id) else {
        let err = RpcStatusError::unimplemented(format!("unknown codec_id {}", header.codec_id));
        send_trailer_error(send, err).await;
        let _ = recv.stop(RPC_CANCEL_CODE);
        return;
    };
    if session.negotiated().codec_mask & codec_flag == 0 {
        let err = RpcStatusError::invalid_argument(format!(
            "codec_id {} not negotiated for session",
            header.codec_id
        ));
        send_trailer_error(send, err).await;
        let _ = recv.stop(RPC_CANCEL_CODE);
        return;
    }

    let Some(route) = router.lookup(header.method_id) else {
        let err =
            RpcStatusError::unimplemented(format!("method {} not registered", header.method_id));
        send_trailer_error(send, err).await;
        let _ = recv.stop(RPC_CANCEL_CODE);
        return;
    };

    if route.handler.mode() != header.mode {
        let err = RpcStatusError::invalid_argument(format!(
            "method {} expects mode {:?}, got {:?}",
            header.method_id,
            route.handler.mode(),
            header.mode
        ));
        send_trailer_error(send, err).await;
        let _ = recv.stop(RPC_CANCEL_CODE);
        return;
    }

    let max_msg = route.max_message_bytes.unwrap_or(config.max_message_bytes);
    let cancel = CancelToken::new();
    let ctx = RpcContext {
        peer_claims: session.peer_claims().clone(),
        session_id: session.session_id(),
        method_id: header.method_id,
        traffic_class,
        codec_id: header.codec_id,
        deadline,
        metadata: header.metadata,
        cancel: cancel.clone(),
    };

    match route.handler {
        RouteHandler::Unary(handler) => {
            let Some(req) = read_single_request_or_respond(
                &mut send, &mut recv, max_msg, deadline, &cancel, &shutdown,
            )
            .await
            else {
                return;
            };
            let handler_fut = handler(ctx, req);
            run_unary_response(send, max_msg, deadline, cancel, shutdown, handler_fut).await;
            let _ = recv.stop(RPC_CANCEL_CODE);
        }
        RouteHandler::ClientStream(handler) => {
            let req_stream = RpcRecvStream::new(recv, None, max_msg, deadline);
            let handler_fut = handler(ctx, req_stream);
            run_unary_response(send, max_msg, deadline, cancel, shutdown, handler_fut).await;
        }
        RouteHandler::ServerStream(handler) => {
            let Some(req) = read_single_request_or_respond(
                &mut send, &mut recv, max_msg, deadline, &cancel, &shutdown,
            )
            .await
            else {
                return;
            };
            let (writer, rx) = RpcServerWriter::channel(WRITER_QUEUE_CAP, max_msg, cancel.clone());
            let handler_fut = handler(ctx, req, writer);
            run_stream_call(send, rx, max_msg, deadline, cancel, shutdown, handler_fut).await;
            let _ = recv.stop(RPC_CANCEL_CODE);
        }
        RouteHandler::BidiStream(handler) => {
            let req_stream = RpcRecvStream::new(recv, None, max_msg, deadline);
            let (writer, rx) = RpcServerWriter::channel(WRITER_QUEUE_CAP, max_msg, cancel.clone());
            let handler_fut = handler(ctx, req_stream, writer);
            run_stream_call(send, rx, max_msg, deadline, cancel, shutdown, handler_fut).await;
        }
    }
}

async fn read_single_request_or_respond(
    send: &mut Box<dyn SendStream>,
    recv: &mut Box<dyn RecvStream>,
    max_msg: usize,
    deadline: Option<Instant>,
    cancel: &CancelToken,
    shutdown: &CancelToken,
) -> Option<Bytes> {
    let first = tokio::select! {
        biased;
        _ = shutdown.cancelled() => {
            abort_pair(send.as_mut(), recv.as_mut());
            return None;
        }
        _ = cancel.cancelled() => return None,
        res = read_frame_with_deadline(recv.as_mut(), max_msg, deadline) => res,
    };
    let req = match first {
        Ok(Some(RpcFrame::Message(payload))) => payload,
        Ok(Some(RpcFrame::TrailerOk)) => {
            reply_error_and_stop(
                send,
                recv,
                RpcStatusError::invalid_argument("missing request message before trailer"),
            )
            .await;
            return None;
        }
        Ok(None) => {
            reply_error_and_stop(
                send,
                recv,
                RpcStatusError::invalid_argument("unexpected EOF before request message"),
            )
            .await;
            return None;
        }
        Ok(Some(RpcFrame::TrailerError(_))) => {
            abort_pair(send.as_mut(), recv.as_mut());
            return None;
        }
        Err(RpcError::DeadlineExceeded) => {
            reply_error_and_stop(
                send,
                recv,
                RpcStatusError::deadline_exceeded("rpc deadline exceeded"),
            )
            .await;
            return None;
        }
        Err(RpcError::Codec(msg)) => {
            reply_error_and_stop(send, recv, RpcStatusError::invalid_argument(msg)).await;
            return None;
        }
        Err(_) => {
            abort_pair(send.as_mut(), recv.as_mut());
            return None;
        }
    };

    let second = tokio::select! {
        biased;
        _ = shutdown.cancelled() => {
            abort_pair(send.as_mut(), recv.as_mut());
            return None;
        }
        _ = cancel.cancelled() => return None,
        res = read_frame_with_deadline(recv.as_mut(), max_msg, deadline) => res,
    };
    match second {
        Ok(Some(RpcFrame::TrailerOk)) => Some(req),
        Ok(None) => {
            reply_error_and_stop(
                send,
                recv,
                RpcStatusError::invalid_argument("unexpected EOF before request TrailerOk"),
            )
            .await;
            None
        }
        Ok(Some(RpcFrame::Message(_))) => {
            reply_error_and_stop(
                send,
                recv,
                RpcStatusError::invalid_argument("expected trailer after single request"),
            )
            .await;
            None
        }
        Err(RpcError::DeadlineExceeded) => {
            reply_error_and_stop(
                send,
                recv,
                RpcStatusError::deadline_exceeded("rpc deadline exceeded"),
            )
            .await;
            None
        }
        Err(RpcError::Codec(msg)) => {
            reply_error_and_stop(send, recv, RpcStatusError::invalid_argument(msg)).await;
            None
        }
        _ => {
            abort_pair(send.as_mut(), recv.as_mut());
            None
        }
    }
}

async fn run_unary_response(
    mut send: Box<dyn SendStream>,
    max_msg: usize,
    deadline: Option<Instant>,
    cancel: CancelToken,
    shutdown: CancelToken,
    mut handler_fut: BoxFuture<'static, Result<Bytes, RpcStatusError>>,
) {
    let mut stop_kind = StopKind::Completed;
    let mut stopped_closed = false;
    let res = loop {
        tokio::select! {
            biased;
            out = &mut handler_fut => break Some(out),
            _ = shutdown.cancelled() => {
                stop_kind = StopKind::Cancelled;
                cancel.cancel();
                break await_cancel_grace(&mut handler_fut).await;
            }
            _ = wait_deadline(deadline) => {
                stop_kind = StopKind::Deadline;
                cancel.cancel();
                break await_cancel_grace(&mut handler_fut).await;
            }
            stopped = send.stopped(), if !stopped_closed => {
                match stopped {
                    Ok(None) => {
                        stopped_closed = true;
                    }
                    Ok(Some(_)) | Err(_) => {
                        stop_kind = StopKind::Cancelled;
                        cancel.cancel();
                        break await_cancel_grace(&mut handler_fut).await;
                    }
                }
            }
        }
    };
    finish_unary_send(send, max_msg, deadline, stop_kind, res).await;
}

async fn finish_unary_send(
    mut send: Box<dyn SendStream>,
    max_msg: usize,
    deadline: Option<Instant>,
    stop_kind: StopKind,
    res: Option<Result<Bytes, RpcStatusError>>,
) {
    match stop_kind {
        StopKind::Deadline => {
            send_trailer_error(
                send,
                RpcStatusError::deadline_exceeded("rpc deadline exceeded"),
            )
            .await;
        }
        StopKind::Cancelled => {
            let _ = send.reset(RPC_CANCEL_CODE);
        }
        StopKind::Completed => match res {
            Some(Ok(payload)) => {
                if deadline.is_some_and(|dl| Instant::now() >= dl) {
                    send_trailer_error(
                        send,
                        RpcStatusError::deadline_exceeded("rpc deadline exceeded"),
                    )
                    .await;
                    return;
                }
                let timeout = response_write_timeout(deadline);
                let frame = RpcFrame::Message(payload);
                let write_res = tokio::time::timeout(timeout, async {
                    write_frame(send.as_mut(), &frame, max_msg).await?;
                    write_frame(send.as_mut(), &RpcFrame::TrailerOk, max_msg).await?;
                    send.finish().await?;
                    Ok::<(), RpcError>(())
                })
                .await;
                if !matches!(write_res, Ok(Ok(()))) {
                    let _ = send.reset(RPC_CANCEL_CODE);
                }
            }
            Some(Err(status_err)) => send_trailer_error(send, status_err).await,
            None => {
                let _ = send.reset(RPC_CANCEL_CODE);
            }
        },
    }
}

pub(crate) async fn await_cancel_grace<T>(fut: &mut BoxFuture<'static, T>) -> Option<T> {
    tokio::time::timeout(CANCEL_GRACE, fut).await.ok()
}

pub(crate) async fn wait_deadline(deadline: Option<Instant>) {
    match deadline {
        Some(dl) => tokio::time::sleep_until(dl).await,
        None => std::future::pending::<()>().await,
    }
}

pub(crate) fn response_write_timeout(deadline: Option<Instant>) -> Duration {
    match deadline {
        Some(dl) => dl
            .saturating_duration_since(Instant::now())
            .min(ERROR_WRITE_TIMEOUT),
        None => ERROR_WRITE_TIMEOUT,
    }
}

pub(crate) async fn send_trailer_error(mut send: Box<dyn SendStream>, err: RpcStatusError) {
    if write_trailer_error_in_place(send.as_mut(), err)
        .await
        .is_err()
    {
        let _ = send.reset(RPC_CANCEL_CODE);
    }
}

async fn reply_error_and_stop(
    send: &mut Box<dyn SendStream>,
    recv: &mut Box<dyn RecvStream>,
    err: RpcStatusError,
) {
    if write_trailer_error_in_place(send.as_mut(), err)
        .await
        .is_err()
    {
        let _ = send.reset(RPC_CANCEL_CODE);
    }
    let _ = recv.stop(RPC_CANCEL_CODE);
}

async fn write_trailer_error_in_place(
    send: &mut dyn SendStream,
    err: RpcStatusError,
) -> Result<(), RpcError> {
    let frame = RpcFrame::TrailerError(err);
    match tokio::time::timeout(ERROR_WRITE_TIMEOUT, async {
        write_frame(send, &frame, 0).await?;
        send.finish().await?;
        Ok::<(), RpcError>(())
    })
    .await
    {
        Ok(res) => res,
        Err(_) => Err(RpcError::DeadlineExceeded),
    }
}

fn abort_pair(send: &mut dyn SendStream, recv: &mut dyn RecvStream) {
    let _ = send.reset(RPC_CANCEL_CODE);
    let _ = recv.stop(RPC_CANCEL_CODE);
}
