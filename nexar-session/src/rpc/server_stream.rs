//! Streaming server-call driver and background outbound writer task.

use bytes::Bytes;
use nexar_core::{BoxFuture, SendStream};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio::time::Instant;

use crate::rpc::error::RpcStatusError;
use crate::rpc::server_exec::{
    ERROR_WRITE_TIMEOUT, StopKind, await_cancel_grace, response_write_timeout, send_trailer_error,
    wait_deadline,
};
use crate::rpc::stream::CancelToken;
use crate::rpc::wire::{RPC_CANCEL_CODE, RpcFrame, write_frame};

struct WriterOutcome {
    send: Box<dyn SendStream>,
    stopped_by_peer: bool,
    write_interrupted: bool,
}

pub(crate) async fn run_stream_call(
    send: Box<dyn SendStream>,
    rx: mpsc::Receiver<Bytes>,
    max_msg: usize,
    deadline: Option<Instant>,
    cancel: CancelToken,
    shutdown: CancelToken,
    handler_fut: BoxFuture<'static, Result<(), RpcStatusError>>,
) {
    let (done_tx, done_rx) = oneshot::channel();
    let writer_task = tokio::spawn(run_server_writer(
        send,
        rx,
        done_rx,
        cancel.clone(),
        deadline,
        max_msg,
    ));
    let (outcome_kind, res) = drive_stream_handler(handler_fut, cancel, shutdown, deadline).await;
    let _ = done_tx.send(());
    finalize_stream_writer(writer_task, outcome_kind, res, max_msg, deadline).await;
}

async fn drive_stream_handler(
    mut handler_fut: BoxFuture<'static, Result<(), RpcStatusError>>,
    cancel: CancelToken,
    shutdown: CancelToken,
    deadline: Option<Instant>,
) -> (StopKind, Option<Result<(), RpcStatusError>>) {
    let mut stop_kind = StopKind::Completed;
    let res = tokio::select! {
        biased;
        out = &mut handler_fut => Some(out),
        _ = shutdown.cancelled() => {
            stop_kind = StopKind::Cancelled;
            cancel.cancel();
            await_cancel_grace(&mut handler_fut).await
        }
        _ = wait_deadline(deadline) => {
            stop_kind = StopKind::Deadline;
            cancel.cancel();
            await_cancel_grace(&mut handler_fut).await
        }
        _ = cancel.cancelled() => {
            stop_kind = if deadline.is_some_and(|dl| Instant::now() >= dl) {
                StopKind::Deadline
            } else {
                StopKind::Cancelled
            };
            await_cancel_grace(&mut handler_fut).await
        }
    };
    // Dropping handler_fut here drops RpcServerWriter so the writer task sees channel close.
    drop(handler_fut);
    (stop_kind, res)
}

async fn run_server_writer(
    mut send: Box<dyn SendStream>,
    mut rx: mpsc::Receiver<Bytes>,
    mut handler_done: oneshot::Receiver<()>,
    cancel: CancelToken,
    deadline: Option<Instant>,
    max_message_bytes: usize,
) -> WriterOutcome {
    let mut stopped_by_peer = false;
    let mut write_interrupted = false;
    let mut stopped_closed = false;
    let mut rx_closed = false;
    let mut done_fired = false;

    loop {
        if cancel.is_cancelled() || (rx_closed && done_fired) {
            break;
        }
        let next = tokio::select! {
            biased;
            _ = cancel.cancelled() => break,
            _ = wait_deadline(deadline) => {
                cancel.cancel();
                break;
            }
            stopped = send.stopped(), if !stopped_closed => {
                match stopped {
                    Ok(None) => {
                        stopped_closed = true;
                        continue;
                    }
                    Ok(Some(_)) | Err(_) => {
                        cancel.cancel();
                        stopped_by_peer = true;
                        break;
                    }
                }
            }
            _ = &mut handler_done, if !done_fired => {
                done_fired = true;
                continue;
            }
            maybe_msg = rx.recv(), if !rx_closed => maybe_msg,
        };
        let Some(msg) = next else {
            // Handler dropped writer early; keep polling send.stopped() until handler_done fires.
            rx_closed = true;
            continue;
        };
        let frame = RpcFrame::Message(msg);
        let write_ok = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                write_interrupted = true;
                false
            }
            _ = wait_deadline(deadline) => {
                cancel.cancel();
                write_interrupted = true;
                false
            }
            res = write_frame(send.as_mut(), &frame, max_message_bytes) => {
                if res.is_err() {
                    cancel.cancel();
                    write_interrupted = true;
                    stopped_by_peer = true;
                    false
                } else {
                    true
                }
            }
        };
        if !write_ok {
            break;
        }
    }
    WriterOutcome {
        send,
        stopped_by_peer,
        write_interrupted,
    }
}

async fn finalize_stream_writer(
    mut writer_task: JoinHandle<WriterOutcome>,
    stop_kind: StopKind,
    res: Option<Result<(), RpcStatusError>>,
    max_msg: usize,
    deadline: Option<Instant>,
) {
    let Ok(Ok(outcome)) = tokio::time::timeout(ERROR_WRITE_TIMEOUT, &mut writer_task).await else {
        writer_task.abort();
        return;
    };
    let mut send = outcome.send;
    // Never append a trailer after a potentially partial frame or peer stop.
    if outcome.write_interrupted || outcome.stopped_by_peer {
        let _ = send.reset(RPC_CANCEL_CODE);
        return;
    }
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
            Some(Ok(())) => {
                if deadline.is_some_and(|dl| Instant::now() >= dl) {
                    send_trailer_error(
                        send,
                        RpcStatusError::deadline_exceeded("rpc deadline exceeded"),
                    )
                    .await;
                    return;
                }
                let timeout = response_write_timeout(deadline);
                let write_res = tokio::time::timeout(timeout, async {
                    write_frame(send.as_mut(), &RpcFrame::TrailerOk, max_msg).await?;
                    send.finish().await?;
                    Ok::<(), crate::rpc::error::RpcError>(())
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
