//! In-memory simulated send and receive streams with backpressure and fault pacing.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use nexar_core::{BoxFuture, NexarError, Priority, RecvStream, Result, SendStream};
use tokio::sync::{mpsc, watch};

use crate::fault::FaultController;

/// Bounded per-stream chunk channel capacity providing backpressure.
pub const STREAM_CHANNEL_CAPACITY: usize = 32;

/// Atomic counters shared between a simulated connection and its streams.
#[derive(Default)]
pub(crate) struct ConnCounters {
    pub(crate) bytes_sent: AtomicU64,
    pub(crate) bytes_recv: AtomicU64,
    pub(crate) streams_opened: AtomicU64,
    pub(crate) streams_closed: AtomicU64,
    pub(crate) datagrams_sent: AtomicU64,
    pub(crate) datagrams_recv: AtomicU64,
}

/// Shared link metadata passed to each simulated stream half.
#[derive(Clone)]
pub(crate) struct StreamContext {
    pub(crate) from: String,
    pub(crate) to: String,
    pub(crate) faults: FaultController,
    pub(crate) counters: Arc<ConnCounters>,
    pub(crate) closed_rx: watch::Receiver<Option<(u32, String)>>,
}

pub(crate) enum StreamMsg {
    Data(Bytes),
    Eof,
    Reset(u32),
}

/// Creates a paired `(SimSendStream, SimRecvStream)` across a bounded channel.
pub(crate) fn stream_pair(
    send_ctx: StreamContext,
    recv_ctx: StreamContext,
    priority: Priority,
) -> (SimSendStream, SimRecvStream) {
    let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAPACITY);
    let (stop_tx, stop_rx) = watch::channel(None);
    let (reset_tx, reset_rx) = watch::channel(None);

    send_ctx
        .counters
        .streams_opened
        .fetch_add(1, Ordering::Relaxed);
    recv_ctx
        .counters
        .streams_opened
        .fetch_add(1, Ordering::Relaxed);

    let send = SimSendStream {
        tx,
        stop_rx,
        reset_tx,
        ctx: send_ctx,
        priority,
        finished: false,
        reset: false,
        closed_counted: false,
    };
    let recv = SimRecvStream {
        rx,
        pending: Bytes::new(),
        stop_tx,
        reset_rx,
        ctx: recv_ctx,
        eof: false,
        stopped: false,
        closed_counted: false,
    };
    (send, recv)
}

/// Waits until `rx` contains `Some(value)`, remaining pending if the sender drops.
pub(crate) async fn wait_some<T: Clone>(rx: &mut watch::Receiver<Option<T>>) -> T {
    let val = rx
        .wait_for(|v| v.is_some())
        .await
        .ok()
        .and_then(|r| r.clone());
    match val {
        Some(v) => v,
        None => std::future::pending().await,
    }
}

/// Simulated outbound stream implementing [`SendStream`].
pub struct SimSendStream {
    tx: mpsc::Sender<StreamMsg>,
    stop_rx: watch::Receiver<Option<u32>>,
    reset_tx: watch::Sender<Option<u32>>,
    ctx: StreamContext,
    priority: Priority,
    finished: bool,
    reset: bool,
    closed_counted: bool,
}

impl SimSendStream {
    /// Returns the scheduling priority last configured on this stream.
    #[must_use]
    pub const fn priority(&self) -> Priority {
        self.priority
    }

    fn check_writable(&self) -> Result<()> {
        if self.finished || self.reset {
            return Err(NexarError::Closed);
        }
        let closed_reason = self.ctx.closed_rx.borrow().clone();
        if let Some((_, reason)) = closed_reason {
            return Err(NexarError::PeerDisconnected { reason });
        }
        let stop_code = *self.stop_rx.borrow();
        if let Some(code) = stop_code {
            return Err(NexarError::PeerDisconnected {
                reason: format!("stream stopped with code {code}"),
            });
        }
        Ok(())
    }

    fn check_not_blocked(&self) -> Result<()> {
        if self.ctx.faults.is_blocked(&self.ctx.from, &self.ctx.to) {
            return Err(NexarError::PeerDisconnected {
                reason: format!("link blocked from {} to {}", self.ctx.from, self.ctx.to),
            });
        }
        Ok(())
    }

    fn mark_closed(&mut self) {
        if !self.closed_counted {
            self.closed_counted = true;
            self.ctx
                .counters
                .streams_closed
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl Drop for SimSendStream {
    fn drop(&mut self) {
        self.mark_closed();
    }
}

impl SendStream for SimSendStream {
    fn write_chunk<'a>(&'a mut self, chunk: Bytes) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            if chunk.is_empty() {
                return Ok(());
            }
            self.check_writable()?;

            let Some(delay) =
                self.ctx
                    .faults
                    .sample_stream_write(&self.ctx.from, &self.ctx.to, chunk.len())
            else {
                return Err(NexarError::PeerDisconnected {
                    reason: format!("link blocked from {} to {}", self.ctx.from, self.ctx.to),
                });
            };

            let mut closed_rx = self.ctx.closed_rx.clone();
            let mut stop_rx = self.stop_rx.clone();

            if !delay.is_zero() {
                tokio::select! {
                    biased;
                    code = wait_some(&mut stop_rx) => {
                        return Err(NexarError::PeerDisconnected {
                            reason: format!("stream stopped with code {code}"),
                        });
                    }
                    (_, reason) = wait_some(&mut closed_rx) => {
                        return Err(NexarError::PeerDisconnected { reason });
                    }
                    () = tokio::time::sleep(delay) => {}
                }
                self.check_writable()?;
                self.check_not_blocked()?;
            }

            let chunk_len = chunk.len() as u64;
            tokio::select! {
                biased;
                code = wait_some(&mut stop_rx) => {
                    Err(NexarError::PeerDisconnected {
                        reason: format!("stream stopped with code {code}"),
                    })
                }
                (_, reason) = wait_some(&mut closed_rx) => {
                    Err(NexarError::PeerDisconnected { reason })
                }
                res = self.tx.send(StreamMsg::Data(chunk)) => {
                    res.map_err(|_| NexarError::PeerDisconnected {
                        reason: "stream receiver dropped".to_owned(),
                    })?;
                    self.ctx
                        .counters
                        .bytes_sent
                        .fetch_add(chunk_len, Ordering::Relaxed);
                    Ok(())
                }
            }
        })
    }

    fn set_priority(&mut self, priority: Priority) -> Result<()> {
        if self.finished || self.reset {
            return Err(NexarError::Closed);
        }
        self.priority = priority;
        Ok(())
    }

    fn finish<'a>(&'a mut self) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            if self.reset {
                return Err(NexarError::Closed);
            }
            if self.finished {
                return Ok(());
            }
            self.check_writable()?;
            self.check_not_blocked()?;

            let mut closed_rx = self.ctx.closed_rx.clone();
            let mut stop_rx = self.stop_rx.clone();

            tokio::select! {
                biased;
                code = wait_some(&mut stop_rx) => {
                    Err(NexarError::PeerDisconnected {
                        reason: format!("stream stopped with code {code}"),
                    })
                }
                (_, reason) = wait_some(&mut closed_rx) => {
                    Err(NexarError::PeerDisconnected { reason })
                }
                res = self.tx.send(StreamMsg::Eof) => {
                    res.map_err(|_| NexarError::PeerDisconnected {
                        reason: "stream receiver dropped before finish".to_owned(),
                    })?;
                    self.finished = true;
                    self.mark_closed();
                    Ok(())
                }
            }
        })
    }

    fn reset(&mut self, error_code: u32) -> Result<()> {
        if self.reset || self.finished {
            return Ok(());
        }
        self.reset = true;
        self.mark_closed();
        self.reset_tx.send_replace(Some(error_code));
        let _ = self.tx.try_send(StreamMsg::Reset(error_code));
        Ok(())
    }

    fn stopped<'a>(&'a mut self) -> BoxFuture<'a, Result<Option<u32>>> {
        Box::pin(async move {
            let stop_code = *self.stop_rx.borrow();
            if let Some(code) = stop_code {
                return Ok(Some(code));
            }
            let closed_reason = self.ctx.closed_rx.borrow().clone();
            if let Some((_, reason)) = closed_reason {
                return Err(NexarError::PeerDisconnected { reason });
            }

            let mut closed_rx = self.ctx.closed_rx.clone();
            tokio::select! {
                biased;
                (_, reason) = wait_some(&mut closed_rx) => {
                    Err(NexarError::PeerDisconnected { reason })
                }
                res = self.stop_rx.wait_for(|v| v.is_some()) => match res {
                    Ok(val) => Ok(*val),
                    Err(_) => Ok(None),
                }
            }
        })
    }
}

/// Simulated inbound stream implementing [`RecvStream`].
pub struct SimRecvStream {
    rx: mpsc::Receiver<StreamMsg>,
    pending: Bytes,
    stop_tx: watch::Sender<Option<u32>>,
    reset_rx: watch::Receiver<Option<u32>>,
    ctx: StreamContext,
    eof: bool,
    stopped: bool,
    closed_counted: bool,
}

impl SimRecvStream {
    fn mark_closed(&mut self) {
        if !self.closed_counted {
            self.closed_counted = true;
            self.ctx
                .counters
                .streams_closed
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    fn take_pending(&mut self, max_len: usize) -> Bytes {
        let take = max_len.min(self.pending.len());
        let out = self.pending.split_to(take);
        self.ctx
            .counters
            .bytes_recv
            .fetch_add(out.len() as u64, Ordering::Relaxed);
        out
    }
}

impl Drop for SimRecvStream {
    fn drop(&mut self) {
        self.mark_closed();
    }
}

impl RecvStream for SimRecvStream {
    fn read_chunk<'a>(&'a mut self, max_len: usize) -> BoxFuture<'a, Result<Option<Bytes>>> {
        Box::pin(async move {
            if max_len == 0 {
                return Ok(Some(Bytes::new()));
            }
            let reset_code = *self.reset_rx.borrow();
            if let Some(code) = reset_code {
                self.eof = true;
                self.mark_closed();
                return Err(NexarError::PeerDisconnected {
                    reason: format!("stream reset with code {code}"),
                });
            }
            if self.stopped {
                return Err(NexarError::Closed);
            }
            if !self.pending.is_empty() {
                return Ok(Some(self.take_pending(max_len)));
            }
            if self.eof {
                return Ok(None);
            }

            let mut reset_rx = self.reset_rx.clone();
            let mut closed_rx = self.ctx.closed_rx.clone();

            loop {
                let msg = tokio::select! {
                    biased;
                    code = wait_some(&mut reset_rx) => {
                        self.eof = true;
                        self.mark_closed();
                        return Err(NexarError::PeerDisconnected {
                            reason: format!("stream reset with code {code}"),
                        });
                    }
                    msg = self.rx.recv() => msg,
                    (_, reason) = wait_some(&mut closed_rx) => {
                        self.eof = true;
                        self.mark_closed();
                        return Err(NexarError::PeerDisconnected { reason });
                    }
                };

                match msg {
                    Some(StreamMsg::Data(chunk)) if chunk.is_empty() => continue,
                    Some(StreamMsg::Data(mut chunk)) => {
                        let out = if chunk.len() > max_len {
                            let head = chunk.split_to(max_len);
                            self.pending = chunk;
                            head
                        } else {
                            chunk
                        };
                        self.ctx
                            .counters
                            .bytes_recv
                            .fetch_add(out.len() as u64, Ordering::Relaxed);
                        return Ok(Some(out));
                    }
                    Some(StreamMsg::Eof) => {
                        self.eof = true;
                        self.mark_closed();
                        return Ok(None);
                    }
                    Some(StreamMsg::Reset(code)) => {
                        self.eof = true;
                        self.mark_closed();
                        return Err(NexarError::PeerDisconnected {
                            reason: format!("stream reset with code {code}"),
                        });
                    }
                    None => {
                        let closed_reason = self.ctx.closed_rx.borrow().clone();
                        self.eof = true;
                        self.mark_closed();
                        if let Some((_, reason)) = closed_reason {
                            return Err(NexarError::PeerDisconnected { reason });
                        }
                        return Err(NexarError::PeerDisconnected {
                            reason: "stream sender dropped".to_owned(),
                        });
                    }
                }
            }
        })
    }

    fn stop(&mut self, error_code: u32) -> Result<()> {
        if self.stopped || self.eof {
            return Ok(());
        }
        self.stopped = true;
        self.mark_closed();
        self.stop_tx.send_replace(Some(error_code));
        Ok(())
    }
}
