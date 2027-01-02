//! Multiplexed send and receive stream implementations with dual-level credit flow control.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use nexar_core::{BoxFuture, NexarError, Priority, RecvStream, Result, SendStream};

use crate::mux::flow::{ConnSendWindow, StreamSlotGuard};
use crate::mux::frame::{Frame, FrameKind, MAX_MUX_CHUNK_BYTES};
use crate::mux::scheduler::PriorityWriter;
use crate::mux::stream_state::{RecvEvent, RecvStreamState, SendStreamState, StreamTable};

/// RAII lease refunding un-enqueued per-stream and connection-level send credit on drop/cancel.
struct WindowLeaseGuard<'a> {
    stream: &'a SendStreamState,
    conn: &'a ConnSendWindow,
    stream_credit: u64,
    conn_credit: u64,
}

impl<'a> WindowLeaseGuard<'a> {
    fn new(stream: &'a SendStreamState, conn: &'a ConnSendWindow, stream_credit: u64) -> Self {
        Self {
            stream,
            conn,
            stream_credit,
            conn_credit: 0,
        }
    }

    fn trim_to(&mut self, grant: u64) {
        if self.stream_credit > grant {
            let extra = self.stream_credit - grant;
            self.stream_credit = grant;
            self.stream.refund_window(extra);
        }
        if self.conn_credit > grant {
            let extra = self.conn_credit - grant;
            self.conn_credit = grant;
            self.conn.refund(extra);
        }
    }

    fn commit(mut self) {
        self.stream_credit = 0;
        self.conn_credit = 0;
    }
}

impl Drop for WindowLeaseGuard<'_> {
    fn drop(&mut self) {
        if self.stream_credit > 0 {
            self.stream.refund_window(self.stream_credit);
        }
        if self.conn_credit > 0 {
            self.conn.refund(self.conn_credit);
        }
    }
}

fn map_stop_result(res: std::result::Result<u32, NexarError>) -> NexarError {
    match res {
        Ok(code) => NexarError::PeerDisconnected {
            reason: format!("stream stopped by peer with code {code}"),
        },
        Err(err) => err,
    }
}

/// Outbound multiplexed stream implementing [`SendStream`].
pub struct MuxSendStream {
    stream_id: u32,
    priority: u8,
    state: Arc<SendStreamState>,
    conn_window: Arc<ConnSendWindow>,
    writer: PriorityWriter,
    table: Arc<StreamTable>,
    bytes_sent: Arc<AtomicU64>,
    streams_closed: Arc<AtomicU64>,
    closed_counted: bool,
    finished: bool,
    reset: bool,
    _slot: Option<Arc<StreamSlotGuard>>,
}

impl MuxSendStream {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        stream_id: u32,
        priority: Priority,
        state: Arc<SendStreamState>,
        conn_window: Arc<ConnSendWindow>,
        writer: PriorityWriter,
        table: Arc<StreamTable>,
        bytes_sent: Arc<AtomicU64>,
        streams_closed: Arc<AtomicU64>,
        slot: Option<Arc<StreamSlotGuard>>,
    ) -> Self {
        Self {
            stream_id,
            priority: priority.urgency(),
            state,
            conn_window,
            writer,
            table,
            bytes_sent,
            streams_closed,
            closed_counted: false,
            finished: false,
            reset: false,
            _slot: slot,
        }
    }

    fn mark_closed(&mut self) {
        if !self.closed_counted {
            self.closed_counted = true;
            self.streams_closed.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl SendStream for MuxSendStream {
    fn write_chunk<'a>(&'a mut self, mut chunk: Bytes) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            if self.reset || self.finished {
                return Err(NexarError::Closed);
            }
            if chunk.is_empty() {
                return Ok(());
            }
            if let Some(err) = self.state.stop_or_closed_err() {
                return Err(err);
            }
            while !chunk.is_empty() {
                let want = chunk.len().min(MAX_MUX_CHUNK_BYTES);
                let s_grant = self.state.wait_for_window(want).await?;
                let mut lease = WindowLeaseGuard::new(
                    &self.state,
                    &self.conn_window,
                    u64::try_from(s_grant).unwrap_or(u64::MAX),
                );
                let c_grant = tokio::select! {
                    biased;
                    stop = self.state.wait_stop_or_close() => {
                        return Err(map_stop_result(stop));
                    }
                    res = self.conn_window.wait_for_window(s_grant) => res?,
                };
                lease.conn_credit = u64::try_from(c_grant).unwrap_or(u64::MAX);
                let grant = s_grant.min(c_grant);
                let grant_u64 = u64::try_from(grant).unwrap_or(u64::MAX);
                lease.trim_to(grant_u64);

                let part = chunk.split_to(grant);
                let frame = Frame::new(FrameKind::Data, self.priority, self.stream_id, part)?;
                tokio::select! {
                    biased;
                    stop = self.state.wait_stop_or_close() => {
                        return Err(map_stop_result(stop));
                    }
                    res = self.writer.enqueue(frame) => {
                        res?;
                        lease.commit();
                    }
                }
                self.bytes_sent.fetch_add(grant_u64, Ordering::Relaxed);
            }
            Ok(())
        })
    }

    fn set_priority(&mut self, priority: Priority) -> Result<()> {
        self.priority = priority.urgency();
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
            if let Some(err) = self.state.conn_closed_err() {
                self.reset = true;
                self.mark_closed();
                self.table.remove_send(self.stream_id);
                return Err(err);
            }
            if self.state.stop_code().is_some() {
                self.finished = true;
                self.table.remove_send(self.stream_id);
                self.mark_closed();
                return Ok(());
            }
            let fin = Frame::empty(FrameKind::Fin, self.priority, self.stream_id);
            let res = self.writer.enqueue(fin).await;
            if res.is_ok() {
                self.finished = true;
            } else {
                self.reset = true;
            }
            self.table.remove_send(self.stream_id);
            self.mark_closed();
            res
        })
    }

    fn reset(&mut self, error_code: u32) -> Result<()> {
        if self.finished || self.reset {
            return Err(NexarError::Closed);
        }
        if !self
            .writer
            .try_enqueue(Frame::reset(self.stream_id, error_code))
        {
            if self.writer.is_closed() {
                self.reset = true;
                self.table.remove_send(self.stream_id);
                self.mark_closed();
                return Err(NexarError::Closed);
            }
            return Err(NexarError::Backpressure {
                limit: "mux_control_queue",
            });
        }
        self.reset = true;
        self.table.remove_send(self.stream_id);
        self.mark_closed();
        Ok(())
    }

    fn stopped<'a>(&'a mut self) -> BoxFuture<'a, Result<Option<u32>>> {
        Box::pin(async move {
            if self.finished || self.reset {
                return Ok(self.state.stop_code());
            }
            match self.state.wait_stop_or_close().await {
                Ok(code) => Ok(Some(code)),
                Err(err) => Err(err),
            }
        })
    }
}

impl Drop for MuxSendStream {
    fn drop(&mut self) {
        if !self.finished && !self.reset {
            let _ = self.writer.try_enqueue(Frame::reset(self.stream_id, 0));
        }
        self.table.remove_send(self.stream_id);
        self.mark_closed();
    }
}

/// Inbound multiplexed stream implementing [`RecvStream`].
pub struct MuxRecvStream {
    stream_id: u32,
    state: Arc<RecvStreamState>,
    writer: PriorityWriter,
    table: Arc<StreamTable>,
    bytes_recv: Arc<AtomicU64>,
    streams_closed: Arc<AtomicU64>,
    pending: Bytes,
    unacked_bytes: u64,
    window_threshold: u64,
    closed_counted: bool,
    eof: bool,
    stopped: bool,
    terminated: bool,
    _slot: Option<Arc<StreamSlotGuard>>,
}

impl MuxRecvStream {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        stream_id: u32,
        initial_window: u64,
        state: Arc<RecvStreamState>,
        writer: PriorityWriter,
        table: Arc<StreamTable>,
        bytes_recv: Arc<AtomicU64>,
        streams_closed: Arc<AtomicU64>,
        slot: Option<Arc<StreamSlotGuard>>,
    ) -> Self {
        Self {
            stream_id,
            state,
            writer,
            table,
            bytes_recv,
            streams_closed,
            pending: Bytes::new(),
            unacked_bytes: 0,
            window_threshold: (initial_window / 2).max(1),
            closed_counted: false,
            eof: false,
            stopped: false,
            terminated: false,
            _slot: slot,
        }
    }

    fn mark_closed(&mut self) {
        if !self.closed_counted {
            self.closed_counted = true;
            self.streams_closed.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn release_pending(&mut self) {
        if !self.pending.is_empty() {
            let dropped = self.pending.len();
            self.pending = Bytes::new();
            self.state.release_consumed(dropped);
        }
    }

    fn account_and_replenish(&mut self, delivered: usize) {
        let len = u64::try_from(delivered).unwrap_or(u64::MAX);
        self.state.release_consumed(delivered);
        self.bytes_recv.fetch_add(len, Ordering::Relaxed);
        self.unacked_bytes = self.unacked_bytes.saturating_add(len);
        while self.unacked_bytes >= self.window_threshold {
            let step_u64 = self.unacked_bytes.min(u64::from(u32::MAX));
            let delta = u32::try_from(step_u64).unwrap_or(u32::MAX);
            if delta == 0 {
                break;
            }
            self.state.add_window(u64::from(delta));
            self.writer
                .schedule_stream_window_update(self.stream_id, delta);
            self.unacked_bytes = self.unacked_bytes.saturating_sub(u64::from(delta));
        }
    }

    fn take_from_pending(&mut self, max_len: usize) -> Option<Bytes> {
        if self.pending.is_empty() {
            return None;
        }
        let take = self.pending.len().min(max_len);
        let out = self.pending.split_to(take);
        self.account_and_replenish(out.len());
        Some(out)
    }
}

impl RecvStream for MuxRecvStream {
    fn read_chunk<'a>(&'a mut self, max_len: usize) -> BoxFuture<'a, Result<Option<Bytes>>> {
        Box::pin(async move {
            if max_len == 0 {
                return Ok(Some(Bytes::new()));
            }
            if self.stopped {
                return Err(NexarError::Closed);
            }
            if self.eof {
                return Ok(None);
            }
            if let Some(err) = self.state.reset_err() {
                self.terminated = true;
                self.release_pending();
                self.writer.remove_stream_window(self.stream_id);
                self.mark_closed();
                return Err(err);
            }
            if let Some(part) = self.take_from_pending(max_len) {
                return Ok(Some(part));
            }
            loop {
                match self.state.next_event().await {
                    RecvEvent::Chunk(chunk) if chunk.is_empty() => continue,
                    RecvEvent::Chunk(mut chunk) => {
                        if chunk.len() > max_len {
                            let head = chunk.split_to(max_len);
                            self.pending = chunk;
                            self.account_and_replenish(head.len());
                            return Ok(Some(head));
                        }
                        self.account_and_replenish(chunk.len());
                        return Ok(Some(chunk));
                    }
                    RecvEvent::Eof => {
                        self.eof = true;
                        self.table.remove_recv(self.stream_id);
                        self.writer.remove_stream_window(self.stream_id);
                        self.mark_closed();
                        return Ok(None);
                    }
                    RecvEvent::Reset(code) => {
                        self.terminated = true;
                        self.table.remove_recv(self.stream_id);
                        self.writer.remove_stream_window(self.stream_id);
                        self.mark_closed();
                        return Err(NexarError::PeerDisconnected {
                            reason: format!("stream reset by peer with code {code}"),
                        });
                    }
                    RecvEvent::Stopped => {
                        self.stopped = true;
                        self.table.remove_recv(self.stream_id);
                        self.writer.remove_stream_window(self.stream_id);
                        self.mark_closed();
                        return Err(NexarError::Closed);
                    }
                    RecvEvent::ConnClosed(reason) => {
                        self.terminated = true;
                        self.table.remove_recv(self.stream_id);
                        self.writer.remove_stream_window(self.stream_id);
                        self.mark_closed();
                        return Err(NexarError::PeerDisconnected { reason });
                    }
                }
            }
        })
    }

    fn stop(&mut self, error_code: u32) -> Result<()> {
        if self.eof || self.stopped {
            return Ok(());
        }
        if !self
            .writer
            .try_enqueue(Frame::stop_sending(self.stream_id, error_code))
        {
            if self.writer.is_closed() {
                self.stopped = true;
                self.release_pending();
                let _ = self.state.mark_stopped_and_drain();
                self.table.remove_recv(self.stream_id);
                self.writer.remove_stream_window(self.stream_id);
                self.mark_closed();
                return Err(NexarError::Closed);
            }
            return Err(NexarError::Backpressure {
                limit: "mux_control_queue",
            });
        }
        self.stopped = true;
        self.release_pending();
        let _ = self.state.mark_stopped_and_drain();
        self.table.remove_recv(self.stream_id);
        self.writer.remove_stream_window(self.stream_id);
        self.mark_closed();
        Ok(())
    }
}

impl Drop for MuxRecvStream {
    fn drop(&mut self) {
        self.release_pending();
        if !self.eof && !self.stopped && !self.terminated {
            let was_eof = self.state.mark_stopped_and_drain();
            if !was_eof {
                let _ = self
                    .writer
                    .try_enqueue(Frame::stop_sending(self.stream_id, 0));
            }
        }
        self.writer.remove_stream_window(self.stream_id);
        self.table.remove_recv(self.stream_id);
        self.mark_closed();
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn window_lease_guard_refunds_both_credits_on_drop() {
        let stream = SendStreamState::new(100);
        let conn = ConnSendWindow::new(200);
        {
            let s = stream.wait_for_window(60).await.unwrap();
            let mut lease = WindowLeaseGuard::new(&stream, &conn, s as u64);
            let c = conn.wait_for_window(s).await.unwrap();
            lease.conn_credit = c as u64;
            assert_eq!(stream.available(), 40);
            assert_eq!(conn.available(), 140);
            // Drop without commit must refund both windows cleanly.
        }
        assert_eq!(stream.available(), 100);
        assert_eq!(conn.available(), 200);
    }
}
