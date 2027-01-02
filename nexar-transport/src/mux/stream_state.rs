//! Shared per-stream synchronization state and active stream map for the multiplexer.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;
use nexar_core::{NexarError, Result};
use tokio::sync::Notify;

use crate::mux::flow::ConnRecvTracker;
use crate::mux::scheduler::PriorityWriter;

struct SendInner {
    window: u64,
    stop_code: Option<u32>,
    conn_closed: Option<String>,
}

/// Shared synchronization state between a [`super::MuxSendStream`] and the connection reader task.
pub(crate) struct SendStreamState {
    inner: Mutex<SendInner>,
    notify: Notify,
}

impl SendStreamState {
    pub(crate) fn new(initial_window: u64) -> Self {
        Self {
            inner: Mutex::new(SendInner {
                window: initial_window.min(u64::from(u32::MAX)),
                stop_code: None,
                conn_closed: None,
            }),
            notify: Notify::new(),
        }
    }

    pub(crate) fn add_window(&self, delta: u64) -> Result<()> {
        {
            let mut st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            let Some(next) = st.window.checked_add(delta) else {
                return Err(NexarError::DecodeFailed(
                    "stream send window overflow".into(),
                ));
            };
            if next > u64::from(u32::MAX) {
                return Err(NexarError::DecodeFailed(format!(
                    "stream send window {next} exceeds max {}",
                    u32::MAX
                )));
            }
            st.window = next;
        }
        self.notify.notify_waiters();
        Ok(())
    }

    pub(crate) fn refund_window(&self, amount: u64) {
        if amount == 0 {
            return;
        }
        {
            let mut st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            st.window = st.window.saturating_add(amount).min(u64::from(u32::MAX));
        }
        self.notify.notify_waiters();
    }

    pub(crate) fn set_stopped(&self, code: u32) {
        {
            let mut st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if st.stop_code.is_none() {
                st.stop_code = Some(code);
            }
        }
        self.notify.notify_waiters();
    }

    pub(crate) fn set_conn_closed(&self, reason: &str) {
        {
            let mut st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if st.conn_closed.is_none() {
                st.conn_closed = Some(reason.to_string());
            }
        }
        self.notify.notify_waiters();
    }

    pub(crate) fn stop_code(&self) -> Option<u32> {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .stop_code
    }

    pub(crate) fn conn_closed_err(&self) -> Option<NexarError> {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .conn_closed
            .as_ref()
            .map(|reason| NexarError::PeerDisconnected {
                reason: reason.clone(),
            })
    }

    pub(crate) fn stop_or_closed_err(&self) -> Option<NexarError> {
        let st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(code) = st.stop_code {
            return Some(NexarError::PeerDisconnected {
                reason: format!("stream stopped by peer with code {code}"),
            });
        }
        st.conn_closed
            .as_ref()
            .map(|reason| NexarError::PeerDisconnected {
                reason: reason.clone(),
            })
    }

    pub(crate) async fn wait_for_window(&self, requested: usize) -> Result<usize> {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let mut st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(code) = st.stop_code {
                    return Err(NexarError::PeerDisconnected {
                        reason: format!("stream stopped by peer with code {code}"),
                    });
                }
                if let Some(reason) = &st.conn_closed {
                    return Err(NexarError::PeerDisconnected {
                        reason: reason.clone(),
                    });
                }
                if st.window > 0 {
                    let req = u64::try_from(requested).unwrap_or(u64::MAX);
                    let grant_u64 = st.window.min(req);
                    let grant = usize::try_from(grant_u64).unwrap_or(requested);
                    st.window = st.window.saturating_sub(grant_u64);
                    return Ok(grant);
                }
            }
            notified.await;
        }
    }

    pub(crate) async fn wait_stop_or_close(&self) -> std::result::Result<u32, NexarError> {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(code) = st.stop_code {
                    return Ok(code);
                }
                if let Some(reason) = &st.conn_closed {
                    return Err(NexarError::PeerDisconnected {
                        reason: reason.clone(),
                    });
                }
            }
            notified.await;
        }
    }

    #[cfg(test)]
    pub(crate) fn available(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .window
    }
}

pub(crate) enum RecvEvent {
    Chunk(Bytes),
    Eof,
    Reset(u32),
    Stopped,
    ConnClosed(String),
}

struct RecvInner {
    queue: VecDeque<Bytes>,
    eof: bool,
    reset_code: Option<u32>,
    stopped: bool,
    conn_closed: Option<String>,
    window_remaining: u64,
}

/// Shared synchronization state between a [`super::MuxRecvStream`] and the connection reader task.
pub(crate) struct RecvStreamState {
    inner: Mutex<RecvInner>,
    notify: Notify,
    conn_recv: Arc<ConnRecvTracker>,
    writer: PriorityWriter,
}

impl RecvStreamState {
    pub(crate) fn new(
        initial_window: u64,
        conn_recv: Arc<ConnRecvTracker>,
        writer: PriorityWriter,
    ) -> Self {
        Self {
            inner: Mutex::new(RecvInner {
                queue: VecDeque::new(),
                eof: false,
                reset_code: None,
                stopped: false,
                conn_closed: None,
                window_remaining: initial_window.min(u64::from(u32::MAX)),
            }),
            notify: Notify::new(),
            conn_recv,
            writer,
        }
    }

    pub(crate) fn push_data(&self, payload: Bytes) -> Result<()> {
        let len = u64::try_from(payload.len()).unwrap_or(u64::MAX);
        let notify = {
            let mut st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if st.eof || st.reset_code.is_some() {
                return Err(NexarError::DecodeFailed(
                    "received Data frame after stream end or reset".into(),
                ));
            }
            if st.stopped || len == 0 {
                return Ok(());
            }
            if len > st.window_remaining {
                return Err(NexarError::ResourceLimitExceeded {
                    limit: "stream_recv_window",
                    max: st.window_remaining,
                    actual: len,
                });
            }
            self.conn_recv.try_reserve(len)?;
            st.window_remaining = st.window_remaining.saturating_sub(len);
            st.queue.push_back(payload);
            true
        };
        if notify {
            self.notify.notify_waiters();
        }
        Ok(())
    }

    pub(crate) fn set_eof(&self) {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .eof = true;
        self.notify.notify_waiters();
    }

    pub(crate) fn set_reset(&self, code: u32) {
        let dropped = {
            let mut st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if st.reset_code.is_none() {
                st.reset_code = Some(code);
            }
            drain_queue_bytes(&mut st.queue)
        };
        self.conn_recv.release_and_replenish(dropped, &self.writer);
        self.notify.notify_waiters();
    }

    pub(crate) fn set_conn_closed(&self, reason: &str) {
        {
            let mut st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if st.conn_closed.is_none() {
                st.conn_closed = Some(reason.to_string());
            }
        }
        self.notify.notify_waiters();
    }

    pub(crate) fn add_window(&self, delta: u64) {
        let mut st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        st.window_remaining = st.window_remaining.saturating_add(delta);
    }

    pub(crate) fn mark_stopped_and_drain(&self) -> bool {
        let (was_eof, dropped) = {
            let mut st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            let was_eof = st.eof;
            st.stopped = true;
            (was_eof, drain_queue_bytes(&mut st.queue))
        };
        self.conn_recv.release_and_replenish(dropped, &self.writer);
        self.notify.notify_waiters();
        was_eof
    }

    pub(crate) fn release_consumed(&self, bytes: usize) {
        let len = u64::try_from(bytes).unwrap_or(u64::MAX);
        self.conn_recv.release_and_replenish(len, &self.writer);
    }

    pub(crate) fn reset_err(&self) -> Option<NexarError> {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .reset_code
            .map(|code| NexarError::PeerDisconnected {
                reason: format!("stream reset by peer with code {code}"),
            })
    }

    pub(crate) async fn next_event(&self) -> RecvEvent {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let event = {
                let mut st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
                if st.stopped {
                    Some(RecvEvent::Stopped)
                } else if let Some(code) = st.reset_code {
                    Some(RecvEvent::Reset(code))
                } else if let Some(chunk) = st.queue.pop_front() {
                    Some(RecvEvent::Chunk(chunk))
                } else if st.eof {
                    Some(RecvEvent::Eof)
                } else {
                    st.conn_closed
                        .as_ref()
                        .map(|reason| RecvEvent::ConnClosed(reason.clone()))
                }
            };
            if let Some(ev) = event {
                return ev;
            }
            notified.await;
        }
    }
}

fn drain_queue_bytes(queue: &mut VecDeque<Bytes>) -> u64 {
    let mut dropped = 0u64;
    while let Some(buf) = queue.pop_front() {
        dropped = dropped.saturating_add(u64::try_from(buf.len()).unwrap_or(u64::MAX));
    }
    dropped
}

/// Active stream state maps shared by the connection handle, streams, and reader task.
pub(crate) struct StreamTable {
    send: Mutex<HashMap<u32, Arc<SendStreamState>>>,
    recv: Mutex<HashMap<u32, Arc<RecvStreamState>>>,
}

impl StreamTable {
    pub(crate) fn new() -> Self {
        Self {
            send: Mutex::new(HashMap::new()),
            recv: Mutex::new(HashMap::new()),
        }
    }

    pub(crate) fn insert_send(&self, id: u32, state: Arc<SendStreamState>) -> bool {
        let mut map = self.send.lock().unwrap_or_else(PoisonError::into_inner);
        !map.contains_key(&id) && map.insert(id, state).is_none()
    }

    pub(crate) fn get_send(&self, id: u32) -> Option<Arc<SendStreamState>> {
        self.send
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&id)
            .cloned()
    }

    pub(crate) fn remove_send(&self, id: u32) -> Option<Arc<SendStreamState>> {
        self.send
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&id)
    }

    pub(crate) fn insert_recv(&self, id: u32, state: Arc<RecvStreamState>) -> bool {
        let mut map = self.recv.lock().unwrap_or_else(PoisonError::into_inner);
        !map.contains_key(&id) && map.insert(id, state).is_none()
    }

    pub(crate) fn get_recv(&self, id: u32) -> Option<Arc<RecvStreamState>> {
        self.recv
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&id)
            .cloned()
    }

    pub(crate) fn remove_recv(&self, id: u32) -> Option<Arc<RecvStreamState>> {
        self.recv
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&id)
    }

    pub(crate) fn close_all(&self, reason: &str) {
        let sends: Vec<_> = self
            .send
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drain()
            .map(|(_, s)| s)
            .collect();
        let recvs: Vec<_> = self
            .recv
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drain()
            .map(|(_, r)| r)
            .collect();
        for s in sends {
            s.set_conn_closed(reason);
        }
        for r in recvs {
            r.set_conn_closed(reason);
        }
    }
}
