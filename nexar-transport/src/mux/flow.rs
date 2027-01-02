//! Connection-level flow-control windows and RAII slot guards for the stream multiplexer.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use nexar_core::{NexarError, Result};
use tokio::sync::Notify;

use crate::mux::scheduler::PriorityWriter;

/// Maximum allowed connection-level send window (`u64::MAX / 2`) to catch malicious inflation.
pub(crate) const MAX_CONN_WINDOW: u64 = u64::MAX / 2;

/// RAII guard decrementing an active peer-initiated stream counter once all halves drop.
pub(crate) struct StreamSlotGuard {
    counter: Arc<AtomicU32>,
}

impl StreamSlotGuard {
    pub(crate) fn new(counter: Arc<AtomicU32>) -> Self {
        Self { counter }
    }
}

impl Drop for StreamSlotGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

struct ConnSendInner {
    window: u64,
    conn_closed: Option<String>,
}

/// Shared connection-level outbound flow-control credit pool.
pub(crate) struct ConnSendWindow {
    inner: Mutex<ConnSendInner>,
    notify: Notify,
}

impl ConnSendWindow {
    pub(crate) fn new(initial_window: u64) -> Self {
        Self {
            inner: Mutex::new(ConnSendInner {
                window: initial_window.min(MAX_CONN_WINDOW),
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
                    "connection send window overflow".into(),
                ));
            };
            if next > MAX_CONN_WINDOW {
                return Err(NexarError::DecodeFailed(format!(
                    "connection send window {next} exceeds max {MAX_CONN_WINDOW}"
                )));
            }
            st.window = next;
        }
        self.notify.notify_waiters();
        Ok(())
    }

    pub(crate) fn refund(&self, amount: u64) {
        if amount == 0 {
            return;
        }
        {
            let mut st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            st.window = st.window.saturating_add(amount).min(MAX_CONN_WINDOW);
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

    pub(crate) async fn wait_for_window(&self, requested: usize) -> Result<usize> {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let mut st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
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

    #[cfg(test)]
    pub(crate) fn available(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .window
    }
}

/// Shared connection-level inbound flow-control tracker emitting coalesced `ConnWindowUpdate`s.
pub(crate) struct ConnRecvTracker {
    buffered_bytes: AtomicU64,
    window_remaining: AtomicU64,
    unacked_bytes: AtomicU64,
    conn_recv_window: u64,
    threshold: u64,
}

impl ConnRecvTracker {
    pub(crate) fn new(conn_recv_window: u64) -> Self {
        let win = conn_recv_window.clamp(1, MAX_CONN_WINDOW);
        Self {
            buffered_bytes: AtomicU64::new(0),
            window_remaining: AtomicU64::new(win),
            unacked_bytes: AtomicU64::new(0),
            conn_recv_window: win,
            threshold: (win / 2).max(1),
        }
    }

    pub(crate) fn try_reserve(&self, len: u64) -> Result<()> {
        let mut cur = self.window_remaining.load(Ordering::Acquire);
        loop {
            if len > cur {
                return Err(NexarError::ResourceLimitExceeded {
                    limit: "conn_recv_window",
                    max: cur,
                    actual: len,
                });
            }
            match self.window_remaining.compare_exchange_weak(
                cur,
                cur.saturating_sub(len),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        let prev = self.buffered_bytes.fetch_add(len, Ordering::AcqRel);
        let next = prev.saturating_add(len);
        if next > self.conn_recv_window {
            self.buffered_bytes.fetch_sub(len, Ordering::AcqRel);
            self.window_remaining.fetch_add(len, Ordering::AcqRel);
            return Err(NexarError::ResourceLimitExceeded {
                limit: "conn_recv_window",
                max: self.conn_recv_window,
                actual: next,
            });
        }
        Ok(())
    }

    pub(crate) fn release_and_replenish(&self, bytes: u64, writer: &PriorityWriter) {
        if bytes == 0 {
            return;
        }
        self.buffered_bytes.fetch_sub(bytes, Ordering::AcqRel);
        self.unacked_bytes.fetch_add(bytes, Ordering::AcqRel);
        loop {
            let unacked = self.unacked_bytes.load(Ordering::Acquire);
            if unacked < self.threshold {
                break;
            }
            let step = unacked.min(u64::from(u32::MAX));
            if self
                .unacked_bytes
                .compare_exchange_weak(
                    unacked,
                    unacked.saturating_sub(step),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                self.window_remaining.fetch_add(step, Ordering::AcqRel);
                let delta = u32::try_from(step).unwrap_or(u32::MAX);
                writer.schedule_conn_window_update(delta);
            }
        }
    }
}

/// Bounded replay-protection tracker for peer-initiated stream IDs.
///
/// Allows out-of-order fresh IDs arising from concurrent allocation and priority scheduling
/// while rejecting reused IDs and unbounded sequence gaps.
pub(crate) struct StreamIdTracker {
    watermark: u32,
    seen_above: BTreeSet<u32>,
    max_gap: u32,
}

impl StreamIdTracker {
    pub(crate) fn new(max_streams: u32) -> Self {
        Self {
            watermark: 0,
            seen_above: BTreeSet::new(),
            max_gap: max_streams.saturating_mul(4).max(1024),
        }
    }

    pub(crate) fn accept(&mut self, id: u32, kind: &str) -> Result<()> {
        let seq = id >> 2;
        if seq < self.watermark {
            return Err(NexarError::DecodeFailed(format!(
                "reused peer {kind} stream id {id} (watermark seq {})",
                self.watermark
            )));
        }
        if seq.saturating_sub(self.watermark) > self.max_gap {
            return Err(NexarError::DecodeFailed(format!(
                "peer {kind} stream id {id} exceeds max gap {} from watermark seq {}",
                self.max_gap, self.watermark
            )));
        }
        if seq == self.watermark {
            self.watermark = self.watermark.saturating_add(1);
            while self.seen_above.remove(&self.watermark) {
                self.watermark = self.watermark.saturating_add(1);
            }
            return Ok(());
        }
        if !self.seen_above.insert(seq) {
            return Err(NexarError::DecodeFailed(format!(
                "duplicate peer {kind} stream id {id}"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn accepts_out_of_order_fresh_ids_and_drains_watermark() {
        let mut tracker = StreamIdTracker::new(64);
        assert!(tracker.accept(8, "OpenBi").is_ok()); // seq 2
        assert!(tracker.accept(4, "OpenBi").is_ok()); // seq 1
        assert_eq!(tracker.watermark, 0);
        assert_eq!(tracker.seen_above.len(), 2);

        // seq 0 closes the gap and drains seq 1 and seq 2.
        assert!(tracker.accept(0, "OpenBi").is_ok());
        assert_eq!(tracker.watermark, 3);
        assert!(tracker.seen_above.is_empty());
    }

    #[test]
    fn rejects_reused_ids_below_watermark_and_in_seen_above() {
        let mut tracker = StreamIdTracker::new(64);
        assert!(tracker.accept(8, "OpenUni").is_ok()); // seq 2
        assert!(matches!(
            tracker.accept(8, "OpenUni"),
            Err(NexarError::DecodeFailed(_))
        ));
        assert!(tracker.accept(0, "OpenUni").is_ok()); // seq 0 -> watermark 1
        assert!(matches!(
            tracker.accept(0, "OpenUni"),
            Err(NexarError::DecodeFailed(_))
        ));
        assert!(matches!(
            tracker.accept(8, "OpenUni"),
            Err(NexarError::DecodeFailed(_))
        ));
        assert!(tracker.accept(4, "OpenUni").is_ok()); // seq 1 -> watermark 3
        assert!(matches!(
            tracker.accept(4, "OpenUni"),
            Err(NexarError::DecodeFailed(_))
        ));
    }

    #[test]
    fn rejects_excessive_gap_above_max_gap() {
        let mut tracker = StreamIdTracker::new(64);
        let max_gap = 1024u32;
        assert!(tracker.accept(max_gap << 2, "OpenBi").is_ok());
        assert!(matches!(
            tracker.accept((max_gap + 1) << 2, "OpenBi"),
            Err(NexarError::DecodeFailed(_))
        ));
        assert!(tracker.accept(0, "OpenBi").is_ok()); // watermark advances to 1
        assert!(tracker.accept((max_gap + 1) << 2, "OpenBi").is_ok());
    }
}
