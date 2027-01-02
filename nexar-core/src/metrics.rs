//! Lock-free metrics traits, no-op sink, and atomic counters.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::priority::TrafficClass;

/// Observer trait for recording Nexar transport and session telemetry.
pub trait MetricsSink: Send + Sync {
    /// Records a completed handshake (succeeded or failed).
    fn record_handshake(&self, ok: bool);

    /// Adjusts the active session gauge by `delta`.
    fn add_active_sessions(&self, delta: i64);

    /// Sets the active session gauge directly.
    fn set_active_sessions(&self, count: u64);

    /// Records bytes sent for a specific [`TrafficClass`].
    fn record_bytes_sent(&self, class: TrafficClass, bytes: u64);

    /// Records bytes received for a specific [`TrafficClass`].
    fn record_bytes_recv(&self, class: TrafficClass, bytes: u64);

    /// Records encoded frames sent.
    fn record_frames_sent(&self, count: u64);

    /// Records decoded frames received.
    fn record_frames_recv(&self, count: u64);

    /// Records a newly opened stream.
    fn record_stream_opened(&self);

    /// Records a closed stream.
    fn record_stream_closed(&self);

    /// Records a backpressure wait event.
    fn record_backpressure_wait(&self);

    /// Records a frame rejected due to size or protocol limits.
    fn record_frame_rejection(&self);

    /// Records a reconnect attempt.
    fn record_reconnect(&self);

    /// Records an authentication or identity error.
    fn record_auth_error(&self);

    /// Records a peer revocation event.
    fn record_revocation(&self);
}

/// Zero-sized metrics sink that discards all events.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopMetrics;

impl MetricsSink for NoopMetrics {
    fn record_handshake(&self, _ok: bool) {}
    fn add_active_sessions(&self, _delta: i64) {}
    fn set_active_sessions(&self, _count: u64) {}
    fn record_bytes_sent(&self, _class: TrafficClass, _bytes: u64) {}
    fn record_bytes_recv(&self, _class: TrafficClass, _bytes: u64) {}
    fn record_frames_sent(&self, _count: u64) {}
    fn record_frames_recv(&self, _count: u64) {}
    fn record_stream_opened(&self) {}
    fn record_stream_closed(&self) {}
    fn record_backpressure_wait(&self) {}
    fn record_frame_rejection(&self) {}
    fn record_reconnect(&self) {}
    fn record_auth_error(&self) {}
    fn record_revocation(&self) {}
}

/// Point-in-time snapshot copied from [`AtomicMetrics`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MetricsSnapshot {
    /// Total successful handshakes.
    pub handshakes_ok: u64,
    /// Total failed handshakes.
    pub handshakes_failed: u64,
    /// Current active sessions gauge.
    pub active_sessions: u64,
    /// Total bytes sent per [`TrafficClass`] (`Control`, `Data`, `Bulk`, `Telemetry`).
    pub bytes_sent: [u64; TrafficClass::COUNT],
    /// Total bytes received per [`TrafficClass`] (`Control`, `Data`, `Bulk`, `Telemetry`).
    pub bytes_recv: [u64; TrafficClass::COUNT],
    /// Total frames sent.
    pub frames_sent: u64,
    /// Total frames received.
    pub frames_recv: u64,
    /// Total streams opened.
    pub streams_opened: u64,
    /// Total streams closed.
    pub streams_closed: u64,
    /// Total backpressure wait events.
    pub backpressure_waits: u64,
    /// Total rejected frames.
    pub frame_rejections: u64,
    /// Total reconnect attempts.
    pub reconnects: u64,
    /// Total authentication errors.
    pub auth_errors: u64,
    /// Total peer revocations observed.
    pub revocations: u64,
}

/// Lock-free atomic metrics recorder using relaxed ordering.
#[derive(Debug, Default)]
pub struct AtomicMetrics {
    handshakes_ok: AtomicU64,
    handshakes_failed: AtomicU64,
    active_sessions: AtomicU64,
    bytes_sent: [AtomicU64; TrafficClass::COUNT],
    bytes_recv: [AtomicU64; TrafficClass::COUNT],
    frames_sent: AtomicU64,
    frames_recv: AtomicU64,
    streams_opened: AtomicU64,
    streams_closed: AtomicU64,
    backpressure_waits: AtomicU64,
    frame_rejections: AtomicU64,
    reconnects: AtomicU64,
    auth_errors: AtomicU64,
    revocations: AtomicU64,
}

impl AtomicMetrics {
    /// Creates a new zero-initialized [`AtomicMetrics`] instance.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            handshakes_ok: AtomicU64::new(0),
            handshakes_failed: AtomicU64::new(0),
            active_sessions: AtomicU64::new(0),
            bytes_sent: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            bytes_recv: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            frames_sent: AtomicU64::new(0),
            frames_recv: AtomicU64::new(0),
            streams_opened: AtomicU64::new(0),
            streams_closed: AtomicU64::new(0),
            backpressure_waits: AtomicU64::new(0),
            frame_rejections: AtomicU64::new(0),
            reconnects: AtomicU64::new(0),
            auth_errors: AtomicU64::new(0),
            revocations: AtomicU64::new(0),
        }
    }

    /// Reads all counters into a [`MetricsSnapshot`].
    ///
    /// Each field is loaded independently with `Ordering::Relaxed`, so
    /// cross-field totals are approximate under concurrent mutation.
    #[must_use]
    pub fn snapshot(&self) -> MetricsSnapshot {
        let mut bytes_sent = [0u64; TrafficClass::COUNT];
        let mut bytes_recv = [0u64; TrafficClass::COUNT];
        for (dst, src) in bytes_sent.iter_mut().zip(self.bytes_sent.iter()) {
            *dst = src.load(Ordering::Relaxed);
        }
        for (dst, src) in bytes_recv.iter_mut().zip(self.bytes_recv.iter()) {
            *dst = src.load(Ordering::Relaxed);
        }
        MetricsSnapshot {
            handshakes_ok: self.handshakes_ok.load(Ordering::Relaxed),
            handshakes_failed: self.handshakes_failed.load(Ordering::Relaxed),
            active_sessions: self.active_sessions.load(Ordering::Relaxed),
            bytes_sent,
            bytes_recv,
            frames_sent: self.frames_sent.load(Ordering::Relaxed),
            frames_recv: self.frames_recv.load(Ordering::Relaxed),
            streams_opened: self.streams_opened.load(Ordering::Relaxed),
            streams_closed: self.streams_closed.load(Ordering::Relaxed),
            backpressure_waits: self.backpressure_waits.load(Ordering::Relaxed),
            frame_rejections: self.frame_rejections.load(Ordering::Relaxed),
            reconnects: self.reconnects.load(Ordering::Relaxed),
            auth_errors: self.auth_errors.load(Ordering::Relaxed),
            revocations: self.revocations.load(Ordering::Relaxed),
        }
    }

    /// Resets all counters and gauges to zero.
    pub fn reset(&self) {
        self.handshakes_ok.store(0, Ordering::Relaxed);
        self.handshakes_failed.store(0, Ordering::Relaxed);
        self.active_sessions.store(0, Ordering::Relaxed);
        for counter in &self.bytes_sent {
            counter.store(0, Ordering::Relaxed);
        }
        for counter in &self.bytes_recv {
            counter.store(0, Ordering::Relaxed);
        }
        self.frames_sent.store(0, Ordering::Relaxed);
        self.frames_recv.store(0, Ordering::Relaxed);
        self.streams_opened.store(0, Ordering::Relaxed);
        self.streams_closed.store(0, Ordering::Relaxed);
        self.backpressure_waits.store(0, Ordering::Relaxed);
        self.frame_rejections.store(0, Ordering::Relaxed);
        self.reconnects.store(0, Ordering::Relaxed);
        self.auth_errors.store(0, Ordering::Relaxed);
        self.revocations.store(0, Ordering::Relaxed);
    }
}

impl MetricsSink for AtomicMetrics {
    fn record_handshake(&self, ok: bool) {
        let counter = if ok {
            &self.handshakes_ok
        } else {
            &self.handshakes_failed
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    fn add_active_sessions(&self, delta: i64) {
        if delta >= 0 {
            self.active_sessions
                .fetch_add(delta.unsigned_abs(), Ordering::Relaxed);
        } else {
            let sub = delta.unsigned_abs();
            let mut cur = self.active_sessions.load(Ordering::Relaxed);
            loop {
                let next = cur.saturating_sub(sub);
                match self.active_sessions.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(observed) => cur = observed,
                }
            }
        }
    }

    fn set_active_sessions(&self, count: u64) {
        self.active_sessions.store(count, Ordering::Relaxed);
    }

    fn record_bytes_sent(&self, class: TrafficClass, bytes: u64) {
        if let Some(counter) = self.bytes_sent.get(class.as_index()) {
            counter.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    fn record_bytes_recv(&self, class: TrafficClass, bytes: u64) {
        if let Some(counter) = self.bytes_recv.get(class.as_index()) {
            counter.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    fn record_frames_sent(&self, count: u64) {
        self.frames_sent.fetch_add(count, Ordering::Relaxed);
    }

    fn record_frames_recv(&self, count: u64) {
        self.frames_recv.fetch_add(count, Ordering::Relaxed);
    }

    fn record_stream_opened(&self) {
        self.streams_opened.fetch_add(1, Ordering::Relaxed);
    }

    fn record_stream_closed(&self) {
        self.streams_closed.fetch_add(1, Ordering::Relaxed);
    }

    fn record_backpressure_wait(&self) {
        self.backpressure_waits.fetch_add(1, Ordering::Relaxed);
    }

    fn record_frame_rejection(&self) {
        self.frame_rejections.fetch_add(1, Ordering::Relaxed);
    }

    fn record_reconnect(&self) {
        self.reconnects.fetch_add(1, Ordering::Relaxed);
    }

    fn record_auth_error(&self) {
        self.auth_errors.fetch_add(1, Ordering::Relaxed);
    }

    fn record_revocation(&self) {
        self.revocations.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn atomic_metrics_records_snapshots_and_resets() {
        let m = AtomicMetrics::new();
        m.record_handshake(true);
        m.record_handshake(false);
        m.add_active_sessions(3);
        m.add_active_sessions(-1);
        m.record_bytes_sent(TrafficClass::Control, 128);
        m.record_bytes_recv(TrafficClass::Bulk, 4096);
        m.record_frames_sent(4);
        m.record_frames_recv(2);
        m.record_stream_opened();
        m.record_stream_closed();
        m.record_backpressure_wait();
        m.record_frame_rejection();
        m.record_reconnect();
        m.record_auth_error();
        m.record_revocation();

        let snap = m.snapshot();
        assert_eq!(snap.handshakes_ok, 1);
        assert_eq!(snap.handshakes_failed, 1);
        assert_eq!(snap.active_sessions, 2);
        assert_eq!(snap.bytes_sent[TrafficClass::Control.as_index()], 128);
        assert_eq!(snap.bytes_recv[TrafficClass::Bulk.as_index()], 4096);
        assert_eq!(snap.frames_sent, 4);
        assert_eq!(snap.frames_recv, 2);
        assert_eq!(snap.streams_opened, 1);
        assert_eq!(snap.streams_closed, 1);
        assert_eq!(snap.backpressure_waits, 1);
        assert_eq!(snap.frame_rejections, 1);
        assert_eq!(snap.reconnects, 1);
        assert_eq!(snap.auth_errors, 1);
        assert_eq!(snap.revocations, 1);

        // Saturating subtraction never underflows below zero.
        m.add_active_sessions(-100);
        assert_eq!(m.snapshot().active_sessions, 0);

        m.reset();
        assert_eq!(m.snapshot(), MetricsSnapshot::default());
    }

    #[test]
    fn noop_metrics_accepts_all_calls() {
        let sink = NoopMetrics;
        sink.record_handshake(true);
        sink.add_active_sessions(1);
        sink.set_active_sessions(0);
        sink.record_bytes_sent(TrafficClass::Data, 10);
        sink.record_bytes_recv(TrafficClass::Telemetry, 20);
        sink.record_frames_sent(1);
        sink.record_frames_recv(1);
        sink.record_stream_opened();
        sink.record_stream_closed();
        sink.record_backpressure_wait();
        sink.record_frame_rejection();
        sink.record_reconnect();
        sink.record_auth_error();
        sink.record_revocation();
    }
}
