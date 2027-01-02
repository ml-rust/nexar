//! Strict-priority 8-level outbound frame scheduler with bounded frame cost and coalesced
//! control slots.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;
use nexar_core::{MAX_URGENCY, NexarError, Result};
use tokio::sync::Notify;

use crate::mux::frame::{FRAME_HEADER_LEN, Frame, FrameKind, MAX_MUX_PING_BYTES};

/// Number of RFC 9218 urgency queues (`0..=7`).
pub const NUM_PRIORITY_LEVELS: usize = 8;

/// Default maximum number of queued non-coalesced frames for data priorities (`2..=7`).
pub const DEFAULT_MAX_QUEUED_FRAMES: usize = 4096;

/// Extra queue headroom reserved for high-priority (`0..=1`) control frames so saturated bulk
/// traffic cannot block resets, stop-sending, or critical openings.
const CONTROL_RESERVE_BYTES: usize = 512 * 1024;
const CONTROL_RESERVE_FRAMES: usize = 1024;

fn frame_cost(frame: &Frame) -> usize {
    FRAME_HEADER_LEN.saturating_add(frame.payload.len())
}

struct SchedulerState {
    queues: [VecDeque<Frame>; NUM_PRIORITY_LEVELS],
    queued_bytes: usize,
    queued_frames: usize,
    pending_pong: Option<Bytes>,
    pending_conn_window: u64,
    pending_stream_windows: BTreeMap<u32, u64>,
    goaway: Option<Frame>,
}

impl SchedulerState {
    fn new() -> Self {
        Self {
            queues: std::array::from_fn(|_| VecDeque::new()),
            queued_bytes: 0,
            queued_frames: 0,
            pending_pong: None,
            pending_conn_window: 0,
            pending_stream_windows: BTreeMap::new(),
            goaway: None,
        }
    }

    fn has_pending_control(&self) -> bool {
        self.pending_pong.is_some()
            || self.pending_conn_window > 0
            || !self.pending_stream_windows.is_empty()
    }

    fn has_more(&self) -> bool {
        self.queued_frames > 0 || self.has_pending_control()
    }

    fn push(&mut self, frame: Frame) {
        let prio = usize::from(frame.header.priority.min(MAX_URGENCY));
        if let Some(queue) = self.queues.get_mut(prio) {
            self.queued_bytes = self.queued_bytes.saturating_add(frame_cost(&frame));
            self.queued_frames = self.queued_frames.saturating_add(1);
            queue.push_back(frame);
        }
    }

    fn pop_queue(&mut self, idx: usize) -> Option<Frame> {
        let frame = self.queues.get_mut(idx)?.pop_front()?;
        self.queued_bytes = self.queued_bytes.saturating_sub(frame_cost(&frame));
        self.queued_frames = self.queued_frames.saturating_sub(1);
        Some(frame)
    }

    fn pop_coalesced_control(&mut self) -> Option<Frame> {
        if let Some(payload) = self.pending_pong.take() {
            let frame = Frame::new(FrameKind::Pong, 1, 0, payload)
                .unwrap_or_else(|_| Frame::empty(FrameKind::Pong, 1, 0));
            return Some(frame);
        }
        if self.pending_conn_window > 0 {
            let step_u64 = self.pending_conn_window.min(u64::from(u32::MAX));
            let delta = u32::try_from(step_u64).unwrap_or(u32::MAX);
            self.pending_conn_window = self.pending_conn_window.saturating_sub(u64::from(delta));
            return Some(Frame::u32_payload(FrameKind::ConnWindowUpdate, 1, 0, delta));
        }
        if let Some(mut entry) = self.pending_stream_windows.first_entry() {
            let stream_id = *entry.key();
            let pending = *entry.get();
            let step_u64 = pending.min(u64::from(u32::MAX));
            let delta = u32::try_from(step_u64).unwrap_or(u32::MAX);
            let remaining = pending.saturating_sub(u64::from(delta));
            if remaining == 0 {
                entry.remove();
            } else {
                *entry.get_mut() = remaining;
            }
            return Some(Frame::u32_payload(
                FrameKind::WindowUpdate,
                1,
                stream_id,
                delta,
            ));
        }
        None
    }

    fn pop(&mut self) -> Option<(Frame, bool, bool)> {
        if let Some(frame) = self.pop_queue(0) {
            return Some((frame, self.has_more(), true));
        }
        if let Some(frame) = self.pop_coalesced_control() {
            return Some((frame, self.has_more(), false));
        }
        for idx in 1..NUM_PRIORITY_LEVELS {
            if let Some(frame) = self.pop_queue(idx) {
                return Some((frame, self.has_more(), true));
            }
        }
        None
    }
}

/// Thread-safe strict-priority frame queue shared by streams and the connection writer task.
///
/// Urgency `0` drains first, followed by guaranteed coalesced control slots (`Pong`,
/// `ConnWindowUpdate`, per-stream `WindowUpdate`) at urgency `1`, then FIFO queues `1..=7`.
#[derive(Clone)]
pub struct PriorityWriter {
    inner: Arc<PriorityWriterInner>,
}

struct PriorityWriterInner {
    state: Mutex<SchedulerState>,
    item_notify: Notify,
    space_notify: Notify,
    closed: AtomicBool,
    max_queued_bytes: usize,
    max_queued_frames: usize,
}

impl PriorityWriter {
    /// Creates a scheduler bounded by `max_queued_bytes` (header + payload cost) and
    /// [`DEFAULT_MAX_QUEUED_FRAMES`] for data priorities (`2..=7`), plus control headroom.
    #[must_use]
    pub fn new(max_queued_bytes: usize) -> Self {
        Self::with_frame_limit(max_queued_bytes, DEFAULT_MAX_QUEUED_FRAMES)
    }

    /// Creates a scheduler with explicit byte and frame count limits for data priorities.
    #[must_use]
    pub fn with_frame_limit(max_queued_bytes: usize, max_queued_frames: usize) -> Self {
        Self {
            inner: Arc::new(PriorityWriterInner {
                state: Mutex::new(SchedulerState::new()),
                item_notify: Notify::new(),
                space_notify: Notify::new(),
                closed: AtomicBool::new(false),
                max_queued_bytes: max_queued_bytes.max(FRAME_HEADER_LEN),
                max_queued_frames: max_queued_frames.max(1),
            }),
        }
    }

    /// Enqueues `frame`, asynchronously waiting for byte and frame-count headroom if saturated.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`] if the writer is closed before the frame is admitted.
    pub async fn enqueue(&self, frame: Frame) -> Result<()> {
        let cost = frame_cost(&frame);
        let priority = frame.header.priority;
        let mut pending = Some(frame);

        loop {
            if self.inner.closed.load(Ordering::Acquire) {
                return Err(NexarError::Closed);
            }
            let notified = self.inner.space_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let admitted = {
                let mut state = self
                    .inner
                    .state
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if self.inner.closed.load(Ordering::Acquire) {
                    return Err(NexarError::Closed);
                }
                let (byte_limit, frame_limit) = self.limits_for(priority);
                let fits = state.queued_frames == 0
                    || (state.queued_bytes.saturating_add(cost) <= byte_limit
                        && state.queued_frames < frame_limit);
                if fits {
                    if let Some(f) = pending.take() {
                        state.push(f);
                    }
                    true
                } else {
                    false
                }
            };

            if admitted {
                self.inner.item_notify.notify_one();
                return Ok(());
            }

            notified.await;
        }
    }

    /// Waits for byte and frame-count headroom at `priority`, then invokes `build` under the
    /// scheduler lock only when the frame is guaranteed to be admitted.
    ///
    /// Cancelling the returned future while awaiting headroom never invokes `build`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`] if the writer is closed before headroom is acquired, or
    /// propagates any error returned by `build`.
    pub async fn enqueue_with<F, T>(&self, priority: u8, payload_len: usize, build: F) -> Result<T>
    where
        F: FnOnce() -> Result<(Frame, T)>,
    {
        let cost = FRAME_HEADER_LEN.saturating_add(payload_len);
        let mut build = Some(build);

        loop {
            if self.inner.closed.load(Ordering::Acquire) {
                return Err(NexarError::Closed);
            }
            let notified = self.inner.space_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let admitted = {
                let mut state = self
                    .inner
                    .state
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if self.inner.closed.load(Ordering::Acquire) {
                    return Err(NexarError::Closed);
                }
                let (byte_limit, frame_limit) = self.limits_for(priority);
                let fits = state.queued_frames == 0
                    || (state.queued_bytes.saturating_add(cost) <= byte_limit
                        && state.queued_frames < frame_limit);
                if fits {
                    let Some(builder) = build.take() else {
                        return Err(NexarError::Closed);
                    };
                    let (frame, output) = builder()?;
                    state.push(frame);
                    Some(output)
                } else {
                    None
                }
            };

            if let Some(output) = admitted {
                self.inner.item_notify.notify_one();
                return Ok(output);
            }

            notified.await;
        }
    }

    /// Attempts to enqueue `frame` without blocking.
    ///
    /// Returns `false` if the writer is closed or the byte/frame limit is full.
    #[must_use]
    pub fn try_enqueue(&self, frame: Frame) -> bool {
        if self.inner.closed.load(Ordering::Acquire) {
            return false;
        }
        let cost = frame_cost(&frame);
        let (byte_limit, frame_limit) = self.limits_for(frame.header.priority);
        let admitted = {
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if self.inner.closed.load(Ordering::Acquire) {
                return false;
            }
            let fits = state.queued_frames == 0
                || (state.queued_bytes.saturating_add(cost) <= byte_limit
                    && state.queued_frames < frame_limit);
            if fits {
                state.push(frame);
                true
            } else {
                false
            }
        };
        if admitted {
            self.inner.item_notify.notify_one();
        }
        admitted
    }

    /// Schedules a coalesced `Pong` reply, replacing any unsent prior `Pong` payload.
    pub fn schedule_pong(&self, payload: Bytes) {
        if self.inner.closed.load(Ordering::Acquire) {
            return;
        }
        let clamped = if payload.len() > MAX_MUX_PING_BYTES {
            payload.slice(..MAX_MUX_PING_BYTES)
        } else {
            payload
        };
        {
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if self.inner.closed.load(Ordering::Acquire) {
                return;
            }
            state.pending_pong = Some(clamped);
        }
        self.inner.item_notify.notify_one();
    }

    /// Adds `delta` bytes to the coalesced connection-level `ConnWindowUpdate` slot.
    pub fn schedule_conn_window_update(&self, delta: u32) {
        if delta == 0 || self.inner.closed.load(Ordering::Acquire) {
            return;
        }
        {
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if self.inner.closed.load(Ordering::Acquire) {
                return;
            }
            state.pending_conn_window = state.pending_conn_window.saturating_add(u64::from(delta));
        }
        self.inner.item_notify.notify_one();
    }

    /// Adds `delta` bytes to the coalesced per-stream `WindowUpdate` slot for `stream_id`.
    pub fn schedule_stream_window_update(&self, stream_id: u32, delta: u32) {
        if delta == 0 || self.inner.closed.load(Ordering::Acquire) {
            return;
        }
        {
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if self.inner.closed.load(Ordering::Acquire) {
                return;
            }
            let entry = state.pending_stream_windows.entry(stream_id).or_insert(0);
            *entry = entry.saturating_add(u64::from(delta));
        }
        self.inner.item_notify.notify_one();
    }

    /// Discards any pending coalesced `WindowUpdate` for a closed or stopped stream.
    pub fn remove_stream_window(&self, stream_id: u32) {
        self.inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pending_stream_windows
            .remove(&stream_id);
    }

    /// Returns `true` after [`Self::close`] or [`Self::close_with_goaway`] has been called.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.inner.closed.load(Ordering::Acquire)
    }

    /// Closes the scheduler without sending a `GoAway` frame and wakes all waiters.
    pub fn close(&self) {
        {
            let _state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            self.inner.closed.store(true, Ordering::Release);
        }
        self.inner.item_notify.notify_waiters();
        self.inner.space_notify.notify_waiters();
    }

    /// Stores a priority-0 `GoAway` frame to be flushed before exit, closes new enqueues, and
    /// wakes all waiters.
    pub fn close_with_goaway(&self, code: u32, reason: &str) {
        {
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if state.goaway.is_none() {
                state.goaway = Some(Frame::go_away(code, reason));
            }
            self.inner.closed.store(true, Ordering::Release);
        }
        self.inner.item_notify.notify_waiters();
        self.inner.space_notify.notify_waiters();
    }

    pub(crate) async fn next_frame(&self) -> NextFrame {
        loop {
            let notified = self.inner.item_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let (result, freed_space) = {
                let mut state = self
                    .inner
                    .state
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if self.inner.closed.load(Ordering::Acquire) {
                    if let Some(goaway) = state.goaway.take() {
                        (Some(NextFrame::GoAway(goaway)), false)
                    } else {
                        (Some(NextFrame::Closed), false)
                    }
                } else if let Some((frame, has_more, freed)) = state.pop() {
                    (Some(NextFrame::Frame { frame, has_more }), freed)
                } else {
                    (None, false)
                }
            };

            if freed_space {
                self.inner.space_notify.notify_waiters();
            }
            if let Some(next) = result {
                return next;
            }
            notified.await;
        }
    }

    fn limits_for(&self, priority: u8) -> (usize, usize) {
        if priority <= 1 {
            (
                self.inner
                    .max_queued_bytes
                    .saturating_add(CONTROL_RESERVE_BYTES),
                self.inner
                    .max_queued_frames
                    .saturating_add(CONTROL_RESERVE_FRAMES),
            )
        } else {
            (self.inner.max_queued_bytes, self.inner.max_queued_frames)
        }
    }
}

pub(crate) enum NextFrame {
    Frame { frame: Frame, has_more: bool },
    GoAway(Frame),
    Closed,
}

#[cfg(test)]
#[path = "scheduler_tests.rs"]
mod tests;
