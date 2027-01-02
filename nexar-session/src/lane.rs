//! Rank-free ordered lane reorder/skip inbox and monotonic sender.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Mutex, MutexGuard, PoisonError};

use bytes::Bytes;
use nexar_core::{NexarError, Result};
use tokio::sync::Notify;

#[path = "lane_frame.rs"]
mod frame;
#[path = "lane_sender.rs"]
mod sender;

pub use frame::{LANE_FRAME_MAGIC, LANE_FRAME_VERSION, LaneKey, SeqFrame};
pub use sender::SeqSender;

use crate::session_forward::clone_terminal_error;

/// Maximum forward reorder or skip distance relative to a lane's `next_seq`.
pub const MAX_REORDER_WINDOW: u64 = 65_536;

/// Default total buffered payload byte limit across all lanes in a [`SeqInbox`] (`16 MiB`).
pub const DEFAULT_MAX_BUFFERED_BYTES: u64 = 16 * 1024 * 1024;

/// Default maximum concurrent tracked lanes in a [`SeqInbox`].
pub const DEFAULT_MAX_LANES: usize = 4_096;

struct LaneState {
    next_seq: u128,
    reorder: BTreeMap<u64, Bytes>,
    /// Disjoint half-open skip intervals `[start, end)`.
    skipped: BTreeMap<u64, u64>,
    buffered_bytes: u64,
}

impl LaneState {
    fn new() -> Self {
        Self {
            next_seq: 0,
            reorder: BTreeMap::new(),
            skipped: BTreeMap::new(),
            buffered_bytes: 0,
        }
    }

    fn is_skipped(&self, seq: u64) -> bool {
        self.skipped
            .range(..=seq)
            .next_back()
            .is_some_and(|(&_start, &end)| seq < end)
    }

    fn advance_skips(&mut self) {
        while let Some((&start, &end)) = self.skipped.first_key_value() {
            if u128::from(start) <= self.next_seq {
                self.skipped.remove(&start);
                let end_wide = u128::from(end);
                if end_wide > self.next_seq {
                    self.next_seq = end_wide;
                }
            } else {
                break;
            }
        }
    }

    fn is_range_covered(&self, start: u64, end: u64) -> bool {
        self.skipped
            .range(..=start)
            .next_back()
            .is_some_and(|(&_s, &e)| e >= end)
    }

    fn drop_buffered_range(&mut self, start: u64, end: u64) -> u64 {
        let keys: Vec<u64> = self.reorder.range(start..end).map(|(&k, _)| k).collect();
        let mut freed = 0u64;
        for key in keys {
            if let Some(removed) = self.reorder.remove(&key) {
                let len = removed.len() as u64;
                self.buffered_bytes = self.buffered_bytes.saturating_sub(len);
                freed = freed.saturating_add(len);
            }
        }
        freed
    }

    fn insert_skip_interval(&mut self, start: u64, end: u64) {
        let mut merged_start = start;
        let mut merged_end = end;
        if let Some((&prev_s, &prev_e)) = self.skipped.range(..=start).next_back()
            && prev_e >= merged_start
        {
            merged_start = prev_s;
            merged_end = merged_end.max(prev_e);
            self.skipped.remove(&prev_s);
        }
        let merge_keys: Vec<u64> = self
            .skipped
            .range(merged_start..=merged_end)
            .map(|(&k, _)| k)
            .collect();
        for key in merge_keys {
            if let Some(other_end) = self.skipped.remove(&key) {
                merged_end = merged_end.max(other_end);
            }
        }
        self.skipped.insert(merged_start, merged_end);
    }
}

struct InboxState {
    lanes: HashMap<LaneKey, LaneState>,
    total_buffered_bytes: u64,
    closed: Option<NexarError>,
}

/// Rank-free per-lane reorder buffer with O(1)-memory interval skips and cancel-safe `recv`.
pub struct SeqInbox {
    max_buffered_bytes: u64,
    max_lanes: usize,
    state: Mutex<InboxState>,
    notify: Notify,
}

impl SeqInbox {
    /// Creates a new [`SeqInbox`] enforcing `max_buffered_bytes` and `max_lanes`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if either limit is zero.
    pub fn new(max_buffered_bytes: u64, max_lanes: usize) -> Result<Self> {
        if max_buffered_bytes == 0 {
            return Err(NexarError::InvalidConfig(
                "SeqInbox max_buffered_bytes must be greater than zero".into(),
            ));
        }
        if max_lanes == 0 {
            return Err(NexarError::InvalidConfig(
                "SeqInbox max_lanes must be greater than zero".into(),
            ));
        }
        Ok(Self {
            max_buffered_bytes,
            max_lanes,
            state: Mutex::new(InboxState {
                lanes: HashMap::new(),
                total_buffered_bytes: 0,
                closed: None,
            }),
            notify: Notify::new(),
        })
    }

    /// Creates a [`SeqInbox`] with [`DEFAULT_MAX_BUFFERED_BYTES`] and [`DEFAULT_MAX_LANES`].
    #[must_use]
    pub fn with_defaults() -> Self {
        Self {
            max_buffered_bytes: DEFAULT_MAX_BUFFERED_BYTES,
            max_lanes: DEFAULT_MAX_LANES,
            state: Mutex::new(InboxState {
                lanes: HashMap::new(),
                total_buffered_bytes: 0,
                closed: None,
            }),
            notify: Notify::new(),
        }
    }

    /// Inserts an out-of-order data payload into `lane`.
    ///
    /// Returns `Ok(false)` idempotently for duplicates or already-skipped sequences.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::ResourceLimitExceeded`] on lane count, reorder window, or byte
    /// budget overflow, or the terminal error if closed.
    pub fn push_data(&self, lane: LaneKey, seq: u64, payload: Bytes) -> Result<bool> {
        let should_notify = {
            let mut state = self.lock_state();
            if let Some(err) = &state.closed {
                return Err(clone_terminal_error(err));
            }
            let payload_len = payload.len() as u64;
            let new_total = state.total_buffered_bytes.saturating_add(payload_len);
            if !state.lanes.contains_key(&lane) {
                if state.lanes.len() >= self.max_lanes {
                    return Err(NexarError::ResourceLimitExceeded {
                        limit: "seq_lanes",
                        max: self.max_lanes as u64,
                        actual: state.lanes.len().saturating_add(1) as u64,
                    });
                }
                if seq >= MAX_REORDER_WINDOW {
                    return Err(NexarError::ResourceLimitExceeded {
                        limit: "seq_reorder_window",
                        max: MAX_REORDER_WINDOW,
                        actual: seq,
                    });
                }
                if new_total > self.max_buffered_bytes {
                    return Err(NexarError::ResourceLimitExceeded {
                        limit: "seq_inbox_bytes",
                        max: self.max_buffered_bytes,
                        actual: new_total,
                    });
                }
            }
            let lane_state = state.lanes.entry(lane).or_insert_with(LaneState::new);
            lane_state.advance_skips();

            if u128::from(seq) < lane_state.next_seq || lane_state.is_skipped(seq) {
                return Ok(false);
            }
            let distance = u128::from(seq).saturating_sub(lane_state.next_seq);
            if distance >= u128::from(MAX_REORDER_WINDOW) {
                return Err(NexarError::ResourceLimitExceeded {
                    limit: "seq_reorder_window",
                    max: MAX_REORDER_WINDOW,
                    actual: u64::try_from(distance).unwrap_or(u64::MAX),
                });
            }
            if lane_state.reorder.contains_key(&seq) {
                return Ok(false);
            }
            if new_total > self.max_buffered_bytes {
                return Err(NexarError::ResourceLimitExceeded {
                    limit: "seq_inbox_bytes",
                    max: self.max_buffered_bytes,
                    actual: new_total,
                });
            }
            let ready_now = u128::from(seq) == lane_state.next_seq;
            lane_state.reorder.insert(seq, payload);
            lane_state.buffered_bytes = lane_state.buffered_bytes.saturating_add(payload_len);
            state.total_buffered_bytes = new_total;
            ready_now
        };
        if should_notify {
            self.notify.notify_waiters();
        }
        Ok(true)
    }

    /// Marks the half-open sequence range `[from_seq, to_seq)` on `lane` as skipped.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `to_seq < from_seq`,
    /// [`NexarError::ResourceLimitExceeded`] on lane or window overflow, or terminal error if closed.
    pub fn push_skip(&self, lane: LaneKey, from_seq: u64, to_seq: u64) -> Result<bool> {
        if to_seq < from_seq {
            return Err(NexarError::InvalidConfig(format!(
                "skip range to_seq ({to_seq}) is less than from_seq ({from_seq})"
            )));
        }
        if from_seq == to_seq {
            return Ok(false);
        }
        let should_notify = {
            let mut state = self.lock_state();
            if let Some(err) = &state.closed {
                return Err(clone_terminal_error(err));
            }
            if !state.lanes.contains_key(&lane) {
                if state.lanes.len() >= self.max_lanes {
                    return Err(NexarError::ResourceLimitExceeded {
                        limit: "seq_lanes",
                        max: self.max_lanes as u64,
                        actual: state.lanes.len().saturating_add(1) as u64,
                    });
                }
                if to_seq > MAX_REORDER_WINDOW {
                    return Err(NexarError::ResourceLimitExceeded {
                        limit: "seq_reorder_window",
                        max: MAX_REORDER_WINDOW,
                        actual: to_seq,
                    });
                }
            }
            let (freed, ready_now) = {
                let lane_state = state.lanes.entry(lane).or_insert_with(LaneState::new);
                lane_state.advance_skips();
                let distance = u128::from(to_seq).saturating_sub(lane_state.next_seq);
                if distance > u128::from(MAX_REORDER_WINDOW) {
                    return Err(NexarError::ResourceLimitExceeded {
                        limit: "seq_reorder_window",
                        max: MAX_REORDER_WINDOW,
                        actual: u64::try_from(distance).unwrap_or(u64::MAX),
                    });
                }
                let start_wide = u128::from(from_seq).max(lane_state.next_seq);
                let Ok(start) = u64::try_from(start_wide) else {
                    return Ok(false);
                };
                if start >= to_seq || lane_state.is_range_covered(start, to_seq) {
                    return Ok(false);
                }
                let freed = lane_state.drop_buffered_range(start, to_seq);
                lane_state.insert_skip_interval(start, to_seq);
                lane_state.advance_skips();
                let ready_now = u64::try_from(lane_state.next_seq)
                    .is_ok_and(|next| lane_state.reorder.contains_key(&next));
                (freed, ready_now)
            };
            state.total_buffered_bytes = state.total_buffered_bytes.saturating_sub(freed);
            ready_now
        };
        if should_notify {
            self.notify.notify_waiters();
        }
        Ok(true)
    }

    /// Dispatches a decoded [`SeqFrame`] to [`Self::push_data`] or [`Self::push_skip`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::push_data`] or [`Self::push_skip`].
    pub fn push_frame(&self, frame: SeqFrame) -> Result<bool> {
        match frame {
            SeqFrame::Data { lane, seq, payload } => self.push_data(lane, seq, payload),
            SeqFrame::Skip {
                lane,
                from_seq,
                to_seq,
            } => self.push_skip(lane, from_seq, to_seq),
        }
    }

    /// Waits for the next in-order payload on `lane`.
    ///
    /// This future is cancel-safe: dropping it never consumes or drops a buffered payload.
    ///
    /// # Errors
    ///
    /// Returns the terminal error once [`Self::close`] is called.
    pub async fn recv(&self, lane: LaneKey) -> Result<Bytes> {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let mut state = self.lock_state();
                if let Some(err) = &state.closed {
                    return Err(clone_terminal_error(err));
                }
                let popped = state.lanes.get_mut(&lane).and_then(|lane_state| {
                    lane_state.advance_skips();
                    let expected = u64::try_from(lane_state.next_seq).ok()?;
                    let payload = lane_state.reorder.remove(&expected)?;
                    let len = payload.len() as u64;
                    lane_state.buffered_bytes = lane_state.buffered_bytes.saturating_sub(len);
                    lane_state.next_seq = lane_state.next_seq.saturating_add(1);
                    lane_state.advance_skips();
                    Some((payload, len))
                });
                if let Some((payload, len)) = popped {
                    state.total_buffered_bytes = state.total_buffered_bytes.saturating_sub(len);
                    return Ok(payload);
                }
            }
            notified.await;
        }
    }

    /// Removes `lane` and frees all of its buffered payloads, returning the bytes released.
    pub fn remove_lane(&self, lane: LaneKey) -> u64 {
        let mut state = self.lock_state();
        if let Some(removed) = state.lanes.remove(&lane) {
            state.total_buffered_bytes = state
                .total_buffered_bytes
                .saturating_sub(removed.buffered_bytes);
            removed.buffered_bytes
        } else {
            0
        }
    }

    /// Closes the inbox, clears buffered payloads, and wakes all blocked [`Self::recv`] callers.
    pub fn close(&self, reason: NexarError) {
        let mut state = self.lock_state();
        if state.closed.is_none() {
            state.closed = Some(reason);
        }
        state.lanes.clear();
        state.total_buffered_bytes = 0;
        drop(state);
        self.notify.notify_waiters();
    }

    /// Returns total buffered payload bytes currently held across all lanes.
    #[must_use]
    pub fn buffered_bytes(&self) -> u64 {
        self.lock_state().total_buffered_bytes
    }

    /// Returns the number of currently tracked lanes.
    #[must_use]
    pub fn lane_count(&self) -> usize {
        self.lock_state().lanes.len()
    }

    /// Returns the next expected sequence number for `lane` (`0` if unseen).
    #[must_use]
    pub fn next_seq(&self, lane: LaneKey) -> u64 {
        self.lock_state()
            .lanes
            .get(&lane)
            .map_or(0, |l| u64::try_from(l.next_seq).unwrap_or(u64::MAX))
    }

    fn lock_state(&self) -> MutexGuard<'_, InboxState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
#[path = "lane_tests.rs"]
mod tests;
