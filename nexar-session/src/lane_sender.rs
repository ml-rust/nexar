//! Monotonic per-lane sequence sender helper.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;
use nexar_core::{NexarError, Result, SendStream};

use crate::lane::{LaneKey, SeqFrame};

/// Convenience sender maintaining independent monotonic atomic sequence counters per [`LaneKey`].
#[derive(Default)]
pub struct SeqSender {
    counters: Mutex<HashMap<LaneKey, Arc<AtomicU64>>>,
}

impl SeqSender {
    /// Creates an empty [`SeqSender`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocates and returns the next monotonic sequence number for `lane`.
    #[must_use]
    pub fn next_seq(&self, lane: LaneKey) -> u64 {
        self.counter_for(lane).fetch_add(1, Ordering::Relaxed)
    }

    /// Allocates and returns the next monotonic sequence number for `lane` without wrapping.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::ResourceLimitExceeded`] if the sequence counter is exhausted at `u64::MAX`.
    pub fn try_next_seq(&self, lane: LaneKey) -> Result<u64> {
        let counter = self.counter_for(lane);
        let mut cur = counter.load(Ordering::Relaxed);
        loop {
            let Some(next) = cur.checked_add(1) else {
                return Err(NexarError::ResourceLimitExceeded {
                    limit: "seq_counter",
                    max: u64::MAX,
                    actual: u64::MAX,
                });
            };
            match counter.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(prev) => return Ok(prev),
                Err(observed) => cur = observed,
            }
        }
    }

    /// Allocates the next sequence number and writes a [`SeqFrame::Data`] frame to `send`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError`] on oversized payload, counter exhaustion, or stream write error.
    pub async fn send_data(
        &self,
        send: &mut dyn SendStream,
        lane: LaneKey,
        payload: Bytes,
        max_frame_bytes: usize,
    ) -> Result<u64> {
        if payload.len() > max_frame_bytes {
            return Err(NexarError::FrameTooLarge {
                len: payload.len() as u64,
                max: max_frame_bytes as u64,
            });
        }
        if u32::try_from(payload.len()).is_err() {
            return Err(NexarError::FrameTooLarge {
                len: payload.len() as u64,
                max: u64::from(u32::MAX),
            });
        }
        let seq = self.try_next_seq(lane)?;
        let frame = SeqFrame::Data { lane, seq, payload };
        frame.write_frame(send, max_frame_bytes).await?;
        Ok(seq)
    }

    /// Advances `lane`'s counter by `count` and writes a [`SeqFrame::Skip`] frame to `send`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::ResourceLimitExceeded`] on `u64` overflow, or a stream write error.
    pub async fn send_skip(
        &self,
        send: &mut dyn SendStream,
        lane: LaneKey,
        count: u64,
        max_frame_bytes: usize,
    ) -> Result<(u64, u64)> {
        let counter = self.counter_for(lane);
        let mut cur = counter.load(Ordering::Relaxed);
        if count == 0 {
            return Ok((cur, cur));
        }
        let from_seq = loop {
            let Some(next) = cur.checked_add(count) else {
                return Err(NexarError::ResourceLimitExceeded {
                    limit: "seq_counter",
                    max: u64::MAX,
                    actual: u64::MAX,
                });
            };
            match counter.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(prev) => break prev,
                Err(observed) => cur = observed,
            }
        };
        let to_seq = from_seq.saturating_add(count);
        let frame = SeqFrame::Skip {
            lane,
            from_seq,
            to_seq,
        };
        frame.write_frame(send, max_frame_bytes).await?;
        Ok((from_seq, to_seq))
    }

    /// Removes the counter state tracked for `lane`.
    pub fn remove_lane(&self, lane: LaneKey) {
        self.counters
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&lane);
    }

    fn counter_for(&self, lane: LaneKey) -> Arc<AtomicU64> {
        let mut map = self.counters.lock().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(
            map.entry(lane)
                .or_insert_with(|| Arc::new(AtomicU64::new(0))),
        )
    }
}
