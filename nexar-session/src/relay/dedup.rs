//! Bounded O(1) envelope deduplication cache with TTL expiry.

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use nexar_core::{NexarError, Result};

use crate::relay::envelope::EnvelopeId;

/// Bounded deduplication cache tracking seen [`EnvelopeId`] values until TTL expiry.
///
/// Memory stays bounded by `capacity`. Insertion and lookup run in amortized O(1) time.
/// Runtime `*_now` methods read an internal monotonic [`Instant`] origin so backwards
/// wall-clock jumps never disrupt FIFO expiry ordering.
#[derive(Debug)]
pub struct SeenCache {
    capacity: usize,
    ttl_ms: u64,
    started_at: Instant,
    entries: HashMap<EnvelopeId, u64>,
    order: VecDeque<(EnvelopeId, u64)>,
}

impl SeenCache {
    /// Creates a new [`SeenCache`] holding at most `capacity` active entries for `ttl_ms`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `capacity == 0` or `ttl_ms == 0`.
    pub fn new(capacity: usize, ttl_ms: u64) -> Result<Self> {
        if capacity == 0 {
            return Err(NexarError::InvalidConfig(
                "seen cache capacity must be greater than zero".into(),
            ));
        }
        if ttl_ms == 0 {
            return Err(NexarError::InvalidConfig(
                "seen cache ttl_ms must be greater than zero".into(),
            ));
        }
        Ok(Self {
            capacity,
            ttl_ms,
            started_at: Instant::now(),
            entries: HashMap::new(),
            order: VecDeque::new(),
        })
    }

    /// Returns elapsed monotonic milliseconds since cache creation.
    #[must_use]
    pub fn monotonic_now_ms(&self) -> u64 {
        u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Checks and inserts `id` using the cache's internal monotonic clock.
    ///
    /// Returns `true` if newly recorded, or `false` if `id` is an active duplicate.
    pub fn check_and_insert_now(&mut self, id: EnvelopeId) -> bool {
        let now = self.monotonic_now_ms();
        self.check_and_insert(id, now)
    }

    /// Returns `true` if `id` is active under the cache's internal monotonic clock.
    #[must_use]
    pub fn contains_now(&self, id: &EnvelopeId) -> bool {
        let now = self.monotonic_now_ms();
        self.contains(id, now)
    }

    /// Checks whether `id` is active at monotonic `now_ms` and inserts it if absent or expired.
    ///
    /// Returns `true` if `id` was newly recorded (first sighting or previously expired),
    /// or `false` if `id` is an active duplicate.
    pub fn check_and_insert(&mut self, id: EnvelopeId, now_ms: u64) -> bool {
        self.evict_expired(now_ms);

        if let Some(&expires_at_ms) = self.entries.get(&id)
            && expires_at_ms > now_ms
        {
            return false;
        }

        // Remove stale expired entry before re-inserting at the new expiry.
        self.entries.remove(&id);
        self.evict_for_capacity();

        let expires_at_ms = now_ms.saturating_add(self.ttl_ms);
        self.entries.insert(id, expires_at_ms);
        self.order.push_back((id, expires_at_ms));
        self.compact_order_if_needed();
        true
    }

    /// Returns `true` if `id` is present and not expired at monotonic `now_ms`.
    #[must_use]
    pub fn contains(&self, id: &EnvelopeId, now_ms: u64) -> bool {
        self.entries
            .get(id)
            .is_some_and(|&expires_at_ms| expires_at_ms > now_ms)
    }

    /// Removes entries from the front of the expiry queue whose TTL elapsed by `now_ms`.
    pub fn evict_expired(&mut self, now_ms: u64) {
        while let Some(&(front_id, front_exp)) = self.order.front() {
            if front_exp > now_ms {
                break;
            }
            self.order.pop_front();
            if self.entries.get(&front_id) == Some(&front_exp) {
                self.entries.remove(&front_id);
            }
        }
    }

    /// Returns the number of tracked entries (including any awaiting lazy expiry sweep).
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no entries are tracked.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the configured maximum capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Clears all tracked entries.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    fn evict_for_capacity(&mut self) {
        while self.entries.len() >= self.capacity {
            let Some((oldest_id, oldest_exp)) = self.order.pop_front() else {
                break;
            };
            if self.entries.get(&oldest_id) == Some(&oldest_exp) {
                self.entries.remove(&oldest_id);
            }
        }
    }

    fn compact_order_if_needed(&mut self) {
        let threshold = self.capacity.saturating_mul(2).max(64);
        if self.order.len() <= threshold {
            return;
        }
        let entries = &self.entries;
        self.order.retain(|(id, exp)| entries.get(id) == Some(exp));
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    use super::*;

    fn id(n: u8) -> EnvelopeId {
        let mut raw = [0u8; 16];
        raw[0] = n;
        EnvelopeId::from_bytes(raw)
    }

    #[test]
    fn rejects_zero_capacity_and_zero_ttl() {
        assert!(SeenCache::new(0, 1000).is_err());
        assert!(SeenCache::new(8, 0).is_err());
    }

    #[test]
    fn deduplicates_within_ttl_and_expires_after_ttl() {
        let mut cache = SeenCache::new(8, 100).unwrap();
        assert!(cache.check_and_insert(id(1), 10));
        assert!(cache.contains(&id(1), 50));
        assert!(!cache.check_and_insert(id(1), 50));
        assert!(!cache.contains(&id(1), 110));
        assert!(cache.check_and_insert(id(1), 110));
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn monotonic_now_deduplicates_reliably() {
        let mut cache = SeenCache::new(4, 60_000).unwrap();
        assert!(!cache.contains_now(&id(9)));
        assert!(cache.check_and_insert_now(id(9)));
        assert!(cache.contains_now(&id(9)));
        assert!(!cache.check_and_insert_now(id(9)));
    }

    #[test]
    fn enforces_capacity_bound_with_fifo_eviction() {
        let mut cache = SeenCache::new(3, 10_000).unwrap();
        assert!(cache.check_and_insert(id(1), 1));
        assert!(cache.check_and_insert(id(2), 2));
        assert!(cache.check_and_insert(id(3), 3));
        assert_eq!(cache.len(), 3);

        // Inserting id(4) evicts oldest id(1).
        assert!(cache.check_and_insert(id(4), 4));
        assert_eq!(cache.len(), 3);
        assert!(!cache.contains(&id(1), 4));
        assert!(cache.contains(&id(2), 4));
        assert!(cache.contains(&id(3), 4));
        assert!(cache.contains(&id(4), 4));
        assert!(cache.check_and_insert(id(1), 5));
    }

    #[test]
    fn handles_non_monotonic_reinsert_without_premature_eviction() {
        let mut cache = SeenCache::new(2, 100).unwrap();
        assert!(cache.check_and_insert(id(1), 10));
        assert!(cache.check_and_insert(id(1), 110));
        assert!(cache.contains(&id(1), 150));
        cache.evict_expired(150);
        assert!(cache.contains(&id(1), 150));
    }
}
