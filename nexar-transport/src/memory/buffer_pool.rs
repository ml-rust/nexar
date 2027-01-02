//! Tiered lock-free buffer pool with lazy allocation and recycle counters.

use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use crossbeam_queue::ArrayQueue;

use super::pool_config::{PoolProfile, TierConfig};

/// Snapshot of [`BufferPool`] allocation and recycling counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PooledStats {
    /// Checkouts served from a recycled buffer.
    pub hits: u64,
    /// Checkouts that allocated a fresh buffer.
    pub misses: u64,
    /// Buffers successfully pushed back into a tier queue.
    pub returns: u64,
    /// Buffers dropped on return because capacity exceeded 4x tier capacity.
    pub dropped_oversized: u64,
    /// Buffers dropped on return because the tier queue was full.
    pub dropped_full: u64,
}

#[derive(Default)]
struct PoolCounters {
    hits: AtomicU64,
    misses: AtomicU64,
    returns: AtomicU64,
    dropped_oversized: AtomicU64,
    dropped_full: AtomicU64,
}

impl PoolCounters {
    fn snapshot(&self) -> PooledStats {
        PooledStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            returns: self.returns.load(Ordering::Relaxed),
            dropped_oversized: self.dropped_oversized.load(Ordering::Relaxed),
            dropped_full: self.dropped_full.load(Ordering::Relaxed),
        }
    }
}

/// Tiered lock-free buffer pool with small, large, huge, and giant tiers.
///
/// Tiers with `count == 0` allocate no queue and never retain buffers.
pub struct BufferPool {
    small: Option<ArrayQueue<Vec<u8>>>,
    large: Option<ArrayQueue<Vec<u8>>>,
    huge: Option<ArrayQueue<Vec<u8>>>,
    giant: Option<ArrayQueue<Vec<u8>>>,
    small_cap: usize,
    large_cap: usize,
    huge_cap: usize,
    giant_cap: usize,
    counters: PoolCounters,
}

impl BufferPool {
    /// Creates a pool using [`PoolProfile::Training`].
    #[must_use]
    pub fn new() -> Arc<Self> {
        Self::with_profile(PoolProfile::Training)
    }

    /// Creates a pool configured for the given [`PoolProfile`].
    #[must_use]
    pub fn with_profile(profile: PoolProfile) -> Arc<Self> {
        let (small, large, huge, giant) = profile.tiers();
        Self::from_tier_configs(small, large, huge, giant)
    }

    pub(crate) fn from_tier_configs(
        small: TierConfig,
        large: TierConfig,
        huge: TierConfig,
        giant: TierConfig,
    ) -> Arc<Self> {
        Arc::new(Self {
            small: small.into_queue(),
            large: large.into_queue(),
            huge: huge.into_queue(),
            giant: giant.into_queue(),
            small_cap: small.capacity,
            large_cap: large.capacity,
            huge_cap: huge.capacity,
            giant_cap: giant.capacity,
            counters: PoolCounters::default(),
        })
    }

    /// Returns a relaxed snapshot of pool hit, miss, return, and drop counters.
    #[must_use]
    pub fn stats(&self) -> PooledStats {
        self.counters.snapshot()
    }

    /// Checks out a zeroed buffer of `len` bytes.
    #[must_use]
    pub fn checkout(self: &Arc<Self>, len: usize) -> PooledBuf {
        self.checkout_with_len(len)
    }

    /// Checks out a zeroed buffer resized to exactly `len` bytes.
    #[must_use]
    pub fn checkout_with_len(self: &Arc<Self>, len: usize) -> PooledBuf {
        let (queue, tier, capacity) = self.tier_for_size(len);
        let mut buf = match queue {
            Some(q) => match q.pop() {
                Some(b) => {
                    self.counters.hits.fetch_add(1, Ordering::Relaxed);
                    b
                }
                None => {
                    self.counters.misses.fetch_add(1, Ordering::Relaxed);
                    Vec::with_capacity(capacity)
                }
            },
            None => {
                self.counters.misses.fetch_add(1, Ordering::Relaxed);
                Vec::with_capacity(len)
            }
        };
        buf.resize(len, 0);
        PooledBuf {
            buf,
            pool: Arc::clone(self),
            tier,
        }
    }

    fn tier_for_size(&self, len: usize) -> (Option<&ArrayQueue<Vec<u8>>>, PoolTier, usize) {
        if len <= self.small_cap {
            match self.small.as_ref() {
                Some(q) => (Some(q), PoolTier::Small, self.small_cap),
                None => (None, PoolTier::Unpooled, len),
            }
        } else if len <= self.large_cap {
            match self.large.as_ref() {
                Some(q) => (Some(q), PoolTier::Large, self.large_cap),
                None => (None, PoolTier::Unpooled, len),
            }
        } else if len <= self.huge_cap {
            match self.huge.as_ref() {
                Some(q) => (Some(q), PoolTier::Huge, self.huge_cap),
                None => (None, PoolTier::Unpooled, len),
            }
        } else if len <= self.giant_cap {
            match self.giant.as_ref() {
                Some(q) => (Some(q), PoolTier::Giant, self.giant_cap),
                None => (None, PoolTier::Unpooled, len),
            }
        } else {
            (None, PoolTier::Unpooled, len)
        }
    }

    fn return_buf(&self, mut buf: Vec<u8>, tier: PoolTier) {
        let (queue, max_cap) = match tier {
            PoolTier::Small => (self.small.as_ref(), self.small_cap.saturating_mul(4)),
            PoolTier::Large => (self.large.as_ref(), self.large_cap.saturating_mul(4)),
            PoolTier::Huge => (self.huge.as_ref(), self.huge_cap.saturating_mul(4)),
            PoolTier::Giant => (self.giant.as_ref(), self.giant_cap.saturating_mul(4)),
            PoolTier::Unpooled => return,
        };
        if let Some(q) = queue {
            if buf.capacity() > max_cap {
                self.counters
                    .dropped_oversized
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
            buf.clear();
            if q.push(buf).is_ok() {
                self.counters.returns.fetch_add(1, Ordering::Relaxed);
            } else {
                self.counters.dropped_full.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum PoolTier {
    Small,
    Large,
    Huge,
    Giant,
    Unpooled,
}

/// Buffer checked out from a [`BufferPool`]. Returns to its tier on drop.
pub struct PooledBuf {
    buf: Vec<u8>,
    pool: Arc<BufferPool>,
    tier: PoolTier,
}

impl PooledBuf {
    /// Wraps an existing `Vec<u8>` so it returns to `pool` on drop.
    #[must_use]
    pub fn from_vec(v: Vec<u8>, pool: Arc<BufferPool>) -> Self {
        let (_, tier, _) = pool.tier_for_size(v.len());
        Self { buf: v, pool, tier }
    }

    /// Detaches the underlying `Vec<u8>` without returning it to the pool.
    #[must_use]
    pub fn into_vec(mut self) -> Vec<u8> {
        self.tier = PoolTier::Unpooled;
        std::mem::take(&mut self.buf)
    }

    /// Detaches the underlying buffer as immutable [`Bytes`].
    #[must_use]
    pub fn into_bytes(self) -> Bytes {
        Bytes::from(self.into_vec())
    }

    /// Copies the buffer contents into a new [`Bytes`] instance.
    #[must_use]
    pub fn copy_to_bytes(&self) -> Bytes {
        Bytes::copy_from_slice(&self.buf)
    }
}

impl Deref for PooledBuf {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.buf
    }
}

impl DerefMut for PooledBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.buf
    }
}

impl AsRef<[u8]> for PooledBuf {
    fn as_ref(&self) -> &[u8] {
        &self.buf
    }
}

impl Drop for PooledBuf {
    fn drop(&mut self) {
        if !matches!(self.tier, PoolTier::Unpooled) {
            let buf = std::mem::take(&mut self.buf);
            self.pool.return_buf(buf, self.tier);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
#[path = "buffer_pool_tests.rs"]
mod tests;
