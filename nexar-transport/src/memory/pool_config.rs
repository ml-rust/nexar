//! Workload profiles, tier configuration, and builder for [`BufferPool`].

use std::sync::Arc;

use crossbeam_queue::ArrayQueue;
use nexar_core::{NexarError, Result, TransportProfile};

use super::buffer_pool::BufferPool;

const KIB: usize = 1024;
const MIB: usize = 1024 * KIB;

const SMALL_BUF_CAPACITY: usize = 64 * KIB;
const LARGE_BUF_CAPACITY: usize = 8 * MIB;
const HUGE_BUF_CAPACITY: usize = 64 * MIB;
const GIANT_BUF_CAPACITY: usize = 256 * MIB;

/// Workload profile that determines buffer pool tier capacities and counts.
///
/// All profiles allocate buffers lazily on checkout and recycle them on drop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolProfile {
    /// Distributed training workload (allreduce, broadcasts).
    ///
    /// Small: 256 x 64 KiB, Large: 32 x 8 MiB, Huge: 16 x 64 MiB, Giant: 4 x 256 MiB.
    Training,
    /// Distributed inference workload (pipeline activations, KV cache).
    ///
    /// Small: 256 x 64 KiB, Large: 16 x 8 MiB, Huge: 4 x 64 MiB, Giant: disabled.
    Inference,
    /// Wide-area fleet workload.
    ///
    /// Small: 128 x 4 KiB, Large: 32 x 64 KiB, Huge: 8 x 1 MiB, Giant: disabled.
    Fleet,
    /// Constrained edge node workload.
    ///
    /// Small: 32 x 4 KiB, Large: 8 x 32 KiB, Huge: 2 x 256 KiB, Giant: disabled.
    Edge,
}

impl PoolProfile {
    /// Maps a [`TransportProfile`] to its matching [`PoolProfile`].
    #[must_use]
    pub const fn for_transport_profile(profile: &TransportProfile) -> Self {
        match profile {
            TransportProfile::Datacenter => Self::Training,
            TransportProfile::Wan | TransportProfile::Custom(_) => Self::Fleet,
            TransportProfile::Edge => Self::Edge,
        }
    }

    pub(crate) const fn tiers(self) -> (TierConfig, TierConfig, TierConfig, TierConfig) {
        match self {
            Self::Training => (
                TierConfig::new(256, SMALL_BUF_CAPACITY),
                TierConfig::new(32, LARGE_BUF_CAPACITY),
                TierConfig::new(16, HUGE_BUF_CAPACITY),
                TierConfig::new(4, GIANT_BUF_CAPACITY),
            ),
            Self::Inference => (
                TierConfig::new(256, SMALL_BUF_CAPACITY),
                TierConfig::new(16, LARGE_BUF_CAPACITY),
                TierConfig::new(4, HUGE_BUF_CAPACITY),
                TierConfig::new(0, GIANT_BUF_CAPACITY),
            ),
            Self::Fleet => (
                TierConfig::new(128, 4 * KIB),
                TierConfig::new(32, 64 * KIB),
                TierConfig::new(8, MIB),
                TierConfig::new(0, GIANT_BUF_CAPACITY),
            ),
            Self::Edge => (
                TierConfig::new(32, 4 * KIB),
                TierConfig::new(8, 32 * KIB),
                TierConfig::new(2, 256 * KIB),
                TierConfig::new(0, GIANT_BUF_CAPACITY),
            ),
        }
    }
}

/// Queue limit and per-buffer capacity for a single pool tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TierConfig {
    /// Maximum number of retained buffers. Zero disables pooling for this tier.
    pub count: usize,
    /// Allocation capacity in bytes for buffers in this tier.
    pub capacity: usize,
}

impl TierConfig {
    /// Creates a tier config with `count` slots of `capacity` bytes.
    #[must_use]
    pub const fn new(count: usize, capacity: usize) -> Self {
        Self { count, capacity }
    }

    pub(crate) fn into_queue(self) -> Option<ArrayQueue<Vec<u8>>> {
        if self.count == 0 {
            None
        } else {
            Some(ArrayQueue::new(self.count))
        }
    }
}

/// Builder for custom [`BufferPool`] tier configurations.
pub struct PoolBuilder {
    small: TierConfig,
    large: TierConfig,
    huge: TierConfig,
    giant: TierConfig,
}

impl PoolBuilder {
    /// Creates a builder with minimal defaults (`small`/`large`/`huge` count 1, `giant` disabled).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            small: TierConfig::new(1, SMALL_BUF_CAPACITY),
            large: TierConfig::new(1, LARGE_BUF_CAPACITY),
            huge: TierConfig::new(1, HUGE_BUF_CAPACITY),
            giant: TierConfig::new(0, GIANT_BUF_CAPACITY),
        }
    }

    /// Sets the small tier config.
    #[must_use]
    pub const fn small(mut self, config: TierConfig) -> Self {
        self.small = config;
        self
    }

    /// Sets the large tier config.
    #[must_use]
    pub const fn large(mut self, config: TierConfig) -> Self {
        self.large = config;
        self
    }

    /// Sets the huge tier config.
    #[must_use]
    pub const fn huge(mut self, config: TierConfig) -> Self {
        self.huge = config;
        self
    }

    /// Sets the giant tier config.
    #[must_use]
    pub const fn giant(mut self, config: TierConfig) -> Self {
        self.giant = config;
        self
    }

    /// Builds an `Arc<BufferPool>` with empty lazy queues after checking that
    /// tier capacities are non-decreasing (`small <= large <= huge <= giant`).
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] when any tier capacity is smaller
    /// than the preceding tier capacity.
    pub fn try_build(self) -> Result<Arc<BufferPool>> {
        if self.small.capacity > self.large.capacity
            || self.large.capacity > self.huge.capacity
            || self.huge.capacity > self.giant.capacity
        {
            return Err(NexarError::InvalidConfig(format!(
                "buffer pool tier capacities must be non-decreasing: small={}, large={}, huge={}, giant={}",
                self.small.capacity, self.large.capacity, self.huge.capacity, self.giant.capacity
            )));
        }
        Ok(BufferPool::from_tier_configs(
            self.small, self.large, self.huge, self.giant,
        ))
    }

    /// Builds an `Arc<BufferPool>` with empty lazy queues.
    ///
    /// Callers must ensure tier capacities are non-decreasing
    /// (`small <= large <= huge <= giant`); use [`Self::try_build`] to check
    /// this invariant explicitly.
    #[must_use]
    pub fn build(self) -> Arc<BufferPool> {
        BufferPool::from_tier_configs(self.small, self.large, self.huge, self.giant)
    }
}

impl Default for PoolBuilder {
    fn default() -> Self {
        Self::new()
    }
}
