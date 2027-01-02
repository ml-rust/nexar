//! Configuration, stats, subscription IDs, and outcome types for [`crate::relay::RelayRouter`].

use std::sync::atomic::{AtomicU64, Ordering};

use nexar_core::{NexarError, Result};

use crate::relay::envelope::MAX_ENVELOPE_PAYLOAD_BYTES;

/// Policy applied when a subscriber or downstream peer outbound channel is full.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SlowConsumerPolicy {
    /// Drop the newest envelope for the slow consumer and keep the subscription active.
    #[default]
    DropNewest,
    /// Drop the newest envelope and remove the slow subscription or peer link.
    Disconnect,
}

/// Unique handle identifying a registered local or peer topic subscription.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SubscriptionId(pub u64);

impl SubscriptionId {
    /// Returns the raw numeric identifier.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Configuration parameters for a rank-free [`crate::relay::RelayRouter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelayConfig {
    /// Maximum entries held in the bounded deduplication cache.
    pub max_seen_capacity: usize,
    /// Lifetime in milliseconds of deduplication cache entries.
    pub seen_ttl_ms: u64,
    /// Verify Ed25519 origin signatures before forwarding envelopes to downstream peers.
    ///
    /// Local delivery always verifies origin signatures regardless of this flag.
    pub verify_signatures_on_forward: bool,
    /// Default hop budget applied by callers constructing outbound envelopes.
    pub default_ttl: u8,
    /// Maximum permitted payload bytes accepted by the router.
    pub max_envelope_payload_bytes: usize,
    /// Action taken when a subscriber or peer outbound queue is saturated.
    pub slow_consumer_policy: SlowConsumerPolicy,
    /// Default bounded channel capacity for local subscriptions.
    pub subscriber_channel_capacity: usize,
}

impl Default for RelayConfig {
    fn default() -> Self {
        Self {
            max_seen_capacity: 65_536,
            seen_ttl_ms: 300_000,
            verify_signatures_on_forward: true,
            default_ttl: 16,
            max_envelope_payload_bytes: MAX_ENVELOPE_PAYLOAD_BYTES,
            slow_consumer_policy: SlowConsumerPolicy::DropNewest,
            subscriber_channel_capacity: 128,
        }
    }
}

impl RelayConfig {
    /// Checks configuration invariants before constructing a router.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if any capacity or limit is zero or exceeds
    /// [`MAX_ENVELOPE_PAYLOAD_BYTES`].
    pub fn validate(&self) -> Result<()> {
        if self.max_seen_capacity == 0 {
            return Err(NexarError::InvalidConfig(
                "max_seen_capacity must be greater than zero".into(),
            ));
        }
        if self.seen_ttl_ms == 0 {
            return Err(NexarError::InvalidConfig(
                "seen_ttl_ms must be greater than zero".into(),
            ));
        }
        if self.default_ttl == 0 {
            return Err(NexarError::InvalidConfig(
                "default_ttl must be greater than zero".into(),
            ));
        }
        if self.max_envelope_payload_bytes == 0
            || self.max_envelope_payload_bytes > MAX_ENVELOPE_PAYLOAD_BYTES
        {
            return Err(NexarError::InvalidConfig(format!(
                "max_envelope_payload_bytes {} must be in 1..={MAX_ENVELOPE_PAYLOAD_BYTES}",
                self.max_envelope_payload_bytes
            )));
        }
        if self.subscriber_channel_capacity == 0 {
            return Err(NexarError::InvalidConfig(
                "subscriber_channel_capacity must be greater than zero".into(),
            ));
        }
        Ok(())
    }
}

/// Reason an envelope was not forwarded or delivered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropReason {
    /// Envelope failed wire or structural bounds checks.
    InvalidEnvelope,
    /// Envelope `expires_at_ms` elapsed before `now_ms`.
    Expired,
    /// Envelope ID already existed in the deduplication cache.
    Duplicate,
    /// Local peer already appeared in `visited_hops` or originated the incoming hop.
    Loop,
    /// Origin signature was invalid or origin key was unknown.
    InvalidSignature,
    /// Remaining `ttl` was zero or `visited_hops` reached its maximum bound.
    TtlExhausted,
    /// No local subscriber or reachable next-hop peer matched the target.
    Unroutable,
}

/// Result summary returned after processing one envelope through [`crate::relay::RelayRouter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RouteOutcome {
    /// Number of local subscribers or inbox recipients that accepted the envelope.
    pub delivered_local: usize,
    /// Number of downstream or next-hop peers that accepted the envelope.
    pub forwarded_peers: usize,
    /// Terminal drop reason if the envelope was rejected or unroutable.
    pub dropped_reason: Option<DropReason>,
}

/// Point-in-time snapshot of [`crate::relay::RelayRouter`] counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RelayStats {
    /// Total envelopes entering the router pipeline.
    pub received: u64,
    /// Successful non-blocking deliveries to local subscribers or local peer inbox.
    pub delivered_local: u64,
    /// Successful non-blocking forwards to downstream or next-hop peers.
    pub forwarded: u64,
    /// Envelopes dropped as duplicates by the deduplication cache.
    pub dropped_duplicate: u64,
    /// Envelopes dropped because `now_ms > expires_at_ms`.
    pub dropped_expired: u64,
    /// Envelopes dropped due to loop detection.
    pub dropped_loop: u64,
    /// Envelopes dropped because forwarding TTL or hop limit was exhausted.
    pub dropped_ttl: u64,
    /// Individual deliveries dropped due to full subscriber or peer outbound queues.
    pub dropped_slow_consumer: u64,
    /// Envelopes with no matching local subscriber or reachable next-hop peer.
    pub dropped_unroutable: u64,
    /// Envelopes rejected due to unknown origin key or invalid Ed25519 signature.
    pub dropped_invalid_sig: u64,
    /// Envelopes rejected due to wire or structural bounds violations.
    pub dropped_invalid_envelope: u64,
}

#[derive(Default)]
pub(super) struct AtomicRelayStats {
    pub(super) received: AtomicU64,
    pub(super) delivered_local: AtomicU64,
    pub(super) forwarded: AtomicU64,
    pub(super) dropped_duplicate: AtomicU64,
    pub(super) dropped_expired: AtomicU64,
    pub(super) dropped_loop: AtomicU64,
    pub(super) dropped_ttl: AtomicU64,
    pub(super) dropped_slow_consumer: AtomicU64,
    pub(super) dropped_unroutable: AtomicU64,
    pub(super) dropped_invalid_sig: AtomicU64,
    pub(super) dropped_invalid_envelope: AtomicU64,
}

impl AtomicRelayStats {
    pub(super) fn snapshot(&self) -> RelayStats {
        RelayStats {
            received: self.received.load(Ordering::Relaxed),
            delivered_local: self.delivered_local.load(Ordering::Relaxed),
            forwarded: self.forwarded.load(Ordering::Relaxed),
            dropped_duplicate: self.dropped_duplicate.load(Ordering::Relaxed),
            dropped_expired: self.dropped_expired.load(Ordering::Relaxed),
            dropped_loop: self.dropped_loop.load(Ordering::Relaxed),
            dropped_ttl: self.dropped_ttl.load(Ordering::Relaxed),
            dropped_slow_consumer: self.dropped_slow_consumer.load(Ordering::Relaxed),
            dropped_unroutable: self.dropped_unroutable.load(Ordering::Relaxed),
            dropped_invalid_sig: self.dropped_invalid_sig.load(Ordering::Relaxed),
            dropped_invalid_envelope: self.dropped_invalid_envelope.load(Ordering::Relaxed),
        }
    }
}
