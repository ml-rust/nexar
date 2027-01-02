//! Configuration and validation for [`crate::AutoTransport`].

use std::time::Duration;

use nexar_core::{NexarError, Result};

/// Default stagger delay before launching the next transport candidate.
pub const DEFAULT_FALLBACK_DELAY: Duration = Duration::from_millis(200);

/// Default interval between live-dial QUIC re-probes when a fallback is cached.
pub const DEFAULT_REPROBE_INTERVAL: Duration = Duration::from_secs(60);

/// Default grace period given to the primary transport before also dialing the cached fallback.
pub const DEFAULT_REPROBE_GRACE: Duration = Duration::from_millis(25);

/// Default lifetime of cached endpoint transport decisions.
pub const DEFAULT_CACHE_TTL: Duration = Duration::from_secs(600);

/// Default upper bound on cached endpoint entries.
pub const DEFAULT_MAX_CACHE_ENTRIES: usize = 4096;

/// Default total timeout applied to an automatic dial attempt.
pub const DEFAULT_DIAL_TIMEOUT: Duration = Duration::from_secs(10);

/// Configuration controlling Happy Eyeballs racing, endpoint caching, and QUIC re-probing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AutoTransportConfig {
    /// Delay before starting the next fallback candidate during a cold race.
    pub fallback_delay: Duration,
    /// Minimum interval between re-probe attempts when a fallback transport is cached.
    pub reprobe_interval: Duration,
    /// Head start given to the primary transport during a re-probe (`0` launches both immediately).
    pub reprobe_grace: Duration,
    /// Maximum age of a cached transport selection before expiration.
    pub cache_ttl: Duration,
    /// Maximum number of endpoints retained in the LRU cache.
    pub max_cache_entries: usize,
    /// Total deadline for an automatic dial operation.
    pub dial_timeout: Duration,
}

impl Default for AutoTransportConfig {
    fn default() -> Self {
        Self {
            fallback_delay: DEFAULT_FALLBACK_DELAY,
            reprobe_interval: DEFAULT_REPROBE_INTERVAL,
            reprobe_grace: DEFAULT_REPROBE_GRACE,
            cache_ttl: DEFAULT_CACHE_TTL,
            max_cache_entries: DEFAULT_MAX_CACHE_ENTRIES,
            dial_timeout: DEFAULT_DIAL_TIMEOUT,
        }
    }
}

impl AutoTransportConfig {
    /// Sets [`Self::fallback_delay`].
    #[must_use]
    pub const fn with_fallback_delay(mut self, delay: Duration) -> Self {
        self.fallback_delay = delay;
        self
    }

    /// Sets [`Self::reprobe_interval`].
    #[must_use]
    pub const fn with_reprobe_interval(mut self, interval: Duration) -> Self {
        self.reprobe_interval = interval;
        self
    }

    /// Sets [`Self::reprobe_grace`]. Zero enables concurrent primary and cached dials.
    #[must_use]
    pub const fn with_reprobe_grace(mut self, grace: Duration) -> Self {
        self.reprobe_grace = grace;
        self
    }

    /// Sets [`Self::cache_ttl`].
    #[must_use]
    pub const fn with_cache_ttl(mut self, ttl: Duration) -> Self {
        self.cache_ttl = ttl;
        self
    }

    /// Sets [`Self::max_cache_entries`].
    #[must_use]
    pub const fn with_max_cache_entries(mut self, max_entries: usize) -> Self {
        self.max_cache_entries = max_entries;
        self
    }

    /// Sets [`Self::dial_timeout`].
    #[must_use]
    pub const fn with_dial_timeout(mut self, timeout: Duration) -> Self {
        self.dial_timeout = timeout;
        self
    }

    /// Checks all configuration invariants.
    ///
    /// Small non-zero durations (`>= 1 ms`) are permitted for fast tests.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `fallback_delay`, `reprobe_interval`, `cache_ttl`,
    /// or `dial_timeout` is zero, if `max_cache_entries` is zero, or if `reprobe_grace` exceeds
    /// `dial_timeout`.
    pub fn validate(&self) -> Result<()> {
        if self.fallback_delay.is_zero() {
            return Err(NexarError::InvalidConfig(
                "AutoTransportConfig.fallback_delay must be greater than zero".into(),
            ));
        }
        if self.reprobe_interval.is_zero() {
            return Err(NexarError::InvalidConfig(
                "AutoTransportConfig.reprobe_interval must be greater than zero".into(),
            ));
        }
        if self.cache_ttl.is_zero() {
            return Err(NexarError::InvalidConfig(
                "AutoTransportConfig.cache_ttl must be greater than zero".into(),
            ));
        }
        if self.dial_timeout.is_zero() {
            return Err(NexarError::InvalidConfig(
                "AutoTransportConfig.dial_timeout must be greater than zero".into(),
            ));
        }
        if self.max_cache_entries == 0 {
            return Err(NexarError::InvalidConfig(
                "AutoTransportConfig.max_cache_entries must be greater than zero".into(),
            ));
        }
        if self.reprobe_grace > self.dial_timeout {
            return Err(NexarError::InvalidConfig(format!(
                "AutoTransportConfig.reprobe_grace ({:?}) must not exceed dial_timeout ({:?})",
                self.reprobe_grace, self.dial_timeout
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid() {
        let cfg = AutoTransportConfig::default();
        assert_eq!(cfg.fallback_delay, Duration::from_millis(200));
        assert_eq!(cfg.reprobe_interval, Duration::from_secs(60));
        assert_eq!(cfg.reprobe_grace, Duration::from_millis(25));
        assert_eq!(cfg.cache_ttl, Duration::from_secs(600));
        assert_eq!(cfg.max_cache_entries, 4096);
        assert_eq!(cfg.dial_timeout, Duration::from_secs(10));
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn small_nonzero_durations_and_zero_reprobe_grace_are_valid() {
        let cfg = AutoTransportConfig::default()
            .with_fallback_delay(Duration::from_millis(1))
            .with_reprobe_interval(Duration::from_millis(1))
            .with_reprobe_grace(Duration::ZERO)
            .with_cache_ttl(Duration::from_millis(1))
            .with_max_cache_entries(1)
            .with_dial_timeout(Duration::from_millis(1));
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn invalid_configs_are_rejected() {
        let cases = [
            AutoTransportConfig::default().with_fallback_delay(Duration::ZERO),
            AutoTransportConfig::default().with_reprobe_interval(Duration::ZERO),
            AutoTransportConfig::default().with_cache_ttl(Duration::ZERO),
            AutoTransportConfig::default().with_dial_timeout(Duration::ZERO),
            AutoTransportConfig::default().with_max_cache_entries(0),
            AutoTransportConfig::default()
                .with_dial_timeout(Duration::from_millis(10))
                .with_reprobe_grace(Duration::from_millis(11)),
        ];
        for cfg in cases {
            assert!(matches!(cfg.validate(), Err(NexarError::InvalidConfig(_))));
        }
    }
}
