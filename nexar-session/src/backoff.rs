//! Cryptographic randomness adapters and exponential backoff with full jitter.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use cyphr_core::{EntropySource, OsCsprng};
use nexar_core::{NexarError, Result};

/// Default initial retry delay before exponential growth.
pub const DEFAULT_INITIAL_BACKOFF: Duration = Duration::from_millis(200);

/// Default upper bound on retry delay.
pub const DEFAULT_MAX_BACKOFF: Duration = Duration::from_secs(60);

/// Default exponential backoff multiplier.
pub const DEFAULT_BACKOFF_MULTIPLIER: u32 = 2;

/// Default healthy session uptime required to reset the backoff attempt counter.
pub const DEFAULT_RESET_AFTER: Duration = Duration::from_secs(30);

/// Source of 64-bit and 128-bit randomness for jitter, SRV weighting, and session IDs.
pub trait RandomSource: Send + Sync {
    /// Returns the next random 64-bit integer.
    fn next_u64(&self) -> u64;

    /// Returns the next random 128-bit integer by combining two [`Self::next_u64`] calls.
    fn next_u128(&self) -> u128 {
        let hi = u128::from(self.next_u64());
        let lo = u128::from(self.next_u64());
        (hi << 64) | lo
    }
}

/// Cryptographically secure [`RandomSource`] backed by [`OsCsprng`].
#[derive(Debug, Clone, Copy, Default)]
pub struct OsRandomSource;

impl RandomSource for OsRandomSource {
    fn next_u64(&self) -> u64 {
        let mut buf = [0u8; 8];
        if OsCsprng.fill_bytes(&mut buf).is_ok() {
            return u64::from_le_bytes(buf);
        }
        fallback_entropy_u64()
    }

    fn next_u128(&self) -> u128 {
        let mut buf = [0u8; 16];
        if OsCsprng.fill_bytes(&mut buf).is_ok() {
            return u128::from_le_bytes(buf);
        }
        let hi = u128::from(fallback_entropy_u64());
        let lo = u128::from(fallback_entropy_u64());
        (hi << 64) | lo
    }
}

/// Lock-free deterministic [`RandomSource`] using SplitMix64 for tests.
#[derive(Debug)]
pub struct SeededRng {
    state: AtomicU64,
}

impl SeededRng {
    /// Creates a new deterministic generator initialized with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: AtomicU64::new(seed),
        }
    }
}

impl RandomSource for SeededRng {
    fn next_u64(&self) -> u64 {
        let mut current = self.state.load(Ordering::Relaxed);
        loop {
            let next = current.wrapping_add(0x9E37_79B9_7F4A_7C15);
            match self.state.compare_exchange_weak(
                current,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return splitmix64(next),
                Err(observed) => current = observed,
            }
        }
    }
}

/// Exponential backoff policy with full jitter and optional auth-error stopping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackoffPolicy {
    /// Base delay cap for attempt `0`.
    pub initial: Duration,
    /// Maximum delay cap across all attempts.
    pub max: Duration,
    /// Exponential growth factor applied per consecutive failure.
    pub multiplier: u32,
    /// Minimum healthy session uptime before resetting the attempt counter to `0`.
    pub reset_after: Duration,
    /// Stop reconnecting when the server rejects authentication or identity.
    pub stop_on_auth_error: bool,
}

impl Default for BackoffPolicy {
    fn default() -> Self {
        Self {
            initial: DEFAULT_INITIAL_BACKOFF,
            max: DEFAULT_MAX_BACKOFF,
            multiplier: DEFAULT_BACKOFF_MULTIPLIER,
            reset_after: DEFAULT_RESET_AFTER,
            stop_on_auth_error: false,
        }
    }
}

impl BackoffPolicy {
    /// Checks all backoff policy invariants.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `initial` is zero, `max < initial`,
    /// or `multiplier < 1`.
    pub fn validate(&self) -> Result<()> {
        if self.initial.is_zero() {
            return Err(NexarError::InvalidConfig(
                "backoff initial delay must be greater than zero".into(),
            ));
        }
        if self.max < self.initial {
            return Err(NexarError::InvalidConfig(
                "backoff max delay must be >= initial delay".into(),
            ));
        }
        if self.multiplier < 1 {
            return Err(NexarError::InvalidConfig(
                "backoff multiplier must be >= 1".into(),
            ));
        }
        Ok(())
    }
}

/// Mutable backoff progression state driven by a [`BackoffPolicy`].
#[derive(Debug, Clone, Copy)]
pub struct BackoffState {
    policy: BackoffPolicy,
    attempt: u32,
}

impl BackoffState {
    /// Creates a new backoff state starting at attempt `0`.
    #[must_use]
    pub const fn new(policy: BackoffPolicy) -> Self {
        Self { policy, attempt: 0 }
    }

    /// Returns the number of consecutive backoff steps recorded since the last reset.
    #[must_use]
    pub const fn attempt(&self) -> u32 {
        self.attempt
    }

    /// Computes the next full-jitter delay and advances the attempt counter.
    ///
    /// The cap is `min(max, initial * multiplier^attempt)` and the returned delay
    /// is sampled uniformly in `[0, cap)`.
    pub fn next_delay(&mut self, rng: &dyn RandomSource) -> (u32, Duration) {
        let current_attempt = self.attempt;
        let cap = self.cap_for_attempt(current_attempt);
        let delay = full_jitter(cap, rng);
        self.attempt = self.attempt.saturating_add(1);
        (current_attempt, delay)
    }

    /// Computes a full-jitter delay capped at `policy.max` for auth errors.
    ///
    /// Using the max cap with full jitter avoids CA-rotation thundering herds.
    pub fn next_auth_delay(&mut self, rng: &dyn RandomSource) -> (u32, Duration) {
        let current_attempt = self.attempt;
        let delay = full_jitter(self.policy.max, rng);
        self.attempt = self.attempt.saturating_add(1);
        (current_attempt, delay)
    }

    /// Resets the attempt counter to `0` if `uptime >= policy.reset_after`.
    ///
    /// Returns `true` when the counter was reset.
    pub fn record_healthy_uptime(&mut self, uptime: Duration) -> bool {
        if uptime >= self.policy.reset_after {
            self.attempt = 0;
            true
        } else {
            false
        }
    }

    /// Resets the attempt counter to `0`.
    pub fn reset(&mut self) {
        self.attempt = 0;
    }

    fn cap_for_attempt(&self, attempt: u32) -> Duration {
        if self.policy.multiplier <= 1 {
            return self.policy.initial.min(self.policy.max);
        }
        let initial_ns = self.policy.initial.as_nanos();
        let max_ns = self.policy.max.as_nanos();
        let mult = u128::from(self.policy.multiplier);
        let mut cap_ns = initial_ns;
        for _ in 0..attempt {
            if cap_ns >= max_ns {
                return self.policy.max;
            }
            cap_ns = cap_ns.saturating_mul(mult).min(max_ns);
        }
        nanos_to_duration(cap_ns.min(max_ns))
    }
}

fn full_jitter(cap: Duration, rng: &dyn RandomSource) -> Duration {
    let cap_ns = cap.as_nanos();
    if cap_ns <= 1 {
        return Duration::ZERO;
    }
    let sample = if cap_ns <= u128::from(u64::MAX) {
        u128::from(rng.next_u64()) % cap_ns
    } else {
        rng.next_u128() % cap_ns
    };
    nanos_to_duration(sample)
}

fn nanos_to_duration(nanos: u128) -> Duration {
    let secs = (nanos / 1_000_000_000).min(u128::from(u64::MAX)) as u64;
    let subsec = (nanos % 1_000_000_000) as u32;
    Duration::new(secs, subsec)
}

fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn fallback_entropy_u64() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(0x243F_6A88_85A3_08D3);
    tracing::warn!("OsCsprng entropy unavailable; falling back to time/counter SplitMix64");
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let now_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    splitmix64(now_ns ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn policy_validation_rejects_invalid_values() {
        assert!(BackoffPolicy::default().validate().is_ok());

        let zero_init = BackoffPolicy {
            initial: Duration::ZERO,
            ..BackoffPolicy::default()
        };
        assert!(zero_init.validate().is_err());

        let max_lt_init = BackoffPolicy {
            initial: Duration::from_secs(2),
            max: Duration::from_secs(1),
            ..BackoffPolicy::default()
        };
        assert!(max_lt_init.validate().is_err());

        let zero_mult = BackoffPolicy {
            multiplier: 0,
            ..BackoffPolicy::default()
        };
        assert!(zero_mult.validate().is_err());
    }

    #[test]
    fn backoff_respects_exponential_caps_and_full_jitter() {
        let policy = BackoffPolicy {
            initial: Duration::from_millis(100),
            max: Duration::from_millis(500),
            multiplier: 2,
            reset_after: Duration::from_secs(5),
            stop_on_auth_error: false,
        };
        let mut state = BackoffState::new(policy);
        let rng = SeededRng::new(42);

        let expected_caps = [
            Duration::from_millis(100),
            Duration::from_millis(200),
            Duration::from_millis(400),
            Duration::from_millis(500),
            Duration::from_millis(500),
        ];

        for (i, cap) in expected_caps.iter().enumerate() {
            let (attempt, delay) = state.next_delay(&rng);
            assert_eq!(attempt as usize, i);
            assert!(delay < *cap, "delay {delay:?} must be < cap {cap:?}");
        }

        let (auth_attempt, auth_delay) = state.next_auth_delay(&rng);
        assert_eq!(auth_attempt, 5);
        assert!(auth_delay < policy.max);
    }

    #[test]
    fn backoff_resets_only_after_healthy_uptime() {
        let policy = BackoffPolicy {
            reset_after: Duration::from_secs(10),
            ..BackoffPolicy::default()
        };
        let mut state = BackoffState::new(policy);
        let rng = SeededRng::new(7);

        let _ = state.next_delay(&rng);
        let _ = state.next_delay(&rng);
        assert_eq!(state.attempt(), 2);

        assert!(!state.record_healthy_uptime(Duration::from_secs(9)));
        assert_eq!(state.attempt(), 2);

        assert!(state.record_healthy_uptime(Duration::from_secs(10)));
        assert_eq!(state.attempt(), 0);

        let _ = state.next_delay(&rng);
        assert_eq!(state.attempt(), 1);
        state.reset();
        assert_eq!(state.attempt(), 0);
    }

    #[test]
    fn os_and_seeded_rng_produce_varied_values() {
        let os_rng = OsRandomSource;
        let a = os_rng.next_u128();
        let b = os_rng.next_u128();
        assert_ne!(a, b);

        let r1 = SeededRng::new(1234);
        let r2 = SeededRng::new(1234);
        assert_eq!(r1.next_u64(), r2.next_u64());
        assert_eq!(r1.next_u128(), r2.next_u128());
    }

    #[test]
    fn cap_for_attempt_handles_large_exponents_without_overflow() {
        let policy = BackoffPolicy {
            initial: Duration::from_millis(100),
            max: Duration::from_secs(60),
            multiplier: 10,
            reset_after: Duration::from_secs(30),
            stop_on_auth_error: false,
        };
        let mut state = BackoffState {
            policy,
            attempt: 1_000,
        };
        let rng = SeededRng::new(99);
        let (_, delay) = state.next_delay(&rng);
        assert!(delay < policy.max);
    }

    #[test]
    fn cap_for_attempt_multiplier_one_is_constant_time_at_u32_max() {
        let policy = BackoffPolicy {
            initial: Duration::from_millis(250),
            max: Duration::from_secs(60),
            multiplier: 1,
            reset_after: Duration::from_secs(30),
            stop_on_auth_error: false,
        };
        let mut state = BackoffState {
            policy,
            attempt: u32::MAX,
        };
        let rng = SeededRng::new(13);
        let (attempt, delay) = state.next_delay(&rng);
        assert_eq!(attempt, u32::MAX);
        assert!(delay < policy.initial);
    }
}
