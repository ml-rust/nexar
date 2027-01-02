//! Integer-exact nanosecond token-bucket rate pacer for outbound streaming.

use std::time::{Duration, Instant};

use nexar_core::{NexarError, Result};

/// Maximum sleep duration clamped to avoid `Instant` overflow across platforms.
const MAX_SAFE_TIMEOUT: Duration = Duration::from_secs(86_400 * 365);
const NANOS_PER_SEC: u128 = 1_000_000_000;

/// Integer-exact token-bucket byte rate pacer.
///
/// Tracks tokens scaled by `1_000_000_000` (byte-nanoseconds) using `u128` arithmetic
/// so pacing accumulates zero floating-point drift at any rate.
#[derive(Debug, Clone)]
pub struct RatePacer {
    bytes_per_sec: u64,
    burst_bytes: u64,
    capacity_scaled: u128,
    tokens_scaled: u128,
    last_refill: Instant,
}

impl RatePacer {
    /// Creates a new [`RatePacer`] starting with a full burst bucket.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `bytes_per_sec` or `burst_bytes` is zero.
    pub fn new(bytes_per_sec: u64, burst_bytes: u64) -> Result<Self> {
        if bytes_per_sec == 0 {
            return Err(NexarError::InvalidConfig(
                "rate pacer bytes_per_sec must be greater than zero".into(),
            ));
        }
        if burst_bytes == 0 {
            return Err(NexarError::InvalidConfig(
                "rate pacer burst_bytes must be greater than zero".into(),
            ));
        }
        let capacity_scaled = u128::from(burst_bytes).saturating_mul(NANOS_PER_SEC);
        Ok(Self {
            bytes_per_sec,
            burst_bytes,
            capacity_scaled,
            tokens_scaled: capacity_scaled,
            last_refill: Instant::now(),
        })
    }

    /// Returns the configured steady-state rate in bytes per second.
    #[must_use]
    pub const fn bytes_per_sec(&self) -> u64 {
        self.bytes_per_sec
    }

    /// Returns the configured burst capacity in bytes.
    #[must_use]
    pub const fn burst_bytes(&self) -> u64 {
        self.burst_bytes
    }

    /// Waits until `bytes` tokens are available, consuming them in burst-sized quanta.
    ///
    /// Cancel-safe: tokens are deducted only after the required wait completes.
    pub async fn pace(&mut self, bytes: usize) {
        let mut remaining = u64::try_from(bytes).unwrap_or(u64::MAX);
        while remaining > 0 {
            let quantum = remaining.min(self.burst_bytes);
            let need_scaled = u128::from(quantum).saturating_mul(NANOS_PER_SEC);
            loop {
                self.refill(Instant::now());
                if self.tokens_scaled >= need_scaled {
                    self.tokens_scaled -= need_scaled;
                    break;
                }
                let deficit = need_scaled - self.tokens_scaled;
                let wait_ns = deficit.div_ceil(u128::from(self.bytes_per_sec));
                let wait_dur = Duration::from_nanos(u64::try_from(wait_ns).unwrap_or(u64::MAX))
                    .min(MAX_SAFE_TIMEOUT);
                tokio::time::sleep(wait_dur).await;
            }
            remaining = remaining.saturating_sub(quantum);
        }
    }

    fn refill(&mut self, now: Instant) {
        let elapsed = now
            .saturating_duration_since(self.last_refill)
            .min(MAX_SAFE_TIMEOUT);
        self.last_refill = now;
        let add_scaled = elapsed
            .as_nanos()
            .saturating_mul(u128::from(self.bytes_per_sec));
        self.tokens_scaled = self
            .tokens_scaled
            .saturating_add(add_scaled)
            .min(self.capacity_scaled);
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

    #[test]
    fn rejects_zero_rate_or_burst() {
        assert!(matches!(
            RatePacer::new(0, 1024),
            Err(NexarError::InvalidConfig(_))
        ));
        assert!(matches!(
            RatePacer::new(1024, 0),
            Err(NexarError::InvalidConfig(_))
        ));
    }

    #[tokio::test]
    async fn handles_request_larger_than_burst_without_deadlock() {
        let mut pacer = RatePacer::new(10 * 1024 * 1024, 16 * 1024).unwrap();
        let start = Instant::now();
        pacer.pace(64 * 1024).await;
        assert!(start.elapsed() < Duration::from_secs(2));
    }

    #[tokio::test]
    async fn zero_byte_pace_returns_immediately() {
        let mut pacer = RatePacer::new(1, 1).unwrap();
        let start = Instant::now();
        pacer.pace(0).await;
        assert!(start.elapsed() < Duration::from_millis(50));
    }
}
