//! Fault injection rules and deterministic link impairment sampling.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use crate::rng::SimRng;

/// Impairment profile applied to a directed simulation link.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinkProfile {
    /// Fixed one-way propagation delay.
    pub base_latency: Duration,
    /// Upper bound for uniform random extra delay.
    pub jitter: Duration,
    /// Probability in `0.0..=1.0` that a packet or datagram is dropped.
    pub loss_rate: f64,
    /// Probability in `0.0..=1.0` that a packet or datagram is delayed and reordered.
    pub reorder_rate: f64,
    /// Link throughput cap in bytes per second, if limited.
    pub bandwidth_bps: Option<u64>,
    /// Drops all traffic on the link when `true`.
    pub blackhole: bool,
}

impl Default for LinkProfile {
    fn default() -> Self {
        Self {
            base_latency: Duration::ZERO,
            jitter: Duration::ZERO,
            loss_rate: 0.0,
            reorder_rate: 0.0,
            bandwidth_bps: None,
            blackhole: false,
        }
    }
}

/// Deterministic delivery outcome returned by [`FaultController::sample_delivery`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeliveryDecision {
    /// Deliver after the specified one-way delay.
    Deliver(Duration),
    /// Drop the packet or datagram.
    Drop,
    /// Deliver out of order after the specified extended delay.
    Reorder(Duration),
}

struct FaultState {
    rng: SimRng,
    default_link: LinkProfile,
    links: HashMap<String, HashMap<String, LinkProfile>>,
    partitions: HashMap<String, HashSet<String>>,
    udp_blocked: HashSet<String>,
}

impl FaultState {
    fn effective_profile(&self, from: &str, to: &str) -> LinkProfile {
        self.links
            .get(from)
            .and_then(|targets| targets.get(to))
            .copied()
            .unwrap_or(self.default_link)
    }

    fn is_partitioned(&self, from: &str, to: &str) -> bool {
        self.partitions
            .get(from)
            .is_some_and(|targets| targets.contains(to))
    }

    fn insert_partition(&mut self, from: &str, to: &str) {
        self.partitions
            .entry(from.to_owned())
            .or_default()
            .insert(to.to_owned());
    }

    fn remove_partition(&mut self, from: &str, to: &str) {
        let mut remove_key = false;
        if let Some(targets) = self.partitions.get_mut(from) {
            targets.remove(to);
            remove_key = targets.is_empty();
        }
        if remove_key {
            self.partitions.remove(from);
        }
    }

    fn sample_delay(&mut self, profile: &LinkProfile, bytes: usize) -> Duration {
        let jitter_delay = sample_jitter(&mut self.rng, profile.jitter);
        let serial_delay = serialization_delay(bytes, profile.bandwidth_bps);
        profile
            .base_latency
            .saturating_add(jitter_delay)
            .saturating_add(serial_delay)
    }

    fn sample_reorder_extra(&mut self, profile: &LinkProfile) -> Duration {
        let max_extra = profile
            .jitter
            .max(Duration::from_millis(10))
            .as_nanos()
            .min(u64::MAX as u128) as u64;
        let extra_nanos = self.rng.range_u64(1, max_extra.saturating_add(1));
        Duration::from_nanos(extra_nanos)
    }
}

/// Thread-safe, clonable fault controller shared across a simulation network.
///
/// Internal mutex guards are never held across `.await` points.
#[derive(Clone)]
pub struct FaultController {
    inner: Arc<Mutex<FaultState>>,
}

impl FaultController {
    /// Creates a new fault controller seeded deterministically from `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            inner: Arc::new(Mutex::new(FaultState {
                rng: SimRng::new(seed),
                default_link: LinkProfile::default(),
                links: HashMap::new(),
                partitions: HashMap::new(),
                udp_blocked: HashSet::new(),
            })),
        }
    }

    /// Sets the fallback profile for links without an explicit override.
    pub fn set_default_link(&self, profile: LinkProfile) {
        self.lock_state().default_link = profile;
    }

    /// Configures a directed link profile from `from` to `to`.
    ///
    /// Opposite directions are configured independently to model asymmetric links.
    pub fn set_link(&self, from: impl Into<String>, to: impl Into<String>, profile: LinkProfile) {
        self.lock_state()
            .links
            .entry(from.into())
            .or_default()
            .insert(to.into(), profile);
    }

    /// Returns the effective [`LinkProfile`] for traffic from `from` to `to`.
    #[must_use]
    pub fn link_profile(&self, from: &str, to: &str) -> LinkProfile {
        self.lock_state().effective_profile(from, to)
    }

    /// Blocks traffic in both directions between `a` and `b`.
    pub fn partition(&self, a: &str, b: &str) {
        let mut state = self.lock_state();
        state.insert_partition(a, b);
        state.insert_partition(b, a);
    }

    /// Blocks traffic only from `from` to `to`.
    pub fn partition_one_way(&self, from: &str, to: &str) {
        self.lock_state().insert_partition(from, to);
    }

    /// Removes any partition in either direction between `a` and `b`.
    pub fn heal(&self, a: &str, b: &str) {
        let mut state = self.lock_state();
        state.remove_partition(a, b);
        state.remove_partition(b, a);
    }

    /// Marks whether UDP datagrams to or from `node` are blocked.
    pub fn set_udp_blocked(&self, node: &str, blocked: bool) {
        let mut state = self.lock_state();
        if blocked {
            state.udp_blocked.insert(node.to_owned());
        } else {
            state.udp_blocked.remove(node);
        }
    }

    /// Returns `true` if UDP datagrams are blocked for `node`.
    #[must_use]
    pub fn is_udp_blocked(&self, node: &str) -> bool {
        self.lock_state().udp_blocked.contains(node)
    }

    /// Returns `true` if a partition or blackhole blocks traffic from `from` to `to`.
    #[must_use]
    pub fn is_blocked(&self, from: &str, to: &str) -> bool {
        let state = self.lock_state();
        state.is_partitioned(from, to) || state.effective_profile(from, to).blackhole
    }

    /// Samples a deterministic delivery outcome for a transfer of `bytes` from `from` to `to`.
    #[must_use]
    pub fn sample_delivery(
        &self,
        from: &str,
        to: &str,
        bytes: usize,
        is_datagram: bool,
    ) -> DeliveryDecision {
        let mut state = self.lock_state();
        let profile = state.effective_profile(from, to);

        if state.is_partitioned(from, to) || profile.blackhole {
            return DeliveryDecision::Drop;
        }
        if is_datagram && (state.udp_blocked.contains(from) || state.udp_blocked.contains(to)) {
            return DeliveryDecision::Drop;
        }
        if state.rng.chance(profile.loss_rate) {
            return DeliveryDecision::Drop;
        }

        let base_delay = state.sample_delay(&profile, bytes);
        if state.rng.chance(profile.reorder_rate) {
            let extra = state.sample_reorder_extra(&profile);
            return DeliveryDecision::Reorder(base_delay.saturating_add(extra));
        }

        DeliveryDecision::Deliver(base_delay)
    }

    /// Atomically checks link reachability and samples a reliable stream write delay.
    ///
    /// Returns `None` when partitioned or blackholed. Simulated packet loss adds a
    /// retransmission stall while preserving propagation and serialization delay.
    #[must_use]
    pub fn sample_stream_write(&self, from: &str, to: &str, bytes: usize) -> Option<Duration> {
        let mut state = self.lock_state();
        let profile = state.effective_profile(from, to);

        if state.is_partitioned(from, to) || profile.blackhole {
            return None;
        }

        let base_delay = state.sample_delay(&profile, bytes);
        if state.rng.chance(profile.loss_rate) {
            return Some(base_delay.max(Duration::from_millis(1)));
        }
        if state.rng.chance(profile.reorder_rate) {
            let extra = state.sample_reorder_extra(&profile);
            return Some(base_delay.saturating_add(extra));
        }

        Some(base_delay)
    }

    fn lock_state(&self) -> MutexGuard<'_, FaultState> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

fn sample_jitter(rng: &mut SimRng, jitter: Duration) -> Duration {
    if jitter.is_zero() {
        return Duration::ZERO;
    }
    let max_nanos = jitter.as_nanos().min(u64::MAX as u128) as u64;
    let offset = rng.range_u64(0, max_nanos.saturating_add(1));
    Duration::from_nanos(offset)
}

fn serialization_delay(bytes: usize, bandwidth_bps: Option<u64>) -> Duration {
    let Some(bps) = bandwidth_bps.filter(|&rate| rate > 0) else {
        return Duration::ZERO;
    };
    let nanos = (bytes as u128)
        .saturating_mul(1_000_000_000u128)
        .checked_div(u128::from(bps))
        .unwrap_or(0);
    Duration::from_nanos(nanos.min(u64::MAX as u128) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_sampling_matches_for_same_seed() {
        let profile = LinkProfile {
            base_latency: Duration::from_millis(5),
            jitter: Duration::from_millis(3),
            loss_rate: 0.25,
            reorder_rate: 0.2,
            bandwidth_bps: Some(100_000),
            blackhole: false,
        };
        let a = FaultController::new(12345);
        let b = FaultController::new(12345);
        a.set_default_link(profile);
        b.set_default_link(profile);

        for i in 0..100 {
            let da = a.sample_delivery("n1", "n2", 512 + i, true);
            let db = b.sample_delivery("n1", "n2", 512 + i, true);
            assert_eq!(da, db);
        }
    }

    #[test]
    fn asymmetric_partition_and_heal() {
        let faults = FaultController::new(1);
        faults.partition_one_way("a", "b");
        assert!(faults.is_blocked("a", "b"));
        assert!(!faults.is_blocked("b", "a"));
        assert_eq!(faults.sample_stream_write("a", "b", 64), None);
        assert_eq!(
            faults.sample_stream_write("b", "a", 64),
            Some(Duration::ZERO)
        );

        faults.heal("a", "b");
        assert!(!faults.is_blocked("a", "b"));
    }

    #[test]
    fn udp_blocked_only_drops_datagrams() {
        let faults = FaultController::new(2);
        faults.set_udp_blocked("edge", true);
        assert!(faults.is_udp_blocked("edge"));
        assert_eq!(
            faults.sample_delivery("edge", "core", 100, true),
            DeliveryDecision::Drop
        );
        assert_eq!(
            faults.sample_delivery("edge", "core", 100, false),
            DeliveryDecision::Deliver(Duration::ZERO)
        );
        faults.set_udp_blocked("edge", false);
        assert!(!faults.is_udp_blocked("edge"));
    }

    #[test]
    fn bandwidth_pacing_preserves_delay_under_loss() {
        let faults = FaultController::new(3);
        faults.set_link(
            "tx",
            "rx",
            LinkProfile {
                loss_rate: 1.0,
                bandwidth_bps: Some(100 * 1024),
                ..LinkProfile::default()
            },
        );
        let delay = faults.sample_stream_write("tx", "rx", 100 * 1024);
        assert_eq!(delay, Some(Duration::from_secs(1)));
    }
}
