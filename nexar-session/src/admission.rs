//! Storm admission control with integer-exact token buckets and bounded tracking tables.

use std::collections::HashMap;
use std::hash::Hash;
use std::net::IpAddr;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use nexar_core::{NexarError, PeerAddr, PeerId, Result};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::time::Instant;

const NANOS_PER_SEC: u128 = 1_000_000_000;

/// Token-bucket rate limit parameters.
///
/// Setting `rate_per_sec` to `0` disables the limiter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RateLimitConfig {
    /// Sustained token refill rate per second (`0` disables this limiter).
    pub rate_per_sec: u64,
    /// Maximum burst capacity in tokens.
    pub burst: u64,
}

impl RateLimitConfig {
    /// Creates a disabled rate limiter.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            rate_per_sec: 0,
            burst: 0,
        }
    }

    /// Returns `true` if this rate limiter is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.rate_per_sec > 0
    }

    /// Checks rate-limiter invariants.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `rate_per_sec > 0` and `burst == 0`.
    pub fn validate(&self, name: &'static str) -> Result<()> {
        if self.rate_per_sec > 0 && self.burst == 0 {
            return Err(NexarError::InvalidConfig(format!(
                "{name}.burst must be greater than zero when rate_per_sec > 0"
            )));
        }
        Ok(())
    }
}

/// Action taken when a peer exceeds `max_sessions_per_peer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PerPeerLimitPolicy {
    /// Reject the new incoming session.
    #[default]
    RejectNew,
    /// Evict the peer's oldest active session to admit the new one.
    ReplaceOldest,
}

/// Storm-protection and connection-cap configuration for [`AdmissionController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmissionConfig {
    /// Global pre-authentication connection admission limit.
    pub global: RateLimitConfig,
    /// Per-source-IP pre-authentication connection admission limit.
    pub per_ip: RateLimitConfig,
    /// Per-authenticated-`PeerId` connection admission limit.
    pub per_peer: RateLimitConfig,
    /// Upper bound on tracked source IP entries.
    pub max_tracked_ips: usize,
    /// Upper bound on tracked `PeerId` entries.
    pub max_tracked_peers: usize,
    /// Idle age after which a tracked IP or `PeerId` entry can be evicted.
    pub stale_entry_ttl: Duration,
    /// Maximum concurrent in-flight session handshakes.
    pub max_inflight_handshakes: usize,
    /// Maximum concurrent active sessions across the hub.
    pub max_sessions: usize,
    /// Maximum concurrent active sessions allowed for a single `PeerId`.
    pub max_sessions_per_peer: usize,
    /// Policy applied when a peer exceeds `max_sessions_per_peer`.
    pub per_peer_policy: PerPeerLimitPolicy,
}

impl Default for AdmissionConfig {
    fn default() -> Self {
        Self {
            global: RateLimitConfig {
                rate_per_sec: 2_000,
                burst: 4_000,
            },
            per_ip: RateLimitConfig {
                rate_per_sec: 50,
                burst: 100,
            },
            per_peer: RateLimitConfig {
                rate_per_sec: 20,
                burst: 40,
            },
            max_tracked_ips: 65_536,
            max_tracked_peers: 65_536,
            stale_entry_ttl: Duration::from_secs(60),
            max_inflight_handshakes: 1_024,
            max_sessions: 100_000,
            max_sessions_per_peer: 4,
            per_peer_policy: PerPeerLimitPolicy::RejectNew,
        }
    }
}

impl AdmissionConfig {
    /// Checks all admission configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if any limit, bound, or TTL is invalid.
    pub fn validate(&self) -> Result<()> {
        self.global.validate("admission.global")?;
        self.per_ip.validate("admission.per_ip")?;
        self.per_peer.validate("admission.per_peer")?;
        if self.per_ip.is_enabled() && self.max_tracked_ips == 0 {
            return Err(NexarError::InvalidConfig(
                "admission.max_tracked_ips must be greater than zero when per_ip is enabled".into(),
            ));
        }
        if self.per_peer.is_enabled() && self.max_tracked_peers == 0 {
            return Err(NexarError::InvalidConfig(
                "admission.max_tracked_peers must be greater than zero when per_peer is enabled"
                    .into(),
            ));
        }
        if self.stale_entry_ttl.is_zero() {
            return Err(NexarError::InvalidConfig(
                "admission.stale_entry_ttl must be greater than zero".into(),
            ));
        }
        if self.max_inflight_handshakes == 0 {
            return Err(NexarError::InvalidConfig(
                "admission.max_inflight_handshakes must be greater than zero".into(),
            ));
        }
        if self.max_sessions == 0 {
            return Err(NexarError::InvalidConfig(
                "admission.max_sessions must be greater than zero".into(),
            ));
        }
        if self.max_sessions_per_peer == 0 {
            return Err(NexarError::InvalidConfig(
                "admission.max_sessions_per_peer must be greater than zero".into(),
            ));
        }
        Ok(())
    }
}

/// Normalized key used for per-source pre-authentication rate limiting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IpRateKey {
    /// IPv4 or IPv6 `/64` prefix source address (IPv4-mapped IPv6 normalized to IPv4).
    Socket(IpAddr),
    /// Local Unix domain socket peer bucket.
    Unix,
    /// In-memory simulation transport peer bucket.
    Sim,
}

impl IpRateKey {
    /// Extracts a normalized [`IpRateKey`] from a [`PeerAddr`].
    #[must_use]
    pub fn from_peer_addr(addr: &PeerAddr) -> Self {
        match addr {
            PeerAddr::Socket(sock) => {
                let ip = match sock.ip() {
                    IpAddr::V6(v6) => {
                        if let Some(v4) = v6.to_ipv4_mapped() {
                            IpAddr::V4(v4)
                        } else {
                            let [a, b, c, d, ..] = v6.segments();
                            IpAddr::V6(std::net::Ipv6Addr::new(a, b, c, d, 0, 0, 0, 0))
                        }
                    }
                    IpAddr::V4(v4) => IpAddr::V4(v4),
                };
                Self::Socket(ip)
            }
            PeerAddr::Unix(_) => Self::Unix,
            PeerAddr::Sim(_) => Self::Sim,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct TokenBucket {
    tokens: u64,
    rem_units: u128,
    last_refill: Instant,
}

impl TokenBucket {
    fn new(burst: u64, now: Instant) -> Self {
        Self {
            tokens: burst,
            rem_units: 0,
            last_refill: now,
        }
    }

    fn refill(&mut self, cfg: RateLimitConfig, now: Instant) {
        if now <= self.last_refill {
            return;
        }
        let elapsed_ns = now.saturating_duration_since(self.last_refill).as_nanos();
        self.last_refill = now;
        if self.tokens >= cfg.burst {
            self.rem_units = 0;
            return;
        }
        let acc = elapsed_ns
            .saturating_mul(u128::from(cfg.rate_per_sec))
            .saturating_add(self.rem_units);
        let added = acc / NANOS_PER_SEC;
        self.rem_units = acc % NANOS_PER_SEC;
        let added_u64 = u64::try_from(added).unwrap_or(u64::MAX);
        self.tokens = self.tokens.saturating_add(added_u64).min(cfg.burst);
        if self.tokens >= cfg.burst {
            self.rem_units = 0;
        }
    }

    fn try_take(&mut self, cfg: RateLimitConfig, now: Instant) -> bool {
        self.refill(cfg, now);
        if self.tokens == 0 {
            return false;
        }
        self.tokens -= 1;
        true
    }

    fn refund(&mut self, cfg: RateLimitConfig) {
        self.tokens = self.tokens.saturating_add(1).min(cfg.burst);
        if self.tokens >= cfg.burst {
            self.rem_units = 0;
        }
    }

    fn is_stale(&self, now: Instant, ttl: Duration) -> bool {
        now.saturating_duration_since(self.last_refill) >= ttl
    }
}

struct BucketTable<K> {
    entries: HashMap<K, TokenBucket>,
    last_sweep: Option<Instant>,
}

struct BoundedBuckets<K> {
    cfg: RateLimitConfig,
    max_entries: usize,
    stale_ttl: Duration,
    sweep_cooldown: Duration,
    table: Mutex<BucketTable<K>>,
}

impl<K: Eq + Hash> BoundedBuckets<K> {
    fn new(cfg: RateLimitConfig, max_entries: usize, stale_ttl: Duration) -> Self {
        let sweep_cooldown =
            (stale_ttl / 4).clamp(Duration::from_millis(10), Duration::from_secs(1));
        Self {
            cfg,
            max_entries,
            stale_ttl,
            sweep_cooldown,
            table: Mutex::new(BucketTable {
                entries: HashMap::new(),
                last_sweep: None,
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, BucketTable<K>> {
        self.table.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn try_take(
        &self,
        key: K,
        now: Instant,
        full_reason: &'static str,
        rate_reason: &'static str,
    ) -> std::result::Result<(), &'static str> {
        if !self.cfg.is_enabled() {
            return Ok(());
        }
        let mut table = self.lock();
        if let Some(bucket) = table.entries.get_mut(&key) {
            return if bucket.try_take(self.cfg, now) {
                Ok(())
            } else {
                Err(rate_reason)
            };
        }
        if table.entries.len() >= self.max_entries {
            let can_sweep = table
                .last_sweep
                .is_none_or(|t| now.saturating_duration_since(t) >= self.sweep_cooldown);
            if can_sweep {
                let ttl = self.stale_ttl;
                table.entries.retain(|_, bucket| !bucket.is_stale(now, ttl));
                table.last_sweep = Some(now);
            }
            if table.entries.len() >= self.max_entries {
                return Err(full_reason);
            }
        }
        let mut bucket = TokenBucket::new(self.cfg.burst, now);
        if bucket.try_take(self.cfg, now) {
            table.entries.insert(key, bucket);
            Ok(())
        } else {
            Err(rate_reason)
        }
    }

    fn refund(&self, key: &K) {
        if !self.cfg.is_enabled() {
            return;
        }
        let mut table = self.lock();
        if let Some(bucket) = table.entries.get_mut(key) {
            bucket.refund(self.cfg);
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.lock().entries.len()
    }
}

/// Storm admission controller enforcing handshake concurrency, global, per-IP, and per-`PeerId` limits.
pub struct AdmissionController {
    config: AdmissionConfig,
    handshake_sem: Arc<Semaphore>,
    global: Mutex<TokenBucket>,
    per_ip: BoundedBuckets<IpRateKey>,
    per_peer: BoundedBuckets<PeerId>,
}

impl AdmissionController {
    /// Creates a new [`AdmissionController`] after validating `config`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `config` fails validation.
    pub fn new(config: AdmissionConfig) -> Result<Self> {
        config.validate()?;
        let now = Instant::now();
        Ok(Self {
            handshake_sem: Arc::new(Semaphore::new(config.max_inflight_handshakes)),
            global: Mutex::new(TokenBucket::new(config.global.burst, now)),
            per_ip: BoundedBuckets::new(
                config.per_ip,
                config.max_tracked_ips,
                config.stale_entry_ttl,
            ),
            per_peer: BoundedBuckets::new(
                config.per_peer,
                config.max_tracked_peers,
                config.stale_entry_ttl,
            ),
            config,
        })
    }

    /// Returns the validated [`AdmissionConfig`].
    #[must_use]
    pub const fn config(&self) -> &AdmissionConfig {
        &self.config
    }

    /// Returns the number of currently active in-flight handshake permits.
    #[must_use]
    pub fn inflight_handshakes(&self) -> usize {
        self.config
            .max_inflight_handshakes
            .saturating_sub(self.handshake_sem.available_permits())
    }

    /// Checks handshake concurrency, per-IP limit, and global limit before stream-0 handshake.
    ///
    /// Checks the semaphore and per-IP bucket before debiting the global bucket so a single
    /// abusive source cannot exhaust global admission budget. Refunds the per-IP token if the
    /// global bucket rejects.
    ///
    /// # Errors
    ///
    /// Returns a static rejection reason string if any admission check denies the connection.
    pub fn try_admit_pre_auth(
        &self,
        addr: &PeerAddr,
        now: Instant,
    ) -> std::result::Result<OwnedSemaphorePermit, &'static str> {
        let permit = self
            .handshake_sem
            .clone()
            .try_acquire_owned()
            .map_err(|_| "max_inflight_handshakes")?;

        let ip_key = IpRateKey::from_peer_addr(addr);
        self.per_ip
            .try_take(ip_key, now, "ip_tracker_full", "per_ip_rate_limit")?;

        if self.config.global.is_enabled() {
            let allowed = self
                .global
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .try_take(self.config.global, now);
            if !allowed {
                self.per_ip.refund(&ip_key);
                return Err("global_rate_limit");
            }
        }
        Ok(permit)
    }

    /// Checks the per-`PeerId` token bucket after peer identity is known.
    ///
    /// # Errors
    ///
    /// Returns a static rejection reason string if the peer exceeds its rate limit or the table
    /// is full of fresh entries.
    pub fn try_admit_peer(
        &self,
        peer_id: PeerId,
        now: Instant,
    ) -> std::result::Result<(), &'static str> {
        self.per_peer
            .try_take(peer_id, now, "peer_tracker_full", "per_peer_rate_limit")
    }
}

#[cfg(test)]
#[path = "admission_tests.rs"]
mod tests;
