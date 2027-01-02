//! Bounded per-endpoint LRU/TTL transport cache with storm-protected re-probe guards.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use nexar_core::{DialTarget, TransportKind};

/// Normalized lookup key for cached per-endpoint transport selections.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum CacheKey {
    /// Pre-resolved socket address paired with an ASCII-lowercased TLS server name.
    Socket {
        /// Destination socket address.
        addr: SocketAddr,
        /// Lowercased TLS server name.
        server_name: String,
    },
    /// ASCII-lowercased hostname or IP literal paired with a port number.
    Host {
        /// Lowercased destination hostname or IP literal.
        host: String,
        /// Destination port number.
        port: u16,
    },
}

impl CacheKey {
    /// Builds a normalized [`CacheKey`] from `target`, returning `None` for Unix and Sim targets.
    #[must_use]
    pub fn from_target(target: &DialTarget) -> Option<Self> {
        match target {
            DialTarget::Socket { addr, server_name } => Some(Self::Socket {
                addr: *addr,
                server_name: server_name.to_ascii_lowercase(),
            }),
            DialTarget::Host { host, port } => Some(Self::Host {
                host: host.to_ascii_lowercase(),
                port: *port,
            }),
            DialTarget::Unix(_) | DialTarget::Sim(_) => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CacheEntry {
    kind: TransportKind,
    cached_at: Instant,
    last_used: u64,
    last_probe: Instant,
    probe_in_flight: bool,
    probe_token: u64,
}

struct CacheInner {
    entries: HashMap<CacheKey, CacheEntry>,
    access_counter: u64,
    probe_counter: u64,
    max_entries: usize,
    ttl: Duration,
}

impl CacheInner {
    fn next_access(&mut self) -> u64 {
        self.access_counter = self.access_counter.wrapping_add(1);
        self.access_counter
    }

    fn next_probe_token(&mut self) -> u64 {
        self.probe_counter = self.probe_counter.wrapping_add(1);
        self.probe_counter
    }

    fn is_expired(&self, entry: &CacheEntry, now: Instant) -> bool {
        now.saturating_duration_since(entry.cached_at) >= self.ttl
    }

    fn evict_lru(&mut self, now: Instant) {
        let ttl = self.ttl;
        self.entries
            .retain(|_, entry| now.saturating_duration_since(entry.cached_at) < ttl);
        if self.entries.len() < self.max_entries {
            return;
        }
        if let Some(victim) = self
            .entries
            .iter()
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(key, _)| key.clone())
        {
            self.entries.remove(&victim);
        }
    }
}

/// RAII guard that clears `probe_in_flight` on drop, including cancellation and panic unwinds.
pub struct ProbeGuard {
    inner: Arc<Mutex<CacheInner>>,
    key: CacheKey,
    token: u64,
}

impl std::fmt::Debug for ProbeGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProbeGuard")
            .field("key", &self.key)
            .finish_non_exhaustive()
    }
}

impl Drop for ProbeGuard {
    fn drop(&mut self) {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(entry) = inner.entries.get_mut(&self.key)
            && entry.probe_token == self.token
        {
            entry.probe_in_flight = false;
        }
    }
}

/// Thread-safe bounded LRU/TTL cache mapping endpoints to their last winning [`TransportKind`].
#[derive(Clone)]
pub struct EndpointCache {
    inner: Arc<Mutex<CacheInner>>,
}

impl std::fmt::Debug for EndpointCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        f.debug_struct("EndpointCache")
            .field("len", &inner.entries.len())
            .field("max_entries", &inner.max_entries)
            .field("ttl", &inner.ttl)
            .finish()
    }
}

impl EndpointCache {
    /// Creates an empty [`EndpointCache`] bounded to `max_entries` with expiration `ttl`.
    #[must_use]
    pub fn new(max_entries: usize, ttl: Duration) -> Self {
        Self {
            inner: Arc::new(Mutex::new(CacheInner {
                entries: HashMap::new(),
                access_counter: 0,
                probe_counter: 0,
                max_entries,
                ttl,
            })),
        }
    }

    /// Returns the cached [`TransportKind`] if present and not expired at `now`.
    ///
    /// Removes the entry if its TTL has elapsed.
    #[must_use]
    pub fn lookup(&self, key: &CacheKey, now: Instant) -> Option<TransportKind> {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let entry = *inner.entries.get(key)?;
        if inner.is_expired(&entry, now) {
            inner.entries.remove(key);
            return None;
        }
        let access = inner.next_access();
        if let Some(slot) = inner.entries.get_mut(key) {
            slot.last_used = access;
        }
        Some(entry.kind)
    }

    /// Records `kind` as the winning transport for `key` at `now`.
    ///
    /// Evicts the least-recently-used entry when inserting a new key at capacity.
    pub fn record(&self, key: CacheKey, kind: TransportKind, now: Instant) {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if inner.max_entries == 0 {
            return;
        }
        let access = inner.next_access();
        if let Some(entry) = inner.entries.get_mut(&key) {
            if entry.kind != kind {
                entry.kind = kind;
                entry.last_probe = now;
            }
            entry.cached_at = now;
            entry.last_used = access;
            return;
        }
        if inner.entries.len() >= inner.max_entries {
            inner.evict_lru(now);
        }
        inner.entries.insert(
            key,
            CacheEntry {
                kind,
                cached_at: now,
                last_used: access,
                last_probe: now,
                probe_in_flight: false,
                probe_token: 0,
            },
        );
    }

    /// Removes `key` from the cache if present.
    pub fn invalidate(&self, key: &CacheKey) {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        inner.entries.remove(key);
    }

    /// Removes `key` from the cache only when its current entry matches `expected`.
    pub fn invalidate_if(&self, key: &CacheKey, expected: TransportKind) {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if inner
            .entries
            .get(key)
            .is_some_and(|entry| entry.kind == expected)
        {
            inner.entries.remove(key);
        }
    }

    /// Acquires a single-flight re-probe guard for `key` when `reprobe_interval` has elapsed.
    ///
    /// Returns `None` if `key` is missing, expired, has a probe already in flight, or was probed
    /// more recently than `reprobe_interval`.
    #[must_use]
    pub fn try_begin_probe(
        &self,
        key: &CacheKey,
        now: Instant,
        reprobe_interval: Duration,
    ) -> Option<ProbeGuard> {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let entry = *inner.entries.get(key)?;
        if inner.is_expired(&entry, now) {
            inner.entries.remove(key);
            return None;
        }
        if entry.probe_in_flight {
            return None;
        }
        if now.saturating_duration_since(entry.last_probe) < reprobe_interval {
            return None;
        }
        let access = inner.next_access();
        let token = inner.next_probe_token();
        if let Some(slot) = inner.entries.get_mut(key) {
            slot.probe_in_flight = true;
            slot.last_probe = now;
            slot.last_used = access;
            slot.probe_token = token;
        }
        Some(ProbeGuard {
            inner: Arc::clone(&self.inner),
            key: key.clone(),
            token,
        })
    }

    /// Returns the number of entries currently stored in the cache.
    ///
    /// Count can include expired entries not yet lazily evicted.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entries
            .len()
    }

    /// Returns `true` when the cache stores no entries.
    ///
    /// Can return `false` when only expired entries not yet lazily evicted remain.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
#[path = "cache_tests.rs"]
mod tests;
