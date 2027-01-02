//! Unit tests for the bounded per-endpoint LRU/TTL transport cache.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::net::{Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use nexar_core::{DialTarget, TransportKind};

use super::{CacheKey, EndpointCache};

fn socket_key(host: &str, port: u16) -> CacheKey {
    let target = DialTarget::Socket {
        addr: SocketAddr::from((Ipv4Addr::LOCALHOST, port)),
        server_name: host.into(),
    };
    CacheKey::from_target(&target).unwrap()
}

#[test]
fn key_normalization_and_non_socket_filtering() {
    let upper = socket_key("Server.Nexar.LOCAL", 4433);
    let lower = socket_key("server.nexar.local", 4433);
    assert_eq!(upper, lower);

    let host_upper = CacheKey::from_target(&DialTarget::Host {
        host: "API.Example.COM".into(),
        port: 443,
    })
    .unwrap();
    let host_lower = CacheKey::from_target(&DialTarget::Host {
        host: "api.example.com".into(),
        port: 443,
    })
    .unwrap();
    assert_eq!(host_upper, host_lower);

    assert!(CacheKey::from_target(&DialTarget::Unix(PathBuf::from("/tmp/x.sock"))).is_none());
    assert!(CacheKey::from_target(&DialTarget::Sim("node-a".into())).is_none());
}

#[test]
fn ttl_expiration_removes_entry_on_lookup_and_probe() {
    let cache = EndpointCache::new(16, Duration::from_secs(10));
    let key = socket_key("peer.local", 5000);
    let t0 = Instant::now();
    cache.record(key.clone(), TransportKind::TcpTls, t0);
    assert_eq!(
        cache.lookup(&key, t0 + Duration::from_secs(9)),
        Some(TransportKind::TcpTls)
    );
    assert_eq!(cache.lookup(&key, t0 + Duration::from_secs(10)), None);
    assert!(cache.is_empty());

    cache.record(key.clone(), TransportKind::TcpTls, t0);
    assert!(
        cache
            .try_begin_probe(&key, t0 + Duration::from_secs(10), Duration::from_secs(1))
            .is_none()
    );
    assert!(cache.is_empty());
}

#[test]
fn lru_eviction_keeps_recently_used_entries() {
    let cache = EndpointCache::new(2, Duration::from_secs(60));
    let k1 = socket_key("a.local", 1);
    let k2 = socket_key("b.local", 2);
    let k3 = socket_key("c.local", 3);
    let t0 = Instant::now();

    cache.record(k1.clone(), TransportKind::Quic, t0);
    cache.record(k2.clone(), TransportKind::TcpTls, t0);
    assert_eq!(cache.len(), 2);

    // Touch k1 so k2 becomes the least-recently-used entry.
    assert_eq!(cache.lookup(&k1, t0), Some(TransportKind::Quic));
    cache.record(k3.clone(), TransportKind::Http2Tunnel, t0);
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.lookup(&k1, t0), Some(TransportKind::Quic));
    assert_eq!(cache.lookup(&k2, t0), None);
    assert_eq!(cache.lookup(&k3, t0), Some(TransportKind::Http2Tunnel));
}

#[test]
fn probe_guard_prevents_storms_and_clears_on_drop_or_panic() {
    let cache = EndpointCache::new(8, Duration::from_secs(300));
    let key = socket_key("probe.local", 4433);
    let t0 = Instant::now();
    let interval = Duration::from_secs(30);
    cache.record(key.clone(), TransportKind::TcpTls, t0);

    // Too early after initial record.
    assert!(
        cache
            .try_begin_probe(&key, t0 + Duration::from_secs(10), interval)
            .is_none()
    );

    let guard = cache
        .try_begin_probe(&key, t0 + interval, interval)
        .expect("probe should start after interval");
    // Concurrent probe rejected while guard is held even well after interval.
    assert!(
        cache
            .try_begin_probe(&key, t0 + interval * 3, interval)
            .is_none()
    );
    drop(guard);

    // Still suppressed within interval after probe start.
    assert!(
        cache
            .try_begin_probe(&key, t0 + interval + Duration::from_secs(1), interval)
            .is_none()
    );

    // Panic unwind still releases probe_in_flight.
    let t_panic = t0 + interval * 2;
    let cache_clone = cache.clone();
    let key_clone = key.clone();
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _g = cache_clone
            .try_begin_probe(&key_clone, t_panic, interval)
            .expect("probe should start");
        panic!("simulated cancel/panic");
    }));
    assert!(panicked.is_err());

    // After another interval, probe can begin again.
    assert!(
        cache
            .try_begin_probe(&key, t_panic + interval, interval)
            .is_some()
    );
}

#[test]
fn stale_probe_guard_does_not_clear_new_entry_probe() {
    let cache = EndpointCache::new(8, Duration::from_secs(60));
    let key = socket_key("gen.local", 4433);
    let t0 = Instant::now();
    let interval = Duration::from_secs(10);

    cache.record(key.clone(), TransportKind::TcpTls, t0);
    let old_guard = cache
        .try_begin_probe(&key, t0 + interval, interval)
        .unwrap();

    cache.invalidate(&key);
    cache.record(key.clone(), TransportKind::TcpTls, t0 + interval);
    let new_guard = cache
        .try_begin_probe(&key, t0 + interval * 2, interval)
        .unwrap();

    drop(old_guard);
    // New probe must still block concurrent probes.
    assert!(
        cache
            .try_begin_probe(&key, t0 + interval * 4, interval)
            .is_none()
    );
    drop(new_guard);
    assert!(
        cache
            .try_begin_probe(&key, t0 + interval * 4, interval)
            .is_some()
    );
}

#[test]
fn invalidate_if_preserves_newer_transport_kind() {
    let cache = EndpointCache::new(8, Duration::from_secs(60));
    let key = socket_key("cas.local", 4433);
    let t0 = Instant::now();

    cache.record(key.clone(), TransportKind::Quic, t0);
    cache.invalidate_if(&key, TransportKind::TcpTls);
    assert_eq!(cache.lookup(&key, t0), Some(TransportKind::Quic));

    cache.invalidate_if(&key, TransportKind::Quic);
    assert_eq!(cache.lookup(&key, t0), None);
}

#[test]
fn evict_lru_purges_expired_entries_before_live_ones() {
    let cache = EndpointCache::new(2, Duration::from_secs(10));
    let expired = socket_key("old.local", 1);
    let live = socket_key("live.local", 2);
    let fresh = socket_key("new.local", 3);
    let t0 = Instant::now();

    // Insert expired entry first, then live entry slightly later, then touch expired
    // so expired has a HIGHER last_used than live.
    cache.record(expired.clone(), TransportKind::TcpTls, t0);
    cache.record(
        live.clone(),
        TransportKind::Quic,
        t0 + Duration::from_secs(5),
    );
    assert_eq!(
        cache.lookup(&expired, t0 + Duration::from_secs(6)),
        Some(TransportKind::TcpTls)
    );

    // At t0 + 11s, expired is past TTL while live is still valid.
    cache.record(
        fresh.clone(),
        TransportKind::Http2Tunnel,
        t0 + Duration::from_secs(11),
    );
    assert_eq!(cache.len(), 2);
    assert_eq!(
        cache.lookup(&live, t0 + Duration::from_secs(11)),
        Some(TransportKind::Quic)
    );
    assert_eq!(
        cache.lookup(&fresh, t0 + Duration::from_secs(11)),
        Some(TransportKind::Http2Tunnel)
    );
    assert_eq!(cache.lookup(&expired, t0 + Duration::from_secs(11)), None);
}
