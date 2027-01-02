//! Unit tests for storm admission control and token-bucket rate limiting.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr};

use super::*;

fn sock_peer(ip: IpAddr, port: u16) -> PeerAddr {
    PeerAddr::Socket(SocketAddr::new(ip, port))
}

#[test]
fn config_validation_rejects_invalid_limits() {
    let bad_burst = AdmissionConfig {
        global: RateLimitConfig {
            rate_per_sec: 10,
            burst: 0,
        },
        ..AdmissionConfig::default()
    };
    assert!(bad_burst.validate().is_err());

    let bad_ips = AdmissionConfig {
        max_tracked_ips: 0,
        ..AdmissionConfig::default()
    };
    assert!(bad_ips.validate().is_err());

    let bad_ttl = AdmissionConfig {
        stale_entry_ttl: Duration::ZERO,
        ..AdmissionConfig::default()
    };
    assert!(bad_ttl.validate().is_err());
}

#[test]
fn ip_rate_key_normalizes_ipv4_mapped_v6() {
    let v4 = sock_peer(IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)), 1234);
    let mapped = sock_peer(
        IpAddr::V6(Ipv4Addr::new(10, 0, 0, 1).to_ipv6_mapped()),
        5678,
    );
    assert_eq!(
        IpRateKey::from_peer_addr(&v4),
        IpRateKey::from_peer_addr(&mapped)
    );

    let v6 = sock_peer(IpAddr::V6(Ipv6Addr::LOCALHOST), 443);
    assert_eq!(
        IpRateKey::from_peer_addr(&v6),
        IpRateKey::Socket(IpAddr::V6(Ipv6Addr::UNSPECIFIED))
    );

    let same_prefix_a = sock_peer(
        IpAddr::V6("2001:db8:1:2::1".parse::<Ipv6Addr>().unwrap()),
        443,
    );
    let same_prefix_b = sock_peer(
        IpAddr::V6(
            "2001:db8:1:2:ffff:ffff:ffff:ffff"
                .parse::<Ipv6Addr>()
                .unwrap(),
        ),
        443,
    );
    let other_prefix = sock_peer(
        IpAddr::V6("2001:db8:1:3::1".parse::<Ipv6Addr>().unwrap()),
        443,
    );
    assert_eq!(
        IpRateKey::from_peer_addr(&same_prefix_a),
        IpRateKey::from_peer_addr(&same_prefix_b)
    );
    assert_ne!(
        IpRateKey::from_peer_addr(&same_prefix_a),
        IpRateKey::from_peer_addr(&other_prefix)
    );
    assert_eq!(
        IpRateKey::from_peer_addr(&PeerAddr::Unix(None)),
        IpRateKey::Unix
    );
    assert_eq!(
        IpRateKey::from_peer_addr(&PeerAddr::Sim("n1".into())),
        IpRateKey::Sim
    );
}

#[test]
fn token_bucket_refill_has_zero_drift() {
    let t0 = Instant::now();
    let cfg = RateLimitConfig {
        rate_per_sec: 3,
        burst: 3,
    };
    let mut bucket = TokenBucket::new(cfg.burst, t0);
    assert!(bucket.try_take(cfg, t0));
    assert!(bucket.try_take(cfg, t0));
    assert!(bucket.try_take(cfg, t0));
    assert!(!bucket.try_take(cfg, t0));

    // 3 * 333_333_334 ns = 1_000_000_002 ns => exactly 3 tokens accumulated.
    let step = Duration::from_nanos(333_333_334);
    assert!(bucket.try_take(cfg, t0 + step));
    assert!(bucket.try_take(cfg, t0 + step * 2));
    assert!(bucket.try_take(cfg, t0 + step * 3));
    assert!(!bucket.try_take(cfg, t0 + step * 3));
}

#[test]
fn abusive_ip_does_not_exhaust_global_and_global_reject_refunds_ip() {
    let cfg = AdmissionConfig {
        global: RateLimitConfig {
            rate_per_sec: 1,
            burst: 2,
        },
        per_ip: RateLimitConfig {
            rate_per_sec: 1,
            burst: 1,
        },
        max_inflight_handshakes: 8,
        ..AdmissionConfig::default()
    };
    let ctl = AdmissionController::new(cfg).unwrap();
    let t0 = Instant::now();
    let bad_ip = sock_peer(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)), 1000);
    let good_ip = sock_peer(IpAddr::V4(Ipv4Addr::new(198, 51, 100, 1)), 1000);
    let third_ip = sock_peer(IpAddr::V4(Ipv4Addr::new(203, 0, 113, 1)), 1000);

    let _p1 = ctl.try_admit_pre_auth(&bad_ip, t0).unwrap();
    assert_eq!(
        ctl.try_admit_pre_auth(&bad_ip, t0).unwrap_err(),
        "per_ip_rate_limit"
    );
    let _p2 = ctl.try_admit_pre_auth(&good_ip, t0).unwrap();
    assert_eq!(
        ctl.try_admit_pre_auth(&third_ip, t0).unwrap_err(),
        "global_rate_limit"
    );

    // third_ip was refunded when global rejected, so it passes once global refills.
    let _p3 = ctl
        .try_admit_pre_auth(&third_ip, t0 + Duration::from_secs(1))
        .unwrap();
}

#[test]
fn handshake_semaphore_bounds_inflight_attempts() {
    let t0 = Instant::now();
    let cfg = AdmissionConfig {
        global: RateLimitConfig::disabled(),
        per_ip: RateLimitConfig::disabled(),
        per_peer: RateLimitConfig::disabled(),
        max_inflight_handshakes: 2,
        ..AdmissionConfig::default()
    };
    let ctl = AdmissionController::new(cfg).unwrap();
    let ip = sock_peer(IpAddr::V4(Ipv4Addr::LOCALHOST), 9000);
    let p1 = ctl.try_admit_pre_auth(&ip, t0).unwrap();
    let _p2 = ctl.try_admit_pre_auth(&ip, t0).unwrap();
    assert_eq!(ctl.inflight_handshakes(), 2);
    assert_eq!(
        ctl.try_admit_pre_auth(&ip, t0).unwrap_err(),
        "max_inflight_handshakes"
    );
    drop(p1);
    assert_eq!(ctl.inflight_handshakes(), 1);
    let _p3 = ctl.try_admit_pre_auth(&ip, t0).unwrap();
}

#[test]
fn bounded_tracker_evicts_stale_and_fails_closed_when_fresh() {
    let t0 = Instant::now();
    let cfg = AdmissionConfig {
        global: RateLimitConfig::disabled(),
        per_ip: RateLimitConfig::disabled(),
        per_peer: RateLimitConfig {
            rate_per_sec: 1,
            burst: 1,
        },
        max_tracked_peers: 2,
        stale_entry_ttl: Duration::from_secs(5),
        ..AdmissionConfig::default()
    };
    let ctl = AdmissionController::new(cfg).unwrap();
    let p1 = PeerId::from_spki_sha256([1; 32]);
    let p2 = PeerId::from_spki_sha256([2; 32]);
    let p3 = PeerId::from_spki_sha256([3; 32]);

    ctl.try_admit_peer(p1, t0).unwrap();
    ctl.try_admit_peer(p2, t0 + Duration::from_secs(2)).unwrap();
    assert_eq!(ctl.per_peer.len(), 2);
    assert_eq!(
        ctl.try_admit_peer(p3, t0 + Duration::from_secs(3))
            .unwrap_err(),
        "peer_tracker_full"
    );
    // p1 is now stale (>= 5s), so it gets swept to admit p3.
    ctl.try_admit_peer(p3, t0 + Duration::from_secs(5)).unwrap();
    assert_eq!(ctl.per_peer.len(), 2);
}
