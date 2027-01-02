use std::sync::Arc;

use nexar_core::{NexarError, TransportProfile};

use super::super::pool_config::{PoolBuilder, PoolProfile, TierConfig};
use super::{BufferPool, PooledBuf};

#[test]
fn profiles_and_transport_mapping() {
    assert_eq!(
        PoolProfile::for_transport_profile(&TransportProfile::Datacenter),
        PoolProfile::Training
    );
    assert_eq!(
        PoolProfile::for_transport_profile(&TransportProfile::Wan),
        PoolProfile::Fleet
    );
    assert_eq!(
        PoolProfile::for_transport_profile(&TransportProfile::Edge),
        PoolProfile::Edge
    );
    assert_eq!(
        PoolProfile::for_transport_profile(&TransportProfile::Custom(
            TransportProfile::Wan.tuning()
        )),
        PoolProfile::Fleet
    );

    let inf = BufferPool::with_profile(PoolProfile::Inference);
    assert!(inf.giant.is_none());
    let fleet = BufferPool::with_profile(PoolProfile::Fleet);
    assert!(fleet.giant.is_none());
    let edge = BufferPool::with_profile(PoolProfile::Edge);
    assert!(edge.giant.is_none());
    let train = BufferPool::with_profile(PoolProfile::Training);
    assert!(train.giant.is_some());
}

#[test]
fn disabled_tier_never_pools() {
    let pool = PoolBuilder::new()
        .small(TierConfig::new(0, 1024))
        .large(TierConfig::new(2, 4096))
        .huge(TierConfig::new(0, 8192))
        .giant(TierConfig::new(0, 16384))
        .build();
    let b = pool.checkout(512);
    drop(b);
    let b2 = pool.checkout(512);
    drop(b2);
    let stats = pool.stats();
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.misses, 2);
    assert_eq!(stats.returns, 0);
}

#[test]
fn recycling_stats_and_drop_reasons() {
    let pool = PoolBuilder::new()
        .small(TierConfig::new(1, 64))
        .large(TierConfig::new(1, 1024))
        .build();
    let mut b1 = pool.checkout_with_len(32);
    assert!(b1.iter().all(|&x| x == 0));
    b1[0] = 0x5A;
    let b2 = pool.checkout(32);
    drop(b1); // returned
    drop(b2); // dropped_full
    let b3 = pool.checkout(32); // hit
    assert!(b3.iter().all(|&x| x == 0));
    drop(b3); // returned

    let oversized = PooledBuf::from_vec(Vec::with_capacity(512), Arc::clone(&pool));
    drop(oversized); // 512 > 64 * 4 => dropped_oversized

    let stats = pool.stats();
    assert_eq!(stats.misses, 2);
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.returns, 2);
    assert_eq!(stats.dropped_full, 1);
    assert_eq!(stats.dropped_oversized, 1);
}

#[test]
fn into_vec_and_bytes_detach_without_returning() {
    let pool = PoolBuilder::new().small(TierConfig::new(2, 64)).build();
    let mut b = pool.checkout(4);
    b.copy_from_slice(b"test");
    assert_eq!(&b.copy_to_bytes()[..], b"test");
    let v = b.into_vec();
    assert_eq!(&v, b"test");
    assert_eq!(pool.stats().returns, 0);

    let b2 = pool.checkout(4);
    let bytes = b2.into_bytes();
    assert_eq!(bytes.len(), 4);
    assert_eq!(pool.stats().returns, 0);
}

#[test]
fn try_build_rejects_inverted_tier_capacities() {
    let err = PoolBuilder::new()
        .small(TierConfig::new(2, 4096))
        .large(TierConfig::new(2, 1024))
        .try_build();
    assert!(matches!(err, Err(NexarError::InvalidConfig(_))));

    let ok = PoolBuilder::new()
        .small(TierConfig::new(2, 1024))
        .large(TierConfig::new(2, 1024))
        .huge(TierConfig::new(1, 4096))
        .giant(TierConfig::new(0, 8192))
        .try_build();
    assert!(ok.is_ok());
}
