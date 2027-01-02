use std::sync::Arc;
use std::time::Duration;

use nexar_core::NexarError;

use super::{ByteBudget, ScopedBudget};

#[tokio::test]
async fn try_new_rejects_zero_and_oversized_returns_frame_too_large() {
    assert!(matches!(
        ByteBudget::try_new(0),
        Err(NexarError::InvalidConfig(_))
    ));
    let budget = ByteBudget::new(1024);
    assert!(matches!(
        budget.reserve(1025).await,
        Err(NexarError::FrameTooLarge {
            len: 1025,
            max: 1024
        })
    ));
    assert!(matches!(
        budget.try_reserve(2048),
        Err(NexarError::FrameTooLarge {
            len: 2048,
            max: 1024
        })
    ));
}

#[tokio::test]
async fn backpressure_waits_and_is_cancel_safe() {
    let budget = ByteBudget::new(100);
    let g1 = budget.try_reserve(80).unwrap();
    assert_eq!(g1.bytes(), 80);
    assert_eq!(budget.available_bytes(), 20);
    assert_eq!(budget.inflight_bytes(), 80);
    assert!(matches!(
        budget.try_reserve(30),
        Err(NexarError::Backpressure {
            limit: "byte_budget"
        })
    ));

    // Cancel a pending reservation before capacity returns.
    let cancelled = tokio::time::timeout(Duration::from_millis(30), budget.reserve(50)).await;
    assert!(cancelled.is_err());
    assert_eq!(budget.available_bytes(), 20);

    drop(g1);
    assert_eq!(budget.available_bytes(), 100);
    let g2 = budget.reserve(100).await.unwrap();
    assert_eq!(budget.available_bytes(), 0);
    drop(g2);
}

#[tokio::test]
async fn close_wakes_waiters_with_closed() {
    let budget = Arc::new(ByteBudget::new(64));
    let held = budget.reserve(64).await.unwrap();
    let b2 = Arc::clone(&budget);
    let waiter = tokio::spawn(async move { b2.reserve(16).await.err() });
    tokio::time::sleep(Duration::from_millis(20)).await;
    budget.close();
    assert!(budget.is_closed());
    let err = waiter.await.unwrap();
    assert!(matches!(err, Some(NexarError::Closed)));
    drop(held);
    assert!(matches!(budget.try_reserve(1), Err(NexarError::Closed)));
}

#[tokio::test]
async fn four_gib_budget_scales_without_overflow() {
    let four_gib = 4u64 * 1024 * 1024 * 1024;
    let budget = ByteBudget::try_new(four_gib).unwrap();
    assert!(budget.quantum() >= 2);
    let g = budget.reserve(four_gib).await.unwrap();
    assert_eq!(budget.available_bytes(), 0);
    drop(g);
    assert_eq!(budget.available_bytes(), four_gib);
}

#[tokio::test]
async fn scoped_budget_enforces_conn_then_global_without_leak() {
    let global = Arc::new(ByteBudget::new(150));
    let c1 = Arc::new(ByteBudget::new(100));
    let c2 = Arc::new(ByteBudget::new(100));
    let s1 = ScopedBudget::new(Arc::clone(&global), Arc::clone(&c1));
    let s2 = ScopedBudget::new(Arc::clone(&global), Arc::clone(&c2));

    let g1 = s1.try_reserve(100).unwrap();
    // c2 has room, global only has 50 -> try_reserve fails without leaking c2.
    assert!(matches!(
        s2.try_reserve(80),
        Err(NexarError::Backpressure {
            limit: "byte_budget"
        })
    ));
    assert_eq!(c2.available_bytes(), 100);
    assert_eq!(global.available_bytes(), 50);

    let waiter = tokio::spawn({
        let s2 = s2.clone();
        async move { s2.reserve(80).await.unwrap() }
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    drop(g1);
    let g2 = waiter.await.unwrap();
    assert_eq!(g2.bytes(), 80);
    drop(g2);
    assert_eq!(global.available_bytes(), 150);
    assert_eq!(c1.available_bytes(), 100);
    assert_eq!(c2.available_bytes(), 100);
}
