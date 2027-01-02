//! Unit tests for [`OutboundScheduler`].

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use nexar_core::{NexarError, Priority, TrafficClass};

use super::{OutboundScheduler, SchedulerConfig};

#[test]
fn config_validation_rejects_zero_values() {
    let bad_bytes = SchedulerConfig {
        max_inflight_bytes: 0,
        ..Default::default()
    };
    assert!(matches!(
        OutboundScheduler::new(bad_bytes),
        Err(NexarError::InvalidConfig(_))
    ));

    let mut bad_weight = SchedulerConfig::default();
    bad_weight.class_weights[TrafficClass::Bulk.as_index()] = 0;
    assert!(matches!(
        OutboundScheduler::new(bad_weight),
        Err(NexarError::InvalidConfig(_))
    ));
}

#[tokio::test]
async fn frame_too_large_and_zero_byte_permit() {
    let sched = OutboundScheduler::new(SchedulerConfig {
        max_inflight_bytes: 100,
        class_weights: [1, 1, 1, 1],
    })
    .unwrap();

    let err = sched
        .reserve(TrafficClass::Data, Priority::NORMAL, 101)
        .await
        .err()
        .unwrap();
    assert!(matches!(
        err,
        NexarError::FrameTooLarge { len: 101, max: 100 }
    ));

    let zero = sched
        .reserve(TrafficClass::Control, Priority::CRITICAL, 0)
        .await
        .unwrap();
    assert_eq!(zero.bytes(), 0);
    assert_eq!(zero.class(), TrafficClass::Control);
    assert_eq!(zero.priority(), Priority::CRITICAL);
    assert_eq!(sched.inflight_bytes(), 0);
}

#[tokio::test]
async fn strict_preemption_prioritizes_critical_and_control() {
    let sched = OutboundScheduler::new(SchedulerConfig {
        max_inflight_bytes: 100,
        class_weights: [1, 1, 1, 1],
    })
    .unwrap();

    let blocker = sched
        .reserve(TrafficClass::Bulk, Priority::BULK, 100)
        .await
        .unwrap();

    let order = Arc::new(Mutex::new(Vec::new()));
    let mut handles = Vec::new();

    for (label, class, prio) in [
        ("bulk", TrafficClass::Bulk, Priority::BULK),
        ("normal", TrafficClass::Data, Priority::NORMAL),
        ("control", TrafficClass::Control, Priority::CONTROL),
        ("critical", TrafficClass::Control, Priority::CRITICAL),
    ] {
        let s = sched.clone();
        let o = Arc::clone(&order);
        handles.push(tokio::spawn(async move {
            let permit = s.reserve(class, prio, 100).await.unwrap();
            o.lock().unwrap().push(label);
            drop(permit);
        }));
        tokio::task::yield_now().await;
    }

    assert_eq!(sched.waiting_count(), 4);
    drop(blocker);

    for handle in handles {
        handle.await.unwrap();
    }

    let got = order.lock().unwrap().clone();
    assert_eq!(got[0], "critical");
    assert_eq!(got[1], "control");
    assert_eq!(sched.inflight_bytes(), 0);
    assert_eq!(sched.waiting_count(), 0);
}

#[tokio::test]
async fn strict_waiter_prevents_small_lower_tier_starvation() {
    let sched = OutboundScheduler::new(SchedulerConfig {
        max_inflight_bytes: 100,
        class_weights: [1, 1, 1, 1],
    })
    .unwrap();

    let held = sched
        .reserve(TrafficClass::Bulk, Priority::BULK, 60)
        .await
        .unwrap();

    let s1 = sched.clone();
    let crit = tokio::spawn(async move {
        let _p = s1
            .reserve(TrafficClass::Control, Priority::CRITICAL, 80)
            .await
            .unwrap();
    });
    tokio::task::yield_now().await;

    let s2 = sched.clone();
    let bulk = tokio::spawn(async move {
        let _p = s2
            .reserve(TrafficClass::Bulk, Priority::BULK, 10)
            .await
            .unwrap();
    });
    tokio::task::yield_now().await;

    // 40 bytes are free, but CRITICAL needs 80 so small BULK must wait behind it.
    assert_eq!(sched.waiting_count(), 2);
    assert_eq!(sched.inflight_bytes(), 60);

    drop(held);
    tokio::time::timeout(Duration::from_secs(2), async {
        crit.await.unwrap();
        bulk.await.unwrap();
    })
    .await
    .unwrap();
    assert_eq!(sched.inflight_bytes(), 0);
}

#[tokio::test]
async fn wdrr_favors_higher_weight_tiers() {
    let sched = OutboundScheduler::new(SchedulerConfig {
        max_inflight_bytes: 100,
        class_weights: [1, 1, 1, 1],
    })
    .unwrap();
    let blocker = sched
        .reserve(TrafficClass::Data, Priority::NORMAL, 100)
        .await
        .unwrap();

    let seq = Arc::new(Mutex::new(Vec::new()));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let s = sched.clone();
        let seq_c = Arc::clone(&seq);
        handles.push(tokio::spawn(async move {
            let _p = s
                .reserve(TrafficClass::Data, Priority::INTERACTIVE, 100)
                .await
                .unwrap();
            seq_c.lock().unwrap().push("I");
        }));
        let s = sched.clone();
        let seq_c = Arc::clone(&seq);
        handles.push(tokio::spawn(async move {
            let _p = s
                .reserve(TrafficClass::Data, Priority::BULK, 100)
                .await
                .unwrap();
            seq_c.lock().unwrap().push("B");
        }));
    }
    tokio::task::yield_now().await;
    drop(blocker);

    for h in handles {
        h.await.unwrap();
    }

    let first_eight = seq.lock().unwrap()[..8].to_vec();
    let interactive_count = first_eight.iter().filter(|&&t| t == "I").count();
    let bulk_count = first_eight.iter().filter(|&&t| t == "B").count();
    assert!(
        interactive_count > bulk_count,
        "expected INTERACTIVE to outweigh BULK, got {first_eight:?}"
    );
    assert_eq!(sched.inflight_bytes(), 0);
}

#[tokio::test]
async fn cancel_safety_never_leaks_bytes() {
    let sched = OutboundScheduler::new(SchedulerConfig {
        max_inflight_bytes: 100,
        class_weights: [1, 1, 1, 1],
    })
    .unwrap();

    let held = sched
        .reserve(TrafficClass::Data, Priority::NORMAL, 100)
        .await
        .unwrap();

    let s = sched.clone();
    let timed = tokio::time::timeout(
        Duration::from_millis(15),
        s.reserve(TrafficClass::Control, Priority::CRITICAL, 100),
    )
    .await;
    assert!(timed.is_err());
    assert_eq!(sched.waiting_count(), 0);

    // Rapid concurrent cancel storm right as permits drop.
    let mut handles = Vec::new();
    for _ in 0..64 {
        let s = sched.clone();
        handles.push(tokio::spawn(async move {
            let _ = tokio::time::timeout(
                Duration::from_millis(1),
                s.reserve(TrafficClass::Data, Priority::NORMAL, 50),
            )
            .await;
        }));
    }
    tokio::task::yield_now().await;
    drop(held);
    for h in handles {
        h.await.unwrap();
    }

    assert_eq!(sched.inflight_bytes(), 0);
    assert_eq!(sched.waiting_count(), 0);

    let full = sched
        .reserve(TrafficClass::Data, Priority::NORMAL, 100)
        .await
        .unwrap();
    assert_eq!(full.bytes(), 100);
}

#[tokio::test]
async fn close_wakes_all_waiters() {
    let sched = OutboundScheduler::new(SchedulerConfig {
        max_inflight_bytes: 100,
        class_weights: [1, 1, 1, 1],
    })
    .unwrap();

    let _held = sched
        .reserve(TrafficClass::Data, Priority::NORMAL, 100)
        .await
        .unwrap();

    let s = sched.clone();
    let waiter =
        tokio::spawn(async move { s.reserve(TrafficClass::Bulk, Priority::BULK, 50).await });
    tokio::task::yield_now().await;
    assert_eq!(sched.waiting_count(), 1);

    sched.close();
    assert!(sched.is_closed());
    assert!(matches!(waiter.await.unwrap(), Err(NexarError::Closed)));
    assert!(matches!(
        sched
            .reserve(TrafficClass::Control, Priority::CRITICAL, 1)
            .await,
        Err(NexarError::Closed)
    ));
}
