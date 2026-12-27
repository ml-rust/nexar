//! Integration tests for elastic scaling (dynamic grow/shrink).

use nexar::device::CpuAdapter;
use nexar::{ElasticConfig, NexarClient};
use std::sync::Arc;

/// Helper: run allreduce on all managers' clients to verify collective works.
async fn verify_allreduce(managers: &[nexar::ElasticManager], expected_world: u32) {
    use nexar::DataType;
    use nexar::ReduceOp;

    let n = managers.len();
    assert_eq!(n as u32, expected_world);

    // Each rank contributes [1.0, 2.0, 3.0, 4.0].
    // After allreduce sum, expect [N, 2N, 3N, 4N].
    let count = 4usize;
    let mut handles = Vec::new();

    for m in managers {
        let client = m.client();
        let world = expected_world;
        handles.push(tokio::spawn(async move {
            let client = client.lock().await;
            let mut data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
            let ptr = data.as_mut_ptr() as u64;
            unsafe {
                client
                    .all_reduce(ptr, count, DataType::F32, ReduceOp::Sum)
                    .await
                    .unwrap();
            }
            let expected: Vec<f32> = vec![
                world as f32,
                2.0 * world as f32,
                3.0 * world as f32,
                4.0 * world as f32,
            ];
            assert_eq!(data, expected, "allreduce mismatch");
        }));
    }

    for h in handles {
        h.await.unwrap();
    }
}

#[tokio::test]
async fn test_elastic_bootstrap_and_barrier() {
    let adapter = Arc::new(CpuAdapter::new());
    let config = nexar::NexarConfig::default();

    let bootstrap = NexarClient::bootstrap_elastic(4, ElasticConfig::default(), config, adapter)
        .await
        .unwrap();

    assert_eq!(bootstrap.managers.len(), 4);

    // Verify all managers have correct rank/world_size.
    for (i, m) in bootstrap.managers.iter().enumerate() {
        let client = m.client();
        let c = client.lock().await;
        assert_eq!(c.rank() as usize, i);
        assert_eq!(c.world_size(), 4);
    }

    // Run allreduce to verify the cluster works.
    verify_allreduce(&bootstrap.managers, 4).await;
}

#[tokio::test]
async fn test_elastic_noop_checkpoint() {
    let adapter = Arc::new(CpuAdapter::new());
    let config = nexar::NexarConfig::default();

    let bootstrap = NexarClient::bootstrap_elastic(2, ElasticConfig::default(), config, adapter)
        .await
        .unwrap();

    // No pending changes → checkpoint should act as barrier and return None.
    let mut handles = Vec::new();
    for m in &bootstrap.managers {
        let m = m.clone();
        handles.push(tokio::spawn(async move {
            m.elastic_checkpoint().await.unwrap()
        }));
    }

    for h in handles {
        let result = h.await.unwrap();
        assert!(result.is_none(), "expected None for no-op checkpoint");
    }

    // Verify cluster still works after no-op checkpoint.
    verify_allreduce(&bootstrap.managers, 2).await;
}

/// Runs one checkpoint on every manager and returns the results in order.
async fn checkpoint_all(
    managers: &[nexar::ElasticManager],
) -> Vec<nexar::Result<Option<nexar::ElasticEvent>>> {
    let all = managers.iter().map(|m| m.elastic_checkpoint());
    let all = futures::future::join_all(all);
    tokio::time::timeout(std::time::Duration::from_secs(10), all)
        .await
        .expect("checkpoint hangs")
}

/// `asked` is the rank whose manager gets the request that rank 1 leaves.
async fn rank_1_leaves(asked: usize) {
    let config = nexar::NexarConfig {
        elastic_checkpoint_timeout: std::time::Duration::from_secs(3),
        ..Default::default()
    };
    let adapter = Arc::new(CpuAdapter::new());
    let bootstrap = NexarClient::bootstrap_elastic(3, ElasticConfig::default(), config, adapter)
        .await
        .unwrap();
    let mut managers = bootstrap.managers;

    managers[asked].remove_node(1);
    for (rank, result) in checkpoint_all(&managers).await.into_iter().enumerate() {
        let event = result.unwrap().expect("a resize");
        assert_eq!(event.left, [1]);
        assert_eq!((event.old_world_size, event.new_world_size), (3, 2));
        assert_eq!(event.new_rank, [0, 1, 1][rank]);
    }
    managers.remove(1);
    verify_allreduce(&managers, 2).await;

    // The next checkpoint has nothing left to do.
    for result in checkpoint_all(&managers).await {
        assert!(result.unwrap().is_none());
    }
}

#[tokio::test]
async fn test_elastic_leave_asked_on_rank_0() {
    rank_1_leaves(0).await;
}

#[tokio::test]
async fn test_elastic_leave_asked_on_the_leaving_rank() {
    rank_1_leaves(1).await;
}

#[tokio::test]
async fn test_max_world_size_counts_only_present_nodes() {
    let elastic = ElasticConfig {
        max_world_size: 3,
        ..ElasticConfig::default()
    };
    let adapter = Arc::new(CpuAdapter::new());
    let bootstrap =
        NexarClient::bootstrap_elastic(3, elastic, nexar::NexarConfig::default(), adapter)
            .await
            .unwrap();
    let managers = &bootstrap.managers;

    assert!(
        managers[0].add_nodes(1).await.is_err(),
        "the cluster is full"
    );

    managers[0].remove_node(1);
    checkpoint_all(managers).await;
    managers[0].add_nodes(1).await.expect("a place is free");
    assert!(
        managers[0].add_nodes(1).await.is_err(),
        "the place is taken"
    );
}
