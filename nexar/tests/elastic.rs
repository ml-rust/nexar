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

/// Adds `count` nodes at the next checkpoint and returns every manager in rank order.
async fn grow(managers: Vec<nexar::ElasticManager>, count: u32) -> Vec<nexar::ElasticManager> {
    let before = managers.len() as u32;
    let joining = managers[0].add_nodes(count).await.unwrap();
    let joined = futures::future::join_all(joining.into_iter().map(|node| node.joined()));
    let (events, joined) = tokio::join!(checkpoint_all(&managers), joined);
    for (rank, event) in events.into_iter().enumerate() {
        let event = event.unwrap().expect("a resize");
        assert_eq!(event.new_rank as usize, rank);
        assert_eq!(event.new_world_size, before + count);
        assert_eq!(event.joined, Vec::from_iter(before..before + count));
    }
    let mut managers = managers;
    managers.extend(joined.into_iter().map(|node| node.unwrap()));
    for (rank, manager) in managers.iter().enumerate() {
        let client = manager.client();
        let client = client.lock().await;
        assert_eq!(client.rank() as usize, rank);
        assert_eq!(client.world_size() as usize, managers.len());
    }
    managers
}

async fn start(count: u32, config: nexar::NexarConfig) -> Vec<nexar::ElasticManager> {
    let adapter = Arc::new(CpuAdapter::new());
    NexarClient::bootstrap_elastic(count, ElasticConfig::default(), config, adapter)
        .await
        .unwrap()
        .managers
}

/// Shuts every node down, which needs all connections in order.
async fn stop(managers: Vec<nexar::ElasticManager>) {
    let clients = managers.into_iter().map(|manager| manager.client());
    let clients = clients.map(|client| Arc::into_inner(client).unwrap().into_inner());
    let done = futures::future::join_all(clients.map(|client| client.shutdown())).await;
    for result in done {
        result.unwrap();
    }
}

#[tokio::test]
async fn test_new_nodes_take_part_after_a_checkpoint() {
    let managers = start(2, nexar::NexarConfig::default()).await;
    // Two at once also connect to each other, and one more joins the grown cluster.
    let managers = grow(managers, 2).await;
    verify_allreduce(&managers, 4).await;
    let managers = grow(managers, 1).await;
    verify_allreduce(&managers, 5).await;
    for result in checkpoint_all(&managers).await {
        assert!(result.unwrap().is_none());
    }
    stop(managers).await;
}

#[tokio::test]
async fn test_a_node_joins_and_another_leaves_at_one_checkpoint() {
    let managers = start(3, nexar::NexarConfig::default()).await;
    let joining = managers[0].add_nodes(1).await.unwrap().remove(0);
    managers[2].remove_node(1);
    let (events, joined) = tokio::join!(checkpoint_all(&managers), joining.joined());
    for (rank, event) in events.into_iter().enumerate() {
        let event = event.unwrap().expect("a resize");
        assert_eq!((event.left, event.joined), (vec![1], vec![2]));
        assert_eq!(event.new_rank, [0, 1, 1][rank]);
        assert_eq!(event.new_world_size, 3);
    }
    let mut managers = managers;
    let gone = managers.remove(1);
    managers.push(joined.unwrap());
    verify_allreduce(&managers, 3).await;

    // The new node can ask for changes too: here for its own departure.
    managers[2].remove_node(2);
    let events = checkpoint_all(&managers).await;
    assert_eq!(events[0].as_ref().unwrap().as_ref().unwrap().left, [2]);
    let last = managers.pop();
    verify_allreduce(&managers, 2).await;
    drop((gone, last));
}

#[tokio::test]
async fn test_new_nodes_join_a_sparse_cluster_without_sidecars() {
    let config = nexar::NexarConfig {
        topology: nexar::TopologyStrategy::KRegular { degree: 2 },
        enable_tcp_bulk_sidecar: false,
        ..Default::default()
    };
    let managers = grow(start(5, config).await, 2).await;
    verify_allreduce(&managers, 7).await;
}

#[tokio::test]
async fn test_a_checkpoint_goes_on_without_a_node_that_gave_up() {
    let elastic = ElasticConfig {
        max_world_size: 3,
        ..ElasticConfig::default()
    };
    let config = nexar::NexarConfig {
        elastic_checkpoint_timeout: std::time::Duration::from_secs(2),
        ..Default::default()
    };
    let adapter = Arc::new(CpuAdapter::new());
    let managers = NexarClient::bootstrap_elastic(2, elastic, config, adapter)
        .await
        .unwrap()
        .managers;
    drop(managers[0].add_nodes(1).await.unwrap());
    for result in checkpoint_all(&managers).await {
        assert!(result.unwrap().is_none());
    }
    verify_allreduce(&managers, 2).await;
    // Its place is free again.
    let managers = grow(managers, 1).await;
    verify_allreduce(&managers, 3).await;
}

#[tokio::test]
async fn test_the_failure_of_a_new_node_is_noticed() {
    let config = nexar::NexarConfig {
        heartbeat_interval: std::time::Duration::from_millis(100),
        heartbeat_timeout: std::time::Duration::from_millis(500),
        ..Default::default()
    };
    let mut managers = grow(start(2, config).await, 1).await;
    let mut failures = managers[0].client().lock().await.failure_watch();
    drop(managers.pop());
    tokio::time::timeout(std::time::Duration::from_secs(10), failures.changed())
        .await
        .expect("nobody noticed")
        .unwrap();
    assert_eq!(*failures.borrow(), [2]);
}
