//! Every reducing collective against the same reduction done directly.
//!
//! Each rank holds a different value at each position, so a chunk that lands
//! on the wrong rank, an element left out and one counted twice all show.

use std::sync::Arc;

use nexar::compression::{Compressor, RandomKCompressor, TopKCompressor};
use nexar::{CpuAdapter, DataType, NexarClient, NexarConfig, ReduceOp};

const OPS: [ReduceOp; 4] = [ReduceOp::Sum, ReduceOp::Prod, ReduceOp::Min, ReduceOp::Max];
const DTYPES: [DataType; 10] = [
    DataType::F32,
    DataType::F64,
    DataType::F16,
    DataType::BF16,
    DataType::I8,
    DataType::I32,
    DataType::I64,
    DataType::U8,
    DataType::U32,
    DataType::U64,
];

/// The value `rank` holds at `index`. Small enough that every sum is exact in
/// every type, and 1 or 2 where a product stays small.
fn value(rank: usize, index: usize, op: ReduceOp) -> i64 {
    let mixed = (rank * 7919 + index * 104_729 + 13) % 1009;
    match op {
        ReduceOp::Prod => i64::from(mixed.is_multiple_of(9)) + 1,
        _ => (mixed % 11) as i64,
    }
}

fn encode(values: &[i64], dtype: DataType) -> Vec<u8> {
    let mut out = Vec::new();
    for &v in values {
        match dtype {
            DataType::F32 => out.extend((v as f32).to_le_bytes()),
            DataType::F64 => out.extend((v as f64).to_le_bytes()),
            DataType::F16 => out.extend(half::f16::from_f64(v as f64).to_le_bytes()),
            DataType::BF16 => out.extend(half::bf16::from_f64(v as f64).to_le_bytes()),
            DataType::I8 => out.extend((v as i8).to_le_bytes()),
            DataType::I32 => out.extend((v as i32).to_le_bytes()),
            DataType::I64 => out.extend(v.to_le_bytes()),
            DataType::U8 => out.extend((v as u8).to_le_bytes()),
            DataType::U32 => out.extend((v as u32).to_le_bytes()),
            DataType::U64 => out.extend((v as u64).to_le_bytes()),
        }
    }
    out
}

fn held(rank: usize, count: usize, op: ReduceOp) -> Vec<i64> {
    (0..count).map(|i| value(rank, i, op)).collect()
}

/// The reduction of ranks `ranks` at each index.
fn reduced(ranks: std::ops::Range<usize>, count: usize, op: ReduceOp) -> Vec<i64> {
    let at = |i| ranks.clone().map(move |r| value(r, i, op));
    (0..count)
        .map(|i| match op {
            ReduceOp::Sum => at(i).sum(),
            ReduceOp::Prod => at(i).product(),
            ReduceOp::Min => at(i).min().unwrap(),
            ReduceOp::Max => at(i).max().unwrap(),
        })
        .collect()
}

/// Run `f` on every rank of a cluster of `world` under `config`.
async fn cluster<F, Fut>(world: u32, config: NexarConfig, f: F)
where
    F: Fn(Arc<NexarClient>) -> Fut,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let adapter = Arc::new(CpuAdapter::new());
    let clients = NexarClient::bootstrap_local_with_config(world, adapter, config)
        .await
        .unwrap();
    let clients: Vec<_> = clients.into_iter().map(Arc::new).collect();
    let tasks: Vec<_> = clients
        .iter()
        .map(|c| tokio::spawn(f(Arc::clone(c))))
        .collect();
    for task in tasks {
        task.await.unwrap();
    }
}

async fn check_allreduce(world: u32, counts: &'static [usize], config: NexarConfig) {
    cluster(world, config, move |client| async move {
        let (rank, world) = (client.rank() as usize, client.world_size() as usize);
        for &count in counts {
            for dtype in DTYPES {
                for op in OPS {
                    let mut data = encode(&held(rank, count, op), dtype);
                    let ptr = data.as_mut_ptr() as u64;
                    unsafe { client.all_reduce(ptr, count, dtype, op) }
                        .await
                        .unwrap();
                    let want = encode(&reduced(0..world, count, op), dtype);
                    assert!(
                        data == want,
                        "rank {rank} of {world}: {count} x {dtype} {op:?}"
                    );
                }
            }
        }
    })
    .await;
}

#[tokio::test]
async fn ring_allreduce_matches_a_direct_reduction() {
    for world in [2, 3, 5] {
        check_allreduce(world, &[1, 2, 7, 64, 333], NexarConfig::default()).await;
    }
}

#[tokio::test]
async fn halving_doubling_matches_a_direct_reduction() {
    for world in [4, 6, 9] {
        let config = NexarConfig {
            ring_max_world: 1,
            ..NexarConfig::default()
        };
        check_allreduce(world, &[1, 9, 50, 333], config).await;
    }
}

/// Segments that are no whole number of elements, and chunks on both sides of
/// a segment boundary.
#[tokio::test]
async fn pipelined_allreduce_matches_a_direct_reduction() {
    for world in [2, 3, 5] {
        let config = NexarConfig {
            large_msg_bytes: 1,
            pipeline_segment_bytes: 100,
            ..NexarConfig::default()
        };
        check_allreduce(world, &[1, 26, 51, 76, 101, 333], config).await;
    }
}

#[tokio::test]
async fn reduce_scatter_gives_each_rank_its_own_chunk() {
    for world in [1, 2, 3, 5] {
        cluster(world, NexarConfig::default(), |client| async move {
            let (rank, world) = (client.rank() as usize, client.world_size() as usize);
            for op in OPS {
                let count = 7;
                let send = encode(&held(rank, count * world, op), DataType::I32);
                let mut recv = vec![0u8; count * 4];
                let (from, to) = (send.as_ptr() as u64, recv.as_mut_ptr() as u64);
                unsafe { client.reduce_scatter(from, to, count, DataType::I32, op) }
                    .await
                    .unwrap();
                let all = reduced(0..world, count * world, op);
                let want = encode(&all[rank * count..(rank + 1) * count], DataType::I32);
                assert_eq!(recv, want, "rank {rank} of {world} {op:?}");
            }
        })
        .await;
    }
}

#[tokio::test]
async fn scans_reduce_the_ranks_before() {
    for world in [2, 3, 5, 6] {
        cluster(world, NexarConfig::default(), |client| async move {
            let rank = client.rank() as usize;
            for op in OPS {
                let mut data = encode(&held(rank, 9, op), DataType::F32);
                let ptr = data.as_mut_ptr() as u64;
                unsafe { client.scan(ptr, 9, DataType::F32, op) }
                    .await
                    .unwrap();
                let want = encode(&reduced(0..rank + 1, 9, op), DataType::F32);
                assert_eq!(data, want, "scan at rank {rank} {op:?}");

                let mut data = encode(&held(rank, 9, op), DataType::F32);
                let ptr = data.as_mut_ptr() as u64;
                unsafe { client.exclusive_scan(ptr, 9, DataType::F32, op) }
                    .await
                    .unwrap();
                if rank > 0 {
                    let want = encode(&reduced(0..rank, 9, op), DataType::F32);
                    assert_eq!(data, want, "exclusive scan at rank {rank} {op:?}");
                }
            }
        })
        .await;
    }
}

/// What a compressor leaves out stays in the residual, so across all ranks the
/// result and the residuals add up to the input. Every rank gets the same bits.
#[tokio::test]
async fn compressed_allreduce_loses_nothing() {
    let compressors: [Arc<dyn Compressor>; 3] = [
        Arc::new(TopKCompressor::new(0.3)),
        Arc::new(RandomKCompressor::new(0.3)),
        Arc::new(RandomKCompressor::new(1.0)),
    ];
    for compressor in compressors {
        for world in [2, 3, 5] {
            let compressor = Arc::clone(&compressor);
            cluster(world, NexarConfig::default(), move |client| {
                let compressor = Arc::clone(&compressor);
                async move {
                    let (rank, world) = (client.rank() as usize, client.world_size() as usize);
                    let count = 100;
                    let add = ReduceOp::Sum;
                    for dtype in DTYPES {
                        let mut data = encode(&held(rank, count, add), dtype);
                        let mut residual = vec![0u8; data.len()];
                        let ptr = data.as_mut_ptr() as u64;
                        unsafe {
                            client.all_reduce_compressed(
                                ptr,
                                count,
                                dtype,
                                add,
                                compressor.as_ref(),
                                &mut residual,
                            )
                        }
                        .await
                        .unwrap();

                        let mut same = data.clone();
                        let bytes = same.len();
                        let ptr = same.as_mut_ptr() as u64;
                        unsafe { client.broadcast(ptr, bytes, DataType::U8, 0) }
                            .await
                            .unwrap();
                        assert!(same == data, "rank {rank} of {world} {dtype} differs");

                        let ptr = residual.as_mut_ptr() as u64;
                        unsafe { client.all_reduce(ptr, count, dtype, add) }
                            .await
                            .unwrap();
                        let mut total = data;
                        add_into(&mut total, &residual, dtype);
                        let want = encode(&reduced(0..world, count, add), dtype);
                        assert!(total == want, "rank {rank} of {world} {dtype}");
                    }
                }
            })
            .await;
        }
    }
}

fn add_into(total: &mut [u8], other: &[u8], dtype: DataType) {
    let adapter = CpuAdapter::new();
    let count = total.len() / dtype.size_in_bytes();
    use nexar::DeviceAdapter;
    unsafe {
        adapter.reduce_inplace(
            total.as_mut_ptr() as u64,
            other,
            count,
            dtype,
            ReduceOp::Sum,
        )
    }
    .unwrap();
}

/// Collectives of different kinds in flight at once. None takes a message
/// meant for another.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn overlapping_collectives_stay_apart() {
    let config = NexarConfig {
        large_msg_bytes: 4096,
        pipeline_segment_bytes: 1000,
        ..NexarConfig::default()
    };
    cluster(3, config, |client| async move {
        let (rank, world) = (client.rank() as usize, client.world_size() as usize);
        let (add, dtype) = (ReduceOp::Sum, DataType::I32);
        for round in 0..20 {
            let mut buffers = Vec::new();
            let mut handles = Vec::new();
            for (kind, count) in [2000, 5, 9, 13, 2100, 17, 21, 25].into_iter().enumerate() {
                let mut data = encode(&held(rank, count, add), dtype);
                let ptr = data.as_mut_ptr() as u64;
                buffers.push((count, data));
                handles.push(unsafe {
                    match (kind + round) % 4 {
                        0 | 2 => client.all_reduce_nb(ptr, count, dtype, add),
                        1 => client.all_reduce_rs_ag_nb(ptr, count, dtype, add),
                        _ => client.all_reduce_bucketed_nb(vec![(ptr, count)], dtype, add),
                    }
                });
            }
            for handle in handles {
                handle.wait().await.unwrap();
            }
            for (count, data) in buffers {
                let want = encode(&reduced(0..world, count, add), dtype);
                assert!(data == want, "rank {rank}, round {round}: {count}");
            }
        }
    })
    .await;
}
