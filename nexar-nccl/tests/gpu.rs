//! Hierarchical collectives on a real GPU, against the same reduction done
//! directly.
//!
//! One machine stands in for a cluster: every rank is a task of this process,
//! and node names decide which ranks share a node. The ranks of one node need a
//! GPU each. Ranks of different nodes share GPUs. Run with
//! `cargo test -p nexar-nccl --test gpu -- --ignored`.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream, result};
use nexar::{CpuAdapter, DataType, NexarClient, ReduceOp};
use nexar_nccl::{HierarchicalComm, form_hierarchical_comm_on};

const OPS: [ReduceOp; 4] = [ReduceOp::Sum, ReduceOp::Prod, ReduceOp::Min, ReduceOp::Max];

/// The value `rank` holds at `index`: 1 or 2 where a product stays small.
fn value(rank: usize, index: usize, op: ReduceOp) -> i32 {
    let mixed = (rank * 7919 + index * 104_729 + 13) % 1009;
    match op {
        ReduceOp::Prod => i32::from(mixed.is_multiple_of(9)) + 1,
        _ => (mixed % 11) as i32,
    }
}

fn held(rank: usize, count: usize, op: ReduceOp) -> Vec<i32> {
    (0..count).map(|i| value(rank, i, op)).collect()
}

fn reduced(world: usize, count: usize, op: ReduceOp) -> Vec<i32> {
    let at = |i| (0..world).map(move |r| value(r, i, op));
    (0..count)
        .map(|i| match op {
            ReduceOp::Sum => at(i).sum(),
            ReduceOp::Prod => at(i).product(),
            ReduceOp::Min => at(i).min().unwrap(),
            ReduceOp::Max => at(i).max().unwrap(),
        })
        .collect()
}

/// `values` on the GPU.
struct OnGpu {
    ptr: u64,
    count: usize,
    stream: Arc<CudaStream>,
}

impl OnGpu {
    fn new(stream: &Arc<CudaStream>, values: &[i32]) -> Self {
        stream.context().bind_to_thread().unwrap();
        let ptr = unsafe { result::malloc_sync(values.len() * 4) }.unwrap();
        unsafe { result::memcpy_htod_sync(ptr, values) }.unwrap();
        Self {
            ptr,
            count: values.len(),
            stream: Arc::clone(stream),
        }
    }

    fn read(&self) -> Vec<i32> {
        self.stream.context().bind_to_thread().unwrap();
        let mut out = vec![0; self.count];
        unsafe { result::memcpy_dtoh_sync(&mut out, self.ptr) }.unwrap();
        out
    }
}

impl Drop for OnGpu {
    fn drop(&mut self) {
        self.stream.context().bind_to_thread().unwrap();
        unsafe { result::free_sync(self.ptr) }.unwrap();
    }
}

async fn check(comm: &HierarchicalComm, stream: &Arc<CudaStream>, nodes: &[&str]) {
    let (rank, world) = (comm.rank() as usize, comm.world_size() as usize);
    let dtype = DataType::I32;
    // Both sides of the threshold between small and large, and a large count
    // no node size divides.
    for count in [1, 1000, 120_000, 120_001] {
        for op in OPS {
            let data = OnGpu::new(stream, &held(rank, count, op));
            unsafe { comm.allreduce(data.ptr, count, dtype, op) }
                .await
                .unwrap();
            assert!(
                data.read() == reduced(world, count, op),
                "allreduce {op:?} of {count} at rank {rank} on {nodes:?}"
            );
        }
    }

    let (count, add) = (5000, ReduceOp::Sum);
    for root in 0..world {
        let data = OnGpu::new(stream, &held(rank, count, add));
        unsafe { comm.broadcast(data.ptr, count, dtype, root as u32) }
            .await
            .unwrap();
        assert!(
            data.read() == held(root, count, add),
            "broadcast from {root} at rank {rank} on {nodes:?}"
        );

        let data = OnGpu::new(stream, &held(rank, count, add));
        unsafe { comm.reduce(data.ptr, count, dtype, add, root as u32) }
            .await
            .unwrap();
        if rank == root {
            assert!(
                data.read() == reduced(world, count, add),
                "reduce to {root} on {nodes:?}"
            );
        }
    }

    let send = OnGpu::new(stream, &held(rank, count, add));
    let recv = OnGpu::new(stream, &vec![0; count * world]);
    unsafe { comm.allgather(send.ptr, recv.ptr, count, dtype) }
        .await
        .unwrap();
    let want: Vec<i32> = (0..world).flat_map(|r| held(r, count, add)).collect();
    assert!(recv.read() == want, "allgather at rank {rank} on {nodes:?}");

    let send = OnGpu::new(stream, &held(rank, count * world, add));
    let recv = OnGpu::new(stream, &vec![0; count]);
    unsafe { comm.reduce_scatter(send.ptr, recv.ptr, count, dtype, add) }
        .await
        .unwrap();
    let all = reduced(world, count * world, add);
    assert!(
        recv.read() == all[rank * count..(rank + 1) * count],
        "reduce_scatter at rank {rank} on {nodes:?}"
    );
    comm.barrier().await.unwrap();
}

#[test]
#[ignore = "needs a GPU and NCCL"]
fn collectives_across_nodes_match_a_direct_reduction() {
    run(&[&["a"], &["a", "b"], &["c", "a", "b"]]);
}

#[test]
#[ignore = "needs three GPUs and NCCL"]
fn collectives_within_and_across_nodes_match_a_direct_reduction() {
    run(&[
        &["a", "a"],
        &["a", "a", "b", "b"],
        &["a", "b", "b", "a"],
        &["a", "b", "a"],
        &["b", "a", "a", "c", "b", "a"],
    ]);
}

fn run(clusters: &'static [&'static [&'static str]]) {
    // Every rank blocks a thread while NCCL connects.
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(16)
        .enable_all()
        .build()
        .unwrap();
    for nodes in clusters {
        println!("{nodes:?}");
        rt.block_on(async {
            let adapter = Arc::new(CpuAdapter::new());
            let clients = NexarClient::bootstrap_local(nodes.len() as u32, adapter)
                .await
                .unwrap();
            let clients: Vec<_> = clients.into_iter().map(Arc::new).collect();
            let tasks: Vec<_> = clients
                .iter()
                .zip(*nodes)
                .enumerate()
                .map(|(rank, (client, name))| {
                    let client = Arc::clone(client);
                    let gpu = nodes[..rank].iter().filter(|n| *n == name).count();
                    tokio::spawn(async move {
                        let stream = CudaContext::new(gpu).unwrap().new_stream().unwrap();
                        let comm =
                            unsafe { form_hierarchical_comm_on(client, stream.clone(), name) }
                                .await
                                .unwrap();
                        check(&comm, &stream, nodes).await;
                    })
                })
                .collect();
            for task in tasks {
                task.await.unwrap();
            }
        });
    }
}
