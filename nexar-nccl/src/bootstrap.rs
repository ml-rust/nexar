use std::sync::Arc;

use cudarc::driver::CudaStream;
use cudarc::nccl::safe::Id;

use crate::comm::HierarchicalComm;
use crate::error::{NcclCommError, Result};
use crate::group::{NcclGroup, id_from_bytes, id_to_bytes, run_blocking};
use crate::topology::{NodeTopology, discover_topology, exchange_node_names};
use nexar::NexarClient;

/// Form a hierarchical communicator from a nexar client and CUDA stream.
///
/// This is the main entry point. All ranks must call this collectively.
///
/// Steps:
/// 1. Discover topology (exchange hostnames via nexar allgather).
/// 2. Lead rank generates NCCL unique ID, broadcasts to local ranks via nexar.
/// 3. All local ranks call `ncclCommInitRank` to form the intra-node NCCL group.
/// 4. Each rank links up with the ranks of its local index on the other nodes.
///
/// The client must work on host memory (`nexar::CpuAdapter`). The collectives
/// take device pointers and copy to the host themselves.
///
/// # Safety
/// Uses raw pointer operations for the topology discovery and NCCL ID exchange.
pub async unsafe fn form_hierarchical_comm(
    nexar: Arc<NexarClient>,
    stream: Arc<CudaStream>,
) -> Result<HierarchicalComm> {
    check_adapter(&nexar)?;
    let topo = unsafe { discover_topology(&nexar).await? };
    form(nexar, stream, topo).await
}

/// [`form_hierarchical_comm`] with node names of your own in place of the
/// hostnames: for containers that share a hostname, or one machine that
/// stands in for several.
///
/// # Safety
/// Uses raw pointer operations for the topology discovery and NCCL ID exchange.
pub async unsafe fn form_hierarchical_comm_on(
    nexar: Arc<NexarClient>,
    stream: Arc<CudaStream>,
    node_name: &str,
) -> Result<HierarchicalComm> {
    check_adapter(&nexar)?;
    let topo = unsafe { exchange_node_names(&nexar, node_name).await? };
    form(nexar, stream, topo).await
}

fn check_adapter(nexar: &NexarClient) -> Result<()> {
    if nexar.adapter().supports_host_offload() {
        return Ok(());
    }
    Err(NcclCommError::Bootstrap {
        reason: "the nexar client must use a host memory adapter, such as CpuAdapter".into(),
    })
}

async fn form(
    nexar: Arc<NexarClient>,
    stream: Arc<CudaStream>,
    topo: NodeTopology,
) -> Result<HierarchicalComm> {
    // Step 2: Exchange NCCL unique ID among local ranks.
    // The lead rank generates the ID and broadcasts it.
    let nccl_id = exchange_nccl_id(&nexar, &topo).await?;

    // Step 3: Initialize NCCL communicator.
    // It waits for every local rank, and the others may still wait for the id:
    // on a thread of its own it cannot hold up the task that sends it.
    let (local_rank, local_world) = (topo.local_rank_idx, topo.local_world_size());
    let nccl =
        run_blocking(move || NcclGroup::init(stream, local_rank, local_world, nccl_id)).await?;

    // Step 4: Link the ranks of each local index across nodes. The rank on a
    // link is the node index.
    let rail = if topo.num_nodes > 1 {
        let split = nexar
            .split(topo.local_rank_idx as u32, topo.node_idx as u32)
            .await
            .map_err(NcclCommError::Nexar)?;
        Some(split)
    } else {
        None
    };

    Ok(HierarchicalComm::new(nexar, rail, nccl, topo))
}

/// Exchange the NCCL unique ID among ranks on the same node.
///
/// The lead rank generates the ID and broadcasts it via nexar to all local ranks.
async fn exchange_nccl_id(client: &NexarClient, topo: &NodeTopology) -> Result<Id> {
    // Use a tagged allgather-style exchange: lead rank generates, others receive.
    // We broadcast via nexar send/recv among local ranks.
    const NCCL_ID_SIZE: usize = 128;

    if topo.local_world_size() == 1 {
        // Single GPU on this node — just generate locally.
        return Id::new().map_err(NcclCommError::from);
    }

    let rank = client.rank();

    if topo.is_lead() {
        // Lead generates the ID and sends to all other local ranks.
        let id = Id::new().map_err(NcclCommError::from)?;
        let bytes = id_to_bytes(&id);

        for &local_rank in &topo.local_ranks {
            if local_rank != rank {
                let tag = 0xACC1_0000u32 | (topo.node_idx as u32);
                unsafe {
                    client
                        .send(bytes.as_ptr() as u64, NCCL_ID_SIZE, local_rank, tag)
                        .await
                        .map_err(NcclCommError::Nexar)?;
                }
            }
        }
        Ok(id)
    } else {
        // Non-lead receives the ID from the lead.
        let mut buf = vec![0u8; NCCL_ID_SIZE];
        let tag = 0xACC1_0000u32 | (topo.node_idx as u32);
        unsafe {
            client
                .recv(buf.as_mut_ptr() as u64, NCCL_ID_SIZE, topo.lead_rank, tag)
                .await
                .map_err(NcclCommError::Nexar)?;
        }
        Ok(id_from_bytes(&buf))
    }
}
