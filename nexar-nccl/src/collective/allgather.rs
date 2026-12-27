use nexar::types::{DataType, Rank};

use super::host;
use crate::comm::HierarchicalComm;
use crate::error::{NcclCommError, Result};

/// Hierarchical allgather: each rank contributes `count` elements, and the
/// result holds them in global rank order.
///
/// Each node gathers its own contributions, the leads exchange them, and each
/// lead broadcasts the whole result to its GPUs.
///
/// # Safety
/// - `send_ptr`: `count * dtype.size_in_bytes()` bytes per rank.
/// - `recv_ptr`: `count * world_size * dtype.size_in_bytes()` bytes total.
/// - The two must not overlap.
pub async unsafe fn hierarchical_allgather(
    comm: &HierarchicalComm,
    send_ptr: u64,
    recv_ptr: u64,
    count: usize,
    dtype: DataType,
) -> Result<()> {
    let per_rank = count * dtype.size_in_bytes();
    let sends = comm.is_lead() && !comm.is_single_node();
    let local = if sends {
        comm.local_world_size() * per_rank
    } else {
        0
    };
    // The contributions of this node, in local rank order, at the start of
    // the result until the exchange puts everything in place.
    let mut mine = comm
        .on_gpu(move |nccl| unsafe {
            nccl.allgather(send_ptr, recv_ptr, count, dtype)?;
            host::read(nccl, recv_ptr, local)
        })
        .await?;
    if comm.is_single_node() {
        return Ok(());
    }

    let mut placed = Vec::new();
    if sends {
        let nodes = &comm.topology().nodes;
        // Nodes may have different numbers of GPUs. All send as many bytes.
        let widest = nodes.iter().map(Vec::len).max().unwrap_or(0);
        mine.resize(widest * per_rank, 0);
        let mut gathered = vec![0u8; nodes.len() * mine.len()];
        let rail = host::rail(comm)?;
        let (from, to) = (mine.as_ptr() as u64, gathered.as_mut_ptr() as u64);
        unsafe { rail.all_gather(from, to, mine.len(), DataType::U8) }
            .await
            .map_err(NcclCommError::Nexar)?;
        placed = in_rank_order(&gathered, nodes, widest, per_rank);
    }
    let total = count * comm.world_size() as usize;
    comm.on_gpu(move |nccl| unsafe {
        host::write(nccl, recv_ptr, &placed)?;
        nccl.broadcast_inplace(recv_ptr, total, dtype, 0)
    })
    .await
}

/// Move the contributions in `gathered`, `widest` slots of `per_rank` bytes
/// for each node, to their global ranks.
fn in_rank_order(gathered: &[u8], nodes: &[Vec<Rank>], widest: usize, per_rank: usize) -> Vec<u8> {
    let world: usize = nodes.iter().map(Vec::len).sum();
    let mut placed = vec![0u8; world * per_rank];
    for (node, ranks) in nodes.iter().enumerate() {
        for (local, &rank) in ranks.iter().enumerate() {
            let from = (node * widest + local) * per_rank;
            let to = rank as usize * per_rank;
            placed[to..to + per_rank].copy_from_slice(&gathered[from..from + per_rank]);
        }
    }
    placed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contributions_go_to_their_global_ranks() {
        // Ranks 0, 3 and 4 on one node, 1 and 2 on the other.
        let nodes = [vec![0, 3, 4], vec![1, 2]];
        let gathered = [0, 0, 3, 3, 4, 4, 1, 1, 2, 2, 9, 9];
        let placed = in_rank_order(&gathered, &nodes, 3, 2);
        assert_eq!(placed, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]);
    }
}
