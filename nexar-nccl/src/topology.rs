use nexar::NexarClient;
use nexar::types::Rank;

use crate::error::{NcclCommError, Result};

/// Describes the topology of nodes in the cluster from this rank's perspective.
pub struct NodeTopology {
    /// Hostname of this node.
    pub hostname: String,
    /// All global ranks on this node, sorted ascending.
    pub local_ranks: Vec<Rank>,
    /// This rank's index within `local_ranks`.
    pub local_rank_idx: usize,
    /// The lead rank for this node (lowest rank on the node).
    pub lead_rank: Rank,
    /// One lead rank per node, ordered by node index.
    pub inter_node_leads: Vec<Rank>,
    /// This node's index among all nodes.
    pub node_idx: usize,
    /// Total number of nodes.
    pub num_nodes: usize,
    /// Global ranks of each node, by node index, each sorted ascending. Ranks
    /// follow the order of joining, so those of a node need not be adjacent.
    pub nodes: Vec<Vec<Rank>>,
}

impl NodeTopology {
    /// The topology as `rank` sees it, given the node name of every rank.
    ///
    /// Nodes are numbered in the order their first rank appears.
    pub fn from_hostnames(rank: Rank, hostnames: &[String]) -> Result<Self> {
        let mut by_host: indexmap::IndexMap<&str, Vec<Rank>> = indexmap::IndexMap::new();
        for (r, host) in hostnames.iter().enumerate() {
            by_host.entry(host).or_default().push(r as Rank);
        }
        let nodes: Vec<Vec<Rank>> = by_host.into_values().collect();
        let (node_idx, local_rank_idx) =
            locate(&nodes, rank).ok_or_else(|| NcclCommError::Topology {
                reason: format!("rank {rank} has no node name"),
            })?;
        Ok(Self {
            hostname: hostnames[rank as usize].clone(),
            local_ranks: nodes[node_idx].clone(),
            local_rank_idx,
            lead_rank: nodes[node_idx][0],
            inter_node_leads: nodes.iter().map(|ranks| ranks[0]).collect(),
            node_idx,
            num_nodes: nodes.len(),
            nodes,
        })
    }

    /// The node of a global rank, and its index among the ranks of that node.
    pub fn locate(&self, rank: Rank) -> Option<(usize, usize)> {
        locate(&self.nodes, rank)
    }

    /// True if every node has as many GPUs.
    pub fn is_uniform(&self) -> bool {
        self.nodes.iter().all(|n| n.len() == self.local_ranks.len())
    }

    /// True if this rank is the lead for its node.
    pub fn is_lead(&self) -> bool {
        self.local_ranks[self.local_rank_idx] == self.lead_rank
    }

    /// Number of local GPUs on this node.
    pub fn local_world_size(&self) -> usize {
        self.local_ranks.len()
    }

    /// True if the entire cluster is a single node.
    pub fn is_single_node(&self) -> bool {
        self.num_nodes == 1
    }
}

fn locate(nodes: &[Vec<Rank>], rank: Rank) -> Option<(usize, usize)> {
    nodes
        .iter()
        .enumerate()
        .find_map(|(node, ranks)| Some((node, ranks.iter().position(|&r| r == rank)?)))
}

/// Max hostname buffer size (256 bytes, null-padded).
const HOSTNAME_BUF_SIZE: usize = 256;

/// Discover cluster topology by exchanging hostnames via nexar allgather.
///
/// All ranks must call this collectively.
///
/// # Safety
/// Uses raw pointer operations for the allgather exchange.
pub async unsafe fn discover_topology(client: &NexarClient) -> Result<NodeTopology> {
    let hostname = gethostname::gethostname();
    unsafe { exchange_node_names(client, &hostname.to_string_lossy()).await }
}

/// [`discover_topology`] with `node_name` in place of the hostname.
///
/// # Safety
/// Uses raw pointer operations for the allgather exchange.
pub(crate) async unsafe fn exchange_node_names(
    client: &NexarClient,
    node_name: &str,
) -> Result<NodeTopology> {
    let world = client.world_size() as usize;
    // Pad hostname to fixed-size buffer.
    let mut send_buf = [0u8; HOSTNAME_BUF_SIZE];
    let hostname_bytes = node_name.as_bytes();
    let copy_len = hostname_bytes.len().min(HOSTNAME_BUF_SIZE);
    send_buf[..copy_len].copy_from_slice(&hostname_bytes[..copy_len]);

    // Allgather hostnames from all ranks.
    let mut recv_buf = vec![0u8; HOSTNAME_BUF_SIZE * world];

    unsafe {
        client
            .all_gather(
                send_buf.as_ptr() as u64,
                recv_buf.as_mut_ptr() as u64,
                HOSTNAME_BUF_SIZE,
                nexar::types::DataType::U8,
            )
            .await
            .map_err(NcclCommError::Nexar)?;
    }

    let names: Vec<String> = recv_buf
        .as_chunks::<HOSTNAME_BUF_SIZE>()
        .0
        .iter()
        .map(|name| {
            let end = name.iter().position(|&b| b == 0).unwrap_or(name.len());
            String::from_utf8_lossy(&name[..end]).into_owned()
        })
        .collect();
    NodeTopology::from_hostnames(client.rank(), &names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_node_topology_is_lead() {
        let topo = NodeTopology {
            hostname: "node0".into(),
            local_ranks: vec![0, 1, 2, 3],
            local_rank_idx: 0,
            lead_rank: 0,
            inter_node_leads: vec![0, 4],
            node_idx: 0,
            num_nodes: 2,
            nodes: Vec::new(),
        };
        assert!(topo.is_lead());
        assert!(!topo.is_single_node());
        assert_eq!(topo.local_world_size(), 4);
    }

    #[test]
    fn test_node_topology_non_lead() {
        let topo = NodeTopology {
            hostname: "node0".into(),
            local_ranks: vec![0, 1, 2, 3],
            local_rank_idx: 2,
            lead_rank: 0,
            inter_node_leads: vec![0, 4],
            node_idx: 0,
            num_nodes: 2,
            nodes: Vec::new(),
        };
        assert!(!topo.is_lead());
    }

    #[test]
    fn test_single_node() {
        let topo = NodeTopology {
            hostname: "node0".into(),
            local_ranks: vec![0, 1],
            local_rank_idx: 0,
            lead_rank: 0,
            inter_node_leads: vec![0],
            node_idx: 0,
            num_nodes: 1,
            nodes: Vec::new(),
        };
        assert!(topo.is_single_node());
    }
}
