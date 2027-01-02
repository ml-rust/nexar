//! Cluster node topology discovery over a `nexar-cluster` [`Communicator`].

use std::collections::BTreeMap;

use bytes::{BufMut, Bytes, BytesMut};
use nexar_cluster::{Communicator, Rank};
use nexar_core::{NexarError, Result};

/// Base message tag reserved for topology node-name exchange.
pub const DEFAULT_TOPOLOGY_TAG_BASE: u64 = 0x4E43_434C_0000_0000;

const TAG_GATHER_OFFSET: u64 = 1;
const TAG_BROADCAST_OFFSET: u64 = 2;

/// Cluster node grouping as observed by one rank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeTopology {
    /// Node name reported by this rank.
    pub hostname: String,
    /// Global ranks assigned to this node, sorted ascending.
    pub local_ranks: Vec<Rank>,
    /// Zero-based position of this rank inside `local_ranks`.
    pub local_rank_idx: usize,
    /// Lowest global rank on this node (lead rank for inter-node operations).
    pub lead_rank: Rank,
    /// Lead rank of each node, ordered by node index.
    pub inter_node_leads: Vec<Rank>,
    /// Zero-based node index within the cluster.
    pub node_idx: usize,
    /// Total number of nodes in the cluster.
    pub num_nodes: usize,
    /// Global ranks grouped by node index, ordered ascending within each node.
    pub nodes: Vec<Vec<Rank>>,
}

impl NodeTopology {
    /// Computes [`NodeTopology`] for `rank` from the ordered slice of node names.
    ///
    /// Nodes are numbered in order of their first appearing rank.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `hostnames` is empty or `rank` is out of bounds.
    pub fn from_hostnames(rank: Rank, hostnames: &[String]) -> Result<Self> {
        if hostnames.is_empty() {
            return Err(NexarError::InvalidConfig(
                "topology hostnames must not be empty".into(),
            ));
        }
        let rank_idx = rank.as_usize()?;
        let hostname = hostnames.get(rank_idx).cloned().ok_or_else(|| {
            NexarError::InvalidConfig(format!(
                "rank {rank} is out of bounds for {} hostnames",
                hostnames.len()
            ))
        })?;

        let mut node_indices: BTreeMap<&str, usize> = BTreeMap::new();
        let mut nodes: Vec<Vec<Rank>> = Vec::new();
        for (idx, host) in hostnames.iter().enumerate() {
            let r =
                Rank(u32::try_from(idx).map_err(|_| {
                    NexarError::InvalidConfig("cluster rank count exceeds u32".into())
                })?);
            if let Some(&existing) = node_indices.get(host.as_str()) {
                if let Some(group) = nodes.get_mut(existing) {
                    group.push(r);
                }
            } else {
                let new_idx = nodes.len();
                node_indices.insert(host.as_str(), new_idx);
                nodes.push(vec![r]);
            }
        }

        let (node_idx, local_rank_idx) = locate_in(&nodes, rank).ok_or_else(|| {
            NexarError::InvalidConfig(format!("rank {rank} missing from computed topology"))
        })?;
        let local_ranks = nodes
            .get(node_idx)
            .cloned()
            .ok_or_else(|| NexarError::InvalidConfig("node index out of bounds".into()))?;
        let lead_rank = local_ranks
            .first()
            .copied()
            .ok_or_else(|| NexarError::InvalidConfig("node group must not be empty".into()))?;
        let mut inter_node_leads = Vec::with_capacity(nodes.len());
        for group in &nodes {
            let lead = group
                .first()
                .copied()
                .ok_or_else(|| NexarError::InvalidConfig("node group must not be empty".into()))?;
            inter_node_leads.push(lead);
        }

        Ok(Self {
            hostname,
            local_ranks,
            local_rank_idx,
            lead_rank,
            inter_node_leads,
            node_idx,
            num_nodes: nodes.len(),
            nodes,
        })
    }

    /// Returns `(node_idx, local_rank_idx)` for `rank`, if present.
    #[must_use]
    pub fn locate(&self, rank: Rank) -> Option<(usize, usize)> {
        locate_in(&self.nodes, rank)
    }

    /// Returns `true` when every node contains the same number of ranks.
    #[must_use]
    pub fn is_uniform(&self) -> bool {
        let expected = self.local_ranks.len();
        self.nodes.iter().all(|group| group.len() == expected)
    }

    /// Returns `true` when this rank is its node's lead rank.
    #[must_use]
    pub fn is_lead(&self) -> bool {
        self.local_ranks.get(self.local_rank_idx).copied() == Some(self.lead_rank)
    }

    /// Returns the number of local ranks on this node.
    #[must_use]
    pub fn local_world_size(&self) -> usize {
        self.local_ranks.len()
    }

    /// Returns `true` when all ranks reside on a single node.
    #[must_use]
    pub fn is_single_node(&self) -> bool {
        self.num_nodes == 1
    }
}

fn locate_in(nodes: &[Vec<Rank>], rank: Rank) -> Option<(usize, usize)> {
    nodes
        .iter()
        .enumerate()
        .find_map(|(node, ranks)| Some((node, ranks.iter().position(|&r| r == rank)?)))
}

fn encode_hostnames(names: &[String]) -> Result<Bytes> {
    let count = u32::try_from(names.len())
        .map_err(|_| NexarError::EncodeFailed("hostname count exceeds u32".into()))?;
    let mut buf = BytesMut::new();
    buf.put_u32_le(count);
    for name in names {
        let raw = name.as_bytes();
        let len = u32::try_from(raw.len())
            .map_err(|_| NexarError::EncodeFailed("hostname length exceeds u32".into()))?;
        buf.put_u32_le(len);
        buf.put_slice(raw);
    }
    Ok(buf.freeze())
}

fn decode_hostnames(raw: &[u8]) -> Result<Vec<String>> {
    let (count_bytes, mut rest) = raw
        .split_at_checked(4)
        .ok_or_else(|| NexarError::DecodeFailed("topology table truncated before count".into()))?;
    let count_arr: [u8; 4] = count_bytes
        .try_into()
        .map_err(|_| NexarError::DecodeFailed("invalid topology count width".into()))?;
    let count = usize::try_from(u32::from_le_bytes(count_arr))
        .map_err(|_| NexarError::DecodeFailed("topology count does not fit in usize".into()))?;
    let mut names = Vec::with_capacity(count.min(1024));
    for _ in 0..count {
        let (len_bytes, after_len) = rest.split_at_checked(4).ok_or_else(|| {
            NexarError::DecodeFailed("topology table truncated before entry length".into())
        })?;
        let len_arr: [u8; 4] = len_bytes
            .try_into()
            .map_err(|_| NexarError::DecodeFailed("invalid hostname length width".into()))?;
        let len = usize::try_from(u32::from_le_bytes(len_arr)).map_err(|_| {
            NexarError::DecodeFailed("hostname length does not fit in usize".into())
        })?;
        let (entry_bytes, tail) = after_len.split_at_checked(len).ok_or_else(|| {
            NexarError::DecodeFailed("topology table truncated inside hostname".into())
        })?;
        let name = std::str::from_utf8(entry_bytes)
            .map_err(|err| NexarError::DecodeFailed(format!("invalid UTF-8 hostname: {err}")))?;
        names.push(name.to_owned());
        rest = tail;
    }
    if !rest.is_empty() {
        return Err(NexarError::DecodeFailed(
            "topology table contains trailing bytes".into(),
        ));
    }
    Ok(names)
}

/// Discovers cluster [`NodeTopology`] by exchanging caller-supplied `node_name` values on `comm`.
///
/// Every rank must call this collectively.
///
/// # Errors
///
/// Returns config, encode, decode, closed, or communicator transport errors.
pub async fn discover_topology(comm: &Communicator, node_name: &str) -> Result<NodeTopology> {
    let my_rank = comm.rank();
    let world_size = comm.world_size();
    let tag_gather = DEFAULT_TOPOLOGY_TAG_BASE + TAG_GATHER_OFFSET;
    let tag_bcast = DEFAULT_TOPOLOGY_TAG_BASE + TAG_BROADCAST_OFFSET;

    let names = if my_rank.is_root() {
        let mut collected = Vec::with_capacity(usize::try_from(world_size).unwrap_or(0));
        collected.push(node_name.to_owned());
        for raw_peer in 1..world_size {
            let incoming = comm.recv(Rank(raw_peer), tag_gather).await?;
            let peer_name = std::str::from_utf8(&incoming).map_err(|err| {
                NexarError::DecodeFailed(format!(
                    "invalid UTF-8 node name from rank {raw_peer}: {err}"
                ))
            })?;
            collected.push(peer_name.to_owned());
        }
        let table = encode_hostnames(&collected)?;
        for raw_peer in 1..world_size {
            comm.send(Rank(raw_peer), tag_bcast, table.clone()).await?;
        }
        collected
    } else {
        comm.send(
            Rank::ROOT,
            tag_gather,
            Bytes::copy_from_slice(node_name.as_bytes()),
        )
        .await?;
        let table = comm.recv(Rank::ROOT, tag_bcast).await?;
        decode_hostnames(&table)?
    };

    NodeTopology::from_hostnames(my_rank, &names)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn from_hostnames_groups_non_contiguous_ranks() {
        let names = vec![
            "node-a".to_owned(),
            "node-b".to_owned(),
            "node-a".to_owned(),
            "node-b".to_owned(),
        ];
        let t2 = NodeTopology::from_hostnames(Rank(2), &names).unwrap();
        assert_eq!(t2.node_idx, 0);
        assert_eq!(t2.local_ranks, vec![Rank(0), Rank(2)]);
        assert_eq!(t2.local_rank_idx, 1);
        assert_eq!(t2.lead_rank, Rank(0));
        assert_eq!(t2.inter_node_leads, vec![Rank(0), Rank(1)]);
        assert!(!t2.is_lead());
        assert!(!t2.is_single_node());
        assert!(t2.is_uniform());
        assert_eq!(t2.locate(Rank(3)), Some((1, 1)));
    }

    #[test]
    fn hostname_table_roundtrip_and_errors() {
        let names = vec!["alpha".to_owned(), "beta".to_owned(), "alpha".to_owned()];
        let encoded = encode_hostnames(&names).unwrap();
        assert_eq!(decode_hostnames(&encoded).unwrap(), names);
        assert!(decode_hostnames(&encoded[..3]).is_err());

        let mut with_trailing = encoded.to_vec();
        with_trailing.push(0);
        assert!(decode_hostnames(&with_trailing).is_err());
    }
}
