//! Cluster overlay topologies and deterministic shortest-path routing.

use std::collections::VecDeque;

use nexar_core::{NexarError, Result};

use crate::rank::Rank;

/// Overlay connectivity strategy governing sparse neighbor sessions and routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TopologyStrategy {
    /// Complete graph connecting every rank directly to every other rank.
    #[default]
    FullMesh,
    /// Symmetric circulant graph where each rank connects to `degree` neighbors.
    KRegular {
        /// Number of direct neighbors per rank.
        degree: usize,
    },
    /// Induced hypercube subgraph on ranks `0..world_size` (supports non-power-of-2 sizes).
    Hypercube,
    /// Bidirectional ring connecting rank `r` to `(r - 1) mod N` and `(r + 1) mod N`.
    Ring,
    /// Complete binary heap tree rooted at [`Rank::ROOT`].
    Tree,
}

impl TopologyStrategy {
    /// Checks whether this strategy forms a valid connected overlay for `world_size`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `world_size == 0` or if `KRegular`
    /// parameters violate degree, parity, or connectivity constraints.
    pub fn validate(&self, world_size: u32) -> Result<()> {
        if world_size == 0 {
            return Err(NexarError::InvalidConfig(
                "world_size must be greater than zero".into(),
            ));
        }
        if let Self::KRegular { degree } = *self {
            let n = u64::from(world_size);
            let k = u64::try_from(degree).unwrap_or(u64::MAX);
            if world_size == 1 {
                if degree != 0 {
                    return Err(NexarError::InvalidConfig(format!(
                        "KRegular degree must be 0 when world_size is 1, got {degree}"
                    )));
                }
                return Ok(());
            }
            if degree == 0 {
                return Err(NexarError::InvalidConfig(format!(
                    "KRegular degree must be at least 1 when world_size is {world_size}"
                )));
            }
            if k >= n {
                return Err(NexarError::InvalidConfig(format!(
                    "KRegular degree {degree} must be strictly less than world_size {world_size}"
                )));
            }
            let product = u128::from(n) * u128::from(k);
            if product % 2 != 0 {
                return Err(NexarError::InvalidConfig(format!(
                    "KRegular requires world_size * degree to be even, got {world_size} * {degree}"
                )));
            }
            if degree == 1 && world_size > 2 {
                return Err(NexarError::InvalidConfig(format!(
                    "KRegular degree 1 with world_size {world_size} is disconnected"
                )));
            }
        }
        Ok(())
    }

    /// Returns sorted, deduplicated direct neighbors for `rank` with no self-edge.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `world_size` or `rank` is invalid.
    pub fn neighbors(&self, rank: Rank, world_size: u32) -> Result<Vec<Rank>> {
        self.validate(world_size)?;
        let r = Rank::checked_new(rank.get(), world_size)?.get();
        if world_size == 1 {
            return Ok(Vec::new());
        }

        let mut list = match *self {
            Self::FullMesh => (0..world_size).filter(|&p| p != r).map(Rank).collect(),
            Self::Ring => ring_neighbors(r, world_size),
            Self::Tree => tree_neighbors(r, world_size),
            Self::Hypercube => hypercube_neighbors(r, world_size),
            Self::KRegular { degree } => k_regular_neighbors(r, world_size, degree),
        };
        list.sort_unstable();
        list.dedup();
        Ok(list)
    }

    /// Computes the exact graph diameter for `world_size`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `world_size` is invalid for this strategy.
    pub fn diameter(&self, world_size: u32) -> Result<u32> {
        self.validate(world_size)?;
        if world_size == 1 {
            return Ok(0);
        }
        match *self {
            Self::FullMesh => Ok(1),
            Self::Ring => Ok(world_size / 2),
            Self::Hypercube => {
                let bits = 32u32.saturating_sub((world_size - 1).leading_zeros());
                Ok(bits)
            }
            Self::Tree => Ok(tree_diameter(world_size)),
            Self::KRegular { degree } => k_regular_diameter(world_size, degree),
        }
    }

    /// Returns the deterministic shortest-path next hop from `from` toward `to`.
    ///
    /// Returns `from` when `from == to`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `world_size`, `from`, or `to` is invalid
    /// or no route exists.
    pub fn next_hop(&self, from: Rank, to: Rank, world_size: u32) -> Result<Rank> {
        self.validate(world_size)?;
        let src = Rank::checked_new(from.get(), world_size)?.get();
        let dst = Rank::checked_new(to.get(), world_size)?.get();
        if src == dst {
            return Ok(from);
        }

        match *self {
            Self::FullMesh => Ok(to),
            Self::Ring => Ok(ring_next_hop(src, dst, world_size)),
            Self::Tree => Ok(tree_next_hop(src, dst)),
            Self::Hypercube => Ok(hypercube_next_hop(src, dst)),
            Self::KRegular { degree } => Ok(k_regular_next_hop(src, dst, world_size, degree)),
        }
    }

    /// Returns `true` when the topology is valid and every rank is reachable from [`Rank::ROOT`].
    #[must_use]
    pub fn is_connected(&self, world_size: u32) -> bool {
        if self.validate(world_size).is_err() {
            return false;
        }
        if world_size == 1 {
            return true;
        }
        let Ok(n) = usize::try_from(world_size) else {
            return false;
        };
        let mut visited = vec![false; n];
        let mut queue = VecDeque::new();
        if let Some(first) = visited.get_mut(0) {
            *first = true;
        }
        queue.push_back(Rank::ROOT);
        let mut count = 1usize;

        while let Some(curr) = queue.pop_front() {
            let Ok(nbs) = self.neighbors(curr, world_size) else {
                return false;
            };
            for nb in nbs {
                let Ok(idx) = nb.as_usize() else {
                    return false;
                };
                if let Some(slot) = visited.get_mut(idx)
                    && !*slot
                {
                    *slot = true;
                    count = count.saturating_add(1);
                    queue.push_back(nb);
                }
            }
        }
        count == n
    }
}

fn ring_neighbors(r: u32, n: u32) -> Vec<Rank> {
    if n == 2 {
        return vec![Rank(1 - r)];
    }
    let prev = if r == 0 { n - 1 } else { r - 1 };
    let next = if r + 1 == n { 0 } else { r + 1 };
    vec![Rank(prev), Rank(next)]
}

fn tree_neighbors(r: u32, n: u32) -> Vec<Rank> {
    let mut out = Vec::with_capacity(3);
    if r > 0 {
        out.push(Rank((r - 1) / 2));
    }
    let base = u64::from(r) * 2;
    let n64 = u64::from(n);
    if base + 1 < n64
        && let Ok(left) = u32::try_from(base + 1)
    {
        out.push(Rank(left));
    }
    if base + 2 < n64
        && let Ok(right) = u32::try_from(base + 2)
    {
        out.push(Rank(right));
    }
    out
}

fn hypercube_neighbors(r: u32, n: u32) -> Vec<Rank> {
    let n64 = u64::from(n);
    let r64 = u64::from(r);
    let mut out = Vec::new();
    let mut mask = 1u64;
    while mask < n64 {
        let peer64 = r64 ^ mask;
        if peer64 < n64
            && let Ok(peer) = u32::try_from(peer64)
        {
            out.push(Rank(peer));
        }
        mask <<= 1;
    }
    out
}

fn k_regular_neighbors(r: u32, n: u32, degree: usize) -> Vec<Rank> {
    let n64 = u64::from(n);
    let r64 = u64::from(r);
    let half = degree / 2;
    let mut out = Vec::with_capacity(degree);
    for step in 1..=half {
        let d = u64::try_from(step).unwrap_or(0) % n64;
        let fwd = (r64 + d) % n64;
        let bwd = (r64 + n64 - d) % n64;
        if let Ok(p) = u32::try_from(fwd) {
            out.push(Rank(p));
        }
        if let Ok(p) = u32::try_from(bwd) {
            out.push(Rank(p));
        }
    }
    if degree % 2 == 1 {
        let opp = (r64 + n64 / 2) % n64;
        if let Ok(p) = u32::try_from(opp) {
            out.push(Rank(p));
        }
    }
    out
}

fn tree_diameter(n: u32) -> u32 {
    let depth = 31u32.saturating_sub(n.leading_zeros());
    if depth == 0 {
        return 0;
    }
    let right_threshold = 3u64 << (depth - 1);
    if u64::from(n) >= right_threshold {
        depth * 2
    } else {
        depth * 2 - 1
    }
}

fn ring_next_hop(src: u32, dst: u32, n: u32) -> Rank {
    let n64 = u64::from(n);
    let s = u64::from(src);
    let d = u64::from(dst);
    let cw = (d + n64 - s) % n64;
    let ccw = (s + n64 - d) % n64;
    let next = if cw <= ccw {
        (s + 1) % n64
    } else {
        (s + n64 - 1) % n64
    };
    Rank(u32::try_from(next).unwrap_or(0))
}

fn tree_next_hop(src: u32, dst: u32) -> Rank {
    let mut curr = dst;
    while curr > src {
        let parent = (curr - 1) / 2;
        if parent == src {
            return Rank(curr);
        }
        curr = parent;
    }
    Rank((src - 1) / 2)
}

fn hypercube_next_hop(src: u32, dst: u32) -> Rank {
    let clear_mask = src & !dst;
    let flip_bit = if clear_mask != 0 {
        clear_mask.trailing_zeros()
    } else {
        (dst & !src).trailing_zeros()
    };
    Rank(src ^ (1u32 << flip_bit))
}

fn k_regular_distances(origin: u32, n: u32, degree: usize) -> Result<Vec<u32>> {
    let len = usize::try_from(n)
        .map_err(|_| NexarError::InvalidConfig(format!("world_size {n} does not fit in usize")))?;
    let mut dist = vec![u32::MAX; len];
    let origin_idx = usize::try_from(origin)
        .map_err(|_| NexarError::InvalidConfig(format!("rank {origin} does not fit in usize")))?;
    if let Some(slot) = dist.get_mut(origin_idx) {
        *slot = 0;
    }
    let mut queue = VecDeque::new();
    queue.push_back(origin);
    while let Some(curr) = queue.pop_front() {
        let curr_idx = usize::try_from(curr)
            .map_err(|_| NexarError::InvalidConfig("rank conversion overflow".into()))?;
        let curr_dist = dist.get(curr_idx).copied().unwrap_or(u32::MAX);
        for nb in k_regular_neighbors(curr, n, degree) {
            let nb_idx = nb.as_usize()?;
            if let Some(slot) = dist.get_mut(nb_idx)
                && *slot == u32::MAX
            {
                *slot = curr_dist.saturating_add(1);
                queue.push_back(nb.get());
            }
        }
    }
    Ok(dist)
}

fn k_regular_diameter(n: u32, degree: usize) -> Result<u32> {
    let dist = k_regular_distances(0, n, degree)?;
    let max_d = dist.into_iter().max().unwrap_or(u32::MAX);
    if max_d == u32::MAX {
        return Err(NexarError::InvalidConfig(format!(
            "KRegular degree {degree} with world_size {n} is disconnected"
        )));
    }
    Ok(max_d)
}

fn k_regular_next_hop(src: u32, dst: u32, n: u32, degree: usize) -> Rank {
    let n64 = u64::from(n);
    let s = u64::from(src);
    let d = u64::from(dst);
    let cw = (d + n64 - s) % n64;
    let ccw = n64 - cw;
    let min_dist = cw.min(ccw);
    let half = u64::try_from(degree / 2).unwrap_or(0);

    let direct_hops = if half > 0 {
        min_dist.div_ceil(half)
    } else {
        u64::MAX
    };

    if degree % 2 == 1 {
        let mid = n64 / 2;
        let rem = cw.abs_diff(mid);
        let anti_hops = if rem == 0 {
            1
        } else if half > 0 {
            1u64.saturating_add(rem.div_ceil(half))
        } else {
            u64::MAX
        };
        if anti_hops < direct_hops {
            let opp = (s + mid) % n64;
            return Rank(u32::try_from(opp).unwrap_or(0));
        }
    }

    let step = min_dist.min(half);
    let next = if cw <= ccw {
        (s + step) % n64
    } else {
        (s + n64 - step) % n64
    };
    Rank(u32::try_from(next).unwrap_or(0))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    fn assert_graph_invariants(topo: TopologyStrategy, n: u32) {
        assert!(topo.is_connected(n), "{topo:?} disconnected for n={n}");
        let diam = topo.diameter(n).unwrap();
        for u in 0..n {
            let nbs = topo.neighbors(Rank(u), n).unwrap();
            let mut sorted = nbs.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(nbs, sorted, "neighbors not sorted/deduped");
            assert!(!nbs.contains(&Rank(u)), "self-edge found");
            for v in &nbs {
                let back = topo.neighbors(*v, n).unwrap();
                assert!(back.contains(&Rank(u)), "asymmetric edge {u}->{v}");
            }
            for dst in 0..n {
                let mut curr = Rank(u);
                let mut hops = 0u32;
                while curr != Rank(dst) {
                    let next = topo.next_hop(curr, Rank(dst), n).unwrap();
                    assert!(
                        topo.neighbors(curr, n).unwrap().contains(&next),
                        "next_hop not a neighbor"
                    );
                    curr = next;
                    hops += 1;
                    assert!(
                        hops <= diam,
                        "{topo:?} n={n} {u}->{dst} exceeded diameter {diam}"
                    );
                }
            }
        }
    }

    #[test]
    fn all_topologies_small_and_non_power_of_two() {
        for n in [1, 2, 3, 4, 5, 6, 7, 8, 9] {
            for topo in [
                TopologyStrategy::FullMesh,
                TopologyStrategy::Ring,
                TopologyStrategy::Tree,
                TopologyStrategy::Hypercube,
            ] {
                assert_graph_invariants(topo, n);
            }
        }
        assert_graph_invariants(TopologyStrategy::KRegular { degree: 0 }, 1);
        assert_graph_invariants(TopologyStrategy::KRegular { degree: 1 }, 2);
        assert_graph_invariants(TopologyStrategy::KRegular { degree: 2 }, 5);
        assert_graph_invariants(TopologyStrategy::KRegular { degree: 3 }, 6);
        assert_graph_invariants(TopologyStrategy::KRegular { degree: 4 }, 7);
        assert_graph_invariants(TopologyStrategy::KRegular { degree: 3 }, 8);
    }

    #[test]
    fn validation_rejects_invalid_configs() {
        assert!(TopologyStrategy::FullMesh.validate(0).is_err());
        assert!(
            TopologyStrategy::KRegular { degree: 1 }
                .validate(1)
                .is_err()
        );
        assert!(
            TopologyStrategy::KRegular { degree: 0 }
                .validate(4)
                .is_err()
        );
        assert!(
            TopologyStrategy::KRegular { degree: 4 }
                .validate(4)
                .is_err()
        );
        assert!(
            TopologyStrategy::KRegular { degree: 3 }
                .validate(5)
                .is_err()
        );
        assert!(!TopologyStrategy::KRegular { degree: 1 }.is_connected(4));
        assert!(
            TopologyStrategy::Ring
                .next_hop(Rank(0), Rank(4), 4)
                .is_err()
        );
    }

    #[test]
    fn sparse_neighbor_counts_and_diameters() {
        assert_eq!(TopologyStrategy::Ring.diameter(1).unwrap(), 0);
        assert_eq!(TopologyStrategy::Ring.diameter(2).unwrap(), 1);
        assert_eq!(TopologyStrategy::Ring.diameter(4).unwrap(), 2);
        assert_eq!(TopologyStrategy::Ring.diameter(5).unwrap(), 2);
        assert_eq!(TopologyStrategy::Hypercube.diameter(5).unwrap(), 3);
        assert_eq!(TopologyStrategy::Tree.diameter(4).unwrap(), 3);
        assert_eq!(TopologyStrategy::Tree.diameter(6).unwrap(), 4);
        assert_eq!(TopologyStrategy::Tree.diameter(12).unwrap(), 6);
        assert_eq!(
            TopologyStrategy::KRegular { degree: 3 }
                .neighbors(Rank(0), 6)
                .unwrap()
                .len(),
            3
        );
    }
}
