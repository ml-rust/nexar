//! Endpoint resolution trait, static resolver, and RFC 2782 SRV ordering.

use std::sync::Arc;

use nexar_core::{BoxFuture, DialTarget, Result};

use crate::backoff::{OsRandomSource, RandomSource};

/// Weighted SRV endpoint candidate following RFC 2782 priority and weight rules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SrvRecord {
    /// Lower numeric priority values are tried first.
    pub priority: u16,
    /// Relative selection weight among records with equal priority.
    pub weight: u16,
    /// Concrete target address or hostname to dial.
    pub target: DialTarget,
}

/// Resolved endpoint candidate ordered for connection attempts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedEndpoint {
    /// Concrete target address or hostname to dial.
    pub target: DialTarget,
    /// Priority copied from the originating SRV record (`0` for static targets).
    pub priority: u16,
    /// Weight copied from the originating SRV record (`0` for static targets).
    pub weight: u16,
}

/// Asynchronous resolver that yields ordered target candidates for dialing.
pub trait EndpointResolver: Send + Sync {
    /// Resolves and orders endpoints for the next connection cycle.
    fn resolve(&self) -> BoxFuture<'_, Result<Vec<ResolvedEndpoint>>>;
}

/// Orders SRV records per RFC 2782 (ascending priority, weighted random selection).
///
/// Within each priority group, `weight == 0` entries are placed before positive-weight
/// entries so they remain eligible when the random draw is `0`.
pub fn order_srv_records(records: &[SrvRecord], rng: &dyn RandomSource) -> Vec<ResolvedEndpoint> {
    if records.is_empty() {
        return Vec::new();
    }

    let mut sorted: Vec<SrvRecord> = records.to_vec();
    sorted.sort_by_key(|rec| rec.priority);

    let mut ordered = Vec::with_capacity(sorted.len());
    let mut start = 0usize;

    while start < sorted.len() {
        let Some(first) = sorted.get(start) else {
            break;
        };
        let group_priority = first.priority;
        let mut end = start.saturating_add(1);
        while let Some(next) = sorted.get(end) {
            if next.priority == group_priority {
                end = end.saturating_add(1);
            } else {
                break;
            }
        }

        if let Some(group_slice) = sorted.get(start..end) {
            order_priority_group(group_slice, rng, &mut ordered);
        }
        start = end;
    }

    ordered
}

fn order_priority_group(
    group: &[SrvRecord],
    rng: &dyn RandomSource,
    out: &mut Vec<ResolvedEndpoint>,
) {
    let mut remaining: Vec<SrvRecord> = Vec::with_capacity(group.len());
    for rec in group {
        if rec.weight == 0 {
            remaining.push(rec.clone());
        }
    }
    for rec in group {
        if rec.weight > 0 {
            remaining.push(rec.clone());
        }
    }

    while !remaining.is_empty() {
        let total: u64 = remaining
            .iter()
            .fold(0u64, |acc, rec| acc.saturating_add(u64::from(rec.weight)));
        let draw = if total == 0 {
            0
        } else {
            let modulus = total.saturating_add(1);
            rng.next_u64() % modulus
        };

        let mut running = 0u64;
        let mut selected_idx = 0usize;
        for (idx, rec) in remaining.iter().enumerate() {
            running = running.saturating_add(u64::from(rec.weight));
            if running >= draw {
                selected_idx = idx;
                break;
            }
        }

        let rec = remaining.remove(selected_idx);
        out.push(ResolvedEndpoint {
            target: rec.target,
            priority: rec.priority,
            weight: rec.weight,
        });
    }
}

/// In-memory [`EndpointResolver`] backed by static targets or SRV records.
pub struct StaticEndpointResolver {
    records: Vec<SrvRecord>,
    weighted: bool,
    rng: Arc<dyn RandomSource>,
}

impl StaticEndpointResolver {
    /// Creates a resolver that preserves the exact order of `targets`.
    #[must_use]
    pub fn from_targets(targets: Vec<DialTarget>) -> Self {
        let records = targets
            .into_iter()
            .map(|target| SrvRecord {
                priority: 0,
                weight: 0,
                target,
            })
            .collect();
        Self {
            records,
            weighted: false,
            rng: Arc::new(OsRandomSource),
        }
    }

    /// Creates a resolver that orders `records` according to RFC 2782 on each resolve call.
    #[must_use]
    pub fn from_srv(records: Vec<SrvRecord>) -> Self {
        Self {
            records,
            weighted: true,
            rng: Arc::new(OsRandomSource),
        }
    }

    /// Replaces the randomness source used for RFC 2782 weighted selection.
    #[must_use]
    pub fn with_rng(mut self, rng: Arc<dyn RandomSource>) -> Self {
        self.rng = rng;
        self
    }
}

impl EndpointResolver for StaticEndpointResolver {
    fn resolve(&self) -> BoxFuture<'_, Result<Vec<ResolvedEndpoint>>> {
        let endpoints = if self.weighted {
            order_srv_records(&self.records, self.rng.as_ref())
        } else {
            self.records
                .iter()
                .map(|rec| ResolvedEndpoint {
                    target: rec.target.clone(),
                    priority: rec.priority,
                    weight: rec.weight,
                })
                .collect()
        };
        Box::pin(async move { Ok(endpoints) })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::backoff::SeededRng;

    fn sim_srv(name: &str, priority: u16, weight: u16) -> SrvRecord {
        SrvRecord {
            priority,
            weight,
            target: DialTarget::Sim(name.into()),
        }
    }

    #[test]
    fn order_srv_records_groups_by_ascending_priority() {
        let records = vec![
            sim_srv("p20", 20, 10),
            sim_srv("p5", 5, 10),
            sim_srv("p10-a", 10, 0),
            sim_srv("p10-b", 10, 10),
        ];
        let rng = SeededRng::new(1);
        let ordered = order_srv_records(&records, &rng);
        assert_eq!(ordered.len(), 4);
        assert_eq!(ordered[0].priority, 5);
        assert_eq!(ordered[1].priority, 10);
        assert_eq!(ordered[2].priority, 10);
        assert_eq!(ordered[3].priority, 20);
    }

    #[test]
    fn order_srv_records_respects_relative_weights() {
        let records = vec![sim_srv("light", 10, 1), sim_srv("heavy", 10, 99)];
        let rng = SeededRng::new(2025);
        let mut heavy_first = 0usize;
        for _ in 0..500 {
            let ordered = order_srv_records(&records, &rng);
            if ordered[0].target == DialTarget::Sim("heavy".into()) {
                heavy_first += 1;
            }
        }
        assert!(
            heavy_first > 440,
            "expected heavy record to win first slot most of the time, got {heavy_first}/500"
        );
    }

    #[test]
    fn order_srv_records_handles_empty_and_zero_weight() {
        let rng = SeededRng::new(9);
        assert!(order_srv_records(&[], &rng).is_empty());

        let zeros = vec![sim_srv("z1", 1, 0), sim_srv("z2", 1, 0)];
        let ordered = order_srv_records(&zeros, &rng);
        assert_eq!(ordered.len(), 2);
        assert_eq!(ordered[0].target, DialTarget::Sim("z1".into()));
        assert_eq!(ordered[1].target, DialTarget::Sim("z2".into()));
    }

    #[tokio::test]
    async fn static_resolver_preserves_target_order() {
        let targets = vec![DialTarget::Sim("a".into()), DialTarget::Sim("b".into())];
        let resolver = StaticEndpointResolver::from_targets(targets.clone());
        let resolved = resolver.resolve().await.unwrap();
        let got: Vec<DialTarget> = resolved.into_iter().map(|e| e.target).collect();
        assert_eq!(got, targets);
    }
}
