//! Internal routing tables and subscription indexes for [`super::RelayRouter`].

use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering;

use nexar_core::PeerId;
use tokio::sync::mpsc;
use tokio::sync::mpsc::error::TrySendError;

use crate::relay::dedup::SeenCache;
use crate::relay::envelope::{MAX_VISITED_HOPS, RelayEnvelope};
use crate::relay::router_types::{
    AtomicRelayStats, DropReason, RouteOutcome, SlowConsumerPolicy, SubscriptionId,
};
use crate::relay::topic::{Topic, TopicFilter};

pub(super) struct LocalSub {
    pub(super) id: SubscriptionId,
    pub(super) filter: TopicFilter,
    pub(super) tx: mpsc::Sender<RelayEnvelope>,
}

pub(super) struct PeerTopicSub {
    pub(super) id: SubscriptionId,
    pub(super) filter: TopicFilter,
    pub(super) peer: PeerId,
}

pub(super) struct RouterState {
    pub(super) seen: SeenCache,
    pub(super) next_sub_id: u64,
    pub(super) local_peer_inbox: Option<mpsc::Sender<RelayEnvelope>>,
    pub(super) peer_links: HashMap<PeerId, mpsc::Sender<RelayEnvelope>>,
    pub(super) peer_routes: HashMap<PeerId, Vec<PeerId>>,
    pub(super) default_upstream: Vec<PeerId>,
    pub(super) exact_local: HashMap<String, Vec<LocalSub>>,
    pub(super) wildcard_local: Vec<LocalSub>,
    pub(super) exact_peer: HashMap<String, Vec<PeerTopicSub>>,
    pub(super) wildcard_peer: Vec<PeerTopicSub>,
}

impl RouterState {
    pub(super) fn new(seen: SeenCache) -> Self {
        Self {
            seen,
            next_sub_id: 1,
            local_peer_inbox: None,
            peer_links: HashMap::new(),
            peer_routes: HashMap::new(),
            default_upstream: Vec::new(),
            exact_local: HashMap::new(),
            wildcard_local: Vec::new(),
            exact_peer: HashMap::new(),
            wildcard_peer: Vec::new(),
        }
    }

    pub(super) fn alloc_sub_id(&mut self) -> SubscriptionId {
        let id = self.next_sub_id;
        self.next_sub_id = self.next_sub_id.saturating_add(1);
        SubscriptionId(id)
    }

    pub(super) fn collect_local_matches(
        &self,
        topic: &Topic,
    ) -> Vec<(SubscriptionId, mpsc::Sender<RelayEnvelope>)> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        if let Some(list) = self.exact_local.get(topic.as_str()) {
            for sub in list {
                if seen.insert(sub.id) {
                    out.push((sub.id, sub.tx.clone()));
                }
            }
        }
        for sub in &self.wildcard_local {
            if sub.filter.matches(topic) && seen.insert(sub.id) {
                out.push((sub.id, sub.tx.clone()));
            }
        }
        out
    }

    pub(super) fn collect_peer_matches(
        &self,
        topic: &Topic,
        local_peer: PeerId,
        incoming_peer: Option<PeerId>,
        visited_hops: &[PeerId],
    ) -> Vec<(PeerId, mpsc::Sender<RelayEnvelope>)> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut push_if_eligible = |peer: PeerId| {
            if peer == local_peer
                || incoming_peer == Some(peer)
                || visited_hops.contains(&peer)
                || !seen.insert(peer)
            {
                return;
            }
            if let Some(tx) = self.peer_links.get(&peer) {
                out.push((peer, tx.clone()));
            }
        };
        if let Some(list) = self.exact_peer.get(topic.as_str()) {
            for sub in list {
                push_if_eligible(sub.peer);
            }
        }
        for sub in &self.wildcard_peer {
            if sub.filter.matches(topic) {
                push_if_eligible(sub.peer);
            }
        }
        out
    }

    pub(super) fn collect_unicast_candidates(
        &self,
        target: PeerId,
        local_peer: PeerId,
        incoming_peer: Option<PeerId>,
        visited_hops: &[PeerId],
    ) -> Vec<(PeerId, mpsc::Sender<RelayEnvelope>)> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut push_if_eligible = |peer: PeerId| {
            if peer == local_peer
                || incoming_peer == Some(peer)
                || visited_hops.contains(&peer)
                || !seen.insert(peer)
            {
                return;
            }
            if let Some(tx) = self.peer_links.get(&peer) {
                out.push((peer, tx.clone()));
            }
        };
        if let Some(routes) = self.peer_routes.get(&target) {
            for &hop in routes {
                push_if_eligible(hop);
            }
        }
        if self.peer_links.contains_key(&target) {
            push_if_eligible(target);
        }
        for &hop in &self.default_upstream {
            push_if_eligible(hop);
        }
        out
    }

    pub(super) fn remove_local_sub(&mut self, id: SubscriptionId) -> bool {
        let mut removed = false;
        let before = self.wildcard_local.len();
        self.wildcard_local.retain(|s| s.id != id);
        if self.wildcard_local.len() != before {
            removed = true;
        }
        self.exact_local.retain(|_, list| {
            let len = list.len();
            list.retain(|s| s.id != id);
            if list.len() != len {
                removed = true;
            }
            !list.is_empty()
        });
        removed
    }

    pub(super) fn remove_peer_sub(&mut self, id: SubscriptionId) -> bool {
        let mut removed = false;
        let before = self.wildcard_peer.len();
        self.wildcard_peer.retain(|s| s.id != id);
        if self.wildcard_peer.len() != before {
            removed = true;
        }
        self.exact_peer.retain(|_, list| {
            let len = list.len();
            list.retain(|s| s.id != id);
            if list.len() != len {
                removed = true;
            }
            !list.is_empty()
        });
        removed
    }

    pub(super) fn remove_all_peer_subs(&mut self, peer: PeerId) {
        self.wildcard_peer.retain(|s| s.peer != peer);
        self.exact_peer.retain(|_, list| {
            list.retain(|s| s.peer != peer);
            !list.is_empty()
        });
    }

    pub(super) fn cleanup_dead_peers(
        &mut self,
        dead_peers: &[(PeerId, mpsc::Sender<RelayEnvelope>)],
    ) {
        for (peer, failed_tx) in dead_peers {
            self.remove_peer_link_if_same(peer, failed_tx);
        }
    }

    pub(super) fn remove_peer_link_if_same(
        &mut self,
        peer: &PeerId,
        expected_tx: &mpsc::Sender<RelayEnvelope>,
    ) -> bool {
        let matches = self
            .peer_links
            .get(peer)
            .is_some_and(|current| current.same_channel(expected_tx));
        if matches {
            self.peer_links.remove(peer);
            self.remove_all_peer_subs(*peer);
        }
        matches
    }

    pub(super) fn remove_local_subs(
        &mut self,
        dead_subs: &[(SubscriptionId, mpsc::Sender<RelayEnvelope>)],
    ) {
        for (sub_id, failed_tx) in dead_subs {
            self.remove_local_sub_if_same(*sub_id, failed_tx);
        }
    }

    fn remove_local_sub_if_same(
        &mut self,
        id: SubscriptionId,
        failed_tx: &mpsc::Sender<RelayEnvelope>,
    ) {
        self.wildcard_local
            .retain(|s| s.id != id || !s.tx.same_channel(failed_tx));
        self.exact_local.retain(|_, list| {
            list.retain(|s| s.id != id || !s.tx.same_channel(failed_tx));
            !list.is_empty()
        });
    }
}

pub(super) fn prepare_forward(local_peer: PeerId, mut env: RelayEnvelope) -> Option<RelayEnvelope> {
    if env.header.ttl == 0 || env.header.visited_hops.len() >= MAX_VISITED_HOPS {
        return None;
    }
    env.header.ttl -= 1;
    env.header.visited_hops.push(local_peer);
    Some(env)
}

pub(super) fn try_send_first(
    candidates: Vec<(PeerId, mpsc::Sender<RelayEnvelope>)>,
    env: &RelayEnvelope,
    policy: SlowConsumerPolicy,
    stats: &AtomicRelayStats,
) -> (usize, Vec<(PeerId, mpsc::Sender<RelayEnvelope>)>) {
    let mut dead = Vec::new();
    for (peer, tx) in candidates {
        match tx.try_send(env.clone()) {
            Ok(()) => return (1, dead),
            Err(TrySendError::Full(_)) => {
                stats.dropped_slow_consumer.fetch_add(1, Ordering::Relaxed);
                if policy == SlowConsumerPolicy::Disconnect {
                    dead.push((peer, tx));
                }
            }
            Err(TrySendError::Closed(_)) => dead.push((peer, tx)),
        }
    }
    (0, dead)
}

pub(super) fn fanout_items<K>(
    targets: Vec<(K, mpsc::Sender<RelayEnvelope>)>,
    env: &RelayEnvelope,
    policy: SlowConsumerPolicy,
    stats: &AtomicRelayStats,
) -> (usize, Vec<(K, mpsc::Sender<RelayEnvelope>)>) {
    let mut delivered = 0usize;
    let mut dead = Vec::new();
    for (key, tx) in targets {
        match tx.try_send(env.clone()) {
            Ok(()) => delivered = delivered.saturating_add(1),
            Err(TrySendError::Full(_)) => {
                stats.dropped_slow_consumer.fetch_add(1, Ordering::Relaxed);
                if policy == SlowConsumerPolicy::Disconnect {
                    dead.push((key, tx));
                }
            }
            Err(TrySendError::Closed(_)) => dead.push((key, tx)),
        }
    }
    (delivered, dead)
}

pub(super) fn send_to_inbox(
    inbox: Option<mpsc::Sender<RelayEnvelope>>,
    env: RelayEnvelope,
    stats: &AtomicRelayStats,
) -> (RouteOutcome, bool) {
    let Some(tx) = inbox else {
        stats.dropped_unroutable.fetch_add(1, Ordering::Relaxed);
        return (
            RouteOutcome {
                dropped_reason: Some(DropReason::Unroutable),
                ..RouteOutcome::default()
            },
            false,
        );
    };
    match tx.try_send(env) {
        Ok(()) => {
            stats.delivered_local.fetch_add(1, Ordering::Relaxed);
            (
                RouteOutcome {
                    delivered_local: 1,
                    ..RouteOutcome::default()
                },
                false,
            )
        }
        Err(TrySendError::Full(_)) => {
            stats.dropped_slow_consumer.fetch_add(1, Ordering::Relaxed);
            (RouteOutcome::default(), false)
        }
        Err(TrySendError::Closed(_)) => {
            stats.dropped_unroutable.fetch_add(1, Ordering::Relaxed);
            (
                RouteOutcome {
                    dropped_reason: Some(DropReason::Unroutable),
                    ..RouteOutcome::default()
                },
                true,
            )
        }
    }
}
