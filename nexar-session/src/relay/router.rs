//! Rank-free publish/subscribe and unicast [`RelayRouter`] with bounded fan-out.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nexar_core::{PeerId, Result};
use tokio::sync::mpsc;

use crate::relay::crypto::{PeerKeyResolver, verify_envelope};
use crate::relay::dedup::SeenCache;
use crate::relay::envelope::{RELAY_WIRE_VERSION, RelayEnvelope, RelayTarget};
use crate::relay::router_types::{
    AtomicRelayStats, DropReason, RelayConfig, RelayStats, RouteOutcome, SubscriptionId,
};
use crate::relay::topic::{Topic, TopicFilter};

#[path = "router_state.rs"]
mod state;

use state::{
    LocalSub, PeerTopicSub, RouterState, fanout_items, prepare_forward, send_to_inbox,
    try_send_first,
};

/// Rank-free relay router handling unicast next-hop fallback and hierarchical topic fan-out.
///
/// Outbound deliveries use non-blocking `try_send` on bounded channels so slow consumers
/// never stall publishers or fast sibling subscribers.
pub struct RelayRouter {
    local_peer: PeerId,
    config: RelayConfig,
    key_resolver: Arc<dyn PeerKeyResolver>,
    state: Mutex<RouterState>,
    stats: AtomicRelayStats,
}

impl RelayRouter {
    /// Creates a new [`RelayRouter`] bound to `local_peer`.
    ///
    /// # Errors
    ///
    /// Returns [`nexar_core::NexarError::InvalidConfig`] if `config` fails validation.
    pub fn new(
        local_peer: PeerId,
        config: RelayConfig,
        key_resolver: Arc<dyn PeerKeyResolver>,
    ) -> Result<Self> {
        config.validate()?;
        let seen = SeenCache::new(config.max_seen_capacity, config.seen_ttl_ms)?;
        Ok(Self {
            local_peer,
            config,
            key_resolver,
            state: Mutex::new(RouterState::new(seen)),
            stats: AtomicRelayStats::default(),
        })
    }

    /// Returns this router's local [`PeerId`].
    #[must_use]
    pub const fn local_peer(&self) -> PeerId {
        self.local_peer
    }

    /// Returns the router configuration.
    #[must_use]
    pub const fn config(&self) -> &RelayConfig {
        &self.config
    }

    /// Registers a bounded inbox receiving verified unicast envelopes targeting `local_peer`.
    pub fn register_local_peer_inbox(&self, capacity: usize) -> mpsc::Receiver<RelayEnvelope> {
        let (tx, rx) = mpsc::channel(capacity.max(1));
        self.lock().local_peer_inbox = Some(tx);
        rx
    }

    /// Registers or replaces the outbound bounded queue for directly connected `peer`.
    pub fn add_peer_link(&self, peer: PeerId, tx: mpsc::Sender<RelayEnvelope>) {
        self.lock().peer_links.insert(peer, tx);
    }

    /// Removes the outbound link for `peer` and clears its topic subscriptions.
    pub fn remove_peer_link(&self, peer: &PeerId) {
        let mut st = self.lock();
        st.peer_links.remove(peer);
        st.remove_all_peer_subs(*peer);
    }

    /// Removes the outbound link for `peer` only if it still points to `expected_tx`.
    ///
    /// Prevents a closing task from deleting a newly reconnected session.
    pub fn remove_peer_link_if_same(
        &self,
        peer: &PeerId,
        expected_tx: &mpsc::Sender<RelayEnvelope>,
    ) -> bool {
        self.lock().remove_peer_link_if_same(peer, expected_tx)
    }

    /// Appends `next_hop` to the ordered unicast fallback list for `target`.
    pub fn add_peer_route(&self, target: PeerId, next_hop: PeerId) {
        let mut st = self.lock();
        let entry = st.peer_routes.entry(target).or_default();
        if !entry.contains(&next_hop) {
            entry.push(next_hop);
        }
    }

    /// Removes `next_hop` from the unicast fallback list for `target`.
    pub fn remove_peer_route(&self, target: &PeerId, next_hop: &PeerId) {
        let mut st = self.lock();
        let remove_key = if let Some(list) = st.peer_routes.get_mut(target) {
            list.retain(|h| h != next_hop);
            list.is_empty()
        } else {
            false
        };
        if remove_key {
            st.peer_routes.remove(target);
        }
    }

    /// Replaces the ordered fallback list of default upstream relay peers.
    pub fn set_default_upstream(&self, hops: Vec<PeerId>) {
        self.lock().default_upstream = hops;
    }

    /// Registers a local topic subscription using the router's default channel capacity.
    pub fn subscribe_local(
        &self,
        filter: TopicFilter,
    ) -> (SubscriptionId, mpsc::Receiver<RelayEnvelope>) {
        self.subscribe_local_with_capacity(filter, self.config.subscriber_channel_capacity)
    }

    /// Registers a local topic subscription with an explicit bounded channel capacity.
    pub fn subscribe_local_with_capacity(
        &self,
        filter: TopicFilter,
        capacity: usize,
    ) -> (SubscriptionId, mpsc::Receiver<RelayEnvelope>) {
        let (tx, rx) = mpsc::channel(capacity.max(1));
        let mut st = self.lock();
        let id = st.alloc_sub_id();
        let sub = LocalSub {
            id,
            filter: filter.clone(),
            tx,
        };
        if filter.is_wildcard() {
            st.wildcard_local.push(sub);
        } else {
            st.exact_local
                .entry(filter.as_str().to_owned())
                .or_default()
                .push(sub);
        }
        (id, rx)
    }

    /// Removes a local subscription by [`SubscriptionId`].
    pub fn unsubscribe_local(&self, id: SubscriptionId) -> bool {
        self.lock().remove_local_sub(id)
    }

    /// Subscribes a downstream relay `peer` to `filter` and returns its [`SubscriptionId`].
    pub fn add_topic_peer(&self, filter: TopicFilter, peer: PeerId) -> SubscriptionId {
        let mut st = self.lock();
        let id = st.alloc_sub_id();
        let sub = PeerTopicSub {
            id,
            filter: filter.clone(),
            peer,
        };
        if filter.is_wildcard() {
            st.wildcard_peer.push(sub);
        } else {
            st.exact_peer
                .entry(filter.as_str().to_owned())
                .or_default()
                .push(sub);
        }
        id
    }

    /// Removes a downstream peer topic subscription by [`SubscriptionId`].
    pub fn remove_topic_peer(&self, id: SubscriptionId) -> bool {
        self.lock().remove_peer_sub(id)
    }

    /// Removes all topic subscriptions owned by `peer`.
    pub fn remove_peer_subscriptions(&self, peer: PeerId) {
        self.lock().remove_all_peer_subs(peer);
    }

    /// Publishes an envelope originating locally on this router.
    pub fn publish_local(&self, env: RelayEnvelope, now_ms: u64) -> RouteOutcome {
        self.route_envelope(None, env, now_ms)
    }

    /// Processes an envelope through bounds, expiry, dedup, loop, signature, TTL, and fan-out.
    pub fn route_envelope(
        &self,
        incoming_peer: Option<PeerId>,
        env: RelayEnvelope,
        now_ms: u64,
    ) -> RouteOutcome {
        self.stats.received.fetch_add(1, Ordering::Relaxed);

        if env.validate().is_err()
            || env.header.version != RELAY_WIRE_VERSION
            || env.payload.len() > self.config.max_envelope_payload_bytes
        {
            return self.drop_with(
                &self.stats.dropped_invalid_envelope,
                DropReason::InvalidEnvelope,
            );
        }
        if now_ms > env.header.expires_at_ms {
            return self.drop_with(&self.stats.dropped_expired, DropReason::Expired);
        }
        // Read-only dedup fast skip; never mutate SeenCache before auth succeeds.
        if self.lock().seen.contains_now(&env.header.id) {
            return self.drop_with(&self.stats.dropped_duplicate, DropReason::Duplicate);
        }
        if incoming_peer.is_some()
            && (incoming_peer == Some(self.local_peer)
                || env.header.visited_hops.contains(&self.local_peer))
        {
            return self.drop_with(&self.stats.dropped_loop, DropReason::Loop);
        }

        let mut sig_verified = false;
        if self.config.verify_signatures_on_forward {
            if verify_envelope(&env, self.key_resolver.as_ref()).is_err() {
                return self.drop_with(
                    &self.stats.dropped_invalid_sig,
                    DropReason::InvalidSignature,
                );
            }
            sig_verified = true;
        }

        match &env.header.target {
            RelayTarget::Peer(target) => {
                self.route_unicast(*target, incoming_peer, env, sig_verified)
            }
            RelayTarget::Topic(topic) => {
                self.route_topic(topic.clone(), incoming_peer, env, sig_verified)
            }
        }
    }

    fn commit_seen_if_needed(&self, id: crate::relay::envelope::EnvelopeId) -> bool {
        if !self.lock().seen.check_and_insert_now(id) {
            self.stats.dropped_duplicate.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        true
    }

    /// Returns a snapshot of router counters.
    #[must_use]
    pub fn stats(&self) -> RelayStats {
        self.stats.snapshot()
    }

    fn drop_with(
        &self,
        counter: &std::sync::atomic::AtomicU64,
        reason: DropReason,
    ) -> RouteOutcome {
        counter.fetch_add(1, Ordering::Relaxed);
        RouteOutcome {
            dropped_reason: Some(reason),
            ..RouteOutcome::default()
        }
    }

    fn route_unicast(
        &self,
        target: PeerId,
        incoming_peer: Option<PeerId>,
        env: RelayEnvelope,
        sig_verified: bool,
    ) -> RouteOutcome {
        if target == self.local_peer {
            return self.deliver_local_inbox(env, sig_verified);
        }
        let Some(forwarded) = prepare_forward(self.local_peer, env) else {
            return self.drop_with(&self.stats.dropped_ttl, DropReason::TtlExhausted);
        };
        let mut st = self.lock();
        if st.seen.contains_now(&forwarded.header.id) {
            return self.drop_with(&self.stats.dropped_duplicate, DropReason::Duplicate);
        }
        let candidates = st.collect_unicast_candidates(
            target,
            self.local_peer,
            incoming_peer,
            &forwarded.header.visited_hops,
        );
        if candidates.is_empty() {
            return self.drop_with(&self.stats.dropped_unroutable, DropReason::Unroutable);
        }
        let (sent, dead_peers) = try_send_first(
            candidates,
            &forwarded,
            self.config.slow_consumer_policy,
            &self.stats,
        );
        if !dead_peers.is_empty() {
            st.cleanup_dead_peers(&dead_peers);
        }
        if sent == 0 {
            self.drop_with(&self.stats.dropped_unroutable, DropReason::Unroutable)
        } else {
            let _ = st.seen.check_and_insert_now(forwarded.header.id);
            drop(st);
            self.stats.forwarded.fetch_add(1, Ordering::Relaxed);
            RouteOutcome {
                forwarded_peers: sent,
                ..RouteOutcome::default()
            }
        }
    }

    fn deliver_local_inbox(&self, env: RelayEnvelope, sig_verified: bool) -> RouteOutcome {
        if !sig_verified && verify_envelope(&env, self.key_resolver.as_ref()).is_err() {
            return self.drop_with(
                &self.stats.dropped_invalid_sig,
                DropReason::InvalidSignature,
            );
        }
        let env_id = env.header.id;
        let mut st = self.lock();
        if st.seen.contains_now(&env_id) {
            return self.drop_with(&self.stats.dropped_duplicate, DropReason::Duplicate);
        }
        let inbox = st.local_peer_inbox.clone();
        let failed_tx = inbox.clone();
        let (outcome, closed) = send_to_inbox(inbox, env, &self.stats);
        if outcome.delivered_local > 0 {
            let _ = st.seen.check_and_insert_now(env_id);
        }
        if closed
            && let Some(ref tx) = failed_tx
            && st
                .local_peer_inbox
                .as_ref()
                .is_some_and(|cur| cur.same_channel(tx))
        {
            st.local_peer_inbox = None;
        }
        outcome
    }

    fn route_topic(
        &self,
        topic: Topic,
        incoming_peer: Option<PeerId>,
        env: RelayEnvelope,
        sig_verified: bool,
    ) -> RouteOutcome {
        let (local_targets, peer_targets) = {
            let st = self.lock();
            (
                st.collect_local_matches(&topic),
                st.collect_peer_matches(
                    &topic,
                    self.local_peer,
                    incoming_peer,
                    &env.header.visited_hops,
                ),
            )
        };
        if local_targets.is_empty() && peer_targets.is_empty() {
            return self.drop_with(&self.stats.dropped_unroutable, DropReason::Unroutable);
        }
        if !local_targets.is_empty()
            && !sig_verified
            && verify_envelope(&env, self.key_resolver.as_ref()).is_err()
        {
            return self.drop_with(
                &self.stats.dropped_invalid_sig,
                DropReason::InvalidSignature,
            );
        }
        let env_id = env.header.id;
        let (mut remaining_env, pre_forwarded) = if local_targets.is_empty() {
            let Some(forwarded) = prepare_forward(self.local_peer, env) else {
                return self.drop_with(&self.stats.dropped_ttl, DropReason::TtlExhausted);
            };
            (None, Some(forwarded))
        } else {
            (Some(env), None)
        };
        if !self.commit_seen_if_needed(env_id) {
            return RouteOutcome {
                dropped_reason: Some(DropReason::Duplicate),
                ..RouteOutcome::default()
            };
        }

        let mut delivered_local = 0usize;
        if let Some(ref env_ref) = remaining_env {
            let (delivered, dead_subs) = fanout_items(
                local_targets,
                env_ref,
                self.config.slow_consumer_policy,
                &self.stats,
            );
            delivered_local = delivered;
            if delivered_local > 0 {
                self.stats
                    .delivered_local
                    .fetch_add(delivered_local as u64, Ordering::Relaxed);
            }
            if !dead_subs.is_empty() {
                self.lock().remove_local_subs(&dead_subs);
            }
        }

        let mut forwarded_peers = 0usize;
        let mut dropped_reason = None;
        if !peer_targets.is_empty() {
            let forwarded = pre_forwarded.or_else(|| {
                remaining_env
                    .take()
                    .and_then(|e| prepare_forward(self.local_peer, e))
            });
            if let Some(forwarded) = forwarded {
                let (sent, dead_peers) = fanout_items(
                    peer_targets,
                    &forwarded,
                    self.config.slow_consumer_policy,
                    &self.stats,
                );
                forwarded_peers = sent;
                if forwarded_peers > 0 {
                    self.stats
                        .forwarded
                        .fetch_add(forwarded_peers as u64, Ordering::Relaxed);
                }
                if !dead_peers.is_empty() {
                    self.lock().cleanup_dead_peers(&dead_peers);
                }
            } else {
                self.stats.dropped_ttl.fetch_add(1, Ordering::Relaxed);
                if delivered_local == 0 {
                    dropped_reason = Some(DropReason::TtlExhausted);
                }
            }
        }

        RouteOutcome {
            delivered_local,
            forwarded_peers,
            dropped_reason,
        }
    }

    fn lock(&self) -> MutexGuard<'_, RouterState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
#[path = "router_tests.rs"]
mod tests;
