//! `PeerId`- and `SessionId`-indexed registry for active [`SessionHub`](crate::hub::SessionHub) sessions.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nexar_core::{PeerId, SessionId};

use crate::admission::PerPeerLimitPolicy;
use crate::session::Session;

struct RegistryState {
    by_session_id: HashMap<SessionId, Arc<Session>>,
    by_peer: HashMap<PeerId, Vec<SessionId>>,
}

/// Thread-safe registry owning authoritative session membership for exact accounting.
///
/// Every active session is removed through this registry at most once so callers never
/// double-decrement active session metrics.
pub struct SessionRegistry {
    state: Mutex<RegistryState>,
}

impl Default for SessionRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionRegistry {
    /// Creates an empty [`SessionRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Mutex::new(RegistryState {
                by_session_id: HashMap::new(),
                by_peer: HashMap::new(),
            }),
        }
    }

    fn lock_state(&self) -> MutexGuard<'_, RegistryState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Inserts a primary `session`, enforcing `max_sessions` and `max_per_peer`.
    ///
    /// Under [`PerPeerLimitPolicy::ReplaceOldest`], returns the evicted oldest sessions so the
    /// caller can close them outside the registry lock.
    ///
    /// # Errors
    ///
    /// Returns a static rejection reason string if the session ID is duplicate or a cap is reached.
    pub fn insert_primary(
        &self,
        session: Arc<Session>,
        max_sessions: usize,
        max_per_peer: usize,
        policy: PerPeerLimitPolicy,
    ) -> std::result::Result<Vec<Arc<Session>>, &'static str> {
        if max_sessions == 0 {
            return Err("max_sessions");
        }
        if max_per_peer == 0 {
            return Err("max_sessions_per_peer");
        }

        let sid = session.session_id();
        let peer_id = session.peer_claims().peer_id;
        let mut state = self.lock_state();
        if state.by_session_id.contains_key(&sid) {
            return Err("duplicate_session_id");
        }

        let existing_for_peer = state.by_peer.get(&peer_id).map_or(0, Vec::len);
        let to_evict_count = if existing_for_peer >= max_per_peer {
            match policy {
                PerPeerLimitPolicy::RejectNew => return Err("max_sessions_per_peer"),
                PerPeerLimitPolicy::ReplaceOldest => existing_for_peer
                    .saturating_add(1)
                    .saturating_sub(max_per_peer),
            }
        } else {
            0
        };

        let projected = state
            .by_session_id
            .len()
            .saturating_sub(to_evict_count)
            .saturating_add(1);
        if projected > max_sessions {
            return Err("max_sessions");
        }

        let mut evicted = Vec::with_capacity(to_evict_count);
        if to_evict_count > 0
            && let Some(ids) = state.by_peer.get_mut(&peer_id)
        {
            let count = to_evict_count.min(ids.len());
            let kept = ids.split_off(count);
            let old_ids = std::mem::replace(ids, kept);
            for old_sid in old_ids {
                if let Some(old_session) = state.by_session_id.remove(&old_sid) {
                    evicted.push(old_session);
                }
            }
        }

        state.by_session_id.insert(sid, session);
        state.by_peer.entry(peer_id).or_default().push(sid);
        Ok(evicted)
    }

    /// Removes and returns the session with `session_id`, if still registered.
    #[must_use]
    pub fn remove(&self, session_id: SessionId) -> Option<Arc<Session>> {
        let mut state = self.lock_state();
        remove_locked(&mut state, session_id)
    }

    /// Removes and returns the session with `session_id` only if it is the same [`Arc`] as
    /// `expected`.
    #[must_use]
    pub fn remove_if_same(
        &self,
        session_id: SessionId,
        expected: &Arc<Session>,
    ) -> Option<Arc<Session>> {
        let mut state = self.lock_state();
        let matches = state
            .by_session_id
            .get(&session_id)
            .is_some_and(|cur| Arc::ptr_eq(cur, expected));
        if !matches {
            return None;
        }
        remove_locked(&mut state, session_id)
    }

    /// Removes and returns all sessions registered under `peer_id`.
    #[must_use]
    pub fn remove_peer(&self, peer_id: &PeerId) -> Vec<Arc<Session>> {
        let mut state = self.lock_state();
        let Some(ids) = state.by_peer.remove(peer_id) else {
            return Vec::new();
        };
        let mut removed = Vec::with_capacity(ids.len());
        for sid in ids {
            if let Some(session) = state.by_session_id.remove(&sid) {
                removed.push(session);
            }
        }
        removed
    }

    /// Atomically removes and returns only those target sessions that still match by [`Arc`]
    /// identity under a single registry lock.
    #[must_use]
    pub fn remove_if_same_batch(&self, targets: &[(SessionId, Arc<Session>)]) -> Vec<Arc<Session>> {
        if targets.is_empty() {
            return Vec::new();
        }
        let mut state = self.lock_state();
        let mut removed = Vec::with_capacity(targets.len());
        for (sid, expected) in targets {
            let matches = state
                .by_session_id
                .get(sid)
                .is_some_and(|cur| Arc::ptr_eq(cur, expected));
            if matches && let Some(session) = remove_locked(&mut state, *sid) {
                removed.push(session);
            }
        }
        removed
    }

    /// Atomically removes and returns all sessions matching `pred`.
    pub fn remove_matching(&self, pred: impl Fn(&Arc<Session>) -> bool) -> Vec<Arc<Session>> {
        let mut state = self.lock_state();
        let doomed: Vec<SessionId> = state
            .by_session_id
            .iter()
            .filter(|(_, session)| pred(session))
            .map(|(sid, _)| *sid)
            .collect();
        let mut removed = Vec::with_capacity(doomed.len());
        for sid in doomed {
            if let Some(session) = remove_locked(&mut state, sid) {
                removed.push(session);
            }
        }
        removed
    }

    /// Returns the active session with `session_id`, if registered.
    #[must_use]
    pub fn get_session(&self, session_id: SessionId) -> Option<Arc<Session>> {
        self.lock_state().by_session_id.get(&session_id).cloned()
    }

    /// Returns all active sessions registered under `peer_id` in insertion order.
    #[must_use]
    pub fn sessions_for_peer(&self, peer_id: &PeerId) -> Vec<Arc<Session>> {
        let state = self.lock_state();
        let Some(ids) = state.by_peer.get(peer_id) else {
            return Vec::new();
        };
        ids.iter()
            .filter_map(|sid| state.by_session_id.get(sid).cloned())
            .collect()
    }

    /// Returns the newest active session registered under `peer_id`.
    #[must_use]
    pub fn primary_session(&self, peer_id: &PeerId) -> Option<Arc<Session>> {
        let state = self.lock_state();
        state
            .by_peer
            .get(peer_id)
            .and_then(|ids| ids.last())
            .and_then(|sid| state.by_session_id.get(sid).cloned())
    }

    /// Returns a snapshot of all connected [`PeerId`]s.
    #[must_use]
    pub fn peer_ids(&self) -> Vec<PeerId> {
        self.lock_state().by_peer.keys().copied().collect()
    }

    /// Returns a snapshot of all active sessions.
    #[must_use]
    pub fn all_sessions(&self) -> Vec<Arc<Session>> {
        self.lock_state().by_session_id.values().cloned().collect()
    }

    /// Returns the total number of registered active sessions.
    #[must_use]
    pub fn session_count(&self) -> usize {
        self.lock_state().by_session_id.len()
    }

    /// Returns the number of distinct peers with at least one active session.
    #[must_use]
    pub fn peer_count(&self) -> usize {
        self.lock_state().by_peer.len()
    }

    /// Removes and returns all registered sessions, clearing the registry.
    #[must_use]
    pub fn drain_all(&self) -> Vec<Arc<Session>> {
        let mut state = self.lock_state();
        state.by_peer.clear();
        state.by_session_id.drain().map(|(_, s)| s).collect()
    }
}

fn remove_locked(state: &mut RegistryState, session_id: SessionId) -> Option<Arc<Session>> {
    let session = state.by_session_id.remove(&session_id)?;
    let peer_id = session.peer_claims().peer_id;
    let mut remove_peer_entry = false;
    if let Some(ids) = state.by_peer.get_mut(&peer_id) {
        if let Some(pos) = ids.iter().position(|id| *id == session_id) {
            ids.remove(pos);
        }
        remove_peer_entry = ids.is_empty();
    }
    if remove_peer_entry {
        state.by_peer.remove(&peer_id);
    }
    Some(session)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::session::SessionConfig;
    use nexar_core::{
        BindAddr, Capabilities, CodecFlags, CompressionFlags, DialTarget, FeatureFlags,
        PROTOCOL_VERSION, PeerClaims, TrafficClass, Transport, TransportProfile,
    };
    use nexar_sim::SimNetwork;

    fn test_caps() -> Capabilities {
        Capabilities {
            protocol_min: 1,
            protocol_max: PROTOCOL_VERSION,
            feature_flags: FeatureFlags::DATAGRAMS,
            max_frame_bytes: 1024 * 1024,
            max_concurrent_streams: 32,
            max_datagram_bytes: 1200,
            traffic_class: TrafficClass::Control,
            transport_mask: 0xffff,
            codec_mask: CodecFlags::RAW_BYTES,
            compression_mask: CompressionFlags::NONE,
        }
    }

    async fn make_session(net: &SimNetwork, name: &str, sid: u128, peer_byte: u8) -> Arc<Session> {
        let srv_t = net.transport(format!("srv-{sid}"));
        let cli_t = net.transport_with_claims(
            format!("cli-{name}-{sid}"),
            PeerClaims::from_peer_id(PeerId::from_spki_sha256([peer_byte; 32])),
        );
        let ep = srv_t
            .bind(
                BindAddr::Sim(format!("srv-{sid}")),
                TransportProfile::default(),
            )
            .await
            .unwrap();
        let (srv_conn, _cli_conn) = tokio::join!(
            ep.accept(),
            cli_t.dial(
                DialTarget::Sim(format!("srv-{sid}")),
                TransportProfile::default()
            )
        );
        let caps = test_caps();
        let negotiated = caps.negotiate(&caps).unwrap();
        Session::new_primary(
            SessionId(sid),
            srv_conn.unwrap(),
            negotiated,
            SessionConfig::fleet(),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn insert_replace_oldest_and_global_cap() {
        let net = SimNetwork::new(7);
        let reg = SessionRegistry::new();
        let s1 = make_session(&net, "a", 1, 1).await;
        let s2 = make_session(&net, "a", 2, 1).await;
        let s3 = make_session(&net, "b", 3, 2).await;

        assert!(
            reg.insert_primary(Arc::clone(&s1), 2, 1, PerPeerLimitPolicy::RejectNew)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            reg.insert_primary(Arc::clone(&s2), 2, 1, PerPeerLimitPolicy::RejectNew)
                .unwrap_err(),
            "max_sessions_per_peer"
        );
        assert!(
            reg.insert_primary(Arc::clone(&s3), 2, 1, PerPeerLimitPolicy::RejectNew)
                .unwrap()
                .is_empty()
        );

        // Global table is full (2/2), but replacing s1 with s2 keeps total at 2.
        let evicted = reg
            .insert_primary(Arc::clone(&s2), 2, 1, PerPeerLimitPolicy::ReplaceOldest)
            .unwrap();
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].session_id(), SessionId(1));
        assert_eq!(reg.session_count(), 2);
        assert_eq!(reg.peer_count(), 2);
        assert_eq!(
            reg.primary_session(&PeerId::from_spki_sha256([1; 32]))
                .unwrap()
                .session_id(),
            SessionId(2)
        );
    }

    #[tokio::test]
    async fn remove_matching_and_drain_are_exact() {
        let net = SimNetwork::new(11);
        let reg = SessionRegistry::new();
        let s1 = make_session(&net, "p1", 10, 1).await;
        let s2 = make_session(&net, "p1", 11, 1).await;
        let s3 = make_session(&net, "p2", 12, 2).await;
        for s in [&s1, &s2, &s3] {
            reg.insert_primary(Arc::clone(s), 10, 4, PerPeerLimitPolicy::RejectNew)
                .unwrap();
        }
        assert!(reg.remove(SessionId(10)).is_some());
        assert!(reg.remove(SessionId(10)).is_none());

        let matched =
            reg.remove_matching(|s| s.peer_claims().peer_id == PeerId::from_spki_sha256([2; 32]));
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].session_id(), SessionId(12));
        assert_eq!(reg.session_count(), 1);
        assert_eq!(reg.peer_count(), 1);

        let drained = reg.drain_all();
        assert_eq!(drained.len(), 1);
        assert_eq!(reg.session_count(), 0);
        assert_eq!(reg.peer_count(), 0);
    }

    #[tokio::test]
    async fn remove_if_same_ignores_evicted_session_with_reused_id() {
        let net = SimNetwork::new(19);
        let reg = SessionRegistry::new();
        let sid = SessionId(99);
        let s1 = make_session(&net, "old", 99, 3).await;
        let s2 = make_session(&net, "new", 99, 3).await;

        reg.insert_primary(Arc::clone(&s1), 4, 2, PerPeerLimitPolicy::RejectNew)
            .unwrap();
        assert!(reg.remove(sid).is_some());
        reg.insert_primary(Arc::clone(&s2), 4, 2, PerPeerLimitPolicy::RejectNew)
            .unwrap();

        assert!(reg.remove_if_same(sid, &s1).is_none());
        let active = reg.get_session(sid).unwrap();
        assert!(Arc::ptr_eq(&active, &s2));
        assert_eq!(reg.session_count(), 1);

        let removed = reg.remove_if_same(sid, &s2).unwrap();
        assert!(Arc::ptr_eq(&removed, &s2));
        assert_eq!(reg.session_count(), 0);
        assert_eq!(reg.peer_count(), 0);
    }

    #[tokio::test]
    async fn remove_if_same_batch_skips_stale_entries() {
        let net = SimNetwork::new(23);
        let reg = SessionRegistry::new();
        let s1 = make_session(&net, "old", 77, 4).await;
        let s2 = make_session(&net, "new", 77, 4).await;
        let s3 = make_session(&net, "other", 78, 5).await;
        reg.insert_primary(Arc::clone(&s1), 4, 2, PerPeerLimitPolicy::RejectNew)
            .unwrap();
        assert!(reg.remove(SessionId(77)).is_some());
        reg.insert_primary(Arc::clone(&s2), 4, 2, PerPeerLimitPolicy::RejectNew)
            .unwrap();
        reg.insert_primary(Arc::clone(&s3), 4, 2, PerPeerLimitPolicy::RejectNew)
            .unwrap();

        let removed = reg.remove_if_same_batch(&[
            (SessionId(77), Arc::clone(&s1)),
            (SessionId(78), Arc::clone(&s3)),
        ]);
        assert_eq!(removed.len(), 1);
        assert!(Arc::ptr_eq(&removed[0], &s3));
        assert!(Arc::ptr_eq(&reg.get_session(SessionId(77)).unwrap(), &s2));
        assert_eq!(reg.session_count(), 1);
    }
}
