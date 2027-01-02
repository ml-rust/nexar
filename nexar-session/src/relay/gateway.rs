//! Session stream wire driver and multi-tier upstream failover for [`RelayRouter`].

use std::collections::hash_map::Entry;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use nexar_core::{NexarError, PeerId, Priority, RecvStream, Result, TrafficClass};
use tokio::sync::{Mutex as AsyncMutex, Semaphore, mpsc};
use tokio::task::JoinHandle;

use crate::relay::envelope::{EnvelopeId, MAX_ENVELOPE_WIRE_BYTES, RelayEnvelope};
use crate::relay::router::RelayRouter;
use crate::session::Session;

/// Default per-envelope send/read timeout (10 s).
pub const DEFAULT_ENVELOPE_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum concurrent inbound envelope stream reads per peer session.
pub const MAX_CONCURRENT_STREAM_READS: usize = 64;

/// Returns the current UNIX epoch timestamp in milliseconds.
#[must_use]
pub fn current_time_ms() -> u64 {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    u64::try_from(dur.as_millis()).unwrap_or(u64::MAX)
}

/// Writes one canonical `NXRL` [`RelayEnvelope`] using [`DEFAULT_ENVELOPE_TIMEOUT`].
///
/// # Errors
///
/// Returns [`NexarError`] on encode failure, oversized frame, timeout, or stream write error.
pub async fn send_envelope_on_session(session: &Session, env: &RelayEnvelope) -> Result<()> {
    send_envelope_on_session_timeout(session, env, DEFAULT_ENVELOPE_TIMEOUT).await
}

/// Writes one canonical `NXRL` [`RelayEnvelope`] bounded by `timeout`.
///
/// # Errors
///
/// Returns [`NexarError`] on encode failure, oversized frame, timeout, or stream write error.
pub async fn send_envelope_on_session_timeout(
    session: &Session,
    env: &RelayEnvelope,
    timeout: Duration,
) -> Result<()> {
    let encoded = env.encode()?;
    if encoded.len() > MAX_ENVELOPE_WIRE_BYTES {
        return Err(NexarError::FrameTooLarge {
            len: encoded.len() as u64,
            max: MAX_ENVELOPE_WIRE_BYTES as u64,
        });
    }
    let timeout_ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
    tokio::time::timeout(timeout, async {
        let mut send = session
            .open_uni(TrafficClass::Control, Priority::CONTROL)
            .await?;
        send.write_chunk(encoded).await?;
        send.finish().await?;
        Ok(())
    })
    .await
    .map_err(|_| NexarError::Timeout {
        stage: "relay_envelope_send",
        timeout_ms,
    })?
}

/// Accepts and decodes the next `NXRL` [`RelayEnvelope`] using [`DEFAULT_ENVELOPE_TIMEOUT`].
///
/// # Errors
///
/// Returns [`NexarError`] on session close, oversized frame, timeout, or decode error.
pub async fn recv_envelope_on_session(session: &Session) -> Result<RelayEnvelope> {
    let incoming = session.accept_uni().await?;
    read_envelope_from_stream_timeout(incoming.stream, DEFAULT_ENVELOPE_TIMEOUT).await
}

/// Reads and decodes one `NXRL` [`RelayEnvelope`] using [`DEFAULT_ENVELOPE_TIMEOUT`].
///
/// # Errors
///
/// Returns [`NexarError`] on empty stream, oversized frame, timeout, or decode error.
pub async fn read_envelope_from_stream(recv: Box<dyn RecvStream>) -> Result<RelayEnvelope> {
    read_envelope_from_stream_timeout(recv, DEFAULT_ENVELOPE_TIMEOUT).await
}

/// Reads and decodes one `NXRL` [`RelayEnvelope`] from `recv`, bounded by `timeout`.
///
/// # Errors
///
/// Returns [`NexarError`] on empty stream, oversized frame, timeout, or decode error.
pub async fn read_envelope_from_stream_timeout(
    mut recv: Box<dyn RecvStream>,
    timeout: Duration,
) -> Result<RelayEnvelope> {
    const READ_CHUNK_BYTES: usize = 64 * 1024;
    let timeout_ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
    tokio::time::timeout(timeout, async {
        let mut buf = Vec::new();
        loop {
            let remaining = MAX_ENVELOPE_WIRE_BYTES.saturating_sub(buf.len());
            let max_read = remaining.saturating_add(1).min(READ_CHUNK_BYTES);
            let Some(chunk) = recv.read_chunk(max_read).await? else {
                break;
            };
            let next_len = buf.len().saturating_add(chunk.len());
            if next_len > MAX_ENVELOPE_WIRE_BYTES {
                return Err(NexarError::FrameTooLarge {
                    len: next_len as u64,
                    max: MAX_ENVELOPE_WIRE_BYTES as u64,
                });
            }
            buf.extend_from_slice(&chunk);
        }
        if buf.is_empty() {
            return Err(NexarError::DecodeFailed(
                "empty relay envelope stream".into(),
            ));
        }
        RelayEnvelope::decode(&buf)
    })
    .await
    .map_err(|_| NexarError::Timeout {
        stage: "relay_envelope_read",
        timeout_ms,
    })?
}

/// Bounded tracker of unacknowledged outbound envelopes for zero-loss gateway failover replay.
#[derive(Debug)]
pub struct InflightTracker {
    capacity: usize,
    order: VecDeque<EnvelopeId>,
    pending: HashMap<EnvelopeId, RelayEnvelope>,
}

impl InflightTracker {
    /// Creates a new [`InflightTracker`] retaining at most `capacity` inflight envelopes.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `capacity == 0`.
    pub fn new(capacity: usize) -> Result<Self> {
        if capacity == 0 {
            return Err(NexarError::InvalidConfig(
                "inflight tracker capacity must be greater than zero".into(),
            ));
        }
        Ok(Self {
            capacity,
            order: VecDeque::new(),
            pending: HashMap::new(),
        })
    }

    /// Records `env` as inflight, evicting the oldest entry if at capacity.
    pub fn record(&mut self, env: RelayEnvelope) {
        let id = env.header.id;
        if let Entry::Occupied(mut occupied) = self.pending.entry(id) {
            occupied.insert(env);
            return;
        }
        while self.pending.len() >= self.capacity {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.pending.remove(&oldest);
        }
        self.order.push_back(id);
        self.pending.insert(id, env);
        let threshold = self.capacity.saturating_mul(2).max(64);
        if self.order.len() > threshold {
            let pending = &self.pending;
            self.order.retain(|entry| pending.contains_key(entry));
        }
    }

    /// Marks `id` acknowledged and removes it from the replay window.
    pub fn acknowledge(&mut self, id: &EnvelopeId) -> bool {
        self.pending.remove(id).is_some()
    }

    /// Returns all currently unacknowledged envelopes in original insertion order.
    #[must_use]
    pub fn replay_batch(&self) -> Vec<RelayEnvelope> {
        let mut out = Vec::with_capacity(self.pending.len());
        for id in &self.order {
            if let Some(env) = self.pending.get(id) {
                out.push(env.clone());
            }
        }
        out
    }

    /// Returns the number of unacknowledged envelopes tracked.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pending.len()
    }

    /// Returns `true` if no unacknowledged envelopes remain.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

/// Ordered upstream gateway handle with serialized failover and zero-loss inflight replay.
///
/// Concurrent `send_with_failover` calls serialize behind an async mutex so replay batches
/// never interleave and `active_idx` never regresses.
pub struct UpstreamFailover {
    upstreams: Mutex<Vec<(PeerId, Arc<Session>)>>,
    active_idx: Mutex<usize>,
    inflight: Mutex<InflightTracker>,
    send_lock: AsyncMutex<()>,
}

impl UpstreamFailover {
    /// Creates an [`UpstreamFailover`] over an ordered list of primary and backup gateways.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `upstreams` is empty or `inflight_capacity == 0`.
    pub fn new(upstreams: Vec<(PeerId, Arc<Session>)>, inflight_capacity: usize) -> Result<Self> {
        if upstreams.is_empty() {
            return Err(NexarError::InvalidConfig(
                "upstream failover requires at least one gateway session".into(),
            ));
        }
        let tracker = InflightTracker::new(inflight_capacity)?;
        Ok(Self {
            upstreams: Mutex::new(upstreams),
            active_idx: Mutex::new(0),
            inflight: Mutex::new(tracker),
            send_lock: AsyncMutex::new(()),
        })
    }

    /// Returns the currently active upstream gateway [`PeerId`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`] if no upstream gateways remain.
    pub fn active_peer(&self) -> Result<PeerId> {
        let list = lock(&self.upstreams);
        let idx = *lock(&self.active_idx);
        list.get(idx)
            .map(|(peer, _)| *peer)
            .ok_or(NexarError::Closed)
    }

    /// Records `env` as inflight and sends it to the active gateway, failing over on error.
    ///
    /// # Errors
    ///
    /// Returns the last transport/session error if every configured gateway fails.
    pub async fn send_with_failover(&self, env: RelayEnvelope) -> Result<PeerId> {
        let _send_guard = self.send_lock.lock().await;
        let (start_idx, snapshot) = {
            let list = lock(&self.upstreams);
            (*lock(&self.active_idx), list.clone())
        };
        if snapshot.is_empty() {
            return Err(NexarError::Closed);
        }
        lock(&self.inflight).record(env.clone());

        let mut last_err = NexarError::Closed;
        for offset in 0..snapshot.len() {
            let idx = (start_idx + offset) % snapshot.len();
            let Some((peer, session)) = snapshot.get(idx) else {
                continue;
            };
            if offset == 0 {
                match send_envelope_on_session(session.as_ref(), &env).await {
                    Ok(()) => return Ok(*peer),
                    Err(err) => {
                        if !err.is_retryable() && !err.is_peer_closed() {
                            lock(&self.inflight).acknowledge(&env.header.id);
                            return Err(err);
                        }
                        last_err = err;
                    }
                }
            } else {
                let batch = lock(&self.inflight).replay_batch();
                let mut ok = true;
                for item in &batch {
                    if let Err(err) = send_envelope_on_session(session.as_ref(), item).await {
                        if !err.is_retryable() && !err.is_peer_closed() {
                            lock(&self.inflight).acknowledge(&item.header.id);
                            return Err(err);
                        }
                        last_err = err;
                        ok = false;
                        break;
                    }
                }
                if ok {
                    *lock(&self.active_idx) = idx;
                    return Ok(*peer);
                }
            }
        }
        Err(last_err)
    }

    /// Acknowledges an inflight envelope so it is no longer replayed on future failovers.
    pub fn acknowledge(&self, id: &EnvelopeId) -> bool {
        lock(&self.inflight).acknowledge(id)
    }

    /// Returns the count of unacknowledged envelopes currently buffered for replay.
    #[must_use]
    pub fn inflight_len(&self) -> usize {
        lock(&self.inflight).len()
    }
}

/// Bridges a [`RelayRouter`] peer link onto a live [`Session`] control stream pair.
pub struct GatewayBridge;

impl GatewayBridge {
    /// Registers `peer_id` on `router` and spawns a task sending queued envelopes over `session`.
    pub fn spawn_peer_forwarder(
        router: Arc<RelayRouter>,
        session: Arc<Session>,
        peer_id: PeerId,
        channel_capacity: usize,
    ) -> JoinHandle<()> {
        let (tx, mut rx) = mpsc::channel(channel_capacity.max(1));
        let link_tx = tx.clone();
        router.add_peer_link(peer_id, tx);
        tokio::spawn(async move {
            while let Some(env) = rx.recv().await {
                if send_envelope_on_session(session.as_ref(), &env)
                    .await
                    .is_err()
                {
                    break;
                }
            }
            router.remove_peer_link_if_same(&peer_id, &link_tx);
        })
    }

    /// Spawns a task accepting control envelopes on `session` with bounded stream concurrency.
    ///
    /// Malformed or stalled individual streams are dropped without tearing down the session.
    pub fn spawn_peer_receiver(
        router: Arc<RelayRouter>,
        session: Arc<Session>,
        peer_id: PeerId,
    ) -> JoinHandle<()> {
        spawn_receiver_inner(router, session, peer_id, None)
    }

    /// Variant of [`Self::spawn_peer_receiver`] that removes `peer_id` only if `link_tx` matches.
    pub fn spawn_peer_receiver_with_link(
        router: Arc<RelayRouter>,
        session: Arc<Session>,
        peer_id: PeerId,
        link_tx: mpsc::Sender<RelayEnvelope>,
    ) -> JoinHandle<()> {
        spawn_receiver_inner(router, session, peer_id, Some(link_tx))
    }
}

fn spawn_receiver_inner(
    router: Arc<RelayRouter>,
    session: Arc<Session>,
    peer_id: PeerId,
    link_tx: Option<mpsc::Sender<RelayEnvelope>>,
) -> JoinHandle<()> {
    let sem = Arc::new(Semaphore::new(MAX_CONCURRENT_STREAM_READS));
    tokio::spawn(async move {
        while let Ok(incoming) = session.accept_uni().await {
            let Ok(permit) = Arc::clone(&sem).acquire_owned().await else {
                break;
            };
            let r = Arc::clone(&router);
            tokio::spawn(async move {
                let _permit = permit;
                if let Ok(env) =
                    read_envelope_from_stream_timeout(incoming.stream, DEFAULT_ENVELOPE_TIMEOUT)
                        .await
                {
                    let _ = r.route_envelope(Some(peer_id), env, current_time_ms());
                }
            });
        }
        if let Some(ref tx) = link_tx {
            router.remove_peer_link_if_same(&peer_id, tx);
        }
    })
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
#[path = "gateway_tests.rs"]
mod tests;
