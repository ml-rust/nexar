//! Storm-protected fleet [`SessionHub`] with live revocation eviction and graceful drain.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

use nexar_core::{
    Endpoint, MetricsSink, NexarError, PeerAddr, PeerClaims, PeerId, Result, SessionId,
};
use nexar_transport::{RevocationHub, RevocationNotice};
use tokio::sync::broadcast::error::RecvError;
use tokio::sync::{Notify, broadcast, watch};
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tracing::debug;

#[path = "hub_dispatch.rs"]
mod dispatch;

use crate::admission::AdmissionController;
use crate::hub_registry::SessionRegistry;
use crate::hub_types::{DRAIN_CLOSE_CODE, HubEvent, REVOKED_CLOSE_CODE, SessionHubConfig};
use crate::session::Session;
use dispatch::handle_connection;

const MAX_SAFE_TIMEOUT: Duration = Duration::from_secs(86_400 * 365);
const ACCEPT_RETRY_INITIAL: Duration = Duration::from_millis(1);
const ACCEPT_RETRY_MAX: Duration = Duration::from_millis(50);

pub(crate) struct HubShared {
    pub(crate) endpoint: Arc<dyn Endpoint>,
    pub(crate) local_addr: PeerAddr,
    pub(crate) config: SessionHubConfig,
    pub(crate) admission: AdmissionController,
    pub(crate) registry: SessionRegistry,
    pub(crate) metrics: Arc<dyn MetricsSink>,
    pub(crate) events_tx: broadcast::Sender<HubEvent>,
    pub(crate) draining: AtomicBool,
    pub(crate) drain_notify: Notify,
}

impl HubShared {
    pub(crate) fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }

    pub(crate) fn is_revoked(&self, claims: &PeerClaims) -> bool {
        self.config.revocation.as_ref().is_some_and(|hub| {
            hub.is_claims_revoked_with_limits(claims, &self.config.revocation_limits)
        })
    }

    pub(crate) fn emit(&self, event: HubEvent) {
        let _ = self.events_tx.send(event);
    }

    pub(crate) fn evict_sessions(&self, sessions: Vec<Arc<Session>>) {
        let mut counts: HashMap<PeerId, usize> = HashMap::new();
        for session in sessions {
            let peer_id = session.peer_claims().peer_id;
            self.metrics.add_active_sessions(-1);
            self.metrics.record_revocation();
            session.close_with_error(
                NexarError::PeerRevoked {
                    peer_id: peer_id.to_string(),
                },
                REVOKED_CLOSE_CODE,
                "peer revoked",
            );
            *counts.entry(peer_id).or_insert(0) += 1;
        }
        for (peer_id, evicted_sessions) in counts {
            self.emit(HubEvent::PeerEvicted {
                peer_id,
                evicted_sessions,
            });
        }
        self.drain_notify.notify_waiters();
    }

    fn force_close_all(&self) {
        let remaining = self.registry.drain_all();
        if remaining.is_empty() {
            return;
        }
        for session in remaining {
            let peer_id = session.peer_claims().peer_id;
            let session_id = session.session_id();
            self.metrics.add_active_sessions(-1);
            session.close(DRAIN_CLOSE_CODE, "hub shutting down");
            self.emit(HubEvent::SessionClosed {
                peer_id,
                session_id,
                reason: "hub shutting down".into(),
            });
        }
        self.drain_notify.notify_waiters();
    }
}

/// Fleet server hub enforcing admission rate limits, session routing, live revocation, and drain.
pub struct SessionHub {
    shared: Arc<HubShared>,
    stop_tx: watch::Sender<bool>,
    accept_task: Mutex<Option<JoinHandle<()>>>,
    revocation_task: Mutex<Option<JoinHandle<()>>>,
}

impl SessionHub {
    /// Starts a [`SessionHub`] accepting connections from `endpoint` under `config`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError`] if `config` or its admission limits fail validation.
    pub fn start(endpoint: Box<dyn Endpoint>, config: SessionHubConfig) -> Result<Self> {
        config.validate()?;
        let admission = AdmissionController::new(config.admission)?;
        let local_addr = endpoint.local_addr();
        let endpoint: Arc<dyn Endpoint> = Arc::from(endpoint);
        let metrics = Arc::clone(&config.metrics);
        let (events_tx, _) = broadcast::channel(config.event_capacity);
        let (stop_tx, stop_rx) = watch::channel(false);
        let rev_sub = config
            .revocation
            .as_ref()
            .map(|rev| (Arc::clone(rev), rev.subscribe()));

        let shared = Arc::new(HubShared {
            endpoint,
            local_addr,
            config,
            admission,
            registry: SessionRegistry::new(),
            metrics,
            events_tx,
            draining: AtomicBool::new(false),
            drain_notify: Notify::new(),
        });

        let accept_task = tokio::spawn(run_accept_loop(Arc::downgrade(&shared), stop_rx.clone()));
        let revocation_task = rev_sub.map(|(rev, rx)| {
            tokio::spawn(run_revocation_watcher(
                Arc::downgrade(&shared),
                rev,
                rx,
                stop_rx,
            ))
        });

        Ok(Self {
            shared,
            stop_tx,
            accept_task: Mutex::new(Some(accept_task)),
            revocation_task: Mutex::new(revocation_task),
        })
    }

    /// Returns the local bound address of the underlying endpoint.
    #[must_use]
    pub fn local_addr(&self) -> &PeerAddr {
        &self.shared.local_addr
    }

    /// Returns the active session matching `session_id`, if registered.
    #[must_use]
    pub fn get_session(&self, session_id: SessionId) -> Option<Arc<Session>> {
        self.shared.registry.get_session(session_id)
    }

    /// Returns the newest active session registered for `peer_id`.
    #[must_use]
    pub fn primary_session(&self, peer_id: &PeerId) -> Option<Arc<Session>> {
        self.shared.registry.primary_session(peer_id)
    }

    /// Returns all active sessions registered for `peer_id`.
    #[must_use]
    pub fn sessions_for_peer(&self, peer_id: &PeerId) -> Vec<Arc<Session>> {
        self.shared.registry.sessions_for_peer(peer_id)
    }

    /// Returns a snapshot of all currently connected [`PeerId`]s.
    #[must_use]
    pub fn peer_ids(&self) -> Vec<PeerId> {
        self.shared.registry.peer_ids()
    }

    /// Returns the number of currently active sessions.
    #[must_use]
    pub fn session_count(&self) -> usize {
        self.shared.registry.session_count()
    }

    /// Returns the number of distinct connected peers.
    #[must_use]
    pub fn peer_count(&self) -> usize {
        self.shared.registry.peer_count()
    }

    /// Returns `true` if the hub is draining or shut down.
    #[must_use]
    pub fn is_draining(&self) -> bool {
        self.shared.is_draining()
    }

    /// Returns the configured [`RevocationHub`], if revocation checks are enabled.
    #[must_use]
    pub fn revocation(&self) -> Option<Arc<RevocationHub>> {
        self.shared.config.revocation.as_ref().map(Arc::clone)
    }

    /// Subscribes to [`HubEvent`] notifications.
    #[must_use]
    pub fn subscribe_events(&self) -> broadcast::Receiver<HubEvent> {
        self.shared.events_tx.subscribe()
    }

    /// Stops accepting new connections, waits up to `timeout` for active sessions to close,
    /// then forcefully closes any remaining sessions with [`DRAIN_CLOSE_CODE`].
    pub async fn drain(&self, timeout: Duration) {
        self.shared.draining.store(true, Ordering::Release);
        self.shared.endpoint.close();
        let active_sessions = self.shared.registry.session_count();
        self.shared.emit(HubEvent::Draining { active_sessions });

        let deadline = Instant::now().checked_add(timeout.min(MAX_SAFE_TIMEOUT));
        loop {
            let notified = self.shared.drain_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.shared.registry.session_count() == 0 {
                break;
            }
            match deadline {
                Some(dl) => {
                    if tokio::time::timeout_at(dl, notified).await.is_err() {
                        break;
                    }
                }
                None => notified.await,
            }
        }

        self.shared.force_close_all();
        let _ = self.stop_tx.send(true);
        self.abort_tasks();
    }

    /// Immediately marks the hub draining, closes all sessions, and aborts background tasks.
    pub fn shutdown(&self) {
        self.shared.draining.store(true, Ordering::Release);
        let _ = self.stop_tx.send(true);
        self.shared.endpoint.close();
        self.shared.force_close_all();
        self.abort_tasks();
    }

    fn abort_tasks(&self) {
        if let Some(handle) = lock_task(&self.accept_task).take() {
            handle.abort();
        }
        if let Some(handle) = lock_task(&self.revocation_task).take() {
            handle.abort();
        }
    }
}

impl Drop for SessionHub {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn lock_task(slot: &Mutex<Option<JoinHandle<()>>>) -> MutexGuard<'_, Option<JoinHandle<()>>> {
    slot.lock().unwrap_or_else(PoisonError::into_inner)
}

async fn run_accept_loop(shared_weak: Weak<HubShared>, mut stop_rx: watch::Receiver<bool>) {
    let mut retry_backoff = Duration::ZERO;
    loop {
        let Some(shared) = shared_weak.upgrade() else {
            break;
        };
        if shared.is_draining() {
            break;
        }
        let endpoint = Arc::clone(&shared.endpoint);
        drop(shared);

        let accepted = tokio::select! {
            biased;
            _ = stop_rx.wait_for(|&stopped| stopped) => break,
            accepted = endpoint.accept() => accepted,
        };
        let conn = match accepted {
            Ok(conn) => {
                retry_backoff = Duration::ZERO;
                conn
            }
            Err(NexarError::Closed) => {
                debug!("hub endpoint accept loop closed");
                break;
            }
            Err(err) => {
                let Some(shared) = shared_weak.upgrade() else {
                    break;
                };
                if shared.is_draining() {
                    break;
                }
                shared.metrics.record_handshake(false);
                if err.is_auth_error() {
                    shared.metrics.record_auth_error();
                }
                if err.is_revoked() {
                    shared.metrics.record_revocation();
                }
                let backoff = should_backoff_accept_error(&err);
                debug!(%err, "hub ignored failed incoming connection handshake");
                drop(shared);
                if !backoff {
                    retry_backoff = Duration::ZERO;
                    continue;
                }
                retry_backoff = if retry_backoff.is_zero() {
                    ACCEPT_RETRY_INITIAL
                } else {
                    retry_backoff.saturating_mul(2).min(ACCEPT_RETRY_MAX)
                };
                tokio::select! {
                    biased;
                    _ = stop_rx.wait_for(|&stopped| stopped) => break,
                    () = tokio::time::sleep(retry_backoff) => {}
                }
                continue;
            }
        };

        let Some(shared) = shared_weak.upgrade() else {
            conn.close(DRAIN_CLOSE_CODE, "hub shutting down");
            break;
        };
        if shared.is_draining() {
            conn.close(DRAIN_CLOSE_CODE, "hub draining");
            continue;
        }

        let remote_addr = conn.remote_addr();
        match shared
            .admission
            .try_admit_pre_auth(&remote_addr, Instant::now())
        {
            Ok(permit) => {
                tokio::spawn(handle_connection(shared, conn, permit));
            }
            Err(reason) => {
                shared.metrics.record_handshake(false);
                conn.close(0, reason);
                shared.emit(HubEvent::AdmissionRejected {
                    remote_addr,
                    peer_id: None,
                    reason,
                });
            }
        }
    }
}

async fn run_revocation_watcher(
    shared_weak: Weak<HubShared>,
    revocation: Arc<RevocationHub>,
    mut rx: broadcast::Receiver<RevocationNotice>,
    mut stop_rx: watch::Receiver<bool>,
) {
    loop {
        tokio::select! {
            biased;
            _ = stop_rx.wait_for(|&stopped| stopped) => break,
            msg = rx.recv() => {
                let Some(shared) = shared_weak.upgrade() else {
                    break;
                };
                match msg {
                    Ok(RevocationNotice::PeerRevoked(peer_id)) => {
                        let evicted = shared.registry.remove_peer(&peer_id);
                        if !evicted.is_empty() {
                            shared.evict_sessions(evicted);
                        }
                        evict_matching_unlocked(&shared, &revocation, true);
                    }
                    Ok(RevocationNotice::PeerUnrevoked(_)) => {}
                    Ok(RevocationNotice::CrlUpdated(_)) | Err(RecvError::Lagged(_)) => {
                        evict_matching_unlocked(&shared, &revocation, false);
                    }
                    Err(RecvError::Closed) => break,
                }
            }
        }
    }
}

fn evict_matching_unlocked(
    shared: &HubShared,
    revocation: &RevocationHub,
    intermediates_only: bool,
) {
    let limits = &shared.config.revocation_limits;
    let doomed: Vec<(SessionId, Arc<Session>)> = shared
        .registry
        .all_sessions()
        .into_iter()
        .filter(|s| {
            let claims = s.peer_claims();
            if intermediates_only && claims.cert_chain_der.len() <= 1 {
                return false;
            }
            revocation.is_claims_revoked_with_limits(claims, limits)
        })
        .map(|s| (s.session_id(), s))
        .collect();
    if doomed.is_empty() {
        return;
    }
    let evicted = shared.registry.remove_if_same_batch(&doomed);
    if !evicted.is_empty() {
        shared.evict_sessions(evicted);
    }
}

fn should_backoff_accept_error(err: &NexarError) -> bool {
    match err {
        NexarError::Io(io_err) => !matches!(
            io_err.kind(),
            std::io::ErrorKind::ConnectionReset
                | std::io::ErrorKind::ConnectionAborted
                | std::io::ErrorKind::UnexpectedEof
                | std::io::ErrorKind::TimedOut
                | std::io::ErrorKind::BrokenPipe
                | std::io::ErrorKind::Interrupted
        ),
        _ => false,
    }
}
