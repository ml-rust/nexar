//! Shared session slot table, forwarder tasks, and terminal error cloning.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use nexar_core::{Connection, NexarError, TrafficClass};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;
use tracing::debug;

use crate::scheduler::OutboundScheduler;
use crate::session::{IncomingBi, IncomingDatagram, IncomingUni};

pub(crate) struct SlotEntry {
    pub(crate) conn: Arc<dyn Connection>,
    forward_tasks: Vec<JoinHandle<()>>,
    close_task: JoinHandle<()>,
}

impl SlotEntry {
    pub(crate) fn abort_forwarders(&self) {
        for task in &self.forward_tasks {
            task.abort();
        }
    }

    pub(crate) fn abort_all(&self) {
        self.abort_forwarders();
        self.close_task.abort();
    }
}

pub(crate) struct SessionShared {
    pub(crate) slots: Mutex<[Option<SlotEntry>; TrafficClass::COUNT]>,
    pub(crate) scheduler: OutboundScheduler,
    pub(crate) bi_tx: [mpsc::Sender<IncomingBi>; TrafficClass::COUNT],
    pub(crate) uni_tx: [mpsc::Sender<IncomingUni>; TrafficClass::COUNT],
    pub(crate) dgram_tx: [mpsc::Sender<IncomingDatagram>; TrafficClass::COUNT],
    pub(crate) close_tx: watch::Sender<Option<NexarError>>,
    pub(crate) close_rx: watch::Receiver<Option<NexarError>>,
}

impl SessionShared {
    pub(crate) fn lock_slots(&self) -> MutexGuard<'_, [Option<SlotEntry>; TrafficClass::COUNT]> {
        self.slots.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn record_closed(&self, err: NexarError) {
        self.close_tx.send_if_modified(|current| {
            if current.is_some() {
                false
            } else {
                *current = Some(err);
                true
            }
        });
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.close_rx.borrow().is_some()
    }

    pub(crate) fn terminal_error(&self) -> NexarError {
        self.close_rx
            .borrow()
            .as_ref()
            .map_or(NexarError::Closed, clone_terminal_error)
    }

    pub(crate) fn terminate_from_primary(&self, err: NexarError) {
        self.record_closed(err);
        self.scheduler.close();
        let taken: [Option<SlotEntry>; TrafficClass::COUNT] = {
            let mut slots = self.lock_slots();
            std::array::from_fn(|idx| slots.get_mut(idx).and_then(Option::take))
        };
        for (idx, maybe_entry) in taken.into_iter().enumerate() {
            let Some(entry) = maybe_entry else {
                continue;
            };
            if idx == TrafficClass::Control.as_index() {
                entry.abort_forwarders();
            } else {
                entry.abort_all();
                entry.conn.close(0, "primary session closed");
            }
        }
    }

    pub(crate) fn terminate_explicit(&self, err: NexarError, close_args: Option<(u32, &str)>) {
        self.record_closed(err);
        self.scheduler.close();
        let taken: [Option<SlotEntry>; TrafficClass::COUNT] = {
            let mut slots = self.lock_slots();
            std::array::from_fn(|idx| slots.get_mut(idx).and_then(Option::take))
        };
        for maybe_entry in taken {
            let Some(entry) = maybe_entry else {
                continue;
            };
            entry.abort_all();
            if let Some((code, reason)) = close_args {
                entry.conn.close(code, reason);
            }
        }
    }

    pub(crate) fn detach_if_current(
        &self,
        class: TrafficClass,
        watched_conn: &Arc<dyn Connection>,
        err: NexarError,
    ) {
        let removed = {
            let mut slots = self.lock_slots();
            let Some(slot) = slots.get_mut(class.as_index()) else {
                return;
            };
            let matches = slot
                .as_ref()
                .is_some_and(|entry| Arc::ptr_eq(&entry.conn, watched_conn));
            if matches { slot.take() } else { None }
        };
        if let Some(entry) = removed {
            debug!(?class, %err, "secondary connection closed; falling back");
            entry.abort_forwarders();
        }
    }
}

pub(crate) fn spawn_slot_tasks(
    shared: &Arc<SessionShared>,
    class: TrafficClass,
    conn: Arc<dyn Connection>,
    is_primary: bool,
) -> SlotEntry {
    let mut forward_tasks = Vec::with_capacity(3);
    let idx = class.as_index();
    if let Some(tx) = shared.bi_tx.get(idx) {
        forward_tasks.push(spawn_bi_forwarder(class, Arc::clone(&conn), tx.clone()));
    }
    if let Some(tx) = shared.uni_tx.get(idx) {
        forward_tasks.push(spawn_uni_forwarder(class, Arc::clone(&conn), tx.clone()));
    }
    if conn.max_datagram_size().is_some()
        && let Some(tx) = shared.dgram_tx.get(idx)
    {
        forward_tasks.push(spawn_datagram_forwarder(
            class,
            Arc::clone(&conn),
            tx.clone(),
        ));
    }
    let close_task =
        spawn_close_watcher(Arc::downgrade(shared), class, Arc::clone(&conn), is_primary);
    SlotEntry {
        conn,
        forward_tasks,
        close_task,
    }
}

pub(crate) fn slot_conn(
    slots: &[Option<SlotEntry>; TrafficClass::COUNT],
    class: TrafficClass,
) -> Option<Arc<dyn Connection>> {
    slots
        .get(class.as_index())
        .and_then(Option::as_ref)
        .map(|entry| Arc::clone(&entry.conn))
}

fn spawn_bi_forwarder(
    class: TrafficClass,
    conn: Arc<dyn Connection>,
    tx: mpsc::Sender<IncomingBi>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            match conn.accept_bi().await {
                Ok(stream) => {
                    if tx.send(IncomingBi { class, stream }).await.is_err() {
                        break;
                    }
                }
                Err(err) => {
                    debug!(?class, %err, "bi stream forwarder exited");
                    break;
                }
            }
        }
    })
}

fn spawn_uni_forwarder(
    class: TrafficClass,
    conn: Arc<dyn Connection>,
    tx: mpsc::Sender<IncomingUni>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            match conn.accept_uni().await {
                Ok(stream) => {
                    if tx.send(IncomingUni { class, stream }).await.is_err() {
                        break;
                    }
                }
                Err(err) => {
                    debug!(?class, %err, "uni stream forwarder exited");
                    break;
                }
            }
        }
    })
}

fn spawn_datagram_forwarder(
    class: TrafficClass,
    conn: Arc<dyn Connection>,
    tx: mpsc::Sender<IncomingDatagram>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            match conn.recv_datagram().await {
                Ok(payload) => {
                    if tx.send(IncomingDatagram { class, payload }).await.is_err() {
                        break;
                    }
                }
                Err(NexarError::Unsupported { .. }) => {
                    debug!(
                        ?class,
                        "datagrams unsupported on connection; stopping forwarder"
                    );
                    break;
                }
                Err(err) => {
                    debug!(?class, %err, "datagram forwarder exited");
                    break;
                }
            }
        }
    })
}

fn spawn_close_watcher(
    shared_weak: Weak<SessionShared>,
    class: TrafficClass,
    conn: Arc<dyn Connection>,
    is_primary: bool,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let err = conn.closed().await;
        let Some(shared) = shared_weak.upgrade() else {
            return;
        };
        if is_primary {
            debug!(%err, "primary connection closed; terminating session");
            shared.terminate_from_primary(err);
        } else {
            shared.detach_if_current(class, &conn, err);
        }
    })
}

pub(crate) fn clone_terminal_error(err: &NexarError) -> NexarError {
    match err {
        NexarError::Closed => NexarError::Closed,
        NexarError::Cancelled => NexarError::Cancelled,
        NexarError::PeerDisconnected { reason } => NexarError::PeerDisconnected {
            reason: reason.clone(),
        },
        NexarError::Timeout { stage, timeout_ms } => NexarError::Timeout {
            stage,
            timeout_ms: *timeout_ms,
        },
        NexarError::IdentityMismatch(msg) => NexarError::IdentityMismatch(msg.clone()),
        NexarError::AuthFailed(msg) => NexarError::AuthFailed(msg.clone()),
        NexarError::PeerRevoked { peer_id } => NexarError::PeerRevoked {
            peer_id: peer_id.clone(),
        },
        NexarError::PolicyViolation(msg) => NexarError::PolicyViolation(msg.clone()),
        NexarError::InvalidCapabilities(msg) => NexarError::InvalidCapabilities(msg.clone()),
        other => NexarError::transport(other.to_string()),
    }
}
