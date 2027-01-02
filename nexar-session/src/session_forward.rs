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

pub(crate) async fn recv_fair<T>(
    rxs: &mut [mpsc::Receiver<T>; TrafficClass::COUNT],
    cursor: &mut usize,
) -> Option<T> {
    for offset in 0..TrafficClass::COUNT {
        let idx = (*cursor + offset) % TrafficClass::COUNT;
        if let Some(rx) = rxs.get_mut(idx)
            && let Ok(item) = rx.try_recv()
        {
            *cursor = (idx + 1) % TrafficClass::COUNT;
            return Some(item);
        }
    }
    loop {
        if rxs.iter().all(|rx| rx.is_closed() && rx.is_empty()) {
            return None;
        }
        let [ctrl, data, bulk, telem] = rxs;
        let (winner, maybe_item) = tokio::select! {
            item = recv_if_open(ctrl) => (0, item),
            item = recv_if_open(data) => (1, item),
            item = recv_if_open(bulk) => (2, item),
            item = recv_if_open(telem) => (3, item),
        };
        if let Some(item) = maybe_item {
            *cursor = (winner + 1) % TrafficClass::COUNT;
            return Some(item);
        }
    }
}

async fn recv_if_open<T>(rx: &mut mpsc::Receiver<T>) -> Option<T> {
    if rx.is_closed() && rx.is_empty() {
        std::future::pending().await
    } else {
        rx.recv().await
    }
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
        NexarError::Tls(msg) => NexarError::Tls(msg.clone()),
        NexarError::Io(io_err) => {
            NexarError::Io(std::io::Error::new(io_err.kind(), io_err.to_string()))
        }
        NexarError::ProtocolMismatch {
            local_min,
            local_max,
            peer_min,
            peer_max,
        } => NexarError::ProtocolMismatch {
            local_min: *local_min,
            local_max: *local_max,
            peer_min: *peer_min,
            peer_max: *peer_max,
        },
        NexarError::FrameTooLarge { len, max } => NexarError::FrameTooLarge {
            len: *len,
            max: *max,
        },
        NexarError::DecodeFailed(msg) => NexarError::DecodeFailed(msg.clone()),
        NexarError::EncodeFailed(msg) => NexarError::EncodeFailed(msg.clone()),
        NexarError::Backpressure { limit } => NexarError::Backpressure { limit },
        NexarError::ResourceLimitExceeded { limit, max, actual } => {
            NexarError::ResourceLimitExceeded {
                limit,
                max: *max,
                actual: *actual,
            }
        }
        NexarError::ConnectionFailed { target, message } => NexarError::ConnectionFailed {
            target: target.clone(),
            message: message.clone(),
        },
        NexarError::Unsupported { feature } => NexarError::Unsupported { feature },
        NexarError::InvalidConfig(msg) => NexarError::InvalidConfig(msg.clone()),
        NexarError::Rpc { code, message } => NexarError::Rpc {
            code: *code,
            message: message.clone(),
        },
        NexarError::IntegrityMismatch { chunk_index } => NexarError::IntegrityMismatch {
            chunk_index: *chunk_index,
        },
        NexarError::Transport { message, .. } => NexarError::transport(message.clone()),
        NexarError::Crypto(cyphr_err) => {
            if err.is_revoked() {
                NexarError::PeerRevoked {
                    peer_id: cyphr_err.to_string(),
                }
            } else if err.is_auth_error() {
                NexarError::AuthFailed(cyphr_err.to_string())
            } else {
                NexarError::Tls(cyphr_err.to_string())
            }
        }
        other => NexarError::transport(other.to_string()),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use std::io::ErrorKind;

    #[test]
    fn clone_terminal_error_preserves_cloneable_variants() {
        assert!(matches!(
            clone_terminal_error(&NexarError::Tls("bad cert".into())),
            NexarError::Tls(msg) if msg == "bad cert"
        ));
        assert!(matches!(
            clone_terminal_error(&NexarError::Io(std::io::Error::new(
                ErrorKind::ConnectionReset,
                "reset",
            ))),
            NexarError::Io(err) if err.kind() == ErrorKind::ConnectionReset
        ));
        assert!(matches!(
            clone_terminal_error(&NexarError::Backpressure { limit: "window" }),
            NexarError::Backpressure { limit: "window" }
        ));
        assert!(matches!(
            clone_terminal_error(&NexarError::ProtocolMismatch {
                local_min: 1,
                local_max: 2,
                peer_min: 3,
                peer_max: 4,
            }),
            NexarError::ProtocolMismatch {
                local_min: 1,
                local_max: 2,
                peer_min: 3,
                peer_max: 4,
            }
        ));
        assert!(matches!(
            clone_terminal_error(&NexarError::PeerRevoked {
                peer_id: "peer-9".into(),
            }),
            NexarError::PeerRevoked { peer_id } if peer_id == "peer-9"
        ));
        assert!(matches!(
            clone_terminal_error(&NexarError::FrameTooLarge { len: 10, max: 5 }),
            NexarError::FrameTooLarge { len: 10, max: 5 }
        ));
        assert!(matches!(
            clone_terminal_error(&NexarError::DecodeFailed("bad".into())),
            NexarError::DecodeFailed(msg) if msg == "bad"
        ));
        assert!(matches!(
            clone_terminal_error(&NexarError::EncodeFailed("bad".into())),
            NexarError::EncodeFailed(msg) if msg == "bad"
        ));
        assert!(matches!(
            clone_terminal_error(&NexarError::ResourceLimitExceeded {
                limit: "streams",
                max: 4,
                actual: 5,
            }),
            NexarError::ResourceLimitExceeded {
                limit: "streams",
                max: 4,
                actual: 5,
            }
        ));
        assert!(matches!(
            clone_terminal_error(&NexarError::ConnectionFailed {
                target: "127.0.0.1:1".into(),
                message: "refused".into(),
            }),
            NexarError::ConnectionFailed { target, message }
                if target == "127.0.0.1:1" && message == "refused"
        ));
        assert!(matches!(
            clone_terminal_error(&NexarError::Unsupported { feature: "dgram" }),
            NexarError::Unsupported { feature: "dgram" }
        ));
        assert!(matches!(
            clone_terminal_error(&NexarError::InvalidConfig("bad".into())),
            NexarError::InvalidConfig(msg) if msg == "bad"
        ));
        assert!(matches!(
            clone_terminal_error(&NexarError::Rpc {
                code: 7,
                message: "nope".into(),
            }),
            NexarError::Rpc { code: 7, message } if message == "nope"
        ));
        assert!(matches!(
            clone_terminal_error(&NexarError::IntegrityMismatch { chunk_index: 3 }),
            NexarError::IntegrityMismatch { chunk_index: 3 }
        ));
        assert!(matches!(
            clone_terminal_error(&NexarError::transport("link lost")),
            NexarError::Transport { message, source: None } if message == "link lost"
        ));
        let cloned_revoked =
            clone_terminal_error(&NexarError::Crypto(cyphr_core::CyphrError::Revoked {
                context: "cert",
            }));
        assert!(
            cloned_revoked.is_revoked()
                && cloned_revoked.is_auth_error()
                && !cloned_revoked.is_retryable()
        );
    }
}
