//! Typed [`BulkAccelerator`] implementation backed by any [`RdmaDevice`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use nexar_core::{BoxFuture, BulkAccelerator, NexarError, Result};
use tokio::sync::{Mutex as AsyncMutex, RwLock as AsyncRwLock};

use crate::device::{QpHandle, RdmaDevice};
use crate::state::{CqEntry, CqStatus, MrHandle};

const POLL_SPIN_LIMIT: u32 = 32;
const POLL_SLEEP_INTERVAL: Duration = Duration::from_micros(200);

#[derive(Default)]
struct WrState {
    active: BTreeSet<u64>,
    completed: BTreeMap<u64, CqEntry>,
}

struct ActiveWrGuard<'a> {
    state: &'a Mutex<WrState>,
    wr_id: u64,
    finished: bool,
}

impl<'a> ActiveWrGuard<'a> {
    fn register(state: &'a Mutex<WrState>, wr_id: u64) -> Self {
        let mut guard = state.lock().unwrap_or_else(PoisonError::into_inner);
        guard.active.insert(wr_id);
        drop(guard);
        Self {
            state,
            wr_id,
            finished: false,
        }
    }

    fn take_completed(&mut self) -> Option<CqEntry> {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(entry) = guard.completed.remove(&self.wr_id) {
            guard.active.remove(&self.wr_id);
            self.finished = true;
            Some(entry)
        } else {
            None
        }
    }

    fn finish(&mut self) {
        if !self.finished {
            let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            guard.active.remove(&self.wr_id);
            guard.completed.remove(&self.wr_id);
            self.finished = true;
        }
    }
}

impl Drop for ActiveWrGuard<'_> {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Zero-copy [`BulkAccelerator`] adapter driving a single connected RDMA Queue Pair.
pub struct RdmaBulkAccelerator<D: RdmaDevice> {
    device: Arc<D>,
    qp: QpHandle,
    send_mr: MrHandle,
    recv_mr: MrHandle,
    max_msg_bytes: usize,
    closed: AtomicBool,
    deregistered: AtomicBool,
    lifecycle: AsyncRwLock<bool>,
    send_lock: AsyncMutex<()>,
    recv_lock: AsyncMutex<()>,
    wr_state: Mutex<WrState>,
}

impl<D: RdmaDevice> RdmaBulkAccelerator<D> {
    /// Creates an accelerator wrapping `device`, `qp`, and distinct send/recv regions.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `max_msg_bytes == 0`, either memory region is
    /// smaller than `max_msg_bytes`, or `send_mr` and `recv_mr` share the same handle ID.
    pub fn new(
        device: Arc<D>,
        qp: QpHandle,
        send_mr: MrHandle,
        recv_mr: MrHandle,
        max_msg_bytes: usize,
    ) -> Result<Self> {
        if max_msg_bytes == 0 {
            return Err(NexarError::InvalidConfig(
                "RdmaBulkAccelerator max_msg_bytes must be greater than zero".into(),
            ));
        }
        if send_mr.id == recv_mr.id {
            return Err(NexarError::InvalidConfig(
                "send_mr and recv_mr must be distinct memory regions".into(),
            ));
        }
        if send_mr.len < max_msg_bytes {
            return Err(NexarError::InvalidConfig(format!(
                "send_mr length {} is smaller than max_msg_bytes {max_msg_bytes}",
                send_mr.len
            )));
        }
        if recv_mr.len < max_msg_bytes {
            return Err(NexarError::InvalidConfig(format!(
                "recv_mr length {} is smaller than max_msg_bytes {max_msg_bytes}",
                recv_mr.len
            )));
        }
        Ok(Self {
            device,
            qp,
            send_mr,
            recv_mr,
            max_msg_bytes,
            closed: AtomicBool::new(false),
            deregistered: AtomicBool::new(false),
            lifecycle: AsyncRwLock::new(false),
            send_lock: AsyncMutex::new(()),
            recv_lock: AsyncMutex::new(()),
            wr_state: Mutex::new(WrState::default()),
        })
    }

    /// Returns the underlying device reference.
    #[must_use]
    pub fn device(&self) -> &Arc<D> {
        &self.device
    }

    /// Returns the active Queue Pair handle.
    #[must_use]
    pub const fn qp(&self) -> QpHandle {
        self.qp
    }

    /// Returns the configured maximum message size in bytes.
    #[must_use]
    pub const fn max_msg_bytes(&self) -> usize {
        self.max_msg_bytes
    }

    async fn wait_completion(&self, mut wr_guard: ActiveWrGuard<'_>) -> Result<CqEntry> {
        let mut spins = 0u32;
        loop {
            if let Some(entry) = wr_guard.take_completed() {
                return Ok(entry);
            }
            if self.closed.load(Ordering::Acquire) {
                return Err(NexarError::Closed);
            }
            match self.device.poll_cq(self.qp)? {
                Some(entry) if entry.wr_id == wr_guard.wr_id => {
                    wr_guard.finish();
                    return Ok(entry);
                }
                Some(entry) => {
                    let mut state = self.wr_state.lock().unwrap_or_else(PoisonError::into_inner);
                    if state.active.contains(&entry.wr_id) {
                        state.completed.insert(entry.wr_id, entry);
                    }
                }
                None => {
                    if spins < POLL_SPIN_LIMIT {
                        spins = spins.saturating_add(1);
                        tokio::task::yield_now().await;
                    } else {
                        tokio::time::sleep(POLL_SLEEP_INTERVAL).await;
                    }
                }
            }
        }
    }

    fn deregister_mrs(&self) -> Option<NexarError> {
        if self.deregistered.swap(true, Ordering::AcqRel) {
            return None;
        }
        let mut first_err: Option<NexarError> = None;
        if let Err(err) = self.device.deregister_mr(self.send_mr) {
            first_err.get_or_insert(err);
        }
        if let Err(err) = self.device.deregister_mr(self.recv_mr) {
            first_err.get_or_insert(err);
        }
        first_err
    }

    fn check_status(entry: &CqEntry, max_len: Option<usize>) -> Result<()> {
        match entry.status {
            CqStatus::Success => Ok(()),
            CqStatus::Flushed => Err(NexarError::Closed),
            CqStatus::LengthError => Err(NexarError::FrameTooLarge {
                len: u64::try_from(entry.byte_len).unwrap_or(u64::MAX),
                max: u64::try_from(max_len.unwrap_or(0)).unwrap_or(u64::MAX),
            }),
            CqStatus::RemoteError => Err(NexarError::transport(format!(
                "RDMA completion error for tag {}",
                entry.tag
            ))),
        }
    }
}

impl<D: RdmaDevice> Drop for RdmaBulkAccelerator<D> {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        let _ = self.deregister_mrs();
    }
}

impl<D: RdmaDevice + 'static> BulkAccelerator for RdmaBulkAccelerator<D> {
    fn name(&self) -> &'static str {
        "rdma"
    }

    fn supports_zero_copy(&self) -> bool {
        true
    }

    fn send_bulk<'a>(&'a self, tag: u64, data: Bytes) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            if data.len() > self.max_msg_bytes {
                return Err(NexarError::FrameTooLarge {
                    len: u64::try_from(data.len()).unwrap_or(u64::MAX),
                    max: u64::try_from(self.max_msg_bytes).unwrap_or(u64::MAX),
                });
            }
            let closed_guard = self.lifecycle.read().await;
            if *closed_guard || self.closed.load(Ordering::Acquire) {
                return Err(NexarError::Closed);
            }
            let _send_guard = self.send_lock.lock().await;
            if *closed_guard || self.closed.load(Ordering::Acquire) {
                return Err(NexarError::Closed);
            }
            let wr_id = self.device.post_send(self.qp, self.send_mr, tag, data)?;
            let wr_guard = ActiveWrGuard::register(&self.wr_state, wr_id);
            let entry = self.wait_completion(wr_guard).await?;
            Self::check_status(&entry, None)
        })
    }

    fn recv_bulk<'a>(&'a self, tag: u64, max_len: usize) -> BoxFuture<'a, Result<Bytes>> {
        Box::pin(async move {
            if max_len > self.max_msg_bytes {
                return Err(NexarError::FrameTooLarge {
                    len: u64::try_from(max_len).unwrap_or(u64::MAX),
                    max: u64::try_from(self.max_msg_bytes).unwrap_or(u64::MAX),
                });
            }
            let closed_guard = self.lifecycle.read().await;
            if *closed_guard || self.closed.load(Ordering::Acquire) {
                return Err(NexarError::Closed);
            }
            let _recv_guard = self.recv_lock.lock().await;
            if *closed_guard || self.closed.load(Ordering::Acquire) {
                return Err(NexarError::Closed);
            }
            let wr_id = self.device.post_recv(self.qp, self.recv_mr, tag, max_len)?;
            let wr_guard = ActiveWrGuard::register(&self.wr_state, wr_id);
            let entry = self.wait_completion(wr_guard).await?;
            Self::check_status(&entry, Some(max_len))?;
            if entry.byte_len > max_len {
                return Err(NexarError::FrameTooLarge {
                    len: u64::try_from(entry.byte_len).unwrap_or(u64::MAX),
                    max: u64::try_from(max_len).unwrap_or(u64::MAX),
                });
            }
            entry.payload.ok_or_else(|| {
                NexarError::transport(format!(
                    "RDMA receive completion for tag {tag} missing payload"
                ))
            })
        })
    }

    fn shutdown(&self) -> BoxFuture<'_, Result<()>> {
        Box::pin(async move {
            // Flip `closed` first so active poll loops exit and release `lifecycle` read guards.
            self.closed.store(true, Ordering::Release);
            let mut closed_guard = self.lifecycle.write().await;
            if *closed_guard {
                return Ok(());
            }
            *closed_guard = true;
            let mut first_err = self.deregister_mrs();
            if let Err(err) = self.device.shutdown() {
                first_err.get_or_insert(err);
            }
            let mut state = self.wr_state.lock().unwrap_or_else(PoisonError::into_inner);
            state.active.clear();
            state.completed.clear();
            match first_err {
                Some(err) => Err(err),
                None => Ok(()),
            }
        })
    }
}
