//! Cancel-safe outbound byte scheduler with strict preemption and WDRR fairness.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nexar_core::{NexarError, Priority, Result, TrafficClass};
use tokio::sync::oneshot;

#[path = "scheduler_state.rs"]
mod state;

use state::{NUM_TIERS, STRICT_TIERS, SchedulerState, Waiter};

/// Default hard cap on total outbound bytes in flight (`64 MiB`).
pub const DEFAULT_MAX_INFLIGHT_BYTES: u64 = 64 * 1024 * 1024;

const MAX_BASE_QUANTUM: u64 = 64 * 1024;

/// Configuration for [`OutboundScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerConfig {
    /// Hard upper bound on concurrently granted outbound bytes.
    pub max_inflight_bytes: u64,
    /// Relative scheduling weight per [`TrafficClass`] (`Control`, `Data`, `Bulk`, `Telemetry`).
    pub class_weights: [u16; TrafficClass::COUNT],
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_inflight_bytes: DEFAULT_MAX_INFLIGHT_BYTES,
            class_weights: [64, 16, 4, 1],
        }
    }
}

impl SchedulerConfig {
    /// Checks scheduler configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `max_inflight_bytes` or any class weight is zero.
    pub fn validate(&self) -> Result<()> {
        if self.max_inflight_bytes == 0 {
            return Err(NexarError::InvalidConfig(
                "scheduler max_inflight_bytes must be greater than zero".into(),
            ));
        }
        for (idx, &weight) in self.class_weights.iter().enumerate() {
            if weight == 0 {
                return Err(NexarError::InvalidConfig(format!(
                    "scheduler class_weights[{idx}] must be greater than zero"
                )));
            }
        }
        Ok(())
    }
}

struct SchedulerInner {
    config: SchedulerConfig,
    ref_weight: u128,
    base_quantum: u128,
    state: Mutex<SchedulerState>,
}

impl SchedulerInner {
    fn lock_state(&self) -> MutexGuard<'_, SchedulerState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn release_bytes(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut state = self.lock_state();
        state.inflight_bytes = state.inflight_bytes.saturating_sub(bytes);
        state.dispatch(&self.config, self.ref_weight, self.base_quantum);
    }

    fn cancel_waiter(&self, tier: usize, id: u64, bytes: u64, rx: &mut oneshot::Receiver<()>) {
        let mut state = self.lock_state();
        let mut removed = false;
        if let Some(queue) = state.queues.get_mut(tier)
            && let Some(pos) = queue.iter().position(|w| w.id == id)
        {
            queue.remove(pos);
            removed = true;
        }
        if removed {
            state.reset_deficit_if_empty(tier);
        } else if rx.try_recv().is_ok() {
            state.inflight_bytes = state.inflight_bytes.saturating_sub(bytes);
        }
        state.dispatch(&self.config, self.ref_weight, self.base_quantum);
    }
}

/// Outbound byte budget scheduler with strict `CRITICAL`/`CONTROL` preemption and WDRR fairness.
#[derive(Clone)]
pub struct OutboundScheduler {
    inner: Arc<SchedulerInner>,
}

impl OutboundScheduler {
    /// Creates a validated [`OutboundScheduler`] from `config`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `config` fails validation.
    pub fn new(config: SchedulerConfig) -> Result<Self> {
        config.validate()?;
        let ref_weight = u128::from(config.class_weights.iter().copied().max().unwrap_or(1));
        let base_quantum = u128::from((config.max_inflight_bytes / 64).clamp(1, MAX_BASE_QUANTUM));
        Ok(Self {
            inner: Arc::new(SchedulerInner {
                config,
                ref_weight,
                base_quantum,
                state: Mutex::new(SchedulerState::new()),
            }),
        })
    }

    /// Reserves `bytes` of outbound capacity for `(class, priority)`.
    ///
    /// This future is cancel-safe: dropping it before completion never leaks budget.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::FrameTooLarge`] if `bytes > max_inflight_bytes`, or
    /// [`NexarError::Closed`] if the scheduler is closed.
    pub async fn reserve(
        &self,
        class: TrafficClass,
        priority: Priority,
        bytes: u64,
    ) -> Result<OutboundPermit> {
        let max_inflight = self.inner.config.max_inflight_bytes;
        if bytes > max_inflight {
            return Err(NexarError::FrameTooLarge {
                len: bytes,
                max: max_inflight,
            });
        }

        let tier = usize::from(priority.urgency()).min(NUM_TIERS - 1);
        let mut guard = {
            let mut state = self.inner.lock_state();
            if state.closed {
                return Err(NexarError::Closed);
            }
            if bytes == 0 {
                return Ok(OutboundPermit {
                    scheduler: Arc::clone(&self.inner),
                    class,
                    priority,
                    bytes: 0,
                });
            }

            let available = max_inflight.saturating_sub(state.inflight_bytes);
            let can_fast_path = bytes <= available
                && if tier < STRICT_TIERS {
                    !state.has_waiting_strict(tier) && state.tier_is_empty(tier)
                } else {
                    !state.has_any_waiting()
                };

            if can_fast_path {
                state.inflight_bytes = state.inflight_bytes.saturating_add(bytes);
                return Ok(OutboundPermit {
                    scheduler: Arc::clone(&self.inner),
                    class,
                    priority,
                    bytes,
                });
            }

            let id = state.next_waiter_id;
            state.next_waiter_id = state.next_waiter_id.wrapping_add(1);
            let (tx, rx) = oneshot::channel();
            if let Some(queue) = state.queues.get_mut(tier) {
                queue.push_back(Waiter {
                    id,
                    class,
                    bytes,
                    tx,
                });
            }
            state.dispatch(
                &self.inner.config,
                self.inner.ref_weight,
                self.inner.base_quantum,
            );
            WaiterGuard {
                inner: Arc::clone(&self.inner),
                tier,
                id,
                bytes,
                rx: Some(rx),
            }
        };

        let Some(rx) = guard.rx.as_mut() else {
            return Err(NexarError::Closed);
        };
        let result = rx.await;
        guard.rx = None;
        match result {
            Ok(()) => Ok(OutboundPermit {
                scheduler: Arc::clone(&self.inner),
                class,
                priority,
                bytes,
            }),
            Err(_) => Err(NexarError::Closed),
        }
    }

    /// Returns the currently granted in-flight byte count.
    #[must_use]
    pub fn inflight_bytes(&self) -> u64 {
        self.inner.lock_state().inflight_bytes
    }

    /// Returns the configured hard cap on in-flight bytes.
    #[must_use]
    pub fn max_inflight_bytes(&self) -> u64 {
        self.inner.config.max_inflight_bytes
    }

    /// Returns the total number of queued waiters across all priority tiers.
    #[must_use]
    pub fn waiting_count(&self) -> usize {
        self.inner.lock_state().waiting_count()
    }

    /// Returns `true` if [`OutboundScheduler::close`] has been called.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.inner.lock_state().closed
    }

    /// Closes the scheduler and wakes all pending waiters with [`NexarError::Closed`].
    pub fn close(&self) {
        let mut state = self.inner.lock_state();
        if state.closed {
            return;
        }
        state.closed = true;
        for queue in &mut state.queues {
            queue.clear();
        }
    }
}

struct WaiterGuard {
    inner: Arc<SchedulerInner>,
    tier: usize,
    id: u64,
    bytes: u64,
    rx: Option<oneshot::Receiver<()>>,
}

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        if let Some(mut rx) = self.rx.take() {
            self.inner
                .cancel_waiter(self.tier, self.id, self.bytes, &mut rx);
        }
    }
}

/// RAII outbound capacity permit returned by [`OutboundScheduler::reserve`].
pub struct OutboundPermit {
    scheduler: Arc<SchedulerInner>,
    class: TrafficClass,
    priority: Priority,
    bytes: u64,
}

impl OutboundPermit {
    /// Returns the traffic class associated with this permit.
    #[must_use]
    pub const fn class(&self) -> TrafficClass {
        self.class
    }

    /// Returns the priority associated with this permit.
    #[must_use]
    pub const fn priority(&self) -> Priority {
        self.priority
    }

    /// Returns the number of reserved bytes held by this permit.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for OutboundPermit {
    fn drop(&mut self) {
        self.scheduler.release_bytes(self.bytes);
    }
}

#[cfg(test)]
#[path = "scheduler_tests.rs"]
mod tests;
