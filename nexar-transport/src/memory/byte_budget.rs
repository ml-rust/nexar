//! Bounded byte-budget backpressure with scaled semaphore permits.

use std::sync::Arc;

use nexar_core::{NexarError, Result};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, SemaphorePermit, TryAcquireError};

/// Upper bound on semaphore permits, safe on both 32-bit and 64-bit targets.
const MAX_PERMITS: u64 = if (Semaphore::MAX_PERMITS as u64) < (u32::MAX as u64) {
    Semaphore::MAX_PERMITS as u64
} else {
    u32::MAX as u64
};

/// Bounded pre-allocation byte budget backed by a [`Semaphore`].
///
/// Budgets above `u32::MAX` bytes scale permits by a minimal byte quantum so
/// reservations fit cleanly within `u32` permit counts without overflow.
pub struct ByteBudget {
    sem: Arc<Semaphore>,
    max_bytes: u64,
    quantum: u64,
}

impl ByteBudget {
    /// Creates a budget of `max_bytes`, rejecting zero.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] when `max_bytes == 0`.
    pub fn try_new(max_bytes: u64) -> Result<Self> {
        if max_bytes == 0 {
            return Err(NexarError::InvalidConfig(
                "byte budget max_bytes must be greater than zero".into(),
            ));
        }
        Ok(Self::from_nonzero(max_bytes))
    }

    /// Creates a budget of at least 1 byte.
    #[must_use]
    pub fn new(max_bytes: u64) -> Self {
        Self::from_nonzero(max_bytes.max(1))
    }

    fn from_nonzero(max_bytes: u64) -> Self {
        let quantum = max_bytes.div_ceil(MAX_PERMITS).max(1);
        let max_permits = max_bytes.div_ceil(quantum);
        let permits = usize::try_from(max_permits).unwrap_or(Semaphore::MAX_PERMITS);
        Self {
            sem: Arc::new(Semaphore::new(permits)),
            max_bytes,
            quantum,
        }
    }

    /// Reserves `bytes`, waiting asynchronously when capacity is exhausted.
    ///
    /// Dropping the returned future before completion releases nothing and
    /// loses zero permits (cancel-safe).
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::FrameTooLarge`] if `bytes > max_bytes`, or
    /// [`NexarError::Closed`] if the budget has been closed.
    pub async fn reserve(&self, bytes: u64) -> Result<BudgetGuard<'_>> {
        let permits = self.check_and_scale(bytes)?;
        let permit = self
            .sem
            .acquire_many(permits)
            .await
            .map_err(|_| NexarError::Closed)?;
        Ok(BudgetGuard {
            _permit: permit,
            bytes,
        })
    }

    /// Attempts to reserve `bytes` without waiting.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::FrameTooLarge`] if `bytes > max_bytes`,
    /// [`NexarError::Backpressure`] if room is insufficient, or
    /// [`NexarError::Closed`] if the budget is closed.
    pub fn try_reserve(&self, bytes: u64) -> Result<BudgetGuard<'_>> {
        let permits = self.check_and_scale(bytes)?;
        match self.sem.try_acquire_many(permits) {
            Ok(permit) => Ok(BudgetGuard {
                _permit: permit,
                bytes,
            }),
            Err(TryAcquireError::NoPermits) => Err(NexarError::Backpressure {
                limit: "byte_budget",
            }),
            Err(TryAcquireError::Closed) => Err(NexarError::Closed),
        }
    }

    /// Reserves `bytes` against a per-connection budget and then a global budget.
    ///
    /// Always acquires in strict `per_connection -> global` order to prevent
    /// deadlocks across concurrent connections.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::FrameTooLarge`] if `bytes` exceeds either budget,
    /// or [`NexarError::Closed`] if either budget is closed.
    pub async fn reserve_pair<'a>(
        global: &'a Self,
        conn: &'a Self,
        bytes: u64,
    ) -> Result<(BudgetGuard<'a>, BudgetGuard<'a>)> {
        let _ = conn.check_and_scale(bytes)?;
        let _ = global.check_and_scale(bytes)?;
        let conn_guard = conn.reserve(bytes).await?;
        let global_guard = global.reserve(bytes).await?;
        Ok((conn_guard, global_guard))
    }

    /// Closes the budget, waking all waiting reservations with [`NexarError::Closed`].
    pub fn close(&self) {
        self.sem.close();
    }

    /// Returns `true` if [`Self::close`] was called.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.sem.is_closed()
    }

    /// Returns the configured maximum budget in bytes.
    #[must_use]
    pub const fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    /// Returns the bytes represented by one semaphore permit.
    #[must_use]
    pub const fn quantum(&self) -> u64 {
        self.quantum
    }

    /// Returns currently unreserved bytes, capped at [`Self::max_bytes`].
    ///
    /// When [`Self::quantum`] is greater than 1, each permit represents one
    /// quantum, so unreserved bytes reflect quantized permits rounded up to
    /// [`Self::max_bytes`].
    #[must_use]
    pub fn available_bytes(&self) -> u64 {
        (self.sem.available_permits() as u64)
            .saturating_mul(self.quantum)
            .min(self.max_bytes)
    }

    /// Returns currently reserved bytes derived from [`Self::available_bytes`].
    ///
    /// When [`Self::quantum`] is greater than 1, each reservation rounds up to
    /// whole quanta, so this value reflects quantized permit usage.
    #[must_use]
    pub fn inflight_bytes(&self) -> u64 {
        self.max_bytes.saturating_sub(self.available_bytes())
    }

    fn check_and_scale(&self, bytes: u64) -> Result<u32> {
        if bytes > self.max_bytes {
            return Err(NexarError::FrameTooLarge {
                len: bytes,
                max: self.max_bytes,
            });
        }
        let permits = bytes.div_ceil(self.quantum);
        Ok(u32::try_from(permits).unwrap_or(u32::MAX))
    }

    async fn reserve_owned(&self, bytes: u64) -> Result<OwnedSemaphorePermit> {
        let permits = self.check_and_scale(bytes)?;
        Arc::clone(&self.sem)
            .acquire_many_owned(permits)
            .await
            .map_err(|_| NexarError::Closed)
    }

    fn try_reserve_owned(&self, bytes: u64) -> Result<OwnedSemaphorePermit> {
        let permits = self.check_and_scale(bytes)?;
        match Arc::clone(&self.sem).try_acquire_many_owned(permits) {
            Ok(permit) => Ok(permit),
            Err(TryAcquireError::NoPermits) => Err(NexarError::Backpressure {
                limit: "byte_budget",
            }),
            Err(TryAcquireError::Closed) => Err(NexarError::Closed),
        }
    }
}

/// RAII guard holding reserved permits from a [`ByteBudget`].
pub struct BudgetGuard<'a> {
    _permit: SemaphorePermit<'a>,
    bytes: u64,
}

impl BudgetGuard<'_> {
    /// Returns the number of bytes requested for this reservation.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// Hierarchical budget pairing a global [`ByteBudget`] with a per-connection [`ByteBudget`].
///
/// Acquires permits in strict `per_connection -> global` order to prevent deadlock.
#[derive(Clone)]
pub struct ScopedBudget {
    global: Arc<ByteBudget>,
    conn: Arc<ByteBudget>,
}

impl ScopedBudget {
    /// Creates a scoped budget backed by shared `global` and `conn` budgets.
    #[must_use]
    pub fn new(global: Arc<ByteBudget>, conn: Arc<ByteBudget>) -> Self {
        Self { global, conn }
    }

    /// Returns a reference to the global budget.
    #[must_use]
    pub fn global(&self) -> &Arc<ByteBudget> {
        &self.global
    }

    /// Returns a reference to the per-connection budget.
    #[must_use]
    pub fn conn(&self) -> &Arc<ByteBudget> {
        &self.conn
    }

    /// Reserves `bytes` on `conn` then `global`, waiting if needed (cancel-safe).
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::FrameTooLarge`] if `bytes` exceeds either limit,
    /// or [`NexarError::Closed`] if either budget is closed.
    pub async fn reserve(&self, bytes: u64) -> Result<ScopedBudgetGuard> {
        let _ = self.conn.check_and_scale(bytes)?;
        let _ = self.global.check_and_scale(bytes)?;
        let conn_permit = self.conn.reserve_owned(bytes).await?;
        let global_permit = self.global.reserve_owned(bytes).await?;
        Ok(ScopedBudgetGuard {
            _conn_permit: conn_permit,
            _global_permit: global_permit,
            bytes,
        })
    }

    /// Attempts to reserve `bytes` on `conn` then `global` without waiting.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::FrameTooLarge`] if `bytes` exceeds either limit,
    /// [`NexarError::Backpressure`] if room is insufficient, or
    /// [`NexarError::Closed`] if either budget is closed.
    pub fn try_reserve(&self, bytes: u64) -> Result<ScopedBudgetGuard> {
        let _ = self.conn.check_and_scale(bytes)?;
        let _ = self.global.check_and_scale(bytes)?;
        let conn_permit = self.conn.try_reserve_owned(bytes)?;
        let global_permit = self.global.try_reserve_owned(bytes)?;
        Ok(ScopedBudgetGuard {
            _conn_permit: conn_permit,
            _global_permit: global_permit,
            bytes,
        })
    }
}

/// Owned RAII guard holding both per-connection and global permits.
pub struct ScopedBudgetGuard {
    _conn_permit: OwnedSemaphorePermit,
    _global_permit: OwnedSemaphorePermit,
    bytes: u64,
}

impl ScopedBudgetGuard {
    /// Returns the number of bytes requested for this reservation.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
#[path = "byte_budget_tests.rs"]
mod tests;
