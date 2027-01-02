//! Typed per-rank [`BulkAccelerator`] registry without dynamic downcasting.

use std::collections::BTreeMap;
use std::sync::{Arc, PoisonError, RwLock};

use nexar_core::{BulkAccelerator, NexarError};

use crate::rank::Rank;

/// Thread-safe registry mapping global cluster [`Rank`] values to [`BulkAccelerator`] handles.
#[derive(Default)]
pub struct AcceleratorRegistry {
    entries: RwLock<BTreeMap<Rank, Arc<dyn BulkAccelerator>>>,
}

impl AcceleratorRegistry {
    /// Creates an empty [`AcceleratorRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces the accelerator backend attached to `rank`.
    pub fn attach(&self, rank: Rank, accelerator: Arc<dyn BulkAccelerator>) {
        let mut map = self.entries.write().unwrap_or_else(PoisonError::into_inner);
        map.insert(rank, accelerator);
    }

    /// Returns the accelerator backend registered for `rank`, if any.
    #[must_use]
    pub fn get(&self, rank: Rank) -> Option<Arc<dyn BulkAccelerator>> {
        let map = self.entries.read().unwrap_or_else(PoisonError::into_inner);
        map.get(&rank).cloned()
    }

    /// Removes and returns the accelerator backend registered for `rank`, if any.
    #[must_use]
    pub fn remove(&self, rank: Rank) -> Option<Arc<dyn BulkAccelerator>> {
        let mut map = self.entries.write().unwrap_or_else(PoisonError::into_inner);
        map.remove(&rank)
    }

    /// Returns all ranks that currently have an attached accelerator.
    #[must_use]
    pub fn ranks(&self) -> Vec<Rank> {
        let map = self.entries.read().unwrap_or_else(PoisonError::into_inner);
        map.keys().copied().collect()
    }

    /// Shuts down and clears all registered accelerators, collecting any errors.
    pub async fn shutdown_all(&self) -> Vec<NexarError> {
        let list: Vec<Arc<dyn BulkAccelerator>> = {
            let mut map = self.entries.write().unwrap_or_else(PoisonError::into_inner);
            let drained = map.values().cloned().collect();
            map.clear();
            drained
        };
        let mut errors = Vec::new();
        for accel in list {
            if let Err(err) = accel.shutdown().await {
                errors.push(err);
            }
        }
        errors
    }
}
