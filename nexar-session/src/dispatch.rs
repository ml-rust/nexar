//! Single-owner protocol dispatcher multiplexing one [`Session`] by 4-byte stream magic.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::Duration;

use nexar_core::{NexarError, Result};
use tokio::sync::{Semaphore, mpsc, watch};
use tokio::task::JoinHandle;

#[path = "dispatch_loop.rs"]
mod accept_loop;
#[path = "dispatch_ping.rs"]
mod ping;

pub use ping::{PING_FRAME_LEN, PING_MAGIC, PING_WIRE_VERSION};
pub(crate) use ping::{decode_ping_frame, encode_ping_frame};

use accept_loop::{RouteTable, run_bi_accept_loop, run_uni_accept_loop};
use ping::AtomicDispatcherStats;

use crate::session::{IncomingBi, IncomingUni, Session};

/// Default timeout waiting for the initial 4-byte protocol magic on an accepted stream.
pub const DEFAULT_PEEK_TIMEOUT: Duration = Duration::from_secs(5);

/// Default maximum concurrent protocol-magic peek tasks per [`SessionDispatcher`].
pub const DEFAULT_MAX_INFLIGHT_PEEKS: usize = 256;

/// Default maximum concurrent `NXPG` ping responder tasks per [`SessionDispatcher`].
pub const DEFAULT_PING_CONCURRENCY: usize = 32;

/// Default timeout completing an `NXPG` ping read and pong write.
pub const DEFAULT_PING_TIMEOUT: Duration = Duration::from_secs(5);

/// Four-byte wire magic prefix routing streams inside [`SessionDispatcher`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProtocolId(pub [u8; 4]);

impl ProtocolId {
    /// Four-mode RPC protocol (`NXRP`).
    pub const RPC: Self = Self(*b"NXRP");
    /// BLAKE3-verified chunk streaming protocol (`NXVS`).
    pub const VERIFIED_STREAM: Self = Self(*b"NXVS");
    /// Rank-free relay envelope protocol (`NXRL`).
    pub const RELAY: Self = Self(*b"NXRL");
    /// Active liveness ping/pong protocol (`NXPG`).
    pub const PING: Self = Self(*b"NXPG");

    /// Creates a custom [`ProtocolId`] from a 4-byte magic prefix.
    #[must_use]
    pub const fn custom(magic: [u8; 4]) -> Self {
        Self(magic)
    }

    /// Returns the raw 4-byte magic prefix.
    #[must_use]
    pub const fn as_bytes(self) -> [u8; 4] {
        self.0
    }
}

/// Configuration for [`SessionDispatcher`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DispatcherConfig {
    /// Timeout waiting for the 4-byte protocol magic on each accepted stream.
    pub peek_timeout: Duration,
    /// Maximum concurrent in-flight magic-peek tasks.
    pub max_inflight_peeks: usize,
    /// Maximum concurrent `NXPG` ping responder tasks.
    pub ping_concurrency: usize,
    /// Timeout for reading a ping tail and writing the pong reply.
    pub ping_timeout: Duration,
    /// Whether to answer [`ProtocolId::PING`] streams automatically.
    pub enable_ping: bool,
    /// Whether to run an `accept_uni()` loop for unidirectional protocol routing.
    pub enable_uni: bool,
}

impl Default for DispatcherConfig {
    fn default() -> Self {
        Self {
            peek_timeout: DEFAULT_PEEK_TIMEOUT,
            max_inflight_peeks: DEFAULT_MAX_INFLIGHT_PEEKS,
            ping_concurrency: DEFAULT_PING_CONCURRENCY,
            ping_timeout: DEFAULT_PING_TIMEOUT,
            enable_ping: true,
            enable_uni: false,
        }
    }
}

impl DispatcherConfig {
    /// Checks all dispatcher configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if any required timeout or concurrency limit is zero
    /// or exceeds `u32::MAX`.
    pub fn validate(&self) -> Result<()> {
        if self.peek_timeout.is_zero() {
            return Err(NexarError::InvalidConfig(
                "peek_timeout must be greater than zero".into(),
            ));
        }
        if self.max_inflight_peeks == 0 || u32::try_from(self.max_inflight_peeks).is_err() {
            return Err(NexarError::InvalidConfig(
                "max_inflight_peeks must be in 1..=u32::MAX".into(),
            ));
        }
        if self.enable_ping {
            if self.ping_timeout.is_zero() {
                return Err(NexarError::InvalidConfig(
                    "ping_timeout must be greater than zero when enable_ping is true".into(),
                ));
            }
            if self.ping_concurrency == 0 || u32::try_from(self.ping_concurrency).is_err() {
                return Err(NexarError::InvalidConfig(
                    "ping_concurrency must be in 1..=u32::MAX when enable_ping is true".into(),
                ));
            }
        }
        Ok(())
    }
}

/// Snapshot of [`SessionDispatcher`] routing counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DispatcherStats {
    /// Streams delivered to a registered protocol receiver queue.
    pub routed: u64,
    /// Streams rejected because their magic had no active registration.
    pub unknown_protocol: u64,
    /// Streams rejected because the target protocol queue was full.
    pub queue_full: u64,
    /// Streams rejected due to peek saturation, timeout, read error, or invalid ping.
    pub peek_failed: u64,
    /// Active `NXPG` ping streams answered successfully.
    pub pings_answered: u64,
}

/// Single owner of [`Session::accept_bi`] (and optionally [`Session::accept_uni`]),
/// routing each stream by its leading 4-byte [`ProtocolId`].
pub struct SessionDispatcher {
    session: Arc<Session>,
    config: DispatcherConfig,
    bi_routes: Arc<RwLock<RouteTable<IncomingBi>>>,
    uni_routes: Arc<RwLock<RouteTable<IncomingUni>>>,
    stats: Arc<AtomicDispatcherStats>,
    shutdown_tx: watch::Sender<bool>,
    bi_task: Mutex<Option<JoinHandle<()>>>,
    uni_task: Mutex<Option<JoinHandle<()>>>,
}

impl SessionDispatcher {
    /// Validates `config`, starts the accept loop(s) on `session`, and returns the dispatcher.
    ///
    /// Dropping the returned [`Arc`] shuts down the accept loops and cancels pending peek and ping
    /// tasks cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `config` fails validation.
    pub fn start(session: Arc<Session>, config: DispatcherConfig) -> Result<Arc<Self>> {
        config.validate()?;
        let bi_routes = Arc::new(RwLock::new(RouteTable::new()));
        let uni_routes = Arc::new(RwLock::new(RouteTable::new()));
        let stats = Arc::new(AtomicDispatcherStats::default());
        let bi_peek_sem = Arc::new(Semaphore::new(config.max_inflight_peeks));
        let uni_peek_sem = Arc::new(Semaphore::new(config.max_inflight_peeks));
        let ping_sem = Arc::new(Semaphore::new(config.ping_concurrency.max(1)));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let bi_handle = tokio::spawn(run_bi_accept_loop(
            Arc::clone(&session),
            config,
            Arc::clone(&bi_routes),
            Arc::clone(&stats),
            bi_peek_sem,
            ping_sem,
            shutdown_rx.clone(),
        ));
        let uni_handle = if config.enable_uni {
            Some(tokio::spawn(run_uni_accept_loop(
                Arc::clone(&session),
                config,
                Arc::clone(&uni_routes),
                Arc::clone(&stats),
                uni_peek_sem,
                shutdown_rx,
            )))
        } else {
            None
        };

        Ok(Arc::new(Self {
            session,
            config,
            bi_routes,
            uni_routes,
            stats,
            shutdown_tx,
            bi_task: Mutex::new(Some(bi_handle)),
            uni_task: Mutex::new(uni_handle),
        }))
    }

    /// Registers a bounded receive queue for bidirectional streams matching `protocol`.
    ///
    /// If a previous receiver for `protocol` was dropped without calling [`Self::unregister_bi`],
    /// this call replaces the closed sender atomically.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`] if the dispatcher or session is closed.
    /// Returns [`NexarError::InvalidConfig`] if `queue_cap == 0` or a live receiver is already
    /// registered for `protocol`.
    pub fn register_bi(
        &self,
        protocol: ProtocolId,
        queue_cap: usize,
    ) -> Result<mpsc::Receiver<IncomingBi>> {
        if queue_cap == 0 {
            return Err(NexarError::InvalidConfig(
                "protocol queue_cap must be greater than zero".into(),
            ));
        }
        let mut routes = self
            .bi_routes
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if self.session.is_closed() {
            routes.close();
            return Err(NexarError::Closed);
        }
        routes.register("bidirectional", protocol, queue_cap)
    }

    /// Removes any bidirectional route registered for `protocol`.
    pub fn unregister_bi(&self, protocol: ProtocolId) {
        let mut routes = self
            .bi_routes
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        routes.unregister(protocol);
    }

    /// Registers a bounded receive queue for unidirectional streams matching `protocol`.
    ///
    /// If a previous receiver for `protocol` was dropped without calling [`Self::unregister_uni`],
    /// this call replaces the closed sender atomically.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`] if the dispatcher or session is closed.
    /// Returns [`NexarError::InvalidConfig`] if `enable_uni` is false, `queue_cap == 0`, or a
    /// live receiver is already registered for `protocol`.
    pub fn register_uni(
        &self,
        protocol: ProtocolId,
        queue_cap: usize,
    ) -> Result<mpsc::Receiver<IncomingUni>> {
        if !self.config.enable_uni {
            return Err(NexarError::InvalidConfig(
                "enable_uni must be true to register unidirectional protocols".into(),
            ));
        }
        if queue_cap == 0 {
            return Err(NexarError::InvalidConfig(
                "protocol queue_cap must be greater than zero".into(),
            ));
        }
        let mut routes = self
            .uni_routes
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if self.session.is_closed() {
            routes.close();
            return Err(NexarError::Closed);
        }
        routes.register("unidirectional", protocol, queue_cap)
    }

    /// Removes any unidirectional route registered for `protocol`.
    pub fn unregister_uni(&self, protocol: ProtocolId) {
        let mut routes = self
            .uni_routes
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        routes.unregister(protocol);
    }

    /// Returns a cloned handle to the underlying [`Session`].
    #[must_use]
    pub fn session(&self) -> Arc<Session> {
        Arc::clone(&self.session)
    }

    /// Returns a snapshot of current routing counters.
    #[must_use]
    pub fn stats(&self) -> DispatcherStats {
        DispatcherStats {
            routed: self.stats.routed.load(Ordering::Relaxed),
            unknown_protocol: self.stats.unknown_protocol.load(Ordering::Relaxed),
            queue_full: self.stats.queue_full.load(Ordering::Relaxed),
            peek_failed: self.stats.peek_failed.load(Ordering::Relaxed),
            pings_answered: self.stats.pings_answered.load(Ordering::Relaxed),
        }
    }

    /// Signals shutdown to pending peek/ping tasks, closes and clears route tables so downstream
    /// receivers observe closure immediately, and aborts accept loops.
    pub fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
        self.bi_routes
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .close();
        self.uni_routes
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .close();
        if let Some(task) = self
            .bi_task
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            task.abort();
        }
        if let Some(task) = self
            .uni_task
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            task.abort();
        }
    }
}

impl Drop for SessionDispatcher {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
#[path = "dispatch_tests.rs"]
mod tests;
