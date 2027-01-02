//! Public configuration, stats, and incoming item types for [`Session`](crate::session::Session).

use std::time::Duration;

use bytes::Bytes;
use nexar_core::{
    BiStream, ConnectionStats, NexarError, RecvStream, Result, TrafficClass, TransportKind,
};

use crate::scheduler::SchedulerConfig;

/// Default stream-0 handshake timeout applied by [`Session::dial_single`](crate::session::Session::dial_single) and [`Session::accept_single`](crate::session::Session::accept_single).
pub const DEFAULT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// Default bounded accept queue capacity for incoming streams and datagrams.
pub const DEFAULT_ACCEPT_CAPACITY: usize = 256;

/// Connection topology mode for a [`Session`](crate::session::Session).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SessionMode {
    /// All traffic classes share the primary `Control` connection.
    #[default]
    Single,
    /// Non-control traffic classes can bind dedicated secondary connections.
    MultiClass,
}

/// Configuration for constructing a [`Session`](crate::session::Session).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionConfig {
    /// Single-connection or multi-connection class-isolation mode.
    pub mode: SessionMode,
    /// Timeout applied to stream-0 session handshakes.
    pub handshake_timeout: Duration,
    /// Outbound byte scheduler configuration.
    pub scheduler: SchedulerConfig,
    /// Bounded queue capacity for incoming bidirectional streams.
    pub bi_accept_capacity: usize,
    /// Bounded queue capacity for incoming unidirectional streams.
    pub uni_accept_capacity: usize,
    /// Bounded queue capacity for incoming datagrams.
    pub datagram_accept_capacity: usize,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            mode: SessionMode::Single,
            handshake_timeout: DEFAULT_HANDSHAKE_TIMEOUT,
            scheduler: SchedulerConfig::default(),
            bi_accept_capacity: DEFAULT_ACCEPT_CAPACITY,
            uni_accept_capacity: DEFAULT_ACCEPT_CAPACITY,
            datagram_accept_capacity: DEFAULT_ACCEPT_CAPACITY,
        }
    }
}

impl SessionConfig {
    /// Preset tuned for high-density fleet hubs with bounded per-session memory.
    #[must_use]
    pub fn fleet() -> Self {
        Self {
            mode: SessionMode::Single,
            handshake_timeout: DEFAULT_HANDSHAKE_TIMEOUT,
            scheduler: SchedulerConfig {
                max_inflight_bytes: 2 * 1024 * 1024,
                ..SchedulerConfig::default()
            },
            bi_accept_capacity: 16,
            uni_accept_capacity: 16,
            datagram_accept_capacity: 16,
        }
    }

    /// Preset tuned for memory-constrained edge nodes.
    #[must_use]
    pub fn edge() -> Self {
        Self {
            mode: SessionMode::Single,
            handshake_timeout: DEFAULT_HANDSHAKE_TIMEOUT,
            scheduler: SchedulerConfig {
                max_inflight_bytes: 512 * 1024,
                ..SchedulerConfig::default()
            },
            bi_accept_capacity: 8,
            uni_accept_capacity: 8,
            datagram_accept_capacity: 8,
        }
    }

    /// Checks all session configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if any timeout, capacity, or scheduler setting is invalid.
    pub fn validate(&self) -> Result<()> {
        if self.handshake_timeout.is_zero() {
            return Err(NexarError::InvalidConfig(
                "handshake_timeout must be greater than zero".into(),
            ));
        }
        if self.bi_accept_capacity == 0 {
            return Err(NexarError::InvalidConfig(
                "bi_accept_capacity must be greater than zero".into(),
            ));
        }
        if self.uni_accept_capacity == 0 {
            return Err(NexarError::InvalidConfig(
                "uni_accept_capacity must be greater than zero".into(),
            ));
        }
        if self.datagram_accept_capacity == 0 {
            return Err(NexarError::InvalidConfig(
                "datagram_accept_capacity must be greater than zero".into(),
            ));
        }
        self.scheduler.validate()
    }
}

/// Snapshot of session state and per-class connection statistics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SessionStats {
    /// Configured session topology mode.
    pub mode: SessionMode,
    /// Transport kind of the primary connection.
    pub transport_kind: TransportKind,
    /// Whether a live connection slot is attached for each [`TrafficClass`].
    pub attached_classes: [bool; TrafficClass::COUNT],
    /// Per-class connection statistics, if a dedicated connection is attached.
    pub conn_stats: [Option<ConnectionStats>; TrafficClass::COUNT],
    /// Currently reserved outbound bytes in [`OutboundScheduler`](crate::scheduler::OutboundScheduler).
    pub scheduler_inflight_bytes: u64,
    /// Currently queued outbound reservations in [`OutboundScheduler`](crate::scheduler::OutboundScheduler).
    pub scheduler_waiting: usize,
    /// Whether the session is closed.
    pub closed: bool,
}

/// Peer-initiated bidirectional stream tagged with its connection's [`TrafficClass`].
pub struct IncomingBi {
    /// Traffic class of the connection that delivered this stream.
    pub class: TrafficClass,
    /// Accepted bidirectional stream.
    pub stream: Box<dyn BiStream>,
}

/// Peer-initiated unidirectional stream tagged with its connection's [`TrafficClass`].
pub struct IncomingUni {
    /// Traffic class of the connection that delivered this stream.
    pub class: TrafficClass,
    /// Accepted unidirectional receive stream.
    pub stream: Box<dyn RecvStream>,
}

/// Received unreliable datagram tagged with its connection's [`TrafficClass`].
pub struct IncomingDatagram {
    /// Traffic class of the connection that delivered this datagram.
    pub class: TrafficClass,
    /// Datagram payload bytes.
    pub payload: Bytes,
}
