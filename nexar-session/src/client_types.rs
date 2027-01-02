//! Public configuration, event, and liveness probe types for [`SessionClient`](crate::client::SessionClient).

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use nexar_core::{
    BoxFuture, DialTarget, MetricsSink, NexarError, NoopMetrics, PeerId, Result, SessionId,
    TrafficClass, TransportKind, TransportProfile,
};

use crate::backoff::BackoffPolicy;
use crate::session::{Session, SessionConfig, SessionMode};

/// Default interval between periodic liveness probes.
pub const DEFAULT_LIVENESS_INTERVAL: Duration = Duration::from_secs(15);

/// Default timeout applied to each liveness probe invocation.
pub const DEFAULT_LIVENESS_TIMEOUT: Duration = Duration::from_secs(5);

/// Default consecutive missed probes allowed before tearing down the session.
pub const DEFAULT_MAX_MISSED_PROBES: u32 = 3;

/// Default broadcast buffer capacity for [`SessionEvent`] subscribers.
pub const DEFAULT_EVENT_CAPACITY: usize = 64;

/// Probe executed periodically to check whether an active [`Session`] remains healthy.
pub trait LivenessProbe: Send + Sync {
    /// Checks session health and returns an observed round-trip latency estimate.
    fn probe<'a>(&'a self, session: &'a Arc<Session>) -> BoxFuture<'a, Result<Duration>>;
}

/// Default zero-overhead liveness probe inspecting primary connection state and RTT stats.
#[derive(Debug, Clone, Copy, Default)]
pub struct TransportLivenessProbe;

impl LivenessProbe for TransportLivenessProbe {
    fn probe<'a>(&'a self, session: &'a Arc<Session>) -> BoxFuture<'a, Result<Duration>> {
        Box::pin(async move {
            if session.is_closed() {
                return Err(NexarError::Closed);
            }
            let rtt = session
                .stats()
                .conn_stats
                .get(TrafficClass::Control.as_index())
                .and_then(|entry| *entry)
                .and_then(|stats| stats.rtt)
                .unwrap_or(Duration::ZERO);
            Ok(rtt)
        })
    }
}

/// Lifecycle events emitted by [`SessionClient`](crate::client::SessionClient).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionEvent {
    /// Dialing a resolved endpoint for the primary `Control` connection.
    Connecting {
        /// Target endpoint being dialed.
        endpoint: DialTarget,
        /// Current backoff attempt counter.
        attempt: u32,
    },
    /// Primary `Control` connection completed handshake and is active.
    Connected {
        /// Fresh session identifier negotiated for this connection.
        session_id: SessionId,
        /// Remote endpoint that accepted the connection.
        endpoint: DialTarget,
        /// Authenticated peer identifier reported by transport claims.
        peer_id: PeerId,
        /// Underlying transport kind.
        transport_kind: TransportKind,
    },
    /// A dedicated secondary connection attached successfully in `MultiClass` mode.
    SecondaryAttached {
        /// Active session identifier.
        session_id: SessionId,
        /// Traffic class served by the attached secondary connection.
        class: TrafficClass,
    },
    /// Attaching a dedicated secondary connection failed; primary `Control` remains active.
    SecondaryAttachFailed {
        /// Active session identifier.
        session_id: SessionId,
        /// Traffic class whose secondary connection failed.
        class: TrafficClass,
        /// Error detail string.
        error: String,
    },
    /// A liveness probe failed or timed out.
    LivenessFailed {
        /// Active session identifier.
        session_id: SessionId,
        /// Consecutive missed probes recorded so far.
        missed_probes: u32,
        /// Error detail string.
        error: String,
    },
    /// Active session closed or was torn down for reconnect.
    Disconnected {
        /// Identifier of the terminated session.
        session_id: SessionId,
        /// Disconnect reason or terminal error text.
        reason: String,
    },
    /// Supervisor is sleeping before the next reconnect cycle.
    BackoffScheduled {
        /// Backoff attempt index used for this delay.
        attempt: u32,
        /// Randomized delay duration before retrying.
        delay: Duration,
        /// Whether this backoff resulted from an authentication or identity rejection.
        auth_error: bool,
    },
    /// Peer rejected authentication, identity, or policy during dial or handshake.
    AuthRejected {
        /// Endpoint that rejected the connection.
        endpoint: DialTarget,
        /// Error detail string.
        error: String,
    },
    /// Client supervisor terminated permanently due to shutdown or fatal auth rejection.
    Stopped,
}

/// Configuration for [`SessionClient`](crate::client::SessionClient).
#[derive(Clone)]
pub struct SessionClientConfig {
    /// Session mode, handshake timeout, scheduler, and accept queue configuration.
    pub session: SessionConfig,
    /// Transport tuning profile passed to `Transport::dial`.
    pub profile: TransportProfile,
    /// Exponential backoff and auth-rejection retry policy.
    pub backoff: BackoffPolicy,
    /// Dedicated secondary traffic classes dialed after primary connect in `MultiClass` mode.
    pub secondary_classes: Vec<TrafficClass>,
    /// Periodic liveness probe interval (`Duration::ZERO` disables probing).
    pub liveness_interval: Duration,
    /// Per-probe timeout when liveness probing is enabled.
    pub liveness_timeout: Duration,
    /// Consecutive failed probes required before closing and reconnecting the session.
    pub max_missed_probes: u32,
    /// Broadcast channel buffer capacity for [`SessionEvent`] subscribers.
    pub event_capacity: usize,
    /// Metrics recorder receiving handshake, active session, reconnect, and auth counters.
    pub metrics: Arc<dyn MetricsSink>,
}

impl fmt::Debug for SessionClientConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionClientConfig")
            .field("session", &self.session)
            .field("profile", &self.profile)
            .field("backoff", &self.backoff)
            .field("secondary_classes", &self.secondary_classes)
            .field("liveness_interval", &self.liveness_interval)
            .field("liveness_timeout", &self.liveness_timeout)
            .field("max_missed_probes", &self.max_missed_probes)
            .field("event_capacity", &self.event_capacity)
            .finish_non_exhaustive()
    }
}

impl Default for SessionClientConfig {
    fn default() -> Self {
        Self {
            session: SessionConfig::default(),
            profile: TransportProfile::default(),
            backoff: BackoffPolicy::default(),
            secondary_classes: Vec::new(),
            liveness_interval: DEFAULT_LIVENESS_INTERVAL,
            liveness_timeout: DEFAULT_LIVENESS_TIMEOUT,
            max_missed_probes: DEFAULT_MAX_MISSED_PROBES,
            event_capacity: DEFAULT_EVENT_CAPACITY,
            metrics: Arc::new(NoopMetrics),
        }
    }
}

impl SessionClientConfig {
    /// Checks all client configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if any nested config, secondary class list,
    /// liveness setting, or event buffer capacity is invalid.
    pub fn validate(&self) -> Result<()> {
        self.session.validate()?;
        self.backoff.validate()?;

        if self.event_capacity == 0 {
            return Err(NexarError::InvalidConfig(
                "event_capacity must be greater than zero".into(),
            ));
        }

        if !self.liveness_interval.is_zero() {
            if self.liveness_timeout.is_zero() {
                return Err(NexarError::InvalidConfig(
                    "liveness_timeout must be greater than zero when liveness probing is enabled"
                        .into(),
                ));
            }
            if self.max_missed_probes == 0 {
                return Err(NexarError::InvalidConfig(
                    "max_missed_probes must be greater than zero when liveness probing is enabled"
                        .into(),
                ));
            }
        }

        if !self.secondary_classes.is_empty() && self.session.mode == SessionMode::Single {
            return Err(NexarError::InvalidConfig(
                "secondary_classes must be empty when session.mode is SessionMode::Single".into(),
            ));
        }

        let mut seen = [false; TrafficClass::COUNT];
        for class in &self.secondary_classes {
            if *class == TrafficClass::Control {
                return Err(NexarError::InvalidConfig(
                    "secondary_classes must not include TrafficClass::Control".into(),
                ));
            }
            let slot = seen
                .get_mut(class.as_index())
                .ok_or_else(|| NexarError::InvalidConfig("invalid TrafficClass index".into()))?;
            if *slot {
                return Err(NexarError::InvalidConfig(format!(
                    "duplicate traffic class {class:?} in secondary_classes"
                )));
            }
            *slot = true;
        }

        Ok(())
    }
}
