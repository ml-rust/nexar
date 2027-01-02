//! Public configuration, close codes, and event types for [`SessionHub`](crate::hub::SessionHub).

use std::fmt;
use std::sync::Arc;

use cyphr_core::ResourceLimits;
use nexar_core::{
    Capabilities, MetricsSink, NexarError, NoopMetrics, PeerAddr, PeerId, Result, SessionId,
    TrafficClass, TransportKind,
};
use nexar_transport::RevocationHub;

use crate::admission::AdmissionConfig;
use crate::session::SessionConfig;

/// Application close code sent when a session is evicted due to `PeerId` or CRL revocation.
pub const REVOKED_CLOSE_CODE: u32 = 4001;

/// Application close code sent when a session is rejected or closed by hub graceful drain.
pub const DRAIN_CLOSE_CODE: u32 = 4002;

/// Application close code sent when an older session is evicted by [`PerPeerLimitPolicy::ReplaceOldest`](crate::admission::PerPeerLimitPolicy::ReplaceOldest).
pub const REPLACED_CLOSE_CODE: u32 = 4003;

/// Default broadcast buffer capacity for [`HubEvent`] subscribers.
pub const DEFAULT_HUB_EVENT_CAPACITY: usize = 1024;

/// Configuration for starting a [`SessionHub`](crate::hub::SessionHub).
pub struct SessionHubConfig {
    /// Local capabilities advertised during stream-0 session handshakes.
    pub local_caps: Capabilities,
    /// Configuration applied to accepted primary [`Session`](crate::session::Session) instances.
    pub session_config: SessionConfig,
    /// Storm admission, rate-limit, and connection-cap configuration.
    pub admission: AdmissionConfig,
    /// Optional live `PeerId` and CRL revocation coordinator.
    pub revocation: Option<Arc<RevocationHub>>,
    /// Telemetry sink recording handshake, session, and revocation counters.
    pub metrics: Arc<dyn MetricsSink>,
    /// Broadcast channel capacity for [`HubEvent`] notifications.
    pub event_capacity: usize,
    /// Resource limits enforced when re-parsing peer certificate chains for live CRL eviction.
    pub revocation_limits: ResourceLimits,
}

impl fmt::Debug for SessionHubConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionHubConfig")
            .field("local_caps", &self.local_caps)
            .field("session_config", &self.session_config)
            .field("admission", &self.admission)
            .field("has_revocation", &self.revocation.is_some())
            .field("event_capacity", &self.event_capacity)
            .field("revocation_limits", &self.revocation_limits)
            .finish()
    }
}

impl SessionHubConfig {
    /// Creates a [`SessionHubConfig`] with [`SessionConfig::fleet`] and default admission limits.
    #[must_use]
    pub fn new(local_caps: Capabilities) -> Self {
        Self {
            local_caps,
            session_config: SessionConfig::fleet(),
            admission: AdmissionConfig::default(),
            revocation: None,
            metrics: Arc::new(NoopMetrics),
            event_capacity: DEFAULT_HUB_EVENT_CAPACITY,
            revocation_limits: ResourceLimits::default(),
        }
    }

    /// Checks all hub configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] or [`NexarError::InvalidCapabilities`] if any field is invalid.
    pub fn validate(&self) -> Result<()> {
        self.local_caps.validate()?;
        self.session_config.validate()?;
        self.admission.validate()?;
        if self.event_capacity == 0 {
            return Err(NexarError::InvalidConfig(
                "hub event_capacity must be greater than zero".into(),
            ));
        }
        Ok(())
    }
}

/// Lifecycle and admission event emitted by [`SessionHub`](crate::hub::SessionHub).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HubEvent {
    /// A new primary session completed handshake and entered the registry.
    SessionOpened {
        /// Authenticated peer identifier.
        peer_id: PeerId,
        /// Logical session identifier.
        session_id: SessionId,
        /// Primary connection transport kind.
        transport: TransportKind,
    },
    /// A secondary connection attached to an existing `MultiClass` session.
    SecondaryAttached {
        /// Authenticated peer identifier.
        peer_id: PeerId,
        /// Target logical session identifier.
        session_id: SessionId,
        /// Dedicated traffic class attached.
        traffic_class: TrafficClass,
    },
    /// A registered session closed or was evicted.
    SessionClosed {
        /// Authenticated peer identifier.
        peer_id: PeerId,
        /// Logical session identifier.
        session_id: SessionId,
        /// Terminal reason string.
        reason: String,
    },
    /// One or more active sessions for a peer were evicted due to revocation.
    PeerEvicted {
        /// Revoked peer identifier.
        peer_id: PeerId,
        /// Number of active sessions evicted for this peer.
        evicted_sessions: usize,
    },
    /// An incoming connection or handshake was rejected by admission or revocation policy.
    AdmissionRejected {
        /// Remote address observed on the transport connection.
        remote_addr: PeerAddr,
        /// Authenticated peer identifier, if available when rejected.
        peer_id: Option<PeerId>,
        /// Static rejection reason string.
        reason: &'static str,
    },
    /// Graceful drain started on the hub.
    Draining {
        /// Number of active sessions remaining when drain began.
        active_sessions: usize,
    },
}
