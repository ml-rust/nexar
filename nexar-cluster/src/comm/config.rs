//! Cluster overlay configuration and validation.

use std::time::Duration;

use nexar_core::{NexarError, Result, TransportProfile};
use nexar_session::SessionConfig;

use crate::topology::TopologyStrategy;

const DEFAULT_MAX_MESSAGE_BYTES: u64 = 16 * 1024 * 1024;
const DEFAULT_MAX_INBOX_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_IO_TIMEOUT: Duration = Duration::from_secs(10);

/// Configuration governing cluster overlay formation, limits, and timeouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClusterConfig {
    /// Overlay topology strategy connecting cluster members.
    pub topology: TopologyStrategy,
    /// Maximum permitted payload length per message in bytes.
    pub max_message_bytes: u64,
    /// Maximum total buffered unread inbox bytes per rank.
    pub max_inbox_bytes: usize,
    /// Timeout applied to neighbor dial/accept and session handshakes.
    pub handshake_timeout: Duration,
    /// Per-stream read/write timeout for framed cluster messages.
    pub io_timeout: Duration,
    /// Session configuration applied to every neighbor session.
    pub session_config: SessionConfig,
    /// Transport profile used when binding and dialing neighbor links.
    pub transport_profile: TransportProfile,
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self {
            topology: TopologyStrategy::FullMesh,
            max_message_bytes: DEFAULT_MAX_MESSAGE_BYTES,
            max_inbox_bytes: DEFAULT_MAX_INBOX_BYTES,
            handshake_timeout: DEFAULT_HANDSHAKE_TIMEOUT,
            io_timeout: DEFAULT_IO_TIMEOUT,
            session_config: SessionConfig::default(),
            transport_profile: TransportProfile::Datacenter,
        }
    }
}

impl ClusterConfig {
    /// Checks all cluster configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] when any limit or timeout is invalid.
    pub fn validate(&self) -> Result<()> {
        if self.max_message_bytes == 0 {
            return Err(NexarError::InvalidConfig(
                "max_message_bytes must be greater than zero".into(),
            ));
        }
        if self.max_inbox_bytes == 0 {
            return Err(NexarError::InvalidConfig(
                "max_inbox_bytes must be greater than zero".into(),
            ));
        }
        if self.handshake_timeout.is_zero() {
            return Err(NexarError::InvalidConfig(
                "handshake_timeout must be greater than zero".into(),
            ));
        }
        if self.io_timeout.is_zero() {
            return Err(NexarError::InvalidConfig(
                "io_timeout must be greater than zero".into(),
            ));
        }
        self.session_config.validate()?;
        self.transport_profile.tuning().validate()
    }
}
