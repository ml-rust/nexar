//! Unified error types and classification predicates for Nexar.

use std::io::ErrorKind;

use thiserror::Error;

/// Convenience result alias for fallible Nexar operations.
pub type Result<T> = std::result::Result<T, NexarError>;

/// Error type returned across Nexar crates.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum NexarError {
    /// Transport layer error with optional source error.
    #[error("transport error: {message}")]
    Transport {
        /// Human-readable error detail.
        message: String,
        /// Optional underlying transport error.
        #[source]
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
    },

    /// TLS handshake or certificate error.
    #[error("tls error: {0}")]
    Tls(String),

    /// Cryptographic error from `cyphr-core`.
    #[error("crypto error: {0}")]
    Crypto(#[from] cyphr_core::CyphrError),

    /// Standard I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// Peer authentication failed.
    #[error("authentication failed: {0}")]
    AuthFailed(String),

    /// Peer identity or certificate is revoked.
    #[error("peer revoked: {peer_id}")]
    PeerRevoked {
        /// Identifier of the revoked peer.
        peer_id: String,
    },

    /// Observed peer identity does not match expected identity.
    #[error("identity mismatch: {0}")]
    IdentityMismatch(String),

    /// Operation violates configured trust or transport policy.
    #[error("policy violation: {0}")]
    PolicyViolation(String),

    /// Local and peer protocol version ranges do not overlap.
    #[error("protocol mismatch: local {local_min}..={local_max}, peer {peer_min}..={peer_max}")]
    ProtocolMismatch {
        /// Minimum protocol version supported locally.
        local_min: u16,
        /// Maximum protocol version supported locally.
        local_max: u16,
        /// Minimum protocol version supported by peer.
        peer_min: u16,
        /// Maximum protocol version supported by peer.
        peer_max: u16,
    },

    /// Capabilities payload is invalid or incompatible.
    #[error("invalid capabilities: {0}")]
    InvalidCapabilities(String),

    /// Frame payload exceeds the configured maximum length.
    #[error("frame too large: length {len} exceeds max {max}")]
    FrameTooLarge {
        /// Observed frame length in bytes.
        len: u64,
        /// Configured maximum frame length in bytes.
        max: u64,
    },

    /// Wire decoding failed.
    #[error("decode failed: {0}")]
    DecodeFailed(String),

    /// Wire encoding failed.
    #[error("encode failed: {0}")]
    EncodeFailed(String),

    /// Operation paused or rejected due to backpressure limit.
    #[error("backpressure limit reached: {limit}")]
    Backpressure {
        /// Name of the saturated queue or window limit.
        limit: &'static str,
    },

    /// Configured resource limit was exceeded.
    #[error("resource limit exceeded for {limit}: max {max}, actual {actual}")]
    ResourceLimitExceeded {
        /// Name of the exceeded resource limit.
        limit: &'static str,
        /// Configured upper bound.
        max: u64,
        /// Observed value.
        actual: u64,
    },

    /// Operation timed out during the named stage.
    #[error("timeout during {stage} after {timeout_ms} ms")]
    Timeout {
        /// Name of the stage that timed out.
        stage: &'static str,
        /// Timeout duration in milliseconds.
        timeout_ms: u64,
    },

    /// Connection attempt to target failed.
    #[error("connection to {target} failed: {message}")]
    ConnectionFailed {
        /// Target address or peer identifier.
        target: String,
        /// Human-readable error detail.
        message: String,
    },

    /// Peer closed or dropped the session.
    #[error("peer disconnected: {reason}")]
    PeerDisconnected {
        /// Reported disconnect reason.
        reason: String,
    },

    /// Local session, stream, or transport is closed.
    #[error("closed")]
    Closed,

    /// Operation was cancelled by caller or shutdown signal.
    #[error("cancelled")]
    Cancelled,

    /// Requested feature is not supported on this transport or platform.
    #[error("unsupported feature: {feature}")]
    Unsupported {
        /// Name of the unsupported feature.
        feature: &'static str,
    },

    /// Provided configuration failed validation.
    #[error("invalid config: {0}")]
    InvalidConfig(String),

    /// Remote procedure call returned an application error.
    #[error("rpc error {code}: {message}")]
    Rpc {
        /// Numeric RPC error code.
        code: u32,
        /// Human-readable error detail.
        message: String,
    },

    /// Chunk integrity check failed during verified streaming.
    #[error("integrity mismatch at chunk {chunk_index}")]
    IntegrityMismatch {
        /// Zero-based index of the corrupted chunk.
        chunk_index: u64,
    },
}

impl NexarError {
    /// Creates a [`NexarError::Transport`] without a source error.
    #[must_use]
    pub fn transport(message: impl Into<String>) -> Self {
        Self::Transport {
            message: message.into(),
            source: None,
        }
    }

    /// Creates a [`NexarError::Transport`] wrapping an underlying source error.
    #[must_use]
    pub fn transport_with_source(
        message: impl Into<String>,
        source: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::Transport {
            message: message.into(),
            source: Some(Box::new(source)),
        }
    }

    /// Returns `true` if retrying the operation can succeed.
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::Io(err) => matches!(
                err.kind(),
                ErrorKind::TimedOut
                    | ErrorKind::Interrupted
                    | ErrorKind::WouldBlock
                    | ErrorKind::ConnectionReset
                    | ErrorKind::ConnectionAborted
                    | ErrorKind::BrokenPipe
                    | ErrorKind::UnexpectedEof
            ),
            Self::Transport { .. }
            | Self::Backpressure { .. }
            | Self::Timeout { .. }
            | Self::ConnectionFailed { .. }
            | Self::PeerDisconnected { .. } => true,
            Self::Tls(_)
            | Self::Crypto(_)
            | Self::AuthFailed(_)
            | Self::PeerRevoked { .. }
            | Self::IdentityMismatch(_)
            | Self::PolicyViolation(_)
            | Self::ProtocolMismatch { .. }
            | Self::InvalidCapabilities(_)
            | Self::FrameTooLarge { .. }
            | Self::DecodeFailed(_)
            | Self::EncodeFailed(_)
            | Self::ResourceLimitExceeded { .. }
            | Self::Closed
            | Self::Cancelled
            | Self::Unsupported { .. }
            | Self::InvalidConfig(_)
            | Self::Rpc { .. }
            | Self::IntegrityMismatch { .. } => false,
        }
    }

    /// Returns `true` if this error indicates an authentication or identity rejection.
    #[must_use]
    pub fn is_auth_error(&self) -> bool {
        match self {
            Self::Tls(_)
            | Self::AuthFailed(_)
            | Self::PeerRevoked { .. }
            | Self::Crypto(cyphr_core::CyphrError::Revoked { .. })
            | Self::IdentityMismatch(_)
            | Self::PolicyViolation(_) => true,
            Self::Transport { .. }
            | Self::Crypto(_)
            | Self::Io(_)
            | Self::ProtocolMismatch { .. }
            | Self::InvalidCapabilities(_)
            | Self::FrameTooLarge { .. }
            | Self::DecodeFailed(_)
            | Self::EncodeFailed(_)
            | Self::Backpressure { .. }
            | Self::ResourceLimitExceeded { .. }
            | Self::Timeout { .. }
            | Self::ConnectionFailed { .. }
            | Self::PeerDisconnected { .. }
            | Self::Closed
            | Self::Cancelled
            | Self::Unsupported { .. }
            | Self::InvalidConfig(_)
            | Self::Rpc { .. }
            | Self::IntegrityMismatch { .. } => false,
        }
    }

    /// Returns `true` if this error indicates peer revocation.
    #[must_use]
    pub fn is_revoked(&self) -> bool {
        match self {
            Self::PeerRevoked { .. } => true,
            Self::Crypto(cyphr_core::CyphrError::Revoked { .. }) => true,
            Self::Transport { .. }
            | Self::Tls(_)
            | Self::Crypto(_)
            | Self::Io(_)
            | Self::AuthFailed(_)
            | Self::IdentityMismatch(_)
            | Self::PolicyViolation(_)
            | Self::ProtocolMismatch { .. }
            | Self::InvalidCapabilities(_)
            | Self::FrameTooLarge { .. }
            | Self::DecodeFailed(_)
            | Self::EncodeFailed(_)
            | Self::Backpressure { .. }
            | Self::ResourceLimitExceeded { .. }
            | Self::Timeout { .. }
            | Self::ConnectionFailed { .. }
            | Self::PeerDisconnected { .. }
            | Self::Closed
            | Self::Cancelled
            | Self::Unsupported { .. }
            | Self::InvalidConfig(_)
            | Self::Rpc { .. }
            | Self::IntegrityMismatch { .. } => false,
        }
    }

    /// Returns `true` if this error indicates backpressure saturation.
    #[must_use]
    pub fn is_backpressure(&self) -> bool {
        match self {
            Self::Backpressure { .. } => true,
            Self::Transport { .. }
            | Self::Tls(_)
            | Self::Crypto(_)
            | Self::Io(_)
            | Self::AuthFailed(_)
            | Self::PeerRevoked { .. }
            | Self::IdentityMismatch(_)
            | Self::PolicyViolation(_)
            | Self::ProtocolMismatch { .. }
            | Self::InvalidCapabilities(_)
            | Self::FrameTooLarge { .. }
            | Self::DecodeFailed(_)
            | Self::EncodeFailed(_)
            | Self::ResourceLimitExceeded { .. }
            | Self::Timeout { .. }
            | Self::ConnectionFailed { .. }
            | Self::PeerDisconnected { .. }
            | Self::Closed
            | Self::Cancelled
            | Self::Unsupported { .. }
            | Self::InvalidConfig(_)
            | Self::Rpc { .. }
            | Self::IntegrityMismatch { .. } => false,
        }
    }

    /// Returns `true` if this error indicates an oversized frame.
    #[must_use]
    pub fn is_frame_too_large(&self) -> bool {
        match self {
            Self::FrameTooLarge { .. } => true,
            Self::Transport { .. }
            | Self::Tls(_)
            | Self::Crypto(_)
            | Self::Io(_)
            | Self::AuthFailed(_)
            | Self::PeerRevoked { .. }
            | Self::IdentityMismatch(_)
            | Self::PolicyViolation(_)
            | Self::ProtocolMismatch { .. }
            | Self::InvalidCapabilities(_)
            | Self::DecodeFailed(_)
            | Self::EncodeFailed(_)
            | Self::Backpressure { .. }
            | Self::ResourceLimitExceeded { .. }
            | Self::Timeout { .. }
            | Self::ConnectionFailed { .. }
            | Self::PeerDisconnected { .. }
            | Self::Closed
            | Self::Cancelled
            | Self::Unsupported { .. }
            | Self::InvalidConfig(_)
            | Self::Rpc { .. }
            | Self::IntegrityMismatch { .. } => false,
        }
    }

    /// Returns `true` if this error indicates the peer or local side closed the connection.
    #[must_use]
    pub fn is_peer_closed(&self) -> bool {
        match self {
            Self::PeerDisconnected { .. } | Self::Closed | Self::PeerRevoked { .. } => true,
            Self::Io(err) => matches!(
                err.kind(),
                ErrorKind::ConnectionReset
                    | ErrorKind::ConnectionAborted
                    | ErrorKind::BrokenPipe
                    | ErrorKind::UnexpectedEof
            ),
            Self::Transport { .. }
            | Self::Tls(_)
            | Self::Crypto(_)
            | Self::AuthFailed(_)
            | Self::IdentityMismatch(_)
            | Self::PolicyViolation(_)
            | Self::ProtocolMismatch { .. }
            | Self::InvalidCapabilities(_)
            | Self::FrameTooLarge { .. }
            | Self::DecodeFailed(_)
            | Self::EncodeFailed(_)
            | Self::Backpressure { .. }
            | Self::ResourceLimitExceeded { .. }
            | Self::Timeout { .. }
            | Self::ConnectionFailed { .. }
            | Self::Cancelled
            | Self::Unsupported { .. }
            | Self::InvalidConfig(_)
            | Self::Rpc { .. }
            | Self::IntegrityMismatch { .. } => false,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn transport_helpers_preserve_message_and_source() {
        let plain = NexarError::transport("link down");
        assert!(plain.to_string().contains("link down"));
        assert!(plain.is_retryable());
        assert!(!plain.is_auth_error());

        let io = std::io::Error::new(ErrorKind::TimedOut, "deadline");
        let wrapped = NexarError::transport_with_source("write failed", io);
        assert!(std::error::Error::source(&wrapped).is_some());
    }

    #[test]
    fn io_retryable_and_peer_closed_classification() {
        for kind in [
            ErrorKind::TimedOut,
            ErrorKind::Interrupted,
            ErrorKind::WouldBlock,
            ErrorKind::ConnectionReset,
            ErrorKind::ConnectionAborted,
            ErrorKind::BrokenPipe,
            ErrorKind::UnexpectedEof,
        ] {
            let err = NexarError::Io(std::io::Error::from(kind));
            assert!(err.is_retryable(), "expected retryable for {kind:?}");
        }

        let perm = NexarError::Io(std::io::Error::from(ErrorKind::PermissionDenied));
        assert!(!perm.is_retryable());
        assert!(!perm.is_peer_closed());

        let reset = NexarError::Io(std::io::Error::from(ErrorKind::ConnectionReset));
        assert!(reset.is_peer_closed());
        assert!(NexarError::Closed.is_peer_closed());
    }

    #[test]
    fn auth_revoked_backpressure_and_frame_predicates() {
        let revoked = NexarError::PeerRevoked {
            peer_id: "peer-1".into(),
        };
        assert!(revoked.is_auth_error());
        assert!(revoked.is_revoked());
        assert!(revoked.is_peer_closed());
        assert!(!revoked.is_retryable());

        let cyphr_revoked = NexarError::from(cyphr_core::CyphrError::Revoked { context: "cert" });
        assert!(cyphr_revoked.is_auth_error());
        assert!(cyphr_revoked.is_revoked());

        let bp = NexarError::Backpressure { limit: "send_buf" };
        assert!(bp.is_backpressure());
        assert!(bp.is_retryable());

        let big = NexarError::FrameTooLarge { len: 100, max: 64 };
        assert!(big.is_frame_too_large());
        assert!(!big.is_retryable());
    }
}
