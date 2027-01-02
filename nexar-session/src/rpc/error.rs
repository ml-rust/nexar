//! Isolated RPC status codes and error types.

use std::error::Error;
use std::fmt;

use nexar_core::NexarError;

/// Canonical RPC status code carried in error trailers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RpcStatus {
    /// Request argument or framing violates handler expectations.
    InvalidArgument,
    /// Requested resource does not exist.
    NotFound,
    /// Caller lacks permission for the operation.
    PermissionDenied,
    /// Caller credentials are missing or invalid.
    Unauthenticated,
    /// Server concurrency or quota limit reached.
    ResourceExhausted,
    /// Call exceeded its deadline before completion.
    DeadlineExceeded,
    /// Call was cancelled by caller or server shutdown.
    Cancelled,
    /// Method ID is not registered on the server.
    Unimplemented,
    /// Service is temporarily unavailable.
    Unavailable,
    /// Unexpected internal handler error.
    Internal,
    /// Application-defined status code outside `1..=10`.
    Custom(u16),
}

impl RpcStatus {
    /// Encodes this status code as its wire `u16` discriminant.
    #[must_use]
    pub const fn to_u16(self) -> u16 {
        match self {
            Self::InvalidArgument => 1,
            Self::NotFound => 2,
            Self::PermissionDenied => 3,
            Self::Unauthenticated => 4,
            Self::ResourceExhausted => 5,
            Self::DeadlineExceeded => 6,
            Self::Cancelled => 7,
            Self::Unimplemented => 8,
            Self::Unavailable => 9,
            Self::Internal => 10,
            Self::Custom(code) => code,
        }
    }

    /// Decodes a wire `u16` discriminant into an [`RpcStatus`].
    #[must_use]
    pub const fn from_u16(code: u16) -> Self {
        match code {
            1 => Self::InvalidArgument,
            2 => Self::NotFound,
            3 => Self::PermissionDenied,
            4 => Self::Unauthenticated,
            5 => Self::ResourceExhausted,
            6 => Self::DeadlineExceeded,
            7 => Self::Cancelled,
            8 => Self::Unimplemented,
            9 => Self::Unavailable,
            10 => Self::Internal,
            other => Self::Custom(other),
        }
    }
}

impl fmt::Display for RpcStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument => f.write_str("InvalidArgument"),
            Self::NotFound => f.write_str("NotFound"),
            Self::PermissionDenied => f.write_str("PermissionDenied"),
            Self::Unauthenticated => f.write_str("Unauthenticated"),
            Self::ResourceExhausted => f.write_str("ResourceExhausted"),
            Self::DeadlineExceeded => f.write_str("DeadlineExceeded"),
            Self::Cancelled => f.write_str("Cancelled"),
            Self::Unimplemented => f.write_str("Unimplemented"),
            Self::Unavailable => f.write_str("Unavailable"),
            Self::Internal => f.write_str("Internal"),
            Self::Custom(code) => write!(f, "Custom({code})"),
        }
    }
}

/// Application status error returned by server RPC handlers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RpcStatusError {
    /// Canonical status code.
    pub code: RpcStatus,
    /// Human-readable error detail.
    pub message: String,
}

impl RpcStatusError {
    /// Creates an [`RpcStatusError`] with `code` and `message`.
    #[must_use]
    pub fn new(code: RpcStatus, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    /// Creates an [`RpcStatus::InvalidArgument`] error.
    #[must_use]
    pub fn invalid_argument(message: impl Into<String>) -> Self {
        Self::new(RpcStatus::InvalidArgument, message)
    }

    /// Creates an [`RpcStatus::NotFound`] error.
    #[must_use]
    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(RpcStatus::NotFound, message)
    }

    /// Creates an [`RpcStatus::PermissionDenied`] error.
    #[must_use]
    pub fn permission_denied(message: impl Into<String>) -> Self {
        Self::new(RpcStatus::PermissionDenied, message)
    }

    /// Creates an [`RpcStatus::Unauthenticated`] error.
    #[must_use]
    pub fn unauthenticated(message: impl Into<String>) -> Self {
        Self::new(RpcStatus::Unauthenticated, message)
    }

    /// Creates an [`RpcStatus::ResourceExhausted`] error.
    #[must_use]
    pub fn resource_exhausted(message: impl Into<String>) -> Self {
        Self::new(RpcStatus::ResourceExhausted, message)
    }

    /// Creates an [`RpcStatus::DeadlineExceeded`] error.
    #[must_use]
    pub fn deadline_exceeded(message: impl Into<String>) -> Self {
        Self::new(RpcStatus::DeadlineExceeded, message)
    }

    /// Creates an [`RpcStatus::Cancelled`] error.
    #[must_use]
    pub fn cancelled(message: impl Into<String>) -> Self {
        Self::new(RpcStatus::Cancelled, message)
    }

    /// Creates an [`RpcStatus::Unimplemented`] error.
    #[must_use]
    pub fn unimplemented(message: impl Into<String>) -> Self {
        Self::new(RpcStatus::Unimplemented, message)
    }

    /// Creates an [`RpcStatus::Unavailable`] error.
    #[must_use]
    pub fn unavailable(message: impl Into<String>) -> Self {
        Self::new(RpcStatus::Unavailable, message)
    }

    /// Creates an [`RpcStatus::Internal`] error.
    #[must_use]
    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(RpcStatus::Internal, message)
    }
}

impl fmt::Display for RpcStatusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.message.is_empty() {
            write!(f, "{}", self.code)
        } else {
            write!(f, "{}: {}", self.code, self.message)
        }
    }
}

impl Error for RpcStatusError {}

/// Isolated RPC error type. Never terminates the underlying [`Session`](crate::Session).
#[derive(Debug)]
pub enum RpcError {
    /// Remote handler returned a non-terminal application status error.
    Status {
        /// Canonical status code.
        code: RpcStatus,
        /// Human-readable error detail.
        message: String,
    },
    /// Call exceeded its deadline.
    DeadlineExceeded,
    /// Call was cancelled by caller, peer drop, or shutdown.
    Cancelled,
    /// Payload or header codec error.
    Codec(String),
    /// Stream ended cleanly before its required `TrailerOk` or `TrailerError` frame.
    Incomplete(String),
    /// Underlying stream or session transport error.
    Transport(NexarError),
}

impl RpcError {
    /// Maps a wire [`RpcStatusError`] into [`RpcError`], preserving its server message.
    #[must_use]
    pub fn from_status_error(err: RpcStatusError) -> Self {
        Self::Status {
            code: err.code,
            message: err.message,
        }
    }

    /// Returns the associated [`RpcStatus`] when present.
    #[must_use]
    pub const fn status_code(&self) -> Option<RpcStatus> {
        match self {
            Self::Status { code, .. } => Some(*code),
            Self::DeadlineExceeded => Some(RpcStatus::DeadlineExceeded),
            Self::Cancelled => Some(RpcStatus::Cancelled),
            Self::Codec(_) | Self::Incomplete(_) | Self::Transport(_) => None,
        }
    }

    /// Returns `true` when this error is a local or remote deadline-exceeded error.
    #[must_use]
    pub const fn is_deadline_exceeded(&self) -> bool {
        matches!(
            self,
            Self::DeadlineExceeded
                | Self::Status {
                    code: RpcStatus::DeadlineExceeded,
                    ..
                }
        )
    }

    /// Returns `true` when this error is a local or remote cancellation error.
    #[must_use]
    pub const fn is_cancelled(&self) -> bool {
        matches!(
            self,
            Self::Cancelled
                | Self::Status {
                    code: RpcStatus::Cancelled,
                    ..
                }
        )
    }
}

impl fmt::Display for RpcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Status { code, message } => {
                if message.is_empty() {
                    write!(f, "rpc status {code}")
                } else {
                    write!(f, "rpc status {code}: {message}")
                }
            }
            Self::DeadlineExceeded => f.write_str("rpc deadline exceeded"),
            Self::Cancelled => f.write_str("rpc cancelled"),
            Self::Codec(msg) => write!(f, "rpc codec error: {msg}"),
            Self::Incomplete(msg) => write!(f, "rpc incomplete stream: {msg}"),
            Self::Transport(err) => write!(f, "rpc transport error: {err}"),
        }
    }
}

impl Error for RpcError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Transport(err) => Some(err),
            Self::Status { .. }
            | Self::DeadlineExceeded
            | Self::Cancelled
            | Self::Codec(_)
            | Self::Incomplete(_) => None,
        }
    }
}

impl From<RpcStatusError> for RpcError {
    fn from(err: RpcStatusError) -> Self {
        Self::from_status_error(err)
    }
}

impl From<NexarError> for RpcError {
    fn from(err: NexarError) -> Self {
        Self::Transport(err)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn status_roundtrip_and_custom_codes() {
        let canonical = [
            RpcStatus::InvalidArgument,
            RpcStatus::NotFound,
            RpcStatus::PermissionDenied,
            RpcStatus::Unauthenticated,
            RpcStatus::ResourceExhausted,
            RpcStatus::DeadlineExceeded,
            RpcStatus::Cancelled,
            RpcStatus::Unimplemented,
            RpcStatus::Unavailable,
            RpcStatus::Internal,
        ];
        for (idx, status) in canonical.iter().enumerate() {
            let wire = u16::try_from(idx + 1).unwrap();
            assert_eq!(status.to_u16(), wire);
            assert_eq!(RpcStatus::from_u16(wire), *status);
        }
        assert_eq!(RpcStatus::from_u16(99), RpcStatus::Custom(99));
        assert_eq!(RpcStatus::Custom(99).to_u16(), 99);
        assert_eq!(RpcStatus::from_u16(0), RpcStatus::Custom(0));
    }

    #[test]
    fn status_error_constructors_and_mapping() {
        let dl = RpcError::from_status_error(RpcStatusError::deadline_exceeded("too slow"));
        assert!(dl.is_deadline_exceeded());
        assert_eq!(dl.status_code(), Some(RpcStatus::DeadlineExceeded));
        assert!(dl.to_string().contains("too slow"));
        assert!(RpcError::DeadlineExceeded.is_deadline_exceeded());

        let cx = RpcError::from_status_error(RpcStatusError::cancelled("gone"));
        assert!(cx.is_cancelled());
        assert_eq!(cx.status_code(), Some(RpcStatus::Cancelled));
        assert!(cx.to_string().contains("gone"));
        assert!(RpcError::Cancelled.is_cancelled());

        let inv = RpcError::from(RpcStatusError::invalid_argument("bad id"));
        assert_eq!(inv.status_code(), Some(RpcStatus::InvalidArgument));
        assert!(inv.to_string().contains("bad id"));

        let err = RpcError::from(NexarError::Closed);
        assert!(err.status_code().is_none());
        assert!(err.source().is_some());
    }
}
