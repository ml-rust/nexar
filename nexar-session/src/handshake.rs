//! Stream-0 session capability handshake framing and execution.

use std::time::Duration;

use bytes::Bytes;
use nexar_core::{
    Capabilities, Connection, NegotiatedCapabilities, NexarError, Priority, RecvStream, Result,
    SendStream, SessionId, TrafficClass,
};
use tokio::time::Instant;

#[path = "handshake_codec.rs"]
pub(crate) mod codec;

use codec::{
    FRAME_ACCEPT, FRAME_HELLO, FRAME_REJECT, decode_accept, decode_hello, decode_reject,
    encode_accept, encode_hello, encode_reject, read_frame, truncate_utf8,
};

/// Magic header bytes identifying a Nexar session handshake frame.
pub const HANDSHAKE_MAGIC: [u8; 4] = *b"NXSH";

/// Current wire format version for stream-0 session handshake frames.
pub const HANDSHAKE_WIRE_VERSION: u8 = 1;

/// Maximum permitted payload length in bytes for any handshake frame.
pub const MAX_HANDSHAKE_BYTES: usize = 512;

const HANDSHAKE_STAGE: &str = "session_handshake";
const MAX_SAFE_TIMEOUT: Duration = Duration::from_secs(86_400 * 365);

/// Role of a transport connection within a logical session.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SessionConnRole {
    /// Primary connection carrying `TrafficClass::Control` and session lifetime.
    Primary = 0,
    /// Secondary connection dedicated to a non-control traffic class.
    Secondary = 1,
}

impl SessionConnRole {
    /// Converts a raw wire byte into a [`SessionConnRole`].
    #[must_use]
    pub const fn try_from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Primary),
            1 => Some(Self::Secondary),
            _ => None,
        }
    }
}

/// Wire rejection reason code sent in a [`SessionReject`] frame.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RejectCode {
    /// No overlapping protocol version exists.
    ProtocolMismatch = 1,
    /// Capabilities are invalid or have no common transport, codec, or compression.
    IncompatibleCapabilities = 2,
    /// `(PeerId, SessionId)` binding or role check failed.
    InvalidSessionBinding = 3,
    /// Listener reached its maximum concurrent session limit.
    SessionLimitReached = 4,
    /// Peer failed authorization policy.
    Unauthorized = 5,
    /// Unspecified internal listener error.
    Internal = 6,
}

impl RejectCode {
    /// Converts a raw wire byte into a [`RejectCode`].
    #[must_use]
    pub const fn try_from_u8(value: u8) -> Option<Self> {
        match value {
            1 => Some(Self::ProtocolMismatch),
            2 => Some(Self::IncompatibleCapabilities),
            3 => Some(Self::InvalidSessionBinding),
            4 => Some(Self::SessionLimitReached),
            5 => Some(Self::Unauthorized),
            6 => Some(Self::Internal),
            _ => None,
        }
    }

    /// Maps this rejection code and reason into a typed [`NexarError`].
    #[must_use]
    pub fn into_error(self, local_caps: &Capabilities, reason: String) -> NexarError {
        match self {
            Self::ProtocolMismatch => NexarError::ProtocolMismatch {
                local_min: local_caps.protocol_min,
                local_max: local_caps.protocol_max,
                peer_min: 0,
                peer_max: 0,
            },
            Self::IncompatibleCapabilities => NexarError::InvalidCapabilities(reason),
            Self::InvalidSessionBinding => NexarError::IdentityMismatch(reason),
            Self::SessionLimitReached => NexarError::ResourceLimitExceeded {
                limit: "sessions",
                max: 0,
                actual: 0,
            },
            Self::Unauthorized => NexarError::AuthFailed(reason),
            Self::Internal => {
                NexarError::transport(format!("session handshake rejected: {reason}"))
            }
        }
    }
}

/// Dialer-initiated hello frame sent on stream 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionHello {
    /// Logical session identifier bound to this connection.
    pub session_id: SessionId,
    /// Traffic class served by this connection.
    pub traffic_class: TrafficClass,
    /// Connection role within the session.
    pub role: SessionConnRole,
    /// Dialer's advertised capabilities.
    pub capabilities: Capabilities,
    /// Optional opaque extension bytes.
    pub extension: Bytes,
}

/// Listener acceptance frame sent on stream 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionAccept {
    /// Accepted session identifier.
    pub session_id: SessionId,
    /// Accepted traffic class.
    pub traffic_class: TrafficClass,
    /// Listener's advertised capabilities.
    pub capabilities: Capabilities,
}

/// Listener rejection frame sent on stream 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionReject {
    /// Machine-readable rejection code.
    pub code: RejectCode,
    /// Human-readable rejection reason.
    pub reason: String,
}

/// Result returned when a stream-0 handshake succeeds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandshakeOutcome {
    /// Agreed session identifier.
    pub session_id: SessionId,
    /// Agreed traffic class for this connection.
    pub traffic_class: TrafficClass,
    /// Connection role announced by the dialer.
    pub role: SessionConnRole,
    /// Capabilities advertised by the remote peer.
    pub peer_caps: Capabilities,
    /// Effective negotiated capabilities.
    pub negotiated: NegotiatedCapabilities,
}

/// Listener handle holding an accepted stream-0 [`SessionHello`] until accepted or rejected.
pub struct HandshakeResponder {
    send: Box<dyn SendStream>,
    hello: SessionHello,
    deadline: Instant,
    timeout_ms: u64,
}

impl HandshakeResponder {
    /// Returns the decoded [`SessionHello`] sent by the dialer.
    #[must_use]
    pub const fn hello(&self) -> &SessionHello {
        &self.hello
    }

    /// Negotiates capabilities and sends [`SessionAccept`], or sends [`SessionReject`] on mismatch.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError`] on invalid local capabilities, mismatch, timeout, or I/O error.
    pub async fn accept(mut self, local_caps: &Capabilities) -> Result<HandshakeOutcome> {
        local_caps.validate()?;
        let negotiated = match local_caps.negotiate(&self.hello.capabilities) {
            Ok(neg) => neg,
            Err(err) => {
                let code = match &err {
                    NexarError::ProtocolMismatch { .. } => RejectCode::ProtocolMismatch,
                    _ => RejectCode::IncompatibleCapabilities,
                };
                let reason = truncate_utf8(&err.to_string(), MAX_HANDSHAKE_BYTES.saturating_sub(3));
                if let Ok(frame) = encode_reject(&SessionReject { code, reason }) {
                    let _ = tokio::time::timeout_at(self.deadline, async {
                        self.send.write_chunk(frame).await?;
                        self.send.finish().await
                    })
                    .await;
                }
                return Err(err);
            }
        };

        let accept_frame = encode_accept(&SessionAccept {
            session_id: self.hello.session_id,
            traffic_class: self.hello.traffic_class,
            capabilities: *local_caps,
        })?;
        run_with_deadline(self.deadline, self.timeout_ms, async {
            self.send.write_chunk(accept_frame).await?;
            self.send.finish().await
        })
        .await?;

        Ok(HandshakeOutcome {
            session_id: self.hello.session_id,
            traffic_class: self.hello.traffic_class,
            role: self.hello.role,
            peer_caps: self.hello.capabilities,
            negotiated,
        })
    }

    /// Sends [`SessionReject`] and finishes stream 0 cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError`] on timeout or stream write error.
    pub async fn reject(mut self, code: RejectCode, reason: impl Into<String>) -> Result<()> {
        let truncated = truncate_utf8(&reason.into(), MAX_HANDSHAKE_BYTES.saturating_sub(3));
        let frame = encode_reject(&SessionReject {
            code,
            reason: truncated,
        })?;
        run_with_deadline(self.deadline, self.timeout_ms, async {
            self.send.write_chunk(frame).await?;
            self.send.finish().await
        })
        .await
    }
}

/// Runs the dialer side of the stream-0 session handshake with an empty extension.
///
/// # Errors
///
/// Returns [`NexarError`] on invalid capabilities, timeout, rejection, or transport error.
pub async fn handshake_dialer(
    conn: &dyn Connection,
    session_id: SessionId,
    traffic_class: TrafficClass,
    role: SessionConnRole,
    local_caps: &Capabilities,
    timeout: Duration,
) -> Result<HandshakeOutcome> {
    handshake_dialer_with_ext(
        conn,
        session_id,
        traffic_class,
        role,
        local_caps,
        Bytes::new(),
        timeout,
    )
    .await
}

/// Runs the dialer side of the stream-0 session handshake with an opaque extension payload.
///
/// # Errors
///
/// Returns [`NexarError`] on invalid capabilities, oversized frame, timeout, rejection, or transport error.
pub async fn handshake_dialer_with_ext(
    conn: &dyn Connection,
    session_id: SessionId,
    traffic_class: TrafficClass,
    role: SessionConnRole,
    local_caps: &Capabilities,
    extension: Bytes,
    timeout: Duration,
) -> Result<HandshakeOutcome> {
    local_caps.validate()?;
    let hello_frame = encode_hello(&SessionHello {
        session_id,
        traffic_class,
        role,
        capabilities: *local_caps,
        extension,
    })?;
    let (deadline, timeout_ms) = deadline_for(timeout);

    let (kind, payload) = run_with_deadline(deadline, timeout_ms, async {
        let stream = conn.open_bi(Priority::CRITICAL).await?;
        let (mut send, mut recv) = stream.split();
        send.write_chunk(hello_frame).await?;
        send.finish().await?;
        let frame = read_frame(recv.as_mut()).await?;
        drain_eof(recv.as_mut()).await?;
        Ok(frame)
    })
    .await?;

    match kind {
        FRAME_ACCEPT => {
            let accept = decode_accept(&payload)?;
            if accept.session_id != session_id {
                return Err(NexarError::IdentityMismatch(format!(
                    "handshake accept session_id {} does not match dialed {}",
                    accept.session_id, session_id
                )));
            }
            if accept.traffic_class != traffic_class {
                return Err(NexarError::InvalidCapabilities(format!(
                    "handshake accept traffic_class {:?} does not match dialed {:?}",
                    accept.traffic_class, traffic_class
                )));
            }
            let negotiated = local_caps.negotiate(&accept.capabilities)?;
            Ok(HandshakeOutcome {
                session_id,
                traffic_class,
                role,
                peer_caps: accept.capabilities,
                negotiated,
            })
        }
        FRAME_REJECT => {
            let reject = decode_reject(&payload)?;
            Err(reject.code.into_error(local_caps, reject.reason))
        }
        other => Err(NexarError::DecodeFailed(format!(
            "unexpected handshake response frame kind {other}"
        ))),
    }
}

/// Accepts stream 0, reads [`SessionHello`], and drains dialer FIN before returning a responder.
///
/// # Errors
///
/// Returns [`NexarError`] on timeout, oversized frame, malformed hello, or transport error.
pub async fn accept_handshake(
    conn: &dyn Connection,
    timeout: Duration,
) -> Result<HandshakeResponder> {
    let (deadline, timeout_ms) = deadline_for(timeout);
    let (send, hello) = run_with_deadline(deadline, timeout_ms, async {
        let stream = conn.accept_bi().await?;
        let (send, mut recv) = stream.split();
        let (kind, payload) = read_frame(recv.as_mut()).await?;
        drain_eof(recv.as_mut()).await?;
        if kind != FRAME_HELLO {
            return Err(NexarError::DecodeFailed(format!(
                "expected SessionHello frame kind {FRAME_HELLO}, got {kind}"
            )));
        }
        Ok((send, decode_hello(&payload)?))
    })
    .await?;

    Ok(HandshakeResponder {
        send,
        hello,
        deadline,
        timeout_ms,
    })
}

/// Runs the listener side of the stream-0 session handshake without extra binding validation.
///
/// # Errors
///
/// Returns [`NexarError`] on timeout, malformed frame, capability mismatch, or transport error.
pub async fn handshake_listener(
    conn: &dyn Connection,
    local_caps: &Capabilities,
    timeout: Duration,
) -> Result<HandshakeOutcome> {
    accept_handshake(conn, timeout)
        .await?
        .accept(local_caps)
        .await
}

/// Runs the listener handshake and invokes `validate` before sending accept or reject.
///
/// # Errors
///
/// Returns [`NexarError`] on timeout, validation rejection, capability mismatch, or transport error.
pub async fn handshake_listener_with_validator<F>(
    conn: &dyn Connection,
    local_caps: &Capabilities,
    timeout: Duration,
    validate: F,
) -> Result<HandshakeOutcome>
where
    F: FnOnce(&SessionHello) -> std::result::Result<(), (RejectCode, String)>,
{
    let responder = accept_handshake(conn, timeout).await?;
    if let Err((code, reason)) = validate(responder.hello()) {
        let _ = responder.reject(code, reason.clone()).await;
        return Err(code.into_error(local_caps, reason));
    }
    responder.accept(local_caps).await
}

fn deadline_for(timeout: Duration) -> (Instant, u64) {
    let effective = timeout.min(MAX_SAFE_TIMEOUT);
    let now = Instant::now();
    let deadline = now
        .checked_add(effective)
        .unwrap_or_else(|| now + Duration::from_secs(60));
    let timeout_ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
    (deadline, timeout_ms)
}

async fn run_with_deadline<T>(
    deadline: Instant,
    timeout_ms: u64,
    fut: impl std::future::Future<Output = Result<T>>,
) -> Result<T> {
    tokio::time::timeout_at(deadline, fut)
        .await
        .map_err(|_| NexarError::Timeout {
            stage: HANDSHAKE_STAGE,
            timeout_ms,
        })?
}

async fn drain_eof(recv: &mut dyn RecvStream) -> Result<()> {
    match recv.read_chunk(1).await? {
        None => Ok(()),
        Some(_) => Err(NexarError::DecodeFailed(
            "unexpected trailing bytes on handshake stream".into(),
        )),
    }
}

#[cfg(test)]
#[path = "handshake_tests.rs"]
mod tests;
