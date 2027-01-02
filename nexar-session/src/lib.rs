//! Session state, framing, and collective operation primitives for Nexar.

#![forbid(unsafe_code)]

pub mod handshake;
pub mod lane;
pub mod scheduler;
pub mod session;
mod session_forward;

pub use handshake::{
    HANDSHAKE_MAGIC, HANDSHAKE_WIRE_VERSION, HandshakeOutcome, HandshakeResponder,
    MAX_HANDSHAKE_BYTES, RejectCode, SessionAccept, SessionConnRole, SessionHello, SessionReject,
    accept_handshake, handshake_dialer, handshake_dialer_with_ext, handshake_listener,
    handshake_listener_with_validator,
};
pub use lane::{
    DEFAULT_MAX_BUFFERED_BYTES, DEFAULT_MAX_LANES, LANE_FRAME_MAGIC, LANE_FRAME_VERSION, LaneKey,
    MAX_REORDER_WINDOW, SeqFrame, SeqInbox, SeqSender,
};
pub use scheduler::{
    DEFAULT_MAX_INFLIGHT_BYTES, OutboundPermit, OutboundScheduler, SchedulerConfig,
};
pub use session::{
    DEFAULT_ACCEPT_CAPACITY, DEFAULT_HANDSHAKE_TIMEOUT, IncomingBi, IncomingDatagram, IncomingUni,
    Session, SessionConfig, SessionMode, SessionStats,
};
