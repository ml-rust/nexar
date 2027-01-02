//! Transport kinds, congestion control policies, and tuning profiles.

use std::time::Duration;

use crate::error::{NexarError, Result};

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;
const GIB: u64 = 1024 * MIB;

/// Transport backend kind advertised during capability negotiation.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransportKind {
    /// QUIC over UDP with TLS 1.3.
    Quic = 0,
    /// Framed TCP with TLS 1.3.
    TcpTls = 1,
    /// HTTP/2 tunnel fallback over TCP/TLS.
    Http2Tunnel = 2,
    /// Local IPC transport (Unix domain socket or named pipe).
    Ipc = 3,
    /// Deterministic in-memory simulation transport.
    Sim = 4,
}

impl TransportKind {
    /// Returns the bitmask flag corresponding to this transport kind (`1 << self`).
    #[must_use]
    pub const fn bit(self) -> u32 {
        1u32 << (self as u8)
    }

    /// Converts a raw wire byte into a [`TransportKind`].
    #[must_use]
    pub const fn try_from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Quic),
            1 => Some(Self::TcpTls),
            2 => Some(Self::Http2Tunnel),
            3 => Some(Self::Ipc),
            4 => Some(Self::Sim),
            _ => None,
        }
    }
}

/// Congestion control algorithm requested for packetized transports.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CongestionControl {
    /// Bottleneck Bandwidth and Round-trip propagation time (BBR).
    Bbr = 0,
    /// CUBIC loss-based congestion control.
    Cubic = 1,
    /// Classic NewReno congestion control.
    NewReno = 2,
}

/// Low-level transport tuning parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransportTuning {
    /// Initial RTT estimate before path measurement completes.
    pub initial_rtt: Duration,
    /// Congestion control algorithm.
    pub congestion_control: CongestionControl,
    /// Connection-level receive flow-control window in bytes.
    pub conn_recv_window: u64,
    /// Per-stream receive flow-control window in bytes.
    pub stream_recv_window: u64,
    /// Maximum concurrent bidirectional streams.
    pub max_bi_streams: u32,
    /// Maximum concurrent unidirectional streams.
    pub max_uni_streams: u32,
    /// Number of pre-opened idle streams kept pooled per session.
    pub preopened_stream_pool: u32,
    /// Interval between keepalive probes.
    pub keepalive_interval: Duration,
    /// Maximum idle duration before closing a session.
    pub idle_timeout: Duration,
    /// Maximum permitted frame payload length in bytes.
    pub max_frame_bytes: u64,
    /// Maximum permitted in-flight received bytes across all frames.
    pub recv_inflight_bytes: u64,
}

impl TransportTuning {
    /// Checks all tuning invariants before opening a transport.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if any limit is zero or inconsistent.
    pub fn validate(&self) -> Result<()> {
        if self.initial_rtt.is_zero() {
            return Err(NexarError::InvalidConfig(
                "initial_rtt must be greater than zero".into(),
            ));
        }
        if self.conn_recv_window == 0 {
            return Err(NexarError::InvalidConfig(
                "conn_recv_window must be greater than zero".into(),
            ));
        }
        if self.stream_recv_window == 0 {
            return Err(NexarError::InvalidConfig(
                "stream_recv_window must be greater than zero".into(),
            ));
        }
        if self.stream_recv_window > self.conn_recv_window {
            return Err(NexarError::InvalidConfig(format!(
                "stream_recv_window ({}) exceeds conn_recv_window ({})",
                self.stream_recv_window, self.conn_recv_window
            )));
        }
        if self.max_bi_streams == 0 && self.max_uni_streams == 0 {
            return Err(NexarError::InvalidConfig(
                "at least one of max_bi_streams or max_uni_streams must be greater than zero"
                    .into(),
            ));
        }
        if self.preopened_stream_pool > self.max_uni_streams {
            return Err(NexarError::InvalidConfig(format!(
                "preopened_stream_pool ({}) exceeds max_uni_streams ({})",
                self.preopened_stream_pool, self.max_uni_streams
            )));
        }
        if self.idle_timeout.is_zero() {
            return Err(NexarError::InvalidConfig(
                "idle_timeout must be greater than zero".into(),
            ));
        }
        if !self.keepalive_interval.is_zero() && self.keepalive_interval >= self.idle_timeout {
            return Err(NexarError::InvalidConfig(
                "keepalive_interval must be shorter than idle_timeout".into(),
            ));
        }
        if self.max_frame_bytes == 0 {
            return Err(NexarError::InvalidConfig(
                "max_frame_bytes must be greater than zero".into(),
            ));
        }
        if self.recv_inflight_bytes == 0 {
            return Err(NexarError::InvalidConfig(
                "recv_inflight_bytes must be greater than zero".into(),
            ));
        }
        if self.recv_inflight_bytes < self.max_frame_bytes {
            return Err(NexarError::InvalidConfig(format!(
                "recv_inflight_bytes ({}) is smaller than max_frame_bytes ({})",
                self.recv_inflight_bytes, self.max_frame_bytes
            )));
        }
        Ok(())
    }
}

/// High-level transport tuning profile selected by deployment topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TransportProfile {
    /// Low-latency, high-bandwidth datacenter cluster profile.
    Datacenter,
    /// Wide-area network profile balanced for latency and throughput.
    #[default]
    Wan,
    /// Constrained edge or mobile link profile.
    Edge,
    /// Caller-supplied custom tuning parameters.
    Custom(TransportTuning),
}

impl TransportProfile {
    /// Materializes the [`TransportTuning`] for this profile.
    #[must_use]
    pub const fn tuning(&self) -> TransportTuning {
        match self {
            Self::Datacenter => TransportTuning {
                initial_rtt: Duration::from_micros(100),
                congestion_control: CongestionControl::Cubic,
                conn_recv_window: 256 * MIB,
                stream_recv_window: 64 * MIB,
                max_bi_streams: 1024,
                max_uni_streams: 1024,
                preopened_stream_pool: 8,
                keepalive_interval: Duration::from_secs(5),
                idle_timeout: Duration::from_secs(30),
                max_frame_bytes: 4 * GIB,
                recv_inflight_bytes: 4 * GIB,
            },
            Self::Wan => TransportTuning {
                initial_rtt: Duration::from_millis(50),
                congestion_control: CongestionControl::Bbr,
                conn_recv_window: 8 * MIB,
                stream_recv_window: 2 * MIB,
                max_bi_streams: 256,
                max_uni_streams: 256,
                preopened_stream_pool: 0,
                keepalive_interval: Duration::from_secs(15),
                idle_timeout: Duration::from_secs(60),
                max_frame_bytes: 16 * MIB,
                recv_inflight_bytes: 16 * MIB,
            },
            Self::Edge => TransportTuning {
                initial_rtt: Duration::from_millis(150),
                congestion_control: CongestionControl::Bbr,
                conn_recv_window: MIB,
                stream_recv_window: 256 * KIB,
                max_bi_streams: 64,
                max_uni_streams: 64,
                preopened_stream_pool: 0,
                keepalive_interval: Duration::from_secs(30),
                idle_timeout: Duration::from_secs(180),
                max_frame_bytes: 2 * MIB,
                recv_inflight_bytes: 2 * MIB,
            },
            Self::Custom(tuning) => *tuning,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn transport_kind_bit_and_try_from_u8() {
        for (raw, expected) in [
            (0, TransportKind::Quic),
            (1, TransportKind::TcpTls),
            (2, TransportKind::Http2Tunnel),
            (3, TransportKind::Ipc),
            (4, TransportKind::Sim),
        ] {
            let kind = TransportKind::try_from_u8(raw).unwrap();
            assert_eq!(kind, expected);
            assert_eq!(kind.bit(), 1u32 << raw);
        }
        assert!(TransportKind::try_from_u8(5).is_none());
    }

    #[test]
    fn built_in_profiles_validate_and_match_presets() {
        for profile in [
            TransportProfile::Datacenter,
            TransportProfile::Wan,
            TransportProfile::Edge,
        ] {
            assert!(profile.tuning().validate().is_ok());
        }

        let dc = TransportProfile::Datacenter.tuning();
        assert_eq!(dc.initial_rtt, Duration::from_micros(100));
        assert_eq!(dc.conn_recv_window, 256 * MIB);
        assert_eq!(dc.stream_recv_window, 64 * MIB);
        assert_eq!(dc.preopened_stream_pool, 8);
        assert_eq!(dc.max_frame_bytes, 4 * GIB);

        let wan = TransportProfile::Wan.tuning();
        assert_eq!(wan.initial_rtt, Duration::from_millis(50));
        assert_eq!(wan.congestion_control, CongestionControl::Bbr);
        assert_eq!(wan.max_frame_bytes, 16 * MIB);

        let edge = TransportProfile::Edge.tuning();
        assert_eq!(edge.initial_rtt, Duration::from_millis(150));
        assert_eq!(edge.stream_recv_window, 256 * KIB);
        assert_eq!(edge.recv_inflight_bytes, 2 * MIB);
    }

    #[test]
    fn tuning_validation_rejects_invalid_values() {
        let mut t = TransportProfile::Wan.tuning();
        t.stream_recv_window = t.conn_recv_window + 1;
        assert!(t.validate().is_err());

        let mut t = TransportProfile::Wan.tuning();
        t.preopened_stream_pool = t.max_uni_streams + 1;
        assert!(t.validate().is_err());

        let mut t = TransportProfile::Wan.tuning();
        t.keepalive_interval = t.idle_timeout;
        assert!(t.validate().is_err());

        let mut t = TransportProfile::Wan.tuning();
        t.max_frame_bytes = 0;
        assert!(t.validate().is_err());

        let mut t = TransportProfile::Wan.tuning();
        t.recv_inflight_bytes = t.max_frame_bytes - 1;
        assert!(t.validate().is_err());
    }
}
