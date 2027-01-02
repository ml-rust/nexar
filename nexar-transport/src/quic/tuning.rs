//! Mapping from [`TransportProfile`] tuning parameters to `quinn::TransportConfig`.

use std::sync::Arc;
use std::time::Duration;

use nexar_core::{CongestionControl, Result, TransportProfile};
use quinn::{IdleTimeout, TransportConfig, VarInt};

const DATAGRAM_BUFFER_BYTES: usize = 64 * 1024;

/// Builds a validated `quinn::TransportConfig` from a [`TransportProfile`].
///
/// Enables RFC 9221 unreliable datagrams with 64 KiB send and receive buffers.
///
/// # Errors
///
/// Returns [`nexar_core::NexarError::InvalidConfig`] if `profile.tuning().validate()` fails.
pub fn build_transport_config(profile: &TransportProfile) -> Result<Arc<TransportConfig>> {
    let tuning = profile.tuning();
    tuning.validate()?;

    let mut cfg = TransportConfig::default();
    cfg.receive_window(to_varint_clamped(tuning.conn_recv_window));
    cfg.send_window(tuning.conn_recv_window);
    cfg.stream_receive_window(to_varint_clamped(tuning.stream_recv_window));
    cfg.initial_rtt(tuning.initial_rtt);
    cfg.keep_alive_interval(
        (!tuning.keepalive_interval.is_zero()).then_some(tuning.keepalive_interval),
    );
    cfg.max_idle_timeout(Some(to_idle_timeout_clamped(tuning.idle_timeout)));
    cfg.max_concurrent_bidi_streams(to_varint_clamped(u64::from(tuning.max_bi_streams)));
    cfg.max_concurrent_uni_streams(to_varint_clamped(u64::from(tuning.max_uni_streams)));

    match tuning.congestion_control {
        CongestionControl::Bbr => {
            cfg.congestion_controller_factory(Arc::new(quinn::congestion::BbrConfig::default()));
        }
        CongestionControl::Cubic => {
            cfg.congestion_controller_factory(Arc::new(quinn::congestion::CubicConfig::default()));
        }
        CongestionControl::NewReno => {
            cfg.congestion_controller_factory(
                Arc::new(quinn::congestion::NewRenoConfig::default()),
            );
        }
    }

    cfg.datagram_receive_buffer_size(Some(DATAGRAM_BUFFER_BYTES));
    cfg.datagram_send_buffer_size(DATAGRAM_BUFFER_BYTES);

    Ok(Arc::new(cfg))
}

fn to_varint_clamped(value: u64) -> VarInt {
    VarInt::from_u64(value).unwrap_or(VarInt::MAX)
}

fn to_idle_timeout_clamped(timeout: Duration) -> IdleTimeout {
    if !timeout.is_zero() && timeout < Duration::from_millis(1) {
        return IdleTimeout::from(VarInt::from_u32(1));
    }
    IdleTimeout::try_from(timeout).unwrap_or_else(|_| IdleTimeout::from(VarInt::MAX))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use std::time::Duration;

    use nexar_core::{CongestionControl, NexarError, TransportProfile};

    use super::*;

    #[test]
    fn builds_configs_for_builtin_profiles() {
        for profile in [
            TransportProfile::Datacenter,
            TransportProfile::Wan,
            TransportProfile::Edge,
        ] {
            assert!(build_transport_config(&profile).is_ok());
        }
    }

    #[test]
    fn accepts_new_reno_and_clamps_large_varints() {
        let mut tuning = TransportProfile::Wan.tuning();
        tuning.congestion_control = CongestionControl::NewReno;
        tuning.conn_recv_window = u64::MAX;
        tuning.stream_recv_window = u64::MAX;
        tuning.idle_timeout = Duration::from_secs(u64::MAX / 2);
        tuning.keepalive_interval = Duration::ZERO;
        assert!(build_transport_config(&TransportProfile::Custom(tuning)).is_ok());
    }

    #[test]
    fn rejects_invalid_custom_profile() {
        let mut tuning = TransportProfile::Wan.tuning();
        tuning.stream_recv_window = tuning.conn_recv_window + 1;
        let err = build_transport_config(&TransportProfile::Custom(tuning)).unwrap_err();
        assert!(matches!(err, NexarError::InvalidConfig(_)));
    }

    #[test]
    fn varint_clamp_saturates_at_max() {
        assert_eq!(to_varint_clamped(42), VarInt::from_u32(42));
        assert_eq!(to_varint_clamped(u64::MAX), VarInt::MAX);
    }

    #[test]
    fn sub_millisecond_idle_timeout_clamps_to_one_ms() {
        let clamped = to_idle_timeout_clamped(Duration::from_micros(500));
        assert_eq!(format!("{clamped:?}"), "1");

        let max_clamped = to_idle_timeout_clamped(Duration::from_secs(u64::MAX / 2));
        assert_eq!(format!("{max_clamped:?}"), format!("{:?}", VarInt::MAX));

        let mut tuning = TransportProfile::Wan.tuning();
        tuning.idle_timeout = Duration::from_micros(500);
        tuning.keepalive_interval = Duration::ZERO;
        assert!(build_transport_config(&TransportProfile::Custom(tuning)).is_ok());
    }
}
