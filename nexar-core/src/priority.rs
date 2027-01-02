//! RFC 9218 stream priority and traffic class definitions.

use std::cmp::Ordering;

use crate::error::{NexarError, Result};

/// Maximum valid urgency level defined by RFC 9218 (`0` highest, `7` lowest).
pub const MAX_URGENCY: u8 = 7;

/// Stream scheduling priority modeled after RFC 9218 (`urgency` in `0..=7`).
///
/// Lower urgency values represent higher priority and sort first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Priority {
    urgency: u8,
    incremental: bool,
}

impl Priority {
    /// Highest urgency, non-incremental (e.g. fatal control or heartbeat).
    pub const CRITICAL: Self = Self {
        urgency: 0,
        incremental: false,
    };

    /// High urgency, non-incremental control plane traffic.
    pub const CONTROL: Self = Self {
        urgency: 1,
        incremental: false,
    };

    /// Interactive RPC or low-latency message traffic.
    pub const INTERACTIVE: Self = Self {
        urgency: 2,
        incremental: true,
    };

    /// Default priority for general data traffic.
    pub const NORMAL: Self = Self {
        urgency: 3,
        incremental: true,
    };

    /// Bulk transfer traffic such as checkpoints or large tensors.
    pub const BULK: Self = Self {
        urgency: 5,
        incremental: true,
    };

    /// Lowest urgency background telemetry or archival traffic.
    pub const BACKGROUND: Self = Self {
        urgency: 7,
        incremental: true,
    };

    /// Constructs a validated [`Priority`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `urgency > MAX_URGENCY`.
    pub fn new(urgency: u8, incremental: bool) -> Result<Self> {
        if urgency > MAX_URGENCY {
            return Err(NexarError::InvalidConfig(format!(
                "priority urgency {urgency} exceeds max {MAX_URGENCY}; use 0..={MAX_URGENCY}"
            )));
        }
        Ok(Self {
            urgency,
            incremental,
        })
    }

    /// Returns the RFC 9218 urgency value (`0` highest, `7` lowest).
    #[must_use]
    pub const fn urgency(self) -> u8 {
        self.urgency
    }

    /// Returns whether the stream can be interleaved incrementally.
    #[must_use]
    pub const fn incremental(self) -> bool {
        self.incremental
    }

    /// Maps urgency `0..=7` to Quinn priority `7..=0` (higher = more urgent).
    #[must_use]
    pub const fn to_quinn_priority(self) -> i32 {
        MAX_URGENCY.saturating_sub(self.urgency) as i32
    }

    /// Computes an exponential scheduler weight (`128 >> urgency`, minimum `1`).
    #[must_use]
    pub const fn scheduler_weight(self) -> u16 {
        let shift = if self.urgency > MAX_URGENCY {
            MAX_URGENCY
        } else {
            self.urgency
        };
        128u16 >> shift
    }
}

impl Default for Priority {
    fn default() -> Self {
        Self::NORMAL
    }
}

impl PartialOrd for Priority {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Priority {
    fn cmp(&self, other: &Self) -> Ordering {
        self.urgency
            .cmp(&other.urgency)
            .then_with(|| self.incremental.cmp(&other.incremental))
    }
}

/// Coarse traffic class used for isolation, defaults, and per-class metrics.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum TrafficClass {
    /// Control plane messages (heartbeats, membership, flow control).
    Control = 0,
    /// Latency-sensitive application data.
    #[default]
    Data = 1,
    /// High-throughput bulk transfers.
    Bulk = 2,
    /// Metrics, logs, and background telemetry.
    Telemetry = 3,
}

impl TrafficClass {
    /// Total number of distinct [`TrafficClass`] variants.
    pub const COUNT: usize = 4;

    /// Converts a raw wire byte into a [`TrafficClass`].
    #[must_use]
    pub const fn try_from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Control),
            1 => Some(Self::Data),
            2 => Some(Self::Bulk),
            3 => Some(Self::Telemetry),
            _ => None,
        }
    }

    /// Returns the default [`Priority`] assigned to this traffic class.
    #[must_use]
    pub const fn default_priority(self) -> Priority {
        match self {
            Self::Control => Priority::CONTROL,
            Self::Data => Priority::NORMAL,
            Self::Bulk => Priority::BULK,
            Self::Telemetry => Priority::BACKGROUND,
        }
    }

    /// Returns the zero-based array index in `0..Self::COUNT`.
    #[must_use]
    pub const fn as_index(self) -> usize {
        self as usize
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn priority_validation_and_mapping() {
        assert!(Priority::new(0, false).is_ok());
        assert!(Priority::new(7, true).is_ok());
        assert!(Priority::new(8, false).is_err());

        assert_eq!(Priority::CRITICAL.to_quinn_priority(), 7);
        assert_eq!(Priority::BACKGROUND.to_quinn_priority(), 0);
        assert_eq!(Priority::CRITICAL.scheduler_weight(), 128);
        assert_eq!(Priority::CONTROL.scheduler_weight(), 64);
        assert_eq!(Priority::BACKGROUND.scheduler_weight(), 1);
    }

    #[test]
    fn priority_ordering_puts_lower_urgency_first() {
        let mut list = [
            Priority::BACKGROUND,
            Priority::NORMAL,
            Priority::CRITICAL,
            Priority::BULK,
            Priority::CONTROL,
            Priority::INTERACTIVE,
        ];
        list.sort();
        assert_eq!(
            list,
            [
                Priority::CRITICAL,
                Priority::CONTROL,
                Priority::INTERACTIVE,
                Priority::NORMAL,
                Priority::BULK,
                Priority::BACKGROUND,
            ]
        );

        let non_inc = Priority::new(3, false).unwrap();
        let inc = Priority::new(3, true).unwrap();
        assert!(non_inc < inc);
    }

    #[test]
    fn traffic_class_conversions_and_indices() {
        for (raw, expected) in [
            (0, TrafficClass::Control),
            (1, TrafficClass::Data),
            (2, TrafficClass::Bulk),
            (3, TrafficClass::Telemetry),
        ] {
            let parsed = TrafficClass::try_from_u8(raw).unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(parsed.as_index(), usize::from(raw));
        }
        assert!(TrafficClass::try_from_u8(4).is_none());
        assert_eq!(TrafficClass::Control.default_priority(), Priority::CONTROL);
        assert_eq!(TrafficClass::Data.default_priority(), Priority::NORMAL);
        assert_eq!(TrafficClass::Bulk.default_priority(), Priority::BULK);
        assert_eq!(
            TrafficClass::Telemetry.default_priority(),
            Priority::BACKGROUND
        );
    }
}
