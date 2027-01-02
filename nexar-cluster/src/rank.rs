//! Logical cluster rank identifier isolated to `nexar-cluster`.

use std::fmt;

use nexar_core::{NexarError, Result};

/// Zero-based logical rank of a member inside a cluster communicator.
///
/// Ranks are scoped to `nexar-cluster` communicators and do not leak into lower
/// transport or session layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Rank(pub u32);

impl Rank {
    /// Coordinator rank (`0`) within a communicator.
    pub const ROOT: Self = Self(0);

    /// Wraps a raw 32-bit rank value without bounds checking.
    #[must_use]
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    /// Returns the raw 32-bit rank value.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Returns `true` when this rank equals [`Rank::ROOT`].
    #[must_use]
    pub const fn is_root(self) -> bool {
        self.0 == 0
    }

    /// Constructs a [`Rank`] after checking `0 < world_size` and `value < world_size`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] when `world_size == 0` or `value >= world_size`.
    pub fn checked_new(value: u32, world_size: u32) -> Result<Self> {
        if world_size == 0 {
            return Err(NexarError::InvalidConfig(
                "world_size must be greater than zero".into(),
            ));
        }
        if value >= world_size {
            return Err(NexarError::InvalidConfig(format!(
                "rank {value} is out of bounds for world_size {world_size}"
            )));
        }
        Ok(Self(value))
    }

    /// Converts this rank to `usize` without truncating on narrower targets.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] when `self.0` does not fit in `usize`.
    pub fn as_usize(self) -> Result<usize> {
        usize::try_from(self.0).map_err(|_| {
            NexarError::InvalidConfig(format!("rank {} does not fit in usize", self.0))
        })
    }
}

impl fmt::Display for Rank {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn root_and_basic_accessors() {
        assert_eq!(Rank::ROOT, Rank::new(0));
        assert!(Rank::ROOT.is_root());
        assert!(!Rank::new(1).is_root());
        assert_eq!(Rank::new(7).get(), 7);
        assert_eq!(Rank::new(7).to_string(), "7");
        assert_eq!(Rank::new(7).as_usize().unwrap(), 7);
    }

    #[test]
    fn checked_new_validates_world_size_bounds() {
        assert_eq!(Rank::checked_new(0, 1).unwrap(), Rank::ROOT);
        assert_eq!(Rank::checked_new(3, 4).unwrap(), Rank(3));
        assert!(matches!(
            Rank::checked_new(0, 0),
            Err(NexarError::InvalidConfig(_))
        ));
        assert!(matches!(
            Rank::checked_new(4, 4),
            Err(NexarError::InvalidConfig(_))
        ));
        assert!(matches!(
            Rank::checked_new(99, 4),
            Err(NexarError::InvalidConfig(_))
        ));
    }

    #[test]
    fn ordering_and_equality() {
        assert!(Rank(0) < Rank(1));
        assert!(Rank(1) < Rank(42));
        assert_eq!(Rank(5), Rank::new(5));
    }
}
