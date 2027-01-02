//! Deterministic pseudo-random number generator for repeatable simulations.

/// Deterministic `Xoshiro256StarStar` PRNG seeded via `SplitMix64`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimRng {
    s0: u64,
    s1: u64,
    s2: u64,
    s3: u64,
}

impl SimRng {
    /// Creates a new generator seeded deterministically from `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        let mut sm = seed;
        let s0 = splitmix64(&mut sm);
        let s1 = splitmix64(&mut sm);
        let s2 = splitmix64(&mut sm);
        let s3 = splitmix64(&mut sm);
        Self { s0, s1, s2, s3 }
    }

    /// Generates the next uniform 64-bit integer.
    #[must_use]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s1.wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s1 << 17;

        self.s2 ^= self.s0;
        self.s3 ^= self.s1;
        self.s1 ^= self.s2;
        self.s0 ^= self.s3;

        self.s2 ^= t;
        self.s3 = self.s3.rotate_left(45);

        result
    }

    /// Generates a uniform floating-point number in `[0.0, 1.0)`.
    #[must_use]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Returns `true` with probability `prob`.
    ///
    /// Values `<= 0.0` or `NaN` always return `false`. Values `>= 1.0` always return `true`.
    #[must_use]
    pub fn chance(&mut self, prob: f64) -> bool {
        if prob.is_nan() || prob <= 0.0 {
            return false;
        }
        if prob >= 1.0 {
            return true;
        }
        self.next_f64() < prob
    }

    /// Generates a uniform integer in `[min, max)` without modulo bias.
    ///
    /// Returns `min` when `max <= min`.
    #[must_use]
    pub fn range_u64(&mut self, min: u64, max: u64) -> u64 {
        if max <= min {
            return min;
        }
        let span = max - min;
        let threshold = span.wrapping_neg() % span;
        loop {
            let value = self.next_u64();
            if value >= threshold {
                return min.wrapping_add(value % span);
            }
        }
    }
}

const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_produces_identical_sequence() {
        let mut a = SimRng::new(0xdead_beef_cafe_babe);
        let mut b = SimRng::new(0xdead_beef_cafe_babe);
        for _ in 0..64 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn different_seeds_diverge() {
        let mut a = SimRng::new(1);
        let mut b = SimRng::new(2);
        assert_ne!(a.next_u64(), b.next_u64());
    }

    #[test]
    fn next_f64_stays_in_unit_interval() {
        let mut rng = SimRng::new(42);
        for _ in 0..1000 {
            let v = rng.next_f64();
            assert!((0.0..1.0).contains(&v));
        }
    }

    #[test]
    fn chance_handles_bounds_and_nan() {
        let mut rng = SimRng::new(7);
        assert!(!rng.chance(0.0));
        assert!(!rng.chance(-0.5));
        assert!(!rng.chance(f64::NAN));
        assert!(rng.chance(1.0));
        assert!(rng.chance(1.5));
    }

    #[test]
    fn range_u64_respects_bounds() {
        let mut rng = SimRng::new(99);
        assert_eq!(rng.range_u64(5, 5), 5);
        assert_eq!(rng.range_u64(10, 3), 10);
        for _ in 0..500 {
            let v = rng.range_u64(10, 25);
            assert!((10..25).contains(&v));
        }
    }
}
