//! Element data types, reduction operators, typed `Element` trait, and IEEE-754 half conversions.

use nexar_core::{NexarError, Result};

/// Supported scalar element types for collective reductions and raw-pointer APIs.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataType {
    /// 32-bit IEEE-754 floating point.
    F32 = 1,
    /// 64-bit IEEE-754 floating point.
    F64 = 2,
    /// 32-bit signed two's complement integer.
    I32 = 3,
    /// 64-bit signed two's complement integer.
    I64 = 4,
    /// 32-bit unsigned integer.
    U32 = 5,
    /// 64-bit unsigned integer.
    U64 = 6,
    /// 16-bit IEEE-754 half-precision floating point.
    F16 = 7,
    /// 16-bit brain floating point (1 sign, 8 exponent, 7 mantissa).
    BF16 = 8,
}

impl DataType {
    /// Returns the byte width of one element.
    #[must_use]
    pub const fn size_in_bytes(self) -> usize {
        match self {
            Self::F16 | Self::BF16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }

    /// Returns `true` for floating-point data types.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64 | Self::F16 | Self::BF16)
    }

    /// Returns `true` for signed integer data types.
    #[must_use]
    pub const fn is_signed_int(self) -> bool {
        matches!(self, Self::I32 | Self::I64)
    }

    /// Parses a wire byte into a [`DataType`].
    #[must_use]
    pub const fn try_from_u8(value: u8) -> Option<Self> {
        match value {
            1 => Some(Self::F32),
            2 => Some(Self::F64),
            3 => Some(Self::I32),
            4 => Some(Self::I64),
            5 => Some(Self::U32),
            6 => Some(Self::U64),
            7 => Some(Self::F16),
            8 => Some(Self::BF16),
            _ => None,
        }
    }
}

/// Element-wise reduction operator for collective operations.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    /// Element-wise sum.
    Sum = 1,
    /// Element-wise product.
    Prod = 2,
    /// Element-wise minimum.
    Min = 3,
    /// Element-wise maximum.
    Max = 4,
    /// Element-wise arithmetic mean (sums across ranks, divides once by count).
    Avg = 5,
}

impl ReduceOp {
    /// Returns the associative combining operator used prior to final scaling for [`Self::Avg`].
    #[must_use]
    pub const fn combine_op(self) -> Self {
        match self {
            Self::Avg => Self::Sum,
            other => other,
        }
    }

    /// Parses a wire byte into a [`ReduceOp`].
    #[must_use]
    pub const fn try_from_u8(value: u8) -> Option<Self> {
        match value {
            1 => Some(Self::Sum),
            2 => Some(Self::Prod),
            3 => Some(Self::Min),
            4 => Some(Self::Max),
            5 => Some(Self::Avg),
            _ => None,
        }
    }

    /// Returns the little-endian identity element bytes for `dtype` under this operator.
    #[must_use]
    pub fn identity_bytes(self, dtype: DataType) -> Vec<u8> {
        match (dtype, self.combine_op()) {
            (DataType::F32, Self::Sum) => 0.0_f32.to_le_bytes().to_vec(),
            (DataType::F32, Self::Prod) => 1.0_f32.to_le_bytes().to_vec(),
            (DataType::F32, Self::Min) => f32::INFINITY.to_le_bytes().to_vec(),
            (DataType::F32, Self::Max) => f32::NEG_INFINITY.to_le_bytes().to_vec(),

            (DataType::F64, Self::Sum) => 0.0_f64.to_le_bytes().to_vec(),
            (DataType::F64, Self::Prod) => 1.0_f64.to_le_bytes().to_vec(),
            (DataType::F64, Self::Min) => f64::INFINITY.to_le_bytes().to_vec(),
            (DataType::F64, Self::Max) => f64::NEG_INFINITY.to_le_bytes().to_vec(),

            (DataType::I32, Self::Sum) => 0_i32.to_le_bytes().to_vec(),
            (DataType::I32, Self::Prod) => 1_i32.to_le_bytes().to_vec(),
            (DataType::I32, Self::Min) => i32::MAX.to_le_bytes().to_vec(),
            (DataType::I32, Self::Max) => i32::MIN.to_le_bytes().to_vec(),

            (DataType::I64, Self::Sum) => 0_i64.to_le_bytes().to_vec(),
            (DataType::I64, Self::Prod) => 1_i64.to_le_bytes().to_vec(),
            (DataType::I64, Self::Min) => i64::MAX.to_le_bytes().to_vec(),
            (DataType::I64, Self::Max) => i64::MIN.to_le_bytes().to_vec(),

            (DataType::U32, Self::Sum) => 0_u32.to_le_bytes().to_vec(),
            (DataType::U32, Self::Prod) => 1_u32.to_le_bytes().to_vec(),
            (DataType::U32, Self::Min) => u32::MAX.to_le_bytes().to_vec(),
            (DataType::U32, Self::Max) => u32::MIN.to_le_bytes().to_vec(),

            (DataType::U64, Self::Sum) => 0_u64.to_le_bytes().to_vec(),
            (DataType::U64, Self::Prod) => 1_u64.to_le_bytes().to_vec(),
            (DataType::U64, Self::Min) => u64::MAX.to_le_bytes().to_vec(),
            (DataType::U64, Self::Max) => u64::MIN.to_le_bytes().to_vec(),

            (DataType::F16, Self::Sum) => f32_to_f16(0.0).to_le_bytes().to_vec(),
            (DataType::F16, Self::Prod) => f32_to_f16(1.0).to_le_bytes().to_vec(),
            (DataType::F16, Self::Min) => f32_to_f16(f32::INFINITY).to_le_bytes().to_vec(),
            (DataType::F16, Self::Max) => f32_to_f16(f32::NEG_INFINITY).to_le_bytes().to_vec(),

            (DataType::BF16, Self::Sum) => f32_to_bf16(0.0).to_le_bytes().to_vec(),
            (DataType::BF16, Self::Prod) => f32_to_bf16(1.0).to_le_bytes().to_vec(),
            (DataType::BF16, Self::Min) => f32_to_bf16(f32::INFINITY).to_le_bytes().to_vec(),
            (DataType::BF16, Self::Max) => f32_to_bf16(f32::NEG_INFINITY).to_le_bytes().to_vec(),

            (_, Self::Avg) => unreachable_avg_fallback(dtype),
        }
    }
}

fn unreachable_avg_fallback(dtype: DataType) -> Vec<u8> {
    vec![0u8; dtype.size_in_bytes()]
}

/// Converts a brain floating-point `bf16` bit pattern to `f32`.
#[inline]
#[must_use]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Converts an `f32` to `bf16` bits using round-to-nearest-even.
#[inline]
#[must_use]
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let exp = bits & 0x7F80_0000;
    let mant = bits & 0x007F_FFFF;
    if exp == 0x7F80_0000 && mant != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let bias = 0x7FFF_u32.wrapping_add((bits >> 16) & 1);
    (bits.wrapping_add(bias) >> 16) as u16
}

/// Converts an IEEE-754 `f16` bit pattern to `f32`.
#[inline]
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e: i32 = 113; // 127 - 14
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        let exp_bits = u32::try_from(e).unwrap_or(0) << 23;
        return f32::from_bits(sign | exp_bits | (f << 13));
    }
    if exp == 31 {
        if frac == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (frac << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

/// Converts an `f32` to IEEE-754 `f16` bits using round-to-nearest-even.
#[inline]
#[must_use]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp_raw = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp_raw == 255 {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 13) as u16);
    }

    let exp = exp_raw - 112; // exp_raw - 127 + 15
    if exp >= 31 {
        return sign | 0x7C00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let sig = mant | 0x0080_0000;
        let shift = u32::try_from(14 - exp).unwrap_or(24);
        let rem_mask = (1u32 << shift) - 1;
        let half = 1u32 << (shift - 1);
        let q = sig >> shift;
        let rem = sig & rem_mask;
        let rounded = if rem > half || (rem == half && (q & 1) != 0) {
            q + 1
        } else {
            q
        };
        return sign | (rounded as u16);
    }

    let exp_u32 = u32::try_from(exp).unwrap_or(0);
    let base = (exp_u32 << 10) | (mant >> 13);
    let rem = mant & 0x1FFF;
    let rounded = if rem > 0x1000 || (rem == 0x1000 && (base & 1) != 0) {
        base + 1
    } else {
        base
    };
    if rounded >= 0x7C00 {
        sign | 0x7C00
    } else {
        sign | (rounded as u16)
    }
}

/// Safe typed scalar element supported by collective slice APIs.
pub trait Element: Copy + Default + Send + Sync + 'static {
    /// Corresponding wire [`DataType`] tag.
    const DATA_TYPE: DataType;

    /// Encodes a slice of elements into little-endian bytes.
    fn encode_slice(src: &[Self]) -> Vec<u8>;

    /// Decodes little-endian bytes into `dst`, checking exact length match.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::DecodeFailed`] if `src.len()` does not match `dst.len() * size`.
    fn decode_slice_into(src: &[u8], dst: &mut [Self]) -> Result<()>;
}

macro_rules! impl_element {
    ($ty:ty, $dtype:expr, $size:expr) => {
        impl Element for $ty {
            const DATA_TYPE: DataType = $dtype;

            fn encode_slice(src: &[Self]) -> Vec<u8> {
                let mut out = Vec::with_capacity(src.len().saturating_mul($size));
                for item in src {
                    out.extend_from_slice(&item.to_le_bytes());
                }
                out
            }

            fn decode_slice_into(src: &[u8], dst: &mut [Self]) -> Result<()> {
                let expected = dst.len().checked_mul($size).ok_or_else(|| {
                    NexarError::InvalidConfig("element buffer byte length overflow".into())
                })?;
                if src.len() != expected {
                    return Err(NexarError::DecodeFailed(format!(
                        "decoded byte length {} does not match expected {expected}",
                        src.len()
                    )));
                }
                for (slot, &arr) in dst.iter_mut().zip(src.as_chunks::<$size>().0) {
                    *slot = Self::from_le_bytes(arr);
                }
                Ok(())
            }
        }
    };
}

impl_element!(f32, DataType::F32, 4);
impl_element!(f64, DataType::F64, 8);
impl_element!(i32, DataType::I32, 4);
impl_element!(i64, DataType::I64, 8);
impl_element!(u32, DataType::U32, 4);
impl_element!(u64, DataType::U64, 8);

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_special_and_subnormals() {
        for v in [
            0.0_f32,
            1.0,
            -1.0,
            2.5,
            65504.0,
            -65504.0,
            2.0_f32.powi(-14),
        ] {
            let bits = f32_to_f16(v);
            assert_eq!(f16_to_f32(bits), v);
        }
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert!(f16_to_f32(0x8000).is_sign_negative());
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        // Smallest positive subnormal: 2^-24.
        let min_sub = 2.0_f32.powi(-24);
        assert_eq!(f32_to_f16(min_sub), 0x0001);
        assert_eq!(f16_to_f32(0x0001), min_sub);
        // Tie-to-even: 2^-25 rounds to 0, 3 * 2^-25 rounds to 2.
        assert_eq!(f32_to_f16(2.0_f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16(3.0 * 2.0_f32.powi(-25)), 0x0002);
        // Overflow rounds to infinity.
        assert_eq!(f32_to_f16(100_000.0), 0x7C00);
    }

    #[test]
    fn bf16_roundtrip_special() {
        for v in [0.0_f32, 1.0, -3.5, 1e10, -1e-20] {
            let bits = f32_to_bf16(v);
            let back = bf16_to_f32(bits);
            assert!((back - v).abs() <= v.abs() * 0.01);
        }
        assert_eq!(f32_to_bf16(-0.0), 0x8000);
        assert_eq!(f32_to_bf16(f32::INFINITY), 0x7F80);
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    }
}
