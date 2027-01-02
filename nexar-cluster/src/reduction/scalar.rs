//! Pure-Rust scalar reference kernels for every `(DataType, ReduceOp)` pair.

use nexar_core::{NexarError, Result};

use crate::reduction::types::{
    DataType, ReduceOp, bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16,
};

/// Checks buffer lengths match and align to `dtype.size_in_bytes()`.
///
/// # Errors
///
/// Returns [`NexarError::InvalidConfig`] on length mismatch or unaligned byte count.
pub(crate) fn validate_reduction_buffers(dst: &[u8], src: &[u8], dtype: DataType) -> Result<usize> {
    if dst.len() != src.len() {
        return Err(NexarError::InvalidConfig(format!(
            "reduction buffer length mismatch: dst {} vs src {}",
            dst.len(),
            src.len()
        )));
    }
    let elem_size = dtype.size_in_bytes();
    if !dst.len().is_multiple_of(elem_size) {
        return Err(NexarError::InvalidConfig(format!(
            "reduction byte length {} is not a multiple of element size {elem_size}",
            dst.len()
        )));
    }
    Ok(dst.len() / elem_size)
}

/// Allocates a buffer holding `count` copies of `op`'s identity value for `dtype`.
///
/// # Errors
///
/// Returns [`NexarError::InvalidConfig`] if `count * dtype.size_in_bytes()` overflows.
pub fn identity_buffer(count: usize, dtype: DataType, op: ReduceOp) -> Result<Vec<u8>> {
    let total = count
        .checked_mul(dtype.size_in_bytes())
        .ok_or_else(|| NexarError::InvalidConfig("identity buffer byte length overflow".into()))?;
    let unit = op.identity_bytes(dtype);
    let mut out = Vec::with_capacity(total);
    for _ in 0..count {
        out.extend_from_slice(&unit);
    }
    Ok(out)
}

/// Reduces `src` into `dst` element-wise using pure-Rust scalar kernels.
///
/// For [`ReduceOp::Avg`], performs element-wise addition; callers divide once at the end
/// using [`scale_by_inv_world_size`].
///
/// # Errors
///
/// Returns [`NexarError::InvalidConfig`] on length mismatch or invalid element alignment.
pub fn reduce_bytes_scalar(
    dst: &mut [u8],
    src: &[u8],
    dtype: DataType,
    op: ReduceOp,
) -> Result<()> {
    let _ = validate_reduction_buffers(dst, src, dtype)?;
    let combine = op.combine_op();
    match dtype {
        DataType::F32 => reduce_f32_scalar(dst, src, combine),
        DataType::F64 => reduce_f64_scalar(dst, src, combine),
        DataType::I32 => reduce_i32_scalar(dst, src, combine),
        DataType::I64 => reduce_i64_scalar(dst, src, combine),
        DataType::U32 => reduce_u32_scalar(dst, src, combine),
        DataType::U64 => reduce_u64_scalar(dst, src, combine),
        DataType::F16 => reduce_f16_scalar(dst, src, combine),
        DataType::BF16 => reduce_bf16_scalar(dst, src, combine),
    }
    Ok(())
}

/// Divides every element in `buf` once by `divisor` to finalize [`ReduceOp::Avg`].
///
/// # Errors
///
/// Returns [`NexarError::InvalidConfig`] when `divisor == 0` or `buf.len()` is unaligned.
pub fn scale_by_inv_world_size(buf: &mut [u8], dtype: DataType, divisor: u32) -> Result<()> {
    if divisor == 0 {
        return Err(NexarError::InvalidConfig(
            "average divisor must be greater than zero".into(),
        ));
    }
    let elem_size = dtype.size_in_bytes();
    if !buf.len().is_multiple_of(elem_size) {
        return Err(NexarError::InvalidConfig(format!(
            "buffer byte length {} is not a multiple of element size {elem_size}",
            buf.len()
        )));
    }
    if divisor == 1 || buf.is_empty() {
        return Ok(());
    }
    match dtype {
        DataType::F32 => {
            let d = divisor as f32;
            for chunk in buf.as_chunks_mut::<4>().0 {
                *chunk = (f32::from_le_bytes(*chunk) / d).to_le_bytes();
            }
        }
        DataType::F64 => {
            let d = f64::from(divisor);
            for chunk in buf.as_chunks_mut::<8>().0 {
                *chunk = (f64::from_le_bytes(*chunk) / d).to_le_bytes();
            }
        }
        DataType::I32 => {
            let d = i64::from(divisor);
            for chunk in buf.as_chunks_mut::<4>().0 {
                *chunk = ((i64::from(i32::from_le_bytes(*chunk)) / d) as i32).to_le_bytes();
            }
        }
        DataType::I64 => {
            let d = i64::from(divisor);
            for chunk in buf.as_chunks_mut::<8>().0 {
                *chunk = (i64::from_le_bytes(*chunk) / d).to_le_bytes();
            }
        }
        DataType::U32 => {
            for chunk in buf.as_chunks_mut::<4>().0 {
                *chunk = (u32::from_le_bytes(*chunk) / divisor).to_le_bytes();
            }
        }
        DataType::U64 => {
            let d = u64::from(divisor);
            for chunk in buf.as_chunks_mut::<8>().0 {
                *chunk = (u64::from_le_bytes(*chunk) / d).to_le_bytes();
            }
        }
        DataType::F16 => {
            let d = divisor as f32;
            for chunk in buf.as_chunks_mut::<2>().0 {
                *chunk = f32_to_f16(f16_to_f32(u16::from_le_bytes(*chunk)) / d).to_le_bytes();
            }
        }
        DataType::BF16 => {
            let d = divisor as f32;
            for chunk in buf.as_chunks_mut::<2>().0 {
                *chunk = f32_to_bf16(bf16_to_f32(u16::from_le_bytes(*chunk)) / d).to_le_bytes();
            }
        }
    }
    Ok(())
}

macro_rules! impl_scalar_loop {
    ($fn_name:ident, $ty:ty, $size:expr, $sum:expr, $prod:expr, $min:expr, $max:expr) => {
        fn $fn_name(dst: &mut [u8], src: &[u8], op: ReduceOp) {
            for (d_chunk, s_chunk) in dst
                .as_chunks_mut::<$size>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<$size>().0)
            {
                let a = <$ty>::from_le_bytes(*d_chunk);
                let b = <$ty>::from_le_bytes(*s_chunk);
                let r = match op {
                    ReduceOp::Sum | ReduceOp::Avg => $sum(a, b),
                    ReduceOp::Prod => $prod(a, b),
                    ReduceOp::Min => $min(a, b),
                    ReduceOp::Max => $max(a, b),
                };
                *d_chunk = r.to_le_bytes();
            }
        }
    };
}

impl_scalar_loop!(
    reduce_f32_scalar,
    f32,
    4,
    |a: f32, b: f32| a + b,
    |a: f32, b: f32| a * b,
    |a: f32, b: f32| a.min(b),
    |a: f32, b: f32| a.max(b)
);
impl_scalar_loop!(
    reduce_f64_scalar,
    f64,
    8,
    |a: f64, b: f64| a + b,
    |a: f64, b: f64| a * b,
    |a: f64, b: f64| a.min(b),
    |a: f64, b: f64| a.max(b)
);
impl_scalar_loop!(
    reduce_i32_scalar,
    i32,
    4,
    |a: i32, b: i32| a.wrapping_add(b),
    |a: i32, b: i32| a.wrapping_mul(b),
    |a: i32, b: i32| a.min(b),
    |a: i32, b: i32| a.max(b)
);
impl_scalar_loop!(
    reduce_i64_scalar,
    i64,
    8,
    |a: i64, b: i64| a.wrapping_add(b),
    |a: i64, b: i64| a.wrapping_mul(b),
    |a: i64, b: i64| a.min(b),
    |a: i64, b: i64| a.max(b)
);
impl_scalar_loop!(
    reduce_u32_scalar,
    u32,
    4,
    |a: u32, b: u32| a.wrapping_add(b),
    |a: u32, b: u32| a.wrapping_mul(b),
    |a: u32, b: u32| a.min(b),
    |a: u32, b: u32| a.max(b)
);
impl_scalar_loop!(
    reduce_u64_scalar,
    u64,
    8,
    |a: u64, b: u64| a.wrapping_add(b),
    |a: u64, b: u64| a.wrapping_mul(b),
    |a: u64, b: u64| a.min(b),
    |a: u64, b: u64| a.max(b)
);

fn reduce_f16_scalar(dst: &mut [u8], src: &[u8], op: ReduceOp) {
    for (d_chunk, s_chunk) in dst
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(src.as_chunks::<2>().0)
    {
        let a = f16_to_f32(u16::from_le_bytes(*d_chunk));
        let b = f16_to_f32(u16::from_le_bytes(*s_chunk));
        let r = match op {
            ReduceOp::Sum | ReduceOp::Avg => a + b,
            ReduceOp::Prod => a * b,
            ReduceOp::Min => a.min(b),
            ReduceOp::Max => a.max(b),
        };
        *d_chunk = f32_to_f16(r).to_le_bytes();
    }
}

fn reduce_bf16_scalar(dst: &mut [u8], src: &[u8], op: ReduceOp) {
    for (d_chunk, s_chunk) in dst
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(src.as_chunks::<2>().0)
    {
        let a = bf16_to_f32(u16::from_le_bytes(*d_chunk));
        let b = bf16_to_f32(u16::from_le_bytes(*s_chunk));
        let r = match op {
            ReduceOp::Sum | ReduceOp::Avg => a + b,
            ReduceOp::Prod => a * b,
            ReduceOp::Min => a.min(b),
            ReduceOp::Max => a.max(b),
        };
        *d_chunk = f32_to_bf16(r).to_le_bytes();
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn scalar_avg_scales_once() {
        let mut a = 1.0_f64.to_le_bytes().to_vec();
        let b = 2.0_f64.to_le_bytes();
        let c = 6.0_f64.to_le_bytes();
        reduce_bytes_scalar(&mut a, &b, DataType::F64, ReduceOp::Avg).unwrap();
        reduce_bytes_scalar(&mut a, &c, DataType::F64, ReduceOp::Avg).unwrap();
        scale_by_inv_world_size(&mut a, DataType::F64, 3).unwrap();
        let got = f64::from_le_bytes(a.try_into().unwrap());
        assert_eq!(got, 3.0);
    }

    #[test]
    fn scalar_half_precision_ops() {
        let mut dst = f32_to_f16(2.0).to_le_bytes().to_vec();
        let src = f32_to_f16(3.5).to_le_bytes();
        reduce_bytes_scalar(&mut dst, &src, DataType::F16, ReduceOp::Sum).unwrap();
        assert_eq!(f16_to_f32(u16::from_le_bytes(dst.try_into().unwrap())), 5.5);

        let mut dst_b = f32_to_bf16(4.0).to_le_bytes().to_vec();
        let src_b = f32_to_bf16(2.0).to_le_bytes();
        reduce_bytes_scalar(&mut dst_b, &src_b, DataType::BF16, ReduceOp::Prod).unwrap();
        assert_eq!(
            bf16_to_f32(u16::from_le_bytes(dst_b.try_into().unwrap())),
            8.0
        );
    }

    #[test]
    fn rejects_mismatched_and_unaligned_buffers() {
        let mut d = [0u8; 4];
        let s = [0u8; 8];
        assert!(reduce_bytes_scalar(&mut d, &s, DataType::F32, ReduceOp::Sum).is_err());
        let mut u = [0u8; 3];
        let v = [0u8; 3];
        assert!(reduce_bytes_scalar(&mut u, &v, DataType::F32, ReduceOp::Sum).is_err());
        assert!(scale_by_inv_world_size(&mut d, DataType::F32, 0).is_err());
    }
}
