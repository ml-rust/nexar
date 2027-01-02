//! Unit tests comparing SIMD reduction kernels against scalar reference outputs.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use super::*;
use crate::reduction::scalar::reduce_bytes_scalar;
use crate::reduction::types::{DataType, ReduceOp};

const LENGTHS: &[usize] = &[0, 1, 3, 7, 8, 9, 15, 16, 17, 1023];

fn make_pair(len: usize, dtype: DataType, pad: usize) -> (Vec<u8>, Vec<u8>) {
    let byte_len = len * dtype.size_in_bytes();
    let mut a = vec![0u8; pad + byte_len];
    let mut b = vec![0u8; pad + byte_len];
    for i in 0..len {
        let off = pad + i * dtype.size_in_bytes();
        let v1 = ((i as i64) * 3 - 50) as f64 * 0.25 + 1.0;
        let v2 = ((i as i64) * 5 - 30) as f64 * 0.125 - 0.5;
        match dtype {
            DataType::F32 => {
                a[off..off + 4].copy_from_slice(&(v1 as f32).to_le_bytes());
                b[off..off + 4].copy_from_slice(&(v2 as f32).to_le_bytes());
            }
            DataType::F64 => {
                a[off..off + 8].copy_from_slice(&v1.to_le_bytes());
                b[off..off + 8].copy_from_slice(&v2.to_le_bytes());
            }
            DataType::I32 => {
                let x = ((i as i32).wrapping_mul(17)).wrapping_sub(500);
                let y = ((i as i32).wrapping_mul(-13)).wrapping_add(250);
                a[off..off + 4].copy_from_slice(&x.to_le_bytes());
                b[off..off + 4].copy_from_slice(&y.to_le_bytes());
            }
            DataType::I64 => {
                let x = ((i as i64).wrapping_mul(1_000_003)).wrapping_sub(5_000_000);
                let y = ((i as i64).wrapping_mul(-999_983)).wrapping_add(2_500_000);
                a[off..off + 8].copy_from_slice(&x.to_le_bytes());
                b[off..off + 8].copy_from_slice(&y.to_le_bytes());
            }
            DataType::U32 => {
                let x = (i as u32).wrapping_mul(2654435761) ^ 0x8000_0005;
                let y = (i as u32).wrapping_mul(2246822519) ^ 0x7FFF_FFFE;
                a[off..off + 4].copy_from_slice(&x.to_le_bytes());
                b[off..off + 4].copy_from_slice(&y.to_le_bytes());
            }
            DataType::U64 => {
                let x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (1u64 << 63);
                let y = (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                a[off..off + 8].copy_from_slice(&x.to_le_bytes());
                b[off..off + 8].copy_from_slice(&y.to_le_bytes());
            }
            DataType::F16 | DataType::BF16 => {}
        }
    }
    (a, b)
}

#[test]
fn simd_matches_scalar_all_dtypes_ops_lengths_and_unaligned_offsets() {
    let dtypes = [
        DataType::F32,
        DataType::F64,
        DataType::I32,
        DataType::I64,
        DataType::U32,
        DataType::U64,
    ];
    let ops = [ReduceOp::Sum, ReduceOp::Prod, ReduceOp::Min, ReduceOp::Max];
    for dtype in dtypes {
        for op in ops {
            for &len in LENGTHS {
                for pad in [0usize, 1, 3, 7] {
                    let (mut simd_dst, src) = make_pair(len, dtype, pad);
                    let mut scalar_dst = simd_dst.clone();
                    reduce_bytes(&mut simd_dst[pad..], &src[pad..], dtype, op).unwrap();
                    reduce_bytes_scalar(&mut scalar_dst[pad..], &src[pad..], dtype, op).unwrap();
                    assert_eq!(
                        simd_dst[pad..],
                        scalar_dst[pad..],
                        "mismatch for {dtype:?} {op:?} len={len} pad={pad}"
                    );
                }
            }
        }
    }
}

#[test]
fn float_minmax_matches_scalar_on_nan_signed_zero_and_inf() {
    let vals_a = [f32::NAN, -0.0, 0.0, f32::INFINITY, f32::NEG_INFINITY, 1.0];
    let vals_b = [1.0_f32, 0.0, -0.0, f32::NAN, -1.0, f32::NAN];
    for len in [1usize, 7, 8, 17] {
        let mut a32 = Vec::with_capacity(len * 4);
        let mut b32 = Vec::with_capacity(len * 4);
        let mut a64 = Vec::with_capacity(len * 8);
        let mut b64 = Vec::with_capacity(len * 8);
        for i in 0..len {
            let x = vals_a[i % vals_a.len()];
            let y = vals_b[i % vals_b.len()];
            a32.extend_from_slice(&x.to_le_bytes());
            b32.extend_from_slice(&y.to_le_bytes());
            a64.extend_from_slice(&(x as f64).to_le_bytes());
            b64.extend_from_slice(&(y as f64).to_le_bytes());
        }
        for op in [ReduceOp::Min, ReduceOp::Max] {
            let (mut sd, mut rd) = (a32.clone(), a32.clone());
            reduce_bytes(&mut sd, &b32, DataType::F32, op).unwrap();
            reduce_bytes_scalar(&mut rd, &b32, DataType::F32, op).unwrap();
            assert_eq!(sd, rd, "f32 {op:?} len={len}");
            let (mut sd64, mut rd64) = (a64.clone(), a64.clone());
            reduce_bytes(&mut sd64, &b64, DataType::F64, op).unwrap();
            reduce_bytes_scalar(&mut rd64, &b64, DataType::F64, op).unwrap();
            assert_eq!(sd64, rd64, "f64 {op:?} len={len}");
        }
    }
}
