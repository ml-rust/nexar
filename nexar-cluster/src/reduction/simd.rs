//! Hardware-accelerated SIMD reduction kernels (`x86_64` AVX2/SSE2, `aarch64` NEON).

#[allow(unsafe_code)]
mod inner {
    use nexar_core::Result;

    use crate::reduction::scalar::{reduce_bytes_scalar, validate_reduction_buffers};
    use crate::reduction::types::{DataType, ReduceOp};

    /// Reduces `src` into `dst` element-wise using runtime-dispatched SIMD with scalar fallback.
    ///
    /// For [`ReduceOp::Avg`], accumulates the sum; call
    /// [`crate::reduction::scale_by_inv_world_size`] once after all ranks are combined.
    ///
    /// # Errors
    ///
    /// Returns [`nexar_core::NexarError::InvalidConfig`] on length mismatch or unaligned bytes.
    pub fn reduce_bytes(dst: &mut [u8], src: &[u8], dtype: DataType, op: ReduceOp) -> Result<()> {
        let _ = validate_reduction_buffers(dst, src, dtype)?;
        if dst.is_empty() {
            return Ok(());
        }
        let combine = op.combine_op();
        if matches!(dtype, DataType::F16 | DataType::BF16)
            || (matches!(dtype, DataType::F32 | DataType::F64)
                && matches!(combine, ReduceOp::Min | ReduceOp::Max))
            || (matches!(dtype, DataType::I64 | DataType::U64) && combine == ReduceOp::Prod)
        {
            return reduce_bytes_scalar(dst, src, dtype, combine);
        }

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: Runtime check confirmed AVX2 support on this CPU.
                unsafe {
                    if x86::reduce_avx2(dst, src, dtype, combine) {
                        return Ok(());
                    }
                }
            }
            // SAFETY: SSE2 is part of the baseline x86_64 ABI.
            unsafe {
                if x86::reduce_sse2(dst, src, dtype, combine) {
                    return Ok(());
                }
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: Runtime check confirmed NEON support on this CPU.
                unsafe {
                    if neon::reduce_neon(dst, src, dtype, combine) {
                        return Ok(());
                    }
                }
            }
        }

        reduce_bytes_scalar(dst, src, dtype, combine)
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline]
    fn finish_tail(dst: &mut [u8], src: &[u8], off: usize, dtype: DataType, op: ReduceOp) {
        if off < dst.len()
            && let (Some(dt), Some(st)) = (dst.get_mut(off..), src.get(off..))
        {
            let _ = reduce_bytes_scalar(dt, st, dtype, op);
        }
    }

    #[cfg(target_arch = "x86_64")]
    mod x86 {
        use std::arch::x86_64::*;

        use super::finish_tail;
        use crate::reduction::types::{DataType, ReduceOp};

        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn avx2_step(dst: *mut u8, src: *const u8, dtype: DataType, op: ReduceOp) -> bool {
            // SAFETY: Caller verified AVX2 support and `dst`/`src` cover 32 distinct bytes.
            unsafe {
                match (dtype, op) {
                    (DataType::F32, o) => {
                        let (dp, sp) = (dst.cast::<f32>(), src.cast::<f32>());
                        let (a, b) = (_mm256_loadu_ps(dp), _mm256_loadu_ps(sp));
                        let r = match o {
                            ReduceOp::Sum | ReduceOp::Avg => _mm256_add_ps(a, b),
                            ReduceOp::Prod => _mm256_mul_ps(a, b),
                            _ => return false,
                        };
                        _mm256_storeu_ps(dp, r);
                    }
                    (DataType::F64, o) => {
                        let (dp, sp) = (dst.cast::<f64>(), src.cast::<f64>());
                        let (a, b) = (_mm256_loadu_pd(dp), _mm256_loadu_pd(sp));
                        let r = match o {
                            ReduceOp::Sum | ReduceOp::Avg => _mm256_add_pd(a, b),
                            ReduceOp::Prod => _mm256_mul_pd(a, b),
                            _ => return false,
                        };
                        _mm256_storeu_pd(dp, r);
                    }
                    (DataType::I32 | DataType::U32, o) => {
                        let (dp, sp) = (dst.cast::<__m256i>(), src.cast::<__m256i>());
                        let (a, b) = (_mm256_loadu_si256(dp), _mm256_loadu_si256(sp));
                        let r = match (dtype, o) {
                            (_, ReduceOp::Sum | ReduceOp::Avg) => _mm256_add_epi32(a, b),
                            (_, ReduceOp::Prod) => _mm256_mullo_epi32(a, b),
                            (DataType::I32, ReduceOp::Min) => _mm256_min_epi32(a, b),
                            (DataType::I32, ReduceOp::Max) => _mm256_max_epi32(a, b),
                            (DataType::U32, ReduceOp::Min) => _mm256_min_epu32(a, b),
                            (DataType::U32, ReduceOp::Max) => _mm256_max_epu32(a, b),
                            _ => return false,
                        };
                        _mm256_storeu_si256(dp, r);
                    }
                    (DataType::I64 | DataType::U64, ReduceOp::Sum | ReduceOp::Avg) => {
                        let (dp, sp) = (dst.cast::<__m256i>(), src.cast::<__m256i>());
                        let r = _mm256_add_epi64(_mm256_loadu_si256(dp), _mm256_loadu_si256(sp));
                        _mm256_storeu_si256(dp, r);
                    }
                    (DataType::I64 | DataType::U64, ReduceOp::Min | ReduceOp::Max) => {
                        let (dp, sp) = (dst.cast::<__m256i>(), src.cast::<__m256i>());
                        let (a, b) = (_mm256_loadu_si256(dp), _mm256_loadu_si256(sp));
                        let mask = if dtype == DataType::U64 {
                            let bias = _mm256_set1_epi64x(i64::MIN);
                            _mm256_cmpgt_epi64(_mm256_xor_si256(a, bias), _mm256_xor_si256(b, bias))
                        } else {
                            _mm256_cmpgt_epi64(a, b)
                        };
                        let r = if op == ReduceOp::Max {
                            _mm256_blendv_epi8(b, a, mask)
                        } else {
                            _mm256_blendv_epi8(a, b, mask)
                        };
                        _mm256_storeu_si256(dp, r);
                    }
                    _ => return false,
                }
            }
            true
        }

        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn reduce_avx2(
            dst: &mut [u8],
            src: &[u8],
            dtype: DataType,
            op: ReduceOp,
        ) -> bool {
            let supported = matches!(
                (dtype, op),
                (
                    DataType::F32 | DataType::F64,
                    ReduceOp::Sum | ReduceOp::Avg | ReduceOp::Prod
                ) | (DataType::I32 | DataType::U32, _)
                    | (
                        DataType::I64 | DataType::U64,
                        ReduceOp::Sum | ReduceOp::Avg | ReduceOp::Min | ReduceOp::Max
                    )
            );
            if !supported {
                return false;
            }
            let mut off = 0usize;
            while off.saturating_add(32) <= dst.len() {
                // SAFETY: `off + 32 <= dst.len() == src.len()` and slices do not alias.
                let ok = unsafe {
                    avx2_step(dst.as_mut_ptr().add(off), src.as_ptr().add(off), dtype, op)
                };
                if !ok {
                    return false;
                }
                off += 32;
            }
            finish_tail(dst, src, off, dtype, op);
            true
        }

        #[target_feature(enable = "sse2")]
        pub(super) unsafe fn reduce_sse2(
            dst: &mut [u8],
            src: &[u8],
            dtype: DataType,
            op: ReduceOp,
        ) -> bool {
            let supported = matches!(
                (dtype, op),
                (
                    DataType::F32 | DataType::F64,
                    ReduceOp::Sum | ReduceOp::Avg | ReduceOp::Prod
                ) | (
                    DataType::I32 | DataType::U32,
                    ReduceOp::Sum | ReduceOp::Avg | ReduceOp::Min | ReduceOp::Max
                ) | (DataType::I64 | DataType::U64, ReduceOp::Sum | ReduceOp::Avg)
            );
            if !supported {
                return false;
            }
            let mut off = 0usize;
            while off.saturating_add(16) <= dst.len() {
                // SAFETY: `off + 16 <= dst.len() == src.len()`, distinct slices, baseline SSE2.
                unsafe {
                    let (d, s) = (dst.as_mut_ptr().add(off), src.as_ptr().add(off));
                    match (dtype, op) {
                        (DataType::F32, o) => {
                            let (dp, sp) = (d.cast::<f32>(), s.cast::<f32>());
                            let (a, b) = (_mm_loadu_ps(dp), _mm_loadu_ps(sp));
                            let r = match o {
                                ReduceOp::Sum | ReduceOp::Avg => _mm_add_ps(a, b),
                                ReduceOp::Prod => _mm_mul_ps(a, b),
                                _ => return false,
                            };
                            _mm_storeu_ps(dp, r);
                        }
                        (DataType::F64, o) => {
                            let (dp, sp) = (d.cast::<f64>(), s.cast::<f64>());
                            let (a, b) = (_mm_loadu_pd(dp), _mm_loadu_pd(sp));
                            let r = match o {
                                ReduceOp::Sum | ReduceOp::Avg => _mm_add_pd(a, b),
                                ReduceOp::Prod => _mm_mul_pd(a, b),
                                _ => return false,
                            };
                            _mm_storeu_pd(dp, r);
                        }
                        (DataType::I32 | DataType::U32, ReduceOp::Sum | ReduceOp::Avg) => {
                            let (dp, sp) = (d.cast::<__m128i>(), s.cast::<__m128i>());
                            _mm_storeu_si128(
                                dp,
                                _mm_add_epi32(_mm_loadu_si128(dp), _mm_loadu_si128(sp)),
                            );
                        }
                        (DataType::I32 | DataType::U32, ReduceOp::Min | ReduceOp::Max) => {
                            let (dp, sp) = (d.cast::<__m128i>(), s.cast::<__m128i>());
                            let (a, b) = (_mm_loadu_si128(dp), _mm_loadu_si128(sp));
                            let mask = if dtype == DataType::U32 {
                                let bias = _mm_set1_epi32(i32::MIN);
                                _mm_cmpgt_epi32(_mm_xor_si128(a, bias), _mm_xor_si128(b, bias))
                            } else {
                                _mm_cmpgt_epi32(a, b)
                            };
                            let r = if op == ReduceOp::Max {
                                _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b))
                            } else {
                                _mm_or_si128(_mm_and_si128(mask, b), _mm_andnot_si128(mask, a))
                            };
                            _mm_storeu_si128(dp, r);
                        }
                        (DataType::I64 | DataType::U64, ReduceOp::Sum | ReduceOp::Avg) => {
                            let (dp, sp) = (d.cast::<__m128i>(), s.cast::<__m128i>());
                            _mm_storeu_si128(
                                dp,
                                _mm_add_epi64(_mm_loadu_si128(dp), _mm_loadu_si128(sp)),
                            );
                        }
                        _ => return false,
                    }
                }
                off += 16;
            }
            finish_tail(dst, src, off, dtype, op);
            true
        }
    }

    #[cfg(target_arch = "aarch64")]
    mod neon {
        use std::arch::aarch64::*;

        use super::finish_tail;
        use crate::reduction::types::{DataType, ReduceOp};

        #[target_feature(enable = "neon")]
        pub(super) unsafe fn reduce_neon(
            dst: &mut [u8],
            src: &[u8],
            dtype: DataType,
            op: ReduceOp,
        ) -> bool {
            let supported = matches!(
                (dtype, op),
                (
                    DataType::F32 | DataType::F64,
                    ReduceOp::Sum | ReduceOp::Avg | ReduceOp::Prod
                ) | (DataType::I32 | DataType::U32, _)
                    | (
                        DataType::I64 | DataType::U64,
                        ReduceOp::Sum | ReduceOp::Avg | ReduceOp::Min | ReduceOp::Max
                    )
            );
            if !supported {
                return false;
            }
            let mut off = 0usize;
            while off.saturating_add(16) <= dst.len() {
                // SAFETY: `off + 16 <= dst.len() == src.len()`, distinct slices, NEON confirmed.
                unsafe {
                    let (d, s) = (dst.as_mut_ptr().add(off), src.as_ptr().add(off));
                    match (dtype, op) {
                        (DataType::F32, o) => {
                            let (dp, sp) = (d.cast::<f32>(), s.cast::<f32>());
                            let (a, b) = (vld1q_f32(dp), vld1q_f32(sp));
                            let r = match o {
                                ReduceOp::Sum | ReduceOp::Avg => vaddq_f32(a, b),
                                ReduceOp::Prod => vmulq_f32(a, b),
                                _ => return false,
                            };
                            vst1q_f32(dp, r);
                        }
                        (DataType::F64, o) => {
                            let (dp, sp) = (d.cast::<f64>(), s.cast::<f64>());
                            let (a, b) = (vld1q_f64(dp), vld1q_f64(sp));
                            let r = match o {
                                ReduceOp::Sum | ReduceOp::Avg => vaddq_f64(a, b),
                                ReduceOp::Prod => vmulq_f64(a, b),
                                _ => return false,
                            };
                            vst1q_f64(dp, r);
                        }
                        (DataType::I32, o) => {
                            let (dp, sp) = (d.cast::<i32>(), s.cast::<i32>());
                            let (a, b) = (vld1q_s32(dp), vld1q_s32(sp));
                            let r = match o {
                                ReduceOp::Sum | ReduceOp::Avg => vaddq_s32(a, b),
                                ReduceOp::Prod => vmulq_s32(a, b),
                                ReduceOp::Min => vminq_s32(a, b),
                                ReduceOp::Max => vmaxq_s32(a, b),
                            };
                            vst1q_s32(dp, r);
                        }
                        (DataType::U32, o) => {
                            let (dp, sp) = (d.cast::<u32>(), s.cast::<u32>());
                            let (a, b) = (vld1q_u32(dp), vld1q_u32(sp));
                            let r = match o {
                                ReduceOp::Sum | ReduceOp::Avg => vaddq_u32(a, b),
                                ReduceOp::Prod => vmulq_u32(a, b),
                                ReduceOp::Min => vminq_u32(a, b),
                                ReduceOp::Max => vmaxq_u32(a, b),
                            };
                            vst1q_u32(dp, r);
                        }
                        (DataType::I64, o) => {
                            let (dp, sp) = (d.cast::<i64>(), s.cast::<i64>());
                            let (a, b) = (vld1q_s64(dp), vld1q_s64(sp));
                            let r = match o {
                                ReduceOp::Sum | ReduceOp::Avg => vaddq_s64(a, b),
                                ReduceOp::Min => vbslq_s64(vcgtq_s64(a, b), b, a),
                                ReduceOp::Max => vbslq_s64(vcgtq_s64(a, b), a, b),
                                ReduceOp::Prod => return false,
                            };
                            vst1q_s64(dp, r);
                        }
                        (DataType::U64, o) => {
                            let (dp, sp) = (d.cast::<u64>(), s.cast::<u64>());
                            let (a, b) = (vld1q_u64(dp), vld1q_u64(sp));
                            let r = match o {
                                ReduceOp::Sum | ReduceOp::Avg => vaddq_u64(a, b),
                                ReduceOp::Min => vbslq_u64(vcgtq_u64(a, b), b, a),
                                ReduceOp::Max => vbslq_u64(vcgtq_u64(a, b), a, b),
                                ReduceOp::Prod => return false,
                            };
                            vst1q_u64(dp, r);
                        }
                        _ => return false,
                    }
                }
                off += 16;
            }
            finish_tail(dst, src, off, dtype, op);
            true
        }
    }
}

pub use inner::reduce_bytes;

#[cfg(test)]
#[path = "simd_tests.rs"]
mod tests;
