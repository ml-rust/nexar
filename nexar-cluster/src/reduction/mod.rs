//! Typed reduction operations, half-precision conversions, and SIMD kernels.

pub mod scalar;
pub mod simd;
pub mod types;

pub use scalar::{identity_buffer, reduce_bytes_scalar, scale_by_inv_world_size};
pub use simd::reduce_bytes;
pub use types::{DataType, Element, ReduceOp, bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
