//! Device memory staging abstraction for raw-pointer collective operations.

use nexar_core::{NexarError, Result};

use crate::reduction::DataType;

/// Computes `count * dtype.size_in_bytes()`, rejecting arithmetic overflow.
///
/// # Errors
///
/// Returns [`NexarError::InvalidConfig`] when the byte length overflows `usize`.
pub fn checked_byte_len(count: usize, dtype: DataType) -> Result<usize> {
    count.checked_mul(dtype.size_in_bytes()).ok_or_else(|| {
        NexarError::InvalidConfig(format!(
            "byte length overflow for count {count} and dtype {dtype:?}"
        ))
    })
}

/// Bridges device-resident buffers (host RAM, GPU HBM, or accelerators) with host staging buffers.
pub trait DeviceAdapter: Send + Sync {
    /// Human-readable adapter name for diagnostics.
    fn name(&self) -> &'static str;

    /// Copies `count` elements of `dtype` from `src_ptr` into host buffer `dst`.
    ///
    /// Implementations return `Ok(())` without dereferencing `src_ptr` when `count == 0`,
    /// and reject null pointers when `count > 0` or byte-length overflow.
    ///
    /// # Safety
    ///
    /// When `count > 0`, `src_ptr` must be valid for reads of `count * dtype.size_in_bytes()`
    /// bytes and must not alias `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] on null pointer, overflow, or length mismatch.
    #[allow(unsafe_code)]
    unsafe fn stage_to_host(
        &self,
        src_ptr: *const u8,
        count: usize,
        dtype: DataType,
        dst: &mut [u8],
    ) -> Result<()>;

    /// Copies `count` elements of `dtype` from host buffer `src` into `dst_ptr`.
    ///
    /// Implementations return `Ok(())` without dereferencing `dst_ptr` when `count == 0`,
    /// and reject null pointers when `count > 0` or byte-length overflow.
    ///
    /// # Safety
    ///
    /// When `count > 0`, `dst_ptr` must be valid for writes of `count * dtype.size_in_bytes()`
    /// bytes and must not alias `src`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] on null pointer, overflow, or length mismatch.
    #[allow(unsafe_code)]
    unsafe fn scatter_from_host(
        &self,
        src: &[u8],
        dst_ptr: *mut u8,
        count: usize,
        dtype: DataType,
    ) -> Result<()>;

    /// Blocks until any queued device-side transfers on this adapter complete.
    ///
    /// # Errors
    ///
    /// Returns device synchronization errors when applicable.
    fn synchronize(&self) -> Result<()>;
}

/// Host-memory [`DeviceAdapter`] performing bounds-checked raw pointer copies.
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuAdapter;

#[allow(unsafe_code)]
impl DeviceAdapter for CpuAdapter {
    fn name(&self) -> &'static str {
        "cpu"
    }

    unsafe fn stage_to_host(
        &self,
        src_ptr: *const u8,
        count: usize,
        dtype: DataType,
        dst: &mut [u8],
    ) -> Result<()> {
        let byte_len = checked_byte_len(count, dtype)?;
        if dst.len() != byte_len {
            return Err(NexarError::InvalidConfig(format!(
                "stage_to_host destination length {} does not match expected {byte_len}",
                dst.len()
            )));
        }
        if count == 0 {
            return Ok(());
        }
        if src_ptr.is_null() {
            return Err(NexarError::InvalidConfig(
                "stage_to_host received null src_ptr with non-zero count".into(),
            ));
        }
        // SAFETY: `count > 0`, `src_ptr` is non-null, `dst.len() == byte_len`, and the caller
        // guarantees `src_ptr` is valid for reading `byte_len` non-overlapping bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src_ptr, dst.as_mut_ptr(), byte_len);
        }
        Ok(())
    }

    unsafe fn scatter_from_host(
        &self,
        src: &[u8],
        dst_ptr: *mut u8,
        count: usize,
        dtype: DataType,
    ) -> Result<()> {
        let byte_len = checked_byte_len(count, dtype)?;
        if src.len() != byte_len {
            return Err(NexarError::InvalidConfig(format!(
                "scatter_from_host source length {} does not match expected {byte_len}",
                src.len()
            )));
        }
        if count == 0 {
            return Ok(());
        }
        if dst_ptr.is_null() {
            return Err(NexarError::InvalidConfig(
                "scatter_from_host received null dst_ptr with non-zero count".into(),
            ));
        }
        // SAFETY: `count > 0`, `dst_ptr` is non-null, `src.len() == byte_len`, and the caller
        // guarantees `dst_ptr` is valid for writing `byte_len` non-overlapping bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, byte_len);
        }
        Ok(())
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
#[allow(unsafe_code, clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn cpu_adapter_zero_count_allows_null_pointers() {
        let adapter = CpuAdapter;
        let mut empty = [];
        // SAFETY: Zero-count calls do not dereference pointers.
        unsafe {
            adapter
                .stage_to_host(std::ptr::null(), 0, DataType::F32, &mut empty)
                .unwrap();
            adapter
                .scatter_from_host(&empty, std::ptr::null_mut(), 0, DataType::F64)
                .unwrap();
        }
        adapter.synchronize().unwrap();
        assert_eq!(adapter.name(), "cpu");
    }

    #[test]
    fn cpu_adapter_rejects_null_with_nonzero_count_and_overflow() {
        let adapter = CpuAdapter;
        let src = [0u8; 8];
        let mut buf = [0u8; 8];
        // SAFETY: Null pointer is rejected before dereferencing.
        unsafe {
            assert!(matches!(
                adapter.stage_to_host(std::ptr::null(), 2, DataType::F32, &mut buf),
                Err(NexarError::InvalidConfig(_))
            ));
            assert!(matches!(
                adapter.scatter_from_host(&src, std::ptr::null_mut(), 1, DataType::F64),
                Err(NexarError::InvalidConfig(_))
            ));
            assert!(matches!(
                adapter.stage_to_host(src.as_ptr(), usize::MAX, DataType::F64, &mut buf),
                Err(NexarError::InvalidConfig(_))
            ));
            assert!(matches!(
                adapter.scatter_from_host(&src, buf.as_mut_ptr(), 4, DataType::F32),
                Err(NexarError::InvalidConfig(_))
            ));
        }
    }

    #[test]
    fn cpu_adapter_roundtrip_copy() {
        let adapter = CpuAdapter;
        let src: [f32; 3] = [1.5, -2.25, 42.0];
        let mut host = vec![0u8; std::mem::size_of_val(&src)];
        let mut dst: [f32; 3] = [0.0; 3];
        // SAFETY: Valid non-overlapping stack slices matching exact byte length.
        unsafe {
            adapter
                .stage_to_host(
                    src.as_ptr().cast::<u8>(),
                    src.len(),
                    DataType::F32,
                    &mut host,
                )
                .unwrap();
            adapter
                .scatter_from_host(
                    &host,
                    dst.as_mut_ptr().cast::<u8>(),
                    dst.len(),
                    DataType::F32,
                )
                .unwrap();
        }
        assert_eq!(dst, src);
    }
}
