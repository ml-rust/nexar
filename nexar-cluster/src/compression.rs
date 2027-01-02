//! Gradient compression codecs with error-feedback residual buffers.

use std::collections::HashSet;

use bytes::{BufMut, Bytes, BytesMut};
use nexar_core::{NexarError, Result};

/// Sparse wire representation of a compressed `f32` gradient tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct CompressedTensor {
    /// Original dense tensor element count.
    pub total_len: usize,
    /// Zero-based indices of retained elements.
    pub indices: Vec<u32>,
    /// Values corresponding positionally to [`Self::indices`].
    pub values: Vec<f32>,
}

impl CompressedTensor {
    /// Encodes this tensor into a length-checked little-endian wire payload.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] on length mismatch or integer overflow.
    pub fn encode(&self) -> Result<Bytes> {
        if self.indices.len() != self.values.len() {
            return Err(NexarError::InvalidConfig(format!(
                "compressed tensor mismatch: {} indices vs {} values",
                self.indices.len(),
                self.values.len()
            )));
        }
        let total_u64 = u64::try_from(self.total_len).map_err(|_| {
            NexarError::InvalidConfig("compressed tensor total_len overflow".into())
        })?;
        let nnz_u64 = u64::try_from(self.indices.len())
            .map_err(|_| NexarError::InvalidConfig("compressed tensor nnz overflow".into()))?;
        let cap = 16usize
            .checked_add(self.indices.len().checked_mul(8).ok_or_else(|| {
                NexarError::InvalidConfig("compressed tensor encoded size overflow".into())
            })?)
            .ok_or_else(|| {
                NexarError::InvalidConfig("compressed tensor encoded size overflow".into())
            })?;
        let mut buf = BytesMut::with_capacity(cap);
        buf.put_u64_le(total_u64);
        buf.put_u64_le(nnz_u64);
        for (&idx, &val) in self.indices.iter().zip(self.values.iter()) {
            buf.put_u32_le(idx);
            buf.put_f32_le(val);
        }
        Ok(buf.freeze())
    }

    /// Decodes a wire payload produced by [`Self::encode`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::DecodeFailed`] on truncation, trailing bytes, or out-of-range index.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut cur = bytes;
        let total_u64 = take_u64(&mut cur)?;
        let nnz_u64 = take_u64(&mut cur)?;
        let total_len = usize::try_from(total_u64).map_err(|_| {
            NexarError::DecodeFailed("compressed tensor total_len exceeds usize".into())
        })?;
        let nnz = usize::try_from(nnz_u64)
            .map_err(|_| NexarError::DecodeFailed("compressed tensor nnz exceeds usize".into()))?;
        if nnz > total_len {
            return Err(NexarError::DecodeFailed(format!(
                "compressed tensor nnz {nnz} exceeds total_len {total_len}"
            )));
        }
        let expected_rem = nnz
            .checked_mul(8)
            .ok_or_else(|| NexarError::DecodeFailed("compressed tensor payload overflow".into()))?;
        if cur.len() != expected_rem {
            return Err(NexarError::DecodeFailed(format!(
                "compressed tensor body length {} does not match expected {expected_rem}",
                cur.len()
            )));
        }
        let mut indices = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);
        let mut seen = HashSet::with_capacity(nnz);
        for _ in 0..nnz {
            let idx = take_u32(&mut cur)?;
            let idx_usize = usize::try_from(idx).map_err(|_| {
                NexarError::DecodeFailed("compressed tensor index exceeds usize".into())
            })?;
            if idx_usize >= total_len {
                return Err(NexarError::DecodeFailed(format!(
                    "compressed tensor index {idx} out of bounds for total_len {total_len}"
                )));
            }
            if !seen.insert(idx) {
                return Err(NexarError::DecodeFailed(format!(
                    "compressed tensor contains duplicate index {idx}"
                )));
            }
            let val = f32::from_le_bytes(take_array::<4>(&mut cur)?);
            indices.push(idx);
            values.push(val);
        }
        Ok(Self {
            total_len,
            indices,
            values,
        })
    }
}

/// Strategy compressing dense `f32` gradients before collective exchange.
pub trait GradientCompressor: Send {
    /// Compresses `input`, optionally updating internal error-feedback state.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] on invalid input or index overflow.
    fn compress(&mut self, input: &[f32]) -> Result<CompressedTensor>;

    /// Decompresses `tensor` into `out` (zeroing entries omitted from sparse tensors).
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] or [`NexarError::DecodeFailed`] on mismatch.
    fn decompress(&self, tensor: &CompressedTensor, out: &mut [f32]) -> Result<()>;

    /// Clears any accumulated error-feedback residual buffer.
    fn reset_residual(&mut self);
}

/// Lossless pass-through compressor keeping every element.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoCompression;

impl GradientCompressor for NoCompression {
    fn compress(&mut self, input: &[f32]) -> Result<CompressedTensor> {
        let mut indices = Vec::with_capacity(input.len());
        for i in 0..input.len() {
            let idx = u32::try_from(i).map_err(|_| {
                NexarError::InvalidConfig("tensor length exceeds u32 index range".into())
            })?;
            indices.push(idx);
        }
        Ok(CompressedTensor {
            total_len: input.len(),
            indices,
            values: input.to_vec(),
        })
    }

    fn decompress(&self, tensor: &CompressedTensor, out: &mut [f32]) -> Result<()> {
        decompress_sparse_into(tensor, out)
    }

    fn reset_residual(&mut self) {}
}

/// Magnitude-based Top-K sparsifier with error-feedback residual accumulation.
#[derive(Debug, Clone)]
pub struct TopK {
    ratio: f64,
    residual: Vec<f32>,
}

impl TopK {
    /// Creates a [`TopK`] compressor retaining `ratio` fraction of elements in `(0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] when `ratio` is not finite or outside `(0.0, 1.0]`.
    pub fn new(ratio: f64) -> Result<Self> {
        validate_ratio(ratio)?;
        Ok(Self {
            ratio,
            residual: Vec::new(),
        })
    }

    /// Returns the current error-feedback residual slice.
    #[must_use]
    pub fn residual(&self) -> &[f32] {
        &self.residual
    }
}

impl GradientCompressor for TopK {
    fn compress(&mut self, input: &[f32]) -> Result<CompressedTensor> {
        let n = input.len();
        if n == 0 {
            return Ok(CompressedTensor {
                total_len: 0,
                indices: Vec::new(),
                values: Vec::new(),
            });
        }
        if n > u32::MAX as usize {
            return Err(NexarError::InvalidConfig(
                "tensor length exceeds u32 index range".into(),
            ));
        }
        accumulate_residual(&mut self.residual, input)?;

        let k = compute_k(n, self.ratio);
        let mut order: Vec<usize> = (0..n).collect();
        let cmp = |&a: &usize, &b: &usize| {
            let va = self.residual.get(a).copied().unwrap_or(0.0).abs();
            let vb = self.residual.get(b).copied().unwrap_or(0.0).abs();
            vb.total_cmp(&va).then_with(|| a.cmp(&b))
        };
        if k < n {
            order.select_nth_unstable_by(k - 1, cmp);
        }
        if let Some(top) = order.get_mut(..k) {
            top.sort_unstable();
        }

        let mut indices = Vec::with_capacity(k);
        let mut values = Vec::with_capacity(k);
        extract_selected(
            &mut self.residual,
            order.iter().take(k).copied(),
            &mut indices,
            &mut values,
        )?;
        Ok(CompressedTensor {
            total_len: n,
            indices,
            values,
        })
    }

    fn decompress(&self, tensor: &CompressedTensor, out: &mut [f32]) -> Result<()> {
        decompress_sparse_into(tensor, out)
    }

    fn reset_residual(&mut self) {
        self.residual.clear();
    }
}

/// Deterministic random-K sparsifier seeded with SplitMix64 and error feedback.
#[derive(Debug, Clone)]
pub struct RandomK {
    ratio: f64,
    rng_state: u64,
    residual: Vec<f32>,
}

impl RandomK {
    /// Creates a [`RandomK`] compressor retaining `ratio` fraction of elements in `(0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] when `ratio` is not finite or outside `(0.0, 1.0]`.
    pub fn new(ratio: f64, seed: u64) -> Result<Self> {
        validate_ratio(ratio)?;
        Ok(Self {
            ratio,
            rng_state: seed,
            residual: Vec::new(),
        })
    }

    /// Returns the current error-feedback residual slice.
    #[must_use]
    pub fn residual(&self) -> &[f32] {
        &self.residual
    }

    fn next_u64(&mut self) -> u64 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

impl GradientCompressor for RandomK {
    fn compress(&mut self, input: &[f32]) -> Result<CompressedTensor> {
        let n = input.len();
        if n == 0 {
            return Ok(CompressedTensor {
                total_len: 0,
                indices: Vec::new(),
                values: Vec::new(),
            });
        }
        if n > u32::MAX as usize {
            return Err(NexarError::InvalidConfig(
                "tensor length exceeds u32 index range".into(),
            ));
        }
        accumulate_residual(&mut self.residual, input)?;

        let k = compute_k(n, self.ratio);
        let mut pool: Vec<usize> = (0..n).collect();
        for i in 0..k {
            let span = n.saturating_sub(i);
            let span_u64 = u64::try_from(span).unwrap_or(1);
            let offset = usize::try_from(self.next_u64() % span_u64).unwrap_or(0);
            pool.swap(i, i.saturating_add(offset));
        }

        let mut indices = Vec::with_capacity(k);
        let mut values = Vec::with_capacity(k);
        extract_selected(
            &mut self.residual,
            pool.iter().take(k).copied(),
            &mut indices,
            &mut values,
        )?;
        Ok(CompressedTensor {
            total_len: n,
            indices,
            values,
        })
    }

    fn decompress(&self, tensor: &CompressedTensor, out: &mut [f32]) -> Result<()> {
        decompress_sparse_into(tensor, out)
    }

    fn reset_residual(&mut self) {
        self.residual.clear();
    }
}

fn extract_selected(
    residual: &mut [f32],
    chosen: impl Iterator<Item = usize>,
    indices: &mut Vec<u32>,
    values: &mut Vec<f32>,
) -> Result<()> {
    for idx in chosen {
        let idx_u32 = u32::try_from(idx)
            .map_err(|_| NexarError::InvalidConfig("tensor index exceeds u32 range".into()))?;
        let val = residual.get_mut(idx).map_or(0.0, std::mem::take);
        indices.push(idx_u32);
        values.push(val);
    }
    Ok(())
}

fn validate_ratio(ratio: f64) -> Result<()> {
    if !ratio.is_finite() || ratio <= 0.0 || ratio > 1.0 {
        return Err(NexarError::InvalidConfig(format!(
            "compression ratio must be finite and in (0.0, 1.0], got {ratio}"
        )));
    }
    Ok(())
}

fn compute_k(n: usize, ratio: f64) -> usize {
    let raw = (n as f64 * ratio).ceil();
    if raw >= n as f64 {
        n
    } else if raw < 1.0 {
        1
    } else {
        raw as usize
    }
}

fn accumulate_residual(residual: &mut Vec<f32>, input: &[f32]) -> Result<()> {
    if residual.is_empty() {
        residual.extend_from_slice(input);
        return Ok(());
    }
    if residual.len() != input.len() {
        return Err(NexarError::InvalidConfig(format!(
            "residual length {} does not match input length {}; call reset_residual() first",
            residual.len(),
            input.len()
        )));
    }
    for (r, &v) in residual.iter_mut().zip(input.iter()) {
        *r += v;
    }
    Ok(())
}

fn decompress_sparse_into(tensor: &CompressedTensor, out: &mut [f32]) -> Result<()> {
    if tensor.total_len != out.len() {
        return Err(NexarError::InvalidConfig(format!(
            "decompress length mismatch: tensor total_len {} vs output {}",
            tensor.total_len,
            out.len()
        )));
    }
    if tensor.indices.len() != tensor.values.len() {
        return Err(NexarError::DecodeFailed(
            "compressed tensor indices and values length mismatch".into(),
        ));
    }
    if tensor.indices.len() > tensor.total_len {
        return Err(NexarError::DecodeFailed(format!(
            "compressed tensor nnz {} exceeds total_len {}",
            tensor.indices.len(),
            tensor.total_len
        )));
    }
    out.fill(0.0);
    let out_len = out.len();
    let mut seen = HashSet::with_capacity(tensor.indices.len());
    for (&idx, &val) in tensor.indices.iter().zip(tensor.values.iter()) {
        if !seen.insert(idx) {
            return Err(NexarError::DecodeFailed(format!(
                "compressed tensor contains duplicate index {idx}"
            )));
        }
        let pos = usize::try_from(idx).map_err(|_| {
            NexarError::DecodeFailed("compressed tensor index exceeds usize".into())
        })?;
        let slot = out.get_mut(pos).ok_or_else(|| {
            NexarError::DecodeFailed(format!(
                "compressed tensor index {idx} out of bounds for output len {out_len}"
            ))
        })?;
        *slot = val;
    }
    Ok(())
}

fn take_array<const N: usize>(cur: &mut &[u8]) -> Result<[u8; N]> {
    let (head, tail) = cur
        .split_at_checked(N)
        .ok_or_else(|| NexarError::DecodeFailed("truncated compressed tensor".into()))?;
    *cur = tail;
    head.try_into()
        .map_err(|_| NexarError::DecodeFailed("invalid fixed-size compressed tensor field".into()))
}

fn take_u32(cur: &mut &[u8]) -> Result<u32> {
    Ok(u32::from_le_bytes(take_array::<4>(cur)?))
}

fn take_u64(cur: &mut &[u8]) -> Result<u64> {
    Ok(u64::from_le_bytes(take_array::<8>(cur)?))
}

#[cfg(test)]
#[path = "compression_tests.rs"]
mod tests;
