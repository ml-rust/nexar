//! Chunk source and sink traits with built-in slice, generator, file, vec, and counting adapters.

use std::io::SeekFrom;
use std::path::Path;

use bytes::Bytes;
use cyphr_primitives::blake3_bao::Blake3Hasher;
use nexar_core::{BoxFuture, NexarError, Result};
use tokio::fs::{File, OpenOptions};
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt};

use crate::stream::merkle::{VERIFIED_CHUNK_BYTES, expected_chunk_len};

/// Random-access source of fixed-size 64 KiB stream chunks.
pub trait ChunkSource: Send {
    /// Returns the total byte length of the underlying content.
    fn total_bytes(&self) -> u64;

    /// Reads chunk `chunk_idx` into `buf`, overwriting any prior contents.
    fn read_chunk_into<'a>(
        &'a mut self,
        chunk_idx: u64,
        buf: &'a mut Vec<u8>,
    ) -> BoxFuture<'a, Result<()>>;
}

/// Random-access sink persisting verified 64 KiB stream chunks.
pub trait ChunkSink: Send {
    /// Persists verified `data` at chunk slot `chunk_idx`.
    fn write_chunk<'a>(&'a mut self, chunk_idx: u64, data: &'a [u8]) -> BoxFuture<'a, Result<()>>;

    /// Flushes any buffered writes to durable storage or downstream consumer.
    fn flush<'a>(&'a mut self) -> BoxFuture<'a, Result<()>>;
}

/// In-memory [`ChunkSource`] backed by a [`Bytes`] buffer.
#[derive(Debug, Clone)]
pub struct SliceChunkSource {
    data: Bytes,
}

impl SliceChunkSource {
    /// Creates a new [`SliceChunkSource`] over `data`.
    #[must_use]
    pub const fn new(data: Bytes) -> Self {
        Self { data }
    }
}

impl ChunkSource for SliceChunkSource {
    fn total_bytes(&self) -> u64 {
        self.data.len() as u64
    }

    fn read_chunk_into<'a>(
        &'a mut self,
        chunk_idx: u64,
        buf: &'a mut Vec<u8>,
    ) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let total_bytes = self.data.len() as u64;
            let len = expected_chunk_len(total_bytes, chunk_idx)?;
            if len == 0 {
                buf.clear();
                return Ok(());
            }
            let start_u64 = chunk_idx.checked_mul(VERIFIED_CHUNK_BYTES as u64).ok_or(
                NexarError::IntegrityMismatch {
                    chunk_index: chunk_idx,
                },
            )?;
            let start = usize::try_from(start_u64).map_err(|_| NexarError::IntegrityMismatch {
                chunk_index: chunk_idx,
            })?;
            let end = start
                .checked_add(len)
                .ok_or(NexarError::IntegrityMismatch {
                    chunk_index: chunk_idx,
                })?;
            let slice = self
                .data
                .get(start..end)
                .ok_or(NexarError::IntegrityMismatch {
                    chunk_index: chunk_idx,
                })?;
            buf.clear();
            buf.extend_from_slice(slice);
            Ok(())
        })
    }
}

/// Zero-allocation deterministic [`ChunkSource`] generating reproducible byte patterns.
///
/// Useful for multi-hundred-MiB streaming benchmarks without backing RAM allocations.
#[derive(Debug, Clone, Copy)]
pub struct GeneratorChunkSource {
    total_bytes: u64,
    seed: u64,
}

impl GeneratorChunkSource {
    /// Creates a new [`GeneratorChunkSource`] emitting `total_bytes` keyed by `seed`.
    #[must_use]
    pub const fn new(total_bytes: u64, seed: u64) -> Self {
        Self { total_bytes, seed }
    }
}

impl ChunkSource for GeneratorChunkSource {
    fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    fn read_chunk_into<'a>(
        &'a mut self,
        chunk_idx: u64,
        buf: &'a mut Vec<u8>,
    ) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let len = expected_chunk_len(self.total_bytes, chunk_idx)?;
            buf.clear();
            buf.resize(len, 0);
            if len == 0 {
                return Ok(());
            }
            let base_offset = chunk_idx.saturating_mul(VERIFIED_CHUNK_BYTES as u64);
            let mut block_idx = base_offset / 8;
            let mut pos = 0usize;
            while pos < len {
                let word = splitmix64(self.seed ^ block_idx).to_le_bytes();
                let take = (len - pos).min(word.len());
                if let (Some(dst), Some(src)) = (buf.get_mut(pos..pos + take), word.get(..take)) {
                    dst.copy_from_slice(src);
                }
                pos += take;
                block_idx = block_idx.wrapping_add(1);
            }
            Ok(())
        })
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Async filesystem [`ChunkSource`] backed by a [`tokio::fs::File`].
pub struct FileChunkSource {
    file: File,
    total_bytes: u64,
}

impl FileChunkSource {
    /// Opens `path` read-only and records its current byte length.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Io`] if opening or querying file metadata fails.
    pub async fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path).await?;
        let total_bytes = file.metadata().await?.len();
        Ok(Self { file, total_bytes })
    }
}

impl ChunkSource for FileChunkSource {
    fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    fn read_chunk_into<'a>(
        &'a mut self,
        chunk_idx: u64,
        buf: &'a mut Vec<u8>,
    ) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let len = expected_chunk_len(self.total_bytes, chunk_idx)?;
            if len == 0 {
                buf.clear();
                return Ok(());
            }
            let offset = chunk_idx.checked_mul(VERIFIED_CHUNK_BYTES as u64).ok_or(
                NexarError::IntegrityMismatch {
                    chunk_index: chunk_idx,
                },
            )?;
            self.file.seek(SeekFrom::Start(offset)).await?;
            buf.resize(len, 0);
            self.file.read_exact(buf.as_mut_slice()).await?;
            Ok(())
        })
    }
}

/// Async filesystem [`ChunkSink`] supporting random-access chunk writes for resume.
pub struct FileChunkSink {
    file: File,
    total_bytes: u64,
}

impl FileChunkSink {
    /// Creates or truncates `path` sized to `total_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Io`] on filesystem error.
    pub async fn create(path: impl AsRef<Path>, total_bytes: u64) -> Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(path)
            .await?;
        file.set_len(total_bytes).await?;
        Ok(Self { file, total_bytes })
    }

    /// Opens an existing file at `path` for resuming writes without truncating completed chunks.
    ///
    /// Rejects non-empty files whose length does not match `total_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] on length mismatch, or [`NexarError::Io`] on
    /// filesystem error.
    pub async fn open_resume(path: impl AsRef<Path>, total_bytes: u64) -> Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)
            .await?;
        let existing_len = file.metadata().await?.len();
        if existing_len != 0 && existing_len != total_bytes {
            return Err(NexarError::InvalidConfig(format!(
                "resume file length {existing_len} does not match expected total_bytes {total_bytes}"
            )));
        }
        if existing_len == 0 && total_bytes > 0 {
            file.set_len(total_bytes).await?;
        }
        Ok(Self { file, total_bytes })
    }

    /// Returns the total byte length configured for this file sink.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }
}

impl ChunkSink for FileChunkSink {
    fn write_chunk<'a>(&'a mut self, chunk_idx: u64, data: &'a [u8]) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let expected = expected_chunk_len(self.total_bytes, chunk_idx)?;
            if data.len() != expected {
                return Err(NexarError::IntegrityMismatch {
                    chunk_index: chunk_idx,
                });
            }
            if data.is_empty() {
                return Ok(());
            }
            let offset = chunk_idx.checked_mul(VERIFIED_CHUNK_BYTES as u64).ok_or(
                NexarError::IntegrityMismatch {
                    chunk_index: chunk_idx,
                },
            )?;
            self.file.seek(SeekFrom::Start(offset)).await?;
            self.file.write_all(data).await?;
            Ok(())
        })
    }

    fn flush<'a>(&'a mut self) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            self.file.flush().await?;
            self.file.sync_data().await?;
            Ok(())
        })
    }
}

/// In-memory [`ChunkSink`] assembling verified chunks at their exact byte offsets.
#[derive(Debug, Clone)]
pub struct VecChunkSink {
    data: Vec<u8>,
    total_bytes: u64,
}

impl VecChunkSink {
    /// Creates a new zero-initialized [`VecChunkSink`] sized for `total_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::ResourceLimitExceeded`] if `total_bytes` exceeds `usize::MAX`.
    pub fn new(total_bytes: u64) -> Result<Self> {
        let len = usize::try_from(total_bytes).map_err(|_| NexarError::ResourceLimitExceeded {
            limit: "vec_chunk_sink_bytes",
            max: usize::MAX as u64,
            actual: total_bytes,
        })?;
        Ok(Self {
            data: vec![0u8; len],
            total_bytes,
        })
    }

    /// Returns the backing byte slice.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    /// Consumes the sink and returns the assembled buffer.
    #[must_use]
    pub fn into_inner(self) -> Vec<u8> {
        self.data
    }
}

impl ChunkSink for VecChunkSink {
    fn write_chunk<'a>(&'a mut self, chunk_idx: u64, data: &'a [u8]) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let expected = expected_chunk_len(self.total_bytes, chunk_idx)?;
            if data.len() != expected {
                return Err(NexarError::IntegrityMismatch {
                    chunk_index: chunk_idx,
                });
            }
            if data.is_empty() {
                return Ok(());
            }
            let start_u64 = chunk_idx.checked_mul(VERIFIED_CHUNK_BYTES as u64).ok_or(
                NexarError::IntegrityMismatch {
                    chunk_index: chunk_idx,
                },
            )?;
            let start = usize::try_from(start_u64).map_err(|_| NexarError::IntegrityMismatch {
                chunk_index: chunk_idx,
            })?;
            let end = start
                .checked_add(expected)
                .ok_or(NexarError::IntegrityMismatch {
                    chunk_index: chunk_idx,
                })?;
            let dst = self
                .data
                .get_mut(start..end)
                .ok_or(NexarError::IntegrityMismatch {
                    chunk_index: chunk_idx,
                })?;
            dst.copy_from_slice(data);
            Ok(())
        })
    }

    fn flush<'a>(&'a mut self) -> BoxFuture<'a, Result<()>> {
        Box::pin(async { Ok(()) })
    }
}

/// Zero-storage [`ChunkSink`] counting received bytes and chunks with optional BLAKE3 hashing.
pub struct CountingSink {
    bytes_written: u64,
    chunks_written: u64,
    hasher: Option<Blake3Hasher>,
}

impl CountingSink {
    /// Creates a new [`CountingSink`] without hashing.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bytes_written: 0,
            chunks_written: 0,
            hasher: None,
        }
    }

    /// Creates a new [`CountingSink`] updating a running BLAKE3 digest per received chunk.
    ///
    /// `finish_hash()` matches linear stream hashing only when chunks arrive sequentially
    /// starting at offset `0`.
    #[must_use]
    pub fn with_hash() -> Self {
        Self {
            bytes_written: 0,
            chunks_written: 0,
            hasher: Some(Blake3Hasher::new()),
        }
    }

    /// Returns total verified bytes passed to [`ChunkSink::write_chunk`].
    #[must_use]
    pub const fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Returns total verified chunks passed to [`ChunkSink::write_chunk`].
    #[must_use]
    pub const fn chunks_written(&self) -> u64 {
        self.chunks_written
    }

    /// Finalizes and returns the running BLAKE3 digest when created with [`Self::with_hash`].
    #[must_use]
    pub fn finish_hash(&self) -> Option<[u8; 32]> {
        self.hasher.as_ref().map(Blake3Hasher::finalize)
    }
}

impl Default for CountingSink {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkSink for CountingSink {
    fn write_chunk<'a>(&'a mut self, _chunk_idx: u64, data: &'a [u8]) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            self.bytes_written = self.bytes_written.saturating_add(data.len() as u64);
            self.chunks_written = self.chunks_written.saturating_add(1);
            if let Some(hasher) = self.hasher.as_mut() {
                hasher.update(data);
            }
            Ok(())
        })
    }

    fn flush<'a>(&'a mut self) -> BoxFuture<'a, Result<()>> {
        Box::pin(async { Ok(()) })
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn generator_is_deterministic_across_repeated_reads() {
        let mut src = GeneratorChunkSource::new(VERIFIED_CHUNK_BYTES as u64 * 3 + 9, 42);
        let mut a = Vec::new();
        let mut b = Vec::new();
        src.read_chunk_into(2, &mut a).await.unwrap();
        src.read_chunk_into(2, &mut b).await.unwrap();
        assert_eq!(a, b);
        assert_eq!(a.len(), VERIFIED_CHUNK_BYTES);

        let mut tail = Vec::new();
        src.read_chunk_into(3, &mut tail).await.unwrap();
        assert_eq!(tail.len(), 9);
    }

    #[tokio::test]
    async fn slice_source_and_vec_sink_roundtrip() {
        let data = Bytes::from(vec![0x5Au8; VERIFIED_CHUNK_BYTES + 123]);
        let mut src = SliceChunkSource::new(data.clone());
        let mut sink = VecChunkSink::new(data.len() as u64).unwrap();
        let mut buf = Vec::new();
        for idx in 0..2u64 {
            src.read_chunk_into(idx, &mut buf).await.unwrap();
            sink.write_chunk(idx, &buf).await.unwrap();
        }
        sink.flush().await.unwrap();
        assert_eq!(sink.as_slice(), data.as_ref());
    }

    #[tokio::test]
    async fn counting_sink_tracks_totals_and_hash() {
        let mut sink = CountingSink::with_hash();
        sink.write_chunk(0, b"hello ").await.unwrap();
        sink.write_chunk(1, b"world").await.unwrap();
        sink.flush().await.unwrap();
        assert_eq!(sink.bytes_written(), 11);
        assert_eq!(sink.chunks_written(), 2);
        let expected = cyphr_primitives::blake3_bao::blake3_hash(b"hello world");
        assert_eq!(sink.finish_hash(), Some(expected));
    }
}
