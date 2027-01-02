//! Bridges between [`ArtifactCache`] and [`VerifiedSender`] / [`VerifiedReceiver`].

use std::collections::HashMap;
use std::io::ErrorKind;
use std::sync::{Arc, Mutex as StdMutex, PoisonError};

use bytes::Bytes;
use nexar_core::{BiStream, BoxFuture, NexarError, Result};
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard};

use crate::relay::cache::ArtifactCache;
use crate::session::Session;
use crate::stream::VerifiedReceiver;
use crate::stream::io::{ChunkSink, ChunkSource};
use crate::stream::merkle::{ContentRoot, MerkleTree};
use crate::stream::resume::ChunkBitmap;
use crate::stream::transfer::{StreamConfig, TransferReport, VerifiedSender};

/// [`ChunkSource`] reading verified chunks directly from an [`ArtifactCache`].
pub struct CachedChunkSource {
    cache: Arc<dyn ArtifactCache>,
    root: ContentRoot,
    total_bytes: u64,
}

impl CachedChunkSource {
    /// Creates a new [`CachedChunkSource`] for `root` and `total_bytes`.
    #[must_use]
    pub fn new(cache: Arc<dyn ArtifactCache>, root: ContentRoot, total_bytes: u64) -> Self {
        Self {
            cache,
            root,
            total_bytes,
        }
    }
}

impl ChunkSource for CachedChunkSource {
    fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    fn read_chunk_into<'a>(
        &'a mut self,
        chunk_idx: u64,
        buf: &'a mut Vec<u8>,
    ) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let chunk = self
                .cache
                .get_chunk(self.root, chunk_idx)
                .await?
                .ok_or_else(|| {
                    NexarError::Io(std::io::Error::new(
                        ErrorKind::NotFound,
                        format!(
                            "cached chunk {chunk_idx} missing for content root {}",
                            self.root
                        ),
                    ))
                })?;
            buf.clear();
            buf.extend_from_slice(&chunk);
            Ok(())
        })
    }
}

/// [`ChunkSink`] authenticating every chunk against a verified [`MerkleTree`] before caching.
pub struct CachingChunkSink {
    cache: Arc<dyn ArtifactCache>,
    tree: Arc<MerkleTree>,
}

impl CachingChunkSink {
    /// Creates a new [`CachingChunkSink`] verifying writes against `tree`.
    #[must_use]
    pub fn new(cache: Arc<dyn ArtifactCache>, tree: Arc<MerkleTree>) -> Self {
        Self { cache, tree }
    }
}

impl ChunkSink for CachingChunkSink {
    fn write_chunk<'a>(&'a mut self, chunk_idx: u64, data: &'a [u8]) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let proof = self.tree.proof_for_chunk(chunk_idx)?;
            self.cache
                .put_verified_chunk(
                    self.tree.root(),
                    self.tree.total_bytes(),
                    chunk_idx,
                    Bytes::copy_from_slice(data),
                    &proof,
                )
                .await
        })
    }

    fn flush<'a>(&'a mut self) -> BoxFuture<'a, Result<()>> {
        Box::pin(async { Ok(()) })
    }
}

/// Builds a [`ChunkBitmap`] marking all chunks currently present in `cache` for `root`.
///
/// Validates `total_bytes` against bitmap limits before querying `cache.missing_chunks`.
///
/// # Errors
///
/// Returns bitmap resource limit errors or cache errors.
pub async fn build_cached_bitmap(
    cache: &dyn ArtifactCache,
    root: ContentRoot,
    total_bytes: u64,
) -> Result<ChunkBitmap> {
    let mut bitmap = ChunkBitmap::new(total_bytes)?;
    let total_chunks = bitmap.total_chunks();
    let missing = cache.missing_chunks(root, total_chunks).await?;
    let mut missing_iter = missing.into_iter().peekable();
    for idx in 0..total_chunks {
        if missing_iter.peek() == Some(&idx) {
            let _ = missing_iter.next();
        } else {
            bitmap.mark_verified(idx);
        }
    }
    Ok(bitmap)
}

type LockMap = Arc<StdMutex<HashMap<ContentRoot, Arc<AsyncMutex<()>>>>>;

struct RootLockGuard {
    map: LockMap,
    root: ContentRoot,
    entry: Option<Arc<AsyncMutex<()>>>,
    guard: Option<OwnedMutexGuard<()>>,
}

impl Drop for RootLockGuard {
    fn drop(&mut self) {
        drop(self.guard.take());
        let mut map = self.map.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(arc) = self.entry.take()
            && Arc::strong_count(&arc) == 2
            && map.get(&self.root).is_some_and(|m| Arc::ptr_eq(m, &arc))
        {
            map.remove(&self.root);
        }
    }
}

/// Coordinates regional gateway pull-once / serve-many artifact transfers over verified streams.
///
/// Concurrent pulls for the same [`ContentRoot`] coalesce behind a per-root async lock that
/// automatically reaps its map entry once the last holder/waiter completes.
#[derive(Clone, Default)]
pub struct GatewayArtifactPuller {
    locks: LockMap,
}

impl GatewayArtifactPuller {
    /// Creates a new [`GatewayArtifactPuller`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of per-root singleflight lock entries currently retained.
    #[must_use]
    pub fn active_lock_count(&self) -> usize {
        self.locks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// Ensures all chunks of `tree` are present in `cache`, pulling only missing chunks from
    /// `upstream` over a [`Session`] verified stream.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError`] on cache, integrity, session, or transfer failure.
    pub async fn pull_into_cache(
        &self,
        upstream: &Session,
        tree: Arc<MerkleTree>,
        cache: Arc<dyn ArtifactCache>,
        config: &StreamConfig,
    ) -> Result<TransferReport> {
        let root = tree.root();
        let total_bytes = tree.total_bytes();
        let _guard = self.acquire_root(root).await;

        let mut bitmap = build_cached_bitmap(cache.as_ref(), root, total_bytes).await?;
        if bitmap.is_complete() {
            return Ok(TransferReport {
                root,
                total_bytes,
                chunks_transferred: 0,
                chunks_skipped: bitmap.total_chunks(),
                raw_bytes_transferred: 0,
                wire_bytes_transferred: 0,
                compression: config.compression,
            });
        }

        let mut sink = CachingChunkSink::new(cache, tree);
        VerifiedReceiver::receive_on_session(
            upstream,
            root,
            total_bytes,
            &mut bitmap,
            &mut sink,
            config,
        )
        .await
    }

    /// Ensures all chunks of `tree` are present in `cache`, pulling missing chunks over `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError`] on cache, integrity, or transfer failure.
    pub async fn pull_over_stream(
        &self,
        stream: Box<dyn BiStream>,
        tree: Arc<MerkleTree>,
        cache: Arc<dyn ArtifactCache>,
        negotiated_compression_mask: u16,
        config: &StreamConfig,
    ) -> Result<TransferReport> {
        let root = tree.root();
        let total_bytes = tree.total_bytes();
        let _guard = self.acquire_root(root).await;

        let mut bitmap = build_cached_bitmap(cache.as_ref(), root, total_bytes).await?;
        if bitmap.is_complete() {
            return Ok(TransferReport {
                root,
                total_bytes,
                chunks_transferred: 0,
                chunks_skipped: bitmap.total_chunks(),
                raw_bytes_transferred: 0,
                wire_bytes_transferred: 0,
                compression: config.compression,
            });
        }

        let mut sink = CachingChunkSink::new(cache, tree);
        VerifiedReceiver::receive_transfer(
            stream,
            root,
            total_bytes,
            &mut bitmap,
            &mut sink,
            negotiated_compression_mask,
            config,
        )
        .await
    }

    /// Serves a cached artifact to a downstream peer requesting a stream on `session`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError`] on cache miss, session, or transfer failure.
    pub async fn serve_from_cache(
        &self,
        downstream: &Session,
        tree: &MerkleTree,
        cache: Arc<dyn ArtifactCache>,
        config: &StreamConfig,
    ) -> Result<TransferReport> {
        let mut source = CachedChunkSource::new(cache, tree.root(), tree.total_bytes());
        VerifiedSender::serve_on_session(downstream, tree, &mut source, config).await
    }

    /// Serves a cached artifact over an established bidirectional `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError`] on cache miss or transfer failure.
    pub async fn serve_over_stream(
        &self,
        stream: Box<dyn BiStream>,
        tree: &MerkleTree,
        cache: Arc<dyn ArtifactCache>,
        negotiated_compression_mask: u16,
        config: &StreamConfig,
    ) -> Result<TransferReport> {
        let mut source = CachedChunkSource::new(cache, tree.root(), tree.total_bytes());
        VerifiedSender::serve_transfer(
            stream,
            tree,
            &mut source,
            negotiated_compression_mask,
            config,
        )
        .await
    }

    async fn acquire_root(&self, root: ContentRoot) -> RootLockGuard {
        let entry = {
            let mut map = self.locks.lock().unwrap_or_else(PoisonError::into_inner);
            Arc::clone(
                map.entry(root)
                    .or_insert_with(|| Arc::new(AsyncMutex::new(()))),
            )
        };
        let guard = Arc::clone(&entry).lock_owned().await;
        RootLockGuard {
            map: Arc::clone(&self.locks),
            root,
            entry: Some(entry),
            guard: Some(guard),
        }
    }
}
