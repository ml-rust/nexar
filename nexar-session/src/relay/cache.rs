//! Pluggable content-addressed artifact cache with Merkle verification and LRU eviction.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use bytes::Bytes;
use nexar_core::{BoxFuture, NexarError, Result};

use crate::stream::io::ChunkSource;
use crate::stream::merkle::{
    ContentRoot, MerkleProof, MerkleTree, hash_source_leaves, total_chunks_for, verify_chunk,
};
use crate::stream::resume::expected_bitmap_len;

/// Fixed byte overhead accounted per cached [`ArtifactManifest`] (`root[32] + total_bytes[8]`).
const MANIFEST_FIXED_BYTES: u64 = 40;

/// Authenticated metadata and leaf hashes enabling cached gateways to emit Merkle proofs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactManifest {
    /// Content root authenticating total length and all chunk leaf hashes.
    pub root: ContentRoot,
    /// Total logical byte length of the artifact.
    pub total_bytes: u64,
    /// Ordered BLAKE3 leaf digests for chunks `0..total_chunks_for(total_bytes)`.
    pub leaf_hashes: Vec<[u8; 32]>,
}

impl ArtifactManifest {
    /// Streams `source` once to construct both its [`ArtifactManifest`] and [`MerkleTree`].
    ///
    /// # Errors
    ///
    /// Returns source read, resource limit, or integrity errors if reading or hashing fails.
    pub async fn build_from_source(source: &mut dyn ChunkSource) -> Result<(Self, MerkleTree)> {
        let (total_bytes, leaf_hashes) = hash_source_leaves(source).await?;
        let tree = MerkleTree::from_chunk_hashes(total_bytes, leaf_hashes.clone())?;
        let manifest = Self {
            root: tree.root(),
            total_bytes,
            leaf_hashes,
        };
        Ok((manifest, tree))
    }

    /// Reconstructs and authenticates a [`MerkleTree`] from this manifest.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::IntegrityMismatch`] if the computed root differs from `self.root`,
    /// or [`NexarError::InvalidConfig`] if `leaf_hashes.len()` mismatches `total_bytes`.
    pub fn to_merkle_tree(&self) -> Result<MerkleTree> {
        let tree = MerkleTree::from_chunk_hashes(self.total_bytes, self.leaf_hashes.clone())?;
        if tree.root() != self.root {
            return Err(NexarError::IntegrityMismatch { chunk_index: 0 });
        }
        Ok(tree)
    }

    /// Returns the total number of chunks committed by this manifest.
    #[must_use]
    pub const fn total_chunks(&self) -> u64 {
        total_chunks_for(self.total_bytes)
    }

    /// Returns the accounted memory footprint in bytes of this manifest.
    #[must_use]
    pub fn approx_bytes(&self) -> u64 {
        MANIFEST_FIXED_BYTES.saturating_add((self.leaf_hashes.len() as u64).saturating_mul(32))
    }
}

/// Point-in-time snapshot of [`ArtifactCache`] counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Successful chunk cache lookups.
    pub hits: u64,
    /// Missed chunk cache lookups.
    pub misses: u64,
    /// Chunks or manifests evicted due to byte-budget pressure.
    pub evictions: u64,
    /// Chunks or manifests rejected for integrity or size violations.
    pub rejections: u64,
    /// Total chunk bytes returned from cache hits.
    pub bytes_served: u64,
    /// Total chunk and manifest bytes currently retained in cache.
    pub bytes_stored: u64,
    /// Number of tracked manifests or partially cached artifacts.
    pub artifact_count: usize,
    /// Number of verified chunks currently cached.
    pub chunk_count: usize,
}

/// Pluggable async content-addressed artifact cache supporting verified chunk storage.
pub trait ArtifactCache: Send + Sync {
    /// Looks up the cached [`ArtifactManifest`] for `root`.
    fn get_manifest<'a>(
        &'a self,
        root: ContentRoot,
    ) -> BoxFuture<'a, Result<Option<ArtifactManifest>>>;

    /// Authenticates and stores an [`ArtifactManifest`].
    fn put_manifest<'a>(&'a self, manifest: ArtifactManifest) -> BoxFuture<'a, Result<()>>;

    /// Returns `true` if verified chunk `chunk_idx` for `root` is cached.
    fn has_chunk<'a>(&'a self, root: ContentRoot, chunk_idx: u64) -> BoxFuture<'a, Result<bool>>;

    /// Fetches cached verified chunk `chunk_idx` for `root` without copying payload bytes.
    fn get_chunk<'a>(
        &'a self,
        root: ContentRoot,
        chunk_idx: u64,
    ) -> BoxFuture<'a, Result<Option<Bytes>>>;

    /// Verifies `data` and `proof` against `root` and `total_bytes` before caching.
    ///
    /// Corrupt chunks must fail verification and never enter the cache.
    fn put_verified_chunk<'a>(
        &'a self,
        root: ContentRoot,
        total_bytes: u64,
        chunk_idx: u64,
        data: Bytes,
        proof: &'a MerkleProof,
    ) -> BoxFuture<'a, Result<()>>;

    /// Returns sorted chunk indices in `0..total_chunks` missing from the cache for `root`.
    fn missing_chunks<'a>(
        &'a self,
        root: ContentRoot,
        total_chunks: u64,
    ) -> BoxFuture<'a, Result<Vec<u64>>>;

    /// Removes the manifest and all cached chunks associated with `root`.
    fn evict_artifact<'a>(&'a self, root: ContentRoot) -> BoxFuture<'a, Result<()>>;

    /// Returns a snapshot of cache counters.
    fn stats(&self) -> CacheStats;
}

type ChunkKey = (ContentRoot, u64);

#[derive(Clone, Copy)]
enum LruKey {
    Chunk(ChunkKey),
    Manifest(ContentRoot),
}

struct ChunkEntry {
    data: Bytes,
    access_seq: u64,
}

struct ManifestEntry {
    manifest: ArtifactManifest,
    byte_len: u64,
    access_seq: u64,
}

struct MemoryCacheInner {
    manifests: HashMap<ContentRoot, ManifestEntry>,
    chunks: HashMap<ChunkKey, ChunkEntry>,
    lru: BTreeMap<u64, LruKey>,
    artifact_chunks: HashMap<ContentRoot, HashSet<u64>>,
    bytes_stored: u64,
    next_seq: u64,
}

impl MemoryCacheInner {
    fn new() -> Self {
        Self {
            manifests: HashMap::new(),
            chunks: HashMap::new(),
            lru: BTreeMap::new(),
            artifact_chunks: HashMap::new(),
            bytes_stored: 0,
            next_seq: 1,
        }
    }

    fn alloc_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        seq
    }

    fn remove_lru(&mut self, key: LruKey) -> Option<u64> {
        match key {
            LruKey::Chunk(chunk_key) => self.remove_chunk(&chunk_key),
            LruKey::Manifest(root) => self.remove_manifest(&root),
        }
    }

    fn remove_chunk(&mut self, key: &ChunkKey) -> Option<u64> {
        let entry = self.chunks.remove(key)?;
        self.lru.remove(&entry.access_seq);
        let len = entry.data.len() as u64;
        self.bytes_stored = self.bytes_stored.saturating_sub(len);
        if let Some(indices) = self.artifact_chunks.get_mut(&key.0) {
            indices.remove(&key.1);
            if indices.is_empty() {
                self.artifact_chunks.remove(&key.0);
            }
        }
        Some(len)
    }

    fn remove_manifest(&mut self, root: &ContentRoot) -> Option<u64> {
        let entry = self.manifests.remove(root)?;
        self.lru.remove(&entry.access_seq);
        self.bytes_stored = self.bytes_stored.saturating_sub(entry.byte_len);
        Some(entry.byte_len)
    }

    fn evict_to_fit(&mut self, incoming_len: u64, max_bytes: u64, evictions: &AtomicU64) {
        while self.bytes_stored.saturating_add(incoming_len) > max_bytes {
            let Some((_, oldest_key)) = self.lru.pop_first() else {
                break;
            };
            if self.remove_lru(oldest_key).is_some() {
                evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn artifact_count(&self) -> usize {
        let mut count = self.manifests.len();
        for root in self.artifact_chunks.keys() {
            if !self.manifests.contains_key(root) {
                count = count.saturating_add(1);
            }
        }
        count
    }
}

/// Byte-budgeted in-memory [`ArtifactCache`] with exact LRU eviction and zero-copy [`Bytes`].
///
/// Both verified chunks and cached [`ArtifactManifest`] entries count toward `max_bytes`.
pub struct MemoryArtifactCache {
    max_bytes: u64,
    inner: Mutex<MemoryCacheInner>,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    rejections: AtomicU64,
    bytes_served: AtomicU64,
}

impl MemoryArtifactCache {
    /// Creates a new [`MemoryArtifactCache`] capped at `max_bytes` across chunks and manifests.
    #[must_use]
    pub fn new(max_bytes: u64) -> Self {
        Self {
            max_bytes,
            inner: Mutex::new(MemoryCacheInner::new()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            rejections: AtomicU64::new(0),
            bytes_served: AtomicU64::new(0),
        }
    }

    /// Returns the configured maximum byte capacity.
    #[must_use]
    pub const fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    fn lock(&self) -> MutexGuard<'_, MemoryCacheInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl ArtifactCache for MemoryArtifactCache {
    fn get_manifest<'a>(
        &'a self,
        root: ContentRoot,
    ) -> BoxFuture<'a, Result<Option<ArtifactManifest>>> {
        Box::pin(async move {
            let mut inner = self.lock();
            let new_seq = inner.alloc_seq();
            let Some(entry) = inner.manifests.get_mut(&root) else {
                return Ok(None);
            };
            let old_seq = entry.access_seq;
            entry.access_seq = new_seq;
            let manifest = entry.manifest.clone();
            inner.lru.remove(&old_seq);
            inner.lru.insert(new_seq, LruKey::Manifest(root));
            Ok(Some(manifest))
        })
    }

    fn put_manifest<'a>(&'a self, manifest: ArtifactManifest) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let manifest_bytes = manifest.approx_bytes();
            if manifest_bytes > self.max_bytes {
                self.rejections.fetch_add(1, Ordering::Relaxed);
                return Err(NexarError::ResourceLimitExceeded {
                    limit: "artifact_cache_manifest_bytes",
                    max: self.max_bytes,
                    actual: manifest_bytes,
                });
            }
            if let Err(err) = manifest.to_merkle_tree() {
                self.rejections.fetch_add(1, Ordering::Relaxed);
                return Err(err);
            }
            let mut inner = self.lock();
            let root = manifest.root;
            let _ = inner.remove_manifest(&root);
            inner.evict_to_fit(manifest_bytes, self.max_bytes, &self.evictions);
            let seq = inner.alloc_seq();
            inner.bytes_stored = inner.bytes_stored.saturating_add(manifest_bytes);
            inner.manifests.insert(
                root,
                ManifestEntry {
                    manifest,
                    byte_len: manifest_bytes,
                    access_seq: seq,
                },
            );
            inner.lru.insert(seq, LruKey::Manifest(root));
            Ok(())
        })
    }

    fn has_chunk<'a>(&'a self, root: ContentRoot, chunk_idx: u64) -> BoxFuture<'a, Result<bool>> {
        Box::pin(async move { Ok(self.lock().chunks.contains_key(&(root, chunk_idx))) })
    }

    fn get_chunk<'a>(
        &'a self,
        root: ContentRoot,
        chunk_idx: u64,
    ) -> BoxFuture<'a, Result<Option<Bytes>>> {
        Box::pin(async move {
            let mut inner = self.lock();
            let key = (root, chunk_idx);
            let new_seq = inner.alloc_seq();
            let Some(entry) = inner.chunks.get_mut(&key) else {
                self.misses.fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            };
            let old_seq = entry.access_seq;
            entry.access_seq = new_seq;
            let data = entry.data.clone();
            inner.lru.remove(&old_seq);
            inner.lru.insert(new_seq, LruKey::Chunk(key));
            drop(inner);

            self.hits.fetch_add(1, Ordering::Relaxed);
            self.bytes_served
                .fetch_add(data.len() as u64, Ordering::Relaxed);
            Ok(Some(data))
        })
    }

    fn put_verified_chunk<'a>(
        &'a self,
        root: ContentRoot,
        total_bytes: u64,
        chunk_idx: u64,
        data: Bytes,
        proof: &'a MerkleProof,
    ) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let chunk_len = data.len() as u64;
            if chunk_len > self.max_bytes {
                self.rejections.fetch_add(1, Ordering::Relaxed);
                return Err(NexarError::ResourceLimitExceeded {
                    limit: "artifact_cache_chunk_bytes",
                    max: self.max_bytes,
                    actual: chunk_len,
                });
            }
            if let Err(err) = verify_chunk(root, total_bytes, chunk_idx, &data, proof) {
                self.rejections.fetch_add(1, Ordering::Relaxed);
                return Err(err);
            }

            let mut inner = self.lock();
            let key = (root, chunk_idx);
            let _ = inner.remove_chunk(&key);
            inner.evict_to_fit(chunk_len, self.max_bytes, &self.evictions);
            let seq = inner.alloc_seq();
            inner.bytes_stored = inner.bytes_stored.saturating_add(chunk_len);
            inner.chunks.insert(
                key,
                ChunkEntry {
                    data,
                    access_seq: seq,
                },
            );
            inner.lru.insert(seq, LruKey::Chunk(key));
            inner
                .artifact_chunks
                .entry(root)
                .or_default()
                .insert(chunk_idx);
            Ok(())
        })
    }

    fn missing_chunks<'a>(
        &'a self,
        root: ContentRoot,
        total_chunks: u64,
    ) -> BoxFuture<'a, Result<Vec<u64>>> {
        Box::pin(async move {
            let _ = expected_bitmap_len(total_chunks)?;
            let inner = self.lock();
            let present = inner.artifact_chunks.get(&root);
            let mut missing = Vec::new();
            for idx in 0..total_chunks {
                if !present.is_some_and(|set| set.contains(&idx)) {
                    missing.push(idx);
                }
            }
            Ok(missing)
        })
    }

    fn evict_artifact<'a>(&'a self, root: ContentRoot) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let mut inner = self.lock();
            let _ = inner.remove_manifest(&root);
            let indices = inner
                .artifact_chunks
                .remove(&root)
                .map(|set| set.into_iter().collect::<Vec<_>>())
                .unwrap_or_default();
            for idx in indices {
                let _ = inner.remove_chunk(&(root, idx));
            }
            Ok(())
        })
    }

    fn stats(&self) -> CacheStats {
        let inner = self.lock();
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            rejections: self.rejections.load(Ordering::Relaxed),
            bytes_served: self.bytes_served.load(Ordering::Relaxed),
            bytes_stored: inner.bytes_stored,
            artifact_count: inner.artifact_count(),
            chunk_count: inner.chunks.len(),
        }
    }
}

#[cfg(test)]
#[path = "cache_tests.rs"]
mod tests;
