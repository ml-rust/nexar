//! Low-level `memfd`/shared-memory mapping region with adversarial-safe atomic IO.
//!
//! This is the only module in `nexar-transport` permitted to use `unsafe`. No non-atomic Rust
//! references (`&ShmHeader`, `&RingMeta`, `&[u8]`, `&mut [u8]`) are ever formed over `MAP_SHARED`
//! memory; every header and buffer access uses explicit cache-line-aligned atomic projections.

#[allow(unsafe_code)]
mod inner {
    use std::os::fd::OwnedFd;
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};

    use nexar_core::{NexarError, Result};
    use rustix::io::fcntl_dupfd_cloexec;
    use rustix::mm::{MapFlags, ProtFlags, mmap, munmap};

    use crate::ipc::shm_fd::{
        HEADER_INFO_LEN, SHM_HEADER_LEN, create_shm_fd, decode_and_validate_header_info,
        encode_header_info, total_region_len, validate_backing_fd, validate_ring_capacity,
    };

    // Cache-line-isolated ring metadata offsets (no false sharing between head and tail).
    const RING_A_HEAD_OFFSET: usize = 64;
    const RING_A_TAIL_OFFSET: usize = 128;
    const RING_A_CLOSED_OFFSET: usize = 136;
    const RING_B_HEAD_OFFSET: usize = 192;
    const RING_B_TAIL_OFFSET: usize = 256;
    const RING_B_CLOSED_OFFSET: usize = 264;

    const _: () = assert!(RING_A_HEAD_OFFSET.is_multiple_of(64));
    const _: () = assert!(RING_A_TAIL_OFFSET.is_multiple_of(64));
    const _: () = assert!(RING_A_CLOSED_OFFSET.is_multiple_of(4));
    const _: () = assert!(RING_B_HEAD_OFFSET.is_multiple_of(64));
    const _: () = assert!(RING_B_TAIL_OFFSET.is_multiple_of(64));
    const _: () = assert!(RING_B_CLOSED_OFFSET.is_multiple_of(4));
    const _: () = assert!(SHM_HEADER_LEN.is_multiple_of(64));

    /// Owned `MAP_SHARED` region backed by a sealed `memfd` (Linux) or unlinked `0o600` temp file.
    pub struct MmapRegion {
        ptr: NonNull<u8>,
        len: usize,
        fd: OwnedFd,
        ring_capacity: usize,
    }

    // SAFETY: All shared memory accesses go through atomic operations (`AtomicU64`, `AtomicU32`,
    // `AtomicU8`) and immutable layout fields validated before constructing `MmapRegion`.
    unsafe impl Send for MmapRegion {}
    // SAFETY: Same invariant as `Send`; no non-atomic shared references are ever created.
    unsafe impl Sync for MmapRegion {}

    impl MmapRegion {
        /// Allocates, seals, maps, and initializes a new shared-memory segment with two SPSC rings.
        /// # Errors
        /// Returns [`NexarError::InvalidConfig`] for invalid sizes or [`NexarError::Io`] on OS errors.
        pub fn create(ring_capacity: usize) -> Result<(Self, OwnedFd)> {
            validate_ring_capacity(ring_capacity)?;
            let total_len = total_region_len(ring_capacity)?;
            let fd = create_shm_fd(total_len)?;
            let ptr = map_rw(&fd, total_len)?;
            let region = Self {
                ptr,
                len: total_len,
                fd,
                ring_capacity,
            };
            region.init_header(ring_capacity);
            let peer_fd = region.try_clone_fd()?;
            Ok((region, peer_fd))
        }

        /// Validates and attaches to an existing shared-memory fd (fails closed without `F_SEAL_SHRINK`).
        /// # Errors
        /// Returns [`NexarError::DecodeFailed`] for corrupt, truncated, or unsealed segments.
        pub fn from_fd(fd: OwnedFd) -> Result<Self> {
            let file_len = validate_backing_fd(&fd)?;
            let ring_capacity = validate_header_from_fd(&fd, file_len)?;
            let total_len = total_region_len(ring_capacity)?;
            let ptr = map_rw(&fd, total_len)?;
            Ok(Self {
                ptr,
                len: total_len,
                fd,
                ring_capacity,
            })
        }

        /// Returns the validated immutable capacity of each ring in bytes.
        #[must_use]
        pub const fn ring_capacity(&self) -> usize {
            self.ring_capacity
        }

        /// Duplicates the backing file descriptor with `FD_CLOEXEC`.
        /// # Errors
        /// Returns [`NexarError::Io`] if `fcntl(F_DUPFD_CLOEXEC)` fails.
        pub fn try_clone_fd(&self) -> Result<OwnedFd> {
            fcntl_dupfd_cloexec(&self.fd, 0).map_err(|err| NexarError::Io(err.into()))
        }

        /// Returns the consumer `head` atomic for ring `ring_idx` (`0` = A, else B).
        #[must_use]
        pub fn ring_head(&self, ring_idx: usize) -> &AtomicU64 {
            let offset = if ring_idx == 0 {
                RING_A_HEAD_OFFSET
            } else {
                RING_B_HEAD_OFFSET
            };
            // SAFETY: `offset` is 8-byte aligned and `offset + 8 <= SHM_HEADER_LEN <= self.len`.
            unsafe { atomic_u64_at(self.ptr, offset) }
        }

        /// Returns the producer `tail` atomic for ring `ring_idx` (`0` = A, else B).
        #[must_use]
        pub fn ring_tail(&self, ring_idx: usize) -> &AtomicU64 {
            let offset = if ring_idx == 0 {
                RING_A_TAIL_OFFSET
            } else {
                RING_B_TAIL_OFFSET
            };
            // SAFETY: `offset` is 8-byte aligned and `offset + 8 <= SHM_HEADER_LEN <= self.len`.
            unsafe { atomic_u64_at(self.ptr, offset) }
        }

        /// Returns the `closed` flag atomic for ring `ring_idx` (`0` = A, else B).
        #[must_use]
        pub fn ring_closed(&self, ring_idx: usize) -> &AtomicU32 {
            let offset = if ring_idx == 0 {
                RING_A_CLOSED_OFFSET
            } else {
                RING_B_CLOSED_OFFSET
            };
            // SAFETY: `offset` is 4-byte aligned and `offset + 4 <= SHM_HEADER_LEN <= self.len`.
            unsafe { atomic_u32_at(self.ptr, offset) }
        }

        /// Writes `src` into ring `ring_idx` at wrapping offset `offset` via aligned `AtomicU64`
        /// spans with `AtomicU8` edges (synchronized by `Release` on `tail`).
        pub fn write_ring_bytes(&self, ring_idx: usize, offset: usize, src: &[u8]) {
            if src.is_empty() {
                return;
            }
            let cap = self.ring_capacity;
            let start = offset & cap.wrapping_sub(1);
            let ring_base = self.ring_base_offset(ring_idx);
            let first_len = src.len().min(cap.saturating_sub(start));
            if let Some(src_first) = src.get(..first_len) {
                self.write_contiguous(ring_base.saturating_add(start), src_first);
            }
            if let Some(src_rest) = src.get(first_len..).filter(|s| !s.is_empty()) {
                self.write_contiguous(ring_base, src_rest);
            }
        }

        /// Reads `dst.len()` bytes from ring `ring_idx` at wrapping offset `offset` via aligned
        /// `AtomicU64` spans with `AtomicU8` edges (synchronized by `Acquire` on `tail`).
        pub fn read_ring_bytes(&self, ring_idx: usize, offset: usize, dst: &mut [u8]) {
            if dst.is_empty() {
                return;
            }
            let cap = self.ring_capacity;
            let start = offset & cap.wrapping_sub(1);
            let ring_base = self.ring_base_offset(ring_idx);
            let first_len = dst.len().min(cap.saturating_sub(start));
            if let Some(dst_first) = dst.get_mut(..first_len) {
                self.read_contiguous(ring_base.saturating_add(start), dst_first);
            }
            if let Some(dst_rest) = dst.get_mut(first_len..).filter(|s| !s.is_empty()) {
                self.read_contiguous(ring_base, dst_rest);
            }
        }

        fn ring_base_offset(&self, ring_idx: usize) -> usize {
            if ring_idx == 0 {
                SHM_HEADER_LEN
            } else {
                SHM_HEADER_LEN.saturating_add(self.ring_capacity)
            }
        }

        fn write_contiguous(&self, map_offset: usize, src: &[u8]) {
            let prefix = align_prefix(map_offset, src.len());
            if let Some(head) = src.get(..prefix) {
                self.write_bytes_atomic(map_offset, head);
            }
            let word_count = src.len().saturating_sub(prefix) / 8;
            for w in 0..word_count {
                let src_off = prefix.saturating_add(w.saturating_mul(8));
                let dst_off = map_offset.saturating_add(src_off);
                if let Some(Ok(arr)) = src
                    .get(src_off..src_off.saturating_add(8))
                    .map(<[u8; 8]>::try_from)
                {
                    // SAFETY: `dst_off` is 8-byte aligned and `dst_off + 8 <= self.len`.
                    unsafe {
                        atomic_u64_at(self.ptr, dst_off)
                            .store(u64::from_ne_bytes(arr), Ordering::Relaxed);
                    }
                }
            }
            let idx = prefix.saturating_add(word_count.saturating_mul(8));
            if let Some(tail) = src.get(idx..).filter(|s| !s.is_empty()) {
                self.write_bytes_atomic(map_offset.saturating_add(idx), tail);
            }
        }

        fn read_contiguous(&self, map_offset: usize, dst: &mut [u8]) {
            let prefix = align_prefix(map_offset, dst.len());
            if let Some(head) = dst.get_mut(..prefix) {
                self.read_bytes_atomic(map_offset, head);
            }
            let word_count = dst.len().saturating_sub(prefix) / 8;
            for w in 0..word_count {
                let dst_off = prefix.saturating_add(w.saturating_mul(8));
                let src_off = map_offset.saturating_add(dst_off);
                // SAFETY: `src_off` is 8-byte aligned and `src_off + 8 <= self.len`.
                let word = unsafe { atomic_u64_at(self.ptr, src_off).load(Ordering::Relaxed) };
                if let Some(chunk) = dst.get_mut(dst_off..dst_off.saturating_add(8)) {
                    chunk.copy_from_slice(&word.to_ne_bytes());
                }
            }
            let idx = prefix.saturating_add(word_count.saturating_mul(8));
            if let Some(tail) = dst.get_mut(idx..).filter(|s| !s.is_empty()) {
                self.read_bytes_atomic(map_offset.saturating_add(idx), tail);
            }
        }

        fn write_bytes_atomic(&self, map_offset: usize, src: &[u8]) {
            // SAFETY: Caller ensures `map_offset + src.len() <= self.len`. `AtomicU8` has the
            // same size and alignment as `u8` and prevents aliasing UB on shared mappings.
            let atoms = unsafe {
                let base = self.ptr.as_ptr().add(map_offset).cast::<AtomicU8>();
                std::slice::from_raw_parts(base, src.len())
            };
            for (dst, &byte) in atoms.iter().zip(src.iter()) {
                dst.store(byte, Ordering::Relaxed);
            }
        }

        fn read_bytes_atomic(&self, map_offset: usize, dst: &mut [u8]) {
            // SAFETY: Caller ensures `map_offset + dst.len() <= self.len`. `AtomicU8` has the
            // same size and alignment as `u8` and prevents aliasing UB on shared mappings.
            let atoms = unsafe {
                let base = self.ptr.as_ptr().add(map_offset).cast::<AtomicU8>();
                std::slice::from_raw_parts(base, dst.len())
            };
            for (out, src) in dst.iter_mut().zip(atoms.iter()) {
                *out = src.load(Ordering::Relaxed);
            }
        }

        fn init_header(&self, ring_capacity: usize) {
            let info = encode_header_info(ring_capacity);
            self.write_bytes_atomic(0, &info);
            for ring_idx in 0..2 {
                self.ring_head(ring_idx).store(0, Ordering::Release);
                self.ring_closed(ring_idx).store(0, Ordering::Release);
                self.ring_tail(ring_idx).store(0, Ordering::Release);
            }
        }
    }

    impl Drop for MmapRegion {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` and `self.len` were returned by `mmap` and are unmapped once.
            unsafe {
                let _ = munmap(self.ptr.as_ptr().cast(), self.len);
            }
        }
    }

    const fn align_prefix(map_offset: usize, len: usize) -> usize {
        let rem = map_offset & 7;
        if rem == 0 {
            0
        } else {
            let need = 8 - rem;
            if need < len { need } else { len }
        }
    }

    /// Projects an aligned `&AtomicU64` at `offset` bytes from `base`.
    /// # Safety
    /// `offset` must be a multiple of 8 and `offset + 8` inside the mapping rooted at `base`.
    unsafe fn atomic_u64_at<'a>(base: NonNull<u8>, offset: usize) -> &'a AtomicU64 {
        // SAFETY: Upheld by caller contract.
        unsafe { &*base.as_ptr().add(offset).cast::<AtomicU64>() }
    }

    /// Projects an aligned `&AtomicU32` at `offset` bytes from `base`.
    /// # Safety
    /// `offset` must be a multiple of 4 and `offset + 4` inside the mapping rooted at `base`.
    unsafe fn atomic_u32_at<'a>(base: NonNull<u8>, offset: usize) -> &'a AtomicU32 {
        // SAFETY: Upheld by caller contract.
        unsafe { &*base.as_ptr().add(offset).cast::<AtomicU32>() }
    }

    fn map_rw(fd: &OwnedFd, len: usize) -> Result<NonNull<u8>> {
        // SAFETY: `fd` is a verified regular file whose length is at least `len`, and `len > 0`.
        let raw = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                ProtFlags::READ | ProtFlags::WRITE,
                MapFlags::SHARED,
                fd,
                0,
            )
        }
        .map_err(|err| NexarError::Io(err.into()))?;
        NonNull::new(raw.cast::<u8>())
            .ok_or_else(|| NexarError::DecodeFailed("mmap returned null pointer".into()))
    }

    fn validate_header_from_fd(fd: &OwnedFd, file_len: u64) -> Result<usize> {
        let header_ptr = map_rw(fd, SHM_HEADER_LEN)?;
        let result = (|| {
            let mut info = [0u8; HEADER_INFO_LEN];
            // SAFETY: `header_ptr` maps `SHM_HEADER_LEN` bytes (`>= HEADER_INFO_LEN`).
            let atoms = unsafe {
                std::slice::from_raw_parts(header_ptr.as_ptr().cast::<AtomicU8>(), HEADER_INFO_LEN)
            };
            for (out, src) in info.iter_mut().zip(atoms.iter()) {
                *out = src.load(Ordering::Relaxed);
            }
            let cap = decode_and_validate_header_info(&info, file_len)?;
            let cap_u64 = u64::try_from(cap).unwrap_or(0);
            for (name, h_off, t_off) in [
                ("ring_a", RING_A_HEAD_OFFSET, RING_A_TAIL_OFFSET),
                ("ring_b", RING_B_HEAD_OFFSET, RING_B_TAIL_OFFSET),
            ] {
                // SAFETY: All offsets are 8-byte aligned and fit within `SHM_HEADER_LEN`.
                let head = unsafe { atomic_u64_at(header_ptr, h_off).load(Ordering::Acquire) };
                // SAFETY: Same invariant as above.
                let tail = unsafe { atomic_u64_at(header_ptr, t_off).load(Ordering::Acquire) };
                let used = tail.wrapping_sub(head);
                if used > cap_u64 {
                    return Err(NexarError::DecodeFailed(format!(
                        "SHM {name} initial indices corrupt: used {used} > capacity {cap_u64}"
                    )));
                }
            }
            Ok(cap)
        })();
        // SAFETY: `header_ptr` was mapped with length `SHM_HEADER_LEN` above and is unmapped once.
        unsafe {
            let _ = munmap(header_ptr.as_ptr().cast(), SHM_HEADER_LEN);
        }
        result
    }
}

pub use crate::ipc::shm_fd::FRAME_HEADER_LEN;
pub use inner::MmapRegion;
