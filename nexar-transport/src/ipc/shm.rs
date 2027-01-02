//! Lock-free SPSC shared-memory ring and `BulkAccelerator` implementation.

use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use bytes::Bytes;
use nexar_core::{BoxFuture, BulkAccelerator, NexarError, Result};
use tokio::sync::Notify;

use crate::ipc::shm_mem::{FRAME_HEADER_LEN, MmapRegion};

const INITIAL_BACKOFF: Duration = Duration::from_micros(50);
const MAX_BACKOFF: Duration = Duration::from_millis(1);
const SPIN_YIELDS: u32 = 8;

/// Role selecting which shared-memory ring direction this endpoint owns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShmRole {
    /// Segment creator: produces on `ring_a`, consumes on `ring_b`.
    Creator,
    /// Attached peer: produces on `ring_b`, consumes on `ring_a`.
    Peer,
}

/// Lock-free single-producer single-consumer frame ring inside a mapped shared-memory region.
///
/// Intentionally not `Clone` so callers cannot duplicate ring handles and bypass SPSC locks.
pub struct ShmRing {
    region: Arc<MmapRegion>,
    ring_idx: usize,
    capacity: usize,
}

impl std::fmt::Debug for ShmRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShmRing")
            .field("ring_idx", &self.ring_idx)
            .field("capacity", &self.capacity)
            .field("closed", &self.is_closed())
            .finish()
    }
}

impl ShmRing {
    fn new(region: Arc<MmapRegion>, ring_idx: usize) -> Self {
        let capacity = region.ring_capacity();
        Self {
            region,
            ring_idx,
            capacity,
        }
    }

    /// Returns the immutable capacity of this ring in bytes.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns `true` if either peer has closed this ring.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.region
            .ring_closed(self.ring_idx)
            .load(Ordering::Acquire)
            != 0
    }

    /// Marks this ring as closed so blocked producers and consumers return [`NexarError::Closed`].
    pub fn close(&self) {
        self.region
            .ring_closed(self.ring_idx)
            .store(1, Ordering::Release);
    }

    /// Attempts to push one tagged frame without blocking.
    ///
    /// Returns `Ok(true)` if written, `Ok(false)` if insufficient space is available, or an error
    /// if the ring is closed, oversized, or corrupted.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`], [`NexarError::FrameTooLarge`], or [`NexarError::DecodeFailed`].
    pub fn try_push_frame(&self, tag: u64, payload: &[u8]) -> Result<bool> {
        if self.is_closed() {
            return Err(NexarError::Closed);
        }
        let payload_len_u32 =
            u32::try_from(payload.len()).map_err(|_| NexarError::FrameTooLarge {
                len: u64::try_from(payload.len()).unwrap_or(u64::MAX),
                max: u64::from(u32::MAX),
            })?;
        let frame_len = FRAME_HEADER_LEN.checked_add(payload.len()).ok_or_else(|| {
            NexarError::FrameTooLarge {
                len: u64::MAX,
                max: u64::try_from(self.capacity).unwrap_or(u64::MAX),
            }
        })?;
        if frame_len > self.capacity {
            return Err(NexarError::FrameTooLarge {
                len: u64::try_from(frame_len).unwrap_or(u64::MAX),
                max: u64::try_from(self.capacity).unwrap_or(u64::MAX),
            });
        }

        let head = self.region.ring_head(self.ring_idx).load(Ordering::Acquire);
        let tail = self.region.ring_tail(self.ring_idx).load(Ordering::Relaxed);
        let cap_u64 = u64::try_from(self.capacity).unwrap_or(0);
        let used = tail.wrapping_sub(head);
        if used > cap_u64 {
            return Err(NexarError::DecodeFailed(format!(
                "SHM ring indices corrupted on push: used {used} > capacity {cap_u64}"
            )));
        }
        let free = cap_u64.saturating_sub(used);
        let frame_len_u64 = u64::try_from(frame_len).unwrap_or(u64::MAX);
        if free < frame_len_u64 {
            return Ok(false);
        }

        let mut header = [0u8; FRAME_HEADER_LEN];
        if let Some(slot) = header.get_mut(0..8) {
            slot.copy_from_slice(&tag.to_le_bytes());
        }
        if let Some(slot) = header.get_mut(8..12) {
            slot.copy_from_slice(&payload_len_u32.to_le_bytes());
        }
        if let Some(slot) = header.get_mut(12..16) {
            slot.copy_from_slice(&0u32.to_le_bytes());
        }

        let write_pos = usize::try_from(tail & cap_u64.wrapping_sub(1)).unwrap_or(0);
        self.region
            .write_ring_bytes(self.ring_idx, write_pos, &header);
        let payload_pos = write_pos.wrapping_add(FRAME_HEADER_LEN);
        self.region
            .write_ring_bytes(self.ring_idx, payload_pos, payload);
        self.region
            .ring_tail(self.ring_idx)
            .store(tail.wrapping_add(frame_len_u64), Ordering::Release);
        Ok(true)
    }

    /// Attempts to pop one tagged frame without blocking.
    ///
    /// When `expected_tag` is `Some(tag)` and the queued frame carries a different tag, leaves the
    /// ring head untouched and returns [`NexarError::DecodeFailed`]. Non-zero header flags and
    /// oversized payloads also leave the ring head untouched.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`], [`NexarError::FrameTooLarge`], or [`NexarError::DecodeFailed`].
    pub fn try_pop_frame(
        &self,
        expected_tag: Option<u64>,
        max_len: usize,
    ) -> Result<Option<(u64, Bytes)>> {
        let head = self.region.ring_head(self.ring_idx).load(Ordering::Relaxed);
        let tail = self.region.ring_tail(self.ring_idx).load(Ordering::Acquire);
        let cap_u64 = u64::try_from(self.capacity).unwrap_or(0);
        let used = tail.wrapping_sub(head);
        if used > cap_u64 {
            return Err(NexarError::DecodeFailed(format!(
                "SHM ring indices corrupted on pop: used {used} > capacity {cap_u64}"
            )));
        }
        let header_len_u64 = u64::try_from(FRAME_HEADER_LEN).unwrap_or(0);
        if used < header_len_u64 {
            if self.is_closed() {
                return Err(NexarError::Closed);
            }
            return Ok(None);
        }

        let read_pos = usize::try_from(head & cap_u64.wrapping_sub(1)).unwrap_or(0);
        let mut header = [0u8; FRAME_HEADER_LEN];
        self.region
            .read_ring_bytes(self.ring_idx, read_pos, &mut header);

        let tag = u64::from_le_bytes(read_array_8(&header, 0)?);
        let payload_len =
            usize::try_from(u32::from_le_bytes(read_array_4(&header, 8)?)).map_err(|_| {
                NexarError::DecodeFailed("SHM frame payload_len overflows usize".into())
            })?;
        let flags = u32::from_le_bytes(read_array_4(&header, 12)?);
        if flags != 0 {
            return Err(NexarError::DecodeFailed(format!(
                "non-zero SHM frame flags: {flags:#x}"
            )));
        }
        let frame_len = FRAME_HEADER_LEN
            .checked_add(payload_len)
            .ok_or_else(|| NexarError::DecodeFailed("SHM frame length overflow".into()))?;
        let frame_len_u64 = u64::try_from(frame_len).unwrap_or(u64::MAX);
        if frame_len_u64 > used || frame_len > self.capacity {
            return Err(NexarError::DecodeFailed(format!(
                "SHM frame length {frame_len} exceeds buffered bytes {used} or capacity {}",
                self.capacity
            )));
        }
        if let Some(expected) = expected_tag
            && tag != expected
        {
            return Err(NexarError::DecodeFailed(format!(
                "SHM tag mismatch: expected {expected}, got {tag}"
            )));
        }
        if payload_len > max_len {
            return Err(NexarError::FrameTooLarge {
                len: u64::try_from(payload_len).unwrap_or(u64::MAX),
                max: u64::try_from(max_len).unwrap_or(u64::MAX),
            });
        }

        let mut payload = vec![0u8; payload_len];
        let payload_pos = read_pos.wrapping_add(FRAME_HEADER_LEN);
        self.region
            .read_ring_bytes(self.ring_idx, payload_pos, &mut payload);
        self.region
            .ring_head(self.ring_idx)
            .store(head.wrapping_add(frame_len_u64), Ordering::Release);
        Ok(Some((tag, Bytes::from(payload))))
    }
}

/// Shared-memory lock-free bulk data-plane accelerator.
///
/// Uses sealed `memfd` segments on Linux and falls back to an unlinked `0o600` temp file under
/// `std::env::temp_dir()` on other Unix platforms. Data is transferred through a direct atomic ring
/// buffer and copied into/out of [`Bytes`], so [`BulkAccelerator::supports_zero_copy`] reports
/// `false`.
pub struct ShmBulkAccelerator {
    region: Arc<MmapRegion>,
    tx_ring: ShmRing,
    rx_ring: ShmRing,
    tx_lock: tokio::sync::Mutex<()>,
    rx_lock: tokio::sync::Mutex<()>,
    shutdown: Arc<AtomicBool>,
    shutdown_notify: Arc<Notify>,
}

impl std::fmt::Debug for ShmBulkAccelerator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShmBulkAccelerator")
            .field("tx_ring", &self.tx_ring)
            .field("rx_ring", &self.rx_ring)
            .field("shutdown", &self.shutdown.load(Ordering::Acquire))
            .finish()
    }
}

impl ShmBulkAccelerator {
    /// Creates a new [`ShmBulkAccelerator`] in [`ShmRole::Creator`] mode with two rings of
    /// `ring_capacity` bytes each.
    ///
    /// Returns the accelerator and a duplicated `CLOEXEC` file descriptor for the peer to pass
    /// to [`Self::from_fd`] with [`ShmRole::Peer`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] for invalid ring sizes or [`NexarError::Io`] on OS
    /// failures.
    pub fn create(ring_capacity: usize) -> Result<(Self, OwnedFd)> {
        let (region, peer_fd) = MmapRegion::create(ring_capacity)?;
        Ok((
            Self::from_region(Arc::new(region), ShmRole::Creator),
            peer_fd,
        ))
    }

    /// Attaches to an existing shared-memory file descriptor using `role`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::DecodeFailed`] for invalid, truncated, or unsealed segments.
    pub fn from_fd(fd: OwnedFd, role: ShmRole) -> Result<Self> {
        let region = MmapRegion::from_fd(fd)?;
        Ok(Self::from_region(Arc::new(region), role))
    }

    /// Duplicates the backing shared-memory file descriptor with `FD_CLOEXEC`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Io`] if duplicating the descriptor fails.
    pub fn try_clone_fd(&self) -> Result<OwnedFd> {
        self.region.try_clone_fd()
    }

    fn from_region(region: Arc<MmapRegion>, role: ShmRole) -> Self {
        let (tx_idx, rx_idx) = match role {
            ShmRole::Creator => (0, 1),
            ShmRole::Peer => (1, 0),
        };
        let tx_ring = ShmRing::new(Arc::clone(&region), tx_idx);
        let rx_ring = ShmRing::new(Arc::clone(&region), rx_idx);
        Self {
            region,
            tx_ring,
            rx_ring,
            tx_lock: tokio::sync::Mutex::new(()),
            rx_lock: tokio::sync::Mutex::new(()),
            shutdown: Arc::new(AtomicBool::new(false)),
            shutdown_notify: Arc::new(Notify::new()),
        }
    }

    fn trigger_shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
        self.tx_ring.close();
        self.rx_ring.close();
        self.shutdown_notify.notify_waiters();
    }

    async fn wait_step(&self, spins: &mut u32, backoff: &mut Duration) -> Result<()> {
        if self.shutdown.load(Ordering::Acquire) {
            return Err(NexarError::Closed);
        }
        if *spins < SPIN_YIELDS {
            *spins = spins.saturating_add(1);
            tokio::task::yield_now().await;
            return Ok(());
        }
        let notified = self.shutdown_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self.shutdown.load(Ordering::Acquire) {
            return Err(NexarError::Closed);
        }
        tokio::select! {
            biased;
            () = &mut notified => Err(NexarError::Closed),
            () = tokio::time::sleep(*backoff) => {
                *backoff = (*backoff * 2).min(MAX_BACKOFF);
                Ok(())
            }
        }
    }
}

impl Drop for ShmBulkAccelerator {
    fn drop(&mut self) {
        self.trigger_shutdown();
    }
}

impl BulkAccelerator for ShmBulkAccelerator {
    fn name(&self) -> &'static str {
        "shm-memfd"
    }

    fn supports_zero_copy(&self) -> bool {
        false
    }

    fn send_bulk<'a>(&'a self, tag: u64, data: Bytes) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let _guard = self.tx_lock.lock().await;
            let mut spins = 0u32;
            let mut backoff = INITIAL_BACKOFF;
            loop {
                if self.shutdown.load(Ordering::Acquire) {
                    return Err(NexarError::Closed);
                }
                if self.tx_ring.try_push_frame(tag, &data)? {
                    return Ok(());
                }
                self.wait_step(&mut spins, &mut backoff).await?;
            }
        })
    }

    fn recv_bulk<'a>(&'a self, tag: u64, max_len: usize) -> BoxFuture<'a, Result<Bytes>> {
        Box::pin(async move {
            let _guard = self.rx_lock.lock().await;
            let mut spins = 0u32;
            let mut backoff = INITIAL_BACKOFF;
            loop {
                if self.shutdown.load(Ordering::Acquire) {
                    return Err(NexarError::Closed);
                }
                if let Some((_got_tag, payload)) = self.rx_ring.try_pop_frame(Some(tag), max_len)? {
                    return Ok(payload);
                }
                self.wait_step(&mut spins, &mut backoff).await?;
            }
        })
    }

    fn shutdown(&self) -> BoxFuture<'_, Result<()>> {
        Box::pin(async move {
            self.trigger_shutdown();
            Ok(())
        })
    }
}

fn read_array_8(buf: &[u8], start: usize) -> Result<[u8; 8]> {
    let slice = buf
        .get(start..start.saturating_add(8))
        .ok_or_else(|| NexarError::DecodeFailed("SHM frame header truncated".into()))?;
    slice
        .try_into()
        .map_err(|_| NexarError::DecodeFailed("SHM frame header truncated".into()))
}

fn read_array_4(buf: &[u8], start: usize) -> Result<[u8; 4]> {
    let slice = buf
        .get(start..start.saturating_add(4))
        .ok_or_else(|| NexarError::DecodeFailed("SHM frame header truncated".into()))?;
    slice
        .try_into()
        .map_err(|_| NexarError::DecodeFailed("SHM frame header truncated".into()))
}
