//! Safe `memfd`/tempfile creation, seal validation, and header encode/decode helpers for SHM rings.

use std::os::fd::OwnedFd;

use nexar_core::{NexarError, Result};
use rustix::fs::{FileType, fstat, ftruncate};

/// Magic header identifying Nexar shared-memory ring segments.
pub const SHM_MAGIC: [u8; 8] = *b"NXSHM001";
/// Wire format version for Nexar shared-memory ring segments.
pub const SHM_VERSION: u32 = 1;
/// Minimum ring capacity in bytes (64 KiB).
pub const MIN_RING_CAPACITY: usize = 64 * 1024;
/// Maximum ring capacity in bytes (256 MiB).
pub const MAX_RING_CAPACITY: usize = 256 * 1024 * 1024;
/// Encoded frame header size (`tag: u64`, `payload_len: u32`, `flags: u32`).
pub const FRAME_HEADER_LEN: usize = 16;
/// Immutable header cache line size (`0..64`).
pub const HEADER_INFO_LEN: usize = 64;
/// Byte size of the shared-memory header (five 64-byte cache lines).
pub const SHM_HEADER_LEN: usize = 320;

/// Validates that `cap` is a power of two within `MIN_RING_CAPACITY..=MAX_RING_CAPACITY`.
pub fn validate_ring_capacity(cap: usize) -> Result<()> {
    if !cap.is_power_of_two() || !(MIN_RING_CAPACITY..=MAX_RING_CAPACITY).contains(&cap) {
        return Err(NexarError::InvalidConfig(format!(
            "SHM ring capacity {cap} must be a power of two in {MIN_RING_CAPACITY}..={MAX_RING_CAPACITY}"
        )));
    }
    Ok(())
}

/// Computes `SHM_HEADER_LEN + 2 * ring_capacity` with overflow checking.
pub fn total_region_len(ring_capacity: usize) -> Result<usize> {
    ring_capacity
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_add(SHM_HEADER_LEN))
        .ok_or_else(|| NexarError::InvalidConfig("SHM region size overflow".into()))
}

/// Encodes the immutable 64-byte header info block.
#[must_use]
pub fn encode_header_info(ring_capacity: usize) -> [u8; HEADER_INFO_LEN] {
    let mut info = [0u8; HEADER_INFO_LEN];
    let header_len_u32 = u32::try_from(SHM_HEADER_LEN).unwrap_or(0);
    let cap_u64 = u64::try_from(ring_capacity).unwrap_or(0);
    if let Some(s) = info.get_mut(0..8) {
        s.copy_from_slice(&SHM_MAGIC);
    }
    if let Some(s) = info.get_mut(8..12) {
        s.copy_from_slice(&SHM_VERSION.to_le_bytes());
    }
    if let Some(s) = info.get_mut(12..16) {
        s.copy_from_slice(&header_len_u32.to_le_bytes());
    }
    if let Some(s) = info.get_mut(16..24) {
        s.copy_from_slice(&cap_u64.to_le_bytes());
    }
    info
}

/// Validates a 64-byte header info snapshot against `file_len` and returns the ring capacity.
pub fn decode_and_validate_header_info(
    info: &[u8; HEADER_INFO_LEN],
    file_len: u64,
) -> Result<usize> {
    let magic = info.get(0..8).unwrap_or(&[]);
    if magic != SHM_MAGIC {
        return Err(NexarError::DecodeFailed("invalid SHM magic header".into()));
    }
    let version = u32::from_le_bytes(read_arr4(info, 8)?);
    if version != SHM_VERSION {
        return Err(NexarError::DecodeFailed(format!(
            "unsupported SHM version {version}"
        )));
    }
    let header_len = u32::from_le_bytes(read_arr4(info, 12)?);
    if header_len != u32::try_from(SHM_HEADER_LEN).unwrap_or(0) {
        return Err(NexarError::DecodeFailed(format!(
            "unexpected SHM header_len {header_len}"
        )));
    }
    let cap_u64 = u64::from_le_bytes(read_arr8(info, 16)?);
    let cap = usize::try_from(cap_u64)
        .map_err(|_| NexarError::DecodeFailed("SHM ring capacity overflows usize".into()))?;
    validate_ring_capacity(cap)?;
    let required = u64::try_from(total_region_len(cap)?).unwrap_or(u64::MAX);
    if file_len < required {
        return Err(NexarError::DecodeFailed(format!(
            "SHM backing file too small: {file_len} < {required}"
        )));
    }
    Ok(cap)
}

/// Validates that `fd` is a regular file of at least `SHM_HEADER_LEN` bytes and shrink-sealed on Linux.
pub fn validate_backing_fd(fd: &OwnedFd) -> Result<u64> {
    let stat = fstat(fd).map_err(|err| NexarError::Io(err.into()))?;
    if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile {
        return Err(NexarError::DecodeFailed(
            "shared-memory fd is not a regular file".into(),
        ));
    }
    let file_len = u64::try_from(stat.st_size)
        .map_err(|_| NexarError::DecodeFailed("shared-memory fd has negative size".into()))?;
    let min_header = u64::try_from(SHM_HEADER_LEN).unwrap_or(u64::MAX);
    if file_len < min_header {
        return Err(NexarError::DecodeFailed(format!(
            "shared-memory fd too small: {file_len} < {SHM_HEADER_LEN}"
        )));
    }
    check_shrink_seal(fd)?;
    Ok(file_len)
}

/// Creates a sealed Linux `memfd` (or unlinked `0o600` temp file on non-Linux Unix) sized to `total_len`.
#[cfg(target_os = "linux")]
pub fn create_shm_fd(total_len: usize) -> Result<OwnedFd> {
    use rustix::fs::{MemfdFlags, SealFlags, fcntl_add_seals, memfd_create};

    let fd = memfd_create("nexar-shm", MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)
        .map_err(|err| NexarError::Io(err.into()))?;
    let len_u64 = u64::try_from(total_len).unwrap_or(u64::MAX);
    ftruncate(&fd, len_u64).map_err(|err| NexarError::Io(err.into()))?;
    fcntl_add_seals(&fd, SealFlags::SHRINK | SealFlags::GROW | SealFlags::SEAL)
        .map_err(|err| NexarError::Io(err.into()))?;
    Ok(fd)
}

/// Creates an unlinked `0o600` temp file sized to `total_len` on non-Linux Unix targets.
#[cfg(not(target_os = "linux"))]
pub fn create_shm_fd(total_len: usize) -> Result<OwnedFd> {
    use std::os::unix::fs::OpenOptionsExt;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("nexar-shm-{}-{seq}", std::process::id()));
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)?;
    let _ = std::fs::remove_file(&path);
    let fd: OwnedFd = file.into();
    let len_u64 = u64::try_from(total_len).unwrap_or(u64::MAX);
    ftruncate(&fd, len_u64).map_err(|err| NexarError::Io(err.into()))?;
    Ok(fd)
}

#[cfg(target_os = "linux")]
fn check_shrink_seal(fd: &OwnedFd) -> Result<()> {
    use rustix::fs::{SealFlags, fcntl_get_seals};

    match fcntl_get_seals(fd) {
        Ok(seals) if seals.contains(SealFlags::SHRINK) => Ok(()),
        Ok(_) | Err(_) => Err(NexarError::DecodeFailed(
            "shared memory fd must be a shrink-sealed memfd".into(),
        )),
    }
}

#[cfg(not(target_os = "linux"))]
fn check_shrink_seal(_fd: &OwnedFd) -> Result<()> {
    Ok(())
}

fn read_arr4(buf: &[u8], start: usize) -> Result<[u8; 4]> {
    buf.get(start..start.saturating_add(4))
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .ok_or_else(|| NexarError::DecodeFailed("SHM header snapshot truncated".into()))
}

fn read_arr8(buf: &[u8], start: usize) -> Result<[u8; 8]> {
    buf.get(start..start.saturating_add(8))
        .and_then(|s| <[u8; 8]>::try_from(s).ok())
        .ok_or_else(|| NexarError::DecodeFailed("SHM header snapshot truncated".into()))
}
