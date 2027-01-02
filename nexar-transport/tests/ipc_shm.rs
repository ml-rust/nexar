//! Integration tests for `nexar-transport::ipc::ShmBulkAccelerator`.

#![cfg(all(feature = "ipc", unix))]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use bytes::Bytes;
use nexar_core::{BulkAccelerator, NexarError};
use nexar_transport::{ShmBulkAccelerator, ShmRole};

const TEST_TIMEOUT: Duration = Duration::from_secs(10);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{seq}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::test]
async fn shm_bidirectional_wraparound_multi_mib() {
    let (creator, peer_fd) = ShmBulkAccelerator::create(64 * 1024).unwrap();
    let peer = ShmBulkAccelerator::from_fd(peer_fd, ShmRole::Peer).unwrap();
    assert_eq!(creator.name(), "shm-memfd");
    assert!(!creator.supports_zero_copy());

    let creator = Arc::new(creator);
    let peer = Arc::new(peer);
    let frames = 256usize;
    let payload_len = 8 * 1024; // 2 MiB total each way over a 64 KiB ring (32x wraparound)

    let c_tx = Arc::clone(&creator);
    let p_rx = Arc::clone(&peer);
    let p_tx = Arc::clone(&peer);
    let c_rx = Arc::clone(&creator);

    let send_a = tokio::spawn(async move {
        for i in 0..frames {
            let fill = u8::try_from(i & 0xFF).unwrap();
            let data = Bytes::from(vec![fill; payload_len]);
            c_tx.send_bulk(100 + i as u64, data).await.unwrap();
        }
    });
    let recv_a = tokio::spawn(async move {
        for i in 0..frames {
            let expected = u8::try_from(i & 0xFF).unwrap();
            let got = p_rx.recv_bulk(100 + i as u64, payload_len).await.unwrap();
            assert_eq!(got.len(), payload_len);
            assert!(got.iter().all(|&b| b == expected));
        }
    });
    let send_b = tokio::spawn(async move {
        for i in 0..frames {
            let fill = u8::try_from((i.wrapping_mul(3) + 7) & 0xFF).unwrap();
            let data = Bytes::from(vec![fill; payload_len]);
            p_tx.send_bulk(10_000 + i as u64, data).await.unwrap();
        }
    });
    let recv_b = tokio::spawn(async move {
        for i in 0..frames {
            let expected = u8::try_from((i.wrapping_mul(3) + 7) & 0xFF).unwrap();
            let got = c_rx
                .recv_bulk(10_000 + i as u64, payload_len)
                .await
                .unwrap();
            assert_eq!(got.len(), payload_len);
            assert!(got.iter().all(|&b| b == expected));
        }
    });

    tokio::time::timeout(TEST_TIMEOUT, async {
        send_a.await.unwrap();
        recv_a.await.unwrap();
        send_b.await.unwrap();
        recv_b.await.unwrap();
    })
    .await
    .expect("bidirectional SHM wraparound transfer timed out");
}

#[tokio::test]
async fn shm_tag_mismatch_and_max_len_preserve_frame() {
    let (creator, peer_fd) = ShmBulkAccelerator::create(64 * 1024).unwrap();
    let peer = ShmBulkAccelerator::from_fd(peer_fd, ShmRole::Peer).unwrap();

    let payload = Bytes::from(vec![0xAB; 128]);
    creator.send_bulk(42, payload.clone()).await.unwrap();

    // Oversized read leaves frame untouched.
    let err = peer.recv_bulk(42, 64).await;
    assert!(matches!(err, Err(NexarError::FrameTooLarge { .. })));

    // Tag mismatch leaves frame untouched.
    let err = peer.recv_bulk(99, 256).await;
    assert!(matches!(err, Err(NexarError::DecodeFailed(_))));

    // Subsequent matching read still receives the exact intact frame.
    let got = peer.recv_bulk(42, 256).await.unwrap();
    assert_eq!(got, payload);
}

#[tokio::test]
async fn shm_full_ring_backpressure_and_shutdown_wakes_peer() {
    let (creator, peer_fd) = ShmBulkAccelerator::create(64 * 1024).unwrap();
    let _peer = Arc::new(ShmBulkAccelerator::from_fd(peer_fd, ShmRole::Peer).unwrap());
    let creator = Arc::new(creator);

    // Fill half the 64 KiB ring so a 40 KiB frame cannot fit without draining.
    creator
        .send_bulk(1, Bytes::from(vec![0x11; 32 * 1024]))
        .await
        .unwrap();

    let blocked_tx = Arc::clone(&creator);
    let tx_task = tokio::spawn(async move {
        blocked_tx
            .send_bulk(2, Bytes::from(vec![0x22; 40 * 1024]))
            .await
    });

    let rx_empty = Arc::clone(&creator);
    let rx_empty_task = tokio::spawn(async move { rx_empty.recv_bulk(77, 1024).await });

    tokio::time::sleep(Duration::from_millis(20)).await;
    creator.shutdown().await.unwrap();

    assert!(matches!(tx_task.await.unwrap(), Err(NexarError::Closed)));
    assert!(matches!(
        rx_empty_task.await.unwrap(),
        Err(NexarError::Closed)
    ));
}

#[test]
fn shm_rejects_corrupt_truncated_unsealed_and_non_memfd_files() {
    let dir = TempDirGuard::new("nexar-shm-bad");

    // Truncated file.
    let truncated_path = dir.path().join("trunc.shm");
    std::fs::write(&truncated_path, b"NXSHM001").unwrap();
    let trunc_fd = std::fs::File::open(&truncated_path).unwrap().into();
    assert!(matches!(
        ShmBulkAccelerator::from_fd(trunc_fd, ShmRole::Peer),
        Err(NexarError::DecodeFailed(_))
    ));

    // Invalid magic.
    let bad_magic_path = dir.path().join("badmagic.shm");
    std::fs::write(&bad_magic_path, vec![0xFFu8; 512]).unwrap();
    let bad_fd = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&bad_magic_path)
        .unwrap()
        .into();
    assert!(matches!(
        ShmBulkAccelerator::from_fd(bad_fd, ShmRole::Peer),
        Err(NexarError::DecodeFailed(_))
    ));

    // Invalid ring capacity.
    assert!(matches!(
        ShmBulkAccelerator::create(1024),
        Err(NexarError::InvalidConfig(_))
    ));
    assert!(matches!(
        ShmBulkAccelerator::create(96 * 1024),
        Err(NexarError::InvalidConfig(_))
    ));

    // Regular non-memfd file with valid header bytes must be rejected on Linux (fail-closed seal check).
    #[cfg(target_os = "linux")]
    {
        use rustix::fs::{MemfdFlags, ftruncate, memfd_create};

        let regular_path = dir.path().join("valid-header-regular.shm");
        let mut raw = vec![0u8; 320 + 2 * 64 * 1024];
        raw[0..8].copy_from_slice(b"NXSHM001");
        raw[8..12].copy_from_slice(&1u32.to_le_bytes());
        raw[12..16].copy_from_slice(&320u32.to_le_bytes());
        raw[16..24].copy_from_slice(&(64u64 * 1024).to_le_bytes());
        std::fs::write(&regular_path, &raw).unwrap();
        let regular_fd = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&regular_path)
            .unwrap()
            .into();
        assert!(matches!(
            ShmBulkAccelerator::from_fd(regular_fd, ShmRole::Peer),
            Err(NexarError::DecodeFailed(_))
        ));

        // Unsealed Linux memfd must also be rejected.
        let unsealed = memfd_create(
            "nexar-unsealed-test",
            MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
        )
        .unwrap();
        ftruncate(&unsealed, (320 + 2 * 64 * 1024) as u64).unwrap();
        assert!(matches!(
            ShmBulkAccelerator::from_fd(unsealed, ShmRole::Peer),
            Err(NexarError::DecodeFailed(_))
        ));
    }
}
