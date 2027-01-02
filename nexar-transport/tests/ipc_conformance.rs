//! Integration and conformance tests for `nexar-transport::ipc` (`IpcTransport`).

#![cfg(all(feature = "ipc", unix))]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use nexar_core::{
    BindAddr, Connection, DialTarget, Endpoint, NexarError, Priority, Transport, TransportKind,
    TransportProfile,
};
use nexar_transport::{IpcPeerPolicy, IpcTransport};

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

fn current_uid() -> u32 {
    rustix::process::geteuid().as_raw()
}

fn current_gid() -> u32 {
    rustix::process::getegid().as_raw()
}

#[tokio::test]
async fn ipc_transport_conformance() {
    let dir = TempDirGuard::new("nexar-ipc-conf");
    let sock_path = dir.path().join("conf.sock");

    let transport = IpcTransport::new();
    assert_eq!(transport.kind(), TransportKind::Ipc);

    let ep = transport
        .bind(
            BindAddr::Unix(sock_path.clone()),
            TransportProfile::Datacenter,
        )
        .await
        .unwrap();
    assert_eq!(ep.transport_kind(), TransportKind::Ipc);

    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept(),
            transport.dial(DialTarget::Unix(sock_path), TransportProfile::Datacenter)
        )
    })
    .await
    .expect("IPC handshake timed out");

    let server = srv_res.unwrap();
    let client = cli_res.unwrap();

    assert_eq!(server.transport_kind(), TransportKind::Ipc);
    assert_eq!(client.transport_kind(), TransportKind::Ipc);

    nexar_sim::conformance::run_transport_conformance(server, client)
        .await
        .expect("IPC transport must pass full conformance suite");

    ep.close();
}

#[tokio::test]
async fn ipc_peer_cred_claims_and_mutual_policy_rejection() {
    let dir = TempDirGuard::new("nexar-ipc-cred");
    let uid = current_uid();
    let gid = current_gid();
    let pid = std::process::id();
    let wrong_uid = uid.wrapping_add(100_000);
    let wrong_gid = gid.wrapping_add(100_000);

    // 1. Verify SO_PEERCRED claims match current process.
    let ok_sock = dir.path().join("ok.sock");
    let ok_transport = IpcTransport::new().with_policy(IpcPeerPolicy::AllowUids(vec![uid]));
    let ep = ok_transport
        .bind_unix(&ok_sock, TransportProfile::Datacenter)
        .await
        .unwrap();
    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept_ipc(),
            ok_transport.dial_unix(&ok_sock, TransportProfile::Datacenter)
        )
    })
    .await
    .unwrap();
    let srv = srv_res.unwrap();
    let cli = cli_res.unwrap();
    for claims in [srv.peer_claims(), cli.peer_claims()] {
        assert_eq!(claims.os_uid, Some(uid));
        assert_eq!(claims.os_gid, Some(gid));
        assert_eq!(claims.os_pid, Some(pid));
        assert_eq!(
            claims
                .workload_id
                .as_ref()
                .map(ToString::to_string)
                .as_deref(),
            Some(format!("spiffe://local/ipc/uid/{uid}/gid/{gid}").as_str())
        );
    }
    ep.close();

    // 2. Server rejects client via AllowUids mismatch.
    let srv_reject_sock = dir.path().join("srv-reject.sock");
    let srv_reject = IpcTransport::new().with_policy(IpcPeerPolicy::AllowUids(vec![wrong_uid]));
    let cli_any = IpcTransport::new().with_policy(IpcPeerPolicy::Any);
    let ep = srv_reject
        .bind_unix(&srv_reject_sock, TransportProfile::Datacenter)
        .await
        .unwrap();
    let (srv_res, _cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept_ipc(),
            cli_any.dial_unix(&srv_reject_sock, TransportProfile::Datacenter)
        )
    })
    .await
    .unwrap();
    assert!(matches!(srv_res, Err(NexarError::AuthFailed(_))));
    ep.close();

    // 3. Client rejects server via AllowGids mismatch.
    let cli_reject_sock = dir.path().join("cli-reject.sock");
    let srv_any = IpcTransport::new().with_policy(IpcPeerPolicy::Any);
    let cli_reject = IpcTransport::new().with_policy(IpcPeerPolicy::AllowGids(vec![wrong_gid]));
    let ep = srv_any
        .bind_unix(&cli_reject_sock, TransportProfile::Datacenter)
        .await
        .unwrap();
    let (_srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept_ipc(),
            cli_reject.dial_unix(&cli_reject_sock, TransportProfile::Datacenter)
        )
    })
    .await
    .unwrap();
    assert!(matches!(cli_res, Err(NexarError::AuthFailed(_))));
    ep.close();
}

#[tokio::test]
async fn ipc_socket_mode_cleanup_and_refuses_regular_file_or_active_listener() {
    let dir = TempDirGuard::new("nexar-ipc-fs");

    // Default 0o600 mode and unlink on close.
    let default_sock = dir.path().join("default.sock");
    let default_transport = IpcTransport::new();
    let ep = default_transport
        .bind_unix(&default_sock, TransportProfile::Datacenter)
        .await
        .unwrap();
    let mode = std::fs::metadata(&default_sock)
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600);
    ep.close();
    assert!(!default_sock.exists());

    // Custom 0o660 mode and unlink on Drop.
    let custom_sock = dir.path().join("custom.sock");
    let custom_transport = IpcTransport::new().with_socket_mode(0o660);
    let ep = custom_transport
        .bind_unix(&custom_sock, TransportProfile::Datacenter)
        .await
        .unwrap();
    let mode = std::fs::metadata(&custom_sock)
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o660);
    drop(ep);
    assert!(!custom_sock.exists());

    // Second bind on an active listener must fail without unlinking the live socket.
    let live_sock = dir.path().join("live.sock");
    let live_ep = default_transport
        .bind_unix(&live_sock, TransportProfile::Datacenter)
        .await
        .unwrap();
    let dup_err = default_transport
        .bind_unix(&live_sock, TransportProfile::Datacenter)
        .await;
    assert!(matches!(dup_err, Err(NexarError::InvalidConfig(_))));
    assert!(live_sock.exists());
    // Confirm the original listener still accepts connections.
    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            live_ep.accept_ipc(),
            default_transport.dial_unix(&live_sock, TransportProfile::Datacenter)
        )
    })
    .await
    .unwrap();
    srv_res.unwrap().close(0, "ok");
    cli_res.unwrap().close(0, "ok");
    live_ep.close();
    assert!(!live_sock.exists());

    // Refuses to delete pre-existing regular file.
    let regular_file = dir.path().join("keep.txt");
    std::fs::write(&regular_file, b"important").unwrap();
    let err = default_transport
        .bind_unix(&regular_file, TransportProfile::Datacenter)
        .await;
    assert!(matches!(err, Err(NexarError::InvalidConfig(_))));
    assert_eq!(std::fs::read(&regular_file).unwrap(), b"important");

    // Non-Unix addresses return Unsupported.
    let sock_addr: std::net::SocketAddr = "127.0.0.1:4433".parse().unwrap();
    assert!(matches!(
        default_transport
            .bind(BindAddr::Socket(sock_addr), TransportProfile::Datacenter)
            .await,
        Err(NexarError::Unsupported { .. })
    ));
    assert!(matches!(
        default_transport
            .dial(
                DialTarget::Host {
                    host: "localhost".into(),
                    port: 4433
                },
                TransportProfile::Datacenter
            )
            .await,
        Err(NexarError::Unsupported { .. })
    ));
}

#[tokio::test]
async fn ipc_priority_preemption_p0_over_saturated_p5() {
    let dir = TempDirGuard::new("nexar-ipc-prio");
    let sock_path = dir.path().join("prio.sock");

    let transport = IpcTransport::new();
    let ep = transport
        .bind_unix(&sock_path, TransportProfile::Datacenter)
        .await
        .unwrap();

    let (srv_res, cli_res) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(
            ep.accept_ipc(),
            transport.dial_unix(&sock_path, TransportProfile::Datacenter)
        )
    })
    .await
    .unwrap();
    let srv: Arc<dyn Connection> = srv_res.unwrap();
    let cli: Arc<dyn Connection> = cli_res.unwrap();

    let mut p5_send = cli.open_uni(Priority::BULK).await.unwrap();
    let mut p5_recv = srv.accept_uni().await.unwrap();
    let mut p0_send = cli.open_uni(Priority::CONTROL).await.unwrap();
    let mut p0_recv = srv.accept_uni().await.unwrap();

    let chunk = Bytes::from(vec![0x5Au8; 16 * 1024]);
    let bulk_task = tokio::spawn(async move {
        for _ in 0..64 {
            p5_send.write_chunk(chunk.clone()).await.unwrap();
        }
        p5_send.finish().await.unwrap();
    });
    let bulk_recv_task = tokio::spawn(async move {
        let mut total = 0usize;
        while let Some(buf) = p5_recv.read_chunk(64 * 1024).await.unwrap() {
            total += buf.len();
        }
        total
    });

    let start = Instant::now();
    p0_send
        .write_chunk(Bytes::from_static(b"ctrl-ping"))
        .await
        .unwrap();
    let got = tokio::time::timeout(Duration::from_secs(2), p0_recv.read_chunk(64))
        .await
        .expect("P0 control frame timed out behind P5 bulk traffic")
        .unwrap()
        .unwrap();
    assert_eq!(got, Bytes::from_static(b"ctrl-ping"));
    assert!(start.elapsed() < Duration::from_secs(2));

    bulk_task.await.unwrap();
    assert_eq!(bulk_recv_task.await.unwrap(), 64 * 16 * 1024);
    ep.close();
}
