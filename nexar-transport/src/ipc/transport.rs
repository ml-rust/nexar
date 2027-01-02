//! Local Unix domain socket transport implementing `nexar_core::Transport` over `MuxConnection`.

use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use nexar_core::{
    BindAddr, BoxFuture, Connection, DialTarget, Endpoint, NexarError, PeerAddr, Result, Transport,
    TransportKind, TransportProfile, TransportTuning,
};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{Notify, mpsc};
use tokio::task::JoinHandle;

use crate::ipc::cred::{IpcPeerPolicy, claims_from_peer_cred, extract_peer_cred};
use crate::mux::MuxConnection;

const ACCEPT_QUEUE_CAPACITY: usize = 64;
const DEFAULT_SOCKET_MODE: u32 = 0o600;
const ACCEPT_ERROR_BACKOFF: Duration = Duration::from_millis(50);

fn is_fatal_accept_error(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::InvalidInput
            | std::io::ErrorKind::BrokenPipe
            | std::io::ErrorKind::NotConnected
    )
}

/// Local Unix domain socket IPC transport using OS `SO_PEERCRED` auth and [`MuxConnection`].
///
/// On multi-user hosts, place the socket inside a `0o700`-permissioned parent directory to
/// prevent path replacement or symlink attacks before binding.
#[derive(Debug, Clone)]
pub struct IpcTransport {
    policy: IpcPeerPolicy,
    socket_mode: u32,
    remove_stale: bool,
}

impl Default for IpcTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl IpcTransport {
    /// Creates an [`IpcTransport`] with `SameUid` policy, mode `0o600`, and stale socket cleanup.
    #[must_use]
    pub fn new() -> Self {
        Self {
            policy: IpcPeerPolicy::SameUid,
            socket_mode: DEFAULT_SOCKET_MODE,
            remove_stale: true,
        }
    }

    /// Sets the mutual peer credential authorization policy.
    #[must_use]
    pub fn with_policy(mut self, policy: IpcPeerPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Sets the filesystem permission mode applied to newly bound Unix sockets.
    #[must_use]
    pub const fn with_socket_mode(mut self, mode: u32) -> Self {
        self.socket_mode = mode;
        self
    }

    /// Controls whether a stale (unreachable) socket file at the bind path is unlinked before binding.
    #[must_use]
    pub const fn with_remove_stale(mut self, remove_stale: bool) -> Self {
        self.remove_stale = remove_stale;
        self
    }

    /// Returns the configured peer credential policy.
    #[must_use]
    pub const fn policy(&self) -> &IpcPeerPolicy {
        &self.policy
    }

    /// Returns the configured socket permission mode.
    #[must_use]
    pub const fn socket_mode(&self) -> u32 {
        self.socket_mode
    }

    /// Returns whether stale socket files are removed before binding.
    #[must_use]
    pub const fn remove_stale(&self) -> bool {
        self.remove_stale
    }

    /// Binds a listening [`IpcEndpoint`] at `path` using `profile`.
    ///
    /// Refuses to unlink any non-socket entry or any socket with an active listener, and applies
    /// `socket_mode` immediately after binding.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] for invalid tuning, non-socket entries, or active
    /// sockets, or [`NexarError::Io`] on bind/permission failures.
    pub async fn bind_unix(
        &self,
        path: impl AsRef<Path>,
        profile: TransportProfile,
    ) -> Result<IpcEndpoint> {
        let tuning = profile.tuning();
        tuning.validate()?;
        let path = path.as_ref().to_path_buf();
        prepare_socket_path(&path, self.remove_stale)?;

        let listener = UnixListener::bind(&path)?;
        let dev_ino = std::fs::symlink_metadata(&path)
            .ok()
            .map(|meta| (meta.dev(), meta.ino()));
        if let Err(err) =
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(self.socket_mode))
        {
            drop(listener);
            unlink_if_socket(&path, dev_ino);
            return Err(NexarError::Io(err));
        }

        let (tx, rx) = mpsc::channel(ACCEPT_QUEUE_CAPACITY);
        let driver = spawn_accept_driver(listener, path.clone(), self.policy.clone(), tuning, tx);
        Ok(IpcEndpoint {
            path,
            dev_ino,
            unlinked: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            close_notify: Arc::new(Notify::new()),
            accept_rx: tokio::sync::Mutex::new(rx),
            driver: Mutex::new(Some(driver)),
        })
    }

    /// Dials a Unix domain socket at `path`, authenticates the server via `SO_PEERCRED`, and
    /// returns the multiplexed [`MuxConnection`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] for invalid tuning, [`NexarError::ConnectionFailed`]
    /// if connect fails, or [`NexarError::AuthFailed`] if the server fails `policy`.
    pub async fn dial_unix(
        &self,
        path: impl AsRef<Path>,
        profile: TransportProfile,
    ) -> Result<Arc<MuxConnection>> {
        let tuning = profile.tuning();
        tuning.validate()?;
        let path = path.as_ref().to_path_buf();
        let stream =
            UnixStream::connect(&path)
                .await
                .map_err(|err| NexarError::ConnectionFailed {
                    target: format!("unix://{}", path.display()),
                    message: err.to_string(),
                })?;
        let cred = extract_peer_cred(&stream)?;
        let local_uid = rustix::process::geteuid().as_raw();
        self.policy.check(cred, local_uid)?;
        let claims = claims_from_peer_cred(cred);
        let local_addr = peer_addr_from_unix(&stream.local_addr());
        let remote_addr = PeerAddr::Unix(Some(path));
        MuxConnection::new(
            stream,
            claims,
            TransportKind::Ipc,
            local_addr,
            remote_addr,
            &tuning,
            true,
        )
    }
}

impl Transport for IpcTransport {
    fn kind(&self) -> TransportKind {
        TransportKind::Ipc
    }

    fn bind<'a>(
        &'a self,
        addr: BindAddr,
        profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Box<dyn Endpoint>>> {
        Box::pin(async move {
            let BindAddr::Unix(path) = addr else {
                return Err(NexarError::Unsupported {
                    feature: "non-unix bind address for IPC",
                });
            };
            Ok(Box::new(self.bind_unix(path, profile).await?) as Box<dyn Endpoint>)
        })
    }

    fn dial<'a>(
        &'a self,
        target: DialTarget,
        profile: TransportProfile,
    ) -> BoxFuture<'a, Result<Arc<dyn Connection>>> {
        Box::pin(async move {
            let DialTarget::Unix(path) = target else {
                return Err(NexarError::Unsupported {
                    feature: "non-unix dial target for IPC",
                });
            };
            let conn = self.dial_unix(path, profile).await?;
            Ok(conn as Arc<dyn Connection>)
        })
    }
}

/// Listening Unix domain socket endpoint implementing [`Endpoint`].
pub struct IpcEndpoint {
    path: PathBuf,
    dev_ino: Option<(u64, u64)>,
    unlinked: AtomicBool,
    closed: AtomicBool,
    close_notify: Arc<Notify>,
    accept_rx: tokio::sync::Mutex<mpsc::Receiver<Result<Arc<MuxConnection>>>>,
    driver: Mutex<Option<JoinHandle<()>>>,
}

impl std::fmt::Debug for IpcEndpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IpcEndpoint")
            .field("path", &self.path)
            .field("dev_ino", &self.dev_ino)
            .field("closed", &self.closed.load(Ordering::Acquire))
            .field("unlinked", &self.unlinked.load(Ordering::Acquire))
            .finish()
    }
}

impl IpcEndpoint {
    /// Returns the filesystem path of the bound Unix domain socket.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Accepts the next authenticated incoming connection as a concrete [`MuxConnection`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`] after [`Endpoint::close`], or [`NexarError::AuthFailed`]
    /// when a connecting peer fails the configured [`IpcPeerPolicy`].
    pub async fn accept_ipc(&self) -> Result<Arc<MuxConnection>> {
        let notified = self.close_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self.closed.load(Ordering::Acquire) {
            return Err(NexarError::Closed);
        }
        let mut rx = self.accept_rx.lock().await;
        if self.closed.load(Ordering::Acquire) {
            return Err(NexarError::Closed);
        }
        tokio::select! {
            biased;
            () = &mut notified => Err(NexarError::Closed),
            res = rx.recv() => res.unwrap_or(Err(NexarError::Closed)),
        }
    }

    fn cleanup_socket(&self) {
        if !self.unlinked.swap(true, Ordering::AcqRel) {
            unlink_if_socket(&self.path, self.dev_ino);
        }
    }
}

impl Endpoint for IpcEndpoint {
    fn transport_kind(&self) -> TransportKind {
        TransportKind::Ipc
    }

    fn local_addr(&self) -> PeerAddr {
        PeerAddr::Unix(Some(self.path.clone()))
    }

    fn accept(&self) -> BoxFuture<'_, Result<Arc<dyn Connection>>> {
        Box::pin(async move {
            let conn = self.accept_ipc().await?;
            Ok(conn as Arc<dyn Connection>)
        })
    }

    fn close(&self) {
        if let Some(handle) = self
            .driver
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            handle.abort();
        }
        self.closed.store(true, Ordering::Release);
        self.cleanup_socket();
        self.close_notify.notify_waiters();
    }
}

impl Drop for IpcEndpoint {
    fn drop(&mut self) {
        if let Some(handle) = self
            .driver
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            handle.abort();
        }
        self.cleanup_socket();
    }
}

fn spawn_accept_driver(
    listener: UnixListener,
    local_path: PathBuf,
    policy: IpcPeerPolicy,
    tuning: TransportTuning,
    tx: mpsc::Sender<Result<Arc<MuxConnection>>>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let local_uid = rustix::process::geteuid().as_raw();
        loop {
            let incoming = tokio::select! {
                () = tx.closed() => break,
                incoming = listener.accept() => incoming,
            };
            let (stream, remote_addr) = match incoming {
                Ok(pair) => pair,
                Err(err) => {
                    if is_fatal_accept_error(&err) || tx.is_closed() {
                        break;
                    }
                    tracing::warn!(error = %err, "transient IPC accept error; backing off");
                    tokio::select! {
                        () = tx.closed() => break,
                        () = tokio::time::sleep(ACCEPT_ERROR_BACKOFF) => {}
                    }
                    continue;
                }
            };
            let res = accept_one(
                stream,
                remote_addr,
                &local_path,
                &policy,
                local_uid,
                &tuning,
            );
            if res.is_ok() {
                if tx.send(res).await.is_err() {
                    break;
                }
            } else {
                let _ = tx.try_send(res);
            }
        }
    })
}

fn accept_one(
    stream: UnixStream,
    remote_addr: tokio::net::unix::SocketAddr,
    local_path: &Path,
    policy: &IpcPeerPolicy,
    local_uid: u32,
    tuning: &TransportTuning,
) -> Result<Arc<MuxConnection>> {
    let cred = extract_peer_cred(&stream)?;
    policy.check(cred, local_uid)?;
    let claims = claims_from_peer_cred(cred);
    let remote = PeerAddr::Unix(remote_addr.as_pathname().map(Path::to_path_buf));
    let local = PeerAddr::Unix(Some(local_path.to_path_buf()));
    MuxConnection::new(
        stream,
        claims,
        TransportKind::Ipc,
        local,
        remote,
        tuning,
        false,
    )
}

fn peer_addr_from_unix(addr: &std::io::Result<tokio::net::unix::SocketAddr>) -> PeerAddr {
    let path = addr
        .as_ref()
        .ok()
        .and_then(|a| a.as_pathname().map(Path::to_path_buf));
    PeerAddr::Unix(path)
}

fn prepare_socket_path(path: &Path, remove_stale: bool) -> Result<()> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(NexarError::Io(err)),
    };
    if !meta.file_type().is_socket() {
        return Err(NexarError::InvalidConfig(format!(
            "refusing to bind IPC socket over non-socket path '{}'",
            path.display()
        )));
    }
    if !remove_stale {
        return Err(NexarError::InvalidConfig(format!(
            "IPC socket path '{}' already exists and remove_stale is false",
            path.display()
        )));
    }
    // Probe before unlinking so we never clobber an active listener socket.
    match std::os::unix::net::UnixStream::connect(path) {
        Ok(_) => {
            return Err(NexarError::InvalidConfig(format!(
                "unix socket '{}' is already active",
                path.display()
            )));
        }
        Err(err) if err.kind() == std::io::ErrorKind::ConnectionRefused => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(NexarError::Io(err)),
    }
    std::fs::remove_file(path)?;
    Ok(())
}

fn unlink_if_socket(path: &Path, expected_dev_ino: Option<(u64, u64)>) {
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_socket()
    {
        if let Some((dev, ino)) = expected_dev_ino
            && (meta.dev() != dev || meta.ino() != ino)
        {
            return;
        }
        let _ = std::fs::remove_file(path);
    }
}
