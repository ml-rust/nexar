//! TCP listener wrapper for [`SeedServer`] with bounded concurrency and safe draining.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use nexar_core::{NexarError, Result};
use tokio::net::TcpListener;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::discovery::seed_server::{SeedServer, SeedServerConfig};

const ACCEPT_ERROR_BACKOFF: Duration = Duration::from_millis(25);
const MAX_FORMATION_DURATION: Duration = Duration::from_secs(365 * 24 * 60 * 60);

/// TCP-bound [`SeedServer`] ready to serve incoming worker bootstrap connections.
pub struct BoundSeedServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    server: Arc<SeedServer>,
}

impl BoundSeedServer {
    /// Binds a TCP listener on `addr` and initializes a [`SeedServer`].
    ///
    /// # Errors
    ///
    /// Returns config, auth, or socket bind errors.
    pub async fn bind_tcp(addr: SocketAddr, config: SeedServerConfig) -> Result<Self> {
        let server = Arc::new(SeedServer::new(config)?);
        let listener = TcpListener::bind(addr).await?;
        let local_addr = listener.local_addr()?;
        Ok(Self {
            listener,
            local_addr,
            server,
        })
    }

    /// Returns the local TCP socket address bound for bootstrap traffic.
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Returns a cloned handle to the underlying [`SeedServer`].
    #[must_use]
    pub fn server(&self) -> Arc<SeedServer> {
        Arc::clone(&self.server)
    }

    /// Accepts bootstrap connections until all expected workers receive membership or timeout.
    ///
    /// Caps concurrent bootstrap connections, reaps completed tasks continuously, backs off on
    /// transient accept errors, and drains remaining handlers under one shared `io_timeout`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Timeout`] if formation does not complete in time.
    pub async fn serve(self) -> Result<()> {
        let mut commit_rx = self.server.commit_rx.clone();
        let mut tasks = JoinSet::new();
        let max_conns = usize::try_from(self.server.expected_world_size)
            .unwrap_or(usize::MAX)
            .saturating_mul(4)
            .clamp(16, 1024);
        let conn_sem = Arc::new(Semaphore::new(max_conns));
        let capped_timeout = self.server.formation_timeout.min(MAX_FORMATION_DURATION);
        let deadline = tokio::time::Instant::now()
            .checked_add(capped_timeout)
            .unwrap_or_else(|| tokio::time::Instant::now() + MAX_FORMATION_DURATION);

        loop {
            while tasks.try_join_next().is_some() {}
            if commit_rx.borrow().is_some() {
                break;
            }
            tokio::select! {
                _ = tokio::time::sleep_until(deadline) => {
                    tasks.abort_all();
                    return Err(NexarError::Timeout {
                        stage: "seed_formation",
                        timeout_ms: u64::try_from(self.server.formation_timeout.as_millis()).unwrap_or(u64::MAX),
                    });
                }
                _ = commit_rx.changed() => {
                    if commit_rx.borrow().is_some() {
                        break;
                    }
                }
                _ = tasks.join_next(), if !tasks.is_empty() => {}
                accepted = self.listener.accept() => {
                    let (stream, _peer) = match accepted {
                        Ok(pair) => pair,
                        Err(_) => {
                            tokio::time::sleep(ACCEPT_ERROR_BACKOFF).await;
                            continue;
                        }
                    };
                    let Ok(permit) = Arc::clone(&conn_sem).try_acquire_owned() else {
                        drop(stream);
                        continue;
                    };
                    let srv = Arc::clone(&self.server);
                    tasks.spawn(async move {
                        let _permit = permit;
                        let _ = srv.handle_channel(Box::new(stream)).await;
                    });
                }
            }
        }

        let drain = tokio::time::timeout(self.server.io_timeout, async {
            while tasks.join_next().await.is_some() {}
        })
        .await;
        if drain.is_err() {
            tasks.abort_all();
        }
        Ok(())
    }
}
