//! TCP listener wrapper for [`SeedServer`] with bounded concurrency and safe draining.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use nexar_core::{NexarError, Result};
use tokio::net::TcpListener;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::discovery::seed_server::{SeedServer, SeedServerConfig};

const ACCEPT_ERROR_BACKOFF: Duration = Duration::from_millis(25);
const MAX_FORMATION_DURATION: Duration = Duration::from_secs(365 * 24 * 60 * 60);
const MAX_CONNS_PER_IP: usize = 8;

struct PerIpGuard {
    ip: IpAddr,
    map: Arc<Mutex<HashMap<IpAddr, usize>>>,
}

impl PerIpGuard {
    fn try_acquire(
        map: Arc<Mutex<HashMap<IpAddr, usize>>>,
        ip: IpAddr,
        limit: usize,
    ) -> Option<Self> {
        let mut counts = map.lock().unwrap_or_else(PoisonError::into_inner);
        let entry = counts.entry(ip).or_insert(0);
        if *entry >= limit {
            return None;
        }
        *entry = entry.saturating_add(1);
        drop(counts);
        Some(Self { ip, map })
    }
}

impl Drop for PerIpGuard {
    fn drop(&mut self) {
        let mut counts = self.map.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(count) = counts.get_mut(&self.ip) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                counts.remove(&self.ip);
            }
        }
    }
}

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
        let active_per_ip: Arc<Mutex<HashMap<IpAddr, usize>>> =
            Arc::new(Mutex::new(HashMap::new()));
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
                    let (stream, peer) = match accepted {
                        Ok(pair) => pair,
                        Err(_) => {
                            tokio::time::sleep(ACCEPT_ERROR_BACKOFF).await;
                            continue;
                        }
                    };
                    let Some(ip_guard) = PerIpGuard::try_acquire(
                        Arc::clone(&active_per_ip),
                        peer.ip().to_canonical(),
                        MAX_CONNS_PER_IP,
                    ) else {
                        drop(stream);
                        continue;
                    };
                    let Ok(permit) = Arc::clone(&conn_sem).try_acquire_owned() else {
                        drop(ip_guard);
                        drop(stream);
                        continue;
                    };
                    let srv = Arc::clone(&self.server);
                    tasks.spawn(async move {
                        let _ip_guard = ip_guard;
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
