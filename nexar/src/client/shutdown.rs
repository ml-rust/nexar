//! Graceful shutdown of a rank's peer connections.
//!
//! Closing a QUIC connection discards stream data the peer has not
//! acknowledged. A rank therefore closes a connection only after the peer
//! signals that it is done too:
//!
//! 1. Each side shuts down its TCP sidecar writer (flush, TLS `close_notify`, FIN).
//! 2. Each side opens a bidirectional stream and writes one `DONE` byte.
//! 3. Each side waits for the peer's `DONE` byte, or for the peer to close the
//!    connection on purpose. Either means the peer read everything it needs.
//!    Any other byte, an early finish, or a stream reset is an error.
//! 4. Each side closes the connection and waits until the endpoint sends the close.

use crate::client::NexarClient;
use crate::error::{NexarError, Result};
use crate::transport::TaggedBulkTransport;
use crate::types::Rank;
use quinn::{ConnectionError, VarInt};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::time::Instant;

/// Close code of a connection after a completed shutdown.
pub(crate) const SHUTDOWN_CODE: u32 = 0x4e58_0001;
/// Close code of a connection whose last client dropped without `shutdown`.
pub(crate) const DROP_CODE: u32 = 0x4e58_0002;
/// The byte that says "this side is done".
const DONE: u8 = 0xD0;
/// Spanning-tree barrier bytes used in sparse topologies so no relay link
/// closes while another rank is still finishing its last operation.
const RELEASE_UP: u8 = 0xD1;
const RELEASE_DOWN: u8 = 0xD2;
/// Longest wait for close frames to leave the endpoint.
const CLOSE_FLUSH: Duration = Duration::from_secs(1);

/// A peer's original rank, its connection, and its sidecar, if any.
type ShutdownPeer = (
    Rank,
    quinn::Connection,
    Option<Arc<dyn TaggedBulkTransport>>,
);

/// The connections and endpoints that a root client and every client derived
/// from it (split, rebuilt) share. The last owner to drop closes them.
#[derive(Default)]
pub(crate) struct MeshOwner {
    conns: Mutex<Vec<quinn::Connection>>,
    endpoints: Mutex<Vec<quinn::Endpoint>>,
    monitors: Mutex<Vec<tokio::task::AbortHandle>>,
}

impl MeshOwner {
    /// Register a connection to close with this mesh.
    pub(crate) fn add_conn(&self, conn: quinn::Connection) {
        self.conns
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(conn);
    }

    /// Keep `endpoint` alive as long as the mesh.
    pub(crate) fn add_endpoint(&self, endpoint: quinn::Endpoint) {
        self.endpoints
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(endpoint);
    }

    /// Run the heartbeat task `monitor` as long as the mesh.
    pub(crate) fn add_monitor(&self, monitor: tokio::task::AbortHandle) {
        self.monitors
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(monitor);
    }

    fn stop_monitors(&self) {
        let mut monitors = self.monitors.lock().unwrap_or_else(|p| p.into_inner());
        for monitor in monitors.drain(..) {
            monitor.abort();
        }
    }

    fn endpoints(&self) -> Vec<quinn::Endpoint> {
        self.endpoints
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }
}

impl Drop for MeshOwner {
    /// Best effort and non-blocking: close every connection at once. Unlike
    /// [`NexarClient::shutdown`], this can discard data the peers did not acknowledge.
    fn drop(&mut self) {
        self.stop_monitors();
        let conns = self.conns.get_mut().unwrap_or_else(|p| p.into_inner());
        for conn in conns.iter() {
            conn.close(VarInt::from_u32(DROP_CODE), b"client dropped");
        }
    }
}

impl NexarClient {
    /// Shut down with the barrier timeout from this client's config.
    ///
    /// See [`NexarClient::shutdown_with_timeout`].
    pub async fn shutdown(self) -> Result<()> {
        let timeout = self.config.barrier_timeout;
        self.shutdown_with_timeout(timeout).await
    }

    /// Close every peer connection without losing data in flight.
    ///
    /// Every rank calls it after its last send and recv. It returns once each
    /// direct peer also called it, or closed its side on purpose. Data this
    /// rank sent before the call reaches every peer that is still running.
    ///
    /// Call it once per process, on the root client or the client that
    /// replaced it. Communicators split from this client stop working.
    ///
    /// On timeout every connection is closed anyway, and the call returns
    /// [`NexarError::ShutdownIncomplete`] naming the peers that did not finish.
    /// A peer that answers with anything but the `DONE` byte, finishes or
    /// resets its stream first, or loses the connection without closing it
    /// also lands in that error.
    pub async fn shutdown_with_timeout(self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        // A peer that closes during shutdown is not a failure.
        self.mesh.stop_monitors();

        let peers: Vec<ShutdownPeer> = self
            .peers
            .iter()
            .map(|(&rank, peer)| {
                let sidecar = peer
                    .extension::<Arc<dyn TaggedBulkTransport>>()
                    .ok()
                    .flatten()
                    .map(|t| Arc::clone(&*t));
                (rank, peer.conn.clone(), sidecar)
            })
            .collect();

        let sparse = self.routing_table.is_some();
        let results = if sparse {
            let mut exchanged =
                futures::future::join_all(peers.iter().map(|(rank, conn, sidecar)| {
                    let sidecar = sidecar.clone();
                    let conn = conn.clone();
                    let rank = *rank;
                    async move {
                        if let Some(sidecar) = sidecar
                            && let Err(e) = sidecar.shutdown().await
                        {
                            tracing::debug!(peer = rank, "sidecar shutdown: {e}");
                        }
                        let done = tokio::time::timeout_at(deadline, open_done(&conn)).await;
                        (rank, conn, done)
                    }
                }))
                .await;

            let mut streams = std::collections::HashMap::new();
            let mut out = Vec::with_capacity(exchanged.len());
            let mut all_ok = true;
            for (rank, conn, done) in exchanged.drain(..) {
                let resolved = self.resolve_rank(rank);
                match done {
                    Ok(Ok(Some(pair))) => {
                        streams.insert(rank, pair);
                        out.push((resolved, Ok(Ok(()))));
                    }
                    Ok(Ok(None)) => {
                        out.push((resolved, Ok(Ok(()))));
                    }
                    Ok(Err(e)) => {
                        all_ok = false;
                        out.push((resolved, Ok(Err(e))));
                    }
                    Err(e) => {
                        all_ok = false;
                        out.push((resolved, Err(e)));
                    }
                }
                let _ = conn;
            }

            if all_ok {
                let tree = crate::cluster::sparse::build_spanning_tree(
                    &self.config.topology,
                    0,
                    self.world_size,
                );
                let parent = tree.parent.get(&self.rank).copied();
                let children = tree.children.get(&self.rank).cloned().unwrap_or_default();
                if let Some((failed_rank, err)) =
                    tree_release(parent, &children, &mut streams, deadline).await
                {
                    let resolved = self.resolve_rank(failed_rank);
                    if let Some(entry) = out.iter_mut().find(|(r, _)| *r == resolved) {
                        entry.1 = err;
                    }
                }
            }

            for (_, (mut send, _)) in streams {
                let _ = send.finish();
            }
            for (_, conn, _) in &peers {
                conn.close(VarInt::from_u32(SHUTDOWN_CODE), b"shutdown");
            }
            out
        } else {
            futures::future::join_all(peers.into_iter().map(|(rank, conn, sidecar)| {
                let resolved = self.resolve_rank(rank);
                async move {
                    if let Some(sidecar) = sidecar
                        && let Err(e) = sidecar.shutdown().await
                    {
                        tracing::debug!(peer = resolved, "sidecar shutdown: {e}");
                    }
                    let done = tokio::time::timeout_at(deadline, exchange_done(&conn)).await;
                    conn.close(VarInt::from_u32(SHUTDOWN_CODE), b"shutdown");
                    (resolved, done)
                }
            }))
            .await
        };

        let flush_until = deadline.min(Instant::now() + CLOSE_FLUSH);
        let endpoints = self.mesh.endpoints();
        let idle = futures::future::join_all(endpoints.iter().map(|e| e.wait_idle()));
        let _ = tokio::time::timeout_at(flush_until, idle).await;

        let mut timed_out = Vec::new();
        let mut disconnected = Vec::new();
        let mut bad_signal = Vec::new();
        for (rank, done) in results {
            match done {
                Err(_) => timed_out.push(rank),
                Ok(Err(DoneError::Lost(e))) => {
                    tracing::warn!(peer = rank, "shutdown: peer disconnected first: {e}");
                    disconnected.push(rank);
                }
                Ok(Err(e @ DoneError::BadSignal(_))) => {
                    tracing::warn!(peer = rank, "shutdown: {e}");
                    bad_signal.push(rank);
                }
                Ok(Ok(())) => {}
            }
        }
        if timed_out.is_empty() && disconnected.is_empty() && bad_signal.is_empty() {
            return Ok(());
        }
        timed_out.sort();
        disconnected.sort();
        bad_signal.sort();
        Err(NexarError::ShutdownIncomplete {
            timed_out,
            disconnected,
            bad_signal,
            timeout_ms: timeout.as_millis() as u64,
        })
    }
}

/// Why a peer's `DONE` exchange did not complete.
#[derive(Debug)]
enum DoneError {
    /// The connection was lost without an application close.
    Lost(ConnectionError),
    /// The peer answered, but not with exactly one `DONE` byte.
    BadSignal(String),
}

impl std::fmt::Display for DoneError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DoneError::Lost(e) => write!(f, "connection lost: {e}"),
            DoneError::BadSignal(detail) => write!(f, "bad DONE signal: {detail}"),
        }
    }
}

async fn read_signal(
    recv: &mut quinn::RecvStream,
    expected: u8,
) -> std::result::Result<(), DoneError> {
    let mut byte = [0u8; 1];
    match recv.read_exact(&mut byte).await {
        Ok(()) if byte[0] == expected => Ok(()),
        Ok(()) => Err(DoneError::BadSignal(format!(
            "expected byte {expected:#04x}, got {:#04x}",
            byte[0]
        ))),
        Err(quinn::ReadExactError::ReadError(quinn::ReadError::ConnectionLost(e))) => {
            Err(DoneError::Lost(e))
        }
        Err(quinn::ReadExactError::FinishedEarly(_)) => Err(DoneError::BadSignal(
            "stream finished before the DONE byte".into(),
        )),
        Err(quinn::ReadExactError::ReadError(quinn::ReadError::Reset(code))) => Err(
            DoneError::BadSignal(format!("stream reset with code {code}")),
        ),
        Err(quinn::ReadExactError::ReadError(e)) => {
            Err(DoneError::BadSignal(format!("read error: {e}")))
        }
    }
}

/// Exchange `DONE` on a bi stream and keep both halves open for a sparse
/// spanning-tree release before closing the QUIC connection.
async fn open_done(
    conn: &quinn::Connection,
) -> std::result::Result<Option<(quinn::SendStream, quinn::RecvStream)>, DoneError> {
    let signal = async {
        let (mut send, _recv) = conn.open_bi().await?;
        let _ = send.write_all(&[DONE]).await;
        Ok::<_, ConnectionError>(send)
    };
    let answer = async {
        let (_send, mut recv) = conn.accept_bi().await.map_err(DoneError::Lost)?;
        read_signal(&mut recv, DONE).await?;
        Ok(recv)
    };
    let (signaled, answered) = tokio::join!(signal, answer);
    match (answered, signaled.map_err(DoneError::Lost)) {
        (Ok(recv), Ok(send)) => Ok(Some((send, recv))),
        (Err(DoneError::Lost(ConnectionError::ApplicationClosed(_))), _)
        | (_, Err(DoneError::Lost(ConnectionError::ApplicationClosed(_)))) => Ok(None),
        (Err(e), _) | (_, Err(e)) => Err(e),
    }
}

/// Coordinate a cluster-wide release over the spanning tree so no connection
/// closes while a relayed message is still in flight to another rank.
async fn tree_release(
    parent: Option<Rank>,
    children: &[Rank],
    streams: &mut std::collections::HashMap<Rank, (quinn::SendStream, quinn::RecvStream)>,
    deadline: Instant,
) -> Option<(
    Rank,
    std::result::Result<std::result::Result<(), DoneError>, tokio::time::error::Elapsed>,
)> {
    // Up-phase: wait for RELEASE_UP from every tree child.
    for &child in children {
        let Some((_, recv)) = streams.get_mut(&child) else {
            continue;
        };
        match tokio::time::timeout_at(deadline, read_signal(recv, RELEASE_UP)).await {
            Ok(Ok(())) | Ok(Err(DoneError::Lost(ConnectionError::ApplicationClosed(_)))) => {}
            other => return Some((child, other)),
        }
    }
    // Non-root: forward RELEASE_UP to parent and wait for RELEASE_DOWN.
    if let Some(p) = parent
        && let Some((send, recv)) = streams.get_mut(&p)
    {
        let _ = send.write_all(&[RELEASE_UP]).await;
        match tokio::time::timeout_at(deadline, read_signal(recv, RELEASE_DOWN)).await {
            Ok(Ok(())) | Ok(Err(DoneError::Lost(ConnectionError::ApplicationClosed(_)))) => {}
            other => return Some((p, other)),
        }
    }
    // Down-phase: send RELEASE_DOWN to every tree child.
    for &child in children {
        if let Some((send, _)) = streams.get_mut(&child) {
            let _ = send.write_all(&[RELEASE_DOWN]).await;
        }
    }
    None
}

/// Signal `DONE` to the peer and wait for the peer's `DONE`.
///
/// A peer that closes the connection with an application close code also counts
/// as done: it closes only after its own `DONE` exchange or a deliberate drop.
/// A wrong byte, a stream that finishes before the byte, and a reset stream
/// are errors.
async fn exchange_done(conn: &quinn::Connection) -> std::result::Result<(), DoneError> {
    let signal = async {
        let (mut send, _recv) = conn.open_bi().await?;
        // A write or finish error means the connection closed. `answer`
        // reports that close, so these results carry no extra information.
        let _ = send.write_all(&[DONE]).await;
        let _ = send.finish();
        // Keep `send` alive until the peer's answer arrives.
        Ok::<_, ConnectionError>(send)
    };
    let answer = async {
        let (_send, mut recv) = conn.accept_bi().await.map_err(DoneError::Lost)?;
        read_signal(&mut recv, DONE).await
    };
    let (signaled, answered) = tokio::join!(signal, answer);
    let result = answered.and(signaled.map(|_| ()).map_err(DoneError::Lost));
    match result {
        Err(DoneError::Lost(ConnectionError::ApplicationClosed(_))) => Ok(()),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::CpuAdapter;

    async fn pair() -> (NexarClient, NexarClient) {
        let config = crate::config::NexarConfig::default();
        let mut clients =
            NexarClient::bootstrap_local_with_config(2, Arc::new(CpuAdapter::new()), config)
                .await
                .unwrap();
        let c1 = clients.pop().unwrap();
        (clients.pop().unwrap(), c1)
    }

    #[tokio::test]
    async fn test_send_then_shutdown_delivers() {
        let (c0, c1) = pair().await;
        let payload = vec![7u8; 1 << 20];
        let receiver = tokio::spawn(async move {
            let mut buf = vec![0u8; 1 << 20];
            unsafe { c1.recv(buf.as_mut_ptr() as u64, buf.len(), 0, 9).await }?;
            c1.shutdown().await?;
            Ok::<_, NexarError>(buf)
        });
        unsafe { c0.send(payload.as_ptr() as u64, payload.len(), 1, 9).await }.unwrap();
        c0.shutdown().await.unwrap();
        assert_eq!(receiver.await.unwrap().unwrap(), payload);
    }

    #[tokio::test]
    async fn test_shutdown_times_out_when_peer_stays() {
        let (c0, c1) = pair().await;
        let err = c0
            .shutdown_with_timeout(Duration::from_millis(300))
            .await
            .unwrap_err();
        assert!(
            matches!(&err, NexarError::ShutdownIncomplete { timed_out, .. } if timed_out == &[1]),
            "{err}"
        );
        drop(c1);
    }

    /// A wrong answer rank 1 gives in place of its `DONE` byte.
    enum BadAnswer {
        WrongByte,
        Reset,
        FinishEarly,
    }

    /// Shut down rank 0 while rank 1 sends `answer` instead of calling `shutdown`.
    async fn shutdown_against(answer: BadAnswer) -> NexarError {
        let (c0, c1) = crate::client::bootstrap::local_pair_with(Default::default()).await;
        let conn = c1.peers[&0].conn.clone();
        let (mut send, _recv) = conn.open_bi().await.unwrap();
        match answer {
            BadAnswer::WrongByte => {
                send.write_all(&[DONE ^ 0xFF]).await.unwrap();
                send.finish().unwrap();
            }
            BadAnswer::Reset => send.reset(VarInt::from_u32(7)).unwrap(),
            BadAnswer::FinishEarly => send.finish().unwrap(),
        }
        let err = c0
            .shutdown_with_timeout(Duration::from_secs(5))
            .await
            .unwrap_err();
        drop(send);
        drop(c1);
        err
    }

    fn assert_bad_signal(err: &NexarError) {
        assert!(
            matches!(
                err,
                NexarError::ShutdownIncomplete { timed_out, disconnected, bad_signal, .. }
                    if timed_out.is_empty() && disconnected.is_empty() && bad_signal == &[1]
            ),
            "{err}"
        );
    }

    #[tokio::test]
    async fn test_wrong_done_byte_is_an_error() {
        assert_bad_signal(&shutdown_against(BadAnswer::WrongByte).await);
    }

    #[tokio::test]
    async fn test_reset_done_stream_is_an_error() {
        assert_bad_signal(&shutdown_against(BadAnswer::Reset).await);
    }

    #[tokio::test]
    async fn test_early_finish_is_an_error() {
        assert_bad_signal(&shutdown_against(BadAnswer::FinishEarly).await);
    }

    #[tokio::test]
    async fn test_dropped_peer_counts_as_done() {
        let (c0, c1) = pair().await;
        drop(c1);
        c0.shutdown_with_timeout(Duration::from_secs(5))
            .await
            .unwrap();
    }
}
