//! Generic priority-weighted stream multiplexer connection implementing `nexar_core::Connection`.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use bytes::Bytes;
use nexar_core::{
    BiStream, BoxFuture, Connection, ConnectionStats, NexarError, PeerAddr, PeerClaims, Priority,
    RecvStream, Result, SendStream, SplitBiStream, TransportKind, TransportTuning,
};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;

use crate::mux::driver::{
    DATAGRAM_QUEUE_CAPACITY, MuxCounters, MuxShared, run_keepalive_loop, run_reader_loop,
    run_writer_loop,
};
use crate::mux::flow::{ConnRecvTracker, ConnSendWindow, StreamIdTracker};
use crate::mux::frame::{
    Frame, FrameKind, MAX_MUX_DATAGRAM_BYTES, initial_bi_stream_id, initial_uni_stream_id,
};
use crate::mux::scheduler::PriorityWriter;
use crate::mux::stream::{MuxRecvStream, MuxSendStream};
use crate::mux::stream_state::{SendStreamState, StreamTable};

const MIN_WRITER_QUEUE_BYTES: usize = 64 * 1024;
const MAX_WRITER_QUEUE_BYTES: usize = 1024 * 1024;
const MAX_ACCEPT_QUEUE_CAP: usize = 4096;

struct TaskHandles {
    reader: Option<JoinHandle<()>>,
    writer: Option<JoinHandle<()>>,
    keepalive: Option<JoinHandle<()>>,
}

impl TaskHandles {
    fn abort_reader_and_keepalive(&mut self) {
        if let Some(handle) = self.reader.take() {
            handle.abort();
        }
        if let Some(handle) = self.keepalive.take() {
            handle.abort();
        }
    }

    fn abort_all(&mut self) {
        self.abort_reader_and_keepalive();
        if let Some(handle) = self.writer.take() {
            handle.abort();
        }
    }
}

/// Authenticated multiplexed connection layered over any `AsyncRead + AsyncWrite` byte stream.
///
/// Reused by TCP/TLS and IPC transports with zero framing or scheduling duplication.
pub struct MuxConnection {
    claims: PeerClaims,
    kind: TransportKind,
    local_addr: PeerAddr,
    remote_addr: PeerAddr,
    shared: Arc<MuxShared>,
    next_bi_id: AtomicU32,
    next_uni_id: AtomicU32,
    closed_rx: watch::Receiver<Option<String>>,
    accept_bi_rx: tokio::sync::Mutex<mpsc::Receiver<Box<dyn BiStream>>>,
    accept_uni_rx: tokio::sync::Mutex<mpsc::Receiver<Box<dyn RecvStream>>>,
    dgram_rx: tokio::sync::Mutex<mpsc::Receiver<Bytes>>,
    tasks: Mutex<TaskHandles>,
}

impl MuxConnection {
    /// Wraps an authenticated byte stream `io` in a multiplexed [`MuxConnection`].
    ///
    /// Spawns background reader, strict-priority writer, and keepalive/idle tasks on the active
    /// Tokio runtime. Dropping the last `Arc<MuxConnection>` aborts all background tasks.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `tuning.validate()` fails.
    pub fn new<S>(
        io: S,
        claims: PeerClaims,
        kind: TransportKind,
        local_addr: PeerAddr,
        remote_addr: PeerAddr,
        tuning: &TransportTuning,
        is_client: bool,
    ) -> Result<Arc<Self>>
    where
        S: AsyncRead + AsyncWrite + Send + Unpin + 'static,
    {
        tuning.validate()?;
        let writer_cap = usize::try_from(tuning.stream_recv_window)
            .unwrap_or(MAX_WRITER_QUEUE_BYTES)
            .clamp(MIN_WRITER_QUEUE_BYTES, MAX_WRITER_QUEUE_BYTES);
        let writer = PriorityWriter::new(writer_cap);
        let table = Arc::new(StreamTable::new());
        let counters = Arc::new(MuxCounters::default());
        let (closed_tx, closed_rx) = watch::channel(None);

        let max_bi_streams = tuning
            .max_bi_streams
            .min(u32::try_from(MAX_ACCEPT_QUEUE_CAP).unwrap_or(u32::MAX));
        let max_uni_streams = tuning
            .max_uni_streams
            .min(u32::try_from(MAX_ACCEPT_QUEUE_CAP).unwrap_or(u32::MAX));
        let bi_cap = usize::try_from(max_bi_streams)
            .unwrap_or(MAX_ACCEPT_QUEUE_CAP)
            .max(1);
        let uni_cap = usize::try_from(max_uni_streams)
            .unwrap_or(MAX_ACCEPT_QUEUE_CAP)
            .max(1);
        let (accept_bi_tx, accept_bi_rx) = mpsc::channel(bi_cap);
        let (accept_uni_tx, accept_uni_rx) = mpsc::channel(uni_cap);
        let (dgram_tx, dgram_rx) = mpsc::channel(DATAGRAM_QUEUE_CAPACITY);

        let initial_stream_window = tuning.stream_recv_window.min(u64::from(u32::MAX)).max(1);
        let max_frame_bytes = tuning
            .max_frame_bytes
            .min(tuning.conn_recv_window)
            .min(u64::try_from(crate::mux::frame::MAX_DIRECT_ALLOC_BYTES).unwrap_or(64 * 1024))
            .max(1);

        let shared = Arc::new(MuxShared {
            is_client,
            writer: writer.clone(),
            table,
            counters,
            initial_stream_window,
            conn_send_window: Arc::new(ConnSendWindow::new(tuning.conn_recv_window)),
            conn_recv: Arc::new(ConnRecvTracker::new(tuning.conn_recv_window)),
            max_bi_streams,
            max_uni_streams,
            active_peer_bi: Arc::new(AtomicU32::new(0)),
            active_peer_uni: Arc::new(AtomicU32::new(0)),
            peer_bi_ids: Mutex::new(StreamIdTracker::new(max_bi_streams)),
            peer_uni_ids: Mutex::new(StreamIdTracker::new(max_uni_streams)),
            max_frame_bytes,
            start: Instant::now(),
            last_rx_nanos: AtomicU64::new(0),
            last_ping_token: AtomicU64::new(0),
            closed_tx,
            accept_bi_tx,
            accept_uni_tx,
            dgram_tx,
        });

        let (read_half, write_half) = tokio::io::split(io);
        let reader = tokio::spawn(run_reader_loop(read_half, Arc::clone(&shared)));
        let writer_task = tokio::spawn(run_writer_loop(write_half, writer, Arc::clone(&shared)));
        let keepalive = tokio::spawn(run_keepalive_loop(Arc::clone(&shared), *tuning));

        Ok(Arc::new(Self {
            claims,
            kind,
            local_addr,
            remote_addr,
            shared,
            next_bi_id: AtomicU32::new(initial_bi_stream_id(is_client)),
            next_uni_id: AtomicU32::new(initial_uni_stream_id(is_client)),
            closed_rx,
            accept_bi_rx: tokio::sync::Mutex::new(accept_bi_rx),
            accept_uni_rx: tokio::sync::Mutex::new(accept_uni_rx),
            dgram_rx: tokio::sync::Mutex::new(dgram_rx),
            tasks: Mutex::new(TaskHandles {
                reader: Some(reader),
                writer: Some(writer_task),
                keepalive: Some(keepalive),
            }),
        }))
    }

    fn alloc_stream_id(counter: &AtomicU32) -> Result<u32> {
        let mut cur = counter.load(Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_add(4) else {
                return Err(NexarError::ResourceLimitExceeded {
                    limit: "stream_id_space",
                    max: u64::from(u32::MAX),
                    actual: u64::from(u32::MAX).saturating_add(4),
                });
            };
            match counter.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(prev) => return Ok(prev),
                Err(actual) => cur = actual,
            }
        }
    }

    async fn wait_closed_err(&self) -> NexarError {
        let mut rx = self.closed_rx.clone();
        loop {
            if let Some(reason) = rx.borrow().clone() {
                return NexarError::PeerDisconnected { reason };
            }
            if rx.changed().await.is_err() {
                return NexarError::PeerDisconnected {
                    reason: "connection closed".into(),
                };
            }
        }
    }
}

impl Drop for MuxConnection {
    fn drop(&mut self) {
        self.shared.writer.close();
        self.shared
            .conn_send_window
            .set_conn_closed("connection dropped");
        self.shared.table.close_all("connection dropped");
        self.tasks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .abort_all();
    }
}

impl Connection for MuxConnection {
    fn peer_claims(&self) -> &PeerClaims {
        &self.claims
    }

    fn transport_kind(&self) -> TransportKind {
        self.kind
    }

    fn remote_addr(&self) -> PeerAddr {
        self.remote_addr.clone()
    }

    fn local_addr(&self) -> PeerAddr {
        self.local_addr.clone()
    }

    fn open_bi(&self, priority: Priority) -> BoxFuture<'_, Result<Box<dyn BiStream>>> {
        Box::pin(async move {
            if self.shared.is_closed() {
                return Err(NexarError::Closed);
            }
            let (id, send_state, recv_state) = self
                .shared
                .writer
                .enqueue_with(priority.urgency(), 0, || {
                    let id = Self::alloc_stream_id(&self.next_bi_id)?;
                    let send_state =
                        Arc::new(SendStreamState::new(self.shared.initial_stream_window));
                    let recv_state = self.shared.new_recv_state();
                    if !self.shared.table.insert_send(id, Arc::clone(&send_state)) {
                        return Err(NexarError::ResourceLimitExceeded {
                            limit: "stream_id_collision",
                            max: u64::from(u32::MAX),
                            actual: u64::from(id),
                        });
                    }
                    if !self.shared.table.insert_recv(id, Arc::clone(&recv_state)) {
                        self.shared.table.remove_send(id);
                        return Err(NexarError::ResourceLimitExceeded {
                            limit: "stream_id_collision",
                            max: u64::from(u32::MAX),
                            actual: u64::from(id),
                        });
                    }
                    let open_frame = Frame::empty(FrameKind::OpenBi, priority.urgency(), id);
                    Ok((open_frame, (id, send_state, recv_state)))
                })
                .await?;
            self.shared
                .counters
                .streams_opened
                .fetch_add(2, Ordering::Relaxed);
            let send = MuxSendStream::new(
                id,
                priority,
                send_state,
                Arc::clone(&self.shared.conn_send_window),
                self.shared.writer.clone(),
                Arc::clone(&self.shared.table),
                Arc::clone(&self.shared.counters.bytes_sent),
                Arc::clone(&self.shared.counters.streams_closed),
                None,
            );
            let recv = MuxRecvStream::new(
                id,
                self.shared.initial_stream_window,
                recv_state,
                self.shared.writer.clone(),
                Arc::clone(&self.shared.table),
                Arc::clone(&self.shared.counters.bytes_recv),
                Arc::clone(&self.shared.counters.streams_closed),
                None,
            );
            Ok(Box::new(SplitBiStream::new(Box::new(send), Box::new(recv))) as Box<dyn BiStream>)
        })
    }

    fn accept_bi(&self) -> BoxFuture<'_, Result<Box<dyn BiStream>>> {
        Box::pin(async move {
            let mut rx = self.accept_bi_rx.lock().await;
            tokio::select! {
                biased;
                err = self.wait_closed_err() => Err(err),
                item = rx.recv() => item.ok_or_else(|| NexarError::PeerDisconnected {
                    reason: "connection closed".into(),
                }),
            }
        })
    }

    fn open_uni(&self, priority: Priority) -> BoxFuture<'_, Result<Box<dyn SendStream>>> {
        Box::pin(async move {
            if self.shared.is_closed() {
                return Err(NexarError::Closed);
            }
            let (id, send_state) = self
                .shared
                .writer
                .enqueue_with(priority.urgency(), 0, || {
                    let id = Self::alloc_stream_id(&self.next_uni_id)?;
                    let send_state =
                        Arc::new(SendStreamState::new(self.shared.initial_stream_window));
                    if !self.shared.table.insert_send(id, Arc::clone(&send_state)) {
                        return Err(NexarError::ResourceLimitExceeded {
                            limit: "stream_id_collision",
                            max: u64::from(u32::MAX),
                            actual: u64::from(id),
                        });
                    }
                    let open_frame = Frame::empty(FrameKind::OpenUni, priority.urgency(), id);
                    Ok((open_frame, (id, send_state)))
                })
                .await?;
            self.shared
                .counters
                .streams_opened
                .fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(MuxSendStream::new(
                id,
                priority,
                send_state,
                Arc::clone(&self.shared.conn_send_window),
                self.shared.writer.clone(),
                Arc::clone(&self.shared.table),
                Arc::clone(&self.shared.counters.bytes_sent),
                Arc::clone(&self.shared.counters.streams_closed),
                None,
            )) as Box<dyn SendStream>)
        })
    }

    fn accept_uni(&self) -> BoxFuture<'_, Result<Box<dyn RecvStream>>> {
        Box::pin(async move {
            let mut rx = self.accept_uni_rx.lock().await;
            tokio::select! {
                biased;
                err = self.wait_closed_err() => Err(err),
                item = rx.recv() => item.ok_or_else(|| NexarError::PeerDisconnected {
                    reason: "connection closed".into(),
                }),
            }
        })
    }

    fn max_datagram_size(&self) -> Option<usize> {
        Some(MAX_MUX_DATAGRAM_BYTES)
    }

    fn send_datagram(&self, payload: Bytes) -> Result<()> {
        let len = payload.len();
        if len > MAX_MUX_DATAGRAM_BYTES {
            return Err(NexarError::FrameTooLarge {
                len: u64::try_from(len).unwrap_or(u64::MAX),
                max: u64::try_from(MAX_MUX_DATAGRAM_BYTES).unwrap_or(u64::MAX),
            });
        }
        if self.shared.is_closed() {
            return Err(NexarError::Closed);
        }
        let frame = Frame::new(
            FrameKind::Datagram,
            Priority::INTERACTIVE.urgency(),
            0,
            payload,
        )?;
        if self.shared.writer.try_enqueue(frame) {
            self.shared
                .counters
                .datagrams_sent
                .fetch_add(1, Ordering::Relaxed);
            self.shared
                .counters
                .bytes_sent
                .fetch_add(u64::try_from(len).unwrap_or(u64::MAX), Ordering::Relaxed);
            return Ok(());
        }
        if self.shared.is_closed() {
            return Err(NexarError::Closed);
        }
        Ok(())
    }

    fn recv_datagram(&self) -> BoxFuture<'_, Result<Bytes>> {
        Box::pin(async move {
            let mut rx = self.dgram_rx.lock().await;
            tokio::select! {
                biased;
                err = self.wait_closed_err() => Err(err),
                item = rx.recv() => item.ok_or_else(|| NexarError::PeerDisconnected {
                    reason: "connection closed".into(),
                }),
            }
        })
    }

    fn stats(&self) -> ConnectionStats {
        self.shared.counters.snapshot()
    }

    fn close(&self, code: u32, reason: &str) {
        let reason_str = if reason.is_empty() {
            format!("closed with code {code}")
        } else {
            reason.to_string()
        };
        if self.shared.mark_closed(Some(code), reason_str) {
            self.tasks
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .abort_reader_and_keepalive();
        }
    }

    fn closed(&self) -> BoxFuture<'_, NexarError> {
        Box::pin(self.wait_closed_err())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use std::net::{Ipv4Addr, SocketAddr};
    use std::time::Duration;

    use nexar_core::{PeerId, TransportProfile};
    use tokio::io::AsyncWriteExt;

    use super::*;
    use crate::mux::frame::{FrameHeader, MAX_DIRECT_ALLOC_BYTES};

    #[tokio::test]
    async fn datacenter_profile_caps_inbound_frame_len_to_direct_alloc_limit() {
        let tuning = TransportProfile::Datacenter.tuning();
        assert!(tuning.max_frame_bytes > MAX_DIRECT_ALLOC_BYTES as u64);

        let (srv_io, mut cli_io) = tokio::io::duplex(64 * 1024);
        let addr = PeerAddr::Socket(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)));
        let claims = PeerClaims::from_peer_id(PeerId::from_spki_sha256([7u8; 32]));
        let conn = MuxConnection::new(
            srv_io,
            claims,
            TransportKind::TcpTls,
            addr.clone(),
            addr,
            &tuning,
            false,
        )
        .unwrap();

        let oversized = (MAX_DIRECT_ALLOC_BYTES + 1) as u32;
        let hdr = FrameHeader {
            kind: FrameKind::Data,
            priority: 1,
            flags: 0,
            stream_id: 0,
            len: oversized,
        };
        cli_io.write_all(&hdr.encode()).await.unwrap();

        let err = tokio::time::timeout(Duration::from_secs(2), conn.closed())
            .await
            .expect("connection must reject oversized frame immediately");
        match err {
            NexarError::PeerDisconnected { reason } => {
                assert!(
                    reason.contains("exceeds max 65536"),
                    "unexpected close reason: {reason}"
                );
            }
            other => panic!("expected PeerDisconnected, got {other:?}"),
        }
    }
}
