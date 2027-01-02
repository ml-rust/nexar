//! Background reader, writer, and keepalive tasks shared by [`super::MuxConnection`].

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use bytes::Bytes;
use nexar_core::{
    BiStream, ConnectionStats, NexarError, Priority, RecvStream, Result, SplitBiStream,
    TransportTuning,
};
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt};
use tokio::sync::{mpsc, watch};

use crate::mux::flow::{ConnRecvTracker, ConnSendWindow, StreamIdTracker, StreamSlotGuard};
use crate::mux::frame::{
    Frame, FrameKind, MAX_MUX_DATAGRAM_BYTES, is_bi, is_client_initiated, is_uni, read_frame,
    write_frame_unflushed,
};
use crate::mux::scheduler::{NextFrame, PriorityWriter};
use crate::mux::stream::{MuxRecvStream, MuxSendStream};
use crate::mux::stream_state::{RecvStreamState, SendStreamState, StreamTable};

pub(crate) const DATAGRAM_QUEUE_CAPACITY: usize = 256;
const GOAWAY_FLUSH_TIMEOUT: Duration = Duration::from_millis(200);
const FLUSH_BATCH_FRAMES: usize = 4;

#[derive(Default)]
pub(crate) struct MuxCounters {
    pub(crate) bytes_sent: Arc<AtomicU64>,
    pub(crate) bytes_recv: Arc<AtomicU64>,
    pub(crate) streams_opened: AtomicU64,
    pub(crate) streams_closed: Arc<AtomicU64>,
    pub(crate) datagrams_sent: AtomicU64,
    pub(crate) datagrams_recv: AtomicU64,
    pub(crate) rtt_nanos: AtomicU64,
}

impl MuxCounters {
    pub(crate) fn snapshot(&self) -> ConnectionStats {
        let rtt_ns = self.rtt_nanos.load(Ordering::Relaxed);
        ConnectionStats {
            rtt: (rtt_ns > 0).then(|| Duration::from_nanos(rtt_ns)),
            bytes_sent: self.bytes_sent.load(Ordering::Relaxed),
            bytes_recv: self.bytes_recv.load(Ordering::Relaxed),
            streams_opened: self.streams_opened.load(Ordering::Relaxed),
            streams_closed: self.streams_closed.load(Ordering::Relaxed),
            datagrams_sent: self.datagrams_sent.load(Ordering::Relaxed),
            datagrams_recv: self.datagrams_recv.load(Ordering::Relaxed),
            packet_loss_ratio: None,
        }
    }
}

pub(crate) struct MuxShared {
    pub(crate) is_client: bool,
    pub(crate) writer: PriorityWriter,
    pub(crate) table: Arc<StreamTable>,
    pub(crate) counters: Arc<MuxCounters>,
    pub(crate) initial_stream_window: u64,
    pub(crate) conn_send_window: Arc<ConnSendWindow>,
    pub(crate) conn_recv: Arc<ConnRecvTracker>,
    pub(crate) max_bi_streams: u32,
    pub(crate) max_uni_streams: u32,
    pub(crate) active_peer_bi: Arc<AtomicU32>,
    pub(crate) active_peer_uni: Arc<AtomicU32>,
    pub(crate) peer_bi_ids: Mutex<StreamIdTracker>,
    pub(crate) peer_uni_ids: Mutex<StreamIdTracker>,
    pub(crate) max_frame_bytes: u64,
    pub(crate) start: Instant,
    /// Monotonic nanoseconds since `start` of the latest received frame (RX-only liveness).
    pub(crate) last_rx_nanos: AtomicU64,
    pub(crate) last_ping_token: AtomicU64,
    pub(crate) closed_tx: watch::Sender<Option<String>>,
    pub(crate) accept_bi_tx: mpsc::Sender<Box<dyn BiStream>>,
    pub(crate) accept_uni_tx: mpsc::Sender<Box<dyn RecvStream>>,
    pub(crate) dgram_tx: mpsc::Sender<Bytes>,
}

impl MuxShared {
    pub(crate) fn elapsed_nanos(&self) -> u64 {
        u64::try_from(self.start.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    pub(crate) fn new_recv_state(&self) -> Arc<RecvStreamState> {
        Arc::new(RecvStreamState::new(
            self.initial_stream_window,
            Arc::clone(&self.conn_recv),
            self.writer.clone(),
        ))
    }

    pub(crate) fn mark_closed(&self, code: Option<u32>, reason: String) -> bool {
        let won = self.closed_tx.send_if_modified(|slot| {
            if slot.is_some() {
                false
            } else {
                *slot = Some(reason.clone());
                true
            }
        });
        if won {
            if let Some(code) = code {
                self.writer.close_with_goaway(code, &reason);
            } else {
                self.writer.close();
            }
            self.conn_send_window.set_conn_closed(&reason);
            self.table.close_all(&reason);
        }
        won
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.closed_tx.borrow().is_some()
    }
}

pub(crate) async fn run_writer_loop<W>(mut io: W, writer: PriorityWriter, shared: Arc<MuxShared>)
where
    W: AsyncWrite + Send + Unpin + 'static,
{
    let mut since_flush = 0usize;
    loop {
        match writer.next_frame().await {
            NextFrame::Frame { frame, has_more } => {
                let urgent = frame.header.priority <= 1;
                if let Err(err) = write_frame_unflushed(&mut io, &frame).await {
                    shared.mark_closed(None, format!("write error: {err}"));
                    break;
                }
                since_flush = since_flush.saturating_add(1);
                if urgent || !has_more || since_flush >= FLUSH_BATCH_FRAMES {
                    if let Err(err) = io.flush().await {
                        shared.mark_closed(None, format!("flush error: {err}"));
                        break;
                    }
                    since_flush = 0;
                }
            }
            NextFrame::GoAway(frame) => {
                let _ = tokio::time::timeout(GOAWAY_FLUSH_TIMEOUT, async {
                    let _ = write_frame_unflushed(&mut io, &frame).await;
                    let _ = io.flush().await;
                    let _ = io.shutdown().await;
                })
                .await;
                break;
            }
            NextFrame::Closed => {
                let _ = tokio::time::timeout(GOAWAY_FLUSH_TIMEOUT, io.shutdown()).await;
                break;
            }
        }
    }
}

pub(crate) async fn run_reader_loop<R>(mut io: R, shared: Arc<MuxShared>)
where
    R: AsyncRead + Send + Unpin + 'static,
{
    let mut closed_rx = shared.closed_tx.subscribe();
    loop {
        if closed_rx.borrow().is_some() {
            break;
        }
        let next = tokio::select! {
            biased;
            _ = closed_rx.changed() => break,
            res = read_frame(&mut io, shared.max_frame_bytes) => res,
        };
        match next {
            Ok(Some(frame)) => {
                shared
                    .last_rx_nanos
                    .store(shared.elapsed_nanos(), Ordering::Relaxed);
                match dispatch_frame(&shared, frame) {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(err) => {
                        shared.mark_closed(Some(1), format!("mux protocol error: {err}"));
                        break;
                    }
                }
            }
            Ok(None) => {
                shared.mark_closed(None, "peer closed connection".into());
                break;
            }
            Err(err) => {
                let code = if err.is_peer_closed() { None } else { Some(1) };
                shared.mark_closed(code, format!("read error: {err}"));
                break;
            }
        }
    }
}

pub(crate) fn run_keepalive_loop(
    shared: Arc<MuxShared>,
    tuning: TransportTuning,
) -> impl std::future::Future<Output = ()> + Send + 'static {
    let keepalive = tuning.keepalive_interval;
    let idle_timeout = tuning.idle_timeout;
    let tick_every = if !keepalive.is_zero() && keepalive < idle_timeout {
        keepalive
    } else {
        (idle_timeout / 2).max(Duration::from_millis(1))
    };
    async move {
        let mut closed_rx = shared.closed_tx.subscribe();
        let mut interval = tokio::time::interval(tick_every);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        interval.tick().await;
        loop {
            tokio::select! {
                biased;
                _ = closed_rx.changed() => break,
                _ = interval.tick() => {}
            }
            if shared.is_closed() {
                break;
            }
            let now_ns = shared.elapsed_nanos();
            let last_rx_ns = shared.last_rx_nanos.load(Ordering::Relaxed);
            if Duration::from_nanos(now_ns.saturating_sub(last_rx_ns)) >= idle_timeout {
                shared.mark_closed(Some(2), "idle timeout exceeded".into());
                break;
            }
            if !keepalive.is_zero() {
                let token = now_ns.max(1);
                shared.last_ping_token.store(token, Ordering::Release);
                if let Ok(ping) = Frame::new(
                    FrameKind::Ping,
                    1,
                    0,
                    Bytes::copy_from_slice(&token.to_le_bytes()),
                ) {
                    let _ = shared.writer.try_enqueue(ping);
                }
            }
        }
    }
}

fn dispatch_frame(shared: &Arc<MuxShared>, frame: Frame) -> Result<bool> {
    let id = frame.header.stream_id;
    match frame.header.kind {
        FrameKind::OpenBi => handle_open_bi(shared, &frame)?,
        FrameKind::OpenUni => handle_open_uni(shared, &frame)?,
        FrameKind::Data => {
            if let Some(recv) = shared.table.get_recv(id) {
                recv.push_data(frame.payload)?;
            }
        }
        FrameKind::Fin => {
            if let Some(recv) = shared.table.remove_recv(id) {
                recv.set_eof();
            }
        }
        FrameKind::Reset => {
            let code = frame.decode_u32_payload()?;
            if let Some(recv) = shared.table.remove_recv(id) {
                recv.set_reset(code);
            }
        }
        FrameKind::StopSending => {
            let code = frame.decode_u32_payload()?;
            if let Some(send) = shared.table.remove_send(id) {
                send.set_stopped(code);
            }
        }
        FrameKind::WindowUpdate => {
            let delta = frame.decode_u32_payload()?;
            if delta == 0 {
                return Err(NexarError::DecodeFailed(
                    "WindowUpdate delta must be non-zero".into(),
                ));
            }
            if let Some(send) = shared.table.get_send(id) {
                send.add_window(u64::from(delta))?;
            }
        }
        FrameKind::ConnWindowUpdate => {
            let delta = frame.decode_u32_payload()?;
            if delta == 0 {
                return Err(NexarError::DecodeFailed(
                    "ConnWindowUpdate delta must be non-zero".into(),
                ));
            }
            shared.conn_send_window.add_window(u64::from(delta))?;
        }
        FrameKind::Datagram => handle_datagram(shared, frame.payload)?,
        FrameKind::GoAway => {
            let (code, reason) = decode_goaway(&frame.payload);
            let msg = if reason.is_empty() {
                format!("peer closed connection with code {code}")
            } else {
                format!("peer closed connection ({code}): {reason}")
            };
            shared.mark_closed(None, msg);
            return Ok(false);
        }
        FrameKind::Ping => shared.writer.schedule_pong(frame.payload),
        FrameKind::Pong => {
            if let Ok(ts) = <[u8; 8]>::try_from(frame.payload.as_ref()) {
                let token = u64::from_le_bytes(ts);
                if token != 0
                    && shared
                        .last_ping_token
                        .compare_exchange(token, 0, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                {
                    let rtt = shared.elapsed_nanos().saturating_sub(token);
                    shared.counters.rtt_nanos.store(rtt, Ordering::Relaxed);
                }
            }
        }
    }
    Ok(true)
}

fn handle_open_bi(shared: &Arc<MuxShared>, frame: &Frame) -> Result<()> {
    let id = frame.header.stream_id;
    if is_client_initiated(id) == shared.is_client || !is_bi(id) {
        return Err(NexarError::DecodeFailed(format!(
            "invalid peer-initiated OpenBi stream id {id}"
        )));
    }
    shared
        .peer_bi_ids
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .accept(id, "OpenBi")?;
    reserve_slot(
        &shared.active_peer_bi,
        shared.max_bi_streams,
        "max_bi_streams",
    )?;
    let slot = Arc::new(StreamSlotGuard::new(Arc::clone(&shared.active_peer_bi)));
    let send_state = Arc::new(SendStreamState::new(shared.initial_stream_window));
    let recv_state = shared.new_recv_state();
    if !shared.table.insert_send(id, Arc::clone(&send_state)) {
        return Err(NexarError::DecodeFailed(format!(
            "duplicate OpenBi send stream id {id}"
        )));
    }
    if !shared.table.insert_recv(id, Arc::clone(&recv_state)) {
        shared.table.remove_send(id);
        return Err(NexarError::DecodeFailed(format!(
            "duplicate OpenBi recv stream id {id}"
        )));
    }
    let priority = Priority::new(frame.header.priority, true).unwrap_or(Priority::NORMAL);
    let send = MuxSendStream::new(
        id,
        priority,
        send_state,
        Arc::clone(&shared.conn_send_window),
        shared.writer.clone(),
        Arc::clone(&shared.table),
        Arc::clone(&shared.counters.bytes_sent),
        Arc::clone(&shared.counters.streams_closed),
        Some(Arc::clone(&slot)),
    );
    let recv = MuxRecvStream::new(
        id,
        shared.initial_stream_window,
        recv_state,
        shared.writer.clone(),
        Arc::clone(&shared.table),
        Arc::clone(&shared.counters.bytes_recv),
        Arc::clone(&shared.counters.streams_closed),
        Some(slot),
    );
    let bi: Box<dyn BiStream> = Box::new(SplitBiStream::new(Box::new(send), Box::new(recv)));
    shared
        .counters
        .streams_opened
        .fetch_add(2, Ordering::Relaxed);
    match shared.accept_bi_tx.try_send(bi) {
        Ok(()) | Err(mpsc::error::TrySendError::Closed(_)) => Ok(()),
        Err(mpsc::error::TrySendError::Full(_)) => Err(NexarError::ResourceLimitExceeded {
            limit: "accept_bi_queue",
            max: u64::from(shared.max_bi_streams),
            actual: u64::from(shared.max_bi_streams).saturating_add(1),
        }),
    }
}

fn handle_open_uni(shared: &Arc<MuxShared>, frame: &Frame) -> Result<()> {
    let id = frame.header.stream_id;
    if is_client_initiated(id) == shared.is_client || !is_uni(id) {
        return Err(NexarError::DecodeFailed(format!(
            "invalid peer-initiated OpenUni stream id {id}"
        )));
    }
    shared
        .peer_uni_ids
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .accept(id, "OpenUni")?;
    reserve_slot(
        &shared.active_peer_uni,
        shared.max_uni_streams,
        "max_uni_streams",
    )?;
    let slot = Arc::new(StreamSlotGuard::new(Arc::clone(&shared.active_peer_uni)));
    let recv_state = shared.new_recv_state();
    if !shared.table.insert_recv(id, Arc::clone(&recv_state)) {
        return Err(NexarError::DecodeFailed(format!(
            "duplicate OpenUni stream id {id}"
        )));
    }
    let recv: Box<dyn RecvStream> = Box::new(MuxRecvStream::new(
        id,
        shared.initial_stream_window,
        recv_state,
        shared.writer.clone(),
        Arc::clone(&shared.table),
        Arc::clone(&shared.counters.bytes_recv),
        Arc::clone(&shared.counters.streams_closed),
        Some(slot),
    ));
    shared
        .counters
        .streams_opened
        .fetch_add(1, Ordering::Relaxed);
    match shared.accept_uni_tx.try_send(recv) {
        Ok(()) | Err(mpsc::error::TrySendError::Closed(_)) => Ok(()),
        Err(mpsc::error::TrySendError::Full(_)) => Err(NexarError::ResourceLimitExceeded {
            limit: "accept_uni_queue",
            max: u64::from(shared.max_uni_streams),
            actual: u64::from(shared.max_uni_streams).saturating_add(1),
        }),
    }
}

fn handle_datagram(shared: &Arc<MuxShared>, payload: Bytes) -> Result<()> {
    if payload.len() > MAX_MUX_DATAGRAM_BYTES {
        return Err(NexarError::FrameTooLarge {
            len: u64::try_from(payload.len()).unwrap_or(u64::MAX),
            max: u64::try_from(MAX_MUX_DATAGRAM_BYTES).unwrap_or(u64::MAX),
        });
    }
    let len = u64::try_from(payload.len()).unwrap_or(u64::MAX);
    if shared.dgram_tx.try_send(payload).is_ok() {
        shared
            .counters
            .datagrams_recv
            .fetch_add(1, Ordering::Relaxed);
        shared.counters.bytes_recv.fetch_add(len, Ordering::Relaxed);
    }
    Ok(())
}

fn reserve_slot(counter: &AtomicU32, max: u32, limit: &'static str) -> Result<()> {
    let mut cur = counter.load(Ordering::Acquire);
    loop {
        if cur >= max {
            return Err(NexarError::ResourceLimitExceeded {
                limit,
                max: u64::from(max),
                actual: u64::from(cur).saturating_add(1),
            });
        }
        match counter.compare_exchange_weak(
            cur,
            cur.saturating_add(1),
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return Ok(()),
            Err(actual) => cur = actual,
        }
    }
}

fn decode_goaway(payload: &Bytes) -> (u32, String) {
    let Some((code_bytes, rest)) = payload.as_ref().split_at_checked(4) else {
        return (0, String::new());
    };
    let code = <[u8; 4]>::try_from(code_bytes).map_or(0, u32::from_le_bytes);
    let reason = String::from_utf8_lossy(rest).into_owned();
    (code, reason)
}
