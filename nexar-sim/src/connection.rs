//! In-memory simulated connection implementing [`nexar_core::Connection`].

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bytes::Bytes;
use nexar_core::{
    BiStream, BoxFuture, Connection, ConnectionStats, NexarError, PeerAddr, PeerClaims, Priority,
    RecvStream, Result, SendStream, SplitBiStream, TransportKind,
};
use tokio::sync::{Mutex, mpsc, watch};

use crate::fault::{DeliveryDecision, FaultController};
use crate::stream::{ConnCounters, StreamContext, stream_pair, wait_some};

/// Maximum datagram payload size supported by [`SimConnection`].
pub const MAX_SIM_DATAGRAM_SIZE: usize = 1200;

/// Maximum number of delayed datagrams kept in flight per connection.
pub const MAX_INFLIGHT_DATAGRAMS: usize = 1024;

const ACCEPT_QUEUE_CAPACITY: usize = 128;
const DATAGRAM_QUEUE_CAPACITY: usize = 128;

struct InflightGuard(Arc<AtomicUsize>);

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Simulated connection between two in-memory endpoints.
pub struct SimConnection {
    peer_claims: PeerClaims,
    local_addr: PeerAddr,
    remote_addr: PeerAddr,
    local_name: String,
    remote_name: String,
    faults: FaultController,
    counters: Arc<ConnCounters>,
    peer_counters: Arc<ConnCounters>,
    inflight_dgrams: Arc<AtomicUsize>,
    bi_tx: mpsc::Sender<Box<dyn BiStream>>,
    bi_rx: Mutex<mpsc::Receiver<Box<dyn BiStream>>>,
    uni_tx: mpsc::Sender<Box<dyn RecvStream>>,
    uni_rx: Mutex<mpsc::Receiver<Box<dyn RecvStream>>>,
    dgram_tx: mpsc::Sender<Bytes>,
    dgram_rx: Mutex<mpsc::Receiver<Bytes>>,
    closed_tx: watch::Sender<Option<(u32, String)>>,
    closed_rx: watch::Receiver<Option<(u32, String)>>,
}

impl SimConnection {
    /// Creates a connected pair `(client, server)` sharing a fault controller and close signal.
    pub(crate) fn create_pair(
        client_name: String,
        server_name: String,
        client_claims: PeerClaims,
        server_claims: PeerClaims,
        faults: FaultController,
    ) -> (Arc<Self>, Arc<Self>) {
        let (closed_tx, closed_rx) = watch::channel(None);
        let client_counters = Arc::new(ConnCounters::default());
        let server_counters = Arc::new(ConnCounters::default());

        let (c_to_s_bi_tx, c_to_s_bi_rx) = mpsc::channel(ACCEPT_QUEUE_CAPACITY);
        let (s_to_c_bi_tx, s_to_c_bi_rx) = mpsc::channel(ACCEPT_QUEUE_CAPACITY);
        let (c_to_s_uni_tx, c_to_s_uni_rx) = mpsc::channel(ACCEPT_QUEUE_CAPACITY);
        let (s_to_c_uni_tx, s_to_c_uni_rx) = mpsc::channel(ACCEPT_QUEUE_CAPACITY);
        let (c_to_s_dg_tx, c_to_s_dg_rx) = mpsc::channel(DATAGRAM_QUEUE_CAPACITY);
        let (s_to_c_dg_tx, s_to_c_dg_rx) = mpsc::channel(DATAGRAM_QUEUE_CAPACITY);

        let client = Arc::new(Self {
            peer_claims: server_claims,
            local_addr: PeerAddr::Sim(client_name.clone()),
            remote_addr: PeerAddr::Sim(server_name.clone()),
            local_name: client_name.clone(),
            remote_name: server_name.clone(),
            faults: faults.clone(),
            counters: Arc::clone(&client_counters),
            peer_counters: Arc::clone(&server_counters),
            inflight_dgrams: Arc::new(AtomicUsize::new(0)),
            bi_tx: c_to_s_bi_tx,
            bi_rx: Mutex::new(s_to_c_bi_rx),
            uni_tx: c_to_s_uni_tx,
            uni_rx: Mutex::new(s_to_c_uni_rx),
            dgram_tx: c_to_s_dg_tx,
            dgram_rx: Mutex::new(s_to_c_dg_rx),
            closed_tx: closed_tx.clone(),
            closed_rx: closed_rx.clone(),
        });

        let server = Arc::new(Self {
            peer_claims: client_claims,
            local_addr: PeerAddr::Sim(server_name.clone()),
            remote_addr: PeerAddr::Sim(client_name.clone()),
            local_name: server_name,
            remote_name: client_name,
            faults,
            counters: server_counters,
            peer_counters: client_counters,
            inflight_dgrams: Arc::new(AtomicUsize::new(0)),
            bi_tx: s_to_c_bi_tx,
            bi_rx: Mutex::new(c_to_s_bi_rx),
            uni_tx: s_to_c_uni_tx,
            uni_rx: Mutex::new(c_to_s_uni_rx),
            dgram_tx: s_to_c_dg_tx,
            dgram_rx: Mutex::new(c_to_s_dg_rx),
            closed_tx,
            closed_rx,
        });

        (client, server)
    }

    fn outbound_ctx(&self) -> StreamContext {
        StreamContext {
            from: self.local_name.clone(),
            to: self.remote_name.clone(),
            faults: self.faults.clone(),
            counters: Arc::clone(&self.counters),
            closed_rx: self.closed_rx.clone(),
        }
    }

    fn peer_inbound_ctx(&self) -> StreamContext {
        StreamContext {
            from: self.local_name.clone(),
            to: self.remote_name.clone(),
            faults: self.faults.clone(),
            counters: Arc::clone(&self.peer_counters),
            closed_rx: self.closed_rx.clone(),
        }
    }

    fn inbound_ctx(&self) -> StreamContext {
        StreamContext {
            from: self.remote_name.clone(),
            to: self.local_name.clone(),
            faults: self.faults.clone(),
            counters: Arc::clone(&self.counters),
            closed_rx: self.closed_rx.clone(),
        }
    }

    fn peer_outbound_ctx(&self) -> StreamContext {
        StreamContext {
            from: self.remote_name.clone(),
            to: self.local_name.clone(),
            faults: self.faults.clone(),
            counters: Arc::clone(&self.peer_counters),
            closed_rx: self.closed_rx.clone(),
        }
    }

    fn check_open_allowed(&self) -> Result<()> {
        if self.closed_rx.borrow().is_some() {
            return Err(self.closed_error());
        }
        if self.faults.is_blocked(&self.local_name, &self.remote_name) {
            return Err(NexarError::PeerDisconnected {
                reason: format!(
                    "link blocked from {} to {}",
                    self.local_name, self.remote_name
                ),
            });
        }
        Ok(())
    }

    fn closed_error(&self) -> NexarError {
        let state = self.closed_rx.borrow().clone();
        if let Some((code, reason)) = state {
            NexarError::PeerDisconnected {
                reason: format!("closed ({code}): {reason}"),
            }
        } else {
            NexarError::Closed
        }
    }

    fn reserve_inflight_datagram(&self) -> Option<InflightGuard> {
        let mut cur = self.inflight_dgrams.load(Ordering::Relaxed);
        while cur < MAX_INFLIGHT_DATAGRAMS {
            match self.inflight_dgrams.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(InflightGuard(Arc::clone(&self.inflight_dgrams))),
                Err(actual) => cur = actual,
            }
        }
        None
    }
}

impl Connection for SimConnection {
    fn peer_claims(&self) -> &PeerClaims {
        &self.peer_claims
    }

    fn transport_kind(&self) -> TransportKind {
        TransportKind::Sim
    }

    fn remote_addr(&self) -> PeerAddr {
        self.remote_addr.clone()
    }

    fn local_addr(&self) -> PeerAddr {
        self.local_addr.clone()
    }

    fn open_bi(&self, priority: Priority) -> BoxFuture<'_, Result<Box<dyn BiStream>>> {
        Box::pin(async move {
            self.check_open_allowed()?;
            let (local_send, peer_recv) =
                stream_pair(self.outbound_ctx(), self.peer_inbound_ctx(), priority);
            let (peer_send, local_recv) =
                stream_pair(self.peer_outbound_ctx(), self.inbound_ctx(), priority);

            let local_bi: Box<dyn BiStream> = Box::new(SplitBiStream::new(
                Box::new(local_send),
                Box::new(local_recv),
            ));
            let peer_bi: Box<dyn BiStream> =
                Box::new(SplitBiStream::new(Box::new(peer_send), Box::new(peer_recv)));

            let mut closed_rx = self.closed_rx.clone();
            tokio::select! {
                biased;
                _ = wait_some(&mut closed_rx) => Err(self.closed_error()),
                res = self.bi_tx.send(peer_bi) => {
                    res.map_err(|_| self.closed_error())?;
                    Ok(local_bi)
                }
            }
        })
    }

    fn accept_bi(&self) -> BoxFuture<'_, Result<Box<dyn BiStream>>> {
        Box::pin(async move {
            let mut rx = self.bi_rx.lock().await;
            let mut closed_rx = self.closed_rx.clone();
            tokio::select! {
                biased;
                msg = rx.recv() => msg.ok_or_else(|| self.closed_error()),
                _ = wait_some(&mut closed_rx) => Err(self.closed_error()),
            }
        })
    }

    fn open_uni(&self, priority: Priority) -> BoxFuture<'_, Result<Box<dyn SendStream>>> {
        Box::pin(async move {
            self.check_open_allowed()?;
            let (local_send, peer_recv) =
                stream_pair(self.outbound_ctx(), self.peer_inbound_ctx(), priority);
            let peer_recv: Box<dyn RecvStream> = Box::new(peer_recv);

            let mut closed_rx = self.closed_rx.clone();
            tokio::select! {
                biased;
                _ = wait_some(&mut closed_rx) => Err(self.closed_error()),
                res = self.uni_tx.send(peer_recv) => {
                    res.map_err(|_| self.closed_error())?;
                    Ok(Box::new(local_send) as Box<dyn SendStream>)
                }
            }
        })
    }

    fn accept_uni(&self) -> BoxFuture<'_, Result<Box<dyn RecvStream>>> {
        Box::pin(async move {
            let mut rx = self.uni_rx.lock().await;
            let mut closed_rx = self.closed_rx.clone();
            tokio::select! {
                biased;
                msg = rx.recv() => msg.ok_or_else(|| self.closed_error()),
                _ = wait_some(&mut closed_rx) => Err(self.closed_error()),
            }
        })
    }

    fn max_datagram_size(&self) -> Option<usize> {
        Some(MAX_SIM_DATAGRAM_SIZE)
    }

    fn send_datagram(&self, payload: Bytes) -> Result<()> {
        if payload.len() > MAX_SIM_DATAGRAM_SIZE {
            return Err(NexarError::FrameTooLarge {
                len: payload.len() as u64,
                max: MAX_SIM_DATAGRAM_SIZE as u64,
            });
        }
        if self.closed_rx.borrow().is_some() {
            return Err(self.closed_error());
        }

        let decision =
            self.faults
                .sample_delivery(&self.local_name, &self.remote_name, payload.len(), true);
        self.counters.datagrams_sent.fetch_add(1, Ordering::Relaxed);
        self.counters
            .bytes_sent
            .fetch_add(payload.len() as u64, Ordering::Relaxed);

        match decision {
            DeliveryDecision::Drop => Ok(()),
            DeliveryDecision::Deliver(delay) | DeliveryDecision::Reorder(delay) => {
                if delay.is_zero() {
                    let _ = self.dgram_tx.try_send(payload);
                } else if let Some(guard) = self.reserve_inflight_datagram() {
                    let tx = self.dgram_tx.clone();
                    let mut closed_rx = self.closed_rx.clone();
                    tokio::spawn(async move {
                        let _guard = guard;
                        tokio::select! {
                            biased;
                            _ = wait_some(&mut closed_rx) => {}
                            () = tokio::time::sleep(delay) => {
                                if closed_rx.borrow().is_none() {
                                    let _ = tx.try_send(payload);
                                }
                            }
                        }
                    });
                }
                Ok(())
            }
        }
    }

    fn recv_datagram(&self) -> BoxFuture<'_, Result<Bytes>> {
        Box::pin(async move {
            let mut rx = self.dgram_rx.lock().await;
            let mut closed_rx = self.closed_rx.clone();
            tokio::select! {
                biased;
                msg = rx.recv() => {
                    let payload = msg.ok_or_else(|| self.closed_error())?;
                    self.counters.datagrams_recv.fetch_add(1, Ordering::Relaxed);
                    self.counters
                        .bytes_recv
                        .fetch_add(payload.len() as u64, Ordering::Relaxed);
                    Ok(payload)
                }
                _ = wait_some(&mut closed_rx) => Err(self.closed_error()),
            }
        })
    }

    fn stats(&self) -> ConnectionStats {
        let profile = self
            .faults
            .link_profile(&self.local_name, &self.remote_name);
        let rtt = Some(profile.base_latency.saturating_mul(2));
        ConnectionStats {
            rtt,
            bytes_sent: self.counters.bytes_sent.load(Ordering::Relaxed),
            bytes_recv: self.counters.bytes_recv.load(Ordering::Relaxed),
            streams_opened: self.counters.streams_opened.load(Ordering::Relaxed),
            streams_closed: self.counters.streams_closed.load(Ordering::Relaxed),
            datagrams_sent: self.counters.datagrams_sent.load(Ordering::Relaxed),
            datagrams_recv: self.counters.datagrams_recv.load(Ordering::Relaxed),
            packet_loss_ratio: Some(profile.loss_rate.clamp(0.0, 1.0) as f32),
        }
    }

    fn close(&self, code: u32, reason: &str) {
        self.closed_tx.send_if_modified(|state| {
            if state.is_none() {
                *state = Some((code, reason.to_owned()));
                true
            } else {
                false
            }
        });
    }

    fn closed(&self) -> BoxFuture<'_, NexarError> {
        let mut rx = self.closed_rx.clone();
        Box::pin(async move {
            let _ = wait_some(&mut rx).await;
            self.closed_error()
        })
    }
}
