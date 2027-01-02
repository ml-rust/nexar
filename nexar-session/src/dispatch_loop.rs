//! Accept loops and bounded per-stream magic peeking for [`SessionDispatcher`](crate::dispatch::SessionDispatcher).

use std::collections::HashMap;
use std::sync::{Arc, PoisonError, RwLock};
use std::time::Duration;

use bytes::Bytes;
use nexar_core::{NexarError, RecvStream, Result, SendStream, TrafficClass};
use tokio::sync::mpsc::error::TrySendError;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, watch};
use tokio::time::Instant;

use crate::dispatch::ping::{
    AtomicDispatcherStats, abort_bi, handle_ping_stream, stop_uni, wait_shutdown,
};
use crate::dispatch::{DispatcherConfig, ProtocolId};
use crate::prefixed::{PrefixedBiStream, PrefixedRecvStream};
use crate::session::{IncomingBi, IncomingUni, Session};

const MAGIC_LEN: usize = 4;
const MAX_SAFE_TIMEOUT: Duration = Duration::from_secs(86_400 * 365);

pub(crate) struct RouteTable<T> {
    closed: bool,
    routes: HashMap<ProtocolId, mpsc::Sender<T>>,
}

impl<T> RouteTable<T> {
    pub(crate) fn new() -> Self {
        Self {
            closed: false,
            routes: HashMap::new(),
        }
    }

    pub(crate) fn close(&mut self) {
        self.closed = true;
        self.routes.clear();
    }

    pub(crate) fn get(&self, protocol: ProtocolId) -> Option<mpsc::Sender<T>> {
        self.routes.get(&protocol).cloned()
    }

    pub(crate) fn register(
        &mut self,
        dir: &str,
        protocol: ProtocolId,
        queue_cap: usize,
    ) -> Result<mpsc::Receiver<T>> {
        if self.closed {
            return Err(NexarError::Closed);
        }
        if self.routes.get(&protocol).is_some_and(|tx| !tx.is_closed()) {
            return Err(NexarError::InvalidConfig(format!(
                "{dir} protocol {protocol:?} is already registered"
            )));
        }
        let (tx, rx) = mpsc::channel(queue_cap);
        self.routes.insert(protocol, tx);
        Ok(rx)
    }

    pub(crate) fn unregister(&mut self, protocol: ProtocolId) {
        self.routes.remove(&protocol);
    }

    pub(crate) fn prune_if_closed(&mut self, protocol: ProtocolId) {
        if self
            .routes
            .get(&protocol)
            .is_some_and(mpsc::Sender::is_closed)
        {
            self.routes.remove(&protocol);
        }
    }
}

pub(super) async fn run_bi_accept_loop(
    session: Arc<Session>,
    config: DispatcherConfig,
    routes: Arc<RwLock<RouteTable<IncomingBi>>>,
    stats: Arc<AtomicDispatcherStats>,
    peek_sem: Arc<Semaphore>,
    ping_sem: Arc<Semaphore>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    loop {
        let incoming = tokio::select! {
            biased;
            _ = wait_shutdown(&mut shutdown_rx) => break,
            res = session.accept_bi() => match res {
                Ok(inc) => inc,
                Err(_) => break,
            },
        };
        let Ok(peek_permit) = Arc::clone(&peek_sem).try_acquire_owned() else {
            let (mut send, mut recv) = incoming.stream.split();
            abort_bi(send.as_mut(), recv.as_mut());
            stats.inc_peek_failed();
            continue;
        };
        let routes = Arc::clone(&routes);
        let stats = Arc::clone(&stats);
        let ping_sem = Arc::clone(&ping_sem);
        let mut task_sd = shutdown_rx.clone();
        tokio::spawn(async move {
            let (send, recv) = incoming.stream.split();
            peek_and_route_bi(
                incoming.class,
                send,
                recv,
                config,
                routes,
                stats,
                peek_permit,
                ping_sem,
                &mut task_sd,
            )
            .await;
        });
    }
    routes
        .write()
        .unwrap_or_else(PoisonError::into_inner)
        .close();
}

#[allow(clippy::too_many_arguments)]
async fn peek_and_route_bi(
    class: TrafficClass,
    mut send: Box<dyn SendStream>,
    mut recv: Box<dyn RecvStream>,
    config: DispatcherConfig,
    routes: Arc<RwLock<RouteTable<IncomingBi>>>,
    stats: Arc<AtomicDispatcherStats>,
    peek_permit: OwnedSemaphorePermit,
    ping_sem: Arc<Semaphore>,
    shutdown_rx: &mut watch::Receiver<bool>,
) {
    let magic_opt = peek_magic(recv.as_mut(), config.peek_timeout, shutdown_rx, &stats).await;
    // Release peek capacity before ping handling or route lookup so slow pings never starve peeks.
    drop(peek_permit);
    let Some(magic_bytes) = magic_opt else {
        abort_bi(send.as_mut(), recv.as_mut());
        return;
    };
    let Ok(magic): std::result::Result<[u8; MAGIC_LEN], _> = magic_bytes.as_ref().try_into() else {
        abort_bi(send.as_mut(), recv.as_mut());
        stats.inc_peek_failed();
        return;
    };
    let protocol = ProtocolId(magic);
    if protocol == ProtocolId::PING && config.enable_ping {
        let Ok(_ping_permit) = ping_sem.try_acquire_owned() else {
            abort_bi(send.as_mut(), recv.as_mut());
            stats.inc_peek_failed();
            return;
        };
        handle_ping_stream(send, recv, config.ping_timeout, shutdown_rx, &stats).await;
        return;
    }

    let sender = routes
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .get(protocol);
    let Some(tx) = sender else {
        abort_bi(send.as_mut(), recv.as_mut());
        stats.inc_unknown_protocol();
        return;
    };
    let item = IncomingBi {
        class,
        stream: Box::new(PrefixedBiStream::new(
            send,
            PrefixedRecvStream::new(magic_bytes, recv),
        )),
    };
    match tx.try_send(item) {
        Ok(()) => stats.inc_routed(),
        Err(TrySendError::Full(rejected)) => {
            let (mut s, mut r) = rejected.stream.split();
            abort_bi(s.as_mut(), r.as_mut());
            stats.inc_queue_full();
        }
        Err(TrySendError::Closed(rejected)) => {
            let (mut s, mut r) = rejected.stream.split();
            abort_bi(s.as_mut(), r.as_mut());
            routes
                .write()
                .unwrap_or_else(PoisonError::into_inner)
                .prune_if_closed(protocol);
            stats.inc_unknown_protocol();
        }
    }
}

pub(super) async fn run_uni_accept_loop(
    session: Arc<Session>,
    config: DispatcherConfig,
    routes: Arc<RwLock<RouteTable<IncomingUni>>>,
    stats: Arc<AtomicDispatcherStats>,
    peek_sem: Arc<Semaphore>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    loop {
        let incoming = tokio::select! {
            biased;
            _ = wait_shutdown(&mut shutdown_rx) => break,
            res = session.accept_uni() => match res {
                Ok(inc) => inc,
                Err(_) => break,
            },
        };
        let Ok(peek_permit) = Arc::clone(&peek_sem).try_acquire_owned() else {
            let mut recv = incoming.stream;
            stop_uni(recv.as_mut());
            stats.inc_peek_failed();
            continue;
        };
        let routes = Arc::clone(&routes);
        let stats = Arc::clone(&stats);
        let mut task_sd = shutdown_rx.clone();
        tokio::spawn(async move {
            peek_and_route_uni(
                incoming.class,
                incoming.stream,
                config.peek_timeout,
                routes,
                stats,
                peek_permit,
                &mut task_sd,
            )
            .await;
        });
    }
    routes
        .write()
        .unwrap_or_else(PoisonError::into_inner)
        .close();
}

async fn peek_and_route_uni(
    class: TrafficClass,
    mut recv: Box<dyn RecvStream>,
    peek_timeout: Duration,
    routes: Arc<RwLock<RouteTable<IncomingUni>>>,
    stats: Arc<AtomicDispatcherStats>,
    peek_permit: OwnedSemaphorePermit,
    shutdown_rx: &mut watch::Receiver<bool>,
) {
    let magic_opt = peek_magic(recv.as_mut(), peek_timeout, shutdown_rx, &stats).await;
    drop(peek_permit);
    let Some(magic_bytes) = magic_opt else {
        stop_uni(recv.as_mut());
        return;
    };
    let Ok(magic): std::result::Result<[u8; MAGIC_LEN], _> = magic_bytes.as_ref().try_into() else {
        stop_uni(recv.as_mut());
        stats.inc_peek_failed();
        return;
    };
    let protocol = ProtocolId(magic);
    let sender = routes
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .get(protocol);
    let Some(tx) = sender else {
        stop_uni(recv.as_mut());
        stats.inc_unknown_protocol();
        return;
    };
    let item = IncomingUni {
        class,
        stream: Box::new(PrefixedRecvStream::new(magic_bytes, recv)),
    };
    match tx.try_send(item) {
        Ok(()) => stats.inc_routed(),
        Err(TrySendError::Full(mut rejected)) => {
            stop_uni(rejected.stream.as_mut());
            stats.inc_queue_full();
        }
        Err(TrySendError::Closed(mut rejected)) => {
            stop_uni(rejected.stream.as_mut());
            routes
                .write()
                .unwrap_or_else(PoisonError::into_inner)
                .prune_if_closed(protocol);
            stats.inc_unknown_protocol();
        }
    }
}

async fn peek_magic(
    recv: &mut dyn RecvStream,
    timeout: Duration,
    shutdown_rx: &mut watch::Receiver<bool>,
    stats: &AtomicDispatcherStats,
) -> Option<Bytes> {
    let Some(deadline) = Instant::now().checked_add(timeout.min(MAX_SAFE_TIMEOUT)) else {
        stats.inc_peek_failed();
        return None;
    };
    tokio::select! {
        biased;
        _ = wait_shutdown(shutdown_rx) => None,
        res = tokio::time::timeout_at(deadline, recv.read_exact(MAGIC_LEN)) => match res {
            Ok(Ok(bytes)) => Some(bytes),
            _ => {
                stats.inc_peek_failed();
                None
            }
        },
    }
}
