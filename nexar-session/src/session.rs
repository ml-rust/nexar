//! Single- and multi-connection [`Session`] with physical [`TrafficClass`] isolation.

use std::sync::{Arc, Mutex};

use bytes::Bytes;
use nexar_core::{
    BiStream, Capabilities, Connection, NegotiatedCapabilities, NexarError, PeerClaims, Priority,
    Result, SendStream, SessionId, TrafficClass, TransportKind,
};
use tokio::sync::{Mutex as AsyncMutex, mpsc, watch};

#[path = "session_types.rs"]
mod types;

pub use types::{
    DEFAULT_ACCEPT_CAPACITY, DEFAULT_HANDSHAKE_TIMEOUT, IncomingBi, IncomingDatagram, IncomingUni,
    SessionConfig, SessionMode, SessionStats,
};

use crate::handshake::{
    RejectCode, SessionConnRole, handshake_dialer, handshake_listener_with_validator,
};
use crate::scheduler::{OutboundPermit, OutboundScheduler};
use crate::session_forward::{SessionShared, clone_terminal_error, slot_conn, spawn_slot_tasks};

/// Authenticated logical session supporting single-connection and class-isolated multi-connection modes.
pub struct Session {
    session_id: SessionId,
    peer_claims: PeerClaims,
    negotiated: NegotiatedCapabilities,
    transport_kind: TransportKind,
    mode: SessionMode,
    shared: Arc<SessionShared>,
    bi_rx: AsyncMutex<[mpsc::Receiver<IncomingBi>; TrafficClass::COUNT]>,
    uni_rx: AsyncMutex<[mpsc::Receiver<IncomingUni>; TrafficClass::COUNT]>,
    dgram_rx: AsyncMutex<[mpsc::Receiver<IncomingDatagram>; TrafficClass::COUNT]>,
}

impl Session {
    /// Builds a new [`Session`] anchored on an already-handshaked primary `Control` connection.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `config` fails validation.
    pub fn new_primary(
        session_id: SessionId,
        conn: Arc<dyn Connection>,
        negotiated: NegotiatedCapabilities,
        config: SessionConfig,
    ) -> Result<Arc<Self>> {
        config.validate()?;
        let scheduler = OutboundScheduler::new(config.scheduler)?;
        let (bi_tx, bi_rx) = class_channels(config.bi_accept_capacity);
        let (uni_tx, uni_rx) = class_channels(config.uni_accept_capacity);
        let (dgram_tx, dgram_rx) = class_channels(config.datagram_accept_capacity);
        let (close_tx, close_rx) = watch::channel(None);

        let peer_claims = conn.peer_claims().clone();
        let transport_kind = conn.transport_kind();
        let shared = Arc::new(SessionShared {
            slots: Mutex::new(std::array::from_fn(|_| None)),
            scheduler,
            bi_tx,
            uni_tx,
            dgram_tx,
            close_tx,
            close_rx,
        });

        let primary_entry = spawn_slot_tasks(&shared, TrafficClass::Control, conn, true);
        {
            let mut slots = shared.lock_slots();
            if shared.is_closed() {
                drop(slots);
                primary_entry.abort_all();
            } else if let Some(slot) = slots.get_mut(TrafficClass::Control.as_index()) {
                *slot = Some(primary_entry);
            }
        }

        Ok(Arc::new(Self {
            session_id,
            peer_claims,
            negotiated,
            transport_kind,
            mode: config.mode,
            shared,
            bi_rx: AsyncMutex::new(bi_rx),
            uni_rx: AsyncMutex::new(uni_rx),
            dgram_rx: AsyncMutex::new(dgram_rx),
        }))
    }

    /// Runs the dialer stream-0 handshake on `conn` and returns a new primary [`Session`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError`] on invalid config, handshake failure, timeout, or transport error.
    pub async fn dial_single(
        conn: Arc<dyn Connection>,
        session_id: SessionId,
        local_caps: &Capabilities,
        config: SessionConfig,
    ) -> Result<Arc<Self>> {
        config.validate()?;
        let outcome = handshake_dialer(
            conn.as_ref(),
            session_id,
            TrafficClass::Control,
            SessionConnRole::Primary,
            local_caps,
            config.handshake_timeout,
        )
        .await?;
        Self::new_primary(outcome.session_id, conn, outcome.negotiated, config)
    }

    /// Runs the listener stream-0 handshake on `conn` and returns a new primary [`Session`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError`] on invalid config, handshake failure, timeout, or transport error.
    pub async fn accept_single(
        conn: Arc<dyn Connection>,
        local_caps: &Capabilities,
        config: SessionConfig,
    ) -> Result<Arc<Self>> {
        config.validate()?;
        let outcome = handshake_listener_with_validator(
            conn.as_ref(),
            local_caps,
            config.handshake_timeout,
            |hello| {
                if hello.role != SessionConnRole::Primary {
                    return Err((
                        RejectCode::InvalidSessionBinding,
                        format!(
                            "expected Primary role on accept_single, got {:?}",
                            hello.role
                        ),
                    ));
                }
                if hello.traffic_class != TrafficClass::Control {
                    return Err((
                        RejectCode::IncompatibleCapabilities,
                        format!(
                            "expected Control traffic_class on accept_single, got {:?}",
                            hello.traffic_class
                        ),
                    ));
                }
                Ok(())
            },
        )
        .await?;
        Self::new_primary(outcome.session_id, conn, outcome.negotiated, config)
    }

    /// Attaches a dedicated secondary connection for a non-control [`TrafficClass`].
    ///
    /// Rejects closed sessions, `Single` mode, overwriting `TrafficClass::Control`, or
    /// mismatched remote `PeerId`s.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`], [`NexarError::InvalidConfig`], or
    /// [`NexarError::IdentityMismatch`].
    pub fn attach_connection(&self, class: TrafficClass, conn: Arc<dyn Connection>) -> Result<()> {
        if self.shared.is_closed() {
            return Err(self.shared.terminal_error());
        }
        if self.mode != SessionMode::MultiClass {
            return Err(NexarError::InvalidConfig(
                "cannot attach secondary connection in SessionMode::Single".into(),
            ));
        }
        if class == TrafficClass::Control {
            return Err(NexarError::InvalidConfig(
                "cannot overwrite primary Control connection slot".into(),
            ));
        }
        if conn.peer_claims().peer_id != self.peer_claims.peer_id {
            return Err(NexarError::IdentityMismatch(format!(
                "secondary connection peer_id {} does not match session peer_id {}",
                conn.peer_claims().peer_id,
                self.peer_claims.peer_id
            )));
        }

        let entry = spawn_slot_tasks(&self.shared, class, conn, false);
        let old = {
            let mut slots = self.shared.lock_slots();
            if self.shared.is_closed() {
                drop(slots);
                entry.abort_all();
                return Err(self.shared.terminal_error());
            }
            slots
                .get_mut(class.as_index())
                .and_then(|slot| slot.replace(entry))
        };
        if let Some(previous) = old {
            previous.abort_all();
        }
        Ok(())
    }

    /// Opens an outbound bidirectional stream routed for `class` with `priority`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`] if closed, or a transport error.
    pub async fn open_bi(
        &self,
        class: TrafficClass,
        priority: Priority,
    ) -> Result<Box<dyn BiStream>> {
        let conn = self.resolve_conn(class)?;
        conn.open_bi(priority)
            .await
            .map_err(|err| self.map_io_err(err))
    }

    /// Opens an outbound unidirectional stream routed for `class` with `priority`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`] if closed, or a transport error.
    pub async fn open_uni(
        &self,
        class: TrafficClass,
        priority: Priority,
    ) -> Result<Box<dyn SendStream>> {
        let conn = self.resolve_conn(class)?;
        conn.open_uni(priority)
            .await
            .map_err(|err| self.map_io_err(err))
    }

    /// Accepts the next peer-initiated bidirectional stream across all attached connections.
    ///
    /// # Errors
    ///
    /// Returns the terminal session error once the session closes.
    pub async fn accept_bi(&self) -> Result<IncomingBi> {
        self.recv_with_close(&self.bi_rx).await
    }

    /// Accepts the next peer-initiated unidirectional stream across all attached connections.
    ///
    /// # Errors
    ///
    /// Returns the terminal session error once the session closes.
    pub async fn accept_uni(&self) -> Result<IncomingUni> {
        self.recv_with_close(&self.uni_rx).await
    }

    /// Returns the maximum datagram payload size on the connection serving `class`.
    #[must_use]
    pub fn max_datagram_size(&self, class: TrafficClass) -> Option<usize> {
        self.resolve_conn(class)
            .ok()
            .and_then(|conn| conn.max_datagram_size())
    }

    /// Sends an unreliable datagram routed for `class`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`], [`NexarError::Unsupported`], or a transport error.
    pub fn send_datagram(&self, class: TrafficClass, payload: Bytes) -> Result<()> {
        let conn = self.resolve_conn(class)?;
        if self.shared.is_closed() {
            return Err(self.shared.terminal_error());
        }
        conn.send_datagram(payload)
    }

    /// Receives the next unreliable datagram across all attached connections.
    ///
    /// # Errors
    ///
    /// Returns the terminal session error once the session closes.
    pub async fn recv_datagram(&self) -> Result<IncomingDatagram> {
        self.recv_with_close(&self.dgram_rx).await
    }

    /// Reserves outbound bytes in the session's [`OutboundScheduler`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::FrameTooLarge`] or [`NexarError::Closed`].
    pub async fn reserve_outbound(
        &self,
        class: TrafficClass,
        priority: Priority,
        bytes: u64,
    ) -> Result<OutboundPermit> {
        self.shared.scheduler.reserve(class, priority, bytes).await
    }

    /// Returns a reference to the session's [`OutboundScheduler`].
    #[must_use]
    pub fn scheduler(&self) -> &OutboundScheduler {
        &self.shared.scheduler
    }

    /// Returns the logical [`SessionId`].
    #[must_use]
    pub const fn session_id(&self) -> SessionId {
        self.session_id
    }

    /// Returns the authenticated [`PeerClaims`] for the remote peer.
    #[must_use]
    pub const fn peer_claims(&self) -> &PeerClaims {
        &self.peer_claims
    }

    /// Returns the effective [`NegotiatedCapabilities`].
    #[must_use]
    pub const fn negotiated(&self) -> &NegotiatedCapabilities {
        &self.negotiated
    }

    /// Returns the [`TransportKind`] of the primary connection.
    #[must_use]
    pub const fn transport_kind(&self) -> TransportKind {
        self.transport_kind
    }

    /// Returns the configured [`SessionMode`].
    #[must_use]
    pub const fn mode(&self) -> SessionMode {
        self.mode
    }

    /// Returns `true` if `class` is backed by a physically isolated connection slot.
    #[must_use]
    pub fn is_class_isolated(&self, class: TrafficClass) -> bool {
        if self.mode != SessionMode::MultiClass {
            return false;
        }
        self.shared
            .lock_slots()
            .get(class.as_index())
            .is_some_and(Option::is_some)
    }

    /// Captures a snapshot of session metrics and attached connection stats.
    #[must_use]
    pub fn stats(&self) -> SessionStats {
        let mut attached_classes = [false; TrafficClass::COUNT];
        let mut conn_stats = [None; TrafficClass::COUNT];
        {
            let slots = self.shared.lock_slots();
            for (idx, maybe_entry) in slots.iter().enumerate() {
                if let Some(entry) = maybe_entry {
                    if let Some(flag) = attached_classes.get_mut(idx) {
                        *flag = true;
                    }
                    if let Some(stat) = conn_stats.get_mut(idx) {
                        *stat = Some(entry.conn.stats());
                    }
                }
            }
        }
        SessionStats {
            mode: self.mode,
            transport_kind: self.transport_kind,
            attached_classes,
            conn_stats,
            scheduler_inflight_bytes: self.shared.scheduler.inflight_bytes(),
            scheduler_waiting: self.shared.scheduler.waiting_count(),
            closed: self.shared.is_closed(),
        }
    }

    /// Closes all attached connections, aborts forwarders, and wakes all waiters.
    pub fn close(&self, code: u32, reason: &str) {
        self.shared
            .terminate_explicit(NexarError::Closed, Some((code, reason)));
    }

    /// Closes all attached connections and wakes waiters with an explicit terminal error.
    pub(crate) fn close_with_error(&self, err: NexarError, code: u32, reason: &str) {
        self.shared.terminate_explicit(err, Some((code, reason)));
    }

    /// Waits until the session terminates and returns its terminal error.
    pub async fn closed(&self) -> NexarError {
        let mut rx = self.shared.close_rx.clone();
        loop {
            if let Some(err) = rx.borrow().as_ref() {
                return clone_terminal_error(err);
            }
            if rx.changed().await.is_err() {
                return NexarError::Closed;
            }
        }
    }

    /// Returns `true` if the session has closed.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.shared.is_closed()
    }

    async fn recv_with_close<T>(
        &self,
        rx_lock: &AsyncMutex<[mpsc::Receiver<T>; TrafficClass::COUNT]>,
    ) -> Result<T> {
        let mut rxs = rx_lock.lock().await;
        let mut closed_rx = self.shared.close_rx.clone();
        if let Some(err) = closed_rx.borrow().as_ref() {
            return Err(clone_terminal_error(err));
        }
        let [ctrl, data, bulk, telem] = &mut *rxs;
        tokio::select! {
            biased;
            _ = closed_rx.changed() => Err(self.shared.terminal_error()),
            maybe_item = ctrl.recv() => maybe_item.ok_or_else(|| self.shared.terminal_error()),
            maybe_item = data.recv() => maybe_item.ok_or_else(|| self.shared.terminal_error()),
            maybe_item = bulk.recv() => maybe_item.ok_or_else(|| self.shared.terminal_error()),
            maybe_item = telem.recv() => maybe_item.ok_or_else(|| self.shared.terminal_error()),
        }
    }

    fn map_io_err(&self, err: NexarError) -> NexarError {
        if self.shared.is_closed() {
            self.shared.terminal_error()
        } else {
            err
        }
    }

    fn resolve_conn(&self, class: TrafficClass) -> Result<Arc<dyn Connection>> {
        if self.shared.is_closed() {
            return Err(self.shared.terminal_error());
        }
        let slots = self.shared.lock_slots();
        let conn = match self.mode {
            SessionMode::Single => slot_conn(&slots, TrafficClass::Control),
            SessionMode::MultiClass => match class {
                TrafficClass::Control => slot_conn(&slots, TrafficClass::Control),
                TrafficClass::Data => slot_conn(&slots, TrafficClass::Data)
                    .or_else(|| slot_conn(&slots, TrafficClass::Control)),
                TrafficClass::Bulk => slot_conn(&slots, TrafficClass::Bulk)
                    .or_else(|| slot_conn(&slots, TrafficClass::Data))
                    .or_else(|| slot_conn(&slots, TrafficClass::Control)),
                TrafficClass::Telemetry => slot_conn(&slots, TrafficClass::Telemetry)
                    .or_else(|| slot_conn(&slots, TrafficClass::Data))
                    .or_else(|| slot_conn(&slots, TrafficClass::Control)),
            },
        };
        conn.ok_or_else(|| self.shared.terminal_error())
    }
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("session_id", &self.session_id)
            .field("peer_id", &self.peer_claims.peer_id)
            .field("mode", &self.mode)
            .field("closed", &self.shared.is_closed())
            .finish()
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.shared.terminate_explicit(NexarError::Closed, None);
    }
}

fn class_channels<T>(
    capacity: usize,
) -> (
    [mpsc::Sender<T>; TrafficClass::COUNT],
    [mpsc::Receiver<T>; TrafficClass::COUNT],
) {
    let (s0, r0) = mpsc::channel(capacity);
    let (s1, r1) = mpsc::channel(capacity);
    let (s2, r2) = mpsc::channel(capacity);
    let (s3, r3) = mpsc::channel(capacity);
    ([s0, s1, s2, s3], [r0, r1, r2, r3])
}
