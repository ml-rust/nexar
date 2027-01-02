//! Persistent outbound [`SessionClient`] with failover, jittered backoff, and liveness probing.

use std::sync::Arc;

use nexar_core::{Capabilities, NexarError, Result, Transport};
use tokio::sync::{Notify, broadcast, watch};
use tokio::task::JoinHandle;

#[path = "client_supervisor.rs"]
mod supervisor;

use crate::backoff::{OsRandomSource, RandomSource};
use crate::client_types::{
    LivenessProbe, SessionClientConfig, SessionEvent, TransportLivenessProbe,
};
use crate::liveness::ActiveLivenessProbe;
use crate::resolver::EndpointResolver;
use crate::session::Session;
use supervisor::Supervisor;

#[derive(Clone)]
pub(crate) enum ClientState {
    Disconnected,
    Connected(Arc<Session>),
    Stopped,
}

/// Handle to a background supervisor maintaining an outbound [`Session`].
pub struct SessionClient {
    state_rx: watch::Receiver<ClientState>,
    events_tx: broadcast::Sender<SessionEvent>,
    shutdown_tx: watch::Sender<bool>,
    reconnect_notify: Arc<Notify>,
    task: Option<JoinHandle<()>>,
}

impl SessionClient {
    /// Starts a new [`SessionClient`] using [`TransportLivenessProbe`] and [`OsRandomSource`].
    ///
    /// [`TransportLivenessProbe`] inspects passive connection stats and works with peers that do
    /// not run a [`SessionDispatcher`](crate::dispatch::SessionDispatcher). Use
    /// [`Self::start_active`] for active `NXPG` round-trip liveness checks.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `config` or `local_caps` fails validation.
    pub fn start(
        transport: Arc<dyn Transport>,
        resolver: Arc<dyn EndpointResolver>,
        local_caps: Capabilities,
        config: SessionClientConfig,
    ) -> Result<Self> {
        Self::start_with_probe_and_rng(
            transport,
            resolver,
            local_caps,
            config,
            Arc::new(TransportLivenessProbe),
            Arc::new(OsRandomSource),
        )
    }

    /// Starts a new [`SessionClient`] using [`ActiveLivenessProbe`] and [`OsRandomSource`].
    ///
    /// Requires the remote peer to run a
    /// [`SessionDispatcher`](crate::dispatch::SessionDispatcher) with `enable_ping: true`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `config` or `local_caps` fails validation.
    pub fn start_active(
        transport: Arc<dyn Transport>,
        resolver: Arc<dyn EndpointResolver>,
        local_caps: Capabilities,
        config: SessionClientConfig,
    ) -> Result<Self> {
        Self::start_with_probe_and_rng(
            transport,
            resolver,
            local_caps,
            config,
            Arc::new(ActiveLivenessProbe::new()),
            Arc::new(OsRandomSource),
        )
    }

    /// Starts a new [`SessionClient`] with custom liveness probe and randomness source.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `config` or `local_caps` fails validation.
    pub fn start_with_probe_and_rng(
        transport: Arc<dyn Transport>,
        resolver: Arc<dyn EndpointResolver>,
        local_caps: Capabilities,
        config: SessionClientConfig,
        probe: Arc<dyn LivenessProbe>,
        rng: Arc<dyn RandomSource>,
    ) -> Result<Self> {
        config.validate()?;
        local_caps.validate()?;

        let (state_tx, state_rx) = watch::channel(ClientState::Disconnected);
        let (events_tx, _) = broadcast::channel(config.event_capacity);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let reconnect_notify = Arc::new(Notify::new());
        let supervisor = Supervisor {
            transport,
            resolver,
            local_caps,
            config,
            probe,
            rng,
            state_tx,
            events_tx: events_tx.clone(),
            shutdown_rx,
            reconnect_notify: Arc::clone(&reconnect_notify),
        };
        Ok(Self {
            state_rx,
            events_tx,
            shutdown_tx,
            reconnect_notify,
            task: Some(tokio::spawn(supervisor.run())),
        })
    }

    /// Returns the currently active [`Session`], if connected.
    #[must_use]
    pub fn current_session(&self) -> Option<Arc<Session>> {
        match &*self.state_rx.borrow() {
            ClientState::Connected(session) => Some(Arc::clone(session)),
            ClientState::Disconnected | ClientState::Stopped => None,
        }
    }

    /// Waits until a primary [`Session`] is connected, or returns [`NexarError::Closed`] on stop.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`] if the client stops before connecting.
    pub async fn wait_connected(&self) -> Result<Arc<Session>> {
        let mut rx = self.state_rx.clone();
        loop {
            match &*rx.borrow() {
                ClientState::Connected(session) => return Ok(Arc::clone(session)),
                ClientState::Stopped => return Err(NexarError::Closed),
                ClientState::Disconnected => {}
            }
            if rx.changed().await.is_err() {
                return Err(NexarError::Closed);
            }
        }
    }

    /// Subscribes to the [`SessionEvent`] lifecycle broadcast stream.
    #[must_use]
    pub fn subscribe_events(&self) -> broadcast::Receiver<SessionEvent> {
        self.events_tx.subscribe()
    }

    /// Interrupts the active session or backoff sleep and resets backoff attempt count to `0`.
    pub fn force_reconnect(&self) {
        self.reconnect_notify.notify_one();
    }

    /// Signals the background supervisor to close the active session and stop.
    pub fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
    }

    /// Signals shutdown and awaits supervisor termination.
    pub async fn shutdown_wait(mut self) {
        self.shutdown();
        if let Some(handle) = self.task.take() {
            let _ = handle.await;
        }
    }
}

impl Drop for SessionClient {
    fn drop(&mut self) {
        let _ = self.shutdown_tx.send(true);
        if let Some(handle) = self.task.take() {
            handle.abort();
        }
    }
}
