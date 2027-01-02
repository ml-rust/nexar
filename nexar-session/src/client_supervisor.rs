//! Background supervisor loop for [`SessionClient`](crate::client::SessionClient).

use std::sync::Arc;
use std::time::Duration;

use nexar_core::{
    Capabilities, DialTarget, MetricsSink, NexarError, Result, SessionId, TrafficClass, Transport,
};
use tokio::sync::{Notify, broadcast, watch};
use tokio::time::Instant;

use crate::backoff::{BackoffState, RandomSource};
use crate::client::ClientState;
use crate::client_types::{LivenessProbe, SessionClientConfig, SessionEvent};
use crate::handshake::{SessionConnRole, handshake_dialer};
use crate::resolver::{EndpointResolver, ResolvedEndpoint};
use crate::session::{Session, SessionMode};

const MAX_SAFE_TIMEOUT: Duration = Duration::from_secs(86_400 * 365);

struct ActiveSessionGuard {
    metrics: Arc<dyn MetricsSink>,
}

impl ActiveSessionGuard {
    fn acquire(metrics: Arc<dyn MetricsSink>) -> Self {
        metrics.add_active_sessions(1);
        Self { metrics }
    }
}

impl Drop for ActiveSessionGuard {
    fn drop(&mut self) {
        self.metrics.add_active_sessions(-1);
    }
}

enum MonitorExit {
    Shutdown,
    ForceReconnect,
    Disconnected { reason: String, uptime: Duration },
}

enum ProbeOutcome {
    Healthy,
    Failed(String),
    Interrupted(MonitorExit),
}

enum AttachExit {
    Continue,
    Shutdown,
    ForceReconnect,
}

pub(crate) struct Supervisor {
    pub(crate) transport: Arc<dyn Transport>,
    pub(crate) resolver: Arc<dyn EndpointResolver>,
    pub(crate) local_caps: Capabilities,
    pub(crate) config: SessionClientConfig,
    pub(crate) probe: Arc<dyn LivenessProbe>,
    pub(crate) rng: Arc<dyn RandomSource>,
    pub(crate) state_tx: watch::Sender<ClientState>,
    pub(crate) events_tx: broadcast::Sender<SessionEvent>,
    pub(crate) shutdown_rx: watch::Receiver<bool>,
    pub(crate) reconnect_notify: Arc<Notify>,
}

async fn wait_shutdown(rx: &mut watch::Receiver<bool>) {
    let _ = rx.wait_for(|&s| s).await;
}

impl Supervisor {
    pub(crate) async fn run(mut self) {
        let mut backoff = BackoffState::new(self.config.backoff);
        let mut has_connected_before = false;

        loop {
            if self.is_shutdown() {
                break;
            }
            let endpoints = match self.resolve_endpoints().await {
                Ok(eps) => eps,
                Err(_) if self.is_shutdown() => break,
                Err(err) => {
                    tracing::debug!(error = %err, "endpoint resolution failed");
                    if self.sleep_backoff(&mut backoff, false).await {
                        break;
                    }
                    continue;
                }
            };
            if endpoints.is_empty() {
                if self.sleep_backoff(&mut backoff, false).await {
                    break;
                }
                continue;
            }

            let mut connected = false;
            let mut reset_backoff = false;
            let mut saw_auth_error = false;
            let mut stop_now = false;
            let mut forced_reconnect = false;

            for ep in endpoints {
                if self.is_shutdown() {
                    stop_now = true;
                    break;
                }
                if has_connected_before {
                    self.config.metrics.record_reconnect();
                }
                self.emit(SessionEvent::Connecting {
                    endpoint: ep.target.clone(),
                    attempt: backoff.attempt(),
                });

                match self.connect_primary(&ep).await {
                    Ok((session, session_id)) => {
                        self.config.metrics.record_handshake(true);
                        let active_guard =
                            ActiveSessionGuard::acquire(Arc::clone(&self.config.metrics));
                        has_connected_before = true;
                        connected = true;

                        let peer_id = session.peer_claims().peer_id;
                        let transport_kind = session.transport_kind();
                        let _ = self
                            .state_tx
                            .send(ClientState::Connected(Arc::clone(&session)));
                        self.emit(SessionEvent::Connected {
                            session_id,
                            endpoint: ep.target.clone(),
                            peer_id,
                            transport_kind,
                        });

                        let exit = if self.config.session.mode == SessionMode::MultiClass {
                            match self
                                .attach_secondaries(&session, session_id, &ep.target)
                                .await
                            {
                                AttachExit::Continue => {
                                    self.monitor_session(&session, session_id).await
                                }
                                AttachExit::Shutdown => MonitorExit::Shutdown,
                                AttachExit::ForceReconnect => MonitorExit::ForceReconnect,
                            }
                        } else {
                            self.monitor_session(&session, session_id).await
                        };

                        let _ = self.state_tx.send(ClientState::Disconnected);
                        drop(active_guard);

                        match exit {
                            MonitorExit::Shutdown => {
                                session.close(0, "client shutdown");
                                self.emit(SessionEvent::Disconnected {
                                    session_id,
                                    reason: "client shutdown".into(),
                                });
                                stop_now = true;
                            }
                            MonitorExit::ForceReconnect => {
                                session.close(0, "force reconnect");
                                self.emit(SessionEvent::Disconnected {
                                    session_id,
                                    reason: "force reconnect".into(),
                                });
                                backoff.reset();
                                forced_reconnect = true;
                            }
                            MonitorExit::Disconnected { reason, uptime } => {
                                self.emit(SessionEvent::Disconnected { session_id, reason });
                                reset_backoff = backoff.record_healthy_uptime(uptime);
                            }
                        }
                        break;
                    }
                    Err(err) if self.is_shutdown() => {
                        tracing::debug!(error = %err, "dial interrupted by shutdown");
                        stop_now = true;
                        break;
                    }
                    Err(err) => {
                        self.config.metrics.record_handshake(false);
                        if err.is_revoked() {
                            self.config.metrics.record_revocation();
                        }
                        if err.is_auth_error() {
                            saw_auth_error = true;
                            self.config.metrics.record_auth_error();
                            self.emit(SessionEvent::AuthRejected {
                                endpoint: ep.target.clone(),
                                error: err.to_string(),
                            });
                            if self.config.backoff.stop_on_auth_error {
                                stop_now = true;
                                break;
                            }
                        }
                    }
                }
            }

            if stop_now {
                break;
            }
            if forced_reconnect || (connected && reset_backoff) {
                continue;
            }
            if self
                .sleep_backoff(&mut backoff, !connected && saw_auth_error)
                .await
            {
                break;
            }
        }

        let _ = self.state_tx.send(ClientState::Stopped);
        self.emit(SessionEvent::Stopped);
    }

    async fn resolve_endpoints(&mut self) -> Result<Vec<ResolvedEndpoint>> {
        tokio::select! {
            biased;
            () = wait_shutdown(&mut self.shutdown_rx) => Err(NexarError::Closed),
            res = self.resolver.resolve() => res,
        }
    }

    async fn connect_primary(
        &mut self,
        ep: &ResolvedEndpoint,
    ) -> Result<(Arc<Session>, SessionId)> {
        let session_id = SessionId(self.rng.next_u128());
        let conn = tokio::select! {
            biased;
            () = wait_shutdown(&mut self.shutdown_rx) => return Err(NexarError::Closed),
            res = self.transport.dial(ep.target.clone(), self.config.profile) => res?,
        };
        let session = tokio::select! {
            biased;
            () = wait_shutdown(&mut self.shutdown_rx) => {
                conn.close(0, "client shutdown");
                return Err(NexarError::Closed);
            }
            res = Session::dial_single(Arc::clone(&conn), session_id, &self.local_caps, self.config.session) => res?,
        };
        Ok((session, session_id))
    }

    async fn attach_secondaries(
        &mut self,
        session: &Arc<Session>,
        session_id: SessionId,
        target: &DialTarget,
    ) -> AttachExit {
        let classes: Vec<TrafficClass> = self.config.secondary_classes.clone();
        for class in classes {
            if self.is_shutdown() {
                return AttachExit::Shutdown;
            }
            if session.is_closed() {
                return AttachExit::Continue;
            }

            enum DialStep {
                Conn(Arc<dyn nexar_core::Connection>),
                Failed(String),
                Exit(AttachExit),
            }
            let dial_step = tokio::select! {
                biased;
                () = wait_shutdown(&mut self.shutdown_rx) => DialStep::Exit(AttachExit::Shutdown),
                () = self.reconnect_notify.notified() => DialStep::Exit(AttachExit::ForceReconnect),
                res = self.transport.dial(target.clone(), self.config.profile) => match res {
                    Ok(c) => DialStep::Conn(c),
                    Err(err) => DialStep::Failed(err.to_string()),
                },
            };
            let conn = match dial_step {
                DialStep::Conn(c) => c,
                DialStep::Failed(error) => {
                    self.emit(SessionEvent::SecondaryAttachFailed {
                        session_id,
                        class,
                        error,
                    });
                    continue;
                }
                DialStep::Exit(exit) => return exit,
            };

            let hs_res = tokio::select! {
                biased;
                () = wait_shutdown(&mut self.shutdown_rx) => {
                    conn.close(0, "client shutdown");
                    return AttachExit::Shutdown;
                }
                () = self.reconnect_notify.notified() => {
                    conn.close(0, "force reconnect");
                    return AttachExit::ForceReconnect;
                }
                res = handshake_dialer(
                    conn.as_ref(),
                    session_id,
                    class,
                    SessionConnRole::Secondary,
                    &self.local_caps,
                    self.config.session.handshake_timeout,
                ) => res,
            };

            match hs_res {
                Ok(_) => match session.attach_connection(class, Arc::clone(&conn)) {
                    Ok(()) => self.emit(SessionEvent::SecondaryAttached { session_id, class }),
                    Err(err) => {
                        conn.close(0, "secondary attach failed");
                        self.emit(SessionEvent::SecondaryAttachFailed {
                            session_id,
                            class,
                            error: err.to_string(),
                        });
                    }
                },
                Err(err) => {
                    conn.close(0, "secondary handshake failed");
                    self.emit(SessionEvent::SecondaryAttachFailed {
                        session_id,
                        class,
                        error: err.to_string(),
                    });
                }
            }
        }
        AttachExit::Continue
    }

    async fn monitor_session(
        &mut self,
        session: &Arc<Session>,
        session_id: SessionId,
    ) -> MonitorExit {
        let connected_at = Instant::now();
        let interval_dur = self.config.liveness_interval.min(MAX_SAFE_TIMEOUT);
        let probing = !interval_dur.is_zero();
        let mut ticker = probing.then(|| {
            let mut iv = tokio::time::interval(interval_dur);
            iv.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            iv
        });
        if let Some(iv) = &mut ticker {
            let _ = iv.tick().await;
        }
        let mut missed_probes = 0u32;

        loop {
            let probe_tick = tokio::select! {
                biased;
                () = wait_shutdown(&mut self.shutdown_rx) => return MonitorExit::Shutdown,
                () = self.reconnect_notify.notified() => return MonitorExit::ForceReconnect,
                err = session.closed() => {
                    return MonitorExit::Disconnected {
                        reason: err.to_string(),
                        uptime: connected_at.elapsed(),
                    };
                }
                () = async {
                    if let Some(iv) = &mut ticker {
                        let _ = iv.tick().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                }, if probing => true,
            };
            if probe_tick {
                match self.run_probe_step(session, connected_at).await {
                    ProbeOutcome::Healthy => missed_probes = 0,
                    ProbeOutcome::Interrupted(exit) => return exit,
                    ProbeOutcome::Failed(err_msg) => {
                        missed_probes = missed_probes.saturating_add(1);
                        self.emit(SessionEvent::LivenessFailed {
                            session_id,
                            missed_probes,
                            error: err_msg.clone(),
                        });
                        if missed_probes >= self.config.max_missed_probes {
                            let reason = format!(
                                "liveness failed after {missed_probes} missed probes: {err_msg}"
                            );
                            session.close(0, &reason);
                            return MonitorExit::Disconnected {
                                reason,
                                uptime: connected_at.elapsed(),
                            };
                        }
                    }
                }
            }
        }
    }

    async fn run_probe_step(
        &mut self,
        session: &Arc<Session>,
        connected_at: Instant,
    ) -> ProbeOutcome {
        let timeout_dur = self.config.liveness_timeout.min(MAX_SAFE_TIMEOUT);
        tokio::select! {
            biased;
            () = wait_shutdown(&mut self.shutdown_rx) => ProbeOutcome::Interrupted(MonitorExit::Shutdown),
            () = self.reconnect_notify.notified() => ProbeOutcome::Interrupted(MonitorExit::ForceReconnect),
            err = session.closed() => ProbeOutcome::Interrupted(MonitorExit::Disconnected {
                reason: err.to_string(),
                uptime: connected_at.elapsed(),
            }),
            res = tokio::time::timeout(timeout_dur, self.probe.probe(session)) => match res {
                Ok(Ok(_rtt)) => ProbeOutcome::Healthy,
                Ok(Err(err)) => ProbeOutcome::Failed(err.to_string()),
                Err(_) => ProbeOutcome::Failed(format!(
                    "liveness probe timed out after {} ms",
                    timeout_dur.as_millis()
                )),
            }
        }
    }

    async fn sleep_backoff(&mut self, backoff: &mut BackoffState, auth_error: bool) -> bool {
        let (attempt, raw_delay) = if auth_error {
            backoff.next_auth_delay(self.rng.as_ref())
        } else {
            backoff.next_delay(self.rng.as_ref())
        };
        let delay = raw_delay.min(MAX_SAFE_TIMEOUT);
        self.emit(SessionEvent::BackoffScheduled {
            attempt,
            delay,
            auth_error,
        });

        tokio::select! {
            biased;
            () = wait_shutdown(&mut self.shutdown_rx) => true,
            () = self.reconnect_notify.notified() => {
                backoff.reset();
                false
            }
            () = tokio::time::sleep(delay) => false,
        }
    }

    fn is_shutdown(&self) -> bool {
        *self.shutdown_rx.borrow()
    }

    fn emit(&self, event: SessionEvent) {
        let _ = self.events_tx.send(event);
    }
}
