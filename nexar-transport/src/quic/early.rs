//! Explicit opt-in 0-RTT QUIC dial handle with post-handshake claim verification.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use cyphr_pki::VerificationPurpose;
use nexar_core::{Connection, PeerAddr, Priority, Result, SendStream};

use crate::quic::connection::{QuicConnection, QuicCounters, verify_and_wrap_connection};
use crate::quic::stream::{QuicSendStream, map_closed_stream, map_conn_err};
use crate::quic::transport::map_handshake_err;
use crate::tls::TlsConfig;

pub(crate) struct ZeroRttState {
    pub(crate) conn: quinn::Connection,
    pub(crate) accepted: quinn::ZeroRttAccepted,
    pub(crate) local_addr: SocketAddr,
    pub(crate) remote_addr: PeerAddr,
    pub(crate) server_name: String,
    pub(crate) tls: TlsConfig,
    pub(crate) counters: Arc<QuicCounters>,
}

pub(crate) enum EarlyState {
    ZeroRtt(Box<ZeroRttState>),
    OneRtt(Arc<QuicConnection>),
}

/// Handle returned by [`crate::QuicTransport::dial_early`] prior to completing 1-RTT verification.
pub struct EarlyQuicConnection {
    state: EarlyState,
}

impl EarlyQuicConnection {
    pub(crate) fn new(state: EarlyState) -> Self {
        Self { state }
    }

    /// Returns `true` when 0-RTT early data is active prior to handshake completion.
    #[must_use]
    pub fn is_zero_rtt(&self) -> bool {
        matches!(self.state, EarlyState::ZeroRtt(_))
    }

    /// Returns the local socket address.
    #[must_use]
    pub fn local_addr(&self) -> PeerAddr {
        match &self.state {
            EarlyState::ZeroRtt(state) => PeerAddr::Socket(state.local_addr),
            EarlyState::OneRtt(conn) => conn.local_addr(),
        }
    }

    /// Returns the remote socket address.
    #[must_use]
    pub fn remote_addr(&self) -> PeerAddr {
        match &self.state {
            EarlyState::ZeroRtt(state) => state.remote_addr.clone(),
            EarlyState::OneRtt(conn) => conn.remote_addr(),
        }
    }

    /// Opens a caller-verified idempotent unidirectional stream during 0-RTT or 1-RTT fallback.
    ///
    /// # Errors
    ///
    /// Returns stream open or closed errors if the connection cannot open a stream.
    pub async fn open_early_uni(&self, priority: Priority) -> Result<Box<dyn SendStream>> {
        match &self.state {
            EarlyState::ZeroRtt(state) => {
                let send = state.conn.open_uni().await.map_err(map_conn_err)?;
                send.set_priority(priority.to_quinn_priority())
                    .map_err(map_closed_stream)?;
                state
                    .counters
                    .streams_opened
                    .fetch_add(1, Ordering::Relaxed);
                Ok(Box::new(QuicSendStream::new(
                    send,
                    Arc::clone(&state.counters.bytes_sent),
                    Arc::clone(&state.counters.streams_closed),
                )))
            }
            EarlyState::OneRtt(conn) => conn.open_uni(priority).await,
        }
    }

    /// Awaits full handshake completion, verifies server claims, and returns `(conn, zero_rtt_accepted)`.
    ///
    /// # Errors
    ///
    /// Returns handshake, revocation, or peer verification errors if the connection closes or
    /// fails post-handshake checks.
    pub async fn finish_handshake(self) -> Result<(Arc<QuicConnection>, bool)> {
        match self.state {
            EarlyState::OneRtt(conn) => Ok((conn, false)),
            EarlyState::ZeroRtt(state) => {
                let ZeroRttState {
                    conn,
                    accepted,
                    local_addr,
                    server_name,
                    tls,
                    counters,
                    ..
                } = *state;
                let zero_rtt_accepted = accepted.await;
                if let Some(err) = conn.close_reason() {
                    return Err(map_handshake_err(err));
                }
                let purpose = VerificationPurpose::Server {
                    server_name: Some(&server_name),
                };
                let qc =
                    verify_and_wrap_connection(conn, &tls, purpose, local_addr, Some(counters))?;
                Ok((qc, zero_rtt_accepted))
            }
        }
    }
}
