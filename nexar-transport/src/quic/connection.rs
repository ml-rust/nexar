//! Authenticated QUIC connection wrapper implementing `nexar_core::Connection`.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cyphr_pki::VerificationPurpose;
use cyphr_quic::CyphrHandshakeData;
use nexar_core::{
    BiStream, BoxFuture, Connection, ConnectionStats, NexarError, PeerAddr, PeerClaims, Priority,
    RecvStream, Result, SendStream, TransportKind,
};
use quinn::VarInt;

use crate::quic::stream::{
    QuicRecvStream, QuicSendStream, make_bi_stream, map_closed_stream, map_conn_err,
};
use crate::tls::{
    TlsConfig, current_unix_secs, extract_peer_claims_quinn_with_limits, extract_quic_posture,
};

const PEER_VERIFY_CLOSE_CODE: u32 = 0x02;

#[derive(Default)]
pub(crate) struct QuicCounters {
    pub(crate) bytes_sent: Arc<AtomicU64>,
    pub(crate) bytes_recv: Arc<AtomicU64>,
    pub(crate) streams_opened: AtomicU64,
    pub(crate) streams_closed: Arc<AtomicU64>,
    pub(crate) datagrams_sent: AtomicU64,
    pub(crate) datagrams_recv: AtomicU64,
}

impl QuicCounters {
    pub(crate) fn snapshot(&self, rtt: std::time::Duration) -> ConnectionStats {
        ConnectionStats {
            rtt: Some(rtt),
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

/// Authenticated QUIC connection backed by `quinn` and `cyphr-quic`.
///
/// Unidirectional streams are allocated directly via `quinn::Connection::open_uni()`, which is a
/// local counter increment with zero network round-trips whenever peer stream credit is available.
/// `TransportTuning::preopened_stream_pool` is treated as a tuning hint rather than pre-allocated
/// wire streams so unused streams never emit phantom FINs or stall behind peer credit limits.
pub struct QuicConnection {
    conn: quinn::Connection,
    claims: PeerClaims,
    local_addr: PeerAddr,
    remote_addr: PeerAddr,
    counters: Arc<QuicCounters>,
}

impl QuicConnection {
    pub(crate) fn new(
        conn: quinn::Connection,
        claims: PeerClaims,
        local_addr: SocketAddr,
        counters: Arc<QuicCounters>,
    ) -> Self {
        let remote_addr = PeerAddr::Socket(conn.remote_address());
        Self {
            conn,
            claims,
            local_addr: PeerAddr::Socket(local_addr),
            remote_addr,
            counters,
        }
    }

    /// Returns the negotiated TLS 1.3 handshake posture for this connection, if available.
    #[must_use]
    pub fn posture(&self) -> Option<CyphrHandshakeData> {
        extract_quic_posture(&self.conn)
    }
}

impl Connection for QuicConnection {
    fn peer_claims(&self) -> &PeerClaims {
        &self.claims
    }

    fn transport_kind(&self) -> TransportKind {
        TransportKind::Quic
    }

    fn remote_addr(&self) -> PeerAddr {
        self.remote_addr.clone()
    }

    fn local_addr(&self) -> PeerAddr {
        self.local_addr.clone()
    }

    fn open_bi(&self, priority: Priority) -> BoxFuture<'_, Result<Box<dyn BiStream>>> {
        Box::pin(async move {
            let (send, recv) = self.conn.open_bi().await.map_err(map_conn_err)?;
            send.set_priority(priority.to_quinn_priority())
                .map_err(map_closed_stream)?;
            self.counters.streams_opened.fetch_add(2, Ordering::Relaxed);
            Ok(make_bi_stream(
                send,
                recv,
                Arc::clone(&self.counters.bytes_sent),
                Arc::clone(&self.counters.bytes_recv),
                Arc::clone(&self.counters.streams_closed),
            ))
        })
    }

    fn accept_bi(&self) -> BoxFuture<'_, Result<Box<dyn BiStream>>> {
        Box::pin(async move {
            let (send, recv) = self.conn.accept_bi().await.map_err(map_conn_err)?;
            self.counters.streams_opened.fetch_add(2, Ordering::Relaxed);
            Ok(make_bi_stream(
                send,
                recv,
                Arc::clone(&self.counters.bytes_sent),
                Arc::clone(&self.counters.bytes_recv),
                Arc::clone(&self.counters.streams_closed),
            ))
        })
    }

    fn open_uni(&self, priority: Priority) -> BoxFuture<'_, Result<Box<dyn SendStream>>> {
        Box::pin(async move {
            let send = self.conn.open_uni().await.map_err(map_conn_err)?;
            send.set_priority(priority.to_quinn_priority())
                .map_err(map_closed_stream)?;
            self.counters.streams_opened.fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(QuicSendStream::new(
                send,
                Arc::clone(&self.counters.bytes_sent),
                Arc::clone(&self.counters.streams_closed),
            )) as Box<dyn SendStream>)
        })
    }

    fn accept_uni(&self) -> BoxFuture<'_, Result<Box<dyn RecvStream>>> {
        Box::pin(async move {
            let recv = self.conn.accept_uni().await.map_err(map_conn_err)?;
            self.counters.streams_opened.fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(QuicRecvStream::new(
                recv,
                Arc::clone(&self.counters.bytes_recv),
                Arc::clone(&self.counters.streams_closed),
            )) as Box<dyn RecvStream>)
        })
    }

    fn max_datagram_size(&self) -> Option<usize> {
        self.conn.max_datagram_size()
    }

    fn send_datagram(&self, payload: Bytes) -> Result<()> {
        let len = payload.len();
        if let Some(max) = self.conn.max_datagram_size()
            && len > max
        {
            return Err(NexarError::FrameTooLarge {
                len: u64::try_from(len).unwrap_or(u64::MAX),
                max: u64::try_from(max).unwrap_or(u64::MAX),
            });
        }
        match self.conn.send_datagram(payload) {
            Ok(()) => {
                self.counters.datagrams_sent.fetch_add(1, Ordering::Relaxed);
                self.counters
                    .bytes_sent
                    .fetch_add(u64::try_from(len).unwrap_or(u64::MAX), Ordering::Relaxed);
                Ok(())
            }
            Err(quinn::SendDatagramError::TooLarge) => Err(NexarError::FrameTooLarge {
                len: u64::try_from(len).unwrap_or(u64::MAX),
                max: u64::try_from(self.conn.max_datagram_size().unwrap_or(0)).unwrap_or(u64::MAX),
            }),
            Err(
                quinn::SendDatagramError::UnsupportedByPeer | quinn::SendDatagramError::Disabled,
            ) => Err(NexarError::Unsupported {
                feature: "datagrams",
            }),
            Err(quinn::SendDatagramError::ConnectionLost(err)) => Err(map_conn_err(err)),
        }
    }

    fn recv_datagram(&self) -> BoxFuture<'_, Result<Bytes>> {
        Box::pin(async move {
            let data = self.conn.read_datagram().await.map_err(map_conn_err)?;
            let len = u64::try_from(data.len()).unwrap_or(u64::MAX);
            self.counters.datagrams_recv.fetch_add(1, Ordering::Relaxed);
            self.counters.bytes_recv.fetch_add(len, Ordering::Relaxed);
            Ok(data)
        })
    }

    fn stats(&self) -> ConnectionStats {
        self.counters.snapshot(self.conn.rtt())
    }

    fn close(&self, code: u32, reason: &str) {
        self.conn.close(VarInt::from_u32(code), reason.as_bytes());
    }

    fn closed(&self) -> BoxFuture<'_, NexarError> {
        Box::pin(async move { map_conn_err(self.conn.closed().await) })
    }
}

pub(crate) fn verify_and_wrap_connection(
    conn: quinn::Connection,
    tls: &TlsConfig,
    purpose: VerificationPurpose<'_>,
    local_addr: SocketAddr,
    counters: Option<Arc<QuicCounters>>,
) -> Result<Arc<QuicConnection>> {
    let claims = match extract_peer_claims_quinn_with_limits(
        &conn,
        tls.verifier(),
        tls.revocation(),
        purpose,
        current_unix_secs(),
        tls.limits(),
    ) {
        Ok(claims) => claims,
        Err(err) => {
            conn.close(
                VarInt::from_u32(PEER_VERIFY_CLOSE_CODE),
                b"peer verification failed",
            );
            return Err(err);
        }
    };
    let counters = counters.unwrap_or_else(|| Arc::new(QuicCounters::default()));
    Ok(Arc::new(QuicConnection::new(
        conn, claims, local_addr, counters,
    )))
}
