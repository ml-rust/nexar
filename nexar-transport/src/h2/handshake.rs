//! Client and server TLS + HTTP/2 tunnel handshake routines.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use cyphr_pki::VerificationPurpose;
use h2::Reason;
use http::{Method, Request, Response, StatusCode};
use nexar_core::{NexarError, PeerAddr, Result, TransportKind, TransportTuning};
use rustls_pki_types::ServerName;
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot};
use tokio::task::{JoinHandle, JoinSet};
use tokio_rustls::{TlsAcceptor, TlsConnector};

use crate::h2::io::H2TunnelIo;
use crate::h2::transport::TUNNEL_PATH;
use crate::mux::MuxConnection;
use crate::tls::{
    ALPN_NEXAR_H2, TlsConfig, current_unix_secs, extract_peer_claims_rustls_with_limits,
};

const MAX_CONCURRENT_HANDSHAKES: usize = 64;
const ACCEPT_ERROR_BACKOFF: Duration = Duration::from_millis(50);

fn is_fatal_accept_error(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::InvalidInput
            | std::io::ErrorKind::BrokenPipe
            | std::io::ErrorKind::NotConnected
    )
}
const H2_MIN_FRAME_SIZE: u64 = 16_384;
const H2_MAX_FRAME_SIZE: u64 = 65_536;
const H2_MAX_WINDOW_SIZE: u64 = 0x7fff_ffff;
const MAX_DEADLINE_SECS: u64 = 86_400 * 365;
const ERROR_RESPONSE_FLUSH_TIMEOUT: Duration = Duration::from_millis(250);
const TLS_SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(250);
const GRACEFUL_DRAIN_TIMEOUT: Duration = Duration::from_millis(200);

struct DriverGuard(Option<JoinHandle<()>>);

impl DriverGuard {
    fn take(&mut self) -> Option<JoinHandle<()>> {
        self.0.take()
    }
}

impl Drop for DriverGuard {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

pub(crate) fn deadline_from(timeout: Duration) -> Instant {
    let clamped = timeout.min(Duration::from_secs(MAX_DEADLINE_SECS));
    let now = Instant::now();
    now.checked_add(clamped)
        .unwrap_or_else(|| now + Duration::from_secs(60))
}

pub(crate) fn remaining(
    deadline: Instant,
    stage: &'static str,
    timeout_ms: u64,
) -> Result<Duration> {
    let now = Instant::now();
    if now >= deadline {
        return Err(NexarError::Timeout { stage, timeout_ms });
    }
    Ok(deadline.duration_since(now))
}

pub(crate) fn duration_ms(dur: Duration) -> u64 {
    u64::try_from(dur.as_millis()).unwrap_or(u64::MAX)
}

fn h2_window_params(tuning: &TransportTuning) -> (u32, u32, u32) {
    let stream_win_u64 = tuning.stream_recv_window.clamp(1, H2_MAX_WINDOW_SIZE);
    let conn_win_u64 = tuning
        .conn_recv_window
        .clamp(stream_win_u64, H2_MAX_WINDOW_SIZE);
    let max_frame_u64 = tuning
        .max_frame_bytes
        .clamp(H2_MIN_FRAME_SIZE, H2_MAX_FRAME_SIZE);
    (
        stream_win_u64 as u32,
        conn_win_u64 as u32,
        max_frame_u64 as u32,
    )
}

async fn bounded_tls_shutdown<S: AsyncWrite + Unpin>(stream: &mut S, deadline: Instant) {
    if let Some(rem) = deadline.checked_duration_since(Instant::now()) {
        let _ = tokio::time::timeout(TLS_SHUTDOWN_TIMEOUT.min(rem), stream.shutdown()).await;
    }
}

fn check_alpn(alpn: Option<&[u8]>) -> Result<()> {
    if alpn != Some(ALPN_NEXAR_H2) {
        return Err(NexarError::Tls(
            "HTTP/2 tunnel requires 'h2' ALPN negotiation".into(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn complete_client_h2<S>(
    io: S,
    connector: &TlsConnector,
    tls: &TlsConfig,
    server_name: &str,
    authority: &str,
    local_addr: SocketAddr,
    remote_addr: SocketAddr,
    tuning: &TransportTuning,
    deadline: Instant,
    timeout_ms: u64,
) -> Result<Arc<MuxConnection>>
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let sni = ServerName::try_from(server_name.to_owned()).map_err(|err| {
        NexarError::InvalidConfig(format!("invalid TLS server_name '{server_name}': {err}"))
    })?;
    let mut tls_stream = tokio::time::timeout(
        remaining(deadline, "http2_dial_tls", timeout_ms)?,
        connector.connect(sni, io),
    )
    .await
    .map_err(|_| NexarError::Timeout {
        stage: "http2_dial_tls",
        timeout_ms,
    })?
    .map_err(|err| NexarError::Tls(err.to_string()))?;

    if let Err(err) = check_alpn(tls_stream.get_ref().1.alpn_protocol()) {
        bounded_tls_shutdown(&mut tls_stream, deadline).await;
        return Err(err);
    }

    let purpose = VerificationPurpose::Server {
        server_name: Some(server_name),
    };
    let claims = match extract_peer_claims_rustls_with_limits(
        tls_stream.get_ref().1,
        tls.verifier(),
        tls.revocation(),
        purpose,
        current_unix_secs(),
        tls.limits(),
    ) {
        Ok(claims) => claims,
        Err(err) => {
            bounded_tls_shutdown(&mut tls_stream, deadline).await;
            return Err(err);
        }
    };

    let (stream_win, conn_win, max_frame) = h2_window_params(tuning);
    let mut builder = h2::client::Builder::new();
    builder
        .initial_window_size(stream_win)
        .initial_connection_window_size(conn_win)
        .max_frame_size(max_frame)
        .enable_push(false);
    let (mut send_req, h2_conn) = tokio::time::timeout(
        remaining(deadline, "http2_dial_handshake", timeout_ms)?,
        builder.handshake(tls_stream),
    )
    .await
    .map_err(|_| NexarError::Timeout {
        stage: "http2_dial_handshake",
        timeout_ms,
    })?
    .map_err(|err| NexarError::transport(format!("HTTP/2 client handshake failed: {err}")))?;

    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let mut driver = DriverGuard(Some(tokio::spawn(async move {
        tokio::pin!(h2_conn);
        tokio::select! {
            _ = &mut h2_conn => {}
            _ = shutdown_rx => {
                // Drive queued END_STREAM / control frames within a bounded drain window.
                let _ = tokio::time::timeout(GRACEFUL_DRAIN_TIMEOUT, &mut h2_conn).await;
            }
        }
    })));

    let uri = format!("https://{authority}{TUNNEL_PATH}");
    let request = Request::builder()
        .method(Method::POST)
        .uri(&uri)
        .body(())
        .map_err(|err| {
            NexarError::InvalidConfig(format!("invalid HTTP/2 tunnel URI '{uri}': {err}"))
        })?;

    let (resp_fut, send_stream) = send_req.send_request(request, false).map_err(|err| {
        NexarError::transport(format!("failed sending HTTP/2 tunnel POST request: {err}"))
    })?;

    let response = tokio::time::timeout(
        remaining(deadline, "http2_dial_response", timeout_ms)?,
        resp_fut,
    )
    .await
    .map_err(|_| NexarError::Timeout {
        stage: "http2_dial_response",
        timeout_ms,
    })?
    .map_err(|err| NexarError::transport(format!("HTTP/2 tunnel response failed: {err}")))?;

    if response.status() != StatusCode::OK {
        return Err(NexarError::transport(format!(
            "HTTP/2 tunnel rejected with status {}",
            response.status().as_u16()
        )));
    }

    let io = H2TunnelIo::with_shutdown(
        send_stream,
        response.into_body(),
        driver.take(),
        Some(shutdown_tx),
    );
    MuxConnection::new(
        io,
        claims,
        TransportKind::Http2Tunnel,
        PeerAddr::Socket(local_addr),
        PeerAddr::Socket(remote_addr),
        tuning,
        true,
    )
}

pub(crate) fn spawn_accept_driver(
    listener: TcpListener,
    acceptor: TlsAcceptor,
    tls: TlsConfig,
    local_addr: SocketAddr,
    tuning: TransportTuning,
    handshake_timeout: Duration,
    tx: mpsc::Sender<Result<Arc<MuxConnection>>>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut handshakes = JoinSet::new();
        loop {
            tokio::select! {
                () = tx.closed() => break,
                incoming = listener.accept(), if handshakes.len() < MAX_CONCURRENT_HANDSHAKES => {
                    let (tcp, remote_addr) = match incoming {
                        Ok(pair) => pair,
                        Err(err) => {
                            if is_fatal_accept_error(&err) || tx.is_closed() {
                                break;
                            }
                            tracing::warn!(error = %err, "transient HTTP/2 accept error; backing off");
                            tokio::select! {
                                () = tx.closed() => break,
                                () = tokio::time::sleep(ACCEPT_ERROR_BACKOFF) => {}
                            }
                            continue;
                        }
                    };
                    let acceptor = acceptor.clone();
                    let tls = tls.clone();
                    let tx = tx.clone();
                    handshakes.spawn(async move {
                        let res = accept_one(
                            tcp,
                            remote_addr,
                            &acceptor,
                            &tls,
                            local_addr,
                            &tuning,
                            handshake_timeout,
                        )
                        .await;
                        if res.is_ok() {
                            let _ = tx.send(res).await;
                        } else {
                            let _ = tx.try_send(res);
                        }
                    });
                }
                _ = handshakes.join_next(), if !handshakes.is_empty() => {}
            }
        }
    })
}

async fn accept_one(
    tcp: TcpStream,
    remote_addr: SocketAddr,
    acceptor: &TlsAcceptor,
    tls: &TlsConfig,
    local_addr: SocketAddr,
    tuning: &TransportTuning,
    handshake_timeout: Duration,
) -> Result<Arc<MuxConnection>> {
    tcp.set_nodelay(true)?;
    let timeout_ms = duration_ms(handshake_timeout);
    let deadline = deadline_from(handshake_timeout);

    let mut tls_stream = tokio::time::timeout(
        remaining(deadline, "http2_accept_tls", timeout_ms)?,
        acceptor.accept(tcp),
    )
    .await
    .map_err(|_| NexarError::Timeout {
        stage: "http2_accept_tls",
        timeout_ms,
    })?
    .map_err(|err| NexarError::Tls(err.to_string()))?;

    if let Err(err) = check_alpn(tls_stream.get_ref().1.alpn_protocol()) {
        bounded_tls_shutdown(&mut tls_stream, deadline).await;
        return Err(err);
    }

    let claims = match extract_peer_claims_rustls_with_limits(
        tls_stream.get_ref().1,
        tls.verifier(),
        tls.revocation(),
        VerificationPurpose::Client,
        current_unix_secs(),
        tls.limits(),
    ) {
        Ok(claims) => claims,
        Err(err) => {
            bounded_tls_shutdown(&mut tls_stream, deadline).await;
            return Err(err);
        }
    };

    let (stream_win, conn_win, max_frame) = h2_window_params(tuning);
    let mut builder = h2::server::Builder::new();
    builder
        .initial_window_size(stream_win)
        .initial_connection_window_size(conn_win)
        .max_frame_size(max_frame)
        .max_concurrent_streams(1);
    let mut h2_conn = tokio::time::timeout(
        remaining(deadline, "http2_accept_handshake", timeout_ms)?,
        builder.handshake(tls_stream),
    )
    .await
    .map_err(|_| NexarError::Timeout {
        stage: "http2_accept_handshake",
        timeout_ms,
    })?
    .map_err(|err| NexarError::transport(format!("HTTP/2 server handshake failed: {err}")))?;

    let next = tokio::time::timeout(
        remaining(deadline, "http2_accept_request", timeout_ms)?,
        h2_conn.accept(),
    )
    .await
    .map_err(|_| NexarError::Timeout {
        stage: "http2_accept_request",
        timeout_ms,
    })?;

    let (req, mut respond) = match next {
        None => {
            return Err(NexarError::transport(
                "HTTP/2 peer closed before opening tunnel request",
            ));
        }
        Some(Err(err)) => {
            return Err(NexarError::transport(format!(
                "HTTP/2 accept request failed: {err}"
            )));
        }
        Some(Ok(pair)) => pair,
    };

    if req.method() != Method::POST {
        send_error_response(
            &mut respond,
            h2_conn,
            StatusCode::METHOD_NOT_ALLOWED,
            deadline,
        )
        .await;
        return Err(NexarError::transport(format!(
            "HTTP/2 tunnel rejected method {}",
            req.method()
        )));
    }
    if req.uri().path() != TUNNEL_PATH {
        send_error_response(&mut respond, h2_conn, StatusCode::NOT_FOUND, deadline).await;
        return Err(NexarError::transport(format!(
            "HTTP/2 tunnel rejected path {}",
            req.uri().path()
        )));
    }

    let ok_resp = Response::builder()
        .status(StatusCode::OK)
        .body(())
        .map_err(|err| NexarError::transport(format!("failed building 200 OK response: {err}")))?;
    let send_stream = respond
        .send_response(ok_resp, false)
        .map_err(|err| NexarError::transport(format!("failed sending 200 OK response: {err}")))?;

    let (shutdown_tx, mut shutdown_rx) = oneshot::channel();
    let driver = tokio::spawn(async move {
        loop {
            tokio::select! {
                extra = h2_conn.accept() => {
                    match extra {
                        Some(Ok((_, mut extra_respond))) => {
                            extra_respond.send_reset(Reason::REFUSED_STREAM);
                        }
                        Some(Err(_)) | None => break,
                    }
                }
                _ = &mut shutdown_rx => {
                    h2_conn.graceful_shutdown();
                    let _ = tokio::time::timeout(GRACEFUL_DRAIN_TIMEOUT, async {
                        while let Some(extra) = h2_conn.accept().await {
                            match extra {
                                Ok((_, mut extra_respond)) => {
                                    extra_respond.send_reset(Reason::REFUSED_STREAM);
                                }
                                Err(_) => break,
                            }
                        }
                    }).await;
                    break;
                }
            }
        }
    });

    let io = H2TunnelIo::with_shutdown(
        send_stream,
        req.into_body(),
        Some(driver),
        Some(shutdown_tx),
    );
    MuxConnection::new(
        io,
        claims,
        TransportKind::Http2Tunnel,
        PeerAddr::Socket(local_addr),
        PeerAddr::Socket(remote_addr),
        tuning,
        false,
    )
}

async fn send_error_response<S>(
    respond: &mut h2::server::SendResponse<bytes::Bytes>,
    mut h2_conn: h2::server::Connection<S, bytes::Bytes>,
    status: StatusCode,
    deadline: Instant,
) where
    S: AsyncRead + AsyncWrite + Unpin,
{
    if let Ok(resp) = Response::builder().status(status).body(()) {
        let _ = respond.send_response(resp, true);
        h2_conn.graceful_shutdown();
        if let Some(rem) = deadline.checked_duration_since(Instant::now()) {
            let _ = tokio::time::timeout(ERROR_RESPONSE_FLUSH_TIMEOUT.min(rem), async {
                while let Some(next) = h2_conn.accept().await {
                    match next {
                        Ok((_, mut extra_respond)) => {
                            extra_respond.send_reset(Reason::REFUSED_STREAM);
                        }
                        Err(_) => break,
                    }
                }
            })
            .await;
        }
    }
}
