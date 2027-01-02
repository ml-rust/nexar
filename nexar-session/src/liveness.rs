//! Active `NXPG` ping/pong liveness probe for [`SessionClient`](crate::client::SessionClient).

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use nexar_core::{BoxFuture, NexarError, Priority, RecvStream, Result, SendStream, TrafficClass};

use crate::backoff::{OsRandomSource, RandomSource};
use crate::client_types::LivenessProbe;
use crate::dispatch::{PING_FRAME_LEN, decode_ping_frame, encode_ping_frame};
use crate::session::Session;

const PING_ABORT_CODE: u32 = 4201;

struct PingStreamGuard {
    send: Option<Box<dyn SendStream>>,
    recv: Option<Box<dyn RecvStream>>,
    send_finished: bool,
    recv_drained: bool,
}

impl PingStreamGuard {
    fn new(send: Box<dyn SendStream>, recv: Box<dyn RecvStream>) -> Self {
        Self {
            send: Some(send),
            recv: Some(recv),
            send_finished: false,
            recv_drained: false,
        }
    }

    fn send_mut(&mut self) -> Result<&mut (dyn SendStream + 'static)> {
        self.send.as_deref_mut().ok_or(NexarError::Closed)
    }

    fn recv_mut(&mut self) -> Result<&mut (dyn RecvStream + 'static)> {
        self.recv.as_deref_mut().ok_or(NexarError::Closed)
    }
}

impl Drop for PingStreamGuard {
    fn drop(&mut self) {
        if !self.send_finished
            && let Some(mut send) = self.send.take()
        {
            let _ = send.reset(PING_ABORT_CODE);
        }
        if !self.recv_drained
            && let Some(mut recv) = self.recv.take()
        {
            let _ = recv.stop(PING_ABORT_CODE);
        }
    }
}

/// Active liveness probe that opens a control bi-stream and exchanges an `NXPG` nonce ping/pong.
///
/// The remote peer must run a [`SessionDispatcher`](crate::dispatch::SessionDispatcher) with
/// `enable_ping: true`.
#[derive(Clone)]
pub struct ActiveLivenessProbe {
    rng: Arc<dyn RandomSource>,
}

impl ActiveLivenessProbe {
    /// Creates an [`ActiveLivenessProbe`] backed by [`OsRandomSource`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            rng: Arc::new(OsRandomSource),
        }
    }

    /// Creates an [`ActiveLivenessProbe`] using an injected [`RandomSource`].
    #[must_use]
    pub fn with_rng(rng: Arc<dyn RandomSource>) -> Self {
        Self { rng }
    }
}

impl Default for ActiveLivenessProbe {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for ActiveLivenessProbe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ActiveLivenessProbe")
            .finish_non_exhaustive()
    }
}

impl LivenessProbe for ActiveLivenessProbe {
    fn probe<'a>(&'a self, session: &'a Arc<Session>) -> BoxFuture<'a, Result<Duration>> {
        Box::pin(async move {
            if session.is_closed() {
                return Err(NexarError::Closed);
            }
            let start = Instant::now();
            let stream = session
                .open_bi(TrafficClass::Control, Priority::CONTROL)
                .await?;
            let (send, recv) = stream.split();
            let mut guard = PingStreamGuard::new(send, recv);

            let nonce = self.rng.next_u64();
            let frame = encode_ping_frame(nonce);
            guard
                .send_mut()?
                .write_chunk(Bytes::copy_from_slice(&frame))
                .await?;
            guard.send_mut()?.finish().await?;
            guard.send_finished = true;

            let pong = guard.recv_mut()?.read_exact(PING_FRAME_LEN).await?;
            let echoed = decode_ping_frame(&pong)?;
            if echoed != nonce {
                return Err(NexarError::DecodeFailed(format!(
                    "ping nonce mismatch: sent {nonce}, received {echoed}"
                )));
            }

            // Drain peer FIN cleanly before dropping recv so transports never observe drop-before-FIN.
            match guard.recv_mut()?.read_chunk(1).await? {
                None => {
                    guard.recv_drained = true;
                    Ok(start.elapsed())
                }
                Some(_) => Err(NexarError::DecodeFailed(
                    "unexpected trailing bytes after ping pong".into(),
                )),
            }
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::backoff::SeededRng;
    use crate::dispatch::{DispatcherConfig, SessionDispatcher};
    use crate::session::SessionConfig;
    use nexar_core::{
        BindAddr, Capabilities, CodecFlags, CompressionFlags, DialTarget, FeatureFlags,
        PROTOCOL_VERSION, SessionId, Transport, TransportProfile,
    };
    use nexar_sim::SimNetwork;

    fn test_caps() -> Capabilities {
        Capabilities {
            protocol_min: 1,
            protocol_max: PROTOCOL_VERSION,
            feature_flags: FeatureFlags::DATAGRAMS,
            max_frame_bytes: 1024 * 1024,
            max_concurrent_streams: 32,
            max_datagram_bytes: 1200,
            traffic_class: TrafficClass::Control,
            transport_mask: 0xffff,
            codec_mask: CodecFlags::RAW_BYTES,
            compression_mask: CompressionFlags::NONE,
        }
    }

    async fn sim_pair(seed: u64) -> (Arc<Session>, Arc<Session>) {
        let net = SimNetwork::new(seed);
        let srv_t = net.transport("srv");
        let cli_t = net.transport("cli");
        let ep = srv_t
            .bind(BindAddr::Sim("srv".into()), TransportProfile::default())
            .await
            .unwrap();
        let (s, c) = tokio::join!(
            ep.accept(),
            cli_t.dial(DialTarget::Sim("srv".into()), TransportProfile::default())
        );
        let caps = test_caps();
        let cfg = SessionConfig::default();
        let (ss, cs) = tokio::join!(
            Session::accept_single(s.unwrap(), &caps, cfg),
            Session::dial_single(c.unwrap(), SessionId(seed as u128), &caps, cfg)
        );
        (ss.unwrap(), cs.unwrap())
    }

    #[tokio::test]
    async fn active_probe_roundtrips_nonce_and_detects_closed_session() {
        let (srv, cli) = sim_pair(31).await;
        let dispatcher =
            SessionDispatcher::start(Arc::clone(&srv), DispatcherConfig::default()).unwrap();
        let probe = ActiveLivenessProbe::with_rng(Arc::new(SeededRng::new(99)));
        let rtt = tokio::time::timeout(Duration::from_secs(2), probe.probe(&cli))
            .await
            .unwrap()
            .unwrap();
        assert!(rtt < Duration::from_secs(2));
        assert_eq!(dispatcher.stats().pings_answered, 1);

        cli.close(0, "done");
        assert!(matches!(probe.probe(&cli).await, Err(NexarError::Closed)));
        dispatcher.shutdown();
    }

    #[tokio::test]
    async fn active_probe_rejects_mismatched_nonce() {
        let (srv, cli) = sim_pair(32).await;
        let responder = tokio::spawn(async move {
            let incoming = srv.accept_bi().await.unwrap();
            let (mut send, mut recv) = incoming.stream.split();
            let raw = recv.read_exact(PING_FRAME_LEN).await.unwrap();
            let nonce = decode_ping_frame(&raw).unwrap();
            let bad = encode_ping_frame(nonce.wrapping_add(1));
            send.write_chunk(Bytes::copy_from_slice(&bad))
                .await
                .unwrap();
            send.finish().await.unwrap();
        });
        let probe = ActiveLivenessProbe::new();
        let err = tokio::time::timeout(Duration::from_secs(2), probe.probe(&cli))
            .await
            .unwrap()
            .unwrap_err();
        assert!(matches!(err, NexarError::DecodeFailed(_)));
        responder.await.unwrap();
    }
}
