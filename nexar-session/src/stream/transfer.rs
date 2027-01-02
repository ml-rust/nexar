//! Verified sender and receiver transfer state machines over bidirectional streams.

use std::future::Future;
use std::time::Duration;

use nexar_core::{BiStream, NexarError, Priority, Result, SendStream, TrafficClass};
use tokio::sync::mpsc;

use crate::dispatch::{ProtocolId, SessionDispatcher};
use crate::session::{IncomingBi, Session};
use crate::stream::compress::{CompressionAlg, compress_chunk, negotiate_compression};
use crate::stream::io::ChunkSource;
use crate::stream::merkle::{ContentRoot, MerkleTree, VERIFIED_CHUNK_BYTES, expected_chunk_len};
use crate::stream::pacing::RatePacer;
use crate::stream::wire::{
    StreamAbort, StreamAccept, StreamFrame, read_stream_frame, write_chunk_frame_borrowed,
    write_stream_frame,
};

/// Default token-bucket burst capacity (256 KiB).
pub const DEFAULT_BURST_BYTES: u64 = 256 * 1024;

/// Default timeout for resume handshake and completion frames (10 s).
pub const DEFAULT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// Default per-chunk read/write timeout (30 s).
pub const DEFAULT_CHUNK_TIMEOUT: Duration = Duration::from_secs(30);

const MAX_SAFE_TIMEOUT: Duration = Duration::from_secs(86_400 * 365);
const MAX_ABORT_TIMEOUT: Duration = Duration::from_secs(2);

/// Transfer configuration for [`VerifiedSender`] and [`super::VerifiedReceiver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamConfig {
    /// Traffic class used when opening a stream on a [`Session`].
    pub class: TrafficClass,
    /// Scheduling priority applied to the transfer stream.
    pub priority: Priority,
    /// Requested compression algorithm (receiver requests, negotiated against mask).
    pub compression: CompressionAlg,
    /// Optional steady-state outbound byte rate cap in bytes per second.
    pub max_bytes_per_sec: Option<u64>,
    /// Token-bucket burst size in bytes when `max_bytes_per_sec` is set.
    pub burst_bytes: u64,
    /// Timeout for handshake and completion frames.
    pub handshake_timeout: Duration,
    /// Timeout for individual chunk frame reads and writes.
    pub chunk_timeout: Duration,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            class: TrafficClass::Bulk,
            priority: Priority::BULK,
            compression: CompressionAlg::None,
            max_bytes_per_sec: None,
            burst_bytes: DEFAULT_BURST_BYTES,
            handshake_timeout: DEFAULT_HANDSHAKE_TIMEOUT,
            chunk_timeout: DEFAULT_CHUNK_TIMEOUT,
        }
    }
}

impl StreamConfig {
    /// Checks configuration invariants before starting a transfer.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if any timeout is zero, or if rate pacing
    /// specifies a zero rate or zero burst.
    pub fn validate(&self) -> Result<()> {
        if self.handshake_timeout.is_zero() {
            return Err(NexarError::InvalidConfig(
                "handshake_timeout must be greater than zero".into(),
            ));
        }
        if self.chunk_timeout.is_zero() {
            return Err(NexarError::InvalidConfig(
                "chunk_timeout must be greater than zero".into(),
            ));
        }
        if let Some(rate) = self.max_bytes_per_sec {
            if rate == 0 {
                return Err(NexarError::InvalidConfig(
                    "max_bytes_per_sec must be greater than zero".into(),
                ));
            }
            if self.burst_bytes == 0 {
                return Err(NexarError::InvalidConfig(
                    "burst_bytes must be greater than zero when max_bytes_per_sec is set".into(),
                ));
            }
        }
        Ok(())
    }
}

/// Summary metrics returned after a verified transfer completes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransferReport {
    /// Authenticated content root of the transfer.
    pub root: ContentRoot,
    /// Total logical byte length of the content.
    pub total_bytes: u64,
    /// Number of chunks transmitted or received during this attempt.
    pub chunks_transferred: u64,
    /// Number of chunks skipped because the resume bitmap marked them complete.
    pub chunks_skipped: u64,
    /// Sum of uncompressed byte lengths across transferred chunks.
    pub raw_bytes_transferred: u64,
    /// Sum of wire payload byte lengths across transferred chunks.
    pub wire_bytes_transferred: u64,
    /// Negotiated compression algorithm for the transfer.
    pub compression: CompressionAlg,
}

/// Outbound verified-stream sender serving only chunks unset in the receiver's bitmap.
pub struct VerifiedSender;

impl VerifiedSender {
    /// Registers [`ProtocolId::VERIFIED_STREAM`] on `dispatcher` and returns its bounded queue.
    ///
    /// Callers spawn concurrent [`Self::serve_transfer`] tasks for each accepted stream. If a
    /// previous receiver was dropped without unregistering, this call replaces the closed route
    /// atomically.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`] if the dispatcher or session is closed.
    /// Returns [`NexarError::InvalidConfig`] if `queue_cap == 0` or a live receiver is already
    /// registered.
    pub fn serve_on_dispatcher(
        dispatcher: &SessionDispatcher,
        queue_cap: usize,
    ) -> Result<mpsc::Receiver<IncomingBi>> {
        dispatcher.register_bi(ProtocolId::VERIFIED_STREAM, queue_cap)
    }

    /// Accepts the next incoming bidirectional stream on `session` and serves `tree`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError`] on config, session, handshake, integrity, timeout, or I/O error.
    pub async fn serve_on_session(
        session: &Session,
        tree: &MerkleTree,
        source: &mut dyn ChunkSource,
        config: &StreamConfig,
    ) -> Result<TransferReport> {
        config.validate()?;
        let incoming = with_timeout(
            config.handshake_timeout,
            "stream_accept",
            session.accept_bi(),
        )
        .await?;
        let mask = session.negotiated().compression_mask;
        Self::serve_transfer(incoming.stream, tree, source, mask, config).await
    }

    /// Serves a verified transfer over an established bidirectional `stream`.
    ///
    /// Uses one reused 64 KiB `raw_buf` and one reused `comp_buf` regardless of stream size.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::IntegrityMismatch`] if the peer's root or length differs from
    /// `tree`, or on read/write/timeout/compression errors.
    pub async fn serve_transfer(
        stream: Box<dyn BiStream>,
        tree: &MerkleTree,
        source: &mut dyn ChunkSource,
        negotiated_compression_mask: u16,
        config: &StreamConfig,
    ) -> Result<TransferReport> {
        config.validate()?;
        if source.total_bytes() != tree.total_bytes() {
            return Err(NexarError::InvalidConfig(format!(
                "source total_bytes {} does not match merkle tree {}",
                source.total_bytes(),
                tree.total_bytes()
            )));
        }
        let mut pacer = match config.max_bytes_per_sec {
            Some(rate) => Some(RatePacer::new(rate, config.burst_bytes)?),
            None => None,
        };

        let (mut send, mut recv) = stream.split();
        let req_frame = with_timeout(
            config.handshake_timeout,
            "stream_resume_request",
            read_stream_frame(&mut *recv),
        )
        .await?;
        let req = match req_frame {
            StreamFrame::ResumeRequest(r) => r,
            StreamFrame::Abort(a) => {
                return Err(NexarError::PeerDisconnected { reason: a.reason });
            }
            _ => {
                return Err(NexarError::DecodeFailed(
                    "expected StreamResumeRequest frame".into(),
                ));
            }
        };

        if req.root != tree.root() || req.total_bytes != tree.total_bytes() {
            send_abort_best_effort(
                &mut *send,
                "root or total_bytes mismatch",
                config.handshake_timeout,
            )
            .await;
            return Err(NexarError::IntegrityMismatch { chunk_index: 0 });
        }

        let alg = negotiate_compression(req.requested_compression, negotiated_compression_mask);
        let chunk_size = u32::try_from(VERIFIED_CHUNK_BYTES)
            .map_err(|_| NexarError::EncodeFailed("chunk size overflows u32".into()))?;
        let accept = StreamFrame::Accept(StreamAccept {
            root: tree.root(),
            total_bytes: tree.total_bytes(),
            chunk_size,
            compression: alg,
        });
        with_timeout(
            config.handshake_timeout,
            "stream_accept_write",
            write_stream_frame(&mut *send, &accept),
        )
        .await?;

        let mut raw_buf = Vec::with_capacity(VERIFIED_CHUNK_BYTES);
        let mut comp_buf = Vec::with_capacity(VERIFIED_CHUNK_BYTES);
        let mut chunks_transferred = 0u64;
        let mut chunks_skipped = 0u64;
        let mut raw_bytes_transferred = 0u64;
        let mut wire_bytes_transferred = 0u64;

        for chunk_idx in 0..tree.total_chunks() {
            if req.bitmap.is_set(chunk_idx) {
                chunks_skipped = chunks_skipped.saturating_add(1);
                continue;
            }
            source.read_chunk_into(chunk_idx, &mut raw_buf).await?;
            let expected_len = expected_chunk_len(tree.total_bytes(), chunk_idx)?;
            if raw_buf.len() != expected_len {
                return Err(NexarError::IntegrityMismatch {
                    chunk_index: chunk_idx,
                });
            }
            let raw_len_u32 = u32::try_from(raw_buf.len())
                .map_err(|_| NexarError::EncodeFailed("chunk length overflows u32".into()))?;
            let proof = tree.proof_for_chunk(chunk_idx)?;
            let frame_alg = compress_chunk(alg, &raw_buf, &mut comp_buf)?;
            if let Some(rate_pacer) = pacer.as_mut() {
                rate_pacer.pace(comp_buf.len()).await;
            }
            with_timeout(
                config.chunk_timeout,
                "stream_chunk_write",
                write_chunk_frame_borrowed(
                    &mut *send,
                    chunk_idx,
                    frame_alg,
                    raw_len_u32,
                    &proof,
                    &comp_buf,
                ),
            )
            .await?;

            chunks_transferred = chunks_transferred.saturating_add(1);
            raw_bytes_transferred = raw_bytes_transferred.saturating_add(raw_buf.len() as u64);
            wire_bytes_transferred = wire_bytes_transferred.saturating_add(comp_buf.len() as u64);
        }

        // Half-close outbound side immediately after the final chunk so the peer observes EOF
        // while still alive to drain it and return StreamComplete.
        with_timeout(
            config.handshake_timeout,
            "stream_sender_finish",
            send.finish(),
        )
        .await?;

        let done_frame = with_timeout(
            config.handshake_timeout,
            "stream_complete_read",
            read_stream_frame(&mut *recv),
        )
        .await?;
        match done_frame {
            StreamFrame::Complete => {}
            StreamFrame::Abort(a) => {
                return Err(NexarError::PeerDisconnected { reason: a.reason });
            }
            _ => {
                return Err(NexarError::DecodeFailed(
                    "expected StreamComplete frame".into(),
                ));
            }
        }
        // Drain receiver FIN before dropping recv so receiver's send.finish() never races with drop.
        match with_timeout(
            config.handshake_timeout,
            "stream_complete_eof",
            recv.read_chunk(1),
        )
        .await?
        {
            None => {}
            Some(_) => {
                return Err(NexarError::DecodeFailed(
                    "unexpected trailing bytes after StreamComplete".into(),
                ));
            }
        }

        Ok(TransferReport {
            root: tree.root(),
            total_bytes: tree.total_bytes(),
            chunks_transferred,
            chunks_skipped,
            raw_bytes_transferred,
            wire_bytes_transferred,
            compression: alg,
        })
    }
}

pub(super) async fn send_abort_best_effort(
    send: &mut dyn SendStream,
    reason: &str,
    timeout: Duration,
) {
    let bounded = timeout.min(MAX_ABORT_TIMEOUT);
    let abort = StreamFrame::Abort(StreamAbort {
        reason: reason.to_string(),
    });
    let _ = with_timeout(
        bounded,
        "stream_abort_write",
        write_stream_frame(send, &abort),
    )
    .await;
    let _ = with_timeout(bounded, "stream_abort_finish", send.finish()).await;
}

pub(super) async fn with_timeout<T, F>(duration: Duration, stage: &'static str, fut: F) -> Result<T>
where
    F: Future<Output = Result<T>>,
{
    let effective = duration.min(MAX_SAFE_TIMEOUT);
    match tokio::time::timeout(effective, fut).await {
        Ok(res) => res,
        Err(_) => Err(NexarError::Timeout {
            stage,
            timeout_ms: u64::try_from(effective.as_millis()).unwrap_or(u64::MAX),
        }),
    }
}
