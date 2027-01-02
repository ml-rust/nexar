//! Inbound verified-stream receiver state machine.

use nexar_core::{BiStream, NexarError, RecvStream, Result, SendStream};

use crate::session::Session;
use crate::stream::compress::{CompressionAlg, decompress_chunk, negotiate_compression};
use crate::stream::io::ChunkSink;
use crate::stream::merkle::{
    ContentRoot, VERIFIED_CHUNK_BYTES, expected_chunk_len, total_chunks_for, verify_chunk,
};
use crate::stream::resume::ChunkBitmap;
use crate::stream::transfer::{StreamConfig, TransferReport, send_abort_best_effort, with_timeout};
use crate::stream::wire::{
    StreamFrame, StreamResumeRequest, read_stream_frame, write_stream_frame,
};

struct ReceiveLoopState {
    root: ContentRoot,
    total_bytes: u64,
    total_chunks: u64,
    accepted_alg: CompressionAlg,
    chunks_transferred: u64,
    raw_bytes_transferred: u64,
    wire_bytes_transferred: u64,
}

/// Inbound verified-stream receiver authenticating every chunk before persistence.
pub struct VerifiedReceiver;

impl VerifiedReceiver {
    /// Opens a bidirectional stream on `session` and receives verified chunks into `sink`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError`] on config, session, handshake, integrity, timeout, or I/O error.
    pub async fn receive_on_session(
        session: &Session,
        root: ContentRoot,
        total_bytes: u64,
        bitmap: &mut ChunkBitmap,
        sink: &mut dyn ChunkSink,
        config: &StreamConfig,
    ) -> Result<TransferReport> {
        config.validate()?;
        let stream = with_timeout(
            config.handshake_timeout,
            "stream_open_bi",
            session.open_bi(config.class, config.priority),
        )
        .await?;
        let mask = session.negotiated().compression_mask;
        Self::receive_transfer(stream, root, total_bytes, bitmap, sink, mask, config).await
    }

    /// Receives and authenticates all missing chunks over an established bidirectional `stream`.
    ///
    /// Corrupt chunks fail with [`NexarError::IntegrityMismatch`] and are never written to `sink`.
    /// Newly verified chunks are staged in a local bitmap and committed into `bitmap` only after
    /// `sink.flush()` succeeds (both on completion and on mid-stream error when chunks were written).
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::IntegrityMismatch`] on root, size, or proof mismatch, or on
    /// duplicate chunks, disallowed compression, decode, timeout, or I/O errors.
    pub async fn receive_transfer(
        stream: Box<dyn BiStream>,
        root: ContentRoot,
        total_bytes: u64,
        bitmap: &mut ChunkBitmap,
        sink: &mut dyn ChunkSink,
        negotiated_compression_mask: u16,
        config: &StreamConfig,
    ) -> Result<TransferReport> {
        config.validate()?;
        if bitmap.total_bytes() != total_bytes {
            return Err(NexarError::InvalidConfig(format!(
                "bitmap total_bytes {} does not match expected {total_bytes}",
                bitmap.total_bytes()
            )));
        }

        let requested = negotiate_compression(config.compression, negotiated_compression_mask);
        let (mut send, mut recv) = stream.split();

        let req = StreamFrame::ResumeRequest(StreamResumeRequest {
            root,
            total_bytes,
            requested_compression: requested,
            bitmap: bitmap.clone(),
        });
        with_timeout(
            config.handshake_timeout,
            "stream_resume_write",
            write_stream_frame(&mut *send, &req),
        )
        .await?;

        let accept_frame = with_timeout(
            config.handshake_timeout,
            "stream_accept_read",
            read_stream_frame(&mut *recv),
        )
        .await?;
        let accept = match accept_frame {
            StreamFrame::Accept(a) => a,
            StreamFrame::Abort(a) => {
                return Err(NexarError::PeerDisconnected { reason: a.reason });
            }
            _ => {
                return Err(NexarError::DecodeFailed(
                    "expected StreamAccept frame".into(),
                ));
            }
        };

        if accept.root != root
            || accept.total_bytes != total_bytes
            || accept.chunk_size as usize != VERIFIED_CHUNK_BYTES
        {
            send_abort_best_effort(
                &mut *send,
                "accept metadata mismatch",
                config.handshake_timeout,
            )
            .await;
            return Err(NexarError::IntegrityMismatch { chunk_index: 0 });
        }
        let alg_allowed = accept.compression == CompressionAlg::None
            || (accept.compression.is_compiled()
                && (negotiated_compression_mask & accept.compression.to_flag()) != 0
                && accept.compression == requested);
        if !alg_allowed {
            send_abort_best_effort(
                &mut *send,
                "disallowed compression algorithm",
                config.handshake_timeout,
            )
            .await;
            return Err(NexarError::DecodeFailed(
                "sender accepted disallowed compression algorithm".into(),
            ));
        }

        let chunks_skipped = bitmap.verified_count();
        let mut staged_bitmap = bitmap.clone();
        let mut state = ReceiveLoopState {
            root,
            total_bytes,
            total_chunks: total_chunks_for(total_bytes),
            accepted_alg: accept.compression,
            chunks_transferred: 0,
            raw_bytes_transferred: 0,
            wire_bytes_transferred: 0,
        };

        let loop_res = receive_chunks(
            &mut *send,
            &mut *recv,
            &mut staged_bitmap,
            sink,
            &mut state,
            config,
        )
        .await;

        if state.chunks_transferred > 0 {
            let flush_res = sink.flush().await;
            if flush_res.is_ok() {
                *bitmap = staged_bitmap;
            }
            loop_res?;
            flush_res?;
        } else {
            loop_res?;
            sink.flush().await?;
        }

        // Verify sender half-closed cleanly with no trailing bytes before sending StreamComplete.
        match with_timeout(
            config.handshake_timeout,
            "stream_eof_read",
            recv.read_chunk(1),
        )
        .await?
        {
            None => {}
            Some(_) => {
                send_abort_best_effort(
                    &mut *send,
                    "unexpected trailing bytes",
                    config.handshake_timeout,
                )
                .await;
                return Err(NexarError::DecodeFailed(
                    "unexpected trailing bytes after final chunk".into(),
                ));
            }
        }
        with_timeout(
            config.handshake_timeout,
            "stream_complete_write",
            write_stream_frame(&mut *send, &StreamFrame::Complete),
        )
        .await?;
        with_timeout(
            config.handshake_timeout,
            "stream_recv_finish",
            send.finish(),
        )
        .await?;

        Ok(TransferReport {
            root,
            total_bytes,
            chunks_transferred: state.chunks_transferred,
            chunks_skipped,
            raw_bytes_transferred: state.raw_bytes_transferred,
            wire_bytes_transferred: state.wire_bytes_transferred,
            compression: accept.compression,
        })
    }
}

async fn receive_chunks(
    send: &mut dyn SendStream,
    recv: &mut dyn RecvStream,
    staged_bitmap: &mut ChunkBitmap,
    sink: &mut dyn ChunkSink,
    state: &mut ReceiveLoopState,
    config: &StreamConfig,
) -> Result<()> {
    let mut raw_buf = Vec::with_capacity(VERIFIED_CHUNK_BYTES);
    while !staged_bitmap.is_complete() {
        let frame = with_timeout(
            config.chunk_timeout,
            "stream_chunk_read",
            read_stream_frame(recv),
        )
        .await?;
        let chunk = match frame {
            StreamFrame::Chunk(c) => c,
            StreamFrame::Abort(a) => {
                return Err(NexarError::PeerDisconnected { reason: a.reason });
            }
            _ => {
                return Err(NexarError::DecodeFailed(
                    "expected ChunkFrame during transfer".into(),
                ));
            }
        };

        if chunk.chunk_idx >= state.total_chunks {
            send_abort_best_effort(send, "chunk index out of range", config.handshake_timeout)
                .await;
            return Err(NexarError::IntegrityMismatch {
                chunk_index: chunk.chunk_idx,
            });
        }
        if staged_bitmap.is_set(chunk.chunk_idx) {
            send_abort_best_effort(send, "duplicate chunk received", config.handshake_timeout)
                .await;
            return Err(NexarError::DecodeFailed(format!(
                "duplicate chunk index {}",
                chunk.chunk_idx
            )));
        }
        if chunk.frame_alg != CompressionAlg::None && chunk.frame_alg != state.accepted_alg {
            send_abort_best_effort(
                send,
                "disallowed frame compression",
                config.handshake_timeout,
            )
            .await;
            return Err(NexarError::DecodeFailed(
                "chunk frame uses disallowed compression algorithm".into(),
            ));
        }
        let expected_len = expected_chunk_len(state.total_bytes, chunk.chunk_idx)?;
        if chunk.raw_len as usize != expected_len {
            send_abort_best_effort(send, "chunk raw_len mismatch", config.handshake_timeout).await;
            return Err(NexarError::IntegrityMismatch {
                chunk_index: chunk.chunk_idx,
            });
        }

        if let Err(err) =
            decompress_chunk(chunk.frame_alg, &chunk.payload, expected_len, &mut raw_buf)
        {
            send_abort_best_effort(send, "chunk decompress failed", config.handshake_timeout).await;
            return Err(err);
        }
        if let Err(err) = verify_chunk(
            state.root,
            state.total_bytes,
            chunk.chunk_idx,
            &raw_buf,
            &chunk.proof,
        ) {
            send_abort_best_effort(send, "merkle verification failed", config.handshake_timeout)
                .await;
            return Err(err);
        }

        sink.write_chunk(chunk.chunk_idx, &raw_buf).await?;
        staged_bitmap.mark_verified(chunk.chunk_idx);

        state.chunks_transferred = state.chunks_transferred.saturating_add(1);
        state.raw_bytes_transferred = state
            .raw_bytes_transferred
            .saturating_add(raw_buf.len() as u64);
        state.wire_bytes_transferred = state
            .wire_bytes_transferred
            .saturating_add(chunk.payload.len() as u64);
    }
    Ok(())
}
