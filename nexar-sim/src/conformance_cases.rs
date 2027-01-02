//! Reset/stop, datagram, large transfer, and close propagation conformance checks.

use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use nexar_core::{Connection, NexarError, Priority, Result};

use crate::conformance::with_timeout;

const ODD_TRANSFER_CHUNK_SIZE: usize = 13_337;

/// Checks stream `reset` propagates to the receiver, post-reset writes fail, and `stop` notifies the sender.
///
/// # Errors
///
/// Returns an error if reset or stop signals do not propagate as expected.
pub async fn assert_stream_reset_and_stop(
    server: &Arc<dyn Connection>,
    client: &Arc<dyn Connection>,
) -> Result<()> {
    let reset_srv = async {
        let mut recv = server.accept_uni().await?;
        match recv.read_chunk(64).await {
            Err(_) => Ok::<(), NexarError>(()),
            Ok(other) => Err(NexarError::transport(format!(
                "expected reset error on receiver, got {other:?}"
            ))),
        }
    };
    let reset_cli = async {
        let mut send = client.open_uni(Priority::CONTROL).await?;
        send.reset(42)?;
        if send
            .write_chunk(Bytes::from_static(b"after-reset"))
            .await
            .is_ok()
        {
            return Err(NexarError::transport(
                "write_chunk unexpectedly succeeded after reset",
            ));
        }
        Ok::<(), NexarError>(())
    };
    let ((), ()) = with_timeout("stream_reset", async {
        tokio::try_join!(reset_srv, reset_cli)
    })
    .await?;

    let stop_srv = async {
        let mut recv = server.accept_uni().await?;
        recv.stop(99)?;
        Ok::<(), NexarError>(())
    };
    let stop_cli = async {
        let mut send = client.open_uni(Priority::CONTROL).await?;
        let code = send.stopped().await?;
        if code != Some(99) {
            return Err(NexarError::transport(format!(
                "expected stopped code Some(99), got {code:?}"
            )));
        }
        if send
            .write_chunk(Bytes::from_static(b"after-stop"))
            .await
            .is_ok()
        {
            return Err(NexarError::transport(
                "write_chunk unexpectedly succeeded after stop",
            ));
        }
        Ok::<(), NexarError>(())
    };
    let ((), ()) = with_timeout("stream_stop", async {
        tokio::try_join!(stop_srv, stop_cli)
    })
    .await?;
    Ok(())
}

/// Checks unreliable datagram roundtrip, exact maximum size, and oversized rejection.
///
/// Skips cleanly with `Ok(())` when `max_datagram_size()` returns `None`.
///
/// # Errors
///
/// Returns an error if datagram send, receive, size bounds, or payload equality fails.
pub async fn assert_datagram_roundtrip(
    server: &Arc<dyn Connection>,
    client: &Arc<dyn Connection>,
) -> Result<()> {
    let (Some(srv_max), Some(cli_max)) = (server.max_datagram_size(), client.max_datagram_size())
    else {
        return Ok(());
    };
    let max_len = srv_max.min(cli_max);
    if max_len == 0 {
        return Ok(());
    }

    let payload = Bytes::from_static(b"nexar-dgram-ping");
    client.send_datagram(payload.clone())?;
    let received = with_timeout("datagram_recv", server.recv_datagram()).await?;
    if received != payload {
        return Err(NexarError::transport("datagram payload mismatch"));
    }

    let exact_max = Bytes::from(vec![0x5a; max_len]);
    client.send_datagram(exact_max.clone())?;
    let received_max = with_timeout("datagram_max_recv", server.recv_datagram()).await?;
    if received_max != exact_max {
        return Err(NexarError::transport("max-size datagram payload mismatch"));
    }

    let oversized = Bytes::from(vec![0u8; max_len.saturating_add(1)]);
    if client.send_datagram(oversized).is_ok() {
        return Err(NexarError::transport(
            "send_datagram accepted oversized payload",
        ));
    }
    Ok(())
}

/// Checks reliable chunked transfer of `total_bytes` using odd chunk sizes and monotonic byte stats.
///
/// # Errors
///
/// Returns an error if total byte count, payload bytes, or stats monotonicity checks fail.
pub async fn assert_large_chunked_transfer(
    server: &Arc<dyn Connection>,
    client: &Arc<dyn Connection>,
    total_bytes: usize,
) -> Result<()> {
    let before_sent = client.stats().bytes_sent;
    let before_recv = server.stats().bytes_recv;

    let server_task = async {
        let mut recv = server.accept_uni().await?;
        let mut received_bytes = 0usize;
        while let Some(chunk) = recv.read_chunk(ODD_TRANSFER_CHUNK_SIZE).await? {
            for &byte in chunk.as_ref() {
                let expected = pattern_byte(received_bytes);
                if byte != expected {
                    return Err(NexarError::IntegrityMismatch {
                        chunk_index: received_bytes as u64,
                    });
                }
                received_bytes = received_bytes.saturating_add(1);
            }
        }
        if received_bytes != total_bytes {
            return Err(NexarError::transport(format!(
                "large transfer length mismatch: expected {total_bytes}, got {received_bytes}"
            )));
        }
        Ok(())
    };

    let client_task = async {
        let mut send = client.open_uni(Priority::BULK).await?;
        let mut sent = 0usize;
        while sent < total_bytes {
            let chunk_len = (total_bytes - sent).min(ODD_TRANSFER_CHUNK_SIZE);
            let mut buf = BytesMut::with_capacity(chunk_len);
            for offset in 0..chunk_len {
                buf.extend_from_slice(&[pattern_byte(sent.saturating_add(offset))]);
            }
            send.write_chunk(buf.freeze()).await?;
            sent = sent.saturating_add(chunk_len);
        }
        send.finish().await
    };

    let ((), ()) = with_timeout("large_chunked_transfer", async {
        tokio::try_join!(server_task, client_task)
    })
    .await?;

    let after_sent = client.stats().bytes_sent;
    let after_recv = server.stats().bytes_recv;
    if after_sent < before_sent.saturating_add(total_bytes as u64) {
        return Err(NexarError::transport(
            "client bytes_sent did not advance by transfer length",
        ));
    }
    if after_recv < before_recv.saturating_add(total_bytes as u64) {
        return Err(NexarError::transport(
            "server bytes_recv did not advance by transfer length",
        ));
    }
    Ok(())
}

/// Checks that closing one connection wakes `closed()` on both sides and rejects subsequent opens.
///
/// # Errors
///
/// Returns an error if either peer fails to observe closure, idempotent close fails, or opens succeed.
pub async fn assert_close_propagates(
    server: &Arc<dyn Connection>,
    client: &Arc<dyn Connection>,
) -> Result<()> {
    client.close(7, "conformance close");
    client.close(8, "idempotent second close");

    let srv_err = with_timeout("server_closed", async { Ok(server.closed().await) }).await?;
    let cli_err = with_timeout("client_closed", async { Ok(client.closed().await) }).await?;

    if !srv_err.is_peer_closed() {
        return Err(NexarError::transport(format!(
            "server closed() returned non-close error: {srv_err}"
        )));
    }
    if !cli_err.is_peer_closed() {
        return Err(NexarError::transport(format!(
            "client closed() returned non-close error: {cli_err}"
        )));
    }
    if client.open_bi(Priority::NORMAL).await.is_ok() {
        return Err(NexarError::transport("open_bi succeeded after close"));
    }
    if client.open_uni(Priority::NORMAL).await.is_ok() {
        return Err(NexarError::transport("open_uni succeeded after close"));
    }
    Ok(())
}

const fn pattern_byte(index: usize) -> u8 {
    ((index.wrapping_mul(31)).wrapping_add(17) & 0xff) as u8
}
