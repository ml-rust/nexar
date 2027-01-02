//! Reusable transport conformance checks runnable against any [`Connection`] pair.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use bytes::{Bytes, BytesMut};
use nexar_core::{Connection, NexarError, Priority, Result};

pub use crate::conformance_cases::{
    assert_close_propagates, assert_datagram_roundtrip, assert_large_chunked_transfer,
    assert_stream_reset_and_stop,
};

pub(crate) const CONFORMANCE_TIMEOUT: Duration = Duration::from_secs(10);

pub(crate) async fn with_timeout<T, F>(stage: &'static str, fut: F) -> Result<T>
where
    F: Future<Output = Result<T>>,
{
    tokio::time::timeout(CONFORMANCE_TIMEOUT, fut)
        .await
        .map_err(|_| NexarError::Timeout {
            stage,
            timeout_ms: CONFORMANCE_TIMEOUT.as_millis() as u64,
        })?
}

async fn bi_echo_one_way(
    initiator: &Arc<dyn Connection>,
    responder: &Arc<dyn Connection>,
    payload: Bytes,
    use_borrowed_halves: bool,
) -> Result<()> {
    let expected = payload.clone();

    let resp_task = async {
        let mut bi = responder.accept_bi().await?;
        if use_borrowed_halves {
            let received = bi.recv_mut().read_exact(expected.len()).await?;
            if received != expected {
                return Err(NexarError::transport("bi echo responder mismatch"));
            }
            bi.send_mut().write_chunk(received).await?;
            bi.send_mut().finish().await?;
            match bi.recv_mut().read_chunk(16).await? {
                None => Ok(()),
                Some(extra) => Err(NexarError::transport(format!(
                    "bi echo responder expected EOF, got {} trailing bytes",
                    extra.len()
                ))),
            }
        } else {
            let (mut send, mut recv) = bi.split();
            let received = recv.read_exact(expected.len()).await?;
            if received != expected {
                return Err(NexarError::transport("bi echo responder mismatch"));
            }
            send.write_chunk(received).await?;
            send.finish().await?;
            match recv.read_chunk(16).await? {
                None => Ok(()),
                Some(extra) => Err(NexarError::transport(format!(
                    "bi echo responder expected EOF, got {} trailing bytes",
                    extra.len()
                ))),
            }
        }
    };

    let init_task = async {
        let bi = initiator.open_bi(Priority::NORMAL).await?;
        let (mut send, mut recv) = bi.split();
        send.write_chunk(payload).await?;
        send.finish().await?;
        let echoed = recv.read_exact(expected.len()).await?;
        if echoed != expected {
            return Err(NexarError::transport("bi echo initiator mismatch"));
        }
        match recv.read_chunk(16).await? {
            None => Ok(()),
            Some(extra) => Err(NexarError::transport(format!(
                "bi echo initiator expected EOF, got {} trailing bytes",
                extra.len()
            ))),
        }
    };

    let ((), ()) = with_timeout("bi_stream_echo", async {
        tokio::try_join!(resp_task, init_task)
    })
    .await?;
    Ok(())
}

/// Checks bidirectional stream echo in both directions, including borrowed stream halves.
///
/// # Errors
///
/// Returns an error if stream open, accept, echo bytes, or EOF handling fails.
pub async fn assert_bi_stream_echo(
    server: &Arc<dyn Connection>,
    client: &Arc<dyn Connection>,
) -> Result<()> {
    bi_echo_one_way(
        client,
        server,
        Bytes::from_static(b"nexar-bi-echo-c2s"),
        false,
    )
    .await?;
    bi_echo_one_way(
        server,
        client,
        Bytes::from_static(b"nexar-bi-echo-s2c"),
        true,
    )
    .await
}

/// Checks unidirectional stream ordering, empty-write suppression, partial reads, and repeated EOF.
///
/// # Errors
///
/// Returns an error if chunk order, partial-read bounds, or EOF handling fails.
pub async fn assert_uni_stream_ordering_and_eof(
    server: &Arc<dyn Connection>,
    client: &Arc<dyn Connection>,
) -> Result<()> {
    let chunks = [
        Bytes::new(),
        Bytes::from_static(b"alpha-"),
        Bytes::new(),
        Bytes::from_static(b"beta-"),
        Bytes::from_static(b"gamma-"),
        Bytes::from_static(b"delta"),
        Bytes::new(),
    ];
    let mut expected = BytesMut::new();
    for chunk in &chunks {
        expected.extend_from_slice(chunk);
    }
    let expected = expected.freeze();

    let server_task = async {
        let mut recv = server.accept_uni().await?;
        let empty = recv.read_chunk(0).await?;
        if empty != Some(Bytes::new()) {
            return Err(NexarError::transport(
                "read_chunk(0) did not return Some(empty bytes)",
            ));
        }
        let mut collected = BytesMut::with_capacity(expected.len());
        while let Some(part) = recv.read_chunk(4).await? {
            if part.is_empty() {
                return Err(NexarError::transport(
                    "read_chunk returned empty chunk before EOF",
                ));
            }
            if part.len() > 4 {
                return Err(NexarError::transport(format!(
                    "read_chunk(4) overshot with {} bytes",
                    part.len()
                )));
            }
            collected.extend_from_slice(&part);
        }
        if collected.freeze() != expected {
            return Err(NexarError::transport(
                "uni stream payload mismatch or reordering detected",
            ));
        }
        if recv.read_chunk(8).await?.is_some() {
            return Err(NexarError::transport(
                "repeated read after EOF did not return None",
            ));
        }
        Ok(())
    };

    let client_task = async {
        let mut send = client.open_uni(Priority::BULK).await?;
        send.write_chunk(Bytes::new()).await?;
        send.write_chunks(&chunks).await?;
        send.finish().await
    };

    let ((), ()) = with_timeout("uni_stream_ordering", async {
        tokio::try_join!(server_task, client_task)
    })
    .await?;
    Ok(())
}

/// Checks concurrent bidirectional stream multiplexing for `count` streams.
///
/// # Errors
///
/// Returns an error if any stream fails to exchange its tagged message.
pub async fn assert_multi_stream_concurrency(
    server: &Arc<dyn Connection>,
    client: &Arc<dyn Connection>,
    count: usize,
) -> Result<()> {
    let server_task = async {
        let mut tasks = tokio::task::JoinSet::new();
        for _ in 0..count {
            let bi = server.accept_bi().await?;
            tasks.spawn(async move {
                let (mut send, mut recv) = bi.split();
                let header = recv.read_exact(8).await?;
                send.write_chunk(header).await?;
                send.finish().await
            });
        }
        while let Some(joined) = tasks.join_next().await {
            joined.map_err(|err| NexarError::transport(format!("server stream task: {err}")))??;
        }
        Ok::<(), NexarError>(())
    };

    let client_task = async {
        let mut tasks = tokio::task::JoinSet::new();
        for idx in 0..count {
            let conn = Arc::clone(client);
            tasks.spawn(async move {
                let tag = Bytes::copy_from_slice(&(idx as u64).to_be_bytes());
                let bi = conn.open_bi(Priority::NORMAL).await?;
                let (mut send, mut recv) = bi.split();
                send.write_chunk(tag.clone()).await?;
                send.finish().await?;
                let echoed = recv.read_exact(8).await?;
                if echoed != tag {
                    return Err(NexarError::transport(format!(
                        "concurrent stream {idx} received mismatched tag"
                    )));
                }
                Ok(())
            });
        }
        while let Some(joined) = tasks.join_next().await {
            joined.map_err(|err| NexarError::transport(format!("client stream task: {err}")))??;
        }
        Ok::<(), NexarError>(())
    };

    let ((), ()) = with_timeout("multi_stream_concurrency", async {
        tokio::try_join!(server_task, client_task)
    })
    .await?;
    Ok(())
}

/// Runs the full transport conformance suite on a connected `(server, client)` pair.
///
/// Non-closing checks execute first; [`assert_close_propagates`] runs last.
///
/// # Errors
///
/// Returns the first conformance failure encountered.
pub async fn run_transport_conformance(
    server: Arc<dyn Connection>,
    client: Arc<dyn Connection>,
) -> Result<()> {
    assert_bi_stream_echo(&server, &client).await?;
    assert_uni_stream_ordering_and_eof(&server, &client).await?;
    assert_multi_stream_concurrency(&server, &client, 16).await?;
    assert_stream_reset_and_stop(&server, &client).await?;
    assert_datagram_roundtrip(&server, &client).await?;
    assert_large_chunked_transfer(&server, &client, 1024 * 1024).await?;
    assert_close_propagates(&server, &client).await
}
