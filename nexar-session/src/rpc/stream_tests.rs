//! Unit tests for RPC cancellation tokens and drop-guarded stream handles.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use nexar_core::{BoxFuture, Priority, RecvStream, SendStream};

use super::{CancelToken, RPC_CANCEL_CODE, RpcRecvStream, RpcSendStream, RpcUnaryReply};

struct TrackingSend {
    reset_code: Arc<Mutex<Option<u32>>>,
}

impl SendStream for TrackingSend {
    fn write_chunk<'a>(&'a mut self, _chunk: Bytes) -> BoxFuture<'a, nexar_core::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn set_priority(&mut self, _priority: Priority) -> nexar_core::Result<()> {
        Ok(())
    }

    fn finish<'a>(&'a mut self) -> BoxFuture<'a, nexar_core::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn reset(&mut self, error_code: u32) -> nexar_core::Result<()> {
        *self.reset_code.lock().unwrap() = Some(error_code);
        Ok(())
    }

    fn stopped<'a>(&'a mut self) -> BoxFuture<'a, nexar_core::Result<Option<u32>>> {
        Box::pin(async { Ok(None) })
    }
}

struct TrackingRecv {
    stop_code: Arc<Mutex<Option<u32>>>,
}

impl RecvStream for TrackingRecv {
    fn read_chunk<'a>(
        &'a mut self,
        _max_len: usize,
    ) -> BoxFuture<'a, nexar_core::Result<Option<Bytes>>> {
        Box::pin(async { Ok(None) })
    }

    fn stop(&mut self, error_code: u32) -> nexar_core::Result<()> {
        *self.stop_code.lock().unwrap() = Some(error_code);
        Ok(())
    }
}

#[tokio::test]
async fn cancel_token_wakes_waiters_and_is_idempotent() {
    let token = CancelToken::new();
    assert!(!token.is_cancelled());
    let cloned = token.clone();
    let waiter = tokio::spawn(async move {
        cloned.cancelled().await;
    });
    tokio::time::sleep(Duration::from_millis(10)).await;
    token.cancel();
    token.cancel();
    assert!(token.is_cancelled());
    tokio::time::timeout(Duration::from_secs(1), waiter)
        .await
        .unwrap()
        .unwrap();
    token.cancelled().await;
}

#[tokio::test]
async fn drop_guards_emit_cancel_codes() {
    let reset_code = Arc::new(Mutex::new(None));
    let send = RpcSendStream::new(
        Box::new(TrackingSend {
            reset_code: Arc::clone(&reset_code),
        }),
        1024,
        None,
    );
    drop(send);
    assert_eq!(*reset_code.lock().unwrap(), Some(RPC_CANCEL_CODE));

    let stop_code = Arc::new(Mutex::new(None));
    let cancel_reset = Arc::new(Mutex::new(None));
    let recv = RpcRecvStream::new(
        Box::new(TrackingRecv {
            stop_code: Arc::clone(&stop_code),
        }),
        Some(Box::new(TrackingSend {
            reset_code: Arc::clone(&cancel_reset),
        })),
        1024,
        None,
    );
    drop(recv);
    assert_eq!(*stop_code.lock().unwrap(), Some(RPC_CANCEL_CODE));
    assert_eq!(*cancel_reset.lock().unwrap(), Some(RPC_CANCEL_CODE));

    let reply_stop = Arc::new(Mutex::new(None));
    let reply = RpcUnaryReply::new(
        Box::new(TrackingRecv {
            stop_code: Arc::clone(&reply_stop),
        }),
        1024,
        None,
    );
    drop(reply);
    assert_eq!(*reply_stop.lock().unwrap(), Some(RPC_CANCEL_CODE));
}
