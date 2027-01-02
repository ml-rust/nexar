//! Unit tests for RPC wire header and frame codecs.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::VecDeque;

use bytes::{BufMut, Bytes, BytesMut};
use nexar_core::{BoxFuture, Priority, RecvStream, SendStream};

use super::{
    CallHeader, DEFAULT_MAX_MESSAGE_BYTES, FRAME_KIND_MESSAGE, INLINE_WRITE_THRESHOLD,
    MAX_ERROR_MSG_BYTES, MAX_META_BYTES, RPC_MAGIC, RPC_WIRE_VERSION, RpcError, RpcFrame, RpcMode,
    RpcStatus, RpcStatusError, read_call_header, read_frame, write_call_header, write_frame,
};

#[derive(Default)]
struct MemSend {
    chunks: Vec<Bytes>,
}

impl MemSend {
    fn joined(&self) -> BytesMut {
        let mut out = BytesMut::new();
        for chunk in &self.chunks {
            out.extend_from_slice(chunk);
        }
        out
    }
}

impl SendStream for MemSend {
    fn write_chunk<'a>(&'a mut self, chunk: Bytes) -> BoxFuture<'a, nexar_core::Result<()>> {
        self.chunks.push(chunk);
        Box::pin(async { Ok(()) })
    }

    fn set_priority(&mut self, _priority: Priority) -> nexar_core::Result<()> {
        Ok(())
    }

    fn finish<'a>(&'a mut self) -> BoxFuture<'a, nexar_core::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn reset(&mut self, _error_code: u32) -> nexar_core::Result<()> {
        Ok(())
    }

    fn stopped<'a>(&'a mut self) -> BoxFuture<'a, nexar_core::Result<Option<u32>>> {
        Box::pin(async { Ok(None) })
    }
}

struct MemRecv {
    buf: Bytes,
    max_chunk: usize,
}

impl MemRecv {
    fn new(buf: Bytes) -> Self {
        Self {
            buf,
            max_chunk: usize::MAX,
        }
    }

    fn chunked(buf: Bytes, max_chunk: usize) -> Self {
        Self { buf, max_chunk }
    }
}

impl RecvStream for MemRecv {
    fn read_chunk<'a>(
        &'a mut self,
        max_len: usize,
    ) -> BoxFuture<'a, nexar_core::Result<Option<Bytes>>> {
        if max_len == 0 {
            return Box::pin(async { Ok(Some(Bytes::new())) });
        }
        if self.buf.is_empty() {
            return Box::pin(async { Ok(None) });
        }
        let take = max_len.min(self.max_chunk).min(self.buf.len());
        let out = self.buf.split_to(take);
        Box::pin(async move { Ok(Some(out)) })
    }

    fn stop(&mut self, _error_code: u32) -> nexar_core::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn call_header_roundtrip_and_bounds() {
    let header = CallHeader {
        mode: RpcMode::BidiStream,
        codec_id: 2,
        flags: 0x05,
        method_id: 42,
        deadline_ms: 1500,
        metadata: Bytes::from_static(b"trace=abc"),
    };
    let mut send = MemSend::default();
    write_call_header(&mut send, &header).await.unwrap();
    let mut recv = MemRecv::chunked(send.joined().freeze(), 3);
    let decoded = read_call_header(&mut recv).await.unwrap();
    assert_eq!(decoded, header);

    let bad = CallHeader {
        metadata: Bytes::from(vec![0u8; MAX_META_BYTES + 1]),
        ..header.clone()
    };
    assert!(matches!(
        write_call_header(&mut MemSend::default(), &bad).await,
        Err(RpcError::Codec(_))
    ));

    let mut raw = BytesMut::new();
    raw.put_slice(&RPC_MAGIC);
    raw.put_u8(RPC_WIRE_VERSION);
    raw.put_u8(0);
    raw.put_u8(1);
    raw.put_u8(0);
    raw.put_u32_le(1);
    raw.put_u64_le(0);
    raw.put_u16_le(u16::try_from(MAX_META_BYTES + 1).unwrap());
    let mut recv_bad = MemRecv::new(raw.freeze());
    assert!(matches!(
        read_call_header(&mut recv_bad).await,
        Err(RpcError::Codec(_))
    ));
}

#[tokio::test]
async fn frame_roundtrip_chunked_and_eof() {
    let mut send = MemSend::default();
    let large = Bytes::from(vec![0x5Au8; INLINE_WRITE_THRESHOLD + 128]);
    let frames = vec![
        RpcFrame::Message(Bytes::new()),
        RpcFrame::Message(Bytes::from_static(b"ping")),
        RpcFrame::Message(large),
        RpcFrame::TrailerError(RpcStatusError::invalid_argument("bad arg")),
        RpcFrame::TrailerOk,
    ];
    for frame in &frames {
        write_frame(&mut send, frame, DEFAULT_MAX_MESSAGE_BYTES)
            .await
            .unwrap();
    }
    let mut recv = MemRecv::chunked(send.joined().freeze(), 2);
    let mut got = VecDeque::new();
    while let Some(frame) = read_frame(&mut recv, DEFAULT_MAX_MESSAGE_BYTES)
        .await
        .unwrap()
    {
        got.push_back(frame);
    }
    assert_eq!(Vec::from(got), frames);
}

#[tokio::test]
async fn frame_rejects_oversized_and_truncated_error_utf8_safe() {
    let mut raw = BytesMut::new();
    raw.put_u8(FRAME_KIND_MESSAGE);
    raw.put_u32_le(1024);
    let mut recv = MemRecv::new(raw.freeze());
    assert!(matches!(
        read_frame(&mut recv, 512).await,
        Err(RpcError::Codec(_))
    ));

    let long_msg = "é".repeat(MAX_ERROR_MSG_BYTES);
    let mut send = MemSend::default();
    write_frame(
        &mut send,
        &RpcFrame::TrailerError(RpcStatusError::internal(long_msg)),
        DEFAULT_MAX_MESSAGE_BYTES,
    )
    .await
    .unwrap();
    let mut recv_err = MemRecv::new(send.joined().freeze());
    let Some(RpcFrame::TrailerError(decoded)) =
        read_frame(&mut recv_err, DEFAULT_MAX_MESSAGE_BYTES)
            .await
            .unwrap()
    else {
        panic!("expected TrailerError");
    };
    assert_eq!(decoded.code, RpcStatus::Internal);
    assert!(decoded.message.len() <= MAX_ERROR_MSG_BYTES);
    assert!(!decoded.message.is_empty());
}
