//! Unit tests for [`PriorityWriter`] scheduling, frame-count bounds, and coalesced control slots.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use bytes::Bytes;

use super::*;
use crate::mux::frame::FrameKind;

#[tokio::test]
async fn drains_strict_priority_order_and_fifo_within_level() {
    let writer = PriorityWriter::new(1024 * 1024);
    assert!(
        writer.try_enqueue(Frame::new(FrameKind::Data, 5, 0, Bytes::from_static(b"b1")).unwrap())
    );
    assert!(
        writer.try_enqueue(Frame::new(FrameKind::Data, 5, 0, Bytes::from_static(b"b2")).unwrap())
    );
    assert!(
        writer.try_enqueue(Frame::new(FrameKind::Data, 2, 0, Bytes::from_static(b"i1")).unwrap())
    );
    assert!(
        writer.try_enqueue(Frame::new(FrameKind::Data, 0, 0, Bytes::from_static(b"c1")).unwrap())
    );
    assert!(
        writer.try_enqueue(Frame::new(FrameKind::Data, 0, 0, Bytes::from_static(b"c2")).unwrap())
    );

    let mut out = Vec::new();
    for _ in 0..5 {
        match writer.next_frame().await {
            NextFrame::Frame { frame, .. } => out.push(frame.payload),
            _ => panic!("expected frame"),
        }
    }
    assert_eq!(
        out,
        vec![
            Bytes::from_static(b"c1"),
            Bytes::from_static(b"c2"),
            Bytes::from_static(b"i1"),
            Bytes::from_static(b"b1"),
            Bytes::from_static(b"b2"),
        ]
    );
}

#[tokio::test]
async fn zero_byte_frames_respect_frame_limit_and_control_coalesces() {
    let writer = PriorityWriter::with_frame_limit(1024 * 1024, 2);
    assert!(writer.try_enqueue(Frame::empty(FrameKind::Ping, 3, 0)));
    assert!(writer.try_enqueue(Frame::empty(FrameKind::Ping, 3, 0)));
    assert!(!writer.try_enqueue(Frame::empty(FrameKind::Ping, 3, 0)));

    writer.schedule_pong(Bytes::from_static(b"old"));
    writer.schedule_pong(Bytes::from_static(b"new"));
    writer.schedule_conn_window_update(100);
    writer.schedule_conn_window_update(250);
    writer.schedule_stream_window_update(4, 50);
    writer.schedule_stream_window_update(4, 75);

    match writer.next_frame().await {
        NextFrame::Frame { frame, has_more } => {
            assert_eq!(frame.header.kind, FrameKind::Pong);
            assert_eq!(frame.payload, Bytes::from_static(b"new"));
            assert!(has_more);
        }
        _ => panic!("expected coalesced Pong"),
    }
    match writer.next_frame().await {
        NextFrame::Frame { frame, .. } => {
            assert_eq!(frame.header.kind, FrameKind::ConnWindowUpdate);
            assert_eq!(frame.decode_u32_payload().unwrap(), 350);
        }
        _ => panic!("expected coalesced ConnWindowUpdate"),
    }
    match writer.next_frame().await {
        NextFrame::Frame { frame, .. } => {
            assert_eq!(frame.header.kind, FrameKind::WindowUpdate);
            assert_eq!(frame.header.stream_id, 4);
            assert_eq!(frame.decode_u32_payload().unwrap(), 125);
        }
        _ => panic!("expected coalesced WindowUpdate"),
    }
}

#[tokio::test]
async fn control_frames_bypass_saturated_bulk_limit() {
    let writer = PriorityWriter::new(FRAME_HEADER_LEN + 16);
    assert!(
        writer.try_enqueue(Frame::new(FrameKind::Data, 5, 0, Bytes::from(vec![1u8; 16])).unwrap())
    );
    assert!(
        !writer.try_enqueue(Frame::new(FrameKind::Data, 5, 0, Bytes::from(vec![2u8; 16])).unwrap())
    );
    assert!(
        writer.try_enqueue(Frame::new(FrameKind::Ping, 0, 0, Bytes::from_static(b"p0")).unwrap())
    );

    match writer.next_frame().await {
        NextFrame::Frame { frame, has_more } => {
            assert_eq!(frame.header.priority, 0);
            assert_eq!(frame.payload, Bytes::from_static(b"p0"));
            assert!(has_more);
        }
        _ => panic!("expected p0 frame first"),
    }
}

#[tokio::test]
async fn close_with_goaway_delivers_goaway_and_rejects_enqueue() {
    let writer = PriorityWriter::new(1024);
    writer.close_with_goaway(7, "shutdown");
    assert!(writer.is_closed());
    assert!(matches!(
        writer.enqueue(Frame::empty(FrameKind::Ping, 0, 0)).await,
        Err(NexarError::Closed)
    ));
    match writer.next_frame().await {
        NextFrame::GoAway(frame) => {
            assert_eq!(frame.header.kind, FrameKind::GoAway);
            assert_eq!(frame.header.priority, 0);
        }
        _ => panic!("expected GoAway"),
    }
    assert!(matches!(writer.next_frame().await, NextFrame::Closed));
}

#[tokio::test]
async fn stream_window_update_chunks_above_u32_max_without_overflow() {
    let writer = PriorityWriter::new(1024);
    let extra = 500u32;
    let total_expected = u64::from(u32::MAX) + u64::from(extra);
    writer.schedule_stream_window_update(9, u32::MAX);
    writer.schedule_stream_window_update(9, extra);

    let first = match writer.next_frame().await {
        NextFrame::Frame { frame, has_more } => {
            assert_eq!(frame.header.kind, FrameKind::WindowUpdate);
            assert_eq!(frame.header.stream_id, 9);
            assert!(has_more);
            frame.decode_u32_payload().unwrap()
        }
        _ => panic!("expected first WindowUpdate"),
    };
    let second = match writer.next_frame().await {
        NextFrame::Frame { frame, has_more } => {
            assert_eq!(frame.header.kind, FrameKind::WindowUpdate);
            assert_eq!(frame.header.stream_id, 9);
            assert!(!has_more);
            frame.decode_u32_payload().unwrap()
        }
        _ => panic!("expected second WindowUpdate"),
    };

    assert_eq!(first, u32::MAX);
    assert_eq!(second, extra);
    assert_eq!(u64::from(first) + u64::from(second), total_expected);
}
