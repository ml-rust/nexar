//! Unit tests for multiplexer frame encoding, decoding, per-kind caps, and bounded reads.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use bytes::Bytes;

use super::*;

#[test]
fn header_roundtrip_and_validation() {
    let hdr = FrameHeader {
        kind: FrameKind::Data,
        priority: 5,
        flags: 0,
        stream_id: 42,
        len: 1024,
    };
    let encoded = hdr.encode();
    assert_eq!(encoded.len(), FRAME_HEADER_LEN);
    assert_eq!(FrameHeader::decode(&encoded).unwrap(), hdr);

    let mut bad_kind = encoded;
    bad_kind[0] = 99;
    assert!(matches!(
        FrameHeader::decode(&bad_kind),
        Err(NexarError::DecodeFailed(_))
    ));

    let mut bad_prio = encoded;
    bad_prio[1] = 8;
    assert!(matches!(
        FrameHeader::decode(&bad_prio),
        Err(NexarError::DecodeFailed(_))
    ));

    let mut bad_flags = encoded;
    bad_flags[2] = 1;
    assert!(matches!(
        FrameHeader::decode(&bad_flags),
        Err(NexarError::DecodeFailed(_))
    ));
}

#[test]
fn stream_id_helpers_match_quic_convention() {
    assert!(is_client_initiated(0) && is_bi(0) && !is_uni(0));
    assert!(!is_client_initiated(1) && is_bi(1) && !is_uni(1));
    assert!(is_client_initiated(2) && is_uni(2) && !is_bi(2));
    assert!(!is_client_initiated(3) && is_uni(3) && !is_bi(3));
    assert_eq!(initial_bi_stream_id(true), 0);
    assert_eq!(initial_bi_stream_id(false), 1);
    assert_eq!(initial_uni_stream_id(true), 2);
    assert_eq!(initial_uni_stream_id(false), 3);
}

#[test]
fn go_away_truncates_on_utf8_char_boundary() {
    let mut reason = "a".repeat(1023);
    reason.push('é'); // 2-byte UTF-8 char straddling byte 1024
    reason.push('z');
    let frame = Frame::go_away(7, &reason);
    assert_eq!(frame.header.kind, FrameKind::GoAway);
    assert_eq!(frame.payload.len(), 4 + 1023);
    assert!(std::str::from_utf8(&frame.payload[4..]).is_ok());
}

#[tokio::test]
async fn read_frame_rejects_oversized_and_bad_control_lengths_before_alloc() {
    for (kind, len) in [
        (FrameKind::OpenBi, 1),
        (FrameKind::OpenUni, 4),
        (FrameKind::Fin, 1),
        (FrameKind::Reset, 3),
        (FrameKind::StopSending, 5),
        (FrameKind::WindowUpdate, 0),
        (FrameKind::ConnWindowUpdate, 8),
    ] {
        let raw = FrameHeader {
            kind,
            priority: 1,
            flags: 0,
            stream_id: 0,
            len,
        }
        .encode();
        let mut cursor = std::io::Cursor::new(raw);
        let err = read_frame(&mut cursor, MAX_MUX_CHUNK_BYTES as u64)
            .await
            .unwrap_err();
        assert!(
            matches!(err, NexarError::DecodeFailed(_)),
            "{kind:?} len {len}: {err:?}"
        );
    }

    for (kind, len, expected_max) in [
        (
            FrameKind::Ping,
            (MAX_MUX_PING_BYTES + 1) as u32,
            MAX_MUX_PING_BYTES as u64,
        ),
        (FrameKind::Pong, u32::MAX, MAX_MUX_PING_BYTES as u64),
        (
            FrameKind::Datagram,
            (MAX_MUX_DATAGRAM_BYTES + 1) as u32,
            MAX_MUX_DATAGRAM_BYTES as u64,
        ),
        (
            FrameKind::GoAway,
            (MAX_MUX_GOAWAY_BYTES + 1) as u32,
            MAX_MUX_GOAWAY_BYTES as u64,
        ),
        (FrameKind::Data, u32::MAX, MAX_MUX_CHUNK_BYTES as u64),
    ] {
        let raw = FrameHeader {
            kind,
            priority: 1,
            flags: 0,
            stream_id: 0,
            len,
        }
        .encode();
        let mut cursor = std::io::Cursor::new(raw);
        let err = read_frame(&mut cursor, MAX_MUX_CHUNK_BYTES as u64)
            .await
            .unwrap_err();
        assert!(
            matches!(
                err,
                NexarError::FrameTooLarge { len: got, max }
                    if got == u64::from(len) && max == expected_max
            ),
            "{kind:?}: {err:?}"
        );
    }
}

#[tokio::test]
async fn read_frame_eof_and_roundtrip() {
    let mut empty = std::io::Cursor::new(Vec::<u8>::new());
    assert!(read_frame(&mut empty, 1024).await.unwrap().is_none());

    let mut partial = std::io::Cursor::new(vec![1u8; 5]);
    let err = read_frame(&mut partial, 1024).await.unwrap_err();
    assert!(err.is_peer_closed());

    let (mut tx, mut rx) = tokio::io::duplex(256 * 1024);
    let large_payload = Bytes::from(vec![0xab; 80 * 1024]);
    let frame = Frame::new(FrameKind::Data, 2, 4, large_payload.clone()).unwrap();
    let writer_task = tokio::spawn(async move {
        write_frame(&mut tx, &frame).await.unwrap();
    });
    let got = read_frame(&mut rx, 128 * 1024).await.unwrap().unwrap();
    writer_task.await.unwrap();
    assert_eq!(got.header.kind, FrameKind::Data);
    assert_eq!(got.header.priority, 2);
    assert_eq!(got.header.stream_id, 4);
    assert_eq!(got.payload, large_payload);
}
