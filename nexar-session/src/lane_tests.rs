//! Unit tests for rank-free ordered lanes (`SeqFrame`, `SeqInbox`, `SeqSender`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use std::sync::Arc;
use std::time::Duration;

use bytes::{BufMut, Bytes, BytesMut};
use nexar_core::{BindAddr, DialTarget, NexarError, Priority, Transport, TransportProfile};
use nexar_sim::SimNetwork;

use super::{
    LANE_FRAME_MAGIC, LANE_FRAME_VERSION, LaneKey, MAX_REORDER_WINDOW, SeqFrame, SeqInbox,
    SeqSender,
};

#[test]
fn seq_frame_encode_decode_roundtrip_and_limits() {
    let data = SeqFrame::Data {
        lane: LaneKey(7),
        seq: 42,
        payload: Bytes::from_static(b"payload-bytes"),
    };
    let wire = data.encode(1024).unwrap();
    assert_eq!(SeqFrame::decode(&wire, 1024).unwrap(), data);
    assert!(matches!(
        SeqFrame::decode(&wire, 4),
        Err(NexarError::FrameTooLarge { len: 13, max: 4 })
    ));

    let skip = SeqFrame::Skip {
        lane: LaneKey(7),
        from_seq: 10,
        to_seq: 25,
    };
    let skip_wire = skip.encode(1024).unwrap();
    assert_eq!(SeqFrame::decode(&skip_wire, 1024).unwrap(), skip);

    let bad_skip = SeqFrame::Skip {
        lane: LaneKey(7),
        from_seq: 25,
        to_seq: 10,
    };
    assert!(matches!(
        bad_skip.encode(1024),
        Err(NexarError::InvalidConfig(_))
    ));

    let mut trailing = skip_wire.to_vec();
    trailing.push(1);
    assert!(SeqFrame::decode(&trailing, 1024).is_err());
}

#[tokio::test]
async fn out_of_order_delivery_and_independent_lanes() {
    let inbox = Arc::new(SeqInbox::with_defaults());
    let lane_a = LaneKey(1);
    let lane_b = LaneKey(2);

    assert!(
        inbox
            .push_data(lane_a, 2, Bytes::from_static(b"a2"))
            .unwrap()
    );
    assert!(
        inbox
            .push_data(lane_b, 0, Bytes::from_static(b"b0"))
            .unwrap()
    );

    // Lane B delivers immediately despite Lane A missing seq 0 and 1.
    let b0 = tokio::time::timeout(Duration::from_secs(1), inbox.recv(lane_b))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(b0, Bytes::from_static(b"b0"));

    assert!(
        inbox
            .push_data(lane_a, 1, Bytes::from_static(b"a1"))
            .unwrap()
    );
    assert!(
        inbox
            .push_data(lane_a, 0, Bytes::from_static(b"a0"))
            .unwrap()
    );

    for expected in [b"a0", b"a1", b"a2"] {
        assert_eq!(
            inbox.recv(lane_a).await.unwrap(),
            Bytes::from_static(expected)
        );
    }
    assert_eq!(inbox.buffered_bytes(), 0);
}

#[tokio::test]
async fn skip_merging_discards_buffered_and_handles_large_window() {
    let inbox = SeqInbox::with_defaults();
    let lane = LaneKey(9);

    assert!(
        inbox
            .push_data(lane, 1, Bytes::from_static(b"drop1"))
            .unwrap()
    );
    assert!(
        inbox
            .push_data(lane, 2, Bytes::from_static(b"drop2"))
            .unwrap()
    );
    assert!(
        inbox
            .push_data(lane, 4, Bytes::from_static(b"keep4"))
            .unwrap()
    );
    assert_eq!(inbox.buffered_bytes(), 15);

    // Adjacent & overlapping skips merge and drop buffered seq 1 and 2.
    assert!(inbox.push_skip(lane, 0, 2).unwrap());
    assert!(inbox.push_skip(lane, 2, 4).unwrap());
    assert!(!inbox.push_skip(lane, 1, 3).unwrap());
    assert_eq!(inbox.buffered_bytes(), 5);
    assert_eq!(inbox.next_seq(lane), 4);
    assert_eq!(
        inbox.recv(lane).await.unwrap(),
        Bytes::from_static(b"keep4")
    );
    assert_eq!(inbox.buffered_bytes(), 0);

    // Duplicate past next_seq is ignored.
    assert!(
        !inbox
            .push_data(lane, 3, Bytes::from_static(b"dup"))
            .unwrap()
    );

    // 65,536-seq skip consumes O(1) memory and advances next_seq cleanly.
    let big_lane = LaneKey(10);
    assert!(inbox.push_skip(big_lane, 0, MAX_REORDER_WINDOW).unwrap());
    assert_eq!(inbox.next_seq(big_lane), MAX_REORDER_WINDOW);
    assert_eq!(inbox.buffered_bytes(), 0);
}

#[test]
fn resource_limits_enforced_without_leaking_lanes() {
    let inbox = SeqInbox::new(10, 2).unwrap();
    let l1 = LaneKey(1);
    let l2 = LaneKey(2);
    let l3 = LaneKey(3);

    assert!(matches!(
        inbox.push_data(l1, MAX_REORDER_WINDOW, Bytes::from_static(b"x")),
        Err(NexarError::ResourceLimitExceeded {
            limit: "seq_reorder_window",
            ..
        })
    ));
    assert_eq!(inbox.lane_count(), 0);

    assert!(
        inbox
            .push_data(l1, 0, Bytes::from_static(b"123456"))
            .unwrap()
    );
    assert!(matches!(
        inbox.push_data(l2, 0, Bytes::from_static(b"12345")),
        Err(NexarError::ResourceLimitExceeded {
            limit: "seq_inbox_bytes",
            ..
        })
    ));
    assert_eq!(inbox.lane_count(), 1);

    assert!(inbox.push_data(l2, 0, Bytes::from_static(b"1234")).unwrap());
    assert!(matches!(
        inbox.push_data(l3, 0, Bytes::from_static(b"")),
        Err(NexarError::ResourceLimitExceeded {
            limit: "seq_lanes",
            ..
        })
    ));

    assert_eq!(inbox.remove_lane(l1), 6);
    assert_eq!(inbox.buffered_bytes(), 4);
}

#[tokio::test]
async fn recv_is_cancel_safe_and_wakes_on_close() {
    let inbox = Arc::new(SeqInbox::with_defaults());
    let lane = LaneKey(5);

    let timed = tokio::time::timeout(Duration::from_millis(15), inbox.recv(lane)).await;
    assert!(timed.is_err());

    inbox
        .push_data(lane, 0, Bytes::from_static(b"first"))
        .unwrap();
    assert_eq!(
        inbox.recv(lane).await.unwrap(),
        Bytes::from_static(b"first")
    );

    let inbox_c = Arc::clone(&inbox);
    let waiter = tokio::spawn(async move { inbox_c.recv(lane).await });
    tokio::task::yield_now().await;
    inbox.close(NexarError::Closed);
    assert!(matches!(waiter.await.unwrap(), Err(NexarError::Closed)));
}

#[tokio::test]
async fn sender_and_read_frame_over_sim_transport() {
    let net = SimNetwork::new(77);
    let server = net.transport("srv");
    let client = net.transport("cli");
    let ep = server
        .bind(BindAddr::Sim("srv".into()), TransportProfile::default())
        .await
        .unwrap();
    let (srv, cli) = tokio::join!(
        ep.accept(),
        client.dial(DialTarget::Sim("srv".into()), TransportProfile::default())
    );
    let (srv, cli) = (srv.unwrap(), cli.unwrap());

    let sender = SeqSender::new();
    let lane = LaneKey(99);
    let (send_res, recv_res) = tokio::join!(
        async {
            let mut s = cli.open_uni(Priority::NORMAL).await.unwrap();
            assert_eq!(
                sender
                    .send_data(s.as_mut(), lane, Bytes::from_static(b"zero"), 1024)
                    .await
                    .unwrap(),
                0
            );
            assert_eq!(
                sender.send_skip(s.as_mut(), lane, 3, 1024).await.unwrap(),
                (1, 4)
            );
            assert_eq!(
                sender
                    .send_data(s.as_mut(), lane, Bytes::from_static(b"four"), 1024)
                    .await
                    .unwrap(),
                4
            );
            s.finish().await.unwrap();
        },
        async {
            let mut r = srv.accept_uni().await.unwrap();
            let inbox = SeqInbox::with_defaults();
            while let Some(frame) = SeqFrame::read_frame(r.as_mut(), 1024).await.unwrap() {
                inbox.push_frame(frame).unwrap();
            }
            assert_eq!(inbox.recv(lane).await.unwrap(), Bytes::from_static(b"zero"));
            assert_eq!(inbox.recv(lane).await.unwrap(), Bytes::from_static(b"four"));
        }
    );
    let _ = (send_res, recv_res);

    // Oversized length header rejected before allocating payload.
    let mut bad = BytesMut::with_capacity(26);
    bad.put_slice(&LANE_FRAME_MAGIC);
    bad.put_u8(LANE_FRAME_VERSION);
    bad.put_u8(1);
    bad.put_u64_le(1);
    bad.put_u64_le(0);
    bad.put_u32_le(5000);
    let bad_bytes = bad.freeze();
    let (_, read_err) = tokio::join!(
        async {
            let mut s = cli.open_uni(Priority::NORMAL).await.unwrap();
            s.write_chunk(bad_bytes).await.unwrap();
            s.finish().await.unwrap();
        },
        async {
            let mut r = srv.accept_uni().await.unwrap();
            SeqFrame::read_frame(r.as_mut(), 1024).await
        }
    );
    assert!(matches!(read_err, Err(NexarError::FrameTooLarge { .. })));
}

#[tokio::test]
async fn u64_max_delivers_once_and_ignores_duplicates() {
    let inbox = SeqInbox::with_defaults();
    let lane = LaneKey(u64::MAX);
    {
        let mut state = inbox.lock_state();
        let mut lane_state = super::LaneState::new();
        lane_state.next_seq = u128::from(u64::MAX);
        state.lanes.insert(lane, lane_state);
    }

    assert!(
        inbox
            .push_data(lane, u64::MAX, Bytes::from_static(b"last"))
            .unwrap()
    );
    assert_eq!(inbox.recv(lane).await.unwrap(), Bytes::from_static(b"last"));
    assert_eq!(inbox.buffered_bytes(), 0);
    assert_eq!(inbox.next_seq(lane), u64::MAX);

    // Duplicate push of u64::MAX after delivery must be ignored.
    assert!(
        !inbox
            .push_data(lane, u64::MAX, Bytes::from_static(b"dup"))
            .unwrap()
    );
    assert_eq!(inbox.buffered_bytes(), 0);
    assert!(
        tokio::time::timeout(Duration::from_millis(15), inbox.recv(lane))
            .await
            .is_err()
    );
}
