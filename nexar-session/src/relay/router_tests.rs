//! Unit tests for [`super::RelayRouter`].

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::sync::Arc;

use bytes::Bytes;
use nexar_core::{PeerId, Priority};
use tokio::sync::mpsc;

use super::RelayRouter;
use crate::relay::crypto::{MemoryKeyResolver, RelayIdentity, sign_envelope};
use crate::relay::envelope::{RelayEnvelope, RelayHeader, RelayTarget};
use crate::relay::router_types::{DropReason, RelayConfig, SlowConsumerPolicy};
use crate::relay::topic::{Topic, TopicFilter};

fn peer(byte: u8) -> PeerId {
    PeerId::from_spki_sha256([byte; 32])
}

fn signed_topic_env(
    origin: &RelayIdentity,
    topic: &str,
    ttl: u8,
    expires_at_ms: u64,
    payload: &'static [u8],
) -> RelayEnvelope {
    let header = RelayHeader::new(
        origin.peer_id(),
        RelayTarget::Topic(Topic::parse(topic).unwrap()),
        ttl,
        100,
        expires_at_ms,
        Priority::NORMAL,
    )
    .unwrap();
    let mut env = RelayEnvelope::new_unsigned(header, Bytes::from_static(payload));
    sign_envelope(origin, &mut env).unwrap();
    env
}

#[test]
fn rejects_expired_duplicate_loop_ttl_and_invalid_sig() {
    let origin = RelayIdentity::generate(peer(1)).unwrap();
    let local = peer(10);
    let resolver = Arc::new(MemoryKeyResolver::new());
    resolver.insert(origin.peer_id(), origin.verifying_key());

    let router = RelayRouter::new(local, RelayConfig::default(), resolver).unwrap();
    let (_id, mut rx) = router.subscribe_local(TopicFilter::parse("jobs/#").unwrap());

    // Expired.
    let exp = signed_topic_env(&origin, "jobs/a", 4, 50, b"old");
    assert_eq!(
        router
            .route_envelope(Some(peer(2)), exp, 100)
            .dropped_reason,
        Some(DropReason::Expired)
    );

    // Valid then duplicate.
    let valid = signed_topic_env(&origin, "jobs/a", 4, 500, b"ok");
    let out = router.route_envelope(Some(peer(2)), valid.clone(), 100);
    assert_eq!(out.delivered_local, 1);
    assert!(rx.try_recv().is_ok());
    assert_eq!(
        router
            .route_envelope(Some(peer(2)), valid, 100)
            .dropped_reason,
        Some(DropReason::Duplicate)
    );

    // Loop (local peer already in visited_hops).
    let mut looped = signed_topic_env(&origin, "jobs/b", 4, 500, b"loop");
    looped.header.visited_hops.push(local);
    assert_eq!(
        router
            .route_envelope(Some(peer(2)), looped, 100)
            .dropped_reason,
        Some(DropReason::Loop)
    );

    // Invalid signature.
    let mut bad = signed_topic_env(&origin, "jobs/c", 4, 500, b"good");
    bad.payload = Bytes::from_static(b"evil");
    assert_eq!(
        router
            .route_envelope(Some(peer(2)), bad, 100)
            .dropped_reason,
        Some(DropReason::InvalidSignature)
    );

    // TTL exhausted when forwarding to downstream peer.
    let (ptx, _prx) = mpsc::channel(4);
    router.add_peer_link(peer(3), ptx);
    router.add_topic_peer(TopicFilter::parse("only/#").unwrap(), peer(3));
    let zero_ttl = signed_topic_env(&origin, "only/x", 0, 500, b"die");
    assert_eq!(
        router
            .route_envelope(Some(peer(2)), zero_ttl, 100)
            .dropped_reason,
        Some(DropReason::TtlExhausted)
    );

    let st = router.stats();
    assert_eq!(st.dropped_expired, 1);
    assert_eq!(st.dropped_duplicate, 1);
    assert_eq!(st.dropped_loop, 1);
    assert_eq!(st.dropped_invalid_sig, 1);
    assert_eq!(st.dropped_ttl, 1);
    assert_eq!(st.delivered_local, 1);
}

#[test]
fn topic_fanout_deduplicates_peer_and_never_reflects_incoming() {
    let origin = RelayIdentity::generate(peer(1)).unwrap();
    let local = peer(10);
    let incoming = peer(2);
    let downstream = peer(3);
    let resolver = Arc::new(MemoryKeyResolver::new());
    resolver.insert(origin.peer_id(), origin.verifying_key());

    let router = RelayRouter::new(local, RelayConfig::default(), resolver).unwrap();
    let (tx_in, mut rx_in) = mpsc::channel(4);
    let (tx_dn, mut rx_dn) = mpsc::channel(4);
    router.add_peer_link(incoming, tx_in);
    router.add_peer_link(downstream, tx_dn);
    // Incoming peer also subscribes to matching wildcard — must NOT be reflected back.
    router.add_topic_peer(TopicFilter::parse("alerts/#").unwrap(), incoming);
    // Downstream subscribes to two overlapping filters — must receive exactly ONE copy.
    router.add_topic_peer(TopicFilter::parse("alerts/#").unwrap(), downstream);
    router.add_topic_peer(TopicFilter::parse("alerts/gpu").unwrap(), downstream);

    let env = signed_topic_env(&origin, "alerts/gpu", 5, 500, b"hot");
    let out = router.route_envelope(Some(incoming), env, 100);
    assert_eq!(out.forwarded_peers, 1);
    assert!(rx_in.try_recv().is_err());

    let got = rx_dn.try_recv().unwrap();
    assert_eq!(got.header.ttl, 4);
    assert_eq!(got.header.visited_hops, vec![local]);
    assert!(rx_dn.try_recv().is_err());
}

#[test]
fn slow_consumer_never_blocks_fast_sibling_and_disconnect_policy_prunes() {
    let origin = RelayIdentity::generate(peer(1)).unwrap();
    let resolver = Arc::new(MemoryKeyResolver::new());
    resolver.insert(origin.peer_id(), origin.verifying_key());

    let cfg = RelayConfig {
        slow_consumer_policy: SlowConsumerPolicy::Disconnect,
        ..RelayConfig::default()
    };
    let router = RelayRouter::new(peer(10), cfg, resolver).unwrap();
    let (_slow_id, mut slow_rx) =
        router.subscribe_local_with_capacity(TopicFilter::parse("s/#").unwrap(), 1);
    let (_fast_id, mut fast_rx) =
        router.subscribe_local_with_capacity(TopicFilter::parse("s/#").unwrap(), 8);

    // Fill slow subscriber buffer.
    let e1 = signed_topic_env(&origin, "s/1", 4, 500, b"1");
    let e2 = signed_topic_env(&origin, "s/1", 4, 500, b"2");
    let e3 = signed_topic_env(&origin, "s/1", 4, 500, b"3");
    assert_eq!(router.publish_local(e1, 100).delivered_local, 2);
    // e2 overflows slow (disconnected) but delivers to fast.
    assert_eq!(router.publish_local(e2, 100).delivered_local, 1);
    assert_eq!(router.stats().dropped_slow_consumer, 1);
    // e3 delivers only to fast; slow was removed.
    assert_eq!(router.publish_local(e3, 100).delivered_local, 1);
    assert!(slow_rx.try_recv().is_ok());
    assert!(slow_rx.try_recv().is_err());
    assert_eq!(fast_rx.try_recv().unwrap().payload.as_ref(), b"1");
    assert_eq!(fast_rx.try_recv().unwrap().payload.as_ref(), b"2");
    assert_eq!(fast_rx.try_recv().unwrap().payload.as_ref(), b"3");
}

#[test]
fn unicast_tries_fallback_route_and_delivers_local_inbox() {
    let origin = RelayIdentity::generate(peer(1)).unwrap();
    let target = peer(99);
    let hop_full = peer(2);
    let hop_backup = peer(3);
    let resolver = Arc::new(MemoryKeyResolver::new());
    resolver.insert(origin.peer_id(), origin.verifying_key());

    let router = RelayRouter::new(peer(10), RelayConfig::default(), resolver).unwrap();
    let (tx_full, _rx_full) = mpsc::channel(1);
    let (tx_backup, mut rx_backup) = mpsc::channel(4);
    router.add_peer_link(hop_full, tx_full);
    router.add_peer_link(hop_backup, tx_backup);
    router.add_peer_route(target, hop_full);
    router.add_peer_route(target, hop_backup);

    // First message fills hop_full; second falls back to hop_backup.
    for msg in [b"a".as_slice(), b"b".as_slice()] {
        let hdr = RelayHeader::new(
            origin.peer_id(),
            RelayTarget::Peer(target),
            4,
            10,
            500,
            Priority::INTERACTIVE,
        )
        .unwrap();
        let mut env = RelayEnvelope::new_unsigned(hdr, Bytes::copy_from_slice(msg));
        sign_envelope(&origin, &mut env).unwrap();
        assert_eq!(router.publish_local(env, 100).forwarded_peers, 1);
    }
    assert_eq!(rx_backup.try_recv().unwrap().payload.as_ref(), b"b");

    // Local peer inbox delivery requires valid signature even when forward verify is off.
    let mut inbox = router.register_local_peer_inbox(4);
    let hdr = RelayHeader::new(
        origin.peer_id(),
        RelayTarget::Peer(peer(10)),
        4,
        10,
        500,
        Priority::CONTROL,
    )
    .unwrap();
    let mut env = RelayEnvelope::new_unsigned(hdr, Bytes::from_static(b"mine"));
    sign_envelope(&origin, &mut env).unwrap();
    assert_eq!(router.publish_local(env, 100).delivered_local, 1);
    assert_eq!(inbox.try_recv().unwrap().payload.as_ref(), b"mine");
}

#[test]
fn forged_envelope_cannot_poison_seen_cache_and_reconnect_guard_holds() {
    let origin = RelayIdentity::generate(peer(1)).unwrap();
    let resolver = Arc::new(MemoryKeyResolver::new());
    resolver.insert(origin.peer_id(), origin.verifying_key());

    // Zero seen_ttl_ms rejected.
    let bad_cfg = RelayConfig {
        seen_ttl_ms: 0,
        ..RelayConfig::default()
    };
    assert!(RelayRouter::new(peer(10), bad_cfg, resolver.clone()).is_err());

    let router = RelayRouter::new(peer(10), RelayConfig::default(), resolver).unwrap();
    let (_id, mut rx) = router.subscribe_local(TopicFilter::parse("auth/#").unwrap());

    // Send forged envelope first, then genuine envelope with the exact same EnvelopeId.
    let genuine = signed_topic_env(&origin, "auth/ev", 4, 500, b"genuine");
    let mut forged = genuine.clone();
    forged.payload = Bytes::from_static(b"forged!");
    assert_eq!(
        router
            .route_envelope(Some(peer(2)), forged, 100)
            .dropped_reason,
        Some(DropReason::InvalidSignature)
    );
    assert_eq!(
        router
            .route_envelope(Some(peer(2)), genuine, 100)
            .delivered_local,
        1
    );
    assert_eq!(rx.try_recv().unwrap().payload.as_ref(), b"genuine");

    // Invalid envelope increments dropped_invalid_envelope.
    let mut bad_env = signed_topic_env(&origin, "auth/bad", 4, 500, b"x");
    bad_env.header.ttl = bad_env.header.max_hops + 1;
    assert_eq!(
        router
            .route_envelope(Some(peer(2)), bad_env, 100)
            .dropped_reason,
        Some(DropReason::InvalidEnvelope)
    );
    assert_eq!(router.stats().dropped_invalid_envelope, 1);

    // Reconnect guard: stale sender never removes a newly registered sender for the same peer.
    let p = peer(50);
    let (old_tx, _old_rx) = mpsc::channel(4);
    let (new_tx, mut new_rx) = mpsc::channel(4);
    router.add_peer_link(p, old_tx.clone());
    router.add_topic_peer(TopicFilter::parse("auth/#").unwrap(), p);
    router.add_peer_link(p, new_tx.clone());
    assert!(!router.remove_peer_link_if_same(&p, &old_tx));

    let msg = signed_topic_env(&origin, "auth/ev", 4, 500, b"after-reconnect");
    assert_eq!(router.publish_local(msg, 100).forwarded_peers, 1);
    assert_eq!(
        new_rx.try_recv().unwrap().payload.as_ref(),
        b"after-reconnect"
    );
    assert!(router.remove_peer_link_if_same(&p, &new_tx));
}

#[test]
fn unicast_sent_zero_does_not_poison_seen_cache_and_allows_retry() {
    for verify_sig in [true, false] {
        let origin = RelayIdentity::generate(peer(1)).unwrap();
        let target = peer(99);
        let hop = peer(2);
        let resolver = Arc::new(MemoryKeyResolver::new());
        resolver.insert(origin.peer_id(), origin.verifying_key());

        let cfg = RelayConfig {
            verify_signatures_on_forward: verify_sig,
            ..RelayConfig::default()
        };
        let router = RelayRouter::new(peer(10), cfg, resolver).unwrap();

        let hdr = RelayHeader::new(
            origin.peer_id(),
            RelayTarget::Peer(target),
            4,
            10,
            500,
            Priority::INTERACTIVE,
        )
        .unwrap();
        let mut env = RelayEnvelope::new_unsigned(hdr, Bytes::from_static(b"retry"));
        sign_envelope(&origin, &mut env).unwrap();

        // Missing link -> Unroutable, must not commit SeenCache.
        assert_eq!(
            router.publish_local(env.clone(), 100).dropped_reason,
            Some(DropReason::Unroutable)
        );

        // Full link -> Unroutable (sent == 0), must not commit SeenCache.
        let (tx, mut rx) = mpsc::channel(1);
        router.add_peer_link(hop, tx.clone());
        router.add_peer_route(target, hop);
        tx.try_send(env.clone()).unwrap();
        assert_eq!(
            router.publish_local(env.clone(), 100).dropped_reason,
            Some(DropReason::Unroutable)
        );

        // Drain link -> retry of the exact same EnvelopeId succeeds.
        let _ = rx.try_recv().unwrap();
        assert_eq!(router.publish_local(env.clone(), 100).forwarded_peers, 1);
        assert_eq!(rx.try_recv().unwrap().header.id, env.header.id);

        // Subsequent copy is now rejected as Duplicate.
        assert_eq!(
            router.publish_local(env, 100).dropped_reason,
            Some(DropReason::Duplicate)
        );
    }
}
