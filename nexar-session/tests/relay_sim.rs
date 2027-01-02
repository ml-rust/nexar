//! Multi-tier simulation integration tests for `nexar-session::relay` over `nexar-sim`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;
use nexar_core::{
    BindAddr, Capabilities, CodecFlags, CompressionFlags, DialTarget, FeatureFlags,
    PROTOCOL_VERSION, PeerId, Priority, SessionId, TrafficClass, Transport, TransportProfile,
};
use nexar_session::{
    ArtifactManifest, ChunkBitmap, DropReason, GatewayArtifactPuller, GatewayBridge,
    MemoryArtifactCache, MemoryKeyResolver, RelayConfig, RelayEnvelope, RelayHeader, RelayIdentity,
    RelayRouter, RelayTarget, Session, SessionConfig, SliceChunkSource, SlowConsumerPolicy,
    StreamConfig, Topic, TopicFilter, UpstreamFailover, VERIFIED_CHUNK_BYTES, VecChunkSink,
    VerifiedReceiver, VerifiedSender, current_time_ms, open_e2ee_envelope,
    recv_envelope_on_session, seal_e2ee_envelope, send_envelope_on_session, sign_envelope,
    verify_envelope,
};
use nexar_sim::SimNetwork;
use tokio::sync::mpsc;

const TEST_TIMEOUT: Duration = Duration::from_secs(20);

fn test_caps() -> Capabilities {
    Capabilities {
        protocol_min: 1,
        protocol_max: PROTOCOL_VERSION,
        feature_flags: FeatureFlags::DATAGRAMS | FeatureFlags::CLASS_ISOLATION,
        max_frame_bytes: 4 * 1024 * 1024,
        max_concurrent_streams: 64,
        max_datagram_bytes: 1200,
        traffic_class: TrafficClass::Control,
        transport_mask: u32::MAX,
        codec_mask: CodecFlags::RAW_BYTES,
        compression_mask: CompressionFlags::NONE,
    }
}

async fn connect_sim_session(
    net: &SimNetwork,
    server_name: &str,
    client_name: &str,
    ep_name: &str,
    session_id: u128,
) -> (Arc<Session>, Arc<Session>, PeerId, PeerId) {
    let srv_t = net.transport(server_name);
    let cli_t = net.transport(client_name);
    let srv_peer = srv_t.claims().peer_id;
    let cli_peer = cli_t.claims().peer_id;
    let ep = srv_t
        .bind(BindAddr::Sim(ep_name.into()), TransportProfile::Datacenter)
        .await
        .unwrap();
    let (srv_conn, cli_conn) = tokio::join!(
        ep.accept(),
        cli_t.dial(
            DialTarget::Sim(ep_name.into()),
            TransportProfile::Datacenter
        )
    );
    let srv_conn = srv_conn.unwrap();
    let cli_conn = cli_conn.unwrap();
    let caps = test_caps();
    let cfg = SessionConfig::default();
    let (srv_sess, cli_sess) = tokio::join!(
        Session::accept_single(srv_conn, &caps, cfg),
        Session::dial_single(cli_conn, SessionId(session_id), &caps, cfg)
    );
    (srv_sess.unwrap(), cli_sess.unwrap(), srv_peer, cli_peer)
}

fn signed_topic(
    origin: &RelayIdentity,
    topic: &str,
    payload: &[u8],
    ttl: u8,
    expires_at_ms: u64,
) -> RelayEnvelope {
    let now = expires_at_ms.saturating_sub(60_000);
    let hdr = RelayHeader::new(
        origin.peer_id(),
        RelayTarget::Topic(Topic::parse(topic).unwrap()),
        ttl,
        now,
        expires_at_ms,
        Priority::CONTROL,
    )
    .unwrap();
    let mut env = RelayEnvelope::new_unsigned(hdr, Bytes::copy_from_slice(payload));
    sign_envelope(origin, &mut env).unwrap();
    env
}

#[tokio::test]
async fn multitier_sim_authenticity_tamper_rejection_and_e2ee() {
    tokio::time::timeout(TEST_TIMEOUT, async {
        let net = SimNetwork::new(7);
        let (gw_origin_s, origin_gw_s, gw_peer, origin_peer) =
            connect_sim_session(&net, "gw0", "origin", "ep-og0", 1).await;
        let (leaf_gw_s, gw_leaf_s, leaf_peer, _gw_peer_dup) =
            connect_sim_session(&net, "leaf0", "gw0", "ep-gl0", 2).await;

        let origin_id = RelayIdentity::generate(origin_peer).unwrap();
        let leaf_id = RelayIdentity::generate(leaf_peer).unwrap();
        let eve_id = RelayIdentity::generate(PeerId::from_spki_sha256([0xEE; 32])).unwrap();

        let resolver = Arc::new(MemoryKeyResolver::new());
        resolver.insert(origin_id.peer_id(), origin_id.verifying_key());

        let gw_router =
            Arc::new(RelayRouter::new(gw_peer, RelayConfig::default(), resolver.clone()).unwrap());
        let leaf_router = Arc::new(
            RelayRouter::new(leaf_peer, RelayConfig::default(), resolver.clone()).unwrap(),
        );
        let (_lid, mut leaf_rx) =
            leaf_router.subscribe_local(TopicFilter::parse("jobs/#").unwrap());
        let mut leaf_inbox = leaf_router.register_local_peer_inbox(8);

        gw_router.add_topic_peer(TopicFilter::parse("jobs/#").unwrap(), leaf_peer);
        gw_router.add_peer_route(leaf_peer, leaf_peer);

        let _fwd_task =
            GatewayBridge::spawn_peer_forwarder(gw_router.clone(), gw_leaf_s, leaf_peer, 16);
        let _gw_rx_task =
            GatewayBridge::spawn_peer_receiver(gw_router.clone(), gw_origin_s, origin_peer);
        let _leaf_rx_task =
            GatewayBridge::spawn_peer_receiver(leaf_router.clone(), leaf_gw_s, gw_peer);

        let now = current_time_ms();
        // 1. Valid signed broadcast passes through untrusted relay with hop mutated.
        let valid = signed_topic(&origin_id, "jobs/alpha", b"run-1", 8, now + 60_000);
        send_envelope_on_session(&origin_gw_s, &valid)
            .await
            .unwrap();
        let got = leaf_rx.recv().await.unwrap();
        assert_eq!(got.payload.as_ref(), b"run-1");
        assert_eq!(got.header.ttl, 7);
        assert_eq!(got.header.visited_hops, vec![gw_peer]);
        verify_envelope(&got, resolver.as_ref()).unwrap();

        // 2. Tampered topic, payload, expiry, and impersonated origin are rejected.
        let mut bad_topic = signed_topic(&origin_id, "jobs/alpha", b"x", 8, now + 60_000);
        bad_topic.header.target = RelayTarget::Topic(Topic::parse("jobs/tampered").unwrap());
        send_envelope_on_session(&origin_gw_s, &bad_topic)
            .await
            .unwrap();

        let mut bad_payload = signed_topic(&origin_id, "jobs/alpha", b"x", 8, now + 60_000);
        bad_payload.payload = Bytes::from_static(b"y");
        send_envelope_on_session(&origin_gw_s, &bad_payload)
            .await
            .unwrap();

        let mut bad_exp = signed_topic(&origin_id, "jobs/alpha", b"x", 8, now + 60_000);
        bad_exp.header.expires_at_ms += 10;
        send_envelope_on_session(&origin_gw_s, &bad_exp)
            .await
            .unwrap();

        let mut fake_origin = signed_topic(&eve_id, "jobs/alpha", b"spoof", 8, now + 60_000);
        fake_origin.header.origin = eve_id.peer_id();
        send_envelope_on_session(&origin_gw_s, &fake_origin)
            .await
            .unwrap();

        // 3. E2EE unicast: relay observes ciphertext only; leaf decrypts, eve fails.
        let e2ee_hdr = RelayHeader::new(
            origin_id.peer_id(),
            RelayTarget::Peer(leaf_peer),
            8,
            now,
            now + 60_000,
            Priority::INTERACTIVE,
        )
        .unwrap();
        let secret = b"top-secret-weights-key";
        let sealed = seal_e2ee_envelope(
            &origin_id,
            &leaf_id.encryption_public_key().unwrap(),
            e2ee_hdr,
            secret,
        )
        .unwrap();
        assert_ne!(sealed.payload.as_ref(), secret);
        send_envelope_on_session(&origin_gw_s, &sealed)
            .await
            .unwrap();

        let delivered_e2ee = leaf_inbox.recv().await.unwrap();
        assert_ne!(delivered_e2ee.payload.as_ref(), secret);
        assert!(open_e2ee_envelope(&eve_id, &delivered_e2ee, resolver.as_ref()).is_err());
        let plain = open_e2ee_envelope(&leaf_id, &delivered_e2ee, resolver.as_ref()).unwrap();
        assert_eq!(plain.as_ref(), secret);

        // Ensure none of the 4 tampered/spoofed envelopes reached the leaf.
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(leaf_rx.try_recv().is_err());
        assert_eq!(gw_router.stats().dropped_invalid_sig, 4);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn multitier_sim_artifact_pull_once_three_gateways_fifteen_leaves() {
    tokio::time::timeout(TEST_TIMEOUT, async {
        let net = SimNetwork::new(19);
        let len = VERIFIED_CHUNK_BYTES * 3 + 111;
        let data = Bytes::from(
            (0..len)
                .map(|i| (i.wrapping_mul(37) % 251) as u8)
                .collect::<Vec<_>>(),
        );
        let mut build_src = SliceChunkSource::new(data.clone());
        let (_manifest, tree) = ArtifactManifest::build_from_source(&mut build_src)
            .await
            .unwrap();
        let tree = Arc::new(tree);
        let origin_fetches = Arc::new(AtomicUsize::new(0));
        let stream_cfg = StreamConfig::default();

        let mut leaf_handles = Vec::new();
        for gw_idx in 0..3usize {
            let gw_name = format!("gw-{gw_idx}");
            let og_ep = format!("ep-og-{gw_idx}");
            let (origin_s, gw_up_s, _, _) =
                connect_sim_session(&net, "origin", &gw_name, &og_ep, 100 + gw_idx as u128).await;

            // Origin serves once per gateway pull.
            let o_tree = tree.clone();
            let o_data = data.clone();
            let o_fetches = origin_fetches.clone();
            let o_cfg = stream_cfg;
            let origin_task = tokio::spawn(async move {
                o_fetches.fetch_add(1, Ordering::SeqCst);
                let mut src = SliceChunkSource::new(o_data);
                VerifiedSender::serve_on_session(&origin_s, &o_tree, &mut src, &o_cfg)
                    .await
                    .unwrap();
            });

            // Gateway pulls once into its MemoryArtifactCache, then serves 5 leaves.
            let gw_cache = Arc::new(MemoryArtifactCache::new((VERIFIED_CHUNK_BYTES * 8) as u64));
            let puller = GatewayArtifactPuller::new();
            let pull_report = puller
                .pull_into_cache(&gw_up_s, tree.clone(), gw_cache.clone(), &stream_cfg)
                .await
                .unwrap();
            assert_eq!(pull_report.chunks_transferred, 4);
            assert_eq!(puller.active_lock_count(), 0);
            origin_task.await.unwrap();

            for local_leaf in 0..5usize {
                let leaf_idx = gw_idx * 5 + local_leaf;
                let leaf_name = format!("leaf-{leaf_idx}");
                let gl_ep = format!("ep-gl-{leaf_idx}");
                let (gw_dn_s, leaf_s, _, _) =
                    connect_sim_session(&net, &gw_name, &leaf_name, &gl_ep, 200 + leaf_idx as u128)
                        .await;

                let g_puller = puller.clone();
                let g_tree = tree.clone();
                let g_cache = gw_cache.clone();
                let g_cfg = stream_cfg;
                tokio::spawn(async move {
                    g_puller
                        .serve_from_cache(&gw_dn_s, &g_tree, g_cache, &g_cfg)
                        .await
                        .unwrap();
                });

                let expected = data.clone();
                let l_root = tree.root();
                let l_cfg = stream_cfg;
                leaf_handles.push(tokio::spawn(async move {
                    let mut bitmap = ChunkBitmap::new(expected.len() as u64).unwrap();
                    let mut sink = VecChunkSink::new(expected.len() as u64).unwrap();
                    let report = VerifiedReceiver::receive_on_session(
                        &leaf_s,
                        l_root,
                        expected.len() as u64,
                        &mut bitmap,
                        &mut sink,
                        &l_cfg,
                    )
                    .await
                    .unwrap();
                    assert_eq!(report.chunks_transferred, 4);
                    assert_eq!(sink.as_slice(), expected.as_ref());
                }));
            }
        }

        for h in leaf_handles {
            h.await.unwrap();
        }
        // Origin served strictly 3 times for 15 leaves.
        assert_eq!(origin_fetches.load(Ordering::SeqCst), 3);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn slow_leaf_isolation_and_live_gateway_kill_failover() {
    tokio::time::timeout(TEST_TIMEOUT, async {
        // Part A: 1 slow/full leaf does not stall 14 fast leaves.
        let origin_id = RelayIdentity::generate(PeerId::from_spki_sha256([1; 32])).unwrap();
        let resolver = Arc::new(MemoryKeyResolver::new());
        resolver.insert(origin_id.peer_id(), origin_id.verifying_key());
        let cfg = RelayConfig {
            slow_consumer_policy: SlowConsumerPolicy::DropNewest,
            ..RelayConfig::default()
        };
        let router =
            RelayRouter::new(PeerId::from_spki_sha256([2; 32]), cfg, resolver.clone()).unwrap();
        let (slow_tx, _slow_rx) = mpsc::channel(1);
        let slow_peer = PeerId::from_spki_sha256([100; 32]);
        router.add_peer_link(slow_peer, slow_tx);
        router.add_topic_peer(TopicFilter::parse("bcast/#").unwrap(), slow_peer);

        let mut fast_rxs = Vec::new();
        for i in 0..14u8 {
            let p = PeerId::from_spki_sha256([10 + i; 32]);
            let (tx, rx) = mpsc::channel(16);
            router.add_peer_link(p, tx);
            router.add_topic_peer(TopicFilter::parse("bcast/#").unwrap(), p);
            fast_rxs.push(rx);
        }
        let now = current_time_ms();
        for seq in 0..5u8 {
            let env = signed_topic(&origin_id, "bcast/t", &[seq], 8, now + 60_000);
            let out = router.publish_local(env, now);
            assert!(out.forwarded_peers >= 14);
        }
        for mut rx in fast_rxs {
            for seq in 0..5u8 {
                assert_eq!(rx.recv().await.unwrap().payload.as_ref(), &[seq]);
            }
        }
        assert_eq!(router.stats().dropped_slow_consumer, 4);

        // Part B: live single-gateway kill failover with zero loss & zero duplicates.
        let net = SimNetwork::new(29);
        let (gw1_s, cli_gw1_s, gw1_peer, _) =
            connect_sim_session(&net, "gw-primary", "publisher", "gw-primary", 301).await;
        let (gw2_s, cli_gw2_s, gw2_peer, _) =
            connect_sim_session(&net, "gw-backup", "publisher", "gw-backup", 302).await;

        let leaf_router = Arc::new(
            RelayRouter::new(
                PeerId::from_spki_sha256([77; 32]),
                RelayConfig::default(),
                resolver,
            )
            .unwrap(),
        );
        let (_sid, mut app_rx) =
            leaf_router.subscribe_local(TopicFilter::parse("failover/#").unwrap());

        let failover =
            UpstreamFailover::new(vec![(gw1_peer, cli_gw1_s), (gw2_peer, cli_gw2_s)], 16).unwrap();

        let lr1 = leaf_router.clone();
        let recv1 = tokio::spawn(async move {
            while let Ok(env) = recv_envelope_on_session(&gw1_s).await {
                let _ = lr1.route_envelope(Some(gw1_peer), env, current_time_ms());
            }
        });
        let lr2 = leaf_router.clone();
        let recv2 = tokio::spawn(async move {
            while let Ok(env) = recv_envelope_on_session(&gw2_s).await {
                let _ = lr2.route_envelope(Some(gw2_peer), env, current_time_ms());
            }
        });

        let mut expected_ids = HashSet::new();
        let mut got_ids = HashSet::new();
        for seq in 0..4u8 {
            let env = signed_topic(&origin_id, "failover/msg", &[seq], 8, now + 60_000);
            expected_ids.insert(env.header.id);
            if seq == 2 {
                // Ensure the first two messages arrived before killing gw-primary.
                for _ in 0..2 {
                    let msg = app_rx.recv().await.unwrap();
                    assert!(got_ids.insert(msg.header.id), "duplicate delivered to app");
                }
                net.kill_node_connections("gw-primary");
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            let active = failover.send_with_failover(env).await.unwrap();
            if seq >= 2 {
                assert_eq!(active, gw2_peer);
            }
        }
        assert_eq!(failover.active_peer().unwrap(), gw2_peer);

        for _ in 0..2 {
            let msg = app_rx.recv().await.unwrap();
            assert!(got_ids.insert(msg.header.id), "duplicate delivered to app");
        }
        assert_eq!(got_ids, expected_ids);
        // Replayed envelopes 0 and 1 were deduplicated by SeenCache before reaching the app.
        assert_eq!(leaf_router.stats().dropped_duplicate, 2);
        assert_eq!(leaf_router.stats().dropped_invalid_sig, 0);
        assert_eq!(
            leaf_router
                .route_envelope(
                    Some(gw2_peer),
                    signed_topic(&origin_id, "failover/msg", &[99], 8, now - 1),
                    now
                )
                .dropped_reason,
            Some(DropReason::Expired)
        );
        recv1.abort();
        recv2.abort();
    })
    .await
    .unwrap();
}
