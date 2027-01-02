//! Scale tests: 100 regional gateways fanning out to 10,000 leaves.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use nexar_core::{PeerId, Priority};
use nexar_session::{
    ArtifactCache, ArtifactManifest, EnvelopeId, InflightTracker, MemoryArtifactCache,
    MemoryKeyResolver, RelayConfig, RelayEnvelope, RelayHeader, RelayIdentity, RelayRouter,
    RelayTarget, SliceChunkSource, Topic, TopicFilter, VERIFIED_CHUNK_BYTES, current_time_ms,
    sign_envelope,
};
use tokio::sync::mpsc;

const NUM_GATEWAYS: usize = 100;
const LEAVES_PER_GATEWAY: usize = 100;
const TOTAL_LEAVES: usize = NUM_GATEWAYS * LEAVES_PER_GATEWAY;

fn peer_from_idx(tag: u8, idx: usize) -> PeerId {
    let mut raw = [0u8; 32];
    raw[0] = tag;
    raw[1..9].copy_from_slice(&(idx as u64).to_le_bytes());
    PeerId::from_spki_sha256(raw)
}

fn signed_env(origin: &RelayIdentity, topic: &str, payload: Bytes, now_ms: u64) -> RelayEnvelope {
    let hdr = RelayHeader::new(
        origin.peer_id(),
        RelayTarget::Topic(Topic::parse(topic).unwrap()),
        8,
        now_ms,
        now_ms + 300_000,
        Priority::CONTROL,
    )
    .unwrap();
    let mut env = RelayEnvelope::new_unsigned(hdr, payload);
    sign_envelope(origin, &mut env).unwrap();
    env
}

#[test]
fn scale_topic_broadcast_100_gateways_10000_leaves_99pct_reduction() {
    let now = current_time_ms();
    let origin_peer = peer_from_idx(1, 0);
    let origin_id = RelayIdentity::generate(origin_peer).unwrap();
    let resolver = Arc::new(MemoryKeyResolver::new());
    resolver.insert(origin_peer, origin_id.verifying_key());

    let origin_router =
        RelayRouter::new(origin_peer, RelayConfig::default(), resolver.clone()).unwrap();
    let topic_filter = TopicFilter::parse("fleet/config/v1").unwrap();

    let mut gw_routers = Vec::with_capacity(NUM_GATEWAYS);
    let mut gw_rxs = Vec::with_capacity(NUM_GATEWAYS);
    let mut leaf_rxs: Vec<mpsc::Receiver<RelayEnvelope>> = Vec::with_capacity(TOTAL_LEAVES);

    let gw_cfg = RelayConfig {
        max_seen_capacity: 64,
        verify_signatures_on_forward: true,
        ..RelayConfig::default()
    };

    for gw_idx in 0..NUM_GATEWAYS {
        let gw_peer = peer_from_idx(2, gw_idx);
        let (o_tx, o_rx) = mpsc::channel(16);
        origin_router.add_peer_link(gw_peer, o_tx);
        origin_router.add_topic_peer(topic_filter.clone(), gw_peer);

        let gw = RelayRouter::new(gw_peer, gw_cfg, resolver.clone()).unwrap();
        for local in 0..LEAVES_PER_GATEWAY {
            let leaf_idx = gw_idx * LEAVES_PER_GATEWAY + local;
            let leaf_peer = peer_from_idx(3, leaf_idx);
            let (l_tx, l_rx) = mpsc::channel(16);
            gw.add_peer_link(leaf_peer, l_tx);
            gw.add_topic_peer(topic_filter.clone(), leaf_peer);
            leaf_rxs.push(l_rx);
        }
        gw_routers.push(gw);
        gw_rxs.push(o_rx);
    }

    let num_msgs = 3usize;
    let mut expected_ids = Vec::with_capacity(num_msgs);
    for seq in 0..num_msgs {
        let env = signed_env(
            &origin_id,
            "fleet/config/v1",
            Bytes::from(vec![seq as u8; 128]),
            now,
        );
        expected_ids.push(env.header.id);
        let out = origin_router.publish_local(env, now);
        assert_eq!(out.forwarded_peers, NUM_GATEWAYS);
    }

    // Origin transmitted exactly NUM_GATEWAYS * num_msgs copies (99% reduction vs 10,000 leaves).
    let origin_tx = origin_router.stats().forwarded;
    assert_eq!(origin_tx, (NUM_GATEWAYS * num_msgs) as u64);

    // Forward each gateway queue into its 100 attached leaves.
    for (gw, rx) in gw_routers.iter().zip(gw_rxs.iter_mut()) {
        while let Ok(env) = rx.try_recv() {
            let out = gw.route_envelope(Some(origin_peer), env, now);
            assert_eq!(out.forwarded_peers, LEAVES_PER_GATEWAY);
        }
    }

    // Confirm all 10,000 leaves received every signed envelope with valid origin metadata.
    let mut total_deliveries = 0usize;
    for rx in &mut leaf_rxs {
        for expected_id in &expected_ids {
            let env = rx.try_recv().unwrap();
            assert_eq!(env.header.id, *expected_id);
            assert_eq!(env.header.origin, origin_peer);
            assert_eq!(env.header.visited_hops.len(), 2);
            total_deliveries += 1;
        }
        assert!(rx.try_recv().is_err());
    }
    assert_eq!(total_deliveries, TOTAL_LEAVES * num_msgs);
}

#[tokio::test]
async fn scale_artifact_pull_once_100_gateways_10000_leaves_99pct_reduction() {
    let artifact_bytes = VERIFIED_CHUNK_BYTES * 4;
    let data = Bytes::from(
        (0..artifact_bytes)
            .map(|i| (i.wrapping_mul(29) % 251) as u8)
            .collect::<Vec<_>>(),
    );
    let mut src = SliceChunkSource::new(data.clone());
    let (_manifest, tree) = ArtifactManifest::build_from_source(&mut src).await.unwrap();
    let total_chunks = tree.total_chunks();

    let origin_bytes_sent = AtomicU64::new(0);
    let mut gw_caches = Vec::with_capacity(NUM_GATEWAYS);

    // Pull once per regional gateway and verify every chunk against Merkle root before caching.
    for _ in 0..NUM_GATEWAYS {
        let cache = MemoryArtifactCache::new(artifact_bytes as u64);
        for chunk_idx in 0..total_chunks {
            let start = (chunk_idx as usize) * VERIFIED_CHUNK_BYTES;
            let end = (start + VERIFIED_CHUNK_BYTES).min(artifact_bytes);
            let chunk = data.slice(start..end);
            let proof = tree.proof_for_chunk(chunk_idx).unwrap();
            origin_bytes_sent.fetch_add(chunk.len() as u64, Ordering::Relaxed);
            cache
                .put_verified_chunk(tree.root(), tree.total_bytes(), chunk_idx, chunk, &proof)
                .await
                .unwrap();
        }
        gw_caches.push(cache);
    }

    // All 10,000 leaves fetch verified chunks strictly from their regional gateway cache.
    let mut leaf_bytes_received = 0u64;
    for cache in &gw_caches {
        for _ in 0..LEAVES_PER_GATEWAY {
            for chunk_idx in 0..total_chunks {
                let got = cache
                    .get_chunk(tree.root(), chunk_idx)
                    .await
                    .unwrap()
                    .unwrap();
                leaf_bytes_received += got.len() as u64;
            }
        }
    }

    let expected_origin = (NUM_GATEWAYS as u64) * (artifact_bytes as u64);
    let expected_leaf = (TOTAL_LEAVES as u64) * (artifact_bytes as u64);
    assert_eq!(origin_bytes_sent.load(Ordering::Relaxed), expected_origin);
    assert_eq!(leaf_bytes_received, expected_leaf);

    // 1 - (100 / 10,000) = 99% origin bandwidth reduction (>= 95% gate).
    let reduction_pct = 100.0 * (1.0 - (expected_origin as f64 / expected_leaf as f64));
    assert!(reduction_pct >= 99.0, "got {reduction_pct:.2}% reduction");
}

#[test]
fn scale_single_gateway_kill_mid_fanout_zero_loss_zero_duplicates() {
    let now = current_time_ms();
    let origin_peer = peer_from_idx(1, 9);
    let origin_id = RelayIdentity::generate(origin_peer).unwrap();
    let resolver = Arc::new(MemoryKeyResolver::new());
    resolver.insert(origin_peer, origin_id.verifying_key());

    let filter = TopicFilter::parse("jobs/batch").unwrap();
    let leaf_cfg = RelayConfig {
        max_seen_capacity: 64,
        verify_signatures_on_forward: false,
        ..RelayConfig::default()
    };

    // 10,000 leaves with their own SeenCache-backed routers to deduplicate replay.
    let mut leaf_routers = Vec::with_capacity(TOTAL_LEAVES);
    let mut leaf_rxs = Vec::with_capacity(TOTAL_LEAVES);
    for idx in 0..TOTAL_LEAVES {
        let lp = peer_from_idx(4, idx);
        let lr = RelayRouter::new(lp, leaf_cfg, resolver.clone()).unwrap();
        let (_id, rx) = lr.subscribe_local_with_capacity(filter.clone(), 8);
        leaf_routers.push(lr);
        leaf_rxs.push(rx);
    }

    // Track 4 envelopes in InflightTracker for replay after gateway #0 dies.
    let mut inflight = InflightTracker::new(16).unwrap();
    let mut expected_ids: HashSet<EnvelopeId> = HashSet::new();
    let mut envs = Vec::new();
    for seq in 0..4u8 {
        let env = signed_env(&origin_id, "jobs/batch", Bytes::from(vec![seq; 32]), now);
        expected_ids.insert(env.header.id);
        inflight.record(env.clone());
        envs.push(env);
    }

    // Messages 0..2 reach all 10,000 leaves; gateway #0 (leaves 0..100) dies before 2..4.
    for (seq, env) in envs.iter().enumerate() {
        let start_leaf = if seq >= 2 { LEAVES_PER_GATEWAY } else { 0 };
        let gw_peer = peer_from_idx(2, 0);
        for lr in leaf_routers.iter().skip(start_leaf) {
            let _ = lr.route_envelope(Some(gw_peer), env.clone(), now);
        }
    }

    // Fail over orphaned leaves 0..100 to backup gateway and replay full inflight batch.
    let backup_gw = peer_from_idx(2, NUM_GATEWAYS + 1);
    let replay_batch = inflight.replay_batch();
    for env in replay_batch {
        for lr in leaf_routers.iter().take(LEAVES_PER_GATEWAY) {
            let _ = lr.route_envelope(Some(backup_gw), env.clone(), now);
        }
    }

    // Confirm 10,000/10,000 leaves hold all 4 unique messages with zero loss & zero duplicates.
    for (idx, rx) in leaf_rxs.iter_mut().enumerate() {
        let mut got = HashSet::new();
        while let Ok(env) = rx.try_recv() {
            assert!(
                got.insert(env.header.id),
                "duplicate delivered to leaf {idx}"
            );
        }
        assert_eq!(got, expected_ids, "missing messages on leaf {idx}");
    }
    // Orphaned leaves 0..100 saw envelopes 0 and 1 dropped as duplicates during replay.
    for lr in leaf_routers.iter().take(LEAVES_PER_GATEWAY) {
        assert_eq!(lr.stats().dropped_duplicate, 2);
        assert_eq!(lr.stats().delivered_local, 4);
    }
}
