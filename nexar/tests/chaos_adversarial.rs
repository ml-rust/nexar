//! TLS rejection matrix and malformed/truncated/oversized wire-frame tests.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use common::{
    METHOD_UNARY, TlsCluster, dial_primary, issue_from_ca, loopback_zero, next_hub_event,
    register_echo_router, socket_addr, target_for, test_caps, unlimited_admission,
};
use cyphr_core::OsCsprng;
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::ClusterCa;
use nexar::core::{
    BindAddr, CompressionFlags, DialTarget, NexarError, PeerId, Priority, TrafficClass, Transport,
    TransportProfile,
};
use nexar::session::{
    ChunkBitmap, FLAG_E2EE, HubEvent, MerkleTree, RELAY_WIRE_MAGIC, RELAY_WIRE_VERSION,
    RelayEnvelope, RelayHeader, RelayIdentity, RelayTarget, RpcCallOptions, RpcClient, RpcServer,
    RpcServerConfig, SessionConfig, SessionHub, SessionHubConfig, SliceChunkSource, StreamConfig,
    Topic, VecChunkSink, VerifiedReceiver, sign_envelope,
};
use nexar::transport::{ALPN_NEXAR_QUIC, ALPN_NEXAR_TCP, QuicTransport, TcpTlsTransport};
use nexar_sim::SimNetwork;

fn is_tls_or_auth_rejection(err: &NexarError) -> bool {
    err.is_auth_error()
        || matches!(
            err,
            NexarError::AuthFailed(_) | NexarError::Tls(_) | NexarError::PeerDisconnected { .. }
        )
}

async fn assert_tls_rejection_matrix(use_quic: bool) {
    let cluster = TlsCluster::new("adv-tls-ca");
    let untrusted_ca = ClusterCa::generate(
        "untrusted-ca",
        KeyAlgorithm::Ed25519,
        cluster.now - 3600,
        cluster.now + 3600,
        &OsCsprng,
    )
    .unwrap();
    let untrusted = issue_from_ca(
        &untrusted_ca,
        "rogue.nexar.local",
        cluster.now - 1800,
        cluster.now + 1800,
    );
    let revoked = cluster.issue_client(
        "revoked.nexar.local",
        cluster.now - 1800,
        cluster.now + 1800,
    );
    let (chain_leaf, revoked_inter_id) =
        cluster.issue_client_with_extra_chain("chain-leaf.nexar.local", "chain-inter.nexar.local");
    let alpn = if use_quic {
        ALPN_NEXAR_QUIC
    } else {
        ALPN_NEXAR_TCP
    };
    let ep = if use_quic {
        cluster
            .quic_server()
            .bind(
                BindAddr::Socket(loopback_zero()),
                TransportProfile::default(),
            )
            .await
            .unwrap()
    } else {
        cluster
            .tcp_server()
            .bind(
                BindAddr::Socket(loopback_zero()),
                TransportProfile::default(),
            )
            .await
            .unwrap()
    };
    let target = target_for(socket_addr(&ep.local_addr()));
    let caps = test_caps(u32::MAX);
    let mut hub_cfg = SessionHubConfig::new(caps);
    hub_cfg.admission = unlimited_admission();
    hub_cfg.revocation = Some(Arc::clone(&cluster.server_revocation));
    let hub = SessionHub::start(ep, hub_cfg).unwrap();
    let mut events = hub.subscribe_events();
    let rpc_srv = RpcServer::new(register_echo_router(), RpcServerConfig::default()).unwrap();
    let make_cli = |id: Arc<nexar::transport::TlsIdentity>| -> Arc<dyn Transport> {
        if use_quic {
            Arc::new(QuicTransport::new(cluster.client_tls(id, alpn)))
        } else {
            Arc::new(TcpTlsTransport::new(cluster.client_tls(id, alpn)))
        }
    };

    let ok_cli = make_cli(Arc::clone(&cluster.client.identity));
    let ok_sess = dial_primary(
        ok_cli.as_ref(),
        target.clone(),
        1,
        &caps,
        SessionConfig::fleet(),
    )
    .await
    .unwrap();
    next_hub_event(&mut events, |e| {
        matches!(e, HubEvent::SessionOpened { peer_id, .. } if *peer_id == cluster.client.peer_id)
    })
    .await;
    let ok_rpc = rpc_srv.serve_session(hub.primary_session(&cluster.client.peer_id).unwrap());

    // Untrusted CA rejected cleanly.
    let rogue_cli = make_cli(untrusted.identity);
    let rogue_err = tokio::time::timeout(
        Duration::from_secs(3),
        dial_primary(
            rogue_cli.as_ref(),
            target.clone(),
            2,
            &caps,
            SessionConfig::fleet(),
        ),
    )
    .await
    .unwrap()
    .expect_err("untrusted CA must be rejected");
    assert!(
        is_tls_or_auth_rejection(&rogue_err),
        "unexpected untrusted CA error: {rogue_err:?}"
    );

    // Revoked leaf cert evicts active session and rejects reconnect.
    let rev_cli = make_cli(revoked.identity);
    let rev_sess = dial_primary(
        rev_cli.as_ref(),
        target.clone(),
        3,
        &caps,
        SessionConfig::fleet(),
    )
    .await
    .unwrap();
    next_hub_event(
        &mut events,
        |e| matches!(e, HubEvent::SessionOpened { peer_id, .. } if *peer_id == revoked.peer_id),
    )
    .await;
    let rev_hub = hub.primary_session(&revoked.peer_id).unwrap();
    cluster.server_revocation.revoke_peer(revoked.peer_id);
    assert!(
        tokio::time::timeout(Duration::from_secs(1), rev_hub.closed())
            .await
            .unwrap()
            .is_revoked()
    );
    let _ = tokio::time::timeout(Duration::from_secs(1), rev_sess.closed()).await;
    let rev_err = tokio::time::timeout(
        Duration::from_secs(3),
        dial_primary(
            rev_cli.as_ref(),
            target.clone(),
            4,
            &caps,
            SessionConfig::fleet(),
        ),
    )
    .await
    .unwrap()
    .expect_err("revoked leaf cert must be rejected");
    assert!(
        is_tls_or_auth_rejection(&rev_err),
        "unexpected revoked leaf error: {rev_err:?}"
    );

    // Unrevoked chain cert connects cleanly; revoking intermediate evicts and rejects reconnect.
    let chain_cli = make_cli(chain_leaf.identity);
    let chain_sess = dial_primary(
        chain_cli.as_ref(),
        target.clone(),
        5,
        &caps,
        SessionConfig::fleet(),
    )
    .await
    .unwrap();
    next_hub_event(
        &mut events,
        |e| matches!(e, HubEvent::SessionOpened { peer_id, .. } if *peer_id == chain_leaf.peer_id),
    )
    .await;
    let chain_hub = hub.primary_session(&chain_leaf.peer_id).unwrap();
    cluster.server_revocation.revoke_peer(revoked_inter_id);
    assert!(
        tokio::time::timeout(Duration::from_secs(1), chain_hub.closed())
            .await
            .unwrap()
            .is_revoked()
    );
    let _ = tokio::time::timeout(Duration::from_secs(1), chain_sess.closed()).await;
    let chain_err = tokio::time::timeout(
        Duration::from_secs(3),
        dial_primary(chain_cli.as_ref(), target, 6, &caps, SessionConfig::fleet()),
    )
    .await
    .unwrap()
    .expect_err("revoked intermediate chain cert must be rejected");
    assert!(
        is_tls_or_auth_rejection(&chain_err),
        "unexpected revoked intermediate error: {chain_err:?}"
    );

    // Healthy peer keeps serving RPC without interruption.
    let reply = RpcClient::new(ok_sess)
        .call_unary(
            METHOD_UNARY,
            Bytes::from_static(b"still-ok"),
            RpcCallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(reply.as_ref(), b"still-ok");
    ok_rpc.shutdown();
    ok_rpc.wait().await;
    hub.drain(Duration::from_secs(1)).await;
}

#[tokio::test]
async fn real_tls_rejects_untrusted_and_revoked_peers() {
    assert_tls_rejection_matrix(false).await;
    assert_tls_rejection_matrix(true).await;
}

#[tokio::test]
async fn malformed_truncated_oversized_wire_frames() {
    assert!(RelayEnvelope::decode(&[]).is_err());
    assert!(RelayEnvelope::decode(b"BAD!").is_err());
    let mut bad_ver = Vec::from(RELAY_WIRE_MAGIC);
    bad_ver.push(RELAY_WIRE_VERSION + 1);
    bad_ver.extend_from_slice(&[0u8; 32]);
    assert!(RelayEnvelope::decode(&bad_ver).is_err());
    let mut truncated = Vec::from(RELAY_WIRE_MAGIC);
    truncated.extend_from_slice(&[RELAY_WIRE_VERSION, RELAY_WIRE_VERSION, 1, 2, 3]);
    assert!(RelayEnvelope::decode(&truncated).is_err());

    let origin = RelayIdentity::generate(PeerId::from_spki_sha256([0x11; 32])).unwrap();
    let header = RelayHeader::new(
        origin.peer_id(),
        RelayTarget::Topic(Topic::parse("adv/test").unwrap()),
        4,
        10,
        10_000,
        Priority::NORMAL,
    )
    .unwrap();
    let mut env = RelayEnvelope {
        header,
        e2ee: None,
        payload: Bytes::from_static(b"ok"),
        origin_sig: [0u8; 64],
    };
    sign_envelope(&origin, &mut env).unwrap();
    let wire = env.encode().unwrap();
    assert!(RelayEnvelope::decode(&wire[..wire.len() - 5]).is_err());
    let mut flag_bad = env.clone();
    flag_bad.header.flags = FLAG_E2EE;
    assert!(flag_bad.validate().is_err());
    let mut oversized = wire.to_vec();
    let len_off = wire.len() - 64 - 2 - 4;
    oversized[len_off..len_off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(RelayEnvelope::decode(&oversized).is_err());

    let net = SimNetwork::new(0xAD00_0002);
    let caps = test_caps(u32::MAX);
    let hub_ep = net
        .transport("hub")
        .bind(BindAddr::Sim("adv-hub".into()), TransportProfile::default())
        .await
        .unwrap();
    let mut hub_cfg = SessionHubConfig::new(caps);
    hub_cfg.admission = unlimited_admission();
    let hub = SessionHub::start(hub_ep, hub_cfg).unwrap();
    let mut events = hub.subscribe_events();

    let bad_cli = net.transport("bad");
    for junk in [
        b"GARBAGE!".as_slice(),
        b"NXHS\x01".as_slice(),
        &[0xFFu8; 16],
    ] {
        let conn = bad_cli
            .dial(
                DialTarget::Sim("adv-hub".into()),
                TransportProfile::default(),
            )
            .await
            .unwrap();
        let (mut send, _recv) = conn.open_bi(Priority::CRITICAL).await.unwrap().split();
        let _ = send.write_chunk(Bytes::copy_from_slice(junk)).await;
        let _ = send.finish().await;
        let closed_err = tokio::time::timeout(Duration::from_secs(2), conn.closed())
            .await
            .expect("hub did not disconnect peer sending malformed handshake");
        assert!(
            !matches!(closed_err, NexarError::Timeout { .. }),
            "unexpected timeout close error: {closed_err:?}"
        );
    }

    let ok_cli = net.transport("ok");
    let ok_id = ok_cli.claims().peer_id;
    let ok_sess = dial_primary(
        &ok_cli,
        DialTarget::Sim("adv-hub".into()),
        77,
        &caps,
        SessionConfig::fleet(),
    )
    .await
    .unwrap();
    next_hub_event(
        &mut events,
        |e| matches!(e, HubEvent::SessionOpened { peer_id, .. } if *peer_id == ok_id),
    )
    .await;
    let rpc_srv = RpcServer::new(register_echo_router(), RpcServerConfig::default()).unwrap();
    let rpc_handle = rpc_srv.serve_session(hub.primary_session(&ok_id).unwrap());
    for junk in [
        b"BADRPC".as_slice(),
        b"NXRP\x01\x00".as_slice(),
        &[0xFFu8; 32],
    ] {
        let (mut send, _recv) = ok_sess
            .open_bi(TrafficClass::Data, Priority::INTERACTIVE)
            .await
            .unwrap()
            .split();
        let _ = send.write_chunk(Bytes::copy_from_slice(junk)).await;
        let _ = send.finish().await;
    }
    let reply = RpcClient::new(ok_sess)
        .call_unary(
            METHOD_UNARY,
            Bytes::from_static(b"healthy"),
            RpcCallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(reply.as_ref(), b"healthy");

    let vs_ep = net
        .transport("vs-srv")
        .bind(BindAddr::Sim("vs-adv".into()), TransportProfile::default())
        .await
        .unwrap();
    let mut build_src = SliceChunkSource::new(Bytes::from_static(b"hello"));
    let dummy_root = MerkleTree::build_from_source(&mut build_src)
        .await
        .unwrap()
        .root();
    let vs_cfg = StreamConfig {
        handshake_timeout: Duration::from_secs(2),
        ..StreamConfig::default()
    };
    for bad in [
        b"NOPE123456".as_slice(),
        b"NXVS\x01\x02".as_slice(),
        &[b'N', b'X', b'V', b'S', 1, 2, 0xFF, 0xFF, 0xFF, 0x7F],
    ] {
        let cli_t = net.transport("vs-cli");
        let (sc, cc) = tokio::join!(
            vs_ep.accept(),
            cli_t.dial(
                DialTarget::Sim("vs-adv".into()),
                TransportProfile::default()
            )
        );
        let sc = sc.unwrap();
        let cc = cc.unwrap();
        let (sb, cb) = tokio::join!(sc.accept_bi(), cc.open_bi(Priority::BULK));
        let bytes = Bytes::copy_from_slice(bad);
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let writer = tokio::spawn(async move {
            let (mut s, _r) = sb.unwrap().split();
            let _ = s.write_chunk(bytes).await;
            let _ = s.finish().await;
            let _ = done_rx.await;
        });
        let mut bitmap = ChunkBitmap::new(5).unwrap();
        let mut sink = VecChunkSink::new(5).unwrap();
        let res = VerifiedReceiver::receive_transfer(
            cb.unwrap(),
            dummy_root,
            5,
            &mut bitmap,
            &mut sink,
            CompressionFlags::NONE,
            &vs_cfg,
        )
        .await;
        let _ = done_tx.send(());
        let _ = writer.await;
        assert!(
            matches!(
                res,
                Err(NexarError::DecodeFailed(_))
                    | Err(NexarError::FrameTooLarge { .. })
                    | Err(NexarError::PeerDisconnected { .. })
            ),
            "unexpected error for malformed frame {bad:?}: {res:?}"
        );
    }
    rpc_handle.shutdown();
    rpc_handle.wait().await;
    hub.drain(Duration::from_secs(1)).await;
}
