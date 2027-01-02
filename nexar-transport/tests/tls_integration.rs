//! Integration tests for PQ-hybrid mTLS, rogue CA rejection, live rotation, and policy binding.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::net::Ipv4Addr;
use std::sync::Arc;

use cyphr_core::{CryptoPolicy, OsCsprng, PqProfile, ResourceLimits, SignatureAlg};
use cyphr_identity::{PeerId, WorkloadId};
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::{ClusterCa, VerificationPurpose};
use cyphr_tls::extract_posture;
use nexar_transport::{
    ALPN_NEXAR_QUIC, ALPN_NEXAR_TCP, PolicyBoundResolver, TlsConfig, extract_peer_claims_quinn,
    extract_peer_claims_rustls, extract_quic_posture,
};
use rustls::SignatureScheme;
use rustls::client::ResolvesClientCert;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::timeout;

use common::{
    CLIENT_DNS, CLIENT_SPIFFE, SERVER_DNS, TEST_TIMEOUT, TestFixture, assert_quic_rejected,
    issue_leaf, issue_leaf_alg, leaf_identity, quic_accept_echo, quic_bi_echo, server_name,
    server_purpose, spawn_quic_endpoints, tcp_echo,
};

#[tokio::test]
async fn pq_hybrid_tcp_mtls_and_claims() {
    let fx = TestFixture::new();
    let acceptor = fx.server_cfg(ALPN_NEXAR_TCP).build_tcp_acceptor().unwrap();
    let connector = fx.client_cfg(ALPN_NEXAR_TCP).build_tcp_connector().unwrap();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();

    let (sv, srev, now) = (
        Arc::clone(&fx.server_verifier),
        Arc::clone(&fx.server_revocation),
        fx.now,
    );
    let srv_task = tokio::spawn(async move {
        timeout(TEST_TIMEOUT, async move {
            let (tcp, _) = listener.accept().await.unwrap();
            let mut tls = acceptor.accept(tcp).await.unwrap();
            let claims = extract_peer_claims_rustls(
                tls.get_ref().1,
                &sv,
                &srev,
                VerificationPurpose::Client,
                now,
            )
            .unwrap();
            tcp_echo(&mut tls, 4).await;
            claims
        })
        .await
        .unwrap()
    });

    let tcp = TcpStream::connect(addr).await.unwrap();
    let mut cli = timeout(TEST_TIMEOUT, connector.connect(server_name(), tcp))
        .await
        .unwrap()
        .unwrap();
    let posture = extract_posture(cli.get_ref().1);
    assert!(posture.pq_kx);
    assert_eq!(posture.kx_group.as_deref(), Some("X25519MLKEM768"));
    assert_eq!(posture.protocol_version.as_deref(), Some("TLSv1_3"));

    let srv_claims = extract_peer_claims_rustls(
        cli.get_ref().1,
        &fx.client_verifier,
        &fx.client_revocation,
        server_purpose(),
        now,
    )
    .unwrap();
    assert_eq!(srv_claims.peer_id, fx.server_peer_id);

    cli.write_all(b"ping").await.unwrap();
    let mut echo = [0u8; 4];
    cli.read_exact(&mut echo).await.unwrap();
    assert_eq!(&echo, b"ping");

    let cli_claims = srv_task.await.unwrap();
    assert_eq!(cli_claims.peer_id, fx.client_peer_id);
    assert_eq!(
        cli_claims.workload_id,
        Some(WorkloadId::parse(CLIENT_SPIFFE).unwrap())
    );
}

#[tokio::test]
async fn pq_hybrid_quic_mtls_and_claims() {
    let fx = TestFixture::new();
    let (srv_ep, cli_ep, srv_addr) = spawn_quic_endpoints(
        &fx.server_cfg(ALPN_NEXAR_QUIC),
        &fx.client_cfg(ALPN_NEXAR_QUIC),
    );
    let (sv, srev, now) = (
        Arc::clone(&fx.server_verifier),
        Arc::clone(&fx.server_revocation),
        fx.now,
    );
    let srv_task = tokio::spawn(async move {
        timeout(TEST_TIMEOUT, async move {
            let conn = srv_ep.accept().await.unwrap().await.unwrap();
            let claims =
                extract_peer_claims_quinn(&conn, &sv, &srev, VerificationPurpose::Client, now)
                    .unwrap();
            quic_accept_echo(&conn).await;
            conn.closed().await;
            claims
        })
        .await
        .unwrap()
    });

    let conn = timeout(TEST_TIMEOUT, cli_ep.connect(srv_addr, SERVER_DNS).unwrap())
        .await
        .unwrap()
        .unwrap();
    let hs = extract_quic_posture(&conn).unwrap();
    assert!(hs.posture.pq_kx);
    assert_eq!(hs.posture.kx_group.as_deref(), Some("X25519MLKEM768"));
    assert_eq!(hs.protocol.as_deref(), Some(ALPN_NEXAR_QUIC));

    let srv_claims = extract_peer_claims_quinn(
        &conn,
        &fx.client_verifier,
        &fx.client_revocation,
        server_purpose(),
        now,
    )
    .unwrap();
    assert_eq!(srv_claims.peer_id, fx.server_peer_id);
    quic_bi_echo(&conn, b"quic-pq").await;
    conn.close(0u32.into(), b"done");
    cli_ep.wait_idle().await;

    let cli_claims = srv_task.await.unwrap();
    assert_eq!(cli_claims.peer_id, fx.client_peer_id);
    assert_eq!(
        cli_claims.workload_id,
        Some(WorkloadId::parse(CLIENT_SPIFFE).unwrap())
    );
}

#[tokio::test]
async fn rogue_ca_rejected_on_tcp_and_quic() {
    let fx = TestFixture::new();
    let rogue_ca = ClusterCa::generate(
        "rogue-ca",
        KeyAlgorithm::Ed25519,
        fx.now - 7200,
        fx.now + 7200,
        &OsCsprng,
    )
    .unwrap();
    let rogue_id = leaf_identity(&issue_leaf(
        &rogue_ca,
        CLIENT_DNS,
        Some(CLIENT_SPIFFE),
        fx.now,
    ));
    let rogue_tcp = TlsConfig::new(
        Arc::clone(&rogue_id),
        Arc::clone(&fx.client_verifier),
        Arc::clone(&fx.client_revocation),
    )
    .with_alpn_protocols(vec![ALPN_NEXAR_TCP.to_vec()]);
    let rogue_quic = TlsConfig::new(
        rogue_id,
        Arc::clone(&fx.client_verifier),
        Arc::clone(&fx.client_revocation),
    )
    .with_alpn_protocols(vec![ALPN_NEXAR_QUIC.to_vec()]);

    let acceptor = fx.server_cfg(ALPN_NEXAR_TCP).build_tcp_acceptor().unwrap();
    let connector = rogue_tcp.build_tcp_connector().unwrap();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv_tcp = tokio::spawn(async move {
        timeout(TEST_TIMEOUT, async move {
            let (tcp, _) = listener.accept().await.unwrap();
            acceptor.accept(tcp).await.is_err()
        })
        .await
        .unwrap()
    });
    let tcp = TcpStream::connect(addr).await.unwrap();
    let cli_tcp = timeout(TEST_TIMEOUT, connector.connect(server_name(), tcp))
        .await
        .unwrap();
    assert!(srv_tcp.await.unwrap());
    // In TLS 1.3 client auth, client may receive alert or EOF on first read; assert error on read if connect completed.
    if let Ok(mut stream) = cli_tcp {
        let mut byte = [0u8; 1];
        assert!(stream.read(&mut byte).await.is_err());
    }

    let (srv_ep, cli_ep, srv_addr) =
        spawn_quic_endpoints(&fx.server_cfg(ALPN_NEXAR_QUIC), &rogue_quic);
    let srv_quic = tokio::spawn(async move {
        timeout(TEST_TIMEOUT, srv_ep.accept().await.unwrap())
            .await
            .unwrap()
            .is_err()
    });
    let cli_quic = timeout(TEST_TIMEOUT, cli_ep.connect(srv_addr, SERVER_DNS).unwrap())
        .await
        .unwrap();
    assert_quic_rejected(cli_quic).await;
    assert!(srv_quic.await.unwrap());
}

#[tokio::test]
async fn live_cert_rotation_keeps_existing_tcp_and_quic_connections_alive() {
    let fx = TestFixture::new();
    let rotated = issue_leaf(&fx.ca, SERVER_DNS, None, fx.now);
    let rotated_peer_id = PeerId::from_spki_sha256(rotated.cert.spki_sha256());
    assert_ne!(rotated_peer_id, fx.server_peer_id);

    let acceptor = fx.server_cfg(ALPN_NEXAR_TCP).build_tcp_acceptor().unwrap();
    let connector = fx.client_cfg(ALPN_NEXAR_TCP).build_tcp_connector().unwrap();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv_task = tokio::spawn(async move {
        timeout(TEST_TIMEOUT, async move {
            let (tcp1, _) = listener.accept().await.unwrap();
            let mut s1 = acceptor.accept(tcp1).await.unwrap();
            tcp_echo(&mut s1, 6).await;
            tcp_echo(&mut s1, 6).await;
            let (tcp2, _) = listener.accept().await.unwrap();
            let mut s2 = acceptor.accept(tcp2).await.unwrap();
            tcp_echo(&mut s2, 2).await;
        })
        .await
        .unwrap()
    });

    let tcp1 = TcpStream::connect(addr).await.unwrap();
    let mut c1 = connector.connect(server_name(), tcp1).await.unwrap();
    c1.write_all(b"before").await.unwrap();
    let mut r1 = [0u8; 6];
    c1.read_exact(&mut r1).await.unwrap();
    assert_eq!(&r1, b"before");

    let new_gen = fx
        .server_id
        .rotate_pkcs8(
            vec![rotated.cert.der().to_vec()],
            rotated.key_pkcs8_der.as_ref().unwrap(),
        )
        .unwrap();
    assert_eq!(new_gen, 2);
    assert_eq!(fx.server_id.generation(), 2);

    c1.write_all(b"after!").await.unwrap();
    c1.read_exact(&mut r1).await.unwrap();
    assert_eq!(&r1, b"after!");

    let tcp2 = TcpStream::connect(addr).await.unwrap();
    let mut c2 = connector.connect(server_name(), tcp2).await.unwrap();
    let c2_claims = extract_peer_claims_rustls(
        c2.get_ref().1,
        &fx.client_verifier,
        &fx.client_revocation,
        server_purpose(),
        fx.now,
    )
    .unwrap();
    assert_eq!(c2_claims.peer_id, rotated_peer_id);
    c2.write_all(b"ok").await.unwrap();
    let mut r2 = [0u8; 2];
    c2.read_exact(&mut r2).await.unwrap();
    assert_eq!(&r2, b"ok");
    srv_task.await.unwrap();

    let rotated2 = issue_leaf(&fx.ca, SERVER_DNS, None, fx.now);
    let rotated2_peer_id = PeerId::from_spki_sha256(rotated2.cert.spki_sha256());
    let (srv_ep, cli_ep, srv_addr) = spawn_quic_endpoints(
        &fx.server_cfg(ALPN_NEXAR_QUIC),
        &fx.client_cfg(ALPN_NEXAR_QUIC),
    );
    let srv_quic = tokio::spawn(async move {
        timeout(TEST_TIMEOUT, async move {
            let conn1 = srv_ep.accept().await.unwrap().await.unwrap();
            quic_accept_echo(&conn1).await;
            quic_accept_echo(&conn1).await;
            let conn2 = srv_ep.accept().await.unwrap().await.unwrap();
            quic_accept_echo(&conn2).await;
            conn2.closed().await;
        })
        .await
        .unwrap()
    });

    let q1 = cli_ep.connect(srv_addr, SERVER_DNS).unwrap().await.unwrap();
    quic_bi_echo(&q1, b"q-pre").await;
    assert_eq!(
        fx.server_id
            .rotate_pkcs8(
                vec![rotated2.cert.der().to_vec()],
                rotated2.key_pkcs8_der.as_ref().unwrap(),
            )
            .unwrap(),
        3
    );
    quic_bi_echo(&q1, b"q-post").await;

    let q2 = cli_ep.connect(srv_addr, SERVER_DNS).unwrap().await.unwrap();
    let q2_claims = extract_peer_claims_quinn(
        &q2,
        &fx.client_verifier,
        &fx.client_revocation,
        server_purpose(),
        fx.now,
    )
    .unwrap();
    assert_eq!(q2_claims.peer_id, rotated2_peer_id);
    quic_bi_echo(&q2, b"q-new").await;
    q1.close(0u32.into(), b"done");
    q2.close(0u32.into(), b"done");
    cli_ep.wait_idle().await;
    srv_quic.await.unwrap();
}

#[tokio::test]
async fn policy_bound_resolver_rejects_disallowed_rotated_cert() {
    let fx = TestFixture::new();
    let ed_only = CryptoPolicy::from_profile(PqProfile::HybridPreferred)
        .sign_algs([SignatureAlg::Ed25519])
        .build()
        .unwrap();
    let limits = ResourceLimits::default();
    let resolver = PolicyBoundResolver::new(fx.server_id.provider(), ed_only.clone(), limits);
    assert!(
        fx.server_id
            .validate_against_policy(&ed_only, &limits)
            .is_ok()
    );

    let acceptor = fx
        .server_cfg(ALPN_NEXAR_TCP)
        .with_policy(ed_only.clone())
        .build_tcp_acceptor()
        .unwrap();
    let connector = fx.client_cfg(ALPN_NEXAR_TCP).build_tcp_connector().unwrap();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();

    let p256_leaf = issue_leaf_alg(&fx.ca, SERVER_DNS, None, fx.now, KeyAlgorithm::EcdsaP256);
    fx.server_id
        .rotate_pkcs8(
            vec![p256_leaf.cert.der().to_vec()],
            p256_leaf.key_pkcs8_der.as_ref().unwrap(),
        )
        .unwrap();
    assert!(
        fx.server_id
            .validate_against_policy(&ed_only, &limits)
            .is_err()
    );
    assert!(
        ResolvesClientCert::resolve(
            &resolver,
            &[],
            &[
                SignatureScheme::ECDSA_NISTP256_SHA256,
                SignatureScheme::ED25519
            ],
        )
        .is_none()
    );

    let srv_task = tokio::spawn(async move {
        timeout(TEST_TIMEOUT, async move {
            let (tcp, _) = listener.accept().await.unwrap();
            acceptor.accept(tcp).await.is_err()
        })
        .await
        .unwrap()
    });
    let tcp = TcpStream::connect(addr).await.unwrap();
    let cli_res = timeout(TEST_TIMEOUT, connector.connect(server_name(), tcp))
        .await
        .unwrap();
    assert!(cli_res.is_err());
    assert!(srv_task.await.unwrap());
}
