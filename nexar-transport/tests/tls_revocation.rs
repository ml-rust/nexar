//! Integration tests for live `PeerId` revocation, CRL revocation (TCP + QUIC),
//! and malformed DER fail-closed behavior in `Revoking*CertVerifier`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::net::Ipv4Addr;
use std::sync::Arc;
use std::time::Duration;

use cyphr_core::ResourceLimits;
use cyphr_pki::CrlFreshnessPolicy;
use cyphr_tls::{CyphrClientCertVerifier, CyphrServerCertVerifier};
use nexar_core::{
    BindAddr, Connection, DialTarget, NexarError, PeerAddr, Priority, Transport, TransportProfile,
};
use nexar_transport::{
    ALPN_NEXAR_QUIC, ALPN_NEXAR_TCP, QuicTransport, RevocationNotice, RevokingClientCertVerifier,
    RevokingServerCertVerifier,
};
use rustls::client::danger::ServerCertVerifier;
use rustls::server::danger::ClientCertVerifier;
use rustls_pki_types::{CertificateDer, UnixTime};
use tokio::io::AsyncReadExt;
use tokio::net::{TcpListener, TcpStream};
use tokio::time::timeout;

use common::{
    SERVER_DNS, TEST_TIMEOUT, TestFixture, assert_quic_rejected, server_name, spawn_quic_endpoints,
};

#[tokio::test]
async fn live_peer_id_revocation_rejects_tcp_and_quic_handshakes() {
    let fx = TestFixture::new();
    let mut rx = fx.server_revocation.subscribe();
    let acceptor = fx.server_cfg(ALPN_NEXAR_TCP).build_tcp_acceptor().unwrap();
    let connector = fx.client_cfg(ALPN_NEXAR_TCP).build_tcp_connector().unwrap();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (srv_ep, cli_ep, srv_addr) = spawn_quic_endpoints(
        &fx.server_cfg(ALPN_NEXAR_QUIC),
        &fx.client_cfg(ALPN_NEXAR_QUIC),
    );

    fx.server_revocation.revoke_peer(fx.client_peer_id);
    assert_eq!(
        rx.try_recv().unwrap(),
        RevocationNotice::PeerRevoked(fx.client_peer_id)
    );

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
    if let Ok(mut stream) = cli_tcp {
        let mut byte = [0u8; 1];
        assert!(stream.read(&mut byte).await.is_err());
    }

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
async fn live_crl_revocation_emits_notice_and_rejects_tcp_handshake() {
    let fx = TestFixture::new();
    let mut rx = fx.server_revocation.subscribe();
    let acceptor = fx.server_cfg(ALPN_NEXAR_TCP).build_tcp_acceptor().unwrap();
    let connector = fx.client_cfg(ALPN_NEXAR_TCP).build_tcp_connector().unwrap();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();

    let crl_der = fx
        .ca
        .issue_crl_der(
            1,
            &[(fx.client_serial.clone(), fx.now - 10)],
            fx.now - 60,
            fx.now + 300,
        )
        .unwrap();
    let event = fx
        .server_revocation
        .ingest_crl_der(
            &crl_der,
            &fx.ca.trust_anchor(),
            fx.now,
            CrlFreshnessPolicy::Strict,
            &ResourceLimits::default(),
        )
        .unwrap();
    assert_eq!(rx.try_recv().unwrap(), RevocationNotice::CrlUpdated(event));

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
    if let Ok(mut stream) = cli_tcp {
        let mut byte = [0u8; 1];
        assert!(stream.read(&mut byte).await.is_err());
    }
}

#[tokio::test]
async fn live_crl_revocation_rejects_quic_handshake() {
    let fx = TestFixture::new();
    let mut rx = fx.server_revocation.subscribe();
    let (srv_ep, cli_ep, srv_addr) = spawn_quic_endpoints(
        &fx.server_cfg(ALPN_NEXAR_QUIC),
        &fx.client_cfg(ALPN_NEXAR_QUIC),
    );

    let crl_der = fx
        .ca
        .issue_crl_der(
            1,
            &[(fx.client_serial.clone(), fx.now - 10)],
            fx.now - 60,
            fx.now + 300,
        )
        .unwrap();
    let event = fx
        .server_revocation
        .ingest_crl_der(
            &crl_der,
            &fx.ca.trust_anchor(),
            fx.now,
            CrlFreshnessPolicy::Strict,
            &ResourceLimits::default(),
        )
        .unwrap();
    assert_eq!(rx.try_recv().unwrap(), RevocationNotice::CrlUpdated(event));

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

#[test]
fn malformed_der_rejected_fail_closed_in_verifiers() {
    let fx = TestFixture::new();
    let unix = UnixTime::since_unix_epoch(Duration::from_secs(fx.now as u64));
    let garbage = CertificateDer::from(b"\x30\x82\xff\xffbad-der".as_slice());

    let cv = RevokingClientCertVerifier::new(
        CyphrClientCertVerifier::new(Arc::clone(&fx.server_verifier), Vec::new()),
        Arc::clone(&fx.server_revocation),
    );
    let sv = RevokingServerCertVerifier::new(
        CyphrServerCertVerifier::new(Arc::clone(&fx.client_verifier)),
        Arc::clone(&fx.client_revocation),
    );

    assert!(cv.verify_client_cert(&garbage, &[], unix).is_err());
    assert!(
        sv.verify_server_cert(&garbage, &[], &server_name(), &[], unix)
            .is_err()
    );
}

#[tokio::test]
async fn quic_transport_revoked_peer_maps_to_auth_failed() {
    let fx = TestFixture::new();
    let srv_tx = QuicTransport::new(fx.server_cfg(ALPN_NEXAR_QUIC));
    let cli_tx = QuicTransport::new(fx.client_cfg(ALPN_NEXAR_QUIC));

    let ep = srv_tx
        .bind(
            BindAddr::Socket((Ipv4Addr::LOCALHOST, 0).into()),
            TransportProfile::default(),
        )
        .await
        .unwrap();
    let PeerAddr::Socket(srv_addr) = ep.local_addr() else {
        panic!("expected socket addr");
    };

    fx.server_revocation.revoke_peer(fx.client_peer_id);

    let srv_task = tokio::spawn(async move {
        let _ = timeout(TEST_TIMEOUT, ep.accept()).await;
        ep.close();
    });

    let target = DialTarget::Socket {
        addr: srv_addr,
        server_name: SERVER_DNS.into(),
    };
    let err = match timeout(
        TEST_TIMEOUT,
        cli_tx.dial_quic(target, TransportProfile::default()),
    )
    .await
    .unwrap()
    {
        Err(err) => err,
        Ok(conn) => match timeout(TEST_TIMEOUT, conn.open_bi(Priority::CONTROL))
            .await
            .unwrap()
        {
            Err(err) => err,
            Ok(_) => timeout(TEST_TIMEOUT, conn.closed()).await.unwrap(),
        },
    };
    let _ = srv_task.await;

    assert!(
        matches!(err, NexarError::AuthFailed(_)),
        "expected AuthFailed for revoked QUIC peer, got {err:?}"
    );
    assert!(err.is_auth_error());
    assert!(!err.is_retryable());
}
