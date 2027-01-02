//! Unit tests for bootstrap trust validation and mutual HMAC authentication.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use cyphr_keys::KeyProvider;

use super::*;

#[test]
fn bootstrap_hmac_roundtrip_and_binding_checks() {
    let token = SecretBytes::from_slice(b"cluster-secret-token-32-bytes!!!");
    let wrong = SecretBytes::from_slice(b"wrong-secret-token-32-bytes!!!!!");
    let empty = SecretBytes::from_slice(b"");
    let cn = generate_cluster_nonce().unwrap();
    let wn = generate_cluster_nonce().unwrap();
    assert_ne!(cn, wn);

    let input = BootstrapAuthInput {
        cluster_id: "c1",
        cluster_nonce: &cn,
        worker_nonce: &wn,
        ca_cert_der: b"ca-der",
        worker_spki_der: b"spki",
        rank_hint: Some(1),
        advertise_addr: "127.0.0.1:9000",
        server_name: "worker-0.local",
        key_alg: KeyAlgorithm::Ed25519,
    };
    let tag = compute_bootstrap_hmac(&token, input).unwrap();
    verify_bootstrap_hmac(&token, input, &tag).unwrap();

    assert!(matches!(
        verify_bootstrap_hmac(&wrong, input, &tag),
        Err(NexarError::AuthFailed(_))
    ));
    assert!(matches!(
        verify_bootstrap_hmac(&empty, input, &tag),
        Err(NexarError::AuthFailed(_))
    ));
    assert!(matches!(
        verify_bootstrap_hmac(&token, input, &tag[..16]),
        Err(NexarError::AuthFailed(_))
    ));
    assert!(matches!(
        verify_bootstrap_hmac(
            &token,
            BootstrapAuthInput {
                ca_cert_der: b"other-ca",
                ..input
            },
            &tag
        ),
        Err(NexarError::AuthFailed(_))
    ));
    assert!(matches!(
        verify_bootstrap_hmac(
            &token,
            BootstrapAuthInput {
                worker_spki_der: b"other-spki",
                ..input
            },
            &tag
        ),
        Err(NexarError::AuthFailed(_))
    ));
    assert!(matches!(
        verify_bootstrap_hmac(
            &token,
            BootstrapAuthInput {
                cluster_id: "c2",
                ..input
            },
            &tag
        ),
        Err(NexarError::AuthFailed(_))
    ));
    assert!(matches!(
        verify_bootstrap_hmac(
            &token,
            BootstrapAuthInput {
                rank_hint: Some(2),
                ..input
            },
            &tag
        ),
        Err(NexarError::AuthFailed(_))
    ));
    let cn2 = generate_cluster_nonce().unwrap();
    assert!(matches!(
        verify_bootstrap_hmac(
            &token,
            BootstrapAuthInput {
                cluster_nonce: &cn2,
                ..input
            },
            &tag
        ),
        Err(NexarError::AuthFailed(_))
    ));
    assert!(matches!(
        verify_bootstrap_hmac(
            &token,
            BootstrapAuthInput {
                advertise_addr: "127.0.0.1:9999",
                ..input
            },
            &tag
        ),
        Err(NexarError::AuthFailed(_))
    ));
    assert!(matches!(
        verify_bootstrap_hmac(
            &token,
            BootstrapAuthInput {
                server_name: "evil.local",
                ..input
            },
            &tag
        ),
        Err(NexarError::AuthFailed(_))
    ));
    assert!(matches!(
        verify_bootstrap_hmac(
            &token,
            BootstrapAuthInput {
                key_alg: KeyAlgorithm::EcdsaP256,
                ..input
            },
            &tag
        ),
        Err(NexarError::AuthFailed(_))
    ));
}

#[test]
fn commit_hmac_rejects_tampered_ca_or_peers() {
    let token = SecretBytes::from_slice(b"cluster-secret-token-32-bytes!!!");
    let cn = generate_cluster_nonce().unwrap();
    let wn = generate_cluster_nonce().unwrap();
    let input = CommitAuthInput {
        cluster_id: "c1",
        cluster_nonce: &cn,
        worker_nonce: &wn,
        assigned_rank: 0,
        world_size: 4,
        ca_cert_der: b"ca-der",
        leaf_cert_der: b"leaf-der",
        encoded_peers: b"peers-v1",
    };
    let mac = compute_commit_hmac(&token, input).unwrap();
    verify_commit_hmac(&token, input, &mac).unwrap();

    assert!(matches!(
        verify_commit_hmac(
            &token,
            CommitAuthInput {
                ca_cert_der: b"evil-ca",
                ..input
            },
            &mac
        ),
        Err(NexarError::AuthFailed(_))
    ));
    assert!(matches!(
        verify_commit_hmac(
            &token,
            CommitAuthInput {
                encoded_peers: b"peers-evil",
                ..input
            },
            &mac
        ),
        Err(NexarError::AuthFailed(_))
    ));
    assert!(matches!(
        verify_commit_hmac(
            &token,
            CommitAuthInput {
                assigned_rank: 1,
                ..input
            },
            &mac
        ),
        Err(NexarError::AuthFailed(_))
    ));
    assert!(matches!(
        verify_commit_hmac(&token, input, &mac[..8]),
        Err(NexarError::AuthFailed(_))
    ));
}

#[test]
fn explicit_ca_and_pinned_spki_fail_closed() {
    let ca = ClusterBootstrapCa::generate("boot-ca", KeyAlgorithm::Ed25519, 3600).unwrap();
    let mut provider = cyphr_keys::SoftwareKeyProvider::new();
    let kid = cyphr_keys::KeyId::new("w1").unwrap();
    provider
        .generate_key(
            kid.clone(),
            KeyAlgorithm::Ed25519,
            cyphr_keys::KeyCapabilities::new([
                cyphr_keys::KeyUsage::Sign,
                cyphr_keys::KeyUsage::Verify,
            ])
            .with_exportable(true),
        )
        .unwrap();
    let pkcs8 = provider.export_pkcs8_der(&kid).unwrap();
    let spki_der = cyphr_keys::KeyProvider::signer(&provider, &kid)
        .unwrap()
        .public_key()
        .unwrap()
        .to_spki_der()
        .unwrap();
    let leaf_der = ca
        .issue_worker_cert_for_spki(
            "worker-0",
            "worker-0.local",
            None,
            KeyAlgorithm::Ed25519,
            &spki_der,
        )
        .unwrap();
    let parsed = ParsedCertificate::parse_der(&leaf_der, &ResourceLimits::default()).unwrap();
    assert!(!parsed.is_ca());
    assert!(parsed.not_after_unix() <= ca.ca_not_after);
    assert_eq!(parsed.dns_sans(), &["worker-0.local".to_string()]);

    let id = Arc::new(TlsIdentity::from_pkcs8(vec![leaf_der], &pkcs8).unwrap());
    let rev = Arc::new(RevocationHub::empty());
    let pin1 = SpkiPin::from_sha256(parsed.spki_sha256());
    let pin2 = SpkiPin::from_sha256([0xEE; 32]);
    let pin_only_policy = TrustPolicy::ExplicitPinnedSpki {
        allowed_pins: vec![pin1, pin2],
    };

    // ExplicitCa must reject a policy without CA anchors.
    assert!(matches!(
        build_tls_config_from_explicit_ca(
            &ca.ca_cert_der(),
            &pin_only_policy,
            Arc::clone(&id),
            Arc::clone(&rev),
        ),
        Err(NexarError::InvalidConfig(_))
    ));

    // PinnedSpki must reject extra untrusted pins in trust_policy.
    assert!(matches!(
        build_tls_config_from_pinned_spki(&[pin1], &pin_only_policy, id, rev),
        Err(NexarError::InvalidConfig(_))
    ));
}

#[test]
fn debug_redacts_bootstrap_token() {
    let trust = BootstrapTrust::InsecureBootstrapToken {
        token: SecretBytes::from_slice(b"super-secret-value"),
        ca_cn: "ephemeral-ca".into(),
        key_alg: KeyAlgorithm::Ed25519,
        validity_secs: 3600,
    };
    let dbg = format!("{trust:?}");
    assert!(dbg.contains("REDACTED"));
    assert!(!dbg.contains("super-secret-value"));
}
