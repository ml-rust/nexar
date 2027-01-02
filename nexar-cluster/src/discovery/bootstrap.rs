//! Isolated bootstrap trust modes, constant-time HMAC auth, and ephemeral cluster CA.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

use cyphr_core::{EntropySource, OsCsprng, ResourceLimits, SecretBytes};
use cyphr_identity::{PeerIdentityVerifier, SpkiPin, TrustPolicy};
use cyphr_keys::{KeyAlgorithm, PublicKeyMaterial};
use cyphr_pki::{ClusterCa, LeafCertRequest, ParsedCertificate, TrustAnchor};
use cyphr_primitives::mac::HmacSha256;
use nexar_core::{NexarError, Result};
use nexar_transport::{RevocationHub, TlsConfig, TlsIdentity, current_unix_secs};

use crate::discovery::seed_codec::encode_key_alg;

/// Length in bytes of the random anti-replay challenge nonce.
pub const CLUSTER_NONCE_LEN: usize = 32;

/// Length in bytes of the HMAC-SHA-256 bootstrap authentication tag.
pub const BOOTSTRAP_HMAC_TAG_LEN: usize = 32;

const HMAC_DOMAIN_PREFIX: &[u8] = b"nexar-cluster-bootstrap-v1\0";
const COMMIT_HMAC_DOMAIN_PREFIX: &[u8] = b"nexar-cluster-commit-v1\0";

/// Trust mode used to bootstrap peer identities before data-plane mTLS 1.3 formation.
///
/// Kept strictly isolated inside `nexar-cluster`; lower transport and session layers
/// accept only verified [`TlsConfig`] objects.
pub enum BootstrapTrust {
    /// Trust peers chained to an explicit DER-encoded CA certificate under `trust_policy`.
    ExplicitCa {
        /// DER-encoded root CA certificate.
        ca_cert_der: Vec<u8>,
        /// Explicit peer verification policy paired with the CA.
        trust_policy: TrustPolicy,
    },
    /// Trust peers presenting a leaf certificate matching one of `pins` under `trust_policy`.
    PinnedSpki {
        /// Allowed SHA-256 SPKI pins (must be non-empty).
        pins: Vec<SpkiPin>,
        /// Explicit peer verification policy enforcing `pins`.
        trust_policy: TrustPolicy,
    },
    /// Authenticate joining peers with a shared secret token and mutual HMAC challenge-response,
    /// issuing short-lived leaf certificates from an ephemeral [`ClusterCa`].
    InsecureBootstrapToken {
        /// Shared secret token redacted from debug output and zeroized on drop.
        token: SecretBytes,
        /// Common Name for the ephemeral cluster CA.
        ca_cn: String,
        /// Signing key algorithm for the ephemeral cluster CA.
        key_alg: KeyAlgorithm,
        /// Certificate validity duration in seconds.
        validity_secs: u64,
    },
}

impl fmt::Debug for BootstrapTrust {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ExplicitCa { ca_cert_der, .. } => f
                .debug_struct("ExplicitCa")
                .field("ca_cert_der_len", &ca_cert_der.len())
                .finish_non_exhaustive(),
            Self::PinnedSpki { pins, .. } => f
                .debug_struct("PinnedSpki")
                .field("pin_count", &pins.len())
                .finish_non_exhaustive(),
            Self::InsecureBootstrapToken {
                ca_cn,
                key_alg,
                validity_secs,
                ..
            } => f
                .debug_struct("InsecureBootstrapToken")
                .field("token", &"[REDACTED]")
                .field("ca_cn", ca_cn)
                .field("key_alg", key_alg)
                .field("validity_secs", validity_secs)
                .finish(),
        }
    }
}

impl BootstrapTrust {
    /// Builds a data-plane [`TlsConfig`] for [`Self::ExplicitCa`] or [`Self::PinnedSpki`].
    ///
    /// Rejects [`Self::InsecureBootstrapToken`] because token-based bootstrap requires
    /// ephemeral leaf issuance through seed discovery.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] on invalid CA/pin configuration or unsupported variant.
    pub fn build_tls_config(
        &self,
        identity: Arc<TlsIdentity>,
        revocation: Arc<RevocationHub>,
    ) -> Result<Arc<TlsConfig>> {
        match self {
            Self::ExplicitCa {
                ca_cert_der,
                trust_policy,
            } => build_tls_config_from_explicit_ca(ca_cert_der, trust_policy, identity, revocation),
            Self::PinnedSpki { pins, trust_policy } => {
                build_tls_config_from_pinned_spki(pins, trust_policy, identity, revocation)
            }
            Self::InsecureBootstrapToken { .. } => Err(NexarError::InvalidConfig(
                "InsecureBootstrapToken requires seed discovery to issue leaf certificates".into(),
            )),
        }
    }
}

/// Validates and builds a [`TlsConfig`] from an explicit DER CA certificate and policy.
///
/// # Errors
///
/// Returns [`NexarError::InvalidConfig`] if the CA DER is invalid, is not a CA certificate,
/// `trust_policy` does not carry CA anchors, or the CA is absent from `trust_policy`.
pub fn build_tls_config_from_explicit_ca(
    ca_cert_der: &[u8],
    trust_policy: &TrustPolicy,
    identity: Arc<TlsIdentity>,
    revocation: Arc<RevocationHub>,
) -> Result<Arc<TlsConfig>> {
    let limits = ResourceLimits::default();
    let parsed = ParsedCertificate::parse_der(ca_cert_der, &limits)
        .map_err(|err| NexarError::InvalidConfig(format!("invalid explicit CA DER: {err}")))?;
    let anchor = TrustAnchor::from_ca_cert(parsed)
        .map_err(|err| NexarError::InvalidConfig(format!("explicit CA rejected: {err}")))?;
    let anchors = policy_anchors(trust_policy).ok_or_else(|| {
        NexarError::InvalidConfig("ExplicitCa requires a trust_policy backed by CA anchors".into())
    })?;
    if !anchors.iter().any(|a| a.der() == anchor.der()) {
        return Err(NexarError::InvalidConfig(
            "explicit CA certificate is not present in trust_policy anchors".into(),
        ));
    }
    let verifier = Arc::new(
        PeerIdentityVerifier::new(trust_policy.clone(), limits)?
            .with_crl_store(revocation.crl_store()),
    );
    Ok(Arc::new(TlsConfig::new(identity, verifier, revocation)))
}

/// Validates and builds a [`TlsConfig`] from explicit SHA-256 SPKI pins and policy.
///
/// Enforces exact pin set equality between `pins` and `trust_policy` so no extra
/// untrusted pin can be silently admitted.
///
/// # Errors
///
/// Returns [`NexarError::InvalidConfig`] if `pins` is empty or differs from `trust_policy`.
pub fn build_tls_config_from_pinned_spki(
    pins: &[SpkiPin],
    trust_policy: &TrustPolicy,
    identity: Arc<TlsIdentity>,
    revocation: Arc<RevocationHub>,
) -> Result<Arc<TlsConfig>> {
    if pins.is_empty() {
        return Err(NexarError::InvalidConfig(
            "PinnedSpki requires at least one SPKI pin".into(),
        ));
    }
    let allowed = policy_pins(trust_policy).ok_or_else(|| {
        NexarError::InvalidConfig(
            "PinnedSpki requires a trust_policy that enforces SPKI pins".into(),
        )
    })?;
    let expected_set: BTreeSet<[u8; 32]> = pins.iter().map(|p| *p.as_bytes()).collect();
    let allowed_set: BTreeSet<[u8; 32]> = allowed.iter().map(|p| *p.as_bytes()).collect();
    if expected_set != allowed_set {
        return Err(NexarError::InvalidConfig(
            "PinnedSpki pin set must exactly match trust_policy allowed_pins".into(),
        ));
    }
    let verifier = Arc::new(
        PeerIdentityVerifier::new(trust_policy.clone(), ResourceLimits::default())?
            .with_crl_store(revocation.crl_store()),
    );
    Ok(Arc::new(TlsConfig::new(identity, verifier, revocation)))
}

/// Generates a fresh random 32-byte anti-replay nonce from [`OsCsprng`].
///
/// # Errors
///
/// Returns [`NexarError::Crypto`] if OS entropy is unavailable.
pub fn generate_cluster_nonce() -> Result<[u8; CLUSTER_NONCE_LEN]> {
    OsCsprng
        .random_array::<CLUSTER_NONCE_LEN>()
        .map_err(NexarError::from)
}

/// Rejects an empty bootstrap token with [`NexarError::AuthFailed`].
///
/// # Errors
///
/// Returns [`NexarError::AuthFailed`] when `token` is empty.
pub fn validate_bootstrap_token(token: &SecretBytes) -> Result<()> {
    if token.is_empty() {
        return Err(NexarError::AuthFailed(
            "bootstrap token must not be empty".into(),
        ));
    }
    Ok(())
}

/// Parameters bound into the worker-to-seed bootstrap HMAC transcript.
#[derive(Debug, Clone, Copy)]
pub struct BootstrapAuthInput<'a> {
    /// Logical cluster identifier.
    pub cluster_id: &'a str,
    /// Fresh random challenge nonce issued by the seed coordinator.
    pub cluster_nonce: &'a [u8; CLUSTER_NONCE_LEN],
    /// Fresh random nonce generated by the joining worker.
    pub worker_nonce: &'a [u8; CLUSTER_NONCE_LEN],
    /// DER-encoded cluster CA certificate presented in the seed challenge.
    pub ca_cert_der: &'a [u8],
    /// DER-encoded worker SPKI bound to the proof.
    pub worker_spki_der: &'a [u8],
    /// Optional preferred rank hint.
    pub rank_hint: Option<u32>,
    /// Advertised dial address string bound into the proof.
    pub advertise_addr: &'a str,
    /// Worker TLS server name bound into the proof.
    pub server_name: &'a str,
    /// Worker signing key algorithm bound into the proof.
    pub key_alg: KeyAlgorithm,
}

/// Parameters bound into the seed-to-worker `JoinCommit` HMAC transcript.
#[derive(Debug, Clone, Copy)]
pub struct CommitAuthInput<'a> {
    /// Logical cluster identifier.
    pub cluster_id: &'a str,
    /// Fresh random challenge nonce issued by the seed coordinator.
    pub cluster_nonce: &'a [u8; CLUSTER_NONCE_LEN],
    /// Fresh random nonce generated by the joining worker.
    pub worker_nonce: &'a [u8; CLUSTER_NONCE_LEN],
    /// Assigned contiguous rank.
    pub assigned_rank: u32,
    /// Total cluster world size.
    pub world_size: u32,
    /// DER-encoded cluster CA certificate.
    pub ca_cert_der: &'a [u8],
    /// DER-encoded issued worker leaf certificate.
    pub leaf_cert_der: &'a [u8],
    /// Canonical encoded peer descriptor list.
    pub encoded_peers: &'a [u8],
}

/// Computes the domain-separated HMAC-SHA-256 worker bootstrap challenge response.
///
/// # Errors
///
/// Returns [`NexarError::AuthFailed`] if `token` is empty or HMAC initialization fails.
pub fn compute_bootstrap_hmac(
    token: &SecretBytes,
    input: BootstrapAuthInput<'_>,
) -> Result<[u8; BOOTSTRAP_HMAC_TAG_LEN]> {
    validate_bootstrap_token(token)?;
    Ok(build_bootstrap_mac(token, input)?.finalize())
}

/// Verifies a worker bootstrap HMAC tag in constant time.
///
/// # Errors
///
/// Returns [`NexarError::AuthFailed`] on empty token, wrong tag length, or mismatch.
pub fn verify_bootstrap_hmac(
    token: &SecretBytes,
    input: BootstrapAuthInput<'_>,
    provided_tag: &[u8],
) -> Result<()> {
    validate_bootstrap_token(token)?;
    if provided_tag.len() != BOOTSTRAP_HMAC_TAG_LEN {
        return Err(NexarError::AuthFailed(
            "bootstrap authentication tag has invalid length".into(),
        ));
    }
    build_bootstrap_mac(token, input)?
        .verify(provided_tag)
        .map_err(|_| NexarError::AuthFailed("bootstrap token verification failed".into()))
}

/// Computes the domain-separated HMAC-SHA-256 tag authenticating a seed `JoinCommit`.
///
/// # Errors
///
/// Returns [`NexarError::AuthFailed`] if `token` is empty or HMAC initialization fails.
pub fn compute_commit_hmac(
    token: &SecretBytes,
    input: CommitAuthInput<'_>,
) -> Result<[u8; BOOTSTRAP_HMAC_TAG_LEN]> {
    validate_bootstrap_token(token)?;
    Ok(build_commit_mac(token, input)?.finalize())
}

/// Verifies a seed `JoinCommit` HMAC tag in constant time.
///
/// # Errors
///
/// Returns [`NexarError::AuthFailed`] on empty token, wrong tag length, or mismatch.
pub fn verify_commit_hmac(
    token: &SecretBytes,
    input: CommitAuthInput<'_>,
    provided_tag: &[u8],
) -> Result<()> {
    validate_bootstrap_token(token)?;
    if provided_tag.len() != BOOTSTRAP_HMAC_TAG_LEN {
        return Err(NexarError::AuthFailed(
            "bootstrap commit authentication tag has invalid length".into(),
        ));
    }
    build_commit_mac(token, input)?
        .verify(provided_tag)
        .map_err(|_| NexarError::AuthFailed("bootstrap commit authentication failed".into()))
}

fn build_bootstrap_mac(token: &SecretBytes, input: BootstrapAuthInput<'_>) -> Result<HmacSha256> {
    let mut mac = token.expose(HmacSha256::new)?;
    mac.update(HMAC_DOMAIN_PREFIX);
    feed_len_prefixed(&mut mac, input.cluster_id.as_bytes());
    mac.update(input.cluster_nonce);
    mac.update(input.worker_nonce);
    feed_len_prefixed(&mut mac, input.ca_cert_der);
    feed_len_prefixed(&mut mac, input.worker_spki_der);
    match input.rank_hint {
        Some(rank) => {
            mac.update(&[1u8]);
            mac.update(&rank.to_le_bytes());
        }
        None => mac.update(&[0u8]),
    }
    feed_len_prefixed(&mut mac, input.advertise_addr.as_bytes());
    feed_len_prefixed(&mut mac, input.server_name.as_bytes());
    mac.update(&[encode_key_alg(input.key_alg)?]);
    Ok(mac)
}

fn build_commit_mac(token: &SecretBytes, input: CommitAuthInput<'_>) -> Result<HmacSha256> {
    let mut mac = token.expose(HmacSha256::new)?;
    mac.update(COMMIT_HMAC_DOMAIN_PREFIX);
    feed_len_prefixed(&mut mac, input.cluster_id.as_bytes());
    mac.update(input.cluster_nonce);
    mac.update(input.worker_nonce);
    mac.update(&input.assigned_rank.to_le_bytes());
    mac.update(&input.world_size.to_le_bytes());
    feed_len_prefixed(&mut mac, input.ca_cert_der);
    feed_len_prefixed(&mut mac, input.leaf_cert_der);
    feed_len_prefixed(&mut mac, input.encoded_peers);
    Ok(mac)
}

fn feed_len_prefixed(mac: &mut HmacSha256, bytes: &[u8]) {
    let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    mac.update(&len.to_le_bytes());
    mac.update(bytes);
}

/// Ephemeral cluster CA wrapper that never exposes its private signing key.
pub(crate) struct ClusterBootstrapCa {
    ca: ClusterCa,
    validity_secs: i64,
    ca_not_after: i64,
}

impl ClusterBootstrapCa {
    pub(crate) fn generate(ca_cn: &str, key_alg: KeyAlgorithm, validity_secs: u64) -> Result<Self> {
        if ca_cn.is_empty() {
            return Err(NexarError::InvalidConfig(
                "cluster CA common name must not be empty".into(),
            ));
        }
        if validity_secs == 0 {
            return Err(NexarError::InvalidConfig(
                "cluster CA validity_secs must be greater than zero".into(),
            ));
        }
        let validity = i64::try_from(validity_secs).map_err(|_| {
            NexarError::InvalidConfig("cluster CA validity_secs exceeds i64::MAX".into())
        })?;
        let now = current_unix_secs();
        let not_before = now.saturating_sub(60);
        let not_after = now.checked_add(validity).ok_or_else(|| {
            NexarError::InvalidConfig("cluster CA validity window overflows i64".into())
        })?;
        let ca = ClusterCa::generate(ca_cn, key_alg, not_before, not_after, &OsCsprng)?;
        Ok(Self {
            ca,
            validity_secs: validity,
            ca_not_after: not_after,
        })
    }

    pub(crate) fn ca_cert_der(&self) -> Vec<u8> {
        self.ca.ca_cert().der().to_vec()
    }

    pub(crate) fn issue_worker_cert_for_spki(
        &self,
        common_name: &str,
        dns_san: &str,
        ip_san: Option<&str>,
        key_alg: KeyAlgorithm,
        spki_der: &[u8],
    ) -> Result<Vec<u8>> {
        let public_key = PublicKeyMaterial::from_spki_der(key_alg, spki_der)?;
        let now = current_unix_secs();
        let not_before = now.saturating_sub(60);
        let raw_not_after = now.checked_add(self.validity_secs).ok_or_else(|| {
            NexarError::InvalidConfig("leaf certificate validity window overflows i64".into())
        })?;
        let not_after = raw_not_after.min(self.ca_not_after);
        if not_before >= not_after {
            return Err(NexarError::InvalidConfig(
                "ephemeral cluster CA validity window has expired".into(),
            ));
        }
        let mut req = LeafCertRequest::new(common_name, not_before, not_after)
            .with_server_auth(true)
            .with_client_auth(true);
        if !dns_san.is_empty() {
            req = req.with_dns_san(dns_san);
        }
        if let Some(ip) = ip_san
            && !ip.is_empty()
        {
            req = req.with_ip_san(ip);
        }
        let cert = self.ca.issue_for_public_key(&req, &public_key, &OsCsprng)?;
        Ok(cert.der().to_vec())
    }
}

/// Clones a [`SecretBytes`] buffer without implementing `Clone` on the outer trust type.
pub(crate) fn clone_secret_bytes(secret: &SecretBytes) -> SecretBytes {
    secret.expose(SecretBytes::from_slice)
}

fn policy_anchors(policy: &TrustPolicy) -> Option<&[TrustAnchor]> {
    match policy {
        TrustPolicy::WebPki { anchors, .. }
        | TrustPolicy::PrivateCa { anchors }
        | TrustPolicy::PrivateCaAndSpiffe { anchors, .. }
        | TrustPolicy::PrivateCaAndSpkiPin { anchors, .. }
        | TrustPolicy::PrivateCaSpiffeAndSpki { anchors, .. } => Some(anchors.as_slice()),
        TrustPolicy::ExplicitPinnedSpki { .. } => None,
    }
}

fn policy_pins(policy: &TrustPolicy) -> Option<&[SpkiPin]> {
    match policy {
        TrustPolicy::ExplicitPinnedSpki { allowed_pins }
        | TrustPolicy::PrivateCaAndSpkiPin { allowed_pins, .. }
        | TrustPolicy::PrivateCaSpiffeAndSpki { allowed_pins, .. } => Some(allowed_pins.as_slice()),
        TrustPolicy::WebPki { .. }
        | TrustPolicy::PrivateCa { .. }
        | TrustPolicy::PrivateCaAndSpiffe { .. } => None,
    }
}

#[cfg(test)]
#[path = "bootstrap_tests.rs"]
mod tests;
