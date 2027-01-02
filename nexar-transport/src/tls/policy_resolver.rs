//! Policy-enforcing TLS certificate resolver and signing-key adapter.

use std::fmt;
use std::sync::Arc;

use cyphr_core::{CryptoPolicy, CyphrError, ResourceLimits, SignatureAlg};
use cyphr_keys::{KeyAlgorithm, PublicKeyMaterial};
use cyphr_pki::ParsedCertificate;
use cyphr_tls::IdentityProvider;
use nexar_core::{NexarError, Result};
use rustls::client::ResolvesClientCert;
use rustls::server::{ClientHello, ResolvesServerCert};
use rustls::sign::{CertifiedKey, Signer, SigningKey};
use rustls::{SignatureAlgorithm, SignatureScheme};

const RSA_ENCRYPTION_OID: &[u8] = &[0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x01];

/// Certificate resolver that enforces a [`CryptoPolicy`] and [`ResourceLimits`] on every resolve.
///
/// If a hot-reloaded certificate chain fails parsing, exceeds `limits`, or uses a key algorithm
/// disallowed by `policy`, resolution returns `None` so TLS refuses to present it.
pub struct PolicyBoundResolver {
    inner: Arc<IdentityProvider>,
    policy: CryptoPolicy,
    limits: ResourceLimits,
}

impl fmt::Debug for PolicyBoundResolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PolicyBoundResolver")
            .field("inner", &self.inner)
            .field("policy_profile", &self.policy.profile())
            .finish()
    }
}

impl PolicyBoundResolver {
    /// Creates a [`PolicyBoundResolver`] wrapping `inner` with runtime `policy` and `limits`.
    #[must_use]
    pub const fn new(
        inner: Arc<IdentityProvider>,
        policy: CryptoPolicy,
        limits: ResourceLimits,
    ) -> Self {
        Self {
            inner,
            policy,
            limits,
        }
    }

    fn resolve_checked(&self, ck: Arc<CertifiedKey>) -> Option<Arc<CertifiedKey>> {
        if let Err(err) = validate_certified_key(&ck, &self.policy, &self.limits) {
            tracing::warn!(
                error = %err,
                "refusing to present TLS certificate that violates policy or limits"
            );
            return None;
        }
        let mut wrapped = CertifiedKey::new(
            ck.cert.clone(),
            Arc::new(PolicySigningKey {
                inner: Arc::clone(&ck.key),
                policy: self.policy.clone(),
            }),
        );
        wrapped.ocsp = ck.ocsp.clone();
        Some(Arc::new(wrapped))
    }
}

impl ResolvesServerCert for PolicyBoundResolver {
    fn resolve(&self, client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        ResolvesServerCert::resolve(&*self.inner, client_hello)
            .and_then(|ck| self.resolve_checked(ck))
    }
}

impl ResolvesClientCert for PolicyBoundResolver {
    fn resolve(
        &self,
        root_hint_subjects: &[&[u8]],
        sigschemes: &[SignatureScheme],
    ) -> Option<Arc<CertifiedKey>> {
        ResolvesClientCert::resolve(&*self.inner, root_hint_subjects, sigschemes)
            .and_then(|ck| self.resolve_checked(ck))
    }

    fn has_certs(&self) -> bool {
        self.inner.has_certs()
    }

    fn only_raw_public_keys(&self) -> bool {
        ResolvesClientCert::only_raw_public_keys(&*self.inner)
    }
}

/// Validates a [`CertifiedKey`] chain and leaf public-key algorithm against `policy` and `limits`.
///
/// # Errors
/// Returns [`NexarError::Tls`] if the chain is empty or malformed, or [`NexarError::Crypto`] if
/// limits, signing algorithm policy, or RSA modulus bounds fail.
pub(crate) fn validate_certified_key(
    ck: &CertifiedKey,
    policy: &CryptoPolicy,
    limits: &ResourceLimits,
) -> Result<()> {
    let leaf = ck
        .cert
        .first()
        .ok_or_else(|| NexarError::Tls("identity certificate chain is empty".into()))?;
    limits.check_cert_chain_depth(ck.cert.len())?;
    let parsed = ParsedCertificate::parse_der(leaf.as_ref(), limits)?;
    match ck.key.algorithm() {
        SignatureAlgorithm::ED25519 => policy.check_sign(SignatureAlg::Ed25519)?,
        SignatureAlgorithm::ECDSA => {
            if PublicKeyMaterial::from_spki_der(KeyAlgorithm::EcdsaP256, parsed.spki_der()).is_ok()
            {
                policy.check_sign(SignatureAlg::EcdsaP256Sha256)?;
            } else if PublicKeyMaterial::from_spki_der(KeyAlgorithm::EcdsaP384, parsed.spki_der())
                .is_ok()
            {
                policy.check_sign(SignatureAlg::EcdsaP384Sha384)?;
            } else {
                return Err(NexarError::from(CyphrError::PolicyViolation {
                    rule: "sign",
                    detail: "unsupported ECDSA curve in identity certificate".into(),
                }));
            }
        }
        SignatureAlgorithm::RSA => {
            let rsa_allowed = [
                SignatureAlg::RsaPssSha256,
                SignatureAlg::RsaPssSha384,
                SignatureAlg::RsaPssSha512,
                SignatureAlg::RsaPkcs1Sha256,
                SignatureAlg::RsaPkcs1Sha384,
                SignatureAlg::RsaPkcs1Sha512,
            ]
            .iter()
            .any(|&alg| policy.check_sign(alg).is_ok());
            if !rsa_allowed {
                return Err(NexarError::from(CyphrError::PolicyViolation {
                    rule: "sign",
                    detail: "RSA signing algorithms are not allowed by policy".into(),
                }));
            }
            let bits = rsa_modulus_bits_from_spki(parsed.spki_der())?;
            policy.check_rsa_bits(bits)?;
        }
        other => {
            return Err(NexarError::from(CyphrError::PolicyViolation {
                rule: "sign",
                detail: format!(
                    "unsupported signature algorithm {other:?} in identity certificate"
                ),
            }));
        }
    }
    Ok(())
}

#[derive(Debug)]
struct PolicySigningKey {
    inner: Arc<dyn SigningKey>,
    policy: CryptoPolicy,
}

impl SigningKey for PolicySigningKey {
    fn choose_scheme(&self, offered: &[SignatureScheme]) -> Option<Box<dyn Signer>> {
        let filtered: Vec<SignatureScheme> = offered
            .iter()
            .copied()
            .filter(|&scheme| sign_scheme_allowed(&self.policy, scheme))
            .collect();
        if filtered.is_empty() {
            return None;
        }
        self.inner.choose_scheme(&filtered)
    }

    fn algorithm(&self) -> SignatureAlgorithm {
        self.inner.algorithm()
    }
}

const fn sign_scheme_sig_alg(scheme: SignatureScheme) -> Option<SignatureAlg> {
    match scheme {
        SignatureScheme::ED25519 => Some(SignatureAlg::Ed25519),
        SignatureScheme::ECDSA_NISTP256_SHA256 => Some(SignatureAlg::EcdsaP256Sha256),
        SignatureScheme::ECDSA_NISTP384_SHA384 => Some(SignatureAlg::EcdsaP384Sha384),
        SignatureScheme::RSA_PSS_SHA256 => Some(SignatureAlg::RsaPssSha256),
        SignatureScheme::RSA_PSS_SHA384 => Some(SignatureAlg::RsaPssSha384),
        SignatureScheme::RSA_PSS_SHA512 => Some(SignatureAlg::RsaPssSha512),
        SignatureScheme::RSA_PKCS1_SHA256 => Some(SignatureAlg::RsaPkcs1Sha256),
        SignatureScheme::RSA_PKCS1_SHA384 => Some(SignatureAlg::RsaPkcs1Sha384),
        SignatureScheme::RSA_PKCS1_SHA512 => Some(SignatureAlg::RsaPkcs1Sha512),
        _ => None,
    }
}

fn sign_scheme_allowed(policy: &CryptoPolicy, scheme: SignatureScheme) -> bool {
    sign_scheme_sig_alg(scheme).is_some_and(|alg| policy.check_sign(alg).is_ok())
}

fn rsa_modulus_bits_from_spki(spki_der: &[u8]) -> Result<u32> {
    let (spki_body, _) = read_der_tlv(spki_der, 0x30)?;
    let (alg_id_body, after_alg) = read_der_tlv(spki_body, 0x30)?;
    let (oid, _) = read_der_tlv(alg_id_body, 0x06)?;
    if oid != RSA_ENCRYPTION_OID {
        return Err(NexarError::Tls("expected rsaEncryption OID in SPKI".into()));
    }
    let (bit_string, _) = read_der_tlv(after_alg, 0x03)?;
    let (unused_bits, key_der) = bit_string
        .split_first()
        .ok_or_else(|| NexarError::Tls("empty SPKI BIT STRING".into()))?;
    if *unused_bits != 0 {
        return Err(NexarError::Tls("nonzero unused bits in SPKI".into()));
    }
    let (rsa_body, _) = read_der_tlv(key_der, 0x30)?;
    let (mut modulus, _) = read_der_tlv(rsa_body, 0x02)?;
    while modulus.first() == Some(&0) {
        modulus = modulus.get(1..).unwrap_or(&[]);
    }
    let first = modulus
        .first()
        .ok_or_else(|| NexarError::Tls("empty RSA modulus".into()))?;
    let total_bits = modulus
        .len()
        .checked_mul(8)
        .and_then(|bits| bits.checked_sub(usize::try_from(first.leading_zeros()).ok()?))
        .ok_or_else(|| NexarError::Tls("RSA modulus bit length overflow".into()))?;
    u32::try_from(total_bits)
        .map_err(|_| NexarError::Tls("RSA modulus bit length exceeds u32".into()))
}

fn read_der_tlv(input: &[u8], expected_tag: u8) -> Result<(&[u8], &[u8])> {
    let (tag, rest) = input
        .split_first()
        .ok_or_else(|| NexarError::Tls("truncated DER element".into()))?;
    if *tag != expected_tag {
        return Err(NexarError::Tls(format!(
            "unexpected DER tag 0x{tag:02x}, expected 0x{expected_tag:02x}"
        )));
    }
    let (len_byte, rest) = rest
        .split_first()
        .ok_or_else(|| NexarError::Tls("truncated DER length".into()))?;
    let (len, content) = if *len_byte < 0x80 {
        (usize::from(*len_byte), rest)
    } else {
        let count = usize::from(*len_byte & 0x7f);
        if count == 0 || count > 4 {
            return Err(NexarError::Tls("unsupported DER length encoding".into()));
        }
        let len_bytes = rest
            .get(..count)
            .ok_or_else(|| NexarError::Tls("truncated DER long length".into()))?;
        let after = rest
            .get(count..)
            .ok_or_else(|| NexarError::Tls("truncated DER content".into()))?;
        let mut len: usize = 0;
        for byte in len_bytes {
            len = len
                .checked_shl(8)
                .and_then(|shifted| shifted.checked_add(usize::from(*byte)))
                .ok_or_else(|| NexarError::Tls("DER length overflow".into()))?;
        }
        (len, after)
    };
    let body = content
        .get(..len)
        .ok_or_else(|| NexarError::Tls("truncated DER value".into()))?;
    let tail = content
        .get(len..)
        .ok_or_else(|| NexarError::Tls("truncated DER tail".into()))?;
    Ok((body, tail))
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    use cyphr_core::{OsCsprng, PqProfile};
    use cyphr_pki::{ClusterCa, LeafCertRequest};

    use super::*;

    #[test]
    fn resolver_rejects_disallowed_algorithm_after_rotation() {
        let now = 1_760_000_000i64;
        let ca = ClusterCa::generate(
            "pol-ca",
            KeyAlgorithm::Ed25519,
            now - 60,
            now + 3600,
            &OsCsprng,
        )
        .unwrap();
        let req = LeafCertRequest::new("svc.local", now - 60, now + 3600)
            .with_dns_san("svc.local")
            .with_client_auth(true);
        let ed_leaf = ca
            .issue_leaf(&req, KeyAlgorithm::Ed25519, &OsCsprng)
            .unwrap();
        let p256_leaf = ca
            .issue_leaf(&req, KeyAlgorithm::EcdsaP256, &OsCsprng)
            .unwrap();

        let id = Arc::new(
            IdentityProvider::from_pkcs8(
                vec![ed_leaf.cert.der().to_vec()],
                ed_leaf.key_pkcs8_der.as_ref().unwrap(),
            )
            .unwrap(),
        );
        let ed_only = CryptoPolicy::from_profile(PqProfile::HybridPreferred)
            .sign_algs([SignatureAlg::Ed25519])
            .build()
            .unwrap();
        let resolver =
            PolicyBoundResolver::new(Arc::clone(&id), ed_only, ResourceLimits::default());

        assert!(ResolvesClientCert::resolve(&resolver, &[], &[SignatureScheme::ED25519]).is_some());

        let rotated_ck = cyphr_tls::certified_key_from_pkcs8(
            vec![p256_leaf.cert.der().to_vec()],
            p256_leaf.key_pkcs8_der.as_ref().unwrap(),
        )
        .unwrap();
        id.reload(rotated_ck);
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
    }

    #[test]
    fn rsa_spki_bit_reader_parses_2048_bit_modulus() {
        let mut modulus = vec![0x00u8];
        modulus.resize(257, 0x01);
        modulus[1] = 0x80;
        let mut rsa_seq = vec![0x02, 0x82, 0x01, 0x01];
        rsa_seq.extend_from_slice(&modulus);
        rsa_seq.extend_from_slice(&[0x02, 0x03, 0x01, 0x00, 0x01]);
        let mut rsa_tlv = vec![0x30, 0x82];
        rsa_tlv.extend_from_slice(&(rsa_seq.len() as u16).to_be_bytes());
        rsa_tlv.extend_from_slice(&rsa_seq);

        let mut bs = vec![0x00u8];
        bs.extend_from_slice(&rsa_tlv);
        let mut bs_tlv = vec![0x03, 0x82];
        bs_tlv.extend_from_slice(&(bs.len() as u16).to_be_bytes());
        bs_tlv.extend_from_slice(&bs);

        let alg_id = [
            0x30, 0x0d, 0x06, 0x09, 0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x01, 0x05,
            0x00,
        ];
        let mut spki_body = Vec::from(alg_id);
        spki_body.extend_from_slice(&bs_tlv);
        let mut spki = vec![0x30, 0x82];
        spki.extend_from_slice(&(spki_body.len() as u16).to_be_bytes());
        spki.extend_from_slice(&spki_body);

        assert_eq!(rsa_modulus_bits_from_spki(&spki).unwrap(), 2048);
    }
}
