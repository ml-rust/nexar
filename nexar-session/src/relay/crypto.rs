//! End-to-end authenticity and optional X25519/XChaCha20-Poly1305 envelope encryption.

use std::collections::HashMap;
use std::fmt;
use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use bytes::Bytes;
use cyphr_core::{EntropySource, OsCsprng, SecretBytes, SecureKey};
use cyphr_primitives::aead::{Nonce192, XChaCha20Poly1305};
use cyphr_primitives::ed25519::{Ed25519Signature, Ed25519SigningKey, Ed25519VerifyingKey};
use cyphr_primitives::kdf::HkdfSha256;
use cyphr_primitives::x25519::{X25519PublicKey, X25519SecretKey};
use nexar_core::{NexarError, PeerId, Result};

use crate::relay::envelope::{
    E2EE_NONCE_LEN, E2eeHeader, FLAG_E2EE, MAX_ENVELOPE_PAYLOAD_BYTES, RelayEnvelope, RelayHeader,
};

/// HKDF-SHA256 `info` label for deriving per-envelope XChaCha20-Poly1305 keys.
pub const RELAY_E2EE_INFO: &[u8] = b"nexar-relay-e2ee-v1";

/// Size in bytes of the Poly1305 authentication tag appended to E2EE ciphertexts.
const AEAD_TAG_LEN: usize = 16;

/// Maps an authenticated [`PeerId`] to its trusted Ed25519 verification key.
///
/// Origin identity is always bound through this resolver so envelopes can never
/// authenticate themselves with an untrusted embedded public key.
pub trait PeerKeyResolver: Send + Sync {
    /// Returns the trusted [`Ed25519VerifyingKey`] bound to `peer`, if known.
    fn resolve_verifying_key(&self, peer: &PeerId) -> Option<Ed25519VerifyingKey>;
}

/// Thread-safe in-memory [`PeerKeyResolver`] backed by a `RwLock<HashMap<PeerId, Ed25519VerifyingKey>>`.
#[derive(Debug, Default)]
pub struct MemoryKeyResolver {
    keys: RwLock<HashMap<PeerId, Ed25519VerifyingKey>>,
}

impl MemoryKeyResolver {
    /// Creates an empty [`MemoryKeyResolver`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces the trusted Ed25519 verifying key for `peer`.
    pub fn insert(&self, peer: PeerId, key: Ed25519VerifyingKey) {
        self.write_guard().insert(peer, key);
    }

    /// Removes the verifying key bound to `peer`, returning it if present.
    pub fn remove(&self, peer: &PeerId) -> Option<Ed25519VerifyingKey> {
        self.write_guard().remove(peer)
    }

    /// Returns `true` if `peer` has a registered verifying key.
    #[must_use]
    pub fn contains(&self, peer: &PeerId) -> bool {
        self.read_guard().contains_key(peer)
    }

    /// Returns the number of registered peer keys.
    #[must_use]
    pub fn len(&self) -> usize {
        self.read_guard().len()
    }

    /// Returns `true` if no peer keys are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.read_guard().is_empty()
    }

    fn read_guard(&self) -> RwLockReadGuard<'_, HashMap<PeerId, Ed25519VerifyingKey>> {
        self.keys.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write_guard(&self) -> RwLockWriteGuard<'_, HashMap<PeerId, Ed25519VerifyingKey>> {
        self.keys.write().unwrap_or_else(PoisonError::into_inner)
    }
}

impl PeerKeyResolver for MemoryKeyResolver {
    fn resolve_verifying_key(&self, peer: &PeerId) -> Option<Ed25519VerifyingKey> {
        self.read_guard().get(peer).copied()
    }
}

/// Cryptographic identity used to sign, verify, seal, and open relay envelopes.
pub struct RelayIdentity {
    peer_id: PeerId,
    signing_key: Ed25519SigningKey,
    encryption_key: Option<X25519SecretKey>,
}

impl fmt::Debug for RelayIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RelayIdentity")
            .field("peer_id", &self.peer_id)
            .field(
                "verifying_key",
                &self.signing_key.verifying_key().to_bytes(),
            )
            .field(
                "encryption_public_key",
                &self.encryption_public_key().map(|k| k.to_bytes()),
            )
            .finish()
    }
}

impl RelayIdentity {
    /// Creates a signing-only [`RelayIdentity`] for `peer_id`.
    #[must_use]
    pub const fn new(peer_id: PeerId, signing_key: Ed25519SigningKey) -> Self {
        Self {
            peer_id,
            signing_key,
            encryption_key: None,
        }
    }

    /// Creates a [`RelayIdentity`] with both Ed25519 signing and X25519 decryption keys.
    #[must_use]
    pub const fn with_encryption(
        peer_id: PeerId,
        signing_key: Ed25519SigningKey,
        encryption_key: X25519SecretKey,
    ) -> Self {
        Self {
            peer_id,
            signing_key,
            encryption_key: Some(encryption_key),
        }
    }

    /// Generates a fresh random [`RelayIdentity`] with both signing and encryption keys.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Crypto`] if OS entropy is unavailable.
    pub fn generate(peer_id: PeerId) -> Result<Self> {
        Self::generate_with(peer_id, &OsCsprng)
    }

    /// Generates a fresh [`RelayIdentity`] from `rng` with both signing and encryption keys.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Crypto`] if entropy generation fails.
    pub fn generate_with(peer_id: PeerId, rng: &impl EntropySource) -> Result<Self> {
        let signing_key = Ed25519SigningKey::generate(rng)?;
        let encryption_key = X25519SecretKey::generate(rng)?;
        Ok(Self::with_encryption(peer_id, signing_key, encryption_key))
    }

    /// Returns the authenticated [`PeerId`] bound to this identity.
    #[must_use]
    pub const fn peer_id(&self) -> PeerId {
        self.peer_id
    }

    /// Returns the public Ed25519 verifying key for this identity.
    #[must_use]
    pub const fn verifying_key(&self) -> Ed25519VerifyingKey {
        self.signing_key.verifying_key()
    }

    /// Returns the public X25519 key for receiving E2EE envelopes, if configured.
    #[must_use]
    pub fn encryption_public_key(&self) -> Option<X25519PublicKey> {
        self.encryption_key
            .as_ref()
            .map(X25519SecretKey::public_key)
    }
}

/// Signs `env` using `identity`'s Ed25519 key over the canonical immutable signing payload.
///
/// # Errors
///
/// Returns [`NexarError::IdentityMismatch`] if `env.header.origin != identity.peer_id()`,
/// or encoding errors if the envelope violates structural bounds.
pub fn sign_envelope(identity: &RelayIdentity, env: &mut RelayEnvelope) -> Result<()> {
    if env.header.origin != identity.peer_id {
        return Err(NexarError::IdentityMismatch(format!(
            "cannot sign envelope with origin {} using identity {}",
            env.header.origin, identity.peer_id
        )));
    }
    let bytes = env.signing_payload()?;
    env.origin_sig = identity.signing_key.sign(&bytes).to_bytes();
    Ok(())
}

/// Verifies `env`'s Ed25519 origin signature against the key bound to `env.header.origin`.
///
/// Rejects unknown origins, malformed envelopes, and non-canonical or invalid signatures.
///
/// # Errors
///
/// Returns [`NexarError::AuthFailed`] if the origin key is unknown or verification fails.
pub fn verify_envelope(env: &RelayEnvelope, resolver: &dyn PeerKeyResolver) -> Result<()> {
    let key = resolver
        .resolve_verifying_key(&env.header.origin)
        .ok_or_else(|| {
            NexarError::AuthFailed(format!(
                "unknown relay envelope origin {}",
                env.header.origin
            ))
        })?;
    let bytes = env.signing_payload()?;
    let sig = Ed25519Signature::from_bytes(env.origin_sig);
    key.verify(&bytes, &sig)
        .map_err(|_| NexarError::AuthFailed("invalid relay envelope origin signature".into()))
}

/// Encrypts `plaintext` for `recipient_x25519` and signs the resulting envelope (encrypt-then-sign).
///
/// Uses an ephemeral X25519 key, HKDF-SHA256 with salt `header.id` and info [`RELAY_E2EE_INFO`],
/// XChaCha20-Poly1305 with a random 192-bit nonce from [`OsCsprng`], and AAD equal to
/// [`RelayHeader::encode_immutable_aad`].
///
/// # Errors
///
/// Returns [`NexarError`] if identity mismatches, plaintext overflows max payload size,
/// the shared secret is non-contributory (all-zero), or entropy/encryption fails.
pub fn seal_e2ee_envelope(
    identity: &RelayIdentity,
    recipient_x25519: &X25519PublicKey,
    header: RelayHeader,
    plaintext: &[u8],
) -> Result<RelayEnvelope> {
    seal_e2ee_envelope_with_rng(identity, recipient_x25519, header, plaintext, &OsCsprng)
}

/// Variant of [`seal_e2ee_envelope`] accepting an explicit [`EntropySource`].
///
/// # Errors
///
/// Returns [`NexarError`] on identity mismatch, invalid key, oversized payload, or crypto failure.
pub fn seal_e2ee_envelope_with_rng(
    identity: &RelayIdentity,
    recipient_x25519: &X25519PublicKey,
    mut header: RelayHeader,
    plaintext: &[u8],
    rng: &impl EntropySource,
) -> Result<RelayEnvelope> {
    if header.origin != identity.peer_id {
        return Err(NexarError::IdentityMismatch(format!(
            "cannot seal envelope with origin {} using identity {}",
            header.origin, identity.peer_id
        )));
    }
    let max_ct = plaintext.len().saturating_add(AEAD_TAG_LEN);
    if max_ct > MAX_ENVELOPE_PAYLOAD_BYTES {
        return Err(NexarError::FrameTooLarge {
            len: max_ct as u64,
            max: MAX_ENVELOPE_PAYLOAD_BYTES as u64,
        });
    }

    let ephemeral = X25519SecretKey::generate(rng)?;
    let shared = ephemeral.diffie_hellman(recipient_x25519)?;
    let key = shared
        .expose(|ss| HkdfSha256::derive(Some(header.id.as_bytes()), ss, RELAY_E2EE_INFO, 32))?;
    let nonce_bytes = rng.random_array::<E2EE_NONCE_LEN>()?;
    let nonce = Nonce192::from_bytes(nonce_bytes);

    header.flags |= FLAG_E2EE;
    let aad = header.encode_immutable_aad()?;
    let ciphertext = with_cipher(&key, |cipher| cipher.seal(&nonce, &aad, plaintext))?;

    let mut env = RelayEnvelope {
        header,
        e2ee: Some(E2eeHeader {
            ephemeral_pubkey: ephemeral.public_key().to_bytes(),
            nonce: nonce_bytes,
        }),
        payload: Bytes::from(ciphertext),
        origin_sig: [0u8; 64],
    };
    sign_envelope(identity, &mut env)?;
    Ok(env)
}

/// Verifies `env`'s origin signature and decrypts its E2EE payload using `recipient`'s X25519 key.
///
/// # Errors
///
/// Returns [`NexarError::AuthFailed`] if signature verification or AEAD authentication fails,
/// [`NexarError::InvalidConfig`] if `recipient` lacks an X25519 key, or [`NexarError::DecodeFailed`]
/// if the envelope does not carry an E2EE payload.
pub fn open_e2ee_envelope(
    recipient: &RelayIdentity,
    env: &RelayEnvelope,
    resolver: &dyn PeerKeyResolver,
) -> Result<Bytes> {
    verify_envelope(env, resolver)?;
    let e2ee = env.e2ee.as_ref().ok_or_else(|| {
        NexarError::DecodeFailed("envelope is missing E2eeHeader for decryption".into())
    })?;
    if !env.is_e2ee() {
        return Err(NexarError::DecodeFailed(
            "envelope does not have FLAG_E2EE set".into(),
        ));
    }
    let secret = recipient.encryption_key.as_ref().ok_or_else(|| {
        NexarError::InvalidConfig("recipient identity lacks an X25519 encryption key".into())
    })?;

    let eph_pub = X25519PublicKey::from_bytes(e2ee.ephemeral_pubkey);
    let shared = secret.diffie_hellman(&eph_pub)?;
    let key = shared
        .expose(|ss| HkdfSha256::derive(Some(env.header.id.as_bytes()), ss, RELAY_E2EE_INFO, 32))?;
    let nonce = Nonce192::from_bytes(e2ee.nonce);
    let aad = env.header.encode_immutable_aad()?;
    let plaintext = with_cipher(&key, |cipher| cipher.open(&nonce, &aad, &env.payload))
        .map_err(|_| NexarError::AuthFailed("E2EE AEAD decryption/authentication failed".into()))?;
    Ok(Bytes::from(plaintext))
}

fn with_cipher<T>(
    key: &SecretBytes,
    f: impl FnOnce(&XChaCha20Poly1305) -> cyphr_core::Result<T>,
) -> Result<T> {
    let raw = key.expose(SecureKey::<32>::from_slice)?;
    let cipher = raw.expose(|k| XChaCha20Poly1305::new(*k));
    Ok(f(&cipher)?)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    use super::*;
    use crate::relay::envelope::RelayTarget;
    use crate::relay::topic::Topic;
    use nexar_core::Priority;

    fn peer(b: u8) -> PeerId {
        PeerId::from_spki_sha256([b; 32])
    }

    #[test]
    fn sign_verify_survives_hop_mutations_and_rejects_tamper() {
        let sender = RelayIdentity::generate(peer(1)).unwrap();
        let resolver = MemoryKeyResolver::new();
        resolver.insert(sender.peer_id(), sender.verifying_key());

        let header = RelayHeader::new(
            sender.peer_id(),
            RelayTarget::Topic(Topic::parse("jobs/update").unwrap()),
            8,
            1000,
            9000,
            Priority::CONTROL,
        )
        .unwrap();
        let mut env = RelayEnvelope::new_unsigned(header, Bytes::from_static(b"authentic"));
        sign_envelope(&sender, &mut env).unwrap();

        // Relay mutates ttl and visited_hops.
        env.header.ttl -= 1;
        env.header.visited_hops.push(peer(99));
        verify_envelope(&env, &resolver).unwrap();

        // Tampering payload fails.
        let mut bad_payload = env.clone();
        bad_payload.payload = Bytes::from_static(b"tampered!");
        assert!(verify_envelope(&bad_payload, &resolver).is_err());

        // Tampering topic fails.
        let mut bad_topic = env.clone();
        bad_topic.header.target = RelayTarget::Topic(Topic::parse("jobs/evil").unwrap());
        assert!(verify_envelope(&bad_topic, &resolver).is_err());

        // Impersonation (unknown origin) fails.
        let imposter = RelayIdentity::generate(peer(2)).unwrap();
        let mut fake = env;
        fake.header.origin = imposter.peer_id();
        assert!(verify_envelope(&fake, &resolver).is_err());
    }

    #[test]
    fn e2ee_roundtrip_wrong_recipient_and_zero_pubkey_rejected() {
        let sender = RelayIdentity::generate(peer(1)).unwrap();
        let bob = RelayIdentity::generate(peer(2)).unwrap();
        let eve = RelayIdentity::generate(peer(3)).unwrap();
        let resolver = MemoryKeyResolver::new();
        resolver.insert(sender.peer_id(), sender.verifying_key());

        let header = RelayHeader::new(
            sender.peer_id(),
            RelayTarget::Peer(bob.peer_id()),
            6,
            100,
            500,
            Priority::INTERACTIVE,
        )
        .unwrap();
        let secret_msg = b"confidential payload for bob";
        let env = seal_e2ee_envelope(
            &sender,
            &bob.encryption_public_key().unwrap(),
            header.clone(),
            secret_msg,
        )
        .unwrap();
        assert!(env.is_e2ee());
        assert_ne!(env.payload.as_ref(), secret_msg);

        // Relay mutates ttl and visited_hops; bob still verifies and decrypts.
        let mut relayed = env.clone();
        relayed.header.ttl -= 1;
        relayed.header.visited_hops.push(peer(42));
        verify_envelope(&relayed, &resolver).unwrap();
        let opened = open_e2ee_envelope(&bob, &relayed, &resolver).unwrap();
        assert_eq!(opened.as_ref(), secret_msg);

        // Eve cannot decrypt.
        assert!(open_e2ee_envelope(&eve, &relayed, &resolver).is_err());

        // All-zero recipient public key is rejected.
        let zero_pk = X25519PublicKey::from_bytes([0u8; 32]);
        assert!(seal_e2ee_envelope(&sender, &zero_pk, header, secret_msg).is_err());
    }
}
