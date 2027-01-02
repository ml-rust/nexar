//! Rank-free relay envelope types and canonical immutable signing payloads.

use std::fmt;

use bytes::{BufMut, Bytes};
use cyphr_core::{EntropySource, OsCsprng};
use nexar_core::{NexarError, PeerId, Priority, Result};

use crate::relay::topic::{MAX_TOPIC_BYTES, Topic};

#[path = "envelope_wire.rs"]
mod wire;

/// Four-byte magic prefix identifying a relay envelope wire frame.
pub const RELAY_WIRE_MAGIC: [u8; 4] = *b"NXRL";

/// Current relay envelope format version.
pub const RELAY_WIRE_VERSION: u8 = 1;

/// Length in bytes of an [`EnvelopeId`].
pub const ENVELOPE_ID_LEN: usize = 16;

/// Length in bytes of an ephemeral X25519 public key in [`E2eeHeader`].
pub const E2EE_PUBLIC_KEY_LEN: usize = 32;

/// Length in bytes of an XChaCha20-Poly1305 nonce in [`E2eeHeader`].
pub const E2EE_NONCE_LEN: usize = 24;

/// Length in bytes of an Ed25519 origin signature.
pub const RELAY_SIGNATURE_LEN: usize = 64;

/// Maximum permitted payload bytes in a single [`RelayEnvelope`] (1 MiB).
pub const MAX_ENVELOPE_PAYLOAD_BYTES: usize = 1024 * 1024;

/// Maximum permitted number of hop [`PeerId`] entries in `visited_hops`.
pub const MAX_VISITED_HOPS: usize = 32;

/// Header flag indicating the envelope payload is end-to-end encrypted.
pub const FLAG_E2EE: u8 = 0x01;

/// Bitmask of all currently defined [`RelayHeader::flags`] bits.
pub const KNOWN_FLAGS_MASK: u8 = FLAG_E2EE;

/// Domain separation label prepended to every canonical envelope signing payload.
pub const RELAY_SIGN_DOMAIN: &[u8] = b"nexar-relay-env-v1";

/// Domain separation prefix for immutable routing AAD bytes.
const IMMUTABLE_AAD_PREFIX: &[u8] = b"NXRL-AAD\x01";

/// Maximum permitted wire-encoded byte size of a single [`RelayEnvelope`].
pub const MAX_ENVELOPE_WIRE_BYTES: usize = 4 // magic
    + 1 // wire version
    + 1 // header version
    + ENVELOPE_ID_LEN
    + 32 // origin
    + 1 + 2 + MAX_TOPIC_BYTES // target
    + 1 + 1 + 8 + 8 + 2 + 1 // ttl, max_hops, created, expires, priority, flags
    + 1 + MAX_VISITED_HOPS * 32 // visited_hops
    + 1 + E2EE_PUBLIC_KEY_LEN + E2EE_NONCE_LEN // e2ee
    + 4 + MAX_ENVELOPE_PAYLOAD_BYTES // payload
    + RELAY_SIGNATURE_LEN;

/// Unique 128-bit identifier for a [`RelayEnvelope`], used for deduplication and E2EE salt.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EnvelopeId([u8; ENVELOPE_ID_LEN]);

impl EnvelopeId {
    /// Constructs an [`EnvelopeId`] from raw bytes.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; ENVELOPE_ID_LEN]) -> Self {
        Self(bytes)
    }

    /// Generates a cryptographically random [`EnvelopeId`] using [`OsCsprng`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Crypto`] if OS entropy is unavailable.
    pub fn random() -> Result<Self> {
        Self::random_with(&OsCsprng)
    }

    /// Generates a random [`EnvelopeId`] from the caller-supplied [`EntropySource`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Crypto`] if entropy generation fails.
    pub fn random_with(rng: &impl EntropySource) -> Result<Self> {
        let bytes = rng.random_array::<ENVELOPE_ID_LEN>()?;
        Ok(Self(bytes))
    }

    /// Borrows the raw 16-byte identifier.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; ENVELOPE_ID_LEN] {
        &self.0
    }
}

impl fmt::Debug for EnvelopeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "EnvelopeId({self})")
    }
}

impl fmt::Display for EnvelopeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in &self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// Destination of a [`RelayEnvelope`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum RelayTarget {
    /// Unicast delivery to a specific authenticated peer.
    Peer(PeerId),
    /// Publish/subscribe delivery to all matching topic subscribers.
    Topic(Topic),
}

/// Cleartext cryptographic header attached when [`FLAG_E2EE`] is set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct E2eeHeader {
    /// Sender-generated ephemeral X25519 public key.
    pub ephemeral_pubkey: [u8; E2EE_PUBLIC_KEY_LEN],
    /// Random 192-bit XChaCha20-Poly1305 nonce.
    pub nonce: [u8; E2EE_NONCE_LEN],
}

/// Cleartext routing metadata carried by every [`RelayEnvelope`].
///
/// Relays route strictly on this header. Only `ttl` and `visited_hops` mutate during
/// forwarding; all remaining fields are authenticated by `origin_sig` and bound as
/// AEAD associated data when end-to-end encryption is enabled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelayHeader {
    /// Protocol version of this envelope header (must equal [`RELAY_WIRE_VERSION`]).
    pub version: u8,
    /// Unique identifier used for loop/duplicate suppression and E2EE HKDF salt.
    pub id: EnvelopeId,
    /// Cryptographic peer identifier of the originating sender.
    pub origin: PeerId,
    /// Unicast peer or hierarchical topic destination.
    pub target: RelayTarget,
    /// Remaining hop budget (mutable; excluded from signature and AAD).
    pub ttl: u8,
    /// Original hop limit set by the origin (immutable).
    pub max_hops: u8,
    /// Sender creation timestamp in UNIX epoch milliseconds.
    pub created_at_ms: u64,
    /// Expiration timestamp in UNIX epoch milliseconds; relays drop expired envelopes.
    pub expires_at_ms: u64,
    /// RFC 9218 scheduling priority for relay forwarding.
    pub priority: Priority,
    /// Bitmask of envelope flags (see [`FLAG_E2EE`]).
    pub flags: u8,
    /// Ordered list of relay [`PeerId`]s traversed so far (mutable; excluded from signature).
    pub visited_hops: Vec<PeerId>,
}

impl RelayHeader {
    /// Creates a new cleartext [`RelayHeader`] with a random [`EnvelopeId`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Crypto`] if OS entropy is unavailable.
    pub fn new(
        origin: PeerId,
        target: RelayTarget,
        max_hops: u8,
        created_at_ms: u64,
        expires_at_ms: u64,
        priority: Priority,
    ) -> Result<Self> {
        Ok(Self {
            version: RELAY_WIRE_VERSION,
            id: EnvelopeId::random()?,
            origin,
            target,
            ttl: max_hops,
            max_hops,
            created_at_ms,
            expires_at_ms,
            priority,
            flags: 0,
            visited_hops: Vec::new(),
        })
    }

    /// Checks header invariants without mutating state.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::DecodeFailed`] on unsupported version, unknown flags, or
    /// oversized `visited_hops`.
    pub fn validate(&self) -> Result<()> {
        if self.version != RELAY_WIRE_VERSION {
            return Err(NexarError::DecodeFailed(format!(
                "unsupported relay header version {}; expected {RELAY_WIRE_VERSION}",
                self.version
            )));
        }
        if (self.flags & !KNOWN_FLAGS_MASK) != 0 {
            return Err(NexarError::DecodeFailed(format!(
                "unknown relay header flag bits 0x{:02x}",
                self.flags & !KNOWN_FLAGS_MASK
            )));
        }
        if self.ttl > self.max_hops {
            return Err(NexarError::DecodeFailed(format!(
                "relay header ttl {} exceeds max_hops {}",
                self.ttl, self.max_hops
            )));
        }
        if self.visited_hops.len() > MAX_VISITED_HOPS {
            return Err(NexarError::DecodeFailed(format!(
                "visited_hops length {} exceeds max {MAX_VISITED_HOPS}",
                self.visited_hops.len()
            )));
        }
        if let RelayTarget::Topic(topic) = &self.target
            && topic.byte_len() > MAX_TOPIC_BYTES
        {
            return Err(NexarError::DecodeFailed(format!(
                "topic byte length {} exceeds max {MAX_TOPIC_BYTES}",
                topic.byte_len()
            )));
        }
        Ok(())
    }

    /// Encodes the canonical immutable subset of this header for AEAD AAD and signing.
    ///
    /// Excludes mutable `ttl` and `visited_hops` so relays can update forwarding metadata
    /// without invalidating origin authentication or E2EE tags.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError`] if header validation or length encoding fails.
    pub fn encode_immutable_aad(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut buf = Vec::with_capacity(128);
        buf.extend_from_slice(IMMUTABLE_AAD_PREFIX);
        encode_immutable_fields(self, &mut buf)?;
        Ok(buf)
    }
}

/// Complete relay envelope carrying cleartext routing metadata, optional E2EE header,
/// payload bytes (plaintext or ciphertext + tag), and an Ed25519 origin signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelayEnvelope {
    /// Cleartext routing header.
    pub header: RelayHeader,
    /// Optional E2EE ephemeral key and nonce; present if and only if [`FLAG_E2EE`] is set.
    pub e2ee: Option<E2eeHeader>,
    /// Payload bytes (reference-counted for zero-copy fan-out).
    pub payload: Bytes,
    /// Ed25519 signature produced by `header.origin` over [`Self::signing_payload`].
    pub origin_sig: [u8; RELAY_SIGNATURE_LEN],
}

impl RelayEnvelope {
    /// Constructs an unsigned cleartext [`RelayEnvelope`].
    #[must_use]
    pub fn new_unsigned(mut header: RelayHeader, payload: Bytes) -> Self {
        header.flags &= !FLAG_E2EE;
        Self {
            header,
            e2ee: None,
            payload,
            origin_sig: [0u8; RELAY_SIGNATURE_LEN],
        }
    }

    /// Returns `true` if the envelope payload is end-to-end encrypted.
    #[must_use]
    pub const fn is_e2ee(&self) -> bool {
        (self.header.flags & FLAG_E2EE) != 0
    }

    /// Validates structural bounds across header, E2EE header, and payload.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::DecodeFailed`] or [`NexarError::FrameTooLarge`] on violation.
    pub fn validate(&self) -> Result<()> {
        self.header.validate()?;
        if self.e2ee.is_some() != self.is_e2ee() {
            return Err(NexarError::DecodeFailed(
                "FLAG_E2EE bit does not match presence of E2eeHeader".into(),
            ));
        }
        if self.payload.len() > MAX_ENVELOPE_PAYLOAD_BYTES {
            return Err(NexarError::FrameTooLarge {
                len: self.payload.len() as u64,
                max: MAX_ENVELOPE_PAYLOAD_BYTES as u64,
            });
        }
        Ok(())
    }

    /// Builds the canonical immutable byte string authenticated by `origin_sig`.
    ///
    /// Excludes mutable `ttl` and `visited_hops` so relays can forward without breaking
    /// end-to-end authenticity.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError`] if validation or length encoding fails.
    pub fn signing_payload(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let payload_len = u32::try_from(self.payload.len()).map_err(|_| {
            NexarError::EncodeFailed("envelope payload length overflows u32".into())
        })?;
        let mut out = Vec::with_capacity(
            RELAY_SIGN_DOMAIN.len()
                + 128
                + E2EE_PUBLIC_KEY_LEN
                + E2EE_NONCE_LEN
                + self.payload.len(),
        );
        out.extend_from_slice(RELAY_SIGN_DOMAIN);
        out.extend_from_slice(IMMUTABLE_AAD_PREFIX);
        encode_immutable_fields(&self.header, &mut out)?;
        match &self.e2ee {
            None => out.put_u8(0),
            Some(e2ee) => {
                out.put_u8(1);
                out.extend_from_slice(&e2ee.ephemeral_pubkey);
                out.extend_from_slice(&e2ee.nonce);
            }
        }
        out.put_u32_le(payload_len);
        out.extend_from_slice(&self.payload);
        Ok(out)
    }

    /// Encodes this envelope into its canonical wire representation.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError`] if validation or length encoding fails.
    pub fn encode(&self) -> Result<Bytes> {
        wire::encode_envelope(self)
    }

    /// Decodes a canonical wire-encoded envelope with strict pre-allocation bounds checks.
    ///
    /// Rejects truncated input, oversized fields, unknown flags, mismatched E2EE flags,
    /// invalid topics, invalid priorities, and trailing bytes.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::DecodeFailed`] or [`NexarError::FrameTooLarge`] on failure.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        wire::decode_envelope(bytes)
    }
}

pub(super) fn encode_immutable_fields(header: &RelayHeader, out: &mut Vec<u8>) -> Result<()> {
    out.put_u8(header.version);
    out.extend_from_slice(header.id.as_bytes());
    out.extend_from_slice(header.origin.as_bytes());
    match &header.target {
        RelayTarget::Peer(peer) => {
            out.put_u8(0);
            out.extend_from_slice(peer.as_bytes());
        }
        RelayTarget::Topic(topic) => {
            let len = u16::try_from(topic.byte_len())
                .map_err(|_| NexarError::EncodeFailed("topic length overflows u16".into()))?;
            out.put_u8(1);
            out.put_u16_le(len);
            out.extend_from_slice(topic.as_str().as_bytes());
        }
    }
    out.put_u8(header.max_hops);
    out.put_u64_le(header.created_at_ms);
    out.put_u64_le(header.expires_at_ms);
    out.put_u8(header.priority.urgency());
    out.put_u8(u8::from(header.priority.incremental()));
    out.put_u8(header.flags);
    Ok(())
}
