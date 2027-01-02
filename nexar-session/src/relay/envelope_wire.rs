//! Canonical wire encoder, strict bounds-checked decoder, and tests for [`RelayEnvelope`].

use bytes::{BufMut, Bytes};
use nexar_core::{NexarError, PeerId, Priority, Result};

use crate::relay::envelope::{
    E2EE_NONCE_LEN, E2EE_PUBLIC_KEY_LEN, E2eeHeader, ENVELOPE_ID_LEN, EnvelopeId, FLAG_E2EE,
    KNOWN_FLAGS_MASK, MAX_ENVELOPE_PAYLOAD_BYTES, MAX_VISITED_HOPS, RELAY_SIGNATURE_LEN,
    RELAY_WIRE_MAGIC, RELAY_WIRE_VERSION, RelayEnvelope, RelayHeader, RelayTarget,
    encode_immutable_fields,
};
use crate::relay::topic::{MAX_TOPIC_BYTES, Topic};

const TARGET_PEER: u8 = 0;
const TARGET_TOPIC: u8 = 1;

pub(super) fn encode_envelope(env: &RelayEnvelope) -> Result<Bytes> {
    env.validate()?;
    let hops_len = u8::try_from(env.header.visited_hops.len())
        .map_err(|_| NexarError::EncodeFailed("visited_hops length overflows u8".into()))?;
    let payload_len = u32::try_from(env.payload.len())
        .map_err(|_| NexarError::EncodeFailed("envelope payload length overflows u32".into()))?;

    let mut out = Vec::with_capacity(128 + env.header.visited_hops.len() * 32 + env.payload.len());
    out.extend_from_slice(&RELAY_WIRE_MAGIC);
    out.put_u8(RELAY_WIRE_VERSION);
    encode_immutable_fields(&env.header, &mut out)?;
    out.put_u8(env.header.ttl);
    out.put_u8(hops_len);
    for hop in &env.header.visited_hops {
        out.extend_from_slice(hop.as_bytes());
    }
    match &env.e2ee {
        None => out.put_u8(0),
        Some(e2ee) => {
            out.put_u8(1);
            out.extend_from_slice(&e2ee.ephemeral_pubkey);
            out.extend_from_slice(&e2ee.nonce);
        }
    }
    out.put_u32_le(payload_len);
    out.extend_from_slice(&env.payload);
    out.extend_from_slice(&env.origin_sig);
    Ok(Bytes::from(out))
}

pub(super) fn decode_envelope(bytes: &[u8]) -> Result<RelayEnvelope> {
    let mut cur = Cursor::new(bytes);

    let magic = cur.read_array::<4>("magic")?;
    if magic != RELAY_WIRE_MAGIC {
        return Err(NexarError::DecodeFailed(
            "invalid relay envelope magic bytes".into(),
        ));
    }
    let wire_version = cur.read_u8("wire_version")?;
    if wire_version != RELAY_WIRE_VERSION {
        return Err(NexarError::DecodeFailed(format!(
            "unsupported relay wire version {wire_version}; expected {RELAY_WIRE_VERSION}"
        )));
    }

    let version = cur.read_u8("header_version")?;
    if version != RELAY_WIRE_VERSION {
        return Err(NexarError::DecodeFailed(format!(
            "unsupported relay header version {version}; expected {RELAY_WIRE_VERSION}"
        )));
    }
    let id = EnvelopeId::from_bytes(cur.read_array::<ENVELOPE_ID_LEN>("id")?);
    let origin = PeerId::from_spki_sha256(cur.read_array::<32>("origin")?);
    let target = match cur.read_u8("target_kind")? {
        TARGET_PEER => RelayTarget::Peer(PeerId::from_spki_sha256(
            cur.read_array::<32>("target_peer")?,
        )),
        TARGET_TOPIC => {
            let topic_len = usize::from(cur.read_u16_le("topic_len")?);
            if topic_len > MAX_TOPIC_BYTES {
                return Err(NexarError::FrameTooLarge {
                    len: topic_len as u64,
                    max: MAX_TOPIC_BYTES as u64,
                });
            }
            let topic_bytes = cur.read_slice(topic_len, "topic")?;
            let topic_str = std::str::from_utf8(topic_bytes)
                .map_err(|_| NexarError::DecodeFailed("topic bytes are not valid UTF-8".into()))?;
            let topic = Topic::parse(topic_str)
                .map_err(|err| NexarError::DecodeFailed(format!("invalid topic: {err}")))?;
            RelayTarget::Topic(topic)
        }
        other => {
            return Err(NexarError::DecodeFailed(format!(
                "unknown relay target kind {other}"
            )));
        }
    };

    let max_hops = cur.read_u8("max_hops")?;
    let created_at_ms = cur.read_u64_le("created_at_ms")?;
    let expires_at_ms = cur.read_u64_le("expires_at_ms")?;
    let urgency = cur.read_u8("priority_urgency")?;
    let incremental = match cur.read_u8("priority_incremental")? {
        0 => false,
        1 => true,
        other => {
            return Err(NexarError::DecodeFailed(format!(
                "invalid priority incremental byte {other}"
            )));
        }
    };
    let priority = Priority::new(urgency, incremental)
        .map_err(|err| NexarError::DecodeFailed(format!("invalid priority: {err}")))?;
    let flags = cur.read_u8("flags")?;
    if (flags & !KNOWN_FLAGS_MASK) != 0 {
        return Err(NexarError::DecodeFailed(format!(
            "unknown relay header flag bits 0x{:02x}",
            flags & !KNOWN_FLAGS_MASK
        )));
    }

    let ttl = cur.read_u8("ttl")?;
    if ttl > max_hops {
        return Err(NexarError::DecodeFailed(format!(
            "relay envelope ttl {ttl} exceeds max_hops {max_hops}"
        )));
    }
    let hops_count = usize::from(cur.read_u8("visited_hops_count")?);
    if hops_count > MAX_VISITED_HOPS {
        return Err(NexarError::DecodeFailed(format!(
            "visited_hops count {hops_count} exceeds max {MAX_VISITED_HOPS}"
        )));
    }
    let hops_bytes_len = hops_count
        .checked_mul(32)
        .ok_or_else(|| NexarError::DecodeFailed("visited_hops byte length overflow".into()))?;
    if cur.remaining() < hops_bytes_len {
        return Err(NexarError::DecodeFailed(
            "truncated relay envelope visited_hops".into(),
        ));
    }
    let mut visited_hops = Vec::with_capacity(hops_count);
    for _ in 0..hops_count {
        visited_hops.push(PeerId::from_spki_sha256(cur.read_array::<32>("hop")?));
    }

    let e2ee = match cur.read_u8("has_e2ee")? {
        0 => None,
        1 => Some(E2eeHeader {
            ephemeral_pubkey: cur.read_array::<E2EE_PUBLIC_KEY_LEN>("ephemeral_pubkey")?,
            nonce: cur.read_array::<E2EE_NONCE_LEN>("e2ee_nonce")?,
        }),
        other => {
            return Err(NexarError::DecodeFailed(format!(
                "invalid has_e2ee byte {other}"
            )));
        }
    };
    if e2ee.is_some() != ((flags & FLAG_E2EE) != 0) {
        return Err(NexarError::DecodeFailed(
            "FLAG_E2EE bit does not match presence of E2eeHeader".into(),
        ));
    }

    let payload_len = usize::try_from(cur.read_u32_le("payload_len")?)
        .map_err(|_| NexarError::DecodeFailed("payload_len overflows usize".into()))?;
    if payload_len > MAX_ENVELOPE_PAYLOAD_BYTES {
        return Err(NexarError::FrameTooLarge {
            len: payload_len as u64,
            max: MAX_ENVELOPE_PAYLOAD_BYTES as u64,
        });
    }
    let payload_slice = cur.read_slice(payload_len, "payload")?;
    let payload = Bytes::copy_from_slice(payload_slice);
    let origin_sig = cur.read_array::<RELAY_SIGNATURE_LEN>("origin_sig")?;

    if cur.remaining() != 0 {
        return Err(NexarError::DecodeFailed(format!(
            "unexpected {} trailing bytes after relay envelope",
            cur.remaining()
        )));
    }

    Ok(RelayEnvelope {
        header: RelayHeader {
            version,
            id,
            origin,
            target,
            ttl,
            max_hops,
            created_at_ms,
            expires_at_ms,
            priority,
            flags,
            visited_hops,
        },
        e2ee,
        payload,
        origin_sig,
    })
}

struct Cursor<'a> {
    rest: &'a [u8],
}

impl<'a> Cursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { rest: bytes }
    }

    const fn remaining(&self) -> usize {
        self.rest.len()
    }

    fn read_slice(&mut self, len: usize, field: &str) -> Result<&'a [u8]> {
        let (head, tail) = self.rest.split_at_checked(len).ok_or_else(|| {
            NexarError::DecodeFailed(format!("truncated relay envelope reading {field}"))
        })?;
        self.rest = tail;
        Ok(head)
    }

    fn read_array<const N: usize>(&mut self, field: &str) -> Result<[u8; N]> {
        let slice = self.read_slice(N, field)?;
        slice.try_into().map_err(|_| {
            NexarError::DecodeFailed(format!("invalid length reading relay field {field}"))
        })
    }

    fn read_u8(&mut self, field: &str) -> Result<u8> {
        let [b] = self.read_array::<1>(field)?;
        Ok(b)
    }

    fn read_u16_le(&mut self, field: &str) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_array::<2>(field)?))
    }

    fn read_u32_le(&mut self, field: &str) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>(field)?))
    }

    fn read_u64_le(&mut self, field: &str) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>(field)?))
    }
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

    fn peer(byte: u8) -> PeerId {
        PeerId::from_spki_sha256([byte; 32])
    }

    #[test]
    fn roundtrip_topic_and_peer_envelopes() {
        let mut header = RelayHeader::new(
            peer(1),
            RelayTarget::Topic(Topic::parse("jobs/alpha/status").unwrap()),
            8,
            1000,
            5000,
            Priority::CONTROL,
        )
        .unwrap();
        header.visited_hops.push(peer(2));
        header.ttl = 7;

        let mut env = RelayEnvelope::new_unsigned(header, Bytes::from_static(b"hello relay"));
        env.origin_sig = [0x5A; RELAY_SIGNATURE_LEN];

        let encoded = env.encode().unwrap();
        let decoded = RelayEnvelope::decode(&encoded).unwrap();
        assert_eq!(decoded, env);

        let peer_hdr = RelayHeader::new(
            peer(3),
            RelayTarget::Peer(peer(4)),
            4,
            10,
            20,
            Priority::INTERACTIVE,
        )
        .unwrap();
        let peer_env = RelayEnvelope::new_unsigned(peer_hdr, Bytes::from_static(b"direct"));
        let decoded_peer = RelayEnvelope::decode(&peer_env.encode().unwrap()).unwrap();
        assert_eq!(decoded_peer, peer_env);
    }

    #[test]
    fn signing_payload_ignores_mutable_ttl_and_visited_hops() {
        let header = RelayHeader::new(
            peer(1),
            RelayTarget::Topic(Topic::parse("a/b").unwrap()),
            10,
            100,
            200,
            Priority::NORMAL,
        )
        .unwrap();
        let env_a = RelayEnvelope::new_unsigned(header.clone(), Bytes::from_static(b"payload"));
        let mut env_b = env_a.clone();
        env_b.header.ttl = 3;
        env_b.header.visited_hops = vec![peer(7), peer(8), peer(9)];
        assert_eq!(
            env_a.signing_payload().unwrap(),
            env_b.signing_payload().unwrap()
        );
        assert_eq!(
            env_a.header.encode_immutable_aad().unwrap(),
            env_b.header.encode_immutable_aad().unwrap()
        );

        // Changing immutable field changes signing payload.
        let mut env_c = env_a.clone();
        env_c.header.expires_at_ms = 201;
        assert_ne!(
            env_a.signing_payload().unwrap(),
            env_c.signing_payload().unwrap()
        );
    }

    #[test]
    fn decode_rejects_trailing_garbage_oversized_and_mismatched_flags() {
        let header = RelayHeader::new(
            peer(1),
            RelayTarget::Peer(peer(2)),
            4,
            1,
            2,
            Priority::NORMAL,
        )
        .unwrap();
        let env = RelayEnvelope::new_unsigned(header, Bytes::from_static(b"ok"));
        let mut raw = env.encode().unwrap().to_vec();
        raw.push(0xFF);
        assert!(RelayEnvelope::decode(&raw).is_err());

        // Truncated.
        let good = env.encode().unwrap();
        assert!(RelayEnvelope::decode(&good[..good.len() - 1]).is_err());

        // Bad magic.
        let mut bad_magic = good.to_vec();
        bad_magic[0] ^= 0x01;
        assert!(RelayEnvelope::decode(&bad_magic).is_err());

        // Mismatched FLAG_E2EE.
        let mut bad_env = env.clone();
        bad_env.header.flags = FLAG_E2EE;
        assert!(bad_env.encode().is_err());

        // Too many visited hops.
        let mut too_many = env.clone();
        too_many.header.visited_hops = (0..=MAX_VISITED_HOPS).map(|i| peer(i as u8)).collect();
        assert!(too_many.encode().is_err());

        // Relay raising ttl above max_hops must be rejected on both encode and decode.
        let mut bad_ttl = env;
        bad_ttl.header.ttl = bad_ttl.header.max_hops + 1;
        assert!(bad_ttl.encode().is_err());
        let mut raw_ttl = good.to_vec();
        // Offset of ttl: magic(4) + wire_v(1) + hdr_v(1) + id(16) + origin(32) + kind(1) + peer(32)
        //   + max_hops(1) + created(8) + expires(8) + urgency(1) + inc(1) + flags(1) = 107.
        raw_ttl[107] = 5;
        assert!(RelayEnvelope::decode(&raw_ttl).is_err());
    }
}
