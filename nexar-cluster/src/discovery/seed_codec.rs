//! Binary payload codec for seed bootstrap wire messages.

use std::net::SocketAddr;
use std::path::PathBuf;

use cyphr_identity::PeerId;
use cyphr_keys::KeyAlgorithm;
use nexar_core::{DialTarget, NexarError, Result};

use crate::discovery::seed_wire::{SeedMessage, WirePeer};
use crate::rank::Rank;

const KIND_CHALLENGE: u8 = 1;
const KIND_JOIN_REQUEST: u8 = 2;
const KIND_JOIN_COMMIT: u8 = 3;
const KIND_JOIN_REJECT: u8 = 4;
const MIN_ENCODED_PEER_BYTES: usize = 42;

/// Serializes `peers` into canonical bytes used both on the wire and in `commit_mac`.
pub(crate) fn encode_wire_peers(peers: &[WirePeer]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let count = u32::try_from(peers.len())
        .map_err(|_| NexarError::EncodeFailed("too many peers in JoinCommit".into()))?;
    out.extend_from_slice(&count.to_le_bytes());
    for peer in peers {
        out.extend_from_slice(&peer.rank.get().to_le_bytes());
        out.extend_from_slice(peer.peer_id.as_bytes());
        put_dial_target(&mut out, &peer.addr)?;
        put_opt_str(&mut out, peer.server_name.as_deref())?;
    }
    Ok(out)
}

pub(crate) fn encode_message(msg: &SeedMessage) -> Result<(u8, Vec<u8>)> {
    let mut out = Vec::new();
    let kind = match msg {
        SeedMessage::Challenge {
            cluster_id,
            cluster_nonce,
            expected_world_size,
            ca_cert_der,
        } => {
            put_str(&mut out, cluster_id)?;
            out.extend_from_slice(cluster_nonce);
            out.extend_from_slice(&expected_world_size.to_le_bytes());
            put_bytes(&mut out, ca_cert_der)?;
            KIND_CHALLENGE
        }
        SeedMessage::JoinRequest {
            cluster_id,
            worker_nonce,
            rank_hint,
            advertise_addr,
            server_name,
            key_alg,
            spki_der,
            auth_tag,
        } => {
            put_str(&mut out, cluster_id)?;
            out.extend_from_slice(worker_nonce);
            match rank_hint {
                Some(rank) => {
                    out.push(1);
                    out.extend_from_slice(&rank.to_le_bytes());
                }
                None => out.push(0),
            }
            put_str(&mut out, advertise_addr)?;
            put_str(&mut out, server_name)?;
            out.push(encode_key_alg(*key_alg)?);
            put_bytes(&mut out, spki_der)?;
            put_bytes(&mut out, auth_tag)?;
            KIND_JOIN_REQUEST
        }
        SeedMessage::JoinCommit {
            assigned_rank,
            world_size,
            leaf_cert_der,
            ca_cert_der,
            peers,
            commit_mac,
        } => {
            out.extend_from_slice(&assigned_rank.get().to_le_bytes());
            out.extend_from_slice(&world_size.to_le_bytes());
            put_bytes(&mut out, leaf_cert_der)?;
            put_bytes(&mut out, ca_cert_der)?;
            out.extend_from_slice(&encode_wire_peers(peers)?);
            out.extend_from_slice(commit_mac);
            KIND_JOIN_COMMIT
        }
        SeedMessage::JoinReject { reason } => {
            put_str(&mut out, reason)?;
            KIND_JOIN_REJECT
        }
    };
    Ok((kind, out))
}

pub(crate) fn decode_message(kind: u8, payload: &[u8]) -> Result<SeedMessage> {
    let mut cur = payload;
    let msg = match kind {
        KIND_CHALLENGE => SeedMessage::Challenge {
            cluster_id: take_str(&mut cur)?,
            cluster_nonce: take_array::<32>(&mut cur)?,
            expected_world_size: take_u32(&mut cur)?,
            ca_cert_der: take_bytes(&mut cur)?,
        },
        KIND_JOIN_REQUEST => {
            let cluster_id = take_str(&mut cur)?;
            let worker_nonce = take_array::<32>(&mut cur)?;
            let rank_hint = match take_u8(&mut cur)? {
                0 => None,
                1 => Some(take_u32(&mut cur)?),
                _ => {
                    return Err(NexarError::DecodeFailed(
                        "invalid rank_hint tag in JoinRequest".into(),
                    ));
                }
            };
            SeedMessage::JoinRequest {
                cluster_id,
                worker_nonce,
                rank_hint,
                advertise_addr: take_str(&mut cur)?,
                server_name: take_str(&mut cur)?,
                key_alg: decode_key_alg(take_u8(&mut cur)?)?,
                spki_der: take_bytes(&mut cur)?,
                auth_tag: take_bytes(&mut cur)?,
            }
        }
        KIND_JOIN_COMMIT => {
            let assigned_rank = Rank(take_u32(&mut cur)?);
            let world_size = take_u32(&mut cur)?;
            let leaf_cert_der = take_bytes(&mut cur)?;
            let ca_cert_der = take_bytes(&mut cur)?;
            let peer_count = usize::try_from(take_u32(&mut cur)?)
                .map_err(|_| NexarError::DecodeFailed("peer count overflow".into()))?;
            let max_peers_in_buf = cur.len() / MIN_ENCODED_PEER_BYTES;
            if peer_count > max_peers_in_buf {
                return Err(NexarError::DecodeFailed(
                    "peer count exceeds remaining frame bytes".into(),
                ));
            }
            let mut peers = Vec::with_capacity(peer_count);
            for _ in 0..peer_count {
                peers.push(WirePeer {
                    rank: Rank(take_u32(&mut cur)?),
                    peer_id: PeerId::from_spki_sha256(take_array::<32>(&mut cur)?),
                    addr: take_dial_target(&mut cur)?,
                    server_name: take_opt_str(&mut cur)?,
                });
            }
            let commit_mac = take_array::<32>(&mut cur)?;
            SeedMessage::JoinCommit {
                assigned_rank,
                world_size,
                leaf_cert_der,
                ca_cert_der,
                peers,
                commit_mac,
            }
        }
        KIND_JOIN_REJECT => SeedMessage::JoinReject {
            reason: take_str(&mut cur)?,
        },
        other => {
            return Err(NexarError::DecodeFailed(format!(
                "unknown bootstrap message kind {other}"
            )));
        }
    };
    if !cur.is_empty() {
        return Err(NexarError::DecodeFailed(format!(
            "bootstrap frame has {} trailing bytes",
            cur.len()
        )));
    }
    Ok(msg)
}

pub(crate) fn encode_key_alg(alg: KeyAlgorithm) -> Result<u8> {
    match alg {
        KeyAlgorithm::Ed25519 => Ok(1),
        KeyAlgorithm::EcdsaP256 => Ok(2),
        KeyAlgorithm::EcdsaP384 => Ok(3),
        other => Err(NexarError::InvalidConfig(format!(
            "unsupported cluster bootstrap key algorithm: {other}"
        ))),
    }
}

fn decode_key_alg(tag: u8) -> Result<KeyAlgorithm> {
    match tag {
        1 => Ok(KeyAlgorithm::Ed25519),
        2 => Ok(KeyAlgorithm::EcdsaP256),
        3 => Ok(KeyAlgorithm::EcdsaP384),
        other => Err(NexarError::DecodeFailed(format!(
            "unsupported bootstrap key algorithm tag {other}"
        ))),
    }
}

fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) -> Result<()> {
    let len = u32::try_from(bytes.len())
        .map_err(|_| NexarError::EncodeFailed("bootstrap field exceeds u32 length".into()))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
    Ok(())
}

fn put_str(out: &mut Vec<u8>, value: &str) -> Result<()> {
    put_bytes(out, value.as_bytes())
}

fn put_opt_str(out: &mut Vec<u8>, value: Option<&str>) -> Result<()> {
    match value {
        Some(s) => {
            out.push(1);
            put_str(out, s)
        }
        None => {
            out.push(0);
            Ok(())
        }
    }
}

fn put_dial_target(out: &mut Vec<u8>, target: &DialTarget) -> Result<()> {
    match target {
        DialTarget::Socket { addr, server_name } => {
            out.push(1);
            put_str(out, &addr.to_string())?;
            put_str(out, server_name)
        }
        DialTarget::Host { host, port } => {
            out.push(2);
            put_str(out, host)?;
            out.extend_from_slice(&port.to_le_bytes());
            Ok(())
        }
        DialTarget::Unix(path) => {
            out.push(3);
            put_str(out, &path.to_string_lossy())
        }
        DialTarget::Sim(name) => {
            out.push(4);
            put_str(out, name)
        }
    }
}

fn take_array<const N: usize>(cur: &mut &[u8]) -> Result<[u8; N]> {
    let (head, tail) = cur
        .split_at_checked(N)
        .ok_or_else(|| NexarError::DecodeFailed("truncated bootstrap frame".into()))?;
    *cur = tail;
    head.try_into()
        .map_err(|_| NexarError::DecodeFailed("invalid fixed-size bootstrap field".into()))
}

fn take_u8(cur: &mut &[u8]) -> Result<u8> {
    let [b] = take_array::<1>(cur)?;
    Ok(b)
}

fn take_u16(cur: &mut &[u8]) -> Result<u16> {
    Ok(u16::from_le_bytes(take_array::<2>(cur)?))
}

fn take_u32(cur: &mut &[u8]) -> Result<u32> {
    Ok(u32::from_le_bytes(take_array::<4>(cur)?))
}

fn take_bytes(cur: &mut &[u8]) -> Result<Vec<u8>> {
    let len = usize::try_from(take_u32(cur)?)
        .map_err(|_| NexarError::DecodeFailed("bootstrap field length overflow".into()))?;
    let (head, tail) = cur
        .split_at_checked(len)
        .ok_or_else(|| NexarError::DecodeFailed("truncated bootstrap bytes field".into()))?;
    *cur = tail;
    Ok(head.to_vec())
}

fn take_str(cur: &mut &[u8]) -> Result<String> {
    String::from_utf8(take_bytes(cur)?)
        .map_err(|_| NexarError::DecodeFailed("invalid UTF-8 in bootstrap string".into()))
}

fn take_opt_str(cur: &mut &[u8]) -> Result<Option<String>> {
    match take_u8(cur)? {
        0 => Ok(None),
        1 => Ok(Some(take_str(cur)?)),
        _ => Err(NexarError::DecodeFailed(
            "invalid optional string tag in bootstrap frame".into(),
        )),
    }
}

fn take_dial_target(cur: &mut &[u8]) -> Result<DialTarget> {
    match take_u8(cur)? {
        1 => {
            let addr_str = take_str(cur)?;
            let addr: SocketAddr = addr_str.parse().map_err(|_| {
                NexarError::DecodeFailed(format!("invalid socket addr '{addr_str}'"))
            })?;
            Ok(DialTarget::Socket {
                addr,
                server_name: take_str(cur)?,
            })
        }
        2 => Ok(DialTarget::Host {
            host: take_str(cur)?,
            port: take_u16(cur)?,
        }),
        3 => {
            let path = take_str(cur)?;
            if path.is_empty() {
                return Err(NexarError::DecodeFailed(
                    "empty unix target in bootstrap frame".into(),
                ));
            }
            Ok(DialTarget::Unix(PathBuf::from(path)))
        }
        4 => {
            let name = take_str(cur)?;
            if name.is_empty() {
                return Err(NexarError::DecodeFailed(
                    "empty sim target in bootstrap frame".into(),
                ));
            }
            Ok(DialTarget::Sim(name))
        }
        other => Err(NexarError::DecodeFailed(format!(
            "unknown dial target tag {other}"
        ))),
    }
}
