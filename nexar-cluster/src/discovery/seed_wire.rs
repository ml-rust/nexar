//! Length-checked wire framing and injectable channel trait for seed bootstrap.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use cyphr_keys::KeyAlgorithm;
use nexar_core::{DialTarget, NexarError, PeerAddr, PeerId, Result};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::discovery::provider::PeerDescriptor;
use crate::discovery::seed_codec::{decode_message, encode_message};
use crate::rank::Rank;

/// Magic prefix for seed bootstrap wire frames.
pub const BOOTSTRAP_WIRE_MAGIC: [u8; 4] = *b"NXBS";

/// Current wire version for seed bootstrap frames.
pub const BOOTSTRAP_WIRE_VERSION: u8 = 1;

/// Maximum permitted seed bootstrap frame payload length in bytes.
pub const MAX_BOOTSTRAP_FRAME_BYTES: usize = 256 * 1024;

const HEADER_LEN: usize = 10;

/// Bidirectional byte stream used for seed discovery bootstrap exchanges.
pub trait BootstrapChannel: AsyncRead + AsyncWrite + Send + Unpin {}

impl<T: AsyncRead + AsyncWrite + Send + Unpin> BootstrapChannel for T {}

/// Peer descriptor serialized across the seed bootstrap channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WirePeer {
    pub(crate) rank: Rank,
    pub(crate) peer_id: PeerId,
    pub(crate) addr: DialTarget,
    pub(crate) server_name: Option<String>,
}

impl From<&PeerDescriptor> for WirePeer {
    fn from(peer: &PeerDescriptor) -> Self {
        Self {
            rank: peer.rank,
            peer_id: peer.peer_id,
            addr: peer.addr.clone(),
            server_name: peer.server_name.clone(),
        }
    }
}

impl From<WirePeer> for PeerDescriptor {
    fn from(peer: WirePeer) -> Self {
        Self {
            rank: peer.rank,
            peer_id: peer.peer_id,
            addr: peer.addr,
            server_name: peer.server_name,
        }
    }
}

/// Wire messages exchanged between [`crate::discovery::SeedServer`] and workers.
#[derive(Debug, Clone)]
pub(crate) enum SeedMessage {
    Challenge {
        cluster_id: String,
        cluster_nonce: [u8; 32],
        expected_world_size: u32,
        ca_cert_der: Vec<u8>,
    },
    JoinRequest {
        cluster_id: String,
        worker_nonce: [u8; 32],
        rank_hint: Option<u32>,
        advertise_addr: String,
        server_name: String,
        key_alg: KeyAlgorithm,
        spki_der: Vec<u8>,
        auth_tag: Vec<u8>,
    },
    JoinCommit {
        assigned_rank: Rank,
        world_size: u32,
        leaf_cert_der: Vec<u8>,
        ca_cert_der: Vec<u8>,
        peers: Vec<WirePeer>,
        commit_mac: [u8; 32],
    },
    JoinReject {
        reason: String,
    },
}

pub(crate) async fn write_seed_message<W: AsyncWrite + Unpin>(
    writer: &mut W,
    msg: &SeedMessage,
    timeout: Duration,
) -> Result<()> {
    let (kind, payload) = encode_message(msg)?;
    if payload.len() > MAX_BOOTSTRAP_FRAME_BYTES {
        return Err(NexarError::FrameTooLarge {
            len: u64::try_from(payload.len()).unwrap_or(u64::MAX),
            max: u64::try_from(MAX_BOOTSTRAP_FRAME_BYTES).unwrap_or(u64::MAX),
        });
    }
    let len_u32 = u32::try_from(payload.len()).map_err(|_| NexarError::FrameTooLarge {
        len: u64::try_from(payload.len()).unwrap_or(u64::MAX),
        max: u64::from(u32::MAX),
    })?;
    let mut header = [0u8; HEADER_LEN];
    if let Some(dst) = header.get_mut(0..4) {
        dst.copy_from_slice(&BOOTSTRAP_WIRE_MAGIC);
    }
    if let Some(slot) = header.get_mut(4) {
        *slot = BOOTSTRAP_WIRE_VERSION;
    }
    if let Some(slot) = header.get_mut(5) {
        *slot = kind;
    }
    if let Some(dst) = header.get_mut(6..10) {
        dst.copy_from_slice(&len_u32.to_le_bytes());
    }
    let fut = async {
        writer.write_all(&header).await?;
        writer.write_all(&payload).await?;
        writer.flush().await?;
        Ok::<(), std::io::Error>(())
    };
    tokio::time::timeout(timeout, fut)
        .await
        .map_err(|_| NexarError::Timeout {
            stage: "seed_bootstrap_write",
            timeout_ms: u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
        })?
        .map_err(NexarError::Io)
}

pub(crate) async fn read_seed_message<R: AsyncRead + Unpin>(
    reader: &mut R,
    timeout: Duration,
) -> Result<SeedMessage> {
    let fut = async {
        let mut header = [0u8; HEADER_LEN];
        reader.read_exact(&mut header).await?;
        let (magic, rest) = header
            .split_at_checked(4)
            .ok_or_else(|| NexarError::DecodeFailed("truncated bootstrap header".into()))?;
        if magic != BOOTSTRAP_WIRE_MAGIC {
            return Err(NexarError::DecodeFailed(
                "invalid bootstrap magic; expected NXBS".into(),
            ));
        }
        let (&version, rest) = rest
            .split_first()
            .ok_or_else(|| NexarError::DecodeFailed("missing bootstrap version".into()))?;
        if version != BOOTSTRAP_WIRE_VERSION {
            return Err(NexarError::DecodeFailed(format!(
                "unsupported bootstrap wire version {version}; expected {BOOTSTRAP_WIRE_VERSION}"
            )));
        }
        let (&kind, len_bytes) = rest
            .split_first()
            .ok_or_else(|| NexarError::DecodeFailed("missing bootstrap message kind".into()))?;
        let len_arr: [u8; 4] = len_bytes
            .try_into()
            .map_err(|_| NexarError::DecodeFailed("invalid bootstrap length field".into()))?;
        let payload_len = usize::try_from(u32::from_le_bytes(len_arr))
            .map_err(|_| NexarError::DecodeFailed("bootstrap payload length overflow".into()))?;
        if payload_len > MAX_BOOTSTRAP_FRAME_BYTES {
            return Err(NexarError::FrameTooLarge {
                len: u64::try_from(payload_len).unwrap_or(u64::MAX),
                max: u64::try_from(MAX_BOOTSTRAP_FRAME_BYTES).unwrap_or(u64::MAX),
            });
        }
        let mut payload = vec![0u8; payload_len];
        reader.read_exact(&mut payload).await?;
        decode_message(kind, &payload)
    };
    tokio::time::timeout(timeout, fut)
        .await
        .map_err(|_| NexarError::Timeout {
            stage: "seed_bootstrap_read",
            timeout_ms: u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
        })?
}

pub(crate) fn encode_peer_addr(addr: &PeerAddr) -> Result<String> {
    match addr {
        PeerAddr::Socket(sock) => Ok(sock.to_string()),
        PeerAddr::Unix(Some(path)) => Ok(format!("unix://{}", path.display())),
        PeerAddr::Unix(None) => Err(NexarError::InvalidConfig(
            "cannot advertise unnamed Unix socket address".into(),
        )),
        PeerAddr::Sim(name) => Ok(format!("sim://{name}")),
    }
}

pub(crate) fn parse_dial_target(advertise_addr: &str, server_name: &str) -> Result<DialTarget> {
    if let Some(sim) = advertise_addr.strip_prefix("sim://") {
        if sim.is_empty() {
            return Err(NexarError::InvalidConfig(
                "sim advertise address must not be empty".into(),
            ));
        }
        return Ok(DialTarget::Sim(sim.to_owned()));
    }
    if let Some(unix) = advertise_addr.strip_prefix("unix://") {
        if unix.is_empty() {
            return Err(NexarError::InvalidConfig(
                "unix advertise address must not be empty".into(),
            ));
        }
        return Ok(DialTarget::Unix(PathBuf::from(unix)));
    }
    let addr: SocketAddr = advertise_addr.parse().map_err(|err| {
        NexarError::InvalidConfig(format!(
            "invalid advertise socket address '{advertise_addr}': {err}"
        ))
    })?;
    Ok(DialTarget::Socket {
        addr,
        server_name: server_name.to_owned(),
    })
}
