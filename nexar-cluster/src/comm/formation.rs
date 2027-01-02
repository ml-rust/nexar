//! Deterministic sparse neighbor session formation (lower rank dials, higher accepts).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use cyphr_primitives::digest::sha256;
use nexar_core::{
    BindAddr, Capabilities, CodecFlags, CompressionFlags, DialTarget, Endpoint, FeatureFlags,
    NexarError, PROTOCOL_VERSION, Result, SessionId, TrafficClass, Transport, TransportKind,
    TransportProfile,
};
use nexar_session::Session;
use tokio::task::JoinSet;
use tokio::time::Instant;
use tracing::warn;

use crate::comm::config::ClusterConfig;
use crate::discovery::ClusterMembership;
use crate::rank::Rank;

const DIAL_RETRY_DELAY: Duration = Duration::from_millis(25);
const MAX_HANDSHAKE_DURATION: Duration = Duration::from_secs(365 * 24 * 60 * 60);

pub(crate) fn default_cluster_capabilities(max_message_bytes: u64) -> Capabilities {
    Capabilities {
        protocol_min: 1,
        protocol_max: PROTOCOL_VERSION,
        feature_flags: FeatureFlags::PQ_TLS | FeatureFlags::CLASS_ISOLATION,
        max_frame_bytes: max_message_bytes.max(1),
        max_concurrent_streams: 1024,
        max_datagram_bytes: 0,
        traffic_class: TrafficClass::Data,
        transport_mask: TransportKind::Quic.bit()
            | TransportKind::TcpTls.bit()
            | TransportKind::Http2Tunnel.bit()
            | TransportKind::Ipc.bit()
            | TransportKind::Sim.bit(),
        codec_mask: CodecFlags::RAW_BYTES,
        compression_mask: CompressionFlags::NONE,
    }
}

pub(crate) fn bind_addr_from_dial_target(target: &DialTarget) -> Result<BindAddr> {
    match target {
        DialTarget::Socket { addr, .. } => Ok(BindAddr::Socket(*addr)),
        DialTarget::Unix(path) => Ok(BindAddr::Unix(path.clone())),
        DialTarget::Sim(name) => Ok(BindAddr::Sim(name.clone())),
        DialTarget::Host { host, port } => Err(NexarError::InvalidConfig(format!(
            "cannot derive bind address from unresolved host target '{host}:{port}'"
        ))),
    }
}

/// Arguments for sparse neighbor session establishment.
pub(crate) struct FormationArgs<'a> {
    pub(crate) transport: Arc<dyn Transport>,
    pub(crate) existing_endpoint: Option<Box<dyn Endpoint>>,
    pub(crate) membership: &'a ClusterMembership,
    pub(crate) config: &'a ClusterConfig,
    pub(crate) epoch: u64,
}

pub(crate) async fn establish_neighbor_sessions(
    args: FormationArgs<'_>,
) -> Result<(BTreeMap<Rank, Arc<Session>>, Option<Box<dyn Endpoint>>)> {
    let FormationArgs {
        transport,
        existing_endpoint,
        membership,
        config,
        epoch,
    } = args;

    let local_rank = membership.local_rank;
    let world_size = membership.world_size;
    let neighbors = config.topology.neighbors(local_rank, world_size)?;

    let mut dial_ranks = Vec::new();
    let mut accept_ranks = BTreeSet::new();
    for nb in neighbors {
        if nb > local_rank {
            dial_ranks.push(nb);
        } else if nb < local_rank {
            accept_ranks.insert(nb);
        }
    }

    let endpoint = if !accept_ranks.is_empty() {
        match existing_endpoint {
            Some(ep) => Some(ep),
            None => {
                let local_peer = membership.local_peer().ok_or_else(|| {
                    NexarError::InvalidConfig(format!(
                        "local rank {local_rank} missing from membership"
                    ))
                })?;
                let bind_addr = bind_addr_from_dial_target(&local_peer.addr)?;
                Some(transport.bind(bind_addr, config.transport_profile).await?)
            }
        }
    } else {
        if let Some(ep) = existing_endpoint {
            ep.close();
        }
        None
    };

    let ep_slot = Arc::new(Mutex::new(endpoint));
    let deadline = safe_deadline(config.handshake_timeout);
    let caps = default_cluster_capabilities(config.max_message_bytes);
    let dial_fut = dial_all_neighbors(
        Arc::clone(&transport),
        membership,
        dial_ranks,
        caps,
        deadline,
        config,
        config.transport_profile,
        epoch,
    );
    let accept_fut = accept_all_neighbors(
        Arc::clone(&ep_slot),
        membership,
        accept_ranks,
        caps,
        deadline,
        config,
    );

    let joined = tokio::try_join!(dial_fut, accept_fut);
    let (dialed, accepted) = match joined {
        Ok(pair) => pair,
        Err(err) => {
            if let Some(ep) = ep_slot
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
            {
                ep.close();
            }
            return Err(err);
        }
    };

    let mut merged = dialed;
    for (rank, session) in accepted {
        merged.insert(rank, session);
    }
    let kept_endpoint = ep_slot
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take();
    Ok((merged, kept_endpoint))
}

#[allow(clippy::too_many_arguments)]
async fn dial_all_neighbors(
    transport: Arc<dyn Transport>,
    membership: &ClusterMembership,
    dial_ranks: Vec<Rank>,
    caps: Capabilities,
    deadline: Instant,
    config: &ClusterConfig,
    transport_profile: TransportProfile,
    epoch: u64,
) -> Result<BTreeMap<Rank, Arc<Session>>> {
    let mut set = JoinSet::new();
    let local_rank = membership.local_rank;
    let cluster_id = membership.cluster_id.clone();
    let timeout_ms = u64::try_from(config.handshake_timeout.as_millis()).unwrap_or(u64::MAX);
    let session_config = config.session_config;

    for target_rank in dial_ranks {
        let peer = membership.peer(target_rank).cloned().ok_or_else(|| {
            NexarError::InvalidConfig(format!(
                "neighbor rank {target_rank} missing from membership"
            ))
        })?;
        let tx = Arc::clone(&transport);
        let cid = cluster_id.clone();
        set.spawn(async move {
            let sid = derive_session_id(&cid, epoch, local_rank, target_rank);
            let session = loop {
                let conn = tokio::time::timeout_at(
                    deadline,
                    tx.dial(peer.addr.clone(), transport_profile),
                )
                .await
                .map_err(|_| NexarError::Timeout {
                    stage: "cluster_dial_neighbor",
                    timeout_ms,
                })?;
                let conn = match conn {
                    Ok(conn) => conn,
                    Err(err)
                        if (err.is_retryable() || err.is_peer_closed()) && !err.is_revoked() =>
                    {
                        let retry_at = Instant::now().checked_add(DIAL_RETRY_DELAY);
                        if retry_at.is_some_and(|at| at < deadline) {
                            tokio::time::sleep(DIAL_RETRY_DELAY).await;
                            continue;
                        }
                        return Err(err);
                    }
                    Err(err) => return Err(err),
                };
                let observed = conn.peer_claims().peer_id;
                if observed != peer.peer_id {
                    conn.close(1, "peer identity mismatch");
                    return Err(NexarError::IdentityMismatch(format!(
                        "expected rank {target_rank} peer_id {}, got {observed}",
                        peer.peer_id
                    )));
                }
                let sess_res = tokio::time::timeout_at(
                    deadline,
                    Session::dial_single(Arc::clone(&conn), sid, &caps, session_config),
                )
                .await
                .map_err(|_| NexarError::Timeout {
                    stage: "cluster_session_dial",
                    timeout_ms,
                })?;
                match sess_res {
                    Ok(session) => break session,
                    Err(err)
                        if (err.is_retryable() || err.is_peer_closed()) && !err.is_revoked() =>
                    {
                        conn.close(1, "retrying cluster session dial");
                        let retry_at = Instant::now().checked_add(DIAL_RETRY_DELAY);
                        if retry_at.is_some_and(|at| at < deadline) {
                            tokio::time::sleep(DIAL_RETRY_DELAY).await;
                            continue;
                        }
                        return Err(err);
                    }
                    Err(err) => return Err(err),
                }
            };
            Ok::<(Rank, Arc<Session>), NexarError>((target_rank, session))
        });
    }

    let mut sessions = BTreeMap::new();
    while let Some(joined) = set.join_next().await {
        let (rank, session) = joined
            .map_err(|err| NexarError::transport(format!("neighbor dial task failed: {err}")))??;
        sessions.insert(rank, session);
    }
    Ok(sessions)
}

struct EndpointCloseGuard(Option<Box<dyn Endpoint>>);

impl Drop for EndpointCloseGuard {
    fn drop(&mut self) {
        if let Some(ep) = self.0.take() {
            ep.close();
        }
    }
}

async fn accept_all_neighbors(
    ep_slot: Arc<Mutex<Option<Box<dyn Endpoint>>>>,
    membership: &ClusterMembership,
    mut remaining: BTreeSet<Rank>,
    caps: Capabilities,
    deadline: Instant,
    config: &ClusterConfig,
) -> Result<BTreeMap<Rank, Arc<Session>>> {
    if remaining.is_empty() {
        return Ok(BTreeMap::new());
    }
    let Some(endpoint) = ep_slot
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take()
    else {
        return Ok(BTreeMap::new());
    };
    let mut endpoint_guard = EndpointCloseGuard(Some(endpoint));
    let mut sessions = BTreeMap::new();
    let mut in_flight: JoinSet<Result<(Rank, Arc<Session>)>> = JoinSet::new();
    let timeout_ms = u64::try_from(config.handshake_timeout.as_millis()).unwrap_or(u64::MAX);
    let session_config = config.session_config;

    let result = async {
        while !remaining.is_empty() {
            let Some(endpoint) = endpoint_guard.0.as_ref() else {
                break;
            };
            tokio::select! {
                _ = tokio::time::sleep_until(deadline) => {
                    return Err(NexarError::Timeout {
                        stage: "cluster_accept_neighbors",
                        timeout_ms,
                    });
                }
                joined = in_flight.join_next(), if !in_flight.is_empty() => {
                    if let Some(res) = joined {
                        let (rank, session) = res.map_err(|err| {
                            NexarError::transport(format!("neighbor accept task failed: {err}"))
                        })??;
                        sessions.insert(rank, session);
                    }
                }
                accepted = endpoint.accept() => {
                    let conn = accepted?;
                    let peer_id = conn.peer_claims().peer_id;
                    let Some(peer_rank) = membership.rank_of(&peer_id) else {
                        warn!(peer_id = %peer_id, "rejecting unknown peer during cluster formation");
                        conn.close(1, "unknown cluster peer");
                        continue;
                    };
                    if !remaining.remove(&peer_rank) {
                        warn!(rank = %peer_rank, peer_id = %peer_id, "rejecting unexpected or duplicate neighbor");
                        conn.close(1, "unexpected cluster neighbor");
                        continue;
                    }
                    in_flight.spawn(async move {
                        let session = tokio::time::timeout_at(
                            deadline,
                            Session::accept_single(conn, &caps, session_config),
                        )
                        .await
                        .map_err(|_| NexarError::Timeout {
                            stage: "cluster_session_accept",
                            timeout_ms,
                        })??;
                        Ok((peer_rank, session))
                    });
                }
            }
        }
        while !in_flight.is_empty() {
            let joined = tokio::time::timeout_at(deadline, in_flight.join_next())
                .await
                .map_err(|_| NexarError::Timeout {
                    stage: "cluster_session_accept",
                    timeout_ms,
                })?;
            if let Some(res) = joined {
                let (rank, session) = res.map_err(|err| {
                    NexarError::transport(format!("neighbor accept task failed: {err}"))
                })??;
                sessions.insert(rank, session);
            }
        }
        Ok::<(), NexarError>(())
    }
    .await;

    result?;
    *ep_slot.lock().unwrap_or_else(PoisonError::into_inner) = endpoint_guard.0.take();
    Ok(sessions)
}

fn safe_deadline(timeout: Duration) -> Instant {
    let capped = timeout.min(MAX_HANDSHAKE_DURATION);
    Instant::now()
        .checked_add(capped)
        .unwrap_or_else(|| Instant::now() + MAX_HANDSHAKE_DURATION)
}

fn derive_session_id(cluster_id: &str, epoch: u64, a: Rank, b: Rank) -> SessionId {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    let mut buf = Vec::with_capacity(cluster_id.len() + 32);
    buf.extend_from_slice(b"nexar-cluster-sid-v1\0");
    buf.extend_from_slice(cluster_id.as_bytes());
    buf.extend_from_slice(&epoch.to_le_bytes());
    buf.extend_from_slice(&lo.get().to_le_bytes());
    buf.extend_from_slice(&hi.get().to_le_bytes());
    let digest = sha256(&buf);
    let mut id_bytes = [0u8; 16];
    if let Some(src) = digest.get(0..16) {
        id_bytes.copy_from_slice(src);
    }
    SessionId(u128::from_le_bytes(id_bytes))
}
