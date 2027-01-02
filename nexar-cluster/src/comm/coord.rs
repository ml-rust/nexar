//! Coordinated communicator `split` and two-phase `shutdown` helpers.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use cyphr_primitives::digest::sha256;
use nexar_core::{NexarError, Priority, Result, TrafficClass};
use tokio::task::JoinSet;

use crate::comm::forward::{CommRoot, OutboundFrame};
use crate::comm::wire::{MsgKind, decode_split_payload, encode_split_payload};
use crate::rank::Rank;

const SHUTDOWN_DRAIN_GRACE: Duration = Duration::from_millis(50);

pub(crate) async fn run_split(
    root: &Arc<CommRoot>,
    comm_id: u64,
    members: &[Rank],
    local_root_rank: Rank,
    epoch: u64,
    color: Option<u32>,
    key: i32,
) -> Result<Option<(u64, Vec<Rank>, Rank)>> {
    let vote = Bytes::copy_from_slice(&encode_split_payload(
        epoch,
        local_root_rank.get(),
        color,
        key,
    ));
    let peers: Vec<Rank> = members
        .iter()
        .copied()
        .filter(|&r| r != local_root_rank)
        .collect();
    let recv_timeout = root.io_timeout;

    let send_fut = async {
        let mut set = JoinSet::new();
        for dst_root in peers.iter().copied() {
            let root_ref = Arc::clone(root);
            let payload = vote.clone();
            set.spawn(async move {
                root_ref
                    .send_frame(OutboundFrame {
                        comm_id,
                        msg_kind: MsgKind::Split,
                        dst_rank: dst_root,
                        tag: epoch,
                        payload,
                        class: TrafficClass::Control,
                        priority: Priority::CONTROL,
                    })
                    .await
            });
        }
        while let Some(res) = set.join_next().await {
            res.map_err(|err| NexarError::transport(format!("split send task failed: {err}")))??;
        }
        Ok::<(), NexarError>(())
    };

    let recv_fut = async {
        let mut set = JoinSet::new();
        for src_root in peers.iter().copied() {
            let root_ref = Arc::clone(root);
            set.spawn(async move {
                let bytes = root_ref
                    .recv_frame_timeout(
                        comm_id,
                        MsgKind::Split,
                        src_root.get(),
                        epoch,
                        recv_timeout,
                    )
                    .await?;
                let entry = decode_split_payload(&bytes)?;
                if entry.1 != src_root.get() {
                    return Err(NexarError::DecodeFailed(format!(
                        "split sender mismatch: expected root_rank {}, got {}",
                        src_root.get(),
                        entry.1
                    )));
                }
                Ok::<(u64, u32, Option<u32>, i32), NexarError>(entry)
            });
        }
        let mut gathered = vec![(epoch, local_root_rank.get(), color, key)];
        while let Some(res) = set.join_next().await {
            let entry = res
                .map_err(|err| NexarError::transport(format!("split recv task failed: {err}")))??;
            if entry.0 != epoch {
                return Err(NexarError::DecodeFailed(format!(
                    "split epoch mismatch: expected {epoch}, got {}",
                    entry.0
                )));
            }
            gathered.push(entry);
        }
        Ok::<Vec<(u64, u32, Option<u32>, i32)>, NexarError>(gathered)
    };

    let ((), gathered) = tokio::try_join!(send_fut, recv_fut)?;
    let Some(my_color) = color else {
        return Ok(None);
    };

    let mut matching: Vec<(i32, Rank)> = gathered
        .into_iter()
        .filter_map(|(_, r, c, k)| (c == Some(my_color)).then_some((k, Rank(r))))
        .collect();
    matching.sort_by_key(|&(k, r)| (k, r));
    let new_members: Vec<Rank> = matching.into_iter().map(|(_, r)| r).collect();
    let new_rank_idx = new_members
        .iter()
        .position(|&r| r == local_root_rank)
        .ok_or_else(|| NexarError::InvalidConfig("local rank missing after split".into()))?;
    let new_rank = Rank(u32::try_from(new_rank_idx).unwrap_or(0));
    let sub_comm_id = derive_sub_comm_id(comm_id, epoch, my_color, &new_members);
    Ok(Some((sub_comm_id, new_members, new_rank)))
}

pub(crate) async fn run_shutdown(
    root: &Arc<CommRoot>,
    comm_id: u64,
    is_root_comm: bool,
    members: &[Rank],
    local_root_rank: Rank,
) -> Result<()> {
    let coordinator = members.first().copied().unwrap_or(local_root_rank);
    let ack_tag = comm_id;
    let ctrl_timeout = root.io_timeout;

    if members.len() > 1 {
        if local_root_rank == coordinator {
            let others: Vec<Rank> = members
                .iter()
                .copied()
                .filter(|&r| r != coordinator)
                .collect();
            let mut acks = JoinSet::new();
            for src in others.iter().copied() {
                let root_ref = Arc::clone(root);
                acks.spawn(async move {
                    root_ref
                        .recv_frame_timeout(
                            comm_id,
                            MsgKind::ShutdownAck,
                            src.get(),
                            ack_tag,
                            ctrl_timeout,
                        )
                        .await
                });
            }
            while let Some(res) = acks.join_next().await {
                let _ = res.map_err(|err| {
                    NexarError::transport(format!("shutdown ack wait failed: {err}"))
                })??;
            }

            let mut done_sends = JoinSet::new();
            for dst in others {
                let root_ref = Arc::clone(root);
                done_sends.spawn(async move {
                    root_ref
                        .send_frame(OutboundFrame {
                            comm_id,
                            msg_kind: MsgKind::ShutdownDone,
                            dst_rank: dst,
                            tag: ack_tag,
                            payload: Bytes::new(),
                            class: TrafficClass::Control,
                            priority: Priority::CONTROL,
                        })
                        .await
                });
            }
            while let Some(res) = done_sends.join_next().await {
                res.map_err(|err| {
                    NexarError::transport(format!("shutdown done send failed: {err}"))
                })??;
            }
        } else {
            root.send_frame(OutboundFrame {
                comm_id,
                msg_kind: MsgKind::ShutdownAck,
                dst_rank: coordinator,
                tag: ack_tag,
                payload: Bytes::new(),
                class: TrafficClass::Control,
                priority: Priority::CONTROL,
            })
            .await?;
            match root
                .recv_frame_timeout(
                    comm_id,
                    MsgKind::ShutdownDone,
                    coordinator.get(),
                    ack_tag,
                    ctrl_timeout,
                )
                .await
            {
                Ok(_) => {}
                Err(NexarError::Closed) if is_root_comm && root.is_any_neighbor_closed() => {}
                Err(err) => return Err(err),
            }
        }
    }

    if is_root_comm {
        root.mark_shutdown();
        if root.world_size > 1 {
            tokio::time::sleep(SHUTDOWN_DRAIN_GRACE).await;
        }
        root.abort_forwarders();
        let _ = root.accelerators.shutdown_all().await;
        root.close_all_sessions();
    } else {
        root.close_sub_comm(comm_id);
    }
    Ok(())
}

fn derive_sub_comm_id(parent_comm_id: u64, epoch: u64, color: u32, members: &[Rank]) -> u64 {
    let mut buf = Vec::with_capacity(32 + members.len() * 4);
    buf.extend_from_slice(b"nexar-cluster-subcomm-v1\0");
    buf.extend_from_slice(&parent_comm_id.to_le_bytes());
    buf.extend_from_slice(&epoch.to_le_bytes());
    buf.extend_from_slice(&color.to_le_bytes());
    for member in members {
        buf.extend_from_slice(&member.get().to_le_bytes());
    }
    let digest = sha256(&buf);
    let mut bytes = [0u8; 8];
    if let Some(src) = digest.get(0..8) {
        bytes.copy_from_slice(src);
    }
    let raw = u64::from_le_bytes(bytes);
    if raw == 0 { 1 } else { raw }
}
