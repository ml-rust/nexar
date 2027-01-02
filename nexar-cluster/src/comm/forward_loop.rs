//! Per-neighbor inbound stream accept and multi-hop forwarding loops.

use std::sync::{Arc, Weak};

use bytes::Bytes;
use nexar_core::{NexarError, Priority, TrafficClass};
use nexar_session::Session;
use tokio::sync::{Semaphore, watch};
use tracing::warn;

use crate::comm::forward::{CommRoot, InboxKey, MAX_CONCURRENT_STREAM_READS, OutboundFrame};
use crate::comm::wire::{ClusterFrameHeader, MsgKind, read_cluster_frame, write_cluster_frame};
use crate::rank::Rank;

pub(crate) async fn run_neighbor_forwarder(
    weak_root: Weak<CommRoot>,
    neighbor_rank: Rank,
    session: Arc<Session>,
    global_sem: Arc<Semaphore>,
    mut stop_rx: watch::Receiver<bool>,
) {
    let local_sem = Arc::new(Semaphore::new(MAX_CONCURRENT_STREAM_READS));
    loop {
        let incoming = tokio::select! {
            biased;
            _ = stop_rx.wait_for(|&stopped| stopped) => break,
            accepted = session.accept_uni() => match accepted {
                Ok(item) => item,
                Err(_) => {
                    if let Some(root) = weak_root.upgrade() {
                        root.mark_neighbor_closed(neighbor_rank);
                    }
                    break;
                }
            },
        };

        let local_permit = tokio::select! {
            biased;
            _ = stop_rx.wait_for(|&stopped| stopped) => break,
            res = Arc::clone(&local_sem).acquire_owned() => match res {
                Ok(p) => p,
                Err(_) => break,
            },
        };
        let global_permit = tokio::select! {
            biased;
            _ = stop_rx.wait_for(|&stopped| stopped) => break,
            res = Arc::clone(&global_sem).acquire_owned() => match res {
                Ok(p) => p,
                Err(_) => break,
            },
        };

        let root_ref = weak_root.clone();
        let mut task_stop = stop_rx.clone();
        tokio::spawn(async move {
            let _local_permit = local_permit;
            let _global_permit = global_permit;
            let Some((max_msg, io_timeout)) = root_ref
                .upgrade()
                .map(|r| (r.max_message_bytes, r.io_timeout))
            else {
                return;
            };
            let mut stream = incoming.stream;
            let frame_res = tokio::select! {
                biased;
                _ = task_stop.wait_for(|&stopped| stopped) => return,
                res = read_cluster_frame(stream.as_mut(), max_msg, io_timeout) => res,
            };
            let (header, payload) = match frame_res {
                Ok(frame) => frame,
                Err(err) => {
                    if let Some(root) = root_ref.upgrade()
                        && !root.is_shutdown()
                    {
                        warn!(neighbor = %neighbor_rank, error = %err, "dropping malformed cluster frame");
                    }
                    return;
                }
            };
            let Some(root) = root_ref.upgrade() else {
                return;
            };
            handle_inbound_frame(&root, header, payload, &mut task_stop).await;
        });
    }
}

async fn handle_inbound_frame(
    root: &CommRoot,
    header: ClusterFrameHeader,
    payload: Bytes,
    stop_rx: &mut watch::Receiver<bool>,
) {
    if header.src_rank >= root.world_size
        || header.dst_rank >= root.world_size
        || header.src_rank == root.local_rank.get()
    {
        warn!(
            src = header.src_rank,
            dst = header.dst_rank,
            local = %root.local_rank,
            world_size = root.world_size,
            "dropping cluster frame with invalid or spoofed rank"
        );
        return;
    }
    if header.dst_rank == root.local_rank.get() {
        if header.msg_kind == MsgKind::Heartbeat && payload.as_ref() == b"PING" {
            if !root.is_shutdown() {
                let _ = root
                    .send_frame(OutboundFrame {
                        comm_id: header.comm_id,
                        msg_kind: MsgKind::Heartbeat,
                        dst_rank: Rank(header.src_rank),
                        tag: header.tag,
                        payload: Bytes::from_static(b"PONG"),
                        class: TrafficClass::Control,
                        priority: Priority::CONTROL,
                    })
                    .await;
            }
            return;
        }
        let key = InboxKey {
            comm_id: header.comm_id,
            kind: header.msg_kind,
            src_rank: header.src_rank,
            tag: header.tag,
        };
        if let Err(err) = root.deliver_local(key, payload)
            && !matches!(err, NexarError::Closed)
        {
            warn!(src = header.src_rank, tag = header.tag, error = %err, "dropping inbound cluster frame");
        }
        return;
    }

    if header.hop_ttl <= 1 {
        warn!(
            src = header.src_rank,
            dst = header.dst_rank,
            "dropping cluster frame whose hop_ttl expired"
        );
        return;
    }
    let next = match root
        .topology
        .next_hop(root.local_rank, Rank(header.dst_rank), root.world_size)
    {
        Ok(rank) => rank,
        Err(err) => {
            warn!(dst = header.dst_rank, error = %err, "dropping unroutable cluster frame");
            return;
        }
    };
    let Some(next_session) = root.neighbors.get(&next) else {
        warn!(next = %next, dst = header.dst_rank, "missing neighbor session for forwarding");
        return;
    };
    let fwd_header = ClusterFrameHeader {
        hop_ttl: header.hop_ttl - 1,
        ..header
    };
    let (class, priority) = header.msg_kind.transport_class_and_priority();
    let write_res = tokio::select! {
        biased;
        _ = stop_rx.wait_for(|&stopped| stopped) => return,
        res = write_cluster_frame(
            next_session,
            class,
            priority,
            &fwd_header,
            payload,
            root.max_message_bytes,
            root.io_timeout,
        ) => res,
    };
    if let Err(err) = write_res
        && !root.is_shutdown()
    {
        warn!(next = %next, dst = header.dst_rank, error = %err, "cluster forward write failed");
    }
}
