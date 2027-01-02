//! Per-neighbor inbound stream accept and multi-hop forwarding loops.

use std::sync::{Arc, Weak};

use bytes::Bytes;
use nexar_core::{NexarError, Priority, TrafficClass};
use nexar_session::Session;
use tokio::sync::{Semaphore, watch};
use tracing::warn;

use crate::comm::forward::{
    CommRoot, InboxKey, MAX_CONCURRENT_STREAM_READS, MAX_GLOBAL_STREAM_READS, OutboundFrame,
};
use crate::comm::wire::{ClusterFrameHeader, MsgKind, read_cluster_frame, write_cluster_frame};
use crate::rank::Rank;
use crate::topology::TopologyStrategy;

/// Maximum concurrent outbound multi-hop control frame forwards across one rank.
pub(crate) const MAX_GLOBAL_CTRL_FORWARDS: usize = 128;

/// Maximum concurrent outbound multi-hop data/collective frame forwards across one rank.
pub(crate) const MAX_GLOBAL_DATA_FORWARDS: usize = 256;

/// Separate inbound read and outbound control/data forwarding permit pools so saturated data
/// forwarding cannot block inbound reads or starve control frames in `Single` or `MultiClass` mode.
#[derive(Clone)]
pub(crate) struct ForwardPermits {
    read_sem: Arc<Semaphore>,
    ctrl_fwd_sem: Arc<Semaphore>,
    data_fwd_sem: Arc<Semaphore>,
}

impl ForwardPermits {
    pub(crate) fn new() -> Self {
        Self {
            read_sem: Arc::new(Semaphore::new(MAX_GLOBAL_STREAM_READS)),
            ctrl_fwd_sem: Arc::new(Semaphore::new(MAX_GLOBAL_CTRL_FORWARDS)),
            data_fwd_sem: Arc::new(Semaphore::new(MAX_GLOBAL_DATA_FORWARDS)),
        }
    }

    fn fwd_for_kind(&self, kind: MsgKind) -> Arc<Semaphore> {
        if kind.uses_data_quota() {
            Arc::clone(&self.data_fwd_sem)
        } else {
            Arc::clone(&self.ctrl_fwd_sem)
        }
    }
}

pub(crate) async fn run_neighbor_forwarder(
    weak_root: Weak<CommRoot>,
    neighbor_rank: Rank,
    session: Arc<Session>,
    global_permits: ForwardPermits,
    mut stop_rx: watch::Receiver<bool>,
) {
    let local_read_sem = Arc::new(Semaphore::new(MAX_CONCURRENT_STREAM_READS));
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

        let local_read_permit = tokio::select! {
            biased;
            _ = stop_rx.wait_for(|&stopped| stopped) => break,
            res = Arc::clone(&local_read_sem).acquire_owned() => match res {
                Ok(p) => p,
                Err(_) => break,
            },
        };
        let global_read_permit = tokio::select! {
            biased;
            _ = stop_rx.wait_for(|&stopped| stopped) => break,
            res = Arc::clone(&global_permits.read_sem).acquire_owned() => match res {
                Ok(p) => p,
                Err(_) => break,
            },
        };

        let root_ref = weak_root.clone();
        let mut task_stop = stop_rx.clone();
        tokio::spawn(async move {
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
            drop(local_read_permit);
            drop(global_read_permit);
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
            handle_inbound_frame(&root, neighbor_rank, header, payload, &mut task_stop).await;
        });
    }
}

fn validate_inbound_header(
    topology: TopologyStrategy,
    local_rank: Rank,
    world_size: u32,
    neighbor_rank: Rank,
    header: &ClusterFrameHeader,
) -> bool {
    if topology == TopologyStrategy::FullMesh && header.src_rank != neighbor_rank.get() {
        warn!(
            neighbor = %neighbor_rank,
            src = header.src_rank,
            dst = header.dst_rank,
            "dropping FullMesh cluster frame with spoofed src_rank"
        );
        return false;
    }
    if header.src_rank >= world_size
        || header.dst_rank >= world_size
        || header.src_rank == local_rank.get()
    {
        warn!(
            src = header.src_rank,
            dst = header.dst_rank,
            local = %local_rank,
            world_size,
            "dropping cluster frame with invalid or spoofed rank"
        );
        return false;
    }
    true
}

async fn handle_inbound_frame(
    root: &CommRoot,
    neighbor_rank: Rank,
    header: ClusterFrameHeader,
    payload: Bytes,
    stop_rx: &mut watch::Receiver<bool>,
) {
    if !validate_inbound_header(
        root.topology,
        root.local_rank,
        root.world_size,
        neighbor_rank,
        &header,
    ) {
        return;
    }
    if header.dst_rank == root.local_rank.get() {
        if header.msg_kind == MsgKind::Heartbeat && payload.as_ref() == b"PING" {
            if !root.is_shutdown() {
                tokio::select! {
                    biased;
                    _ = stop_rx.wait_for(|&stopped| stopped) => return,
                    _ = root.send_frame(OutboundFrame {
                        comm_id: header.comm_id,
                        msg_kind: MsgKind::Heartbeat,
                        dst_rank: Rank(header.src_rank),
                        tag: header.tag,
                        payload: Bytes::from_static(b"PONG"),
                        class: TrafficClass::Control,
                        priority: Priority::CONTROL,
                    }) => {}
                }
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
    let fwd_sem = root.global_permits.fwd_for_kind(header.msg_kind);
    let _fwd_permit = tokio::select! {
        biased;
        _ = stop_rx.wait_for(|&stopped| stopped) => return,
        res = fwd_sem.acquire_owned() => match res {
            Ok(p) => p,
            Err(_) => return,
        },
    };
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_header(msg_kind: MsgKind, src_rank: u32, dst_rank: u32) -> ClusterFrameHeader {
        ClusterFrameHeader {
            msg_kind,
            flags: 0,
            hop_ttl: 4,
            comm_id: 0,
            src_rank,
            dst_rank,
            tag: 1,
            payload_len: 4,
        }
    }

    #[test]
    fn full_mesh_rejects_spoofed_src_rank() {
        let hdr = sample_header(MsgKind::Data, 2, 0);
        assert!(!validate_inbound_header(
            TopologyStrategy::FullMesh,
            Rank(0),
            4,
            Rank(1),
            &hdr,
        ));
        assert!(validate_inbound_header(
            TopologyStrategy::Ring,
            Rank(0),
            4,
            Rank(1),
            &hdr,
        ));
        let valid = sample_header(MsgKind::Data, 1, 0);
        assert!(validate_inbound_header(
            TopologyStrategy::FullMesh,
            Rank(0),
            4,
            Rank(1),
            &valid,
        ));
    }

    #[test]
    fn valid_data_and_collective_headers_accepted_mode_independently() {
        let data_hdr = sample_header(MsgKind::Data, 1, 0);
        assert!(validate_inbound_header(
            TopologyStrategy::FullMesh,
            Rank(0),
            4,
            Rank(1),
            &data_hdr,
        ));
        let collective_hdr = sample_header(MsgKind::Collective, 1, 0);
        assert!(validate_inbound_header(
            TopologyStrategy::FullMesh,
            Rank(0),
            4,
            Rank(1),
            &collective_hdr,
        ));
        let ctrl_hdr = sample_header(MsgKind::Heartbeat, 1, 0);
        assert!(validate_inbound_header(
            TopologyStrategy::FullMesh,
            Rank(0),
            4,
            Rank(1),
            &ctrl_hdr,
        ));
    }

    #[test]
    fn data_forward_exhaustion_preserves_read_and_control_forward_permits() {
        let permits = ForwardPermits::new();
        let data_fwd_sem = permits.fwd_for_kind(MsgKind::Data);
        let held = data_fwd_sem.try_acquire_many(MAX_GLOBAL_DATA_FORWARDS as u32);
        assert!(held.is_ok());
        assert!(data_fwd_sem.try_acquire().is_err());

        let ctrl_fwd_sem = permits.fwd_for_kind(MsgKind::Heartbeat);
        assert!(ctrl_fwd_sem.try_acquire().is_ok());
        assert!(permits.read_sem.try_acquire().is_ok());
    }
}
