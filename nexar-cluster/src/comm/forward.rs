//! Shared cluster state, separate data/control inboxes, and lifecycle cleanup.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use cyphr_identity::PeerId;
use nexar_core::{Endpoint, NexarError, Priority, Result, TrafficClass};
use nexar_session::Session;
use tokio::sync::{Notify, watch};
use tokio::task::JoinHandle;
use tokio::time::Instant;

use crate::comm::accelerators::AcceleratorRegistry;
use crate::comm::forward_loop::{ForwardPermits, run_neighbor_forwarder};
use crate::comm::wire::{ClusterFrameHeader, MsgKind, write_cluster_frame};
use crate::discovery::PeerDescriptor;
use crate::rank::Rank;
use crate::topology::TopologyStrategy;

/// Maximum concurrent inbound stream reads per neighbor session.
pub const MAX_CONCURRENT_STREAM_READS: usize = 64;

/// Maximum concurrent inbound stream reads across all neighbor sessions on one rank.
pub const MAX_GLOBAL_STREAM_READS: usize = 256;

/// Maximum number of queued unread data messages inside one rank's inbox.
pub const MAX_INBOX_MESSAGES: usize = 65_536;

/// Dedicated bounded quota for unread control messages (`Split`, `ShutdownAck`, `ShutdownDone`, `Heartbeat`, `Recovery`, `Elastic`).
pub const MAX_CONTROL_MESSAGES: usize = 8_192;

const MAX_WAIT_DURATION: Duration = Duration::from_secs(365 * 24 * 60 * 60);

/// Key partitioning unread inbound messages by communicator, kind, source rank, and tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct InboxKey {
    pub(crate) comm_id: u64,
    pub(crate) kind: MsgKind,
    pub(crate) src_rank: u32,
    pub(crate) tag: u64,
}

pub(crate) struct InboxState {
    queues: HashMap<InboxKey, VecDeque<Bytes>>,
    total_data_bytes: usize,
    total_data_messages: usize,
    total_control_messages: usize,
    closed: bool,
    closed_comms: BTreeSet<u64>,
    closed_neighbors: BTreeSet<Rank>,
}

impl InboxState {
    fn new() -> Self {
        Self {
            queues: HashMap::new(),
            total_data_bytes: 0,
            total_data_messages: 0,
            total_control_messages: 0,
            closed: false,
            closed_comms: BTreeSet::new(),
            closed_neighbors: BTreeSet::new(),
        }
    }

    fn is_comm_closed(&self, comm_id: u64) -> bool {
        self.closed || self.closed_comms.contains(&comm_id)
    }

    fn push(&mut self, key: InboxKey, payload: Bytes, max_inbox_bytes: usize) -> Result<()> {
        if self.is_comm_closed(key.comm_id) {
            return Err(NexarError::Closed);
        }
        if key.kind.uses_data_quota() {
            let next_bytes = self.total_data_bytes.saturating_add(payload.len());
            if next_bytes > max_inbox_bytes || self.total_data_messages >= MAX_INBOX_MESSAGES {
                return Err(NexarError::Backpressure {
                    limit: "cluster_inbox_bytes",
                });
            }
            self.total_data_bytes = next_bytes;
            self.total_data_messages = self.total_data_messages.saturating_add(1);
        } else {
            if self.total_control_messages >= MAX_CONTROL_MESSAGES {
                return Err(NexarError::Backpressure {
                    limit: "cluster_control_inbox",
                });
            }
            self.total_control_messages = self.total_control_messages.saturating_add(1);
        }
        self.queues.entry(key).or_default().push_back(payload);
        Ok(())
    }

    fn pop_front(&mut self, key: &InboxKey) -> Option<Bytes> {
        let queue = self.queues.get_mut(key)?;
        let item = queue.pop_front()?;
        if key.kind.uses_data_quota() {
            self.total_data_bytes = self.total_data_bytes.saturating_sub(item.len());
            self.total_data_messages = self.total_data_messages.saturating_sub(1);
        } else {
            self.total_control_messages = self.total_control_messages.saturating_sub(1);
        }
        if queue.is_empty() {
            self.queues.remove(key);
        }
        Some(item)
    }

    fn clear_comm(&mut self, comm_id: u64) {
        self.closed_comms.insert(comm_id);
        let mut removed_data_bytes = 0usize;
        let mut removed_data_msgs = 0usize;
        let mut removed_ctrl_msgs = 0usize;
        self.queues.retain(|key, queue| {
            if key.comm_id == comm_id {
                if key.kind.uses_data_quota() {
                    for item in queue.iter() {
                        removed_data_bytes = removed_data_bytes.saturating_add(item.len());
                    }
                    removed_data_msgs = removed_data_msgs.saturating_add(queue.len());
                } else {
                    removed_ctrl_msgs = removed_ctrl_msgs.saturating_add(queue.len());
                }
                false
            } else {
                true
            }
        });
        self.total_data_bytes = self.total_data_bytes.saturating_sub(removed_data_bytes);
        self.total_data_messages = self.total_data_messages.saturating_sub(removed_data_msgs);
        self.total_control_messages = self
            .total_control_messages
            .saturating_sub(removed_ctrl_msgs);
    }

    fn close_all(&mut self) {
        self.closed = true;
        self.queues.clear();
        self.total_data_bytes = 0;
        self.total_data_messages = 0;
        self.total_control_messages = 0;
    }
}

/// Parameters for sending a routed cluster overlay frame.
pub(crate) struct OutboundFrame {
    pub(crate) comm_id: u64,
    pub(crate) msg_kind: MsgKind,
    pub(crate) dst_rank: Rank,
    pub(crate) tag: u64,
    pub(crate) payload: Bytes,
    pub(crate) class: TrafficClass,
    pub(crate) priority: Priority,
}

/// Shared root state backing a root communicator and all communicators derived by `split`.
pub(crate) struct CommRoot {
    pub(crate) cluster_id: String,
    pub(crate) epoch: u64,
    pub(crate) world_size: u32,
    pub(crate) local_rank: Rank,
    pub(crate) topology: TopologyStrategy,
    pub(crate) hop_ttl_default: u16,
    pub(crate) max_message_bytes: u64,
    pub(crate) max_inbox_bytes: usize,
    pub(crate) io_timeout: Duration,
    pub(crate) peers: Vec<PeerDescriptor>,
    pub(crate) peer_to_rank: BTreeMap<PeerId, Rank>,
    pub(crate) neighbors: BTreeMap<Rank, Arc<Session>>,
    pub(crate) accelerators: AcceleratorRegistry,
    pub(crate) global_permits: ForwardPermits,
    pub(crate) inbox: Mutex<InboxState>,
    pub(crate) inbox_notify: Notify,
    pub(crate) shutdown_flag: AtomicBool,
    pub(crate) stop_tx: watch::Sender<bool>,
    pub(crate) stop_rx: watch::Receiver<bool>,
    pub(crate) forward_tasks: Mutex<Vec<JoinHandle<()>>>,
    pub(crate) endpoint: Mutex<Option<Box<dyn Endpoint>>>,
}

impl CommRoot {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        cluster_id: String,
        epoch: u64,
        world_size: u32,
        local_rank: Rank,
        topology: TopologyStrategy,
        max_message_bytes: u64,
        max_inbox_bytes: usize,
        io_timeout: Duration,
        peers: Vec<PeerDescriptor>,
        neighbors: BTreeMap<Rank, Arc<Session>>,
        endpoint: Option<Box<dyn Endpoint>>,
    ) -> Result<Arc<Self>> {
        let diam = topology.diameter(world_size)?;
        let ttl_u32 = diam.saturating_add(4).max(1);
        let hop_ttl_default = u16::try_from(ttl_u32).map_err(|_| {
            NexarError::InvalidConfig(format!(
                "topology diameter {diam} exceeds maximum u16 hop_ttl budget"
            ))
        })?;
        let peer_to_rank = peers.iter().map(|p| (p.peer_id, p.rank)).collect();
        let (stop_tx, stop_rx) = watch::channel(false);
        Ok(Arc::new(Self {
            cluster_id,
            epoch,
            world_size,
            local_rank,
            topology,
            hop_ttl_default,
            max_message_bytes,
            max_inbox_bytes,
            io_timeout,
            peers,
            peer_to_rank,
            neighbors,
            accelerators: AcceleratorRegistry::new(),
            global_permits: ForwardPermits::new(),
            inbox: Mutex::new(InboxState::new()),
            inbox_notify: Notify::new(),
            shutdown_flag: AtomicBool::new(false),
            stop_tx,
            stop_rx,
            forward_tasks: Mutex::new(Vec::new()),
            endpoint: Mutex::new(endpoint),
        }))
    }

    pub(crate) fn lock_inbox(&self) -> MutexGuard<'_, InboxState> {
        self.inbox.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn is_shutdown(&self) -> bool {
        self.shutdown_flag.load(Ordering::Acquire)
    }

    pub(crate) fn mark_neighbor_closed(&self, rank: Rank) {
        self.lock_inbox().closed_neighbors.insert(rank);
        self.inbox_notify.notify_waiters();
    }

    pub(crate) fn is_any_neighbor_closed(&self) -> bool {
        !self.lock_inbox().closed_neighbors.is_empty()
    }

    pub(crate) fn closed_neighbors(&self) -> Vec<Rank> {
        self.lock_inbox().closed_neighbors.iter().copied().collect()
    }

    pub(crate) fn close_local_now(&self) {
        self.mark_shutdown();
        self.abort_forwarders();
        self.close_all_sessions();
    }

    pub(crate) fn deliver_local(&self, key: InboxKey, payload: Bytes) -> Result<()> {
        let res = self.lock_inbox().push(key, payload, self.max_inbox_bytes);
        if res.is_ok() {
            self.inbox_notify.notify_waiters();
        }
        res
    }

    pub(crate) async fn recv_frame(
        &self,
        comm_id: u64,
        kind: MsgKind,
        src_rank: u32,
        tag: u64,
    ) -> Result<Bytes> {
        let key = InboxKey {
            comm_id,
            kind,
            src_rank,
            tag,
        };
        loop {
            let notified = self.inbox_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let mut inbox = self.lock_inbox();
                if let Some(payload) = inbox.pop_front(&key) {
                    return Ok(payload);
                }
                if inbox.is_comm_closed(comm_id) || self.is_shutdown() {
                    return Err(NexarError::Closed);
                }
            }
            notified.await;
        }
    }

    pub(crate) async fn recv_frame_timeout(
        &self,
        comm_id: u64,
        kind: MsgKind,
        src_rank: u32,
        tag: u64,
        timeout: Duration,
    ) -> Result<Bytes> {
        let capped = timeout.min(MAX_WAIT_DURATION);
        let deadline = Instant::now()
            .checked_add(capped)
            .unwrap_or_else(|| Instant::now() + MAX_WAIT_DURATION);
        let key = InboxKey {
            comm_id,
            kind,
            src_rank,
            tag,
        };
        loop {
            let notified = self.inbox_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let mut inbox = self.lock_inbox();
                if let Some(payload) = inbox.pop_front(&key) {
                    return Ok(payload);
                }
                if inbox.is_comm_closed(comm_id) || self.is_shutdown() {
                    return Err(NexarError::Closed);
                }
                if kind == MsgKind::ShutdownDone && !inbox.closed_neighbors.is_empty() {
                    return Err(NexarError::Closed);
                }
                if matches!(kind, MsgKind::Collective | MsgKind::Elastic)
                    && !inbox.closed_neighbors.is_empty()
                {
                    return Err(NexarError::PeerDisconnected {
                        reason: "neighbor session closed during collective or elastic barrier"
                            .into(),
                    });
                }
            }
            if tokio::time::timeout_at(deadline, notified).await.is_err() {
                let stage = if kind == MsgKind::Collective {
                    "cluster_collective_recv"
                } else {
                    "cluster_control_recv"
                };
                return Err(NexarError::Timeout {
                    stage,
                    timeout_ms: u64::try_from(capped.as_millis()).unwrap_or(u64::MAX),
                });
            }
        }
    }

    pub(crate) async fn send_frame(&self, frame: OutboundFrame) -> Result<()> {
        if self.is_shutdown() {
            return Err(NexarError::Closed);
        }
        let payload_len = u64::try_from(frame.payload.len()).unwrap_or(u64::MAX);
        if payload_len > self.max_message_bytes {
            return Err(NexarError::FrameTooLarge {
                len: payload_len,
                max: self.max_message_bytes,
            });
        }
        if frame.dst_rank == self.local_rank {
            let key = InboxKey {
                comm_id: frame.comm_id,
                kind: frame.msg_kind,
                src_rank: self.local_rank.get(),
                tag: frame.tag,
            };
            return self.deliver_local(key, frame.payload);
        }

        let next = self
            .topology
            .next_hop(self.local_rank, frame.dst_rank, self.world_size)?;
        let session = self
            .neighbors
            .get(&next)
            .ok_or_else(|| NexarError::ConnectionFailed {
                target: format!("rank-{next}"),
                message: "no neighbor session for resolved next hop".into(),
            })?;
        let header = ClusterFrameHeader {
            msg_kind: frame.msg_kind,
            flags: 0,
            hop_ttl: self.hop_ttl_default,
            comm_id: frame.comm_id,
            src_rank: self.local_rank.get(),
            dst_rank: frame.dst_rank.get(),
            tag: frame.tag,
            payload_len,
        };
        write_cluster_frame(
            session,
            frame.class,
            frame.priority,
            &header,
            frame.payload,
            self.max_message_bytes,
            self.io_timeout,
        )
        .await
    }

    pub(crate) fn close_sub_comm(&self, comm_id: u64) {
        self.lock_inbox().clear_comm(comm_id);
        self.inbox_notify.notify_waiters();
    }

    pub(crate) fn mark_shutdown(&self) {
        self.shutdown_flag.store(true, Ordering::Release);
        self.lock_inbox().close_all();
        self.inbox_notify.notify_waiters();
    }

    pub(crate) fn abort_forwarders(&self) {
        let _ = self.stop_tx.send(true);
        let mut tasks = self
            .forward_tasks
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for task in tasks.drain(..) {
            task.abort();
        }
    }

    pub(crate) fn close_all_sessions(&self) {
        for session in self.neighbors.values() {
            session.close(0, "cluster shutdown");
        }
        if let Some(endpoint) = self
            .endpoint
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            endpoint.close();
        }
    }

    pub(crate) fn spawn_forwarders(self: &Arc<Self>) {
        let mut tasks = self
            .forward_tasks
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for (&neighbor_rank, session) in &self.neighbors {
            let weak_root = Arc::downgrade(self);
            let sess = Arc::clone(session);
            let global_permits = self.global_permits.clone();
            let stop_rx = self.stop_rx.clone();
            let handle = tokio::spawn(async move {
                run_neighbor_forwarder(weak_root, neighbor_rank, sess, global_permits, stop_rx)
                    .await;
            });
            tasks.push(handle);
        }
    }
}

impl Drop for CommRoot {
    fn drop(&mut self) {
        let _ = self.stop_tx.send(true);
        let mut tasks = self
            .forward_tasks
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for task in tasks.drain(..) {
            task.abort();
        }
        for session in self.neighbors.values() {
            session.close(0, "cluster dropped");
        }
        if let Some(endpoint) = self
            .endpoint
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            endpoint.close();
        }
    }
}
