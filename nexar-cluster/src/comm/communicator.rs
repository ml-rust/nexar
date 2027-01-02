//! Cluster communicator with sparse multi-hop routing, `split`, and coordinated shutdown.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use bytes::Bytes;
use cyphr_identity::PeerId;
use nexar_core::{
    BulkAccelerator, Endpoint, NexarError, Priority, Result, TrafficClass, Transport,
};
use nexar_session::Session;
use tokio::sync::Mutex as AsyncMutex;

use crate::comm::config::ClusterConfig;
use crate::comm::coord::{run_shutdown, run_split};
use crate::comm::formation::{FormationArgs, establish_neighbor_sessions};
use crate::comm::forward::{CommRoot, OutboundFrame};
use crate::comm::wire::MsgKind;
use crate::discovery::{ClusterMembership, PeerDescriptor};
use crate::rank::Rank;
use crate::topology::TopologyStrategy;

/// Multi-hop sparse-topology cluster communicator sharing sessions across `split` groups.
pub struct Communicator {
    root: Arc<CommRoot>,
    comm_id: u64,
    is_root_comm: bool,
    members: Vec<Rank>,
    local_comm_rank: Rank,
    local_root_rank: Rank,
    split_epoch: Arc<AtomicU64>,
    split_lock: Arc<AsyncMutex<()>>,
    collective_seq: Arc<AtomicU64>,
    collective_lock: Arc<AsyncMutex<()>>,
    closed: Arc<AtomicBool>,
    shutdown_result: Arc<AsyncMutex<Option<std::result::Result<(), String>>>>,
}

impl Communicator {
    /// Forms a root [`Communicator`] by binding from `membership.local_peer()` and opening
    /// sessions only to direct neighbors in `config.topology`.
    ///
    /// # Errors
    ///
    /// Returns config, identity mismatch, timeout, or transport errors.
    pub async fn form(
        transport: Arc<dyn Transport>,
        membership: ClusterMembership,
        config: ClusterConfig,
    ) -> Result<Self> {
        Self::form_inner(transport, None, membership, config, 0).await
    }

    /// Forms a root [`Communicator`] reusing an already-bound listening `endpoint`.
    ///
    /// # Errors
    ///
    /// Returns config, identity mismatch, timeout, or transport errors.
    pub async fn form_with_endpoint(
        transport: Arc<dyn Transport>,
        endpoint: Box<dyn Endpoint>,
        membership: ClusterMembership,
        config: ClusterConfig,
    ) -> Result<Self> {
        Self::form_inner(transport, Some(endpoint), membership, config, 0).await
    }

    /// Forms a root [`Communicator`] initialized at a specific membership `epoch`.
    ///
    /// # Errors
    ///
    /// Returns config, identity mismatch, timeout, or transport errors.
    pub async fn form_with_epoch(
        transport: Arc<dyn Transport>,
        membership: ClusterMembership,
        config: ClusterConfig,
        epoch: u64,
    ) -> Result<Self> {
        Self::form_inner(transport, None, membership, config, epoch).await
    }

    async fn form_inner(
        transport: Arc<dyn Transport>,
        existing_endpoint: Option<Box<dyn Endpoint>>,
        membership: ClusterMembership,
        config: ClusterConfig,
        epoch: u64,
    ) -> Result<Self> {
        config.validate()?;
        config.topology.validate(membership.world_size)?;

        let (neighbors, endpoint) = establish_neighbor_sessions(FormationArgs {
            transport,
            existing_endpoint,
            membership: &membership,
            config: &config,
            epoch,
        })
        .await?;

        let root = CommRoot::new(
            membership.cluster_id,
            epoch,
            membership.world_size,
            membership.local_rank,
            config.topology,
            config.max_message_bytes,
            config.max_inbox_bytes,
            config.io_timeout,
            membership.peers,
            neighbors,
            endpoint,
        )?;
        root.spawn_forwarders();

        let members: Vec<Rank> = (0..root.world_size).map(Rank).collect();
        Ok(Self {
            local_comm_rank: root.local_rank,
            local_root_rank: root.local_rank,
            root,
            comm_id: 0,
            is_root_comm: true,
            members,
            split_epoch: Arc::new(AtomicU64::new(0)),
            split_lock: Arc::new(AsyncMutex::new(())),
            collective_seq: Arc::new(AtomicU64::new(0)),
            collective_lock: Arc::new(AsyncMutex::new(())),
            closed: Arc::new(AtomicBool::new(false)),
            shutdown_result: Arc::new(AsyncMutex::new(None)),
        })
    }

    /// Returns this member's rank within this communicator.
    #[must_use]
    pub const fn rank(&self) -> Rank {
        self.local_comm_rank
    }

    /// Returns the number of members in this communicator.
    #[must_use]
    pub fn world_size(&self) -> u32 {
        u32::try_from(self.members.len()).unwrap_or(u32::MAX)
    }

    /// Returns the unique identifier for this communicator (`0` for root).
    #[must_use]
    pub const fn comm_id(&self) -> u64 {
        self.comm_id
    }

    /// Returns the logical cluster identifier.
    #[must_use]
    pub fn cluster_id(&self) -> &str {
        &self.root.cluster_id
    }

    /// Returns the membership epoch of the underlying root communicator.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.root.epoch
    }

    /// Returns a snapshot of member descriptors ordered by this communicator's local [`Rank`].
    #[must_use]
    pub fn membership_snapshot(&self) -> Vec<PeerDescriptor> {
        self.members
            .iter()
            .enumerate()
            .filter_map(|(pos, root_rank)| {
                let idx = root_rank.as_usize().ok()?;
                let mut desc = self.root.peers.get(idx)?.clone();
                desc.rank = Rank(u32::try_from(pos).ok()?);
                Some(desc)
            })
            .collect()
    }

    /// Returns local communicator ranks whose direct neighbor sessions have closed.
    #[must_use]
    pub fn closed_neighbors(&self) -> Vec<Rank> {
        let closed_root = self.root.closed_neighbors();
        self.members
            .iter()
            .enumerate()
            .filter_map(|(pos, root_rank)| {
                if closed_root.contains(root_rank) {
                    u32::try_from(pos).ok().map(Rank)
                } else {
                    None
                }
            })
            .collect()
    }

    /// Immediately closes local forwarders, sessions, and listening endpoint without waiting
    /// for dead peers. Use before rebinding during recovery or elastic membership transitions.
    pub fn close_local_now(&self) {
        self.closed.store(true, Ordering::Release);
        if self.is_root_comm {
            self.root.close_local_now();
        } else {
            self.root.close_sub_comm(self.comm_id);
        }
    }

    /// Returns the [`PeerId`] bound to `rank` inside this communicator, if present.
    #[must_use]
    pub fn peer_id(&self, rank: Rank) -> Option<PeerId> {
        let root_rank = self.resolve_root_rank(rank).ok()?;
        let idx = root_rank.as_usize().ok()?;
        self.root.peers.get(idx).map(|p| p.peer_id)
    }

    /// Returns this communicator's rank for `peer_id`, if present.
    #[must_use]
    pub fn rank_of(&self, peer_id: &PeerId) -> Option<Rank> {
        let root_rank = self.root.peer_to_rank.get(peer_id)?;
        let pos = self.members.iter().position(|r| r == root_rank)?;
        u32::try_from(pos).ok().map(Rank)
    }

    /// Returns the overlay [`TopologyStrategy`] backing the root communicator.
    #[must_use]
    pub fn topology(&self) -> TopologyStrategy {
        self.root.topology
    }

    /// Returns `true` when `rank` has a direct neighbor session from this node.
    #[must_use]
    pub fn is_neighbor(&self, rank: Rank) -> bool {
        self.resolve_root_rank(rank)
            .ok()
            .is_some_and(|root_rank| self.root.neighbors.contains_key(&root_rank))
    }

    /// Returns the direct neighbor [`Session`] for `rank`, if directly connected.
    #[must_use]
    pub fn session_for(&self, rank: Rank) -> Option<Arc<Session>> {
        let root_rank = self.resolve_root_rank(rank).ok()?;
        self.root.neighbors.get(&root_rank).cloned()
    }

    /// Returns the number of direct neighbor sessions held by the underlying root communicator.
    #[must_use]
    pub fn neighbor_count(&self) -> usize {
        self.root.neighbors.len()
    }

    /// Attaches a typed [`BulkAccelerator`] for `rank` without dynamic downcasting.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `rank` is out of bounds for this communicator.
    pub fn attach_accelerator(
        &self,
        rank: Rank,
        accelerator: Arc<dyn BulkAccelerator>,
    ) -> Result<()> {
        let root_rank = self.resolve_root_rank(rank)?;
        self.root.accelerators.attach(root_rank, accelerator);
        Ok(())
    }

    /// Looks up the typed [`BulkAccelerator`] registered for `rank`, if any.
    #[must_use]
    pub fn accelerator_for(&self, rank: Rank) -> Option<Arc<dyn BulkAccelerator>> {
        let root_rank = self.resolve_root_rank(rank).ok()?;
        self.root.accelerators.get(root_rank)
    }

    /// Returns `true` if this communicator or its root communicator has been shut down.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire) || self.root.is_shutdown()
    }

    /// Sends a tagged payload to `dst`, forwarding multi-hop through overlay neighbors.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`], [`NexarError::Closed`],
    /// [`NexarError::FrameTooLarge`], timeout, or transport errors.
    pub async fn send(&self, dst: Rank, tag: u64, payload: Bytes) -> Result<()> {
        if self.is_closed() {
            return Err(NexarError::Closed);
        }
        let dst_root = self.resolve_root_rank(dst)?;
        self.root
            .send_frame(OutboundFrame {
                comm_id: self.comm_id,
                msg_kind: MsgKind::Data,
                dst_rank: dst_root,
                tag,
                payload,
                class: TrafficClass::Data,
                priority: Priority::NORMAL,
            })
            .await
    }

    /// Receives the next payload sent by `src` matching `tag`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] or [`NexarError::Closed`].
    pub async fn recv(&self, src: Rank, tag: u64) -> Result<Bytes> {
        if self.is_closed() {
            return Err(NexarError::Closed);
        }
        let src_root = self.resolve_root_rank(src)?;
        self.root
            .recv_frame(self.comm_id, MsgKind::Data, src_root.get(), tag)
            .await
    }

    /// Alias for [`Self::send`] using explicit rank naming.
    ///
    /// # Errors
    ///
    /// Returns any error from [`Self::send`].
    pub async fn send_to_rank(&self, dst: Rank, tag: u64, payload: Bytes) -> Result<()> {
        self.send(dst, tag, payload).await
    }

    /// Alias for [`Self::recv`] using explicit rank naming.
    ///
    /// # Errors
    ///
    /// Returns any error from [`Self::recv`].
    pub async fn recv_from_rank(&self, src: Rank, tag: u64) -> Result<Bytes> {
        self.recv(src, tag).await
    }

    /// Partitions this communicator into disjoint sub-communicators sharing existing sessions.
    ///
    /// Uses [`MsgKind::Split`] and a serialized epoch so concurrent or sequential splits
    /// never collide with user tags or prior splits. Members passing `None` participate in
    /// coordination and receive `Ok(None)`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`], decode, timeout, or transport errors.
    pub async fn split(&self, color: Option<u32>, key: i32) -> Result<Option<Self>> {
        let _guard = self.split_lock.lock().await;
        if self.is_closed() {
            return Err(NexarError::Closed);
        }
        let epoch = self.split_epoch.fetch_add(1, Ordering::AcqRel);
        let Some((sub_comm_id, new_members, new_rank)) = run_split(
            &self.root,
            self.comm_id,
            &self.members,
            self.local_root_rank,
            epoch,
            color,
            key,
        )
        .await?
        else {
            return Ok(None);
        };
        Ok(Some(Self {
            root: Arc::clone(&self.root),
            comm_id: sub_comm_id,
            is_root_comm: false,
            members: new_members,
            local_comm_rank: new_rank,
            local_root_rank: self.local_root_rank,
            split_epoch: Arc::new(AtomicU64::new(0)),
            split_lock: Arc::new(AsyncMutex::new(())),
            collective_seq: Arc::new(AtomicU64::new(0)),
            collective_lock: Arc::new(AsyncMutex::new(())),
            closed: Arc::new(AtomicBool::new(false)),
            shutdown_result: Arc::new(AsyncMutex::new(None)),
        }))
    }

    /// Runs a coordinated two-phase shutdown (`ShutdownAck` -> `ShutdownDone`).
    ///
    /// Concurrent callers serialize so every caller waits until shutdown completes and
    /// observes any recorded error. On the root communicator, also wakes all blocked `recv`
    /// waiters, aborts forwarder tasks, shuts down attached accelerators, and closes all
    /// neighbor sessions and the listening endpoint.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Closed`], timeout, or transport errors.
    pub async fn shutdown(&self) -> Result<()> {
        let mut state = self.shutdown_result.lock().await;
        if let Some(prev) = state.as_ref() {
            return match prev {
                Ok(()) => Ok(()),
                Err(msg) => Err(NexarError::transport(msg.clone())),
            };
        }
        self.closed.store(true, Ordering::Release);
        let res = run_shutdown(
            &self.root,
            self.comm_id,
            self.is_root_comm,
            &self.members,
            self.local_root_rank,
        )
        .await;
        match &res {
            Ok(()) => *state = Some(Ok(())),
            Err(err) => *state = Some(Err(err.to_string())),
        }
        res
    }

    pub(crate) fn resolve_root_rank(&self, comm_rank: Rank) -> Result<Rank> {
        let idx = comm_rank.as_usize()?;
        self.members.get(idx).copied().ok_or_else(|| {
            NexarError::InvalidConfig(format!(
                "rank {comm_rank} is out of bounds for communicator world_size {}",
                self.members.len()
            ))
        })
    }

    pub(crate) fn root_arc(&self) -> &Arc<CommRoot> {
        &self.root
    }

    pub(crate) fn comm_members(&self) -> &[Rank] {
        &self.members
    }

    pub(crate) fn collective_lock(&self) -> &AsyncMutex<()> {
        &self.collective_lock
    }

    pub(crate) fn next_collective_seq(&self) -> u64 {
        self.collective_seq.fetch_add(1, Ordering::AcqRel)
    }

    pub(crate) fn is_root_comm(&self) -> bool {
        self.is_root_comm
    }

    pub(crate) fn io_timeout(&self) -> std::time::Duration {
        self.root.io_timeout
    }
}
