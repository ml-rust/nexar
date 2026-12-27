# Changelog

## [Unreleased]

### Breaking

- `PROTOCOL_VERSION` is 3, because the messages of the collectives changed. Update every node of a cluster together.
- `nexar-nccl`: `form_hierarchical_comm` needs a client with a host memory adapter such as `CpuAdapter`, and returns an error for others.
- `nexar-nccl`: `NodeTopology` has a new public field, `nodes`. Build one with `NodeTopology::from_hostnames`.
- `nexar-nccl`: `HierarchicalComm::staging_stream` is gone. It returned the NCCL stream.
- `nexar-nccl`: the buffers of `HierarchicalComm::allgather` must not overlap.
- `ElasticManager::add_nodes` returns the new nodes as `JoiningNode`s. Run `joined` on each at the same time as the next checkpoint.

### Added

- `JoiningNode` lets a new process join a running elastic cluster at its next checkpoint and take part in the collectives.
- `NexarClient::current_ranks` turns the original ranks of `failure_watch` into ranks of a rebuilt communicator.
- `nexar-nccl`: `HierarchicalComm::reduce_scatter`.
- `nexar-nccl`: `form_hierarchical_comm_on` takes node names of your own, for containers that share a hostname.
- `nexar-nccl`: `HierarchicalComm::rail` links the ranks of one local index across nodes.

### Changed

- A compressed allreduce whose compressor leaves elements out accepts only `ReduceOp::Sum`, and returns an error for the others.
- `exclusive_scan` gives rank 0 an infinity as the identity of a float `Min` or `Max`.
- Tags with the top bit set are reserved for collectives. Use smaller ones with `send_bytes_tagged`.

### Fixed

- Automatic recovery runs once per failure and excludes only failed nodes. After the first recovery it repeated without end and could exclude a live node.
- Recovery keeps a failure that arrives while an agreement starts, and ignores votes from an earlier recovery.
- `ElasticManager::elastic_checkpoint` applies a request made on any one rank, where it hung unless every rank had one.
- A rank that leaves at an elastic checkpoint gets the `ElasticEvent` that names it, and the others get their new rank in `new_rank`.
- Elastic checkpoints honor `min_world_size`.
- `ElasticConfig::max_world_size` counts the nodes present, where nodes that had left still took up places.
- A node that joins an elastic cluster gets its rank and certificate, where the seed could close the connection before they arrived.
- An elastic checkpoint goes on without a joining node that does not respond.
- A silent connection no longer blocks the seed from accepting joining nodes.
- `reduce_scatter` gives rank `i` the `i`-th chunk, as documented. It gave the chunk of the next rank, so remove any shift you added to correct for it.
- An allreduce of 8 MiB or more reduces every element. With 64-bit types and some sizes it left out elements at segment boundaries.
- Compressed allreduce adds each contribution once. With three or more ranks it added some twice.
- Compressed allreduce gives the same bits on every rank.
- Compressed allreduce returns an error for a malformed contribution from a peer. It panicked.
- `RandomKCompressor` accumulates the residual in the tensor's own type. It added integer and 16-bit float tensors as `f32` or as bytes.
- `BF16` reductions round to nearest on x86-64. They rounded toward zero.
- `F16` reductions keep values below 2^-14 and round ties to even. The last few elements of a buffer lost them.
- A `BF16` NaN stays a NaN when it is reduced. Some became zero.
- `Min` and `Max` skip a NaN at every position of a float buffer. The result depended on the position.
- `TopKCompressor` sends a NaN first. Before, it could leave the selection in any order.
- Non-blocking collectives that run at the same time no longer share tags.
- The TCP bulk sidecar frees a tag's queue once it is empty. It kept one queue for every round of every collective.
- `nexar-nccl`: an allreduce of 256 KiB or more reduces every GPU's part across nodes. Only the part of each node's first GPU was, so the results of clusters with several nodes and several GPUs per node were wrong.
- `nexar-nccl`: `broadcast`, `reduce` and `allgather` between nodes copy through host memory. They handed device pointers to code that reads host memory.
- `nexar-nccl`: collectives work when the ranks of a node are not consecutive, and `allgather` when nodes have different numbers of GPUs.
- `nexar-nccl`: `form_hierarchical_comm` no longer hangs when it runs on an async worker thread.
- `nexar-nccl`: `barrier` waits for every rank on a single node too.
- `nexar-nccl`: an NCCL error names its cause.
- A `KRegular` topology works with a degree of `2 * world_size` or more. A rank became its own neighbor, or the program panicked.
- `scan` and `exclusive_scan` give the right result over a sparse topology when relayed messages arrive out of order.

## [0.2.1] - 2026-11-06

### Changed

- `README`, crate description: state what the crate does.

## [0.2.0] - 2026-11-01

Selective ordered receives, one-process-per-rank bootstrap, a clean shutdown, and bounds on every peer-announced length.

### Breaking

- **Wire protocol** — `PROTOCOL_VERSION = 2`. A v1 node cannot join a v2 seed. Byte streams use stream types `0x05` (data) and `0x06` (skip notice). Types `0x02`, `0x03`, and `0x04` are gone.
- **`NexarMessage`** — `Hello` gains `requested_rank: Option<Rank>`, and `listen_addr` holds an IP address. `Welcome` gains `observed_addr` and has an empty `peers` list during formation. New messages: `MeshListen`, `PeerTable`, `Abort`, `PeerHello`, `PeerHelloAck`.
- **`#[non_exhaustive]`** — `NexarError`, `AbortReason`, `NexarMessage`, `LaneKey`, and `ControlKey`. A `match` outside nexar needs a wildcard arm. `NexarError` gains `FrameTooLarge`, `RankConflict`, `JoinTimeout`, `ShutdownIncomplete`, `BootstrapAborted`, and `TokenRequired`.
- **`NexarConfig`** — new public fields `max_frame_bytes`, `recv_queue_depth`, and `recv_inflight_bytes`. End a struct literal with `..NexarConfig::default()`.
- **Receives** — every receive names the source rank first: `PeerRouter::recv_lane(rank, LaneKey)`, `PeerRouter::recv_control(rank, ControlKey)`, `RelayDeliveries::recv_control(src, ControlKey)`, `RelayDeliveries::recv_data(src, tag)`.
- **`PeerRouter`** — its fields are private. `recv_data`, `recv_raw`, `register_comm`, `register_tag`, and `remove_tag` are gone. Use `recv_lane`. `take_relay_rx` returns `None` once taken.
- **Signatures** — `tcp_bulk_connect` and `tcp_bulk_connect_tls` take `max_frame_bytes`. `send_or_relay_message` and `send_or_relay_tagged` take a `RelayRoute`. `start_relay_listeners` takes a `RelayTopology`. `ElasticManager::new` takes a `NodeCredentials`.
- **Seed token** — `SeedNode::bind_local` and `SeedNode::bind_with_token` return `TokenRequired` for a non-loopback address without a token. Before, `bind_local("0.0.0.0:7000")` let any host join. An empty token counts as none.
- **`SeedNode::bind`** — no longer logs its generated token. Read it with `SeedNode::cluster_token`.
- **`SeedNode::form_cluster`** — runs the whole formation, including the mesh exchange and ready barrier. A `WorkerNode::connect` caller must use `NexarClient::bootstrap_join`, or the seed stalls until its timeout.
- **`WorkerNode`** — its fields are private. It closes its seed connection on drop.
- **Communicator tags** — a split or rebuilt communicator uses its own tag space on QUIC and on the TCP sidecar. Before, it shared the root communicator's tags.

### Added

- **Selective ordered receive** — a receive for `(src, tag)` takes only that tag. Messages on one byte lane from one sender arrive in send order. Control, RPC, and relayed traffic are selective and unordered. New: `LaneKey`, `ControlKey`, `RouterLimits`, `PeerRouter::spawn_with_limits`, `PeerConnection::send_lane`, `PeerConnection::send_lane_best_effort`.
- **`NexarConfig::recv_queue_depth`** — env `NEXAR_RECV_QUEUE_DEPTH`, default 256. Messages each receive key queues per peer.
- **`NexarConfig::recv_inflight_bytes`** — env `NEXAR_RECV_INFLIGHT_BYTES`, default 4 GiB. Payload bytes each peer's router reads at once.
- **`NexarConfig::max_frame_bytes`** — env `NEXAR_MAX_FRAME_BYTES`, default 4 GiB. The largest message or TCP sidecar frame a rank accepts. Set the same value on every rank. Also `TcpBulkTransport::from_stream_with_limit`, `from_split_with_limit`, and `tcp_bulk_accept_stream`.
- **Cross-host bootstrap** — `NexarClient::bootstrap_seed`, `bootstrap_seed_with`, and `bootstrap_join` run one process per rank. `ClusterConfig` holds the world size, addresses, requested rank, token, and join timeout. See the `seed_worker` example.
- **Seed and worker API** — `SeedNode::from_config`, `bind_with_token`, `world_size`, `cluster_token`. `NodeCredentials`, `WorkerNode::credentials`, `RelayRoute`, `RelayTopology`, and `AbortReason`, which carries a formation error to every rank.
- **`NexarClient::shutdown`** and **`shutdown_with_timeout`** — flush and exchange a done byte with every direct peer, then close. Call on every rank before exit. A timeout or bad signal returns `ShutdownIncomplete`. `BulkTransport::shutdown` is a default no-op.
- **`nexar-rdma` and `nexar-nccl` shutdown** — drop every holder of the `Arc<NexarClient>`, such as a `HierarchicalComm`, then call `Arc::into_inner` and `shutdown`.

### Fixed

- **Logged cluster token** — before, `SeedNode::bind` without `NEXAR_CLUSTER_TOKEN` logged its generated token at warn level.
- **Unbounded allocation** — before, the QUIC router and the TCP bulk receiver allocated the length a peer announced, up to 4 GiB per message. Both refuse a length past `max_frame_bytes` and reserve bytes in `recv_inflight_bytes` first. A bootstrap control frame no longer allocates its announced size.
- **Reorder state growth** — before, the router accepted any sequence number. It refuses one 65536 or more past the lowest unknown.
- **Connection flood** — before, the seed started a handshake task per connection and a bootstrap control reader queued without limit. At most 64 handshakes run, and a refused worker retries. The reader queue holds 64 messages.
- **Lost and swapped messages** — before, `recv`, barriers, recovery, and elastic checkpoints took the next message and lost it on a tag mismatch. QUIC could also swap two sends. Receives now wait for their own key.
- **Stalled tags** — before, one slow tag stalled every tag from that peer.
- **Cancelled send** — before, a send cancelled by a timeout blocked its lane. The sender now sends a skip notice.
- **Peer disconnect** — a blocked receiver gets `PeerDisconnected` after the queued messages, on every lane.
- **Split and grown communicators** — before, split and rebuilt communicators failed tagged receives and barriers with `UnknownPeer` when the TCP sidecar was off. A grown communicator in a sparse topology also replaced the parent's relay deliveries.
- **Heartbeats** — before, a received heartbeat failed the next barrier with an unexpected message. Received heartbeats are dropped.
- **TCP bulk sidecar** — before, a frame was lost when it arrived as a receiver registered, and a receiver on a closed sidecar waited forever. It now gets `FrameTooLarge` or `Transport`. Sparse topologies with the sidecar now bootstrap.
- **`nexar-rdma` build** — before, it did not build with libclang 22 and newer. The `gpudirect` feature also did not compile.

### Changed

- **Bootstrap** — `bootstrap_local` and `bootstrap_elastic` use the same per-rank mesh path as `bootstrap_join`. `bootstrap_local` honors `NEXAR_TOPOLOGY`.
- **Seed** — a garbage, stalled, or rejected connection no longer stops formation. A bad Hello gets an `Abort`. The seed honors requested ranks. `WorkerNode::connect` retries until the join timeout, then returns `JoinTimeout`.
- **Token policy** — a non-loopback bind, seed, or advertise address without a cluster token is an error.
- **Certificates** — bootstrap leaf certificates name `localhost`, the advertised IP, and the observed IP. Mesh connections check the certificate against the dialed IP.
- **TCP bulk sidecars** — they use mTLS with the cluster certificates. Sparse topologies connect neighbors only. A sidecar config mismatch between two ranks fails formation.
- **Dropping a client** — dropping the last client that shares a mesh closes its connections at once.
- **Client endpoints** — they bind the wildcard address of the peer's address family instead of loopback.

### Removed

- **`nexar-rdma` dependencies** — `ibverbs-sys` and the cmake build requirement. The build script generates libibverbs bindings with bindgen 0.72.
