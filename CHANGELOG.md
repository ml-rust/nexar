# Changelog

## [0.4.0] - 2027-01-02

Nexar moves to a layered, pure-Rust architecture built on post-quantum hybrid TLS 1.3 and QUIC. Even with every feature enabled, Nexar uses no C or C++ cryptography or compression dependencies.

### Breaking

- The previous single-crate layout is now a workspace of eight focused crates covering core types, transports, sessions, distributed cluster collectives, optional RDMA discovery, optional GPU collectives, the main facade crate, and an in-memory simulation crate.
- The default feature profile now focuses on fleet communication and excludes cluster collectives, RDMA, GPU collectives, and optional codecs or compressors. Enable individual features or the full profile as needed.
- TLS and QUIC now use pure-Rust post-quantum hybrid mutual TLS 1.3 instead of C-backed cryptography libraries.
- The Rust edition is now 2024, and the minimum supported Rust version is 1.95.
- Fleet workloads now use dedicated session, hub, and persistent client APIs. Distributed compute clusters now use the communicator API in the cluster crate.
- The RDMA crate no longer requires C headers, native InfiniBand libraries, or binding generators to build.
- NCCL support in the GPU collective crate is now optional and disabled by default.
- Stream traits now require thread-safe sharing in addition to sending across tasks.

### Added

- The transport layer provides QUIC over UDP, framed TCP with mutual TLS, an HTTP/2 proxy tunnel, local Unix sockets with shared-memory bulk transfer, and automatic transport racing with fallback.
- The session layer adds authenticated sessions, a storm-protected hub with live certificate revocation, IPv6 prefix rate bucketing, and graceful shutdown draining, plus a persistent client with jittered retries, failover, and liveness checks.
- Four-mode asynchronous RPC supports unary, server-streaming, client-streaming, and bidirectional streaming calls, default call option helpers, pre-open metadata bounds checks, and opt-in JSON, Postcard, and zero-copy serialization codecs.
- Verified streaming authenticates chunks with a BLAKE3 Merkle tree, supports chunk bitmaps and resume requests, paces traffic, and offers opt-in pure-Rust LZ4 and Zstd compression.
- Relay routing adds signed and end-to-end encrypted forwarding, topic subscriptions, upstream failover, local artifact caching, and direct compatibility with the unified session dispatcher.
- Distributed cluster support adds authenticated seed discovery with per-IP connection throttling, static discovery, full-mesh, ring, hypercube, and regular sparse topologies, eleven collective operations with safe slice APIs, SIMD reductions, top-k and random-k gradient compression, automatic fault recovery, and elastic join and leave.
- The RDMA crate adds pure-Rust Linux InfiniBand device discovery, a typed bulk accelerator adapter, and cluster mesh setup over a communicator.
- The GPU collective crate adds a hierarchical communicator backed by a pluggable GPU backend, a mock backend for CPU-only testing, and optional dynamic NCCL loading.
- Testing and measurement now include a deterministic in-memory simulation network, fault-injection and long-running stability tests, real-transport and simulated release benchmarks, and an automated check for pure-Rust dependencies.
- Unified session protocol dispatching uses bounded per-protocol queues so RPC, verified streaming, relay envelopes, active liveness pings, and custom application protocols run concurrently over one session, unblocking idle consumers automatically on disconnect and allowing clean handler restarts.
- Active ping-pong session liveness checks now run alongside passive transport checks.
- Strict RPC completion now requires an explicit completion trailer, treats unexpected end of stream as an incomplete error, preserves server error messages for deadlines and cancellations, and propagates the remaining deadline budget after stream establishment.
- Session registry cleanup checks session instances so delayed close watchers cannot remove a replacement session that reuses a session identifier.
- Two runnable examples demonstrate fleet RPC with verified streaming and a four-rank cluster all-reduce ring.

### Changed

- Workspace crates now request only minimal Tokio runtime features instead of enabling the full feature set for downstream consumers.
- Repository links and release automation now point to https://github.com/mata-my/nexar.
- Release automation now publishes workspace crates in dependency order.

### Fixed

- Post-handshake QUIC TLS revocation alerts now report authentication errors instead of retryable peer disconnects.
- Transport accept loops now back off on transient socket errors and avoid stalling handshake capacity when rejecting failing peers.
- Multiplexed connections now cap inbound frame allocations and surface explicit backpressure when control queues fill.
- Multi-class session polling now rotates fairly across traffic classes so sustained control traffic cannot starve lower classes, and terminal session errors preserve their underlying cause.
- Cluster seed bootstrap authentication now binds advertised addresses, server names, and key algorithms; full-mesh forwarding rejects spoofed source ranks; and outbound forwarding separates control and data permits to prevent store-and-forward deadlocks.
- Cluster neighbor acceptance now runs concurrently so a stalled peer cannot block other peers.
- Relay failover now drops non-retryable encoding or size errors without cycling upstreams, and unicast deduplication commits only after forwarding succeeds.
- GPU collectives now isolate per-call reduce-scatter tags, synchronize barrier calls across all ranks, and destroy clean NCCL handles rather than aborting them.

## [0.3.0] - 2026-12-27

### Breaking

- The wire protocol version is now 3 because collective message formats changed, so update every node in a cluster together.
- Forming a hierarchical NCCL communicator now requires a client with a host memory adapter and returns an error for other adapters.
- The NCCL node topology type now includes a public nodes field and should be built from hostnames.
- The staging stream accessor on the hierarchical NCCL communicator was removed.
- Input and output buffers for hierarchical NCCL allgather must not overlap.
- Adding nodes to an elastic cluster now returns joining node handles that must complete joining alongside the next checkpoint.

### Added

- New processes can now join a running elastic cluster at the next checkpoint and participate in collectives.
- Clients can now map original failure-watch ranks to current ranks after a communicator is rebuilt.
- Hierarchical NCCL communicators now provide reduce-scatter.
- Hierarchical NCCL communicators can now be formed with caller-provided node names for containers that share a hostname.
- Hierarchical NCCL communicators now expose a rail communicator linking ranks with the same local index across nodes.

### Changed

- Compressed allreduce with compressors that drop elements now accepts only sum reduction and returns an error for other operations.
- Exclusive scan now gives rank zero an infinity identity for floating-point minimum and maximum reductions.
- Tags with the highest bit set are now reserved for collectives, so use smaller tags for tagged byte sends.

### Fixed

- Automatic recovery now runs once per failure and excludes only failed nodes instead of repeating endlessly or dropping live nodes.
- Recovery now preserves failures that arrive while agreement starts and ignores votes from earlier recoveries.
- Elastic checkpoints now apply resize requests initiated on any single rank instead of hanging unless every rank requests one.
- Leaving ranks now receive the elastic event naming them, and remaining ranks receive their updated rank.
- Elastic checkpoints now enforce the minimum world size.
- Elastic maximum world size now counts only currently present nodes rather than nodes that already left.
- Newly joining elastic nodes now reliably receive their assigned rank and certificate before the seed closes the connection.
- Elastic checkpoints now proceed without stalling when a joining node does not respond.
- Silent connections no longer block the seed from accepting new joining nodes.
- Reduce-scatter now delivers the matching chunk to each rank instead of shifting to the next rank.
- Allreduce operations of 8 MiB or larger now reduce every element across segment boundaries for 64-bit types and all sizes.
- Compressed allreduce now adds each rank's contribution once instead of double-counting with three or more ranks.
- Compressed allreduce now produces identical bits on every rank.
- Compressed allreduce now returns an error on malformed peer contributions instead of panicking.
- Random-k compression now accumulates residuals in the tensor's own element type rather than reinterpreting integers or 16-bit floats.
- Brain float 16-bit reductions on x86-64 now round to nearest instead of truncating toward zero.
- Half-precision 16-bit reductions now preserve subnormal values and round ties to even at buffer tails.
- Brain float 16-bit NaN values now remain NaN during reductions instead of becoming zero.
- Minimum and maximum reductions now skip NaN values consistently regardless of buffer position.
- Top-k compression now prioritizes NaN values deterministically.
- Concurrent non-blocking collectives no longer collide on message tags.
- The TCP bulk transport now releases each tag's queue once empty instead of retaining queues indefinitely.
- Cross-node NCCL allreduce of 256 KiB or larger now reduces every GPU's partition rather than only each node's first GPU.
- Cross-node NCCL broadcast, reduce, and allgather now stage through host memory instead of passing device pointers to host readers.
- NCCL collectives now handle non-consecutive node ranks and uneven GPU counts per node during allgather.
- Forming a hierarchical NCCL communicator no longer hangs when invoked on an async worker thread.
- NCCL barrier now waits for every rank on single-node clusters as well.
- NCCL errors now include their underlying cause.
- Regular sparse topologies now handle degrees of at least twice the world size without self-neighbors or panics.
- Inclusive and exclusive scans now produce correct results on sparse topologies when relayed messages arrive out of order.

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
