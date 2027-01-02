//! Runnable loopback fleet example: QUIC `SessionHub` + active-liveness
//! `SessionClient` running unary RPC, server-streaming RPC, and two BLAKE3
//! `VerifiedStream` downloads concurrently over one `SessionDispatcher`.

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use cyphr_core::{OsCsprng, ResourceLimits};
use cyphr_identity::{PeerId, PeerIdentityVerifier, TrustPolicy};
use cyphr_keys::KeyAlgorithm;
use cyphr_pki::{ClusterCa, LeafCertRequest};
use nexar::core::{
    BindAddr, Capabilities, CodecFlags, CompressionFlags, DialTarget, FeatureFlags,
    PROTOCOL_VERSION, PeerAddr, TrafficClass, Transport, TransportKind, TransportProfile,
};
use nexar::rpc::{
    RpcCallOptions, RpcClient, RpcRouter, RpcServer, RpcServerConfig, RpcStatusError,
};
use nexar::session::{
    ChunkBitmap, CompressionAlg, DispatcherConfig, MerkleTree, Session, SessionClient,
    SessionClientConfig, SessionConfig, SessionDispatcher, SessionHub, SessionHubConfig,
    SliceChunkSource, StaticEndpointResolver, StreamConfig, VecChunkSink, VerifiedReceiver,
    VerifiedSender,
};
use nexar::transport::{
    ALPN_NEXAR_QUIC, QuicTransport, RevocationHub, TlsConfig, TlsIdentity, current_unix_secs,
};
use tokio::task::JoinSet;

type ExampleResult<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

const METHOD_ECHO: u32 = 1;
const METHOD_COUNTDOWN: u32 = 2;
const TRANSFER_BYTES: usize = 256 * 1024;
const EVENT_TIMEOUT: Duration = Duration::from_secs(5);
const RPC_ROUNDS: usize = 8;

struct LoopbackTls {
    ca: ClusterCa,
    now: i64,
    revocation: Arc<RevocationHub>,
    verifier: Arc<PeerIdentityVerifier>,
}

impl LoopbackTls {
    fn new(ca_name: &str) -> ExampleResult<Self> {
        let now = current_unix_secs();
        let ca = ClusterCa::generate(
            ca_name,
            KeyAlgorithm::Ed25519,
            now - 3_600,
            now + 3_600,
            &OsCsprng,
        )?;
        let revocation = Arc::new(RevocationHub::empty());
        let trust = TrustPolicy::PrivateCa {
            anchors: vec![ca.trust_anchor()],
        };
        let verifier = Arc::new(
            PeerIdentityVerifier::new(trust, ResourceLimits::default())?
                .with_crl_store(revocation.crl_store()),
        );
        Ok(Self {
            ca,
            now,
            revocation,
            verifier,
        })
    }

    fn issue_tls(&self, dns: &str) -> ExampleResult<(TlsConfig, PeerId)> {
        let req = LeafCertRequest::new(dns, self.now - 3_600, self.now + 3_600)
            .with_dns_san(dns)
            .with_server_auth(true)
            .with_client_auth(true);
        let leaf = self.ca.issue_leaf(&req, KeyAlgorithm::Ed25519, &OsCsprng)?;
        let key_der = leaf
            .key_pkcs8_der
            .as_ref()
            .ok_or("issued leaf certificate is missing PKCS#8 private key")?;
        let identity = Arc::new(TlsIdentity::from_pkcs8(
            vec![leaf.cert.der().to_vec()],
            key_der,
        )?);
        let peer_id = PeerId::from_spki_sha256(leaf.cert.spki_sha256());
        let cfg = TlsConfig::new(
            identity,
            Arc::clone(&self.verifier),
            Arc::clone(&self.revocation),
        )
        .with_alpn_protocols(vec![ALPN_NEXAR_QUIC.to_vec()]);
        Ok((cfg, peer_id))
    }
}

fn fleet_caps() -> Capabilities {
    Capabilities {
        protocol_min: 1,
        protocol_max: PROTOCOL_VERSION,
        feature_flags: FeatureFlags::DATAGRAMS | FeatureFlags::CLASS_ISOLATION,
        max_frame_bytes: 16 * 1024 * 1024,
        max_concurrent_streams: 256,
        max_datagram_bytes: 1200,
        traffic_class: TrafficClass::Data,
        transport_mask: TransportKind::Quic.bit(),
        codec_mask: CodecFlags::RAW_BYTES,
        compression_mask: CompressionFlags::NONE,
    }
}

async fn run_rpc_workload(rpc: RpcClient) -> ExampleResult<(usize, usize)> {
    let payload = Bytes::from_static(b"hello-nexar-0.4-concurrent");
    let mut unary_ok = 0usize;
    let mut stream_ticks = 0usize;

    for _ in 0..RPC_ROUNDS {
        let reply = rpc
            .call_unary(METHOD_ECHO, payload.clone(), RpcCallOptions::default())
            .await?;
        if reply != payload {
            return Err("unary echo payload mismatch".into());
        }
        unary_ok = unary_ok.saturating_add(1);
        let mut stream = rpc
            .call_server_stream(METHOD_COUNTDOWN, Bytes::new(), RpcCallOptions::default())
            .await?;
        while let Some(chunk) = stream.recv_bytes().await? {
            let text = String::from_utf8(chunk.to_vec())?;
            if !text.starts_with("tick-") {
                return Err(format!("unexpected countdown tick: {text}").into());
            }
            stream_ticks = stream_ticks.saturating_add(1);
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    Ok((unary_ok, stream_ticks))
}

async fn download_verified(
    session: Arc<Session>,
    root: nexar::session::ContentRoot,
    expected: Bytes,
    stream_cfg: StreamConfig,
) -> ExampleResult<(u64, u64)> {
    let total_bytes = expected.len() as u64;
    let mut bitmap = ChunkBitmap::new(total_bytes)?;
    let mut sink = VecChunkSink::new(total_bytes)?;
    let report = VerifiedReceiver::receive_on_session(
        &session,
        root,
        total_bytes,
        &mut bitmap,
        &mut sink,
        &stream_cfg,
    )
    .await?;
    if report.root != root || sink.as_slice() != expected.as_ref() {
        return Err("verified stream integrity mismatch".into());
    }
    Ok((report.raw_bytes_transferred, report.chunks_transferred))
}

#[tokio::main]
async fn main() -> ExampleResult<()> {
    let tls = LoopbackTls::new("nexar-fleet-example-ca")?;
    let (server_tls, _server_peer_id) = tls.issue_tls("localhost")?;
    let (client_tls, client_peer_id) = tls.issue_tls("fleet-client.nexar.local")?;

    let ep = QuicTransport::new(server_tls)
        .bind(
            BindAddr::Socket(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))),
            TransportProfile::Datacenter,
        )
        .await?;
    let server_addr = match ep.local_addr() {
        PeerAddr::Socket(addr) => addr,
        other => return Err(format!("expected socket address, got {other:?}").into()),
    };

    let caps = fleet_caps();
    let mut hub_cfg = SessionHubConfig::new(caps);
    hub_cfg.session_config = SessionConfig::fleet();
    let hub = SessionHub::start(ep, hub_cfg)?;
    println!("hub listening on {server_addr}");

    let client_transport: Arc<dyn Transport> = Arc::new(QuicTransport::new(client_tls));
    let resolver = Arc::new(StaticEndpointResolver::from_targets(vec![
        DialTarget::Socket {
            addr: server_addr,
            server_name: "localhost".to_owned(),
        },
    ]));
    let client_cfg = SessionClientConfig {
        session: SessionConfig::fleet(),
        liveness_interval: Duration::from_millis(75),
        liveness_timeout: Duration::from_secs(2),
        ..SessionClientConfig::default()
    };
    let client = SessionClient::start_active(client_transport, resolver, caps, client_cfg)?;

    let client_session = tokio::time::timeout(EVENT_TIMEOUT, client.wait_connected()).await??;
    let hub_session = wait_for_hub_session(&hub, &client_peer_id).await?;
    println!("session established: peer={client_peer_id}");

    // Single dispatcher routes RPC, VerifiedStream, and active NXPG pings on one session.
    let dispatcher =
        SessionDispatcher::start(Arc::clone(&hub_session), DispatcherConfig::default())?;

    let mut router = RpcRouter::new();
    router.register_unary(METHOD_ECHO, |_ctx, req| async move { Ok(req) });
    router.register_server_stream(METHOD_COUNTDOWN, |_ctx, _req, writer| async move {
        for n in [3u8, 2, 1] {
            writer
                .send_bytes(Bytes::from(format!("tick-{n}")))
                .await
                .map_err(|e| RpcStatusError::internal(e.to_string()))?;
        }
        Ok(())
    });
    let rpc_handle =
        RpcServer::new(router, RpcServerConfig::default())?.serve_on_dispatcher(&dispatcher, 64)?;

    let payload_bytes = Bytes::from(
        (0..TRANSFER_BYTES)
            .map(|i| (i % 251) as u8)
            .collect::<Vec<_>>(),
    );
    let mut hash_src = SliceChunkSource::new(payload_bytes.clone());
    let tree = Arc::new(MerkleTree::build_from_source(&mut hash_src).await?);
    let root = tree.root();
    let stream_cfg = StreamConfig {
        compression: CompressionAlg::None,
        ..StreamConfig::default()
    };

    let mut stream_rx = VerifiedSender::serve_on_dispatcher(&dispatcher, 8)?;
    let comp_mask = hub_session.negotiated().compression_mask;
    let responder_tree = Arc::clone(&tree);
    let responder_data = payload_bytes.clone();
    let responder_task = tokio::spawn(async move {
        let mut transfers = JoinSet::new();
        while let Some(incoming) = stream_rx.recv().await {
            let (t, data) = (Arc::clone(&responder_tree), responder_data.clone());
            transfers.spawn(async move {
                let mut src = SliceChunkSource::new(data);
                VerifiedSender::serve_transfer(
                    incoming.stream,
                    &t,
                    &mut src,
                    comp_mask,
                    &stream_cfg,
                )
                .await
            });
        }
        let mut served = 0usize;
        while let Some(res) = transfers.join_next().await {
            let report = res??;
            if report.root != responder_tree.root() {
                return Err::<_, Box<dyn std::error::Error + Send + Sync>>(
                    "sender transfer root mismatch".into(),
                );
            }
            served = served.saturating_add(1);
        }
        Ok(served)
    });

    // Run continuous RPCs and two VerifiedStream downloads simultaneously on the same session.
    let rpc = RpcClient::new(Arc::clone(&client_session));
    let (rpc_res, dl_a, dl_b) = tokio::join!(
        run_rpc_workload(rpc),
        download_verified(
            Arc::clone(&client_session),
            root,
            payload_bytes.clone(),
            stream_cfg
        ),
        download_verified(Arc::clone(&client_session), root, payload_bytes, stream_cfg),
    );
    let (unary_ok, stream_ticks) = rpc_res?;
    let (bytes_a, chunks_a) = dl_a?;
    let (bytes_b, chunks_b) = dl_b?;
    let stats = dispatcher.stats();

    println!(
        "concurrent rpc ok: unary={unary_ok}, server_stream_ticks={stream_ticks}\n\
         verified streams ok: a=({bytes_a} B, {chunks_a} chunks), b=({bytes_b} B, {chunks_b} chunks)\n\
         dispatcher stats: routed={}, pings_answered={}, unknown={}, queue_full={}, peek_failed={}",
        stats.routed,
        stats.pings_answered,
        stats.unknown_protocol,
        stats.queue_full,
        stats.peek_failed
    );

    dispatcher.shutdown();
    let served = responder_task.await??;
    println!("stream responder served {served} transfers");
    rpc_handle.shutdown();
    rpc_handle.wait().await;
    client.shutdown_wait().await;
    hub.drain(Duration::from_secs(2)).await;
    println!("clean shutdown complete");
    Ok(())
}

async fn wait_for_hub_session(hub: &SessionHub, peer_id: &PeerId) -> ExampleResult<Arc<Session>> {
    let deadline = tokio::time::Instant::now() + EVENT_TIMEOUT;
    loop {
        if let Some(session) = hub.primary_session(peer_id) {
            return Ok(session);
        }
        if tokio::time::Instant::now() >= deadline {
            return Err("timed out waiting for client session on hub".into());
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}
