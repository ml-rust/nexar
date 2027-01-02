//! Runnable loopback fleet example: QUIC `SessionHub` + `SessionClient`,
//! unary and server-streaming RPC, and BLAKE3 `VerifiedStream` transfer.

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
use nexar::rpc::{RpcCallOptions, RpcClient, RpcRouter, RpcServer, RpcServerConfig};
use nexar::session::{
    ChunkBitmap, CompressionAlg, MerkleTree, SessionClient, SessionClientConfig, SessionConfig,
    SessionHub, SessionHubConfig, SliceChunkSource, StaticEndpointResolver, StreamConfig,
    VecChunkSink, VerifiedReceiver, VerifiedSender,
};
use nexar::transport::{
    ALPN_NEXAR_QUIC, QuicTransport, RevocationHub, TlsConfig, TlsIdentity, current_unix_secs,
};

type ExampleResult<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

const METHOD_ECHO: u32 = 1;
const METHOD_COUNTDOWN: u32 = 2;
const TRANSFER_BYTES: usize = 256 * 1024;
const EVENT_TIMEOUT: Duration = Duration::from_secs(5);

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

#[tokio::main]
async fn main() -> ExampleResult<()> {
    let tls = LoopbackTls::new("nexar-fleet-example-ca")?;
    let (server_tls, _server_peer_id) = tls.issue_tls("localhost")?;
    let (client_tls, client_peer_id) = tls.issue_tls("fleet-client.nexar.local")?;

    let server_transport = QuicTransport::new(server_tls);
    let ep = server_transport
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
    let client = SessionClient::start(
        client_transport,
        resolver,
        caps,
        SessionClientConfig::default(),
    )?;

    let client_session = tokio::time::timeout(EVENT_TIMEOUT, client.wait_connected()).await??;
    let hub_session = wait_for_hub_session(&hub, &client_peer_id).await?;
    println!("session established: peer={client_peer_id}");

    // Register unary echo and server-streaming countdown handlers on the hub session.
    let mut router = RpcRouter::new();
    router.register_unary(METHOD_ECHO, |_ctx, req| async move { Ok(req) });
    router.register_server_stream(METHOD_COUNTDOWN, |_ctx, _req, writer| async move {
        for n in [3u8, 2, 1] {
            writer
                .send_bytes(Bytes::from(format!("tick-{n}")))
                .await
                .map_err(|e| nexar::rpc::RpcStatusError::internal(e.to_string()))?;
        }
        Ok(())
    });
    let rpc_handle =
        RpcServer::new(router, RpcServerConfig::default())?.serve_session(Arc::clone(&hub_session));
    let rpc = RpcClient::new(Arc::clone(&client_session));

    // 1. Unary RPC round trip.
    let payload = Bytes::from_static(b"hello-nexar-0.4");
    let reply = rpc
        .call_unary(METHOD_ECHO, payload.clone(), RpcCallOptions::default())
        .await?;
    if reply != payload {
        return Err("unary echo payload mismatch".into());
    }
    println!("unary rpc echo ok ({} bytes)", reply.len());

    // 2. Server-streaming RPC.
    let mut stream = rpc
        .call_server_stream(METHOD_COUNTDOWN, Bytes::new(), RpcCallOptions::default())
        .await?;
    let mut ticks = Vec::new();
    while let Some(chunk) = stream.recv_bytes().await? {
        ticks.push(String::from_utf8(chunk.to_vec())?);
    }
    println!("server-stream rpc ok: {ticks:?}");

    // Stop the RPC server before VerifiedSender accepts the next bidirectional stream.
    rpc_handle.shutdown();
    rpc_handle.wait().await;

    // 3. BLAKE3 Merkle-verified stream transfer from hub session to client session.
    let data: Vec<u8> = (0..TRANSFER_BYTES).map(|i| (i % 251) as u8).collect();
    let total_bytes = data.len() as u64;
    let payload_bytes = Bytes::from(data);
    let mut hash_src = SliceChunkSource::new(payload_bytes.clone());
    let tree = Arc::new(MerkleTree::build_from_source(&mut hash_src).await?);
    let root = tree.root();

    let stream_cfg = StreamConfig {
        compression: CompressionAlg::None,
        ..StreamConfig::default()
    };
    let hub_stream_session = Arc::clone(&hub_session);
    let tree_clone = Arc::clone(&tree);
    let send_data = payload_bytes.clone();
    let sender_task = tokio::spawn(async move {
        let mut src = SliceChunkSource::new(send_data);
        VerifiedSender::serve_on_session(&hub_stream_session, &tree_clone, &mut src, &stream_cfg)
            .await
    });

    let mut bitmap = ChunkBitmap::new(total_bytes)?;
    let mut sink = VecChunkSink::new(total_bytes)?;
    let recv_report = VerifiedReceiver::receive_on_session(
        &client_session,
        root,
        total_bytes,
        &mut bitmap,
        &mut sink,
        &stream_cfg,
    )
    .await?;
    let send_report = sender_task.await??;

    if send_report.root != root
        || recv_report.root != root
        || sink.as_slice() != payload_bytes.as_ref()
    {
        return Err("verified stream integrity mismatch".into());
    }
    println!(
        "verified stream ok: {} bytes, {} chunks",
        recv_report.raw_bytes_transferred, recv_report.chunks_transferred
    );

    client.shutdown_wait().await;
    hub.drain(Duration::from_secs(2)).await;
    println!("clean shutdown complete");
    Ok(())
}

async fn wait_for_hub_session(
    hub: &SessionHub,
    peer_id: &PeerId,
) -> ExampleResult<Arc<nexar::session::Session>> {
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
