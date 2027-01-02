//! Worker-side seed discovery client with mutual HMAC auth and certificate enrollment.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use cyphr_core::{ResourceLimits, SecretBytes};
use cyphr_identity::{PeerIdentityVerifier, TrustPolicy};
use cyphr_keys::{
    KeyAlgorithm, KeyCapabilities, KeyId, KeyProvider, KeyUsage, SoftwareKeyProvider,
};
use cyphr_pki::{ParsedCertificate, TrustAnchor};
use nexar_core::{BoxFuture, NexarError, Result};
use nexar_transport::{RevocationHub, TlsConfig, TlsIdentity};
use tokio::net::TcpStream;
use tokio::time::Instant;

use crate::discovery::bootstrap::{
    BootstrapAuthInput, BootstrapTrust, CommitAuthInput, clone_secret_bytes,
    compute_bootstrap_hmac, generate_cluster_nonce, verify_commit_hmac,
};
use crate::discovery::provider::{
    ClusterMembership, DiscoveryProvider, DiscoveryRequest, PeerDescriptor,
};
use crate::discovery::seed_codec::encode_wire_peers;
use crate::discovery::seed_wire::{
    BootstrapChannel, SeedMessage, encode_peer_addr, read_seed_message, write_seed_message,
};
use crate::rank::Rank;

const RETRY_DELAY: Duration = Duration::from_millis(25);
const MAX_DISCOVERY_TIMEOUT: Duration = Duration::from_secs(365 * 24 * 60 * 60);

/// Injectable async connector producing a [`BootstrapChannel`] to a seed coordinator.
pub trait BootstrapConnector: Send + Sync {
    /// Opens a fresh bidirectional bootstrap channel.
    fn connect(&self) -> BoxFuture<'_, Result<Box<dyn BootstrapChannel>>>;
}

struct TcpConnector {
    addr: SocketAddr,
}

impl BootstrapConnector for TcpConnector {
    fn connect(&self) -> BoxFuture<'_, Result<Box<dyn BootstrapChannel>>> {
        let addr = self.addr;
        Box::pin(async move {
            let stream =
                TcpStream::connect(addr)
                    .await
                    .map_err(|err| NexarError::ConnectionFailed {
                        target: addr.to_string(),
                        message: err.to_string(),
                    })?;
            Ok(Box::new(stream) as Box<dyn BootstrapChannel>)
        })
    }
}

/// Worker-side [`DiscoveryProvider`] authenticating against a [`crate::discovery::SeedServer`].
pub struct SeedDiscovery {
    connector: Arc<dyn BootstrapConnector>,
    token: SecretBytes,
    key_alg: KeyAlgorithm,
    server_name: String,
    io_timeout: Duration,
}

impl SeedDiscovery {
    /// Creates a [`SeedDiscovery`] connecting to a TCP [`crate::discovery::BoundSeedServer`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `trust` is not
    /// [`BootstrapTrust::InsecureBootstrapToken`] or `io_timeout` is zero.
    pub fn tcp(
        seed_addr: SocketAddr,
        trust: &BootstrapTrust,
        server_name: impl Into<String>,
        io_timeout: Duration,
    ) -> Result<Self> {
        Self::with_connector(
            Arc::new(TcpConnector { addr: seed_addr }),
            trust,
            server_name,
            io_timeout,
        )
    }

    /// Creates a [`SeedDiscovery`] backed by a custom [`BootstrapConnector`].
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `trust` is not
    /// [`BootstrapTrust::InsecureBootstrapToken`] or `io_timeout` is zero.
    pub fn with_connector(
        connector: Arc<dyn BootstrapConnector>,
        trust: &BootstrapTrust,
        server_name: impl Into<String>,
        io_timeout: Duration,
    ) -> Result<Self> {
        let (token, key_alg) = match trust {
            BootstrapTrust::InsecureBootstrapToken { token, key_alg, .. } => {
                (clone_secret_bytes(token), *key_alg)
            }
            BootstrapTrust::ExplicitCa { .. } | BootstrapTrust::PinnedSpki { .. } => {
                return Err(NexarError::InvalidConfig(
                    "SeedDiscovery requires BootstrapTrust::InsecureBootstrapToken".into(),
                ));
            }
        };
        if io_timeout.is_zero() {
            return Err(NexarError::InvalidConfig(
                "SeedDiscovery io_timeout must be greater than zero".into(),
            ));
        }
        Ok(Self {
            connector,
            token,
            key_alg,
            server_name: server_name.into(),
            io_timeout,
        })
    }

    async fn connect_with_retry(&self, deadline: Instant) -> Result<Box<dyn BootstrapChannel>> {
        loop {
            let budget = remaining_budget(deadline, "seed_connect")?;
            let attempt = tokio::time::timeout(budget, self.connector.connect())
                .await
                .map_err(|_| NexarError::Timeout {
                    stage: "seed_connect",
                    timeout_ms: u64::try_from(budget.as_millis()).unwrap_or(u64::MAX),
                })?;
            match attempt {
                Ok(chan) => return Ok(chan),
                Err(err) if err.is_retryable() => {
                    let retry_at = Instant::now().checked_add(RETRY_DELAY);
                    if retry_at.is_some_and(|at| at < deadline) {
                        tokio::time::sleep(RETRY_DELAY).await;
                    } else {
                        return Err(err);
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }
}

impl DiscoveryProvider for SeedDiscovery {
    /// Enrolls with the seed server and returns cluster membership.
    ///
    /// Generates a fresh ephemeral worker keypair per join rather than reusing
    /// `req.local_peer_id`.
    fn discover<'a>(
        &'a self,
        req: &'a DiscoveryRequest,
    ) -> BoxFuture<'a, Result<ClusterMembership>> {
        Box::pin(async move {
            let capped = req.timeout.min(MAX_DISCOVERY_TIMEOUT);
            let deadline = Instant::now()
                .checked_add(capped)
                .unwrap_or_else(|| Instant::now() + MAX_DISCOVERY_TIMEOUT);
            let (key_pkcs8_der, spki_der) = generate_worker_keypair(self.key_alg)?;
            let advertise_addr = encode_peer_addr(&req.local_addr)?;
            let mut channel = self.connect_with_retry(deadline).await?;

            let read_budget = self
                .io_timeout
                .min(remaining_budget(deadline, "seed_challenge")?);
            let (cluster_nonce, ca_cert_der) =
                match read_seed_message(&mut channel, read_budget).await? {
                    SeedMessage::Challenge {
                        cluster_id,
                        cluster_nonce,
                        ca_cert_der,
                        ..
                    } => {
                        if cluster_id != req.cluster_id {
                            return Err(NexarError::AuthFailed(format!(
                                "seed cluster_id mismatch: expected '{}', got '{cluster_id}'",
                                req.cluster_id
                            )));
                        }
                        (cluster_nonce, ca_cert_der)
                    }
                    SeedMessage::JoinReject { reason } => {
                        return Err(NexarError::AuthFailed(reason));
                    }
                    _ => {
                        return Err(NexarError::DecodeFailed(
                            "expected Challenge from seed server".into(),
                        ));
                    }
                };

            let worker_nonce = generate_cluster_nonce()?;
            let rank_hint = req.preferred_rank.map(Rank::get);
            let auth_tag = compute_bootstrap_hmac(
                &self.token,
                BootstrapAuthInput {
                    cluster_id: &req.cluster_id,
                    cluster_nonce: &cluster_nonce,
                    worker_nonce: &worker_nonce,
                    ca_cert_der: &ca_cert_der,
                    worker_spki_der: &spki_der,
                    rank_hint,
                    advertise_addr: &advertise_addr,
                    server_name: &self.server_name,
                    key_alg: self.key_alg,
                },
            )?;

            let write_budget = self
                .io_timeout
                .min(remaining_budget(deadline, "seed_join_request")?);
            write_seed_message(
                &mut channel,
                &SeedMessage::JoinRequest {
                    cluster_id: req.cluster_id.clone(),
                    worker_nonce,
                    rank_hint,
                    advertise_addr,
                    server_name: self.server_name.clone(),
                    key_alg: self.key_alg,
                    spki_der: spki_der.clone(),
                    auth_tag: auth_tag.to_vec(),
                },
                write_budget,
            )
            .await?;

            let commit_budget = remaining_budget(deadline, "seed_join_commit")?;
            let (assigned_rank, world_size, leaf_cert_der, commit_ca_der, wire_peers, commit_mac) =
                match read_seed_message(&mut channel, commit_budget).await? {
                    SeedMessage::JoinCommit {
                        assigned_rank,
                        world_size,
                        leaf_cert_der,
                        ca_cert_der: commit_ca_der,
                        peers,
                        commit_mac,
                    } => (
                        assigned_rank,
                        world_size,
                        leaf_cert_der,
                        commit_ca_der,
                        peers,
                        commit_mac,
                    ),
                    SeedMessage::JoinReject { reason } => {
                        return Err(NexarError::AuthFailed(reason));
                    }
                    _ => {
                        return Err(NexarError::DecodeFailed(
                            "expected JoinCommit or JoinReject from seed server".into(),
                        ));
                    }
                };

            let encoded_peers = encode_wire_peers(&wire_peers)?;
            verify_commit_hmac(
                &self.token,
                CommitAuthInput {
                    cluster_id: &req.cluster_id,
                    cluster_nonce: &cluster_nonce,
                    worker_nonce: &worker_nonce,
                    assigned_rank: assigned_rank.get(),
                    world_size,
                    ca_cert_der: &commit_ca_der,
                    leaf_cert_der: &leaf_cert_der,
                    encoded_peers: &encoded_peers,
                },
                &commit_mac,
            )?;

            if commit_ca_der != ca_cert_der {
                return Err(NexarError::AuthFailed(
                    "seed CA certificate changed between Challenge and JoinCommit".into(),
                ));
            }
            if req.expected_world_size != 0 && req.expected_world_size != world_size {
                return Err(NexarError::InvalidConfig(format!(
                    "seed world_size {world_size} does not match expected {}",
                    req.expected_world_size
                )));
            }

            let limits = ResourceLimits::default();
            let ca_parsed = ParsedCertificate::parse_der(&ca_cert_der, &limits)?;
            let anchor = TrustAnchor::from_ca_cert(ca_parsed)?;
            let leaf_parsed = ParsedCertificate::parse_der(&leaf_cert_der, &limits)?;
            if leaf_parsed.spki_der() != spki_der.as_slice() {
                return Err(NexarError::AuthFailed(
                    "issued leaf certificate SPKI does not match worker key".into(),
                ));
            }

            let identity = Arc::new(TlsIdentity::from_pkcs8(
                vec![leaf_cert_der],
                &key_pkcs8_der,
            )?);
            let revocation = Arc::new(RevocationHub::empty());
            let verifier = Arc::new(
                PeerIdentityVerifier::new(
                    TrustPolicy::PrivateCa {
                        anchors: vec![anchor],
                    },
                    limits,
                )?
                .with_crl_store(revocation.crl_store()),
            );
            let tls_config = Arc::new(TlsConfig::new(identity, verifier, revocation));

            let peers: Vec<PeerDescriptor> = wire_peers.into_iter().map(Into::into).collect();
            ClusterMembership::new(
                req.cluster_id.clone(),
                world_size,
                assigned_rank,
                peers,
                tls_config,
            )
        })
    }
}

fn remaining_budget(deadline: Instant, stage: &'static str) -> Result<Duration> {
    let now = Instant::now();
    if now >= deadline {
        return Err(NexarError::Timeout {
            stage,
            timeout_ms: 0,
        });
    }
    Ok(deadline.duration_since(now))
}

fn generate_worker_keypair(key_alg: KeyAlgorithm) -> Result<(SecretBytes, Vec<u8>)> {
    let mut provider = SoftwareKeyProvider::new();
    let key_id = KeyId::new("cluster-worker")?;
    provider.generate_key(
        key_id.clone(),
        key_alg,
        KeyCapabilities::new([KeyUsage::Sign, KeyUsage::Verify]).with_exportable(true),
    )?;
    let key_pkcs8 = provider.export_pkcs8_der(&key_id)?;
    let spki_der = provider.signer(&key_id)?.public_key()?.to_spki_der()?;
    Ok((key_pkcs8, spki_der))
}
