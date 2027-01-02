//! CLI parsing, latency statistics, RSS reading, temp dirs, and address helpers.

#![allow(dead_code)]

use std::net::{Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use nexar::core::{
    Capabilities, CodecFlags, DialTarget, FeatureFlags, PROTOCOL_VERSION, PeerAddr, TrafficClass,
};

/// DNS server name embedded in benchmark TLS certificates.
pub const SERVER_DNS: &str = "bench.nexar.local";

/// Result alias used across benchmark binaries.
pub type BenchResult<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Parsed CLI flags and environment overrides for Nexar benchmarks.
#[derive(Debug, Clone, Copy)]
pub struct BenchArgs {
    /// Whether `--quick` was passed for fast smoke runs.
    pub quick: bool,
    /// Session count for the fleet idle-RSS benchmark (`NEXAR_BENCH_SESSIONS`).
    pub sessions: usize,
    /// Stream size in MiB for the verified-stream benchmark (`NEXAR_BENCH_STREAM_MB`).
    pub stream_mb: usize,
    /// Optional explicit iteration override (`NEXAR_BENCH_ITERS`).
    pub iters: Option<usize>,
}

impl BenchArgs {
    /// Parses `--quick` from CLI args and numeric overrides from environment variables.
    ///
    /// Unknown flags (such as Cargo's `--bench`) are ignored.
    #[must_use]
    pub fn parse() -> Self {
        let quick = std::env::args().skip(1).any(|arg| arg == "--quick");
        let default_sessions = if quick { 500 } else { 1_000 };
        let default_stream_mb = if quick { 16 } else { 64 };
        let sessions = env_usize("NEXAR_BENCH_SESSIONS", default_sessions).max(1);
        let stream_mb = env_usize("NEXAR_BENCH_STREAM_MB", default_stream_mb).max(1);
        let iters = std::env::var("NEXAR_BENCH_ITERS")
            .ok()
            .and_then(|val| val.parse::<usize>().ok())
            .filter(|&n| n > 0);
        Self {
            quick,
            sessions,
            stream_mb,
            iters,
        }
    }

    /// Session count for the real-transport fleet idle-RSS benchmark (`NEXAR_BENCH_REAL_SESSIONS`).
    #[must_use]
    pub fn real_sessions(&self) -> usize {
        let default = if self.quick { 100 } else { 200 };
        env_usize("NEXAR_BENCH_REAL_SESSIONS", default).max(1)
    }

    /// Iteration count for unary RPC latency measurements.
    #[must_use]
    pub fn rpc_iters(&self) -> usize {
        self.iters.unwrap_or(if self.quick { 25 } else { 100 })
    }

    /// Iteration count for bulk throughput measurements.
    ///
    /// Ignores `NEXAR_BENCH_ITERS` because each bulk iteration transfers
    /// multi-megabyte payloads, so high overrides meant for RPC or ping loops
    /// would multiply benchmark runtime disproportionately.
    #[must_use]
    pub const fn bulk_iters(&self) -> usize {
        if self.quick { 2 } else { 5 }
    }

    /// Sample count for P0-under-P4 tail latency measurements.
    #[must_use]
    pub fn ping_iters(&self) -> usize {
        self.iters.unwrap_or(if self.quick { 30 } else { 100 })
    }

    /// Iteration count for 4-rank collective benchmarks.
    #[must_use]
    pub fn collective_iters(&self) -> usize {
        self.iters.unwrap_or(if self.quick { 4 } else { 12 })
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|val| val.parse::<usize>().ok())
        .unwrap_or(default)
}

/// Summary statistics computed from nanosecond latency samples.
#[derive(Debug, Clone, Copy)]
pub struct LatencyStats {
    /// 50th percentile (median) in nanoseconds.
    pub p50_ns: u64,
    /// 95th percentile in nanoseconds.
    pub p95_ns: u64,
    /// 99th percentile in nanoseconds.
    pub p99_ns: u64,
    /// Arithmetic mean in nanoseconds.
    pub mean_ns: f64,
    /// Minimum observed sample in nanoseconds.
    pub min_ns: u64,
    /// Maximum observed sample in nanoseconds.
    pub max_ns: u64,
}

impl LatencyStats {
    /// Sorts `samples_ns` and computes nearest-rank percentile statistics.
    ///
    /// Returns `None` if `samples_ns` is empty.
    #[must_use]
    pub fn from_samples(mut samples_ns: Vec<u64>) -> Option<Self> {
        if samples_ns.is_empty() {
            return None;
        }
        samples_ns.sort_unstable();
        let len = samples_ns.len();
        let min_ns = samples_ns.first().copied()?;
        let max_ns = samples_ns.last().copied()?;
        let sum: u128 = samples_ns.iter().map(|&v| u128::from(v)).sum();
        let mean_ns = sum as f64 / len as f64;
        Some(Self {
            p50_ns: percentile_sorted(&samples_ns, 50),
            p95_ns: percentile_sorted(&samples_ns, 95),
            p99_ns: percentile_sorted(&samples_ns, 99),
            mean_ns,
            min_ns,
            max_ns,
        })
    }
}

fn percentile_sorted(sorted: &[u64], pct: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = sorted
        .len()
        .saturating_sub(1)
        .saturating_mul(pct)
        .saturating_add(50)
        / 100;
    let clamped = idx.min(sorted.len().saturating_sub(1));
    sorted.get(clamped).copied().unwrap_or(0)
}

/// Reads the current process resident set size (`VmRSS`) in KiB on Linux.
///
/// Returns `None` on non-Linux platforms or if `/proc/self/status` cannot be parsed.
#[must_use]
pub fn read_vm_rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                return rest.split_whitespace().next()?.parse::<u64>().ok();
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Unique temporary directory under `std::env::temp_dir()` removed on `Drop`.
pub struct TempSocketDir {
    path: PathBuf,
}

impl TempSocketDir {
    /// Creates a uniquely named directory honoring `TMPDIR`.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if directory creation or permission tightening fails.
    pub fn new(prefix: &str) -> BenchResult<Self> {
        let seq = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("{prefix}-{}-{seq}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700))?;
        }
        Ok(Self { path })
    }

    /// Returns a socket file path inside this temporary directory.
    #[must_use]
    pub fn socket_path(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempSocketDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Returns `127.0.0.1:0` for ephemeral loopback binds.
#[must_use]
pub fn loopback_zero() -> SocketAddr {
    SocketAddr::from((Ipv4Addr::LOCALHOST, 0))
}

/// Extracts a [`SocketAddr`] from a [`PeerAddr`].
#[must_use]
pub fn extract_socket_addr(addr: &PeerAddr) -> Option<SocketAddr> {
    match addr {
        PeerAddr::Socket(sock) => Some(*sock),
        _ => None,
    }
}

/// Builds a [`DialTarget::Socket`] targeting [`SERVER_DNS`].
#[must_use]
pub fn target_for(addr: SocketAddr) -> DialTarget {
    DialTarget::Socket {
        addr,
        server_name: SERVER_DNS.to_owned(),
    }
}

/// Builds benchmark [`Capabilities`] with the supplied transport and compression masks.
#[must_use]
pub fn bench_caps(transport_mask: u32, compression_mask: u16) -> Capabilities {
    Capabilities {
        protocol_min: 1,
        protocol_max: PROTOCOL_VERSION,
        feature_flags: FeatureFlags::DATAGRAMS | FeatureFlags::CLASS_ISOLATION,
        max_frame_bytes: 32 * 1024 * 1024,
        max_concurrent_streams: 256,
        max_datagram_bytes: 1200,
        traffic_class: TrafficClass::Control,
        transport_mask,
        codec_mask: CodecFlags::RAW_BYTES,
        compression_mask,
    }
}
