//! Pure-Rust Linux `/dev/infiniband/uverbs*` and sysfs discovery boundary.

use std::path::PathBuf;

use bytes::Bytes;
use nexar_core::{NexarError, Result};

use crate::device::{PortInfo, QpHandle, RdmaDevice};
use crate::state::{CqEntry, MrHandle, QpState, RdmaEndpointInfo};

/// Metadata discovered for a Linux RDMA `uverbs` character device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UverbsDeviceInfo {
    /// HCA name resolved from `/sys/class/infiniband_verbs/uverbsN/ibdev`.
    pub name: String,
    /// Character device node path (for example `/dev/infiniband/uverbs0`).
    pub uverbs_path: PathBuf,
    /// Sysfs directory path for this device (never the parent class directory).
    pub sysfs_path: PathBuf,
    /// Number of ports reported under `sysfs_path/ports`.
    pub ports: u8,
    /// Optional device node GUID read from `sysfs_path/node_guid`.
    pub node_guid: Option<String>,
}

/// Discovers Linux RDMA `uverbs` devices without invoking C libraries or `bindgen`.
///
/// Returns `Ok(Vec::new())` on Linux hosts where `/dev/infiniband` does not exist or contains
/// no `uverbsN` nodes. Permission and unexpected I/O errors are returned as [`NexarError::Io`].
///
/// # Errors
///
/// Returns [`NexarError::Unsupported`] on non-Linux platforms, or [`NexarError::Io`] on
/// unexpected directory read errors.
pub fn discover_devices() -> Result<Vec<UverbsDeviceInfo>> {
    #[cfg(target_os = "linux")]
    {
        discover_devices_in(
            std::path::Path::new("/dev/infiniband"),
            std::path::Path::new("/sys/class/infiniband_verbs"),
            std::path::Path::new("/sys/class/infiniband"),
        )
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err(NexarError::Unsupported {
            feature: "linux-uverbs",
        })
    }
}

#[cfg(any(target_os = "linux", test))]
fn is_valid_uverbs_name(name: &str) -> bool {
    let Some(suffix) = name.strip_prefix("uverbs") else {
        return false;
    };
    !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit())
}

#[cfg(any(target_os = "linux", test))]
fn discover_devices_in(
    dev_dir: &std::path::Path,
    verbs_dir: &std::path::Path,
    ib_sysfs_dir: &std::path::Path,
) -> Result<Vec<UverbsDeviceInfo>> {
    let read = match std::fs::read_dir(dev_dir) {
        Ok(iter) => iter,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(NexarError::Io(err)),
    };

    let mut uverbs_nodes = Vec::new();
    for entry in read {
        let entry = entry?;
        let file_name = entry.file_name();
        let name = file_name.to_string_lossy();
        if is_valid_uverbs_name(&name) {
            uverbs_nodes.push((name.into_owned(), entry.path()));
        }
    }
    uverbs_nodes.sort_by(|a, b| a.0.cmp(&b.0));

    let mut devices = Vec::with_capacity(uverbs_nodes.len());
    for (uverbs_name, uverbs_path) in uverbs_nodes {
        let verb_entry_dir = verbs_dir.join(&uverbs_name);
        let (name, sysfs_path) = match read_trimmed_file(&verb_entry_dir.join("ibdev")) {
            Some(hca_name) => (hca_name.clone(), ib_sysfs_dir.join(hca_name)),
            None => (uverbs_name, verb_entry_dir),
        };
        let ports = count_ports(&sysfs_path)?;
        let node_guid = read_trimmed_file(&sysfs_path.join("node_guid"));
        devices.push(UverbsDeviceInfo {
            name,
            uverbs_path,
            sysfs_path,
            ports,
            node_guid,
        });
    }
    Ok(devices)
}

#[cfg(any(target_os = "linux", test))]
fn count_ports(sysfs_path: &std::path::Path) -> Result<u8> {
    let ports_dir = sysfs_path.join("ports");
    let entries = match std::fs::read_dir(ports_dir) {
        Ok(iter) => iter,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(err) => return Err(NexarError::Io(err)),
    };
    let count = entries.filter_map(std::result::Result::ok).count();
    Ok(u8::try_from(count).unwrap_or(u8::MAX))
}

#[cfg(any(target_os = "linux", test))]
fn read_trimmed_file(path: &std::path::Path) -> Option<String> {
    let content = std::fs::read_to_string(path).ok()?;
    let trimmed = content.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

/// Pure-Rust Linux `uverbs` device handle boundary.
///
/// Retains the opened character device descriptor while alive. Kernel verb ioctl execution
/// is reported via [`NexarError::Unsupported`] until wired for a target hardware driver.
#[derive(Debug)]
pub struct UverbsDevice {
    info: UverbsDeviceInfo,
    #[cfg(target_os = "linux")]
    _file: std::fs::File,
}

impl UverbsDevice {
    /// Discovers and opens the requested RDMA `uverbs` device (or the first available device).
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::Unsupported`] when running on a non-Linux platform or when no
    /// RDMA hardware is present, [`NexarError::InvalidConfig`] when `name` is not found,
    /// or [`NexarError::Io`] if opening the character device fails.
    pub fn open(name: Option<&str>) -> Result<Self> {
        let devices = discover_devices()?;
        let Some(info) = select_device(devices, name)? else {
            return Err(NexarError::Unsupported {
                feature: "rdma-hardware",
            });
        };
        #[cfg(target_os = "linux")]
        {
            let file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&info.uverbs_path)?;
            Ok(Self { info, _file: file })
        }
        #[cfg(not(target_os = "linux"))]
        {
            Ok(Self { info })
        }
    }

    /// Returns metadata for the opened device.
    #[must_use]
    pub fn info(&self) -> &UverbsDeviceInfo {
        &self.info
    }
}

fn select_device(
    devices: Vec<UverbsDeviceInfo>,
    name: Option<&str>,
) -> Result<Option<UverbsDeviceInfo>> {
    if devices.is_empty() {
        return Ok(None);
    }
    match name {
        None => Ok(devices.into_iter().next()),
        Some(target) => devices
            .into_iter()
            .find(|d| d.name == target)
            .map(Some)
            .ok_or_else(|| NexarError::InvalidConfig(format!("RDMA device '{target}' not found"))),
    }
}

impl RdmaDevice for UverbsDevice {
    fn device_name(&self) -> &str {
        &self.info.name
    }

    fn query_port(&self, _port_num: u8) -> Result<PortInfo> {
        Err(NexarError::Unsupported {
            feature: "uverbs-ioctl-verbs",
        })
    }

    fn register_mr(&self, _len: usize) -> Result<MrHandle> {
        Err(NexarError::Unsupported {
            feature: "uverbs-ioctl-verbs",
        })
    }

    fn deregister_mr(&self, _mr: MrHandle) -> Result<()> {
        Err(NexarError::Unsupported {
            feature: "uverbs-ioctl-verbs",
        })
    }

    fn create_qp(&self) -> Result<QpHandle> {
        Err(NexarError::Unsupported {
            feature: "uverbs-ioctl-verbs",
        })
    }

    fn transition_qp(
        &self,
        _qp: QpHandle,
        _target: QpState,
        _remote: Option<&RdmaEndpointInfo>,
    ) -> Result<QpState> {
        Err(NexarError::Unsupported {
            feature: "uverbs-ioctl-verbs",
        })
    }

    fn post_send(&self, _qp: QpHandle, _mr: MrHandle, _tag: u64, _data: Bytes) -> Result<u64> {
        Err(NexarError::Unsupported {
            feature: "uverbs-ioctl-verbs",
        })
    }

    fn post_recv(&self, _qp: QpHandle, _mr: MrHandle, _tag: u64, _max_len: usize) -> Result<u64> {
        Err(NexarError::Unsupported {
            feature: "uverbs-ioctl-verbs",
        })
    }

    fn poll_cq(&self, _qp: QpHandle) -> Result<Option<CqEntry>> {
        Err(NexarError::Unsupported {
            feature: "uverbs-ioctl-verbs",
        })
    }

    fn shutdown(&self) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let base = std::env::var_os("TMPDIR")
                .map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir);
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = base.join(format!("nexar-rdma-{label}-{}-{nonce}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn uverbs_name_requires_ascii_digits() {
        assert!(is_valid_uverbs_name("uverbs0"));
        assert!(is_valid_uverbs_name("uverbs12"));
        assert!(!is_valid_uverbs_name("uverbs"));
        assert!(!is_valid_uverbs_name("uverbs_foo"));
        assert!(!is_valid_uverbs_name("uverbs0a"));
        assert!(!is_valid_uverbs_name("rdma_cm"));
    }

    #[test]
    fn discover_devices_resolves_ibdev_and_skips_invalid_names() {
        let root = TempDirGuard::new("disc");
        let missing = root.0.join("missing");
        assert!(
            discover_devices_in(&missing, &missing, &missing)
                .unwrap()
                .is_empty()
        );

        let dev_dir = root.0.join("dev");
        let verbs_dir = root.0.join("verbs");
        let ib_dir = root.0.join("ib");
        std::fs::create_dir_all(&dev_dir).unwrap();
        std::fs::create_dir_all(verbs_dir.join("uverbs0")).unwrap();
        std::fs::create_dir_all(verbs_dir.join("uverbs1")).unwrap();
        std::fs::write(verbs_dir.join("uverbs0").join("ibdev"), "mlx5_1\n").unwrap();
        std::fs::create_dir_all(ib_dir.join("mlx5_1").join("ports").join("1")).unwrap();
        std::fs::create_dir_all(ib_dir.join("mlx5_1").join("ports").join("2")).unwrap();
        std::fs::write(ib_dir.join("mlx5_1").join("node_guid"), "0011:2233:4455\n").unwrap();
        std::fs::write(dev_dir.join("uverbs0"), b"").unwrap();
        std::fs::write(dev_dir.join("uverbs1"), b"").unwrap();
        std::fs::write(dev_dir.join("uverbs_bak"), b"").unwrap();
        std::fs::write(dev_dir.join("rdma_cm"), b"").unwrap();

        let found = discover_devices_in(&dev_dir, &verbs_dir, &ib_dir).unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].name, "mlx5_1");
        assert_eq!(found[0].ports, 2);
        assert_eq!(found[0].sysfs_path, ib_dir.join("mlx5_1"));
        assert_eq!(found[0].node_guid.as_deref(), Some("0011:2233:4455"));

        assert_eq!(found[1].name, "uverbs1");
        assert_eq!(found[1].sysfs_path, verbs_dir.join("uverbs1"));
        assert_ne!(found[1].sysfs_path, ib_dir);
    }

    #[test]
    fn discover_devices_on_host_does_not_panic() {
        let res = discover_devices();
        #[cfg(target_os = "linux")]
        assert!(res.is_ok());
        #[cfg(not(target_os = "linux"))]
        assert!(matches!(
            res,
            Err(NexarError::Unsupported {
                feature: "linux-uverbs"
            })
        ));
    }
}
