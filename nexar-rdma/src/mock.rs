//! Deterministic loopback [`RdmaDevice`] pair enforcing QP lifecycle and MR checks.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;
use nexar_core::{NexarError, Result};

use crate::device::{PortInfo, QpHandle, RdmaDevice};
use crate::state::{CqEntry, CqStatus, MrHandle, QpState, RdmaEndpointInfo};

const LOOPBACK_MTU: u32 = 4096;

struct LoopbackShared {
    a_to_b: VecDeque<(u64, Bytes)>,
    b_to_a: VecDeque<(u64, Bytes)>,
    closed_a: bool,
    closed_b: bool,
}

struct PendingRecv {
    wr_id: u64,
    tag: u64,
    max_len: usize,
}

struct MockQp {
    state: QpState,
    remote: Option<RdmaEndpointInfo>,
    pending_recvs: VecDeque<PendingRecv>,
    cqe_queue: VecDeque<CqEntry>,
}

/// Deterministic in-memory RDMA endpoint paired with a sibling [`LoopbackRdmaDevice`].
pub struct LoopbackRdmaDevice {
    name: String,
    is_side_a: bool,
    shared: Arc<Mutex<LoopbackShared>>,
    next_id: Mutex<u64>,
    mrs: Mutex<BTreeMap<u64, MrHandle>>,
    qps: Mutex<BTreeMap<u64, MockQp>>,
    closed: AtomicBool,
}

/// Creates a connected pair of deterministic [`LoopbackRdmaDevice`] instances.
#[must_use]
pub fn loopback_pair(
    name_a: impl Into<String>,
    name_b: impl Into<String>,
) -> (LoopbackRdmaDevice, LoopbackRdmaDevice) {
    let shared = Arc::new(Mutex::new(LoopbackShared {
        a_to_b: VecDeque::new(),
        b_to_a: VecDeque::new(),
        closed_a: false,
        closed_b: false,
    }));
    let a = LoopbackRdmaDevice {
        name: name_a.into(),
        is_side_a: true,
        shared: Arc::clone(&shared),
        next_id: Mutex::new(1),
        mrs: Mutex::new(BTreeMap::new()),
        qps: Mutex::new(BTreeMap::new()),
        closed: AtomicBool::new(false),
    };
    let b = LoopbackRdmaDevice {
        name: name_b.into(),
        is_side_a: false,
        shared,
        next_id: Mutex::new(100_000),
        mrs: Mutex::new(BTreeMap::new()),
        qps: Mutex::new(BTreeMap::new()),
        closed: AtomicBool::new(false),
    };
    (a, b)
}

impl LoopbackRdmaDevice {
    fn alloc_id(&self) -> u64 {
        let mut guard = self.next_id.lock().unwrap_or_else(PoisonError::into_inner);
        let id = *guard;
        *guard = guard.wrapping_add(1);
        id
    }

    fn check_mr(&self, mr: MrHandle, len: usize) -> Result<()> {
        let mrs = self.mrs.lock().unwrap_or_else(PoisonError::into_inner);
        let registered = mrs
            .get(&mr.id)
            .ok_or_else(|| NexarError::InvalidConfig(format!("unregistered MR id {}", mr.id)))?;
        if registered.lkey != mr.lkey || registered.rkey != mr.rkey {
            return Err(NexarError::InvalidConfig(format!(
                "MR key mismatch for id {}",
                mr.id
            )));
        }
        if len > registered.len {
            return Err(NexarError::FrameTooLarge {
                len: u64::try_from(len).unwrap_or(u64::MAX),
                max: u64::try_from(registered.len).unwrap_or(u64::MAX),
            });
        }
        Ok(())
    }
}

fn match_pending_recvs(shared: &Mutex<LoopbackShared>, is_side_a: bool, qp: &mut MockQp) {
    let mut shared = shared.lock().unwrap_or_else(PoisonError::into_inner);
    let inbound = if is_side_a {
        &mut shared.b_to_a
    } else {
        &mut shared.a_to_b
    };
    let mut idx = 0usize;
    while idx < qp.pending_recvs.len() {
        let tag = match qp.pending_recvs.get(idx) {
            Some(req) => req.tag,
            None => break,
        };
        if let Some(pos) = inbound.iter().position(|(t, _)| *t == tag) {
            let req = qp.pending_recvs.remove(idx);
            let msg = inbound.remove(pos);
            if let (Some(req), Some((_, payload))) = (req, msg) {
                let byte_len = payload.len();
                let entry = if byte_len > req.max_len {
                    CqEntry {
                        wr_id: req.wr_id,
                        tag: req.tag,
                        status: CqStatus::LengthError,
                        byte_len,
                        payload: None,
                    }
                } else {
                    CqEntry {
                        wr_id: req.wr_id,
                        tag: req.tag,
                        status: CqStatus::Success,
                        byte_len,
                        payload: Some(payload),
                    }
                };
                qp.cqe_queue.push_back(entry);
            }
        } else {
            idx = idx.saturating_add(1);
        }
    }
}

impl RdmaDevice for LoopbackRdmaDevice {
    fn device_name(&self) -> &str {
        &self.name
    }

    fn query_port(&self, port_num: u8) -> Result<PortInfo> {
        if port_num == 0 {
            return Err(NexarError::InvalidConfig(
                "RDMA port_num must be greater than zero".into(),
            ));
        }
        let side_byte = if self.is_side_a { 1u8 } else { 2u8 };
        Ok(PortInfo {
            port_num,
            lid: u16::from(side_byte),
            gid: [
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 127, 0, 0, side_byte,
            ],
            mtu: LOOPBACK_MTU,
            active: !self.closed.load(Ordering::Acquire),
        })
    }

    fn register_mr(&self, len: usize) -> Result<MrHandle> {
        if self.closed.load(Ordering::Acquire) {
            return Err(NexarError::Closed);
        }
        if len == 0 {
            return Err(NexarError::InvalidConfig(
                "MR length must be greater than zero".into(),
            ));
        }
        let id = self.alloc_id();
        let key = u32::try_from(id & 0xFFFF_FFFF).unwrap_or(1);
        let mr = MrHandle {
            id,
            lkey: key.wrapping_mul(3).wrapping_add(1),
            rkey: key.wrapping_mul(5).wrapping_add(2),
            len,
        };
        let mut mrs = self.mrs.lock().unwrap_or_else(PoisonError::into_inner);
        mrs.insert(id, mr);
        Ok(mr)
    }

    fn deregister_mr(&self, mr: MrHandle) -> Result<()> {
        let mut mrs = self.mrs.lock().unwrap_or_else(PoisonError::into_inner);
        mrs.remove(&mr.id)
            .map(|_| ())
            .ok_or_else(|| NexarError::InvalidConfig(format!("unknown MR id {}", mr.id)))
    }

    fn create_qp(&self) -> Result<QpHandle> {
        if self.closed.load(Ordering::Acquire) {
            return Err(NexarError::Closed);
        }
        let id = self.alloc_id();
        let qp_num = u32::try_from(id & 0x00FF_FFFF).unwrap_or(1);
        let handle = QpHandle { id, qp_num };
        let mut qps = self.qps.lock().unwrap_or_else(PoisonError::into_inner);
        qps.insert(
            id,
            MockQp {
                state: QpState::Reset,
                remote: None,
                pending_recvs: VecDeque::new(),
                cqe_queue: VecDeque::new(),
            },
        );
        Ok(handle)
    }

    fn transition_qp(
        &self,
        qp: QpHandle,
        target: QpState,
        remote: Option<&RdmaEndpointInfo>,
    ) -> Result<QpState> {
        let mut qps = self.qps.lock().unwrap_or_else(PoisonError::into_inner);
        let entry = qps
            .get_mut(&qp.id)
            .ok_or_else(|| NexarError::InvalidConfig(format!("unknown QP id {}", qp.id)))?;
        let next = entry.state.transition_to(target)?;
        if matches!(target, QpState::Reset) {
            entry.remote = None;
            entry.pending_recvs.clear();
            entry.cqe_queue.clear();
            entry.state = next;
            return Ok(next);
        }
        if matches!(target, QpState::Rtr) && remote.is_none() {
            return Err(NexarError::InvalidConfig(
                "transitioning QP to Rtr requires remote RdmaEndpointInfo".into(),
            ));
        }
        if let Some(info) = remote {
            entry.remote = Some(*info);
        }
        entry.state = next;
        Ok(next)
    }

    fn post_send(&self, qp: QpHandle, mr: MrHandle, tag: u64, data: Bytes) -> Result<u64> {
        if self.closed.load(Ordering::Acquire) {
            return Err(NexarError::Closed);
        }
        self.check_mr(mr, data.len())?;
        let mut qps = self.qps.lock().unwrap_or_else(PoisonError::into_inner);
        let entry = qps
            .get_mut(&qp.id)
            .ok_or_else(|| NexarError::InvalidConfig(format!("unknown QP id {}", qp.id)))?;
        if !entry.state.is_ready_to_send() {
            return Err(NexarError::InvalidConfig(format!(
                "QP {} cannot send in state {:?}",
                qp.id, entry.state
            )));
        }
        let byte_len = data.len();
        {
            let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            if self.is_side_a {
                if shared.closed_a {
                    return Err(NexarError::Closed);
                }
                shared.a_to_b.push_back((tag, data));
            } else {
                if shared.closed_b {
                    return Err(NexarError::Closed);
                }
                shared.b_to_a.push_back((tag, data));
            }
        }
        let wr_id = self.alloc_id();
        entry.cqe_queue.push_back(CqEntry {
            wr_id,
            tag,
            status: CqStatus::Success,
            byte_len,
            payload: None,
        });
        Ok(wr_id)
    }

    fn post_recv(&self, qp: QpHandle, mr: MrHandle, tag: u64, max_len: usize) -> Result<u64> {
        if self.closed.load(Ordering::Acquire) {
            return Err(NexarError::Closed);
        }
        self.check_mr(mr, max_len)?;
        let mut qps = self.qps.lock().unwrap_or_else(PoisonError::into_inner);
        if self.closed.load(Ordering::Acquire) {
            return Err(NexarError::Closed);
        }
        let entry = qps
            .get_mut(&qp.id)
            .ok_or_else(|| NexarError::InvalidConfig(format!("unknown QP id {}", qp.id)))?;
        if !entry.state.is_ready_to_recv() {
            return Err(NexarError::InvalidConfig(format!(
                "QP {} cannot recv in state {:?}",
                qp.id, entry.state
            )));
        }
        let wr_id = self.alloc_id();
        entry.pending_recvs.push_back(PendingRecv {
            wr_id,
            tag,
            max_len,
        });
        Ok(wr_id)
    }

    fn poll_cq(&self, qp: QpHandle) -> Result<Option<CqEntry>> {
        let mut qps = self.qps.lock().unwrap_or_else(PoisonError::into_inner);
        let entry = qps
            .get_mut(&qp.id)
            .ok_or_else(|| NexarError::InvalidConfig(format!("unknown QP id {}", qp.id)))?;
        match_pending_recvs(&self.shared, self.is_side_a, entry);
        Ok(entry.cqe_queue.pop_front())
    }

    fn shutdown(&self) -> Result<()> {
        self.closed.store(true, Ordering::Release);
        {
            let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            if self.is_side_a {
                shared.closed_a = true;
            } else {
                shared.closed_b = true;
            }
        }
        let mut qps = self.qps.lock().unwrap_or_else(PoisonError::into_inner);
        for qp in qps.values_mut() {
            while let Some(req) = qp.pending_recvs.pop_front() {
                qp.cqe_queue.push_back(CqEntry {
                    wr_id: req.wr_id,
                    tag: req.tag,
                    status: CqStatus::Flushed,
                    byte_len: 0,
                    payload: None,
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn bring_up(dev: &LoopbackRdmaDevice) -> (QpHandle, MrHandle) {
        let port = dev.query_port(1).unwrap();
        let mr = dev.register_mr(1024).unwrap();
        let qp = dev.create_qp().unwrap();
        assert_eq!(
            dev.transition_qp(qp, QpState::Init, None).unwrap(),
            QpState::Init
        );
        let remote = RdmaEndpointInfo {
            qp_num: qp.qp_num,
            lid: port.lid,
            gid: port.gid,
            psn: 1,
            rkey: mr.rkey,
            vaddr: mr.id,
            mtu: port.mtu,
        };
        assert!(dev.transition_qp(qp, QpState::Rtr, None).is_err());
        assert_eq!(
            dev.transition_qp(qp, QpState::Rtr, Some(&remote)).unwrap(),
            QpState::Rtr
        );
        assert_eq!(
            dev.transition_qp(qp, QpState::Rts, Some(&remote)).unwrap(),
            QpState::Rts
        );
        (qp, mr)
    }

    #[test]
    fn loopback_enforces_mr_and_matches_tags_out_of_order() {
        let (a, b) = loopback_pair("a", "b");
        let (qp_a, mr_a) = bring_up(&a);
        let (qp_b, mr_b) = bring_up(&b);

        let fake_mr = MrHandle {
            id: 999_999,
            lkey: 1,
            rkey: 2,
            len: 1024,
        };
        assert!(
            a.post_send(qp_a, fake_mr, 1, Bytes::from_static(b"x"))
                .is_err()
        );

        a.post_send(qp_a, mr_a, 20, Bytes::from_static(b"second"))
            .unwrap();
        a.post_send(qp_a, mr_a, 10, Bytes::from_static(b"first"))
            .unwrap();

        let r1 = b.post_recv(qp_b, mr_b, 10, 64).unwrap();
        let c1 = b.poll_cq(qp_b).unwrap().unwrap();
        assert_eq!(c1.wr_id, r1);
        assert_eq!(c1.payload.unwrap(), Bytes::from_static(b"first"));

        let r2 = b.post_recv(qp_b, mr_b, 20, 64).unwrap();
        let c2 = b.poll_cq(qp_b).unwrap().unwrap();
        assert_eq!(c2.wr_id, r2);
        assert_eq!(c2.payload.unwrap(), Bytes::from_static(b"second"));

        let r_too_small = b.post_recv(qp_b, mr_b, 30, 2).unwrap();
        a.post_send(qp_a, mr_a, 30, Bytes::from_static(b"toolong"))
            .unwrap();
        let c3 = b.poll_cq(qp_b).unwrap().unwrap();
        assert_eq!(c3.wr_id, r_too_small);
        assert_eq!(c3.status, CqStatus::LengthError);
    }
}
