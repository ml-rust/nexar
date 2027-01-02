//! Internal priority queues, strict preemption, and WDRR dispatch state for [`OutboundScheduler`](crate::scheduler::OutboundScheduler).

use std::collections::VecDeque;

use nexar_core::{MAX_URGENCY, Priority, TrafficClass};
use tokio::sync::oneshot;

use crate::scheduler::SchedulerConfig;

pub(crate) const NUM_TIERS: usize = (MAX_URGENCY as usize) + 1;
pub(crate) const STRICT_TIERS: usize = 2;
pub(crate) const WDRR_TIER_COUNT: usize = NUM_TIERS - STRICT_TIERS;

pub(crate) struct Waiter {
    pub(crate) id: u64,
    pub(crate) class: TrafficClass,
    pub(crate) bytes: u64,
    pub(crate) tx: oneshot::Sender<()>,
}

pub(crate) struct SchedulerState {
    pub(crate) inflight_bytes: u64,
    pub(crate) next_waiter_id: u64,
    pub(crate) closed: bool,
    pub(crate) queues: [VecDeque<Waiter>; NUM_TIERS],
    deficits: [u128; WDRR_TIER_COUNT],
    wdrr_cursor: usize,
    wdrr_credited: bool,
}

enum GrantResult {
    Empty,
    InsufficientBudget,
    Granted,
    Cancelled,
}

impl SchedulerState {
    pub(crate) fn new() -> Self {
        Self {
            inflight_bytes: 0,
            next_waiter_id: 0,
            closed: false,
            queues: std::array::from_fn(|_| VecDeque::new()),
            deficits: [0; WDRR_TIER_COUNT],
            wdrr_cursor: 0,
            wdrr_credited: false,
        }
    }

    pub(crate) fn has_waiting_strict(&self, up_to_exclusive: usize) -> bool {
        self.queues
            .iter()
            .take(up_to_exclusive)
            .any(|q| !q.is_empty())
    }

    pub(crate) fn has_any_waiting(&self) -> bool {
        self.queues.iter().any(|q| !q.is_empty())
    }

    pub(crate) fn waiting_count(&self) -> usize {
        self.queues.iter().map(VecDeque::len).sum()
    }

    pub(crate) fn tier_is_empty(&self, tier: usize) -> bool {
        self.queues.get(tier).is_none_or(VecDeque::is_empty)
    }

    pub(crate) fn reset_deficit_if_empty(&mut self, tier: usize) {
        if tier >= STRICT_TIERS && self.tier_is_empty(tier) {
            let offset = tier - STRICT_TIERS;
            if let Some(deficit) = self.deficits.get_mut(offset) {
                *deficit = 0;
            }
            if self.wdrr_cursor == offset {
                self.wdrr_credited = false;
            }
        }
    }

    fn grant_front(&mut self, tier: usize, max_inflight: u64) -> GrantResult {
        let Some(queue) = self.queues.get_mut(tier) else {
            return GrantResult::Empty;
        };
        let Some(front) = queue.front() else {
            return GrantResult::Empty;
        };
        let available = max_inflight.saturating_sub(self.inflight_bytes);
        if front.bytes > available {
            return GrantResult::InsufficientBudget;
        }
        let Some(waiter) = queue.pop_front() else {
            return GrantResult::Empty;
        };
        if waiter.tx.send(()).is_ok() {
            self.inflight_bytes = self.inflight_bytes.saturating_add(waiter.bytes);
            GrantResult::Granted
        } else {
            GrantResult::Cancelled
        }
    }

    pub(crate) fn dispatch(&mut self, cfg: &SchedulerConfig, ref_weight: u128, base_quantum: u128) {
        if self.closed {
            return;
        }
        loop {
            // Strict tiers 0 (CRITICAL) and 1 (CONTROL) always preempt lower tiers.
            let mut strict_blocked = false;
            let mut strict_granted = false;
            for tier in 0..STRICT_TIERS {
                match self.grant_front(tier, cfg.max_inflight_bytes) {
                    GrantResult::Empty => {}
                    GrantResult::InsufficientBudget => {
                        strict_blocked = true;
                        break;
                    }
                    GrantResult::Granted | GrantResult::Cancelled => {
                        strict_granted = true;
                        break;
                    }
                }
            }
            if strict_granted {
                continue;
            }
            if strict_blocked || !self.dispatch_wdrr_step(cfg, ref_weight, base_quantum) {
                break;
            }
        }
    }

    fn dispatch_wdrr_step(
        &mut self,
        cfg: &SchedulerConfig,
        ref_weight: u128,
        base_quantum: u128,
    ) -> bool {
        let mut skipped = 0usize;
        while skipped < WDRR_TIER_COUNT {
            let offset = self.wdrr_cursor;
            let tier = STRICT_TIERS + offset;
            let front_info = self
                .queues
                .get(tier)
                .and_then(VecDeque::front)
                .map(|w| (w.class, w.bytes));

            let Some((class, bytes)) = front_info else {
                self.reset_and_advance(offset);
                skipped += 1;
                continue;
            };

            if !self.wdrr_credited {
                let q = tier_quantum(tier, base_quantum);
                if let Some(deficit) = self.deficits.get_mut(offset) {
                    *deficit = deficit.saturating_add(q);
                }
                self.wdrr_credited = true;
            }

            let cost = scaled_cost(bytes, class, &cfg.class_weights, ref_weight);
            let current_deficit = self.deficits.get(offset).copied().unwrap_or(0);
            if cost > current_deficit {
                self.wdrr_credited = false;
                self.wdrr_cursor = (offset + 1) % WDRR_TIER_COUNT;
                skipped += 1;
                continue;
            }

            match self.grant_front(tier, cfg.max_inflight_bytes) {
                GrantResult::Granted => {
                    if let Some(deficit) = self.deficits.get_mut(offset) {
                        *deficit = deficit.saturating_sub(cost);
                    }
                    if self.tier_is_empty(tier) {
                        self.reset_and_advance(offset);
                    }
                    return true;
                }
                GrantResult::Cancelled => {
                    if self.tier_is_empty(tier) {
                        self.reset_and_advance(offset);
                    }
                    return true;
                }
                GrantResult::InsufficientBudget => return false,
                GrantResult::Empty => {
                    self.reset_and_advance(offset);
                    skipped += 1;
                }
            }
        }

        self.fast_forward_deficits(cfg, ref_weight, base_quantum)
    }

    fn reset_and_advance(&mut self, offset: usize) {
        if let Some(deficit) = self.deficits.get_mut(offset) {
            *deficit = 0;
        }
        self.wdrr_credited = false;
        self.wdrr_cursor = (offset + 1) % WDRR_TIER_COUNT;
    }

    fn fast_forward_deficits(
        &mut self,
        cfg: &SchedulerConfig,
        ref_weight: u128,
        base_quantum: u128,
    ) -> bool {
        let mut best: Option<(usize, u128)> = None;
        for offset in 0..WDRR_TIER_COUNT {
            let tier = STRICT_TIERS + offset;
            let Some(front) = self.queues.get(tier).and_then(VecDeque::front) else {
                continue;
            };
            let cost = scaled_cost(front.bytes, front.class, &cfg.class_weights, ref_weight);
            let deficit = self.deficits.get(offset).copied().unwrap_or(0);
            let q = tier_quantum(tier, base_quantum).max(1);
            let rounds = cost.saturating_sub(deficit).div_ceil(q);
            best = Some(match best {
                Some((cur_off, cur_rounds)) if cur_rounds <= rounds => (cur_off, cur_rounds),
                _ => (offset, rounds),
            });
        }

        let Some((ready_offset, rounds)) = best else {
            return false;
        };
        for offset in 0..WDRR_TIER_COUNT {
            if self.tier_is_empty(STRICT_TIERS + offset) {
                continue;
            }
            let add = tier_quantum(STRICT_TIERS + offset, base_quantum).saturating_mul(rounds);
            if let Some(deficit) = self.deficits.get_mut(offset) {
                *deficit = deficit.saturating_add(add);
            }
        }
        self.wdrr_cursor = ready_offset;
        self.wdrr_credited = true;
        true
    }
}

fn tier_quantum(tier: usize, base_quantum: u128) -> u128 {
    let urgency = u8::try_from(tier).unwrap_or(MAX_URGENCY);
    let weight = Priority::new(urgency, true)
        .map(Priority::scheduler_weight)
        .unwrap_or(1);
    base_quantum.saturating_mul(u128::from(weight))
}

fn scaled_cost(
    bytes: u64,
    class: TrafficClass,
    class_weights: &[u16; TrafficClass::COUNT],
    ref_weight: u128,
) -> u128 {
    let weight = class_weights
        .get(class.as_index())
        .copied()
        .unwrap_or(1)
        .max(1);
    u128::from(bytes)
        .saturating_mul(ref_weight)
        .div_ceil(u128::from(weight))
}
