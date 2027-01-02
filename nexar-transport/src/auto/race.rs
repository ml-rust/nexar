//! Happy Eyeballs staggered transport racing engine using `tokio::task::JoinSet`.

use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use nexar_core::{
    Connection, DialTarget, NexarError, Result, Transport, TransportKind, TransportProfile,
};
use tokio::task::JoinSet;
use tokio::time::Sleep;

type RaceOutput = (TransportKind, Result<Arc<dyn Connection>>);

/// Upper cap preventing `Instant::now() + duration` overflow inside Tokio timers.
const MAX_SAFE_TIMEOUT: Duration = Duration::from_secs(365 * 24 * 60 * 60);

struct RaceGuard {
    join_set: JoinSet<RaceOutput>,
    done: Arc<AtomicBool>,
}

impl RaceGuard {
    fn new() -> Self {
        Self {
            join_set: JoinSet::new(),
            done: Arc::new(AtomicBool::new(false)),
        }
    }

    fn finish_and_drain(&mut self) {
        self.done.store(true, Ordering::Release);
        self.join_set.abort_all();
        while let Some(res) = self.join_set.try_join_next() {
            if let Ok((_kind, Ok(extra))) = res {
                extra.close(0, "superseded by winning transport");
            }
        }
    }
}

impl Drop for RaceGuard {
    fn drop(&mut self) {
        self.finish_and_drain();
    }
}

/// Races `candidates` with per-step stagger delays, bounded by `dial_timeout`.
///
/// Each tuple pairs a transport with the delay waited after the previous candidate started.
/// Index `0` always launches immediately; any subsequent entry with a zero delay also launches
/// immediately. Non-auth failure launches the next candidate immediately. Any authentication error
/// aborts the race immediately without fallback.
///
/// # Errors
///
/// Returns [`NexarError::InvalidConfig`] when `candidates` is empty, [`NexarError::Timeout`] when
/// `dial_timeout` elapses, the auth error on immediate fail-fast, or the highest-priority error
/// when all candidates fail.
pub async fn race_candidates_staggered(
    candidates: &[(Arc<dyn Transport>, Duration)],
    target: DialTarget,
    profile: TransportProfile,
    dial_timeout: Duration,
) -> Result<(TransportKind, Arc<dyn Connection>)> {
    if candidates.is_empty() {
        return Err(NexarError::InvalidConfig(
            "auto_dial requires at least one transport candidate".into(),
        ));
    }
    let safe_timeout = clamp_duration(dial_timeout);
    let timeout_ms = u64::try_from(safe_timeout.as_millis()).unwrap_or(u64::MAX);
    tokio::time::timeout(safe_timeout, race_inner(candidates, target, profile))
        .await
        .map_err(|_| NexarError::Timeout {
            stage: "auto_dial",
            timeout_ms,
        })?
}

/// Races `candidates` with uniform stagger delay `stagger_delay`, bounded by `dial_timeout`.
///
/// # Errors
///
/// Returns any error from [`race_candidates_staggered`].
pub async fn race_candidates(
    candidates: &[Arc<dyn Transport>],
    target: DialTarget,
    profile: TransportProfile,
    stagger_delay: Duration,
    dial_timeout: Duration,
) -> Result<(TransportKind, Arc<dyn Connection>)> {
    let plan: Vec<(Arc<dyn Transport>, Duration)> = candidates
        .iter()
        .enumerate()
        .map(|(idx, transport)| {
            let delay = if idx == 0 {
                Duration::ZERO
            } else {
                stagger_delay
            };
            (Arc::clone(transport), delay)
        })
        .collect();
    race_candidates_staggered(&plan, target, profile, dial_timeout).await
}

/// Re-probes `primary` against `cached` with grace period `reprobe_grace`.
///
/// When `reprobe_grace` is zero, both transports launch concurrently at `t = 0`.
///
/// # Errors
///
/// Returns any error from [`race_candidates_staggered`].
pub async fn reprobe_cached(
    primary: Arc<dyn Transport>,
    cached: Arc<dyn Transport>,
    target: DialTarget,
    profile: TransportProfile,
    reprobe_grace: Duration,
    dial_timeout: Duration,
) -> Result<(TransportKind, Arc<dyn Connection>)> {
    let plan = [(primary, Duration::ZERO), (cached, reprobe_grace)];
    race_candidates_staggered(&plan, target, profile, dial_timeout).await
}

async fn race_inner(
    candidates: &[(Arc<dyn Transport>, Duration)],
    target: DialTarget,
    profile: TransportProfile,
) -> Result<(TransportKind, Arc<dyn Connection>)> {
    let mut guard = RaceGuard::new();
    let mut next_idx = 0usize;
    let mut best_err: Option<NexarError> = None;

    let mut timer = spawn_one_and_ready(&mut guard, candidates, &mut next_idx, &target, profile);

    loop {
        if guard.join_set.is_empty() {
            timer = spawn_one_and_ready(&mut guard, candidates, &mut next_idx, &target, profile);
            if guard.join_set.is_empty() {
                return Err(best_err.unwrap_or_else(|| NexarError::ConnectionFailed {
                    target: target.to_string(),
                    message: "all transport candidates failed".into(),
                }));
            }
            continue;
        }

        tokio::select! {
            biased;
            Some(join_res) = guard.join_set.join_next() => {
                match join_res {
                    Ok((kind, Ok(conn))) => {
                        guard.finish_and_drain();
                        return Ok((kind, conn));
                    }
                    Ok((_kind, Err(err))) => {
                        if err.is_auth_error() {
                            guard.finish_and_drain();
                            return Err(err);
                        }
                        update_best_err(&mut best_err, err);
                        if next_idx < candidates.len() {
                            timer = spawn_one_and_ready(
                                &mut guard,
                                candidates,
                                &mut next_idx,
                                &target,
                                profile,
                            );
                        }
                    }
                    Err(join_err) => {
                        let err = NexarError::transport_with_source(
                            "auto_dial candidate task failed",
                            join_err,
                        );
                        update_best_err(&mut best_err, err);
                        if next_idx < candidates.len() {
                            timer = spawn_one_and_ready(
                                &mut guard,
                                candidates,
                                &mut next_idx,
                                &target,
                                profile,
                            );
                        }
                    }
                }
            }
            () = await_optional_sleep(&mut timer), if timer.is_some() => {
                timer = spawn_one_and_ready(
                    &mut guard,
                    candidates,
                    &mut next_idx,
                    &target,
                    profile,
                );
            }
        }
    }
}

fn spawn_one_and_ready(
    guard: &mut RaceGuard,
    candidates: &[(Arc<dyn Transport>, Duration)],
    next_idx: &mut usize,
    target: &DialTarget,
    profile: TransportProfile,
) -> Option<Pin<Box<Sleep>>> {
    if !spawn_next(guard, candidates, next_idx, target, profile) {
        return None;
    }
    while let Some((_, delay)) = candidates.get(*next_idx) {
        if !delay.is_zero() {
            return Some(Box::pin(tokio::time::sleep(clamp_duration(*delay))));
        }
        if !spawn_next(guard, candidates, next_idx, target, profile) {
            return None;
        }
    }
    None
}

fn spawn_next(
    guard: &mut RaceGuard,
    candidates: &[(Arc<dyn Transport>, Duration)],
    next_idx: &mut usize,
    target: &DialTarget,
    profile: TransportProfile,
) -> bool {
    let Some((transport, _delay)) = candidates.get(*next_idx) else {
        return false;
    };
    *next_idx += 1;
    let transport = Arc::clone(transport);
    let kind = transport.kind();
    let target = target.clone();
    let done = Arc::clone(&guard.done);
    guard.join_set.spawn(async move {
        let res = match transport.dial(target, profile).await {
            Ok(conn) => {
                if done.load(Ordering::Acquire) {
                    conn.close(0, "superseded by winning transport");
                    Err(NexarError::Closed)
                } else {
                    Ok(conn)
                }
            }
            Err(err) => Err(err),
        };
        (kind, res)
    });
    true
}

fn clamp_duration(duration: Duration) -> Duration {
    duration.min(MAX_SAFE_TIMEOUT)
}

async fn await_optional_sleep(timer: &mut Option<Pin<Box<Sleep>>>) {
    if let Some(sleep) = timer.as_mut() {
        sleep.await;
    }
}

fn error_priority(err: &NexarError) -> u8 {
    if err.is_revoked() {
        4
    } else if err.is_auth_error() {
        3
    } else if matches!(
        err,
        NexarError::ConnectionFailed { .. } | NexarError::Transport { .. } | NexarError::Io(_)
    ) {
        2
    } else if matches!(err, NexarError::Timeout { .. }) {
        1
    } else {
        0
    }
}

fn update_best_err(best: &mut Option<NexarError>, candidate: NexarError) {
    let replace = match best.as_ref() {
        None => true,
        Some(current) => error_priority(&candidate) >= error_priority(current),
    };
    if replace {
        *best = Some(candidate);
    }
}

#[cfg(test)]
#[path = "race_tests.rs"]
mod tests;
