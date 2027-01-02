//! Incoming connection handshake, primary admission, secondary routing, and close watcher for [`SessionHub`](crate::hub::SessionHub).

use std::sync::{Arc, Weak};

use nexar_core::{Connection, TrafficClass};
use tokio::sync::OwnedSemaphorePermit;
use tokio::time::Instant;
use tracing::{debug, warn};

use crate::admission::PerPeerLimitPolicy;
use crate::handshake::{HandshakeResponder, RejectCode, SessionConnRole, accept_handshake};
use crate::hub::HubShared;
use crate::hub_types::{DRAIN_CLOSE_CODE, HubEvent, REPLACED_CLOSE_CODE, REVOKED_CLOSE_CODE};
use crate::session::{Session, SessionMode};

pub(crate) async fn handle_connection(
    shared: Arc<HubShared>,
    conn: Arc<dyn Connection>,
    _permit: OwnedSemaphorePermit,
) {
    let remote_addr = conn.remote_addr();
    let peer_id = conn.peer_claims().peer_id;

    if shared.is_revoked(conn.peer_claims()) {
        shared.metrics.record_revocation();
        shared.metrics.record_handshake(false);
        conn.close(REVOKED_CLOSE_CODE, "peer revoked");
        shared.emit(HubEvent::AdmissionRejected {
            remote_addr,
            peer_id: Some(peer_id),
            reason: "peer_revoked",
        });
        return;
    }

    if let Err(reason) = shared.admission.try_admit_peer(peer_id, Instant::now()) {
        shared.metrics.record_handshake(false);
        conn.close(0, reason);
        shared.emit(HubEvent::AdmissionRejected {
            remote_addr,
            peer_id: Some(peer_id),
            reason,
        });
        return;
    }

    let timeout = shared.config.session_config.handshake_timeout;
    let responder = match accept_handshake(conn.as_ref(), timeout).await {
        Ok(responder) => responder,
        Err(err) => {
            debug!(%peer_id, %err, "hub handshake failed");
            shared.metrics.record_handshake(false);
            conn.close(0, "handshake failed");
            return;
        }
    };

    match responder.hello().role {
        SessionConnRole::Primary => handle_primary(shared, conn, responder).await,
        SessionConnRole::Secondary => handle_secondary(shared, conn, responder).await,
    }
}

async fn handle_primary(
    shared: Arc<HubShared>,
    conn: Arc<dyn Connection>,
    responder: HandshakeResponder,
) {
    let remote_addr = conn.remote_addr();
    let peer_id = conn.peer_claims().peer_id;
    let hello = responder.hello();

    if hello.traffic_class != TrafficClass::Control {
        let _ = responder
            .reject(
                RejectCode::IncompatibleCapabilities,
                "primary requires Control class",
            )
            .await;
        shared.metrics.record_handshake(false);
        conn.close(0, "invalid primary traffic class");
        return;
    }
    if shared.is_draining() {
        let _ = responder
            .reject(RejectCode::SessionLimitReached, "hub draining")
            .await;
        shared.metrics.record_handshake(false);
        conn.close(DRAIN_CLOSE_CODE, "hub draining");
        return;
    }
    if shared.is_revoked(conn.peer_claims()) {
        let _ = responder
            .reject(RejectCode::Unauthorized, "peer revoked")
            .await;
        shared.metrics.record_revocation();
        shared.metrics.record_handshake(false);
        conn.close(REVOKED_CLOSE_CODE, "peer revoked");
        shared.emit(HubEvent::AdmissionRejected {
            remote_addr,
            peer_id: Some(peer_id),
            reason: "peer_revoked",
        });
        return;
    }

    let adm = shared.admission.config();
    let peer_sessions = shared.registry.sessions_for_peer(&peer_id).len();
    let per_peer_full = adm.per_peer_policy == PerPeerLimitPolicy::RejectNew
        && peer_sessions >= adm.max_sessions_per_peer;
    let will_replace_existing = adm.per_peer_policy == PerPeerLimitPolicy::ReplaceOldest
        && peer_sessions >= adm.max_sessions_per_peer;
    let global_full = !will_replace_existing && shared.registry.session_count() >= adm.max_sessions;
    if per_peer_full || global_full {
        let reason = if per_peer_full {
            "max_sessions_per_peer"
        } else {
            "max_sessions"
        };
        let _ = responder
            .reject(RejectCode::SessionLimitReached, reason)
            .await;
        shared.metrics.record_handshake(false);
        conn.close(0, reason);
        shared.emit(HubEvent::AdmissionRejected {
            remote_addr,
            peer_id: Some(peer_id),
            reason,
        });
        return;
    }

    let outcome = match responder.accept(&shared.config.local_caps).await {
        Ok(outcome) => outcome,
        Err(err) => {
            debug!(%peer_id, %err, "hub rejected primary handshake");
            shared.metrics.record_handshake(false);
            conn.close(0, "capability negotiation failed");
            return;
        }
    };

    let session = match Session::new_primary(
        outcome.session_id,
        Arc::clone(&conn),
        outcome.negotiated,
        shared.config.session_config,
    ) {
        Ok(session) => session,
        Err(err) => {
            warn!(%peer_id, %err, "failed to create primary session");
            shared.metrics.record_handshake(false);
            conn.close(0, "session init failed");
            return;
        }
    };

    if shared.is_draining() {
        shared.metrics.record_handshake(false);
        session.close(DRAIN_CLOSE_CODE, "hub draining");
        return;
    }
    if shared.is_revoked(session.peer_claims()) {
        shared.metrics.record_revocation();
        shared.metrics.record_handshake(false);
        session.close_with_error(
            nexar_core::NexarError::PeerRevoked {
                peer_id: peer_id.to_string(),
            },
            REVOKED_CLOSE_CODE,
            "peer revoked",
        );
        shared.emit(HubEvent::AdmissionRejected {
            remote_addr,
            peer_id: Some(peer_id),
            reason: "peer_revoked",
        });
        return;
    }

    // Increment before insert_primary so a concurrent eviction/drain never underflows the gauge.
    shared.metrics.add_active_sessions(1);
    let evicted = match shared.registry.insert_primary(
        Arc::clone(&session),
        adm.max_sessions,
        adm.max_sessions_per_peer,
        adm.per_peer_policy,
    ) {
        Ok(evicted) => evicted,
        Err(reason) => {
            shared.metrics.add_active_sessions(-1);
            session.close(0, reason);
            shared.metrics.record_handshake(false);
            shared.emit(HubEvent::AdmissionRejected {
                remote_addr,
                peer_id: Some(peer_id),
                reason,
            });
            return;
        }
    };

    for old in evicted {
        let old_peer = old.peer_claims().peer_id;
        let old_sid = old.session_id();
        shared.metrics.add_active_sessions(-1);
        old.close(REPLACED_CLOSE_CODE, "session replaced");
        shared.emit(HubEvent::SessionClosed {
            peer_id: old_peer,
            session_id: old_sid,
            reason: "session replaced".into(),
        });
    }

    let sid = session.session_id();
    if shared.is_revoked(session.peer_claims()) {
        if let Some(removed) = shared.registry.remove_if_same(sid, &session) {
            shared.evict_sessions(vec![removed]);
        }
        shared.metrics.record_handshake(false);
        return;
    }
    if shared.is_draining() {
        if let Some(removed) = shared.registry.remove_if_same(sid, &session) {
            shared.metrics.add_active_sessions(-1);
            removed.close(DRAIN_CLOSE_CODE, "hub draining");
            shared.drain_notify.notify_waiters();
            shared.emit(HubEvent::SessionClosed {
                peer_id,
                session_id: sid,
                reason: "hub draining".into(),
            });
        }
        shared.metrics.record_handshake(false);
        return;
    }

    shared.metrics.record_handshake(true);
    shared.emit(HubEvent::SessionOpened {
        peer_id,
        session_id: sid,
        transport: session.transport_kind(),
    });
    spawn_session_close_watcher(Arc::downgrade(&shared), session);
}

async fn handle_secondary(
    shared: Arc<HubShared>,
    conn: Arc<dyn Connection>,
    responder: HandshakeResponder,
) {
    let peer_id = conn.peer_claims().peer_id;
    let hello = responder.hello();
    let session_id = hello.session_id;
    let traffic_class = hello.traffic_class;

    if traffic_class == TrafficClass::Control {
        let _ = responder
            .reject(
                RejectCode::InvalidSessionBinding,
                "secondary cannot use Control class",
            )
            .await;
        shared.metrics.record_handshake(false);
        conn.close(0, "invalid secondary traffic class");
        return;
    }

    let Some(existing) = shared.registry.get_session(session_id) else {
        let _ = responder
            .reject(RejectCode::InvalidSessionBinding, "unknown session_id")
            .await;
        shared.metrics.record_handshake(false);
        conn.close(0, "unknown session_id");
        return;
    };
    if existing.peer_claims().peer_id != peer_id || existing.mode() != SessionMode::MultiClass {
        let _ = responder
            .reject(
                RejectCode::InvalidSessionBinding,
                "session binding mismatch",
            )
            .await;
        shared.metrics.record_auth_error();
        shared.metrics.record_handshake(false);
        conn.close(0, "session binding mismatch");
        return;
    }
    if shared.is_draining() {
        let _ = responder
            .reject(RejectCode::SessionLimitReached, "hub draining")
            .await;
        shared.metrics.record_handshake(false);
        conn.close(DRAIN_CLOSE_CODE, "hub draining");
        return;
    }
    if shared.is_revoked(conn.peer_claims()) {
        let _ = responder
            .reject(RejectCode::Unauthorized, "peer revoked")
            .await;
        shared.metrics.record_revocation();
        shared.metrics.record_handshake(false);
        conn.close(REVOKED_CLOSE_CODE, "peer revoked");
        return;
    }

    if let Err(err) = responder.accept(&shared.config.local_caps).await {
        debug!(%peer_id, %session_id, %err, "hub rejected secondary handshake");
        shared.metrics.record_handshake(false);
        conn.close(0, "capability negotiation failed");
        return;
    }
    if shared.is_draining() {
        shared.metrics.record_handshake(false);
        conn.close(DRAIN_CLOSE_CODE, "hub draining");
        return;
    }
    if shared.is_revoked(conn.peer_claims()) {
        shared.metrics.record_revocation();
        shared.metrics.record_handshake(false);
        conn.close(REVOKED_CLOSE_CODE, "peer revoked");
        return;
    }
    if let Err(err) = existing.attach_connection(traffic_class, Arc::clone(&conn)) {
        debug!(%peer_id, %session_id, %err, "failed to attach secondary connection");
        shared.metrics.record_handshake(false);
        conn.close(0, "attach failed");
        return;
    }

    shared.metrics.record_handshake(true);
    shared.emit(HubEvent::SecondaryAttached {
        peer_id,
        session_id,
        traffic_class,
    });
}

fn spawn_session_close_watcher(shared_weak: Weak<HubShared>, session: Arc<Session>) {
    let sid = session.session_id();
    let peer_id = session.peer_claims().peer_id;
    tokio::spawn(async move {
        let err = session.closed().await;
        let Some(shared) = shared_weak.upgrade() else {
            return;
        };
        if shared.registry.remove_if_same(sid, &session).is_some() {
            shared.metrics.add_active_sessions(-1);
            shared.drain_notify.notify_waiters();
            shared.emit(HubEvent::SessionClosed {
                peer_id,
                session_id: sid,
                reason: err.to_string(),
            });
        }
    });
}
