//! Lifecycle handle for a running [`RpcServer`](crate::rpc::server::RpcServer) accept loop.

use std::sync::Arc;

use tokio::sync::Semaphore;
use tokio::task::JoinHandle;

use crate::rpc::stream::CancelToken;

/// Handle controlling a running [`RpcServer`](crate::rpc::server::RpcServer) accept loop on one
/// [`Session`](crate::session::Session).
///
/// Dropping this handle cancels active calls and aborts the accept task.
pub struct RpcSessionHandle {
    shutdown: CancelToken,
    accept_task: Option<JoinHandle<()>>,
    rpc_sem: Arc<Semaphore>,
    reject_sem: Arc<Semaphore>,
    max_concurrent_rpcs: u32,
    max_reject_tasks: u32,
}

impl RpcSessionHandle {
    pub(super) fn new(
        shutdown: CancelToken,
        rpc_sem: Arc<Semaphore>,
        reject_sem: Arc<Semaphore>,
        max_concurrent_rpcs: u32,
        max_reject_tasks: u32,
    ) -> Self {
        Self {
            shutdown,
            accept_task: None,
            rpc_sem,
            reject_sem,
            max_concurrent_rpcs,
            max_reject_tasks,
        }
    }

    pub(super) fn with_task(mut self, task: JoinHandle<()>) -> Self {
        self.accept_task = Some(task);
        self
    }

    /// Signals the accept loop and active handlers to stop.
    pub fn shutdown(&self) {
        self.shutdown.cancel();
    }

    /// Waits for the accept loop and all spawned RPC and reject tasks to exit.
    pub async fn wait(mut self) {
        if let Some(task) = self.accept_task.take() {
            let _ = task.await;
        }
        // Drain every semaphore permit so all in-flight dispatch and reject tasks have completed.
        let _ = self.rpc_sem.acquire_many(self.max_concurrent_rpcs).await;
        let _ = self.reject_sem.acquire_many(self.max_reject_tasks).await;
    }
}

impl Drop for RpcSessionHandle {
    fn drop(&mut self) {
        self.shutdown.cancel();
        if let Some(task) = self.accept_task.take() {
            task.abort();
        }
    }
}
