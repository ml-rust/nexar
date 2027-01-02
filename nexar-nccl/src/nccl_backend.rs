//! Optional NCCL-backed [`GpuCollectiveBackend`] enabled by the `nccl` feature.

use std::ffi::{c_char, c_void};
use std::mem::MaybeUninit;
use std::sync::{Arc, Mutex, PoisonError};

use cudarc::driver::CudaStream;
use cudarc::nccl::{result as nccl, safe::Id, sys};
use nexar_cluster::{DataType, ReduceOp};
use nexar_core::{BoxFuture, NexarError, Result};

use crate::backend::GpuCollectiveBackend;

/// Byte length of a serialized NCCL unique identifier.
const NCCL_UNIQUE_ID_LEN: usize = 128;

/// Converts a `nexar_cluster` [`DataType`] into the corresponding NCCL enum value.
#[must_use]
pub fn to_nccl_dtype(dt: DataType) -> sys::ncclDataType_t {
    match dt {
        DataType::F32 => sys::ncclDataType_t::ncclFloat32,
        DataType::F64 => sys::ncclDataType_t::ncclFloat64,
        DataType::F16 => sys::ncclDataType_t::ncclFloat16,
        DataType::BF16 => sys::ncclDataType_t::ncclBfloat16,
        DataType::I32 => sys::ncclDataType_t::ncclInt32,
        DataType::I64 => sys::ncclDataType_t::ncclInt64,
        DataType::U32 => sys::ncclDataType_t::ncclUint32,
        DataType::U64 => sys::ncclDataType_t::ncclUint64,
    }
}

/// Converts a `nexar_cluster` [`ReduceOp`] into the corresponding NCCL enum value.
///
/// # Errors
///
/// Returns [`NexarError::Unsupported`] for [`ReduceOp::Avg`]; callers can reduce with
/// [`ReduceOp::Sum`] and scale on completion.
pub fn try_to_nccl_op(op: ReduceOp) -> Result<sys::ncclRedOp_t> {
    match op {
        ReduceOp::Sum => Ok(sys::ncclRedOp_t::ncclSum),
        ReduceOp::Prod => Ok(sys::ncclRedOp_t::ncclProd),
        ReduceOp::Min => Ok(sys::ncclRedOp_t::ncclMin),
        ReduceOp::Max => Ok(sys::ncclRedOp_t::ncclMax),
        ReduceOp::Avg => Err(NexarError::Unsupported {
            feature: "nccl-avg-op",
        }),
    }
}

/// Serializes an NCCL unique identifier into 128 raw bytes.
#[must_use]
pub fn id_to_bytes(id: &Id) -> Vec<u8> {
    id.internal().iter().map(|&c| c as u8).collect()
}

/// Deserializes an NCCL unique identifier from exactly 128 raw bytes.
///
/// # Errors
///
/// Returns [`NexarError::DecodeFailed`] if `bytes.len() != 128`.
pub fn id_from_bytes(bytes: &[u8]) -> Result<Id> {
    if bytes.len() != NCCL_UNIQUE_ID_LEN {
        return Err(NexarError::DecodeFailed(format!(
            "NCCL unique id must be {NCCL_UNIQUE_ID_LEN} bytes, got {}",
            bytes.len()
        )));
    }
    let mut internal = [0 as c_char; NCCL_UNIQUE_ID_LEN];
    for (slot, &b) in internal.iter_mut().zip(bytes.iter()) {
        *slot = b as c_char;
    }
    Ok(Id::uninit(internal))
}

fn id_to_sys(id: &Id) -> sys::ncclUniqueId {
    sys::ncclUniqueId {
        internal: *id.internal(),
    }
}

struct NcclHandle {
    comm: sys::ncclComm_t,
    stream: Arc<CudaStream>,
    failed: bool,
}

// SAFETY: `NcclHandle` is always accessed under `Mutex<NcclHandle>` so `ncclComm_t` is never
// called concurrently across threads.
#[allow(unsafe_code)]
unsafe impl Send for NcclHandle {}

impl NcclHandle {
    fn bind(&self) -> Result<()> {
        self.stream
            .context()
            .bind_to_thread()
            .map_err(|err| NexarError::transport(format!("CUDA bind failed: {err}")))
    }

    fn cu_stream(&self) -> sys::cudaStream_t {
        self.stream.cu_stream() as sys::cudaStream_t
    }

    #[allow(unsafe_code)]
    fn synchronize_stream(&mut self) -> Result<()> {
        self.bind()?;
        // SAFETY: `self.stream` remains alive for the duration of `self`.
        let res = unsafe {
            cudarc::driver::result::stream::synchronize(self.stream.cu_stream() as _)
                .map_err(|err| NexarError::transport(format!("CUDA sync failed: {err}")))
        };
        if res.is_err() {
            self.failed = true;
        }
        res
    }
}

impl Drop for NcclHandle {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        let _ = self.bind();
        // SAFETY: `self.comm` was initialized by `nccl::comm_init_rank` and dropped once.
        unsafe {
            if self.failed {
                let _ = nccl::comm_abort(self.comm);
            } else {
                let _ = nccl::comm_destroy(self.comm);
            }
        }
    }
}

/// Intra-node [`GpuCollectiveBackend`] backed by a mutex-serialized `ncclComm_t`.
pub struct NcclGpuBackend {
    handle: Arc<Mutex<NcclHandle>>,
    stream: Arc<CudaStream>,
    local_rank: usize,
    local_world: usize,
}

impl NcclGpuBackend {
    /// Initializes an NCCL communicator handle from a shared `id`.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] when `local_world == 0`, `local_rank >= local_world`,
    /// or ranks exceed `i32`, or transport errors on NCCL init failure.
    #[allow(unsafe_code)]
    pub fn init(
        stream: Arc<CudaStream>,
        local_rank: usize,
        local_world: usize,
        id: Id,
    ) -> Result<Self> {
        if local_world == 0 || local_rank >= local_world {
            return Err(NexarError::InvalidConfig(format!(
                "invalid local_rank {local_rank} for local_world {local_world}"
            )));
        }
        let rank_i32 = i32::try_from(local_rank)
            .map_err(|_| NexarError::InvalidConfig("local_rank exceeds i32".into()))?;
        let world_i32 = i32::try_from(local_world)
            .map_err(|_| NexarError::InvalidConfig("local_world exceeds i32".into()))?;
        stream
            .context()
            .bind_to_thread()
            .map_err(|err| NexarError::transport(format!("CUDA bind failed: {err}")))?;
        let mut comm = MaybeUninit::uninit();
        // SAFETY: Output pointer is valid; `id_to_sys` returns the matching `ncclUniqueId`.
        unsafe {
            nccl::comm_init_rank(comm.as_mut_ptr(), world_i32, id_to_sys(&id), rank_i32)
                .map_err(|err| NexarError::transport(format!("NCCL init failed: {err:?}")))?;
            let handle = NcclHandle {
                comm: comm.assume_init(),
                stream: Arc::clone(&stream),
                failed: false,
            };
            Ok(Self {
                handle: Arc::new(Mutex::new(handle)),
                stream,
                local_rank,
                local_world,
            })
        }
    }

    /// Returns the underlying CUDA stream.
    #[must_use]
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }
}

async fn run_blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    match tokio::task::spawn_blocking(work).await {
        Ok(result) => result,
        Err(err) if err.is_panic() => Err(NexarError::transport("NCCL worker thread panicked")),
        Err(_) => Err(NexarError::Cancelled),
    }
}

impl GpuCollectiveBackend for NcclGpuBackend {
    fn local_rank(&self) -> usize {
        self.local_rank
    }

    fn local_world_size(&self) -> usize {
        self.local_world
    }

    #[allow(unsafe_code)]
    unsafe fn all_reduce<'a>(
        &'a self,
        ptr: u64,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
    ) -> BoxFuture<'a, Result<()>> {
        let handle = Arc::clone(&self.handle);
        Box::pin(async move {
            let nccl_op = try_to_nccl_op(op)?;
            run_blocking(move || {
                let mut guard = handle.lock().unwrap_or_else(PoisonError::into_inner);
                guard.bind()?;
                let raw = ptr as *mut c_void;
                // SAFETY: Caller guarantees `ptr` is a valid device buffer for `count` elements.
                let res = unsafe {
                    nccl::all_reduce(
                        raw as *const c_void,
                        raw,
                        count,
                        to_nccl_dtype(dtype),
                        nccl_op,
                        guard.comm,
                        guard.cu_stream(),
                    )
                    .map_err(|err| {
                        NexarError::transport(format!("NCCL all_reduce failed: {err:?}"))
                    })
                };
                if let Err(err) = res {
                    guard.failed = true;
                    return Err(err);
                }
                guard.synchronize_stream()
            })
            .await
        })
    }

    #[allow(unsafe_code)]
    unsafe fn broadcast<'a>(
        &'a self,
        ptr: u64,
        count: usize,
        dtype: DataType,
        local_root: usize,
    ) -> BoxFuture<'a, Result<()>> {
        let handle = Arc::clone(&self.handle);
        Box::pin(async move {
            let root = i32::try_from(local_root)
                .map_err(|_| NexarError::InvalidConfig("local_root exceeds i32".into()))?;
            run_blocking(move || {
                let mut guard = handle.lock().unwrap_or_else(PoisonError::into_inner);
                guard.bind()?;
                let raw = ptr as *mut c_void;
                // SAFETY: Caller guarantees `ptr` is a valid device buffer for `count` elements.
                let res = unsafe {
                    nccl::broadcast(
                        raw as *const c_void,
                        raw,
                        count,
                        to_nccl_dtype(dtype),
                        root,
                        guard.comm,
                        guard.cu_stream(),
                    )
                    .map_err(|err| NexarError::transport(format!("NCCL broadcast failed: {err:?}")))
                };
                if let Err(err) = res {
                    guard.failed = true;
                    return Err(err);
                }
                guard.synchronize_stream()
            })
            .await
        })
    }

    #[allow(unsafe_code)]
    unsafe fn all_gather<'a>(
        &'a self,
        send_ptr: u64,
        recv_ptr: u64,
        send_count: usize,
        dtype: DataType,
    ) -> BoxFuture<'a, Result<()>> {
        let handle = Arc::clone(&self.handle);
        Box::pin(async move {
            run_blocking(move || {
                let mut guard = handle.lock().unwrap_or_else(PoisonError::into_inner);
                guard.bind()?;
                // SAFETY: Caller guarantees send/recv device buffer bounds.
                let res = unsafe {
                    nccl::all_gather(
                        send_ptr as *const c_void,
                        recv_ptr as *mut c_void,
                        send_count,
                        to_nccl_dtype(dtype),
                        guard.comm,
                        guard.cu_stream(),
                    )
                    .map_err(|err| {
                        NexarError::transport(format!("NCCL all_gather failed: {err:?}"))
                    })
                };
                if let Err(err) = res {
                    guard.failed = true;
                    return Err(err);
                }
                guard.synchronize_stream()
            })
            .await
        })
    }

    #[allow(unsafe_code)]
    unsafe fn reduce<'a>(
        &'a self,
        ptr: u64,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
        local_root: usize,
    ) -> BoxFuture<'a, Result<()>> {
        let handle = Arc::clone(&self.handle);
        Box::pin(async move {
            let nccl_op = try_to_nccl_op(op)?;
            let root = i32::try_from(local_root)
                .map_err(|_| NexarError::InvalidConfig("local_root exceeds i32".into()))?;
            run_blocking(move || {
                let mut guard = handle.lock().unwrap_or_else(PoisonError::into_inner);
                guard.bind()?;
                let raw = ptr as *mut c_void;
                // SAFETY: Caller guarantees `ptr` is a valid device buffer for `count` elements.
                let res = unsafe {
                    nccl::reduce(
                        raw as *const c_void,
                        raw,
                        count,
                        to_nccl_dtype(dtype),
                        nccl_op,
                        root,
                        guard.comm,
                        guard.cu_stream(),
                    )
                    .map_err(|err| NexarError::transport(format!("NCCL reduce failed: {err:?}")))
                };
                if let Err(err) = res {
                    guard.failed = true;
                    return Err(err);
                }
                guard.synchronize_stream()
            })
            .await
        })
    }

    #[allow(unsafe_code)]
    unsafe fn reduce_scatter<'a>(
        &'a self,
        send_ptr: u64,
        recv_ptr: u64,
        recv_count: usize,
        dtype: DataType,
        op: ReduceOp,
    ) -> BoxFuture<'a, Result<()>> {
        let handle = Arc::clone(&self.handle);
        Box::pin(async move {
            let nccl_op = try_to_nccl_op(op)?;
            run_blocking(move || {
                let mut guard = handle.lock().unwrap_or_else(PoisonError::into_inner);
                guard.bind()?;
                // SAFETY: Caller guarantees send/recv device buffer bounds.
                let res = unsafe {
                    nccl::reduce_scatter(
                        send_ptr as *const c_void,
                        recv_ptr as *mut c_void,
                        recv_count,
                        to_nccl_dtype(dtype),
                        nccl_op,
                        guard.comm,
                        guard.cu_stream(),
                    )
                    .map_err(|err| {
                        NexarError::transport(format!("NCCL reduce_scatter failed: {err:?}"))
                    })
                };
                if let Err(err) = res {
                    guard.failed = true;
                    return Err(err);
                }
                guard.synchronize_stream()
            })
            .await
        })
    }

    /// Synchronizes this rank's local CUDA stream without launching a device collective.
    ///
    /// Callers requiring a cross-GPU rendezvous on NCCL must pair this with a collective
    /// operation (or use [`crate::HierarchicalComm::barrier`] in multi-node runs).
    fn barrier(&self) -> BoxFuture<'_, Result<()>> {
        let handle = Arc::clone(&self.handle);
        Box::pin(async move {
            run_blocking(move || {
                let mut guard = handle.lock().unwrap_or_else(PoisonError::into_inner);
                guard.synchronize_stream()
            })
            .await
        })
    }

    fn synchronize(&self) -> Result<()> {
        let mut guard = self.handle.lock().unwrap_or_else(PoisonError::into_inner);
        guard.synchronize_stream()
    }
}
