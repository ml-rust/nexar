//! Tiered lock-free buffer pooling and bounded byte-budget backpressure.

pub mod buffer_pool;
pub mod byte_budget;
pub mod pool_config;

pub use buffer_pool::{BufferPool, PooledBuf, PooledStats};
pub use byte_budget::{BudgetGuard, ByteBudget, ScopedBudget, ScopedBudgetGuard};
pub use pool_config::{PoolBuilder, PoolProfile, TierConfig};
