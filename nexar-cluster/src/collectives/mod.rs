//! Collective communication algorithms and typed/raw-pointer `Communicator` APIs.

pub mod api;
pub mod api_slice;
pub mod config;
pub mod exchange;
pub mod ring;
pub mod tree;

pub use config::{AllReduceAlgorithm, BroadcastAlgorithm, CollectiveConfig};
