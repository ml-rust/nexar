//! Shared helpers for Nexar libFuzzer targets.

#![forbid(unsafe_code)]

pub mod helpers;

pub use helpers::{SliceRecvStream, poll_now};
