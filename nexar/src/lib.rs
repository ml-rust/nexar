//! Thin umbrella facade re-exporting the Nexar layered workspace crates.
//!
//! Enable `cluster` to expose `cluster` (`nexar-cluster`), `ipc` for local Unix IPC,
//! `http-tunnel` for HTTP/2 tunneling, or `full` for every facade feature.

#![forbid(unsafe_code)]

#[cfg(feature = "cluster")]
pub use nexar_cluster as cluster;
pub use nexar_core as core;
pub use nexar_session as session;
pub use nexar_session::{relay, rpc, stream};
pub use nexar_transport as transport;

pub mod prelude;
