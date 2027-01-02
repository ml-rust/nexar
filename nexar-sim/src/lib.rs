//! Deterministic in-memory simulation transport, fault injection, and conformance suite.

#![forbid(unsafe_code)]

pub mod conformance;
pub mod conformance_cases;
pub mod connection;
pub mod fault;
pub mod network;
pub mod rng;
pub mod stream;

pub use conformance::{
    assert_bi_stream_echo, assert_close_propagates, assert_datagram_roundtrip,
    assert_large_chunked_transfer, assert_multi_stream_concurrency, assert_stream_reset_and_stop,
    assert_uni_stream_ordering_and_eof, run_transport_conformance,
};
pub use connection::{MAX_INFLIGHT_DATAGRAMS, MAX_SIM_DATAGRAM_SIZE, SimConnection};
pub use fault::{DeliveryDecision, FaultController, LinkProfile};
pub use network::{SimEndpoint, SimNetwork, SimTransport};
pub use rng::SimRng;
pub use stream::{STREAM_CHANNEL_CAPACITY, SimRecvStream, SimSendStream};
