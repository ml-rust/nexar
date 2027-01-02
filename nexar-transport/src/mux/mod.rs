//! Generic priority-weighted stream multiplexer over reliable byte streams.

pub mod connection;
mod driver;
mod flow;
pub mod frame;
pub mod scheduler;
pub mod stream;
mod stream_state;

pub use connection::MuxConnection;
pub use frame::{
    FRAME_HEADER_LEN, Frame, FrameHeader, FrameKind, MAX_MUX_CHUNK_BYTES, MAX_MUX_DATAGRAM_BYTES,
    MAX_MUX_GOAWAY_BYTES, MAX_MUX_GOAWAY_REASON_BYTES, MAX_MUX_PING_BYTES, initial_bi_stream_id,
    initial_uni_stream_id, is_bi, is_client_initiated, is_uni, read_frame, write_frame,
};
pub use scheduler::{DEFAULT_MAX_QUEUED_FRAMES, NUM_PRIORITY_LEVELS, PriorityWriter};
pub use stream::{MuxRecvStream, MuxSendStream};
