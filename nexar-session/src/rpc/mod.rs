//! Four-mode async RPC over `Session` bidirectional streams.

pub mod client;
mod client_defaults;
pub mod codec;
pub mod error;
pub mod server;
mod server_exec;
mod server_stream;
pub mod stream;
pub mod wire;

pub use client::{RpcCallOptions, RpcClient};
#[cfg(feature = "codec-json")]
pub use codec::JsonCodec;
#[cfg(feature = "codec-postcard")]
pub use codec::PostcardCodec;
#[cfg(feature = "codec-rkyv")]
pub use codec::RkyvCodec;
pub use codec::{CodecInfo, RawBytesCodec, RpcCodec, codec_flag_for_id};
pub use error::{RpcError, RpcStatus, RpcStatusError};
pub use server::{
    BidiStreamHandler, ClientStreamHandler, DEFAULT_HEADER_TIMEOUT, DEFAULT_MAX_CONCURRENT_RPCS,
    DEFAULT_MAX_REJECT_TASKS, RpcContext, RpcRouter, RpcServer, RpcServerConfig, RpcSessionHandle,
    ServerStreamHandler, UnaryHandler,
};
pub use stream::{CancelToken, RpcRecvStream, RpcSendStream, RpcServerWriter, RpcUnaryReply};
pub use wire::{
    CALL_HEADER_FIXED_LEN, CallHeader, DEFAULT_MAX_MESSAGE_BYTES, FRAME_PREFIX_LEN,
    MAX_ERROR_MSG_BYTES, MAX_META_BYTES, RPC_CANCEL_CODE, RPC_MAGIC, RPC_WIRE_VERSION, RpcFrame,
    RpcMode, read_call_header, read_frame, write_call_header, write_frame,
};
