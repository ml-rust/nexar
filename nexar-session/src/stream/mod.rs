//! Verified, resumable, compressed, and rate-paced streaming over `Session` bidirectional streams.

pub mod compress;
pub mod io;
pub mod merkle;
pub mod pacing;
pub mod resume;
pub mod transfer;
mod transfer_recv;
pub mod wire;

pub use compress::{CompressionAlg, compress_chunk, decompress_chunk, negotiate_compression};
pub use io::{
    ChunkSink, ChunkSource, CountingSink, FileChunkSink, FileChunkSource, GeneratorChunkSource,
    SliceChunkSource, VecChunkSink,
};
pub use merkle::{
    ContentRoot, MAX_PROOF_STEPS, MerkleProof, MerkleTree, ProofSide, ProofStep,
    VERIFIED_CHUNK_BYTES, expected_chunk_len, hash_leaf, hash_node, hash_root, total_chunks_for,
    verify_chunk,
};
pub use pacing::RatePacer;
pub use resume::{ChunkBitmap, MAX_BITMAP_BYTES, expected_bitmap_len};
pub use transfer::{
    DEFAULT_BURST_BYTES, DEFAULT_CHUNK_TIMEOUT, DEFAULT_HANDSHAKE_TIMEOUT, StreamConfig,
    TransferReport, VerifiedSender,
};
pub use transfer_recv::VerifiedReceiver;
pub use wire::{
    ChunkFrame, MAX_ABORT_REASON_BYTES, MAX_CHUNK_FRAME_BODY_BYTES, MAX_WIRE_CHUNK_BYTES,
    STREAM_MAGIC, STREAM_PREFIX_LEN, STREAM_WIRE_VERSION, StreamAbort, StreamAccept, StreamFrame,
    StreamResumeRequest, read_stream_frame, write_chunk_frame_borrowed, write_stream_frame,
};
