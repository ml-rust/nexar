#![no_main]

use libfuzzer_sys::fuzz_target;
use nexar_fuzz::{SliceRecvStream, poll_now};
use nexar_session::stream::{
    ChunkBitmap, CompressionAlg, ContentRoot, MerkleProof, ProofSide, ProofStep,
    VERIFIED_CHUNK_BYTES, decompress_chunk, read_stream_frame, verify_chunk,
};

const MAX_FUZZ_PROOF_STEPS: usize = 70;

fuzz_target!(|data: &[u8]| {
    let mut stream = SliceRecvStream::new(data);
    let _ = poll_now(read_stream_frame(&mut stream));

    if data.len() >= 10 {
        let total_bytes = u64::from_le_bytes(data[0..8].try_into().unwrap_or([0; 8]));
        let bitmap_bytes = data[8..].to_vec();
        let _ = ChunkBitmap::from_wire(total_bytes, bitmap_bytes);
    }

    if data.len() >= 51 {
        let root_arr: [u8; 32] = data[0..32].try_into().unwrap_or([0; 32]);
        let total_bytes = u64::from_le_bytes(data[32..40].try_into().unwrap_or([0; 8]));
        let chunk_idx = u64::from_le_bytes(data[40..48].try_into().unwrap_or([0; 8]));
        let step_count = usize::from(data[48]).min(MAX_FUZZ_PROOF_STEPS);
        let mut rest = &data[49..];
        let mut steps = Vec::with_capacity(step_count);
        for _ in 0..step_count {
            if rest.len() < 33 {
                break;
            }
            let side = if (rest[0] & 1) == 0 {
                ProofSide::Left
            } else {
                ProofSide::Right
            };
            let hash: [u8; 32] = rest[1..33].try_into().unwrap_or([0; 32]);
            steps.push(ProofStep { side, hash });
            rest = &rest[33..];
        }
        let proof = MerkleProof { steps };
        let _ = verify_chunk(ContentRoot(root_arr), total_bytes, chunk_idx, rest, &proof);
    }

    if data.len() >= 4 {
        let raw_len = u32::from_le_bytes(data[0..4].try_into().unwrap_or([0; 4])) as usize;
        let payload = &data[4..];
        let mut out_buf = Vec::new();
        for alg in [CompressionAlg::None, CompressionAlg::Lz4, CompressionAlg::Zstd] {
            let res = decompress_chunk(alg, payload, raw_len, &mut out_buf);
            if raw_len > VERIFIED_CHUNK_BYTES {
                assert!(res.is_err());
            }
            assert!(out_buf.len() <= VERIFIED_CHUNK_BYTES);
        }
    }
});
