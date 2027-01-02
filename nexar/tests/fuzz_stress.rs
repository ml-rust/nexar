//! Deterministic mutation-based stress tests covering all Nexar wire decoders.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::future::Future;
use std::io::Cursor;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

use bytes::Bytes;
use nexar::core::{
    BoxFuture, Capabilities, CodecFlags, CompressionFlags, FeatureFlags, PROTOCOL_VERSION, PeerId,
    Priority, RecvStream, Result, TrafficClass,
};
use nexar::relay::{
    EnvelopeId, RELAY_WIRE_MAGIC, RELAY_WIRE_VERSION, RelayEnvelope, RelayHeader, RelayTarget,
    Topic, TopicFilter,
};
use nexar::rpc::{
    CALL_HEADER_FIXED_LEN, RPC_MAGIC, RPC_WIRE_VERSION, read_call_header,
    wire::read_frame as read_rpc_frame,
};
use nexar::stream::{
    ChunkBitmap, CompressionAlg, ContentRoot, MerkleProof, ProofSide, ProofStep, STREAM_MAGIC,
    STREAM_WIRE_VERSION, VERIFIED_CHUNK_BYTES, decompress_chunk, read_stream_frame, verify_chunk,
};
use nexar::transport::mux::{
    FRAME_HEADER_LEN, FrameHeader, FrameKind, read_frame as read_mux_frame,
};

const MAX_FRAME_BYTES: u64 = 64 * 1024;
const MAX_RPC_BYTES: usize = 64 * 1024;
const MAX_PROOF_STEPS_FUZZ: usize = 70;
const MIN_TOTAL_INPUTS: usize = 10_000;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }

    fn fill_bytes(&mut self, out: &mut [u8]) {
        for chunk in out.chunks_mut(8) {
            let bytes = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
}

struct SliceRecvStream<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SliceRecvStream<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
}

impl RecvStream for SliceRecvStream<'_> {
    fn read_chunk<'a>(&'a mut self, max_len: usize) -> BoxFuture<'a, Result<Option<Bytes>>> {
        Box::pin(async move {
            if max_len == 0 {
                return Ok(Some(Bytes::new()));
            }
            if self.pos >= self.data.len() {
                return Ok(None);
            }
            let take = max_len.min(self.data.len() - self.pos);
            let slice = &self.data[self.pos..self.pos + take];
            self.pos += take;
            Ok(Some(Bytes::copy_from_slice(slice)))
        })
    }

    fn stop(&mut self, _error_code: u32) -> Result<()> {
        Ok(())
    }
}

fn poll_now<F: Future>(future: F) -> Option<F::Output> {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match pin!(future).poll(&mut cx) {
        Poll::Ready(out) => Some(out),
        Poll::Pending => None,
    }
}

fn exercise_all_decoders(data: &[u8]) {
    if let Ok(caps) = Capabilities::decode(data) {
        let encoded = caps.encode().unwrap();
        let rt = Capabilities::decode(&encoded).unwrap();
        assert_eq!(caps, rt);
        assert_eq!(encoded.as_ref(), data);
    }

    if data.len() >= FRAME_HEADER_LEN {
        let arr: [u8; FRAME_HEADER_LEN] = data[..FRAME_HEADER_LEN].try_into().unwrap();
        if let Ok(hdr) = FrameHeader::decode(&arr) {
            let encoded = hdr.encode();
            assert_eq!(FrameHeader::decode(&encoded).unwrap(), hdr);
        }
    }
    let mut cursor = Cursor::new(data);
    let _ = poll_now(read_mux_frame(&mut cursor, MAX_FRAME_BYTES));

    let mut rpc_hdr_stream = SliceRecvStream::new(data);
    let _ = poll_now(read_call_header(&mut rpc_hdr_stream));
    let mut rpc_frame_stream = SliceRecvStream::new(data);
    let _ = poll_now(read_rpc_frame(&mut rpc_frame_stream, MAX_RPC_BYTES));

    let mut vs_stream = SliceRecvStream::new(data);
    let _ = poll_now(read_stream_frame(&mut vs_stream));

    if data.len() >= 10 {
        let total = u64::from_le_bytes(data[..8].try_into().unwrap());
        let _ = ChunkBitmap::from_wire(total, data[8..].to_vec());
    }

    if data.len() >= 51 {
        let root: [u8; 32] = data[..32].try_into().unwrap();
        let total = u64::from_le_bytes(data[32..40].try_into().unwrap());
        let idx = u64::from_le_bytes(data[40..48].try_into().unwrap());
        let step_count = usize::from(data[48]).min(MAX_PROOF_STEPS_FUZZ);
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
            let hash: [u8; 32] = rest[1..33].try_into().unwrap();
            steps.push(ProofStep { side, hash });
            rest = &rest[33..];
        }
        let proof = MerkleProof { steps };
        let _ = verify_chunk(ContentRoot(root), total, idx, rest, &proof);
    }

    if data.len() >= 4 {
        let raw_len = u32::from_le_bytes(data[..4].try_into().unwrap()) as usize;
        let payload = &data[4..];
        let mut out_buf = Vec::new();
        for alg in [
            CompressionAlg::None,
            CompressionAlg::Lz4,
            CompressionAlg::Zstd,
        ] {
            let res = decompress_chunk(alg, payload, raw_len, &mut out_buf);
            if raw_len > VERIFIED_CHUNK_BYTES {
                assert!(res.is_err());
            }
            assert!(out_buf.len() <= VERIFIED_CHUNK_BYTES);
        }
    }

    if let Ok(env) = RelayEnvelope::decode(data) {
        let encoded = env.encode().unwrap();
        assert_eq!(RelayEnvelope::decode(&encoded).unwrap(), env);
    }
    if let Ok(text) = std::str::from_utf8(data) {
        let _ = Topic::parse(text);
        let _ = TopicFilter::parse(text);
    }

    #[cfg(feature = "cluster")]
    exercise_cluster_decoders(data);
}

#[cfg(feature = "cluster")]
fn exercise_cluster_decoders(data: &[u8]) {
    use nexar::cluster::{ClusterFrameHeader, CompressedTensor, decode_split_payload};

    if let Ok(hdr) = ClusterFrameHeader::decode(data, MAX_FRAME_BYTES) {
        let encoded = hdr.encode(MAX_FRAME_BYTES).unwrap();
        assert_eq!(
            ClusterFrameHeader::decode(&encoded, MAX_FRAME_BYTES).unwrap(),
            hdr
        );
    }
    let _ = decode_split_payload(data);
    if let Ok(tensor) = CompressedTensor::decode(data) {
        let encoded = tensor.encode().unwrap();
        let rt = CompressedTensor::decode(&encoded).unwrap();
        assert_eq!(tensor.total_len, rt.total_len);
        assert_eq!(tensor.indices, rt.indices);
        assert_eq!(tensor.values.len(), rt.values.len());
        for (a, b) in tensor.values.iter().zip(rt.values.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}

fn build_valid_seeds() -> Vec<Vec<u8>> {
    let mut seeds = Vec::new();

    let caps = Capabilities {
        protocol_min: 1,
        protocol_max: PROTOCOL_VERSION,
        feature_flags: FeatureFlags::DATAGRAMS | FeatureFlags::VERIFIED_STREAM,
        max_frame_bytes: 64 * 1024,
        max_concurrent_streams: 32,
        max_datagram_bytes: 1200,
        traffic_class: TrafficClass::Control,
        transport_mask: 0b11,
        codec_mask: CodecFlags::RAW_BYTES,
        compression_mask: CompressionFlags::NONE | CompressionFlags::LZ4 | CompressionFlags::ZSTD,
    };
    seeds.push(caps.encode().unwrap().to_vec());

    let mux_hdr = FrameHeader {
        kind: FrameKind::Data,
        priority: 3,
        flags: 0,
        stream_id: 4,
        len: 4,
    };
    let mut mux_buf = mux_hdr.encode().to_vec();
    mux_buf.extend_from_slice(b"test");
    seeds.push(mux_buf);

    let mut rpc_hdr = Vec::with_capacity(CALL_HEADER_FIXED_LEN + 2);
    rpc_hdr.extend_from_slice(&RPC_MAGIC);
    rpc_hdr.push(RPC_WIRE_VERSION);
    rpc_hdr.push(0); // Unary
    rpc_hdr.push(0); // codec_id
    rpc_hdr.push(0); // flags
    rpc_hdr.extend_from_slice(&7u32.to_le_bytes());
    rpc_hdr.extend_from_slice(&1000u64.to_le_bytes());
    rpc_hdr.extend_from_slice(&2u16.to_le_bytes());
    rpc_hdr.extend_from_slice(b"hi");
    seeds.push(rpc_hdr);

    let mut vs_hdr = Vec::new();
    vs_hdr.extend_from_slice(&STREAM_MAGIC);
    vs_hdr.push(STREAM_WIRE_VERSION);
    vs_hdr.push(4); // Complete
    vs_hdr.extend_from_slice(&0u32.to_le_bytes());
    seeds.push(vs_hdr);

    let topic = Topic::parse("fleet/node/telemetry").unwrap();
    let header = RelayHeader {
        version: RELAY_WIRE_VERSION,
        id: EnvelopeId::from_bytes([0x42; 16]),
        origin: PeerId::from_spki_sha256([0x11; 32]),
        target: RelayTarget::Topic(topic),
        ttl: 4,
        max_hops: 4,
        created_at_ms: 100,
        expires_at_ms: 200,
        priority: Priority::NORMAL,
        flags: 0,
        visited_hops: Vec::new(),
    };
    let env = RelayEnvelope::new_unsigned(header, Bytes::from_static(b"payload"));
    seeds.push(env.encode().unwrap().to_vec());

    #[cfg(feature = "cluster")]
    {
        use nexar::cluster::{ClusterFrameHeader, CompressedTensor, MsgKind, encode_split_payload};

        let chdr = ClusterFrameHeader {
            msg_kind: MsgKind::Data,
            flags: 0,
            hop_ttl: 3,
            comm_id: 9,
            src_rank: 0,
            dst_rank: 1,
            tag: 55,
            payload_len: 4,
        };
        seeds.push(chdr.encode(MAX_FRAME_BYTES).unwrap().to_vec());
        seeds.push(encode_split_payload(1, 0, Some(2), 7).to_vec());
        let tensor = CompressedTensor {
            total_len: 8,
            indices: vec![1, 5],
            values: vec![1.5, -2.25],
        };
        seeds.push(tensor.encode().unwrap().to_vec());
    }

    seeds
}

fn mutate_seed(seed: &[u8], rng: &mut SplitMix64, out: &mut Vec<u8>) {
    // Truncation at every offset.
    for len in 0..=seed.len() {
        exercise_all_decoders(&seed[..len]);
    }

    // Single-bit flips across the seed.
    for byte_idx in 0..seed.len() {
        for bit in 0..8u8 {
            out.clear();
            out.extend_from_slice(seed);
            out[byte_idx] ^= 1 << bit;
            exercise_all_decoders(out);
        }
    }

    // Byte swaps and trailing-byte appends.
    for _ in 0..64 {
        out.clear();
        out.extend_from_slice(seed);
        if out.len() >= 2 {
            let a = rng.next_usize(out.len());
            let b = rng.next_usize(out.len());
            out.swap(a, b);
        }
        exercise_all_decoders(out);

        let extra = 1 + rng.next_usize(16);
        let base = out.len();
        out.resize(base + extra, 0);
        rng.fill_bytes(&mut out[base..]);
        exercise_all_decoders(out);
    }
}

fn count_seed_mutations(seeds: &[Vec<u8>]) -> usize {
    seeds
        .iter()
        .map(|s| (s.len() + 1) + (s.len() * 8) + 128)
        .sum()
}

fn exercise_extreme_lengths_and_bombs() {
    let mut out_buf = Vec::new();

    // Zstd frame header with huge window descriptor (DoS bomb attempt).
    let zstd_bomb: [u8; 8] = [0x28, 0xB5, 0x2F, 0xFD, 0x00, 0xFF, 0x00, 0x00];
    assert!(decompress_chunk(CompressionAlg::Zstd, &zstd_bomb, 64, &mut out_buf).is_err());
    assert!(
        decompress_chunk(
            CompressionAlg::Zstd,
            &zstd_bomb,
            VERIFIED_CHUNK_BYTES + 1,
            &mut out_buf
        )
        .is_err()
    );
    assert!(
        decompress_chunk(
            CompressionAlg::Lz4,
            &zstd_bomb,
            u32::MAX as usize,
            &mut out_buf
        )
        .is_err()
    );

    // Extreme length prefixes across frame decoders.
    for extreme_u32 in [
        u32::MAX,
        (MAX_FRAME_BYTES as u32) + 1,
        (MAX_RPC_BYTES as u32) + 1,
        (VERIFIED_CHUNK_BYTES as u32) + 1,
    ] {
        let hdr = FrameHeader {
            kind: FrameKind::Data,
            priority: 0,
            flags: 0,
            stream_id: 0,
            len: extreme_u32,
        };
        let mut cursor = Cursor::new(hdr.encode());
        assert!(
            poll_now(read_mux_frame(&mut cursor, MAX_FRAME_BYTES))
                .unwrap()
                .is_err()
        );

        let mut rpc_buf = [1u8, 0, 0, 0, 0];
        rpc_buf[1..5].copy_from_slice(&extreme_u32.to_le_bytes());
        let mut rpc_stream = SliceRecvStream::new(&rpc_buf);
        assert!(
            poll_now(read_rpc_frame(&mut rpc_stream, MAX_RPC_BYTES))
                .unwrap()
                .is_err()
        );

        let mut vs_buf = [0u8; 10];
        vs_buf[..4].copy_from_slice(&STREAM_MAGIC);
        vs_buf[4] = STREAM_WIRE_VERSION;
        vs_buf[5] = 3;
        vs_buf[6..10].copy_from_slice(&extreme_u32.to_le_bytes());
        let mut vs_stream = SliceRecvStream::new(&vs_buf);
        assert!(
            poll_now(read_stream_frame(&mut vs_stream))
                .unwrap()
                .is_err()
        );
    }

    // Extreme u64 length prefix for cluster header when enabled.
    #[cfg(feature = "cluster")]
    {
        use nexar::cluster::{CLUSTER_FRAME_MAGIC, CLUSTER_WIRE_VERSION, ClusterFrameHeader};

        for extreme_u64 in [u64::MAX, MAX_FRAME_BYTES + 1] {
            let mut buf = [0u8; 41];
            buf[..4].copy_from_slice(&CLUSTER_FRAME_MAGIC);
            buf[4] = CLUSTER_WIRE_VERSION;
            buf[5] = 1;
            buf[7..9].copy_from_slice(&1u16.to_le_bytes());
            buf[33..41].copy_from_slice(&extreme_u64.to_le_bytes());
            assert!(ClusterFrameHeader::decode(&buf, MAX_FRAME_BYTES).is_err());
        }
    }
}

#[test]
fn deterministic_wire_decoder_fuzz_stress() {
    let mut rng = SplitMix64(0xD15E_A5E5_F00D_CAFE);
    let mut buf = Vec::with_capacity(520);
    let mut total_inputs = 0usize;

    // 1. Valid seed mutations (truncation, single-bit flips, swaps, appends).
    let seeds = build_valid_seeds();
    for seed in &seeds {
        mutate_seed(seed, &mut rng, &mut buf);
    }
    total_inputs += count_seed_mutations(&seeds);

    // 2. Random bytes across boundary lengths 0..=512.
    for len in 0..=512 {
        buf.resize(len, 0);
        rng.fill_bytes(&mut buf);
        exercise_all_decoders(&buf);
        total_inputs += 1;
    }

    // 3. Known wire magics with random bodies.
    let magics: [&[u8; 4]; 5] = [
        b"NXCP",
        &RPC_MAGIC,
        &STREAM_MAGIC,
        &RELAY_WIRE_MAGIC,
        b"NXCL",
    ];
    for magic in magics {
        for _ in 0..256 {
            let body_len = rng.next_usize(128);
            buf.resize(4 + body_len, 0);
            buf[..4].copy_from_slice(magic);
            rng.fill_bytes(&mut buf[4..]);
            exercise_all_decoders(&buf);
            total_inputs += 1;
        }
    }

    // 4. Additional pseudo-random inputs to guarantee >= 10,000 total cases.
    while total_inputs < MIN_TOTAL_INPUTS {
        let len = rng.next_usize(192);
        buf.resize(len, 0);
        rng.fill_bytes(&mut buf);
        exercise_all_decoders(&buf);
        total_inputs += 1;
    }

    // 5. Extreme length prefixes and crafted zstd bomb headers.
    exercise_extreme_lengths_and_bombs();
    assert!(total_inputs >= MIN_TOTAL_INPUTS);
}
