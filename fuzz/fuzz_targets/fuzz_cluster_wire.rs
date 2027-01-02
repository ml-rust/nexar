#![no_main]

use libfuzzer_sys::fuzz_target;
use nexar_cluster::{ClusterFrameHeader, CompressedTensor, decode_split_payload};
use nexar_rdma::RdmaEndpointInfo;

const MAX_CLUSTER_MESSAGE_BYTES: u64 = 64 * 1024;

fuzz_target!(|data: &[u8]| {
    if let Ok(hdr) = ClusterFrameHeader::decode(data, MAX_CLUSTER_MESSAGE_BYTES) {
        let encoded = hdr
            .encode(MAX_CLUSTER_MESSAGE_BYTES)
            .expect("valid decoded cluster header must re-encode");
        let roundtrip = ClusterFrameHeader::decode(&encoded, MAX_CLUSTER_MESSAGE_BYTES)
            .expect("re-encoded cluster header must decode");
        assert_eq!(hdr, roundtrip);
    }

    let _ = decode_split_payload(data);

    if let Ok(tensor) = CompressedTensor::decode(data) {
        let encoded = tensor
            .encode()
            .expect("valid decoded compressed tensor must re-encode");
        let roundtrip =
            CompressedTensor::decode(&encoded).expect("re-encoded compressed tensor must decode");
        assert_eq!(tensor.total_len, roundtrip.total_len);
        assert_eq!(tensor.indices, roundtrip.indices);
        assert_eq!(tensor.values.len(), roundtrip.values.len());
        for (a, b) in tensor.values.iter().zip(roundtrip.values.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    if let Ok(info) = RdmaEndpointInfo::decode(data) {
        let encoded = info.encode();
        let roundtrip =
            RdmaEndpointInfo::decode(&encoded).expect("re-encoded rdma endpoint info must decode");
        assert_eq!(info, roundtrip);
        assert_eq!(encoded.as_ref(), data);
    }
});
