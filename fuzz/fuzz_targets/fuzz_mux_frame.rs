#![no_main]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;
use nexar_fuzz::poll_now;
use nexar_transport::mux::{FRAME_HEADER_LEN, FrameHeader, read_frame};

const MAX_FRAME_BYTES: u64 = 64 * 1024;

fuzz_target!(|data: &[u8]| {
    if let Some(hdr_bytes) = data.get(..FRAME_HEADER_LEN)
        && let Ok(arr) = <[u8; FRAME_HEADER_LEN]>::try_from(hdr_bytes)
        && let Ok(hdr) = FrameHeader::decode(&arr)
    {
        let encoded = hdr.encode();
        let roundtrip = FrameHeader::decode(&encoded).expect("re-encoded header must decode");
        assert_eq!(hdr, roundtrip);
    }

    let mut cursor = Cursor::new(data);
    let _ = poll_now(read_frame(&mut cursor, MAX_FRAME_BYTES));
});
