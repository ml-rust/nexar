#![no_main]

use libfuzzer_sys::fuzz_target;
use nexar_fuzz::{SliceRecvStream, poll_now};
use nexar_session::rpc::{read_call_header, read_frame};

const MAX_MESSAGE_BYTES: usize = 64 * 1024;

fuzz_target!(|data: &[u8]| {
    let mut header_stream = SliceRecvStream::new(data);
    let _ = poll_now(read_call_header(&mut header_stream));

    let mut frame_stream = SliceRecvStream::new(data);
    let _ = poll_now(read_frame(&mut frame_stream, MAX_MESSAGE_BYTES));
});
