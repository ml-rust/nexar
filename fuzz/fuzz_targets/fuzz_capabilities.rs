#![no_main]

use libfuzzer_sys::fuzz_target;
use nexar_core::Capabilities;

fuzz_target!(|data: &[u8]| {
    if let Ok(caps) = Capabilities::decode(data) {
        let encoded = caps.encode().expect("valid decoded capabilities must re-encode");
        let roundtrip =
            Capabilities::decode(&encoded).expect("re-encoded capabilities must decode");
        assert_eq!(caps, roundtrip);
        assert_eq!(encoded.as_ref(), data);
    }
});
