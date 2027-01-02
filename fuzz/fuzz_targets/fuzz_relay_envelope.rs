#![no_main]

use libfuzzer_sys::fuzz_target;
use nexar_session::relay::{RelayEnvelope, Topic, TopicFilter};

fuzz_target!(|data: &[u8]| {
    if let Ok(env) = RelayEnvelope::decode(data) {
        let encoded = env.encode().expect("valid decoded envelope must re-encode");
        let roundtrip = RelayEnvelope::decode(&encoded).expect("re-encoded envelope must decode");
        assert_eq!(env, roundtrip);
    }

    if let Ok(text) = std::str::from_utf8(data) {
        let _ = Topic::parse(text);
        let _ = TopicFilter::parse(text);
    }
});
