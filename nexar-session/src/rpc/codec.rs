//! Pluggable RPC payload codecs (`RawBytes`, `rkyv`, `postcard`, `json`).

use bytes::Bytes;
use nexar_core::CodecFlags;

use crate::rpc::error::RpcError;

/// Static wire metadata for an RPC payload codec.
pub trait CodecInfo {
    /// Numeric codec identifier carried in [`CallHeader`](crate::rpc::wire::CallHeader).
    fn codec_id() -> u8;

    /// Capability bitmask flag from [`CodecFlags`].
    fn codec_flag() -> u32;
}

/// Typed serializer and deserializer for RPC payloads.
pub trait RpcCodec<T>: CodecInfo {
    /// Encodes `value` into wire payload bytes.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError::Codec`] if serialization fails.
    fn encode(value: &T) -> Result<Bytes, RpcError>;

    /// Decodes wire payload bytes into `T`.
    ///
    /// # Errors
    ///
    /// Returns [`RpcError::Codec`] if deserialization or validation fails.
    fn decode(bytes: &[u8]) -> Result<T, RpcError>;
}

/// Maps a wire codec identifier to its corresponding [`CodecFlags`] bit.
#[must_use]
pub const fn codec_flag_for_id(codec_id: u8) -> Option<u32> {
    match codec_id {
        1 => Some(CodecFlags::RAW_BYTES),
        2 => Some(CodecFlags::RKYV),
        3 => Some(CodecFlags::POSTCARD),
        4 => Some(CodecFlags::JSON),
        _ => None,
    }
}

/// Pass-through codec for raw [`Bytes`] payloads.
pub struct RawBytesCodec;

impl CodecInfo for RawBytesCodec {
    fn codec_id() -> u8 {
        1
    }

    fn codec_flag() -> u32 {
        CodecFlags::RAW_BYTES
    }
}

impl RpcCodec<Bytes> for RawBytesCodec {
    fn encode(value: &Bytes) -> Result<Bytes, RpcError> {
        Ok(value.clone())
    }

    fn decode(bytes: &[u8]) -> Result<Bytes, RpcError> {
        Ok(Bytes::copy_from_slice(bytes))
    }
}

/// Zero-copy `rkyv` codec with `bytecheck` validation enabled on decode.
///
/// Unaligned input buffers are copied into a 16-byte-aligned [`rkyv::util::AlignedVec`]
/// before validation. Archived types requiring alignment greater than 16 bytes must be
/// provided in an already-aligned buffer.
#[cfg(feature = "codec-rkyv")]
pub struct RkyvCodec;

#[cfg(feature = "codec-rkyv")]
impl CodecInfo for RkyvCodec {
    fn codec_id() -> u8 {
        2
    }

    fn codec_flag() -> u32 {
        CodecFlags::RKYV
    }
}

#[cfg(feature = "codec-rkyv")]
impl<T> RpcCodec<T> for RkyvCodec
where
    T: rkyv::Archive
        + for<'a> rkyv::Serialize<
            rkyv::api::high::HighSerializer<
                rkyv::util::AlignedVec,
                rkyv::ser::allocator::ArenaHandle<'a>,
                rkyv::rancor::Error,
            >,
        >,
    T::Archived: for<'a> rkyv::bytecheck::CheckBytes<rkyv::api::high::HighValidator<'a, rkyv::rancor::Error>>
        + rkyv::Deserialize<T, rkyv::api::high::HighDeserializer<rkyv::rancor::Error>>,
{
    fn encode(value: &T) -> Result<Bytes, RpcError> {
        let encoded = rkyv::to_bytes::<rkyv::rancor::Error>(value)
            .map_err(|err| RpcError::Codec(format!("rkyv encode failed: {err}")))?;
        Ok(Bytes::copy_from_slice(&encoded))
    }

    fn decode(bytes: &[u8]) -> Result<T, RpcError> {
        let align = std::mem::align_of::<T::Archived>();
        if align <= 1 || bytes.as_ptr().align_offset(align) == 0 {
            rkyv::from_bytes::<T, rkyv::rancor::Error>(bytes)
                .map_err(|err| RpcError::Codec(format!("rkyv decode failed: {err}")))
        } else {
            let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
            aligned.extend_from_slice(bytes);
            rkyv::from_bytes::<T, rkyv::rancor::Error>(&aligned)
                .map_err(|err| RpcError::Codec(format!("rkyv decode failed: {err}")))
        }
    }
}

/// Compact binary `postcard` codec.
#[cfg(feature = "codec-postcard")]
pub struct PostcardCodec;

#[cfg(feature = "codec-postcard")]
impl CodecInfo for PostcardCodec {
    fn codec_id() -> u8 {
        3
    }

    fn codec_flag() -> u32 {
        CodecFlags::POSTCARD
    }
}

#[cfg(feature = "codec-postcard")]
impl<T> RpcCodec<T> for PostcardCodec
where
    T: serde::Serialize + serde::de::DeserializeOwned,
{
    fn encode(value: &T) -> Result<Bytes, RpcError> {
        let vec = postcard::to_allocvec(value)
            .map_err(|err| RpcError::Codec(format!("postcard encode failed: {err}")))?;
        Ok(Bytes::from(vec))
    }

    fn decode(bytes: &[u8]) -> Result<T, RpcError> {
        postcard::from_bytes::<T>(bytes)
            .map_err(|err| RpcError::Codec(format!("postcard decode failed: {err}")))
    }
}

/// UTF-8 JSON codec backed by `serde_json`.
#[cfg(feature = "codec-json")]
pub struct JsonCodec;

#[cfg(feature = "codec-json")]
impl CodecInfo for JsonCodec {
    fn codec_id() -> u8 {
        4
    }

    fn codec_flag() -> u32 {
        CodecFlags::JSON
    }
}

#[cfg(feature = "codec-json")]
impl<T> RpcCodec<T> for JsonCodec
where
    T: serde::Serialize + serde::de::DeserializeOwned,
{
    fn encode(value: &T) -> Result<Bytes, RpcError> {
        let vec = serde_json::to_vec(value)
            .map_err(|err| RpcError::Codec(format!("json encode failed: {err}")))?;
        Ok(Bytes::from(vec))
    }

    fn decode(bytes: &[u8]) -> Result<T, RpcError> {
        serde_json::from_slice::<T>(bytes)
            .map_err(|err| RpcError::Codec(format!("json decode failed: {err}")))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn raw_bytes_codec_roundtrip() {
        assert_eq!(RawBytesCodec::codec_id(), 1);
        assert_eq!(RawBytesCodec::codec_flag(), CodecFlags::RAW_BYTES);
        let input = Bytes::from_static(b"hello nexar rpc");
        let encoded = RawBytesCodec::encode(&input).unwrap();
        let decoded = RawBytesCodec::decode(&encoded).unwrap();
        assert_eq!(decoded, input);
    }

    #[cfg(feature = "codec-rkyv")]
    #[test]
    fn rkyv_codec_roundtrip_unaligned_and_malformed() {
        assert_eq!(RkyvCodec::codec_id(), 2);
        assert_eq!(RkyvCodec::codec_flag(), CodecFlags::RKYV);
        let input: (u64, String, Vec<u8>) = (42, "nexar".to_string(), vec![1, 2, 3, 4]);
        let encoded = RkyvCodec::encode(&input).unwrap();
        let decoded: (u64, String, Vec<u8>) = RkyvCodec::decode(&encoded).unwrap();
        assert_eq!(decoded, input);

        // Force an unaligned slice offset to exercise AlignedVec fallback.
        let mut shifted = vec![0xAAu8];
        shifted.extend_from_slice(&encoded);
        let decoded_shifted: (u64, String, Vec<u8>) = RkyvCodec::decode(&shifted[1..]).unwrap();
        assert_eq!(decoded_shifted, input);

        // Malformed bytes must return RpcError::Codec without panicking.
        let err = <RkyvCodec as RpcCodec<(u64, String, Vec<u8>)>>::decode(&[0xFF, 0x01, 0x02])
            .unwrap_err();
        assert!(matches!(err, RpcError::Codec(_)));
    }

    #[cfg(feature = "codec-postcard")]
    #[test]
    fn postcard_codec_roundtrip_and_malformed() {
        assert_eq!(PostcardCodec::codec_id(), 3);
        assert_eq!(PostcardCodec::codec_flag(), CodecFlags::POSTCARD);
        let input: (u32, String, Vec<u8>) = (7, "rpc".to_string(), vec![9, 8, 7]);
        let encoded = PostcardCodec::encode(&input).unwrap();
        let decoded: (u32, String, Vec<u8>) = PostcardCodec::decode(&encoded).unwrap();
        assert_eq!(decoded, input);

        let err =
            <PostcardCodec as RpcCodec<(u32, String, Vec<u8>)>>::decode(&[0xFF, 0xFF]).unwrap_err();
        assert!(matches!(err, RpcError::Codec(_)));
    }

    #[cfg(feature = "codec-json")]
    #[test]
    fn json_codec_roundtrip_and_malformed() {
        assert_eq!(JsonCodec::codec_id(), 4);
        assert_eq!(JsonCodec::codec_flag(), CodecFlags::JSON);
        let input: (u32, String) = (123, "json-ok".to_string());
        let encoded = JsonCodec::encode(&input).unwrap();
        let decoded: (u32, String) = JsonCodec::decode(&encoded).unwrap();
        assert_eq!(decoded, input);

        let err = <JsonCodec as RpcCodec<(u32, String)>>::decode(b"{bad json").unwrap_err();
        assert!(matches!(err, RpcError::Codec(_)));
    }
}
