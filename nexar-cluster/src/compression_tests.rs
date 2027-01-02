//! Unit tests for gradient compression codecs and error-feedback residuals.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use super::*;

#[test]
fn compressed_tensor_codec_roundtrip_and_rejections() {
    let t = CompressedTensor {
        total_len: 8,
        indices: vec![1, 5, 7],
        values: vec![-2.5, 4.0, 0.25],
    };
    let encoded = t.encode().unwrap();
    let decoded = CompressedTensor::decode(&encoded).unwrap();
    assert_eq!(decoded, t);
    assert!(CompressedTensor::decode(&encoded[..8]).is_err());

    let bad_idx = CompressedTensor {
        total_len: 4,
        indices: vec![4],
        values: vec![1.0],
    };
    let bad_bytes = bad_idx.encode().unwrap();
    assert!(CompressedTensor::decode(&bad_bytes).is_err());
}

#[test]
fn no_compression_exact_roundtrip() {
    let mut comp = NoCompression;
    let input = vec![1.0_f32, -3.5, 0.0, 9.25];
    let packed = comp.compress(&input).unwrap();
    let mut out = vec![0.0_f32; input.len()];
    comp.decompress(&packed, &mut out).unwrap();
    assert_eq!(out, input);
}

#[test]
fn topk_error_feedback_conserves_total_sum() {
    let mut comp = TopK::new(0.25).unwrap();
    let input = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mut total = vec![0.0_f32; input.len()];
    let mut tmp = vec![0.0_f32; input.len()];
    for _ in 0..8 {
        let ct = comp.compress(&input).unwrap();
        assert_eq!(ct.indices.len(), 2);
        comp.decompress(&ct, &mut tmp).unwrap();
        for (t, v) in total.iter_mut().zip(tmp.iter()) {
            *t += *v;
        }
    }
    for i in 0..input.len() {
        let expected = input[i] * 8.0;
        let residual = comp.residual()[i];
        assert!((total[i] + residual - expected).abs() < 1e-4);
    }
    // Zero input drains residual down to zero in 4 steps.
    let zeros = vec![0.0_f32; input.len()];
    for _ in 0..4 {
        let ct = comp.compress(&zeros).unwrap();
        comp.decompress(&ct, &mut tmp).unwrap();
        for (t, v) in total.iter_mut().zip(tmp.iter()) {
            *t += *v;
        }
    }
    for i in 0..input.len() {
        assert!((total[i] - input[i] * 8.0).abs() < 1e-4);
        assert!(comp.residual()[i].abs() < 1e-6);
    }
}

#[test]
fn randomk_is_deterministic_for_same_seed_and_conserves_sum() {
    let input = vec![1.0_f32, -2.0, 3.0, -4.0, 5.0, -6.0];
    let mut a = RandomK::new(0.5, 12345).unwrap();
    let mut b = RandomK::new(0.5, 12345).unwrap();
    let c1 = a.compress(&input).unwrap();
    let c2 = b.compress(&input).unwrap();
    assert_eq!(c1, c2);
    assert_eq!(c1.indices.len(), 3);

    let mut total = vec![0.0_f32; input.len()];
    let mut tmp = vec![0.0_f32; input.len()];
    a.decompress(&c1, &mut tmp).unwrap();
    for (t, v) in total.iter_mut().zip(tmp.iter()) {
        *t += *v;
    }
    let zeros = vec![0.0_f32; input.len()];
    for _ in 0..16 {
        let ct = a.compress(&zeros).unwrap();
        a.decompress(&ct, &mut tmp).unwrap();
        for (t, v) in total.iter_mut().zip(tmp.iter()) {
            *t += *v;
        }
    }
    assert_eq!(total, input);
    assert!(a.residual().iter().all(|&v| v == 0.0));
    assert!(TopK::new(0.0).is_err());
    assert!(RandomK::new(1.5, 1).is_err());
}

#[test]
fn rejects_nnz_gt_total_duplicate_indices_and_residual_mismatch() {
    let too_many = CompressedTensor {
        total_len: 2,
        indices: vec![0, 1, 0],
        values: vec![1.0, 2.0, 3.0],
    };
    let too_many_bytes = too_many.encode().unwrap();
    assert!(matches!(
        CompressedTensor::decode(&too_many_bytes),
        Err(NexarError::DecodeFailed(_))
    ));
    assert!(matches!(
        NoCompression.decompress(&too_many, &mut [0.0; 2]),
        Err(NexarError::DecodeFailed(_))
    ));

    let dup = CompressedTensor {
        total_len: 4,
        indices: vec![1, 1],
        values: vec![2.0, 3.0],
    };
    let dup_bytes = dup.encode().unwrap();
    assert!(matches!(
        CompressedTensor::decode(&dup_bytes),
        Err(NexarError::DecodeFailed(_))
    ));
    assert!(matches!(
        NoCompression.decompress(&dup, &mut [0.0; 4]),
        Err(NexarError::DecodeFailed(_))
    ));

    let mut topk = TopK::new(0.5).unwrap();
    topk.compress(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    assert!(matches!(
        topk.compress(&[1.0, 2.0]),
        Err(NexarError::InvalidConfig(_))
    ));
    topk.reset_residual();
    assert!(topk.compress(&[1.0, 2.0]).is_ok());
}
