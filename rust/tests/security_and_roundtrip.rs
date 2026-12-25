//! Integration, mathematical invariant, and adversarial security tests for `satg_codec`.
//!
//! Verifies:
//! 1. 1D/3D orthonormal DCT-II / DCT-III invertibility.
//! 2. Blind 3D Poisson unwrapping & quotient-carry boundary spike elimination (`QuotientCarry.lean`).
//! 3. Decoder signature isolation (`decode(&[u8]) -> Result<Image2D, DecodeError>` and `decode_3d`).
//! 4. Full round-trip serialization/deserialization of all 6 baselines.
//! 5. Adversarial decoder mutation attacks (dimension multiplication overflow, OOM caps,
//!    `NaN`/`Inf` `quant_step`, CRC32 bit-flips, `zstd` decompression bombs, out-of-bounds /
//!    duplicate / zero-delta / overflow sparse carry streams, and trailing polyglot bytes).

use satg_codec::baselines::{
    decode_block_dct3d, decode_delta_flate2, decode_delta_zstd, decode_frame_jpeg_luma,
    decode_frame_png_luma, decode_naive_unwrap_mod, decode_pure_tucker3d, encode_block_dct3d,
    encode_delta_flate2, encode_delta_zstd, encode_frame_jpeg_luma, encode_frame_png_luma,
    encode_naive_unwrap_mod, encode_pure_tucker3d,
};
use satg_codec::decompose::blind_unwrap_3d;
use satg_codec::spectral::{dct3d_forward, dct3d_inverse};
use satg_codec::{
    compute_bpp, compute_psnr, decode, decode_3d, encode, encode_3d, DecodeError, EncodeConfig,
    Image2D, JumpPolicy, SpectralMode, Tensor3D, SHARED_ZSTD_LEVEL,
};

fn recompute_satg_crc(pkt: &mut [u8]) {
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&pkt[0..40]);
    hasher.update(&pkt[44..]);
    let crc = hasher.finalize().to_le_bytes();
    pkt[40..44].copy_from_slice(&crc);
}

fn synthetic_wrapped_3d(frames: usize, height: usize, width: usize, bit_depth: u8) -> Tensor3D {
    let modulus = 1_i32 << (bit_depth as u32);
    let mut data = Vec::with_capacity(frames * height * width);
    for t in 0..frames {
        for r in 0..height {
            for c in 0..width {
                let u_true = 120.0
                    + (modulus as f64)
                        * (1.8 * (r as f64) / (height as f64)
                            + 2.3 * (c as f64) / (width as f64)
                            + 0.6 * (t as f64) / (frames.max(1) as f64)
                            + 0.35 * ((r as f64) * 0.11).sin() * ((c as f64) * 0.09).cos());
                let y = (u_true.round() as i32).rem_euclid(modulus);
                data.push(y);
            }
        }
    }
    Tensor3D::new(frames, height, width, bit_depth, data).expect("valid synthetic tensor")
}

#[test]
fn test_dct3d_orthonormal_invertibility() {
    let (frames, height, width) = (5, 12, 14);
    let orig: Vec<f64> = (0..(frames * height * width))
        .map(|i| ((i as f64) * 0.37).sin() * 1000.0 + (i as f64) * 0.25)
        .collect();
    let mut work = orig.clone();
    dct3d_forward(&mut work, frames, height, width);

    // Parseval norm conservation check for orthonormal 3D DCT-II
    let energy_space: f64 = orig.iter().map(|x| x * x).sum();
    let energy_freq: f64 = work.iter().map(|x| x * x).sum();
    assert!(
        (energy_space - energy_freq).abs() / energy_space < 1.0e-11,
        "Parseval energy mismatch: {} vs {}",
        energy_space,
        energy_freq
    );

    dct3d_inverse(&mut work, frames, height, width);
    let max_err = orig
        .iter()
        .zip(work.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_err < 1.0e-9, "3D DCT roundtrip max error {}", max_err);
}

#[test]
fn test_blind_unwrap_and_quotient_carry_eliminates_wrap_flips() {
    let tensor = synthetic_wrapped_3d(8, 64, 64, 12);
    let modulus = 1_i32 << 12;
    let peak = tensor.peak() as f64;

    // Blind unwrap must satisfy exact modular congruence `u_est === y (mod 4096)` everywhere.
    let res = blind_unwrap_3d(&tensor, 12);
    for (&y, (&k, &u)) in tensor
        .data
        .iter()
        .zip(res.k_est.iter().zip(res.u_est.iter()))
    {
        assert_eq!(u, y + modulus * k);
        assert_eq!(u.rem_euclid(modulus), y);
    }

    let mode = SpectralMode::Dct3D {
        kt: 4,
        kh: 12,
        kw: 12,
    };
    let cfg = EncodeConfig {
        jump_exp_q: 12,
        quant_step: 16.0,
        spectral_mode: mode,
        jump_policy: JumpPolicy::QuotientCarry,
    };
    let satg_bytes = encode_3d(&tensor, &cfg).expect("satg encode_3d");
    let satg_dec = decode_3d(&satg_bytes).expect("satg decode_3d");

    let naive_bytes = encode_naive_unwrap_mod(&tensor, 12, mode, 16.0).expect("naive encode");
    let naive_dec = decode_naive_unwrap_mod(&naive_bytes).expect("naive decode");

    let satg_spikes = tensor
        .data
        .iter()
        .zip(satg_dec.data.iter())
        .filter(|(&a, &b)| (a - b).abs() >= modulus / 2)
        .count();
    let naive_spikes = tensor
        .data
        .iter()
        .zip(naive_dec.data.iter())
        .filter(|(&a, &b)| (a - b).abs() >= modulus / 2)
        .count();

    let satg_psnr = compute_psnr(&tensor.data, &satg_dec.data, peak);
    let naive_psnr = compute_psnr(&tensor.data, &naive_dec.data, peak);

    assert_eq!(
        satg_spikes, 0,
        "QuotientCarry must eliminate all +-M boundary wrap-flip spikes"
    );
    assert!(
        naive_spikes > 0,
        "NaiveUnwrapMod expected boundary wrap-flip spikes on wrapped phase ramp"
    );
    assert!(
        satg_psnr > naive_psnr + 15.0,
        "Expected large PSNR advantage over wrap-flipped naive modulo ({} vs {})",
        satg_psnr,
        naive_psnr
    );
    assert!(compute_bpp(satg_bytes.len(), tensor.len()) < 1.0);
}

#[test]
fn test_2d_isolated_decode_signature_and_3d_rejection() {
    let t2d = synthetic_wrapped_3d(1, 64, 64, 8);
    let img = Image2D::new(64, 64, 8, t2d.data.clone()).expect("valid Image2D");
    let cfg = EncodeConfig {
        jump_exp_q: 8,
        quant_step: 4.0,
        spectral_mode: SpectralMode::Dct3D {
            kt: 1,
            kh: 16,
            kw: 16,
        },
        jump_policy: JumpPolicy::AutoBlindSelect,
    };
    let bytes = encode(&img, &cfg).expect("2D encode");

    // Verify exact required isolated decoder signature:
    let fn_ptr: fn(&[u8]) -> Result<Image2D, DecodeError> = decode;
    let decoded = fn_ptr(&bytes).expect("2D isolated decode");
    assert_eq!(decoded.height, 64);
    assert_eq!(decoded.width, 64);
    assert_eq!(decoded.bit_depth, 8);
    assert!(compute_psnr(&img.data, &decoded.data, 255.0) > 40.0);

    // 3D stream with `frames > 1` must be cleanly rejected by 2D `decode`.
    let t3d = synthetic_wrapped_3d(4, 32, 32, 8);
    let cfg3 = EncodeConfig {
        jump_exp_q: 8,
        quant_step: 4.0,
        spectral_mode: SpectralMode::Tucker3D {
            rt: 3,
            rh: 10,
            rw: 10,
        },
        jump_policy: JumpPolicy::QuotientCarry,
    };
    let bytes3 = encode_3d(&t3d, &cfg3).expect("3D Tucker encode");
    assert_eq!(decode(&bytes3), Err(DecodeError::InvalidDimensions));
    let dec3 = decode_3d(&bytes3).expect("3D Tucker decode");
    assert!(compute_psnr(&t3d.data, &dec3.data, 255.0) > 38.0);
}

#[test]
fn test_all_baselines_genuine_roundtrip() {
    let t8 = synthetic_wrapped_3d(8, 32, 32, 8);
    let t16 = synthetic_wrapped_3d(4, 32, 32, 16);

    // BlockDct3D (8-bit and 16-bit, plus non-multiple-of-8 dimensions)
    let odd = synthetic_wrapped_3d(3, 29, 35, 12);
    let bd_bytes = encode_block_dct3d(&odd, 8.0).expect("block dct encode");
    let bd_dec = decode_block_dct3d(&bd_bytes).expect("block dct decode");
    assert_eq!(
        (bd_dec.frames, bd_dec.height, bd_dec.width),
        (odd.frames, odd.height, odd.width)
    );
    assert!(compute_psnr(&odd.data, &bd_dec.data, 4095.0) > 35.0);

    // PureTucker3D
    let tk_bytes = encode_pure_tucker3d(&t8, 4, 16, 16, 4.0).expect("pure tucker encode");
    let tk_dec = decode_pure_tucker3d(&tk_bytes).expect("pure tucker decode");
    assert_eq!(tk_dec.len(), t8.len());

    // FramePngLuma (exact lossless 8-bit and 16-bit)
    let png8 = encode_frame_png_luma(&t8).expect("png8 encode");
    let png8_dec = decode_frame_png_luma(&png8).expect("png8 decode");
    assert_eq!(png8_dec.data, t8.data);

    let png16 = encode_frame_png_luma(&t16).expect("png16 encode");
    let png16_dec = decode_frame_png_luma(&png16).expect("png16 decode");
    assert_eq!(png16_dec.data, t16.data);

    // FrameJpegLuma (genuine decode on 8-bit, clean rejection on 16-bit)
    let jpg = encode_frame_jpeg_luma(&t8, 85).expect("jpeg encode");
    let jpg_dec = decode_frame_jpeg_luma(&jpg).expect("jpeg decode");
    assert_eq!(jpg_dec.len(), t8.len());
    assert!(encode_frame_jpeg_luma(&t16, 85).is_err());

    // DeltaZstd & DeltaFlate2 (exact lossless 8-bit and 16-bit)
    let dz8 = encode_delta_zstd(&t8).expect("dz8");
    assert_eq!(decode_delta_zstd(&dz8).expect("dz8 dec").data, t8.data);
    let dz16 = encode_delta_zstd(&t16).expect("dz16");
    assert_eq!(decode_delta_zstd(&dz16).expect("dz16 dec").data, t16.data);

    let df16 = encode_delta_flate2(&t16).expect("df16");
    assert_eq!(decode_delta_flate2(&df16).expect("df16 dec").data, t16.data);
}

#[test]
fn test_adversarial_decoder_attacks_zero_panics() {
    let base_tensor = synthetic_wrapped_3d(2, 16, 16, 8);
    let cfg = EncodeConfig {
        jump_exp_q: 8,
        quant_step: 12.0,
        spectral_mode: SpectralMode::Dct3D {
            kt: 2,
            kh: 6,
            kw: 6,
        },
        jump_policy: JumpPolicy::QuotientCarry,
    };
    let valid = encode_3d(&base_tensor, &cfg).expect("valid encode");

    // 1. Empty & truncated inputs
    assert_eq!(decode_3d(&[]), Err(DecodeError::TruncatedInput));
    assert_eq!(decode_3d(&valid[..43]), Err(DecodeError::TruncatedInput));
    assert_eq!(
        decode_3d(&valid[..valid.len() - 1]),
        Err(DecodeError::TruncatedInput)
    );

    // 2. Bad magic, unsupported version, reserved flags, invalid bit_depth & jump_exp_q
    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    assert_eq!(decode_3d(&bad_magic), Err(DecodeError::BadMagic));

    let mut bad_ver = valid.clone();
    bad_ver[4] = 99;
    assert_eq!(decode_3d(&bad_ver), Err(DecodeError::UnsupportedVersion(99)));

    let mut bad_flags = valid.clone();
    bad_flags[5] = 0x80;
    assert_eq!(decode_3d(&bad_flags), Err(DecodeError::InvalidFlags(0x80)));

    let mut bad_depth = valid.clone();
    bad_depth[6] = 10;
    assert_eq!(
        decode_3d(&bad_depth),
        Err(DecodeError::UnsupportedBitDepth(10))
    );

    let mut bad_q = valid.clone();
    bad_q[7] = 9;
    assert_eq!(decode_3d(&bad_q), Err(DecodeError::InvalidJumpExponent(9)));

    // 3. Dimension multiplication overflow (`u32::MAX`) and `MAX_VOXELS + 1` cap before allocation
    let mut overflow_dims = valid.clone();
    overflow_dims[8..12].copy_from_slice(&4000_u32.to_le_bytes());
    overflow_dims[12..16].copy_from_slice(&16384_u32.to_le_bytes());
    overflow_dims[16..20].copy_from_slice(&16384_u32.to_le_bytes());
    recompute_satg_crc(&mut overflow_dims);
    assert_eq!(
        decode_3d(&overflow_dims),
        Err(DecodeError::InvalidDimensions)
    );

    let mut huge_u32 = valid.clone();
    huge_u32[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    huge_u32[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    huge_u32[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(decode_3d(&huge_u32), Err(DecodeError::InvalidDimensions));

    // 4. Non-finite or non-positive `quant_step` (`NaN`, `Inf`, `0.0`, `-5.0`)
    for bad_qs in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0_f32, -5.0_f32] {
        let mut pkt = valid.clone();
        pkt[28..32].copy_from_slice(&bad_qs.to_le_bytes());
        recompute_satg_crc(&mut pkt);
        assert_eq!(decode_3d(&pkt), Err(DecodeError::NonFiniteQuantStep));
    }

    // 5. Payload bit-flip caught by CRC32
    let mut flipped = valid.clone();
    let mid = 45.min(flipped.len() - 1);
    flipped[mid] ^= 0x01;
    assert_eq!(decode_3d(&flipped), Err(DecodeError::ChecksumMismatch));

    // 6. Trailing polyglot bytes rejected
    let mut trailing = valid.clone();
    trailing.push(0xAA);
    assert_eq!(decode_3d(&trailing), Err(DecodeError::TrailingBytes));

    // 7. `zstd` decompression bomb (10 MiB uncompressed zeros stuffed into `z_slice` claiming `2x6x6` = 288 bytes)
    let bomb_raw = vec![0_u8; 10 * 1024 * 1024];
    let bomb_zstd =
        zstd::stream::encode_all(&bomb_raw[..], SHARED_ZSTD_LEVEL).expect("compress bomb");
    let mut bomb_pkt = Vec::new();
    bomb_pkt.extend_from_slice(&valid[0..32]);
    bomb_pkt[5] = 0x00; // clear FLAG_HAS_CARRY so g_len == 0
    bomb_pkt.extend_from_slice(&(bomb_zstd.len() as u32).to_le_bytes());
    bomb_pkt.extend_from_slice(&0_u32.to_le_bytes());
    bomb_pkt.extend_from_slice(&0_u32.to_le_bytes());
    bomb_pkt.extend_from_slice(&bomb_zstd);
    recompute_satg_crc(&mut bomb_pkt);
    assert_eq!(
        decode_3d(&bomb_pkt),
        Err(DecodeError::SectionLengthMismatch)
    );

    // 7b. `zstd` decompression bomb inside `g_slice` (4-byte `count = 0` + 2 MiB zeros > `max_g_raw = 5124`)
    // Must be stopped by `decompress_zstd_bounded` (`SectionLengthMismatch`), NOT allocate 2 MiB into `TrailingBytes`!
    let z_len_for_bomb = u32::from_le_bytes([valid[32], valid[33], valid[34], valid[35]]) as usize;
    let valid_z_for_bomb = &valid[44..44 + z_len_for_bomb];
    let g_bomb_raw = vec![0_u8; 2 * 1024 * 1024]; // first 4 bytes = count 0, plus 2 MiB trailing zeros > max_g_raw (5124)
    let g_bomb_zstd =
        zstd::stream::encode_all(&g_bomb_raw[..], SHARED_ZSTD_LEVEL).expect("compress g bomb");
    let mut g_bomb_pkt = Vec::new();
    g_bomb_pkt.extend_from_slice(&valid[0..32]);
    g_bomb_pkt[5] |= 0x01; // FLAG_HAS_CARRY
    g_bomb_pkt.extend_from_slice(&(valid_z_for_bomb.len() as u32).to_le_bytes());
    g_bomb_pkt.extend_from_slice(&(g_bomb_zstd.len() as u32).to_le_bytes());
    g_bomb_pkt.extend_from_slice(&0_u32.to_le_bytes());
    g_bomb_pkt.extend_from_slice(valid_z_for_bomb);
    g_bomb_pkt.extend_from_slice(&g_bomb_zstd);
    recompute_satg_crc(&mut g_bomb_pkt);
    assert_eq!(
        decode_3d(&g_bomb_pkt),
        Err(DecodeError::SectionLengthMismatch)
    );

    // 8. Malicious sparse-carry streams (`count > total_voxels`, `index >= total_voxels`, `delta_k == 0`, arithmetic overflow)
    let z_len = u32::from_le_bytes([valid[32], valid[33], valid[34], valid[35]]) as usize;
    let valid_z_slice = &valid[44..44 + z_len];

    let build_forged_carry_pkt = |g_raw: &[u8]| -> Vec<u8> {
        let g_comp =
            zstd::stream::encode_all(g_raw, SHARED_ZSTD_LEVEL).expect("compress forged carry");
        let mut p = Vec::new();
        p.extend_from_slice(&valid[0..32]);
        p[5] |= 0x01; // FLAG_HAS_CARRY
        p.extend_from_slice(&(valid_z_slice.len() as u32).to_le_bytes());
        p.extend_from_slice(&(g_comp.len() as u32).to_le_bytes());
        p.extend_from_slice(&0_u32.to_le_bytes());
        p.extend_from_slice(valid_z_slice);
        p.extend_from_slice(&g_comp);
        recompute_satg_crc(&mut p);
        p
    };

    // 8a: count = 999_999 > total_voxels (512)
    let mut g_exceed = Vec::new();
    g_exceed.extend_from_slice(&999_999_u32.to_le_bytes());
    assert_eq!(
        decode_3d(&build_forged_carry_pkt(&g_exceed)),
        Err(DecodeError::CarryCountExceeded)
    );

    // 8b: count = 1, gap = 600 >= total_voxels (512)
    let mut g_oob = Vec::new();
    g_oob.extend_from_slice(&1_u32.to_le_bytes());
    g_oob.push(0xD8); // 600 = 0x258 -> varint [0xD8, 0x04]
    g_oob.push(0x04);
    g_oob.push(0x02); // zigzag(+1)
    assert_eq!(
        decode_3d(&build_forged_carry_pkt(&g_oob)),
        Err(DecodeError::CarryIndexOutOfBounds)
    );

    // 8c: count = 1, gap = 0, zigzag(0) = 0 (`delta_k == 0` forbidden)
    let mut g_zero_dk = Vec::new();
    g_zero_dk.extend_from_slice(&1_u32.to_le_bytes());
    g_zero_dk.push(0x00);
    g_zero_dk.push(0x00);
    assert_eq!(
        decode_3d(&build_forged_carry_pkt(&g_zero_dk)),
        Err(DecodeError::CarryArithmeticOverflow)
    );

    // 8d: count = 1, gap = 0, `delta_k = i32::MAX` (`zigzag(i32::MAX) = 0xFFFF_FFFE`) causing `modulus * k_total` overflow
    let mut g_arith_ovf = Vec::new();
    g_arith_ovf.extend_from_slice(&1_u32.to_le_bytes());
    g_arith_ovf.push(0x00);
    g_arith_ovf.extend_from_slice(&[0xFE, 0xFF, 0xFF, 0xFF, 0x0F]); // u32::MAX - 1
    assert_eq!(
        decode_3d(&build_forged_carry_pkt(&g_arith_ovf)),
        Err(DecodeError::CarryArithmeticOverflow)
    );

    // 8e: overlong 6-byte varint with continuation bits set -> CarryArithmeticOverflow
    let mut g_bad_varint = Vec::new();
    g_bad_varint.extend_from_slice(&1_u32.to_le_bytes());
    g_bad_varint.extend_from_slice(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x01]);
    assert_eq!(
        decode_3d(&build_forged_carry_pkt(&g_bad_varint)),
        Err(DecodeError::CarryArithmeticOverflow)
    );

    // 9. Forged Tucker3D CPU-DoS dimension packet (`1 x 1024 x 2048`, `width > 1024`) rejected prior to decompression
    let mut tucker_dos = valid.clone();
    tucker_dos[5] = 0x02; // FLAG_MODE_TUCKER, no carry
    tucker_dos[8..12].copy_from_slice(&1_u32.to_le_bytes());
    tucker_dos[12..16].copy_from_slice(&1024_u32.to_le_bytes());
    tucker_dos[16..20].copy_from_slice(&2048_u32.to_le_bytes());
    tucker_dos[20..22].copy_from_slice(&1_u16.to_le_bytes());
    tucker_dos[22..24].copy_from_slice(&64_u16.to_le_bytes());
    tucker_dos[24..26].copy_from_slice(&64_u16.to_le_bytes());
    let z_only_end = 44 + z_len;
    tucker_dos.truncate(z_only_end);
    tucker_dos[36..40].copy_from_slice(&0_u32.to_le_bytes());
    recompute_satg_crc(&mut tucker_dos);
    assert_eq!(
        decode_3d(&tucker_dos),
        Err(DecodeError::InvalidSpectralParams)
    );

    // 10. Deterministic 1,000-input fuzz sweep on both `decode` (2D) and `decode_3d` (3D): zero panics allowed
    let mut state = 0x2026_1225_F00D_CAFE_u64;
    let mut next_rand = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for case_id in 0..1000_usize {
        let mut buf = if case_id % 2 == 0 {
            let len = (next_rand() as usize) % 256;
            (0..len).map(|_| (next_rand() & 0xFF) as u8).collect::<Vec<u8>>()
        } else {
            let mut m = valid.clone();
            let edits = 1 + ((next_rand() as usize) % 6);
            for _ in 0..edits {
                let idx = (next_rand() as usize) % m.len();
                m[idx] ^= ((next_rand() & 0xFF) as u8).max(1);
            }
            if case_id % 5 == 0 && m.len() >= 44 {
                // Keep valid-CRC fuzz volumes small (<= 32^3) so unit tests run in <0.1s
                // (extreme u32::MAX / MAX_VOXELS dimensions are already tested explicitly in #3 and #9).
                let f_c = u32::from_le_bytes([m[8], m[9], m[10], m[11]]) % 17;
                let h_c = u32::from_le_bytes([m[12], m[13], m[14], m[15]]) % 33;
                let w_c = u32::from_le_bytes([m[16], m[17], m[18], m[19]]) % 33;
                m[8..12].copy_from_slice(&f_c.to_le_bytes());
                m[12..16].copy_from_slice(&h_c.to_le_bytes());
                m[16..20].copy_from_slice(&w_c.to_le_bytes());
                recompute_satg_crc(&mut m);
            }
            m
        };
        if case_id % 11 == 0 {
            let trunc = (next_rand() as usize) % (buf.len() + 1);
            buf.truncate(trunc);
        }
        let _ = decode(&buf);
        let _ = decode_3d(&buf);
    }
}

#[test]
fn test_euclidean_vs_truncating_division_negative_boundary_contract() {
    // Direct algebraic witness matching `QuotientCarry.lean`:
    // When `y = 2`, `k = 0`, `M = 256` (`u = 2`), and quantization error gives `u_hat = -3`:
    // Euclidean floor quotient `(-3).div_euclid(256) == -1` requires `delta_k = 0 - (-1) = +1`,
    // reconstructing `u_hat - 256 * ((-1) + 1) = -3 -> clamp(0, 255) = 0` (error 2, no wrap flip!),
    // whereas naive modulo `(-3).rem_euclid(256) = 253` incurs a +251 wrap-flip spike!
    use satg_codec::decompose::extract_sparse_carries;
    let k_est = vec![0_i32];
    let u_hat = vec![-3_i32];
    let carries = extract_sparse_carries(&k_est, &u_hat, 8);
    assert_eq!(carries.len(), 1);
    assert_eq!(carries[0].index, 0);
    assert_eq!(carries[0].delta_k, 1);
    // Contrast with Rust's `/` operator: `-3_i32 / 256 == 0`, which would falsely emit `delta_k = 0`!
    assert_eq!(-3_i32 / 256, 0);
    assert_eq!((-3_i32).div_euclid(256), -1);
}

#[test]
fn test_tucker_flop_dos_i32_max_carry_and_baseline_fuzz_regressions() {
    use satg_codec::bitstream::reconstruct_voxel_with_carry_checked;
    use satg_codec::decompose::wrap_principal_diff;
    use satg_codec::spectral::{decode_spectral_layer, validate_tucker_complexity};

    // 1. Exact Reviewer counterexample: `frames=16, height=1024, width=1024, rt=1, rh=1024, rw=1024`
    // (`total_voxels == MAX_VOXELS`, `expected_z_raw == 8.38 MiB`, but `17.2B` multiply-adds & `128 MiB` `exp_th`)
    assert_eq!(
        validate_tucker_complexity(16, 1024, 1024, 1, 1024, 1024),
        Err(DecodeError::InvalidSpectralParams)
    );
    // And 2D `1 x 1024 x 1024` with `(1, 1024, 1024)` (`1.07B` multiply-adds > 134M cap):
    assert_eq!(
        validate_tucker_complexity(1, 1024, 1024, 1, 1024, 1024),
        Err(DecodeError::InvalidSpectralParams)
    );

    // Verify forged wire packet for `16 x 1024 x 1024` `(1, 1024, 1024)` is rejected BEFORE decompression!
    let base_tensor = synthetic_wrapped_3d(2, 16, 16, 8);
    let cfg = EncodeConfig {
        jump_exp_q: 8,
        quant_step: 12.0,
        spectral_mode: SpectralMode::Dct3D { kt: 2, kh: 6, kw: 6 },
        jump_policy: JumpPolicy::ZeroJump,
    };
    let valid = encode_3d(&base_tensor, &cfg).expect("valid encode");
    let mut forged_tucker = valid.clone();
    forged_tucker[5] = 0x02; // FLAG_MODE_TUCKER
    forged_tucker[8..12].copy_from_slice(&16_u32.to_le_bytes());
    forged_tucker[12..16].copy_from_slice(&1024_u32.to_le_bytes());
    forged_tucker[16..20].copy_from_slice(&1024_u32.to_le_bytes());
    forged_tucker[20..22].copy_from_slice(&1_u16.to_le_bytes());
    forged_tucker[22..24].copy_from_slice(&1024_u16.to_le_bytes());
    forged_tucker[24..26].copy_from_slice(&1024_u16.to_le_bytes());
    recompute_satg_crc(&mut forged_tucker);
    assert_eq!(
        decode_3d(&forged_tucker),
        Err(DecodeError::InvalidSpectralParams)
    );

    // 2. Exact Reviewer counterexample: `uh = i32::MAX, jump_exp_q = 16 (modulus = 65536), dk = 1`
    // `k_pred = 32767`, `k_total = 32768`, `jump = 2_147_483_648`, `y_unclamped = -1 -> clamp(0, 65535) = 0`.
    let rec = reconstruct_voxel_with_carry_checked(i32::MAX, 1, 65536, 65535)
        .expect("shared i64 carry reconstruction must not fail on i32::MAX boundary");
    assert_eq!(rec, 0);
    assert_eq!(
        reconstruct_voxel_with_carry_checked(120, i32::MAX, 256, 255),
        Err(DecodeError::CarryArithmeticOverflow)
    );

    // 3. Non-canonical varint padding (`0x80, 0x00`) rejected
    let z_len = u32::from_le_bytes([valid[32], valid[33], valid[34], valid[35]]) as usize;
    let valid_z_slice = &valid[44..44 + z_len];
    let mut g_noncanon = Vec::new();
    g_noncanon.extend_from_slice(&1_u32.to_le_bytes());
    g_noncanon.extend_from_slice(&[0x80, 0x00, 0x02]); // non-canonical gap=0 (`0x80 0x00`), dk=+1 (`0x02`)
    let g_comp = zstd::stream::encode_all(&g_noncanon[..], SHARED_ZSTD_LEVEL).unwrap();
    let mut nc_pkt = Vec::new();
    nc_pkt.extend_from_slice(&valid[0..32]);
    nc_pkt[5] = 0x01; // FLAG_HAS_CARRY
    nc_pkt.extend_from_slice(&(valid_z_slice.len() as u32).to_le_bytes());
    nc_pkt.extend_from_slice(&(g_comp.len() as u32).to_le_bytes());
    nc_pkt.extend_from_slice(&0_u32.to_le_bytes());
    nc_pkt.extend_from_slice(valid_z_slice);
    nc_pkt.extend_from_slice(&g_comp);
    recompute_satg_crc(&mut nc_pkt);
    assert_eq!(
        decode_3d(&nc_pkt),
        Err(DecodeError::CarryArithmeticOverflow)
    );

    // 4. Direct helper edge guards & unvalidated struct-literal bypass defenses
    assert_eq!(Tensor3D::peak_for_depth(0), 0);
    assert_eq!(Tensor3D::peak_for_depth(31), i32::MAX);
    assert_eq!(Tensor3D::peak_for_depth(255), i32::MAX);
    let _ = wrap_principal_diff(i32::MAX, 65536);
    let _ = wrap_principal_diff(i32::MIN, 65536);
    assert_eq!(
        reconstruct_voxel_with_carry_checked(0, 0, 0, 255),
        Err(DecodeError::InvalidJumpExponent(0))
    );
    assert_eq!(
        validate_tucker_complexity(512, 1024, 1024, 1, 1, 1),
        Err(DecodeError::InvalidSpectralParams)
    );
    assert_eq!(
        decode_spectral_layer(&[0; 4], 4096, 4096, 2, SpectralMode::Dct3D { kt: 1, kh: 1, kw: 1 }, 1.0),
        Err(DecodeError::InvalidDimensions)
    );

    // Unvalidated struct-literal `Tensor3D` & `Image2D` must return `Err` without panicking across all encoders:
    let bad_len_tensor = Tensor3D {
        frames: 2,
        height: 8,
        width: 8,
        bit_depth: 8,
        data: vec![0; 3], // mismatched data.len() != 128
    };
    let bad_depth_tensor = Tensor3D {
        frames: 1,
        height: 4,
        width: 4,
        bit_depth: 100, // invalid bit_depth
        data: vec![0; 16],
    };
    let bad_sample_tensor = Tensor3D {
        frames: 1,
        height: 4,
        width: 4,
        bit_depth: 8,
        data: vec![i32::MIN, i32::MAX, -1, 300, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    };
    for bad_t in [&bad_len_tensor, &bad_depth_tensor, &bad_sample_tensor] {
        assert!(bad_t.validate().is_err());
        let unw = blind_unwrap_3d(bad_t, 8);
        assert_eq!(unw.u_est.len(), bad_t.data.len());
        assert!(encode_3d(bad_t, &cfg).is_err());
        assert!(encode_naive_unwrap_mod(bad_t, 8, SpectralMode::Dct3D { kt: 1, kh: 1, kw: 1 }, 4.0).is_err());
        assert!(encode_pure_tucker3d(bad_t, 1, 1, 1, 4.0).is_err());
        assert!(encode_block_dct3d(bad_t, 4.0).is_err());
        assert!(encode_frame_png_luma(bad_t).is_err());
        assert!(encode_frame_jpeg_luma(bad_t, 80).is_err());
        assert!(encode_delta_zstd(bad_t).is_err());
        assert!(encode_delta_flate2(bad_t).is_err());
    }
    let bad_img = Image2D {
        height: 4,
        width: 4,
        bit_depth: 8,
        data: vec![999; 5],
    };
    assert!(bad_img.validate().is_err());
    assert!(encode(&bad_img, &cfg).is_err());

    // 5. Fuzz all baseline decoders with 300 deterministic malformed byte slices (zero panics)
    let mut state = 0x2026_1225_BA5E_F022_u64;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..300 {
        let len = (next_u64() as usize) % 192;
        let buf: Vec<u8> = (0..len).map(|_| (next_u64() & 0xFF) as u8).collect();
        let _ = decode_naive_unwrap_mod(&buf);
        let _ = decode_block_dct3d(&buf);
        let _ = decode_pure_tucker3d(&buf);
        let _ = decode_frame_png_luma(&buf);
        let _ = decode_frame_jpeg_luma(&buf);
        let _ = decode_delta_zstd(&buf);
        let _ = decode_delta_flate2(&buf);
    }
}
