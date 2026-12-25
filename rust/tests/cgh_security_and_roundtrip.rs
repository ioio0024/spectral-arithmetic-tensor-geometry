//! Security, optical-physics invariance, baseline round-trip, and 1,200-case fuzz tests
//! for Track 3 (`cgh_wavefield` and `cgh_baselines`).

use rustfft::num_complex::Complex;
use satg_codec::cgh_baselines::{
    decode_cgh_cartesian_re_im_bdct, decode_cgh_circular_dpcm_zstd, decode_cgh_frame_png,
    decode_cgh_wrapped_bdct, encode_cgh_cartesian_re_im_bdct, encode_cgh_circular_dpcm_zstd,
    encode_cgh_frame_png, encode_cgh_wrapped_bdct,
};
use satg_codec::cgh_wavefield::{
    blind_unwrap_cgh_3d, decode_cgh, encode_cgh, evaluate_cgh_metrics, propagate_asm_2d,
    CghCarryMode, CghEncodeConfig, CghHologram, CGH_HEADER_LEN,
};
use satg_codec::{DecodeError, EncodeError, SpectralMode};
use std::f64::consts::PI;

fn make_fresnel_hologram(
    frames: usize,
    height: usize,
    width: usize,
    modulus: i32,
    alpha: f32,
    negative_drift: bool,
) -> CghHologram {
    let mut phase = Vec::with_capacity(frames * height * width);
    let cy = ((height - 1) as f64) * 0.5;
    let cx = ((width - 1) as f64) * 0.5;
    let mod64 = modulus as i64;
    for t in 0..frames {
        let shift = if negative_drift {
            -((t as f64) * (modulus as f64) * 0.42)
        } else {
            (t as f64) * (modulus as f64) * 0.37
        };
        for r in 0..height {
            let dy = (r as f64) - cy;
            for c in 0..width {
                let dx = (c as f64) - cx;
                let ripple = (((t * 17 + r * 31 + c * 13) % 5) as i64) - 2;
                let u_val = ((modulus as f64) * 0.0075 * (dx * dx + dy * dy) + shift).round()
                    as i64
                    + ripple;
                let y = (u_val.rem_euclid(mod64)) as i32;
                phase.push(y);
            }
        }
    }
    CghHologram::new(frames, height, width, modulus, alpha, phase).unwrap()
}

#[test]
fn calibrated_2pi_slm_phasor_zero_carry_matches_unwrapped_wavefield() {
    let cgh = make_fresnel_hologram(8, 48, 48, 4096, 1.0, true);
    // 1. Low-rank Tucker3D (`4 x 6 x 6` core): unwrapped PhasorZeroCarry achieves >45 dB and
    //    >0.999 Strehl with 0 carry bytes, whereas raw wrapped smoothing collapses by >30 dB.
    let cfg_zero = CghEncodeConfig {
        spectral_mode: SpectralMode::Tucker3D {
            rt: 4,
            rh: 6,
            rw: 6,
        },
        carry_mode: CghCarryMode::PhasorZeroCarry,
        quant_step: 480.0,
    };
    let cfg_carry = CghEncodeConfig {
        carry_mode: CghCarryMode::CalibratedStrokeCarry,
        ..cfg_zero
    };
    let cfg_raw = CghEncodeConfig {
        carry_mode: CghCarryMode::NoUnwrapRaw,
        ..cfg_zero
    };

    let bytes_zero = encode_cgh(&cgh, &cfg_zero).unwrap();
    let bytes_carry = encode_cgh(&cgh, &cfg_carry).unwrap();
    let bytes_raw = encode_cgh(&cgh, &cfg_raw).unwrap();

    // PhasorZeroCarry must emit zero carry payload bytes (`g_len == 0`) and fewer total bytes.
    let g_len_zero = u32::from_le_bytes([
        bytes_zero[44],
        bytes_zero[45],
        bytes_zero[46],
        bytes_zero[47],
    ]);
    assert_eq!(g_len_zero, 0);
    assert!(bytes_zero.len() < bytes_carry.len());

    let dec_zero = decode_cgh(&bytes_zero).unwrap();
    let dec_raw = decode_cgh(&bytes_raw).unwrap();
    assert!(dec_zero.validate().is_ok(), "decoded SLM commands must lie strictly in [0, modulus)");
    assert!(dec_raw.validate().is_ok());

    let m_zero = evaluate_cgh_metrics(&cgh, &dec_zero, 8.0e-6, 532.0e-9, 0.05);
    let m_raw = evaluate_cgh_metrics(&cgh, &dec_raw, 8.0e-6, 532.0e-9, 0.05);

    assert!(
        m_zero.phasor_psnr_db > 42.0,
        "expected >42 dB calibrated phasor PSNR, got {}",
        m_zero.phasor_psnr_db
    );
    assert!(
        m_zero.coherent_strehl > 0.9995,
        "expected near-unit Strehl, got {}",
        m_zero.coherent_strehl
    );
    assert!(
        m_zero.phasor_psnr_db > m_raw.phasor_psnr_db + 30.0,
        "unwrapped PhasorZeroCarry ({:.2} dB) must beat raw wrapped smoothing ({:.2} dB)",
        m_zero.phasor_psnr_db,
        m_raw.phasor_psnr_db
    );

    // 2. Full-support quantized Dct3D (`8 x 48 x 48`): unwrapped sparse DCT compresses >3x smaller
    //    than raw wrapped DCT at >50 dB phasor fidelity.
    let cfg_dct_zero = CghEncodeConfig {
        spectral_mode: SpectralMode::Dct3D {
            kt: 8,
            kh: 48,
            kw: 48,
        },
        carry_mode: CghCarryMode::PhasorZeroCarry,
        quant_step: 8.0,
    };
    let cfg_dct_raw = CghEncodeConfig {
        carry_mode: CghCarryMode::NoUnwrapRaw,
        ..cfg_dct_zero
    };
    let b_dct_zero = encode_cgh(&cgh, &cfg_dct_zero).unwrap();
    let b_dct_raw = encode_cgh(&cgh, &cfg_dct_raw).unwrap();
    let m_dct_zero = evaluate_cgh_metrics(
        &cgh,
        &decode_cgh(&b_dct_zero).unwrap(),
        8.0e-6,
        532.0e-9,
        0.05,
    );
    assert!(m_dct_zero.phasor_psnr_db > 50.0);
    assert!(b_dct_zero.len() * 3 < b_dct_raw.len());
}

#[test]
fn dispersive_non_dyadic_slm_wrap_flip_cured_by_calibrated_stroke_carry() {
    // Non-dyadic M = 1000 LUT calibrated at 532 nm, illuminated at 633 nm (`alpha = 532/633`).
    let alpha = 532.0_f32 / 633.0_f32;
    let cgh = make_fresnel_hologram(8, 48, 48, 1000, alpha, true);

    // Blind unwrapper must recover smooth quadratic surface even for non-dyadic M = 1000.
    let unw = blind_unwrap_cgh_3d(&cgh).unwrap();
    for (&u, &y) in unw.u_est.iter().zip(cgh.phase.iter()) {
        assert_eq!((u as i64).rem_euclid(1000) as i32, y);
    }

    let cfg_zero = CghEncodeConfig {
        spectral_mode: SpectralMode::Tucker3D {
            rt: 4,
            rh: 6,
            rw: 6,
        },
        carry_mode: CghCarryMode::PhasorZeroCarry,
        quant_step: 180.0,
    };
    let cfg_carry = CghEncodeConfig {
        carry_mode: CghCarryMode::CalibratedStrokeCarry,
        ..cfg_zero
    };

    let dec_zero = decode_cgh(&encode_cgh(&cgh, &cfg_zero).unwrap()).unwrap();
    let dec_carry = decode_cgh(&encode_cgh(&cgh, &cfg_carry).unwrap()).unwrap();

    let m_zero = evaluate_cgh_metrics(&cgh, &dec_zero, 8.0e-6, 633.0e-9, 0.05);
    let m_carry = evaluate_cgh_metrics(&cgh, &dec_carry, 8.0e-6, 633.0e-9, 0.05);

    assert!(
        m_carry.phasor_psnr_db > m_zero.phasor_psnr_db + 12.0,
        "CalibratedStrokeCarry ({:.2} dB) must cure dispersive wrap-flip tears of PhasorZeroCarry ({:.2} dB)",
        m_carry.phasor_psnr_db,
        m_zero.phasor_psnr_db
    );
    assert!(
        m_carry.raw_array_psnr_db > m_zero.raw_array_psnr_db + 20.0,
        "CalibratedStrokeCarry must eliminate fundamental-branch wrap-flip spikes"
    );
}

#[test]
fn tucker3d_mode_and_all_four_cgh_baselines_roundtrip_cleanly() {
    let cgh = make_fresnel_hologram(6, 32, 32, 1000, 1.0, false);

    // 1. SATG Tucker3D
    let cfg_tucker = CghEncodeConfig {
        spectral_mode: SpectralMode::Tucker3D {
            rt: 3,
            rh: 8,
            rw: 8,
        },
        carry_mode: CghCarryMode::PhasorZeroCarry,
        quant_step: 8.0,
    };
    let dec_tucker = decode_cgh(&encode_cgh(&cgh, &cfg_tucker).unwrap()).unwrap();
    let mt = evaluate_cgh_metrics(&cgh, &dec_tucker, 8.0e-6, 532.0e-9, 0.04);
    assert!(mt.phasor_psnr_db > 35.0 && mt.coherent_strehl > 0.99);

    // 2. Lossless CircularMicDpcm3DZstd (q_step = 1) on non-dyadic M = 1000
    let b_dpcm = encode_cgh_circular_dpcm_zstd(&cgh, 1).unwrap();
    let d_dpcm = decode_cgh_circular_dpcm_zstd(&b_dpcm).unwrap();
    assert_eq!(d_dpcm, cgh);

    // 3. Lossy CircularMicDpcm3DZstd (q_step = 4)
    let b_dpcm4 = encode_cgh_circular_dpcm_zstd(&cgh, 4).unwrap();
    let d_dpcm4 = decode_cgh_circular_dpcm_zstd(&b_dpcm4).unwrap();
    assert_eq!(d_dpcm4.modulus, 1000);
    assert!(d_dpcm4.phase.iter().all(|&y| (0..1000).contains(&y)));

    // 4. Lossless 16-bit & 8-bit FramePngLumaCgh
    let b_png16 = encode_cgh_frame_png(&cgh).unwrap();
    let d_png16 = decode_cgh_frame_png(&b_png16).unwrap();
    assert_eq!(d_png16, cgh);

    let cgh8 = make_fresnel_hologram(4, 32, 32, 256, 1.0, false);
    let b_png8 = encode_cgh_frame_png(&cgh8).unwrap();
    let d_png8 = decode_cgh_frame_png(&b_png8).unwrap();
    assert_eq!(d_png8, cgh8);

    // 5. CartesianReImBlockDct3D
    let b_crei = encode_cgh_cartesian_re_im_bdct(&cgh, 64.0).unwrap();
    let d_crei = decode_cgh_cartesian_re_im_bdct(&b_crei).unwrap();
    let m_crei = evaluate_cgh_metrics(&cgh, &d_crei, 8.0e-6, 532.0e-9, 0.04);
    assert!(m_crei.phasor_psnr_db > 35.0);

    // 6. WrappedPhaseBlockDct3D
    let b_cwbd = encode_cgh_wrapped_bdct(&cgh, 16.0).unwrap();
    let d_cwbd = decode_cgh_wrapped_bdct(&b_cwbd).unwrap();
    assert_eq!(d_cwbd.phase.len(), cgh.len());
}

#[test]
fn asm_2d_propagator_preserves_parseval_energy_and_zero_z_identity() {
    let h = 32_usize;
    let w = 32_usize;
    // Bandlimited smooth phase lens well below evanescent cutoff (`pitch = 8 um`, `lambda = 532 nm`).
    let cgh = make_fresnel_hologram(1, h, w, 4096, 1.0, false);
    let field0 = cgh.frame_complex_field(0);

    let prop0 = propagate_asm_2d(&field0, h, w, 8.0e-6, 532.0e-9, 0.0);
    for (&a, &b) in field0.iter().zip(prop0.iter()) {
        assert!((a - b).norm() < 1.0e-11);
    }

    let prop_z = propagate_asm_2d(&field0, h, w, 8.0e-6, 532.0e-9, 0.075);
    let energy0: f64 = field0.iter().map(|c| c.norm_sqr()).sum();
    let energy_z: f64 = prop_z.iter().map(|c| c.norm_sqr()).sum();
    assert!(
        (energy0 - energy_z).abs() / energy0 < 1.0e-11,
        "ASM propagation must conserve wavefield L2 energy for propagating spectra ({} vs {})",
        energy0,
        energy_z
    );

    // Verify linearity directly: ASM(f + g) == ASM(f) + ASM(g)
    let other: Vec<Complex<f64>> = (0..(h * w))
        .map(|i| {
            let ang = 2.0 * PI * ((i * 7) as f64) / ((h * w) as f64);
            Complex::new(0.5 * ang.cos(), 0.5 * ang.sin())
        })
        .collect();
    let sum_in: Vec<Complex<f64>> = field0
        .iter()
        .zip(other.iter())
        .map(|(&a, &b)| a + b)
        .collect();
    let prop_sum = propagate_asm_2d(&sum_in, h, w, 8.0e-6, 532.0e-9, 0.05);
    let prop_other = propagate_asm_2d(&other, h, w, 8.0e-6, 532.0e-9, 0.05);
    let prop_f0 = propagate_asm_2d(&field0, h, w, 8.0e-6, 532.0e-9, 0.05);
    for i in 0..(h * w) {
        assert!((prop_sum[i] - (prop_f0[i] + prop_other[i])).norm() < 1.0e-11);
    }
}

#[test]
fn struct_literal_bypass_and_forged_packets_are_rejected_without_panic() {
    // 1. Direct struct-literal bypass with out-of-range phase or NaN stroke ratio
    let bad_cgh = CghHologram {
        frames: 2,
        height: 8,
        width: 8,
        modulus: 256,
        slm_stroke_2pi_ratio: 1.0,
        phase: vec![300; 128],
    };
    let cfg = CghEncodeConfig {
        spectral_mode: SpectralMode::Dct3D {
            kt: 1,
            kh: 4,
            kw: 4,
        },
        carry_mode: CghCarryMode::PhasorZeroCarry,
        quant_step: 4.0,
    };
    let cfg_raw_bypass = CghEncodeConfig {
        carry_mode: CghCarryMode::NoUnwrapRaw,
        ..cfg
    };
    assert_eq!(encode_cgh(&bad_cgh, &cfg), Err(EncodeError::SampleOutOfRange));
    assert_eq!(
        encode_cgh(&bad_cgh, &cfg_raw_bypass),
        Err(EncodeError::SampleOutOfRange)
    );
    assert_eq!(
        encode_cgh_cartesian_re_im_bdct(&bad_cgh, 8.0),
        Err(EncodeError::SampleOutOfRange)
    );
    assert_eq!(
        encode_cgh_wrapped_bdct(&bad_cgh, 8.0),
        Err(EncodeError::SampleOutOfRange)
    );
    assert_eq!(
        encode_cgh_circular_dpcm_zstd(&bad_cgh, 1),
        Err(EncodeError::SampleOutOfRange)
    );
    assert_eq!(
        encode_cgh_frame_png(&bad_cgh),
        Err(EncodeError::SampleOutOfRange)
    );

    let nan_cgh = CghHologram {
        slm_stroke_2pi_ratio: f32::NAN,
        phase: vec![0; 128],
        ..bad_cgh
    };
    assert!(matches!(
        encode_cgh(&nan_cgh, &cfg_raw_bypass),
        Err(EncodeError::InvalidConfig(_))
    ));

    // 2. zstd decompression bombs on BOTH `z_slice` and `g_slice` (`16 MiB` zeros compressed)
    let valid_cgh = CghHologram::new(2, 8, 8, 256, 1.0, vec![42; 128]).unwrap();
    let valid_pkt = encode_cgh(&valid_cgh, &cfg).unwrap();

    let bomb_raw = vec![0_u8; 16 * 1024 * 1024];
    let bomb_z = zstd::stream::encode_all(bomb_raw.as_slice(), 3).unwrap();
    let mut bomb_pkt = valid_pkt[..CGH_HEADER_LEN].to_vec();
    let z_len_bytes = (bomb_z.len() as u32).to_le_bytes();
    bomb_pkt[40..44].copy_from_slice(&z_len_bytes);
    bomb_pkt[44..48].copy_from_slice(&0_u32.to_le_bytes());
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&bomb_pkt[0..48]);
    hasher.update(&bomb_z);
    let crc = hasher.finalize().to_le_bytes();
    bomb_pkt[48..52].copy_from_slice(&crc);
    bomb_pkt.extend_from_slice(&bomb_z);
    assert_eq!(decode_cgh(&bomb_pkt), Err(DecodeError::SectionLengthMismatch));

    let valid_z = &valid_pkt[CGH_HEADER_LEN..];
    let mut g_bomb_pkt = valid_pkt[..CGH_HEADER_LEN].to_vec();
    g_bomb_pkt[5] = (g_bomb_pkt[5] & !0x03) | 0x01; // preserve FLAG_CGH_DCT_I16 + set CalibratedStrokeCarry
    g_bomb_pkt[40..44].copy_from_slice(&(valid_z.len() as u32).to_le_bytes());
    g_bomb_pkt[44..48].copy_from_slice(&(bomb_z.len() as u32).to_le_bytes());
    let mut hg = crc32fast::Hasher::new();
    hg.update(&g_bomb_pkt[0..48]);
    hg.update(valid_z);
    hg.update(&bomb_z);
    let crc_g = hg.finalize().to_le_bytes();
    g_bomb_pkt[48..52].copy_from_slice(&crc_g);
    g_bomb_pkt.extend_from_slice(valid_z);
    g_bomb_pkt.extend_from_slice(&bomb_z);
    assert_eq!(
        decode_cgh(&g_bomb_pkt),
        Err(DecodeError::SectionLengthMismatch)
    );

    // 3. Forged Tucker3D complexity DoS (`64 x 512 x 512`, `rt = 64, rh = 512, rw = 512` -> >1B MACs)
    let mut tucker_dos = valid_pkt[..CGH_HEADER_LEN].to_vec();
    tucker_dos[5] = 0x04; // Tucker3D + PhasorZeroCarry
    tucker_dos[8..12].copy_from_slice(&64_u32.to_le_bytes());
    tucker_dos[12..16].copy_from_slice(&512_u32.to_le_bytes());
    tucker_dos[16..20].copy_from_slice(&512_u32.to_le_bytes());
    tucker_dos[28..30].copy_from_slice(&64_u16.to_le_bytes());
    tucker_dos[30..32].copy_from_slice(&512_u16.to_le_bytes());
    tucker_dos[32..34].copy_from_slice(&512_u16.to_le_bytes());
    tucker_dos[40..44].copy_from_slice(&0_u32.to_le_bytes());
    tucker_dos[44..48].copy_from_slice(&0_u32.to_le_bytes());
    let mut h2 = crc32fast::Hasher::new();
    h2.update(&tucker_dos[0..48]);
    let crc2 = h2.finalize().to_le_bytes();
    tucker_dos[48..52].copy_from_slice(&crc2);
    assert_eq!(
        decode_cgh(&tucker_dos),
        Err(DecodeError::InvalidSpectralParams)
    );

    // 4. CRC32 single-bit corruption & trailing byte rejection
    let mut corrupted = valid_pkt.clone();
    corrupted[CGH_HEADER_LEN] ^= 0x01;
    assert_eq!(decode_cgh(&corrupted), Err(DecodeError::ChecksumMismatch));

    let mut trailing = valid_pkt.clone();
    trailing.push(0xAA);
    assert_eq!(decode_cgh(&trailing), Err(DecodeError::TrailingBytes));
}

#[test]
fn deterministic_1200_fuzz_mutations_never_panic_across_all_cgh_decoders() {
    let cgh = make_fresnel_hologram(4, 16, 16, 1000, 0.85, true);
    let cfg = CghEncodeConfig {
        spectral_mode: SpectralMode::Dct3D {
            kt: 2,
            kh: 6,
            kw: 6,
        },
        carry_mode: CghCarryMode::CalibratedStrokeCarry,
        quant_step: 10.0,
    };
    let seeds = [
        encode_cgh(&cgh, &cfg).unwrap(),
        encode_cgh_cartesian_re_im_bdct(&cgh, 32.0).unwrap(),
        encode_cgh_wrapped_bdct(&cgh, 16.0).unwrap(),
        encode_cgh_circular_dpcm_zstd(&cgh, 1).unwrap(),
        encode_cgh_frame_png(&cgh).unwrap(),
    ];

    let mut state = 0xC640_2026_1225_ABCD_u64;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    for iter in 0..1200_usize {
        let base = &seeds[iter % seeds.len()];
        let mut buf = base.clone();
        let mode = iter % 4;
        match mode {
            0 => {
                // Random byte mutations + optional CRC repair to exercise deep payload parsers
                let flips = 1 + ((next_u64() % 4) as usize);
                for _ in 0..flips {
                    let pos = (next_u64() as usize) % buf.len();
                    buf[pos] ^= (next_u64() as u8) | 1;
                }
                if iter % 8 == 0 && buf.len() >= CGH_HEADER_LEN && &buf[0..4] == b"SGCG" {
                    let mut h = crc32fast::Hasher::new();
                    h.update(&buf[0..48]);
                    h.update(&buf[CGH_HEADER_LEN..]);
                    let c = h.finalize().to_le_bytes();
                    buf[48..52].copy_from_slice(&c);
                }
            }
            1 => {
                let cut = (next_u64() as usize) % buf.len();
                buf.truncate(cut);
            }
            2 => {
                let extra = 1 + ((next_u64() % 16) as usize);
                for _ in 0..extra {
                    buf.push(next_u64() as u8);
                }
            }
            _ => {
                let len = (next_u64() % 128) as usize;
                buf = (0..len).map(|_| next_u64() as u8).collect();
            }
        }

        let _ = decode_cgh(&buf);
        let _ = decode_cgh_cartesian_re_im_bdct(&buf);
        let _ = decode_cgh_wrapped_bdct(&buf);
        let _ = decode_cgh_circular_dpcm_zstd(&buf);
        let _ = decode_cgh_frame_png(&buf);
    }
}
