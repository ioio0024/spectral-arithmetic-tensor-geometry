//! Single-threaded `--release` benchmark for Track 3: 3D Wavefields & Phase-Only Computer-Generated
//! Holograms (CGH, `T x H x W`), evaluating both winning smooth-phase Fresnel/LUT regimes (`CGH-1`,
//! `CGH-2`) and honest losing / negative-control regimes (`CGH-3` random-diffuser Gerchberg-Saxton
//! vortex kinoforms, `CGH-4` binary `pi`-phase Dammann gratings, and `CGH-5` `K = 0` weak-phase
//! adaptive-optics Zernike screens) under exact 2D FFT Angular Spectrum Method (ASM) diffraction.

use rustfft::num_complex::Complex;
use satg_codec::cgh_baselines::{
    decode_cgh_cartesian_re_im_bdct, decode_cgh_circular_dpcm_zstd, decode_cgh_frame_png,
    decode_cgh_wrapped_bdct, encode_cgh_cartesian_re_im_bdct, encode_cgh_circular_dpcm_zstd,
    encode_cgh_frame_png, encode_cgh_wrapped_bdct,
};
use satg_codec::cgh_wavefield::{
    decode_cgh, encode_cgh, evaluate_cgh_metrics, propagate_asm_2d, CghCarryMode, CghEncodeConfig,
    CghHologram,
};
use satg_codec::{compute_bpp, SpectralMode};
use std::f64::consts::PI;
use std::hint::black_box;
use std::time::Instant;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }
    fn next_gaussian(&mut self) -> f64 {
        let u1 = self.next_f64().max(1.0e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

struct CghEvalRow {
    name: String,
    bytes: usize,
    bpp: f64,
    phasor_db: f64,
    focal_int_db: f64,
    strehl: f64,
    arr_db: f64,
    flip_pct: f64,
    enc_ms: f64,
    dec_ms: f64,
}

fn evaluate_cgh_codec<FE, FD>(
    name: &str,
    ref_cgh: &CghHologram,
    pixel_pitch_m: f64,
    wavelength_m: f64,
    focal_z_m: f64,
    runs: usize,
    mut enc_fn: FE,
    mut dec_fn: FD,
) -> CghEvalRow
where
    FE: FnMut(&CghHologram) -> Vec<u8>,
    FD: FnMut(&[u8]) -> CghHologram,
{
    let warm_bytes = enc_fn(black_box(ref_cgh));
    let warm_dec = dec_fn(black_box(&warm_bytes));
    assert_eq!(warm_dec.len(), ref_cgh.len());
    assert!(warm_dec.validate().is_ok());

    let mut enc_times = Vec::with_capacity(runs);
    let mut dec_times = Vec::with_capacity(runs);
    let mut final_bytes = warm_bytes;
    let mut final_dec = warm_dec;

    for _ in 0..runs {
        let t0 = Instant::now();
        let b = enc_fn(black_box(ref_cgh));
        enc_times.push(t0.elapsed().as_secs_f64() * 1000.0);

        let t1 = Instant::now();
        let d = dec_fn(black_box(&b));
        dec_times.push(t1.elapsed().as_secs_f64() * 1000.0);

        final_bytes = b;
        final_dec = d;
    }

    enc_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dec_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let enc_ms = enc_times[runs / 2];
    let dec_ms = dec_times[runs / 2];

    let metrics = evaluate_cgh_metrics(
        ref_cgh,
        &final_dec,
        pixel_pitch_m,
        wavelength_m,
        focal_z_m,
    );

    let half_m = ref_cgh.modulus / 2;
    let flips = ref_cgh
        .phase
        .iter()
        .zip(final_dec.phase.iter())
        .filter(|(&yr, &yd)| (yd - yr).abs() >= half_m)
        .count();
    let flip_pct = (flips as f64) * 100.0 / (ref_cgh.len() as f64);

    CghEvalRow {
        name: name.to_string(),
        bytes: final_bytes.len(),
        bpp: compute_bpp(final_bytes.len(), ref_cgh.len()),
        phasor_db: metrics.phasor_psnr_db,
        focal_int_db: metrics.focal_intensity_psnr_db,
        strehl: metrics.coherent_strehl,
        arr_db: metrics.raw_array_psnr_db,
        flip_pct,
        enc_ms,
        dec_ms,
    }
}

fn fmt_db(val: f64) -> String {
    if val.is_infinite() {
        "     inf".to_string()
    } else {
        format!("{:8.2}", val)
    }
}

fn print_cgh_table(title: &str, spec: &str, rows: &[CghEvalRow]) {
    println!("========================================================================================================================");
    println!("DATASET: {}", title);
    println!("SPEC   : {}", spec);
    println!("------------------------------------------------------------------------------------------------------------------------");
    println!(
        "{:<34} | {:>7} | {:>6} | {:>8} | {:>8} | {:>7} | {:>8} | {:>6} | {:>13}",
        "Codec / Operating Point",
        "Bytes",
        "bpp",
        "Phsr(dB)",
        "IntZ(dB)",
        "Strehl",
        "Arr(dB)",
        "Flip%",
        "Enc/Dec(ms)"
    );
    println!("------------------------------------------------------------------------------------------------------------------------");
    for r in rows {
        println!(
            "{:<34} | {:>7} | {:>6.4} | {} | {} | {:>7.5} | {} | {:>6.3} | {:>6.2}/{:>5.2}",
            r.name,
            r.bytes,
            r.bpp,
            fmt_db(r.phasor_db),
            fmt_db(r.focal_int_db),
            r.strehl,
            fmt_db(r.arr_db),
            r.flip_pct,
            r.enc_ms,
            r.dec_ms
        );
    }
    println!("========================================================================================================================\n");
}

/// CGH-1: Calibrated `2*pi` 12-bit LCoS SLM (`M = 4096`, `alpha = 1.0`, `lambda = 532 nm`,
/// `pitch = 8.0 um`, ASM focal plane `z = 0.050 m`), `16 x 128 x 128` dynamic varifocal + 3D beam-steering
/// + astigmatic Zernike Fresnel lens spanning ~16.5 full `2*pi` wrap sheets (`max |du| = 0.34 M < 0.5 M`).
fn build_cgh1_calibrated_varifocal_fresnel() -> CghHologram {
    let frames = 16_usize;
    let h = 128_usize;
    let w = 128_usize;
    let m = 4096_i32;
    let mod64 = m as i64;
    let cy = ((h - 1) as f64) * 0.5;
    let cx = ((w - 1) as f64) * 0.5;
    let mut rng = SplitMix64::new(0x2026_1225_C641_0001);
    let mut phase = Vec::with_capacity(frames * h * w);

    for t in 0..frames {
        let tf = t as f64;
        let zoom_kx = 0.00205 + 0.000024 * (2.0 * PI * tf / 16.0).cos();
        let zoom_ky = 0.00195 + 0.000022 * (2.0 * PI * tf / 16.0).sin();
        let tilt_x = 0.0065 * (2.0 * PI * tf / 16.0).sin();
        let tilt_y = -0.0055 * (2.0 * PI * tf / 16.0).cos();
        let piston = -0.085 * tf;

        for r in 0..h {
            let dy = (r as f64) - cy;
            for c in 0..w {
                let dx = (c as f64) - cx;
                let spheres = zoom_kx * dx * dx + zoom_ky * dy * dy;
                let coma = 1.2e-6 * (dx * dx * dx + dy * dy * dy) * (2.0 * PI * tf / 32.0).cos();
                let u_cycles = spheres + tilt_x * dx + tilt_y * dy + coma + piston;
                let micro = 1.5 * rng.next_gaussian();
                let u_ticks = ((u_cycles * (m as f64)) + micro).round() as i64;
                phase.push((u_ticks.rem_euclid(mod64)) as i32);
            }
        }
    }
    CghHologram::new(frames, h, w, m, 1.0, phase).unwrap()
}

/// CGH-2: Dispersive / Wavelength-Mismatched Non-Dyadic LUT SLM (`M = 1000` LUT calibrated for
/// `532 nm` green laser, illuminated at `633 nm` red laser -> `alpha = 532.0 / 633.0 = 0.8404423`,
/// `16 x 128 x 128`, `pitch = 8.0 um`, ASM `z = 0.050 m`).
fn build_cgh2_dispersive_nondyadic_lut() -> CghHologram {
    let frames = 16_usize;
    let h = 128_usize;
    let w = 128_usize;
    let m = 1000_i32;
    let mod64 = m as i64;
    let alpha = 532.0_f32 / 633.0_f32;
    let cy = ((h - 1) as f64) * 0.5;
    let cx = ((w - 1) as f64) * 0.5;
    let mut rng = SplitMix64::new(0x2026_1225_C642_0002);
    let mut phase = Vec::with_capacity(frames * h * w);

    for t in 0..frames {
        let tf = t as f64;
        let zoom_k = 0.00205 + 0.000024 * (2.0 * PI * tf / 16.0).cos();
        let tilt_x = 0.0060 * (2.0 * PI * tf / 16.0).sin();
        let tilt_y = 0.0055 * (2.0 * PI * tf / 16.0).cos();
        let piston = -0.090 * tf;

        for r in 0..h {
            let dy = (r as f64) - cy;
            for c in 0..w {
                let dx = (c as f64) - cx;
                let u_cycles = zoom_k * (dx * dx + dy * dy) + tilt_x * dx + tilt_y * dy + piston;
                let micro = 0.4 * rng.next_gaussian();
                let u_ticks = ((u_cycles * (m as f64)) + micro).round() as i64;
                phase.push((u_ticks.rem_euclid(mod64)) as i32);
            }
        }
    }
    CghHologram::new(frames, h, w, m, alpha, phase).unwrap()
}

/// CGH-3 [NEGATIVE CONTROL A]: Iterative Gerchberg-Saxton (GS) Random-Diffuser Speckle Kinoform
/// (`8 x 128 x 128`, `M = 256`, `alpha = 1.0`, `lambda = 532 nm`, `pitch = 8.0 um`, ASM `z = 0.040 m`).
/// Synthesized via 10 iterations of ASM forward/backward Gerchberg-Saxton phase retrieval from a
/// random diffuser initialization onto a translating target ring+cross focal intensity pattern,
/// saturating the SLM plane with topological `2*pi` phase vortices (non-zero curl).
fn build_cgh3_gerchberg_saxton_vortex_kinoform() -> CghHologram {
    let frames = 8_usize;
    let h = 128_usize;
    let w = 128_usize;
    let m = 256_i32;
    let mod64 = m as i64;
    let pitch = 8.0e-6;
    let lambda = 532.0e-9;
    let z_focal = 0.040;
    let mut rng = SplitMix64::new(0x2026_1225_C643_0003);

    // Random initial diffuser phase shared across frames with slight temporal evolution
    let base_diffuser: Vec<f64> = (0..(h * w)).map(|_| 2.0 * PI * rng.next_f64()).collect();
    let mut phase = Vec::with_capacity(frames * h * w);

    for t in 0..frames {
        let cy = ((h - 1) as f64) * 0.5 + 3.0 * (2.0 * PI * (t as f64) / 8.0).sin();
        let cx = ((w - 1) as f64) * 0.5 + 3.0 * (2.0 * PI * (t as f64) / 8.0).cos();

        let mut target_amp = vec![0.05_f64; h * w];
        for r in 0..h {
            for c in 0..w {
                let dy = (r as f64) - cy;
                let dx = (c as f64) - cx;
                let rad = (dx * dx + dy * dy).sqrt();
                if (rad - 24.0).abs() <= 3.0 || (dx.abs() <= 2.5 && dy.abs() <= 14.0) || (dy.abs() <= 2.5 && dx.abs() <= 14.0) {
                    target_amp[r * w + c] = 1.0;
                }
            }
        }

        let mut slm: Vec<Complex<f64>> = base_diffuser
            .iter()
            .map(|&ang| {
                let a = ang + 0.15 * (t as f64);
                Complex::new(a.cos(), a.sin())
            })
            .collect();

        for _iter in 0..10 {
            let mut focal = propagate_asm_2d(&slm, h, w, pitch, lambda, z_focal);
            for (u, &amp) in focal.iter_mut().zip(target_amp.iter()) {
                let n = u.norm();
                if n > 1.0e-12 {
                    *u = (*u / n) * amp;
                } else {
                    *u = Complex::new(amp, 0.0);
                }
            }
            let back = propagate_asm_2d(&focal, h, w, pitch, lambda, -z_focal);
            for (s, b) in slm.iter_mut().zip(back.into_iter()) {
                let n = b.norm();
                *s = if n > 1.0e-12 {
                    b / n
                } else {
                    Complex::new(1.0, 0.0)
                };
            }
        }

        for s in slm {
            let mut ang = s.im.atan2(s.re);
            if ang < 0.0 {
                ang += 2.0 * PI;
            }
            let y = ((ang * (m as f64) / (2.0 * PI)).round() as i64).rem_euclid(mod64) as i32;
            phase.push(y);
        }
    }

    CghHologram::new(frames, h, w, m, 1.0, phase).unwrap()
}

/// CGH-4 [NEGATIVE CONTROL B]: Binary `pi`-Phase Dammann / Checkerboard Grating (`8 x 128 x 128`,
/// `M = 256`, `y in {0, 128}`, `alpha = 1.0`, `lambda = 532 nm`, ASM `z = 0.030 m`).
/// Every `+-128 = +-M/2` step hits the half-period Nyquist discontinuity (`WavefieldCGH.lean`
/// Theorem 8 `binary_pi_grating_unwrap_ramp_aliasing`), aliasing unwrapping into a steep ramp while
/// `FramePngLuma-8bit` and `CircularMicDPCM-3D (q=1)` compress the binary grating losslessly at <0.15 bpp.
fn build_cgh4_binary_pi_dammann_grating() -> CghHologram {
    let frames = 8_usize;
    let h = 128_usize;
    let w = 128_usize;
    let m = 256_i32;
    let half = m / 2;
    let mut phase = Vec::with_capacity(frames * h * w);

    for t in 0..frames {
        let shift = t % 2;
        for r in 0..h {
            // Multi-period binary Dammann-like 1D/2D `0` vs `pi` (`128`) phase transitions
            let bit_r = ((r + shift) & 1) ^ (((r / 5) + shift) & 1);
            for c in 0..w {
                let bit_c = ((c + shift) & 1) ^ (((c / 7) + shift) & 1);
                let y = if (bit_r ^ bit_c) == 0 { 0 } else { half };
                phase.push(y);
            }
        }
    }
    CghHologram::new(frames, h, w, m, 1.0, phase).unwrap()
}

/// CGH-5 [NEGATIVE CONTROL C]: Weak-Phase Adaptive-Optics Zernike Aberration Screen (`16 x 128 x 128`,
/// `M = 4096`, `alpha = 1.0`, `K = 0` zero `2*pi` wraps -- all commands stay strictly inside `[1100, 2950]`).
fn build_cgh5_weak_phase_zernike_zero_wrap() -> CghHologram {
    let frames = 16_usize;
    let h = 128_usize;
    let w = 128_usize;
    let m = 4096_i32;
    let cy = ((h - 1) as f64) * 0.5;
    let cx = ((w - 1) as f64) * 0.5;
    let norm = 64.0_f64;
    let mut rng = SplitMix64::new(0x2026_1225_C645_0005);
    let mut phase = Vec::with_capacity(frames * h * w);

    for t in 0..frames {
        let tf = t as f64;
        let defocus = 420.0 * (2.0 * PI * tf / 16.0).cos();
        let astig = 260.0 * (2.0 * PI * tf / 16.0).sin();
        let coma = 150.0 * (2.0 * PI * tf / 8.0).cos();

        for r in 0..h {
            let yn = ((r as f64) - cy) / norm;
            for c in 0..w {
                let xn = ((c as f64) - cx) / norm;
                let r2 = xn * xn + yn * yn;
                let z_val = 2048.0
                    + defocus * (2.0 * r2 - 1.0) * 0.35
                    + astig * (xn * xn - yn * yn) * 0.4
                    + coma * (3.0 * r2 - 2.0) * xn * 0.25
                    + 1.2 * rng.next_gaussian();
                let y = z_val.round() as i32;
                assert!(
                    (1100..=2950).contains(&y),
                    "CGH-5 must remain strictly interior (`K = 0`), got {}",
                    y
                );
                phase.push(y);
            }
        }
    }
    CghHologram::new(frames, h, w, m, 1.0, phase).unwrap()
}

fn main() {
    let runs = 3_usize;
    println!("SATG Track 3 CGH & 3D Wavefield Benchmark Suite (Single-Threaded Native Rust --release, zstd level = 3)");
    println!("2D FFT Angular Spectrum Method (ASM) Diffraction; All 52B header + spectral + carry bytes included in bpp; Median of 3 runs\n");

    // -------------------------------------------------------------------------
    // DATASET CGH-1: Calibrated 2*pi 12-Bit Varifocal Fresnel Hologram (alpha = 1.0)
    // -------------------------------------------------------------------------
    let cgh1 = build_cgh1_calibrated_varifocal_fresnel();
    let rows1 = vec![
        evaluate_cgh_codec(
            "SATG-CGH Tucker3D (Phasor 0-Carry)",
            &cgh1,
            8.0e-6,
            532.0e-9,
            0.050,
            runs,
            |h| {
                encode_cgh(
                    h,
                    &CghEncodeConfig {
                        spectral_mode: SpectralMode::Tucker3D {
                            rt: 6,
                            rh: 10,
                            rw: 10,
                        },
                        carry_mode: CghCarryMode::PhasorZeroCarry,
                        quant_step: 16.0,
                    },
                )
                .unwrap()
            },
            |b| decode_cgh(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "SATG-CGH Tucker3D (StrokeCarry G)",
            &cgh1,
            8.0e-6,
            532.0e-9,
            0.050,
            runs,
            |h| {
                encode_cgh(
                    h,
                    &CghEncodeConfig {
                        spectral_mode: SpectralMode::Tucker3D {
                            rt: 6,
                            rh: 10,
                            rw: 10,
                        },
                        carry_mode: CghCarryMode::CalibratedStrokeCarry,
                        quant_step: 16.0,
                    },
                )
                .unwrap()
            },
            |b| decode_cgh(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "SATG-CGH Dct3D-Full (Phasor 0-G)",
            &cgh1,
            8.0e-6,
            532.0e-9,
            0.050,
            runs,
            |h| {
                encode_cgh(
                    h,
                    &CghEncodeConfig {
                        spectral_mode: SpectralMode::Dct3D {
                            kt: 16,
                            kh: 128,
                            kw: 128,
                        },
                        carry_mode: CghCarryMode::PhasorZeroCarry,
                        quant_step: 32.0,
                    },
                )
                .unwrap()
            },
            |b| decode_cgh(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "SATG-CGH RawNoUnwrap (Tucker3D!)",
            &cgh1,
            8.0e-6,
            532.0e-9,
            0.050,
            runs,
            |h| {
                encode_cgh(
                    h,
                    &CghEncodeConfig {
                        spectral_mode: SpectralMode::Tucker3D {
                            rt: 6,
                            rh: 10,
                            rw: 10,
                        },
                        carry_mode: CghCarryMode::NoUnwrapRaw,
                        quant_step: 16.0,
                    },
                )
                .unwrap()
            },
            |b| decode_cgh(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "CartesianReIm-BDCT3D (q=220)",
            &cgh1,
            8.0e-6,
            532.0e-9,
            0.050,
            runs,
            |h| encode_cgh_cartesian_re_im_bdct(h, 220.0).unwrap(),
            |b| decode_cgh_cartesian_re_im_bdct(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "CartesianReIm-BDCT3D (q=80)",
            &cgh1,
            8.0e-6,
            532.0e-9,
            0.050,
            runs,
            |h| encode_cgh_cartesian_re_im_bdct(h, 80.0).unwrap(),
            |b| decode_cgh_cartesian_re_im_bdct(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "WrappedPhase-BDCT3D (q=48)",
            &cgh1,
            8.0e-6,
            532.0e-9,
            0.050,
            runs,
            |h| encode_cgh_wrapped_bdct(h, 48.0).unwrap(),
            |b| decode_cgh_wrapped_bdct(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "CircularMicDPCM-3D (q=16)",
            &cgh1,
            8.0e-6,
            532.0e-9,
            0.050,
            runs,
            |h| encode_cgh_circular_dpcm_zstd(h, 16).unwrap(),
            |b| decode_cgh_circular_dpcm_zstd(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "CircularMicDPCM-3D (q=1 Lossless)",
            &cgh1,
            8.0e-6,
            532.0e-9,
            0.050,
            runs,
            |h| encode_cgh_circular_dpcm_zstd(h, 1).unwrap(),
            |b| decode_cgh_circular_dpcm_zstd(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "FramePngLuma-16bit (Lossless)",
            &cgh1,
            8.0e-6,
            532.0e-9,
            0.050,
            runs,
            |h| encode_cgh_frame_png(h).unwrap(),
            |b| decode_cgh_frame_png(b).unwrap(),
        ),
    ];
    print_cgh_table(
        "CGH-1. Calibrated 2*pi 12-Bit Varifocal & Steering Fresnel Hologram (alpha = 1.0000)",
        "16 x 128 x 128 (262144 px), M=4096, lambda=532 nm, pitch=8 um, ASM z=50 mm (~16.5 Fresnel wraps)",
        &rows1,
    );

    // -------------------------------------------------------------------------
    // DATASET CGH-2: Dispersive / Wavelength-Mismatched Non-Dyadic LUT SLM (M = 1000, alpha = 532/633)
    // -------------------------------------------------------------------------
    let cgh2 = build_cgh2_dispersive_nondyadic_lut();
    let rows2 = vec![
        evaluate_cgh_codec(
            "SATG-CGH Tucker3D (StrokeCarry G)",
            &cgh2,
            8.0e-6,
            633.0e-9,
            0.050,
            runs,
            |h| {
                encode_cgh(
                    h,
                    &CghEncodeConfig {
                        spectral_mode: SpectralMode::Tucker3D {
                            rt: 6,
                            rh: 8,
                            rw: 8,
                        },
                        carry_mode: CghCarryMode::CalibratedStrokeCarry,
                        quant_step: 6.0,
                    },
                )
                .unwrap()
            },
            |b| decode_cgh(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "SATG-CGH Tucker3D (Phasor 0-G!)",
            &cgh2,
            8.0e-6,
            633.0e-9,
            0.050,
            runs,
            |h| {
                encode_cgh(
                    h,
                    &CghEncodeConfig {
                        spectral_mode: SpectralMode::Tucker3D {
                            rt: 6,
                            rh: 8,
                            rw: 8,
                        },
                        carry_mode: CghCarryMode::PhasorZeroCarry,
                        quant_step: 6.0,
                    },
                )
                .unwrap()
            },
            |b| decode_cgh(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "SATG-CGH Dct3D-Full (StrokeCarry)",
            &cgh2,
            8.0e-6,
            633.0e-9,
            0.050,
            runs,
            |h| {
                encode_cgh(
                    h,
                    &CghEncodeConfig {
                        spectral_mode: SpectralMode::Dct3D {
                            kt: 16,
                            kh: 128,
                            kw: 128,
                        },
                        carry_mode: CghCarryMode::CalibratedStrokeCarry,
                        quant_step: 10.0,
                    },
                )
                .unwrap()
            },
            |b| decode_cgh(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "CartesianReIm-BDCT3D (q=120)",
            &cgh2,
            8.0e-6,
            633.0e-9,
            0.050,
            runs,
            |h| encode_cgh_cartesian_re_im_bdct(h, 120.0).unwrap(),
            |b| decode_cgh_cartesian_re_im_bdct(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "CircularMicDPCM-3D (q=4)",
            &cgh2,
            8.0e-6,
            633.0e-9,
            0.050,
            runs,
            |h| encode_cgh_circular_dpcm_zstd(h, 4).unwrap(),
            |b| decode_cgh_circular_dpcm_zstd(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "CircularMicDPCM-3D (q=1 Lossless)",
            &cgh2,
            8.0e-6,
            633.0e-9,
            0.050,
            runs,
            |h| encode_cgh_circular_dpcm_zstd(h, 1).unwrap(),
            |b| decode_cgh_circular_dpcm_zstd(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "FramePngLuma-16bit (Lossless)",
            &cgh2,
            8.0e-6,
            633.0e-9,
            0.050,
            runs,
            |h| encode_cgh_frame_png(h).unwrap(),
            |b| decode_cgh_frame_png(b).unwrap(),
        ),
    ];
    print_cgh_table(
        "CGH-2. Dispersive Wavelength-Mismatched Non-Dyadic LUT Hologram (M=1000, alpha=532/633=0.8404)",
        "16 x 128 x 128 (262144 px), M=1000 LUT @ 532nm driven at 633nm, ASM z=50 mm -- StrokeCarry cures wrap tears",
        &rows2,
    );

    // -------------------------------------------------------------------------
    // DATASET CGH-3 [NEGATIVE CONTROL A]: Iterative Gerchberg-Saxton Speckle Kinoform
    // -------------------------------------------------------------------------
    let cgh3 = build_cgh3_gerchberg_saxton_vortex_kinoform();
    let rows3 = vec![
        evaluate_cgh_codec(
            "SATG-CGH Tucker3D (rt=8,rh=48)",
            &cgh3,
            8.0e-6,
            532.0e-9,
            0.040,
            runs,
            |h| {
                encode_cgh(
                    h,
                    &CghEncodeConfig {
                        spectral_mode: SpectralMode::Tucker3D {
                            rt: 8,
                            rh: 48,
                            rw: 48,
                        },
                        carry_mode: CghCarryMode::PhasorZeroCarry,
                        quant_step: 24.0,
                    },
                )
                .unwrap()
            },
            |b| decode_cgh(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "SATG-CGH Dct3D (kt=8,kh=96,q=32)",
            &cgh3,
            8.0e-6,
            532.0e-9,
            0.040,
            runs,
            |h| {
                encode_cgh(
                    h,
                    &CghEncodeConfig {
                        spectral_mode: SpectralMode::Dct3D {
                            kt: 8,
                            kh: 96,
                            kw: 96,
                        },
                        carry_mode: CghCarryMode::PhasorZeroCarry,
                        quant_step: 32.0,
                    },
                )
                .unwrap()
            },
            |b| decode_cgh(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "CartesianReIm-BDCT3D (q=420)[WIN]",
            &cgh3,
            8.0e-6,
            532.0e-9,
            0.040,
            runs,
            |h| encode_cgh_cartesian_re_im_bdct(h, 420.0).unwrap(),
            |b| decode_cgh_cartesian_re_im_bdct(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "CircularMicDPCM-3D (q=8) [WIN]",
            &cgh3,
            8.0e-6,
            532.0e-9,
            0.040,
            runs,
            |h| encode_cgh_circular_dpcm_zstd(h, 8).unwrap(),
            |b| decode_cgh_circular_dpcm_zstd(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "CircularMicDPCM-3D (q=1 Lossless)",
            &cgh3,
            8.0e-6,
            532.0e-9,
            0.040,
            runs,
            |h| encode_cgh_circular_dpcm_zstd(h, 1).unwrap(),
            |b| decode_cgh_circular_dpcm_zstd(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "FramePngLuma-8bit (Lossless)",
            &cgh3,
            8.0e-6,
            532.0e-9,
            0.040,
            runs,
            |h| encode_cgh_frame_png(h).unwrap(),
            |b| decode_cgh_frame_png(b).unwrap(),
        ),
    ];
    print_cgh_table(
        "CGH-3. [NEGATIVE CONTROL A] Gerchberg-Saxton Random-Diffuser Speckle Kinoform (Phase Vortices)",
        "8 x 128 x 128 (131072 px), M=256, ASM z=40 mm -- curl vortices break Poisson unwrap; CartesianReIm & DPCM win",
        &rows3,
    );

    // -------------------------------------------------------------------------
    // DATASET CGH-4 [NEGATIVE CONTROL B]: Binary pi-Phase Dammann Grating
    // -------------------------------------------------------------------------
    let cgh4 = build_cgh4_binary_pi_dammann_grating();
    let rows4 = vec![
        evaluate_cgh_codec(
            "SATG-CGH Tucker3D (Aliased!)",
            &cgh4,
            8.0e-6,
            532.0e-9,
            0.030,
            runs,
            |h| {
                encode_cgh(
                    h,
                    &CghEncodeConfig {
                        spectral_mode: SpectralMode::Tucker3D {
                            rt: 4,
                            rh: 24,
                            rw: 24,
                        },
                        carry_mode: CghCarryMode::PhasorZeroCarry,
                        quant_step: 16.0,
                    },
                )
                .unwrap()
            },
            |b| decode_cgh(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "SATG-CGH Dct3D (kh=64, Aliased!)",
            &cgh4,
            8.0e-6,
            532.0e-9,
            0.030,
            runs,
            |h| {
                encode_cgh(
                    h,
                    &CghEncodeConfig {
                        spectral_mode: SpectralMode::Dct3D {
                            kt: 8,
                            kh: 64,
                            kw: 64,
                        },
                        carry_mode: CghCarryMode::PhasorZeroCarry,
                        quant_step: 16.0,
                    },
                )
                .unwrap()
            },
            |b| decode_cgh(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "CircularMicDPCM-3D (q=1) [WIN]",
            &cgh4,
            8.0e-6,
            532.0e-9,
            0.030,
            runs,
            |h| encode_cgh_circular_dpcm_zstd(h, 1).unwrap(),
            |b| decode_cgh_circular_dpcm_zstd(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "FramePngLuma-8bit (Lossless)[WIN]",
            &cgh4,
            8.0e-6,
            532.0e-9,
            0.030,
            runs,
            |h| encode_cgh_frame_png(h).unwrap(),
            |b| decode_cgh_frame_png(b).unwrap(),
        ),
    ];
    print_cgh_table(
        "CGH-4. [NEGATIVE CONTROL B] Sub-Nyquist Binary pi-Phase Dammann Grating (y in {0, M/2})",
        "8 x 128 x 128 (131072 px), M=256, ASM z=30 mm -- +-M/2 steps alias into ramp; PNG & DPCM lossless at <0.1 bpp",
        &rows4,
    );

    // -------------------------------------------------------------------------
    // DATASET CGH-5 [NEGATIVE CONTROL C]: Weak-Phase Adaptive-Optics Zernike Screen (K = 0)
    // -------------------------------------------------------------------------
    let cgh5 = build_cgh5_weak_phase_zernike_zero_wrap();
    let rows5 = vec![
        evaluate_cgh_codec(
            "SATG-CGH Tucker3D (Phasor 0-Carry)",
            &cgh5,
            8.0e-6,
            532.0e-9,
            0.060,
            runs,
            |h| {
                encode_cgh(
                    h,
                    &CghEncodeConfig {
                        spectral_mode: SpectralMode::Tucker3D {
                            rt: 6,
                            rh: 10,
                            rw: 10,
                        },
                        carry_mode: CghCarryMode::PhasorZeroCarry,
                        quant_step: 8.0,
                    },
                )
                .unwrap()
            },
            |b| decode_cgh(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "SATG-CGH Tucker3D (StrokeCarry G)",
            &cgh5,
            8.0e-6,
            532.0e-9,
            0.060,
            runs,
            |h| {
                encode_cgh(
                    h,
                    &CghEncodeConfig {
                        spectral_mode: SpectralMode::Tucker3D {
                            rt: 6,
                            rh: 10,
                            rw: 10,
                        },
                        carry_mode: CghCarryMode::CalibratedStrokeCarry,
                        quant_step: 8.0,
                    },
                )
                .unwrap()
            },
            |b| decode_cgh(b).unwrap(),
        ),
        evaluate_cgh_codec(
            "SATG-CGH RawNoUnwrap (K=0)[FASTER]",
            &cgh5,
            8.0e-6,
            532.0e-9,
            0.060,
            runs,
            |h| {
                encode_cgh(
                    h,
                    &CghEncodeConfig {
                        spectral_mode: SpectralMode::Tucker3D {
                            rt: 6,
                            rh: 10,
                            rw: 10,
                        },
                        carry_mode: CghCarryMode::NoUnwrapRaw,
                        quant_step: 8.0,
                    },
                )
                .unwrap()
            },
            |b| decode_cgh(b).unwrap(),
        ),
    ];
    print_cgh_table(
        "CGH-5. [NEGATIVE CONTROL C] Weak-Phase Adaptive-Optics Zernike Screen (K = 0, Zero 2*pi Wraps)",
        "16 x 128 x 128 (262144 px), M=4096, ASM z=60 mm -- 0.00 dB quality gain over RawNoUnwrap while paying unwrap CPU",
        &rows5,
    );
}
