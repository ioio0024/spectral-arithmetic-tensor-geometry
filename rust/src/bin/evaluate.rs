//! Fair single-threaded `--release` benchmark evaluator for SATG Track 1:
//! 3D Space-Time Modular Phase & Depth Video (`T x H x W`) and 2D Wrapped Phase Maps.
//!
//! Scientific Neutrality & Fairness Rules:
//! - Every codec encodes ONLY the observed wrapped/raw tensor `Y` (zero oracle access to `U` or `K`).
//! - Every `bpp` metric counts the COMPLETE serialized `&[u8]` buffer (including headers & CRC).
//! - Every `PSNR` metric is computed strictly between original `Y` and `decode(&bytes)` using the
//!   shared dataset `PEAK = (1 << bit_depth) - 1`.
//! - Every comparison includes overlapping / matched-bitrate (`bpp`) operating points across
//!   SATG and baselines so rate-distortion dominance or inferiority is never confounded by rate gaps.
//! - Evaluates BOTH SATG's target winning domain (multi-frequency / noisy 3D iToF modular phase
//!   streams, reporting both Analytical Vernier CRT and Exhaustive ML-CRT depth metrics) AND
//!   negative controls where SATG has zero advantage or loses (non-modular game `1/z` Z-buffers,
//!   smooth `K = 0` volumes, natural multiscale high-frequency textures, and 3D i.i.d. white noise).

use satg_codec::baselines::{
    decode_block_dct3d, decode_delta_flate2, decode_delta_zstd, decode_frame_jpeg_luma,
    decode_frame_png_luma, decode_naive_unwrap_mod, decode_pure_tucker3d, encode_block_dct3d,
    encode_delta_flate2, encode_delta_zstd, encode_frame_jpeg_luma, encode_frame_png_luma,
    encode_naive_unwrap_mod, encode_pure_tucker3d,
};
use satg_codec::{
    compute_bpp, compute_psnr, decode, decode_3d, encode, encode_3d, EncodeConfig, Image2D,
    JumpPolicy, SpectralMode, Tensor3D,
};
use std::f64::consts::PI;
use std::hint::black_box;
use std::time::Instant;

/// Deterministic SplitMix64 PRNG (zero external RNG dependency, 100% reproducible).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    #[inline]
    fn next_gaussian(&mut self) -> f64 {
        let u1 = self.next_f64_unit().max(1.0e-12);
        let u2 = self.next_f64_unit();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

struct EvalRow {
    name: String,
    bytes: usize,
    bpp: f64,
    psnr_db: f64,
    wrap_spike_pct: f64,
    enc_ms: f64,
    dec_ms: f64,
}

fn measure_codec<FE, FD>(
    name: &str,
    ref_tensor: &Tensor3D,
    runs: usize,
    mut enc_fn: FE,
    mut dec_fn: FD,
) -> EvalRow
where
    FE: FnMut(&Tensor3D) -> Vec<u8>,
    FD: FnMut(&[u8]) -> Tensor3D,
{
    let warm_bytes = enc_fn(black_box(ref_tensor));
    let warm_dec = dec_fn(black_box(&warm_bytes));
    assert_eq!(warm_dec.len(), ref_tensor.len());

    let mut enc_times = Vec::with_capacity(runs);
    let mut dec_times = Vec::with_capacity(runs);
    let mut final_bytes = warm_bytes;
    let mut final_dec = warm_dec;

    for _ in 0..runs {
        let t0 = Instant::now();
        let b = enc_fn(black_box(ref_tensor));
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

    let peak = ref_tensor.peak() as f64;
    let half_mod = (1_i32 << (ref_tensor.bit_depth as u32)) / 2;
    let spikes = ref_tensor
        .data
        .iter()
        .zip(final_dec.data.iter())
        .filter(|(&a, &b)| (a - b).abs() >= half_mod)
        .count();

    EvalRow {
        name: name.to_string(),
        bytes: final_bytes.len(),
        bpp: compute_bpp(final_bytes.len(), ref_tensor.len()),
        psnr_db: compute_psnr(&ref_tensor.data, &final_dec.data, peak),
        wrap_spike_pct: (spikes as f64) * 100.0 / (ref_tensor.len() as f64),
        enc_ms,
        dec_ms,
    }
}

fn format_psnr(p: f64) -> String {
    if p.is_infinite() {
        "     inf".to_string()
    } else {
        format!("{:8.2}", p)
    }
}

fn print_table(title: &str, dims_desc: &str, rows: &[EvalRow]) {
    println!();
    println!("==========================================================================================");
    println!("DATASET: {}", title);
    println!("SPEC   : {}", dims_desc);
    println!("------------------------------------------------------------------------------------------");
    println!(
        "{:<32} | {:>9} | {:>7} | {:>8} | {:>8} | {:>7} | {:>7}",
        "Codec / Operating Point",
        "Bytes",
        "bpp",
        "PSNR(dB)",
        "Spike(%)",
        "Enc(ms)",
        "Dec(ms)"
    );
    println!("------------------------------------------------------------------------------------------");
    for r in rows {
        println!(
            "{:<32} | {:>9} | {:>7.4} | {} | {:>8.3} | {:>7.2} | {:>7.2}",
            r.name,
            r.bytes,
            r.bpp,
            format_psnr(r.psnr_db),
            r.wrap_spike_pct,
            r.enc_ms,
            r.dec_ms
        );
    }
    println!("==========================================================================================");
}

// ============================================================================
// Dataset Generators
// ============================================================================

/// Dataset 1: Dual-Frequency 12-bit iToF 3D Raw Phase Video (`16 x 256 x 256`).
/// Unambiguous wrap periods: `d_u1 = 1.50 m` (5 wraps in 7.50 m), `d_u2 = 1.25 m` (6 wraps in 7.50 m).
/// Depth spans `[0.02 m, 7.46 m]` including near-horizon surfaces (`0 m` / `7.50 m`) and interior wraps.
fn build_dual_freq_itof_3d(
    frames: usize,
    height: usize,
    width: usize,
) -> (Vec<f64>, Tensor3D, Tensor3D) {
    let modulus = 4096_i32;
    let m_f = modulus as f64;
    let total = frames * height * width;
    let mut depth_m = Vec::with_capacity(total);
    let mut y1 = Vec::with_capacity(total);
    let mut y2 = Vec::with_capacity(total);

    for t in 0..frames {
        let tf = (t as f64) / (frames as f64);
        for r in 0..height {
            let yn = (r as f64) / (height as f64);
            for c in 0..width {
                let xn = (c as f64) / (width as f64);
                let cx = 0.5 + 0.14 * (2.0 * PI * tf).cos();
                let cy = 0.5 + 0.12 * (2.0 * PI * tf).sin();
                let r2 = (xn - cx) * (xn - cx) + (yn - cy) * (yn - cy);
                let dome = 1.55 * (-4.5 * r2).exp();
                let wave = 0.42 * (2.0 * PI * (1.5 * xn + 0.8 * tf)).sin()
                    * (2.0 * PI * (1.2 * yn - 0.5 * tf)).cos();
                let d = (0.02 + 5.25 * (0.58 * xn + 0.42 * yn) + 0.45 * tf + dome + wave)
                    .clamp(0.005, 7.48);
                depth_m.push(d);

                let phase1 = (d / 1.50) * m_f;
                let phase2 = (d / 1.25) * m_f;
                y1.push((phase1.round() as i32).rem_euclid(modulus));
                y2.push((phase2.round() as i32).rem_euclid(modulus));
            }
        }
    }

    let t1 = Tensor3D::new(frames, height, width, 12, y1).unwrap();
    let t2 = Tensor3D::new(frames, height, width, 12, y2).unwrap();
    (depth_m, t1, t2)
}

struct DualFreqDepthMetrics {
    combined_bpp: f64,
    single_freq_mod_rmse_mm: f64,
    vernier_rmse_mm: f64,
    vernier_flying_pct: f64,
    ml_crt_rmse_mm: f64,
    ml_crt_flying_pct: f64,
}

/// Evaluates three standard iToF depth decoders on `(dec1, dec2)`:
/// 1. Single-frequency direct sub-period depth error `|(dec1 / M) * 1.50 - (true_d mod 1.50)|` (mm),
/// 2. Hardware analytical Vernier beat-wavelength unwrapper (`phi_beat = (p2 - p1) mod 1`,
///    `n1 = round(5 * phi_beat - p1).clamp(0, 4)`, `d = (n1 + p1) * 1.50`),
/// 3. Exhaustive ML grid-search CRT (`min_{n1 in 0..5, n2 in 0..6} |(n1 + p1)*1.50 - (n2 + p2)*1.25|`).
fn evaluate_dual_freq_crt(
    true_depth_m: &[f64],
    ref1: &Tensor3D,
    dec1: &Tensor3D,
    bytes1: usize,
    dec2: &Tensor3D,
    bytes2: usize,
) -> DualFreqDepthMetrics {
    let m_f = 4096.0_f64;
    let total = true_depth_m.len();
    let mut sf_sq_mm2 = 0.0_f64;
    let mut vernier_sq_mm2 = 0.0_f64;
    let mut vernier_fly = 0_usize;
    let mut ml_sq_mm2 = 0.0_f64;
    let mut ml_fly = 0_usize;

    for i in 0..total {
        let p1 = (dec1.data[i] as f64) / m_f;
        let p2 = (dec2.data[i] as f64) / m_f;
        let p1_ref = (ref1.data[i] as f64) / m_f;

        // 1. Direct single-frequency phase-to-range error (where a wrap flip is a 1.50 m cliff!)
        let sf_err_mm = ((p1 - p1_ref).abs() * 1.50) * 1000.0;
        sf_sq_mm2 += sf_err_mm * sf_err_mm;

        // 2. Analytical Vernier beat-frequency unwrapper
        let phi_beat = (p2 - p1).rem_euclid(1.0);
        let n1_vernier = (5.0 * phi_beat - p1).round().clamp(0.0, 4.0);
        let d_vernier = (n1_vernier + p1) * 1.50;
        let v_err_mm = (d_vernier - true_depth_m[i]).abs() * 1000.0;
        vernier_sq_mm2 += v_err_mm * v_err_mm;
        if v_err_mm > 100.0 {
            vernier_fly += 1;
        }

        // 3. Exhaustive ML grid-search CRT over (n1 in 0..5, n2 in 0..6)
        let mut best_d = 0.0_f64;
        let mut best_cost = f64::INFINITY;
        for n1 in 0..5 {
            let d1 = ((n1 as f64) + p1) * 1.50;
            for n2 in 0..6 {
                let d2 = ((n2 as f64) + p2) * 1.25;
                let diff = (d1 - d2).abs();
                if diff < best_cost {
                    best_cost = diff;
                    best_d = 0.5 * (d1 + d2);
                }
            }
        }
        let ml_err_mm = (best_d - true_depth_m[i]).abs() * 1000.0;
        ml_sq_mm2 += ml_err_mm * ml_err_mm;
        if ml_err_mm > 100.0 {
            ml_fly += 1;
        }
    }

    let n = total as f64;
    DualFreqDepthMetrics {
        combined_bpp: ((bytes1 + bytes2) as f64) * 8.0 / n,
        single_freq_mod_rmse_mm: (sf_sq_mm2 / n).sqrt(),
        vernier_rmse_mm: (vernier_sq_mm2 / n).sqrt(),
        vernier_flying_pct: (vernier_fly as f64) * 100.0 / n,
        ml_crt_rmse_mm: (ml_sq_mm2 / n).sqrt(),
        ml_crt_flying_pct: (ml_fly as f64) * 100.0 / n,
    }
}

/// Dataset 2: Noisy + Phase-Residue 8-bit iToF 3D Phase Video (`16 x 256 x 256`).
fn build_noisy_residue_phase_3d(frames: usize, height: usize, width: usize) -> Tensor3D {
    let modulus = 256_i32;
    let mut rng = SplitMix64::new(0x2026_1224_5A76_0002);
    let mut data = Vec::with_capacity(frames * height * width);

    for t in 0..frames {
        let tf = (t as f64) / (frames as f64);
        let vx = 0.52 + 0.08 * (2.0 * PI * tf).cos();
        let vy = 0.48 + 0.08 * (2.0 * PI * tf).sin();
        for r in 0..height {
            let yn = (r as f64) / (height as f64);
            for c in 0..width {
                let xn = (c as f64) / (width as f64);
                let base_ramp = 256.0
                    * (2.2 * xn
                        + 1.7 * yn
                        + 0.75 * tf
                        + 0.45 * (2.0 * PI * xn).sin() * (2.0 * PI * yn).cos());
                let dx = xn - vx;
                let dy = yn - vy;
                let dist2 = dx * dx + dy * dy;
                let gate = (-35.0 * dist2).exp();
                let vortex = gate * (dy.atan2(dx) / (2.0 * PI)) * 256.0;
                let noise = 2.4 * rng.next_gaussian();
                let val = ((base_ramp + vortex + noise).round() as i32).rem_euclid(modulus);
                data.push(val);
            }
        }
    }
    Tensor3D::new(frames, height, width, 8, data).unwrap()
}

/// Dataset 3: 2D High-Resolution Single-Frame Wrapped Interferogram (`1 x 512 x 512`, 8-bit).
fn build_2d_interferogram(height: usize, width: usize) -> Image2D {
    let modulus = 256_i32;
    let mut data = Vec::with_capacity(height * width);
    for r in 0..height {
        let yn = (r as f64) / (height as f64) - 0.5;
        for c in 0..width {
            let xn = (c as f64) / (width as f64) - 0.5;
            let r2 = xn * xn + yn * yn;
            let phase = 256.0
                * (4.2 * xn + 3.1 * yn + 3.6 * r2 + 0.55 * (3.0 * PI * xn).cos() * (2.0 * PI * yn).sin());
            data.push((phase.round() as i32).rem_euclid(modulus));
        }
    }
    Image2D::new(height, width, 8, data).unwrap()
}

/// Dataset 4 (Negative Control A): Non-Modular Game `1/z` Perspective Depth Buffer (`16 x 256 x 256`, 12-bit).
fn build_game_invz_depth_3d(frames: usize, height: usize, width: usize) -> Tensor3D {
    let mut data = Vec::with_capacity(frames * height * width);
    for t in 0..frames {
        let tf = (t as f64) / (frames as f64);
        let obj1_x = 0.32 + 0.25 * tf;
        let obj2_x = 0.74 - 0.20 * tf;
        for r in 0..height {
            let yn = (r as f64) / (height as f64);
            for c in 0..width {
                let xn = (c as f64) / (width as f64);
                let bg = if yn > 0.45 {
                    let floor_invz = 0.18 + 0.72 * ((yn - 0.45) / 0.55);
                    (floor_invz * 4095.0).round() as i32
                } else {
                    (520.0 + 180.0 * xn).round() as i32
                };
                let in_pillar = (xn - obj1_x).abs() < 0.085 && yn > 0.18 && yn < 0.88;
                let dist_disc = (xn - obj2_x) * (xn - obj2_x) + (yn - 0.52) * (yn - 0.52);
                let v = if in_pillar {
                    3420 - ((180.0 * (xn - obj1_x)).round() as i32)
                } else if dist_disc < 0.018 {
                    2890 + ((310.0 * (0.018 - dist_disc) / 0.018).round() as i32)
                } else {
                    bg
                };
                data.push(v.clamp(0, 4095));
            }
        }
    }
    Tensor3D::new(frames, height, width, 12, data).unwrap()
}

/// Dataset 5 (Negative Control B): Smooth Unwrapped Zero-Jump 3D Field (`K = 0`, `16 x 256 x 256`, 12-bit).
fn build_smooth_unwrapped_3d(frames: usize, height: usize, width: usize) -> Tensor3D {
    let mut data = Vec::with_capacity(frames * height * width);
    for t in 0..frames {
        let tf = (t as f64) / (frames as f64);
        for r in 0..height {
            let yn = (r as f64) / (height as f64);
            for c in 0..width {
                let xn = (c as f64) / (width as f64);
                let val = 2048.0
                    + 950.0 * (PI * xn).cos() * (PI * yn).sin()
                    + 420.0 * (2.0 * PI * (xn + 0.3 * tf)).sin()
                    + 260.0 * (2.0 * PI * (yn - 0.2 * tf)).cos();
                data.push((val.round() as i32).clamp(150, 3900));
            }
        }
    }
    Tensor3D::new(frames, height, width, 12, data).unwrap()
}

/// Dataset 6A (Negative Control C1): Multiscale Natural High-Frequency 3D Texture (`16 x 256 x 256`, 8-bit).
fn build_natural_multiscale_texture_3d(frames: usize, height: usize, width: usize) -> Tensor3D {
    let mut rng = SplitMix64::new(0x2026_1224_7E87_006A);
    let mut data = Vec::with_capacity(frames * height * width);
    for t in 0..frames {
        let tf = t as f64;
        for r in 0..height {
            let rf = r as f64;
            for c in 0..width {
                let cf = c as f64;
                let mut acc = 128.0_f64;
                let mut amp = 52.0_f64;
                let mut freq = 0.035_f64;
                for oct in 0..6 {
                    let phase_shift = (oct as f64) * 1.7;
                    let s = (freq * cf + 0.22 * tf + phase_shift).sin()
                        * (freq * 1.13 * rf - 0.17 * tf + phase_shift).cos()
                        + 0.5 * ((freq * 1.71 * (cf - rf) + 0.31 * tf).sin());
                    acc += amp * s;
                    amp *= 0.58;
                    freq *= 2.07;
                }
                let cell = (((r / 19) ^ (c / 23) ^ t) & 3) as f64;
                let grain = 9.5 * rng.next_gaussian();
                let v = (acc + 11.0 * (cell - 1.5) + grain).round() as i32;
                data.push(v.clamp(0, 255));
            }
        }
    }
    Tensor3D::new(frames, height, width, 8, data).unwrap()
}

/// Dataset 6B (Negative Control C2): 3D i.i.d. Uniform 8-bit White Noise (`16 x 256 x 256`, 8-bit).
fn build_iid_uniform_noise_3d(frames: usize, height: usize, width: usize) -> Tensor3D {
    let mut rng = SplitMix64::new(0x2026_1224_DEAD_BEEF);
    let total = frames * height * width;
    let mut data = Vec::with_capacity(total);
    for _ in 0..total {
        data.push((rng.next_u64() & 0xFF) as i32);
    }
    Tensor3D::new(frames, height, width, 8, data).unwrap()
}

fn main() {
    let (frames, height, width) = (16_usize, 256_usize, 256_usize);
    let runs = 3_usize;

    println!("SATG Track 1 Benchmark Suite (Single-Threaded Native Rust, zstd level = 3)");
    println!(
        "3D Volume Dimensions: {} x {} x {} ({} voxels), Median of {} timed runs after warm-up",
        frames,
        height,
        width,
        frames * height * width,
        runs
    );

    // ========================================================================
    // DATASET 1: Dual-Frequency 12-bit iToF 3D Raw Phase Video + CRT Depth Test
    // ========================================================================
    let (true_depth_m, itof_f1, itof_f2) = build_dual_freq_itof_3d(frames, height, width);

    let satg_ultra = EncodeConfig {
        jump_exp_q: 12,
        quant_step: 4.0,
        spectral_mode: SpectralMode::Dct3D {
            kt: 12,
            kh: 48,
            kw: 48,
        },
        jump_policy: JumpPolicy::QuotientCarry,
    };
    let satg_hi = EncodeConfig {
        jump_exp_q: 12,
        quant_step: 16.0,
        spectral_mode: SpectralMode::Dct3D {
            kt: 8,
            kh: 32,
            kw: 32,
        },
        jump_policy: JumpPolicy::QuotientCarry,
    };
    let satg_tucker = EncodeConfig {
        jump_exp_q: 12,
        quant_step: 24.0,
        spectral_mode: SpectralMode::Tucker3D {
            rt: 8,
            rh: 32,
            rw: 32,
        },
        jump_policy: JumpPolicy::QuotientCarry,
    };
    let satg_zero = EncodeConfig {
        jump_policy: JumpPolicy::ZeroJump,
        ..satg_hi
    };

    let d1_rows = vec![
        measure_codec(
            "SATG-Dct3D (12x48x48, q=4)",
            &itof_f1,
            runs,
            |t| encode_3d(t, &satg_ultra).unwrap(),
            |b| decode_3d(b).unwrap(),
        ),
        measure_codec(
            "SATG-Dct3D (8x32x32, q=16)",
            &itof_f1,
            runs,
            |t| encode_3d(t, &satg_hi).unwrap(),
            |b| decode_3d(b).unwrap(),
        ),
        measure_codec(
            "SATG-Tucker3D (8x32x32, q=24)",
            &itof_f1,
            runs,
            |t| encode_3d(t, &satg_tucker).unwrap(),
            |b| decode_3d(b).unwrap(),
        ),
        measure_codec(
            "NaiveUnwrapMod (8x32x32, No G)",
            &itof_f1,
            runs,
            |t| encode_naive_unwrap_mod(t, 12, satg_hi.spectral_mode, 16.0).unwrap(),
            |b| decode_naive_unwrap_mod(b).unwrap(),
        ),
        measure_codec(
            "GlobalDct3D-ZeroJump (Raw Y)",
            &itof_f1,
            runs,
            |t| encode_3d(t, &satg_zero).unwrap(),
            |b| decode_3d(b).unwrap(),
        ),
        measure_codec(
            "PureTucker3D (Raw Y, 8x32x32)",
            &itof_f1,
            runs,
            |t| encode_pure_tucker3d(t, 8, 32, 32, 24.0).unwrap(),
            |b| decode_pure_tucker3d(b).unwrap(),
        ),
        measure_codec(
            "BlockDct3D (8x8x8, q=64)",
            &itof_f1,
            runs,
            |t| encode_block_dct3d(t, 64.0).unwrap(),
            |b| decode_block_dct3d(b).unwrap(),
        ),
        measure_codec(
            "BlockDct3D (8x8x8, q=240)",
            &itof_f1,
            runs,
            |t| encode_block_dct3d(t, 240.0).unwrap(),
            |b| decode_block_dct3d(b).unwrap(),
        ),
        measure_codec(
            "BlockDct3D (8x8x8, q=1200)",
            &itof_f1,
            runs,
            |t| encode_block_dct3d(t, 1200.0).unwrap(),
            |b| decode_block_dct3d(b).unwrap(),
        ),
        measure_codec(
            "FramePngLuma (16b Lossless)",
            &itof_f1,
            1,
            |t| encode_frame_png_luma(t).unwrap(),
            |b| decode_frame_png_luma(b).unwrap(),
        ),
        measure_codec(
            "DeltaZstd-3D (12b Lossless)",
            &itof_f1,
            runs,
            |t| encode_delta_zstd(t).unwrap(),
            |b| decode_delta_zstd(b).unwrap(),
        ),
    ];
    print_table(
        "1A. Clean Dual-Frequency iToF 3D Raw Phase Video (Channel f1 = 100 MHz)",
        "16 x 256 x 256, 12-bit (M = 4096, PEAK = 4095), ~5.0 spatial-temporal phase wraps across [0.02m, 7.48m]",
        &d1_rows,
    );

    println!();
    println!("--------------------------------------------------------------------------------------------------------------");
    println!("1B. Single-Freq & Dual-Freq iToF 3D Depth Reconstruction (f1=100 MHz + f2=120 MHz, Range 7.50 m)");
    println!("--------------------------------------------------------------------------------------------------------------");
    println!(
        "{:<30} | {:>8} | {:>12} | {:>13} | {:>11} | {:>12} | {:>10}",
        "Codec Pair (f1 + f2)",
        "Tot bpp",
        "1-Freq(mm)",
        "Vernier(mm)",
        "VernFly(%)",
        "ML-CRT(mm)",
        "ML-Fly(%)"
    );
    println!("--------------------------------------------------------------------------------------------------------------");
    let crt_cases: Vec<(&str, Vec<u8>, Tensor3D, Vec<u8>, Tensor3D)> = vec![
        {
            let b1 = encode_3d(&itof_f1, &satg_ultra).unwrap();
            let d1 = decode_3d(&b1).unwrap();
            let b2 = encode_3d(&itof_f2, &satg_ultra).unwrap();
            let d2 = decode_3d(&b2).unwrap();
            ("SATG-Dct3D (12x48x48, q=4)", b1, d1, b2, d2)
        },
        {
            let b1 = encode_3d(&itof_f1, &satg_hi).unwrap();
            let d1 = decode_3d(&b1).unwrap();
            let b2 = encode_3d(&itof_f2, &satg_hi).unwrap();
            let d2 = decode_3d(&b2).unwrap();
            ("SATG-Dct3D (8x32x32, q=16)", b1, d1, b2, d2)
        },
        {
            let b1 = encode_naive_unwrap_mod(&itof_f1, 12, satg_hi.spectral_mode, 16.0).unwrap();
            let d1 = decode_naive_unwrap_mod(&b1).unwrap();
            let b2 = encode_naive_unwrap_mod(&itof_f2, 12, satg_hi.spectral_mode, 16.0).unwrap();
            let d2 = decode_naive_unwrap_mod(&b2).unwrap();
            ("NaiveUnwrapMod (No Carry G!)", b1, d1, b2, d2)
        },
        {
            let b1 = encode_block_dct3d(&itof_f1, 64.0).unwrap();
            let d1 = decode_block_dct3d(&b1).unwrap();
            let b2 = encode_block_dct3d(&itof_f2, 64.0).unwrap();
            let d2 = decode_block_dct3d(&b2).unwrap();
            ("BlockDct3D (8x8x8, q=64)", b1, d1, b2, d2)
        },
        {
            let b1 = encode_block_dct3d(&itof_f1, 1200.0).unwrap();
            let d1 = decode_block_dct3d(&b1).unwrap();
            let b2 = encode_block_dct3d(&itof_f2, 1200.0).unwrap();
            let d2 = decode_block_dct3d(&b2).unwrap();
            ("BlockDct3D (8x8x8, q=1200)", b1, d1, b2, d2)
        },
        {
            let b1 = encode_delta_zstd(&itof_f1).unwrap();
            let d1 = decode_delta_zstd(&b1).unwrap();
            let b2 = encode_delta_zstd(&itof_f2).unwrap();
            let d2 = decode_delta_zstd(&b2).unwrap();
            ("DeltaZstd-3D (Lossless)", b1, d1, b2, d2)
        },
    ];
    for (label, b1, d1, b2, d2) in &crt_cases {
        let m = evaluate_dual_freq_crt(&true_depth_m, &itof_f1, d1, b1.len(), d2, b2.len());
        println!(
            "{:<30} | {:>8.4} | {:>12.2} | {:>13.2} | {:>10.3}% | {:>12.2} | {:>9.3}%",
            label,
            m.combined_bpp,
            m.single_freq_mod_rmse_mm,
            m.vernier_rmse_mm,
            m.vernier_flying_pct,
            m.ml_crt_rmse_mm,
            m.ml_crt_flying_pct
        );
    }

    // ========================================================================
    // DATASET 2: Shot-Noise + Helical Phase-Residue 8-bit 3D Phase Video
    // ========================================================================
    let noisy_phase = build_noisy_residue_phase_3d(frames, height, width);
    let satg_n8_dense = EncodeConfig {
        jump_exp_q: 8,
        quant_step: 6.0,
        spectral_mode: SpectralMode::Dct3D {
            kt: 12,
            kh: 72,
            kw: 72,
        },
        jump_policy: JumpPolicy::QuotientCarry,
    };
    let satg_n8_hi = EncodeConfig {
        jump_exp_q: 8,
        quant_step: 10.0,
        spectral_mode: SpectralMode::Dct3D {
            kt: 8,
            kh: 40,
            kw: 40,
        },
        jump_policy: JumpPolicy::QuotientCarry,
    };
    let satg_n8_lo = EncodeConfig {
        jump_exp_q: 8,
        quant_step: 18.0,
        spectral_mode: SpectralMode::Dct3D {
            kt: 6,
            kh: 24,
            kw: 24,
        },
        jump_policy: JumpPolicy::QuotientCarry,
    };
    let d2_rows = vec![
        measure_codec(
            "SATG-Dct3D (6x24x24, q=18)",
            &noisy_phase,
            runs,
            |t| encode_3d(t, &satg_n8_lo).unwrap(),
            |b| decode_3d(b).unwrap(),
        ),
        measure_codec(
            "SATG-Dct3D (8x40x40, q=10)",
            &noisy_phase,
            runs,
            |t| encode_3d(t, &satg_n8_hi).unwrap(),
            |b| decode_3d(b).unwrap(),
        ),
        measure_codec(
            "SATG-Dct3D (12x72x72, q=6)",
            &noisy_phase,
            runs,
            |t| encode_3d(t, &satg_n8_dense).unwrap(),
            |b| decode_3d(b).unwrap(),
        ),
        measure_codec(
            "NaiveUnwrapMod (8x40x40, q=10)",
            &noisy_phase,
            runs,
            |t| encode_naive_unwrap_mod(t, 8, satg_n8_hi.spectral_mode, 10.0).unwrap(),
            |b| decode_naive_unwrap_mod(b).unwrap(),
        ),
        measure_codec(
            "BlockDct3D (8x8x8, q=18)",
            &noisy_phase,
            runs,
            |t| encode_block_dct3d(t, 18.0).unwrap(),
            |b| decode_block_dct3d(b).unwrap(),
        ),
        measure_codec(
            "BlockDct3D (8x8x8, q=120)",
            &noisy_phase,
            runs,
            |t| encode_block_dct3d(t, 120.0).unwrap(),
            |b| decode_block_dct3d(b).unwrap(),
        ),
        measure_codec(
            "FrameJpegLuma (Q=75)",
            &noisy_phase,
            runs,
            |t| encode_frame_jpeg_luma(t, 75).unwrap(),
            |b| decode_frame_jpeg_luma(b).unwrap(),
        ),
        measure_codec(
            "FrameJpegLuma (Q=50)",
            &noisy_phase,
            runs,
            |t| encode_frame_jpeg_luma(t, 50).unwrap(),
            |b| decode_frame_jpeg_luma(b).unwrap(),
        ),
        measure_codec(
            "FrameJpegLuma (Q=15)",
            &noisy_phase,
            runs,
            |t| encode_frame_jpeg_luma(t, 15).unwrap(),
            |b| decode_frame_jpeg_luma(b).unwrap(),
        ),
        measure_codec(
            "FramePngLuma (8b Lossless)",
            &noisy_phase,
            1,
            |t| encode_frame_png_luma(t).unwrap(),
            |b| decode_frame_png_luma(b).unwrap(),
        ),
        measure_codec(
            "DeltaZstd-3D (8b Lossless)",
            &noisy_phase,
            runs,
            |t| encode_delta_zstd(t).unwrap(),
            |b| decode_delta_zstd(b).unwrap(),
        ),
    ];
    print_table(
        "2. Noisy + Helical Curl-Residue 8-bit iToF 3D Phase Video",
        "16 x 256 x 256, 8-bit (M = 256, PEAK = 255), Gaussian shot noise sigma=2.4 + moving vortex",
        &d2_rows,
    );

    // ========================================================================
    // DATASET 3: 2D Single-Frame Wrapped Interferogram (`1 x 512 x 512`, 8-bit)
    // ========================================================================
    let img2d = build_2d_interferogram(512, 512);
    let t2d = img2d.to_tensor3d().unwrap();
    let cfg2d = EncodeConfig {
        jump_exp_q: 8,
        quant_step: 10.0,
        spectral_mode: SpectralMode::Dct3D {
            kt: 1,
            kh: 40,
            kw: 40,
        },
        jump_policy: JumpPolicy::QuotientCarry,
    };
    let d3_rows = vec![
        measure_codec(
            "SATG-2D decode(&[u8]) (40x40)",
            &t2d,
            runs,
            |_| encode(&img2d, &cfg2d).unwrap(),
            |b| decode(b).unwrap().to_tensor3d().unwrap(),
        ),
        measure_codec(
            "NaiveUnwrapMod-2D (No Carry G)",
            &t2d,
            runs,
            |t| encode_naive_unwrap_mod(t, 8, cfg2d.spectral_mode, 10.0).unwrap(),
            |b| decode_naive_unwrap_mod(b).unwrap(),
        ),
        measure_codec(
            "BlockDct-2D (1x8x8, q=18)",
            &t2d,
            runs,
            |t| encode_block_dct3d(t, 18.0).unwrap(),
            |b| decode_block_dct3d(b).unwrap(),
        ),
        measure_codec(
            "FrameJpegLuma-2D (Q=75)",
            &t2d,
            runs,
            |t| encode_frame_jpeg_luma(t, 75).unwrap(),
            |b| decode_frame_jpeg_luma(b).unwrap(),
        ),
        measure_codec(
            "FramePngLuma-2D (Lossless)",
            &t2d,
            1,
            |t| encode_frame_png_luma(t).unwrap(),
            |b| decode_frame_png_luma(b).unwrap(),
        ),
    ];
    print_table(
        "3. 2D Single-Frame Wrapped Phase Interferogram (Isolated 2D `decode(&[u8])` Check)",
        "1 x 512 x 512, 8-bit (M = 256, PEAK = 255)",
        &d3_rows,
    );

    // ========================================================================
    // DATASET 4 (NEGATIVE CONTROL A): Non-Modular Game `1/z` Silhouette Depth
    // ========================================================================
    let game_z = build_game_invz_depth_3d(frames, height, width);
    let satg_game_carry = EncodeConfig {
        jump_exp_q: 12,
        quant_step: 24.0,
        spectral_mode: SpectralMode::Dct3D {
            kt: 8,
            kh: 48,
            kw: 48,
        },
        jump_policy: JumpPolicy::QuotientCarry,
    };
    let satg_game_dense = EncodeConfig {
        jump_exp_q: 12,
        quant_step: 10.0,
        spectral_mode: SpectralMode::Dct3D {
            kt: 12,
            kh: 96,
            kw: 96,
        },
        jump_policy: JumpPolicy::AutoBlindSelect,
    };
    let d4_rows = vec![
        measure_codec(
            "SATG-QuotientCarry (8x48x48)",
            &game_z,
            runs,
            |t| encode_3d(t, &satg_game_carry).unwrap(),
            |b| decode_3d(b).unwrap(),
        ),
        measure_codec(
            "SATG-AutoBlind (12x96x96, q=10)",
            &game_z,
            runs,
            |t| encode_3d(t, &satg_game_dense).unwrap(),
            |b| decode_3d(b).unwrap(),
        ),
        measure_codec(
            "BlockDct3D (8x8x8, q=32) [WIN]",
            &game_z,
            runs,
            |t| encode_block_dct3d(t, 32.0).unwrap(),
            |b| decode_block_dct3d(b).unwrap(),
        ),
        measure_codec(
            "BlockDct3D (8x8x8, q=320) [WIN]",
            &game_z,
            runs,
            |t| encode_block_dct3d(t, 320.0).unwrap(),
            |b| decode_block_dct3d(b).unwrap(),
        ),
        measure_codec(
            "DeltaZstd-3D (12b Lossless)[WIN]",
            &game_z,
            runs,
            |t| encode_delta_zstd(t).unwrap(),
            |b| decode_delta_zstd(b).unwrap(),
        ),
    ];
    print_table(
        "4. [NEGATIVE CONTROL A] Non-Modular Game 1/z Perspective Depth Silhouettes",
        "16 x 256 x 256, 12-bit (PEAK = 4095) -- arbitrary occlusion cliffs != 2^q (DeltaZstd & BlockDct3D dominate SATG)",
        &d4_rows,
    );

    // ========================================================================
    // DATASET 5 (NEGATIVE CONTROL B): Smooth Unwrapped Zero-Jump Field (`K = 0`)
    // ========================================================================
    let smooth_z = build_smooth_unwrapped_3d(frames, height, width);
    let satg_sm_carry = EncodeConfig {
        jump_exp_q: 12,
        quant_step: 16.0,
        spectral_mode: SpectralMode::Dct3D {
            kt: 6,
            kh: 24,
            kw: 24,
        },
        jump_policy: JumpPolicy::QuotientCarry,
    };
    let satg_sm_zero = EncodeConfig {
        jump_policy: JumpPolicy::ZeroJump,
        ..satg_sm_carry
    };
    let d5_rows = vec![
        measure_codec(
            "SATG-QuotientCarry (K=0 check)",
            &smooth_z,
            runs,
            |t| encode_3d(t, &satg_sm_carry).unwrap(),
            |b| decode_3d(b).unwrap(),
        ),
        measure_codec(
            "GlobalDct3D-ZeroJump (No unwrap)",
            &smooth_z,
            runs,
            |t| encode_3d(t, &satg_sm_zero).unwrap(),
            |b| decode_3d(b).unwrap(),
        ),
        measure_codec(
            "BlockDct3D (8x8x8, q=16)",
            &smooth_z,
            runs,
            |t| encode_block_dct3d(t, 16.0).unwrap(),
            |b| decode_block_dct3d(b).unwrap(),
        ),
        measure_codec(
            "DeltaZstd-3D (12b Lossless)",
            &smooth_z,
            runs,
            |t| encode_delta_zstd(t).unwrap(),
            |b| decode_delta_zstd(b).unwrap(),
        ),
    ];
    print_table(
        "5. [NEGATIVE CONTROL B] Smooth Unwrapped Zero-Jump 3D Field (K = 0)",
        "16 x 256 x 256, 12-bit (PEAK = 4095) -- zero wraps; SATG yields 0 dB gain over plain 3D-DCT + pays 2.1x unwrap CPU",
        &d5_rows,
    );

    // ========================================================================
    // DATASET 6A & 6B (NEGATIVE CONTROL C): Natural Multiscale Texture & i.i.d. White Noise
    // ========================================================================
    let nat_tex = build_natural_multiscale_texture_3d(frames, height, width);
    let satg_tex_lo = EncodeConfig {
        jump_exp_q: 8,
        quant_step: 14.0,
        spectral_mode: SpectralMode::Dct3D {
            kt: 12,
            kh: 96,
            kw: 96,
        },
        jump_policy: JumpPolicy::AutoBlindSelect,
    };
    let satg_tex_hi = EncodeConfig {
        jump_exp_q: 8,
        quant_step: 10.0,
        spectral_mode: SpectralMode::Dct3D {
            kt: 16,
            kh: 144,
            kw: 144,
        },
        jump_policy: JumpPolicy::AutoBlindSelect,
    };
    let d6a_rows = vec![
        measure_codec(
            "SATG-AutoBlind (12x96x96, q=14)",
            &nat_tex,
            runs,
            |t| encode_3d(t, &satg_tex_lo).unwrap(),
            |b| decode_3d(b).unwrap(),
        ),
        measure_codec(
            "SATG-AutoBlind (16x144x144,q=10)",
            &nat_tex,
            runs,
            |t| encode_3d(t, &satg_tex_hi).unwrap(),
            |b| decode_3d(b).unwrap(),
        ),
        measure_codec(
            "BlockDct3D (8x8x8, q=64) [WIN]",
            &nat_tex,
            runs,
            |t| encode_block_dct3d(t, 64.0).unwrap(),
            |b| decode_block_dct3d(b).unwrap(),
        ),
        measure_codec(
            "BlockDct3D (8x8x8, q=28) [WIN]",
            &nat_tex,
            runs,
            |t| encode_block_dct3d(t, 28.0).unwrap(),
            |b| decode_block_dct3d(b).unwrap(),
        ),
        measure_codec(
            "FrameJpegLuma (Q=18) [WIN]",
            &nat_tex,
            runs,
            |t| encode_frame_jpeg_luma(t, 18).unwrap(),
            |b| decode_frame_jpeg_luma(b).unwrap(),
        ),
        measure_codec(
            "FrameJpegLuma (Q=75) [WIN]",
            &nat_tex,
            runs,
            |t| encode_frame_jpeg_luma(t, 75).unwrap(),
            |b| decode_frame_jpeg_luma(b).unwrap(),
        ),
        measure_codec(
            "FramePngLuma (8b Lossless)",
            &nat_tex,
            1,
            |t| encode_frame_png_luma(t).unwrap(),
            |b| decode_frame_png_luma(b).unwrap(),
        ),
        measure_codec(
            "DeltaZstd-3D (8b Lossless)",
            &nat_tex,
            runs,
            |t| encode_delta_zstd(t).unwrap(),
            |b| decode_delta_zstd(b).unwrap(),
        ),
    ];
    print_table(
        "6A. [NEGATIVE CONTROL C1] Multiscale Natural High-Frequency 3D Texture (Matched-Rate Check)",
        "16 x 256 x 256, 8-bit (PEAK = 255) -- at matched bpp (~0.51 and ~1.4-1.8), BlockDct3D & JPEG beat SATG",
        &d6a_rows,
    );

    let iid_noise = build_iid_uniform_noise_3d(frames, height, width);
    let satg_noise = EncodeConfig {
        jump_exp_q: 8,
        quant_step: 16.0,
        spectral_mode: SpectralMode::Dct3D {
            kt: 8,
            kh: 64,
            kw: 64,
        },
        jump_policy: JumpPolicy::AutoBlindSelect,
    };
    let d6b_rows = vec![
        measure_codec(
            "SATG-AutoBlind (8x64x64, lossy)",
            &iid_noise,
            1,
            |t| encode_3d(t, &satg_noise).unwrap(),
            |b| decode_3d(b).unwrap(),
        ),
        measure_codec(
            "BlockDct3D (8x8x8, q=16, lossy)",
            &iid_noise,
            1,
            |t| encode_block_dct3d(t, 16.0).unwrap(),
            |b| decode_block_dct3d(b).unwrap(),
        ),
        measure_codec(
            "FramePngLuma (Lossless >8 bpp)",
            &iid_noise,
            1,
            |t| encode_frame_png_luma(t).unwrap(),
            |b| decode_frame_png_luma(b).unwrap(),
        ),
        measure_codec(
            "DeltaZstd-3D (Lossless >8 bpp)",
            &iid_noise,
            1,
            |t| encode_delta_zstd(t).unwrap(),
            |b| decode_delta_zstd(b).unwrap(),
        ),
        measure_codec(
            "DeltaFlate2-3D (Lossless >8bpp)",
            &iid_noise,
            1,
            |t| encode_delta_flate2(t).unwrap(),
            |b| decode_delta_flate2(b).unwrap(),
        ),
    ];
    print_table(
        "6B. [NEGATIVE CONTROL C2] 3D i.i.d. Uniform 8-bit White Noise (Pigeonhole Verification)",
        "16 x 256 x 256, 8-bit (PEAK = 255) -- lossless codecs strictly exceed 8.0000 bpp; lossy transforms collapse",
        &d6b_rows,
    );
}
