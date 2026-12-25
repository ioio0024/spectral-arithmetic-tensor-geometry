//! Track 3: 3D Wavefields & Phase-Only Computer-Generated Hologram (CGH) codec (`T x H x W`).
//!
//! Connects `formal/SATG/WavefieldCGH.lean` and `formal/SATG/QuotientCarry.lean` to a hardened,
//! oracle-free native Rust codec for integer phase-only Spatial Light Modulator (SLM) command
//! streams `Y in [0, M)^(T x H x W)` (`M in 2..=65536`, covering both dyadic `M in {256, 4096}`
//! DACs and non-dyadic calibrated LUTs such as `M = 1000`), paired with an exact 2D FFT
//! Angular Spectrum Method (ASM) complex wavefield diffraction evaluator.
//!
//! # Key Physical & Algebraic Regimes (`WavefieldCGH.lean`)
//! - **Calibrated `2*pi`-SLM (`slm_stroke_2pi_ratio == 1.0`, `zeta^M == 1`)**:
//!   [`CghCarryMode::PhasorZeroCarry`] projects `u_hat.rem_euclid(M)` with **0 carry bytes**,
//!   preserving complex optical phasors `exp(i * 2*pi * y / M)` and ASM-propagated diffraction
//!   fields across arbitrary wrap sheets (`calibrated_slm_phasor_zero_carry_exact`,
//!   `calibrated_farfield_dft_zero_carry_invariance`) while avoiding `[0, M - 1]` clamping
//!   boundary distortion (`clamped_carry_vs_zero_carry_boundary_bias`).
//! - **Dispersive / Wavelength-Mismatched SLM (`slm_stroke_2pi_ratio != 1.0`, `zeta^M != 1`)**:
//!   [`CghCarryMode::PhasorZeroCarry`] suffers `2*pi*alpha` wrap-flip phase tears wherever `u_hat`
//!   crosses `M * k`, whereas [`CghCarryMode::CalibratedStrokeCarry`] transmits sparse Euclidean
//!   carries `delta_k = k_est - u_hat.div_euclid(M)` to restore fundamental-branch SLM commands
//!   (`miscalibrated_slm_wrap_flip_phasor_fault`).

use crate::bitstream::reconstruct_voxel_with_carry_checked;
use crate::decompose::{wrap_principal_diff, BlindUnwrapResult, SparseCarryEntry};
use crate::spectral::{
    dct3d_forward, dct3d_inverse, safe_round_i32, symmetric_top_eigenvectors,
    validate_tucker_complexity,
};
use crate::{
    compute_psnr, DecodeError, EncodeError, SpectralMode, MAX_DECOMPRESSED_BYTES, MAX_DIM,
    MAX_FRAMES, MAX_VOXELS, SHARED_ZSTD_LEVEL,
};
use rustfft::num_complex::Complex;
use rustfft::FftPlanner;
use std::f64::consts::PI;
use std::io::Read;

/// Maximum supported integer SLM phase modulus (`65,536`, i.e., up to 16-bit LUTs).
pub const MAX_CGH_MODULUS: i32 = 65_536;
/// Fixed header size in bytes for `.sgcg` v1 packets (all 52 bytes counted in `bpp`).
pub const CGH_HEADER_LEN: usize = 52;

const CGH_MAGIC: [u8; 4] = *b"SGCG";
const CGH_WIRE_VERSION: u8 = 0x01;

const CGH_CARRY_MASK: u8 = 0x03;
const CGH_CARRY_PHASOR_ZERO: u8 = 0x00;
const CGH_CARRY_CALIBRATED_STROKE: u8 = 0x01;
const CGH_CARRY_NO_UNWRAP_RAW: u8 = 0x02;
const FLAG_CGH_TUCKER: u8 = 0x04;
const FLAG_CGH_DCT_I16: u8 = 0x08;
const ALLOWED_CGH_FLAGS_MASK: u8 = 0x0F;

const CGH_TUCKER_FACTOR_SCALE: f64 = 32767.0;

/// 3D dynamic or multi-plane phase-only Computer-Generated Hologram (`frames x height x width`).
///
/// Each integer command `y = phase[(t * height + r) * width + c]` lies in `[0, modulus)` and
/// drives the physical SLM complex transmittance
/// `psi(y) = exp(i * slm_stroke_2pi_ratio * (2 * pi / modulus) * y)`.
#[derive(Clone, Debug, PartialEq)]
pub struct CghHologram {
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub modulus: i32,
    pub slm_stroke_2pi_ratio: f32,
    pub phase: Vec<i32>,
}

impl CghHologram {
    /// Constructs a validated `CghHologram` enforcing dimension caps, modulus bounds, finite
    /// positive `slm_stroke_2pi_ratio`, and `[0, modulus)` command range.
    pub fn new(
        frames: usize,
        height: usize,
        width: usize,
        modulus: i32,
        slm_stroke_2pi_ratio: f32,
        phase: Vec<i32>,
    ) -> Result<Self, EncodeError> {
        let cgh = Self {
            frames,
            height,
            width,
            modulus,
            slm_stroke_2pi_ratio,
            phase,
        };
        cgh.validate()?;
        Ok(cgh)
    }

    /// Re-validates all structural, modulus, stroke-ratio, and pixel range invariants
    /// (defending against direct struct-literal construction bypassing [`CghHologram::new`]).
    pub fn validate(&self) -> Result<(), EncodeError> {
        if self.frames == 0
            || self.frames > MAX_FRAMES
            || self.height == 0
            || self.height > MAX_DIM
            || self.width == 0
            || self.width > MAX_DIM
        {
            return Err(EncodeError::InvalidDimensions);
        }
        let voxels = self
            .frames
            .checked_mul(self.height)
            .and_then(|v| v.checked_mul(self.width))
            .ok_or(EncodeError::InvalidDimensions)?;
        if voxels > MAX_VOXELS || self.phase.len() != voxels {
            return Err(EncodeError::InvalidDimensions);
        }
        if self.modulus < 2 || self.modulus > MAX_CGH_MODULUS {
            return Err(EncodeError::InvalidConfig(
                "CGH modulus must lie in 2..=65_536",
            ));
        }
        if !self.slm_stroke_2pi_ratio.is_finite()
            || self.slm_stroke_2pi_ratio <= 0.0
            || self.slm_stroke_2pi_ratio > 10.0
        {
            return Err(EncodeError::InvalidConfig(
                "slm_stroke_2pi_ratio must be finite and in (0.0, 10.0]",
            ));
        }
        let m = self.modulus;
        if self.phase.iter().any(|&y| y < 0 || y >= m) {
            return Err(EncodeError::SampleOutOfRange);
        }
        Ok(())
    }

    /// Total number of hologram phase pixels `frames * height * width`.
    #[inline]
    pub fn len(&self) -> usize {
        self.phase.len()
    }

    /// Returns true if empty (unreachable for valid `CghHologram`).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.phase.is_empty()
    }

    /// Flat row-major index for `(t, r, c)`.
    #[inline]
    pub fn idx(&self, t: usize, r: usize, c: usize) -> usize {
        (t * self.height + r) * self.width + c
    }

    /// Complex SLM optical transmittance `exp(i * alpha * (2*pi / M) * y)` for command `y`.
    #[inline]
    pub fn slm_phasor(&self, y: i32) -> Complex<f64> {
        let theta = (self.slm_stroke_2pi_ratio as f64)
            * (2.0 * PI / (self.modulus as f64))
            * (y as f64);
        Complex::new(theta.cos(), theta.sin())
    }

    /// Extracts the 2D complex SLM wavefield `height x width` for frame `t`.
    pub fn frame_complex_field(&self, t: usize) -> Vec<Complex<f64>> {
        assert!(t < self.frames);
        let stride = self.height * self.width;
        let slice = &self.phase[t * stride..(t + 1) * stride];
        slice.iter().map(|&y| self.slm_phasor(y)).collect()
    }
}

/// Modulo / boundary-carry reconstruction policy for phase-only CGH streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CghCarryMode {
    /// Zero carry bits (`G = empty`): projects `u_hat.rem_euclid(M)`. Exact on `2*pi`-calibrated
    /// SLMs (`alpha == 1.0`, `WavefieldCGH.calibrated_slm_phasor_zero_carry_exact`) without
    /// `[0, M - 1]` boundary clamping bias (`clamped_carry_vs_zero_carry_boundary_bias`).
    PhasorZeroCarry,
    /// Transmits sparse boundary carries `delta_k = k_est - u_hat.div_euclid(M)` (`QuotientCarry.lean`),
    /// eliminating `2*pi*alpha` wrap-flip diffraction halos on dispersive / wavelength-mismatched SLMs
    /// (`alpha != 1.0`, `WavefieldCGH.miscalibrated_slm_wrap_flip_phasor_fault`).
    CalibratedStrokeCarry,
    /// Ablation / weak-phase mode (`K = 0`): applies 3D spectral compression directly to raw wrapped
    /// commands `Y` without phase unwrapping.
    NoUnwrapRaw,
}

/// Encoder configuration for [`encode_cgh`] (all parameters serialized into the 52-byte `.sgcg` header).
#[derive(Clone, Copy, Debug)]
pub struct CghEncodeConfig {
    pub spectral_mode: SpectralMode,
    pub carry_mode: CghCarryMode,
    pub quant_step: f32,
}

/// Blind general-modulus 3D homogeneous-Neumann DCT-Poisson phase unwrapper for `CghHologram`.
///
/// Strict anti-oracle guarantee: accepts ONLY observed wrapped `cgh` (`Y` and `M`), supporting
/// arbitrary integer moduli `M in 2..=65536` (both power-of-two DACs and non-dyadic LUTs),
/// and centers the global integer wrap sheet `k_shift` around zero mean while preserving the
/// exact coset `u_est[i] == y[i] + M * k_est[i]`.
pub fn blind_unwrap_cgh_3d(cgh: &CghHologram) -> Result<BlindUnwrapResult, EncodeError> {
    cgh.validate()?;
    let modulus = cgh.modulus;
    let frames = cgh.frames;
    let height = cgh.height;
    let width = cgh.width;
    let total = cgh.len();
    let plane_stride = height * width;

    if total <= 1 {
        return Ok(BlindUnwrapResult {
            k_est: vec![0; total],
            u_est: cgh.phase.clone(),
        });
    }

    let mut rhs = vec![0.0_f64; total];

    if width > 1 {
        for t in 0..frames {
            for r in 0..height {
                let base = t * plane_stride + r * width;
                for c in 0..(width - 1) {
                    let dy = cgh.phase[base + c + 1] - cgh.phase[base + c];
                    let gx = wrap_principal_diff(dy, modulus) as f64;
                    rhs[base + c] -= gx;
                    rhs[base + c + 1] += gx;
                }
            }
        }
    }

    if height > 1 {
        for t in 0..frames {
            let base_t = t * plane_stride;
            for r in 0..(height - 1) {
                let row0 = base_t + r * width;
                let row1 = base_t + (r + 1) * width;
                for c in 0..width {
                    let dy = cgh.phase[row1 + c] - cgh.phase[row0 + c];
                    let gy = wrap_principal_diff(dy, modulus) as f64;
                    rhs[row0 + c] -= gy;
                    rhs[row1 + c] += gy;
                }
            }
        }
    }

    if frames > 1 {
        for t in 0..(frames - 1) {
            let base0 = t * plane_stride;
            let base1 = (t + 1) * plane_stride;
            for i in 0..plane_stride {
                let dy = cgh.phase[base1 + i] - cgh.phase[base0 + i];
                let gt = wrap_principal_diff(dy, modulus) as f64;
                rhs[base0 + i] -= gt;
                rhs[base1 + i] += gt;
            }
        }
    }

    dct3d_forward(&mut rhs, frames, height, width);

    let eig_t: Vec<f64> = (0..frames)
        .map(|k| {
            if frames <= 1 {
                0.0
            } else {
                2.0 - 2.0 * (PI * (k as f64) / (frames as f64)).cos()
            }
        })
        .collect();
    let eig_h: Vec<f64> = (0..height)
        .map(|k| {
            if height <= 1 {
                0.0
            } else {
                2.0 - 2.0 * (PI * (k as f64) / (height as f64)).cos()
            }
        })
        .collect();
    let eig_w: Vec<f64> = (0..width)
        .map(|k| {
            if width <= 1 {
                0.0
            } else {
                2.0 - 2.0 * (PI * (k as f64) / (width as f64)).cos()
            }
        })
        .collect();

    rhs[0] = 0.0;
    for t in 0..frames {
        let lt = eig_t[t];
        for r in 0..height {
            let lth = lt + eig_h[r];
            let base = t * plane_stride + r * width;
            for c in 0..width {
                let denom = lth + eig_w[c];
                if denom > 1.0e-12 {
                    rhs[base + c] /= denom;
                } else {
                    rhs[base + c] = 0.0;
                }
            }
        }
    }

    dct3d_inverse(&mut rhs, frames, height, width);

    let anchor_shift = (cgh.phase[0] as f64) - rhs[0];
    let mod64 = modulus as i64;
    let half_m = mod64 / 2;

    let mut k_raw = Vec::with_capacity(total);
    let mut u_sum = 0_i128;
    for i in 0..total {
        let u_cont = (rhs[i] + anchor_shift).round();
        let u_cont64 = if !u_cont.is_finite() {
            cgh.phase[i] as i64
        } else {
            u_cont.clamp((i32::MIN / 2) as f64, (i32::MAX / 2) as f64) as i64
        };
        let yi = cgh.phase[i] as i64;
        let diff = u_cont64 - yi;
        let k64 = (diff + half_m).div_euclid(mod64);
        let u64 = yi + mod64 * k64;
        u_sum += u64 as i128;
        k_raw.push(k64);
    }

    // Center global integer sheet `k_shift` so `u_est` is near zero-mean without altering `y + M * Z`.
    let mean_u = (u_sum as f64) / (total as f64);
    let k_shift = (mean_u / (modulus as f64)).round() as i64;

    let mut k_est = Vec::with_capacity(total);
    let mut u_est = Vec::with_capacity(total);
    for (i, &k0) in k_raw.iter().enumerate() {
        let k64 = k0 - k_shift;
        let u64 = (cgh.phase[i] as i64) + mod64 * k64;
        if k64 < (i32::MIN as i64)
            || k64 > (i32::MAX as i64)
            || u64 < (i32::MIN as i64)
            || u64 > (i32::MAX as i64)
        {
            return Err(EncodeError::InvalidConfig("CGH unwrapped sheet overflow"));
        }
        k_est.push(k64 as i32);
        u_est.push(u64 as i32);
    }

    Ok(BlindUnwrapResult { k_est, u_est })
}

/// Extracts sparse Euclidean carries `delta_k = k_est - u_hat.div_euclid(modulus)` for general `modulus >= 2`.
pub fn extract_sparse_carries_mod(
    k_est: &[i32],
    u_hat: &[i32],
    modulus: i32,
) -> Result<Vec<SparseCarryEntry>, EncodeError> {
    if k_est.len() != u_hat.len() || modulus < 2 {
        return Err(EncodeError::InvalidConfig("invalid modulus or length mismatch"));
    }
    let mod64 = modulus as i64;
    let peak = modulus - 1;
    let mut entries = Vec::new();
    for (idx, (&k, &uh)) in k_est.iter().zip(u_hat.iter()).enumerate() {
        let k_pred = (uh as i64).div_euclid(mod64);
        let dk64 = (k as i64) - k_pred;
        if dk64 < (i32::MIN as i64) || dk64 > (i32::MAX as i64) {
            return Err(EncodeError::InvalidConfig("CGH carry delta_k overflow"));
        }
        let dk = dk64 as i32;
        let _ = reconstruct_voxel_with_carry_checked(uh, dk, modulus, peak)
            .map_err(|_| EncodeError::InvalidConfig("CGH carry check overflow"))?;
        if dk != 0 {
            entries.push(SparseCarryEntry {
                index: idx as u32,
                delta_k: dk,
            });
        }
    }
    Ok(entries)
}

// ============================================================================
// Deterministic Decoder-Matched CGH Spectral Layer (`Dct3D` & `Tucker3D`)
// ============================================================================

fn orthonormalize_factor_rows(basis: &mut [f64], r: usize, len: usize) {
    for i in 0..r {
        for j in 0..i {
            let mut dot = 0.0_f64;
            for k in 0..len {
                dot += basis[i * len + k] * basis[j * len + k];
            }
            for k in 0..len {
                basis[i * len + k] -= dot * basis[j * len + k];
            }
        }
        let mut norm_sq = 0.0_f64;
        for k in 0..len {
            let v = basis[i * len + k];
            norm_sq += v * v;
        }
        if norm_sq > 1.0e-18 {
            let inv = 1.0 / norm_sq.sqrt();
            for k in 0..len {
                basis[i * len + k] *= inv;
            }
        } else {
            basis[i * len..(i + 1) * len].fill(0.0);
        }
    }
}

fn reconstruct_cgh_tucker(
    u_mean: i32,
    dqt: &[f64],
    dqh: &[f64],
    dqw: &[f64],
    dq_core: &[f64],
    frames: usize,
    height: usize,
    width: usize,
    rt: usize,
    rh: usize,
    rw: usize,
) -> Vec<i32> {
    let mut exp_t = vec![0.0_f64; frames * rh * rw];
    for t in 0..frames {
        for ut in 0..rt {
            let wt = dqt[ut * frames + t];
            for uh in 0..rh {
                for uw in 0..rw {
                    exp_t[(t * rh + uh) * rw + uw] += wt * dq_core[(ut * rh + uh) * rw + uw];
                }
            }
        }
    }
    let mut exp_th = vec![0.0_f64; frames * height * rw];
    for t in 0..frames {
        for r in 0..height {
            for uh in 0..rh {
                let wh = dqh[uh * height + r];
                for uw in 0..rw {
                    exp_th[(t * height + r) * rw + uw] += wh * exp_t[(t * rh + uh) * rw + uw];
                }
            }
        }
    }
    let mut out = vec![0_i32; frames * height * width];
    let plane_stride = height * width;
    let mean_f = u_mean as f64;
    for t in 0..frames {
        for r in 0..height {
            let base_out = t * plane_stride + r * width;
            let base_in = (t * height + r) * rw;
            for c in 0..width {
                let mut s = mean_f;
                for uw in 0..rw {
                    s += exp_th[base_in + uw] * dqw[uw * width + c];
                }
                out[base_out + c] = safe_round_i32(s);
            }
        }
    }
    out
}

fn encode_cgh_spectral_layer(
    unwrapped: &[i32],
    frames: usize,
    height: usize,
    width: usize,
    mode: SpectralMode,
    quant_step: f32,
) -> Result<(Vec<u8>, Vec<i32>, bool), EncodeError> {
    if !quant_step.is_finite() || quant_step <= 0.0 || quant_step > 1.0e7 {
        return Err(EncodeError::InvalidConfig(
            "quant_step must be finite and in (0, 1e7]",
        ));
    }
    let qstep = quant_step as f64;
    match mode {
        SpectralMode::Dct3D { kt, kh, kw } => {
            let kt = kt as usize;
            let kh = kh as usize;
            let kw = kw as usize;
            if kt == 0 || kt > frames || kh == 0 || kh > height || kw == 0 || kw > width {
                return Err(EncodeError::InvalidConfig(
                    "Dct3D retained dimensions out of bounds",
                ));
            }
            let mut coeff: Vec<f64> = unwrapped.iter().map(|&v| v as f64).collect();
            dct3d_forward(&mut coeff, frames, height, width);

            let retained = kt * kh * kw;
            let mut q_vals = Vec::with_capacity(retained);
            let mut recon = vec![0.0_f64; frames * height * width];
            let plane_stride = height * width;

            for t in 0..kt {
                for r in 0..kh {
                    for c in 0..kw {
                        let idx = t * plane_stride + r * width + c;
                        let q = safe_round_i32(coeff[idx] / qstep);
                        q_vals.push(q);
                        recon[idx] = (q as f64) * qstep;
                    }
                }
            }

            let fits_i16 = q_vals
                .iter()
                .all(|&v| v >= (i16::MIN as i32) && v <= (i16::MAX as i32));
            let mut raw_bytes = Vec::with_capacity(retained * if fits_i16 { 2 } else { 4 });
            if fits_i16 {
                for &q in &q_vals {
                    raw_bytes.extend_from_slice(&(q as i16).to_le_bytes());
                }
            } else {
                for &q in &q_vals {
                    raw_bytes.extend_from_slice(&q.to_le_bytes());
                }
            }

            dct3d_inverse(&mut recon, frames, height, width);
            let u_hat = recon.into_iter().map(safe_round_i32).collect();
            Ok((raw_bytes, u_hat, fits_i16))
        }
        SpectralMode::Tucker3D { rt, rh, rw } => {
            let rt = rt as usize;
            let rh = rh as usize;
            let rw = rw as usize;
            validate_tucker_complexity(frames, height, width, rt, rh, rw).map_err(|_| {
                EncodeError::InvalidConfig("Tucker3D dimensions or complexity exceed caps")
            })?;

            let total = frames * height * width;
            let sum_u: i128 = unwrapped.iter().map(|&v| v as i128).sum();
            let u_mean = safe_round_i32((sum_u as f64) / (total as f64));
            let mean_f = u_mean as f64;
            let vol: Vec<f64> = unwrapped.iter().map(|&v| (v as f64) - mean_f).collect();
            let plane_stride = height * width;

            // Mode-1 Gram matrix (frames x frames)
            let mut gram_t = vec![0.0_f64; frames * frames];
            for t1 in 0..frames {
                for t2 in t1..frames {
                    let mut sum = 0.0;
                    let s1 = &vol[t1 * plane_stride..(t1 + 1) * plane_stride];
                    let s2 = &vol[t2 * plane_stride..(t2 + 1) * plane_stride];
                    for i in 0..plane_stride {
                        sum += s1[i] * s2[i];
                    }
                    gram_t[t1 * frames + t2] = sum;
                    gram_t[t2 * frames + t1] = sum;
                }
            }
            let basis_t = symmetric_top_eigenvectors(&gram_t, frames, rt);

            // Mode-2 Gram matrix (height x height)
            let mut gram_h = vec![0.0_f64; height * height];
            for t in 0..frames {
                let base_t = t * plane_stride;
                for r1 in 0..height {
                    let row1 = &vol[base_t + r1 * width..base_t + (r1 + 1) * width];
                    for r2 in r1..height {
                        let row2 = &vol[base_t + r2 * width..base_t + (r2 + 1) * width];
                        let mut sum = 0.0;
                        for c in 0..width {
                            sum += row1[c] * row2[c];
                        }
                        gram_h[r1 * height + r2] += sum;
                    }
                }
            }
            for r1 in 0..height {
                for r2 in (r1 + 1)..height {
                    gram_h[r2 * height + r1] = gram_h[r1 * height + r2];
                }
            }
            let basis_h = symmetric_top_eigenvectors(&gram_h, height, rh);

            // Mode-3 Gram matrix (width x width)
            let mut gram_w = vec![0.0_f64; width * width];
            for row in vol.chunks_exact(width) {
                for c1 in 0..width {
                    let v1 = row[c1];
                    for c2 in c1..width {
                        gram_w[c1 * width + c2] += v1 * row[c2];
                    }
                }
            }
            for c1 in 0..width {
                for c2 in (c1 + 1)..width {
                    gram_w[c2 * width + c1] = gram_w[c1 * width + c2];
                }
            }
            let basis_w = symmetric_top_eigenvectors(&gram_w, width, rw);

            // Quantize factor matrices to 15-bit i16 AND re-orthonormalize identically to decoder!
            let quantize_and_orthonormalize =
                |b: &[f64], r_cnt: usize, dim: usize| -> (Vec<i16>, Vec<f64>) {
                    let mut qvec = Vec::with_capacity(b.len());
                    let mut dqvec = Vec::with_capacity(b.len());
                    for &x in b {
                        let q = safe_round_i32(x * CGH_TUCKER_FACTOR_SCALE)
                            .clamp(i16::MIN as i32, i16::MAX as i32)
                            as i16;
                        qvec.push(q);
                        dqvec.push((q as f64) / CGH_TUCKER_FACTOR_SCALE);
                    }
                    orthonormalize_factor_rows(&mut dqvec, r_cnt, dim);
                    (qvec, dqvec)
                };
            let (qt, dqt) = quantize_and_orthonormalize(&basis_t, rt, frames);
            let (qh, dqh) = quantize_and_orthonormalize(&basis_h, rh, height);
            let (qw, dqw) = quantize_and_orthonormalize(&basis_w, rw, width);

            // Project centered volume strictly onto the decoder-matched orthonormal `dqw, dqh, dqt`!
            let mut tmp_thw = vec![0.0_f64; frames * height * rw];
            for t in 0..frames {
                for r in 0..height {
                    let row =
                        &vol[t * plane_stride + r * width..t * plane_stride + (r + 1) * width];
                    for uw in 0..rw {
                        let bw = &dqw[uw * width..(uw + 1) * width];
                        let mut s = 0.0;
                        for c in 0..width {
                            s += row[c] * bw[c];
                        }
                        tmp_thw[(t * height + r) * rw + uw] = s;
                    }
                }
            }
            let mut tmp_trw = vec![0.0_f64; frames * rh * rw];
            for t in 0..frames {
                for uh in 0..rh {
                    let bh = &dqh[uh * height..(uh + 1) * height];
                    for uw in 0..rw {
                        let mut s = 0.0;
                        for r in 0..height {
                            s += tmp_thw[(t * height + r) * rw + uw] * bh[r];
                        }
                        tmp_trw[(t * rh + uh) * rw + uw] = s;
                    }
                }
            }
            let core_len = rt * rh * rw;
            let mut q_core = vec![0_i32; core_len];
            let mut dq_core = vec![0.0_f64; core_len];
            for ut in 0..rt {
                let bt = &dqt[ut * frames..(ut + 1) * frames];
                for uh in 0..rh {
                    for uw in 0..rw {
                        let mut s = 0.0;
                        for t in 0..frames {
                            s += tmp_trw[(t * rh + uh) * rw + uw] * bt[t];
                        }
                        let q = safe_round_i32(s / qstep);
                        let idx = (ut * rh + uh) * rw + uw;
                        q_core[idx] = q;
                        dq_core[idx] = (q as f64) * qstep;
                    }
                }
            }

            let total_bytes = 4 + (qt.len() + qh.len() + qw.len()) * 2 + q_core.len() * 4;
            let mut raw_bytes = Vec::with_capacity(total_bytes);
            raw_bytes.extend_from_slice(&u_mean.to_le_bytes());
            for &v in qt.iter().chain(qh.iter()).chain(qw.iter()) {
                raw_bytes.extend_from_slice(&v.to_le_bytes());
            }
            for &c in &q_core {
                raw_bytes.extend_from_slice(&c.to_le_bytes());
            }

            let u_hat = reconstruct_cgh_tucker(
                u_mean, &dqt, &dqh, &dqw, &dq_core, frames, height, width, rt, rh, rw,
            );
            Ok((raw_bytes, u_hat, false))
        }
    }
}

fn decode_cgh_spectral_layer(
    raw_bytes: &[u8],
    frames: usize,
    height: usize,
    width: usize,
    mode: SpectralMode,
    dct_i16: bool,
    quant_step: f32,
) -> Result<Vec<i32>, DecodeError> {
    let qstep = quant_step as f64;
    match mode {
        SpectralMode::Dct3D { kt, kh, kw } => {
            let kt = kt as usize;
            let kh = kh as usize;
            let kw = kw as usize;
            let retained = kt
                .checked_mul(kh)
                .and_then(|v| v.checked_mul(kw))
                .ok_or(DecodeError::InvalidSpectralParams)?;
            let bpe = if dct_i16 { 2_usize } else { 4_usize };
            let expected = retained
                .checked_mul(bpe)
                .ok_or(DecodeError::InvalidSpectralParams)?;
            if raw_bytes.len() != expected {
                return Err(DecodeError::SectionLengthMismatch);
            }

            let mut recon = vec![0.0_f64; frames * height * width];
            let plane_stride = height * width;
            let mut idx_seq = 0_usize;
            for t in 0..kt {
                for r in 0..kh {
                    for c in 0..kw {
                        let q = if dct_i16 {
                            let off = 2 * idx_seq;
                            i16::from_le_bytes([raw_bytes[off], raw_bytes[off + 1]]) as i32
                        } else {
                            let off = 4 * idx_seq;
                            i32::from_le_bytes([
                                raw_bytes[off],
                                raw_bytes[off + 1],
                                raw_bytes[off + 2],
                                raw_bytes[off + 3],
                            ])
                        };
                        idx_seq += 1;
                        recon[t * plane_stride + r * width + c] = (q as f64) * qstep;
                    }
                }
            }
            dct3d_inverse(&mut recon, frames, height, width);
            Ok(recon.into_iter().map(safe_round_i32).collect())
        }
        SpectralMode::Tucker3D { rt, rh, rw } => {
            let rt = rt as usize;
            let rh = rh as usize;
            let rw = rw as usize;
            validate_tucker_complexity(frames, height, width, rt, rh, rw)?;
            let len_t = rt.checked_mul(frames).ok_or(DecodeError::InvalidSpectralParams)?;
            let len_h = rh.checked_mul(height).ok_or(DecodeError::InvalidSpectralParams)?;
            let len_w = rw.checked_mul(width).ok_or(DecodeError::InvalidSpectralParams)?;
            let core_len = rt
                .checked_mul(rh)
                .and_then(|v| v.checked_mul(rw))
                .ok_or(DecodeError::InvalidSpectralParams)?;
            let factor_elems = len_t
                .checked_add(len_h)
                .and_then(|v| v.checked_add(len_w))
                .ok_or(DecodeError::InvalidSpectralParams)?;
            let factor_bytes = factor_elems
                .checked_mul(2)
                .ok_or(DecodeError::InvalidSpectralParams)?;
            let core_bytes = core_len
                .checked_mul(4)
                .ok_or(DecodeError::InvalidSpectralParams)?;
            let expected = 4_usize
                .checked_add(factor_bytes)
                .and_then(|v| v.checked_add(core_bytes))
                .ok_or(DecodeError::InvalidSpectralParams)?;
            if raw_bytes.len() != expected {
                return Err(DecodeError::SectionLengthMismatch);
            }

            let u_mean = i32::from_le_bytes([raw_bytes[0], raw_bytes[1], raw_bytes[2], raw_bytes[3]]);
            let factor_byte_end = 4 + factor_elems * 2;
            let mut f_iter = raw_bytes[4..factor_byte_end].chunks_exact(2);
            let mut read_factor = |count: usize, r_cnt: usize, dim: usize| -> Result<Vec<f64>, DecodeError> {
                let mut out = Vec::with_capacity(count);
                for _ in 0..count {
                    let ch = f_iter.next().ok_or(DecodeError::TruncatedInput)?;
                    let q = i16::from_le_bytes([ch[0], ch[1]]);
                    out.push((q as f64) / CGH_TUCKER_FACTOR_SCALE);
                }
                orthonormalize_factor_rows(&mut out, r_cnt, dim);
                Ok(out)
            };
            let dqt = read_factor(len_t, rt, frames)?;
            let dqh = read_factor(len_h, rh, height)?;
            let dqw = read_factor(len_w, rw, width)?;

            let mut dq_core = Vec::with_capacity(core_len);
            for ch in raw_bytes[factor_byte_end..].chunks_exact(4) {
                let q = i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                dq_core.push((q as f64) * qstep);
            }

            Ok(reconstruct_cgh_tucker(
                u_mean, &dqt, &dqh, &dqw, &dq_core, frames, height, width, rt, rh, rw,
            ))
        }
    }
}

fn zstd_compress_cgh(raw: &[u8]) -> Result<Vec<u8>, EncodeError> {
    zstd::stream::encode_all(raw, SHARED_ZSTD_LEVEL).map_err(|_| EncodeError::CompressionFailed)
}

fn zstd_decompress_bounded_cgh(
    compressed: &[u8],
    max_expected: usize,
) -> Result<Vec<u8>, DecodeError> {
    if max_expected > MAX_DECOMPRESSED_BYTES {
        return Err(DecodeError::SectionLengthMismatch);
    }
    let decoder = zstd::stream::read::Decoder::new(compressed)
        .map_err(|_| DecodeError::DecompressionFailed)?;
    let limit = (max_expected as u64) + 1;
    let mut out = Vec::with_capacity(max_expected.min(65_536));
    decoder
        .take(limit)
        .read_to_end(&mut out)
        .map_err(|_| DecodeError::DecompressionFailed)?;
    if out.len() > max_expected {
        return Err(DecodeError::SectionLengthMismatch);
    }
    Ok(out)
}

fn write_uvarint(mut val: u32, buf: &mut Vec<u8>) {
    while val >= 0x80 {
        buf.push(((val as u8) & 0x7F) | 0x80);
        val >>= 7;
    }
    buf.push(val as u8);
}

fn read_uvarint(bytes: &[u8], pos: &mut usize) -> Result<u32, DecodeError> {
    let mut result = 0_u32;
    let mut shift = 0_u32;
    for step in 0..5_usize {
        let &b = bytes.get(*pos).ok_or(DecodeError::TruncatedInput)?;
        *pos += 1;
        if step > 0 && b == 0 {
            return Err(DecodeError::CarryArithmeticOverflow);
        }
        let low = (b & 0x7F) as u32;
        if shift == 28 && low > 0x0F {
            return Err(DecodeError::CarryArithmeticOverflow);
        }
        result |= low << shift;
        if (b & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
    Err(DecodeError::CarryArithmeticOverflow)
}

#[inline]
fn zigzag_encode(v: i32) -> u32 {
    ((v as u32) << 1) ^ ((v >> 31) as u32)
}

#[inline]
fn zigzag_decode(u: u32) -> i32 {
    ((u >> 1) as i32) ^ (-((u & 1) as i32))
}

fn serialize_cgh_carries(entries: &[SparseCarryEntry]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(4 + entries.len() * 3);
    raw.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    let mut prev_next = 0_u32;
    for entry in entries {
        let gap = entry.index - prev_next;
        write_uvarint(gap, &mut raw);
        write_uvarint(zigzag_encode(entry.delta_k), &mut raw);
        prev_next = entry.index + 1;
    }
    raw
}

fn deserialize_cgh_carries(
    raw: &[u8],
    total_voxels: usize,
) -> Result<Vec<SparseCarryEntry>, DecodeError> {
    if raw.len() < 4 {
        return Err(DecodeError::TruncatedInput);
    }
    let count = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    if count > total_voxels {
        return Err(DecodeError::CarryCountExceeded);
    }
    let mut pos = 4_usize;
    let mut entries = Vec::with_capacity(count.min(65_536));
    let mut next_allowed = 0_u32;
    for _ in 0..count {
        let gap = read_uvarint(raw, &mut pos)?;
        let idx = next_allowed
            .checked_add(gap)
            .ok_or(DecodeError::CarryIndexOutOfBounds)?;
        if (idx as usize) >= total_voxels {
            return Err(DecodeError::CarryIndexOutOfBounds);
        }
        let zz = read_uvarint(raw, &mut pos)?;
        let delta_k = zigzag_decode(zz);
        if delta_k == 0 {
            return Err(DecodeError::CarryArithmeticOverflow);
        }
        entries.push(SparseCarryEntry {
            index: idx,
            delta_k,
        });
        next_allowed = idx
            .checked_add(1)
            .ok_or(DecodeError::CarryIndexOutOfBounds)?;
    }
    if pos != raw.len() {
        return Err(DecodeError::TrailingBytes);
    }
    Ok(entries)
}

/// Encodes a 3D phase-only Computer-Generated Hologram (`CghHologram`) into a self-contained
/// `.sgcg` v1 packet (52-byte header + compressed spectral stream `Z` + optional carry stream `G`).
///
/// Strict anti-oracle guarantee: accepts ONLY observed `cgh` and `config`.
pub fn encode_cgh(cgh: &CghHologram, config: &CghEncodeConfig) -> Result<Vec<u8>, EncodeError> {
    cgh.validate()?;

    let (opt_k_est, target_u) = match config.carry_mode {
        CghCarryMode::PhasorZeroCarry | CghCarryMode::CalibratedStrokeCarry => {
            let unw = blind_unwrap_cgh_3d(cgh)?;
            (Some(unw.k_est), unw.u_est)
        }
        CghCarryMode::NoUnwrapRaw => (None, cgh.phase.clone()),
    };

    let (spec_raw, u_hat, dct_i16) = encode_cgh_spectral_layer(
        &target_u,
        cgh.frames,
        cgh.height,
        cgh.width,
        config.spectral_mode,
        config.quant_step,
    )?;
    let z_compressed = zstd_compress_cgh(&spec_raw)?;

    let (carry_flag, g_compressed) = match config.carry_mode {
        CghCarryMode::PhasorZeroCarry => (CGH_CARRY_PHASOR_ZERO, Vec::new()),
        CghCarryMode::NoUnwrapRaw => (CGH_CARRY_NO_UNWRAP_RAW, Vec::new()),
        CghCarryMode::CalibratedStrokeCarry => {
            let k_vec = opt_k_est.as_ref().unwrap();
            let entries = extract_sparse_carries_mod(k_vec, &u_hat, cgh.modulus)?;
            if entries.is_empty() {
                (CGH_CARRY_CALIBRATED_STROKE, Vec::new())
            } else {
                let raw = serialize_cgh_carries(&entries);
                (CGH_CARRY_CALIBRATED_STROKE, zstd_compress_cgh(&raw)?)
            }
        }
    };

    let (spec_flag, p0, p1, p2) = match config.spectral_mode {
        SpectralMode::Dct3D { kt, kh, kw } => (
            if dct_i16 { FLAG_CGH_DCT_I16 } else { 0_u8 },
            kt,
            kh,
            kw,
        ),
        SpectralMode::Tucker3D { rt, rh, rw } => (FLAG_CGH_TUCKER, rt, rh, rw),
    };
    let flags = carry_flag | spec_flag;

    let mut out = Vec::with_capacity(CGH_HEADER_LEN + z_compressed.len() + g_compressed.len());
    out.extend_from_slice(&CGH_MAGIC); // 0..4
    out.push(CGH_WIRE_VERSION); // 4
    out.push(flags); // 5
    out.extend_from_slice(&0_u16.to_le_bytes()); // 6..8 reserved
    out.extend_from_slice(&(cgh.frames as u32).to_le_bytes()); // 8..12
    out.extend_from_slice(&(cgh.height as u32).to_le_bytes()); // 12..16
    out.extend_from_slice(&(cgh.width as u32).to_le_bytes()); // 16..20
    out.extend_from_slice(&cgh.modulus.to_le_bytes()); // 20..24
    out.extend_from_slice(&cgh.slm_stroke_2pi_ratio.to_le_bytes()); // 24..28
    out.extend_from_slice(&p0.to_le_bytes()); // 28..30
    out.extend_from_slice(&p1.to_le_bytes()); // 30..32
    out.extend_from_slice(&p2.to_le_bytes()); // 32..34
    out.extend_from_slice(&0_u16.to_le_bytes()); // 34..36 reserved2
    out.extend_from_slice(&config.quant_step.to_le_bytes()); // 36..40
    out.extend_from_slice(&(z_compressed.len() as u32).to_le_bytes()); // 40..44
    out.extend_from_slice(&(g_compressed.len() as u32).to_le_bytes()); // 44..48
    debug_assert_eq!(out.len(), 48);

    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&out);
    hasher.update(&z_compressed);
    hasher.update(&g_compressed);
    let crc = hasher.finalize();
    out.extend_from_slice(&crc.to_le_bytes()); // 48..52
    debug_assert_eq!(out.len(), CGH_HEADER_LEN);

    out.extend_from_slice(&z_compressed);
    out.extend_from_slice(&g_compressed);
    Ok(out)
}

/// Hardened isolated decoder for `.sgcg` v1 packets: reconstructs `CghHologram` strictly from
/// `&[u8]` with zero external state, bounded `zstd` decompression, pre-allocation complexity
/// validation, and CRC32 integrity verification.
pub fn decode_cgh(bytes: &[u8]) -> Result<CghHologram, DecodeError> {
    let hdr = bytes
        .get(0..CGH_HEADER_LEN)
        .ok_or(DecodeError::TruncatedInput)?;
    if hdr[0..4] != CGH_MAGIC {
        return Err(DecodeError::BadMagic);
    }
    let ver = hdr[4];
    if ver != CGH_WIRE_VERSION {
        return Err(DecodeError::UnsupportedVersion(ver));
    }
    let flags = hdr[5];
    if (flags & !ALLOWED_CGH_FLAGS_MASK) != 0 {
        return Err(DecodeError::InvalidFlags(flags));
    }
    let is_tucker = (flags & FLAG_CGH_TUCKER) != 0;
    let dct_i16 = (flags & FLAG_CGH_DCT_I16) != 0;
    if is_tucker && dct_i16 {
        return Err(DecodeError::InvalidFlags(flags));
    }
    let carry_bits = flags & CGH_CARRY_MASK;
    if carry_bits > CGH_CARRY_NO_UNWRAP_RAW {
        return Err(DecodeError::InvalidFlags(flags));
    }
    let res1 = u16::from_le_bytes([hdr[6], hdr[7]]);
    if res1 != 0 {
        return Err(DecodeError::InvalidFlags(flags));
    }

    let frames = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    let height = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    let width = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
    if frames == 0
        || frames > MAX_FRAMES
        || height == 0
        || height > MAX_DIM
        || width == 0
        || width > MAX_DIM
    {
        return Err(DecodeError::InvalidDimensions);
    }
    let total_voxels = frames
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .ok_or(DecodeError::InvalidDimensions)?;
    if total_voxels > MAX_VOXELS {
        return Err(DecodeError::InvalidDimensions);
    }

    let modulus = i32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
    if modulus < 2 || modulus > MAX_CGH_MODULUS {
        return Err(DecodeError::InvalidDimensions);
    }
    let slm_stroke_2pi_ratio = f32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);
    if !slm_stroke_2pi_ratio.is_finite()
        || slm_stroke_2pi_ratio <= 0.0
        || slm_stroke_2pi_ratio > 10.0
    {
        return Err(DecodeError::NonFiniteQuantStep);
    }

    let p0 = u16::from_le_bytes([hdr[28], hdr[29]]);
    let p1 = u16::from_le_bytes([hdr[30], hdr[31]]);
    let p2 = u16::from_le_bytes([hdr[32], hdr[33]]);
    let res2 = u16::from_le_bytes([hdr[34], hdr[35]]);
    if res2 != 0 {
        return Err(DecodeError::InvalidFlags(flags));
    }

    let quant_step = f32::from_le_bytes([hdr[36], hdr[37], hdr[38], hdr[39]]);
    if !quant_step.is_finite() || quant_step <= 0.0 || quant_step > 1.0e7 {
        return Err(DecodeError::NonFiniteQuantStep);
    }

    let z_len = u32::from_le_bytes([hdr[40], hdr[41], hdr[42], hdr[43]]) as usize;
    let g_len = u32::from_le_bytes([hdr[44], hdr[45], hdr[46], hdr[47]]) as usize;
    let expected_crc = u32::from_le_bytes([hdr[48], hdr[49], hdr[50], hdr[51]]);

    if carry_bits != CGH_CARRY_CALIBRATED_STROKE && g_len != 0 {
        return Err(DecodeError::SectionLengthMismatch);
    }

    let z_end = CGH_HEADER_LEN
        .checked_add(z_len)
        .ok_or(DecodeError::SectionLengthMismatch)?;
    let g_end = z_end
        .checked_add(g_len)
        .ok_or(DecodeError::SectionLengthMismatch)?;
    if g_end < bytes.len() {
        return Err(DecodeError::TrailingBytes);
    }
    if g_end > bytes.len() {
        return Err(DecodeError::TruncatedInput);
    }

    let z_slice = &bytes[CGH_HEADER_LEN..z_end];
    let g_slice = &bytes[z_end..g_end];

    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&hdr[0..48]);
    hasher.update(z_slice);
    hasher.update(g_slice);
    if hasher.finalize() != expected_crc {
        return Err(DecodeError::ChecksumMismatch);
    }

    let spectral_mode = if is_tucker {
        SpectralMode::Tucker3D {
            rt: p0,
            rh: p1,
            rw: p2,
        }
    } else {
        SpectralMode::Dct3D {
            kt: p0,
            kh: p1,
            kw: p2,
        }
    };

    // Pre-validate exact raw spectral byte count & Tucker MAC budget BEFORE `zstd` decompression
    let expected_z_raw = match spectral_mode {
        SpectralMode::Dct3D { kt, kh, kw } => {
            let kt = kt as usize;
            let kh = kh as usize;
            let kw = kw as usize;
            if kt == 0 || kt > frames || kh == 0 || kh > height || kw == 0 || kw > width {
                return Err(DecodeError::InvalidSpectralParams);
            }
            let bpe = if dct_i16 { 2_usize } else { 4_usize };
            kt.checked_mul(kh)
                .and_then(|v| v.checked_mul(kw))
                .and_then(|v| v.checked_mul(bpe))
                .ok_or(DecodeError::InvalidSpectralParams)?
        }
        SpectralMode::Tucker3D { rt, rh, rw } => {
            let rt = rt as usize;
            let rh = rh as usize;
            let rw = rw as usize;
            validate_tucker_complexity(frames, height, width, rt, rh, rw)?;
            let factors = rt
                .checked_mul(frames)
                .and_then(|a| a.checked_add(rh.checked_mul(height)?))
                .and_then(|a| a.checked_add(rw.checked_mul(width)?))
                .and_then(|a| a.checked_mul(2))
                .ok_or(DecodeError::InvalidSpectralParams)?;
            let core = rt
                .checked_mul(rh)
                .and_then(|a| a.checked_mul(rw))
                .and_then(|a| a.checked_mul(4))
                .ok_or(DecodeError::InvalidSpectralParams)?;
            4_usize
                .checked_add(factors)
                .and_then(|v| v.checked_add(core))
                .ok_or(DecodeError::InvalidSpectralParams)?
        }
    };

    let z_raw = zstd_decompress_bounded_cgh(z_slice, expected_z_raw)?;
    if z_raw.len() != expected_z_raw {
        return Err(DecodeError::SectionLengthMismatch);
    }

    let u_hat = decode_cgh_spectral_layer(
        &z_raw,
        frames,
        height,
        width,
        spectral_mode,
        dct_i16,
        quant_step,
    )?;
    let peak = modulus - 1;
    let mod64 = modulus as i64;

    let phase = match carry_bits {
        CGH_CARRY_PHASOR_ZERO => u_hat
            .into_iter()
            .map(|uh| ((uh as i64).rem_euclid(mod64)) as i32)
            .collect(),
        CGH_CARRY_NO_UNWRAP_RAW => u_hat.into_iter().map(|uh| uh.clamp(0, peak)).collect(),
        CGH_CARRY_CALIBRATED_STROKE => {
            let carries = if g_len == 0 {
                Vec::new()
            } else {
                let max_g_raw = total_voxels
                    .saturating_mul(10)
                    .saturating_add(4)
                    .min(MAX_DECOMPRESSED_BYTES);
                let g_raw = zstd_decompress_bounded_cgh(g_slice, max_g_raw)?;
                deserialize_cgh_carries(&g_raw, total_voxels)?
            };

            let mut out = Vec::with_capacity(total_voxels);
            let mut c_iter = carries.iter().peekable();
            for (idx, &uh) in u_hat.iter().enumerate() {
                let dk = if let Some(entry) = c_iter.peek() {
                    if entry.index as usize == idx {
                        let v = entry.delta_k;
                        c_iter.next();
                        v
                    } else {
                        0
                    }
                } else {
                    0
                };
                out.push(reconstruct_voxel_with_carry_checked(uh, dk, modulus, peak)?);
            }
            out
        }
        _ => unreachable!(),
    };

    Ok(CghHologram {
        frames,
        height,
        width,
        modulus,
        slm_stroke_2pi_ratio,
        phase,
    })
}

// ============================================================================
// Exact 2D FFT Angular Spectrum Method (ASM) Optical Wavefield Propagation
// ============================================================================

fn fft2d_in_place(
    field: &mut [Complex<f64>],
    height: usize,
    width: usize,
    inverse: bool,
    planner: &mut FftPlanner<f64>,
) {
    assert_eq!(field.len(), height * width);
    let fft_w = if !inverse {
        planner.plan_fft_forward(width)
    } else {
        planner.plan_fft_inverse(width)
    };
    for row in field.chunks_exact_mut(width) {
        fft_w.process(row);
    }

    let fft_h = if !inverse {
        planner.plan_fft_forward(height)
    } else {
        planner.plan_fft_inverse(height)
    };
    let mut col = vec![Complex::new(0.0, 0.0); height];
    for c in 0..width {
        for r in 0..height {
            col[r] = field[r * width + c];
        }
        fft_h.process(&mut col);
        for r in 0..height {
            field[r * width + c] = col[r];
        }
    }

    if inverse {
        let scale = 1.0 / ((height * width) as f64);
        for v in field.iter_mut() {
            *v *= scale;
        }
    }
}

/// Propagates a 2D complex optical wavefield `slm_field` (`height x width`, pixel pitch
/// `pixel_pitch_m`, optical wavelength `wavelength_m`) by axial distance `z_dist_m` in free space
/// using the exact 2D FFT **Angular Spectrum Method (ASM)** Helmholtz transfer function:
/// `H_z(f_x, f_y) = exp(i * 2*pi * z * sqrt(1/lambda^2 - f_x^2 - f_y^2))` for propagating modes,
/// and exponential evanescent decay `exp(-2*pi * |z| * sqrt(f_x^2 + f_y^2 - 1/lambda^2))` beyond cutoff.
pub fn propagate_asm_2d(
    slm_field: &[Complex<f64>],
    height: usize,
    width: usize,
    pixel_pitch_m: f64,
    wavelength_m: f64,
    z_dist_m: f64,
) -> Vec<Complex<f64>> {
    assert_eq!(slm_field.len(), height * width);
    assert!(pixel_pitch_m > 0.0 && wavelength_m > 0.0);
    let mut spectrum = slm_field.to_vec();
    let mut planner = FftPlanner::<f64>::new();
    fft2d_in_place(&mut spectrum, height, width, false, &mut planner);

    let inv_lambda_sq = 1.0 / (wavelength_m * wavelength_m);
    let df_x = 1.0 / ((width as f64) * pixel_pitch_m);
    let df_y = 1.0 / ((height as f64) * pixel_pitch_m);

    for r in 0..height {
        let ky = if 2 * r < height {
            r as isize
        } else {
            (r as isize) - (height as isize)
        };
        let fy = (ky as f64) * df_y;
        let fy_sq = fy * fy;
        for c in 0..width {
            let kx = if 2 * c < width {
                c as isize
            } else {
                (c as isize) - (width as isize)
            };
            let fx = (kx as f64) * df_x;
            let f_sq = fx * fx + fy_sq;
            let diff = inv_lambda_sq - f_sq;
            let transfer = if diff >= 0.0 {
                let phase = 2.0 * PI * z_dist_m * diff.sqrt();
                Complex::new(phase.cos(), phase.sin())
            } else {
                let decay = (-2.0 * PI * z_dist_m.abs() * (-diff).sqrt()).exp();
                Complex::new(decay, 0.0)
            };
            spectrum[r * width + c] *= transfer;
        }
    }

    fft2d_in_place(&mut spectrum, height, width, true, &mut planner);
    spectrum
}

/// Comprehensive physical wavefield and command-domain fidelity metrics for phase-only CGHs.
#[derive(Clone, Copy, Debug)]
pub struct CghWavefieldMetrics {
    /// SLM complex phasor PSNR `10 * log10(1.0 / MSE(|psi(y) - psi(y_hat)|^2))` in dB (`inf` if exact).
    pub phasor_psnr_db: f64,
    /// ASM-propagated focal-plane intensity PSNR `10 * log10(I_max^2 / MSE(|I_z - I_z_hat|^2))` in dB.
    pub focal_intensity_psnr_db: f64,
    /// Frame-averaged coherent wavefront correlation Strehl ratio `|<U_z, U_z_hat>|^2 / (||U_z||^2 ||U_z_hat||^2)` in `[0, 1]`.
    pub coherent_strehl: f64,
    /// Raw integer SLM command array PSNR relative to `peak = modulus - 1` in dB.
    pub raw_array_psnr_db: f64,
}

/// Evaluates SLM complex phasor PSNR, 2D-ASM propagated focal intensity PSNR, coherent Strehl ratio,
/// and raw integer command array PSNR between `reference` and `decoded`.
pub fn evaluate_cgh_metrics(
    reference: &CghHologram,
    decoded: &CghHologram,
    pixel_pitch_m: f64,
    wavelength_m: f64,
    focal_z_m: f64,
) -> CghWavefieldMetrics {
    assert_eq!(reference.frames, decoded.frames);
    assert_eq!(reference.height, decoded.height);
    assert_eq!(reference.width, decoded.width);
    assert_eq!(reference.modulus, decoded.modulus);

    let total = reference.len();
    let mut phasor_sse = 0.0_f64;
    let mut focal_int_sse = 0.0_f64;
    let mut max_ref_intensity = 0.0_f64;
    let mut strehl_sum = 0.0_f64;

    for t in 0..reference.frames {
        let slm_ref = reference.frame_complex_field(t);
        let slm_dec = decoded.frame_complex_field(t);
        for (&pr, &pd) in slm_ref.iter().zip(slm_dec.iter()) {
            phasor_sse += (pr - pd).norm_sqr();
        }

        let prop_ref = propagate_asm_2d(
            &slm_ref,
            reference.height,
            reference.width,
            pixel_pitch_m,
            wavelength_m,
            focal_z_m,
        );
        let prop_dec = propagate_asm_2d(
            &slm_dec,
            decoded.height,
            decoded.width,
            pixel_pitch_m,
            wavelength_m,
            focal_z_m,
        );

        let mut inner = Complex::new(0.0, 0.0);
        let mut norm_ref = 0.0_f64;
        let mut norm_dec = 0.0_f64;

        for (&ur, &ud) in prop_ref.iter().zip(prop_dec.iter()) {
            let ir = ur.norm_sqr();
            let id = ud.norm_sqr();
            if ir > max_ref_intensity {
                max_ref_intensity = ir;
            }
            let diff_i = ir - id;
            focal_int_sse += diff_i * diff_i;
            inner += ur.conj() * ud;
            norm_ref += ir;
            norm_dec += id;
        }

        let denom = norm_ref * norm_dec;
        if denom > 0.0 {
            strehl_sum += (inner.norm_sqr() / denom).clamp(0.0, 1.0);
        } else {
            strehl_sum += 1.0;
        }
    }

    let phasor_mse = phasor_sse / (total as f64);
    let phasor_psnr_db = if phasor_mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (1.0 / phasor_mse).log10()
    };

    let focal_int_mse = focal_int_sse / (total as f64);
    let focal_intensity_psnr_db = if focal_int_mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * ((max_ref_intensity * max_ref_intensity) / focal_int_mse).log10()
    };

    let coherent_strehl = strehl_sum / (reference.frames as f64);
    let raw_array_psnr_db = compute_psnr(
        &reference.phase,
        &decoded.phase,
        (reference.modulus - 1) as f64,
    );

    CghWavefieldMetrics {
        phasor_psnr_db,
        focal_intensity_psnr_db,
        coherent_strehl,
        raw_array_psnr_db,
    }
}
