//! Separable 3D orthonormal DCT-II / DCT-III (`O(N log N)` via `rustfft`) and
//! 3-way Higher-Order SVD (Tucker decomposition) with deterministic quantization.

use crate::{DecodeError, EncodeError, SpectralMode, MAX_DIM, MAX_FRAMES, MAX_TUCKER_INTERMEDIATE_ELEMS, MAX_TUCKER_RECON_OPS, MAX_VOXELS};
use rustfft::num_complex::Complex;
use rustfft::FftPlanner;
use std::f64::consts::PI;

/// Computes the 1D orthonormal DCT-II of `input` into `output` (length `N >= 1`) in `O(N log N)`.
pub fn dct2_1d(input: &[f64], output: &mut [f64], planner: &mut FftPlanner<f64>) {
    let n = input.len();
    assert_eq!(n, output.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        output[0] = input[0];
        return;
    }
    let m = 2 * n;
    let mut buf = vec![Complex::new(0.0, 0.0); m];
    for i in 0..n {
        let v = Complex::new(input[i], 0.0);
        buf[i] = v;
        buf[m - 1 - i] = v;
    }
    let fft = planner.plan_fft_forward(m);
    fft.process(&mut buf);

    let scale0 = (1.0 / (n as f64)).sqrt();
    let scale_k = (2.0 / (n as f64)).sqrt();
    output[0] = scale0 * 0.5 * buf[0].re;
    for k in 1..n {
        let angle = -PI * (k as f64) / (m as f64);
        let twiddle = Complex::new(angle.cos(), angle.sin());
        let prod = buf[k] * twiddle;
        output[k] = scale_k * 0.5 * prod.re;
    }
}

/// Computes the 1D orthonormal inverse DCT (DCT-III) of `input` into `output` in `O(N log N)`.
pub fn idct2_1d(input: &[f64], output: &mut [f64], planner: &mut FftPlanner<f64>) {
    let n = input.len();
    assert_eq!(n, output.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        output[0] = input[0];
        return;
    }
    let m = 2 * n;
    let mut buf = vec![Complex::new(0.0, 0.0); m];
    let scale0 = (1.0 / (n as f64)).sqrt();
    let scale_k = (2.0 / (n as f64)).sqrt();
    buf[0] = Complex::new(scale0 * input[0], 0.0);
    for k in 1..n {
        let angle = PI * (k as f64) / (m as f64);
        let mag = 0.5 * scale_k * input[k];
        let w = Complex::new(mag * angle.cos(), mag * angle.sin());
        buf[k] = w;
        buf[m - k] = w.conj();
    }
    let ifft = planner.plan_fft_inverse(m);
    ifft.process(&mut buf);
    for i in 0..n {
        output[i] = buf[i].re;
    }
}

/// In-place separable 3D orthonormal DCT-II over `(frames, height, width)`.
pub fn dct3d_forward(vol: &mut [f64], frames: usize, height: usize, width: usize) {
    assert_eq!(vol.len(), frames * height * width);
    let mut planner = FftPlanner::<f64>::new();

    // Pass 1: along width
    if width > 1 {
        let mut row_in = vec![0.0; width];
        let mut row_out = vec![0.0; width];
        for line in vol.chunks_exact_mut(width) {
            row_in.copy_from_slice(line);
            dct2_1d(&row_in, &mut row_out, &mut planner);
            line.copy_from_slice(&row_out);
        }
    }

    // Pass 2: along height
    if height > 1 {
        let mut col_in = vec![0.0; height];
        let mut col_out = vec![0.0; height];
        let plane_stride = height * width;
        for t in 0..frames {
            let base_t = t * plane_stride;
            for c in 0..width {
                for r in 0..height {
                    col_in[r] = vol[base_t + r * width + c];
                }
                dct2_1d(&col_in, &mut col_out, &mut planner);
                for r in 0..height {
                    vol[base_t + r * width + c] = col_out[r];
                }
            }
        }
    }

    // Pass 3: along frames (temporal / depth axis)
    if frames > 1 {
        let mut fiber_in = vec![0.0; frames];
        let mut fiber_out = vec![0.0; frames];
        let plane_stride = height * width;
        for idx_hw in 0..plane_stride {
            for t in 0..frames {
                fiber_in[t] = vol[t * plane_stride + idx_hw];
            }
            dct2_1d(&fiber_in, &mut fiber_out, &mut planner);
            for t in 0..frames {
                vol[t * plane_stride + idx_hw] = fiber_out[t];
            }
        }
    }
}

/// In-place separable 3D orthonormal inverse DCT (DCT-III) over `(frames, height, width)`.
pub fn dct3d_inverse(vol: &mut [f64], frames: usize, height: usize, width: usize) {
    assert_eq!(vol.len(), frames * height * width);
    let mut planner = FftPlanner::<f64>::new();
    let plane_stride = height * width;

    // Pass 1: inverse along frames
    if frames > 1 {
        let mut fiber_in = vec![0.0; frames];
        let mut fiber_out = vec![0.0; frames];
        for idx_hw in 0..plane_stride {
            for t in 0..frames {
                fiber_in[t] = vol[t * plane_stride + idx_hw];
            }
            idct2_1d(&fiber_in, &mut fiber_out, &mut planner);
            for t in 0..frames {
                vol[t * plane_stride + idx_hw] = fiber_out[t];
            }
        }
    }

    // Pass 2: inverse along height
    if height > 1 {
        let mut col_in = vec![0.0; height];
        let mut col_out = vec![0.0; height];
        for t in 0..frames {
            let base_t = t * plane_stride;
            for c in 0..width {
                for r in 0..height {
                    col_in[r] = vol[base_t + r * width + c];
                }
                idct2_1d(&col_in, &mut col_out, &mut planner);
                for r in 0..height {
                    vol[base_t + r * width + c] = col_out[r];
                }
            }
        }
    }

    // Pass 3: inverse along width
    if width > 1 {
        let mut row_in = vec![0.0; width];
        let mut row_out = vec![0.0; width];
        for line in vol.chunks_exact_mut(width) {
            row_in.copy_from_slice(line);
            idct2_1d(&row_in, &mut row_out, &mut planner);
            line.copy_from_slice(&row_out);
        }
    }
}

/// Safely rounds and clamps an `f64` to `i32` without overflow or UB.
#[inline]
pub fn safe_round_i32(val: f64) -> i32 {
    if !val.is_finite() {
        return 0;
    }
    let rounded = val.round();
    if rounded <= (i32::MIN as f64) {
        i32::MIN
    } else if rounded >= (i32::MAX as f64) {
        i32::MAX
    } else {
        rounded as i32
    }
}

/// Serialized representation of the quantized smooth spectral layer `Z_hat`.
pub struct EncodedSpectralLayer {
    /// Raw uncompressed byte buffer of quantized spectral parameters (to be compressed by `zstd`).
    pub raw_bytes: Vec<u8>,
    /// Exact integer-rounded reconstruction `u_hat` identically reproduced by the decoder.
    pub u_hat: Vec<i32>,
}

/// Validates 3-way Tucker dimensions, intermediate buffer caps (`<= 64 MiB`), and total
/// reconstruction multiply-add complexity (`<= 134,217,728` ops) BEFORE decompression or allocation.
pub fn validate_tucker_complexity(
    frames: usize,
    height: usize,
    width: usize,
    rt: usize,
    rh: usize,
    rw: usize,
) -> Result<(), DecodeError> {
    if frames == 0 || frames > 512 || height == 0 || height > 1024 || width == 0 || width > 1024 {
        return Err(DecodeError::InvalidSpectralParams);
    }
    let total_voxels = frames
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .ok_or(DecodeError::InvalidSpectralParams)?;
    if total_voxels > MAX_VOXELS {
        return Err(DecodeError::InvalidSpectralParams);
    }
    if rt == 0 || rt > frames || rh == 0 || rh > height || rw == 0 || rw > width {
        return Err(DecodeError::InvalidSpectralParams);
    }
    let exp_t_elems = frames
        .checked_mul(rh)
        .and_then(|v| v.checked_mul(rw))
        .ok_or(DecodeError::InvalidSpectralParams)?;
    let exp_th_elems = frames
        .checked_mul(height)
        .and_then(|v| v.checked_mul(rw))
        .ok_or(DecodeError::InvalidSpectralParams)?;
    if exp_t_elems > MAX_TUCKER_INTERMEDIATE_ELEMS || exp_th_elems > MAX_TUCKER_INTERMEDIATE_ELEMS {
        return Err(DecodeError::InvalidSpectralParams);
    }
    let ops1 = exp_t_elems
        .checked_mul(rt)
        .ok_or(DecodeError::InvalidSpectralParams)?;
    let ops2 = exp_th_elems
        .checked_mul(rh)
        .ok_or(DecodeError::InvalidSpectralParams)?;
    let ops3 = exp_th_elems
        .checked_mul(width)
        .ok_or(DecodeError::InvalidSpectralParams)?;
    let total_ops = ops1
        .checked_add(ops2)
        .and_then(|v| v.checked_add(ops3))
        .ok_or(DecodeError::InvalidSpectralParams)?;
    if total_ops > MAX_TUCKER_RECON_OPS {
        return Err(DecodeError::InvalidSpectralParams);
    }
    Ok(())
}

/// Scale factor for 14-bit fixed-point quantization of orthonormal Tucker factor matrices `[-1, 1]`.
const TUCKER_FACTOR_SCALE: f64 = 16384.0;

/// Deterministic Jacobi eigensolver for a real symmetric `n x n` matrix `a`, returning the top `r`
/// eigenvectors (`n x r`, column-major / basis vectors of length `n`) sorted by descending eigenvalue.
pub fn symmetric_top_eigenvectors(mat: &[f64], n: usize, r: usize) -> Vec<f64> {
    assert_eq!(mat.len(), n * n);
    assert!(r <= n);
    let mut a = mat.to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = 24;
    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let val = a[p * n + q].abs();
                if val > max_off {
                    max_off = val;
                }
            }
        }
        if max_off < 1.0e-10 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1.0e-12 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for k in 0..n {
                    if k != p && k != q {
                        let akp = a[k * n + p];
                        let akq = a[k * n + q];
                        a[k * n + p] = c * akp - s * akq;
                        a[p * n + k] = a[k * n + p];
                        a[k * n + q] = s * akp + c * akq;
                        a[q * n + k] = a[k * n + q];
                    }
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));

    // Output `r` basis vectors, each of length `n`, stored as `basis[u * n + idx]`.
    let mut basis = vec![0.0_f64; r * n];
    for (u, &col) in order.iter().take(r).enumerate() {
        for row in 0..n {
            basis[u * n + row] = v[row * n + col];
        }
    }
    basis
}

/// Encodes `unwrapped` (`frames x height x width`) using the configured spectral approximation
/// and returns both the serialized quantized spectral buffer and exact decoder-side `u_hat`.
pub fn encode_spectral_layer(
    unwrapped: &[i32],
    frames: usize,
    height: usize,
    width: usize,
    mode: SpectralMode,
    quant_step: f32,
) -> Result<EncodedSpectralLayer, EncodeError> {
    if !quant_step.is_finite() || quant_step <= 0.0 || quant_step > 1.0e7 {
        return Err(EncodeError::InvalidConfig("quant_step must be finite and in (0, 1e7]"));
    }
    let qstep = quant_step as f64;
    match mode {
        SpectralMode::Dct3D { kt, kh, kw } => {
            let kt = kt as usize;
            let kh = kh as usize;
            let kw = kw as usize;
            if kt == 0 || kt > frames || kh == 0 || kh > height || kw == 0 || kw > width {
                return Err(EncodeError::InvalidConfig("Dct3D retained dimensions out of bounds"));
            }
            let mut coeff: Vec<f64> = unwrapped.iter().map(|&v| v as f64).collect();
            dct3d_forward(&mut coeff, frames, height, width);

            let retained = kt * kh * kw;
            let mut raw_bytes = Vec::with_capacity(retained * 4);
            let mut recon = vec![0.0_f64; frames * height * width];
            let plane_stride = height * width;

            for t in 0..kt {
                for r in 0..kh {
                    for c in 0..kw {
                        let idx = t * plane_stride + r * width + c;
                        let q = safe_round_i32(coeff[idx] / qstep);
                        raw_bytes.extend_from_slice(&q.to_le_bytes());
                        recon[idx] = (q as f64) * qstep;
                    }
                }
            }

            dct3d_inverse(&mut recon, frames, height, width);
            let u_hat = recon.into_iter().map(safe_round_i32).collect();
            Ok(EncodedSpectralLayer { raw_bytes, u_hat })
        }
        SpectralMode::Tucker3D { rt, rh, rw } => {
            let rt = rt as usize;
            let rh = rh as usize;
            let rw = rw as usize;
            validate_tucker_complexity(frames, height, width, rt, rh, rw)
                .map_err(|_| EncodeError::InvalidConfig("Tucker3D dimensions or complexity exceed caps"))?;
            let vol: Vec<f64> = unwrapped.iter().map(|&v| v as f64).collect();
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

            // Quantize factor matrices to i16 (`TUCKER_FACTOR_SCALE`) so encoder & decoder match
            let quantize_factor = |b: &[f64]| -> (Vec<i16>, Vec<f64>) {
                let mut qvec = Vec::with_capacity(b.len());
                let mut dqvec = Vec::with_capacity(b.len());
                for &x in b {
                    let q = safe_round_i32(x * TUCKER_FACTOR_SCALE)
                        .clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                    qvec.push(q);
                    dqvec.push((q as f64) / TUCKER_FACTOR_SCALE);
                }
                (qvec, dqvec)
            };
            let (qt, dqt) = quantize_factor(&basis_t);
            let (qh, dqh) = quantize_factor(&basis_h);
            let (qw, dqw) = quantize_factor(&basis_w);

            // Project volume onto orthonormal HOSVD bases in 3 separable contractions (reconstructed via dequantized factors):
            // Step A: contract width (T x H x W) -> (T x H x rw)
            let mut tmp_thw = vec![0.0_f64; frames * height * rw];
            for t in 0..frames {
                for r in 0..height {
                    let row = &vol[t * plane_stride + r * width..t * plane_stride + (r + 1) * width];
                    for uw in 0..rw {
                        let bw = &basis_w[uw * width..(uw + 1) * width];
                        let mut s = 0.0;
                        for c in 0..width {
                            s += row[c] * bw[c];
                        }
                        tmp_thw[(t * height + r) * rw + uw] = s;
                    }
                }
            }
            // Step B: contract height (T x H x rw) -> (T x rh x rw)
            let mut tmp_trw = vec![0.0_f64; frames * rh * rw];
            for t in 0..frames {
                for uh in 0..rh {
                    let bh = &basis_h[uh * height..(uh + 1) * height];
                    for uw in 0..rw {
                        let mut s = 0.0;
                        for r in 0..height {
                            s += tmp_thw[(t * height + r) * rw + uw] * bh[r];
                        }
                        tmp_trw[(t * rh + uh) * rw + uw] = s;
                    }
                }
            }
            // Step C: contract frames (T x rh x rw) -> core (rt x rh x rw)
            let core_len = rt * rh * rw;
            let mut q_core = vec![0_i32; core_len];
            let mut dq_core = vec![0.0_f64; core_len];
            for ut in 0..rt {
                let bt = &basis_t[ut * frames..(ut + 1) * frames];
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

            let total_bytes = (qt.len() + qh.len() + qw.len()) * 2 + q_core.len() * 4;
            let mut raw_bytes = Vec::with_capacity(total_bytes);
            for &v in qt.iter().chain(qh.iter()).chain(qw.iter()) {
                raw_bytes.extend_from_slice(&v.to_le_bytes());
            }
            for &c in &q_core {
                raw_bytes.extend_from_slice(&c.to_le_bytes());
            }

            let u_hat = reconstruct_tucker(&dqt, &dqh, &dqw, &dq_core, frames, height, width, rt, rh, rw);
            Ok(EncodedSpectralLayer { raw_bytes, u_hat })
        }
    }
}

fn reconstruct_tucker(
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
    // Expand frames: (rt x rh x rw) -> (T x rh x rw)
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
    // Expand height: (T x rh x rw) -> (T x H x rw)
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
    // Expand width: (T x H x rw) -> (T x H x W)
    let mut out = vec![0_i32; frames * height * width];
    let plane_stride = height * width;
    for t in 0..frames {
        for r in 0..height {
            let base_out = t * plane_stride + r * width;
            let base_in = (t * height + r) * rw;
            for c in 0..width {
                let mut s = 0.0;
                for uw in 0..rw {
                    s += exp_th[base_in + uw] * dqw[uw * width + c];
                }
                out[base_out + c] = safe_round_i32(s);
            }
        }
    }
    out
}

/// Decodes the quantized spectral byte stream back into integer-rounded `u_hat`.
pub fn decode_spectral_layer(
    raw_bytes: &[u8],
    frames: usize,
    height: usize,
    width: usize,
    mode: SpectralMode,
    quant_step: f32,
) -> Result<Vec<i32>, DecodeError> {
    if frames == 0 || frames > MAX_FRAMES || height == 0 || height > MAX_DIM || width == 0 || width > MAX_DIM {
        return Err(DecodeError::InvalidDimensions);
    }
    let total_voxels = frames
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .ok_or(DecodeError::InvalidDimensions)?;
    if total_voxels > MAX_VOXELS {
        return Err(DecodeError::InvalidDimensions);
    }
    if !quant_step.is_finite() || quant_step <= 0.0 || quant_step > 1.0e7 {
        return Err(DecodeError::NonFiniteQuantStep);
    }
    let qstep = quant_step as f64;
    match mode {
        SpectralMode::Dct3D { kt, kh, kw } => {
            let kt = kt as usize;
            let kh = kh as usize;
            let kw = kw as usize;
            if kt == 0 || kt > frames || kh == 0 || kh > height || kw == 0 || kw > width {
                return Err(DecodeError::InvalidSpectralParams);
            }
            let retained = kt
                .checked_mul(kh)
                .and_then(|v| v.checked_mul(kw))
                .ok_or(DecodeError::InvalidSpectralParams)?;
            let expected_bytes = retained
                .checked_mul(4)
                .ok_or(DecodeError::InvalidSpectralParams)?;
            if raw_bytes.len() != expected_bytes {
                return Err(DecodeError::SectionLengthMismatch);
            }

            let mut recon = vec![0.0_f64; frames * height * width];
            let plane_stride = height * width;
            let mut cursor = raw_bytes.chunks_exact(4);
            for t in 0..kt {
                for r in 0..kh {
                    for c in 0..kw {
                        let chunk = cursor.next().ok_or(DecodeError::TruncatedInput)?;
                        let q = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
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
            let expected_bytes = factor_elems
                .checked_mul(2)
                .and_then(|v| v.checked_add(core_len.checked_mul(4)?))
                .ok_or(DecodeError::InvalidSpectralParams)?;
            if raw_bytes.len() != expected_bytes {
                return Err(DecodeError::SectionLengthMismatch);
            }

            let factor_byte_end = factor_elems * 2;
            let mut f_iter = raw_bytes[..factor_byte_end].chunks_exact(2);
            let mut read_factor = |count: usize| -> Result<Vec<f64>, DecodeError> {
                let mut out = Vec::with_capacity(count);
                for _ in 0..count {
                    let ch = f_iter.next().ok_or(DecodeError::TruncatedInput)?;
                    let q = i16::from_le_bytes([ch[0], ch[1]]);
                    out.push((q as f64) / TUCKER_FACTOR_SCALE);
                }
                Ok(out)
            };
            let dqt = read_factor(len_t)?;
            let dqh = read_factor(len_h)?;
            let dqw = read_factor(len_w)?;

            let mut dq_core = Vec::with_capacity(core_len);
            for ch in raw_bytes[factor_byte_end..].chunks_exact(4) {
                let q = i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                dq_core.push((q as f64) * qstep);
            }

            Ok(reconstruct_tucker(
                &dqt, &dqh, &dqw, &dq_core, frames, height, width, rt, rh, rw,
            ))
        }
    }
}
