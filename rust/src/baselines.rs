//! Fair single-threaded `--release` baseline codecs with genuine round-trip serialization
//! and deserialization from `&[u8]`.
//!
//! Fairness Principles:
//! - Every baseline serializes a self-contained `&[u8]` stream (including dimensions and framing)
//!   and decodes strictly from `&[u8]` without access to the original `Tensor3D`.
//! - All transform/delta baselines using `zstd` share `SHARED_ZSTD_LEVEL = 3` (single-threaded).
//! - Frame-wise `png` and `jpeg-encoder` / `jpeg-decoder` use single-channel Grayscale / Luma
//!   (never penalized by 3-channel RGB expansion).

use crate::decompose::blind_unwrap_3d;
use crate::spectral::{decode_spectral_layer, encode_spectral_layer, safe_round_i32, validate_tucker_complexity};
use crate::{
    decode_3d, encode_3d, DecodeError, EncodeConfig, EncodeError, JumpPolicy, SpectralMode,
    Tensor3D, MAX_DECOMPRESSED_BYTES, MAX_DIM, MAX_FRAMES, MAX_VOXELS, SHARED_ZSTD_LEVEL,
};
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use std::f64::consts::PI;
use std::io::{Read, Write};

fn zstd_compress(raw: &[u8]) -> Result<Vec<u8>, EncodeError> {
    zstd::stream::encode_all(raw, SHARED_ZSTD_LEVEL).map_err(|_| EncodeError::CompressionFailed)
}

fn zstd_decompress_bounded(comp: &[u8], max_bytes: usize) -> Result<Vec<u8>, DecodeError> {
    if max_bytes > MAX_DECOMPRESSED_BYTES {
        return Err(DecodeError::SectionLengthMismatch);
    }
    let dec =
        zstd::stream::read::Decoder::new(comp).map_err(|_| DecodeError::DecompressionFailed)?;
    let mut out = Vec::with_capacity(max_bytes.min(65_536));
    dec.take((max_bytes as u64) + 1)
        .read_to_end(&mut out)
        .map_err(|_| DecodeError::DecompressionFailed)?;
    if out.len() > max_bytes {
        return Err(DecodeError::SectionLengthMismatch);
    }
    Ok(out)
}

fn validate_dims(
    frames: usize,
    height: usize,
    width: usize,
    bit_depth: u8,
) -> Result<usize, DecodeError> {
    if frames == 0
        || frames > MAX_FRAMES
        || height == 0
        || height > MAX_DIM
        || width == 0
        || width > MAX_DIM
    {
        return Err(DecodeError::InvalidDimensions);
    }
    if !matches!(bit_depth, 8 | 12 | 16) {
        return Err(DecodeError::UnsupportedBitDepth(bit_depth));
    }
    let voxels = frames
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .ok_or(DecodeError::InvalidDimensions)?;
    if voxels > MAX_VOXELS {
        return Err(DecodeError::InvalidDimensions);
    }
    Ok(voxels)
}

// ============================================================================
// 1. NaiveUnwrapMod: Blind 3D Unwrap + Spectral Layer + Naive `rem_euclid(2^q)`
//    (Ablation baseline omitting sparse carry stream `G`, demonstrating wrap-flip spikes)
// ============================================================================

const NAIVE_MAGIC: [u8; 4] = *b"NMOD";
const NAIVE_HDR_LEN: usize = 36;

/// Encodes `tensor` using the exact same blind 3D unwrapper and spectral layer as SATG,
/// but omits the boundary-carry stream `G` and reconstructs via `u_hat.rem_euclid(2^q)`.
pub fn encode_naive_unwrap_mod(
    tensor: &Tensor3D,
    jump_exp_q: u8,
    spectral_mode: SpectralMode,
    quant_step: f32,
) -> Result<Vec<u8>, EncodeError> {
    tensor.validate()?;
    if jump_exp_q == 0 || jump_exp_q > tensor.bit_depth {
        return Err(EncodeError::InvalidConfig("jump_exp_q out of range"));
    }
    let unwrapped = blind_unwrap_3d(tensor, jump_exp_q);
    let spec = encode_spectral_layer(
        &unwrapped.u_est,
        tensor.frames,
        tensor.height,
        tensor.width,
        spectral_mode,
        quant_step,
    )?;
    let z_comp = zstd_compress(&spec.raw_bytes)?;
    let (mode_id, p0, p1, p2) = match spectral_mode {
        SpectralMode::Dct3D { kt, kh, kw } => (0_u8, kt, kh, kw),
        SpectralMode::Tucker3D { rt, rh, rw } => (1_u8, rt, rh, rw),
    };

    let mut out = Vec::with_capacity(NAIVE_HDR_LEN + z_comp.len());
    out.extend_from_slice(&NAIVE_MAGIC); // 0..4
    out.push(mode_id); // 4
    out.push(tensor.bit_depth); // 5
    out.push(jump_exp_q); // 6
    out.push(0_u8); // 7
    out.extend_from_slice(&(tensor.frames as u32).to_le_bytes()); // 8..12
    out.extend_from_slice(&(tensor.height as u32).to_le_bytes()); // 12..16
    out.extend_from_slice(&(tensor.width as u32).to_le_bytes()); // 16..20
    out.extend_from_slice(&p0.to_le_bytes()); // 20..22
    out.extend_from_slice(&p1.to_le_bytes()); // 22..24
    out.extend_from_slice(&p2.to_le_bytes()); // 24..26
    out.extend_from_slice(&0_u16.to_le_bytes()); // 26..28
    out.extend_from_slice(&quant_step.to_le_bytes()); // 28..32
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&out);
    hasher.update(&z_comp);
    out.extend_from_slice(&hasher.finalize().to_le_bytes()); // 32..36
    out.extend_from_slice(&z_comp);
    Ok(out)
}

/// Decodes a `NaiveUnwrapMod` byte stream strictly from `&[u8]` using `u_hat.rem_euclid(2^q)`.
pub fn decode_naive_unwrap_mod(bytes: &[u8]) -> Result<Tensor3D, DecodeError> {
    let hdr = bytes
        .get(0..NAIVE_HDR_LEN)
        .ok_or(DecodeError::TruncatedInput)?;
    if hdr[0..4] != NAIVE_MAGIC {
        return Err(DecodeError::BadMagic);
    }
    let mode_id = hdr[4];
    let bit_depth = hdr[5];
    let jump_exp_q = hdr[6];
    if jump_exp_q == 0 || jump_exp_q > bit_depth {
        return Err(DecodeError::InvalidJumpExponent(jump_exp_q));
    }
    let frames = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    let height = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    let width = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
    let _voxels = validate_dims(frames, height, width, bit_depth)?;

    let p0 = u16::from_le_bytes([hdr[20], hdr[21]]);
    let p1 = u16::from_le_bytes([hdr[22], hdr[23]]);
    let p2 = u16::from_le_bytes([hdr[24], hdr[25]]);
    let quant_step = f32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]);
    let expected_crc = u32::from_le_bytes([hdr[32], hdr[33], hdr[34], hdr[35]]);
    let payload = &bytes[NAIVE_HDR_LEN..];

    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&hdr[0..32]);
    hasher.update(payload);
    if hasher.finalize() != expected_crc {
        return Err(DecodeError::ChecksumMismatch);
    }

    let mode = match mode_id {
        0 => SpectralMode::Dct3D {
            kt: p0,
            kh: p1,
            kw: p2,
        },
        1 => SpectralMode::Tucker3D {
            rt: p0,
            rh: p1,
            rw: p2,
        },
        _ => return Err(DecodeError::InvalidFlags(mode_id)),
    };

    let expected_raw = match mode {
        SpectralMode::Dct3D { kt, kh, kw } => (kt as usize)
            .checked_mul(kh as usize)
            .and_then(|v| v.checked_mul(kw as usize))
            .and_then(|v| v.checked_mul(4))
            .ok_or(DecodeError::InvalidSpectralParams)?,
        SpectralMode::Tucker3D { rt, rh, rw } => {
            validate_tucker_complexity(frames, height, width, rt as usize, rh as usize, rw as usize)?;
            let f = (rt as usize)
                .checked_mul(frames)
                .and_then(|a| a.checked_add((rh as usize).checked_mul(height)?))
                .and_then(|a| a.checked_add((rw as usize).checked_mul(width)?))
                .and_then(|a| a.checked_mul(2))
                .ok_or(DecodeError::InvalidSpectralParams)?;
            let c = (rt as usize)
                .checked_mul(rh as usize)
                .and_then(|a| a.checked_mul(rw as usize))
                .and_then(|a| a.checked_mul(4))
                .ok_or(DecodeError::InvalidSpectralParams)?;
            f.checked_add(c).ok_or(DecodeError::InvalidSpectralParams)?
        }
    };

    let raw = zstd_decompress_bounded(payload, expected_raw)?;
    let u_hat = decode_spectral_layer(&raw, frames, height, width, mode, quant_step)?;
    let modulus = 1_i32 << (jump_exp_q as u32);
    let peak = Tensor3D::peak_for_depth(bit_depth);
    let data = u_hat
        .into_iter()
        .map(|uh| uh.rem_euclid(modulus).clamp(0, peak))
        .collect();

    Ok(Tensor3D {
        frames,
        height,
        width,
        bit_depth,
        data,
    })
}

// ============================================================================
// 2. PureTucker3D: Direct 3-Way HOSVD / Tucker on Raw `Y` Without Unwrapping
// ============================================================================

/// Encodes raw `tensor` directly via 3-way Tucker HOSVD (`JumpPolicy::ZeroJump`).
pub fn encode_pure_tucker3d(
    tensor: &Tensor3D,
    rt: u16,
    rh: u16,
    rw: u16,
    quant_step: f32,
) -> Result<Vec<u8>, EncodeError> {
    tensor.validate()?;
    let cfg = EncodeConfig {
        jump_exp_q: tensor.bit_depth,
        quant_step,
        spectral_mode: SpectralMode::Tucker3D { rt, rh, rw },
        jump_policy: JumpPolicy::ZeroJump,
    };
    encode_3d(tensor, &cfg)
}

/// Decodes a `PureTucker3D` byte stream strictly from `&[u8]`.
pub fn decode_pure_tucker3d(bytes: &[u8]) -> Result<Tensor3D, DecodeError> {
    decode_3d(bytes)
}

// ============================================================================
// 3. BlockDct3D: Separable `bt x 8 x 8` 3D Block-DCT + Uniform Quantization +
//    Subband Plane Grouping + DC DPCM + Single-Threaded `zstd` (Level 3)
// ============================================================================

const BDCT_MAGIC: [u8; 4] = *b"BD3D";
const BDCT_HDR_LEN: usize = 28;

fn build_dct_matrix(n: usize) -> Vec<f64> {
    let mut m = vec![0.0_f64; n * n];
    let s0 = (1.0 / (n as f64)).sqrt();
    let sk = (2.0 / (n as f64)).sqrt();
    for k in 0..n {
        let scale = if k == 0 { s0 } else { sk };
        for i in 0..n {
            let angle = PI * ((2 * i + 1) as f64) * (k as f64) / ((2 * n) as f64);
            m[k * n + i] = scale * angle.cos();
        }
    }
    m
}

fn block_transform_3d(
    block: &[f64],
    out: &mut [f64],
    bt: usize,
    mat_t: &[f64],
    mat_8: &[f64],
    inverse: bool,
) {
    // Pass 1: width (8)
    let mut tmp1 = vec![0.0_f64; bt * 64];
    for t in 0..bt {
        for r in 0..8 {
            let base = (t * 8 + r) * 8;
            for c_out in 0..8 {
                let mut s = 0.0;
                for c_in in 0..8 {
                    let w = if !inverse {
                        mat_8[c_out * 8 + c_in]
                    } else {
                        mat_8[c_in * 8 + c_out]
                    };
                    s += w * block[base + c_in];
                }
                tmp1[base + c_out] = s;
            }
        }
    }
    // Pass 2: height (8)
    let mut tmp2 = vec![0.0_f64; bt * 64];
    for t in 0..bt {
        for c in 0..8 {
            for r_out in 0..8 {
                let mut s = 0.0;
                for r_in in 0..8 {
                    let w = if !inverse {
                        mat_8[r_out * 8 + r_in]
                    } else {
                        mat_8[r_in * 8 + r_out]
                    };
                    s += w * tmp1[(t * 8 + r_in) * 8 + c];
                }
                tmp2[(t * 8 + r_out) * 8 + c] = s;
            }
        }
    }
    // Pass 3: temporal (bt)
    if bt == 1 {
        out.copy_from_slice(&tmp2);
    } else {
        for idx_hw in 0..64 {
            for t_out in 0..bt {
                let mut s = 0.0;
                for t_in in 0..bt {
                    let w = if !inverse {
                        mat_t[t_out * bt + t_in]
                    } else {
                        mat_t[t_in * bt + t_out]
                    };
                    s += w * tmp2[t_in * 64 + idx_hw];
                }
                out[t_out * 64 + idx_hw] = s;
            }
        }
    }
}

/// Encodes `tensor` with `bt x 8 x 8` (`bt = 8` for `frames >= 8`, `1` for 2D, else `frames`)
/// 3D Block-DCT, uniform quantization (`quant_step`), subband-grouped `i32`/`i16` planes with
/// inter-block DC DPCM, and single-threaded `zstd` (`SHARED_ZSTD_LEVEL = 3`).
pub fn encode_block_dct3d(tensor: &Tensor3D, quant_step: f32) -> Result<Vec<u8>, EncodeError> {
    tensor.validate()?;
    if !quant_step.is_finite() || quant_step <= 0.0 || quant_step > 1.0e7 {
        return Err(EncodeError::InvalidConfig("invalid quant_step"));
    }
    let bt = if tensor.frames >= 8 { 8 } else { tensor.frames };
    let nt = (tensor.frames + bt - 1) / bt;
    let nh = (tensor.height + 7) / 8;
    let nw = (tensor.width + 7) / 8;
    let num_blocks = nt * nh * nw;
    let subbands = bt * 64;

    let mat_t = build_dct_matrix(bt);
    let mat_8 = build_dct_matrix(8);
    let qstep = quant_step as f64;

    // Subband-major buffer `planes[subband * num_blocks + block_id]` so zero-heavy high-frequency
    // subbands form contiguous runs for `zstd`.
    let mut planes = vec![0_i32; subbands * num_blocks];
    let mut blk_in = vec![0.0_f64; subbands];
    let mut blk_coeff = vec![0.0_f64; subbands];
    let plane_stride = tensor.height * tensor.width;

    let mut block_id = 0_usize;
    let mut prev_dc = 0_i32;
    for gt in 0..nt {
        for gh in 0..nh {
            for gw in 0..nw {
                for lt in 0..bt {
                    let t = (gt * bt + lt).min(tensor.frames - 1);
                    for lh in 0..8 {
                        let r = (gh * 8 + lh).min(tensor.height - 1);
                        for lw in 0..8 {
                            let c = (gw * 8 + lw).min(tensor.width - 1);
                            blk_in[(lt * 8 + lh) * 8 + lw] =
                                tensor.data[t * plane_stride + r * tensor.width + c] as f64;
                        }
                    }
                }
                block_transform_3d(&blk_in, &mut blk_coeff, bt, &mat_t, &mat_8, false);
                for sb in 0..subbands {
                    let q = safe_round_i32(blk_coeff[sb] / qstep);
                    if sb == 0 {
                        let diff = q.wrapping_sub(prev_dc);
                        prev_dc = q;
                        planes[block_id] = diff;
                    } else {
                        planes[sb * num_blocks + block_id] = q;
                    }
                }
                block_id += 1;
            }
        }
    }

    let mut raw = Vec::with_capacity(planes.len() * 2);
    // Compact i16 storage when all quantized values fit in i16, else i32 (signaled in flags).
    let fits_i16 = planes
        .iter()
        .all(|&v| v >= (i16::MIN as i32) && v <= (i16::MAX as i32));
    if fits_i16 {
        for &v in &planes {
            raw.extend_from_slice(&(v as i16).to_le_bytes());
        }
    } else {
        for &v in &planes {
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    let comp = zstd_compress(&raw)?;

    let flags = if fits_i16 { 1_u8 } else { 0_u8 };
    let mut out = Vec::with_capacity(BDCT_HDR_LEN + comp.len());
    out.extend_from_slice(&BDCT_MAGIC); // 0..4
    out.push(flags); // 4
    out.push(tensor.bit_depth); // 5
    out.push(bt as u8); // 6
    out.push(0_u8); // 7
    out.extend_from_slice(&(tensor.frames as u32).to_le_bytes()); // 8..12
    out.extend_from_slice(&(tensor.height as u32).to_le_bytes()); // 12..16
    out.extend_from_slice(&(tensor.width as u32).to_le_bytes()); // 16..20
    out.extend_from_slice(&quant_step.to_le_bytes()); // 20..24
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&out);
    hasher.update(&comp);
    out.extend_from_slice(&hasher.finalize().to_le_bytes()); // 24..28
    out.extend_from_slice(&comp);
    Ok(out)
}

/// Decodes a `BlockDct3D` byte stream strictly from `&[u8]`.
pub fn decode_block_dct3d(bytes: &[u8]) -> Result<Tensor3D, DecodeError> {
    let hdr = bytes
        .get(0..BDCT_HDR_LEN)
        .ok_or(DecodeError::TruncatedInput)?;
    if hdr[0..4] != BDCT_MAGIC {
        return Err(DecodeError::BadMagic);
    }
    let flags = hdr[4];
    let bit_depth = hdr[5];
    let bt = hdr[6] as usize;
    if bt == 0 || bt > 8 {
        return Err(DecodeError::InvalidSpectralParams);
    }
    let frames = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    let height = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    let width = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
    let voxels = validate_dims(frames, height, width, bit_depth)?;

    let quant_step = f32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
    if !quant_step.is_finite() || quant_step <= 0.0 || quant_step > 1.0e7 {
        return Err(DecodeError::NonFiniteQuantStep);
    }
    let expected_crc = u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);
    let comp = &bytes[BDCT_HDR_LEN..];

    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&hdr[0..24]);
    hasher.update(comp);
    if hasher.finalize() != expected_crc {
        return Err(DecodeError::ChecksumMismatch);
    }

    let nt = (frames + bt - 1) / bt;
    let nh = (height + 7) / 8;
    let nw = (width + 7) / 8;
    let num_blocks = nt
        .checked_mul(nh)
        .and_then(|v| v.checked_mul(nw))
        .ok_or(DecodeError::InvalidDimensions)?;
    let subbands = bt * 64;
    let elem_count = subbands
        .checked_mul(num_blocks)
        .ok_or(DecodeError::InvalidDimensions)?;
    let bytes_per_elem = if (flags & 1) != 0 { 2_usize } else { 4_usize };
    let expected_raw = elem_count
        .checked_mul(bytes_per_elem)
        .ok_or(DecodeError::SectionLengthMismatch)?;

    let raw = zstd_decompress_bounded(comp, expected_raw)?;
    if raw.len() != expected_raw {
        return Err(DecodeError::SectionLengthMismatch);
    }

    let mut planes = Vec::with_capacity(elem_count);
    if bytes_per_elem == 2 {
        for ch in raw.chunks_exact(2) {
            planes.push(i16::from_le_bytes([ch[0], ch[1]]) as i32);
        }
    } else {
        for ch in raw.chunks_exact(4) {
            planes.push(i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
    }

    let mat_t = build_dct_matrix(bt);
    let mat_8 = build_dct_matrix(8);
    let qstep = quant_step as f64;
    let peak = Tensor3D::peak_for_depth(bit_depth);
    let plane_stride = height * width;
    let mut data = vec![0_i32; voxels];
    let mut blk_coeff = vec![0.0_f64; subbands];
    let mut blk_rec = vec![0.0_f64; subbands];

    let mut block_id = 0_usize;
    let mut prev_dc = 0_i32;
    for gt in 0..nt {
        for gh in 0..nh {
            for gw in 0..nw {
                let dc = prev_dc.wrapping_add(planes[block_id]);
                prev_dc = dc;
                blk_coeff[0] = (dc as f64) * qstep;
                for sb in 1..subbands {
                    blk_coeff[sb] = (planes[sb * num_blocks + block_id] as f64) * qstep;
                }
                block_transform_3d(&blk_coeff, &mut blk_rec, bt, &mat_t, &mat_8, true);

                for lt in 0..bt {
                    let t = gt * bt + lt;
                    if t >= frames {
                        continue;
                    }
                    for lh in 0..8 {
                        let r = gh * 8 + lh;
                        if r >= height {
                            continue;
                        }
                        for lw in 0..8 {
                            let c = gw * 8 + lw;
                            if c >= width {
                                continue;
                            }
                            let val = safe_round_i32(blk_rec[(lt * 8 + lh) * 8 + lw]).clamp(0, peak);
                            data[t * plane_stride + r * width + c] = val;
                        }
                    }
                }
                block_id += 1;
            }
        }
    }

    Ok(Tensor3D {
        frames,
        height,
        width,
        bit_depth,
        data,
    })
}

// ============================================================================
// 4. FramePngLuma: Standard Lossless Single-Channel Grayscale PNG Anchor
// ============================================================================

const FPNG_MAGIC: [u8; 4] = *b"FPNG";

/// Encodes each frame of `tensor` as a standard single-channel Grayscale PNG with adaptive
/// filtering (`BitDepth::Eight` for 8-bit, `BitDepth::Sixteen` big-endian for 12/16-bit).
pub fn encode_frame_png_luma(tensor: &Tensor3D) -> Result<Vec<u8>, EncodeError> {
    tensor.validate()?;
    let plane_stride = tensor.height * tensor.width;
    let mut out = Vec::new();
    out.extend_from_slice(&FPNG_MAGIC);
    out.push(tensor.bit_depth);
    out.extend_from_slice(&(tensor.frames as u32).to_le_bytes());
    out.extend_from_slice(&(tensor.height as u32).to_le_bytes());
    out.extend_from_slice(&(tensor.width as u32).to_le_bytes());

    for t in 0..tensor.frames {
        let slice = &tensor.data[t * plane_stride..(t + 1) * plane_stride];
        let mut frame_png = Vec::new();
        {
            let mut encoder =
                png::Encoder::new(&mut frame_png, tensor.width as u32, tensor.height as u32);
            encoder.set_color(png::ColorType::Grayscale);
            encoder.set_compression(png::Compression::Default);
            encoder.set_adaptive_filter(png::AdaptiveFilterType::Adaptive);
            if tensor.bit_depth == 8 {
                encoder.set_depth(png::BitDepth::Eight);
                let mut writer = encoder
                    .write_header()
                    .map_err(|_| EncodeError::CompressionFailed)?;
                let raw8: Vec<u8> = slice.iter().map(|&v| v as u8).collect();
                writer
                    .write_image_data(&raw8)
                    .map_err(|_| EncodeError::CompressionFailed)?;
            } else {
                encoder.set_depth(png::BitDepth::Sixteen);
                let mut writer = encoder
                    .write_header()
                    .map_err(|_| EncodeError::CompressionFailed)?;
                let mut raw16 = Vec::with_capacity(plane_stride * 2);
                for &v in slice {
                    raw16.extend_from_slice(&(v as u16).to_be_bytes());
                }
                writer
                    .write_image_data(&raw16)
                    .map_err(|_| EncodeError::CompressionFailed)?;
            }
        }
        out.extend_from_slice(&(frame_png.len() as u32).to_le_bytes());
        out.extend_from_slice(&frame_png);
    }
    Ok(out)
}

/// Decodes a `FramePngLuma` byte stream strictly from `&[u8]` using `png::Decoder`.
pub fn decode_frame_png_luma(bytes: &[u8]) -> Result<Tensor3D, DecodeError> {
    if bytes.len() < 17 {
        return Err(DecodeError::TruncatedInput);
    }
    if bytes[0..4] != FPNG_MAGIC {
        return Err(DecodeError::BadMagic);
    }
    let bit_depth = bytes[4];
    let frames = u32::from_le_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]) as usize;
    let height = u32::from_le_bytes([bytes[9], bytes[10], bytes[11], bytes[12]]) as usize;
    let width = u32::from_le_bytes([bytes[13], bytes[14], bytes[15], bytes[16]]) as usize;
    let voxels = validate_dims(frames, height, width, bit_depth)?;
    let peak = Tensor3D::peak_for_depth(bit_depth);
    let plane_stride = height * width;

    let mut pos = 17_usize;
    let mut data = Vec::with_capacity(voxels);
    for _ in 0..frames {
        let next_pos = pos.checked_add(4).ok_or(DecodeError::TruncatedInput)?;
        let len_hdr = bytes.get(pos..next_pos).ok_or(DecodeError::TruncatedInput)?;
        let flen = u32::from_le_bytes([len_hdr[0], len_hdr[1], len_hdr[2], len_hdr[3]]) as usize;
        pos = next_pos;
        let end_pos = pos.checked_add(flen).ok_or(DecodeError::TruncatedInput)?;
        let fslice = bytes.get(pos..end_pos).ok_or(DecodeError::TruncatedInput)?;
        pos = end_pos;

        let decoder = png::Decoder::new(fslice);
        let mut reader = decoder
            .read_info()
            .map_err(|_| DecodeError::DecompressionFailed)?;
        let buf_size = reader.output_buffer_size();
        if buf_size > MAX_DECOMPRESSED_BYTES {
            return Err(DecodeError::SectionLengthMismatch);
        }
        let mut buf = vec![0_u8; buf_size];
        let info = reader
            .next_frame(&mut buf)
            .map_err(|_| DecodeError::DecompressionFailed)?;
        if info.width != (width as u32) || info.height != (height as u32) {
            return Err(DecodeError::InvalidDimensions);
        }
        let frame_bytes = &buf[..info.buffer_size()];
        if bit_depth == 8 {
            if frame_bytes.len() != plane_stride {
                return Err(DecodeError::SectionLengthMismatch);
            }
            for &b in frame_bytes {
                data.push((b as i32).clamp(0, peak));
            }
        } else {
            if frame_bytes.len() != plane_stride * 2 {
                return Err(DecodeError::SectionLengthMismatch);
            }
            for ch in frame_bytes.chunks_exact(2) {
                let v = u16::from_be_bytes([ch[0], ch[1]]) as i32;
                data.push(v.clamp(0, peak));
            }
        }
    }
    if pos != bytes.len() {
        return Err(DecodeError::TrailingBytes);
    }
    Ok(Tensor3D {
        frames,
        height,
        width,
        bit_depth,
        data,
    })
}

// ============================================================================
// 5. FrameJpegLuma: Single-Channel 8-bit Luma JPEG (`jpeg-encoder` + `jpeg-decoder`)
// ============================================================================

const FJPG_MAGIC: [u8; 4] = *b"FJPG";

/// Encodes an 8-bit `tensor` frame-by-frame using single-channel `jpeg_encoder::ColorType::Luma`.
/// Returns `Err(EncodeError::UnsupportedBitDepth)` for 12/16-bit volumes (avoiding unfair bit-shift loss).
pub fn encode_frame_jpeg_luma(tensor: &Tensor3D, quality: u8) -> Result<Vec<u8>, EncodeError> {
    tensor.validate()?;
    if tensor.bit_depth != 8 {
        return Err(EncodeError::UnsupportedBitDepth(tensor.bit_depth));
    }
    if quality == 0 || quality > 100 {
        return Err(EncodeError::InvalidConfig("JPEG quality must be in 1..=100"));
    }
    let plane_stride = tensor.height * tensor.width;
    let mut out = Vec::new();
    out.extend_from_slice(&FJPG_MAGIC);
    out.extend_from_slice(&(tensor.frames as u32).to_le_bytes());
    out.extend_from_slice(&(tensor.height as u32).to_le_bytes());
    out.extend_from_slice(&(tensor.width as u32).to_le_bytes());

    for t in 0..tensor.frames {
        let slice = &tensor.data[t * plane_stride..(t + 1) * plane_stride];
        let raw8: Vec<u8> = slice.iter().map(|&v| v as u8).collect();
        let mut jpg_buf = Vec::new();
        let enc = jpeg_encoder::Encoder::new(&mut jpg_buf, quality);
        enc.encode(
            &raw8,
            tensor.width as u16,
            tensor.height as u16,
            jpeg_encoder::ColorType::Luma,
        )
        .map_err(|_| EncodeError::CompressionFailed)?;
        out.extend_from_slice(&(jpg_buf.len() as u32).to_le_bytes());
        out.extend_from_slice(&jpg_buf);
    }
    Ok(out)
}

/// Decodes a `FrameJpegLuma` byte stream strictly from `&[u8]` using `jpeg_decoder::Decoder`.
pub fn decode_frame_jpeg_luma(bytes: &[u8]) -> Result<Tensor3D, DecodeError> {
    if bytes.len() < 16 {
        return Err(DecodeError::TruncatedInput);
    }
    if bytes[0..4] != FJPG_MAGIC {
        return Err(DecodeError::BadMagic);
    }
    let frames = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let height = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let width = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let voxels = validate_dims(frames, height, width, 8)?;
    let plane_stride = height * width;

    let mut pos = 16_usize;
    let mut data = Vec::with_capacity(voxels);
    for _ in 0..frames {
        let next_pos = pos.checked_add(4).ok_or(DecodeError::TruncatedInput)?;
        let len_hdr = bytes.get(pos..next_pos).ok_or(DecodeError::TruncatedInput)?;
        let flen = u32::from_le_bytes([len_hdr[0], len_hdr[1], len_hdr[2], len_hdr[3]]) as usize;
        pos = next_pos;
        let end_pos = pos.checked_add(flen).ok_or(DecodeError::TruncatedInput)?;
        let fslice = bytes.get(pos..end_pos).ok_or(DecodeError::TruncatedInput)?;
        pos = end_pos;

        let mut dec = jpeg_decoder::Decoder::new(fslice);
        let decoded = dec.decode().map_err(|_| DecodeError::DecompressionFailed)?;
        if let Some(info) = dec.info() {
            if (info.width as usize) != width || (info.height as usize) != height {
                return Err(DecodeError::InvalidDimensions);
            }
        }
        if decoded.len() != plane_stride {
            return Err(DecodeError::SectionLengthMismatch);
        }
        for b in decoded {
            data.push(b as i32);
        }
    }
    if pos != bytes.len() {
        return Err(DecodeError::TrailingBytes);
    }
    Ok(Tensor3D {
        frames,
        height,
        width,
        bit_depth: 8,
        data,
    })
}

// ============================================================================
// 6. DeltaZstd & DeltaFlate2: 3D Spatiotemporal Causal Predictor + Entropy Coding
// ============================================================================

const DZST_MAGIC: [u8; 4] = *b"DZST";
const DFLT_MAGIC: [u8; 4] = *b"DFLT";

fn build_causal_delta_bytes(tensor: &Tensor3D) -> Vec<u8> {
    let frames = tensor.frames;
    let height = tensor.height;
    let width = tensor.width;
    let peak = tensor.peak();
    let plane_stride = height * width;

    let predict = |t: usize, r: usize, c: usize| -> i32 {
        if t > 0 {
            tensor.data[(t - 1) * plane_stride + r * width + c]
        } else {
            match (r > 0, c > 0) {
                (false, false) => 0,
                (false, true) => tensor.data[r * width + (c - 1)],
                (true, false) => tensor.data[(r - 1) * width + c],
                (true, true) => {
                    let left = tensor.data[r * width + (c - 1)];
                    let up = tensor.data[(r - 1) * width + c];
                    let ul = tensor.data[(r - 1) * width + (c - 1)];
                    (left + up - ul).clamp(0, peak)
                }
            }
        }
    };

    if tensor.bit_depth == 8 {
        let mut raw = Vec::with_capacity(tensor.len());
        for t in 0..frames {
            for r in 0..height {
                for c in 0..width {
                    let y = tensor.data[t * plane_stride + r * width + c];
                    let p = predict(t, r, c);
                    raw.push((y.wrapping_sub(p) & 0xFF) as u8);
                }
            }
        }
        raw
    } else {
        let modulus = 1_i32 << (tensor.bit_depth as u32);
        let mask = modulus - 1;
        let mut raw = Vec::with_capacity(tensor.len() * 2);
        for t in 0..frames {
            for r in 0..height {
                for c in 0..width {
                    let y = tensor.data[t * plane_stride + r * width + c];
                    let p = predict(t, r, c);
                    let d = ((y - p) & mask) as u16;
                    raw.extend_from_slice(&d.to_le_bytes());
                }
            }
        }
        raw
    }
}

fn reconstruct_causal_delta(
    raw: &[u8],
    frames: usize,
    height: usize,
    width: usize,
    bit_depth: u8,
) -> Result<Tensor3D, DecodeError> {
    let voxels = frames * height * width;
    let peak = Tensor3D::peak_for_depth(bit_depth);
    let plane_stride = height * width;
    let mut data = vec![0_i32; voxels];

    let predict = |buf: &[i32], t: usize, r: usize, c: usize| -> i32 {
        if t > 0 {
            buf[(t - 1) * plane_stride + r * width + c]
        } else {
            match (r > 0, c > 0) {
                (false, false) => 0,
                (false, true) => buf[r * width + (c - 1)],
                (true, false) => buf[(r - 1) * width + c],
                (true, true) => {
                    let left = buf[r * width + (c - 1)];
                    let up = buf[(r - 1) * width + c];
                    let ul = buf[(r - 1) * width + (c - 1)];
                    (left + up - ul).clamp(0, peak)
                }
            }
        }
    };

    if bit_depth == 8 {
        if raw.len() != voxels {
            return Err(DecodeError::SectionLengthMismatch);
        }
        let mut idx = 0;
        for t in 0..frames {
            for r in 0..height {
                for c in 0..width {
                    let p = predict(&data, t, r, c);
                    data[idx] = (p + (raw[idx] as i32)) & 0xFF;
                    idx += 1;
                }
            }
        }
    } else {
        if raw.len() != voxels * 2 {
            return Err(DecodeError::SectionLengthMismatch);
        }
        let mask = (1_i32 << (bit_depth as u32)) - 1;
        let mut chunks = raw.chunks_exact(2);
        for t in 0..frames {
            for r in 0..height {
                for c in 0..width {
                    let ch = chunks.next().ok_or(DecodeError::TruncatedInput)?;
                    let d = u16::from_le_bytes([ch[0], ch[1]]) as i32;
                    let p = predict(&data, t, r, c);
                    data[t * plane_stride + r * width + c] = (p + d) & mask;
                }
            }
        }
    }

    Ok(Tensor3D {
        frames,
        height,
        width,
        bit_depth,
        data,
    })
}

/// Lossless 3D spatiotemporal causal delta predictor + `zstd` (`SHARED_ZSTD_LEVEL = 3`).
pub fn encode_delta_zstd(tensor: &Tensor3D) -> Result<Vec<u8>, EncodeError> {
    tensor.validate()?;
    let raw = build_causal_delta_bytes(tensor);
    let comp = zstd_compress(&raw)?;
    let mut out = Vec::with_capacity(17 + comp.len());
    out.extend_from_slice(&DZST_MAGIC);
    out.push(tensor.bit_depth);
    out.extend_from_slice(&(tensor.frames as u32).to_le_bytes());
    out.extend_from_slice(&(tensor.height as u32).to_le_bytes());
    out.extend_from_slice(&(tensor.width as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

/// Decodes a `DeltaZstd` stream strictly from `&[u8]`.
pub fn decode_delta_zstd(bytes: &[u8]) -> Result<Tensor3D, DecodeError> {
    if bytes.len() < 17 {
        return Err(DecodeError::TruncatedInput);
    }
    if bytes[0..4] != DZST_MAGIC {
        return Err(DecodeError::BadMagic);
    }
    let bit_depth = bytes[4];
    let frames = u32::from_le_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]) as usize;
    let height = u32::from_le_bytes([bytes[9], bytes[10], bytes[11], bytes[12]]) as usize;
    let width = u32::from_le_bytes([bytes[13], bytes[14], bytes[15], bytes[16]]) as usize;
    let voxels = validate_dims(frames, height, width, bit_depth)?;
    let expected = if bit_depth == 8 { voxels } else { voxels * 2 };
    let raw = zstd_decompress_bounded(&bytes[17..], expected)?;
    reconstruct_causal_delta(&raw, frames, height, width, bit_depth)
}

/// Lossless 3D spatiotemporal causal delta predictor + `flate2` (zlib default level).
pub fn encode_delta_flate2(tensor: &Tensor3D) -> Result<Vec<u8>, EncodeError> {
    tensor.validate()?;
    let raw = build_causal_delta_bytes(tensor);
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&raw)
        .map_err(|_| EncodeError::CompressionFailed)?;
    let comp = enc.finish().map_err(|_| EncodeError::CompressionFailed)?;

    let mut out = Vec::with_capacity(17 + comp.len());
    out.extend_from_slice(&DFLT_MAGIC);
    out.push(tensor.bit_depth);
    out.extend_from_slice(&(tensor.frames as u32).to_le_bytes());
    out.extend_from_slice(&(tensor.height as u32).to_le_bytes());
    out.extend_from_slice(&(tensor.width as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

/// Decodes a `DeltaFlate2` stream strictly from `&[u8]`.
pub fn decode_delta_flate2(bytes: &[u8]) -> Result<Tensor3D, DecodeError> {
    if bytes.len() < 17 {
        return Err(DecodeError::TruncatedInput);
    }
    if bytes[0..4] != DFLT_MAGIC {
        return Err(DecodeError::BadMagic);
    }
    let bit_depth = bytes[4];
    let frames = u32::from_le_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]) as usize;
    let height = u32::from_le_bytes([bytes[9], bytes[10], bytes[11], bytes[12]]) as usize;
    let width = u32::from_le_bytes([bytes[13], bytes[14], bytes[15], bytes[16]]) as usize;
    let voxels = validate_dims(frames, height, width, bit_depth)?;
    let expected = if bit_depth == 8 { voxels } else { voxels * 2 };
    if expected > MAX_DECOMPRESSED_BYTES {
        return Err(DecodeError::SectionLengthMismatch);
    }
    let dec = ZlibDecoder::new(&bytes[17..]);
    let mut raw = Vec::with_capacity(expected.min(65_536));
    dec.take((expected as u64) + 1)
        .read_to_end(&mut raw)
        .map_err(|_| DecodeError::DecompressionFailed)?;
    if raw.len() > expected {
        return Err(DecodeError::SectionLengthMismatch);
    }
    reconstruct_causal_delta(&raw, frames, height, width, bit_depth)
}
