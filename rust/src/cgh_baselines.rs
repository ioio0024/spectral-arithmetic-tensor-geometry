//! Fair single-threaded `--release` CGH baseline codecs with genuine `&[u8]` serialization
//! and isolated `&[u8]` deserialization.
//!
//! Baselines included:
//! 1. `CartesianReImBlockDct3D`: 2-channel (`cos`, `sin`) 14-bit fixed-point `bt x 8 x 8` 3D Block-DCT
//!    + subband plane grouping + DC DPCM + `zstd` (level 3) + `atan2` phase recovery. Standard
//!    branch-cut-free complex wavefield transform baseline in digital holography.
//! 2. `WrappedPhaseBlockDct3D`: Direct `bt x 8 x 8` 3D Block-DCT on raw wrapped integer phase `Y`
//!    + subband plane grouping + DC DPCM + `zstd` (level 3).
//! 3. `CircularMicDpcm3DZstd`: Closed-loop 3D spatiotemporal circular-residual DPCM (`W_M` principal
//!    modular difference, strictly lossless at `q_step == 1` for arbitrary integer `modulus`) + `zstd` (level 3).
//! 4. `FramePngLumaCgh`: Lossless single-channel Grayscale PNG per frame (`8-bit` for `M <= 256`,
//!    `16-bit` big-endian for `256 < M <= 65536`) preserving `modulus` and `slm_stroke_2pi_ratio`.

use crate::cgh_wavefield::{CghHologram, MAX_CGH_MODULUS};
use crate::decompose::wrap_principal_diff;
use crate::spectral::safe_round_i32;
use crate::{
    DecodeError, EncodeError, MAX_DECOMPRESSED_BYTES, MAX_DIM, MAX_FRAMES, MAX_VOXELS,
    SHARED_ZSTD_LEVEL,
};
use std::f64::consts::PI;
use std::io::Read;

const REIM_SCALE: f64 = 16384.0;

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

fn validate_cgh_header_fields(
    frames: usize,
    height: usize,
    width: usize,
    modulus: i32,
    slm_stroke_2pi_ratio: f32,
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
    if modulus < 2 || modulus > MAX_CGH_MODULUS {
        return Err(DecodeError::InvalidDimensions);
    }
    if !slm_stroke_2pi_ratio.is_finite()
        || slm_stroke_2pi_ratio <= 0.0
        || slm_stroke_2pi_ratio > 10.0
    {
        return Err(DecodeError::NonFiniteQuantStep);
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

fn encode_scalar_vol_bdct_planes(
    vol: &[f64],
    frames: usize,
    height: usize,
    width: usize,
    bt: usize,
    quant_step: f32,
) -> (Vec<u8>, bool) {
    let nt = (frames + bt - 1) / bt;
    let nh = (height + 7) / 8;
    let nw = (width + 7) / 8;
    let num_blocks = nt * nh * nw;
    let subbands = bt * 64;
    let mat_t = build_dct_matrix(bt);
    let mat_8 = build_dct_matrix(8);
    let qstep = quant_step as f64;
    let plane_stride = height * width;

    let mut planes = vec![0_i32; subbands * num_blocks];
    let mut blk_in = vec![0.0_f64; subbands];
    let mut blk_coeff = vec![0.0_f64; subbands];
    let mut block_id = 0_usize;
    let mut prev_dc = 0_i32;

    for gt in 0..nt {
        for gh in 0..nh {
            for gw in 0..nw {
                for lt in 0..bt {
                    let t = (gt * bt + lt).min(frames - 1);
                    for lh in 0..8 {
                        let r = (gh * 8 + lh).min(height - 1);
                        for lw in 0..8 {
                            let c = (gw * 8 + lw).min(width - 1);
                            blk_in[(lt * 8 + lh) * 8 + lw] =
                                vol[t * plane_stride + r * width + c];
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

    let fits_i16 = planes
        .iter()
        .all(|&v| v >= (i16::MIN as i32) && v <= (i16::MAX as i32));
    let mut raw = Vec::with_capacity(planes.len() * if fits_i16 { 2 } else { 4 });
    if fits_i16 {
        for &v in &planes {
            raw.extend_from_slice(&(v as i16).to_le_bytes());
        }
    } else {
        for &v in &planes {
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    (raw, fits_i16)
}

fn decode_scalar_vol_bdct_planes(
    raw: &[u8],
    fits_i16: bool,
    frames: usize,
    height: usize,
    width: usize,
    bt: usize,
    quant_step: f32,
) -> Result<Vec<f64>, DecodeError> {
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
    let bpe = if fits_i16 { 2_usize } else { 4_usize };
    let expected = elem_count
        .checked_mul(bpe)
        .ok_or(DecodeError::SectionLengthMismatch)?;
    if raw.len() != expected {
        return Err(DecodeError::SectionLengthMismatch);
    }

    let mut planes = Vec::with_capacity(elem_count);
    if fits_i16 {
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
    let plane_stride = height * width;
    let mut out = vec![0.0_f64; frames * height * width];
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
                            out[t * plane_stride + r * width + c] =
                                blk_rec[(lt * 8 + lh) * 8 + lw];
                        }
                    }
                }
                block_id += 1;
            }
        }
    }
    Ok(out)
}

// ============================================================================
// 1. CartesianReImBlockDct3D: 2-Channel (cos, sin) 3D Block-DCT + zstd + atan2
// ============================================================================

const CREI_MAGIC: [u8; 4] = *b"CREI";
const CREI_HDR_LEN: usize = 40;

/// Encodes `cgh` by mapping nominal phase `theta = 2*pi * y / M` onto 2-channel Cartesian phasor
/// components `(16384 * cos(theta), 16384 * sin(theta))`, compressing both volumes via `bt x 8 x 8`
/// 3D Block-DCT (`quant_step`) and `zstd` (`SHARED_ZSTD_LEVEL = 3`).
pub fn encode_cgh_cartesian_re_im_bdct(
    cgh: &CghHologram,
    quant_step: f32,
) -> Result<Vec<u8>, EncodeError> {
    cgh.validate()?;
    if !quant_step.is_finite() || quant_step <= 0.0 || quant_step > 1.0e7 {
        return Err(EncodeError::InvalidConfig("invalid quant_step"));
    }
    let bt = if cgh.frames >= 8 { 8 } else { cgh.frames };
    let total = cgh.len();
    let m_f = cgh.modulus as f64;
    let mut re_vol = Vec::with_capacity(total);
    let mut im_vol = Vec::with_capacity(total);
    for &y in &cgh.phase {
        let ang = 2.0 * PI * (y as f64) / m_f;
        re_vol.push(REIM_SCALE * ang.cos());
        im_vol.push(REIM_SCALE * ang.sin());
    }

    let (raw_re, i16_re) = encode_scalar_vol_bdct_planes(
        &re_vol,
        cgh.frames,
        cgh.height,
        cgh.width,
        bt,
        quant_step,
    );
    let (raw_im, i16_im) = encode_scalar_vol_bdct_planes(
        &im_vol,
        cgh.frames,
        cgh.height,
        cgh.width,
        bt,
        quant_step,
    );

    let mut combined = Vec::with_capacity(raw_re.len() + raw_im.len());
    combined.extend_from_slice(&raw_re);
    combined.extend_from_slice(&raw_im);
    let comp = zstd_compress(&combined)?;

    let flags = (if i16_re { 0x01 } else { 0 }) | (if i16_im { 0x02 } else { 0 });
    let mut out = Vec::with_capacity(CREI_HDR_LEN + comp.len());
    out.extend_from_slice(&CREI_MAGIC); // 0..4
    out.push(flags); // 4
    out.push(bt as u8); // 5
    out.extend_from_slice(&0_u16.to_le_bytes()); // 6..8
    out.extend_from_slice(&(cgh.frames as u32).to_le_bytes()); // 8..12
    out.extend_from_slice(&(cgh.height as u32).to_le_bytes()); // 12..16
    out.extend_from_slice(&(cgh.width as u32).to_le_bytes()); // 16..20
    out.extend_from_slice(&cgh.modulus.to_le_bytes()); // 20..24
    out.extend_from_slice(&cgh.slm_stroke_2pi_ratio.to_le_bytes()); // 24..28
    out.extend_from_slice(&quant_step.to_le_bytes()); // 28..32
    out.extend_from_slice(&(comp.len() as u32).to_le_bytes()); // 32..36
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&out);
    hasher.update(&comp);
    out.extend_from_slice(&hasher.finalize().to_le_bytes()); // 36..40
    out.extend_from_slice(&comp);
    Ok(out)
}

/// Decodes a `CartesianReImBlockDct3D` stream strictly from `&[u8]` via `atan2(im, re)`.
pub fn decode_cgh_cartesian_re_im_bdct(bytes: &[u8]) -> Result<CghHologram, DecodeError> {
    let hdr = bytes
        .get(0..CREI_HDR_LEN)
        .ok_or(DecodeError::TruncatedInput)?;
    if hdr[0..4] != CREI_MAGIC {
        return Err(DecodeError::BadMagic);
    }
    let flags = hdr[4];
    if (flags & !0x03) != 0 || u16::from_le_bytes([hdr[6], hdr[7]]) != 0 {
        return Err(DecodeError::InvalidFlags(flags));
    }
    let bt = hdr[5] as usize;
    let frames = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    let height = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    let width = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
    let modulus = i32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
    let slm_stroke_2pi_ratio = f32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);
    let total = validate_cgh_header_fields(frames, height, width, modulus, slm_stroke_2pi_ratio)?;
    if bt == 0 || bt > 8 || bt > frames {
        return Err(DecodeError::InvalidSpectralParams);
    }
    let quant_step = f32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]);
    if !quant_step.is_finite() || quant_step <= 0.0 || quant_step > 1.0e7 {
        return Err(DecodeError::NonFiniteQuantStep);
    }
    let comp_len = u32::from_le_bytes([hdr[32], hdr[33], hdr[34], hdr[35]]) as usize;
    let expected_crc = u32::from_le_bytes([hdr[36], hdr[37], hdr[38], hdr[39]]);
    let end = CREI_HDR_LEN
        .checked_add(comp_len)
        .ok_or(DecodeError::SectionLengthMismatch)?;
    if end < bytes.len() {
        return Err(DecodeError::TrailingBytes);
    }
    if end > bytes.len() {
        return Err(DecodeError::TruncatedInput);
    }
    let comp = &bytes[CREI_HDR_LEN..end];
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&hdr[0..36]);
    hasher.update(comp);
    if hasher.finalize() != expected_crc {
        return Err(DecodeError::ChecksumMismatch);
    }

    let nt = (frames + bt - 1) / bt;
    let nh = (height + 7) / 8;
    let nw = (width + 7) / 8;
    let elem_per_ch = (bt * 64)
        .checked_mul(nt)
        .and_then(|v| v.checked_mul(nh))
        .and_then(|v| v.checked_mul(nw))
        .ok_or(DecodeError::InvalidDimensions)?;
    let i16_re = (flags & 0x01) != 0;
    let i16_im = (flags & 0x02) != 0;
    let re_bytes = elem_per_ch
        .checked_mul(if i16_re { 2 } else { 4 })
        .ok_or(DecodeError::SectionLengthMismatch)?;
    let im_bytes = elem_per_ch
        .checked_mul(if i16_im { 2 } else { 4 })
        .ok_or(DecodeError::SectionLengthMismatch)?;
    let expected_raw = re_bytes
        .checked_add(im_bytes)
        .ok_or(DecodeError::SectionLengthMismatch)?;
    let raw = zstd_decompress_bounded(comp, expected_raw)?;
    if raw.len() != expected_raw {
        return Err(DecodeError::SectionLengthMismatch);
    }

    let re_vol = decode_scalar_vol_bdct_planes(
        &raw[..re_bytes],
        i16_re,
        frames,
        height,
        width,
        bt,
        quant_step,
    )?;
    let im_vol = decode_scalar_vol_bdct_planes(
        &raw[re_bytes..],
        i16_im,
        frames,
        height,
        width,
        bt,
        quant_step,
    )?;

    let m_f = modulus as f64;
    let mod64 = modulus as i64;
    let mut phase = Vec::with_capacity(total);
    for (&re, &im) in re_vol.iter().zip(im_vol.iter()) {
        let mut ang = im.atan2(re);
        if ang < 0.0 {
            ang += 2.0 * PI;
        }
        let y_round = (ang * m_f / (2.0 * PI)).round() as i64;
        phase.push((y_round.rem_euclid(mod64)) as i32);
    }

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
// 2. WrappedPhaseBlockDct3D: Direct 3D Block-DCT on Raw Wrapped Phase `Y`
// ============================================================================

const CWBD_MAGIC: [u8; 4] = *b"CWBD";
const CWBD_HDR_LEN: usize = 40;

/// Encodes raw wrapped integer commands `cgh.phase` directly with `bt x 8 x 8` 3D Block-DCT + `zstd`.
pub fn encode_cgh_wrapped_bdct(cgh: &CghHologram, quant_step: f32) -> Result<Vec<u8>, EncodeError> {
    cgh.validate()?;
    if !quant_step.is_finite() || quant_step <= 0.0 || quant_step > 1.0e7 {
        return Err(EncodeError::InvalidConfig("invalid quant_step"));
    }
    let bt = if cgh.frames >= 8 { 8 } else { cgh.frames };
    let vol: Vec<f64> = cgh.phase.iter().map(|&y| y as f64).collect();
    let (raw, fits_i16) = encode_scalar_vol_bdct_planes(
        &vol,
        cgh.frames,
        cgh.height,
        cgh.width,
        bt,
        quant_step,
    );
    let comp = zstd_compress(&raw)?;
    let flags = if fits_i16 { 0x01_u8 } else { 0_u8 };

    let mut out = Vec::with_capacity(CWBD_HDR_LEN + comp.len());
    out.extend_from_slice(&CWBD_MAGIC);
    out.push(flags);
    out.push(bt as u8);
    out.extend_from_slice(&0_u16.to_le_bytes());
    out.extend_from_slice(&(cgh.frames as u32).to_le_bytes());
    out.extend_from_slice(&(cgh.height as u32).to_le_bytes());
    out.extend_from_slice(&(cgh.width as u32).to_le_bytes());
    out.extend_from_slice(&cgh.modulus.to_le_bytes());
    out.extend_from_slice(&cgh.slm_stroke_2pi_ratio.to_le_bytes());
    out.extend_from_slice(&quant_step.to_le_bytes());
    out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&out);
    hasher.update(&comp);
    out.extend_from_slice(&hasher.finalize().to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

/// Decodes a `WrappedPhaseBlockDct3D` stream strictly from `&[u8]`.
pub fn decode_cgh_wrapped_bdct(bytes: &[u8]) -> Result<CghHologram, DecodeError> {
    let hdr = bytes
        .get(0..CWBD_HDR_LEN)
        .ok_or(DecodeError::TruncatedInput)?;
    if hdr[0..4] != CWBD_MAGIC {
        return Err(DecodeError::BadMagic);
    }
    let flags = hdr[4];
    if (flags & !0x01) != 0 || u16::from_le_bytes([hdr[6], hdr[7]]) != 0 {
        return Err(DecodeError::InvalidFlags(flags));
    }
    let bt = hdr[5] as usize;
    let frames = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    let height = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    let width = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
    let modulus = i32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
    let slm_stroke_2pi_ratio = f32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);
    let _total = validate_cgh_header_fields(frames, height, width, modulus, slm_stroke_2pi_ratio)?;
    if bt == 0 || bt > 8 || bt > frames {
        return Err(DecodeError::InvalidSpectralParams);
    }
    let quant_step = f32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]);
    if !quant_step.is_finite() || quant_step <= 0.0 || quant_step > 1.0e7 {
        return Err(DecodeError::NonFiniteQuantStep);
    }
    let comp_len = u32::from_le_bytes([hdr[32], hdr[33], hdr[34], hdr[35]]) as usize;
    let expected_crc = u32::from_le_bytes([hdr[36], hdr[37], hdr[38], hdr[39]]);
    let end = CWBD_HDR_LEN
        .checked_add(comp_len)
        .ok_or(DecodeError::SectionLengthMismatch)?;
    if end < bytes.len() {
        return Err(DecodeError::TrailingBytes);
    }
    if end > bytes.len() {
        return Err(DecodeError::TruncatedInput);
    }
    let comp = &bytes[CWBD_HDR_LEN..end];
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&hdr[0..36]);
    hasher.update(comp);
    if hasher.finalize() != expected_crc {
        return Err(DecodeError::ChecksumMismatch);
    }

    let nt = (frames + bt - 1) / bt;
    let nh = (height + 7) / 8;
    let nw = (width + 7) / 8;
    let fits_i16 = (flags & 0x01) != 0;
    let expected_raw = (bt * 64)
        .checked_mul(nt)
        .and_then(|v| v.checked_mul(nh))
        .and_then(|v| v.checked_mul(nw))
        .and_then(|v| v.checked_mul(if fits_i16 { 2 } else { 4 }))
        .ok_or(DecodeError::SectionLengthMismatch)?;
    let raw = zstd_decompress_bounded(comp, expected_raw)?;
    let rec = decode_scalar_vol_bdct_planes(
        &raw,
        fits_i16,
        frames,
        height,
        width,
        bt,
        quant_step,
    )?;
    let peak = modulus - 1;
    let phase = rec
        .into_iter()
        .map(|v| safe_round_i32(v).clamp(0, peak))
        .collect();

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
// 3. CircularMicDpcm3DZstd: Closed-Loop 3D Circular DPCM (`q_step = 1` Lossless)
// ============================================================================

const CDPC_MAGIC: [u8; 4] = *b"CDPC";
const CDPC_HDR_LEN: usize = 40;

#[inline]
fn zigzag_u16(v: i16) -> u16 {
    ((v as u16) << 1) ^ ((v >> 15) as u16)
}

#[inline]
fn unzigzag_i16(u: u16) -> i16 {
    ((u >> 1) as i16) ^ (-((u & 1) as i16))
}

#[inline]
fn circular_predict_cgh(
    rec: &[i32],
    t: usize,
    r: usize,
    c: usize,
    height: usize,
    width: usize,
    modulus: i32,
) -> i32 {
    let plane_stride = height * width;
    if t > 0 {
        rec[(t - 1) * plane_stride + r * width + c]
    } else {
        match (r > 0, c > 0) {
            (false, false) => 0,
            (false, true) => rec[r * width + (c - 1)],
            (true, false) => rec[(r - 1) * width + c],
            (true, true) => {
                let left = rec[r * width + (c - 1)];
                let up = rec[(r - 1) * width + c];
                let ul = rec[(r - 1) * width + (c - 1)];
                // Circular predictor `left + W_M(up - ul) mod M` avoids wrap-seam distortion!
                let step = wrap_principal_diff(up - ul, modulus);
                ((left as i64) + (step as i64)).rem_euclid(modulus as i64) as i32
            }
        }
    }
}

/// Closed-loop 3D spatiotemporal circular-predictor DPCM + `zstd` (`SHARED_ZSTD_LEVEL = 3`).
/// Strictly bit-exact lossless when `q_step == 1` for arbitrary integer `modulus in 2..=65536`.
pub fn encode_cgh_circular_dpcm_zstd(
    cgh: &CghHologram,
    q_step: i32,
) -> Result<Vec<u8>, EncodeError> {
    cgh.validate()?;
    if q_step < 1 || q_step > (cgh.modulus / 2).max(1) {
        return Err(EncodeError::InvalidConfig(
            "CircularMicDpcm3DZstd q_step must lie in 1..=max(1, modulus/2)",
        ));
    }
    let total = cgh.len();
    let mut rec = vec![0_i32; total];
    let mut q_res = Vec::with_capacity(total);
    let plane_stride = cgh.height * cgh.width;
    let mod64 = cgh.modulus as i64;

    for t in 0..cgh.frames {
        for r in 0..cgh.height {
            for c in 0..cgh.width {
                let idx = t * plane_stride + r * cgh.width + c;
                let pred = circular_predict_cgh(
                    &rec,
                    t,
                    r,
                    c,
                    cgh.height,
                    cgh.width,
                    cgh.modulus,
                );
                let diff = wrap_principal_diff(cgh.phase[idx] - pred, cgh.modulus);
                let q = if q_step == 1 {
                    diff
                } else {
                    safe_round_i32((diff as f64) / (q_step as f64))
                };
                let dq = (q as i64) * (q_step as i64);
                rec[idx] = ((pred as i64) + dq).rem_euclid(mod64) as i32;
                let zz = zigzag_u16(q.clamp(i16::MIN as i32, i16::MAX as i32) as i16);
                q_res.push(zz);
            }
        }
    }

    let fits_u8 = q_res.iter().all(|&u| u <= 255);
    let mut raw = Vec::with_capacity(total * if fits_u8 { 1 } else { 2 });
    if fits_u8 {
        for &u in &q_res {
            raw.push(u as u8);
        }
    } else {
        for &u in &q_res {
            raw.extend_from_slice(&u.to_le_bytes());
        }
    }
    let comp = zstd_compress(&raw)?;
    let flags = if fits_u8 { 0x01_u8 } else { 0_u8 };

    let mut out = Vec::with_capacity(CDPC_HDR_LEN + comp.len());
    out.extend_from_slice(&CDPC_MAGIC);
    out.push(flags);
    out.extend_from_slice(&[0_u8; 3]);
    out.extend_from_slice(&(cgh.frames as u32).to_le_bytes());
    out.extend_from_slice(&(cgh.height as u32).to_le_bytes());
    out.extend_from_slice(&(cgh.width as u32).to_le_bytes());
    out.extend_from_slice(&cgh.modulus.to_le_bytes());
    out.extend_from_slice(&cgh.slm_stroke_2pi_ratio.to_le_bytes());
    out.extend_from_slice(&q_step.to_le_bytes());
    out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&out);
    hasher.update(&comp);
    out.extend_from_slice(&hasher.finalize().to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

/// Decodes a `CircularMicDpcm3DZstd` stream strictly from `&[u8]`.
pub fn decode_cgh_circular_dpcm_zstd(bytes: &[u8]) -> Result<CghHologram, DecodeError> {
    let hdr = bytes
        .get(0..CDPC_HDR_LEN)
        .ok_or(DecodeError::TruncatedInput)?;
    if hdr[0..4] != CDPC_MAGIC {
        return Err(DecodeError::BadMagic);
    }
    let flags = hdr[4];
    if (flags & !0x01) != 0 || hdr[5..8] != [0, 0, 0] {
        return Err(DecodeError::InvalidFlags(flags));
    }
    let frames = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    let height = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    let width = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
    let modulus = i32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
    let slm_stroke_2pi_ratio = f32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);
    let total = validate_cgh_header_fields(frames, height, width, modulus, slm_stroke_2pi_ratio)?;
    let q_step = i32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]);
    if q_step < 1 || q_step > (modulus / 2).max(1) {
        return Err(DecodeError::InvalidSpectralParams);
    }
    let comp_len = u32::from_le_bytes([hdr[32], hdr[33], hdr[34], hdr[35]]) as usize;
    let expected_crc = u32::from_le_bytes([hdr[36], hdr[37], hdr[38], hdr[39]]);
    let end = CDPC_HDR_LEN
        .checked_add(comp_len)
        .ok_or(DecodeError::SectionLengthMismatch)?;
    if end < bytes.len() {
        return Err(DecodeError::TrailingBytes);
    }
    if end > bytes.len() {
        return Err(DecodeError::TruncatedInput);
    }
    let comp = &bytes[CDPC_HDR_LEN..end];
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&hdr[0..36]);
    hasher.update(comp);
    if hasher.finalize() != expected_crc {
        return Err(DecodeError::ChecksumMismatch);
    }

    let fits_u8 = (flags & 0x01) != 0;
    let expected_raw = total
        .checked_mul(if fits_u8 { 1 } else { 2 })
        .ok_or(DecodeError::SectionLengthMismatch)?;
    let raw = zstd_decompress_bounded(comp, expected_raw)?;
    if raw.len() != expected_raw {
        return Err(DecodeError::SectionLengthMismatch);
    }

    let mut phase = vec![0_i32; total];
    let plane_stride = height * width;
    let mod64 = modulus as i64;
    for t in 0..frames {
        for r in 0..height {
            for c in 0..width {
                let idx = t * plane_stride + r * width + c;
                let zz = if fits_u8 {
                    raw[idx] as u16
                } else {
                    u16::from_le_bytes([raw[2 * idx], raw[2 * idx + 1]])
                };
                let q = unzigzag_i16(zz) as i64;
                let pred = circular_predict_cgh(&phase, t, r, c, height, width, modulus) as i64;
                phase[idx] = (pred + q * (q_step as i64)).rem_euclid(mod64) as i32;
            }
        }
    }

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
// 4. FramePngLumaCgh: Lossless Single-Channel Grayscale PNG Anchor
// ============================================================================

const CPNG_MAGIC: [u8; 4] = *b"CPNG";
const CPNG_HDR_LEN: usize = 32;

/// Encodes each frame of `cgh` as a lossless single-channel Grayscale PNG (`8-bit` when
/// `modulus <= 256`, `16-bit` big-endian when `256 < modulus <= 65536`).
pub fn encode_cgh_frame_png(cgh: &CghHologram) -> Result<Vec<u8>, EncodeError> {
    cgh.validate()?;
    let plane_stride = cgh.height * cgh.width;
    let use_8bit = cgh.modulus <= 256;
    let mut payload = Vec::new();

    for t in 0..cgh.frames {
        let slice = &cgh.phase[t * plane_stride..(t + 1) * plane_stride];
        let mut frame_png = Vec::new();
        {
            let mut encoder =
                png::Encoder::new(&mut frame_png, cgh.width as u32, cgh.height as u32);
            encoder.set_color(png::ColorType::Grayscale);
            encoder.set_compression(png::Compression::Default);
            encoder.set_adaptive_filter(png::AdaptiveFilterType::Adaptive);
            if use_8bit {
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
        payload.extend_from_slice(&(frame_png.len() as u32).to_le_bytes());
        payload.extend_from_slice(&frame_png);
    }

    let mut out = Vec::with_capacity(CPNG_HDR_LEN + payload.len());
    out.extend_from_slice(&CPNG_MAGIC); // 0..4
    out.extend_from_slice(&(cgh.frames as u32).to_le_bytes()); // 4..8
    out.extend_from_slice(&(cgh.height as u32).to_le_bytes()); // 8..12
    out.extend_from_slice(&(cgh.width as u32).to_le_bytes()); // 12..16
    out.extend_from_slice(&cgh.modulus.to_le_bytes()); // 16..20
    out.extend_from_slice(&cgh.slm_stroke_2pi_ratio.to_le_bytes()); // 20..24
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes()); // 24..28
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&out);
    hasher.update(&payload);
    out.extend_from_slice(&hasher.finalize().to_le_bytes()); // 28..32
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Decodes a `FramePngLumaCgh` stream strictly from `&[u8]`.
pub fn decode_cgh_frame_png(bytes: &[u8]) -> Result<CghHologram, DecodeError> {
    let hdr = bytes
        .get(0..CPNG_HDR_LEN)
        .ok_or(DecodeError::TruncatedInput)?;
    if hdr[0..4] != CPNG_MAGIC {
        return Err(DecodeError::BadMagic);
    }
    let frames = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    let height = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    let width = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    let modulus = i32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
    let slm_stroke_2pi_ratio = f32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
    let voxels = validate_cgh_header_fields(frames, height, width, modulus, slm_stroke_2pi_ratio)?;
    let payload_len = u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]) as usize;
    let expected_crc = u32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]);

    let end = CPNG_HDR_LEN
        .checked_add(payload_len)
        .ok_or(DecodeError::SectionLengthMismatch)?;
    if end < bytes.len() {
        return Err(DecodeError::TrailingBytes);
    }
    if end > bytes.len() {
        return Err(DecodeError::TruncatedInput);
    }
    let payload = &bytes[CPNG_HDR_LEN..end];
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&hdr[0..28]);
    hasher.update(payload);
    if hasher.finalize() != expected_crc {
        return Err(DecodeError::ChecksumMismatch);
    }

    let use_8bit = modulus <= 256;
    let plane_stride = height * width;
    let mut pos = 0_usize;
    let mut phase = Vec::with_capacity(voxels);

    for _ in 0..frames {
        let next_pos = pos.checked_add(4).ok_or(DecodeError::TruncatedInput)?;
        let len_hdr = payload.get(pos..next_pos).ok_or(DecodeError::TruncatedInput)?;
        let flen = u32::from_le_bytes([len_hdr[0], len_hdr[1], len_hdr[2], len_hdr[3]]) as usize;
        pos = next_pos;
        let end_pos = pos.checked_add(flen).ok_or(DecodeError::TruncatedInput)?;
        let fslice = payload.get(pos..end_pos).ok_or(DecodeError::TruncatedInput)?;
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
        if (info.width as usize) != width || (info.height as usize) != height {
            return Err(DecodeError::InvalidDimensions);
        }
        let frame_bytes = &buf[..info.buffer_size()];
        if use_8bit {
            if frame_bytes.len() != plane_stride {
                return Err(DecodeError::SectionLengthMismatch);
            }
            for &b in frame_bytes {
                let v = b as i32;
                if v >= modulus {
                    return Err(DecodeError::CarryIndexOutOfBounds);
                }
                phase.push(v);
            }
        } else {
            if frame_bytes.len() != plane_stride * 2 {
                return Err(DecodeError::SectionLengthMismatch);
            }
            for ch in frame_bytes.chunks_exact(2) {
                let v = u16::from_be_bytes([ch[0], ch[1]]) as i32;
                if v >= modulus {
                    return Err(DecodeError::CarryIndexOutOfBounds);
                }
                phase.push(v);
            }
        }
    }
    if pos != payload.len() {
        return Err(DecodeError::TrailingBytes);
    }

    Ok(CghHologram {
        frames,
        height,
        width,
        modulus,
        slm_stroke_2pi_ratio,
        phase,
    })
}
