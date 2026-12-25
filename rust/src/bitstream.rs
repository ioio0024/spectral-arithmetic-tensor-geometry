//! Self-contained `.satg` binary wire format and hardened isolated decoder.
//!
//! Security & Isolation Invariants:
//! - Zero `std::fs`, `std::net`, `std::env`, or oracle access.
//! - All multi-dimensional sizes checked with `checked_mul` against `MAX_VOXELS` BEFORE allocation.
//! - `zstd` decompression strictly bounded via `std::io::Read::take(max_bytes + 1)` to defeat
//!   decompression bombs.
//! - Strict IEEE-754 finite checks on `quant_step`, strictly monotonic sparse carry index checks,
//!   checked integer arithmetic on reconstruction, trailing-byte rejection, and CRC32 verification.

use crate::decompose::{blind_unwrap_3d, extract_sparse_carries, SparseCarryEntry};
use crate::spectral::{decode_spectral_layer, encode_spectral_layer, validate_tucker_complexity};
use crate::{
    compute_bpp, DecodeError, EncodeConfig, EncodeError, JumpPolicy, SpectralMode, Tensor3D,
    MAX_DECOMPRESSED_BYTES, MAX_DIM, MAX_FRAMES, MAX_VOXELS, SHARED_ZSTD_LEVEL,
};
use std::io::Read;

const MAGIC: [u8; 4] = *b"SATG";
const WIRE_VERSION: u8 = 0x02;
const HEADER_LEN: usize = 44;

const FLAG_HAS_CARRY: u8 = 0x01;
const FLAG_MODE_TUCKER: u8 = 0x02;
const ALLOWED_FLAGS_MASK: u8 = 0x03;

fn compress_zstd(raw: &[u8]) -> Result<Vec<u8>, EncodeError> {
    zstd::stream::encode_all(raw, SHARED_ZSTD_LEVEL).map_err(|_| EncodeError::CompressionFailed)
}

fn decompress_zstd_bounded(compressed: &[u8], max_expected: usize) -> Result<Vec<u8>, DecodeError> {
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

/// Shared exact i64 quotient-carry reconstruction used identically by encoder and decoder.
/// Rejects forged carries whose unclamped value overflows `i32` (`CarryArithmeticOverflow`).
#[inline]
pub fn reconstruct_voxel_with_carry_checked(
    uh: i32,
    dk: i32,
    modulus: i32,
    peak: i32,
) -> Result<i32, DecodeError> {
    if modulus <= 0 || peak < 0 {
        return Err(DecodeError::InvalidJumpExponent(0));
    }
    let mod64 = modulus as i64;
    let k_pred = (uh as i64).div_euclid(mod64);
    let k_total = k_pred
        .checked_add(dk as i64)
        .ok_or(DecodeError::CarryArithmeticOverflow)?;
    let jump = mod64
        .checked_mul(k_total)
        .ok_or(DecodeError::CarryArithmeticOverflow)?;
    let y_unclamped = (uh as i64)
        .checked_sub(jump)
        .ok_or(DecodeError::CarryArithmeticOverflow)?;
    if y_unclamped < (i32::MIN as i64) || y_unclamped > (i32::MAX as i64) {
        return Err(DecodeError::CarryArithmeticOverflow);
    }
    Ok((y_unclamped as i32).clamp(0, peak))
}

fn read_uvarint(bytes: &[u8], pos: &mut usize) -> Result<u32, DecodeError> {
    let mut result = 0_u32;
    let mut shift = 0_u32;
    for step in 0..5_usize {
        let &b = bytes.get(*pos).ok_or(DecodeError::TruncatedInput)?;
        *pos += 1;
        if step > 0 && b == 0 {
            // Reject non-canonical overlong varint padding (e.g. `0x80 0x00`).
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

fn serialize_sparse_carries(entries: &[SparseCarryEntry]) -> Vec<u8> {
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

fn deserialize_sparse_carries(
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
        entries.push(SparseCarryEntry { index: idx, delta_k });
        next_allowed = idx
            .checked_add(1)
            .ok_or(DecodeError::CarryIndexOutOfBounds)?;
    }
    if pos != raw.len() {
        return Err(DecodeError::TrailingBytes);
    }
    Ok(entries)
}

fn encode_single_branch(
    tensor: &Tensor3D,
    config: &EncodeConfig,
    use_carry_branch: bool,
) -> Result<(Vec<u8>, Vec<i32>), EncodeError> {
    if config.jump_exp_q == 0 || config.jump_exp_q > tensor.bit_depth {
        return Err(EncodeError::InvalidConfig(
            "jump_exp_q must lie in 1..=bit_depth",
        ));
    }

    let (k_est, target_u) = if use_carry_branch {
        let res = blind_unwrap_3d(tensor, config.jump_exp_q);
        (Some(res.k_est), res.u_est)
    } else {
        (None, tensor.data.clone())
    };

    let spec_encoded = encode_spectral_layer(
        &target_u,
        tensor.frames,
        tensor.height,
        tensor.width,
        config.spectral_mode,
        config.quant_step,
    )?;
    let z_compressed = compress_zstd(&spec_encoded.raw_bytes)?;

    let (has_carry_flag, g_compressed, recon_y) = if let Some(k_vec) = k_est {
        let carries = extract_sparse_carries(&k_vec, &spec_encoded.u_hat, config.jump_exp_q);
        let modulus = 1_i32 << (config.jump_exp_q as u32);
        let peak = tensor.peak();
        let mut recon = Vec::with_capacity(tensor.len());

        // Reconstruct identically to decoder to allow exact R-D selection in `AutoBlindSelect`.
        let mut carry_iter = carries.iter().peekable();
        for (idx, &uh) in spec_encoded.u_hat.iter().enumerate() {
            let dk = if let Some(entry) = carry_iter.peek() {
                if entry.index as usize == idx {
                    let v = entry.delta_k;
                    carry_iter.next();
                    v
                } else {
                    0
                }
            } else {
                0
            };
            let rec_v = reconstruct_voxel_with_carry_checked(uh, dk, modulus, peak)
                .map_err(|_| EncodeError::InvalidConfig("carry reconstruction overflow"))?;
            recon.push(rec_v);
        }

        if carries.is_empty() {
            // Even when `carries` is empty, `FLAG_HAS_CARRY` signals decoder to apply `rem_euclid(modulus)`
            // via `predictedQuotient = u_hat.div_euclid(modulus)` with `g_payload_len == 0`!
            (true, Vec::new(), recon)
        } else {
            let raw_carries = serialize_sparse_carries(&carries);
            let comp = compress_zstd(&raw_carries)?;
            (true, comp, recon)
        }
    } else {
        let peak = tensor.peak();
        let recon: Vec<i32> = spec_encoded
            .u_hat
            .iter()
            .map(|&uh| uh.clamp(0, peak))
            .collect();
        (false, Vec::new(), recon)
    };

    let (mode_flag, p0, p1, p2) = match config.spectral_mode {
        SpectralMode::Dct3D { kt, kh, kw } => (0_u8, kt, kh, kw),
        SpectralMode::Tucker3D { rt, rh, rw } => (FLAG_MODE_TUCKER, rt, rh, rw),
    };
    let flags = (if has_carry_flag { FLAG_HAS_CARRY } else { 0 }) | mode_flag;

    let mut out = Vec::with_capacity(HEADER_LEN + z_compressed.len() + g_compressed.len());
    out.extend_from_slice(&MAGIC); // 0..4
    out.push(WIRE_VERSION); // 4
    out.push(flags); // 5
    out.push(tensor.bit_depth); // 6
    out.push(config.jump_exp_q); // 7
    out.extend_from_slice(&(tensor.frames as u32).to_le_bytes()); // 8..12
    out.extend_from_slice(&(tensor.height as u32).to_le_bytes()); // 12..16
    out.extend_from_slice(&(tensor.width as u32).to_le_bytes()); // 16..20
    out.extend_from_slice(&p0.to_le_bytes()); // 20..22
    out.extend_from_slice(&p1.to_le_bytes()); // 22..24
    out.extend_from_slice(&p2.to_le_bytes()); // 24..26
    out.extend_from_slice(&0_u16.to_le_bytes()); // 26..28 reserved
    out.extend_from_slice(&config.quant_step.to_le_bytes()); // 28..32
    out.extend_from_slice(&(z_compressed.len() as u32).to_le_bytes()); // 32..36
    out.extend_from_slice(&(g_compressed.len() as u32).to_le_bytes()); // 36..40
    debug_assert_eq!(out.len(), 40);

    // Compute CRC32 over header prefix (0..40) + both payloads, then splice at 40..44.
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&out);
    hasher.update(&z_compressed);
    hasher.update(&g_compressed);
    let crc = hasher.finalize();
    out.extend_from_slice(&crc.to_le_bytes()); // 40..44
    debug_assert_eq!(out.len(), HEADER_LEN);

    out.extend_from_slice(&z_compressed);
    out.extend_from_slice(&g_compressed);
    Ok((out, recon_y))
}

pub(crate) fn encode_tensor3d_internal(
    tensor: &Tensor3D,
    config: &EncodeConfig,
) -> Result<Vec<u8>, EncodeError> {
    tensor.validate()?;
    match config.jump_policy {
        JumpPolicy::QuotientCarry => Ok(encode_single_branch(tensor, config, true)?.0),
        JumpPolicy::ZeroJump => Ok(encode_single_branch(tensor, config, false)?.0),
        JumpPolicy::AutoBlindSelect => {
            let (bytes_carry, recon_carry) = encode_single_branch(tensor, config, true)?;
            let (bytes_zero, recon_zero) = encode_single_branch(tensor, config, false)?;

            let mse_of = |rec: &[i32]| -> f64 {
                let mut s = 0.0_f64;
                for (&a, &b) in tensor.data.iter().zip(rec.iter()) {
                    let d = (a - b) as f64;
                    s += d * d;
                }
                s / (tensor.len() as f64)
            };
            // Standard rate-distortion Lagrangian `J = D + lambda * R` with `lambda` tied to `quant_step^2 / 12`
            let lambda = ((config.quant_step as f64) * (config.quant_step as f64) / 12.0).max(1.0);
            let j_carry = mse_of(&recon_carry) + lambda * compute_bpp(bytes_carry.len(), tensor.len());
            let j_zero = mse_of(&recon_zero) + lambda * compute_bpp(bytes_zero.len(), tensor.len());
            if j_carry <= j_zero {
                Ok(bytes_carry)
            } else {
                Ok(bytes_zero)
            }
        }
    }
}

pub(crate) fn decode_tensor3d_internal(bytes: &[u8]) -> Result<Tensor3D, DecodeError> {
    let hdr = bytes.get(0..HEADER_LEN).ok_or(DecodeError::TruncatedInput)?;
    if hdr[0..4] != MAGIC {
        return Err(DecodeError::BadMagic);
    }
    let version = hdr[4];
    if version != WIRE_VERSION {
        return Err(DecodeError::UnsupportedVersion(version));
    }
    let flags = hdr[5];
    if (flags & !ALLOWED_FLAGS_MASK) != 0 {
        return Err(DecodeError::InvalidFlags(flags));
    }
    let bit_depth = hdr[6];
    if !matches!(bit_depth, 8 | 12 | 16) {
        return Err(DecodeError::UnsupportedBitDepth(bit_depth));
    }
    let jump_exp_q = hdr[7];
    if jump_exp_q == 0 || jump_exp_q > bit_depth {
        return Err(DecodeError::InvalidJumpExponent(jump_exp_q));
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

    let p0 = u16::from_le_bytes([hdr[20], hdr[21]]);
    let p1 = u16::from_le_bytes([hdr[22], hdr[23]]);
    let p2 = u16::from_le_bytes([hdr[24], hdr[25]]);
    let reserved = u16::from_le_bytes([hdr[26], hdr[27]]);
    if reserved != 0 {
        return Err(DecodeError::InvalidFlags(flags));
    }

    let quant_step = f32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]);
    if !quant_step.is_finite() || quant_step <= 0.0 || quant_step > 1.0e7 {
        return Err(DecodeError::NonFiniteQuantStep);
    }

    let z_len = u32::from_le_bytes([hdr[32], hdr[33], hdr[34], hdr[35]]) as usize;
    let g_len = u32::from_le_bytes([hdr[36], hdr[37], hdr[38], hdr[39]]) as usize;
    let expected_crc = u32::from_le_bytes([hdr[40], hdr[41], hdr[42], hdr[43]]);

    let has_carry = (flags & FLAG_HAS_CARRY) != 0;
    if !has_carry && g_len != 0 {
        return Err(DecodeError::SectionLengthMismatch);
    }

    let z_end = HEADER_LEN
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

    let z_slice = &bytes[HEADER_LEN..z_end];
    let g_slice = &bytes[z_end..g_end];

    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&hdr[0..40]);
    hasher.update(z_slice);
    hasher.update(g_slice);
    if hasher.finalize() != expected_crc {
        return Err(DecodeError::ChecksumMismatch);
    }

    let spectral_mode = if (flags & FLAG_MODE_TUCKER) != 0 {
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

    // Compute exact expected raw spectral byte count BEFORE decompressing `z_slice`.
    let expected_z_raw = match spectral_mode {
        SpectralMode::Dct3D { kt, kh, kw } => {
            let kt = kt as usize;
            let kh = kh as usize;
            let kw = kw as usize;
            if kt == 0 || kt > frames || kh == 0 || kh > height || kw == 0 || kw > width {
                return Err(DecodeError::InvalidSpectralParams);
            }
            kt.checked_mul(kh)
                .and_then(|v| v.checked_mul(kw))
                .and_then(|v| v.checked_mul(4))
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
            factors
                .checked_add(core)
                .ok_or(DecodeError::InvalidSpectralParams)?
        }
    };

    let z_raw = decompress_zstd_bounded(z_slice, expected_z_raw)?;
    if z_raw.len() != expected_z_raw {
        return Err(DecodeError::SectionLengthMismatch);
    }

    let u_hat = decode_spectral_layer(&z_raw, frames, height, width, spectral_mode, quant_step)?;
    let peak = Tensor3D::peak_for_depth(bit_depth);

    let data = if has_carry {
        let modulus = 1_i32 << (jump_exp_q as u32);
        let carries = if g_len == 0 {
            Vec::new()
        } else {
            // Maximum valid carry buffer is capped by `4 + total_voxels * 10` and `MAX_DECOMPRESSED_BYTES`.
            let max_g_raw = total_voxels
                .saturating_mul(10)
                .saturating_add(4)
                .min(MAX_DECOMPRESSED_BYTES);
            let g_raw = decompress_zstd_bounded(g_slice, max_g_raw)?;
            deserialize_sparse_carries(&g_raw, total_voxels)?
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
    } else {
        u_hat.into_iter().map(|uh| uh.clamp(0, peak)).collect()
    };

    Ok(Tensor3D {
        frames,
        height,
        width,
        bit_depth,
        data,
    })
}
