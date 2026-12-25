//! Fair, unhandicapped single-threaded Molecular Dynamics trajectory compression baselines.
//!
//! Every baseline serializes all dimensions, `grid_moduli`, `box_lengths_angstrom`, quantizer
//! step, CRC32 checksum, and `zstd`-compressed payload (`SHARED_ZSTD_LEVEL = 3`) into a
//! self-contained `Vec<u8>`, and deserializes strictly from `&[u8]` with full DoS/bounds checks:
//! 1. `MicVelocityDpcmZstd`: TNG-style closed-loop Minimum-Image Temporal Predictor (`order = 1`
//!    minimum-image delta or `order = 2` minimum-image constant-velocity extrapolation) with
//!    uniform step `q_step >= 1` (`q_step == 1` is 100% lossless across PBC crossings).
//! 2. `XtcSpatialDeltaZstd`: GROMACS XTC-style intra-frame quantized coordinate triplet chain
//!    delta encoder (`q_step >= 1`; `q_step == 1` is 100% lossless; immune to temporal aliasing).

use crate::decompose::wrap_principal_diff;
use crate::md_trajectory::{MdTrajectory, MAX_MD_ATOMS, MAX_MD_MODULUS};
use crate::spectral::safe_round_i32;
use crate::{
    DecodeError, EncodeError, MAX_DECOMPRESSED_BYTES, MAX_FRAMES, MAX_VOXELS, SHARED_ZSTD_LEVEL,
};
use std::io::Read;

const TNG_MAGIC: [u8; 4] = *b"MDVP";
const XTC_MAGIC: [u8; 4] = *b"MDXT";
const BASELINE_HDR_LEN: usize = 52;

fn zstd_compress(raw: &[u8]) -> Result<Vec<u8>, EncodeError> {
    zstd::stream::encode_all(raw, SHARED_ZSTD_LEVEL).map_err(|_| EncodeError::CompressionFailed)
}

fn zstd_decompress_bounded(compressed: &[u8], max_expected: usize) -> Result<Vec<u8>, DecodeError> {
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

#[inline]
fn zigzag_encode(v: i32) -> u32 {
    ((v as u32) << 1) ^ ((v >> 31) as u32)
}

#[inline]
fn zigzag_decode(u: u32) -> i32 {
    ((u >> 1) as i32) ^ (-((u & 1) as i32))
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

fn pack_baseline_packet(
    magic: [u8; 4],
    param_byte: u8,
    traj: &MdTrajectory,
    q_step: i32,
    compressed: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(BASELINE_HDR_LEN + compressed.len());
    out.extend_from_slice(&magic); // 0..4
    out.push(0x01); // 4 version
    out.push(param_byte); // 5 order / mode
    out.extend_from_slice(&0_u16.to_le_bytes()); // 6..8 reserved
    out.extend_from_slice(&(traj.n_atoms as u32).to_le_bytes()); // 8..12
    out.extend_from_slice(&(traj.frames as u32).to_le_bytes()); // 12..16
    for &m in &traj.grid_moduli {
        out.extend_from_slice(&m.to_le_bytes()); // 16..28
    }
    for &l in &traj.box_lengths_angstrom {
        out.extend_from_slice(&l.to_le_bytes()); // 28..40
    }
    out.extend_from_slice(&q_step.to_le_bytes()); // 40..44
    out.extend_from_slice(&(compressed.len() as u32).to_le_bytes()); // 44..48
    debug_assert_eq!(out.len(), 48);

    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&out);
    hasher.update(compressed);
    out.extend_from_slice(&hasher.finalize().to_le_bytes()); // 48..52
    debug_assert_eq!(out.len(), BASELINE_HDR_LEN);
    out.extend_from_slice(compressed);
    out
}

fn unpack_baseline_header(
    bytes: &[u8],
    expected_magic: [u8; 4],
) -> Result<(u8, usize, usize, [i32; 3], [f32; 3], i32, &[u8]), DecodeError> {
    let hdr = bytes
        .get(0..BASELINE_HDR_LEN)
        .ok_or(DecodeError::TruncatedInput)?;
    if hdr[0..4] != expected_magic {
        return Err(DecodeError::BadMagic);
    }
    if hdr[4] != 0x01 {
        return Err(DecodeError::UnsupportedVersion(hdr[4]));
    }
    let param_byte = hdr[5];
    if u16::from_le_bytes([hdr[6], hdr[7]]) != 0 {
        return Err(DecodeError::InvalidFlags(param_byte));
    }
    let n_atoms = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    let frames = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    if n_atoms == 0 || n_atoms > MAX_MD_ATOMS || frames == 0 || frames > MAX_FRAMES {
        return Err(DecodeError::InvalidDimensions);
    }
    let total = n_atoms
        .checked_mul(3)
        .and_then(|v| v.checked_mul(frames))
        .ok_or(DecodeError::InvalidDimensions)?;
    if total > MAX_VOXELS {
        return Err(DecodeError::InvalidDimensions);
    }

    let mut grid_moduli = [0_i32; 3];
    for d in 0..3 {
        let off = 16 + d * 4;
        let m = i32::from_le_bytes([hdr[off], hdr[off + 1], hdr[off + 2], hdr[off + 3]]);
        if m < 2 || m > MAX_MD_MODULUS {
            return Err(DecodeError::InvalidDimensions);
        }
        grid_moduli[d] = m;
    }

    let mut box_lengths = [0.0_f32; 3];
    for d in 0..3 {
        let off = 28 + d * 4;
        let l = f32::from_le_bytes([hdr[off], hdr[off + 1], hdr[off + 2], hdr[off + 3]]);
        if !l.is_finite() || l <= 0.0 || l > 1.0e6 {
            return Err(DecodeError::NonFiniteQuantStep);
        }
        box_lengths[d] = l;
    }

    let q_step = i32::from_le_bytes([hdr[40], hdr[41], hdr[42], hdr[43]]);
    if q_step < 1 || q_step > MAX_MD_MODULUS {
        return Err(DecodeError::NonFiniteQuantStep);
    }
    let comp_len = u32::from_le_bytes([hdr[44], hdr[45], hdr[46], hdr[47]]) as usize;
    let expected_crc = u32::from_le_bytes([hdr[48], hdr[49], hdr[50], hdr[51]]);

    let end = BASELINE_HDR_LEN
        .checked_add(comp_len)
        .ok_or(DecodeError::SectionLengthMismatch)?;
    if end < bytes.len() {
        return Err(DecodeError::TrailingBytes);
    }
    if end > bytes.len() {
        return Err(DecodeError::TruncatedInput);
    }
    let payload = &bytes[BASELINE_HDR_LEN..end];

    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&hdr[0..48]);
    hasher.update(payload);
    if hasher.finalize() != expected_crc {
        return Err(DecodeError::ChecksumMismatch);
    }

    Ok((
        param_byte,
        n_atoms,
        frames,
        grid_moduli,
        box_lengths,
        q_step,
        payload,
    ))
}

/// 1. TNG-Style Closed-Loop Minimum-Image Temporal Predictor DPCM + `zstd` (`order in {1, 2}`).
///
/// - `order == 1`: predicts `y_pred(t) = y_rec(t - 1)` with minimum-image innovation `W_M(y(t) - y_pred(t))`.
/// - `order == 2`: predicts `y_pred(t) = (y_rec(t - 1) + W_M(y_rec(t - 1) - y_rec(t - 2))) rem_euclid M`.
/// - `q_step == 1`: exact lossless reconstruction across arbitrary PBC jumps!
/// - `q_step > 1`: closed-loop uniform quantization of the MIC innovation so encoder and decoder
///   predictor states remain synchronized with zero open-loop drift.
pub fn encode_mic_velocity_dpcm_zstd(
    traj: &MdTrajectory,
    order: u8,
    q_step: i32,
) -> Result<Vec<u8>, EncodeError> {
    traj.validate()?;
    if !matches!(order, 1 | 2) {
        return Err(EncodeError::InvalidConfig("MIC DPCM order must be 1 or 2"));
    }
    if q_step < 1 || q_step > MAX_MD_MODULUS {
        return Err(EncodeError::InvalidConfig("q_step must lie in 1..=MAX_MD_MODULUS"));
    }

    let frames = traj.frames;
    let total = traj.total_coords();
    let mut raw = Vec::with_capacity(total * 2);
    let qf = q_step as f64;

    for a in 0..traj.n_atoms {
        for d in 0..3 {
            let m = traj.grid_moduli[d];
            let m64 = m as i64;
            let base = (a * 3 + d) * frames;

            // Frame 0 quantized directly onto `[0, M)`
            let y0 = traj.coords[base];
            let q0 = if q_step == 1 {
                y0
            } else {
                safe_round_i32((y0 as f64) / qf)
            };
            write_uvarint(zigzag_encode(q0), &mut raw);
            let mut rec_prev2 = 0_i32;
            let mut rec_prev1 = (((q0 as i64) * (q_step as i64)).rem_euclid(m64)) as i32;

            for t in 1..frames {
                let y_true = traj.coords[base + t];
                let pred = if order == 1 || t == 1 {
                    rec_prev1
                } else {
                    let v = wrap_principal_diff(rec_prev1 - rec_prev2, m) as i64;
                    (((rec_prev1 as i64) + v).rem_euclid(m64)) as i32
                };
                let innov = wrap_principal_diff(y_true - pred, m);
                let q_innov = if q_step == 1 {
                    innov
                } else {
                    safe_round_i32((innov as f64) / qf)
                };
                write_uvarint(zigzag_encode(q_innov), &mut raw);

                let rec_curr =
                    (((pred as i64) + (q_innov as i64) * (q_step as i64)).rem_euclid(m64)) as i32;
                rec_prev2 = rec_prev1;
                rec_prev1 = rec_curr;
            }
        }
    }

    let comp = zstd_compress(&raw)?;
    Ok(pack_baseline_packet(TNG_MAGIC, order, traj, q_step, &comp))
}

/// Decodes a `MicVelocityDpcmZstd` packet strictly from `&[u8]`.
pub fn decode_mic_velocity_dpcm_zstd(bytes: &[u8]) -> Result<MdTrajectory, DecodeError> {
    let (order, n_atoms, frames, grid_moduli, box_lengths_angstrom, q_step, payload) =
        unpack_baseline_header(bytes, TNG_MAGIC)?;
    if !matches!(order, 1 | 2) {
        return Err(DecodeError::InvalidFlags(order));
    }
    let total = n_atoms * 3 * frames;
    let max_raw = total.saturating_mul(5).min(MAX_DECOMPRESSED_BYTES);
    let raw = zstd_decompress_bounded(payload, max_raw)?;

    let mut pos = 0_usize;
    let mut coords = vec![0_i32; total];
    for a in 0..n_atoms {
        for d in 0..3 {
            let m = grid_moduli[d];
            let m64 = m as i64;
            let base = (a * 3 + d) * frames;

            let q0 = zigzag_decode(read_uvarint(&raw, &mut pos)?);
            let mut rec_prev2 = 0_i32;
            let mut rec_prev1 = (((q0 as i64) * (q_step as i64)).rem_euclid(m64)) as i32;
            coords[base] = rec_prev1;

            for t in 1..frames {
                let pred = if order == 1 || t == 1 {
                    rec_prev1
                } else {
                    let v = wrap_principal_diff(rec_prev1 - rec_prev2, m) as i64;
                    (((rec_prev1 as i64) + v).rem_euclid(m64)) as i32
                };
                let q_innov = zigzag_decode(read_uvarint(&raw, &mut pos)?);
                let rec_curr =
                    (((pred as i64) + (q_innov as i64) * (q_step as i64)).rem_euclid(m64)) as i32;
                coords[base + t] = rec_curr;
                rec_prev2 = rec_prev1;
                rec_prev1 = rec_curr;
            }
        }
    }
    if pos != raw.len() {
        return Err(DecodeError::TrailingBytes);
    }

    Ok(MdTrajectory {
        n_atoms,
        frames,
        grid_moduli,
        box_lengths_angstrom,
        coords,
    })
}

/// 2. GROMACS XTC-Style Intra-Frame Quantized Triplet Spatial-Chain Delta + `zstd`.
///
/// Within each frame `t`, quantizes coordinates onto `q = round(y / q_step)` (`q_step == 1` is exact
/// lossless) and encodes minimum-image spatial differences along atom index `a -> a + 1`, so bonded
/// chains crossing PBC walls incur small spatial deltas and zero temporal aliasing.
pub fn encode_xtc_spatial_delta_zstd(
    traj: &MdTrajectory,
    q_step: i32,
) -> Result<Vec<u8>, EncodeError> {
    traj.validate()?;
    if q_step < 1 || q_step > MAX_MD_MODULUS {
        return Err(EncodeError::InvalidConfig("q_step must lie in 1..=MAX_MD_MODULUS"));
    }
    let frames = traj.frames;
    let total = traj.total_coords();
    let mut raw = Vec::with_capacity(total * 2);
    let qf = q_step as f64;

    for t in 0..frames {
        let mut prev_rec = [0_i32; 3];
        for a in 0..traj.n_atoms {
            for d in 0..3 {
                let m = traj.grid_moduli[d];
                let m64 = m as i64;
                let y = traj.coords[(a * 3 + d) * frames + t];
                if a == 0 {
                    let q0 = if q_step == 1 {
                        y
                    } else {
                        safe_round_i32((y as f64) / qf)
                    };
                    write_uvarint(zigzag_encode(q0), &mut raw);
                    prev_rec[d] = (((q0 as i64) * (q_step as i64)).rem_euclid(m64)) as i32;
                } else {
                    let spatial_diff = wrap_principal_diff(y - prev_rec[d], m);
                    let q_diff = if q_step == 1 {
                        spatial_diff
                    } else {
                        safe_round_i32((spatial_diff as f64) / qf)
                    };
                    write_uvarint(zigzag_encode(q_diff), &mut raw);
                    prev_rec[d] = (((prev_rec[d] as i64) + (q_diff as i64) * (q_step as i64))
                        .rem_euclid(m64)) as i32;
                }
            }
        }
    }

    let comp = zstd_compress(&raw)?;
    Ok(pack_baseline_packet(XTC_MAGIC, 0, traj, q_step, &comp))
}

/// Decodes an `XtcSpatialDeltaZstd` packet strictly from `&[u8]`.
pub fn decode_xtc_spatial_delta_zstd(bytes: &[u8]) -> Result<MdTrajectory, DecodeError> {
    let (param, n_atoms, frames, grid_moduli, box_lengths_angstrom, q_step, payload) =
        unpack_baseline_header(bytes, XTC_MAGIC)?;
    if param != 0 {
        return Err(DecodeError::InvalidFlags(param));
    }
    let total = n_atoms * 3 * frames;
    let max_raw = total.saturating_mul(5).min(MAX_DECOMPRESSED_BYTES);
    let raw = zstd_decompress_bounded(payload, max_raw)?;

    let mut pos = 0_usize;
    let mut coords = vec![0_i32; total];
    for t in 0..frames {
        let mut prev_rec = [0_i32; 3];
        for a in 0..n_atoms {
            for d in 0..3 {
                let m64 = grid_moduli[d] as i64;
                if a == 0 {
                    let q0 = zigzag_decode(read_uvarint(&raw, &mut pos)?);
                    prev_rec[d] = (((q0 as i64) * (q_step as i64)).rem_euclid(m64)) as i32;
                } else {
                    let q_diff = zigzag_decode(read_uvarint(&raw, &mut pos)?);
                    prev_rec[d] = (((prev_rec[d] as i64) + (q_diff as i64) * (q_step as i64))
                        .rem_euclid(m64)) as i32;
                }
                coords[(a * 3 + d) * frames + t] = prev_rec[d];
            }
        }
    }
    if pos != raw.len() {
        return Err(DecodeError::TrailingBytes);
    }

    Ok(MdTrajectory {
        n_atoms,
        frames,
        grid_moduli,
        box_lengths_angstrom,
        coords,
    })
}
