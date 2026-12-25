//! Track 2: 3D Periodic-Boundary Molecular Dynamics (PBC-MD) trajectory codec (`N_atoms x 3 x T`).
//!
//! Connects `formal/SATG/PeriodicMD.lean` and `formal/SATG/QuotientCarry.lean` to a hardened,
//! oracle-free native Rust codec supporting general integer periodic box moduli `M_d >= 2`
//! (both fractional dyadic grids `M_d = 2^q` and fixed-precision Cartesian `.xtc`-style grids),
//! causal 1D Lagrangian worldline unwrapping, 1D temporal DCT and coupled spatiotemporal SVD-DCT
//! spectral layers, and both `TorusZeroCarry` (0 carry bits for MIC/torus observables) and
//! `FundamentalDomainCarry` (sparse `div_euclid` boundary carries for exact `[0, L)` box residency).

use crate::bitstream::reconstruct_voxel_with_carry_checked;
use crate::decompose::{wrap_principal_diff, SparseCarryEntry};
use crate::spectral::{dct2_1d, idct2_1d, safe_round_i32, symmetric_top_eigenvectors};
use crate::{
    DecodeError, EncodeError, MAX_DECOMPRESSED_BYTES, MAX_FRAMES, MAX_TUCKER_RECON_OPS,
    MAX_VOXELS, SHARED_ZSTD_LEVEL,
};
use rustfft::FftPlanner;
use std::io::Read;

/// Maximum number of atoms per trajectory packet (`262,144` atoms).
pub const MAX_MD_ATOMS: usize = 262_144;
/// Maximum allowed integer grid modulus per spatial axis (`2^24 = 16,777,216`).
pub const MAX_MD_MODULUS: i32 = 16_777_216;
/// Fixed header size in bytes for `.sgmd` v1 packets (all 60 bytes counted in `bpc`).
pub const MD_HEADER_LEN: usize = 60;

const MD_MAGIC: [u8; 4] = *b"SGMD";
const MD_WIRE_VERSION: u8 = 0x01;

const CARRY_MODE_MASK: u8 = 0x03;
const CARRY_TORUS_ZERO: u8 = 0x00;
const CARRY_FUNDAMENTAL: u8 = 0x01;
const CARRY_NO_UNWRAP_RAW: u8 = 0x02;
const FLAG_MD_COUPLED_SVD: u8 = 0x04;
const ALLOWED_MD_FLAGS_MASK: u8 = 0x07;

const SVD_TEMPORAL_BASIS_SCALE: f64 = 16384.0;

/// Quantized 3D Periodic-Boundary Molecular Dynamics trajectory (`n_atoms x 3 x frames`).
///
/// Storage order is worldline-contiguous: `coords[(atom * 3 + axis) * frames + t]`,
/// with `0 <= coords[...] < grid_moduli[axis]`.
#[derive(Clone, Debug, PartialEq)]
pub struct MdTrajectory {
    pub n_atoms: usize,
    pub frames: usize,
    pub grid_moduli: [i32; 3],
    pub box_lengths_angstrom: [f32; 3],
    pub coords: Vec<i32>,
}

impl MdTrajectory {
    /// Constructs a validated `MdTrajectory` checking dimensions, box lengths, and `[0, M_d)` bounds.
    pub fn new(
        n_atoms: usize,
        frames: usize,
        grid_moduli: [i32; 3],
        box_lengths_angstrom: [f32; 3],
        coords: Vec<i32>,
    ) -> Result<Self, EncodeError> {
        if n_atoms == 0 || n_atoms > MAX_MD_ATOMS || frames == 0 || frames > MAX_FRAMES {
            return Err(EncodeError::InvalidDimensions);
        }
        let total = n_atoms
            .checked_mul(3)
            .and_then(|v| v.checked_mul(frames))
            .ok_or(EncodeError::InvalidDimensions)?;
        if total > MAX_VOXELS || coords.len() != total {
            return Err(EncodeError::InvalidDimensions);
        }
        for d in 0..3 {
            let m = grid_moduli[d];
            if m < 2 || m > MAX_MD_MODULUS {
                return Err(EncodeError::InvalidConfig(
                    "grid_moduli must lie in 2..=16_777_216",
                ));
            }
            let l = box_lengths_angstrom[d];
            if !l.is_finite() || l <= 0.0 || l > 1.0e6 {
                return Err(EncodeError::InvalidConfig(
                    "box_lengths_angstrom must be finite and in (0, 1e6]",
                ));
            }
        }
        for a in 0..n_atoms {
            for d in 0..3 {
                let m = grid_moduli[d];
                let base = (a * 3 + d) * frames;
                if coords[base..base + frames].iter().any(|&y| y < 0 || y >= m) {
                    return Err(EncodeError::SampleOutOfRange);
                }
            }
        }
        let traj = Self {
            n_atoms,
            frames,
            grid_moduli,
            box_lengths_angstrom,
            coords,
        };
        traj.validate()?;
        Ok(traj)
    }

    /// Re-validates all structural, box, modulus, and coordinate invariants (defending against
    /// unvalidated struct-literal construction bypassing [`MdTrajectory::new`]).
    pub fn validate(&self) -> Result<(), EncodeError> {
        if self.n_atoms == 0
            || self.n_atoms > MAX_MD_ATOMS
            || self.frames == 0
            || self.frames > MAX_FRAMES
        {
            return Err(EncodeError::InvalidDimensions);
        }
        let total = self
            .n_atoms
            .checked_mul(3)
            .and_then(|v| v.checked_mul(self.frames))
            .ok_or(EncodeError::InvalidDimensions)?;
        if total > MAX_VOXELS || self.coords.len() != total {
            return Err(EncodeError::InvalidDimensions);
        }
        for d in 0..3 {
            let m = self.grid_moduli[d];
            if m < 2 || m > MAX_MD_MODULUS {
                return Err(EncodeError::InvalidConfig(
                    "grid_moduli must lie in 2..=16_777_216",
                ));
            }
            let l = self.box_lengths_angstrom[d];
            if !l.is_finite() || l <= 0.0 || l > 1.0e6 {
                return Err(EncodeError::InvalidConfig(
                    "box_lengths_angstrom must be finite and in (0, 1e6]",
                ));
            }
        }
        for a in 0..self.n_atoms {
            for d in 0..3 {
                let m = self.grid_moduli[d];
                let base = (a * 3 + d) * self.frames;
                if self.coords[base..base + self.frames]
                    .iter()
                    .any(|&y| y < 0 || y >= m)
                {
                    return Err(EncodeError::SampleOutOfRange);
                }
            }
        }
        Ok(())
    }

    /// Total scalar coordinates `n_atoms * 3 * frames`.
    #[inline]
    pub fn total_coords(&self) -> usize {
        self.coords.len()
    }

    /// Number of 1D scalar worldlines `n_atoms * 3`.
    #[inline]
    pub fn num_worldlines(&self) -> usize {
        self.n_atoms * 3
    }

    /// Flat index for `(atom, axis, frame)`.
    #[inline]
    pub fn idx(&self, atom: usize, axis: usize, frame: usize) -> usize {
        (atom * 3 + axis) * self.frames + frame
    }

    /// Physical tick size `L_d / M_d` in Angstroms along `axis`.
    #[inline]
    pub fn tick_angstrom(&self, axis: usize) -> f64 {
        (self.box_lengths_angstrom[axis] as f64) / (self.grid_moduli[axis] as f64)
    }
}

/// Spectral compression mode applied to unwrapped worldlines `U`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MdSpectralMode {
    /// Per-worldline 1D orthonormal DCT-II retaining `kt` low-frequency temporal modes,
    /// packed in subband-major planes with inter-worldline DC DPCM.
    WorldlineDct1D { kt: u16 },
    /// Initial-frame anchored (`y_{w,0}` exact) collective spatiotemporal low-rank SVD (`r_spatial`
    /// modes) whose temporal singular vectors are compressed via `kt`-mode 1D DCT.
    CoupledSvdDct { r_spatial: u16, kt: u16 },
}

/// Periodic boundary reconstruction & carry policy (`PeriodicMD.lean` vs `QuotientCarry.lean`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MdCarryMode {
    /// Zero carry bits (`G = empty`): projects `u_hat.rem_euclid(M_d)`. Proven in `PeriodicMD.lean`
    /// (`torus_zero_carry_error_exact`, `mic_pairwise_zero_carry_error_bound`) to preserve MIC
    /// bond/contact vectors and torus distances identically without carry overhead.
    TorusZeroCarry,
    /// Transmits sparse boundary carries `delta_k = k_est - u_hat.div_euclid(M_d)` (`QuotientCarry.lean`),
    /// eliminating `+-L_box` fundamental-domain `[0, L)` wrap-flip spikes.
    FundamentalDomainCarry,
    /// Ablation / non-periodic mode (`K = 0`): applies spectral compression directly to raw `Y`
    /// without worldline unwrapping.
    NoUnwrapRaw,
}

/// Encoder configuration for `encode_md` (all parameters serialized into the 60-byte `.sgmd` header).
#[derive(Clone, Copy, Debug)]
pub struct MdEncodeConfig {
    pub spectral_mode: MdSpectralMode,
    pub carry_mode: MdCarryMode,
    pub quant_step: f32,
}

/// Result of causal 1D Lagrangian worldline unwrapping across `3 * n_atoms` worldlines.
pub struct WorldlineUnwrapResult {
    pub k_est: Vec<i32>,
    pub u_est: Vec<i32>,
}

/// Causal 1D Lagrangian worldline unwrapper matching `PeriodicMD.worldlineUnwrap` in Lean 4.
/// Operates strictly on observed `traj.coords` and `traj.grid_moduli` (zero oracle inputs).
pub fn unwrap_worldlines_1d(traj: &MdTrajectory) -> Result<WorldlineUnwrapResult, EncodeError> {
    traj.validate()?;
    let total = traj.total_coords();
    let frames = traj.frames;
    let mut k_est = vec![0_i32; total];
    let mut u_est = vec![0_i32; total];

    for a in 0..traj.n_atoms {
        for d in 0..3 {
            let m = traj.grid_moduli[d];
            let m64 = m as i64;
            let base = (a * 3 + d) * frames;
            let y0 = traj.coords[base];
            u_est[base] = y0;
            k_est[base] = 0;

            let mut u_curr = y0 as i64;
            for t in 0..(frames - 1) {
                let y_prev = traj.coords[base + t];
                let y_next = traj.coords[base + t + 1];
                let step = wrap_principal_diff(y_next - y_prev, m) as i64;
                u_curr = u_curr
                    .checked_add(step)
                    .ok_or(EncodeError::InvalidConfig("worldline unwrapping overflow"))?;
                if u_curr < (i32::MIN as i64) / 2 || u_curr > (i32::MAX as i64) / 2 {
                    return Err(EncodeError::InvalidConfig("worldline excursion exceeds i32 range"));
                }
                let k_next = (u_curr - (y_next as i64)).div_euclid(m64);
                let u_exact = (y_next as i64) + m64 * k_next;
                if u_exact < (i32::MIN as i64) || u_exact > (i32::MAX as i64) {
                    return Err(EncodeError::InvalidConfig("worldline sheet overflow"));
                }
                k_est[base + t + 1] = k_next as i32;
                u_est[base + t + 1] = u_exact as i32;
            }
        }
    }

    Ok(WorldlineUnwrapResult { k_est, u_est })
}

/// Validates `CoupledSvdDct` dimensions and reconstruction MAC budget (`<= 134,217,728`)
/// BEFORE decompression or allocation to prevent forged-header CPU/RAM DoS.
pub fn validate_md_svd_complexity(
    n_atoms: usize,
    frames: usize,
    r_spatial: usize,
    kt: usize,
) -> Result<(), DecodeError> {
    if n_atoms == 0 || n_atoms > MAX_MD_ATOMS || frames == 0 || frames > 512 {
        return Err(DecodeError::InvalidSpectralParams);
    }
    let worldlines = n_atoms
        .checked_mul(3)
        .ok_or(DecodeError::InvalidSpectralParams)?;
    let total_coords = worldlines
        .checked_mul(frames)
        .ok_or(DecodeError::InvalidSpectralParams)?;
    if total_coords > MAX_VOXELS {
        return Err(DecodeError::InvalidSpectralParams);
    }
    if r_spatial == 0 || r_spatial > frames || r_spatial > worldlines || kt == 0 || kt > frames {
        return Err(DecodeError::InvalidSpectralParams);
    }
    let recon_ops = worldlines
        .checked_mul(frames)
        .and_then(|v| v.checked_mul(r_spatial))
        .ok_or(DecodeError::InvalidSpectralParams)?;
    if recon_ops > MAX_TUCKER_RECON_OPS {
        return Err(DecodeError::InvalidSpectralParams);
    }
    Ok(())
}

fn zstd_compress_md(raw: &[u8]) -> Result<Vec<u8>, EncodeError> {
    zstd::stream::encode_all(raw, SHARED_ZSTD_LEVEL).map_err(|_| EncodeError::CompressionFailed)
}

fn zstd_decompress_bounded_md(compressed: &[u8], max_expected: usize) -> Result<Vec<u8>, DecodeError> {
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

fn serialize_md_carries(entries: &[SparseCarryEntry]) -> Vec<u8> {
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

fn deserialize_md_carries(raw: &[u8], total_coords: usize) -> Result<Vec<SparseCarryEntry>, DecodeError> {
    if raw.len() < 4 {
        return Err(DecodeError::TruncatedInput);
    }
    let count = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    if count > total_coords {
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
        if (idx as usize) >= total_coords {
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

fn encode_md_spectral(
    u_target: &[i32],
    n_atoms: usize,
    frames: usize,
    mode: MdSpectralMode,
    quant_step: f32,
) -> Result<(Vec<u8>, Vec<i32>), EncodeError> {
    if !quant_step.is_finite() || quant_step <= 0.0 || quant_step > 1.0e7 {
        return Err(EncodeError::InvalidConfig(
            "quant_step must be finite and in (0, 1e7]",
        ));
    }
    let worldlines = n_atoms * 3;
    let qstep = quant_step as f64;

    match mode {
        MdSpectralMode::WorldlineDct1D { kt } => {
            let kt = kt as usize;
            if kt == 0 || kt > frames {
                return Err(EncodeError::InvalidConfig("WorldlineDct1D kt out of bounds"));
            }
            let mut planner = FftPlanner::<f64>::new();
            let mut line_in = vec![0.0_f64; frames];
            let mut line_coeff = vec![0.0_f64; frames];
            let mut line_rec = vec![0.0_f64; frames];
            let mut line_out = vec![0.0_f64; frames];

            // Subband-major plane layout `planes[freq * worldlines + w]` for high zstd coherence
            let mut planes = vec![0_i32; kt * worldlines];
            let mut u_hat = vec![0_i32; worldlines * frames];
            let mut prev_dc = [0_i32; 3];

            for w in 0..worldlines {
                let axis = w % 3;
                let base = w * frames;
                for t in 0..frames {
                    line_in[t] = u_target[base + t] as f64;
                }
                dct2_1d(&line_in, &mut line_coeff, &mut planner);

                line_rec.fill(0.0);
                for f in 0..kt {
                    let q = safe_round_i32(line_coeff[f] / qstep);
                    line_rec[f] = (q as f64) * qstep;
                    if f == 0 {
                        let diff = q.wrapping_sub(prev_dc[axis]);
                        prev_dc[axis] = q;
                        planes[w] = diff;
                    } else {
                        planes[f * worldlines + w] = q;
                    }
                }
                idct2_1d(&line_rec, &mut line_out, &mut planner);
                for t in 0..frames {
                    u_hat[base + t] = safe_round_i32(line_out[t]);
                }
            }

            let mut raw = Vec::with_capacity(planes.len() * 4);
            for &v in &planes {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Ok((raw, u_hat))
        }
        MdSpectralMode::CoupledSvdDct { r_spatial, kt } => {
            let r = r_spatial as usize;
            let kt = kt as usize;
            validate_md_svd_complexity(n_atoms, frames, r, kt).map_err(|_| {
                EncodeError::InvalidConfig("CoupledSvdDct parameters or complexity out of bounds")
            })?;

            // Anchor each worldline at frame 0 (`anchor[w] = u_target[w * frames]`) so frame 0 is exact
            // and SVD captures collective displacements `du[w, t] = u[w, t] - anchor[w]`.
            let mut anchors = Vec::with_capacity(worldlines);
            let mut du = vec![0.0_f64; worldlines * frames];
            for w in 0..worldlines {
                let base = w * frames;
                let a0 = u_target[base];
                anchors.push(a0);
                for t in 0..frames {
                    du[base + t] = (u_target[base + t] as f64) - (a0 as f64);
                }
            }

            // Compute `frames x frames` temporal Gram matrix `G = du^T * du`
            let mut gram_t = vec![0.0_f64; frames * frames];
            for w in 0..worldlines {
                let row = &du[w * frames..(w + 1) * frames];
                for t1 in 0..frames {
                    let v1 = row[t1];
                    for t2 in t1..frames {
                        gram_t[t1 * frames + t2] += v1 * row[t2];
                    }
                }
            }
            for t1 in 0..frames {
                for t2 in (t1 + 1)..frames {
                    gram_t[t2 * frames + t1] = gram_t[t1 * frames + t2];
                }
            }
            let raw_basis_t = symmetric_top_eigenvectors(&gram_t, frames, r);

            // Smooth and quantize each temporal basis vector `u_mode in 0..r` via `kt`-mode 1D DCT
            let mut planner = FftPlanner::<f64>::new();
            let mut coeff = vec![0.0_f64; frames];
            let mut rec_coeff = vec![0.0_f64; frames];
            let mut dq_basis_t = vec![0.0_f64; r * frames];
            let mut q_temporal_dct = Vec::with_capacity(r * kt);

            for mode_idx in 0..r {
                let b_slice = &raw_basis_t[mode_idx * frames..(mode_idx + 1) * frames];
                dct2_1d(b_slice, &mut coeff, &mut planner);
                rec_coeff.fill(0.0);
                for f in 0..kt {
                    let q = safe_round_i32(coeff[f] * SVD_TEMPORAL_BASIS_SCALE)
                        .clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                    q_temporal_dct.push(q);
                    rec_coeff[f] = (q as f64) / SVD_TEMPORAL_BASIS_SCALE;
                }
                idct2_1d(
                    &rec_coeff,
                    &mut dq_basis_t[mode_idx * frames..(mode_idx + 1) * frames],
                    &mut planner,
                );
            }

            // Re-orthonormalize `dq_basis_t` (`r` rows of length `frames`) deterministically via modified
            // Gram-Schmidt identically on encoder & decoder so quantized loadings project cleanly!
            orthonormalize_rows(&mut dq_basis_t, r, frames);

            // Project displacements `du` (`worldlines x frames`) onto `dq_basis_t` (`r x frames`),
            // stored mode-major `loadings[mode_idx * worldlines + w]`
            let mut q_loadings = vec![0_i32; r * worldlines];
            let mut dq_loadings = vec![0.0_f64; r * worldlines];
            for mode_idx in 0..r {
                let bt = &dq_basis_t[mode_idx * frames..(mode_idx + 1) * frames];
                for w in 0..worldlines {
                    let row = &du[w * frames..(w + 1) * frames];
                    let mut dot = 0.0_f64;
                    for t in 0..frames {
                        dot += row[t] * bt[t];
                    }
                    let q = safe_round_i32(dot / qstep);
                    q_loadings[mode_idx * worldlines + w] = q;
                    dq_loadings[mode_idx * worldlines + w] = (q as f64) * qstep;
                }
            }

            // Reconstruct `u_hat` identically to decoder
            let u_hat = reconstruct_coupled_svd(&anchors, &dq_loadings, &dq_basis_t, worldlines, frames, r);

            // Serialize anchors (DPCM per axis as i32) + q_temporal_dct (i16) + q_loadings (i32)
            let expected_bytes = worldlines * 4 + (r * kt) * 2 + (r * worldlines) * 4;
            let mut raw = Vec::with_capacity(expected_bytes);
            let mut prev_anchor = [0_i32; 3];
            for (w, &a0) in anchors.iter().enumerate() {
                let axis = w % 3;
                let diff = a0.wrapping_sub(prev_anchor[axis]);
                prev_anchor[axis] = a0;
                raw.extend_from_slice(&diff.to_le_bytes());
            }
            for &qt in &q_temporal_dct {
                raw.extend_from_slice(&qt.to_le_bytes());
            }
            for &ql in &q_loadings {
                raw.extend_from_slice(&ql.to_le_bytes());
            }
            debug_assert_eq!(raw.len(), expected_bytes);
            Ok((raw, u_hat))
        }
    }
}

fn orthonormalize_rows(basis: &mut [f64], r: usize, len: usize) {
    for i in 0..r {
        for j in 0..i {
            let mut dot = 0.0_f64;
            for t in 0..len {
                dot += basis[i * len + t] * basis[j * len + t];
            }
            for t in 0..len {
                basis[i * len + t] -= dot * basis[j * len + t];
            }
        }
        let mut norm_sq = 0.0_f64;
        for t in 0..len {
            let v = basis[i * len + t];
            norm_sq += v * v;
        }
        if norm_sq > 1.0e-18 {
            let inv = 1.0 / norm_sq.sqrt();
            for t in 0..len {
                basis[i * len + t] *= inv;
            }
        } else {
            basis[i * len..(i + 1) * len].fill(0.0);
        }
    }
}

fn reconstruct_coupled_svd(
    anchors: &[i32],
    dq_loadings: &[f64],
    dq_basis_t: &[f64],
    worldlines: usize,
    frames: usize,
    r: usize,
) -> Vec<i32> {
    let mut u_hat = vec![0_i32; worldlines * frames];
    for w in 0..worldlines {
        let base = w * frames;
        let a0 = anchors[w] as f64;
        for t in 0..frames {
            let mut s = a0;
            for mode_idx in 0..r {
                s += dq_loadings[mode_idx * worldlines + w] * dq_basis_t[mode_idx * frames + t];
            }
            u_hat[base + t] = safe_round_i32(s);
        }
    }
    u_hat
}

fn decode_md_spectral(
    raw: &[u8],
    n_atoms: usize,
    frames: usize,
    mode: MdSpectralMode,
    quant_step: f32,
) -> Result<Vec<i32>, DecodeError> {
    if !quant_step.is_finite() || quant_step <= 0.0 || quant_step > 1.0e7 {
        return Err(DecodeError::NonFiniteQuantStep);
    }
    let worldlines = n_atoms
        .checked_mul(3)
        .ok_or(DecodeError::InvalidDimensions)?;
    let total = worldlines
        .checked_mul(frames)
        .ok_or(DecodeError::InvalidDimensions)?;
    if total > MAX_VOXELS {
        return Err(DecodeError::InvalidDimensions);
    }
    let qstep = quant_step as f64;

    match mode {
        MdSpectralMode::WorldlineDct1D { kt } => {
            let kt = kt as usize;
            if kt == 0 || kt > frames {
                return Err(DecodeError::InvalidSpectralParams);
            }
            let elem_count = kt
                .checked_mul(worldlines)
                .ok_or(DecodeError::InvalidSpectralParams)?;
            let expected_bytes = elem_count
                .checked_mul(4)
                .ok_or(DecodeError::InvalidSpectralParams)?;
            if raw.len() != expected_bytes {
                return Err(DecodeError::SectionLengthMismatch);
            }

            let mut planes = Vec::with_capacity(elem_count);
            for ch in raw.chunks_exact(4) {
                planes.push(i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            let mut prev_dc = [0_i32; 3];
            for w in 0..worldlines {
                let axis = w % 3;
                let restored = prev_dc[axis].wrapping_add(planes[w]);
                prev_dc[axis] = restored;
                planes[w] = restored;
            }

            let mut planner = FftPlanner::<f64>::new();
            let mut line_rec = vec![0.0_f64; frames];
            let mut line_out = vec![0.0_f64; frames];
            let mut u_hat = vec![0_i32; total];

            for w in 0..worldlines {
                line_rec.fill(0.0);
                for f in 0..kt {
                    line_rec[f] = (planes[f * worldlines + w] as f64) * qstep;
                }
                idct2_1d(&line_rec, &mut line_out, &mut planner);
                let base = w * frames;
                for t in 0..frames {
                    u_hat[base + t] = safe_round_i32(line_out[t]);
                }
            }
            Ok(u_hat)
        }
        MdSpectralMode::CoupledSvdDct { r_spatial, kt } => {
            let r = r_spatial as usize;
            let kt = kt as usize;
            validate_md_svd_complexity(n_atoms, frames, r, kt)?;

            let anchor_bytes = worldlines
                .checked_mul(4)
                .ok_or(DecodeError::InvalidSpectralParams)?;
            let temp_bytes = r
                .checked_mul(kt)
                .and_then(|v| v.checked_mul(2))
                .ok_or(DecodeError::InvalidSpectralParams)?;
            let load_elems = r
                .checked_mul(worldlines)
                .ok_or(DecodeError::InvalidSpectralParams)?;
            let load_bytes = load_elems
                .checked_mul(4)
                .ok_or(DecodeError::InvalidSpectralParams)?;
            let expected_bytes = anchor_bytes
                .checked_add(temp_bytes)
                .and_then(|v| v.checked_add(load_bytes))
                .ok_or(DecodeError::InvalidSpectralParams)?;
            if raw.len() != expected_bytes {
                return Err(DecodeError::SectionLengthMismatch);
            }

            let mut anchors = Vec::with_capacity(worldlines);
            let mut prev_anchor = [0_i32; 3];
            for (w, ch) in raw[..anchor_bytes].chunks_exact(4).enumerate() {
                let axis = w % 3;
                let diff = i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                let a0 = prev_anchor[axis].wrapping_add(diff);
                prev_anchor[axis] = a0;
                anchors.push(a0);
            }

            let temp_end = anchor_bytes + temp_bytes;
            let mut temp_iter = raw[anchor_bytes..temp_end].chunks_exact(2);
            let mut planner = FftPlanner::<f64>::new();
            let mut rec_coeff = vec![0.0_f64; frames];
            let mut dq_basis_t = vec![0.0_f64; r * frames];
            for mode_idx in 0..r {
                rec_coeff.fill(0.0);
                for f in 0..kt {
                    let ch = temp_iter.next().ok_or(DecodeError::TruncatedInput)?;
                    let q = i16::from_le_bytes([ch[0], ch[1]]);
                    rec_coeff[f] = (q as f64) / SVD_TEMPORAL_BASIS_SCALE;
                }
                idct2_1d(
                    &rec_coeff,
                    &mut dq_basis_t[mode_idx * frames..(mode_idx + 1) * frames],
                    &mut planner,
                );
            }
            orthonormalize_rows(&mut dq_basis_t, r, frames);

            let mut dq_loadings = Vec::with_capacity(load_elems);
            for ch in raw[temp_end..].chunks_exact(4) {
                let q = i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                dq_loadings.push((q as f64) * qstep);
            }

            Ok(reconstruct_coupled_svd(
                &anchors,
                &dq_loadings,
                &dq_basis_t,
                worldlines,
                frames,
                r,
            ))
        }
    }
}

/// Encodes a 3D Periodic-Boundary Molecular Dynamics trajectory (`MdTrajectory`) into a
/// self-contained `.sgmd` v1 byte vector (60-byte header + `Z` + optional `G`).
///
/// Oracle isolation guarantee: accepts ONLY observed `traj` and `config`.
pub fn encode_md(traj: &MdTrajectory, config: &MdEncodeConfig) -> Result<Vec<u8>, EncodeError> {
    traj.validate()?;
    let total = traj.total_coords();
    let frames = traj.frames;

    let (opt_k_est, target_u) = match config.carry_mode {
        MdCarryMode::TorusZeroCarry | MdCarryMode::FundamentalDomainCarry => {
            let unw = unwrap_worldlines_1d(traj)?;
            (Some(unw.k_est), unw.u_est)
        }
        MdCarryMode::NoUnwrapRaw => (None, traj.coords.clone()),
    };

    let (spec_raw, u_hat) = encode_md_spectral(
        &target_u,
        traj.n_atoms,
        traj.frames,
        config.spectral_mode,
        config.quant_step,
    )?;
    let z_compressed = zstd_compress_md(&spec_raw)?;

    let (carry_flag, g_compressed) = match config.carry_mode {
        MdCarryMode::TorusZeroCarry => (CARRY_TORUS_ZERO, Vec::new()),
        MdCarryMode::NoUnwrapRaw => (CARRY_NO_UNWRAP_RAW, Vec::new()),
        MdCarryMode::FundamentalDomainCarry => {
            let k_vec = opt_k_est.as_ref().unwrap();
            let mut entries = Vec::new();
            for a in 0..traj.n_atoms {
                for d in 0..3 {
                    let m = traj.grid_moduli[d];
                    let m64 = m as i64;
                    let peak = m - 1;
                    let base = (a * 3 + d) * frames;
                    for t in 0..frames {
                        let idx = base + t;
                        let uh = u_hat[idx];
                        let k_pred = (uh as i64).div_euclid(m64);
                        let dk64 = (k_vec[idx] as i64) - k_pred;
                        if dk64 < (i32::MIN as i64) || dk64 > (i32::MAX as i64) {
                            return Err(EncodeError::InvalidConfig("MD carry delta_k overflow"));
                        }
                        let dk = dk64 as i32;
                        let _ = reconstruct_voxel_with_carry_checked(uh, dk, m, peak)
                            .map_err(|_| EncodeError::InvalidConfig("MD carry check overflow"))?;
                        if dk != 0 {
                            entries.push(SparseCarryEntry {
                                index: idx as u32,
                                delta_k: dk,
                            });
                        }
                    }
                }
            }
            if entries.is_empty() {
                (CARRY_FUNDAMENTAL, Vec::new())
            } else {
                let raw_carries = serialize_md_carries(&entries);
                (CARRY_FUNDAMENTAL, zstd_compress_md(&raw_carries)?)
            }
        }
    };

    let (spec_flag, p0, p1) = match config.spectral_mode {
        MdSpectralMode::WorldlineDct1D { kt } => (0_u8, kt, 0_u16),
        MdSpectralMode::CoupledSvdDct { r_spatial, kt } => (FLAG_MD_COUPLED_SVD, r_spatial, kt),
    };
    let flags = carry_flag | spec_flag;

    let mut out = Vec::with_capacity(MD_HEADER_LEN + z_compressed.len() + g_compressed.len());
    out.extend_from_slice(&MD_MAGIC); // 0..4
    out.push(MD_WIRE_VERSION); // 4
    out.push(flags); // 5
    out.extend_from_slice(&0_u16.to_le_bytes()); // 6..8 reserved
    out.extend_from_slice(&(traj.n_atoms as u32).to_le_bytes()); // 8..12
    out.extend_from_slice(&(traj.frames as u32).to_le_bytes()); // 12..16
    for &m in &traj.grid_moduli {
        out.extend_from_slice(&m.to_le_bytes()); // 16..28
    }
    for &l in &traj.box_lengths_angstrom {
        out.extend_from_slice(&l.to_le_bytes()); // 28..40
    }
    out.extend_from_slice(&p0.to_le_bytes()); // 40..42
    out.extend_from_slice(&p1.to_le_bytes()); // 42..44
    out.extend_from_slice(&config.quant_step.to_le_bytes()); // 44..48
    out.extend_from_slice(&(z_compressed.len() as u32).to_le_bytes()); // 48..52
    out.extend_from_slice(&(g_compressed.len() as u32).to_le_bytes()); // 52..56
    debug_assert_eq!(out.len(), 56);

    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&out);
    hasher.update(&z_compressed);
    hasher.update(&g_compressed);
    let crc = hasher.finalize();
    out.extend_from_slice(&crc.to_le_bytes()); // 56..60
    debug_assert_eq!(out.len(), MD_HEADER_LEN);

    out.extend_from_slice(&z_compressed);
    out.extend_from_slice(&g_compressed);
    let _ = total;
    Ok(out)
}

/// Isolated decoder for `.sgmd` v1 packets: reconstructs `MdTrajectory` (including physical
/// periodic box lengths and `[0, M_d)` coordinates) strictly from `&[u8]` with zero external state.
pub fn decode_md(bytes: &[u8]) -> Result<MdTrajectory, DecodeError> {
    let hdr = bytes.get(0..MD_HEADER_LEN).ok_or(DecodeError::TruncatedInput)?;
    if hdr[0..4] != MD_MAGIC {
        return Err(DecodeError::BadMagic);
    }
    let ver = hdr[4];
    if ver != MD_WIRE_VERSION {
        return Err(DecodeError::UnsupportedVersion(ver));
    }
    let flags = hdr[5];
    if (flags & !ALLOWED_MD_FLAGS_MASK) != 0 {
        return Err(DecodeError::InvalidFlags(flags));
    }
    let carry_bits = flags & CARRY_MODE_MASK;
    if carry_bits > CARRY_NO_UNWRAP_RAW {
        return Err(DecodeError::InvalidFlags(flags));
    }
    let reserved = u16::from_le_bytes([hdr[6], hdr[7]]);
    if reserved != 0 {
        return Err(DecodeError::InvalidFlags(flags));
    }

    let n_atoms = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    let frames = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    if n_atoms == 0 || n_atoms > MAX_MD_ATOMS || frames == 0 || frames > MAX_FRAMES {
        return Err(DecodeError::InvalidDimensions);
    }
    let worldlines = n_atoms
        .checked_mul(3)
        .ok_or(DecodeError::InvalidDimensions)?;
    let total_coords = worldlines
        .checked_mul(frames)
        .ok_or(DecodeError::InvalidDimensions)?;
    if total_coords > MAX_VOXELS {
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

    let mut box_lengths_angstrom = [0.0_f32; 3];
    for d in 0..3 {
        let off = 28 + d * 4;
        let l = f32::from_le_bytes([hdr[off], hdr[off + 1], hdr[off + 2], hdr[off + 3]]);
        if !l.is_finite() || l <= 0.0 || l > 1.0e6 {
            return Err(DecodeError::NonFiniteQuantStep);
        }
        box_lengths_angstrom[d] = l;
    }

    let p0 = u16::from_le_bytes([hdr[40], hdr[41]]);
    let p1 = u16::from_le_bytes([hdr[42], hdr[43]]);
    let quant_step = f32::from_le_bytes([hdr[44], hdr[45], hdr[46], hdr[47]]);
    if !quant_step.is_finite() || quant_step <= 0.0 || quant_step > 1.0e7 {
        return Err(DecodeError::NonFiniteQuantStep);
    }

    let z_len = u32::from_le_bytes([hdr[48], hdr[49], hdr[50], hdr[51]]) as usize;
    let g_len = u32::from_le_bytes([hdr[52], hdr[53], hdr[54], hdr[55]]) as usize;
    let expected_crc = u32::from_le_bytes([hdr[56], hdr[57], hdr[58], hdr[59]]);

    if carry_bits != CARRY_FUNDAMENTAL && g_len != 0 {
        return Err(DecodeError::SectionLengthMismatch);
    }

    let z_end = MD_HEADER_LEN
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

    let z_slice = &bytes[MD_HEADER_LEN..z_end];
    let g_slice = &bytes[z_end..g_end];

    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&hdr[0..56]);
    hasher.update(z_slice);
    hasher.update(g_slice);
    if hasher.finalize() != expected_crc {
        return Err(DecodeError::ChecksumMismatch);
    }

    let spectral_mode = if (flags & FLAG_MD_COUPLED_SVD) != 0 {
        MdSpectralMode::CoupledSvdDct {
            r_spatial: p0,
            kt: p1,
        }
    } else {
        if p1 != 0 {
            return Err(DecodeError::InvalidSpectralParams);
        }
        MdSpectralMode::WorldlineDct1D { kt: p0 }
    };

    // Pre-validate exact raw spectral byte size & complexity BEFORE `zstd` decompression
    let expected_z_raw = match spectral_mode {
        MdSpectralMode::WorldlineDct1D { kt } => {
            let kt = kt as usize;
            if kt == 0 || kt > frames {
                return Err(DecodeError::InvalidSpectralParams);
            }
            kt.checked_mul(worldlines)
                .and_then(|v| v.checked_mul(4))
                .ok_or(DecodeError::InvalidSpectralParams)?
        }
        MdSpectralMode::CoupledSvdDct { r_spatial, kt } => {
            let r = r_spatial as usize;
            let kt = kt as usize;
            validate_md_svd_complexity(n_atoms, frames, r, kt)?;
            let anchor_b = worldlines
                .checked_mul(4)
                .ok_or(DecodeError::InvalidSpectralParams)?;
            let temp_b = r
                .checked_mul(kt)
                .and_then(|v| v.checked_mul(2))
                .ok_or(DecodeError::InvalidSpectralParams)?;
            let load_b = r
                .checked_mul(worldlines)
                .and_then(|v| v.checked_mul(4))
                .ok_or(DecodeError::InvalidSpectralParams)?;
            anchor_b
                .checked_add(temp_b)
                .and_then(|v| v.checked_add(load_b))
                .ok_or(DecodeError::InvalidSpectralParams)?
        }
    };

    let z_raw = zstd_decompress_bounded_md(z_slice, expected_z_raw)?;
    if z_raw.len() != expected_z_raw {
        return Err(DecodeError::SectionLengthMismatch);
    }

    let u_hat = decode_md_spectral(&z_raw, n_atoms, frames, spectral_mode, quant_step)?;

    let coords = match carry_bits {
        CARRY_TORUS_ZERO => {
            let mut out = vec![0_i32; total_coords];
            for a in 0..n_atoms {
                for d in 0..3 {
                    let m = grid_moduli[d] as i64;
                    let base = (a * 3 + d) * frames;
                    for t in 0..frames {
                        out[base + t] = ((u_hat[base + t] as i64).rem_euclid(m)) as i32;
                    }
                }
            }
            out
        }
        CARRY_NO_UNWRAP_RAW => {
            let mut out = vec![0_i32; total_coords];
            for a in 0..n_atoms {
                for d in 0..3 {
                    let peak = grid_moduli[d] - 1;
                    let base = (a * 3 + d) * frames;
                    for t in 0..frames {
                        out[base + t] = u_hat[base + t].clamp(0, peak);
                    }
                }
            }
            out
        }
        CARRY_FUNDAMENTAL => {
            let carries = if g_len == 0 {
                Vec::new()
            } else {
                let max_g_raw = total_coords
                    .saturating_mul(10)
                    .saturating_add(4)
                    .min(MAX_DECOMPRESSED_BYTES);
                let g_raw = zstd_decompress_bounded_md(g_slice, max_g_raw)?;
                deserialize_md_carries(&g_raw, total_coords)?
            };

            let mut out = vec![0_i32; total_coords];
            let mut c_iter = carries.iter().peekable();
            for a in 0..n_atoms {
                for d in 0..3 {
                    let m = grid_moduli[d];
                    let peak = m - 1;
                    let base = (a * 3 + d) * frames;
                    for t in 0..frames {
                        let idx = base + t;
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
                        out[idx] = reconstruct_voxel_with_carry_checked(u_hat[idx], dk, m, peak)?;
                    }
                }
            }
            out
        }
        _ => unreachable!(),
    };

    Ok(MdTrajectory {
        n_atoms,
        frames,
        grid_moduli,
        box_lengths_angstrom,
        coords,
    })
}

/// Computes exact bits per scalar coordinate (`bpc`) counting all header, box, spectral, and carry bytes.
#[inline]
pub fn compute_md_bpc(num_bytes: usize, total_coords: usize) -> f64 {
    (num_bytes as f64) * 8.0 / (total_coords as f64)
}
