//! Blind 3D spatiotemporal modular unwrapper and Euclidean quotient-carry extractor.
//!
//! Strict Anti-Oracle Guarantee:
//! Every routine in this module operates SOLELY on the observed wrapped tensor `Y`
//! and declared modulus `M = 2^q`. Ground-truth unwrapped fields or jump maps are
//! never accepted as arguments.
//!
//! Euclidean Division Contract (`QuotientCarry.lean`):
//! Predicted wrap quotients `k_pred = u_hat.div_euclid(modulus)` use Euclidean floor
//! division (`0 <= u_hat.rem_euclid(modulus) < modulus`) matching Lean 4's `Int.ediv`.

use crate::spectral::{dct3d_forward, dct3d_inverse};
use crate::Tensor3D;
use std::f64::consts::PI;

/// Result of blind 3D modular decomposition `U = Y + 2^q * K` on `Y`.
pub struct BlindUnwrapResult {
    /// Integer wrap sheet indices `k_est` (`K = 2^q * k_est`).
    pub k_est: Vec<i32>,
    /// Unwrapped integer field `u_est = y + 2^q * k_est`.
    pub u_est: Vec<i32>,
}

/// Principal wrapped difference `W_M(delta) in [-M/2, M/2)` using strict `rem_euclid`.
#[inline]
pub fn wrap_principal_diff(delta: i32, modulus: i32) -> i32 {
    if modulus <= 0 {
        return 0;
    }
    let m = modulus as i64;
    let half = m / 2;
    (((delta as i64) + half).rem_euclid(m) - half) as i32
}

/// Blindly estimates the integer wrap sheet `k_est` and unwrapped volume `u_est = y + M * k_est`
/// from observed 3D volume `y` using 3D homogeneous-Neumann DCT-Poisson least-squares integration
/// followed by exact integer lattice projection onto `y + M * Z`.
pub fn blind_unwrap_3d(y: &Tensor3D, jump_exp_q: u8) -> BlindUnwrapResult {
    if y.validate().is_err() || jump_exp_q == 0 || jump_exp_q > y.bit_depth {
        return BlindUnwrapResult {
            k_est: vec![0; y.data.len()],
            u_est: y.data.clone(),
        };
    }
    let modulus = 1_i32 << (jump_exp_q as u32);
    let frames = y.frames;
    let height = y.height;
    let width = y.width;
    let total = y.len();
    let plane_stride = height * width;

    if total <= 1 {
        return BlindUnwrapResult {
            k_est: vec![0; total],
            u_est: y.data.clone(),
        };
    }

    // Assemble discrete Neumann Laplacian right-hand side `rhs = D^T g` where `L u = D^T D u = D^T g`
    // and `g` is the wrapped principal difference along x, y, and t.
    let mut rhs = vec![0.0_f64; total];

    // Horizontal wrapped differences `gx[t, r, c] = W_M(y[t, r, c + 1] - y[t, r, c])`
    if width > 1 {
        for t in 0..frames {
            for r in 0..height {
                let base = t * plane_stride + r * width;
                for c in 0..(width - 1) {
                    let dy = y.data[base + c + 1] - y.data[base + c];
                    let gx = wrap_principal_diff(dy, modulus) as f64;
                    rhs[base + c] -= gx;
                    rhs[base + c + 1] += gx;
                }
            }
        }
    }

    // Vertical wrapped differences `gy[t, r, c] = W_M(y[t, r + 1, c] - y[t, r, c])`
    if height > 1 {
        for t in 0..frames {
            let base_t = t * plane_stride;
            for r in 0..(height - 1) {
                let row0 = base_t + r * width;
                let row1 = base_t + (r + 1) * width;
                for c in 0..width {
                    let dy = y.data[row1 + c] - y.data[row0 + c];
                    let gy = wrap_principal_diff(dy, modulus) as f64;
                    rhs[row0 + c] -= gy;
                    rhs[row1 + c] += gy;
                }
            }
        }
    }

    // Temporal wrapped differences `gt[t, r, c] = W_M(y[t + 1, r, c] - y[t, r, c])`
    if frames > 1 {
        for t in 0..(frames - 1) {
            let base0 = t * plane_stride;
            let base1 = (t + 1) * plane_stride;
            for i in 0..plane_stride {
                let dy = y.data[base1 + i] - y.data[base0 + i];
                let gt = wrap_principal_diff(dy, modulus) as f64;
                rhs[base0 + i] -= gt;
                rhs[base1 + i] += gt;
            }
        }
    }

    // Solve `(Lambda_t + Lambda_y + Lambda_x) U_tilde = DCT3D(rhs)` via separable 3D DCT-II / DCT-III.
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

    // Anchor DC offset at voxel 0 so `k_est[0] = 0` (global constant folded into spectral DC).
    let anchor_shift = (y.data[0] as f64) - rhs[0];
    let mod64 = modulus as i64;
    let half_m = mod64 / 2;

    // Project continuous Poisson solution strictly onto the integer sheet `y + M * Z`.
    let mut k_est = Vec::with_capacity(total);
    let mut u_est = Vec::with_capacity(total);
    for i in 0..total {
        let u_cont = (rhs[i] + anchor_shift).round();
        let u_cont64 = if !u_cont.is_finite() {
            y.data[i] as i64
        } else {
            u_cont.clamp((i32::MIN / 2) as f64, (i32::MAX / 2) as f64) as i64
        };
        let yi = y.data[i] as i64;
        let diff = u_cont64 - yi;
        let k64 = (diff + half_m).div_euclid(mod64);
        let u64 = yi + mod64 * k64;
        k_est.push(k64.clamp(i32::MIN as i64, i32::MAX as i64) as i32);
        u_est.push(u64.clamp(i32::MIN as i64, i32::MAX as i64) as i32);
    }

    BlindUnwrapResult { k_est, u_est }
}

/// Sparse non-zero boundary-carry entry `(flat_voxel_index, delta_k)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseCarryEntry {
    pub index: u32,
    pub delta_k: i32,
}

/// Computes the sparse boundary-carry stream `delta_k = k_est - u_hat.div_euclid(modulus)`
/// matching `QuotientCarry.lean` (`carryResidual`).
pub fn extract_sparse_carries(k_est: &[i32], u_hat: &[i32], jump_exp_q: u8) -> Vec<SparseCarryEntry> {
    assert_eq!(k_est.len(), u_hat.len());
    let q_safe = jump_exp_q.clamp(1, 30);
    let mod64 = 1_i64 << (q_safe as u32);
    let mut entries = Vec::new();
    for (idx, (&k, &uh)) in k_est.iter().zip(u_hat.iter()).enumerate() {
        let k_pred = (uh as i64).div_euclid(mod64);
        let delta_k64 = (k as i64) - k_pred;
        let delta_k = delta_k64.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        if delta_k != 0 {
            entries.push(SparseCarryEntry {
                index: idx as u32,
                delta_k,
            });
        }
    }
    entries
}
