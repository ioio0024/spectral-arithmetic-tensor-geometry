/-
Copyright (c) 2026 Spectral Arithmetic Tensor Geometry Project. All rights reserved.
 Formalization of Quotient Prediction and Ternary Boundary-Carry Correction (`δk ∈ {-1, 0, 1}`)
 for modular 3D/space-time tensor streams (`Y ∈ [0, M)` with `M = 2^s`).

 Division Convention & Codec Implementation Precondition:
 All integer divisions `/` and remainders `%` in this module use Lean 4's Euclidean convention
 (`Int.ediv` / `Int.emod`, satisfying `M * (uHat / M) + uHat % M = uHat` with `0 ≤ uHat % M < M`
 for `1 ≤ M`). Downstream Rust implementations MUST use `div_euclid` and `rem_euclid` (never
 truncating `/` or `%` on negative `uHat`), otherwise `predictedQuotient` shifts by `+1` on
 negative `uHat` and invalidates `carry_residual_ternary`.
-/

namespace SATG

/-- Zero-bit wrap quotient predicted deterministically by the decoder via Euclidean floor division. -/
def predictedQuotient (M uHat : Int) : Int :=
  uHat / M

/-- Sparse boundary-carry residual `δk = k - ⌊uHat / M⌋` computed by the encoder relative to its
    chosen integer sheet `k` (`u = y + M * k`). Note: If `|l| > M`, `δk` may exceed `{-1, 0, 1}`
    and requires a general integer escape code in the bitstream. -/
def carryResidual (M k uHat : Int) : Int :=
  k - predictedQuotient M uHat

/-- Unclamped decoder reconstruction from `uHat` and transmitted carry `δk`. -/
def reconstructWithCarry (M uHat δk : Int) : Int :=
  uHat - M * (predictedQuotient M uHat + δk)

/-- Clamping operator projecting an unclamped reconstruction onto the valid sensor range `[0, M - 1]`. -/
def clampModRange (M x : Int) : Int :=
  if x < 0 then 0 else if M ≤ x then M - 1 else x

/-- Core algebraic identity: for `1 ≤ M` and `uHat = y + M * k - l`,
    `predictedQuotient M uHat = k + (y - l) / M`. -/
theorem predictedQuotient_eq_add_div
    (M y k uHat l : Int)
    (hM : 1 ≤ M)
    (hu : uHat = y + M * k - l) :
    predictedQuotient M uHat = k + (y - l) / M := by
  dsimp [predictedQuotient]
  have hrewrite : uHat = (y - l) + M * k := by omega
  rw [hrewrite]
  have hdiv : ((y - l) + M * k) / M = (y - l) / M + k :=
    Int.add_mul_ediv_left (y - l) k (by omega)
  omega

/-- Core algebraic identity: `carryResidual M k uHat = -((y - l) / M)`. -/
theorem carryResidual_eq_neg_div
    (M y k uHat l : Int)
    (hM : 1 ≤ M)
    (hu : uHat = y + M * k - l) :
    carryResidual M k uHat = -((y - l) / M) := by
  dsimp [carryResidual]
  have hpred := predictedQuotient_eq_add_div M y k uHat l hM hu
  omega

/-- Core Positive Theorem 1 (Ternary Carry Bound):
    For any modulus `1 ≤ M`, wrapped sample `0 ≤ y < M`, integer sheet `k`, and reconstructed
    unwrapped value `uHat = y + M * k - l` with `-M ≤ l ≤ M`, `carryResidual` lies strictly in
    `{-1, 0, 1}`. Unlike `reconstruct_with_carry_exact_error`, this bound depends crucially on
    `predictedQuotient` being Euclidean floor division `uHat / M`. -/
theorem carry_residual_ternary
    (M y k uHat l : Int)
    (hM : 1 ≤ M)
    (hy0 : 0 ≤ y)
    (hyM : y < M)
    (hu : uHat = y + M * k - l)
    (hl_low : -M ≤ l)
    (hl_high : l ≤ M) :
    -1 ≤ carryResidual M k uHat ∧ carryResidual M k uHat ≤ 1 := by
  rw [carryResidual_eq_neg_div M y k uHat l hM hu]
  have h_ediv : M * ((y - l) / M) + (y - l) % M = y - l :=
    Int.mul_ediv_add_emod (y - l) M
  have h_mod0 : 0 ≤ (y - l) % M := Int.emod_nonneg (y - l) (by omega)
  have h_modM : (y - l) % M < M := Int.emod_lt_of_pos (y - l) (by omega)
  have hq_ge : -1 ≤ (y - l) / M :=
    Decidable.byContradiction fun hlt => by
      have hq_le : (y - l) / M ≤ -2 := by omega
      have hmul : M * ((y - l) / M) ≤ M * (-2) :=
        Int.mul_le_mul_of_nonneg_left hq_le (by omega)
      omega
  have hq_le : (y - l) / M ≤ 1 :=
    Decidable.byContradiction fun hgt => by
      have hq_ge2 : 2 ≤ (y - l) / M := by omega
      have hmul : M * 2 ≤ M * ((y - l) / M) :=
        Int.mul_le_mul_of_nonneg_left hq_ge2 (by omega)
      omega
  omega

/-- Core Positive Theorem 2 (Interior Carry Vanishing):
    Whenever `l ≤ y` and `y < M + l` (every voxel outside a thin `|l|`-band around `0` and `M`),
    `carryResidual M k uHat = 0`, explaining why `δk` is sparse when `|l| ≪ M`. -/
theorem carry_residual_zero_on_interior
    (M y k uHat l : Int)
    (hM : 1 ≤ M)
    (hu : uHat = y + M * k - l)
    (h_margin_low : l ≤ y)
    (h_margin_high : y < M + l) :
    carryResidual M k uHat = 0 := by
  rw [carryResidual_eq_neg_div M y k uHat l hM hu]
  have h_ediv : M * ((y - l) / M) + (y - l) % M = y - l :=
    Int.mul_ediv_add_emod (y - l) M
  have h_mod0 : 0 ≤ (y - l) % M := Int.emod_nonneg (y - l) (by omega)
  have h_modM : (y - l) % M < M := Int.emod_lt_of_pos (y - l) (by omega)
  have hq_nonneg : 0 ≤ (y - l) / M :=
    Decidable.byContradiction fun hneg => by
      have hq_le : (y - l) / M ≤ -1 := by omega
      have hmul : M * ((y - l) / M) ≤ M * (-1) :=
        Int.mul_le_mul_of_nonneg_left hq_le (by omega)
      omega
  have hq_le0 : (y - l) / M ≤ 0 :=
    Decidable.byContradiction fun hpos => by
      have hq_ge1 : 1 ≤ (y - l) / M := by omega
      have hmul : M * 1 ≤ M * ((y - l) / M) :=
        Int.mul_le_mul_of_nonneg_left hq_ge1 (by omega)
      omega
  omega

/-- Algebraic Cancellation Identity (Exact Unclamped Carry Reconstruction):
    Assuming the encoder transmits the exact `δk = carryResidual M k uHat` corresponding to the
    same integer sheet `k` used to construct `u = y + M * k` (with `uHat = u - l`), unclamped
    reconstruction cancels `predictedQuotient` algebraically and yields error `-l`.
    (See `reconstruct_with_mismatched_carry_error` for the penalty when `δkEst ≠ δk`.) -/
theorem reconstruct_with_carry_exact_error
    (M y k uHat l : Int)
    (hu : uHat = y + M * k - l) :
    reconstructWithCarry M uHat (carryResidual M k uHat) - y = -l := by
  dsimp [reconstructWithCarry, carryResidual]
  have hsum : predictedQuotient M uHat + (k - predictedQuotient M uHat) = k := by omega
  rw [hsum]
  omega

/-- Failure / Mismatch Penalty Theorem (Corrupted Carry or Wrong Unwrapped Sheet):
    If a lossy/corrupted carry `δkEst` differs from `carryResidual M k uHat` (or equivalently
    if the decoder applies sheet `kEst ≠ k`), the reconstruction incurs a full modular jump
    penalty `M * (carryResidual M k uHat - δkEst) - l`. -/
theorem reconstruct_with_mismatched_carry_error
    (M y k uHat l δkEst : Int)
    (hu : uHat = y + M * k - l) :
    reconstructWithCarry M uHat δkEst - y =
      M * (carryResidual M k uHat - δkEst) - l := by
  dsimp [reconstructWithCarry, carryResidual]
  have hmul :
      M * (k - predictedQuotient M uHat - δkEst) =
        M * k - M * (predictedQuotient M uHat + δkEst) := by
    have hrew : k - predictedQuotient M uHat - δkEst = k - (predictedQuotient M uHat + δkEst) := by
      omega
    rw [hrew, Int.mul_sub]
  omega

/-- Clamped Reconstruction Non-Amplification Theorem:
    Projecting the unclamped carry reconstruction `y - l` onto the valid sensor interval `[0, M - 1]`
    never increases the Euclidean error magnitude: `|clamp [0, M-1] (y - l) - y| ≤ |l|`. -/
theorem clamped_reconstruct_abs_error_le
    (M y l : Int)
    (_hM : 1 ≤ M)
    (hy0 : 0 ≤ y)
    (hyM : y < M) :
    Int.natAbs (clampModRange M (y - l) - y) ≤ Int.natAbs l := by
  dsimp [clampModRange]
  by_cases hneg : y - l < 0
  · simp [hneg]
    omega
  · by_cases htop : M ≤ y - l
    · simp [hneg, htop]
      omega
    · simp [hneg, htop]
      have hsub : y - l - y = -l := by omega
      rw [hsub, Int.natAbs_neg]
      exact Nat.le_refl _

/-- Contrast / Failure Theorem A (Lower Boundary Naive Modulo Wrap-Flip Spike):
    Omitting `carryResidual` (`uHat % M`) near `y = 0` (`0 ≤ y < l < M`) causes a strictly positive
    wrap-around spike `(uHat % M) - y = M - l > 0`. -/
theorem naive_modulo_wrap_flip_spike
    (M y k uHat l : Int)
    (hM : 1 ≤ M)
    (hy0 : 0 ≤ y)
    (h_cross : y < l)
    (hlM : l < M)
    (hu : uHat = y + M * k - l) :
    (uHat % M) - y = M - l ∧ 0 < (uHat % M) - y := by
  have hrewrite : uHat = ((y - l) + M) + M * (k - 1) := by
    have hmul : M * (k - 1) = M * k - M * 1 := Int.mul_sub M k 1
    omega
  rw [hrewrite]
  have hmod1 : (((y - l) + M) + M * (k - 1)) % M = ((y - l) + M) % M :=
    Int.add_mul_emod_self_left ((y - l) + M) M (k - 1)
  rw [hmod1]
  have h_ediv : M * (((y - l) + M) / M) + ((y - l) + M) % M = (y - l) + M :=
    Int.mul_ediv_add_emod ((y - l) + M) M
  have h_mod0 : 0 ≤ ((y - l) + M) % M := Int.emod_nonneg ((y - l) + M) (by omega)
  have h_modM : ((y - l) + M) % M < M := Int.emod_lt_of_pos ((y - l) + M) (by omega)
  have hq0 : ((y - l) + M) / M = 0 := by
    have hq_nonneg : 0 ≤ ((y - l) + M) / M :=
      Decidable.byContradiction fun hneg => by
        have hle : ((y - l) + M) / M ≤ -1 := by omega
        have hmul : M * (((y - l) + M) / M) ≤ M * (-1) :=
          Int.mul_le_mul_of_nonneg_left hle (by omega)
        omega
    have hq_le0 : ((y - l) + M) / M ≤ 0 :=
      Decidable.byContradiction fun hpos => by
        have hge : 1 ≤ ((y - l) + M) / M := by omega
        have hmul : M * 1 ≤ M * (((y - l) + M) / M) :=
          Int.mul_le_mul_of_nonneg_left hge (by omega)
        omega
    omega
  rw [hq0] at h_ediv
  omega

/-- Contrast / Failure Theorem B (Upper Boundary Naive Modulo Wrap-Flip Spike):
    Symmetrically, near `y = M - 1` when `-M < l < 0` and `M + l ≤ y < M`, naive modulo `uHat % M`
    wraps down across `M` and produces a strictly negative spike `(uHat % M) - y = -M - l < 0`. -/
theorem naive_modulo_upper_wrap_flip_spike
    (M y k uHat l : Int)
    (hM : 1 ≤ M)
    (hl_low : -M < l)
    (_hl_neg : l < 0)
    (h_cross : M + l ≤ y)
    (hyM : y < M)
    (hu : uHat = y + M * k - l) :
    (uHat % M) - y = -M - l ∧ (uHat % M) - y < 0 := by
  have hrewrite : uHat = ((y - l) - M) + M * (k + 1) := by
    have hmul : M * (k + 1) = M * k + M * 1 := Int.mul_add M k 1
    omega
  rw [hrewrite]
  have hmod1 : (((y - l) - M) + M * (k + 1)) % M = ((y - l) - M) % M :=
    Int.add_mul_emod_self_left ((y - l) - M) M (k + 1)
  rw [hmod1]
  have h_ediv : M * (((y - l) - M) / M) + ((y - l) - M) % M = (y - l) - M :=
    Int.mul_ediv_add_emod ((y - l) - M) M
  have h_mod0 : 0 ≤ ((y - l) - M) % M := Int.emod_nonneg ((y - l) - M) (by omega)
  have h_modM : ((y - l) - M) % M < M := Int.emod_lt_of_pos ((y - l) - M) (by omega)
  have hq0 : ((y - l) - M) / M = 0 := by
    have hq_nonneg : 0 ≤ ((y - l) - M) / M :=
      Decidable.byContradiction fun hneg => by
        have hle : ((y - l) - M) / M ≤ -1 := by omega
        have hmul : M * (((y - l) - M) / M) ≤ M * (-1) :=
          Int.mul_le_mul_of_nonneg_left hle (by omega)
        omega
    have hq_le0 : ((y - l) - M) / M ≤ 0 :=
      Decidable.byContradiction fun hpos => by
        have hge : 1 ≤ ((y - l) - M) / M := by omega
        have hmul : M * 1 ≤ M * (((y - l) - M) / M) :=
          Int.mul_le_mul_of_nonneg_left hge (by omega)
        omega
    omega
  rw [hq0] at h_ediv
  omega

end SATG
