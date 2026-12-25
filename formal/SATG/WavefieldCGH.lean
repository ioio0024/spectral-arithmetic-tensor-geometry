/-
Copyright (c) 2026 Spectral Arithmetic Tensor Geometry Project. All rights reserved.
 Formalization of Track 3: 3D Wavefields & Phase-Only Computer-Generated Holograms (CGH)
 (`T × H × W`), signed unit-root phasor algebra over commutative rings, calibrated `2π`-SLM
 zero-carry phasor & far-field diffraction invariance, `[0, M-1]` clamping boundary distortion vs.
 zero-carry modulo exactness, dispersive / wavelength-mismatched SLM (`ζ^M ≠ 1`) wrap-flip faults
 cured by sparse Euclidean carries, non-unwrapped midpoint destructive interference in `ℤ[ζ_8]`,
 quadratic Fresnel-lens chirp curvature vs. Nyquist focal-pitch aliasing, and binary `π`-phase
 Dammann grating unwrapping failure.

 Physical & Algebraic Scope Note:
 A phase-only Spatial Light Modulator (SLM) maps each integer pixel command `y ∈ [0, M)` (`M ≥ 2`)
 to a complex optical phasor `ψ(y) = exp(i α (2π / M) y)`. Modeling the unit-modulus elementary
 phase step algebraically as an invertible element `ζ ∈ R` (`ζ * ζInv = 1`) in any `CommRingModel R`
 (with `ζ^M = 1` for an ideal `2π`-calibrated SLM at design wavelength `λ₀`, and `ζ^M = η ≠ 1` for
 a dispersive / thermally drifted / multi-wavelength SLM at `λ ≠ λ₀`), we prove:
 1. Signed exponentiation `zpowUnit ζ ζInv : Int → R` is an exact group homomorphism (`zpowUnit_add`),
 2. For `2π`-calibrated SLMs (`ζ^M = 1`), carry-free modulo `uHat % M` reproduces `ζ^(y - l)`
    identically across arbitrary wrap sheets `k ∈ ℤ` with ZERO carry bits
    (`calibrated_slm_phasor_zero_carry_exact`),
 3. Unlike Track 1 linear sensors where `[0, M-1]` clamping reduces Euclidean error, clamping a
    carry-corrected phase `clampModRange M (y - l)` on a `2π`-calibrated SLM introduces non-zero
    circular phase bias `l ≠ 0` and phasor mismatch at negative boundary excursions (`y = 0, l > 0`),
    making unclamped zero-carry modulo strictly more faithful (`clamped_carry_vs_zero_carry_boundary_bias`),
 4. Conversely, on a dispersive / miscalibrated SLM (`ζ^M = η ≠ 1`), omitting carries across a
    boundary wrap flip (`0 ≤ y < l < M`) multiplies the phasor by `η ≠ 1` (flipping wavefield sign
    `ψ ↦ -ψ` in our concrete `Cyclo8` half-wave witness `M = 4, ζ_8^4 = -1`), whereas transmitting
    `carryResidual M k uHat` restores `ζ^(y - l)` identically (`miscalibrated_slm_wrap_flip_phasor_fault`),
 5. Non-unwrapped linear averaging across a `2π` Fresnel fringe (`7 → 1` in `M = 8` `Cyclo8`) lands
    at `yRawAvg = 4` (`ζ_8^4 = -1`), causing complete coherent destructive nulling `1 + ζ_8^4 = 0`
    (`raw_phase_smoothing_destructive_null_cyclo8`),
 6. By operator linearity of `dft1D N ω`, far-field / angular-spectrum propagated spectra of
    carry-free `uHat % M` equal those of `y - l` at every spatial frequency when `ζ^M = 1`
    (`calibrated_farfield_dft_zero_carry_invariance`),
 7. Unwrapped discrete quadratic Fresnel chirps `u(x) = c0 + c1*x + κ*x^2` have constant second
    difference `2*κ` across the aperture until local slope hits the half-period Nyquist radius
    (`fresnel_chirp_second_diff_and_nyquist_limit`), and
 8. Binary `π`-phase Dammann gratings `y(x) ∈ {0, H}` (`M = 2H`) alias every alternating edge to `-H`,
    turning a stationary grating into a runaway linear ramp `-H * x` under 1D unwrapping
    (`binary_pi_grating_unwrap_ramp_aliasing`).
-/

import SATG.Basic
import SATG.QuotientCarry
import SATG.BitReversalDFT
import SATG.PeriodicMD

namespace SATG

/-! ## 1. Signed Unit-Root Optical Phasor Group Algebra over `CommRingModel R` -/

/-- Signed integer power `ζ^n` (`n : Int`) for an invertible phasor step `ζ` with inverse `ζInv`
    (`ζ * ζInv = 1`) in any `CommRingModel R`. -/
def zpowUnit {R : Type} [CommRingModel R] (ζ ζInv : R) (n : Int) : R :=
  if 0 ≤ n then
    CommRingModel.pow ζ n.toNat
  else
    CommRingModel.pow ζInv (-n).toNat

theorem pow_nat_sub_cancel {R : Type} [CommRingModel R] (a b : R)
    (hab : CommRingModel.mul a b = CommRingModel.one) :
    ∀ (m n : Nat),
      CommRingModel.mul (CommRingModel.pow a m) (CommRingModel.pow b n) =
        if n ≤ m then CommRingModel.pow a (m - n) else CommRingModel.pow b (n - m)
  | m, 0 => by
    simp [CommRingModel.pow, CommRingModel.mul_one]
  | 0, n + 1 => by
    have hnot : ¬ (n + 1 ≤ 0) := by omega
    simp [hnot, CommRingModel.pow, CommRingModel.one_mul]
  | m + 1, n + 1 => by
    have ih := pow_nat_sub_cancel a b hab m n
    have hcancel :
        CommRingModel.mul (CommRingModel.pow a (m + 1)) (CommRingModel.pow b (n + 1)) =
          CommRingModel.mul (CommRingModel.pow a m) (CommRingModel.pow b n) := by
      calc
        CommRingModel.mul (CommRingModel.pow a (m + 1)) (CommRingModel.pow b (n + 1))
            = CommRingModel.mul (CommRingModel.mul (CommRingModel.pow a m) a)
                (CommRingModel.mul (CommRingModel.pow b n) b) := rfl
        _ = CommRingModel.mul (CommRingModel.pow a m)
              (CommRingModel.mul a (CommRingModel.mul (CommRingModel.pow b n) b)) := by
              rw [CommRingModel.mul_assoc]
        _ = CommRingModel.mul (CommRingModel.pow a m)
              (CommRingModel.mul (CommRingModel.mul a (CommRingModel.pow b n)) b) := by
              rw [← CommRingModel.mul_assoc a (CommRingModel.pow b n) b]
        _ = CommRingModel.mul (CommRingModel.pow a m)
              (CommRingModel.mul (CommRingModel.mul (CommRingModel.pow b n) a) b) := by
              rw [CommRingModel.mul_comm a (CommRingModel.pow b n)]
        _ = CommRingModel.mul (CommRingModel.pow a m)
              (CommRingModel.mul (CommRingModel.pow b n) (CommRingModel.mul a b)) := by
              rw [CommRingModel.mul_assoc (CommRingModel.pow b n) a b]
        _ = CommRingModel.mul (CommRingModel.pow a m)
              (CommRingModel.mul (CommRingModel.pow b n) CommRingModel.one) := by
              rw [hab]
        _ = CommRingModel.mul (CommRingModel.pow a m) (CommRingModel.pow b n) := by
              rw [CommRingModel.mul_one]
    rw [hcancel, ih]
    by_cases hle : n ≤ m
    · have hle1 : n + 1 ≤ m + 1 := by omega
      have hsub : (m + 1) - (n + 1) = m - n := by omega
      simp [hle, hle1, hsub]
    · have hnot1 : ¬ (n + 1 ≤ m + 1) := by omega
      have hsub : (n + 1) - (m + 1) = n - m := by omega
      simp [hle, hnot1, hsub]

/-- Theorem 1 (Signed Optical Phasor Homomorphism Law):
    Whenever `ζ * ζInv = 1` in `R`, `zpowUnit ζ ζInv (a + b) = zpowUnit ζ ζInv a * zpowUnit ζ ζInv b`
    for all signed integers `a, b ∈ ℤ`. -/
theorem zpowUnit_add
    {R : Type} [CommRingModel R]
    (ζ ζInv : R)
    (hInv : CommRingModel.mul ζ ζInv = CommRingModel.one)
    (a b : Int) :
    zpowUnit ζ ζInv (a + b) =
      CommRingModel.mul (zpowUnit ζ ζInv a) (zpowUnit ζ ζInv b) := by
  by_cases ha : 0 ≤ a
  · by_cases hb : 0 ≤ b
    · have hab : 0 ≤ a + b := by omega
      have hnat : (a + b).toNat = a.toNat + b.toNat := by omega
      simp [zpowUnit, ha, hb, hab, hnat, CommRingModel.pow_add]
    · have hbn : ¬ (0 ≤ b) := hb
      simp only [zpowUnit, ha, hbn, ite_true, ite_false]
      rw [pow_nat_sub_cancel ζ ζInv hInv a.toNat (-b).toNat]
      by_cases hab : 0 ≤ a + b
      · have hle : (-b).toNat ≤ a.toNat := by omega
        have hsub : a.toNat - (-b).toNat = (a + b).toNat := by omega
        simp [hab, hle, hsub]
      · have hnle : ¬ ((-b).toNat ≤ a.toNat) := by omega
        have hsub : (-b).toNat - a.toNat = (-(a + b)).toNat := by omega
        simp [hab, hnle, hsub]
  · by_cases hb : 0 ≤ b
    · have han : ¬ (0 ≤ a) := ha
      simp only [zpowUnit, han, hb, ite_false, ite_true]
      rw [CommRingModel.mul_comm, pow_nat_sub_cancel ζ ζInv hInv b.toNat (-a).toNat]
      by_cases hab : 0 ≤ a + b
      · have hle : (-a).toNat ≤ b.toNat := by omega
        have hsub : b.toNat - (-a).toNat = (a + b).toNat := by omega
        simp [hab, hle, hsub]
      · have hnle : ¬ ((-a).toNat ≤ b.toNat) := by omega
        have hsub : (-a).toNat - b.toNat = (-(a + b)).toNat := by omega
        simp [hab, hnle, hsub]
    · have han : ¬ (0 ≤ a) := ha
      have hbn : ¬ (0 ≤ b) := hb
      have hab : ¬ (0 ≤ a + b) := by omega
      have hnat : (-(a + b)).toNat = (-a).toNat + (-b).toNat := by omega
      simp [zpowUnit, han, hbn, hab, hnat, CommRingModel.pow_add]

theorem zpowUnit_mul_nat_period
    {R : Type} [CommRingModel R]
    (ζ ζInv : R)
    (hInv : CommRingModel.mul ζ ζInv = CommRingModel.one)
    (M : Nat)
    (hPeriod : CommRingModel.pow ζ M = CommRingModel.one) :
    ∀ n : Nat, zpowUnit ζ ζInv ((M : Int) * (n : Int)) = CommRingModel.one
  | 0 => by
    simp [zpowUnit, CommRingModel.pow]
  | n + 1 => by
    have ih := zpowUnit_mul_nat_period ζ ζInv hInv M hPeriod n
    have hstep : (M : Int) * ((n + 1 : Nat) : Int) = (M : Int) * (n : Int) + (M : Int) := by
      have hc : ((n + 1 : Nat) : Int) = (n : Int) + 1 := by omega
      rw [hc, Int.mul_add]
      omega
    have hM0 : 0 ≤ (M : Int) := by omega
    have hMpow : zpowUnit ζ ζInv (M : Int) = CommRingModel.pow ζ M := by
      simp [zpowUnit, hM0]
    rw [hstep, zpowUnit_add ζ ζInv hInv, ih, hMpow, hPeriod, CommRingModel.one_mul]

theorem zpowUnit_mul_period
    {R : Type} [CommRingModel R]
    (ζ ζInv : R)
    (hInv : CommRingModel.mul ζ ζInv = CommRingModel.one)
    (M : Nat)
    (hPeriod : CommRingModel.pow ζ M = CommRingModel.one)
    (q : Int) :
    zpowUnit ζ ζInv ((M : Int) * q) = CommRingModel.one := by
  by_cases hq : 0 ≤ q
  · have hqEq : ((q.toNat : Nat) : Int) = q := Int.toNat_of_nonneg hq
    rw [← hqEq]
    exact zpowUnit_mul_nat_period ζ ζInv hInv M hPeriod q.toNat
  · have hnq : 0 ≤ -q := by omega
    have hnqEq : (((-q).toNat : Nat) : Int) = -q := Int.toNat_of_nonneg hnq
    have hpos := zpowUnit_mul_nat_period ζ ζInv hInv M hPeriod (-q).toNat
    rw [hnqEq] at hpos
    have hsum : (M : Int) * q + (M : Int) * (-q) = 0 := by
      rw [← Int.mul_add]
      have hz : q + (-q) = 0 := by omega
      rw [hz, Int.mul_zero]
    have hmul := zpowUnit_add ζ ζInv hInv ((M : Int) * q) ((M : Int) * (-q))
    rw [hsum, hpos, CommRingModel.mul_one] at hmul
    have hz0 : zpowUnit ζ ζInv 0 = CommRingModel.one := by
      simp [zpowUnit, CommRingModel.pow]
    rw [hz0] at hmul
    exact hmul.symm

/-! ## 2. Calibrated `2π`-SLM Zero-Carry Exactness vs. Clamped Carry Distortion vs. Dispersive Fault -/

/-- Theorem 2 (Calibrated `2π`-SLM Phasor Zero-Carry Exactness):
    When an `M`-level phase-only SLM (`1 ≤ M`) is calibrated to an exact `2π` stroke (`ζ^M = 1`),
    for ANY unwrapped approximation `uHat = y + M * k - l`, carry-free modulo projection `uHat % M`
    produces the EXACT same optical phasor `zpowUnit ζ ζInv (y - l)` as ideal unwrapped phase `y - l`
    with ZERO transmitted carry bits, across arbitrary integer sheets `k` and boundary wrap flips. -/
theorem calibrated_slm_phasor_zero_carry_exact
    {R : Type} [CommRingModel R]
    (ζ ζInv : R)
    (hInv : CommRingModel.mul ζ ζInv = CommRingModel.one)
    (M : Nat) (_hM : 1 ≤ M)
    (y k uHat l : Int)
    (hPeriod : CommRingModel.pow ζ M = CommRingModel.one)
    (hu : uHat = y + (M : Int) * k - l) :
    zpowUnit ζ ζInv (uHat % (M : Int)) = zpowUnit ζ ζInv (y - l) := by
  have hdiv : (M : Int) * (uHat / (M : Int)) + uHat % (M : Int) = uHat :=
    Int.mul_ediv_add_emod uHat (M : Int)
  have hrel : uHat % (M : Int) = (y - l) + (M : Int) * (k - uHat / (M : Int)) := by
    have hmul :
        (M : Int) * (k - uHat / (M : Int)) = (M : Int) * k - (M : Int) * (uHat / (M : Int)) :=
      Int.mul_sub (M : Int) k (uHat / (M : Int))
    omega
  rw [hrel, zpowUnit_add ζ ζInv hInv, zpowUnit_mul_period ζ ζInv hInv M hPeriod,
    CommRingModel.mul_one]

/-- Theorem 3 (Clamped Carry Boundary Bias vs. Unclamped Zero-Carry Modulo Exactness on `2π`-SLMs):
    Unlike Track 1 linear sensors where `[0, M-1]` clamping reduces Euclidean error, on a `2π`-periodic
    SLM (`3 ≤ M`, `ζ^M = 1`) at a lower boundary excursion (`y = 0`, `1 ≤ l < M - M / 2`,
    `uHat = y + M * k - l`):
    (1) Zero-carry modulo `uHat % M` incurs ZERO circular clamping bias relative to `y - l`:
        `wrapDiff M ((uHat % M) - (y - l)) = 0`,
    (2) Clamped carry reconstruction `clampModRange M (y - l)` pins `-l` to `0`, introducing a strictly
        positive circular phase bias `wrapDiff M (clampModRange M (y - l) - (y - l)) = l > 0`, and
    (3) For `l = 1` whenever `ζ ≠ 1`, the clamped carry phasor `1` strictly disagrees with the true
        target phasor `ζ^(-1)` whereas zero-carry modulo matches `ζ^(-1)` identically. -/
theorem clamped_carry_vs_zero_carry_boundary_bias
    {R : Type} [CommRingModel R]
    (ζ ζInv : R)
    (hInv : CommRingModel.mul ζ ζInv = CommRingModel.one)
    (M : Nat) (hM3 : 3 ≤ M)
    (_hPeriod : CommRingModel.pow ζ M = CommRingModel.one)
    (k l : Int)
    (hl1 : 1 ≤ l)
    (hlHalf : l < (M : Int) - (M : Int) / 2) :
    let uHat : Int := 0 + (M : Int) * k - l
    wrapDiff (M : Int) ((uHat % (M : Int)) - (0 - l)) = 0 ∧
    wrapDiff (M : Int) (clampModRange (M : Int) (0 - l) - (0 - l)) = l ∧
    (l = 1 → ζ ≠ CommRingModel.one →
      zpowUnit ζ ζInv (clampModRange (M : Int) (0 - l)) ≠ zpowUnit ζ ζInv (0 - l)) := by
  dsimp
  have hM1 : (1 : Int) ≤ (M : Int) := by omega
  have hdiv :
      (M : Int) * ((0 + (M : Int) * k - l) / (M : Int)) +
        (0 + (M : Int) * k - l) % (M : Int) = 0 + (M : Int) * k - l :=
    Int.mul_ediv_add_emod (0 + (M : Int) * k - l) (M : Int)
  have hdiff0 :
      ((0 + (M : Int) * k - l) % (M : Int)) - (0 - l) =
        0 + (M : Int) * (k - (0 + (M : Int) * k - l) / (M : Int)) := by
    have hmul :
        (M : Int) * (k - (0 + (M : Int) * k - l) / (M : Int)) =
          (M : Int) * k - (M : Int) * ((0 + (M : Int) * k - l) / (M : Int)) :=
      Int.mul_sub (M : Int) k ((0 + (M : Int) * k - l) / (M : Int))
    omega
  have hw0 : wrapDiff (M : Int) (((0 + (M : Int) * k - l) % (M : Int)) - (0 - l)) = 0 := by
    rw [hdiff0, wrapDiff_periodic]
    exact (wrapDiff_range_and_id (M : Int) 0 hM1).2 ⟨by omega, by omega⟩
  have hclamp : clampModRange (M : Int) (0 - l) = 0 := by
    unfold clampModRange
    have hneg : 0 - l < 0 := by omega
    simp only [hneg, ite_true]
  have hwl : wrapDiff (M : Int) (clampModRange (M : Int) (0 - l) - (0 - l)) = l := by
    rw [hclamp]
    have hsub : (0 : Int) - (0 - l) = l := by omega
    rw [hsub]
    exact (wrapDiff_range_and_id (M : Int) l hM1).2 ⟨by omega, hlHalf⟩
  refine ⟨hw0, hwl, ?_⟩
  intro hlEq1 hζNe1 hEqPhasor
  rw [hclamp, hlEq1] at hEqPhasor
  have hLeft : zpowUnit ζ ζInv 0 = CommRingModel.one := by
    simp [zpowUnit, CommRingModel.pow]
  have hRight : zpowUnit ζ ζInv (0 - 1) = ζInv := by
    unfold zpowUnit
    have hn : ¬ (0 ≤ (0 - 1 : Int)) := by omega
    simp only [hn, ite_false]
    change CommRingModel.pow ζInv 1 = ζInv
    simp [CommRingModel.pow, CommRingModel.one_mul]
  rw [hLeft, hRight] at hEqPhasor
  have hmulζ : CommRingModel.mul ζ CommRingModel.one = CommRingModel.mul ζ ζInv := by
    rw [hEqPhasor]
  rw [CommRingModel.mul_one, hInv] at hmulζ
  exact hζNe1 hmulζ

/-- Theorem 4 (Dispersive / Miscalibrated SLM Wrap-Flip Phasor Fault & Sparse Carry Cure):
    When an `M`-level SLM (`1 ≤ M`) is operated off its calibrated design wavelength so full-scale
    stroke `M` produces `η = ζ^M ≠ 1`, across any lower wrap-flip pixel (`0 ≤ y < l < M`,
    `uHat = y + M * k - l`):
    (1) Carry-free modulo `uHat % M` multiplies the ideal phasor `zpowUnit ζ ζInv (y - l)` by the
        spurious full-stroke jump factor `η = ζ^M`,
    (2) Transmitting SATG's `carryResidual M k uHat` restores `zpowUnit ζ ζInv (y - l)` identically, and
    (3) Concrete non-vacuous half-wave witness in `Cyclo8` (`M = 4`, `ζ_8^4 = -1`): at `y = 0, l = 1`,
        carry-free modulo produces `-ζ_8^3` whereas carry-corrected reconstruction produces `+ζ_8^3 ≠ -ζ_8^3`. -/
theorem miscalibrated_slm_wrap_flip_phasor_fault
    {R : Type} [CommRingModel R]
    (ζ ζInv : R)
    (hInv : CommRingModel.mul ζ ζInv = CommRingModel.one)
    (M : Nat) (hM : 1 ≤ M)
    (y k uHat l : Int)
    (hy0 : 0 ≤ y)
    (hcross : y < l)
    (hlM : l < (M : Int))
    (hu : uHat = y + (M : Int) * k - l) :
    zpowUnit ζ ζInv (uHat % (M : Int)) =
      CommRingModel.mul (CommRingModel.pow ζ M) (zpowUnit ζ ζInv (y - l)) ∧
    zpowUnit ζ ζInv (reconstructWithCarry (M : Int) uHat (carryResidual (M : Int) k uHat)) =
      zpowUnit ζ ζInv (y - l) ∧
    zpowUnit (⟨0, 1, 0, 0⟩ : Cyclo8) cyclo8InvRoot (((0 + 4 * 0 - 1 : Int)) % 4) ≠
      zpowUnit (⟨0, 1, 0, 0⟩ : Cyclo8) cyclo8InvRoot (0 - 1) := by
  have hspike :=
    (naive_modulo_wrap_flip_spike (M : Int) y k uHat l (by omega) hy0 hcross hlM hu).1
  have hmodEq : uHat % (M : Int) = (M : Int) + (y - l) := by omega
  have hposM : 0 ≤ (M : Int) := by omega
  have hMpow : zpowUnit ζ ζInv (M : Int) = CommRingModel.pow ζ M := by
    simp [zpowUnit, hposM]
  have hPart1 :
      zpowUnit ζ ζInv (uHat % (M : Int)) =
        CommRingModel.mul (CommRingModel.pow ζ M) (zpowUnit ζ ζInv (y - l)) := by
    rw [hmodEq, zpowUnit_add ζ ζInv hInv (M : Int) (y - l), hMpow]
  have hcarry := reconstruct_with_carry_exact_error (M : Int) y k uHat l hu
  have hrecEq : reconstructWithCarry (M : Int) uHat (carryResidual (M : Int) k uHat) = y - l := by
    omega
  refine ⟨hPart1, by rw [hrecEq], ?_⟩
  decide

/-! ## 3. Non-Unwrapped Destructive Nulling & Far-Field / Angular-Spectrum Propagation Linearity -/

/-- Theorem 5 (Complete Destructive Coherent Interference Null of Non-Unwrapped Phase Smoothing):
    In the exact 8-level cyclotomic wavefield ring `Cyclo8` (`M = 8`, elementary phase step `ζ_8`),
    when two adjacent Fresnel-zone pixels straddle the `2π` boundary at `y0 = 7` (`ζ_8^7`) and
    `y1 = 1` (`ζ_8^1`, true unwrapped midpoint phase `yTrue = 0`, phasor `1`), raw wrapped linear
    averaging produces `yRawAvg = (7 + 1) / 2 = 4` (`ζ_8^4 = -1`), so coherent interference with a
    unit reference wave `1` collapses to exact zero (`1 + (-1) = 0`) instead of constructive peak `2`. -/
theorem raw_phase_smoothing_destructive_null_cyclo8 :
    let ζ8 : Cyclo8 := ⟨0, 1, 0, 0⟩
    let y0 : Nat := 7
    let y1 : Nat := 1
    let yRawAvg : Nat := (y0 + y1) / 2
    yRawAvg = 4 ∧
    CommRingModel.pow ζ8 yRawAvg = CommRingModel.neg CommRingModel.one ∧
    CommRingModel.add CommRingModel.one (CommRingModel.pow ζ8 yRawAvg) = CommRingModel.zero ∧
    CommRingModel.add (CommRingModel.one : Cyclo8) (CommRingModel.pow ζ8 0) = ⟨2, 0, 0, 0⟩ := by
  refine ⟨rfl, rfl, rfl, rfl⟩

theorem finSum_add_distrib {R : Type} [CommRingModel R] :
    ∀ (N : Nat) (f g : Fin N → R),
      finSum N (fun x => CommRingModel.add (f x) (g x)) =
        CommRingModel.add (finSum N f) (finSum N g)
  | 0, _, _ => by
    simp [finSum, CommRingModel.add_zero]
  | N + 1, f, g => by
    let fInit : Fin N → R := fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
    let gInit : Fin N → R := fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
    let fLast : R := f ⟨N, Nat.lt_succ_self N⟩
    let gLast : R := g ⟨N, Nat.lt_succ_self N⟩
    have ih := finSum_add_distrib N fInit gInit
    change CommRingModel.add
        (finSum N (fun i => CommRingModel.add (fInit i) (gInit i)))
        (CommRingModel.add fLast gLast) =
      CommRingModel.add
        (CommRingModel.add (finSum N fInit) fLast)
        (CommRingModel.add (finSum N gInit) gLast)
    rw [ih]
    calc
      CommRingModel.add (CommRingModel.add (finSum N fInit) (finSum N gInit))
          (CommRingModel.add fLast gLast)
          = CommRingModel.add (finSum N fInit)
              (CommRingModel.add (finSum N gInit) (CommRingModel.add fLast gLast)) := by
            rw [CommRingModel.add_assoc]
      _ = CommRingModel.add (finSum N fInit)
            (CommRingModel.add (CommRingModel.add (finSum N gInit) fLast) gLast) := by
            rw [← CommRingModel.add_assoc (finSum N gInit) fLast gLast]
      _ = CommRingModel.add (finSum N fInit)
            (CommRingModel.add (CommRingModel.add fLast (finSum N gInit)) gLast) := by
            rw [CommRingModel.add_comm (finSum N gInit) fLast]
      _ = CommRingModel.add (finSum N fInit)
            (CommRingModel.add fLast (CommRingModel.add (finSum N gInit) gLast)) := by
            rw [CommRingModel.add_assoc fLast (finSum N gInit) gLast]
      _ = CommRingModel.add (CommRingModel.add (finSum N fInit) fLast)
            (CommRingModel.add (finSum N gInit) gLast) := by
            rw [← CommRingModel.add_assoc]

/-- Theorem 6 (Operator Linearity of Far-Field Diffraction `dft1D` & Zero-Carry Propagated Wavefield Invariance):
    For any spatial transform length `N`, kernel root `ω ∈ R`, and calibrated `2π`-SLM (`1 ≤ M`,
    `ζ * ζInv = 1`, `ζ^M = 1`), `dft1D N ω` is additive across wavefields, and the propagated far-field
    diffraction complex amplitude generated by carry-free modulo commands `uHat(x) % M` equals that of
    ideal unwrapped phase `y(x) - l(x)` identically at EVERY spatial frequency / focal coordinate `freq`. -/
theorem calibrated_farfield_dft_zero_carry_invariance
    {R : Type} [CommRingModel R]
    (N M : Nat) (hM : 1 ≤ M)
    (ω ζ ζInv : R)
    (hInv : CommRingModel.mul ζ ζInv = CommRingModel.one)
    (hPeriod : CommRingModel.pow ζ M = CommRingModel.one)
    (ψ₁ ψ₂ : Fin N → R)
    (y k uHat l : Fin N → Int)
    (hu : ∀ x : Fin N, uHat x = y x + (M : Int) * k x - l x)
    (freq : Fin N) :
    dft1D N ω (fun x => CommRingModel.add (ψ₁ x) (ψ₂ x)) freq =
      CommRingModel.add (dft1D N ω ψ₁ freq) (dft1D N ω ψ₂ freq) ∧
    dft1D N ω (fun x => zpowUnit ζ ζInv ((uHat x) % (M : Int))) freq =
      dft1D N ω (fun x => zpowUnit ζ ζInv (y x - l x)) freq := by
  refine ⟨?_, ?_⟩
  · unfold dft1D
    have hpt :
        (fun x : Fin N =>
          CommRingModel.mul (CommRingModel.add (ψ₁ x) (ψ₂ x))
            (CommRingModel.pow ω (x.val * freq.val))) =
        (fun x : Fin N =>
          CommRingModel.add
            (CommRingModel.mul (ψ₁ x) (CommRingModel.pow ω (x.val * freq.val)))
            (CommRingModel.mul (ψ₂ x) (CommRingModel.pow ω (x.val * freq.val)))) := by
      funext x
      exact CommRingModel.right_distrib (ψ₁ x) (ψ₂ x) (CommRingModel.pow ω (x.val * freq.val))
    rw [hpt]
    exact finSum_add_distrib N _ _
  · have hfun :
        (fun x : Fin N => zpowUnit ζ ζInv ((uHat x) % (M : Int))) =
        (fun x : Fin N => zpowUnit ζ ζInv (y x - l x)) := by
      funext x
      exact calibrated_slm_phasor_zero_carry_exact ζ ζInv hInv M hM (y x) (k x) (uHat x) (l x)
        hPeriod (hu x)
    rw [hfun]

/-! ## 4. Quadratic Fresnel-Lens Chirp Compressibility vs. Grating & High-NA Nyquist Limits -/

/-- Discrete quadratic Fresnel-lens / spherical-wave unwrapped phase profile
    `u(x) = c0 + c1 * x + κ * x^2`. -/
def fresnelChirp (c0 c1 κ x : Int) : Int :=
  c0 + c1 * x + κ * (x * x)

/-- Theorem 7 (Quadratic Fresnel Chirp Constant Second Difference vs. Half-Period Nyquist Focal Limit):
    (1) Across the entire hologram aperture `x ∈ ℤ`, the unwrapped quadratic Fresnel chirp
        `fresnelChirp c0 c1 κ` has constant discrete second difference `2 * κ` (explaining why
        unwrapped smooth Fresnel lenses compress into low-degree polynomials/DCT modes while
        `cos(ϕ)` / `sin(ϕ)` oscillate up to high spatial frequencies),
    (2) Conversely, as soon as the local fringe slope `u(x + 1) - u(x) = c1 + κ * (2*x + 1)` hits
        the half-period Nyquist threshold `H` (`M = 2 * H, 1 ≤ H`), `wrapDiff M` aliases `+H` to `-H`,
        breaking phase unwrapping at steep numerical apertures. -/
theorem fresnel_chirp_second_diff_and_nyquist_limit
    (c0 c1 κ x H : Int) (hH : 1 ≤ H) :
    (fresnelChirp c0 c1 κ (x + 2) - 2 * fresnelChirp c0 c1 κ (x + 1) + fresnelChirp c0 c1 κ x =
      2 * κ) ∧
    (let M : Int := 2 * H
     let y0 : Int := fresnelChirp 0 0 H 0 % M
     let y1 : Int := fresnelChirp 0 0 H 1 % M
     wrapDiff M (y1 - y0) = -H ∧
     wrapDiff M (y1 - y0) ≠ fresnelChirp 0 0 H 1 - fresnelChirp 0 0 H 0) := by
  refine ⟨?_, ?_⟩
  · unfold fresnelChirp
    have hsq2 : (x + 2) * (x + 2) = x * x + 4 * x + 4 := by
      simp [Int.mul_add, Int.add_mul]
      omega
    have hsq1 : (x + 1) * (x + 1) = x * x + 2 * x + 1 := by
      simp [Int.mul_add, Int.add_mul]
      omega
    rw [hsq2, hsq1]
    simp only [Int.mul_add]
    have h42 : κ * (4 * x) = 2 * (κ * (2 * x)) := by
      calc
        κ * (4 * x) = κ * (2 * (2 * x)) := by
          have h4 : (4 : Int) * x = 2 * (2 * x) := by omega
          rw [h4]
        _ = 2 * (κ * (2 * x)) := by rw [Int.mul_left_comm]
    rw [h42]
    omega
  · dsimp only
    unfold fresnelChirp wrapDiff
    have hM1 : (1 : Int) ≤ 2 * H := by omega
    have hz0 : 0 + 0 * 0 + H * (0 * 0) = 0 := by omega
    have hh1 : 0 + 0 * 1 + H * (1 * 1) = H := by omega
    rw [hz0, hh1]
    have h0mod : (0 : Int) % (2 * H) = 0 :=
      emod_eq_of_nonneg_of_lt (2 * H) 0 hM1 (by omega) (by omega)
    have hHmod : H % (2 * H) = H :=
      emod_eq_of_nonneg_of_lt (2 * H) H hM1 (by omega) (by omega)
    have hhalf : (2 * H) / 2 = H := by omega
    rw [h0mod, hHmod, hhalf]
    have hrew : H - 0 + H = 0 + (2 * H) * 1 := by omega
    rw [hrew, Int.add_mul_emod_self_left, h0mod]
    omega

/-- Negative-Control No-Go Theorem 8 (Binary `π`-Phase Dammann Grating Unwrap Ramp Aliasing):
    Consider a stationary binary `π`-phase diffraction grating `y(x) = 0` for even `x` and
    `y(x) = H` for odd `x` in an even phase quantization `M = 2 * H` (`1 ≤ H`). Because BOTH
    rising (`0 → H`, `Δy = +H`) and falling (`H → 0`, `Δy = -H`) edges map to `-H` under half-open
    principal wrapping `wrapDiff (2 * H)`, 1D phase unwrapping aliases the stationary binary
    grating into a runaway negative linear ramp `worldlineUnwrap (2 * H) y x = -H * x`. -/
theorem binary_pi_grating_unwrap_ramp_aliasing
    (H : Int) (hH : 1 ≤ H) :
    let M : Int := 2 * H
    let y : Nat → Int := fun x => if x % 2 = 0 then 0 else H
    ∀ x : Nat, worldlineUnwrap M y x = -H * (x : Int) := by
  dsimp
  have hM1 : (1 : Int) ≤ 2 * H := by omega
  have hhalf : (2 * H) / 2 = H := by omega
  have h0mod : (0 : Int) % (2 * H) = 0 :=
    emod_eq_of_nonneg_of_lt (2 * H) 0 hM1 (by omega) (by omega)
  have hwPos : wrapDiff (2 * H) H = -H := by
    dsimp [wrapDiff]
    rw [hhalf]
    have hrew : H + H = 0 + (2 * H) * 1 := by omega
    rw [hrew, Int.add_mul_emod_self_left, h0mod]
    omega
  have hwNeg : wrapDiff (2 * H) (-H) = -H := by
    dsimp [wrapDiff]
    rw [hhalf]
    have hrew : -H + H = 0 := by omega
    rw [hrew, h0mod]
    omega
  intro x
  induction x with
  | zero =>
    simp [worldlineUnwrap]
  | succ n ih =>
    dsimp [worldlineUnwrap]
    rw [ih]
    by_cases heven : n % 2 = 0
    · have hodd : (n + 1) % 2 ≠ 0 := by omega
      simp only [heven, hodd, ite_true, ite_false]
      have hsub : H - 0 = H := by omega
      rw [hsub, hwPos, Int.mul_add]
      omega
    · have heven1 : (n + 1) % 2 = 0 := by omega
      simp only [heven, heven1, ite_true, ite_false]
      have hsub : (0 : Int) - H = -H := by omega
      rw [hsub, hwNeg, Int.mul_add]
      omega

end SATG
