/-
Copyright (c) 2026 Spectral Arithmetic Tensor Geometry Project. All rights reserved.
 Formalization of Track 2: 3D Periodic-Boundary Molecular Dynamics (PBC-MD) Trajectories
 (`NAtoms × 3 × T`), causal 1D Lagrangian worldline unwrapping, Minimum-Image Convention (MIC)
 pairwise bond/contact displacement invariants, the Quotient-Torus Zero-Carry vs.
 Fundamental-Domain Carry Dichotomy, and the sharp Half-Box Nyquist Velocity Aliasing No-Go theorem.

 Physical & Algebraic Scope Note:
 Unlike Track 1 Eulerian 3D camera grids (`T × H × W`), molecular dynamics trajectories track
 `NAtoms` Lagrangian particles in 3D space over `T` time frames inside a periodic simulation box
 of integer period `M ≥ 1` per coordinate axis (`y(t) = u(t) % M` under Euclidean remainder).
 Here we prove:
 1. Causal 1D worldline unwrapping from `y` alone recovers `u(t) - u(0)` (and `u(t)` on the
    canonical initial sheet) identically across all `T` frames whenever `-(M/2) ≤ Δu_t < M - M/2`,
 2. Stepping by the half-box Nyquist threshold `Δu = M/2` (`M = 2H`) aliases the worldline by `-M`,
 3. Under the periodic quotient-torus / MIC metric `wrapDiff M`, carry-free modulo reconstruction
    `uHat % M` achieves exact error `-l` and pairwise bond-vector error `-(la - lb)` with ZERO
    carry bits (contrasting sharply with `[0, M)` fundamental-domain Euclidean error in
    `QuotientCarry.naive_modulo_wrap_flip_spike`), whereas
 4. Non-unwrapped smoothing on raw `[0, M)` coordinates produces mid-box phantom positions with
    worst-case torus/MIC clash error `M / 2`.
-/

import SATG.Basic
import SATG.QuotientCarry

namespace SATG

/-- Principal Minimum-Image Convention (MIC) wrapped difference `W_M(delta) ∈ [-(M/2), M - M/2)`
    defined via Euclidean division `/` and remainder `%` (`Int.ediv` / `Int.emod`). -/
def wrapDiff (M delta : Int) : Int :=
  (delta + M / 2) % M - M / 2

/-- Causal 1D Lagrangian worldline unwrapper operating SOLELY on observed wrapped coordinates `y`
    and periodic box modulus `M` (zero oracle access to ground-truth unwrapped `u`). -/
def worldlineUnwrap (M : Int) (y : Nat → Int) : Nat → Int
  | 0 => y 0
  | t + 1 => worldlineUnwrap M y t + wrapDiff M (y (t + 1) - y t)

/-- Pairwise Minimum-Image Convention (MIC) 1D coordinate displacement between two atoms `a, b`
    inside a periodic box of integer period `M`. -/
def micDisp (M ya yb : Int) : Int :=
  wrapDiff M (ya - yb)

/-- 3D Periodic-Boundary Molecular Dynamics trajectory tensor (`NAtoms × 3 × T`) over ring `R`. -/
abbrev Traj3D (NAtoms T : Nat) (R : Type) := Tensor3 NAtoms 3 T R

/-- Theorem 1 (Exact Periodicity of Principal Wrapped Difference):
    Adding any integer multiple `M * k` of the box period leaves `wrapDiff M` invariant. -/
theorem wrapDiff_periodic (M delta k : Int) :
    wrapDiff M (delta + M * k) = wrapDiff M delta := by
  dsimp [wrapDiff]
  have hshift : delta + M * k + M / 2 = (delta + M / 2) + M * k := by omega
  rw [hshift, Int.add_mul_emod_self_left]

/-- Helper lemma: if `1 ≤ M`, `0 ≤ a`, and `a < M`, then `a % M = a`. -/
theorem emod_eq_of_nonneg_of_lt (M a : Int) (hM : 1 ≤ M) (ha0 : 0 ≤ a) (haM : a < M) :
    a % M = a := by
  have h_ediv : M * (a / M) + a % M = a := Int.mul_ediv_add_emod a M
  have h_mod0 : 0 ≤ a % M := Int.emod_nonneg a (by omega)
  have h_modM : a % M < M := Int.emod_lt_of_pos a (by omega)
  have hq0 : a / M = 0 := by
    have hq_ge : 0 ≤ a / M :=
      Decidable.byContradiction fun hneg => by
        have hle : a / M ≤ -1 := by omega
        have hmul : M * (a / M) ≤ M * (-1) :=
          Int.mul_le_mul_of_nonneg_left hle (by omega)
        omega
    have hq_le : a / M ≤ 0 :=
      Decidable.byContradiction fun hpos => by
        have hge : 1 ≤ a / M := by omega
        have hmul : M * 1 ≤ M * (a / M) :=
          Int.mul_le_mul_of_nonneg_left hge (by omega)
        omega
    omega
  rw [hq0] at h_ediv
  omega

/-- Theorem 2 (Half-Box Range & Sub-Nyquist Identity of `wrapDiff`):
    For any `1 ≤ M`, `wrapDiff M delta` always lies in `[-(M / 2), M - M / 2)`, and acts as
    the exact identity on every displacement `delta` already inside `[-(M / 2), M - M / 2)`. -/
theorem wrapDiff_range_and_id (M delta : Int) (hM : 1 ≤ M) :
    (-(M / 2) ≤ wrapDiff M delta ∧ wrapDiff M delta < M - M / 2) ∧
    (-(M / 2) ≤ delta ∧ delta < M - M / 2 → wrapDiff M delta = delta) := by
  have h_mod0 : 0 ≤ (delta + M / 2) % M := Int.emod_nonneg (delta + M / 2) (by omega)
  have h_modM : (delta + M / 2) % M < M := Int.emod_lt_of_pos (delta + M / 2) (by omega)
  refine ⟨?_, ?_⟩
  · dsimp [wrapDiff]
    omega
  · intro ⟨hlow, hhigh⟩
    dsimp [wrapDiff]
    have ha0 : 0 ≤ delta + M / 2 := by omega
    have haM : delta + M / 2 < M := by omega
    have hrem := emod_eq_of_nonneg_of_lt M (delta + M / 2) hM ha0 haM
    omega

/-- Theorem 3 (Causal 1D Lagrangian Worldline Unwrapping & Exact Diffusion Displacement):
    Given an unwrapped trajectory `u : Nat → Int` observed only through periodic box coordinates
    `y t = (u t) % M` (`1 ≤ M`), if every frame-to-frame step up to horizon `T` satisfies
    `-(M / 2) ≤ u (t + 1) - u t < M - M / 2`, then for every `t ≤ T`:
    (1) `worldlineUnwrap M y t = u t - M * (u 0 / M)` (exact up to the unobservable initial sheet),
    (2) `worldlineUnwrap M y t - worldlineUnwrap M y 0 = u t - u 0` (exact physical displacement
        for Einstein diffusion MSD and velocity autocorrelation without oracle sheet knowledge). -/
theorem worldline_unwrap_exact_up_to_initial_sheet
    (M : Int) (hM : 1 ≤ M)
    (u y : Nat → Int)
    (hy : ∀ t : Nat, y t = (u t) % M) :
    ∀ (T : Nat),
      (∀ t : Nat, t < T → -(M / 2) ≤ u (t + 1) - u t ∧ u (t + 1) - u t < M - M / 2) →
      ∀ (t : Nat), t ≤ T →
        worldlineUnwrap M y t = u t - M * (u 0 / M) ∧
        worldlineUnwrap M y t - worldlineUnwrap M y 0 = u t - u 0
  | 0, _, t, ht0 => by
    have ht : t = 0 := by omega
    subst ht
    simp [worldlineUnwrap, hy 0]
    have h0 : M * (u 0 / M) + (u 0) % M = u 0 := Int.mul_ediv_add_emod (u 0) M
    omega
  | T + 1, hStep, t, ht => by
    by_cases hle : t ≤ T
    · exact worldline_unwrap_exact_up_to_initial_sheet M hM u y hy T
        (fun s hs => hStep s (by omega)) t hle
    · have hteq : t = T + 1 := by omega
      subst hteq
      have ih := (worldline_unwrap_exact_up_to_initial_sheet M hM u y hy T
        (fun s hs => hStep s (by omega)) T (Nat.le_refl T)).1
      have hbound := hStep T (by omega)
      have hdiv_next : M * (u (T + 1) / M) + (u (T + 1)) % M = u (T + 1) :=
        Int.mul_ediv_add_emod (u (T + 1)) M
      have hdiv_curr : M * (u T / M) + (u T) % M = u T :=
        Int.mul_ediv_add_emod (u T) M
      have hydiff :
          y (T + 1) - y T = (u (T + 1) - u T) + M * (u T / M - u (T + 1) / M) := by
        rw [hy (T + 1), hy T]
        have hmul : M * (u T / M - u (T + 1) / M) = M * (u T / M) - M * (u (T + 1) / M) :=
          Int.mul_sub M (u T / M) (u (T + 1) / M)
        omega
      have hw : wrapDiff M (y (T + 1) - y T) = u (T + 1) - u T := by
        rw [hydiff, wrapDiff_periodic]
        exact (wrapDiff_range_and_id M (u (T + 1) - u T) hM).2 hbound
      have h0div : M * (u 0 / M) + (u 0) % M = u 0 := Int.mul_ediv_add_emod (u 0) M
      have hy0 : worldlineUnwrap M y 0 = u 0 - M * (u 0 / M) := by
        dsimp [worldlineUnwrap]
        rw [hy 0]
        omega
      have hunw : worldlineUnwrap M y (T + 1) = u (T + 1) - M * (u 0 / M) := by
        dsimp [worldlineUnwrap]
        rw [ih, hw]
        omega
      refine ⟨hunw, ?_⟩
      rw [hunw, hy0]
      omega

/-- No-Go Theorem 4 (Sharp Half-Box Nyquist Velocity Aliasing Failure):
    In an even periodic box `M = 2 * H` (`1 ≤ H`), a single time step of exact half-box displacement
    `Δu = H` (`u 0 = 0, u 1 = H`) aliases `worldlineUnwrap` to `-H`, incurring a persistent full-box
    sheet error `-(2 * H) ≠ 0`. -/
theorem worldline_unwrap_half_box_aliasing (H : Int) (hH : 1 ≤ H) :
    let M : Int := 2 * H
    let u : Nat → Int := fun t => if t = 0 then 0 else H
    let y : Nat → Int := fun t => (u t) % M
    worldlineUnwrap M y 1 = -H ∧
    worldlineUnwrap M y 1 - u 1 = -M ∧
    worldlineUnwrap M y 1 ≠ u 1 := by
  dsimp [worldlineUnwrap, wrapDiff]
  have hM_pos : (1 : Int) ≤ 2 * H := by omega
  have h0_mod : (0 : Int) % (2 * H) = 0 :=
    emod_eq_of_nonneg_of_lt (2 * H) 0 hM_pos (by omega) (by omega)
  have hH_mod : H % (2 * H) = H :=
    emod_eq_of_nonneg_of_lt (2 * H) H hM_pos (by omega) (by omega)
  have hhalf : (2 * H) / 2 = H := by omega
  rw [hH_mod, hhalf]
  have hsum : H - 0 + H = 0 + (2 * H) * 1 := by omega
  rw [hsum, Int.add_mul_emod_self_left, h0_mod]
  omega

/-- Theorem 5 (Quotient-Torus Zero-Carry Sufficiency):
    Let `uHat = y + M * k - l` (`1 ≤ M`). Whenever the spectral error satisfies
    `-(M / 2) ≤ -l < M - M / 2`, carry-free modulo projection `yMod = uHat % M` achieves exact
    quotient-torus (MIC) error `wrapDiff M (yMod - y) = -l` WITHOUT transmitting any carry bits,
    even at boundary voxels where fundamental-domain Euclidean error `(uHat % M) - y` spikes to `±M`. -/
theorem torus_zero_carry_error_exact
    (M y k uHat l : Int)
    (hM : 1 ≤ M)
    (hu : uHat = y + M * k - l)
    (hl_low : -(M / 2) ≤ -l)
    (hl_high : -l < M - M / 2) :
    wrapDiff M ((uHat % M) - y) = -l := by
  have hdiv : M * (uHat / M) + uHat % M = uHat := Int.mul_ediv_add_emod uHat M
  have hdiff : (uHat % M) - y = (-l) + M * (k - uHat / M) := by
    have hmul : M * (k - uHat / M) = M * k - M * (uHat / M) := Int.mul_sub M k (uHat / M)
    omega
  rw [hdiff, wrapDiff_periodic]
  exact (wrapDiff_range_and_id M (-l) hM).2 ⟨hl_low, hl_high⟩

/-- Helper triangle inequality on integer `natAbs`: `|a - b| ≤ |a| + |b|`. -/
theorem natAbs_sub_le_add (a b : Int) :
    Int.natAbs (a - b) ≤ Int.natAbs a + Int.natAbs b := by
  have h := Int.natAbs_add_le a (-b)
  rw [Int.natAbs_neg] at h
  exact h

/-- Theorem 6 (Pairwise Covalent/Non-Bonded MIC Vector Fidelity Without Carry):
    For any two atoms `a, b` (including bonded pairs straddling a PBC wall with `ka ≠ kb`),
    let `ua = ya + M * ka`, `ub = yb + M * kb`, `uHatA = ua - la`, and `uHatB = ub - lb`.
    If both `ua - ub` and `(ua - ub) - (la - lb)` lie inside the half-box interval
    `[-(M / 2), M - M / 2)`, then carry-free wrapped coordinates `yModA = uHatA % M` and
    `yModB = uHatB % M` preserve pairwise MIC displacement up to `-(la - lb)`, bounded in
    magnitude by `|la| + |lb|` with ZERO carry bits. -/
theorem mic_pairwise_zero_carry_error_bound
    (M ya yb ka kb uHatA uHatB la lb : Int)
    (hM : 1 ≤ M)
    (hua : uHatA = (ya + M * ka) - la)
    (hub : uHatB = (yb + M * kb) - lb)
    (hTrueIn : -(M / 2) ≤ (ya + M * ka) - (yb + M * kb) ∧
      (ya + M * ka) - (yb + M * kb) < M - M / 2)
    (hApproxIn : -(M / 2) ≤ ((ya + M * ka) - (yb + M * kb)) - (la - lb) ∧
      ((ya + M * ka) - (yb + M * kb)) - (la - lb) < M - M / 2) :
    micDisp M (uHatA % M) (uHatB % M) - micDisp M ya yb = -(la - lb) ∧
    Int.natAbs (micDisp M (uHatA % M) (uHatB % M) - micDisp M ya yb) ≤
      Int.natAbs la + Int.natAbs lb := by
  dsimp [micDisp]
  have hTrueEq : wrapDiff M (ya - yb) = (ya + M * ka) - (yb + M * kb) := by
    have hrew : (ya + M * ka) - (yb + M * kb) = (ya - yb) + M * (ka - kb) := by
      have hmul : M * (ka - kb) = M * ka - M * kb := Int.mul_sub M ka kb
      omega
    have hid := (wrapDiff_range_and_id M ((ya + M * ka) - (yb + M * kb)) hM).2 hTrueIn
    have hper : wrapDiff M ((ya + M * ka) - (yb + M * kb)) = wrapDiff M (ya - yb) := by
      rw [hrew, wrapDiff_periodic]
    omega
  have hdivA : M * (uHatA / M) + uHatA % M = uHatA := Int.mul_ediv_add_emod uHatA M
  have hdivB : M * (uHatB / M) + uHatB % M = uHatB := Int.mul_ediv_add_emod uHatB M
  have hModDiff :
      (uHatA % M) - (uHatB % M) =
        (((ya + M * ka) - (yb + M * kb)) - (la - lb)) + M * (-(uHatA / M - uHatB / M)) := by
    have hmul : M * (-(uHatA / M - uHatB / M)) = M * (uHatB / M) - M * (uHatA / M) := by
      have h1 : -(uHatA / M - uHatB / M) = uHatB / M - uHatA / M := by omega
      rw [h1, Int.mul_sub]
    omega
  have hApproxEq :
      wrapDiff M ((uHatA % M) - (uHatB % M)) =
        ((ya + M * ka) - (yb + M * kb)) - (la - lb) := by
    rw [hModDiff, wrapDiff_periodic]
    exact (wrapDiff_range_and_id M (((ya + M * ka) - (yb + M * kb)) - (la - lb)) hM).2 hApproxIn
  have hDiff :
      wrapDiff M ((uHatA % M) - (uHatB % M)) - wrapDiff M (ya - yb) = -(la - lb) := by
    rw [hApproxEq, hTrueEq]
    omega
  refine ⟨hDiff, ?_⟩
  rw [hDiff, Int.natAbs_neg]
  exact natAbs_sub_le_add la lb

/-- Contrast / Failure Theorem 7 (Catastrophic Mid-Box Phantom Clash of Non-Unwrapped Smoothing):
    In an even box `M = 2 * H` (`3 ≤ H`, so step `+2 < H` is strictly sub-Nyquist), when an atom
    crosses the periodic wall from `y0 = 2 * H - 1` to `y1 = 1` (true boundary crossing at `yTrue = 0`,
    true small MIC step `+2`), naive linear averaging / low-pass smoothing on raw wrapped `[0, M)`
    coordinates produces `yRawAvg = H` in the center of the box, incurring the MAXIMUM possible
    quotient-torus / MIC error `|-H| = H = M/2`. -/
theorem raw_wrapped_midpoint_phantom_clash (H : Int) (hH : 3 ≤ H) :
    let M : Int := 2 * H
    let y0 : Int := M - 1
    let y1 : Int := 1
    let yTrue : Int := 0
    let yRawAvg : Int := (y0 + y1) / 2
    wrapDiff M (y1 - y0) = 2 ∧
    yRawAvg = H ∧
    wrapDiff M (yRawAvg - yTrue) = -H := by
  dsimp [wrapDiff]
  have hM1 : (1 : Int) ≤ 2 * H := by omega
  have hhalf : (2 * H) / 2 = H := by omega
  have htop : 2 * H - 1 + 1 = 2 * H := by omega
  rw [hhalf, htop, hhalf]
  have hstep_rew : 1 - (2 * H - 1) + H = (2 + H) + (2 * H) * (-1) := by omega
  have hstep_mod : (2 + H) % (2 * H) = 2 + H :=
    emod_eq_of_nonneg_of_lt (2 * H) (2 + H) hM1 (by omega) (by omega)
  rw [hstep_rew, Int.add_mul_emod_self_left, hstep_mod]
  have hmid_rew : H - 0 + H = 0 + (2 * H) * 1 := by omega
  have h0_mod : (0 : Int) % (2 * H) = 0 :=
    emod_eq_of_nonneg_of_lt (2 * H) 0 hM1 (by omega) (by omega)
  rw [hmid_rew, Int.add_mul_emod_self_left, h0_mod]
  omega

/-- No-Go Theorem 8 (3D Trajectory Domain Collapse over Real / Unit-2 Rings):
    Over any commutative ring `R` where `2` has a multiplicative inverse, unconstrained `2^q`
    jump decomposition of any `NAtoms × 3 × T` 3D MD trajectory `Y` collapses trivially to
    outer-product rank `0` (`Z = 0, L = 0`), necessitating discrete integer/dyadic lattices. -/
theorem domain_collapse_traj3d_of_two_invertible
    {R : Type} [CommRingModel R]
    (twoInv : R)
    (hInv : CommRingModel.mul (CommRingModel.two R) twoInv = CommRingModel.one)
    (NAtoms T q : Nat)
    (Y : Traj3D NAtoms T R) :
    ∃ (Z G₀ L : Traj3D NAtoms T R),
      Tensor3RankLe NAtoms 3 T 0 Z ∧
      (∀ a d t, L a d t = CommRingModel.zero) ∧
      (∀ a d t,
        Y a d t =
          CommRingModel.add
            (CommRingModel.add (Z a d t)
              (CommRingModel.mul (CommRingModel.pow (CommRingModel.two R) q) (G₀ a d t)))
            (L a d t)) :=
  tensor3_domain_collapse_of_two_invertible twoInv hInv NAtoms 3 T q Y

end SATG
