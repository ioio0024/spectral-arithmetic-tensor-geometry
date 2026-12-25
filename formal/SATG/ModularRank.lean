/-
Copyright (c) 2026 Spectral Arithmetic Tensor Geometry Project. All rights reserved.
 Formalization of:
 1. Explicit-constant 2D (`M × N`) and 3D space-time (`T × H × W`) SATG rate-reduction criteria,
 2. Information-theoretic coding lower-bound theorems (`sparse_voxel_addressing_lower_bound`,
    `ternary_symbol_coding_lower_bound`, `nonzero_sign_coding_lower_bound`) preventing degenerate
    zero-bit parameter instantiations,
 3. Exact crossover thresholds `kMax` above which sparse jump/carry coding strictly EXPANDS bit size,
    plus zero-carry (`kCarry = 0`) header-overhead strict loss on unreduced smooth inputs,
 4. Constructive finite Pigeonhole Principle proving universal lossless compression below `totalRawBits`
    is impossible for arbitrary bit-budgets, 2D `M × N` images, and 3D `T × H × W` space-time tensors.
-/

namespace SATG

/-! ### 1. Explicit 2D Matrix Rate Model (`M × N`) -/

/-- Exact serialized bit cost of a rank-`r` 2D spectral factor plus `k`-sparse jump/carry stream. -/
def satgTotalBits (headerBits M N r bCoeff k bitPos bitVal : Nat) : Nat :=
  headerBits + r * (M + N) * bCoeff + k * (bitPos + bitVal)

/-- Exact uncoded bit cost of an `M × N` `bRaw`-bit 2D image. -/
def rawTotalBits (M N bRaw : Nat) : Nat :=
  M * N * bRaw

theorem satg_rate_reduction_iff
    (headerBits M N r bCoeff k bitPos bitVal bRaw : Nat)
    (hFeasible : headerBits + r * (M + N) * bCoeff ≤ M * N * bRaw) :
    satgTotalBits headerBits M N r bCoeff k bitPos bitVal < rawTotalBits M N bRaw ↔
      k * (bitPos + bitVal) < M * N * bRaw - (headerBits + r * (M + N) * bCoeff) := by
  dsimp [satgTotalBits, rawTotalBits]
  omega

theorem satg_strict_expansion_above_kmax
    (headerBits M N r bCoeff k bitPos bitVal bRaw : Nat)
    (hCost : 0 < bitPos + bitVal)
    (hFeasible : headerBits + r * (M + N) * bCoeff ≤ M * N * bRaw)
    (hk : (M * N * bRaw - (headerBits + r * (M + N) * bCoeff)) / (bitPos + bitVal) < k) :
    rawTotalBits M N bRaw < satgTotalBits headerBits M N r bCoeff k bitPos bitVal := by
  dsimp [satgTotalBits, rawTotalBits]
  have hk_ge :
      (M * N * bRaw - (headerBits + r * (M + N) * bCoeff)) / (bitPos + bitVal) + 1 ≤ k := hk
  have hmul_le :
      ((M * N * bRaw - (headerBits + r * (M + N) * bCoeff)) / (bitPos + bitVal) + 1) *
        (bitPos + bitVal) ≤ k * (bitPos + bitVal) :=
    Nat.mul_le_mul_right (bitPos + bitVal) hk_ge
  have hdiv_mod :
      (bitPos + bitVal) *
        ((M * N * bRaw - (headerBits + r * (M + N) * bCoeff)) / (bitPos + bitVal)) +
        (M * N * bRaw - (headerBits + r * (M + N) * bCoeff)) % (bitPos + bitVal) =
        M * N * bRaw - (headerBits + r * (M + N) * bCoeff) :=
    Nat.div_add_mod (M * N * bRaw - (headerBits + r * (M + N) * bCoeff)) (bitPos + bitVal)
  have hmod_lt :
      (M * N * bRaw - (headerBits + r * (M + N) * bCoeff)) % (bitPos + bitVal) <
        bitPos + bitVal :=
    Nat.mod_lt (M * N * bRaw - (headerBits + r * (M + N) * bCoeff)) hCost
  have hexpand :
      ((M * N * bRaw - (headerBits + r * (M + N) * bCoeff)) / (bitPos + bitVal) + 1) *
        (bitPos + bitVal) =
        (bitPos + bitVal) *
          ((M * N * bRaw - (headerBits + r * (M + N) * bCoeff)) / (bitPos + bitVal)) +
          (bitPos + bitVal) := by
    rw [Nat.add_mul, Nat.one_mul,
      Nat.mul_comm
        ((M * N * bRaw - (headerBits + r * (M + N) * bCoeff)) / (bitPos + bitVal))
        (bitPos + bitVal)]
  omega

theorem satg_expansion_when_base_exceeds_raw
    (headerBits M N r bCoeff k bitPos bitVal bRaw : Nat)
    (hOver : M * N * bRaw < headerBits + r * (M + N) * bCoeff) :
    rawTotalBits M N bRaw < satgTotalBits headerBits M N r bCoeff k bitPos bitVal := by
  dsimp [satgTotalBits, rawTotalBits]
  omega

/-! ### 2. Explicit 3D Space-Time Quotient-Carry Tensor Rate Model (`T × H × W`, Track 1) -/

/-- Information-theoretic voxel-addressing realizability: `bitPos3D` bits must suffice to distinguish
    all `T * H * W` voxel coordinates (`T * H * W ≤ 2 ^ bitPos3D`). -/
def VoxelAddressable3D (T H W bitPos3D : Nat) : Prop :=
  T * H * W ≤ 2 ^ bitPos3D

/-- Non-zero sign/ternary carry payload requirement (`1 ≤ bitCarry`). -/
def CarrySymbolValid (bitCarry : Nat) : Prop :=
  1 ≤ bitCarry

/-- Non-trivial container framing requirement (`1 ≤ headerBits`, e.g., 352 bits for 44-byte `.satg` v2 header). -/
def NonEmptyHeader (headerBits : Nat) : Prop :=
  1 ≤ headerBits

/-- Exact serialized bit cost of Track 1 3D SATG representation on a `T × H × W` volume:
    `headerBits` + `spectralCoeffs * bCoeff` (e.g., `kt * kh * kw` retained 3D-DCT modes or
    3-way Tucker core + factor entries) + `kCarry * (bitPos3D + bitCarry)` sparse boundary carries. -/
def satg3DTotalBits
    (headerBits spectralCoeffs bCoeff kCarry bitPos3D bitCarry : Nat) : Nat :=
  headerBits + spectralCoeffs * bCoeff + kCarry * (bitPos3D + bitCarry)

/-- Exact uncoded bit cost of a `T × H × W` `bRaw`-bit 3D space-time tensor. -/
def raw3DTotalBits (T H W bRaw : Nat) : Nat :=
  T * H * W * bRaw

/-- Positive 3D Rate-Reduction Theorem: exact arithmetic threshold on `kCarry` for net savings. -/
theorem satg3d_rate_reduction_iff
    (headerBits T H W spectralCoeffs bCoeff kCarry bitPos3D bitCarry bRaw : Nat)
    (hFeasible : headerBits + spectralCoeffs * bCoeff ≤ T * H * W * bRaw) :
    satg3DTotalBits headerBits spectralCoeffs bCoeff kCarry bitPos3D bitCarry <
        raw3DTotalBits T H W bRaw ↔
      kCarry * (bitPos3D + bitCarry) <
        T * H * W * bRaw - (headerBits + spectralCoeffs * bCoeff) := by
  dsimp [satg3DTotalBits, raw3DTotalBits]
  omega

/-- No-Go Theorem 5c (3D Carry/Jump Crossover — Strict Bit Expansion above `kCarryMax`):
    Under valid Carry coding (`CarrySymbolValid bitCarry`, guaranteeing `0 < bitPos3D + bitCarry`),
    exceeding `kCarryMax` strictly expands the 3D tensor bitstream beyond `T * H * W * bRaw`. -/
theorem satg3d_strict_expansion_above_kmax
    (headerBits T H W spectralCoeffs bCoeff kCarry bitPos3D bitCarry bRaw : Nat)
    (hCarry : CarrySymbolValid bitCarry)
    (hFeasible : headerBits + spectralCoeffs * bCoeff ≤ T * H * W * bRaw)
    (hk :
      (T * H * W * bRaw - (headerBits + spectralCoeffs * bCoeff)) / (bitPos3D + bitCarry) <
        kCarry) :
    raw3DTotalBits T H W bRaw <
      satg3DTotalBits headerBits spectralCoeffs bCoeff kCarry bitPos3D bitCarry := by
  dsimp [CarrySymbolValid] at hCarry
  have hCost : 0 < bitPos3D + bitCarry := by omega
  dsimp [satg3DTotalBits, raw3DTotalBits]
  have hk_ge :
      (T * H * W * bRaw - (headerBits + spectralCoeffs * bCoeff)) / (bitPos3D + bitCarry) + 1 ≤
        kCarry := hk
  have hmul_le :
      ((T * H * W * bRaw - (headerBits + spectralCoeffs * bCoeff)) / (bitPos3D + bitCarry) + 1) *
        (bitPos3D + bitCarry) ≤ kCarry * (bitPos3D + bitCarry) :=
    Nat.mul_le_mul_right (bitPos3D + bitCarry) hk_ge
  have hdiv_mod :
      (bitPos3D + bitCarry) *
        ((T * H * W * bRaw - (headerBits + spectralCoeffs * bCoeff)) / (bitPos3D + bitCarry)) +
        (T * H * W * bRaw - (headerBits + spectralCoeffs * bCoeff)) % (bitPos3D + bitCarry) =
        T * H * W * bRaw - (headerBits + spectralCoeffs * bCoeff) :=
    Nat.div_add_mod (T * H * W * bRaw - (headerBits + spectralCoeffs * bCoeff))
      (bitPos3D + bitCarry)
  have hmod_lt :
      (T * H * W * bRaw - (headerBits + spectralCoeffs * bCoeff)) % (bitPos3D + bitCarry) <
        bitPos3D + bitCarry :=
    Nat.mod_lt (T * H * W * bRaw - (headerBits + spectralCoeffs * bCoeff)) hCost
  have hexpand :
      ((T * H * W * bRaw - (headerBits + spectralCoeffs * bCoeff)) / (bitPos3D + bitCarry) + 1) *
        (bitPos3D + bitCarry) =
        (bitPos3D + bitCarry) *
          ((T * H * W * bRaw - (headerBits + spectralCoeffs * bCoeff)) / (bitPos3D + bitCarry)) +
          (bitPos3D + bitCarry) := by
    rw [Nat.add_mul, Nat.one_mul,
      Nat.mul_comm
        ((T * H * W * bRaw - (headerBits + spectralCoeffs * bCoeff)) / (bitPos3D + bitCarry))
        (bitPos3D + bitCarry)]
  omega

/-- No-Go Theorem 5d (Zero-Jump / Zero-Carry Framing Overhead Honesty):
    Whenever `NonEmptyHeader headerBits` (`1 ≤ headerBits`) holds and spectral coding does not
    reduce volume below `raw3DTotalBits` (`T * H * W * bRaw ≤ spectralCoeffs * bCoeff`),
    even a smooth zero-jump field (`kCarry = 0`) strictly EXPANDS total bits by at least `headerBits`. -/
theorem satg3d_zero_carry_header_overhead
    (headerBits T H W spectralCoeffs bCoeff bitPos3D bitCarry bRaw : Nat)
    (hHdr : NonEmptyHeader headerBits)
    (hNoGain : T * H * W * bRaw ≤ spectralCoeffs * bCoeff) :
    raw3DTotalBits T H W bRaw <
      satg3DTotalBits headerBits spectralCoeffs bCoeff 0 bitPos3D bitCarry := by
  dsimp [NonEmptyHeader, satg3DTotalBits, raw3DTotalBits] at hHdr ⊢
  omega

/-! ### 3. Constructive Finite Pigeonhole Principle & Information-Theoretic Lower Bounds -/

/-- General finite Pigeonhole Principle: there is no injective map `Fin a → Fin b` when `b < a`. -/
theorem fin_pigeonhole :
    ∀ (b a : Nat), b < a → ∀ (f : Fin a → Fin b), ¬ Function.Injective f
  | 0, a, hab, f, _ =>
    Fin.elim0 (f ⟨0, hab⟩)
  | b + 1, 0, hab, _, _ => by
    omega
  | b + 1, a' + 1, hab, f, hInj => by
    have hlt : b < a' := by omega
    let lastIdx : Fin (a' + 1) := ⟨a', Nat.lt_succ_self a'⟩
    let lastVal : Fin (b + 1) := f lastIdx
    let embed : Fin a' → Fin (a' + 1) := fun i => ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
    have hne_last : ∀ i : Fin a', f (embed i) ≠ lastVal := by
      intro i heq
      have hidx : embed i = lastIdx := hInj heq
      have hval : i.val = a' := congrArg Fin.val hidx
      have hi_lt : i.val < a' := i.isLt
      omega
    by_cases hlast_top : lastVal.val = b
    · let g : Fin a' → Fin b := fun i =>
        ⟨(f (embed i)).val, by
          have hne := hne_last i
          have hlt_b1 := (f (embed i)).isLt
          have hval_ne : (f (embed i)).val ≠ b := by
            intro hvb
            apply hne
            apply Fin.ext
            omega
          omega⟩
      have hg_inj : Function.Injective g := by
        intro i₁ i₂ hgi
        have hv : (f (embed i₁)).val = (f (embed i₂)).val := by
          simpa [g] using congrArg Fin.val hgi
        have hf : f (embed i₁) = f (embed i₂) := Fin.ext hv
        have he : embed i₁ = embed i₂ := hInj hf
        have hiv : i₁.val = i₂.val := by
          simpa [embed] using congrArg Fin.val he
        exact Fin.ext hiv
      exact fin_pigeonhole b a' hlt g hg_inj
    · have hlast_lt : lastVal.val < b := by
        have hlt_b1 := lastVal.isLt
        omega
      let g : Fin a' → Fin b := fun i =>
        if htop : (f (embed i)).val = b then
          ⟨lastVal.val, hlast_lt⟩
        else
          ⟨(f (embed i)).val, by
            have hlt_b1 := (f (embed i)).isLt
            omega⟩
      have hg_inj : Function.Injective g := by
        intro i₁ i₂ hgi
        have hgv : (g i₁).val = (g i₂).val := congrArg Fin.val hgi
        dsimp [g] at hgv
        by_cases h1 : (f (embed i₁)).val = b <;> by_cases h2 : (f (embed i₂)).val = b
        · have hf : f (embed i₁) = f (embed i₂) := Fin.ext (by omega)
          have he : embed i₁ = embed i₂ := hInj hf
          have hiv : i₁.val = i₂.val := by
            simpa [embed] using congrArg Fin.val he
          exact Fin.ext hiv
        · simp [h1, h2] at hgv
          have hf2 : f (embed i₂) = lastVal := Fin.ext hgv.symm
          exact False.elim (hne_last i₂ hf2)
        · simp [h1, h2] at hgv
          have hf1 : f (embed i₁) = lastVal := Fin.ext hgv
          exact False.elim (hne_last i₁ hf1)
        · simp [h1, h2] at hgv
          have hf : f (embed i₁) = f (embed i₂) := Fin.ext hgv
          have he : embed i₁ = embed i₂ := hInj hf
          have hiv : i₁.val = i₂.val := by
            simpa [embed] using congrArg Fin.val he
          exact Fin.ext hiv
      exact fin_pigeonhole b a' hlt g hg_inj

/-- Bijective natural-number Rank encoding of arbitrary-length `List Bool`. -/
def bitstringRank : List Bool → Nat
  | [] => 0
  | false :: tl => 2 * bitstringRank tl + 1
  | true :: tl => 2 * bitstringRank tl + 2

theorem bitstringRank_injective :
    ∀ (bs₁ bs₂ : List Bool), bitstringRank bs₁ = bitstringRank bs₂ → bs₁ = bs₂
  | [], [], _ => rfl
  | [], false :: _, h => by simp [bitstringRank] at h
  | [], true :: _, h => by simp [bitstringRank] at h
  | false :: _, [], h => by simp [bitstringRank] at h
  | true :: _, [], h => by simp [bitstringRank] at h
  | false :: tl₁, false :: tl₂, h => by
    simp [bitstringRank] at h
    have heq : bitstringRank tl₁ = bitstringRank tl₂ := by omega
    rw [bitstringRank_injective tl₁ tl₂ heq]
  | false :: _, true :: _, h => by
    simp [bitstringRank] at h
    omega
  | true :: _, false :: _, h => by
    simp [bitstringRank] at h
    omega
  | true :: tl₁, true :: tl₂, h => by
    simp [bitstringRank] at h
    have heq : bitstringRank tl₁ = bitstringRank tl₂ := by omega
    rw [bitstringRank_injective tl₁ tl₂ heq]

theorem bitstringRank_bound :
    ∀ (bs : List Bool), bitstringRank bs + 1 ≤ 2 ^ (bs.length + 1) - 1
  | [] => by simp [bitstringRank]
  | false :: tl => by
    have ih := bitstringRank_bound tl
    have hpow : 2 ^ ((false :: tl).length + 1) = 2 * 2 ^ (tl.length + 1) := by
      simp [Nat.pow_succ]; omega
    have hpos : 1 ≤ 2 ^ (tl.length + 1) := Nat.one_le_two_pow
    simp [bitstringRank]
    omega
  | true :: tl => by
    have ih := bitstringRank_bound tl
    have hpow : 2 ^ ((true :: tl).length + 1) = 2 * 2 ^ (tl.length + 1) := by
      simp [Nat.pow_succ]; omega
    have hpos : 1 ≤ 2 ^ (tl.length + 1) := Nat.one_le_two_pow
    simp [bitstringRank]
    omega

theorem pow_two_mono : ∀ {a b : Nat}, a ≤ b → 2 ^ a ≤ 2 ^ b
  | 0, _, _ => Nat.one_le_two_pow
  | a + 1, 0, h => by omega
  | a + 1, b + 1, h => by
    have ih := pow_two_mono (by omega : a ≤ b)
    simp [Nat.pow_succ]
    omega

/-- Dimension-Agnostic Information-Theoretic Pigeonhole Theorem:
    No injective lossless encoder maps `2^totalRawBits` inputs into variable-length bitstrings
    strictly shorter than `B` bits whenever `B ≤ totalRawBits`. -/
theorem pigeonhole_no_universal_lossless_encoder_bits
    (totalRawBits B : Nat)
    (hB : B ≤ totalRawBits)
    (enc : Fin (2 ^ totalRawBits) → { bs : List Bool // bs.length < B }) :
    ¬ Function.Injective enc := by
  intro hInj
  cases B with
  | zero =>
    have hpos : 0 < 2 ^ totalRawBits := Nat.two_pow_pos totalRawBits
    let out := enc ⟨0, hpos⟩
    have hlt0 := out.property
    omega
  | succ B' =>
    have hB_pow : 2 ^ (B' + 1) ≤ 2 ^ totalRawBits := pow_two_mono hB
    have hpos_B : 1 ≤ 2 ^ (B' + 1) := Nat.one_le_two_pow
    have hSize_lt : 2 ^ (B' + 1) - 1 < 2 ^ totalRawBits := by omega
    let g : Fin (2 ^ totalRawBits) → Fin (2 ^ (B' + 1) - 1) := fun x =>
      ⟨bitstringRank (enc x).val, by
        have hlen : (enc x).val.length + 1 ≤ B' + 1 := by
          have hlt := (enc x).property
          omega
        have hpow_le : 2 ^ ((enc x).val.length + 1) ≤ 2 ^ (B' + 1) := pow_two_mono hlen
        have hbnd := bitstringRank_bound (enc x).val
        omega⟩
    have hg_inj : Function.Injective g := by
      intro x₁ x₂ hgx
      have hrank : bitstringRank (enc x₁).val = bitstringRank (enc x₂).val :=
        congrArg Fin.val hgx
      have hbs : (enc x₁).val = (enc x₂).val :=
        bitstringRank_injective (enc x₁).val (enc x₂).val hrank
      have hsub : enc x₁ = enc x₂ := Subtype.ext hbs
      exact hInj hsub
    exact fin_pigeonhole (2 ^ (B' + 1) - 1) (2 ^ totalRawBits) hSize_lt g hg_inj

/-- 2D Image Pigeonhole Corollary (`M × N × bRaw`). -/
theorem pigeonhole_no_universal_lossless_encoder
    (M N bRaw B : Nat)
    (hB : B ≤ M * N * bRaw)
    (enc : Fin (2 ^ (M * N * bRaw)) → { bs : List Bool // bs.length < B }) :
    ¬ Function.Injective enc :=
  pigeonhole_no_universal_lossless_encoder_bits (M * N * bRaw) B hB enc

/-- 3D Space-Time Tensor Pigeonhole Corollary (`T × H × W × bRaw`, Track 1). -/
theorem pigeonhole_3d_no_universal_lossless_encoder
    (T H W bRaw B : Nat)
    (hB : B ≤ T * H * W * bRaw)
    (enc : Fin (2 ^ (T * H * W * bRaw)) → { bs : List Bool // bs.length < B }) :
    ¬ Function.Injective enc :=
  pigeonhole_no_universal_lossless_encoder_bits (T * H * W * bRaw) B hB enc

/-- Information-Theoretic 3D Coordinate Addressing Lower Bound:
    Any injective fixed-width binary coordinate code distinguishing all `T * H * W` voxels
    MUST satisfy `VoxelAddressable3D T H W bitPos3D` (`T * H * W ≤ 2 ^ bitPos3D`). -/
theorem sparse_voxel_addressing_lower_bound
    (T H W bitPos3D : Nat)
    (addr : Fin (T * H * W) → Fin (2 ^ bitPos3D))
    (hInj : Function.Injective addr) :
    VoxelAddressable3D T H W bitPos3D := by
  dsimp [VoxelAddressable3D]
  exact Decidable.byContradiction fun hNot => by
    have hlt : 2 ^ bitPos3D < T * H * W := by omega
    exact fin_pigeonhole (2 ^ bitPos3D) (T * H * W) hlt addr hInj

/-- Information-Theoretic Ternary Carry Symbol Lower Bound:
    Any injective fixed-width binary code distinguishing the 3 ternary carry values `{-1, 0, +1}`
    requires `2 ≤ bitCarry`, while distinguishing the 2 nonzero signs `{-1, +1}` requires
    `CarrySymbolValid bitCarry` (`1 ≤ bitCarry`). -/
theorem ternary_symbol_coding_lower_bound
    (bitCarry : Nat)
    (code : Fin 3 → Fin (2 ^ bitCarry))
    (hInj : Function.Injective code) :
    2 ≤ bitCarry :=
  Decidable.byContradiction fun hNot => by
    have hcases : bitCarry = 0 ∨ bitCarry = 1 := by omega
    cases hcases with
    | inl h0 =>
      subst h0
      exact fin_pigeonhole (2 ^ 0) 3 (by decide) code hInj
    | inr h1 =>
      subst h1
      exact fin_pigeonhole (2 ^ 1) 3 (by decide) code hInj

theorem nonzero_sign_coding_lower_bound
    (bitCarry : Nat)
    (code : Fin 2 → Fin (2 ^ bitCarry))
    (hInj : Function.Injective code) :
    CarrySymbolValid bitCarry := by
  dsimp [CarrySymbolValid]
  exact Decidable.byContradiction fun hNot => by
    have h0 : bitCarry = 0 := by omega
    subst h0
    exact fin_pigeonhole (2 ^ 0) 2 (by decide) code hInj

end SATG
