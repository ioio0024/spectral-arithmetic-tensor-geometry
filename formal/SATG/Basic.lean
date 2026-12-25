/-
Copyright (c) 2026 Spectral Arithmetic Tensor Geometry Project. All rights reserved.
 Formalization of dual-metric dyadic/jump lattices, jump-residual identifiability,
 2D matrix and 3D space-time tensor outer-product rank over commutative rings,
 and domain/scale collapse No-Go theorems.

 Theoretical Scope Note:
 This module formalizes exact algebraic properties of the decomposition `Y = Z + G + L`
 inspired by Arithmetic Tensor Geometry (ATG). Original ATG (OpenAI, Dec 2026) establishes
 asymptotic wire-cost lower bounds where `G ∈ 2^q ℤ` is an allowed discarded modular error.
 It does NOT claim universal finite-size compression optimality. Here we formalize the exact
 algebraic identifiability and non-degeneracy boundaries required when `G` is explicitly
 represented or predicted in finite-dimensional 2D/3D tensor compression.
-/

namespace SATG

/-- Explicit commutative ring structure used across SATG formal proofs so that
    all ring axioms are checked directly by the Lean 4 kernel without external dependencies.
    Note: The zero ring (where `zero = one`) is permitted by these axioms; theorems that
    require a non-trivial ring or non-characteristic-2 ring explicitly include `one ≠ zero`
    or `neg one ≠ one` in their hypotheses. -/
class CommRingModel (R : Type) where
  zero : R
  one : R
  add : R → R → R
  mul : R → R → R
  neg : R → R
  add_assoc : ∀ a b c : R, add (add a b) c = add a (add b c)
  add_comm : ∀ a b : R, add a b = add b a
  zero_add : ∀ a : R, add zero a = a
  add_zero : ∀ a : R, add a zero = a
  add_left_neg : ∀ a : R, add (neg a) a = zero
  mul_assoc : ∀ a b c : R, mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ a b : R, mul a b = mul b a
  one_mul : ∀ a : R, mul one a = a
  mul_one : ∀ a : R, mul a one = a
  left_distrib : ∀ a b c : R, mul a (add b c) = add (mul a b) (mul a c)
  right_distrib : ∀ a b c : R, mul (add a b) c = add (mul a c) (mul b c)

namespace CommRingModel

/-- Monoid exponentiation `a ^ n` in a `CommRingModel`. -/
def pow {R : Type} [CommRingModel R] (a : R) : Nat → R
  | 0 => one
  | n + 1 => mul (pow a n) a

/-- Canonical natural-number multiple `n • 1` in a `CommRingModel`. -/
def natCast (R : Type) [CommRingModel R] : Nat → R
  | 0 => zero
  | n + 1 => add (natCast R n) one

/-- The canonical ring element `2 = 1 + 1`. -/
def two (R : Type) [CommRingModel R] : R :=
  add one one

theorem mul_zero {R : Type} [CommRingModel R] (a : R) :
    mul a zero = zero := by
  have h1 : add (mul a zero) (mul a zero) = mul a zero := by
    rw [← left_distrib a zero zero, zero_add]
  have h2 :
      add (neg (mul a zero)) (add (mul a zero) (mul a zero)) =
        add (neg (mul a zero)) (mul a zero) := by
    rw [h1]
  rw [← add_assoc, add_left_neg, zero_add] at h2
  exact h2

theorem zero_mul {R : Type} [CommRingModel R] (a : R) :
    mul zero a = zero := by
  rw [mul_comm, mul_zero]

theorem pow_add {R : Type} [CommRingModel R] (a : R) (m : Nat) :
    ∀ n : Nat, pow a (m + n) = mul (pow a m) (pow a n)
  | 0 => by
    simp [pow, mul_one]
  | n + 1 => by
    have ih := pow_add a m n
    calc
      pow a (m + (n + 1)) = pow a ((m + n) + 1) := by rw [Nat.add_assoc]
      _ = mul (pow a (m + n)) a := rfl
      _ = mul (mul (pow a m) (pow a n)) a := by rw [ih]
      _ = mul (pow a m) (mul (pow a n) a) := by rw [mul_assoc]
      _ = mul (pow a m) (pow a (n + 1)) := rfl

theorem pow_mul {R : Type} [CommRingModel R] (a : R) (m : Nat) :
    ∀ n : Nat, pow a (m * n) = pow (pow a m) n
  | 0 => by
    simp [pow]
  | n + 1 => by
    have ih := pow_mul a m n
    calc
      pow a (m * (n + 1)) = pow a (m * n + m) := by rw [Nat.mul_succ]
      _ = mul (pow a (m * n)) (pow a m) := pow_add a (m * n) m
      _ = mul (pow (pow a m) n) (pow a m) := by rw [ih]
      _ = pow (pow a m) (n + 1) := rfl

theorem one_pow {R : Type} [CommRingModel R] :
    ∀ n : Nat, pow (one : R) n = one
  | 0 => rfl
  | n + 1 => by
    simp [pow, one_pow n, mul_one]

/-- If `u * v = 1`, then `u^q * v^q = 1` for every `q : Nat`. -/
theorem pow_inv_cancel {R : Type} [CommRingModel R] (u v : R)
    (huv : mul u v = one) :
    ∀ q : Nat, mul (pow u q) (pow v q) = one
  | 0 => by
    simp [pow, one_mul]
  | q + 1 => by
    have ih := pow_inv_cancel u v huv q
    calc
      mul (pow u (q + 1)) (pow v (q + 1))
          = mul (mul (pow u q) u) (mul (pow v q) v) := rfl
      _ = mul (pow u q) (mul u (mul (pow v q) v)) := by rw [mul_assoc]
      _ = mul (pow u q) (mul (mul u (pow v q)) v) := by rw [← mul_assoc u (pow v q) v]
      _ = mul (pow u q) (mul (mul (pow v q) u) v) := by rw [mul_comm u (pow v q)]
      _ = mul (pow u q) (mul (pow v q) (mul u v)) := by rw [mul_assoc (pow v q) u v]
      _ = mul (pow u q) (mul (pow v q) one) := by rw [huv]
      _ = mul (pow u q) (pow v q) := by rw [mul_one]
      _ = one := ih

end CommRingModel

/-- Concrete `CommRingModel` instance for integers `Int`. -/
instance : CommRingModel Int where
  zero := 0
  one := 1
  add := (· + ·)
  mul := (· * ·)
  neg := (- ·)
  add_assoc := Int.add_assoc
  add_comm := Int.add_comm
  zero_add := Int.zero_add
  add_zero := Int.add_zero
  add_left_neg := Int.add_left_neg
  mul_assoc := Int.mul_assoc
  mul_comm := Int.mul_comm
  one_mul := Int.one_mul
  mul_one := Int.mul_one
  left_distrib := Int.mul_add
  right_distrib := Int.add_mul

/-- Over `Int`, `2` is NOT invertible, preventing trivial domain collapse on `ℤ`. -/
theorem int_two_not_invertible :
    ¬ ∃ v : Int, CommRingModel.mul (CommRingModel.two Int) v = CommRingModel.one := by
  intro ⟨v, hv⟩
  change (1 + 1 : Int) * v = 1 at hv
  omega

/-- Finite sum `∑_{t=0}^{r-1} f(t)` over `Fin r` in a `CommRingModel`. -/
def finSum {R : Type} [CommRingModel R] : (r : Nat) → (Fin r → R) → R
  | 0, _ => CommRingModel.zero
  | r + 1, f =>
      CommRingModel.add
        (finSum r (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))
        (f ⟨r, Nat.lt_succ_self r⟩)

theorem finSum_const_zero {R : Type} [CommRingModel R] :
    ∀ r : Nat, finSum r (fun _ => (CommRingModel.zero : R)) = CommRingModel.zero
  | 0 => rfl
  | r + 1 => by
    simp [finSum, finSum_const_zero r, CommRingModel.add_zero]

/-- General `M × N` 2D matrix over `R`. -/
abbrev Mat (M N : Nat) (R : Type) := Fin M → Fin N → R

/-- General `T × H × W` 3D space-time tensor over `R` (matching Track 1 3D volumes/video). -/
abbrev Tensor3 (T H W : Nat) (R : Type) := Fin T → Fin H → Fin W → R

/-- Outer-product factorization rank predicate `rank(Z) ≤ r` for general `M × N` 2D matrices. -/
def FactorRankLe {R : Type} [CommRingModel R] (M N r : Nat) (Z : Mat M N R) : Prop :=
  ∃ (U : Fin M → Fin r → R) (V : Fin r → Fin N → R),
    ∀ (i : Fin M) (j : Fin N),
      Z i j = finSum r (fun t => CommRingModel.mul (U i t) (V t j))

/-- Canonical polyadic (CP) outer-product tensor rank predicate `rank_CP(Z) ≤ r`
    for general `T × H × W` 3D space-time tensors over `R`. -/
def Tensor3RankLe {R : Type} [CommRingModel R] (T H W r : Nat) (Z : Tensor3 T H W R) : Prop :=
  ∃ (A : Fin T → Fin r → R) (B : Fin H → Fin r → R) (C : Fin W → Fin r → R),
    ∀ (t : Fin T) (i : Fin H) (j : Fin W),
      Z t i j =
        finSum r (fun u => CommRingModel.mul (CommRingModel.mul (A t u) (B i u)) (C j u))

theorem factorRankLe_zero_matrix {R : Type} [CommRingModel R] (M N : Nat) :
    FactorRankLe M N 0 (fun _ _ => (CommRingModel.zero : R)) := by
  refine ⟨fun _ t => Fin.elim0 t, fun t _ => Fin.elim0 t, ?_⟩
  intro _ _
  rfl

theorem tensor3RankLe_zero {R : Type} [CommRingModel R] (T H W : Nat) :
    Tensor3RankLe T H W 0 (fun _ _ _ => (CommRingModel.zero : R)) := by
  refine ⟨fun _ u => Fin.elim0 u, fun _ u => Fin.elim0 u, fun _ u => Fin.elim0 u, ?_⟩
  intro _ _ _
  rfl

/-- No-Go Theorem 1a (2D Matrix Domain Collapse when `2` is Invertible):
    In any commutative ring `R` where `2` has a multiplicative inverse `twoInv`
    (such as `ℚ`, `ℝ`, `ℂ`, or `ℤ/pℤ` for odd prime `p`), every `M × N` matrix `Y`
    admits an unconstrained dual-error decomposition `Y = Z + 2^q G₀ + L` with `Z = 0`
    (rank 0) and `L = 0` for every exponent `q : Nat`. -/
theorem domain_collapse_of_two_invertible
    {R : Type} [CommRingModel R]
    (twoInv : R)
    (hInv : CommRingModel.mul (CommRingModel.two R) twoInv = CommRingModel.one)
    (M N q : Nat)
    (Y : Mat M N R) :
    ∃ (Z G₀ L : Mat M N R),
      FactorRankLe M N 0 Z ∧
      (∀ i j, L i j = CommRingModel.zero) ∧
      (∀ i j,
        Y i j =
          CommRingModel.add
            (CommRingModel.add (Z i j)
              (CommRingModel.mul (CommRingModel.pow (CommRingModel.two R) q) (G₀ i j)))
            (L i j)) := by
  let Z : Mat M N R := fun _ _ => CommRingModel.zero
  let L : Mat M N R := fun _ _ => CommRingModel.zero
  let G₀ : Mat M N R := fun i j =>
    CommRingModel.mul (CommRingModel.pow twoInv q) (Y i j)
  refine ⟨Z, G₀, L, factorRankLe_zero_matrix M N, ?_, ?_⟩
  · intro _ _
    rfl
  · intro i j
    have hpow :
        CommRingModel.mul
          (CommRingModel.pow (CommRingModel.two R) q)
          (CommRingModel.pow twoInv q) = CommRingModel.one :=
      CommRingModel.pow_inv_cancel (CommRingModel.two R) twoInv hInv q
    dsimp [Z, L, G₀]
    rw [CommRingModel.add_zero, CommRingModel.zero_add]
    rw [← CommRingModel.mul_assoc, hpow, CommRingModel.one_mul]

/-- No-Go Theorem 1b (3D Space-Time Tensor Domain Collapse when `2` is Invertible):
    Over any commutative ring `R` where `2` is invertible, every `T × H × W` 3D tensor `Y`
    likewise collapses to CP tensor rank `0` (`Z = 0, L = 0`) without lattice/sparsity bounds. -/
theorem tensor3_domain_collapse_of_two_invertible
    {R : Type} [CommRingModel R]
    (twoInv : R)
    (hInv : CommRingModel.mul (CommRingModel.two R) twoInv = CommRingModel.one)
    (T H W q : Nat)
    (Y : Tensor3 T H W R) :
    ∃ (Z G₀ L : Tensor3 T H W R),
      Tensor3RankLe T H W 0 Z ∧
      (∀ t i j, L t i j = CommRingModel.zero) ∧
      (∀ t i j,
        Y t i j =
          CommRingModel.add
            (CommRingModel.add (Z t i j)
              (CommRingModel.mul (CommRingModel.pow (CommRingModel.two R) q) (G₀ t i j)))
            (L t i j)) := by
  let Z : Tensor3 T H W R := fun _ _ _ => CommRingModel.zero
  let L : Tensor3 T H W R := fun _ _ _ => CommRingModel.zero
  let G₀ : Tensor3 T H W R := fun t i j =>
    CommRingModel.mul (CommRingModel.pow twoInv q) (Y t i j)
  refine ⟨Z, G₀, L, tensor3RankLe_zero T H W, ?_, ?_⟩
  · intro _ _ _
    rfl
  · intro t i j
    have hpow :
        CommRingModel.mul
          (CommRingModel.pow (CommRingModel.two R) q)
          (CommRingModel.pow twoInv q) = CommRingModel.one :=
      CommRingModel.pow_inv_cancel (CommRingModel.two R) twoInv hInv q
    dsimp [Z, L, G₀]
    rw [CommRingModel.add_zero, CommRingModel.zero_add]
    rw [← CommRingModel.mul_assoc, hpow, CommRingModel.one_mul]

/-- Helper positivity lemma for integer powers of two. -/
theorem two_pow_pos_int : ∀ s : Nat, (0 : Int) < (2 : Int) ^ s
  | 0 => by decide
  | s + 1 => by
    have ih := two_pow_pos_int s
    rw [Int.pow_succ]
    omega

/-- Strict-Threshold Identifiability Theorem:
    On the scaled integer grid (`2^s` with `s = b + q`), if `y - z` admits two jump-residual
    splittings `2^s * k₁ + l₁` and `2^s * k₂ + l₂` with strict half-quantum bounds
    `2 * |l₁| < 2^s` and `2 * |l₂| < 2^s`, then `k₁ = k₂` and `l₁ = l₂`. -/
theorem jump_residual_unique_strict
    (s : Nat) (y z k₁ k₂ l₁ l₂ : Int)
    (h₁ : y - z = (2 : Int) ^ s * k₁ + l₁)
    (h₂ : y - z = (2 : Int) ^ s * k₂ + l₂)
    (hb₁ : 2 * Int.natAbs l₁ < 2 ^ s)
    (hb₂ : 2 * Int.natAbs l₂ < 2 ^ s) :
    k₁ = k₂ ∧ l₁ = l₂ := by
  have hb₁' : (2 : Int) * (Int.natAbs l₁ : Int) < (2 : Int) ^ s := by
    exact_mod_cast hb₁
  have hb₂' : (2 : Int) * (Int.natAbs l₂ : Int) < (2 : Int) ^ s := by
    exact_mod_cast hb₂
  have hdiff : (2 : Int) ^ s * (k₁ - k₂) = l₂ - l₁ := by
    have hmul : (2 : Int) ^ s * (k₁ - k₂) = (2 : Int) ^ s * k₁ - (2 : Int) ^ s * k₂ :=
      Int.mul_sub ((2 : Int) ^ s) k₁ k₂
    omega
  have hpow_pos : (0 : Int) < (2 : Int) ^ s := two_pow_pos_int s
  have hlt_pos : k₁ - k₂ < 1 :=
    Decidable.byContradiction fun hge => by
      have hk_ge : (1 : Int) ≤ k₁ - k₂ := by omega
      have hprod_ge : (2 : Int) ^ s * 1 ≤ (2 : Int) ^ s * (k₁ - k₂) :=
        Int.mul_le_mul_of_nonneg_left hk_ge (Int.le_of_lt hpow_pos)
      omega
  have hgt_neg : -1 < k₁ - k₂ :=
    Decidable.byContradiction fun hle => by
      have hk_le : k₁ - k₂ ≤ -1 := by omega
      have hprod_le : (2 : Int) ^ s * (k₁ - k₂) ≤ (2 : Int) ^ s * (-1) :=
        Int.mul_le_mul_of_nonneg_left hk_le (Int.le_of_lt hpow_pos)
      omega
  have hk_eq : k₁ = k₂ := by omega
  subst hk_eq
  refine ⟨rfl, ?_⟩
  omega

/-- Relation `(2 : Int) ^ s = 2 * (2 : Int) ^ (s - 1)` when `1 ≤ s`. -/
theorem two_pow_eq_two_mul_pred (s : Nat) (hs : 1 ≤ s) :
    (2 : Int) ^ s = 2 * (2 : Int) ^ (s - 1) := by
  cases s with
  | zero => omega
  | succ s' =>
    simp [Int.pow_succ]
    omega

/-- Canonical Half-Open Interval Existence AND Uniqueness Theorem (`1 ≤ s`):
    Every integer difference `y - z` admits a unique decomposition `y - z = 2^s * k + l`
    with `-2^(s - 1) ≤ l < 2^(s - 1)` (resolving the half-quantum midpoint gap). -/
theorem jump_residual_canonical_exists_unique
    (s : Nat) (hs : 1 ≤ s) (y z : Int) :
    ∃ k l : Int,
      (y - z = (2 : Int) ^ s * k + l ∧
        -((2 : Int) ^ (s - 1)) ≤ l ∧ l < (2 : Int) ^ (s - 1)) ∧
      ∀ k' l' : Int,
        (y - z = (2 : Int) ^ s * k' + l' ∧
          -((2 : Int) ^ (s - 1)) ≤ l' ∧ l' < (2 : Int) ^ (s - 1)) →
        k' = k ∧ l' = l := by
  have hH_pos : (0 : Int) < (2 : Int) ^ (s - 1) := two_pow_pos_int (s - 1)
  have hM_eq : (2 : Int) ^ s = 2 * (2 : Int) ^ (s - 1) := two_pow_eq_two_mul_pred s hs
  have hM_pos : (0 : Int) < (2 : Int) ^ s := by omega
  have h_ediv :
      (2 : Int) ^ s * (((y - z) + (2 : Int) ^ (s - 1)) / (2 : Int) ^ s) +
        ((y - z) + (2 : Int) ^ (s - 1)) % (2 : Int) ^ s =
        (y - z) + (2 : Int) ^ (s - 1) :=
    Int.mul_ediv_add_emod ((y - z) + (2 : Int) ^ (s - 1)) ((2 : Int) ^ s)
  have h_mod_nonneg : 0 ≤ ((y - z) + (2 : Int) ^ (s - 1)) % (2 : Int) ^ s :=
    Int.emod_nonneg ((y - z) + (2 : Int) ^ (s - 1)) (by omega)
  have h_mod_lt : ((y - z) + (2 : Int) ^ (s - 1)) % (2 : Int) ^ s < (2 : Int) ^ s :=
    Int.emod_lt_of_pos ((y - z) + (2 : Int) ^ (s - 1)) hM_pos
  refine ⟨((y - z) + (2 : Int) ^ (s - 1)) / (2 : Int) ^ s,
    ((y - z) + (2 : Int) ^ (s - 1)) % (2 : Int) ^ s - (2 : Int) ^ (s - 1), ?_, ?_⟩
  · refine ⟨by omega, by omega, by omega⟩
  · intro k' l' ⟨h_eq', h_low', h_high'⟩
    have hdiff :
        (2 : Int) ^ s * (k' - ((y - z) + (2 : Int) ^ (s - 1)) / (2 : Int) ^ s) =
          (((y - z) + (2 : Int) ^ (s - 1)) % (2 : Int) ^ s - (2 : Int) ^ (s - 1)) - l' := by
      have hmul :
          (2 : Int) ^ s * (k' - ((y - z) + (2 : Int) ^ (s - 1)) / (2 : Int) ^ s) =
            (2 : Int) ^ s * k' -
              (2 : Int) ^ s * (((y - z) + (2 : Int) ^ (s - 1)) / (2 : Int) ^ s) :=
        Int.mul_sub ((2 : Int) ^ s) k' (((y - z) + (2 : Int) ^ (s - 1)) / (2 : Int) ^ s)
      omega
    have h_lt1 : k' - ((y - z) + (2 : Int) ^ (s - 1)) / (2 : Int) ^ s < 1 :=
      Decidable.byContradiction fun hge => by
        have hk1 : (1 : Int) ≤ k' - ((y - z) + (2 : Int) ^ (s - 1)) / (2 : Int) ^ s := by omega
        have hprod :
            (2 : Int) ^ s * 1 ≤
              (2 : Int) ^ s * (k' - ((y - z) + (2 : Int) ^ (s - 1)) / (2 : Int) ^ s) :=
          Int.mul_le_mul_of_nonneg_left hk1 (Int.le_of_lt hM_pos)
        omega
    have h_gt_neg1 : -1 < k' - ((y - z) + (2 : Int) ^ (s - 1)) / (2 : Int) ^ s :=
      Decidable.byContradiction fun hle => by
        have hk_neg1 : k' - ((y - z) + (2 : Int) ^ (s - 1)) / (2 : Int) ^ s ≤ -1 := by omega
        have hprod :
            (2 : Int) ^ s * (k' - ((y - z) + (2 : Int) ^ (s - 1)) / (2 : Int) ^ s) ≤
              (2 : Int) ^ s * (-1) :=
          Int.mul_le_mul_of_nonneg_left hk_neg1 (Int.le_of_lt hM_pos)
        omega
    have hk_eq : k' = ((y - z) + (2 : Int) ^ (s - 1)) / (2 : Int) ^ s := by omega
    refine ⟨hk_eq, ?_⟩
    rw [hk_eq] at hdiff
    omega

/-- Concrete finite-field witness `𝔽_3` (`Fin 3`) where `2 * 2 ≡ 1 (mod 3)`, demonstrating
    that `domain_collapse_of_two_invertible` is non-vacuously inhabited. -/
instance : CommRingModel (Fin 3) where
  zero := ⟨0, by decide⟩
  one := ⟨1, by decide⟩
  add a b := ⟨(a.val + b.val) % 3, Nat.mod_lt _ (by decide)⟩
  mul a b := ⟨(a.val * b.val) % 3, Nat.mod_lt _ (by decide)⟩
  neg a := ⟨(3 - a.val) % 3, Nat.mod_lt _ (by decide)⟩
  add_assoc := by decide
  add_comm := by decide
  zero_add := by decide
  add_zero := by decide
  add_left_neg := by decide
  mul_assoc := by decide
  mul_comm := by decide
  one_mul := by decide
  mul_one := by decide
  left_distrib := by decide
  right_distrib := by decide

theorem f3_domain_collapse_witness (M N q : Nat) (Y : Mat M N (Fin 3)) :
    ∃ (Z G₀ L : Mat M N (Fin 3)),
      FactorRankLe M N 0 Z ∧
      (∀ i j, L i j = CommRingModel.zero) ∧
      (∀ i j,
        Y i j =
          CommRingModel.add
            (CommRingModel.add (Z i j)
              (CommRingModel.mul (CommRingModel.pow (CommRingModel.two (Fin 3)) q) (G₀ i j)))
            (L i j)) :=
  domain_collapse_of_two_invertible (⟨2, by decide⟩ : Fin 3) (by decide) M N q Y

/-- No-Go Theorem 2a (Scale Inversion Collapse when `b + q ≤ 0`):
    Representing signed jump exponent `q = qPos - qNeg`, exact cleared-denominator equality
    between a dyadic entry `Y_num * 2^(-b)` and a jump `K_jump * 2^(qPos - qNeg)` is
    `Y_num * 2^qNeg = K_jump * 2^(b + qPos)`. Whenever `b + qPos ≤ qNeg` (i.e., `b + q ≤ 0`),
    EVERY `M × N` matrix `Y_num` collapses to `Z = 0` (rank 0) and `L = 0`. -/
theorem scale_collapse_when_b_add_q_nonpos
    (M N b qPos qNeg : Nat)
    (hDeg : b + qPos ≤ qNeg)
    (Y_num : Mat M N Int) :
    ∃ (Z_num K_jump L_num : Mat M N Int),
      FactorRankLe M N 0 Z_num ∧
      (∀ i j, L_num i j = 0) ∧
      (∀ i j,
        (Y_num i j - Z_num i j - L_num i j) * (2 : Int) ^ qNeg =
          K_jump i j * (2 : Int) ^ (b + qPos)) := by
  refine ⟨fun _ _ => 0,
    fun i j => Y_num i j * (2 : Int) ^ (qNeg - (b + qPos)),
    fun _ _ => 0,
    factorRankLe_zero_matrix M N, ?_, ?_⟩
  · intro _ _
    rfl
  · intro i j
    dsimp
    have hsub : Y_num i j - 0 - 0 = Y_num i j := by omega
    rw [hsub, Int.mul_assoc, ← Int.pow_add]
    have hexp : (qNeg - (b + qPos)) + (b + qPos) = qNeg := by omega
    rw [hexp]

/-- Converse Matrix Non-Collapse Theorem 2b (`b + q ≥ 1` on General `M × N` Matrices):
    Whenever `qNeg < b + qPos` (`b + q ≥ 1`) and dimensions are non-empty (`1 ≤ M`, `1 ≤ N`),
    there exists an `M × N` matrix `Y_num` that CANNOT collapse to rank-0 `Z_num` and `L_num = 0`. -/
theorem scale_noncollapse_when_b_add_q_pos
    (M N b qPos qNeg : Nat)
    (hM : 1 ≤ M)
    (hN : 1 ≤ N)
    (hSep : qNeg < b + qPos) :
    ∃ (Y_num : Mat M N Int),
      ¬ ∃ (Z_num K_jump L_num : Mat M N Int),
        FactorRankLe M N 0 Z_num ∧
        (∀ i j, L_num i j = 0) ∧
        (∀ i j,
          (Y_num i j - Z_num i j - L_num i j) * (2 : Int) ^ qNeg =
            K_jump i j * (2 : Int) ^ (b + qPos)) := by
  refine ⟨fun _ _ => 1, ?_⟩
  intro ⟨Z_num, K_jump, L_num, hRank0, hL0, hEq⟩
  let i0 : Fin M := ⟨0, hM⟩
  let j0 : Fin N := ⟨0, hN⟩
  rcases hRank0 with ⟨U, V, hZ⟩
  have hZ0 : Z_num i0 j0 = 0 := hZ i0 j0
  have hL00 : L_num i0 j0 = 0 := hL0 i0 j0
  have hk := hEq i0 j0
  rw [hZ0, hL00] at hk
  have h1 : ((1 : Int) - 0 - 0) = 1 := by omega
  rw [h1] at hk
  have hsplit : b + qPos = qNeg + ((b + qPos) - qNeg) := by omega
  rw [hsplit, Int.pow_add, ← Int.mul_assoc, Int.mul_comm (K_jump i0 j0) ((2 : Int) ^ qNeg),
    Int.mul_assoc] at hk
  have hq_pos : (0 : Int) < (2 : Int) ^ qNeg := two_pow_pos_int qNeg
  have hdiff_ge : 1 ≤ (b + qPos) - qNeg := by omega
  have hrem_even :
      (2 : Int) ^ ((b + qPos) - qNeg) = 2 * (2 : Int) ^ (((b + qPos) - qNeg) - 1) :=
    two_pow_eq_two_mul_pred ((b + qPos) - qNeg) hdiff_ge
  have hcancel : (1 : Int) = K_jump i0 j0 * (2 : Int) ^ ((b + qPos) - qNeg) := by
    have h1mul : (1 : Int) * (2 : Int) ^ qNeg = ((2 : Int) ^ qNeg) * 1 := by omega
    rw [h1mul] at hk
    have hsub :
        ((2 : Int) ^ qNeg) * (1 - K_jump i0 j0 * (2 : Int) ^ ((b + qPos) - qNeg)) = 0 := by
      rw [Int.mul_sub, hk]
      omega
    cases Int.mul_eq_zero.mp hsub with
    | inl h0 => omega
    | inr h0 => omega
  rw [hrem_even, ← Int.mul_assoc, Int.mul_comm (K_jump i0 j0) 2, Int.mul_assoc] at hcancel
  omega

end SATG
