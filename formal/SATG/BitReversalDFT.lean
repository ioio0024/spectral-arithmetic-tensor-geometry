/-
Copyright (c) 2026 Spectral Arithmetic Tensor Geometry Project. All rights reserved.
 Operator-level formalization of:
 1. Recursive radix-2 bit-reversal permutation `bitRev` (`bitRev n (2^k) = 2^(n - 1 - k)`),
    general length-`N` finite-sum 1D DFT/NTT operator `dft1D`, and bit-reversal twiddle
    phase annihilation (`k + 1 ≤ l`) vs. odd-multiplier boundary failure (`l = k`),
 2. Exact cyclotomic integer ring `ℤ[ζ_8] = ℤ[X]/(X^4 + 1)` (`Cyclo8`), evaluation of the
    actual 8-point `dft1D` operator on a spatial jump `G_x = 2^q δ_{x,1}`, proof that the
    resulting DFT coefficient escapes the Gaussian integer subring `ℤ[i] ⊂ ℤ[ζ_8]`, and
    proof that its squared real embedding cannot match any dyadic rational `num / 2^b`,
 3. Exact quadratic ring `ℤ[√2]` (`ZSqrt2`) with Galois conjugation homomorphism `galoisConjSqrt2`,
    multiplicative field norm `normSqrt2`, and exponential conjugate blowup of cyclotomic units,
 4. Operator-level NTT Coprimality-Ideal Dichotomy:
    (a) Over `ℤ / 2^m ℤ` (`2 ≤ m`), NO choice of roots `ω, ωInv` and scalar normalizer `invN`
        can invert the length-`2^n` (`1 ≤ n`) `dft1D` operator across signals (`INTT(NTT(s)) = s`),
    (b) Over non-trivial odd rings `ℤ / p ℤ` (`1 < p, p % 2 = 1`), `2` is a unit, so the principal
        ideal `(2^q)` equals the entire ring and every 3D tensor (or NTT spectrum) collapses
        unconditionally to rank `0`.
-/

import SATG.Basic

namespace SATG

namespace CommRingModel

theorem add_right_neg {R : Type} [CommRingModel R] (a : R) :
    add a (neg a) = zero := by
  rw [add_comm, add_left_neg]

theorem neg_one_mul_neg_one {R : Type} [CommRingModel R] :
    mul (neg (one : R)) (neg one) = one := by
  have h1 : add (mul (neg (one : R)) (neg one)) (neg one) = zero := by
    calc
      add (mul (neg (one : R)) (neg one)) (neg one)
          = add (mul (neg (one : R)) (neg one)) (mul one (neg one)) := by rw [one_mul]
      _ = mul (add (neg (one : R)) one) (neg one) := by rw [← right_distrib]
      _ = mul zero (neg one) := by rw [add_left_neg]
      _ = zero := zero_mul (neg one)
  have h2 : add (mul (neg (one : R)) (neg one)) (add (neg one) one) = add zero one := by
    rw [← add_assoc, h1]
  rw [add_left_neg, add_zero, zero_add] at h2
  exact h2

theorem neg_one_pow_even {R : Type} [CommRingModel R] (j : Nat) :
    pow (neg (one : R)) (2 * j) = one := by
  rw [pow_mul]
  have hsq : pow (neg (one : R)) 2 = one := by
    show mul (mul one (neg one)) (neg one) = one
    rw [one_mul, neg_one_mul_neg_one]
  rw [hsq, one_pow]

theorem neg_one_pow_odd {R : Type} [CommRingModel R] (m : Nat) (hm : m % 2 = 1) :
    pow (neg (one : R)) m = neg one := by
  have hm_eq : m = 2 * (m / 2) + 1 := by omega
  rw [hm_eq, pow_add, neg_one_pow_even (m / 2)]
  show mul one (mul one (neg one)) = neg one
  rw [one_mul, one_mul]

end CommRingModel

/-! ## 1. Bit-Reversal Permutation & General Finite-Sum 1D DFT / NTT Operator -/

/-- Recursive `n`-bit binary bit-reversal permutation on natural-number indices. -/
def bitRev : Nat → Nat → Nat
  | 0, _ => 0
  | n + 1, x => (x % 2) * (2 ^ n) + bitRev n (x / 2)

theorem bitRev_zero : ∀ n : Nat, bitRev n 0 = 0
  | 0 => rfl
  | n + 1 => by
    simp [bitRev, bitRev_zero n]

/-- Exact action of `n`-bit reversal on dyadic basis powers `2^k` (`k < n`):
    reversing bit `k` maps it to bit `n - 1 - k`. -/
theorem bitRev_pow_two :
    ∀ (n k : Nat), k < n → bitRev n (2 ^ k) = 2 ^ (n - 1 - k)
  | 0, _, hk => by omega
  | n + 1, 0, _ => by
    simp [bitRev, bitRev_zero n]
  | n + 1, k + 1, hk => by
    have hk' : k < n := by omega
    have hpow : 2 ^ (k + 1) = 2 * 2 ^ k := by
      simp [Nat.pow_succ]; omega
    have hmod : (2 * 2 ^ k) % 2 = 0 := by omega
    have hdiv : (2 * 2 ^ k) / 2 = 2 ^ k := by omega
    calc
      bitRev (n + 1) (2 ^ (k + 1))
          = ((2 * 2 ^ k) % 2) * (2 ^ n) + bitRev n ((2 * 2 ^ k) / 2) := by
            simp [bitRev, hpow]
      _ = bitRev n (2 ^ k) := by rw [hmod, hdiv]; omega
      _ = 2 ^ (n - 1 - k) := bitRev_pow_two n k hk'
      _ = 2 ^ ((n + 1) - 1 - (k + 1)) := by
        have hsub : n - 1 - k = (n + 1) - 1 - (k + 1) := by omega
        rw [hsub]

/-- General length-`N` 1D Discrete Fourier / Number-Theoretic Transform linear operator
    `dft1D N ω signal freq = ∑_{x=0}^{N-1} signal(x) * ω^(x * freq)` over any `CommRingModel R`. -/
def dft1D {R : Type} [CommRingModel R]
    (N : Nat) (ω : R) (signal : Fin N → R) (freq : Fin N) : R :=
  finSum N (fun x => CommRingModel.mul (signal x) (CommRingModel.pow ω (x.val * freq.val)))

/-- Positive Operator Twiddle Theorem: Radix-2 Bit-Reversal Multiscale Phase Annihilation.
    Evaluating the `dft1D` kernel `ζ^(x * bitRev n (2^k))` at dyadic spatial multiple `x = 2^l * m`
    and bit-reversed frequency `bitRev n (2^k)` (`k < n`) annihilates the phase identically to `1`
    whenever `k + 1 ≤ l`. -/
theorem bit_reversal_phase_annihilation
    {R : Type} [CommRingModel R]
    (ζ : R) (n l k m : Nat)
    (hζ : CommRingModel.pow ζ (2 ^ n) = CommRingModel.one)
    (hk : k < n)
    (hlk : k + 1 ≤ l) :
    CommRingModel.pow ζ ((2 ^ l * m) * bitRev n (2 ^ k)) = CommRingModel.one := by
  rw [bitRev_pow_two n k hk]
  have hexp_add : l + (n - 1 - k) = n + (l - (k + 1)) := by omega
  have hpow_prod :
      (2 ^ l * m) * 2 ^ (n - 1 - k) = 2 ^ n * (2 ^ (l - (k + 1)) * m) := by
    calc
      (2 ^ l * m) * 2 ^ (n - 1 - k) = (2 ^ l * 2 ^ (n - 1 - k)) * m := by
        rw [Nat.mul_assoc, Nat.mul_comm m (2 ^ (n - 1 - k)), ← Nat.mul_assoc]
      _ = 2 ^ (l + (n - 1 - k)) * m := by rw [← Nat.pow_add]
      _ = 2 ^ (n + (l - (k + 1))) * m := by rw [hexp_add]
      _ = (2 ^ n * 2 ^ (l - (k + 1))) * m := by rw [Nat.pow_add]
      _ = 2 ^ n * (2 ^ (l - (k + 1)) * m) := by rw [Nat.mul_assoc]
  rw [hpow_prod, CommRingModel.pow_mul, hζ, CommRingModel.one_pow]

/-- Sharp Boundary Failure Theorem:
    At `l = k` (one scale below `k + 1 ≤ l`), the bit-reversed `dft1D` twiddle factor
    `ζ^((2^k * m) * bitRev n (2^k))` evaluates to `-1 ≠ 1` for every odd multiplier `m % 2 = 1`
    whenever `k < n`, `ζ^(2^(n - 1)) = -1`, and `-1 ≠ 1`. -/
theorem bit_reversal_phase_boundary_failure
    {R : Type} [CommRingModel R]
    (ζ : R) (n k m : Nat)
    (hk : k < n)
    (hζ_half : CommRingModel.pow ζ (2 ^ (n - 1)) = CommRingModel.neg CommRingModel.one)
    (hchar : CommRingModel.neg (CommRingModel.one : R) ≠ CommRingModel.one)
    (hm_odd : m % 2 = 1) :
    CommRingModel.pow ζ ((2 ^ k * m) * bitRev n (2 ^ k)) ≠ CommRingModel.one := by
  rw [bitRev_pow_two n k hk]
  have hexp : k + (n - 1 - k) = n - 1 := by omega
  have hprod : (2 ^ k * m) * 2 ^ (n - 1 - k) = 2 ^ (n - 1) * m := by
    calc
      (2 ^ k * m) * 2 ^ (n - 1 - k) = (2 ^ k * 2 ^ (n - 1 - k)) * m := by
        rw [Nat.mul_assoc, Nat.mul_comm m (2 ^ (n - 1 - k)), ← Nat.mul_assoc]
      _ = 2 ^ (k + (n - 1 - k)) * m := by rw [← Nat.pow_add]
      _ = 2 ^ (n - 1) * m := by rw [hexp]
  rw [hprod, CommRingModel.pow_mul, hζ_half, CommRingModel.neg_one_pow_odd m hm_odd]
  exact hchar

/-! ## 2. Exact Cyclotomic Ring `ℤ[ζ_8]` & Operator-Level Length-8 DFT Escape -/

/-- Exact cyclotomic integer ring `ℤ[ζ_8] ≅ ℤ[X]/(X^4 + 1)` in the power basis
    `c0 + c1 * ζ_8 + c2 * ζ_8^2 + c3 * ζ_8^3` with `ζ_8^4 = -1` and `i = ζ_8^2`. -/
structure Cyclo8 where
  c0 : Int
  c1 : Int
  c2 : Int
  c3 : Int
  deriving DecidableEq, Repr

instance : CommRingModel Cyclo8 where
  zero := ⟨0, 0, 0, 0⟩
  one := ⟨1, 0, 0, 0⟩
  add a b := ⟨a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2, a.c3 + b.c3⟩
  mul a b :=
    ⟨a.c0 * b.c0 - a.c1 * b.c3 - a.c2 * b.c2 - a.c3 * b.c1,
     a.c0 * b.c1 + a.c1 * b.c0 - a.c2 * b.c3 - a.c3 * b.c2,
     a.c0 * b.c2 + a.c1 * b.c1 + a.c2 * b.c0 - a.c3 * b.c3,
     a.c0 * b.c3 + a.c1 * b.c2 + a.c2 * b.c1 + a.c3 * b.c0⟩
  neg a := ⟨-a.c0, -a.c1, -a.c2, -a.c3⟩
  add_assoc a b c := by
    cases a; cases b; cases c; simp; refine ⟨by omega, by omega, by omega, by omega⟩
  add_comm a b := by
    cases a; cases b; simp; refine ⟨by omega, by omega, by omega, by omega⟩
  zero_add a := by cases a; simp
  add_zero a := by cases a; simp
  add_left_neg a := by
    cases a; simp; refine ⟨by omega, by omega, by omega, by omega⟩
  mul_assoc a b c := by
    cases a; cases b; cases c
    simp [Int.mul_add, Int.mul_sub, Int.mul_comm, Int.mul_left_comm]
    refine ⟨by omega, by omega, by omega, by omega⟩
  mul_comm a b := by
    cases a; cases b
    simp [Int.mul_comm]
    refine ⟨by omega, by omega, by omega, by omega⟩
  one_mul a := by cases a; simp
  mul_one a := by cases a; simp
  left_distrib a b c := by
    cases a; cases b; cases c
    simp [Int.mul_add]
    refine ⟨by omega, by omega, by omega, by omega⟩
  right_distrib a b c := by
    cases a; cases b; cases c
    simp [Int.add_mul]
    refine ⟨by omega, by omega, by omega, by omega⟩

/-- The forward length-8 DFT root `ζ_8^(-1) = -ζ_8^3` in `ℤ[ζ_8]`. -/
def cyclo8InvRoot : Cyclo8 :=
  ⟨0, 0, 0, -1⟩

/-- Non-vacuity witness at `N = 8` (`n = 3`): `cyclo8InvRoot` is a primitive 8th root of unity
    satisfying `ω^8 = 1`, `ω^4 = -1`, and `-1 ≠ 1` in `Cyclo8`. -/
theorem cyclo8InvRoot_is_primitive_eighth_root :
    CommRingModel.pow cyclo8InvRoot (2 ^ 3) = CommRingModel.one ∧
    CommRingModel.pow cyclo8InvRoot (2 ^ (3 - 1)) = CommRingModel.neg CommRingModel.one ∧
    CommRingModel.neg (CommRingModel.one : Cyclo8) ≠ CommRingModel.one := by
  refine ⟨rfl, rfl, ?_⟩
  decide

/-- The Gaussian integer subring `ℤ[i] = ℤ[ζ_8^2] ⊂ ℤ[ζ_8]` consists of elements with `c1 = c3 = 0`. -/
def IsGaussianInCyclo8 (z : Cyclo8) : Prop :=
  z.c1 = 0 ∧ z.c3 = 0

/-- Spatial jump signal `G : Fin 8 → Cyclo8` of height `2^q` localized at odd spatial site `x = 1`. -/
def spatialJump8 (q : Nat) : Fin 8 → Cyclo8 :=
  fun x => if x.val = 1 then ⟨(2 : Int) ^ q, 0, 0, 0⟩ else ⟨0, 0, 0, 0⟩

/-- Under the standard complex embedding `ζ_8 = (1 + i) / √2` (`ζ_8^3 = (-1 + i) / √2`),
    the real part of `z = c0 + c1 ζ_8 + c2 i + c3 ζ_8^3` is `c0 + ((c1 - c3) / 2) * √2`.
    When `c0 = 0`, `2 * Re(z) = (c1 - c3) * √2`, so `(2 * Re(z))^2 = 2 * (c1 - c3)^2`. -/
def doubledRealPartSq (z : Cyclo8) : Int :=
  2 * ((z.c1 - z.c3) * (z.c1 - z.c3))

/-- Elementary arithmetic lemma: no odd power of `2` is a perfect square in `Nat`. -/
theorem two_pow_odd_not_square :
    ∀ (e : Nat), ¬ ∃ (a : Nat), a * a = 2 ^ (2 * e + 1)
  | 0 => by
    intro ⟨a, ha⟩
    have hcases : a ≤ 1 ∨ 2 ≤ a := by omega
    cases hcases with
    | inl hle =>
      have h01 : a = 0 ∨ a = 1 := by omega
      cases h01 with
      | inl h0 => subst h0; omega
      | inr h1 => subst h1; omega
    | inr hge =>
      have hmul : 2 * 2 ≤ a * a := Nat.mul_le_mul hge hge
      omega
  | e + 1 => by
    intro ⟨a, ha⟩
    have hexp_eq : 2 * (e + 1) + 1 = (2 * e + 1) + 2 := by omega
    have hpow : 2 ^ (2 * (e + 1) + 1) = 4 * 2 ^ (2 * e + 1) := by
      rw [hexp_eq, Nat.pow_add]
      omega
    rw [hpow] at ha
    have ha_even : a % 2 = 0 :=
      Decidable.byContradiction fun hodd => by
        have h1 : a % 2 = 1 := by omega
        have hsq_mod : (a * a) % 2 = 1 := by
          rw [Nat.mul_mod, h1]
        have hrhs_mod : (4 * 2 ^ (2 * e + 1)) % 2 = 0 := by omega
        rw [ha] at hsq_mod
        omega
    let c : Nat := a / 2
    have ha_eq : a = 2 * c := by
      dsimp [c]; omega
    rw [ha_eq] at ha
    have hc_sq : c * c = 2 ^ (2 * e + 1) := by
      have h4 : (2 * c) * (2 * c) = 4 * (c * c) := by
        calc
          (2 * c) * (2 * c) = 2 * (c * (2 * c)) := by rw [Nat.mul_assoc]
          _ = 2 * (2 * (c * c)) := by rw [Nat.mul_left_comm c 2 c]
          _ = 4 * (c * c) := by rw [← Nat.mul_assoc]
      rw [h4] at ha
      omega
    exact two_pow_odd_not_square e ⟨c, hc_sq⟩

/-- No-Go Theorem 3a (Operator-Level Length-8 DFT Escape from `ℤ[i]` and `2^(-b) ℤ[i]`):
    Evaluating the actual 8-point `dft1D` operator on `spatialJump8 q` at frequency `ω = 1`:
    (1) Produces the exact cyclotomic coefficient `-2^q * ζ_8^3 = ⟨0, 0, 0, -2^q⟩`,
    (2) Strictly escapes the Gaussian integer subring `ℤ[i] ⊂ ℤ[ζ_8]`, and
    (3) Has `c0 = 0` and `(2 * Re(DFT_8(G)[1]))^2 = 2 * (2^q)^2`, which cannot equal `(2 * num / 2^b)^2`
        for ANY dyadic rational `num / 2^b` (`b : Nat`). -/
theorem dft8_spatial_jump_not_dyadic_gaussian (q : Nat) :
    let spec1 := dft1D 8 cyclo8InvRoot (spatialJump8 q) ⟨1, by decide⟩
    spec1 = ⟨0, 0, 0, -((2 : Int) ^ q)⟩ ∧
    ¬ IsGaussianInCyclo8 spec1 ∧
    ¬ ∃ (num : Int) (b : Nat),
        (2 * num) * (2 * num) = doubledRealPartSq spec1 * ((2 : Int) ^ b) ^ 2 := by
  have heval :
      dft1D 8 cyclo8InvRoot (spatialJump8 q) ⟨1, by decide⟩ = ⟨0, 0, 0, -((2 : Int) ^ q)⟩ := by
    simp [dft1D, finSum, spatialJump8, cyclo8InvRoot, CommRingModel.pow,
      CommRingModel.mul, CommRingModel.add, CommRingModel.zero, CommRingModel.one]
  refine ⟨heval, ?_, ?_⟩
  · rw [heval]
    dsimp [IsGaussianInCyclo8]
    intro ⟨_, hc3⟩
    have hpos : (0 : Int) < (2 : Int) ^ q := two_pow_pos_int q
    omega
  · rw [heval]
    dsimp [doubledRealPartSq]
    intro ⟨num, b, hsq⟩
    let a : Nat := Int.natAbs (2 * num)
    have hnat_sq : ((a * a : Nat) : Int) = (2 * num) * (2 * num) := by
      dsimp [a]
      exact Int.natAbs_mul_self
    have hneg_sq :
        (0 - -((2 : Int) ^ q)) * (0 - -((2 : Int) ^ q)) = (2 : Int) ^ q * (2 : Int) ^ q := by
      have hsimp : 0 - -((2 : Int) ^ q) = (2 : Int) ^ q := by omega
      rw [hsimp]
    rw [hneg_sq] at hsq
    have hrhs :
        2 * ((2 : Int) ^ q * (2 : Int) ^ q) * ((2 : Int) ^ b) ^ 2 =
          ((2 ^ (2 * (q + b) + 1) : Nat) : Int) := by
      have hpow_b : ((2 : Int) ^ b) ^ 2 = (2 : Int) ^ b * (2 : Int) ^ b := by
        simp [Int.pow_succ]
      rw [hpow_b]
      have hcomb :
          2 * ((2 : Int) ^ q * (2 : Int) ^ q) * ((2 : Int) ^ b * (2 : Int) ^ b) =
            (2 : Int) ^ (1 + (q + q) + (b + b)) := by
        calc
          2 * ((2 : Int) ^ q * (2 : Int) ^ q) * ((2 : Int) ^ b * (2 : Int) ^ b)
              = (2 : Int) ^ (1 : Nat) * (2 : Int) ^ (q + q) * (2 : Int) ^ (b + b) := by
                rw [← Int.pow_add, ← Int.pow_add]; rfl
          _ = (2 : Int) ^ (1 + (q + q) + (b + b)) := by
                rw [← Int.pow_add, ← Int.pow_add]
      have hexp : 1 + (q + q) + (b + b) = 2 * (q + b) + 1 := by omega
      rw [hcomb, hexp]
      norm_cast
    rw [← hnat_sq, hrhs] at hsq
    have hnat_eq : a * a = 2 ^ (2 * (q + b) + 1) := by
      exact_mod_cast hsq
    exact two_pow_odd_not_square (q + b) ⟨a, hnat_eq⟩

/-! ## 3. Maximal Real Subring `ℤ[√2] ⊂ ℤ[ζ_8]`, Galois Conjugation & Conjugate Blowup -/

/-- Exact quadratic integer ring `ℤ[√2] = {a + b√2 : a, b ∈ ℤ}`, the maximal real subring
    of `ℤ[ζ_8]` generated by `ζ_8 + ζ_8^(-1) = √2`. -/
structure ZSqrt2 where
  a : Int
  b : Int
  deriving DecidableEq, Repr

instance : CommRingModel ZSqrt2 where
  zero := ⟨0, 0⟩
  one := ⟨1, 0⟩
  add x y := ⟨x.a + y.a, x.b + y.b⟩
  mul x y := ⟨x.a * y.a + 2 * (x.b * y.b), x.a * y.b + x.b * y.a⟩
  neg x := ⟨-x.a, -x.b⟩
  add_assoc x y z := by cases x; cases y; cases z; simp; constructor <;> omega
  add_comm x y := by cases x; cases y; simp; constructor <;> omega
  zero_add x := by cases x; simp
  add_zero x := by cases x; simp
  add_left_neg x := by cases x; simp; constructor <;> omega
  mul_assoc x y z := by
    cases x with | mk xa xb =>
    cases y with | mk ya yb =>
    cases z with | mk za zb =>
    simp [Int.mul_add, Int.add_mul, Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
    omega
  mul_comm x y := by
    cases x; cases y
    simp [Int.mul_comm]
    omega
  one_mul x := by cases x; simp
  mul_one x := by cases x; simp
  left_distrib x y z := by
    cases x; cases y; cases z
    simp [Int.mul_add]
    constructor <;> omega
  right_distrib x y z := by
    cases x; cases y; cases z
    simp [Int.add_mul]
    constructor <;> omega

/-- Non-trivial Galois automorphism `σ(a + b√2) = a - b√2` of `ℤ[√2]` (induced by `ζ_8 ↦ ζ_8^3`). -/
def galoisConjSqrt2 (z : ZSqrt2) : ZSqrt2 :=
  ⟨z.a, -z.b⟩

/-- Proof that `galoisConjSqrt2` is a multiplicative homomorphism on `ℤ[√2]`. -/
theorem galoisConjSqrt2_mul (x y : ZSqrt2) :
    galoisConjSqrt2 (CommRingModel.mul x y) =
      CommRingModel.mul (galoisConjSqrt2 x) (galoisConjSqrt2 y) := by
  cases x with | mk xa xb =>
  cases y with | mk ya yb =>
  dsimp [galoisConjSqrt2, CommRingModel.mul]
  simp [Int.neg_mul, Int.mul_neg]
  omega

/-- Algebraic norm `N_{ℚ(√2)/ℚ}(z) = a^2 - 2b^2` in `ℤ[√2]` (equal to `(z * σ(z)).a`). -/
def normSqrt2 (z : ZSqrt2) : Int :=
  z.a * z.a - 2 * (z.b * z.b)

theorem normSqrt2_eq_mul_conj (z : ZSqrt2) :
    normSqrt2 z = (CommRingModel.mul z (galoisConjSqrt2 z)).a := by
  cases z with | mk za zb =>
  dsimp [normSqrt2, galoisConjSqrt2, CommRingModel.mul]
  simp [Int.mul_neg]
  omega

/-- Fundamental unit `u = 1 + √2 ∈ ℤ[√2]`, whose Galois conjugate `σ(u) = 1 - √2` has `|σ(u)| ≈ 0.414 < 1`. -/
def fundamentalUnitSqrt2 : ZSqrt2 :=
  ⟨1, 1⟩

theorem fundamentalUnitPow_nonneg :
    ∀ m : Nat,
      0 ≤ (CommRingModel.pow fundamentalUnitSqrt2 m).a ∧
      0 ≤ (CommRingModel.pow fundamentalUnitSqrt2 m).b
  | 0 => by
    show 0 ≤ (1 : Int) ∧ 0 ≤ (0 : Int)
    omega
  | m + 1 => by
    rcases fundamentalUnitPow_nonneg m with ⟨ha, hb⟩
    change 0 ≤ (CommRingModel.pow fundamentalUnitSqrt2 m).a * 1 +
        2 * ((CommRingModel.pow fundamentalUnitSqrt2 m).b * 1) ∧
      0 ≤ (CommRingModel.pow fundamentalUnitSqrt2 m).a * 1 +
        (CommRingModel.pow fundamentalUnitSqrt2 m).b * 1
    omega

theorem normSqrt2_mul (x y : ZSqrt2) :
    normSqrt2 (CommRingModel.mul x y) = normSqrt2 x * normSqrt2 y := by
  cases x with | mk xa xb =>
  cases y with | mk ya yb =>
  dsimp [normSqrt2, CommRingModel.mul]
  simp [Int.mul_add, Int.add_mul, Int.mul_sub,
    Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  omega

/-- No-Go Theorem 3b (Galois Conjugate Exponential Blowup of Cyclotomic Units in `ℤ[√2] ⊂ ℤ[ζ_8]`):
    For `u_m = (1 + √2)^m ∈ ℤ[√2]`, its Galois conjugate `σ(u_m) = (1 - √2)^m` shrinks exponentially
    toward `0` in one embedding while preserving exact unit norm `normSqrt2 u_m = u_m * σ(u_m) = (-1)^m`,
    forcing `u_m.a + u_m.b ≥ 2^m` to blow up exponentially in the conjugate embedding. -/
theorem cyclotomic8_conjugate_blowup :
    ∀ m : Nat,
      let u := CommRingModel.pow fundamentalUnitSqrt2 m
      normSqrt2 u = (if m % 2 = 0 then 1 else -1) ∧
      (2 : Int) ^ m ≤ u.a + u.b
  | 0 => by
    refine ⟨rfl, by decide⟩
  | m + 1 => by
    rcases cyclotomic8_conjugate_blowup m with ⟨hnorm, hgrow⟩
    rcases fundamentalUnitPow_nonneg m with ⟨ha, hb⟩
    refine ⟨?_, ?_⟩
    · change normSqrt2 (CommRingModel.mul (CommRingModel.pow fundamentalUnitSqrt2 m)
        fundamentalUnitSqrt2) = (if (m + 1) % 2 = 0 then 1 else -1)
      rw [normSqrt2_mul, hnorm]
      have hfund : normSqrt2 fundamentalUnitSqrt2 = -1 := rfl
      rw [hfund]
      by_cases hm0 : m % 2 = 0
      · have hm1 : (m + 1) % 2 ≠ 0 := by omega
        simp [hm0, hm1]
      · have hm1 : (m + 1) % 2 = 0 := by omega
        simp [hm0, hm1]
    · change (2 : Int) ^ (m + 1) ≤
        ((CommRingModel.pow fundamentalUnitSqrt2 m).a * 1 +
          2 * ((CommRingModel.pow fundamentalUnitSqrt2 m).b * 1)) +
        ((CommRingModel.pow fundamentalUnitSqrt2 m).a * 1 +
          (CommRingModel.pow fundamentalUnitSqrt2 m).b * 1)
      rw [Int.pow_succ]
      omega

/-! ## 4. Operator-Level NTT Coprimality-Ideal Dichotomy -/

/-- Unit impulse signal `δ_0` at index `0` on `Fin N`. -/
def unitImpulse {R : Type} [CommRingModel R] (N : Nat) : Fin N → R :=
  fun x => if x.val = 0 then CommRingModel.one else CommRingModel.zero

theorem finSum_impulse_one {R : Type} [CommRingModel R] :
    ∀ (N : Nat), 1 ≤ N →
      finSum N (fun x : Fin N => if x.val = 0 then (CommRingModel.one : R) else CommRingModel.zero) =
        CommRingModel.one
  | 0, h => by omega
  | 1, _ => by
    show CommRingModel.add (CommRingModel.zero : R) CommRingModel.one = CommRingModel.one
    exact CommRingModel.zero_add (CommRingModel.one : R)
  | N + 2, _ => by
    have ih := @finSum_impulse_one R _ (N + 1) (by omega)
    show CommRingModel.add
        (finSum (N + 1) (fun x : Fin (N + 1) =>
          if x.val = 0 then (CommRingModel.one : R) else CommRingModel.zero))
        (if N + 1 = 0 then (CommRingModel.one : R) else CommRingModel.zero) =
      CommRingModel.one
    rw [ih]
    simp [CommRingModel.add_zero]

theorem finSum_const_one {R : Type} [CommRingModel R] :
    ∀ N : Nat, finSum N (fun _ : Fin N => (CommRingModel.one : R)) = CommRingModel.natCast R N
  | 0 => rfl
  | N + 1 => by
    simp [finSum, CommRingModel.natCast, finSum_const_one N]

/-- Operator-Level Round-Trip Lemma for `dft1D` (applicable to every DFT and NTT):
    Applying forward `dft1D N ω` followed by unnormalized inverse `dft1D N ωInv` to `unitImpulse N`
    evaluates at index `0` to `natCast R N` (`N • 1`). Consequently, ANY scalar normalizer `invN`
    satisfying `invN * INTT_unnorm(NTT(s)) = s` across all signals MUST satisfy `invN * (N • 1) = 1`. -/
theorem dft1D_impulse_roundtrip_at_zero
    {R : Type} [CommRingModel R]
    (N : Nat) (hN : 1 ≤ N) (ω ωInv : R) :
    dft1D N ωInv (dft1D N ω (unitImpulse N)) ⟨0, hN⟩ = CommRingModel.natCast R N := by
  have h_fwd : ∀ freq : Fin N, dft1D N ω (unitImpulse N) freq = CommRingModel.one := by
    intro freq
    unfold dft1D unitImpulse
    have hpoint :
        (fun x : Fin N =>
          CommRingModel.mul
            (if x.val = 0 then CommRingModel.one else CommRingModel.zero)
            (CommRingModel.pow ω (x.val * freq.val))) =
        (fun x : Fin N =>
          if x.val = 0 then (CommRingModel.one : R) else CommRingModel.zero) := by
      funext x
      by_cases hx : x.val = 0
      · simp [hx, CommRingModel.pow, CommRingModel.one_mul]
      · simp [hx, CommRingModel.zero_mul]
    rw [hpoint]
    exact finSum_impulse_one N hN
  have h_inv_terms :
      (fun x : Fin N =>
        CommRingModel.mul (dft1D N ω (unitImpulse N) x) (CommRingModel.pow ωInv (x.val * 0))) =
      (fun _ : Fin N => (CommRingModel.one : R)) := by
    funext x
    rw [h_fwd x]
    simp [CommRingModel.pow, CommRingModel.mul_one]
  change finSum N (fun x : Fin N =>
      CommRingModel.mul (dft1D N ω (unitImpulse N) x) (CommRingModel.pow ωInv (x.val * 0))) =
    CommRingModel.natCast R N
  rw [h_inv_terms]
  exact finSum_const_one N

/-- Modular residue ring `ℤ / M ℤ` (`Fin M` for `1 ≤ M`) as an explicit `CommRingModel`. -/
structure ZModRing (M : Nat) where
  val : Nat
  isLt : val < M
  deriving DecidableEq, Repr

instance (M : Nat) : CommRingModel (ZModRing (M + 1)) where
  zero := ⟨0, Nat.zero_lt_succ M⟩
  one := ⟨1 % (M + 1), Nat.mod_lt 1 (Nat.zero_lt_succ M)⟩
  add a b := ⟨(a.val + b.val) % (M + 1), Nat.mod_lt _ (Nat.zero_lt_succ M)⟩
  mul a b := ⟨(a.val * b.val) % (M + 1), Nat.mod_lt _ (Nat.zero_lt_succ M)⟩
  neg a := ⟨((M + 1) - (a.val % (M + 1))) % (M + 1), Nat.mod_lt _ (Nat.zero_lt_succ M)⟩
  add_assoc a b c := by
    cases a; cases b; cases c
    simp [Nat.add_assoc]
  add_comm a b := by
    cases a; cases b; simp [Nat.add_comm]
  zero_add a := by
    cases a with | mk av ha =>
    simp [Nat.mod_eq_of_lt ha]
  add_zero a := by
    cases a with | mk av ha =>
    simp [Nat.mod_eq_of_lt ha]
  add_left_neg a := by
    cases a with | mk av ha =>
    simp [Nat.mod_eq_of_lt ha]
    have hcancel : (M + 1 - av) + av = M + 1 := by omega
    rw [hcancel, Nat.mod_self]
  mul_assoc a b c := by
    cases a; cases b; cases c
    simp [Nat.mul_assoc]
  mul_comm a b := by
    cases a; cases b; simp [Nat.mul_comm]
  one_mul a := by
    cases a with | mk av ha =>
    simp [Nat.mod_eq_of_lt ha]
  mul_one a := by
    cases a with | mk av ha =>
    simp [Nat.mod_eq_of_lt ha]
  left_distrib a b c := by
    cases a; cases b; cases c
    simp [Nat.mul_add]
  right_distrib a b c := by
    cases a; cases b; cases c
    simp [Nat.add_mul]

theorem zmod_natCast_val (M : Nat) :
    ∀ k : Nat, (CommRingModel.natCast (ZModRing (M + 1)) k).val = k % (M + 1)
  | 0 => rfl
  | k + 1 => by
    have ih := zmod_natCast_val M k
    change ((CommRingModel.natCast (ZModRing (M + 1)) k).val + (1 % (M + 1))) % (M + 1) =
      (k + 1) % (M + 1)
    rw [ih, Nat.add_mod_mod, Nat.mod_add_mod]

/-- Scalar modular arithmetic lemma: `2^n` (`n ≥ 1`) has no inverse mod `2^m` (`m ≥ 1`). -/
theorem ntt_no_inverse_mod_two_pow
    (m n : Nat) (hm : 1 ≤ m) (hn : 1 ≤ n) :
    ¬ ∃ (inv : Nat), (2 ^ n * inv) % (2 ^ m) = 1 := by
  intro ⟨inv, hinv⟩
  let qDiv : Nat := (2 ^ n * inv) / (2 ^ m)
  have hdiv : 2 ^ m * qDiv + (2 ^ n * inv) % (2 ^ m) = 2 ^ n * inv :=
    Nat.div_add_mod (2 ^ n * inv) (2 ^ m)
  have h2m : 2 ^ m = 2 * 2 ^ (m - 1) := by
    cases m with
    | zero => omega
    | succ m' => simp [Nat.pow_succ]; omega
  have h2n : 2 ^ n = 2 * 2 ^ (n - 1) := by
    cases n with
    | zero => omega
    | succ n' => simp [Nat.pow_succ]; omega
  have hlhs : 2 ^ m * qDiv = 2 * (2 ^ (m - 1) * qDiv) := by rw [h2m, Nat.mul_assoc]
  have hrhs : 2 ^ n * inv = 2 * (2 ^ (n - 1) * inv) := by rw [h2n, Nat.mul_assoc]
  rw [hinv, hlhs, hrhs] at hdiv
  omega

/-- No-Go Theorem 4a (Operator-Level Radix-2 NTT Non-Invertibility over `ℤ / 2^m ℤ`):
    Over `R = ZModRing (2^m)` with `m ≥ 2` (`1 ≠ 0`) and radix-2 transform length `N = 2^n` (`n ≥ 1`),
    NO forward root `ω`, inverse root `ωInv`, and normalizing scalar `invN` can invert the `dft1D`
    operator across all signals (`∀ s, invN * INTT(NTT(s)) = s`). -/
theorem ntt_operator_not_invertible_mod_two_pow
    (m n : Nat) (hm : 2 ≤ m) (hn : 1 ≤ n) :
    ¬ ∃ (ω ωInv invN : ZModRing ((2 ^ m - 1) + 1)),
        ∀ (signal : Fin (2 ^ n) → ZModRing ((2 ^ m - 1) + 1)) (x : Fin (2 ^ n)),
          CommRingModel.mul invN (dft1D (2 ^ n) ωInv (dft1D (2 ^ n) ω signal) x) = signal x := by
  intro ⟨ω, ωInv, invN, hInvert⟩
  have hM_eq : (2 ^ m - 1) + 1 = 2 ^ m := by
    have hp : 1 ≤ 2 ^ m := Nat.one_le_two_pow
    omega
  have hN_pos : 1 ≤ 2 ^ n := Nat.one_le_two_pow
  let idx0 : Fin (2 ^ n) := ⟨0, hN_pos⟩
  have hAt0 := hInvert (unitImpulse (2 ^ n)) idx0
  rw [dft1D_impulse_roundtrip_at_zero (2 ^ n) hN_pos ω ωInv] at hAt0
  let invVal : Nat := invN.val
  have hval : (invVal * (CommRingModel.natCast (ZModRing ((2 ^ m - 1) + 1)) (2 ^ n)).val) %
      ((2 ^ m - 1) + 1) = 1 % ((2 ^ m - 1) + 1) := congrArg ZModRing.val hAt0
  rw [zmod_natCast_val (2 ^ m - 1) (2 ^ n), Nat.mul_mod_mod] at hval
  have h2m_gt1 : 1 < (2 ^ m - 1) + 1 := by
    rw [hM_eq]
    have h4 : 2 ^ 2 ≤ 2 ^ m := by
      clear hAt0 hval invVal idx0 invN ωInv ω hInvert hM_eq
      induction hm with
      | refl => decide
      | @step k _ ih =>
        rw [Nat.pow_succ]
        omega
    omega
  rw [Nat.mod_eq_of_lt h2m_gt1, hM_eq, Nat.mul_comm] at hval
  exact ntt_no_inverse_mod_two_pow m n (by omega) hn ⟨invVal, hval⟩

/-- Principal ideal `(g) = {x ∈ R | ∃ c, g * c = x}` in a `CommRingModel R`. -/
def InPrincipalIdeal {R : Type} [CommRingModel R] (g x : R) : Prop :=
  ∃ c : R, CommRingModel.mul g c = x

/-- No-Go Theorem 4b (Ring-Level Ideal Collapse & 3D Tensor Rank Collapse over Odd NTT Rings `ℤ / p ℤ`):
    For any odd modulus `p = pPred + 1 > 1` (`p % 2 = 1`, including every NTT prime `p = c * 2^n + 1`):
    (1) `2` is a non-trivial unit in `ZModRing p` (`1 ≠ 0` and `2 * twoInv = 1`),
    (2) For every `q : Nat`, the principal ideal `(2^q)` spans the ENTIRE ring `ZModRing p`, and
    (3) Every `T × H × W` 3D tensor `Y` (or its NTT spectrum) trivially collapses to CP rank `0`
        (`Z = 0, L = 0`) under unconstrained `2^q`-divisible decomposition. -/
theorem ntt_ideal_and_tensor3_collapse_mod_odd
    (pPred q T H W : Nat)
    (hp_gt : 1 < pPred + 1)
    (hp_odd : (pPred + 1) % 2 = 1)
    (Y : Tensor3 T H W (ZModRing (pPred + 1))) :
    (CommRingModel.one : ZModRing (pPred + 1)) ≠ CommRingModel.zero ∧
    (∃ twoInv : ZModRing (pPred + 1),
      CommRingModel.mul (CommRingModel.two (ZModRing (pPred + 1))) twoInv = CommRingModel.one) ∧
    (∀ x : ZModRing (pPred + 1),
      InPrincipalIdeal (CommRingModel.pow (CommRingModel.two (ZModRing (pPred + 1))) q) x) ∧
    (∃ (Z G₀ L : Tensor3 T H W (ZModRing (pPred + 1))),
      Tensor3RankLe T H W 0 Z ∧
      (∀ t i j, L t i j = CommRingModel.zero) ∧
      (∀ t i j,
        Y t i j =
          CommRingModel.add
            (CommRingModel.add (Z t i j)
              (CommRingModel.mul
                (CommRingModel.pow (CommRingModel.two (ZModRing (pPred + 1))) q)
                (G₀ t i j)))
            (L t i j))) := by
  have hOneNeZero : (CommRingModel.one : ZModRing (pPred + 1)) ≠ CommRingModel.zero := by
    intro hEq
    have hv := congrArg ZModRing.val hEq
    change 1 % (pPred + 1) = 0 at hv
    rw [Nat.mod_eq_of_lt hp_gt] at hv
    omega
  let inv2Val : Nat := ((pPred + 1) + 1) / 2
  have hinv2_lt : inv2Val < pPred + 1 := by
    dsimp [inv2Val]; omega
  let twoInv : ZModRing (pPred + 1) := ⟨inv2Val, hinv2_lt⟩
  have hInv :
      CommRingModel.mul (CommRingModel.two (ZModRing (pPred + 1))) twoInv = CommRingModel.one := by
    have hval_eq :
        (CommRingModel.mul (CommRingModel.two (ZModRing (pPred + 1))) twoInv).val =
          (CommRingModel.one : ZModRing (pPred + 1)).val := by
      change (((1 % (pPred + 1) + 1 % (pPred + 1)) % (pPred + 1)) * inv2Val) % (pPred + 1) =
        1 % (pPred + 1)
      have htwo : (1 % (pPred + 1) + 1 % (pPred + 1)) % (pPred + 1) = 2 % (pPred + 1) := by
        rw [← Nat.add_mod]
      rw [htwo, Nat.mod_mul_mod]
      have hprod : 2 * inv2Val = (pPred + 1) + 1 := by
        dsimp [inv2Val]; omega
      rw [hprod, Nat.add_comm, Nat.add_mod_right]
    cases h1 : CommRingModel.mul (CommRingModel.two (ZModRing (pPred + 1))) twoInv
    cases h2 : (CommRingModel.one : ZModRing (pPred + 1))
    rw [h1, h2] at hval_eq
    dsimp at hval_eq
    subst hval_eq
    rfl
  refine ⟨hOneNeZero, ⟨twoInv, hInv⟩, ?_, ?_⟩
  · intro x
    refine ⟨CommRingModel.mul (CommRingModel.pow twoInv q) x, ?_⟩
    have hpow :=
      CommRingModel.pow_inv_cancel
        (CommRingModel.two (ZModRing (pPred + 1))) twoInv hInv q
    rw [← CommRingModel.mul_assoc, hpow, CommRingModel.one_mul]
  · exact tensor3_domain_collapse_of_two_invertible twoInv hInv T H W q Y

end SATG
