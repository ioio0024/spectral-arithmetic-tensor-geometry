/-
Copyright (c) 2026 Spectral Arithmetic Tensor Geometry Project. All rights reserved.
 Kernel-level axiom audit for every main theorem in `SATG` (Unified Core + Track 1 + Track 2 + Track 3).
 Verifies that zero `sorryAx`, zero custom `axiom`, and zero `Lean.trustCompiler` are used across all 52 theorems.
-/

import SATG.Basic
import SATG.QuotientCarry
import SATG.BitReversalDFT
import SATG.ModularRank
import SATG.PeriodicMD
import SATG.WavefieldCGH

#print axioms SATG.int_two_not_invertible
#print axioms SATG.domain_collapse_of_two_invertible
#print axioms SATG.tensor3_domain_collapse_of_two_invertible
#print axioms SATG.f3_domain_collapse_witness
#print axioms SATG.jump_residual_unique_strict
#print axioms SATG.jump_residual_canonical_exists_unique
#print axioms SATG.scale_collapse_when_b_add_q_nonpos
#print axioms SATG.scale_noncollapse_when_b_add_q_pos
#print axioms SATG.carry_residual_ternary
#print axioms SATG.carry_residual_zero_on_interior
#print axioms SATG.reconstruct_with_carry_exact_error
#print axioms SATG.reconstruct_with_mismatched_carry_error
#print axioms SATG.clamped_reconstruct_abs_error_le
#print axioms SATG.naive_modulo_wrap_flip_spike
#print axioms SATG.naive_modulo_upper_wrap_flip_spike
#print axioms SATG.bitRev_pow_two
#print axioms SATG.bit_reversal_phase_annihilation
#print axioms SATG.bit_reversal_phase_boundary_failure
#print axioms SATG.cyclo8InvRoot_is_primitive_eighth_root
#print axioms SATG.dft8_spatial_jump_not_dyadic_gaussian
#print axioms SATG.galoisConjSqrt2_mul
#print axioms SATG.cyclotomic8_conjugate_blowup
#print axioms SATG.dft1D_impulse_roundtrip_at_zero
#print axioms SATG.ntt_operator_not_invertible_mod_two_pow
#print axioms SATG.ntt_ideal_and_tensor3_collapse_mod_odd
#print axioms SATG.satg_rate_reduction_iff
#print axioms SATG.satg_strict_expansion_above_kmax
#print axioms SATG.satg3d_rate_reduction_iff
#print axioms SATG.satg3d_strict_expansion_above_kmax
#print axioms SATG.satg3d_zero_carry_header_overhead
#print axioms SATG.pigeonhole_no_universal_lossless_encoder_bits
#print axioms SATG.pigeonhole_no_universal_lossless_encoder
#print axioms SATG.pigeonhole_3d_no_universal_lossless_encoder
#print axioms SATG.sparse_voxel_addressing_lower_bound
#print axioms SATG.ternary_symbol_coding_lower_bound
#print axioms SATG.nonzero_sign_coding_lower_bound
#print axioms SATG.wrapDiff_periodic
#print axioms SATG.wrapDiff_range_and_id
#print axioms SATG.worldline_unwrap_exact_up_to_initial_sheet
#print axioms SATG.worldline_unwrap_half_box_aliasing
#print axioms SATG.torus_zero_carry_error_exact
#print axioms SATG.mic_pairwise_zero_carry_error_bound
#print axioms SATG.raw_wrapped_midpoint_phantom_clash
#print axioms SATG.domain_collapse_traj3d_of_two_invertible
#print axioms SATG.zpowUnit_add
#print axioms SATG.calibrated_slm_phasor_zero_carry_exact
#print axioms SATG.clamped_carry_vs_zero_carry_boundary_bias
#print axioms SATG.miscalibrated_slm_wrap_flip_phasor_fault
#print axioms SATG.raw_phase_smoothing_destructive_null_cyclo8
#print axioms SATG.calibrated_farfield_dft_zero_carry_invariance
#print axioms SATG.fresnel_chirp_second_diff_and_nyquist_limit
#print axioms SATG.binary_pi_grating_unwrap_ramp_aliasing
