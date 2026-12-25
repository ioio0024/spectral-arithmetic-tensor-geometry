# Spectral Arithmetic Tensor Geometry (SATG)

**Author:** Isamu K. Onishi (Independent Researcher, Japan; ORCID: `0009-0009-8467-1373`)  
**Zenodo Companion Paper DOIs (`v1.0.0`):** Paper I: `10.5281/zenodo.25632951` | Paper II: `10.5281/zenodo.25633279` | Paper III: `10.5281/zenodo.25633281`  
**Repository:** `https://github.com/ioio0024/spectral-arithmetic-tensor-geometry`

Mechanized dual-metric algebraic boundaries in **Lean 4 (`v4.37.1`)** (**52 kernel-verified theorems**, `0 sorry`, zero custom axioms) and an oracle-free, memory-safe **native Rust codec suite (`satg_codec`)** spanning three complementary physical domains:

1. **Track 1 — Eulerian 3D Space-Time Modular Phase & iToF Video (`T x H x W`, `M = 2^q`)**: Fixed-grid indirect Time-of-Flight (iToF) raw phase video and 2D wrapped interferograms compressed via blind 3D Neumann DCT-Poisson unwrapping, separable 3D-DCT / 3-way Tucker spectral layers, zero-bit Euclidean quotient prediction (`div_euclid`), and sparse ternary boundary carries (`delta_k in {-1, 0, +1}`) in the 44-byte `.satg` v2 container (`paper/satg_track1_paper.tex` / `paper/satg_track1_paper.pdf`).
2. **Track 2 — Lagrangian 3D Periodic-Boundary Molecular Dynamics Trajectories (`N_atoms x 3 x T`, General Integer `M_d >= 2`)**: Particle coordinates evolving inside orthorhombic periodic simulation boxes (`[Lx, Ly, Lz]`, covering both non-dyadic `.xtc`-style fixed-tick grids such as `M = [4800, 4800, 5200]` and 16-bit fractional grids `M = [65536]^3`), compressed via causal 1D worldline unwrapping, `WorldlineDct1D` or frame-0 anchored `CoupledSvdDct`, and the **Quotient-Torus Zero-Carry (`TorusZeroCarry`, 0 carry bits) vs. Fundamental-Domain Carry (`FundamentalDomainCarry`)** dichotomy in the 60-byte `.sgmd` v1 container (`paper/satg_track2_md_paper.tex` / `paper/satg_track2_md_paper.pdf`).
3. **Track 3 — 3D Optical Wavefields & Phase-Only Computer-Generated Holograms (`T x H x W`, General Integer `M in 2..=65536`, SLM Stroke Ratio `alpha`)**: Dynamic and multi-plane Spatial Light Modulator (SLM) phase-only hologram streams $\psi_\alpha(y) = \exp(i \alpha (2\pi / M) y)$ evaluated under exact 2D-FFT Angular Spectrum Method (ASM) Helmholtz diffraction, compressed via general-modulus zero-mean-sheet 3D Neumann DCT-Poisson unwrapping, modified Gram-Schmidt synchronized `Tucker3D` / `Dct3D`, and the **Calibrated $2\pi$-SLM Zero-Carry (`PhasorZeroCarry`, $\alpha = 1$) vs. Dispersive Stroke-Carry (`CalibratedStrokeCarry`, $\alpha \neq 1$)** dichotomy in the 52-byte `.sgcg` v1 container (`paper/satg_track3_cgh_paper.tex` / `paper/satg_track3_cgh_paper.pdf`).

## Theoretical Scope & Honesty Note

Original **Arithmetic Tensor Geometry (ATG)** (OpenAI, Nov--Dec 2026) is an asymptotic circuit-complexity framework proving bilinear and trilinear wire-cost lower bounds when approximations simultaneously tolerate a small Euclidean residual ($2^{-b}\mathbb{Z}$) and an arbitrary discarded modular jump ($2^q\mathbb{Z}$). ATG does **not** provide a universal finite-dimensional data compressor, nor can physical sensors, trajectory archives, or dispersive optical modulators discard modular jumps arbitrarily without corrupting downstream reconstructions.

**SATG** bridges this gap constructively for periodic quotient signals while formally proving and empirically benchmarking its exact **No-Go boundaries and baseline trade-offs**:

$$U = Y + M \cdot K, \qquad \hat{U} = \mathcal{S}_{\Delta}(U), \qquad \hat{K}_{\text{pred}} = \left\lfloor \frac{\hat{U}}{M} \right\rfloor_{\text{euclid}}, \qquad \delta_K = K - \hat{K}_{\text{pred}} \in \{-1, 0, +1\}$$

- **Three-Track Boundary-Carry Synthesis (52 Lean 4 Theorems)**:
  - **Track 1 (Linear Single-Channel Phase Arrays on $[0, 2^q)$)**: Sparse boundary carries $\delta_k \in \{-1, 0, +1\}$ and $[0, 2^q-1]$ clamping are **mandatory** (`NaiveUnwrapMod` causes **10.98x** worse single-frequency iToF depth RMSE, `90.89 mm` vs. `8.28 mm`), whereas continuous-circle dual-frequency Vernier/ML-CRT decoding topologically absorbs exact $\pm M$ sheet flips.
  - **Track 2 (Flat Quotient-Torus PBC-MD Worldlines on $\prod_d (\mathbb{R}/L_d\mathbb{Z})$)**: **Zero carry bits (`TorusZeroCarry`)** are proven (`torus_zero_carry_error_exact`, `mic_pairwise_zero_carry_error_bound`) and empirically verified to preserve single-atom Minimum-Image Convention (MIC) positions and cross-boundary covalent bond vectors identically, while `FundamentalDomainCarry` (`+0.0106--0.0118 bpc`) restores $[0, L_d)$ box residency (`+27.93--29.48 dB` fundamental-domain PSNR) for non-MIC array consumers.
  - **Track 3 (Unit-Circle Optical Wavefields & 2D-ASM Diffraction on SLMs)**: Bifurcates cleanly by the SLM full-scale $2\pi$-stroke ratio $\alpha$:
    1. *Calibrated $2\pi$-SLMs ($\alpha = 1 \iff \zeta^M = 1$)*: Unclamped **zero-carry modulo (`PhasorZeroCarry`, 0 carry bytes)** reproduces complex SLM phasors and far-field DFT / 2D-ASM diffraction fields identically across arbitrary wrap sheets (`calibrated_slm_phasor_zero_carry_exact`, `calibrated_farfield_dft_zero_carry_invariance`) and avoids the strictly positive boundary circular phase bias introduced by Track-1-style $[0, M-1]$ clamping (`clamped_carry_vs_zero_carry_boundary_bias`).
    2. *Dispersive / Wavelength-Mismatched SLMs ($\alpha \neq 1 \iff \zeta^M = \eta \neq 1$)*: Omitting carries multiplies every wrap-flipped boundary pixel by the spurious stroke factor $\eta \neq 1$ (`miscalibrated_slm_wrap_flip_phasor_fault`, degrading ASM focal intensity PSNR by `-14.26 dB` on `CGH-2`), whereas transmitting sparse Euclidean carries (`CalibratedStrokeCarry`, `+338 B`, `+0.0103 bpp`) cures dispersive wrap tears completely.
- **Where SATG Wins vs. Where Existing Codecs Win (Single-Threaded Rust `--release`)**:
  - **Track 1 Wins**: On clean 12-bit 3D iToF raw phase video (`16 x 256 x 256`), `SATG-Dct3D` reaches **55.03 dB at 0.0944 bpp** (`42.6x` fewer bits and `+4.47 dB` higher PSNR than `8x8x8` 3D Block-DCT) and **2.65 mm** dual-frequency depth RMSE (`0.000%` flying pixels at `0.1995 total bpp`, vs. `9.189%--11.210%` flying pixels for low-rate 3D Block-DCT at `2.1000 bpp`).
  - **Track 2 Wins**: On solvated macromolecular chains crossing a non-dyadic PBC box (`MD-1`, `M = [4800, 4800, 5200]`) and 16-bit fractional phonon crystals (`MD-2`, `M = [65536]^3`), `SATG-MD CoupledSVD` achieves **0.7027--0.7082 bpc** (`0.0772 A` / `0.0465 A` MIC RMSD), reducing bitrate by **2.62x--2.81x** vs. TNG-style closed-loop MIC velocity DPCM and **4.09x--4.47x** vs. XTC-style spatial deltas.
  - **Track 3 Wins**: On calibrated 12-bit varifocal Fresnel holograms (`CGH-1`, `16 x 128 x 128`, `M = 4096`), `SATG-CGH` achieves **0.0704--0.1630 bpp** at **67.36--71.20 dB** 2D-ASM focal intensity PSNR (`0.99998--0.99999` coherent Strehl, **70.7x--163.5x** lower bitrate than two-channel `CartesianReIm-BDCT3D` at `68.70 dB`), and on dispersive non-dyadic LUT holograms (`CGH-2`, `M = 1000` @ `532 nm` illuminated at `633 nm`, $\alpha = 0.8404$), `SATG-CGH StrokeCarry` reaches **0.0617--0.1367 bpp** at **66.35--68.71 dB** focal PSNR (**99.8x--221.0x** lower bitrate and `+8.04--10.40 dB` higher focal PSNR than `CartesianReIm-BDCT3D`).
  - **Honest Baseline Wins & Negative Controls**:
    - *Track 1*: Non-modular `1/z` game Z-buffers (`DeltaZstd-3D` lossless `inf dB` at `0.2269 bpp` beats SATG `28.61 dB`), smooth $K = 0$ volumes (`0.00 dB` gain at `2.10x` encode CPU), multiscale broadband textures (`FrameJpegLuma` & `BlockDct3D` win at matched bitrates), and 3D i.i.d. uniform white noise (all lossless codecs exceed `8.0000 bpp` by pigeonhole incompressibility).
    - *Track 2*: Closed-loop `TNG-MicVelDPCM` guarantees **4.22x--5.43x tighter single-axis $L_\infty$ max error (`MaxE`)**, **5.27x--5.82x lower endpoint diffusion displacement RMSE (`Disp`)**, and **7.3x--7.7x faster encoding** than `CoupledSvdDct`; dominates on uncorrelated Brownian Markov solvent (`MD-3`); defeats temporal unwrapping alongside `XTC-SpatialDelta` on Nyquist-aliased fast dimers (`MD-4`, $|\Delta u| \ge L_d/2$); and `RawTemporalDCT` is `1.20x` faster for identical quality on non-periodic clusters (`MD-5`, $K = 0$).
    - *Track 3*: Closed-loop `CircularMicDPCM-3D` encodes **15.7x--46.9x faster** than `SATG-CGH` (`1.95--2.00 ms` vs. `31.36--91.55 ms`); branch-cut-free `CartesianReIm-BDCT3D` (`64.51 dB`, `0.99994` Strehl) and `CircularMicDPCM-3D` (`4.6237 bpp`, `0.99670` Strehl) strictly defeat curl-free DCT-Poisson unwrapping on random-diffuser Gerchberg--Saxton speckle kinoforms with topological phase vortices (`CGH-3`); `CircularMicDPCM-3D (q=1)` achieves **100% lossless `0.0118 bpp` (`193 B`)** on binary $\pi$-phase Dammann gratings (`CGH-4`) where unwrapping aliases into a linear ramp; and `RawNoUnwrap` is `1.24x` faster for identical `5,172 B` / `54.45 dB` output on weak-phase $K = 0$ adaptive-optics screens (`CGH-5`).

## Repository Structure

- `formal/`: Self-contained **Lean 4 (`v4.37.1`)** formalization (**52 kernel-verified theorems**, zero `sorry`, zero custom `axiom`, `autoImplicit = false`, zero external network dependencies; **25/25** destructive Lean mutants rejected).
  - `SATG/Basic.lean` (8 theorems): Commutative ring model, 2D (`FactorRankLe`) and 3D (`Tensor3RankLe`) outer-product ranks, ring-level domain collapse when $2$ is invertible, half-open jump-residual uniqueness, and the $b + q \le 0$ vs. $b + q \ge 1$ scale-collapse dichotomy.
  - `SATG/QuotientCarry.lean` (7 theorems): Euclidean quotient prediction, ternary carry bound $\delta_k \in \{-1, 0, +1\}$, interior vanishing, exact carry cancellation, carry-mismatch $M \cdot \delta$ jump penalty, $[0, M-1]$ clamping non-amplification, and lower/upper naive modulo wrap-flip spikes.
  - `SATG/BitReversalDFT.lean` (10 theorems): Radix-2 `bitRev` multiscale phase annihilation ($l \ge k + 1$) vs. odd-multiplier boundary failure ($l = k$), length-8 `dft1D` escape from $\mathbb{Z}[i]$ and $2^{-b}\mathbb{Z}[i]$ in $\mathbb{Z}[\zeta_8]$, Galois conjugate exponential blowup in $\mathbb{Z}[\sqrt{2}]$, and operator-level NTT non-invertibility mod $2^m$ vs. principal ideal $(2^q)$ rank-0 collapse mod odd $p$.
  - `SATG/ModularRank.lean` (11 theorems): Explicit-constant 2D and 3D rate-reduction criteria, strict bit expansion above `kMax`, zero-carry header overhead loss, coordinate/symbol bit lower bounds, and constructive 2D/3D finite pigeonhole lossless incompressibility.
  - `SATG/PeriodicMD.lean` (8 theorems): General-modulus ($M \ge 1$) principal MIC difference `wrapDiff`, sub-Nyquist causal 1D Lagrangian worldline unwrapping & exact diffusion displacement, sharp half-box Nyquist aliasing No-Go, `TorusZeroCarry` single-atom and pairwise covalent bond MIC vector bounds, non-unwrapped mid-box phantom clash ($H \ge 3$), and 3D trajectory rank-0 collapse when $2 \in R^\times$.
  - `SATG/WavefieldCGH.lean` (8 theorems): Signed unit-root phasor homomorphism `zpowUnit_add`, calibrated $2\pi$-SLM zero-carry phasor exactness, `[0, M-1]` clamping circular boundary bias vs. zero-carry modulo, dispersive SLM ($\zeta^M \neq 1$) wrap-flip phasor fault & sparse carry cure (`Cyclo8` half-wave witness), non-unwrapped midpoint coherent destructive nulling in `Cyclo8`, far-field `dft1D` linearity & zero-carry spectrum invariance, quadratic Fresnel-chirp constant 2nd difference $2\kappa$ vs. Nyquist slope aliasing, and binary $\pi$-phase Dammann grating ramp aliasing.
  - `SATG/FinalAudit.lean`: Kernel-level `#print axioms` verification across all 52 main theorems.
- `rust/`: Memory-safe (`#![forbid(unsafe_code)]`) single-threaded native **Rust (`edition = "2021"`)** Track 1, Track 2, and Track 3 codecs and fair benchmark suites (**16/16** `--release` test suites passing; **19/19** destructive Rust mutants killed).
  - `src/lib.rs`: Unified crate root exporting Track 1 (`Image2D`, `Tensor3D`, `encode`, `decode`, `encode_3d`, `decode_3d`), Track 2 (`md_trajectory`, `md_baselines`), and Track 3 (`cgh_wavefield`, `cgh_baselines`), resource caps, `compute_bpp`, and `compute_psnr`.
  - `src/decompose.rs`, `src/spectral.rs`, `src/bitstream.rs`, `src/baselines.rs`: Track 1 blind 3D DCT-Poisson unwrapper, 3D-DCT / Tucker HOSVD spectral layers, 44-byte `.satg` v2 container, and six round-trip imaging/volume baselines.
  - `src/md_trajectory.rs` & `src/md_baselines.rs`: Track 2 PBC-MD trajectory codec (60-byte `.sgmd` v1 container, `WorldlineDct1D`, MGS-synchronized `CoupledSvdDct`, `TorusZeroCarry` / `FundamentalDomainCarry`, isolated `decode_md(&[u8])`) and closed-loop TNG/XTC baselines.
  - `src/cgh_wavefield.rs` & `src/cgh_baselines.rs`: Track 3 phase-only CGH codec (52-byte `.sgcg` v1 container, general-modulus zero-mean-sheet `blind_unwrap_cgh_3d`, MGS-synchronized `Tucker3D` / `Dct3D`, `PhasorZeroCarry` / `CalibratedStrokeCarry` / `NoUnwrapRaw`, isolated `decode_cgh(&[u8])`, exact 2D-FFT ASM propagator `propagate_asm_2d`) and four round-trip CGH baselines (`CartesianReIm-BDCT3D`, `WrappedPhase-BDCT3D`, `CircularMicDPCM-3D`, `FramePngLuma`).
  - `tests/security_and_roundtrip.rs` (7 tests), `tests/md_security_and_roundtrip.rs` (3 tests), & `tests/cgh_security_and_roundtrip.rs` (6 tests): Round-trip accuracy, negative-sheet Euclidean division invariants, decompression-bomb / forged-SVD-or-Tucker-header / struct-literal validation defenses, CRC32 corruption detection, and 3,500+ deterministic randomized fuzz cases across all decoders.
  - `src/bin/evaluate.rs`, `src/bin/evaluate_md.rs`, & `src/bin/evaluate_cgh.rs`: Reproducible single-threaded `--release` benchmarks for Track 1 (8 tables), Track 2 (5 MD datasets, 29 operating points), and Track 3 (5 CGH datasets, 30 operating points).
- `paper/`: Self-contained companion English technical manuscripts and compiled PDFs:
  - **Paper I (Track 1, Zenodo DOI `10.5281/zenodo.25632951`)**: `paper/satg_track1_paper.tex` and `paper/satg_track1_paper.pdf` (*3D Space-Time Modular Phase Streams*).
  - **Paper II (Track 2, Zenodo DOI `10.5281/zenodo.25633279`)**: `paper/satg_track2_md_paper.tex` and `paper/satg_track2_md_paper.pdf` (*Periodic-Boundary Molecular Dynamics Trajectories*).
  - **Paper III (Track 3, Zenodo DOI `10.5281/zenodo.25633281`)**: `paper/satg_track3_cgh_paper.tex` and `paper/satg_track3_cgh_paper.pdf` (*3D Wavefields and Phase-Only Computer-Generated Holograms*).

## Quickstart: Verification & Benchmarks

### 1. Verify All 52 Lean 4 Theorems

Requires Lean `v4.37.1` (managed automatically via `elan` and `formal/lean-toolchain`):

```bash
cd formal
lake build
lake env lean SATG/FinalAudit.lean
```

Expected output: `Build completed successfully (17 jobs)` with all 52 `#print axioms` checks depending exclusively on Lean's standard foundational axioms (`[propext, Classical.choice, Quot.sound]` or `[propext]`; zero `sorryAx`).

### 2. Run All 16 Rust Security, Fuzz & Round-Trip Tests (`--release`)

Requires Rust (`rustc >= 1.80`, verified on `rustc 1.101.0`):

```bash
cd rust
cargo test --release
```

### 3. Reproduce Single-Threaded `--release` Benchmarks (Tracks 1, 2 & 3)

```bash
cd rust
cargo run --release --bin evaluate
cargo run --release --bin evaluate_md
cargo run --release --bin evaluate_cgh
```

## Summary of Lean 4 Formal Verification (`formal/SATG/`, 52 Audited Theorems)

| Module | Audited Theorems | Core Mechanized Results |
| :--- | :---: | :--- |
| `SATG/Basic.lean` | 8 | `2` non-invertible in $\mathbb{Z}$; 2D/3D rank-0 collapse when $2 \in R^\times$ (`𝔽_3` witness); strict & canonical half-open jump-residual uniqueness; $b+q \le 0$ scale collapse vs. $b+q \ge 1$ non-collapse |
| `SATG/QuotientCarry.lean` | 7 | Ternary carry bound $\delta_k \in \{-1,0,+1\}$; interior vanishing; exact carry cancellation; carry-mismatch $M\delta$ penalty; $[0,M-1]$ clamping non-amplification; lower & upper naive modulo wrap-flip spikes |
| `SATG/BitReversalDFT.lean` | 10 | `bitRev n (2^k) = 2^(n-1-k)`; phase annihilation ($l \ge k+1$) vs. odd-multiplier failure ($l = k$); 8-point `dft1D` jump escape from $\mathbb{Z}[i]$ and $2^{-b}\mathbb{Z}[i]$; $\mathbb{Z}[\sqrt{2}]$ conjugate blowup $\ge 2^m$; NTT non-invertibility mod $2^m$ & ideal/3D-rank collapse mod odd $p$ |
| `SATG/ModularRank.lean` | 11 | 2D & 3D rate-reduction `iff` thresholds; strict expansion above `kMax`; zero-carry header overhead loss; 3D voxel-addressing & ternary/sign bit lower bounds; general, 2D & 3D pigeonhole lossless incompressibility |
| `SATG/PeriodicMD.lean` | 8 | `wrapDiff` periodicity & sub-Nyquist identity ($M \ge 1$); causal 1D worldline unwrapping & exact diffusion displacement; half-box Nyquist aliasing No-Go; `TorusZeroCarry` MIC positional & pairwise bond vector bounds; mid-box phantom clash ($H \ge 3$); 3D trajectory rank-0 collapse when $2 \in R^\times$ |
| `SATG/WavefieldCGH.lean` | 8 | Signed unit-root `zpowUnit_add`; calibrated $2\pi$-SLM zero-carry phasor exactness; `[0,M-1]` clamping circular bias vs. zero-carry modulo; dispersive SLM ($\zeta^M \neq 1$) wrap-flip fault & sparse carry cure (`Cyclo8`); non-unwrapped midpoint destructive nulling (`Cyclo8`); `dft1D` linearity & zero-carry far-field invariance; Fresnel chirp $2\kappa$ curvature vs. Nyquist slope limit; binary $\pi$-grating ramp aliasing |

## Binary Wire Containers (`.satg` v2, `.sgmd` v1 & `.sgcg` v1)

Every serialized byte—including fixed headers, physical box or SLM metadata, compressed spectral payload `Z`, and compressed sparse carry payload `G`—is counted in `bpp` (Tracks 1 & 3) and `bpc` (Track 2).

- **Track 1 `.satg` v2 Header (44 Bytes)**: `magic = "SATG"` (`0..4`), `version = 0x02` (`4`), `flags` (`5`), `bit_depth` (`6`), `jump_exp_q` (`7`), `[frames, height, width]` (`8..20`), `[p0, p1, p2]` (`20..26`), `reserved = 0` (`26..28`), `quant_step` (`28..32`), `[z_len, g_len]` (`32..40`), `crc32` (`40..44`).
- **Track 2 `.sgmd` v1 Header (60 Bytes)**: `magic = "SGMD"` (`0..4`), `version = 0x01` (`4`), `flags` (`5`), `reserved = 0` (`6..8`), `[n_atoms, frames]` (`8..16`), `grid_moduli: [i32; 3]` (`16..28`), `box_lengths_angstrom: [f32; 3]` (`28..40`), `[p0, p1]` (`40..44`), `quant_step` (`44..48`), `[z_len, g_len]` (`48..56`), `crc32` (`56..60`).
- **Track 3 `.sgcg` v1 Header (52 Bytes)**:

| Byte Offset | Type | Field | Validation & Semantics |
| :--- | :--- | :--- | :--- |
| `0..4` | `[u8; 4]` | `magic` | Exact ASCII `"SGCG"` (`"CREI"`/`"CWBD"`/`"CDPC"`: 40B; `"CPNG"`: 32B in baselines) |
| `4` | `u8` | `version` | Wire version `0x01` |
| `5` | `u8` | `flags` | Bits `0..1`: carry mode (`0`: `PhasorZeroCarry`, `1`: `CalibratedStrokeCarry`, `2`: `NoUnwrapRaw`); Bit `2`: `FLAG_CGH_TUCKER`; Bit `3`: `FLAG_CGH_DCT_I16` (`is_tucker && dct_i16` rejected); Bits `4..7` must be `0` |
| `6..8` | `u16` LE | `reserved` | Must be `0` |
| `8..20` | `[u32; 3]` LE | `frames, height, width` | $T, H, W \in [1, 4096]$ with checked $T H W \le 16,777,216$ |
| `20..24` | `i32` LE | `modulus` | General integer SLM LUT period $M \in [2, 65,536]$ |
| `24..28` | `f32` LE | `slm_stroke_2pi_ratio` | Finite full-scale SLM $2\pi$-stroke ratio $\alpha \in (0.0, 10.0]$ |
| `28..34` | `[u16; 3]` LE | `p0, p1, p2` | `(kt, kh, kw)` for `Dct3D` or `(rt, rh, rw)` for `Tucker3D` (`MACs <= 134,217,728`) |
| `34..36` | `u16` LE | `reserved2` | Must be `0` |
| `36..40` | `f32` LE | `quant_step` | Finite IEEE-754 float in `(0.0, 1.0e7]` |
| `40..48` | `[u32; 2]` LE | `z_len, g_len` | `zstd`-compressed spectral & sparse carry byte lengths (`g_len == 0` required if carry mode $\neq 1$) |
| `48..52` | `u32` LE | `crc32` | IEEE CRC32 over header bytes `0..48` concatenated with `z_slice` and `g_slice` |

## Track 1 Benchmark Highlights: 3D Space-Time Modular Phase (`16 x 256 x 256`)

Measured single-threaded on Apple Silicon (`aarch64-apple-darwin`, `rustc 1.101.0 --release`, shared `zstd` level `3`, median of 3 timed runs after warm-up).

| Codec / Operating Point | 1A bpp | 1A PSNR (dB) | 1A Spikes (%) | 1B Dual Tot. bpp | 1-Freq RMSE (mm) | ML-CRT RMSE (mm) | ML-CRT Fly (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SATG-Dct3D (12x48x48, q=4)` | **0.0944** | **55.03** | **0.000** | **0.1995** | **2.66** | **2.65** | **0.000%** |
| `SATG-Dct3D (8x32x32, q=16)` | **0.0729** | **45.16** | **0.000** | **0.1578** | **8.28** | **8.26** | **0.000%** |
| `NaiveUnwrapMod (8x32x32, No G)` | 0.0358 | 24.35 | 0.369 | 0.0735 | 90.89 | 8.30 | 0.000% |
| `BlockDct3D (8x8x8, q=64)` | 4.0219 | 50.56 | 0.000 | 8.7260 | 4.45 | 3.03 | 0.000% |
| `BlockDct3D (8x8x8, q=1200)` | 0.9649 | 28.17 | 0.016 | 2.1000 | 58.54 | 515.94 | 9.189% |
| `DeltaZstd-3D (12b Lossless)` | 6.8563 | inf | 0.000 | 14.3375 | 0.00 | 0.07 | 0.000% |

- **Noisy Helical-Vortex 3D Phase (Dataset 2, 8-bit)** & **2D Interferogram (Dataset 3, `1 x 512 x 512`)**: `SATG-Dct3D (12x72x72, q=6)` achieves `34.05 dB` at `0.4981 bpp` (`+7.88 dB` over `FrameJpegLuma Q=15` at `0.4236 bpp`), while `SATG-2D` reaches `47.15 dB` at `0.0488 bpp` (`17.3x` lower bitrate than `FrameJpegLuma-2D Q=75`).
- **Track 1 Negative Controls (Datasets 4, 5, 6A, 6B)**: Existing codecs win honestly on non-modular `1/z` depth (`DeltaZstd-3D` `0.2269 bpp`, `inf dB`), smooth $K=0$ fields (`GlobalDct3D-ZeroJump` `2.10x` faster for identical `57.11 dB`), natural broadband textures (`FrameJpegLuma Q=18` `27.84 dB` at `0.5033 bpp` vs. SATG `27.35 dB` at `0.5072 bpp`), and 3D uniform white noise (lossless `> 8.0000 bpp`).

## Track 2 Benchmark Highlights: 3D Periodic-Boundary Molecular Dynamics (`512 x 3 x 128`)

| Dataset & Codec Operating Point | Bytes | bpc | RMSD (A) | MaxE (A) | Bond (A) | Disp (A) | Fund (dB) | Flip% | Enc / Dec (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MD-1** (`M=[4800,4800,5200]`, `48x48x52 A`): `SATG-MD CoupledSVD (Torus 0-Carry)` | 17,269 | **0.7027** | 0.0772 | 0.3800 | 0.0408 | 0.582 | 33.41 | 0.050 | 37.02 / 1.22 |
| **MD-1**: `SATG-MD CoupledSVD (FundCarry G)` | 17,559 | **0.7145** | 0.0772 | 0.3800 | 0.0407 | 0.582 | **61.34** | **0.000** | 37.88 / 1.52 |
| **MD-1**: `RawTemporalDCT-MD (No Unwrap!)` | 65,456 | 2.6634 | 5.1324 | 25.0700 | 5.2809 | 95.590 | 24.87 | 0.004 | 3.84 / 2.04 |
| **MD-1**: `TNG-MicVelDPCM (ord=2, q=14)` | 48,449 | 1.9714 | 0.0704 | **0.0700** | 0.0574 | **0.100** | 31.04 | 0.090 | 5.05 / 2.37 |
| **MD-1**: `XTC-SpatialDelta (q=14)` | 77,268 | 3.1440 | 0.0703 | 0.0700 | 0.0568 | 0.099 | 30.98 | 0.090 | **1.80 / 0.45** |
| **MD-2** (`M=[65536]^3`, `36x36x36 A`): `SATG-MD CoupledSVD (Torus 0-Carry)` | 17,405 | **0.7082** | 0.0465 | 0.2318 | 0.0202 | 0.416 | 33.08 | 0.049 | 38.67 / 1.07 |
| **MD-2**: `SATG-MD CoupledSVD (FundCarry G)` | 17,665 | **0.7188** | 0.0464 | 0.2318 | 0.0202 | 0.414 | **62.56** | **0.000** | 38.97 / 1.37 |
| **MD-2**: `TNG-MicVelDPCM (ord=2, q=200)` | 45,548 | 1.8534 | 0.0550 | **0.0549** | 0.0450 | **0.079** | 31.12 | 0.077 | 5.04 / 2.39 |

- **Track 2 Negative Controls (`MD-3`, `MD-4`, `MD-5`)**: `TNG-MicDelta1` wins on uncorrelated Brownian Markov liquid (`MD-3`, `2.7273 bpc` at `0.1401 A` vs. SATG `2.2244 bpc` at `0.2572 A`); `TNG-MicVelDPCM` (`7.6456 bpc`, `0.0406 A`) and `XTC-SpatialDelta` (`7.6514 bpc`, `1.13/0.28 ms`) win on Nyquist-aliased fast dimers (`MD-4`, SATG `8.8157 A`); and `RawTemporalDCT-MD` is `1.20x` faster for byte-identical `20,986 B` (`0.0373 A`) on non-periodic open clusters (`MD-5`, $K = 0$).

## Track 3 Benchmark Highlights: 3D Wavefields & Phase-Only CGH (`16 x 128 x 128`, 2D-FFT ASM)

### Winning Smooth-Wavefront Regimes (`CGH-1` Calibrated $2\pi$ Fresnel & `CGH-2` Dispersive Non-Dyadic LUT)

| Dataset & Codec Operating Point | Bytes | bpp | Phsr (dB) | IntZ (dB) | Strehl | Arr (dB) | Flip% | Enc / Dec (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CGH-1** (`M=4096`, $\alpha=1.0000$, `532 nm`): `SATG-CGH Tucker3D (Phasor 0-Carry)` | 5,342 | **0.1630** | 48.20 | 67.36 | 0.99998 | 32.82 | 0.052 | 89.35 / 1.38 |
| **CGH-1**: `SATG-CGH Tucker3D (StrokeCarry G)` | 5,717 | 0.1745 | 48.21 | 67.36 | 0.99998 | **64.17** | **0.000** | 90.37 / 1.79 |
| **CGH-1**: `SATG-CGH Dct3D-Full (Phasor 0-G)` | 2,308 | **0.0704** | **51.75** | **71.20** | **0.99999** | 34.60 | 0.035 | 31.36 / 7.34 |
| **CGH-1**: `SATG-CGH RawNoUnwrap (Tucker3D!)` | 6,699 | 0.2044 | 0.14 | 20.22 | 0.27288 | 13.90 | 2.776 | 74.59 / 1.34 |
| **CGH-1**: `CartesianReIm-BDCT3D (q=220)` | 377,430 | 11.5182 | 48.87 | 68.70 | 0.99999 | 33.18 | 0.048 | 9.47 / 7.84 |
| **CGH-1**: `WrappedPhase-BDCT3D (q=48)` | 270,848 | 8.2656 | 33.54 | 53.40 | 0.99956 | 49.50 | 0.000 | 4.47 / 2.89 |
| **CGH-1**: `CircularMicDPCM-3D (q=16)` | 86,824 | 2.6497 | 42.98 | 62.85 | 0.99995 | 27.73 | 0.169 | **2.00 / 0.68** |
| **CGH-1**: `CircularMicDPCM-3D (q=1 Lossless)` | 306,342 | 9.3488 | inf | inf | 1.00000 | inf | 0.000 | 2.96 / 1.02 |
| **CGH-2** (`M=1000` LUT, $\alpha=532/633=0.8404$): `SATG-CGH Tucker3D (StrokeCarry G)` | 4,478 | **0.1367** | 47.87 | 66.35 | 0.99998 | **62.32** | **0.000** | 91.55 / 1.59 |
| **CGH-2**: `SATG-CGH Tucker3D (Phasor 0-G!)` | 4,140 | 0.1263 | 33.29 | 52.09 | 0.99953 | 33.14 | 0.048 | 91.53 / 1.19 |
| **CGH-2**: `SATG-CGH Dct3D-Full (StrokeCarry)` | 2,022 | **0.0617** | **50.07** | **68.71** | **0.99999** | **64.52** | **0.000** | 31.92 / 7.78 |
| **CGH-2**: `CartesianReIm-BDCT3D (q=120)` | 446,845 | 13.6366 | 39.43 | 58.31 | 0.99989 | 39.27 | 0.012 | 9.65 / 7.50 |
| **CGH-2**: `CircularMicDPCM-3D (q=4)` | 84,476 | 2.5780 | 29.33 | 48.23 | 0.99883 | 29.18 | 0.121 | **1.95 / 0.67** |

### Honest Track 3 Negative Controls (`CGH-3`, `CGH-4`, `CGH-5` — Where Baselines Dominate)

| Negative Control CGH Dataset | SATG-CGH Result | Winning Baseline Result | Physical / Information-Theoretic Cause |
| :--- | :--- | :--- | :--- |
| **CGH-3. Gerchberg--Saxton Speckle Kinoform (`8x128x128`, `M=256`)** | `2.4368--2.7261 bpp`, `IntZ = 16.55--18.13 dB`, `Strehl = 0.11558--0.29835` | `CartesianReIm-BDCT3D (q=420)`: **`64.51 dB`, `0.99994` Strehl**; `CircularMicDPCM (q=8)`: **`4.6237 bpp`, `0.99670` Strehl (`0.86/0.36 ms`)** | Random-diffuser GS phase retrieval generates non-conservative $2\pi$ topological phase vortices ($\nabla \times \nabla\phi \neq 0$) that violate curl-free Poisson unwrapping |
| **CGH-4. Sub-Nyquist Binary $\pi$-Phase Dammann Grating (`y in {0, 128}`)** | `Tucker3D`: `0.6814 bpp` (`10.74 dB` Arr); `Dct3D`: `Strehl = 0.60434` (`25.586%` flips) | `CircularMicDPCM-3D (q=1)`: **Lossless `0.0118 bpp` (`193 B`, `Strehl = 1.00000`)**; `FramePngLuma-8bit`: **Lossless `0.0938 bpp`** | Every $\pm M/2$ edge hits the half-period Nyquist discontinuity (`binary_pi_grating_unwrap_ramp_aliasing`), aliasing unwrapping into a runaway linear ramp |
| **CGH-5. Weak-Phase Adaptive-Optics Zernike Screen ($K = 0$, `M=4096`)** | `5,172 B` (`0.1578 bpp`), `IntZ = 54.45 dB`, `Strehl = 1.00000` (`85.30 ms`) | `SATG-CGH RawNoUnwrap`: **`5,172 B` (`0.1578 bpp`), `IntZ = 54.45 dB` (`68.67 ms`, `1.24x` faster)** | Zero $2\pi$ wraps inside `[1100, 2950]` yield `0.00 dB` quality gain and `0 B` size reduction while paying 3D DCT-Poisson unwrapping CPU cost |

## AI Assistance & Verification Disclosure

Google Gemini (Gemini 4 Carbon) was used as an AI research and engineering assistant across literature synthesis, mathematical formulation discussions, Lean 4 (`v4.37.1`) proof implementation, native Rust codec and deterministic benchmark implementation, independent adversarial code/claim auditing, and English manuscript drafting. All 52 theorems in `formal/` were mechanically checked by the Lean 4 kernel (`0 sorry`, relying exclusively on standard axioms `[propext, Classical.choice, Quot.sound]`), and all empirical metrics were obtained directly from executed single-threaded `rustc 1.101.0 --release` benchmark runs on local Apple Silicon hardware. The human author (**Isamu K. Onishi**) reviewed, audited, and takes full scholarly responsibility for all claims, proofs, code, benchmarks, and conclusions in this repository, and declares no competing financial interests or external funding.

## License

All Rust source code (`rust/`) and Lean 4 formalizations (`formal/`) are released under the [MIT License](LICENSE). Companion technical manuscripts (`paper/satg_track1_paper.pdf`, `paper/satg_track2_md_paper.pdf`, and `paper/satg_track3_cgh_paper.pdf`) are released under Creative Commons Attribution 4.0 International (CC BY 4.0).
