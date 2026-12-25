# Spectral Arithmetic Tensor Geometry (SATG)

Mechanized dual-metric algebraic boundaries in **Lean 4 (`v4.37.1`)** (**44 kernel-verified theorems**, `0 sorry`, zero custom axioms) and an oracle-free, memory-safe **native Rust codec suite (`satg_codec`)** spanning two complementary physical domains:

1. **Track 1 — Eulerian 3D Space-Time Modular Phase & iToF Video (`T x H x W`, `M = 2^q`)**: Fixed-grid indirect Time-of-Flight (iToF) raw phase video and 2D wrapped interferograms compressed via blind 3D Neumann DCT-Poisson unwrapping, separable 3D-DCT / 3-way Tucker spectral layers, zero-bit Euclidean quotient prediction (`div_euclid`), and sparse ternary boundary carries (`delta_k in {-1, 0, +1}`) in the 44-byte `.satg` v2 container (`paper/satg_track1_paper.tex` / `paper/satg_track1_paper.pdf`).
2. **Track 2 — Lagrangian 3D Periodic-Boundary Molecular Dynamics Trajectories (`N_atoms x 3 x T`, General Integer `M_d >= 2`)**: Particle coordinates evolving inside orthorhombic periodic simulation boxes (`[Lx, Ly, Lz]`, covering both non-dyadic `.xtc`-style fixed-tick grids such as `M = [4800, 4800, 5200]` and 16-bit fractional grids `M = [65536]^3`), compressed via causal 1D worldline unwrapping, `WorldlineDct1D` or frame-0 anchored `CoupledSvdDct`, and the **Quotient-Torus Zero-Carry (`TorusZeroCarry`, 0 carry bits) vs. Fundamental-Domain Carry (`FundamentalDomainCarry`)** dichotomy in the 60-byte `.sgmd` v1 container (`paper/satg_track2_md_paper.tex` / `paper/satg_track2_md_paper.pdf`).

## Theoretical Scope & Honesty Note

Original **Arithmetic Tensor Geometry (ATG)** (OpenAI, Nov--Dec 2026) is an asymptotic circuit-complexity framework proving bilinear and trilinear wire-cost lower bounds when approximations simultaneously tolerate a small Euclidean residual ($2^{-b}\mathbb{Z}$) and an arbitrary discarded modular jump ($2^q\mathbb{Z}$). ATG does **not** provide a universal finite-dimensional data compressor, nor can physical sensors or trajectory archives discard modular jumps arbitrarily without corrupting downstream reconstructions.

**SATG** bridges this gap constructively for periodic quotient signals while formally proving and empirically benchmarking its exact **No-Go boundaries and baseline trade-offs**:

$$U = Y + M \cdot K, \qquad \hat{U} = \mathcal{S}_{\Delta}(U), \qquad \hat{K}_{\text{pred}} = \left\lfloor \frac{\hat{U}}{M} \right\rfloor_{\text{euclid}}, \qquad \delta_K = K - \hat{K}_{\text{pred}} \in \{-1, 0, +1\}$$

- **Geometric Duality Between Track 1 and Track 2**:
  - In **Track 1** (single-channel Eulerian phase sensors living on $[0, 2^q)$), omitting the sparse boundary-carry stream $G$ (`NaiveUnwrapMod`) injects $\pm 2^q$ wrap-flip spikes that degrade single-frequency iToF depth RMSE by **10.98x** (`90.89 mm` vs. `8.28 mm`), whereas continuous-circle dual-frequency Vernier/ML-CRT decoding topologically absorbs exact $\pm M$ sheet flips.
  - In **Track 2** (Lagrangian PBC-MD trajectories whose physical interactions live on the flat 3-torus $\prod_d (\mathbb{R}/L_d\mathbb{Z})$ under the Minimum-Image Convention), **zero carry bits (`TorusZeroCarry`)** are mathematically proven (`torus_zero_carry_error_exact`, `mic_pairwise_zero_carry_error_bound`) and empirically verified to preserve single-atom MIC positions and cross-boundary covalent bond vectors identically, while adding `FundamentalDomainCarry` (`+0.0106--0.0118 bpc`) eliminates $[0, L_d)$ box-boundary flips (`+27.93--29.48 dB` fundamental-domain PSNR) for non-MIC array consumers.
- **Where SATG Wins vs. Where Existing Codecs Win (Single-Threaded Rust `--release`)**:
  - **Track 1 Wins**: On clean 12-bit 3D iToF raw phase video (`16 x 256 x 256`), `SATG-Dct3D` reaches **55.03 dB at 0.0944 bpp** (`42.6x` fewer bits and `+4.47 dB` higher PSNR than `8x8x8` 3D Block-DCT) and **2.65 mm** dual-frequency depth RMSE (`0.000%` flying pixels at `0.1995 total bpp`, vs. `9.189%--11.210%` flying pixels for low-rate 3D Block-DCT at `2.1000 bpp`).
  - **Track 2 Wins**: On solvated macromolecular chains crossing a non-dyadic PBC box (`MD-1`, `M = [4800, 4800, 5200]`) and 16-bit fractional phonon crystals (`MD-2`, `M = [65536]^3`), `SATG-MD CoupledSVD` achieves **0.7027--0.7082 bpc** (`0.0772 A` / `0.0465 A` MIC RMSD), reducing bitrate by **2.62x--2.81x** vs. TNG-style closed-loop MIC velocity DPCM and **4.09x--4.47x** vs. XTC-style spatial deltas (while eliminating the `25.07 A` / `17.38 A` mid-box phantom clashes of non-unwrapped temporal DCT).
  - **Honest Baseline Wins & Negative Controls**:
    - *Track 1*: Non-modular `1/z` game Z-buffers (`DeltaZstd-3D` lossless `inf dB` at `0.2269 bpp` beats SATG `28.61 dB`), smooth $K = 0$ volumes (`0.00 dB` gain at `2.10x` encode CPU), multiscale broadband textures (`FrameJpegLuma` & `BlockDct3D` win at matched bitrates), and 3D i.i.d. uniform white noise (all lossless codecs exceed `8.0000 bpp` by pigeonhole incompressibility).
    - *Track 2*: Even on winning collective datasets (`MD-1`, `MD-2`), closed-loop `TNG-MicVelDPCM` guarantees **4.22x--5.43x tighter single-axis $L_\infty$ max error (`MaxE`)**, **5.27x--5.82x lower endpoint diffusion displacement RMSE (`Disp`)**, and **7.3x--7.7x faster encoding** than `CoupledSvdDct`; furthermore, `TNG-MicDelta1` strictly dominates on uncorrelated 1st-order Markov Brownian solvent (`MD-3`), both `TNG-MicVelDPCM` and `XTC-SpatialDelta` defeat temporal unwrapping on coarse-stride Nyquist-aliased fast dimers (`MD-4`, $|\Delta u| \ge L_d/2$), and open-boundary clusters (`MD-5`, $K = 0$) yield `0.0000 A` gain at `1.20x` unwrap CPU cost.

## Repository Structure

- `formal/`: Self-contained **Lean 4 (`v4.37.1`)** formalization (**44 kernel-verified theorems**, zero `sorry`, zero custom `axiom`, `autoImplicit = false`, zero external network dependencies; **19/19** destructive Lean mutants rejected).
  - `SATG/Basic.lean` (8 theorems): Commutative ring model, 2D (`FactorRankLe`) and 3D (`Tensor3RankLe`) outer-product ranks, ring-level domain collapse when $2$ is invertible, half-open jump-residual uniqueness, and the $b + q \le 0$ vs. $b + q \ge 1$ scale-collapse dichotomy.
  - `SATG/QuotientCarry.lean` (7 theorems): Euclidean quotient prediction, ternary carry bound $\delta_k \in \{-1, 0, +1\}$, interior vanishing, exact carry cancellation, carry-mismatch $M \cdot \delta$ jump penalty, $[0, M-1]$ clamping non-amplification, and lower/upper naive modulo wrap-flip spikes.
  - `SATG/BitReversalDFT.lean` (10 theorems): Radix-2 `bitRev` multiscale phase annihilation ($l \ge k + 1$) vs. odd-multiplier boundary failure ($l = k$), length-8 `dft1D` escape from $\mathbb{Z}[i]$ and $2^{-b}\mathbb{Z}[i]$ in $\mathbb{Z}[\zeta_8]$, Galois conjugate exponential blowup in $\mathbb{Z}[\sqrt{2}]$, and operator-level NTT non-invertibility mod $2^m$ vs. principal ideal $(2^q)$ rank-0 collapse mod odd $p$.
  - `SATG/ModularRank.lean` (11 theorems): Explicit-constant 2D and 3D rate-reduction criteria, strict bit expansion above `kMax`, zero-carry header overhead loss, coordinate/symbol bit lower bounds, and constructive 2D/3D finite pigeonhole lossless incompressibility.
  - `SATG/PeriodicMD.lean` (8 theorems): General-modulus ($M \ge 1$) principal MIC difference `wrapDiff`, sub-Nyquist causal 1D Lagrangian worldline unwrapping & exact diffusion displacement, sharp half-box Nyquist aliasing No-Go, `TorusZeroCarry` single-atom and pairwise covalent bond MIC vector bounds, non-unwrapped mid-box phantom clash ($H \ge 3$), and 3D trajectory rank-0 collapse when $2 \in R^\times$.
  - `SATG/FinalAudit.lean`: Kernel-level `#print axioms` verification across all 44 main theorems.
- `rust/`: Memory-safe (`#![forbid(unsafe_code)]`) single-threaded native **Rust (`edition = "2021"`)** Track 1 & Track 2 codecs and fair benchmark suites (**10/10** `--release` test suites passing; **13/13** destructive Rust mutants killed).
  - `src/lib.rs`: Unified crate root exporting Track 1 (`Image2D`, `Tensor3D`, `encode`, `decode`, `encode_3d`, `decode_3d`) and Track 2 (`md_trajectory`, `md_baselines`), resource caps, `compute_bpp`, and `compute_psnr`.
  - `src/decompose.rs`, `src/spectral.rs`, `src/bitstream.rs`, `src/baselines.rs`: Track 1 blind 3D DCT-Poisson unwrapper, 3D-DCT / Tucker HOSVD spectral layers, 44-byte `.satg` v2 container, and six round-trip imaging/volume baselines.
  - `src/md_trajectory.rs`: Track 2 PBC-MD trajectory codec (`MdTrajectory`, `unwrap_worldlines_1d`, `WorldlineDct1D`, frame-0 anchored `CoupledSvdDct` with modified Gram-Schmidt synchronization, `TorusZeroCarry` / `FundamentalDomainCarry` / `NoUnwrapRaw`, 60-byte `.sgmd` v1 container, pre-decompression `validate_md_svd_complexity`, and isolated `decode_md(&[u8])`).
  - `src/md_baselines.rs`: Two closed-loop single-threaded MD baselines (`MicVelocityDpcmZstd` TNG-style order-1/2 minimum-image velocity predictor and `XtcSpatialDeltaZstd` GROMACS-style intra-frame spatial triplet chain delta), lossless at `q_step = 1` and decoding strictly from `&[u8]`.
  - `tests/security_and_roundtrip.rs` (7 tests) & `tests/md_security_and_roundtrip.rs` (3 tests): Round-trip accuracy, negative-sheet Euclidean division invariants, decompression-bomb / forged-SVD-header / struct-literal validation defenses, CRC32 corruption detection, and 2,300+ randomized fuzz cases.
  - `src/bin/evaluate.rs` & `src/bin/evaluate_md.rs`: Reproducible single-threaded `--release` benchmarks for Track 1 (8 tables) and Track 2 (5 MD datasets, 29 operating points).
- `paper/`: Self-contained companion English technical manuscripts and compiled PDFs:
  - **Paper I (Track 1)**: `paper/satg_track1_paper.tex` and `paper/satg_track1_paper.pdf` (*3D Space-Time Modular Phase Streams*).
  - **Paper II (Track 2)**: `paper/satg_track2_md_paper.tex` and `paper/satg_track2_md_paper.pdf` (*Periodic-Boundary Molecular Dynamics Trajectories*).

## Quickstart: Verification & Benchmarks

### 1. Verify All 44 Lean 4 Theorems

Requires Lean `v4.37.1` (managed automatically via `elan` and `formal/lean-toolchain`):

```bash
cd formal
lake build
lake env lean SATG/FinalAudit.lean
```

Expected output: `Build completed successfully (17 jobs)` with all 44 `#print axioms` checks depending exclusively on Lean's standard foundational axioms (`[propext, Classical.choice, Quot.sound]` or `[propext]`; zero `sorryAx`).

### 2. Run All 10 Rust Security, Fuzz & Round-Trip Tests (`--release`)

Requires Rust (`rustc >= 1.80`, verified on `rustc 1.101.0`):

```bash
cd rust
cargo test --release
```

### 3. Reproduce Single-Threaded `--release` Benchmarks (Track 1 & Track 2)

```bash
cd rust
cargo run --release --bin evaluate
cargo run --release --bin evaluate_md
```

## Summary of Lean 4 Formal Verification (`formal/SATG/`, 44 Audited Theorems)

| Module | Audited Theorems | Core Mechanized Results |
| :--- | :---: | :--- |
| `SATG/Basic.lean` | 8 | `2` non-invertible in $\mathbb{Z}$; 2D/3D rank-0 collapse when $2 \in R^\times$ (`𝔽_3` witness); strict & canonical half-open jump-residual uniqueness; $b+q \le 0$ scale collapse vs. $b+q \ge 1$ non-collapse |
| `SATG/QuotientCarry.lean` | 7 | Ternary carry bound $\delta_k \in \{-1,0,+1\}$; interior vanishing; exact carry cancellation; carry-mismatch $M\delta$ penalty; $[0,M-1]$ clamping non-amplification; lower & upper naive modulo wrap-flip spikes |
| `SATG/BitReversalDFT.lean` | 10 | `bitRev n (2^k) = 2^(n-1-k)`; phase annihilation ($l \ge k+1$) vs. odd-multiplier failure ($l = k$); 8-point `dft1D` jump escape from $\mathbb{Z}[i]$ and $2^{-b}\mathbb{Z}[i]$; $\mathbb{Z}[\sqrt{2}]$ conjugate blowup $\ge 2^m$; NTT non-invertibility mod $2^m$ & ideal/3D-rank collapse mod odd $p$ |
| `SATG/ModularRank.lean` | 11 | 2D & 3D rate-reduction `iff` thresholds; strict expansion above `kMax`; zero-carry header overhead loss; 3D voxel-addressing & ternary/sign bit lower bounds; general, 2D & 3D pigeonhole lossless incompressibility |
| `SATG/PeriodicMD.lean` | 8 | `wrapDiff` periodicity & sub-Nyquist identity ($M \ge 1$); causal 1D worldline unwrapping & exact diffusion displacement; half-box Nyquist aliasing No-Go; `TorusZeroCarry` MIC positional & pairwise bond vector bounds; mid-box phantom clash ($H \ge 3$); 3D trajectory rank-0 collapse when $2 \in R^\times$ |

## Binary Wire Containers (`.satg` v2 & `.sgmd` v1)

Every serialized byte—including fixed headers, box metadata, compressed spectral payload `Z`, and compressed sparse carry payload `G`—is counted in `bpp` (Track 1) and `bpc` (Track 2).

- **Track 1 `.satg` v2 Header (44 Bytes)**: `magic = "SATG"` (`0..4`), `version = 0x02` (`4`), `flags` (`5`), `bit_depth` (`6`), `jump_exp_q` (`7`), `[frames, height, width]` (`8..20`), `[p0, p1, p2]` (`20..26`), `reserved = 0` (`26..28`), `quant_step` (`28..32`), `[z_len, g_len]` (`32..40`), `crc32` (`40..44`).
- **Track 2 `.sgmd` v1 Header (60 Bytes)**:

| Byte Offset | Type | Field | Validation & Semantics |
| :--- | :--- | :--- | :--- |
| `0..4` | `[u8; 4]` | `magic` | Exact ASCII `"SGMD"` (`"MDVP"` / `"MDXT"` in 52-byte baseline headers) |
| `4` | `u8` | `version` | Wire version `0x01` |
| `5` | `u8` | `flags` | Bits `0..1`: carry mode (`0`: `TorusZeroCarry`, `1`: `FundamentalDomainCarry`, `2`: `NoUnwrapRaw`); Bit `2`: `FLAG_MD_COUPLED_SVD`; Bits `3..7` must be `0` |
| `6..8` | `u16` LE | `reserved` | Must be `0` |
| `8..16` | `[u32; 2]` LE | `n_atoms, frames` | $N_{\text{atoms}} \in [1, 262144]$, $T \in [1, 4096]$ with checked $3 N_{\text{atoms}} T \le 16,777,216$ |
| `16..28` | `[i32; 3]` LE | `grid_moduli` | Per-axis integer box moduli $[M_x, M_y, M_z]$, each in $[2, 16,777,216]$ |
| `28..40` | `[f32; 3]` LE | `box_lengths_angstrom` | Finite orthorhombic box lengths $[L_x, L_y, L_z]$ in $(0.0, 1.0\text{e}6]\text{ \AA}$ |
| `40..44` | `[u16; 2]` LE | `p0, p1` | `(kt, 0)` for `WorldlineDct1D` or `(r_spatial, kt)` for `CoupledSvdDct` ($3 N_{\text{atoms}} T r_{\text{spatial}} \le 134,217,728$) |
| `44..48` | `f32` LE | `quant_step` | Finite IEEE-754 float in `(0.0, 1.0e7]` |
| `48..56` | `[u32; 2]` LE | `z_len, g_len` | `zstd`-compressed spectral & sparse carry byte lengths (`g_len == 0` required if carry mode $\neq 1$) |
| `56..60` | `u32` LE | `crc32` | IEEE CRC32 over header bytes `0..56` concatenated with `z_slice` and `g_slice` |

## Track 1 Benchmark Highlights: 3D Space-Time Modular Phase (`16 x 256 x 256`)

Measured single-threaded on Apple Silicon (`aarch64-apple-darwin`, `rustc 1.101.0 --release`, shared `zstd` level `3`, median of 3 timed runs after warm-up).

### Winning Regimes 1A & 1B: 12-bit iToF Raw Phase Video ($M = 4096$) & Dual-Frequency (`100 + 120 MHz`) Depth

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

### Winning Collective PBC Regimes (`MD-1` Non-Dyadic Chains & `MD-2` 16-Bit Phonon Crystal)

| Dataset & Codec Operating Point | Bytes | bpc | RMSD (A) | MaxE (A) | Bond (A) | Disp (A) | Fund (dB) | Flip% | Enc / Dec (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MD-1** (`M=[4800,4800,5200]`, `48x48x52 A`): `SATG-MD CoupledSVD (Torus 0-Carry)` | 17,269 | **0.7027** | 0.0772 | 0.3800 | 0.0408 | 0.582 | 33.41 | 0.050 | 37.02 / 1.22 |
| **MD-1**: `SATG-MD CoupledSVD (FundCarry G)` | 17,559 | **0.7145** | 0.0772 | 0.3800 | 0.0407 | 0.582 | **61.34** | **0.000** | 37.88 / 1.52 |
| **MD-1**: `SATG-MD WorldlineDCT (Torus 0-G)` | 28,630 | 1.1650 | 0.0855 | 0.4000 | 0.0355 | 0.743 | 32.68 | 0.060 | 3.97 / 1.95 |
| **MD-1**: `RawTemporalDCT-MD (No Unwrap!)` | 65,456 | 2.6634 | 5.1324 | 25.0700 | 5.2809 | 95.590 | 24.87 | 0.004 | 3.84 / 2.04 |
| **MD-1**: `TNG-MicVelDPCM (ord=2, q=14)` | 48,449 | 1.9714 | 0.0704 | **0.0700** | 0.0574 | **0.100** | 31.04 | 0.090 | 5.05 / 2.37 |
| **MD-1**: `XTC-SpatialDelta (q=14)` | 77,268 | 3.1440 | 0.0703 | 0.0700 | 0.0568 | 0.099 | 30.98 | 0.090 | **1.80 / 0.45** |
| **MD-2** (`M=[65536]^3`, `36x36x36 A`): `SATG-MD CoupledSVD (Torus 0-Carry)` | 17,405 | **0.7082** | 0.0465 | 0.2318 | 0.0202 | 0.416 | 33.08 | 0.049 | 38.67 / 1.07 |
| **MD-2**: `SATG-MD CoupledSVD (FundCarry G)` | 17,665 | **0.7188** | 0.0464 | 0.2318 | 0.0202 | 0.414 | **62.56** | **0.000** | 38.97 / 1.37 |
| **MD-2**: `TNG-MicVelDPCM (ord=2, q=200)` | 45,548 | 1.8534 | 0.0550 | **0.0549** | 0.0450 | **0.079** | 31.12 | 0.077 | 5.04 / 2.39 |
| **MD-2**: `XTC-SpatialDelta (q=200)` | 71,099 | 2.8930 | 0.0550 | 0.0549 | 0.0450 | 0.078 | 31.80 | 0.066 | **1.73 / 0.43** |

### Honest Track 2 Negative Controls (`MD-3`, `MD-4`, `MD-5` — Where `TNG` & `XTC` Dominate)

| Negative Control MD Dataset | SATG-MD Result | Winning Baseline Result | Physical / Information-Theoretic Cause |
| :--- | :--- | :--- | :--- |
| **MD-3. Uncorrelated Brownian Liquid (`M=[4800]^3`)** | `2.2244 bpc`, `0.2572 A` RMSD; `3.4248 bpc`, `0.1738 A` | `TNG-MicDelta1 (ord=1)`: **`2.7273 bpc`, `0.1401 A`**; **`3.6029 bpc`, `0.0704 A`** | Pure 1st-order Markov random walk has zero cross-atom modes; causal delta coding is rate-distortion optimal |
| **MD-4. Nyquist-Aliased Fast Dimers (`|\Delta u| >= L/2`)** | `4.9985 bpc`, `8.8157 A` RMSD (`8.335%` flips) | `TNG-MicVelDPCM (q=8)`: **`7.6456 bpc`, `0.0406 A`**; `XTC (q=8)`: **`7.6514 bpc`, `0.0406 A` (`1.13/0.28 ms`)** | Steps `> 20 A` in a `40 A` box trigger `worldline_unwrap_half_box_aliasing` (even lossless `q=1` wrapped dumps incur `Disp = 4003.694 A`) |
| **MD-5. Open-Boundary Cluster ($K = 0$, Zero PBC Crossings)** | `20,986 B` (`0.8539 bpc`), `0.0373 A` (`4.25 ms`) | `RawTemporalDCT-MD`: **`20,986 B` (`0.8539 bpc`), `0.0373 A` (`3.53 ms`)** | Zero periodic crossings produce `0.0000 A` accuracy gain while paying `1.20x` worldline-unwrapping CPU overhead |

## License

Code and Lean 4 formal proofs are released under the MIT License. See `paper/satg_track1_paper.pdf` (Track 1) and `paper/satg_track2_md_paper.pdf` (Track 2) for the complete technical manuscripts and literature references.
