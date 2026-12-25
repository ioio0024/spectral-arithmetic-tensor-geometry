# Spectral Arithmetic Tensor Geometry (SATG)

Mechanized dual-metric algebraic boundaries in **Lean 4 (`v4.37.1`)** and an oracle-free, memory-safe **native Rust 3D space-time modular phase codec (`satg_codec`)**.

## Theoretical Scope & Honesty Note

Original **Arithmetic Tensor Geometry (ATG)** (OpenAI, Nov--Dec 2026) is an asymptotic complexity framework proving bilinear and trilinear circuit wire-cost lower bounds when approximations simultaneously tolerate a small Euclidean residual ($2^{-b}\mathbb{Z}$) and an arbitrary discarded modular jump ($2^q\mathbb{Z}$). ATG does **not** provide a universal finite-dimensional data compressor, nor can finite sensors discard $2^q\mathbb{Z}$ jumps without corrupting reconstructed measurements.

**SATG** bridges this gap constructively for **modularly wrapped 3D space-time and 2D phase streams** $Y \in [0, 2^q) \cap \mathbb{Z}$ (such as indirect Time-of-Flight (iToF) raw phase video and phase interferograms) while formally proving and empirically benchmarking its exact **No-Go and loss boundaries**:

$$U = Y + 2^q K, \qquad \hat{U} = \mathcal{S}_{\Delta}(U), \qquad \hat{K}_{\text{pred}} = \left\lfloor \frac{\hat{U}}{2^q} \right\rfloor_{\text{euclid}}, \qquad \delta_K = K - \hat{K}_{\text{pred}} \in \{-1, 0, +1\}$$

1. **Blind Spatiotemporal Unwrapping (`blind_unwrap_3d`)**: Estimates integer wrap sheets $K \in \mathbb{Z}^{T \times H \times W}$ from the observed wrapped volume $Y$ alone (zero oracle access) via a $O(N \log N)$ 3D homogeneous-Neumann DCT-Poisson solver projected strictly onto the coset lattice $Y + 2^q\mathbb{Z}$.
2. **Global 3D Spectral Approximation (`Dct3D` / `Tucker3D`)**: Compresses the unwrapped smooth volume $U = Y + 2^q K$ using separable 3D orthonormal DCT-II truncation or 3-way Higher-Order SVD (Tucker) quantization, eliminating the $O(1/\omega)$ Gibbs energy leakage across $2^q$ wrap cliffs.
3. **Zero-Bit Euclidean Quotient Prediction & Sparse Ternary Boundary Carry**: Because the decoder already reconstructs $\hat{U} = U - L$, it predicts $\hat{K}_{\text{pred}} = \lfloor \hat{U} / 2^q \rfloor_{\text{euclid}}$ at **zero bit cost**. Whenever $|L_\infty| \le 2^q$, the residual carry $\delta_K = K - \hat{K}_{\text{pred}}$ is strictly ternary ($\{-1, 0, +1\}$) and vanishes identically outside a narrow $|L|$-band near $0$ and $2^q$, eliminating boundary wrap-flip spikes at minimal sparse-coding overhead.

**Where SATG Wins vs. Where Existing Codecs Win (Single-Threaded Rust `--release`):**
- **Wins decisively on wrapped 3D/2D phase streams**: On clean 12-bit 3D iToF raw phase video (`16 x 256 x 256`), `SATG-Dct3D` achieves **55.03 dB at 0.0944 bpp** (`0.000%` wrap spikes), using **42.6x fewer bits** at **+4.47 dB higher PSNR** than 3D `8x8x8` Block-DCT (`50.56 dB` at `4.0219 bpp`). On dual-frequency (`100 MHz + 120 MHz`) 3D depth reconstruction, SATG achieves **2.65 mm depth RMSE with 0.000% flying pixels at 0.1995 total bpp**, whereas low-rate 3D Block-DCT (`2.1000 total bpp`) suffers **9.189%--11.210% CRT flying pixels (477.68--515.94 mm RMSE)**.
- **Loses honestly outside modular phase regimes**: On non-modular `1/z` game perspective Z-buffers (`DeltaZstd-3D` achieves lossless `inf dB` at `0.2269 bpp` vs. SATG `28.61 dB` at `0.2342 bpp`), smooth unwrapped $K = 0$ volumes (`0.00 dB` gain over plain 3D-DCT at `2.10x` encode time), multiscale natural high-frequency textures (beaten by `FrameJpegLuma` and `BlockDct3D` at matched bitrates), and 3D i.i.d. uniform white noise (all lossless codecs exceed `8.0000 bpp` by pigeonhole incompressibility).

## Repository Structure

- `formal/`: Self-contained **Lean 4 (`v4.37.1`)** formalization (**36 kernel-verified theorems**, zero `sorry`, zero custom `axiom`, `autoImplicit = false`, zero external network dependencies).
  - `SATG/Basic.lean`: Commutative ring model, 2D (`FactorRankLe`) and 3D (`Tensor3RankLe`) outer-product ranks, ring-level domain collapse when $2$ is invertible, half-open jump-residual uniqueness, and the $b + q \le 0$ vs. $b + q \ge 1$ scale-collapse dichotomy.
  - `SATG/QuotientCarry.lean`: Euclidean quotient prediction, ternary carry bound $\delta_k \in \{-1, 0, +1\}$, interior vanishing, exact carry cancellation, carry-mismatch $M \cdot \delta$ jump penalty, $[0, M-1]$ clamping non-amplification, and lower/upper naive modulo wrap-flip spikes.
  - `SATG/BitReversalDFT.lean`: Radix-2 `bitRev` multiscale phase annihilation ($l \ge k + 1$) vs. odd-multiplier boundary failure ($l = k$), length-8 `dft1D` escape from $\mathbb{Z}[i]$ and $2^{-b}\mathbb{Z}[i]$ in $\mathbb{Z}[\zeta_8]$, Galois conjugate exponential blowup in $\mathbb{Z}[\sqrt{2}]$, and operator-level NTT non-invertibility mod $2^m$ vs. principal ideal $(2^q)$ rank-0 collapse mod odd $p$.
  - `SATG/ModularRank.lean`: Explicit-constant 2D and 3D rate-reduction criteria, strict bit expansion above `kMax`, zero-carry header overhead loss, coordinate/symbol bit lower bounds, and constructive 2D/3D finite pigeonhole lossless incompressibility.
  - `SATG/FinalAudit.lean`: Kernel-level `#print axioms` verification across all 36 main theorems.
- `rust/`: Memory-safe (`#![forbid(unsafe_code)]`) single-threaded native **Rust (`edition = "2021"`)** 3D/2D codec and fair benchmark suite.
  - `src/lib.rs`: Public data structures (`Image2D`, `Tensor3D`, `EncodeConfig`, `SpectralMode`, `JumpPolicy`), resource caps, isolated decoders `decode(&[u8]) -> Result<Image2D, DecodeError>` and `decode_3d(&[u8]) -> Result<Tensor3D, DecodeError>`, `compute_bpp`, and `compute_psnr`.
  - `src/decompose.rs`: Blind 3D homogeneous-Neumann DCT-Poisson unwrapper (`blind_unwrap_3d`) and Euclidean sparse boundary-carry extractor (`extract_sparse_carries`).
  - `src/spectral.rs`: $O(N \log N)$ separable 3D DCT-II/III via `rustfft`, Jacobi eigensolver + 3-way Tucker HOSVD, and pre-allocation complexity guard `validate_tucker_complexity`.
  - `src/bitstream.rs`: Self-contained 44-byte `.satg` v2 container, CRC32 integrity verification, `Read::take`-bounded `zstd` decompression, canonical varint decoding, and unified checked `i64` carry reconstruction.
  - `src/baselines.rs`: Six full round-trip single-threaded baselines (`NaiveUnwrapMod`, `PureTucker3D`, `BlockDct3D`, `FramePngLuma`, `FrameJpegLuma`, `DeltaZstd` / `DeltaFlate2`), all deserializing genuinely from `&[u8]`.
  - `tests/security_and_roundtrip.rs`: Seven test suites covering orthonormal DCT-3D invertibility, wrap-flip elimination, isolated 2D signature enforcement, baseline round-trips, adversarial decompression bombs / forged headers, Euclidean vs. truncating division boundaries, and 1,300 randomized fuzz cases.
  - `src/bin/evaluate.rs`: Reproducible single-threaded `--release` benchmark across 8 evaluation tables (winning modular phase datasets and honest negative controls).
- `paper/`: Self-contained English technical manuscript (`satg_track1_paper.tex`) and compiled PDF (`satg_track1_paper.pdf`).

## Quickstart: Verification & Benchmarks

### 1. Verify All 36 Lean 4 Theorems

Requires Lean `v4.37.1` (managed automatically via `elan` and `formal/lean-toolchain`):

```bash
cd formal
lake build
```

Expected output: `Build completed successfully (15 jobs)` with every `#print axioms` check in `SATG/FinalAudit.lean` depending exclusively on Lean's standard foundational axioms (`[propext, Classical.choice, Quot.sound]` or `[propext]`; zero `sorryAx`).

### 2. Run Rust Security, Fuzz & Round-Trip Tests (`--release`)

Requires Rust (`rustc >= 1.80`, verified on `rustc 1.101.0`):

```bash
cd rust
cargo test --release
```

### 3. Reproduce All Single-Threaded `--release` Benchmark Tables

```bash
cd rust
cargo run --release --bin evaluate
```

## Summary of Lean 4 Formal Verification (`formal/SATG/`)

| Module | Audited Theorems | Core Mechanized Results |
| :--- | :---: | :--- |
| `SATG/Basic.lean` | 8 | `2` non-invertible in $\mathbb{Z}$; 2D/3D rank-0 collapse when $2 \in R^\times$ (`𝔽_3` witness); strict & canonical half-open jump-residual uniqueness; $b+q \le 0$ scale collapse vs. $b+q \ge 1$ non-collapse |
| `SATG/QuotientCarry.lean` | 7 | Ternary carry bound $\delta_k \in \{-1,0,+1\}$; interior vanishing; exact carry cancellation; carry-mismatch $M\delta$ penalty; $[0,M-1]$ clamping non-amplification; lower & upper naive modulo wrap-flip spikes |
| `SATG/BitReversalDFT.lean` | 10 | `bitRev n (2^k) = 2^(n-1-k)`; phase annihilation ($l \ge k+1$) vs. odd-multiplier failure ($l = k$); 8-point `dft1D` jump escape from $\mathbb{Z}[i]$ and $2^{-b}\mathbb{Z}[i]$; $\mathbb{Z}[\sqrt{2}]$ conjugate blowup $\ge 2^m$; NTT non-invertibility mod $2^m$ & ideal/3D-rank collapse mod odd $p$ |
| `SATG/ModularRank.lean` | 11 | 2D & 3D rate-reduction `iff` thresholds; strict expansion above `kMax`; zero-carry header overhead loss; 3D voxel-addressing & ternary/sign bit lower bounds; general, 2D & 3D pigeonhole lossless incompressibility |

## `.satg` v2 Binary Container (44-Byte Fixed Header)

Every serialized byte—including the 44-byte header, compressed spectral payload `Z`, and compressed sparse carry payload `G`—is counted in `compute_bpp`.

| Byte Offset | Type | Field | Validation & Semantics |
| :--- | :--- | :--- | :--- |
| `0..4` | `[u8; 4]` | `magic` | Exact ASCII `"SATG"` |
| `4` | `u8` | `version` | Wire version `0x02` |
| `5` | `u8` | `flags` | Bit `0`: `FLAG_HAS_CARRY`; Bit `1`: `FLAG_MODE_TUCKER`; Bits `2..7` must be `0` |
| `6` | `u8` | `bit_depth` | Must be `8`, `12`, or `16` |
| `7` | `u8` | `jump_exp_q` | Modular exponent $q \in [1, \text{bit\_depth}]$ ($M = 2^q$) |
| `8..12` | `u32` LE | `frames` | $T \in [1, 4096]$ |
| `12..16` | `u32` LE | `height` | $H \in [1, 16384]$ |
| `16..20` | `u32` LE | `width` | $W \in [1, 16384]$ with checked $T \cdot H \cdot W \le 16,777,216$ |
| `20..26` | `[u16; 3]` LE | `p0, p1, p2` | `(kt, kh, kw)` for `Dct3D` or `(rt, rh, rw)` for `Tucker3D` |
| `26..28` | `u16` LE | `reserved` | Must be `0` |
| `28..32` | `f32` LE | `quant_step` | Finite IEEE-754 float in `(0.0, 1.0e7]` |
| `32..36` | `u32` LE | `z_len` | Byte length of `zstd`-compressed spectral payload |
| `36..40` | `u32` LE | `g_len` | Byte length of `zstd`-compressed sparse carry payload (`0` if `FLAG_HAS_CARRY == 0` or empty) |
| `40..44` | `u32` LE | `crc32` | IEEE CRC32 over header bytes `0..40` concatenated with `z_slice` and `g_slice` |

## Single-Threaded `--release` Benchmark Highlights (`16 x 256 x 256` = 1,048,576 Voxels)

Measured on Apple Silicon (`aarch64-apple-darwin`, `rustc 1.101.0`, `opt-level = 3, lto = "thin", codegen-units = 1`, shared `zstd` level `3`, median of 3 timed runs after warm-up).

### Winning Regime 1A: Clean 12-bit iToF 3D Raw Phase Video ($f_1 = 100\text{ MHz}, M = 4096$)

| Codec / Operating Point | Bytes | bpp | PSNR (dB) | Wrap Spikes (%) | Enc / Dec (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `SATG-Dct3D (12x48x48, q=4)` | 12,375 | **0.0944** | **55.03** | **0.000** | 132.09 / 31.43 |
| `SATG-Dct3D (8x32x32, q=16)` | 9,557 | **0.0729** | **45.16** | **0.000** | 133.37 / 31.72 |
| `SATG-Tucker3D (8x32x32, q=24)` | 30,969 | **0.2363** | **58.67** | **0.000** | 1195.87 / 15.47 |
| `NaiveUnwrapMod (8x32x32, No G)` | 4,688 | 0.0358 | 24.35 | 0.369 | 131.39 / 31.27 |
| `GlobalDct3D-ZeroJump (Raw Y)` | 15,998 | 0.1221 | 18.30 | 0.671 | 63.24 / 30.74 |
| `PureTucker3D (Raw Y, 8x32x32)` | 47,120 | 0.3595 | 18.56 | 0.687 | 1219.52 / 14.68 |
| `BlockDct3D (8x8x8, q=64)` | 527,164 | 4.0219 | 50.56 | 0.000 | 17.18 / 11.35 |
| `BlockDct3D (8x8x8, q=1200)` | 126,465 | 0.9649 | 28.17 | 0.016 | 13.70 / 10.85 |
| `FramePngLuma (16b Lossless)` | 671,450 | 5.1228 | inf | 0.000 | 71.97 / 6.14 |
| `DeltaZstd-3D (12b Lossless)` | 898,672 | 6.8563 | inf | 0.000 | 8.93 / 3.18 |

### Winning Regime 1B: Single- & Dual-Frequency (`100 MHz + 120 MHz`, Range `7.50 m`) 3D Depth RMSE

| Codec Pair ($f_1 + f_2$) | Total bpp | 1-Freq RMSE (mm) | Vernier RMSE (mm) | Vernier Fly (%) | ML-CRT RMSE (mm) | ML-CRT Fly (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `SATG-Dct3D (12x48x48, q=4)` | **0.1995** | **2.66** | **2.65** | **0.000%** | **2.65** | **0.000%** |
| `SATG-Dct3D (8x32x32, q=16)` | **0.1578** | **8.28** | **8.27** | **0.000%** | **8.26** | **0.000%** |
| `NaiveUnwrapMod (No Carry G)` | 0.0735 | 90.89 | 8.30 | 0.000% | 8.30 | 0.000% |
| `BlockDct3D (8x8x8, q=64)` | 8.7260 | 4.45 | 4.45 | 0.000% | 3.03 | 0.000% |
| `BlockDct3D (8x8x8, q=1200)` | 2.1000 | 58.54 | 477.68 | 11.210% | 515.94 | 9.189% |
| `DeltaZstd-3D (Lossless)` | 14.3375 | 0.00 | 0.11 | 0.000% | 0.07 | 0.000% |

*Note on Dual-Frequency Topological Absorption*: Omitting the sparse carry stream $G$ (`NaiveUnwrapMod`) degrades single-frequency phase-to-depth RMSE by **10.98x** (`90.89 mm` vs. `8.28 mm`) due to $\pm 1.50\text{ m}$ boundary wrap flips. Under continuous-circle dual-frequency Vernier and ML-CRT decoding on $(\mathbb{R}/M\mathbb{Z})^2$, exact $\pm M$ integer wrap flips correspond to $0 \bmod M$ angular shifts and are topologically absorbed (`8.30 mm`), whereas non-integer Gibbs oscillations in low-rate `BlockDct3D (q=1200)` corrupt CRT sheet disambiguation across **9.189%--11.210%** of all voxels.

### Winning Regimes 2 & 3: Noisy Vortex 3D Phase (`16 x 256 x 256`, 8-bit) & 2D Interferogram (`1 x 512 x 512`, 8-bit)

- **Dataset 2 (Gaussian shot noise $\sigma = 2.4$ + moving helical phase vortex)**: `SATG-Dct3D (12x72x72, q=6)` achieves `34.05 dB` (`0.004%` spikes) at `0.4981 bpp` (`65,292 B`), outperforming matched-rate `FrameJpegLuma (Q=15)` (`26.17 dB` at `0.4236 bpp`) by **+7.88 dB** and `BlockDct3D (q=120)` (`23.72 dB` at `0.6774 bpp`) by **+10.33 dB** (at higher bitrates `>= 1.09 bpp` where fast local encoding dominates, `FrameJpegLuma Q=75` reaches `36.96 dB` in `2.74 ms`).
- **Dataset 3 (Isolated 2D `decode(&[u8]) -> Result<Image2D, DecodeError>` check)**: `SATG-2D (40x40, q=10)` achieves `47.15 dB` at `0.0488 bpp` (`1,598 B`), beating `FrameJpegLuma-2D (Q=75)` (`39.69 dB` at `0.8441 bpp`) by **+7.46 dB** at **17.3x lower bitrate**.

### Honest Negative Controls (Datasets 4, 5, 6A, 6B — Where Existing Codecs Dominate SATG)

| Negative Control Dataset (`16 x 256 x 256`) | SATG Result | Winning Baseline Result | Mathematical Cause of SATG Loss |
| :--- | :--- | :--- | :--- |
| **4. Non-Modular Game `1/z` Depth (12-bit)** | `0.2342 bpp`, `28.61 dB` (`134.43 ms`) | `DeltaZstd-3D`: **`0.2269 bpp`, `inf dB` (`1.89 ms`)**; `BlockDct3D`: `0.3851 bpp`, `43.64 dB` | Perspective silhouette cliffs have arbitrary heights $\neq 2^q$, violating modular lattice structure |
| **5. Smooth Unwrapped Field ($K = 0$, 12-bit)** | `0.0049 bpp`, `57.11 dB` (`133.42 ms`) | `GlobalDct3D-ZeroJump`: **`0.0049 bpp`, `57.11 dB` (`63.59 ms`)** | Zero carries emitted (`0.00 dB` gain), while blind Poisson unwrapping adds `2.10x` encode CPU |
| **6A. Multiscale Natural 3D Texture (8-bit)** | `0.5072 bpp`, `27.35 dB`; `1.5797 bpp`, `29.68 dB` | `FrameJpegLuma`: **`0.5033 bpp`, `27.84 dB` (`2.40 ms`)**; `1.8238 bpp`, `30.94 dB` | Non-periodic broadband spatial edges favor localized `8x8` block quantization |
| **6B. 3D i.i.d. Uniform White Noise (8-bit)** | `1.6156 bpp`, `11.74 dB` (`4.776%` spikes) | Lossless: `DeltaZstd` `8.0004 bpp`, `DeltaFlate2` `8.0015 bpp`, `PNG` `8.0414 bpp` | Maximum-entropy source obeys `pigeonhole_3d_no_universal_lossless_encoder` (`> 8.0000 bpp`) |

## License

Code and Lean 4 formal proofs are released under the MIT License. See `paper/satg_track1_paper.tex` (`paper/satg_track1_paper.pdf`) for the full technical manuscript and literature references.
