# Spectral Arithmetic Tensor Geometry (SATG)

Formal verification in **Lean 4** and a self-contained **local 2D scalar/image compression prototype** combining **Discrete Fourier / Number Theoretic Transforms (DFT / NTT)** with **Arithmetic Tensor Geometry (ATG)**.

## Overview

**Spectral Arithmetic Tensor Geometry (SATG)** explores a dual-metric decomposition inspired by Arithmetic Tensor Geometry:

$$Y = Z + G + L$$

* **$Z \in 2^{-b}\mathbb{Z}$ (Low-Rank / Smooth Spectral Layer):** Quantized to $b$ fractional bits, capturing smooth gradients and global correlations.
* **$G \in 2^q\mathbb{Z}$ ($2$-adically Small / Large-Jump Layer):** An integer-multiple jump tensor ($G = 2^q K$ with $K \in \mathbb{Z}$) absorbing sharp step edges and modular wrap-arounds.
* **$L$ (Euclidean Residual Layer):** Bounded quantization noise ($\|L\|_F \le \varepsilon$).

## Repository Structure

- `formal/`: Lean 4 + Mathlib4 formalization (`SATG/Basic.lean`, `BitReversalDFT.lean`, `ModularRank.lean`)
- `python/`: Self-contained local 2D compression prototype (`satg_codec/`, `benchmarks/`)

## Documentation Branches

* `main`: English-only codebase, formal proofs, comments, and documentation.
* `docs/ja`: Japanese documentation branch.
