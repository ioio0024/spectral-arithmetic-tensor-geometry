# Spectral Arithmetic Tensor Geometry (SATG)
**スペクトル算術テンソル幾何：Lean 4 形式検証およびローカル完結型 2次元スカラー・画像圧縮プロトタイプ**

> このブランチ（`docs/ja`）は日本語ドキュメント専用ブランチです。ソースコード、Lean 4 証明、コメント、および英語ドキュメントの正本は `main` ブランチ（英語のみ）で管理されています。

## 概要

**Spectral Arithmetic Tensor Geometry (SATG)** は、Arithmetic Tensor Geometry（ATG）の二重距離構造と **離散フーリエ変換（DFT）・数論変換（NTT）** を統合し、2次元データを $Y = Z + G + L$（滑らかな低ランク層 $Z \in 2^{-b}\mathbb{Z}$ ＋ 大振幅モジュラジャンプ層 $G \in 2^q\mathbb{Z}$ ＋ 微小残差 $L$）へ分解して扱います。

## ディレクトリ構成（`main` ブランチ準拠）

- `formal/`: Lean 4 + Mathlib4 による形式検証（`SATG/Basic.lean`, `BitReversalDFT.lean`, `ModularRank.lean`）
- `python/`: 端末内完結型 2D画像圧縮プロトタイプ（`satg_codec/`, `benchmarks/`）
