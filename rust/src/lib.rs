#![forbid(unsafe_code)]
//! Spectral Arithmetic Tensor Geometry (SATG) native Rust codec for 3D space-time
//! modular phase/depth tensors (`T x H x W`) and 2D scalar fields (`1 x H x W`).
//!
//! # Theoretical Boundary Note
//! Original Arithmetic Tensor Geometry (ATG, Dec 2026) establishes asymptotic wire-cost
//! lower bounds under dual Euclidean and `2^q`-divisible errors. This crate implements
//! a constructive finite-dimensional codec combining blind spatiotemporal unwrapping,
//! separable 3D-DCT / 3-way Tucker spectral compression, zero-bit Euclidean quotient
//! prediction (`div_euclid`), and sparse boundary-carry correction (`delta_k`).
//! It is specialized for modularly wrapped sensing streams (e.g., iToF 3D phase video)
//! and is NOT an unconditionally optimal compressor for arbitrary natural images.

pub mod baselines;
pub mod bitstream;
pub mod cgh_baselines;
pub mod cgh_wavefield;
pub mod decompose;
pub mod md_baselines;
pub mod md_trajectory;
pub mod spectral;

use std::fmt;

/// Hard dimension and memory limits enforced prior to allocation in `decode` / `decode_3d`.
pub const MAX_FRAMES: usize = 4_096;
pub const MAX_DIM: usize = 16_384;
pub const MAX_VOXELS: usize = 16_777_216;
pub const MAX_DECOMPRESSED_BYTES: usize = 67_108_864;
/// Maximum allowed multiply-add operations in 3-way Tucker reconstruction (`128M` ops) to prevent CPU DoS.
pub const MAX_TUCKER_RECON_OPS: usize = 134_217_728;
/// Maximum allowed intermediate `f64` buffer elements in Tucker reconstruction (`8M` f64s = `64 MiB`).
pub const MAX_TUCKER_INTERMEDIATE_ELEMS: usize = 8_388_608;
/// Shared single-threaded `zstd` compression level across SATG and all transform baselines.
pub const SHARED_ZSTD_LEVEL: i32 = 3;

/// 2D single-frame scalar image (`H x W`), decodable directly via [`decode`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image2D {
    pub height: usize,
    pub width: usize,
    pub bit_depth: u8,
    pub data: Vec<i32>,
}

impl Image2D {
    /// Constructs a validated `Image2D` with bounds checking on dimensions and pixel range.
    pub fn new(height: usize, width: usize, bit_depth: u8, data: Vec<i32>) -> Result<Self, EncodeError> {
        let img = Self {
            height,
            width,
            bit_depth,
            data,
        };
        img.validate()?;
        Ok(img)
    }

    /// Re-validates all dimension, bit-depth, and pixel range invariants (defending against
    /// unvalidated struct-literal construction bypassing [`Image2D::new`]).
    pub fn validate(&self) -> Result<(), EncodeError> {
        if self.height == 0 || self.height > MAX_DIM || self.width == 0 || self.width > MAX_DIM {
            return Err(EncodeError::InvalidDimensions);
        }
        if !matches!(self.bit_depth, 8 | 12 | 16) {
            return Err(EncodeError::UnsupportedBitDepth(self.bit_depth));
        }
        let pixels = self
            .height
            .checked_mul(self.width)
            .ok_or(EncodeError::InvalidDimensions)?;
        if pixels > MAX_VOXELS || self.data.len() != pixels {
            return Err(EncodeError::InvalidDimensions);
        }
        let peak = Tensor3D::peak_for_depth(self.bit_depth);
        if self.data.iter().any(|&v| v < 0 || v > peak) {
            return Err(EncodeError::SampleOutOfRange);
        }
        Ok(())
    }

    /// Converts a 2D image into a 1-frame `Tensor3D`.
    pub fn to_tensor3d(&self) -> Result<Tensor3D, EncodeError> {
        self.validate()?;
        Tensor3D::new(1, self.height, self.width, self.bit_depth, self.data.clone())
    }
}

/// 3D space-time or volumetric integer tensor (`frames x height x width`) in row-major layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor3D {
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub bit_depth: u8,
    pub data: Vec<i32>,
}

impl Tensor3D {
    /// Constructs a validated `Tensor3D` enforcing dimension caps and `[0, peak]` sample bounds.
    pub fn new(
        frames: usize,
        height: usize,
        width: usize,
        bit_depth: u8,
        data: Vec<i32>,
    ) -> Result<Self, EncodeError> {
        let tensor = Self {
            frames,
            height,
            width,
            bit_depth,
            data,
        };
        tensor.validate()?;
        Ok(tensor)
    }

    /// Re-validates all structural, bit-depth, voxel-budget, and `[0, peak]` sample invariants
    /// (defending against unvalidated struct-literal construction bypassing [`Tensor3D::new`]).
    pub fn validate(&self) -> Result<(), EncodeError> {
        if self.frames == 0
            || self.frames > MAX_FRAMES
            || self.height == 0
            || self.height > MAX_DIM
            || self.width == 0
            || self.width > MAX_DIM
        {
            return Err(EncodeError::InvalidDimensions);
        }
        if !matches!(self.bit_depth, 8 | 12 | 16) {
            return Err(EncodeError::UnsupportedBitDepth(self.bit_depth));
        }
        let voxels = self
            .frames
            .checked_mul(self.height)
            .and_then(|v| v.checked_mul(self.width))
            .ok_or(EncodeError::InvalidDimensions)?;
        if voxels > MAX_VOXELS || self.data.len() != voxels {
            return Err(EncodeError::InvalidDimensions);
        }
        let peak = Self::peak_for_depth(self.bit_depth);
        if self.data.iter().any(|&v| v < 0 || v > peak) {
            return Err(EncodeError::SampleOutOfRange);
        }
        Ok(())
    }

    /// Maximum valid sample value `(1 << bit_depth) - 1`.
    pub fn peak(&self) -> i32 {
        Self::peak_for_depth(self.bit_depth)
    }

    /// Maximum valid sample value for a given `bit_depth` (saturates safely for arbitrary `u8`).
    pub fn peak_for_depth(bit_depth: u8) -> i32 {
        if bit_depth == 0 {
            0
        } else if bit_depth >= 31 {
            i32::MAX
        } else {
            (1_i32 << (bit_depth as u32)) - 1
        }
    }

    /// Total number of voxels `frames * height * width`.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns true if the tensor contains zero voxels (unreachable for valid `Tensor3D`).
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Flat index for `(t, r, c)`.
    #[inline]
    pub fn idx(&self, t: usize, r: usize, c: usize) -> usize {
        (t * self.height + r) * self.width + c
    }
}

/// Spectral approximation family applied to the unwrapped smooth tensor `U`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpectralMode {
    /// Separable 3D orthonormal DCT-II retaining low-frequency `(kt, kh, kw)` modes.
    Dct3D { kt: u16, kh: u16, kw: u16 },
    /// 3-way Higher-Order SVD (Tucker decomposition) with core ranks `(rt, rh, rw)`.
    Tucker3D { rt: u16, rh: u16, rw: u16 },
}

/// Jump / modular unwrapping policy used by the blind encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JumpPolicy {
    /// Blindly unwraps `Y` modulo `2^q` and transmits sparse quotient-carry residuals `delta_k`.
    QuotientCarry,
    /// Forces `K = 0` (`has_jumps = false`), measuring pure spectral + framing performance.
    ZeroJump,
    /// Blindly evaluates both `QuotientCarry` and `ZeroJump` on `Y` alone and picks the lower
    /// rate-distortion Lagrangian `mse + lambda * bpp` (paying header flag bits honestly).
    AutoBlindSelect,
}

/// Encoder configuration parameters (all serialized explicitly into the `.satg` header).
#[derive(Clone, Copy, Debug)]
pub struct EncodeConfig {
    pub jump_exp_q: u8,
    pub quant_step: f32,
    pub spectral_mode: SpectralMode,
    pub jump_policy: JumpPolicy,
}

/// Errors returned during encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EncodeError {
    InvalidDimensions,
    UnsupportedBitDepth(u8),
    SampleOutOfRange,
    InvalidConfig(&'static str),
    CompressionFailed,
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions => write!(f, "tensor dimensions are zero, overflow, or exceed hard caps"),
            Self::UnsupportedBitDepth(b) => write!(f, "unsupported bit depth {} (expected 8, 12, or 16)", b),
            Self::SampleOutOfRange => write!(f, "input sample lies outside [0, 2^bit_depth - 1]"),
            Self::InvalidConfig(msg) => write!(f, "invalid encoder configuration: {}", msg),
            Self::CompressionFailed => write!(f, "entropy compression failed"),
        }
    }
}

impl std::error::Error for EncodeError {}

/// Errors returned by [`decode`] and [`decode_3d`] on malformed or untrusted byte slices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeError {
    TruncatedInput,
    BadMagic,
    UnsupportedVersion(u8),
    InvalidFlags(u8),
    UnsupportedBitDepth(u8),
    InvalidJumpExponent(u8),
    InvalidDimensions,
    InvalidSpectralParams,
    NonFiniteQuantStep,
    SectionLengthMismatch,
    TrailingBytes,
    ChecksumMismatch,
    DecompressionFailed,
    CarryCountExceeded,
    CarryIndexOutOfBounds,
    CarryArithmeticOverflow,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self)
    }
}

impl std::error::Error for DecodeError {}

/// Encodes a 3D space-time tensor (`T x H x W`) into a self-contained `.satg` byte buffer.
///
/// Oracle isolation guarantee: accepts ONLY the observed `Tensor3D` and `EncodeConfig`.
pub fn encode_3d(tensor: &Tensor3D, config: &EncodeConfig) -> Result<Vec<u8>, EncodeError> {
    bitstream::encode_tensor3d_internal(tensor, config)
}

/// Decodes a 3D space-time tensor strictly from a self-contained `&[u8]` slice.
///
/// Memory-safety and decoder-isolation guarantee: accesses zero external state, files, or oracle data.
pub fn decode_3d(bytes: &[u8]) -> Result<Tensor3D, DecodeError> {
    bitstream::decode_tensor3d_internal(bytes)
}

/// Encodes a 2D scalar image (`H x W`) into a self-contained `.satg` byte buffer.
pub fn encode(image: &Image2D, config: &EncodeConfig) -> Result<Vec<u8>, EncodeError> {
    let tensor = image.to_tensor3d()?;
    encode_3d(&tensor, config)
}

/// Decodes a 2D scalar image (`H x W`) strictly from a self-contained `&[u8]` slice.
///
/// Rejects streams with `frames != 1` via `DecodeError::InvalidDimensions`.
pub fn decode(bytes: &[u8]) -> Result<Image2D, DecodeError> {
    let tensor = decode_3d(bytes)?;
    if tensor.frames != 1 {
        return Err(DecodeError::InvalidDimensions);
    }
    Ok(Image2D {
        height: tensor.height,
        width: tensor.width,
        bit_depth: tensor.bit_depth,
        data: tensor.data,
    })
}

/// Computes exact bits-per-pixel / bits-per-voxel from serialized byte count.
pub fn compute_bpp(num_bytes: usize, total_voxels: usize) -> f64 {
    (num_bytes as f64) * 8.0 / (total_voxels as f64)
}

/// Computes exact Peak Signal-to-Noise Ratio (dB) strictly between original `reference` and `decoded`
/// using the shared dataset `peak` (`(1 << bit_depth) - 1`). Returns `f64::INFINITY` on exact lossless match.
pub fn compute_psnr(reference: &[i32], decoded: &[i32], peak: f64) -> f64 {
    assert_eq!(reference.len(), decoded.len(), "PSNR length mismatch");
    let mut sse = 0.0_f64;
    for (&a, &b) in reference.iter().zip(decoded.iter()) {
        let diff = (a as f64) - (b as f64);
        sse += diff * diff;
    }
    let mse = sse / (reference.len() as f64);
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * ((peak * peak) / mse).log10()
    }
}
