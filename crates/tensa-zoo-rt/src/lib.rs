//! Shared zero-dependency, zero-`libm`, `#![forbid(unsafe_code)]` Rust & WebAssembly SIMD128
//! runtime foundation for all `tensa-zoo` edge models.
//!
//! Every model crate under `models/<name>/core` builds on this crate for:
//! - [`math`]: Compact zero-`libm` `f32`/`f64` transcendentals, neural activations, and IEEE-754 FP16 codecs.
//! - [`simd`]: `wasm32::simd128` / `relaxed-simd` capability probes and vector / 4×4 GEMM microkernels.
//! - [`binary`]: Bounds-checked zero-copy binary weight readers.
//! - [`audio`]: 512-point radix-2 RFFT/IRFFT, speech RMS auto-gain, and energy-based silence trimming.
//! - [`wasm`] (feature `wasm`): Common browser runtime capability JSON and `JsValue` helpers.
#![forbid(unsafe_code)]

pub mod audio;
pub mod binary;
pub mod math;
pub mod simd;
#[cfg(feature = "wasm")]
pub mod wasm;

/// `tensa-zoo-rt` crate version.
pub const RUNTIME_VERSION: &str = env!("CARGO_PKG_VERSION");

pub use audio::{Fft512, N_BINS, N_FFT, apply_auto_gain, trim_silence};
pub use binary::BinaryReader;
pub use simd::{is_wasm_relaxed_simd_enabled, is_wasm_simd_enabled};
