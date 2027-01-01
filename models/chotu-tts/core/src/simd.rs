//! Zero-`libm` math and `wasm32::simd128` linear microkernels re-exported from [`tensa_zoo_rt`].

pub use tensa_zoo_rt::math::{
    exp_fast, f16_to_f32, gelu_exact, ln_fast, log10_fast, powi_fast, sigmoid, silu, sin_cos_fast,
    tanh_fast,
};
pub use tensa_zoo_rt::simd::{
    axpy_f32, dot_f32, fma_slice, is_wasm_relaxed_simd_enabled, is_wasm_simd_enabled,
    layer_norm_inplace, linear_batch, linear_vec,
};
