//! Common `wasm-bindgen` runtime helpers shared by all `tensa-zoo` browser model engines.

use wasm_bindgen::JsValue;

use crate::{RUNTIME_VERSION, is_wasm_relaxed_simd_enabled, is_wasm_simd_enabled};

/// Converts any displayable Rust error into a JS string exception without pulling `serde`.
#[inline]
#[must_use]
pub fn to_js_err(err: impl core::fmt::Display) -> JsValue {
    JsValue::from_str(&err.to_string())
}

/// Returns a compact JSON object describing this WASM binary's SIMD & runtime capabilities
/// (zero `core::fmt` overhead to keep dedicated WASM binaries ultra-compact).
#[must_use]
pub fn runtime_capabilities_json() -> String {
    let mut s = String::with_capacity(96);
    s.push_str("{\"runtime\":\"tensa-zoo-rt\",\"version\":\"");
    s.push_str(RUNTIME_VERSION);
    s.push_str("\",\"simd128\":");
    s.push_str(if is_wasm_simd_enabled() {
        "true"
    } else {
        "false"
    });
    s.push_str(",\"relaxedSimd\":");
    s.push_str(if is_wasm_relaxed_simd_enabled() {
        "true"
    } else {
        "false"
    });
    s.push('}');
    s
}
