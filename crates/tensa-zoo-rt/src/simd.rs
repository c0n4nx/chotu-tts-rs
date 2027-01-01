//! `#![forbid(unsafe_code)]` `wasm32::simd128` / `relaxed-simd` vector and 4×4 register-tiled
//! linear microkernels shared across all `tensa-zoo` edge models.

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
use core::arch::wasm32::f32x4_relaxed_madd;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{
    f32x4, f32x4_abs, f32x4_add, f32x4_div, f32x4_extract_lane, f32x4_gt, f32x4_max, f32x4_min,
    f32x4_mul, f32x4_nearest, f32x4_neg, f32x4_splat, f32x4_sub, i32x4_add, i32x4_shl, i32x4_splat,
    i32x4_trunc_sat_f32x4, v128, v128_bitselect,
};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::f32::consts::{LN_2, LOG2_E, SQRT_2};

use crate::math::{sigmoid, silu, swash, swoosh_l, swoosh_r};

/// Returns `true` when compiled with WebAssembly `simd128` enabled.
#[must_use]
pub const fn is_wasm_simd_enabled() -> bool {
    cfg!(all(target_arch = "wasm32", target_feature = "simd128"))
}

/// Returns `true` when compiled with WebAssembly `relaxed-simd` (hardware FMA) enabled.
#[must_use]
pub const fn is_wasm_relaxed_simd_enabled() -> bool {
    cfg!(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        target_feature = "relaxed-simd"
    ))
}

/// 4-wide fused multiply-add `a * b + acc` using hardware `f32x4.relaxed_madd` when compiled
/// with `+relaxed-simd`, falling back to `f32x4_add(acc, f32x4_mul(a, b))` on baseline `simd128`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[must_use]
pub fn fma_x4(a: v128, b: v128, acc: v128) -> v128 {
    #[cfg(target_feature = "relaxed-simd")]
    {
        f32x4_relaxed_madd(a, b, acc)
    }
    #[cfg(not(target_feature = "relaxed-simd"))]
    {
        f32x4_add(acc, f32x4_mul(a, b))
    }
}

/// 4-wide SIMD `exp(x)` accurate to `< 5e-7` without linking `libm`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
pub fn exp_fast_x4(x: v128) -> v128 {
    let xc = f32x4_min(f32x4_max(x, f32x4_splat(-88.0)), f32x4_splat(88.0));
    let kf = f32x4_nearest(f32x4_mul(xc, f32x4_splat(LOG2_E)));
    let k = i32x4_trunc_sat_f32x4(kf);
    let r = f32x4_sub(
        f32x4_sub(xc, f32x4_mul(kf, f32x4_splat(0.693_115_23))),
        f32x4_mul(kf, f32x4_splat(3.194_618_3e-5)),
    );
    let one = f32x4_splat(1.0);
    let mut poly = fma_x4(r, f32x4_splat(0.001_388_888_9), f32x4_splat(0.008_333_334));
    poly = fma_x4(r, poly, f32x4_splat(0.041_666_668));
    poly = fma_x4(r, poly, f32x4_splat(0.166_666_67));
    poly = fma_x4(r, poly, f32x4_splat(0.5));
    poly = fma_x4(r, poly, one);
    poly = fma_x4(r, poly, one);
    let pow2 = i32x4_shl(i32x4_add(k, i32x4_splat(127)), 23);
    f32x4_mul(poly, pow2)
}

/// 4-wide SIMD numerically stable `softplus(x) = ln(1 + exp(x))`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
pub fn softplus_x4(x: v128) -> v128 {
    let one = f32x4_splat(1.0);
    let e = exp_fast_x4(f32x4_neg(f32x4_abs(x)));
    let mut m = f32x4_add(one, e);
    let gt = f32x4_gt(m, f32x4_splat(SQRT_2));
    m = v128_bitselect(f32x4_mul(m, f32x4_splat(0.5)), m, gt);
    let e_add = v128_bitselect(f32x4_splat(LN_2), f32x4_splat(0.0), gt);
    let t = f32x4_div(f32x4_sub(m, one), f32x4_add(m, one));
    let t2 = f32x4_mul(t, t);
    let mut poly = fma_x4(t2, f32x4_splat(0.111_111_11), f32x4_splat(0.142_857_15));
    poly = fma_x4(t2, poly, f32x4_splat(0.2));
    poly = fma_x4(t2, poly, f32x4_splat(0.333_333_34));
    poly = fma_x4(t2, poly, one);
    let ln_y = fma_x4(f32x4_mul(f32x4_splat(2.0), t), poly, e_add);
    f32x4_add(f32x4_max(x, f32x4_splat(0.0)), ln_y)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn store_v4(dst: &mut [f32; 4], v: v128) {
    dst[0] = f32x4_extract_lane::<0>(v);
    dst[1] = f32x4_extract_lane::<1>(v);
    dst[2] = f32x4_extract_lane::<2>(v);
    dst[3] = f32x4_extract_lane::<3>(v);
}

/// Applies `swash` in place to a slice (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn swash_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let v4 = f32x4_splat(4.0);
        let v1 = f32x4_splat(1.0);
        let vq = f32x4_splat(0.25);
        let v08 = f32x4_splat(0.08);
        let vc = f32x4_splat(0.078_315_42);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            let sp = softplus_x4(f32x4_sub(f32x4_mul(v4, vx), v1));
            let r = f32x4_sub(f32x4_sub(f32x4_mul(vq, sp), f32x4_mul(v08, vx)), vc);
            store_v4(c, r);
        }
        for v in rem {
            *v = swash(*v);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = swash(*v);
        }
    }
}

/// Applies `swoosh_r` in place to a slice (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn swoosh_r_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let v1 = f32x4_splat(1.0);
        let v08 = f32x4_splat(0.08);
        let vc = f32x4_splat(0.313_261_7);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            let sp = softplus_x4(f32x4_sub(vx, v1));
            let r = f32x4_sub(f32x4_sub(sp, f32x4_mul(v08, vx)), vc);
            store_v4(c, r);
        }
        for v in rem {
            *v = swoosh_r(*v);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = swoosh_r(*v);
        }
    }
}

/// Applies `swoosh_l` in place to a slice (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn swoosh_l_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let v4 = f32x4_splat(4.0);
        let v08 = f32x4_splat(0.08);
        let vc = f32x4_splat(0.035);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            let sp = softplus_x4(f32x4_sub(vx, v4));
            let r = f32x4_sub(f32x4_sub(sp, f32x4_mul(v08, vx)), vc);
            store_v4(c, r);
        }
        for v in rem {
            *v = swoosh_l(*v);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = swoosh_l(*v);
        }
    }
}

/// Applies `silu` in place to a slice (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn silu_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let one = f32x4_splat(1.0);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            let denom = f32x4_add(one, exp_fast_x4(f32x4_neg(vx)));
            store_v4(c, f32x4_div(vx, denom));
        }
        for v in rem {
            *v = silu(*v);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = silu(*v);
        }
    }
}

/// Applies `sigmoid` in place to a slice (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn sigmoid_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let one = f32x4_splat(1.0);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            let denom = f32x4_add(one, exp_fast_x4(f32x4_neg(vx)));
            store_v4(c, f32x4_div(one, denom));
        }
        for v in rem {
            *v = sigmoid(*v);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = sigmoid(*v);
        }
    }
}

/// Sum of squares of a slice, accelerated with `wasm32::simd128` when available.
#[inline]
#[must_use]
pub fn sum_sq(a: &[f32]) -> f32 {
    let (ac, ar) = a.as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut acc = f32x4_splat(0.0);
        for &av in ac {
            let va = f32x4(av[0], av[1], av[2], av[3]);
            acc = fma_x4(va, va, acc);
        }
        let mut sum = f32x4_extract_lane::<0>(acc)
            + f32x4_extract_lane::<1>(acc)
            + f32x4_extract_lane::<2>(acc)
            + f32x4_extract_lane::<3>(acc);
        for &x in ar {
            sum += x * x;
        }
        sum
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut s = [0.0f32; 4];
        for av in ac {
            s[0] += av[0] * av[0];
            s[1] += av[1] * av[1];
            s[2] += av[2] * av[2];
            s[3] += av[3] * av[3];
        }
        let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
        for &x in ar {
            sum += x * x;
        }
        sum
    }
}

/// 4-wide SIMD dot product of two `f32` slices of equal length (zero inner-loop bounds checks).
#[inline]
#[must_use]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ac, ar) = a[..n].as_chunks::<4>();
    let (bc, br) = b[..n].as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut acc = f32x4_splat(0.0);
        for (&av, &bv) in ac.iter().zip(bc.iter()) {
            let va = f32x4(av[0], av[1], av[2], av[3]);
            let vb = f32x4(bv[0], bv[1], bv[2], bv[3]);
            acc = fma_x4(va, vb, acc);
        }
        let mut sum = f32x4_extract_lane::<0>(acc)
            + f32x4_extract_lane::<1>(acc)
            + f32x4_extract_lane::<2>(acc)
            + f32x4_extract_lane::<3>(acc);
        for (&x, &y) in ar.iter().zip(br.iter()) {
            sum += x * y;
        }
        sum
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut s = [0.0f32; 4];
        for (av, bv) in ac.iter().zip(bc.iter()) {
            s[0] += av[0] * bv[0];
            s[1] += av[1] * bv[1];
            s[2] += av[2] * bv[2];
            s[3] += av[3] * bv[3];
        }
        let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
        for (&x, &y) in ar.iter().zip(br.iter()) {
            sum += x * y;
        }
        sum
    }
}

/// 4-frame × 4-row register-tiled SIMD microkernel.
#[inline]
#[allow(clippy::too_many_arguments)]
fn dot4x4_f32(
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 4] {
    let n = w0.len();
    let (wc0, wr0) = w0[..n].as_chunks::<4>();
    let (wc1, wr1) = w1[..n].as_chunks::<4>();
    let (wc2, wr2) = w2[..n].as_chunks::<4>();
    let (wc3, wr3) = w3[..n].as_chunks::<4>();
    let (xc0, xr0) = x0[..n].as_chunks::<4>();
    let (xc1, xr1) = x1[..n].as_chunks::<4>();
    let (xc2, xr2) = x2[..n].as_chunks::<4>();
    let (xc3, xr3) = x3[..n].as_chunks::<4>();

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let z = f32x4_splat(0.0);
        let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
        let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
        let (mut a20, mut a21, mut a22, mut a23) = (z, z, z, z);
        let (mut a30, mut a31, mut a32, mut a33) = (z, z, z, z);

        let m = wc0.len();
        for i in 0..m {
            let v = xc0[i];
            let vx0 = f32x4(v[0], v[1], v[2], v[3]);
            let v = xc1[i];
            let vx1 = f32x4(v[0], v[1], v[2], v[3]);
            let v = xc2[i];
            let vx2 = f32x4(v[0], v[1], v[2], v[3]);
            let v = xc3[i];
            let vx3 = f32x4(v[0], v[1], v[2], v[3]);

            let w = wc0[i];
            let vw = f32x4(w[0], w[1], w[2], w[3]);
            a00 = fma_x4(vw, vx0, a00);
            a01 = fma_x4(vw, vx1, a01);
            a02 = fma_x4(vw, vx2, a02);
            a03 = fma_x4(vw, vx3, a03);

            let w = wc1[i];
            let vw = f32x4(w[0], w[1], w[2], w[3]);
            a10 = fma_x4(vw, vx0, a10);
            a11 = fma_x4(vw, vx1, a11);
            a12 = fma_x4(vw, vx2, a12);
            a13 = fma_x4(vw, vx3, a13);

            let w = wc2[i];
            let vw = f32x4(w[0], w[1], w[2], w[3]);
            a20 = fma_x4(vw, vx0, a20);
            a21 = fma_x4(vw, vx1, a21);
            a22 = fma_x4(vw, vx2, a22);
            a23 = fma_x4(vw, vx3, a23);

            let w = wc3[i];
            let vw = f32x4(w[0], w[1], w[2], w[3]);
            a30 = fma_x4(vw, vx0, a30);
            a31 = fma_x4(vw, vx1, a31);
            a32 = fma_x4(vw, vx2, a32);
            a33 = fma_x4(vw, vx3, a33);
        }

        let hs = |v| {
            f32x4_extract_lane::<0>(v)
                + f32x4_extract_lane::<1>(v)
                + f32x4_extract_lane::<2>(v)
                + f32x4_extract_lane::<3>(v)
        };
        let mut out = [
            [hs(a00), hs(a01), hs(a02), hs(a03)],
            [hs(a10), hs(a11), hs(a12), hs(a13)],
            [hs(a20), hs(a21), hs(a22), hs(a23)],
            [hs(a30), hs(a31), hs(a32), hs(a33)],
        ];
        for i in 0..wr0.len() {
            let (rx0, rx1, rx2, rx3) = (xr0[i], xr1[i], xr2[i], xr3[i]);
            let rw = wr0[i];
            out[0][0] += rw * rx0;
            out[0][1] += rw * rx1;
            out[0][2] += rw * rx2;
            out[0][3] += rw * rx3;
            let rw = wr1[i];
            out[1][0] += rw * rx0;
            out[1][1] += rw * rx1;
            out[1][2] += rw * rx2;
            out[1][3] += rw * rx3;
            let rw = wr2[i];
            out[2][0] += rw * rx0;
            out[2][1] += rw * rx1;
            out[2][2] += rw * rx2;
            out[2][3] += rw * rx3;
            let rw = wr3[i];
            out[3][0] += rw * rx0;
            out[3][1] += rw * rx1;
            out[3][2] += rw * rx2;
            out[3][3] += rw * rx3;
        }
        out
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut acc = [[[0.0f32; 4]; 4]; 4];
        let m = wc0.len();
        for i in 0..m {
            let xv = [xc0[i], xc1[i], xc2[i], xc3[i]];
            let wv = [wc0[i], wc1[i], wc2[i], wc3[i]];
            for r in 0..4 {
                for f in 0..4 {
                    for l in 0..4 {
                        acc[r][f][l] += wv[r][l] * xv[f][l];
                    }
                }
            }
        }
        let mut out = [[0.0f32; 4]; 4];
        for r in 0..4 {
            for f in 0..4 {
                out[r][f] = (acc[r][f][0] + acc[r][f][1]) + (acc[r][f][2] + acc[r][f][3]);
            }
        }
        for i in 0..wr0.len() {
            let xr = [xr0[i], xr1[i], xr2[i], xr3[i]];
            let wr = [wr0[i], wr1[i], wr2[i], wr3[i]];
            for r in 0..4 {
                for f in 0..4 {
                    out[r][f] += wr[r] * xr[f];
                }
            }
        }
        out
    }
}

/// 4-frame × 4-row register-tiled SIMD batch GEMM: `out[t, r] = dot(x[t], w[r]) + bias[r]`
/// (or `+=` when `accumulate = true`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn linear_batch(
    x: &[f32],
    x_stride: usize,
    t_len: usize,
    in_dim: usize,
    w: &[f32],
    out_dim: usize,
    bias: &[f32],
    out: &mut [f32],
    accumulate: bool,
) {
    let mut t = 0usize;
    while t + 4 <= t_len {
        let x0 = &x[t * x_stride..t * x_stride + in_dim];
        let x1 = &x[(t + 1) * x_stride..(t + 1) * x_stride + in_dim];
        let x2 = &x[(t + 2) * x_stride..(t + 2) * x_stride + in_dim];
        let x3 = &x[(t + 3) * x_stride..(t + 3) * x_stride + in_dim];
        let o0 = t * out_dim;
        let o1 = (t + 1) * out_dim;
        let o2 = (t + 2) * out_dim;
        let o3 = (t + 3) * out_dim;

        let mut r = 0usize;
        while r + 4 <= out_dim {
            let w0 = &w[r * in_dim..(r + 1) * in_dim];
            let w1 = &w[(r + 1) * in_dim..(r + 2) * in_dim];
            let w2 = &w[(r + 2) * in_dim..(r + 3) * in_dim];
            let w3 = &w[(r + 3) * in_dim..(r + 4) * in_dim];
            let s = dot4x4_f32(w0, w1, w2, w3, x0, x1, x2, x3);
            for (dr, sr) in s.iter().enumerate() {
                let rr = r + dr;
                let b = bias[rr];
                if accumulate {
                    out[o0 + rr] += sr[0] + b;
                    out[o1 + rr] += sr[1] + b;
                    out[o2 + rr] += sr[2] + b;
                    out[o3 + rr] += sr[3] + b;
                } else {
                    out[o0 + rr] = sr[0] + b;
                    out[o1 + rr] = sr[1] + b;
                    out[o2 + rr] = sr[2] + b;
                    out[o3 + rr] = sr[3] + b;
                }
            }
            r += 4;
        }
        while r < out_dim {
            let wr = &w[r * in_dim..(r + 1) * in_dim];
            let b = bias[r];
            let v0 = dot_f32(wr, x0) + b;
            let v1 = dot_f32(wr, x1) + b;
            let v2 = dot_f32(wr, x2) + b;
            let v3 = dot_f32(wr, x3) + b;
            if accumulate {
                out[o0 + r] += v0;
                out[o1 + r] += v1;
                out[o2 + r] += v2;
                out[o3 + r] += v3;
            } else {
                out[o0 + r] = v0;
                out[o1 + r] = v1;
                out[o2 + r] = v2;
                out[o3 + r] = v3;
            }
            r += 1;
        }
        t += 4;
    }
    while t < t_len {
        let xt = &x[t * x_stride..t * x_stride + in_dim];
        let ot = t * out_dim;
        for r in 0..out_dim {
            let v = dot_f32(&w[r * in_dim..(r + 1) * in_dim], xt) + bias[r];
            if accumulate {
                out[ot + r] += v;
            } else {
                out[ot + r] = v;
            }
        }
        t += 1;
    }
}

/// Single-vector linear layer: `out[r] = dot(w[r], x) + bias[r]`.
#[inline(never)]
pub fn linear_vec(
    x: &[f32],
    in_dim: usize,
    w: &[f32],
    out_dim: usize,
    bias: &[f32],
    out: &mut [f32],
) {
    for r in 0..out_dim {
        out[r] = dot_f32(&w[r * in_dim..(r + 1) * in_dim], x) + bias[r];
    }
}

/// Vector fused multiply-add: `dst[i] += alpha * src[i]`.
#[inline(never)]
pub fn axpy_f32(dst: &mut [f32], src: &[f32], alpha: f32) {
    let n = dst.len().min(src.len());
    let (dc, dr) = dst[..n].as_chunks_mut::<4>();
    let (sc, sr) = src[..n].as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let av = f32x4_splat(alpha);
        for (d, s) in dc.iter_mut().zip(sc.iter()) {
            let dv = f32x4(d[0], d[1], d[2], d[3]);
            let sv = f32x4(s[0], s[1], s[2], s[3]);
            store_v4(d, fma_x4(av, sv, dv));
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (d, s) in dc.iter_mut().zip(sc.iter()) {
            for l in 0..4 {
                d[l] += alpha * s[l];
            }
        }
    }
    for (d, &s) in dr.iter_mut().zip(sr.iter()) {
        *d += alpha * s;
    }
}

/// Vector addition: `dst[i] += src[i]`.
#[inline]
pub fn add_slice_f32(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    let (dc, dr) = dst[..n].as_chunks_mut::<4>();
    let (sc, sr) = src[..n].as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        for (d, s) in dc.iter_mut().zip(sc.iter()) {
            let dv = f32x4(d[0], d[1], d[2], d[3]);
            let sv = f32x4(s[0], s[1], s[2], s[3]);
            store_v4(d, f32x4_add(dv, sv));
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (d, s) in dc.iter_mut().zip(sc.iter()) {
            for l in 0..4 {
                d[l] += s[l];
            }
        }
    }
    for (d, &s) in dr.iter_mut().zip(sr.iter()) {
        *d += s;
    }
}

/// Elementwise multiply-add: `dst[i] += a[i] * b[i]`.
#[inline(never)]
pub fn fma_slice(dst: &mut [f32], a: &[f32], b: &[f32]) {
    let n = dst.len().min(a.len()).min(b.len());
    let (dc, dr) = dst[..n].as_chunks_mut::<4>();
    let (ac, ar) = a[..n].as_chunks::<4>();
    let (bc, br) = b[..n].as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        for ((d, av), bv) in dc.iter_mut().zip(ac.iter()).zip(bc.iter()) {
            let dv = f32x4(d[0], d[1], d[2], d[3]);
            let va = f32x4(av[0], av[1], av[2], av[3]);
            let vb = f32x4(bv[0], bv[1], bv[2], bv[3]);
            store_v4(d, fma_x4(va, vb, dv));
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for ((d, av), bv) in dc.iter_mut().zip(ac.iter()).zip(bc.iter()) {
            for l in 0..4 {
                d[l] += av[l] * bv[l];
            }
        }
    }
    for ((d, &av), &bv) in dr.iter_mut().zip(ar.iter()).zip(br.iter()) {
        *d += av * bv;
    }
}

/// In-place LayerNorm (`mean` + `var`, `eps`) matching `torch.nn.LayerNorm` and `ChannelNorm1d`.
#[inline(never)]
pub fn layer_norm_inplace(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let inv_n = 1.0 / (n as f32);
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v;
    }
    let mean = sum * inv_n;
    let mut var_sum = 0.0f32;
    for &v in x.iter() {
        let d = v - mean;
        var_sum += d * d;
    }
    let inv_std = 1.0 / (var_sum * inv_n + eps).sqrt();
    for i in 0..n {
        x[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}
