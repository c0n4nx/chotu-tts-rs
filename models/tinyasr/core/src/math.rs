//! TinyASR quantized linear kernels (FP32, INT8, INT4 group-quantized, 4D-VQ, and 4D-RVQ)
//! built on top of [`tensa_zoo_rt`] zero-`libm` math and `wasm32::simd128` primitives.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{
    f32x4, f32x4_add, f32x4_convert_i32x4, f32x4_div, f32x4_extract_lane, f32x4_max, f32x4_min,
    f32x4_mul, f32x4_splat, f32x4_sub, i32x4, i32x4_splat, i32x4_sub, v128,
};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use tensa_zoo_rt::simd::{exp_fast_x4, fma_x4};

pub use tensa_zoo_rt::math::{
    atan_f64, exp_f64, exp_fast, f16_to_f32, f32_to_f16, ln_f64, ln_fast, powf_f64, powf_fast,
    sigmoid, silu, sin_cos_f64, sin_cos_fast, softplus, swash, swoosh_l, swoosh_r, tanh_fast,
};
pub use tensa_zoo_rt::simd::{
    add_slice_f32, axpy_f32, dot_f32, fma_slice as fma_slice_f32, is_wasm_relaxed_simd_enabled,
    is_wasm_simd_enabled, sigmoid_inplace, silu_inplace, sum_sq, swash_inplace, swoosh_l_inplace,
    swoosh_r_inplace,
};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn store_v4(dst: &mut [f32; 4], v: v128) {
    dst[0] = f32x4_extract_lane::<0>(v);
    dst[1] = f32x4_extract_lane::<1>(v);
    dst[2] = f32x4_extract_lane::<2>(v);
    dst[3] = f32x4_extract_lane::<3>(v);
}

/// Applies numerically stable softmax in place to a row (4-wide SIMD128 `exp` on `wasm32`).
#[inline]
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut m = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > m {
            m = v;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let mut sum = {
        let vm = f32x4_splat(m);
        let mut vacc = f32x4_splat(0.0);
        let (chunks, rem) = x.as_chunks_mut::<4>();
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            let ve = exp_fast_x4(f32x4_sub(vx, vm));
            store_v4(c, ve);
            vacc = f32x4_add(vacc, ve);
        }
        let mut s = f32x4_extract_lane::<0>(vacc)
            + f32x4_extract_lane::<1>(vacc)
            + f32x4_extract_lane::<2>(vacc)
            + f32x4_extract_lane::<3>(vacc);
        for v in rem {
            let e = exp_fast(*v - m);
            *v = e;
            s += e;
        }
        s
    };
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let mut sum = {
        let mut s = 0.0f32;
        for v in x.iter_mut() {
            let e = exp_fast(*v - m);
            *v = e;
            s += e;
        }
        s
    };
    let inv = 1.0 / sum.max(1e-30);
    let _ = &mut sum;
    scale_slice_f32(x, inv);
}

/// Scales a slice in place: `x[i] *= alpha` (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn scale_slice_f32(x: &mut [f32], alpha: f32) {
    let (chunks, rem) = x.as_chunks_mut::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let va = f32x4_splat(alpha);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            store_v4(c, f32x4_mul(vx, va));
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for c in chunks {
            c[0] *= alpha;
            c[1] *= alpha;
            c[2] *= alpha;
            c[3] *= alpha;
        }
    }
    for v in rem {
        *v *= alpha;
    }
}

/// Sum of squared differences `sum_i (a[i] - b[i])^2` (4-wide SIMD128 on `wasm32`).
#[inline]
#[must_use]
pub fn sum_sq_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ac, ar) = a[..n].as_chunks::<4>();
    let (bc, br) = b[..n].as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut acc = f32x4_splat(0.0);
        for (&av, &bv) in ac.iter().zip(bc.iter()) {
            let d = f32x4_sub(
                f32x4(av[0], av[1], av[2], av[3]),
                f32x4(bv[0], bv[1], bv[2], bv[3]),
            );
            acc = fma_x4(d, d, acc);
        }
        let mut sum = f32x4_extract_lane::<0>(acc)
            + f32x4_extract_lane::<1>(acc)
            + f32x4_extract_lane::<2>(acc)
            + f32x4_extract_lane::<3>(acc);
        for (&x, &y) in ar.iter().zip(br.iter()) {
            let d = x - y;
            sum += d * d;
        }
        sum
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut s = [0.0f32; 4];
        for (av, bv) in ac.iter().zip(bc.iter()) {
            let d0 = av[0] - bv[0];
            let d1 = av[1] - bv[1];
            let d2 = av[2] - bv[2];
            let d3 = av[3] - bv[3];
            s[0] += d0 * d0;
            s[1] += d1 * d1;
            s[2] += d2 * d2;
            s[3] += d3 * d3;
        }
        let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
        for (&x, &y) in ar.iter().zip(br.iter()) {
            let d = x - y;
            sum += d * d;
        }
        sum
    }
}

/// Computes `dst[i] = tanh(a[i] + b[i])` (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn tanh_add_f32(dst: &mut [f32], a: &[f32], b: &[f32]) {
    let n = dst.len().min(a.len()).min(b.len());
    let (dc, dr) = dst[..n].as_chunks_mut::<4>();
    let (ac, ar) = a[..n].as_chunks::<4>();
    let (bc, br) = b[..n].as_chunks::<4>();
    let m = dc.len().min(ac.len()).min(bc.len());
    let (dc, ac, bc) = (&mut dc[..m], &ac[..m], &bc[..m]);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let lo = f32x4_splat(-9.0);
        let hi = f32x4_splat(9.0);
        let two = f32x4_splat(2.0);
        let one = f32x4_splat(1.0);
        for i in 0..m {
            let s = f32x4_add(
                f32x4(ac[i][0], ac[i][1], ac[i][2], ac[i][3]),
                f32x4(bc[i][0], bc[i][1], bc[i][2], bc[i][3]),
            );
            let xc = f32x4_min(f32x4_max(s, lo), hi);
            let e2 = exp_fast_x4(f32x4_mul(two, xc));
            store_v4(
                &mut dc[i],
                f32x4_div(f32x4_sub(e2, one), f32x4_add(e2, one)),
            );
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for i in 0..m {
            dc[i][0] = tanh_fast(ac[i][0] + bc[i][0]);
            dc[i][1] = tanh_fast(ac[i][1] + bc[i][1]);
            dc[i][2] = tanh_fast(ac[i][2] + bc[i][2]);
            dc[i][3] = tanh_fast(ac[i][3] + bc[i][3]);
        }
    }
    for ((d, &av), &bv) in dr.iter_mut().zip(ar.iter()).zip(br.iter()) {
        *d = tanh_fast(av + bv);
    }
}

/// Computes `log(sum_i exp(x[i]))` given `max_val = max(x)` (4-wide SIMD128 on `wasm32`).
#[inline]
#[must_use]
pub fn log_sum_exp(x: &[f32], max_val: f32) -> f32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let sum = {
        let vm = f32x4_splat(max_val);
        let mut vacc = f32x4_splat(0.0);
        let (chunks, rem) = x.as_chunks::<4>();
        for &c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            vacc = f32x4_add(vacc, exp_fast_x4(f32x4_sub(vx, vm)));
        }
        let mut s = f32x4_extract_lane::<0>(vacc)
            + f32x4_extract_lane::<1>(vacc)
            + f32x4_extract_lane::<2>(vacc)
            + f32x4_extract_lane::<3>(vacc);
        for &v in rem {
            s += exp_fast(v - max_val);
        }
        s
    };
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let sum = {
        let mut s = 0.0f32;
        for &v in x {
            s += exp_fast(v - max_val);
        }
        s
    };
    max_val + ln_fast(sum.max(1e-30))
}

/// Zipformer bypass blend in place: `src[i] = orig[i] + (src[i] - orig[i]) * scale[i]`.
#[inline]
pub fn bypass_inplace_f32(src: &mut [f32], orig: &[f32], scale: &[f32]) {
    let n = src.len().min(orig.len()).min(scale.len());
    let (sc, sr) = src[..n].as_chunks_mut::<4>();
    let (oc, or) = orig[..n].as_chunks::<4>();
    let (kc, kr) = scale[..n].as_chunks::<4>();
    let m = sc.len().min(oc.len()).min(kc.len());
    let (sc, oc, kc) = (&mut sc[..m], &oc[..m], &kc[..m]);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        for i in 0..m {
            let sv = f32x4(sc[i][0], sc[i][1], sc[i][2], sc[i][3]);
            let ov = f32x4(oc[i][0], oc[i][1], oc[i][2], oc[i][3]);
            let kv = f32x4(kc[i][0], kc[i][1], kc[i][2], kc[i][3]);
            store_v4(&mut sc[i], f32x4_add(ov, f32x4_mul(f32x4_sub(sv, ov), kv)));
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for i in 0..m {
            sc[i][0] = oc[i][0] + (sc[i][0] - oc[i][0]) * kc[i][0];
            sc[i][1] = oc[i][1] + (sc[i][1] - oc[i][1]) * kc[i][1];
            sc[i][2] = oc[i][2] + (sc[i][2] - oc[i][2]) * kc[i][2];
            sc[i][3] = oc[i][3] + (sc[i][3] - oc[i][3]) * kc[i][3];
        }
    }
    for ((s, &o), &k) in sr.iter_mut().zip(or.iter()).zip(kr.iter()) {
        *s = o + (*s - o) * k;
    }
}

/// 4-row x 1-frame register-tiled SIMD FP32 microkernel.
#[inline]
fn dot4x1_f32(w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32], x: &[f32]) -> [f32; 4] {
    let n = w0
        .len()
        .min(w1.len())
        .min(w2.len())
        .min(w3.len())
        .min(x.len());
    let (wc0, wr0) = w0[..n].as_chunks::<4>();
    let (wc1, wr1) = w1[..n].as_chunks::<4>();
    let (wc2, wr2) = w2[..n].as_chunks::<4>();
    let (wc3, wr3) = w3[..n].as_chunks::<4>();
    let (xc, xr) = x[..n].as_chunks::<4>();
    let m = wc0
        .len()
        .min(wc1.len())
        .min(wc2.len())
        .min(wc3.len())
        .min(xc.len());
    let (wc0, wc1, wc2, wc3, xc) = (&wc0[..m], &wc1[..m], &wc2[..m], &wc3[..m], &xc[..m]);

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let z = f32x4_splat(0.0);
        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
        for i in 0..m {
            let v = xc[i];
            let vx = f32x4(v[0], v[1], v[2], v[3]);
            let w = wc0[i];
            a0 = fma_x4(f32x4(w[0], w[1], w[2], w[3]), vx, a0);
            let w = wc1[i];
            a1 = fma_x4(f32x4(w[0], w[1], w[2], w[3]), vx, a1);
            let w = wc2[i];
            a2 = fma_x4(f32x4(w[0], w[1], w[2], w[3]), vx, a2);
            let w = wc3[i];
            a3 = fma_x4(f32x4(w[0], w[1], w[2], w[3]), vx, a3);
        }
        let hs = |v| {
            f32x4_extract_lane::<0>(v)
                + f32x4_extract_lane::<1>(v)
                + f32x4_extract_lane::<2>(v)
                + f32x4_extract_lane::<3>(v)
        };
        let mut out = [hs(a0), hs(a1), hs(a2), hs(a3)];
        let rm = wr0
            .len()
            .min(wr1.len())
            .min(wr2.len())
            .min(wr3.len())
            .min(xr.len());
        for i in 0..rm {
            let rx = xr[i];
            out[0] += wr0[i] * rx;
            out[1] += wr1[i] * rx;
            out[2] += wr2[i] * rx;
            out[3] += wr3[i] * rx;
        }
        out
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut acc = [[0.0f32; 4]; 4];
        for i in 0..m {
            let xv = xc[i];
            let wv = [wc0[i], wc1[i], wc2[i], wc3[i]];
            for r in 0..4 {
                for l in 0..4 {
                    acc[r][l] += wv[r][l] * xv[l];
                }
            }
        }
        let mut out = [
            (acc[0][0] + acc[0][1]) + (acc[0][2] + acc[0][3]),
            (acc[1][0] + acc[1][1]) + (acc[1][2] + acc[1][3]),
            (acc[2][0] + acc[2][1]) + (acc[2][2] + acc[2][3]),
            (acc[3][0] + acc[3][1]) + (acc[3][2] + acc[3][3]),
        ];
        let rm = wr0
            .len()
            .min(wr1.len())
            .min(wr2.len())
            .min(wr3.len())
            .min(xr.len());
        for i in 0..rm {
            let rx = xr[i];
            out[0] += wr0[i] * rx;
            out[1] += wr1[i] * rx;
            out[2] += wr2[i] * rx;
            out[3] += wr3[i] * rx;
        }
        out
    }
}

/// 1-row x 4-frame register-tiled SIMD FP32 microkernel.
#[inline]
fn dot1x4_f32(w: &[f32], x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32]) -> [f32; 4] {
    dot4x1_f32(x0, x1, x2, x3, w)
}

/// 4-frame x 4-row register-tiled SIMD FP32 microkernel.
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
    let n = w0
        .len()
        .min(w1.len())
        .min(w2.len())
        .min(w3.len())
        .min(x0.len())
        .min(x1.len())
        .min(x2.len())
        .min(x3.len());
    let (wc0, wr0) = w0[..n].as_chunks::<4>();
    let (wc1, wr1) = w1[..n].as_chunks::<4>();
    let (wc2, wr2) = w2[..n].as_chunks::<4>();
    let (wc3, wr3) = w3[..n].as_chunks::<4>();
    let (xc0, xr0) = x0[..n].as_chunks::<4>();
    let (xc1, xr1) = x1[..n].as_chunks::<4>();
    let (xc2, xr2) = x2[..n].as_chunks::<4>();
    let (xc3, xr3) = x3[..n].as_chunks::<4>();
    let m = wc0
        .len()
        .min(wc1.len())
        .min(wc2.len())
        .min(wc3.len())
        .min(xc0.len())
        .min(xc1.len())
        .min(xc2.len())
        .min(xc3.len());
    let (wc0, wc1, wc2, wc3) = (&wc0[..m], &wc1[..m], &wc2[..m], &wc3[..m]);
    let (xc0, xc1, xc2, xc3) = (&xc0[..m], &xc1[..m], &xc2[..m], &xc3[..m]);

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let z = f32x4_splat(0.0);
        let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
        let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
        let (mut a20, mut a21, mut a22, mut a23) = (z, z, z, z);
        let (mut a30, mut a31, mut a32, mut a33) = (z, z, z, z);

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
        let rm = wr0
            .len()
            .min(wr1.len())
            .min(wr2.len())
            .min(wr3.len())
            .min(xr0.len())
            .min(xr1.len())
            .min(xr2.len())
            .min(xr3.len());
        for i in 0..rm {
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
        let rm = wr0
            .len()
            .min(wr1.len())
            .min(wr2.len())
            .min(wr3.len())
            .min(xr0.len())
            .min(xr1.len())
            .min(xr2.len())
            .min(xr3.len());
        for i in 0..rm {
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

/// Matrix multiply `A (m x k) @ B^T (k x n)` where `b_rows` is stored row-major as `n x k`.
#[inline(never)]
#[must_use]
pub fn gemm_nt_f32(a: &[f32], m: usize, k: usize, b_rows: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    linear_f32_into(a, m, k, b_rows, n, None, &mut out);
    out
}

/// Matrix multiply `A (m x k) @ B^T (k x n)` into caller-provided `out (m x n)`.
#[inline(never)]
pub fn gemm_nt_f32_into(a: &[f32], m: usize, k: usize, b_rows: &[f32], n: usize, out: &mut [f32]) {
    linear_f32_into(a, m, k, b_rows, n, None, out);
}

/// Computes attention QK^T: `Q (tq x d) @ K^T (d x tk)` where `k_buf` has row stride `k_stride`
/// and head offset `k_off`.
#[inline(never)]
#[must_use]
pub fn gemm_attn_qk(
    q: &[f32],
    tq: usize,
    k_buf: &[f32],
    tk: usize,
    d: usize,
    k_stride: usize,
    k_off: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; tq * tk];
    if k_stride == d && k_off == 0 {
        linear_f32_into(q, tq, d, k_buf, tk, None, &mut out);
        return out;
    }
    for i in 0..tq {
        let qi = &q[i * d..(i + 1) * d];
        let orow = &mut out[i * tk..(i + 1) * tk];
        let mut j = 0usize;
        while j + 4 <= tk {
            let k0 = &k_buf[j * k_stride + k_off..j * k_stride + k_off + d];
            let k1 = &k_buf[(j + 1) * k_stride + k_off..(j + 1) * k_stride + k_off + d];
            let k2 = &k_buf[(j + 2) * k_stride + k_off..(j + 2) * k_stride + k_off + d];
            let k3 = &k_buf[(j + 3) * k_stride + k_off..(j + 3) * k_stride + k_off + d];
            let s = dot4x1_f32(k0, k1, k2, k3, qi);
            orow[j] = s[0];
            orow[j + 1] = s[1];
            orow[j + 2] = s[2];
            orow[j + 3] = s[3];
            j += 4;
        }
        while j < tk {
            let kj = &k_buf[j * k_stride + k_off..j * k_stride + k_off + d];
            orow[j] = dot_f32(qi, kj);
            j += 1;
        }
    }
    out
}

/// Computes attention WV: `weights (tq x tk) @ V (tk x vd)` where `v_buf` has row stride
/// `v_stride` and head offset `v_off`.
#[inline(never)]
#[must_use]
pub fn gemm_attn_wv(
    weights: &[f32],
    tq: usize,
    tk: usize,
    v_buf: &[f32],
    vd: usize,
    v_stride: usize,
    v_off: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; tq * vd];
    for i in 0..tq {
        let wrow = &weights[i * tk..(i + 1) * tk];
        let orow = &mut out[i * vd..(i + 1) * vd];
        for j in 0..tk {
            let w = wrow[j];
            if w != 0.0 {
                let vj = &v_buf[j * v_stride + v_off..j * v_stride + v_off + vd];
                axpy_f32(orow, vj, w);
            }
        }
    }
    out
}

// --------------------------------------------------------------------------- Linear & Quantized Weights

/// Native weight storage supporting FP32 (`kind = 0`), INT8/INT4 group-quantized (`kind = 1`),
/// and 4D-VQ / 4D-RVQ (`kind = 2`).
#[derive(Debug, Clone)]
pub enum Weight {
    /// Dense FP32 row-major matrix (`rows x cols`).
    F32 {
        /// Row-major FP32 weights (`rows * cols`).
        data: Vec<f32>,
        /// Output rows.
        rows: usize,
        /// Input columns.
        cols: usize,
    },
    /// Group-quantized INT8 row-major matrix (`kind = 1, bits = 8`).
    Int8 {
        /// Signed INT8 codes (`rows * row_pad`).
        q: Vec<i8>,
        /// Per-group scales (`rows * (row_pad / group)`).
        scales: Vec<f32>,
        /// Output rows.
        rows: usize,
        /// Unpadded input columns.
        cols: usize,
        /// Padded row width (multiple of `group`).
        row_pad: usize,
        /// Quantization group size.
        group: usize,
    },
    /// Group-quantized INT4 row-major matrix (`kind = 1, bits = 4`, `(q + 8)` lo/hi nibbles).
    Int4 {
        /// Packed 4-bit codes (`(rows * row_pad + 1) / 2`).
        packed: Vec<u8>,
        /// Per-group scales (`rows * (row_pad / group)`).
        scales: Vec<f32>,
        /// Output rows.
        rows: usize,
        /// Unpadded input columns.
        cols: usize,
        /// Padded row width (multiple of `group`).
        row_pad: usize,
        /// Quantization group size.
        group: usize,
    },
    /// 4D-VQ (`k2 = 0`, 2.0-bit) or 4D-RVQ (`k2 > 0`, 3.0-bit) matrix (`kind = 2`, TZF8).
    Vq4 {
        /// Primary 4D codebook (`k1` entries of `[f32; 4]`).
        c1: Vec<[f32; 4]>,
        /// Residual 4D codebook (`k2` entries of `[f32; 4]`, empty when `k2 == 0`).
        c2: Vec<[f32; 4]>,
        /// Primary indices (`rows * (row_pad / 4)` bytes).
        idx1: Vec<u8>,
        /// Packed 4-bit residual indices (empty when `k2 == 0`).
        idx2: Vec<u8>,
        /// Per-row (`group == 0`) or per-group scales (`rows * n_groups`).
        scales: Vec<f32>,
        /// Output rows.
        rows: usize,
        /// Unpadded input columns.
        cols: usize,
        /// Padded row width (multiple of `4` and `group`).
        row_pad: usize,
        /// Group size (`0` means per-row scaling).
        group: usize,
    },
}

impl Weight {
    /// Number of output rows.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. }
            | Self::Int8 { rows, .. }
            | Self::Int4 { rows, .. }
            | Self::Vq4 { rows, .. } => *rows,
        }
    }

    /// Number of input columns.
    #[inline]
    #[must_use]
    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. }
            | Self::Int8 { cols, .. }
            | Self::Int4 { cols, .. }
            | Self::Vq4 { cols, .. } => *cols,
        }
    }

    /// Decodes the entire weight matrix into dense FP32 storage (`Weight::F32`). Used at model
    /// load time for high-reuse projections (e.g. `joiner.output_linear` or small front-end convs)
    /// to eliminate repeated per-frame dequantization without increasing on-disk `.tzf` size.
    #[must_use]
    pub fn into_dense_f32(self) -> Self {
        match self {
            Self::F32 { .. } => self,
            other => {
                let rows = other.rows();
                let cols = other.cols();
                let mut data = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    other.decode_row_into(r, &mut data[r * cols..(r + 1) * cols]);
                }
                Self::F32 { data, rows, cols }
            }
        }
    }

    /// Decodes a single row `r` into `dst[..self.cols()]`.
    #[inline]
    pub fn decode_row_into(&self, r: usize, dst: &mut [f32]) {
        match self {
            Self::F32 { data, cols, .. } => {
                let c = *cols;
                dst[..c].copy_from_slice(&data[r * c..(r + 1) * c]);
            }
            Self::Int8 {
                q,
                scales,
                cols,
                row_pad,
                group,
                ..
            } => {
                decode_row_i8_fast(q, scales, r, *cols, *row_pad, *group, dst);
            }
            Self::Int4 {
                packed,
                scales,
                cols,
                row_pad,
                group,
                ..
            } => {
                decode_row_i4_fast(packed, scales, r, *cols, *row_pad, *group, dst);
            }
            Self::Vq4 {
                c1,
                c2,
                idx1,
                idx2,
                scales,
                cols,
                row_pad,
                group,
                ..
            } => {
                decode_row_vq4_fast(c1, c2, idx1, idx2, scales, r, *cols, *row_pad, *group, dst);
            }
        }
    }

    /// Computes `out (t x rows) = x (t x cols) @ W^T + bias`.
    #[inline(never)]
    pub fn apply_into(&self, x: &[f32], t: usize, bias: Option<&[f32]>, out: &mut [f32]) {
        match self {
            Self::F32 { data, rows, cols } => {
                linear_f32_into(x, t, *cols, data, *rows, bias, out);
            }
            Self::Int8 {
                q,
                scales,
                rows,
                cols,
                row_pad,
                group,
            } => {
                linear_i8_into(x, t, *cols, q, scales, *rows, *row_pad, *group, bias, out);
            }
            Self::Int4 {
                packed,
                scales,
                rows,
                cols,
                row_pad,
                group,
            } => {
                linear_i4_into(
                    x, t, *cols, packed, scales, *rows, *row_pad, *group, bias, out,
                );
            }
            Self::Vq4 {
                c1,
                c2,
                idx1,
                idx2,
                scales,
                rows,
                cols,
                row_pad,
                group,
            } => {
                linear_vq4_into(
                    x, t, *cols, c1, c2, idx1, idx2, scales, *rows, *row_pad, *group, bias, out,
                );
            }
        }
    }

    /// Computes `out (t x subset.len()) = x (t x cols) @ W[subset]^T + bias` without duplicating
    /// the underlying weight matrix (used for tied output embeddings + per-language vocab masks).
    #[inline(never)]
    pub fn apply_subset_into(
        &self,
        x: &[f32],
        t: usize,
        subset: &[u32],
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) {
        let out_n = subset.len();
        let cols = self.cols();
        if t == 0 || out_n == 0 {
            return;
        }
        if t >= 2 {
            let mut w_tile = vec![0.0f32; 4 * cols];
            let mut oi = 0usize;
            while oi + 4 <= out_n {
                let (w01, w23) = w_tile.split_at_mut(2 * cols);
                let (w0, w1) = w01.split_at_mut(cols);
                let (w2, w3) = w23.split_at_mut(cols);
                self.decode_row_into(subset[oi] as usize, w0);
                self.decode_row_into(subset[oi + 1] as usize, w1);
                self.decode_row_into(subset[oi + 2] as usize, w2);
                self.decode_row_into(subset[oi + 3] as usize, w3);
                sweep_4rows_f32(w0, w1, w2, w3, x, t, cols, oi, out_n, bias, out);
                oi += 4;
            }
            while oi < out_n {
                let w0 = &mut w_tile[..cols];
                self.decode_row_into(subset[oi] as usize, w0);
                sweep_1row_f32(w0, x, t, cols, oi, out_n, bias, out);
                oi += 1;
            }
            return;
        }
        let xf = &x[..cols];
        let of = &mut out[..out_n];
        for (oi, &row_u32) in subset.iter().enumerate() {
            let r = row_u32 as usize;
            let b = bias.map_or(0.0, |bv| bv[oi]);
            of[oi] = self.dot_row(r, xf) + b;
        }
    }

    /// Computes `out (t x cols) = x (t x rows) @ W` (transposed linear, zero extra weight copy).
    /// Used by `ZapStack::proj_t` so quantized `proj.weight` serves both downsample and upsample.
    #[inline(never)]
    pub fn apply_transposed_into(&self, x: &[f32], t: usize, out: &mut [f32]) {
        let rows = self.rows();
        let cols = self.cols();
        out[..t * cols].fill(0.0);
        match self {
            Self::F32 { data, .. } => {
                for frame in 0..t {
                    let xf = &x[frame * rows..(frame + 1) * rows];
                    let of = &mut out[frame * cols..(frame + 1) * cols];
                    for (r, &alpha) in xf.iter().enumerate() {
                        if alpha != 0.0 {
                            axpy_f32(of, &data[r * cols..(r + 1) * cols], alpha);
                        }
                    }
                }
            }
            Self::Int8 {
                q,
                scales,
                row_pad,
                group,
                ..
            } => {
                let g = *group;
                let n_groups = *row_pad / g;
                for frame in 0..t {
                    let xf = &x[frame * rows..(frame + 1) * rows];
                    let of = &mut out[frame * cols..(frame + 1) * cols];
                    for (r, &alpha) in xf.iter().enumerate() {
                        if alpha == 0.0 {
                            continue;
                        }
                        let q_row = &q[r * *row_pad..r * *row_pad + cols];
                        let s_row = &scales[r * n_groups..(r + 1) * n_groups];
                        for (gi, chunk) in q_row.chunks(g).enumerate() {
                            let a = alpha * s_row[gi];
                            let dst = &mut of[gi * g..gi * g + chunk.len()];
                            axpy_i8_f32(dst, chunk, a);
                        }
                    }
                }
            }
            Self::Int4 {
                packed,
                scales,
                row_pad,
                group,
                ..
            } => {
                let g = *group;
                let n_groups = *row_pad / g;
                for frame in 0..t {
                    let xf = &x[frame * rows..(frame + 1) * rows];
                    let of = &mut out[frame * cols..(frame + 1) * cols];
                    for (r, &alpha) in xf.iter().enumerate() {
                        if alpha == 0.0 {
                            continue;
                        }
                        let s_row = &scales[r * n_groups..(r + 1) * n_groups];
                        let row_off = r * *row_pad;
                        for (col, dst) in of.iter_mut().enumerate() {
                            let idx = row_off + col;
                            let byte = packed[idx >> 1];
                            let nib = if (idx & 1) == 0 {
                                (byte & 0x0f) as i32 - 8
                            } else {
                                (byte >> 4) as i32 - 8
                            };
                            *dst += alpha * (nib as f32) * s_row[col / g];
                        }
                    }
                }
            }
            Self::Vq4 {
                c1,
                c2,
                idx1,
                idx2,
                scales,
                row_pad,
                group,
                ..
            } => {
                let blocks_per_row = *row_pad / 4;
                let n_groups = row_pad.checked_div(*group).unwrap_or(1);
                let has_c2 = !c2.is_empty();
                for frame in 0..t {
                    let xf = &x[frame * rows..(frame + 1) * rows];
                    let of = &mut out[frame * cols..(frame + 1) * cols];
                    for (r, &alpha) in xf.iter().enumerate() {
                        if alpha == 0.0 {
                            continue;
                        }
                        let s_row = &scales[r * n_groups..(r + 1) * n_groups];
                        let b_off = r * blocks_per_row;
                        for blk in 0..blocks_per_row {
                            let col0 = blk * 4;
                            if col0 >= cols {
                                break;
                            }
                            let gi = b_off + blk;
                            let v1 = c1[usize::from(idx1[gi])];
                            let a = alpha * s_row[col0.checked_div(*group).unwrap_or(0)];
                            let w = if has_c2 {
                                let byte = idx2[gi >> 1];
                                let i2 = if (gi & 1) == 0 {
                                    usize::from(byte & 0x0f)
                                } else {
                                    usize::from(byte >> 4)
                                };
                                let v2 = c2[i2];
                                [v1[0] + v2[0], v1[1] + v2[1], v1[2] + v2[2], v1[3] + v2[3]]
                            } else {
                                v1
                            };
                            let take = (cols - col0).min(4);
                            for l in 0..take {
                                of[col0 + l] += a * w[l];
                            }
                        }
                    }
                }
            }
        }
    }

    /// Dot product of a single weight row `r` against input vector `x`.
    #[inline]
    #[must_use]
    pub fn dot_row(&self, r: usize, x: &[f32]) -> f32 {
        match self {
            Self::F32 { data, cols, .. } => dot_f32(&data[r * *cols..(r + 1) * *cols], x),
            Self::Int8 {
                q,
                scales,
                cols,
                row_pad,
                group,
                ..
            } => dot_row_i8(q, scales, r, *cols, *row_pad, *group, x),
            Self::Int4 {
                packed,
                scales,
                cols,
                row_pad,
                group,
                ..
            } => dot_row_i4(packed, scales, r, *cols, *row_pad, *group, x),
            Self::Vq4 {
                c1,
                c2,
                idx1,
                idx2,
                scales,
                cols,
                row_pad,
                group,
                ..
            } => dot_row_vq4(c1, c2, idx1, idx2, scales, r, *cols, *row_pad, *group, x),
        }
    }
}

/// Linear layer (`W x + b`) supporting FP32, INT8, INT4, and 4D-VQ/4D-RVQ weights.
#[derive(Debug, Clone)]
pub struct Linear {
    /// Weight matrix (`out_dim x in_dim`).
    pub w: Weight,
    /// Optional bias vector (`out_dim`).
    pub b: Option<Vec<f32>>,
}

impl Linear {
    /// Output dimension.
    #[inline]
    #[must_use]
    pub fn out_dim(&self) -> usize {
        self.w.rows()
    }

    /// Input dimension.
    #[inline]
    #[must_use]
    pub fn in_dim(&self) -> usize {
        self.w.cols()
    }

    /// Computes `out (t x out_dim) = x (t x in_dim) @ W^T + b`.
    #[inline]
    #[must_use]
    pub fn apply(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; t * self.out_dim()];
        self.w.apply_into(x, t, self.b.as_deref(), &mut out);
        out
    }

    /// Computes `out (t x out_dim) = x (t x in_dim) @ W^T + b` into a caller-provided buffer.
    #[inline]
    pub fn apply_into(&self, x: &[f32], t: usize, out: &mut [f32]) {
        self.w.apply_into(x, t, self.b.as_deref(), out);
    }
}

// --------------------------------------------------------------------------- Inner Linear Kernels

/// Sweeps 4 L1-resident FP32 weight rows across all `t_len` input frames using `dot4x4_f32`
/// and `dot4x1_f32`. Shared by FP32, INT8, INT4, and 4D-VQ/4D-RVQ tiled GEMM kernels.
#[inline]
#[allow(clippy::too_many_arguments)]
fn sweep_4rows_f32(
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
    x: &[f32],
    t_len: usize,
    cols: usize,
    r: usize,
    rows: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let (b0, b1, b2, b3) = match bias {
        Some(bv) => (bv[r], bv[r + 1], bv[r + 2], bv[r + 3]),
        None => (0.0, 0.0, 0.0, 0.0),
    };
    let mut t = 0usize;
    while t + 4 <= t_len {
        let x0 = &x[t * cols..(t + 1) * cols];
        let x1 = &x[(t + 1) * cols..(t + 2) * cols];
        let x2 = &x[(t + 2) * cols..(t + 3) * cols];
        let x3 = &x[(t + 3) * cols..(t + 4) * cols];
        let s = dot4x4_f32(w0, w1, w2, w3, x0, x1, x2, x3);
        let o0 = t * rows + r;
        let o1 = (t + 1) * rows + r;
        let o2 = (t + 2) * rows + r;
        let o3 = (t + 3) * rows + r;
        out[o0] = s[0][0] + b0;
        out[o0 + 1] = s[1][0] + b1;
        out[o0 + 2] = s[2][0] + b2;
        out[o0 + 3] = s[3][0] + b3;
        out[o1] = s[0][1] + b0;
        out[o1 + 1] = s[1][1] + b1;
        out[o1 + 2] = s[2][1] + b2;
        out[o1 + 3] = s[3][1] + b3;
        out[o2] = s[0][2] + b0;
        out[o2 + 1] = s[1][2] + b1;
        out[o2 + 2] = s[2][2] + b2;
        out[o2 + 3] = s[3][2] + b3;
        out[o3] = s[0][3] + b0;
        out[o3 + 1] = s[1][3] + b1;
        out[o3 + 2] = s[2][3] + b2;
        out[o3 + 3] = s[3][3] + b3;
        t += 4;
    }
    while t < t_len {
        let xt = &x[t * cols..(t + 1) * cols];
        let s = dot4x1_f32(w0, w1, w2, w3, xt);
        let ot = t * rows + r;
        out[ot] = s[0] + b0;
        out[ot + 1] = s[1] + b1;
        out[ot + 2] = s[2] + b2;
        out[ot + 3] = s[3] + b3;
        t += 1;
    }
}

/// Sweeps 1 L1-resident FP32 weight row across all `t_len` input frames.
#[inline]
#[allow(clippy::too_many_arguments)]
fn sweep_1row_f32(
    w0: &[f32],
    x: &[f32],
    t_len: usize,
    cols: usize,
    r: usize,
    rows: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let b = bias.map_or(0.0, |bv| bv[r]);
    let mut t = 0usize;
    while t + 4 <= t_len {
        let x0 = &x[t * cols..(t + 1) * cols];
        let x1 = &x[(t + 1) * cols..(t + 2) * cols];
        let x2 = &x[(t + 2) * cols..(t + 3) * cols];
        let x3 = &x[(t + 3) * cols..(t + 4) * cols];
        let s = dot1x4_f32(w0, x0, x1, x2, x3);
        out[t * rows + r] = s[0] + b;
        out[(t + 1) * rows + r] = s[1] + b;
        out[(t + 2) * rows + r] = s[2] + b;
        out[(t + 3) * rows + r] = s[3] + b;
        t += 4;
    }
    while t < t_len {
        let xt = &x[t * cols..(t + 1) * cols];
        out[t * rows + r] = dot_f32(w0, xt) + b;
        t += 1;
    }
}

fn linear_f32_into(
    x: &[f32],
    t_len: usize,
    in_dim: usize,
    w: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    if t_len == 0 || out_dim == 0 {
        return;
    }
    // Tile long sequences (e.g. ZipEmbed/ZapEmbed `t = 4180..35200`) into L1/L2-hot blocks of
    // 64 frames so both `x` and `out` stay cache-resident across the row sweep.
    const T_BLOCK: usize = 64;
    let mut t0 = 0usize;
    while t0 < t_len {
        let tb = (t_len - t0).min(T_BLOCK);
        let xb = &x[t0 * in_dim..(t0 + tb) * in_dim];
        let ob = &mut out[t0 * out_dim..(t0 + tb) * out_dim];
        let mut r = 0usize;
        while r + 4 <= out_dim {
            let w0 = &w[r * in_dim..(r + 1) * in_dim];
            let w1 = &w[(r + 1) * in_dim..(r + 2) * in_dim];
            let w2 = &w[(r + 2) * in_dim..(r + 3) * in_dim];
            let w3 = &w[(r + 3) * in_dim..(r + 4) * in_dim];
            sweep_4rows_f32(w0, w1, w2, w3, xb, tb, in_dim, r, out_dim, bias, ob);
            r += 4;
        }
        while r < out_dim {
            let wr = &w[r * in_dim..(r + 1) * in_dim];
            sweep_1row_f32(wr, xb, tb, in_dim, r, out_dim, bias, ob);
            r += 1;
        }
        t0 += tb;
    }
}

#[inline]
fn dot_i8_chunk(q: &[i8], x: &[f32]) -> f32 {
    let n = q.len().min(x.len());
    let (qc, qr) = q[..n].as_chunks::<4>();
    let (xc, xr) = x[..n].as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut acc = f32x4_splat(0.0);
        for (&qv, &xv) in qc.iter().zip(xc.iter()) {
            let vq = f32x4(
                f32::from(qv[0]),
                f32::from(qv[1]),
                f32::from(qv[2]),
                f32::from(qv[3]),
            );
            let vx = f32x4(xv[0], xv[1], xv[2], xv[3]);
            acc = f32x4_add(acc, f32x4_mul(vq, vx));
        }
        let mut sum = f32x4_extract_lane::<0>(acc)
            + f32x4_extract_lane::<1>(acc)
            + f32x4_extract_lane::<2>(acc)
            + f32x4_extract_lane::<3>(acc);
        for (&qv, &xv) in qr.iter().zip(xr.iter()) {
            sum += f32::from(qv) * xv;
        }
        sum
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut s = [0.0f32; 4];
        for (qv, xv) in qc.iter().zip(xc.iter()) {
            s[0] += f32::from(qv[0]) * xv[0];
            s[1] += f32::from(qv[1]) * xv[1];
            s[2] += f32::from(qv[2]) * xv[2];
            s[3] += f32::from(qv[3]) * xv[3];
        }
        let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
        for (&qv, &xv) in qr.iter().zip(xr.iter()) {
            sum += f32::from(qv) * xv;
        }
        sum
    }
}

#[inline]
fn axpy_i8_f32(dst: &mut [f32], q: &[i8], alpha: f32) {
    let n = dst.len().min(q.len());
    let (dc, dr) = dst[..n].as_chunks_mut::<4>();
    let (qc, qr) = q[..n].as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let av = f32x4_splat(alpha);
        for (d, qv) in dc.iter_mut().zip(qc.iter()) {
            let dv = f32x4(d[0], d[1], d[2], d[3]);
            let vq = f32x4(
                f32::from(qv[0]),
                f32::from(qv[1]),
                f32::from(qv[2]),
                f32::from(qv[3]),
            );
            let r = f32x4_add(dv, f32x4_mul(av, vq));
            d[0] = f32x4_extract_lane::<0>(r);
            d[1] = f32x4_extract_lane::<1>(r);
            d[2] = f32x4_extract_lane::<2>(r);
            d[3] = f32x4_extract_lane::<3>(r);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (d, qv) in dc.iter_mut().zip(qc.iter()) {
            d[0] += alpha * f32::from(qv[0]);
            d[1] += alpha * f32::from(qv[1]);
            d[2] += alpha * f32::from(qv[2]);
            d[3] += alpha * f32::from(qv[3]);
        }
    }
    for (d, &qv) in dr.iter_mut().zip(qr.iter()) {
        *d += alpha * f32::from(qv);
    }
}

#[inline]
fn dot_row_i8(
    q: &[i8],
    scales: &[f32],
    r: usize,
    cols: usize,
    row_pad: usize,
    group: usize,
    x: &[f32],
) -> f32 {
    let n_groups = row_pad / group;
    let q_row = &q[r * row_pad..r * row_pad + cols];
    let s_row = &scales[r * n_groups..(r + 1) * n_groups];
    let mut sum = 0.0f32;
    for (gi, (qc, xc)) in q_row.chunks(group).zip(x[..cols].chunks(group)).enumerate() {
        sum += dot_i8_chunk(qc, xc) * s_row[gi];
    }
    sum
}

#[inline]
fn decode_row_i8_fast(
    q: &[i8],
    scales: &[f32],
    r: usize,
    cols: usize,
    row_pad: usize,
    group: usize,
    dst: &mut [f32],
) {
    let n_groups = row_pad / group;
    let q_row = &q[r * row_pad..r * row_pad + cols];
    let s_row = &scales[r * n_groups..(r + 1) * n_groups];
    let mut c0 = 0usize;
    let mut gi = 0usize;
    while c0 < cols {
        let c1 = (c0 + group).min(cols);
        let s = s_row[gi];
        let (qc, qr) = q_row[c0..c1].as_chunks::<4>();
        let (dc, dr) = dst[c0..c1].as_chunks_mut::<4>();
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let vs = f32x4_splat(s);
            for (d, qv) in dc.iter_mut().zip(qc.iter()) {
                let vq = f32x4_convert_i32x4(i32x4(
                    i32::from(qv[0]),
                    i32::from(qv[1]),
                    i32::from(qv[2]),
                    i32::from(qv[3]),
                ));
                store_v4(d, f32x4_mul(vq, vs));
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            for (d, qv) in dc.iter_mut().zip(qc.iter()) {
                d[0] = f32::from(qv[0]) * s;
                d[1] = f32::from(qv[1]) * s;
                d[2] = f32::from(qv[2]) * s;
                d[3] = f32::from(qv[3]) * s;
            }
        }
        for (d, &qv) in dr.iter_mut().zip(qr.iter()) {
            *d = f32::from(qv) * s;
        }
        c0 = c1;
        gi += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn linear_i8_into(
    x: &[f32],
    t_len: usize,
    cols: usize,
    q: &[i8],
    scales: &[f32],
    rows: usize,
    row_pad: usize,
    group: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    if t_len == 0 {
        return;
    }
    if t_len == 1 {
        let mut r = 0usize;
        let mut w_tile = vec![0.0f32; 4 * cols];
        while r + 4 <= rows {
            let (w01, w23) = w_tile.split_at_mut(2 * cols);
            let (w0, w1) = w01.split_at_mut(cols);
            let (w2, w3) = w23.split_at_mut(cols);
            decode_row_i8_fast(q, scales, r, cols, row_pad, group, w0);
            decode_row_i8_fast(q, scales, r + 1, cols, row_pad, group, w1);
            decode_row_i8_fast(q, scales, r + 2, cols, row_pad, group, w2);
            decode_row_i8_fast(q, scales, r + 3, cols, row_pad, group, w3);
            let s = dot4x1_f32(w0, w1, w2, w3, &x[..cols]);
            for dr in 0..4 {
                let b = bias.map_or(0.0, |bv| bv[r + dr]);
                out[r + dr] = s[dr] + b;
            }
            r += 4;
        }
        while r < rows {
            let b = bias.map_or(0.0, |bv| bv[r]);
            out[r] = dot_row_i8(q, scales, r, cols, row_pad, group, &x[..cols]) + b;
            r += 1;
        }
        return;
    }

    // Row-outer L1-tiled GEMM: decode 4 rows ONCE and sweep across all `t_len` frames with 4x4 SIMD.
    let mut w_tile = vec![0.0f32; 4 * cols];
    let mut r = 0usize;
    while r + 4 <= rows {
        let (w01, w23) = w_tile.split_at_mut(2 * cols);
        let (w0, w1) = w01.split_at_mut(cols);
        let (w2, w3) = w23.split_at_mut(cols);
        decode_row_i8_fast(q, scales, r, cols, row_pad, group, w0);
        decode_row_i8_fast(q, scales, r + 1, cols, row_pad, group, w1);
        decode_row_i8_fast(q, scales, r + 2, cols, row_pad, group, w2);
        decode_row_i8_fast(q, scales, r + 3, cols, row_pad, group, w3);
        sweep_4rows_f32(w0, w1, w2, w3, x, t_len, cols, r, rows, bias, out);
        r += 4;
    }
    while r < rows {
        let w0 = &mut w_tile[..cols];
        decode_row_i8_fast(q, scales, r, cols, row_pad, group, w0);
        sweep_1row_f32(w0, x, t_len, cols, r, rows, bias, out);
        r += 1;
    }
}

#[inline]
fn dot_row_i4(
    packed: &[u8],
    scales: &[f32],
    r: usize,
    cols: usize,
    row_pad: usize,
    group: usize,
    x: &[f32],
) -> f32 {
    let n_groups = row_pad / group;
    let s_row = &scales[r * n_groups..(r + 1) * n_groups];
    let row_off = r * row_pad;
    let mut total = 0.0f32;
    let mut c0 = 0usize;
    let mut gi = 0usize;
    while c0 < cols {
        let c1 = (c0 + group).min(cols);
        let s = s_row[gi];
        let mut gsum = 0.0f32;
        if ((row_off + c0) & 1) == 0 {
            let mut c = c0;
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                let mut acc = f32x4_splat(0.0);
                while c + 4 <= c1 {
                    let b0 = packed[(row_off + c) >> 1];
                    let b1 = packed[(row_off + c + 2) >> 1];
                    let vq = f32x4(
                        ((b0 & 0x0f) as i32 - 8) as f32,
                        ((b0 >> 4) as i32 - 8) as f32,
                        ((b1 & 0x0f) as i32 - 8) as f32,
                        ((b1 >> 4) as i32 - 8) as f32,
                    );
                    let vx = f32x4(x[c], x[c + 1], x[c + 2], x[c + 3]);
                    acc = f32x4_add(acc, f32x4_mul(vq, vx));
                    c += 4;
                }
                gsum = f32x4_extract_lane::<0>(acc)
                    + f32x4_extract_lane::<1>(acc)
                    + f32x4_extract_lane::<2>(acc)
                    + f32x4_extract_lane::<3>(acc);
            }
            while c + 2 <= c1 {
                let b = packed[(row_off + c) >> 1];
                gsum += (((b & 0x0f) as i32 - 8) as f32) * x[c]
                    + (((b >> 4) as i32 - 8) as f32) * x[c + 1];
                c += 2;
            }
            if c < c1 {
                let b = packed[(row_off + c) >> 1];
                gsum += (((b & 0x0f) as i32 - 8) as f32) * x[c];
            }
        } else {
            for (c, &xv) in x[c0..c1].iter().enumerate() {
                let idx = row_off + c0 + c;
                let byte = packed[idx >> 1];
                let nib = if (idx & 1) == 0 {
                    (byte & 0x0f) as i32 - 8
                } else {
                    (byte >> 4) as i32 - 8
                };
                gsum += (nib as f32) * xv;
            }
        }
        total += gsum * s;
        c0 = c1;
        gi += 1;
    }
    total
}

#[inline]
fn decode_row_i4_fast(
    packed: &[u8],
    scales: &[f32],
    r: usize,
    cols: usize,
    row_pad: usize,
    group: usize,
    dst: &mut [f32],
) {
    let n_groups = row_pad / group;
    let s_row = &scales[r * n_groups..(r + 1) * n_groups];
    let row_off = r * row_pad;
    let mut c0 = 0usize;
    let mut gi = 0usize;
    while c0 < cols {
        let c1 = (c0 + group).min(cols);
        let s = s_row[gi];
        if ((row_off + c0) & 1) == 0 {
            let mut c = c0;
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                let vs = f32x4_splat(s);
                let v8 = i32x4_splat(8);
                let n4 = (c1 - c0) / 4;
                let byte_off = (row_off + c0) >> 1;
                let p_slice = &packed[byte_off..byte_off + n4 * 2];
                let d_slice = &mut dst[c0..c0 + n4 * 4];
                let (dc, _) = d_slice.as_chunks_mut::<4>();
                for (i, d) in dc.iter_mut().enumerate() {
                    let b0 = p_slice[2 * i];
                    let b1 = p_slice[2 * i + 1];
                    let q4 = i32x4_sub(
                        i32x4(
                            i32::from(b0 & 0x0f),
                            i32::from(b0 >> 4),
                            i32::from(b1 & 0x0f),
                            i32::from(b1 >> 4),
                        ),
                        v8,
                    );
                    store_v4(d, f32x4_mul(f32x4_convert_i32x4(q4), vs));
                }
                c += n4 * 4;
            }
            while c + 2 <= c1 {
                let b = packed[(row_off + c) >> 1];
                dst[c] = ((i32::from(b & 0x0f) - 8) as f32) * s;
                dst[c + 1] = ((i32::from(b >> 4) - 8) as f32) * s;
                c += 2;
            }
            if c < c1 {
                let b = packed[(row_off + c) >> 1];
                dst[c] = ((i32::from(b & 0x0f) - 8) as f32) * s;
            }
        } else {
            for (j, d) in dst[c0..c1].iter_mut().enumerate() {
                let idx = row_off + c0 + j;
                let byte = packed[idx >> 1];
                let nib = if (idx & 1) == 0 {
                    i32::from(byte & 0x0f) - 8
                } else {
                    i32::from(byte >> 4) - 8
                };
                *d = (nib as f32) * s;
            }
        }
        c0 = c1;
        gi += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn linear_i4_into(
    x: &[f32],
    t_len: usize,
    cols: usize,
    packed: &[u8],
    scales: &[f32],
    rows: usize,
    row_pad: usize,
    group: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    if t_len == 0 {
        return;
    }
    if t_len == 1 {
        let mut r = 0usize;
        let mut w_tile = vec![0.0f32; 4 * cols];
        while r + 4 <= rows {
            let (w01, w23) = w_tile.split_at_mut(2 * cols);
            let (w0, w1) = w01.split_at_mut(cols);
            let (w2, w3) = w23.split_at_mut(cols);
            decode_row_i4_fast(packed, scales, r, cols, row_pad, group, w0);
            decode_row_i4_fast(packed, scales, r + 1, cols, row_pad, group, w1);
            decode_row_i4_fast(packed, scales, r + 2, cols, row_pad, group, w2);
            decode_row_i4_fast(packed, scales, r + 3, cols, row_pad, group, w3);
            let s = dot4x1_f32(w0, w1, w2, w3, &x[..cols]);
            for dr in 0..4 {
                let b = bias.map_or(0.0, |bv| bv[r + dr]);
                out[r + dr] = s[dr] + b;
            }
            r += 4;
        }
        while r < rows {
            let b = bias.map_or(0.0, |bv| bv[r]);
            out[r] = dot_row_i4(packed, scales, r, cols, row_pad, group, &x[..cols]) + b;
            r += 1;
        }
        return;
    }

    // Row-outer L1-tiled GEMM: decode 4 INT4 rows ONCE and sweep across all `t_len` frames with 4x4 SIMD.
    let mut w_tile = vec![0.0f32; 4 * cols];
    let mut r = 0usize;
    while r + 4 <= rows {
        let (w01, w23) = w_tile.split_at_mut(2 * cols);
        let (w0, w1) = w01.split_at_mut(cols);
        let (w2, w3) = w23.split_at_mut(cols);
        decode_row_i4_fast(packed, scales, r, cols, row_pad, group, w0);
        decode_row_i4_fast(packed, scales, r + 1, cols, row_pad, group, w1);
        decode_row_i4_fast(packed, scales, r + 2, cols, row_pad, group, w2);
        decode_row_i4_fast(packed, scales, r + 3, cols, row_pad, group, w3);
        sweep_4rows_f32(w0, w1, w2, w3, x, t_len, cols, r, rows, bias, out);
        r += 4;
    }
    while r < rows {
        let w0 = &mut w_tile[..cols];
        decode_row_i4_fast(packed, scales, r, cols, row_pad, group, w0);
        sweep_1row_f32(w0, x, t_len, cols, r, rows, bias, out);
        r += 1;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dot_row_vq4(
    c1: &[[f32; 4]],
    c2: &[[f32; 4]],
    idx1: &[u8],
    idx2: &[u8],
    scales: &[f32],
    r: usize,
    cols: usize,
    row_pad: usize,
    group: usize,
    x: &[f32],
) -> f32 {
    let blocks_per_row = row_pad / 4;
    let n_groups = row_pad.checked_div(group).unwrap_or(1);
    let s_row = &scales[r * n_groups..(r + 1) * n_groups];
    let b_off = r * blocks_per_row;
    let has_c2 = !c2.is_empty();
    let full_blocks = cols / 4;

    if group == 0 {
        let mut sum = dot_vq4_blocks(c1, c2, idx1, idx2, b_off, 0, full_blocks, has_c2, x);
        let col0 = full_blocks * 4;
        if col0 < cols {
            sum += dot_vq4_tail(
                c1,
                c2,
                idx1,
                idx2,
                b_off + full_blocks,
                has_c2,
                &x[col0..cols],
            );
        }
        return sum * s_row[0];
    }

    let blocks_per_group = group / 4;
    let mut total = 0.0f32;
    let mut blk = 0usize;
    let mut gi = 0usize;
    while blk < blocks_per_row && blk * 4 < cols {
        let blk_end = (blk + blocks_per_group).min(full_blocks);
        let mut gsum = if blk < blk_end {
            dot_vq4_blocks(c1, c2, idx1, idx2, b_off, blk, blk_end, has_c2, x)
        } else {
            0.0
        };
        let next_blk = (blk + blocks_per_group).min(blocks_per_row);
        if blk_end < next_blk && blk_end * 4 < cols {
            let col0 = blk_end * 4;
            gsum += dot_vq4_tail(c1, c2, idx1, idx2, b_off + blk_end, has_c2, &x[col0..cols]);
        }
        total += gsum * s_row[gi];
        blk = next_blk;
        gi += 1;
    }
    total
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dot_vq4_blocks(
    c1: &[[f32; 4]],
    c2: &[[f32; 4]],
    idx1: &[u8],
    idx2: &[u8],
    b_off: usize,
    blk_start: usize,
    blk_end: usize,
    has_c2: bool,
    x: &[f32],
) -> f32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut acc = f32x4_splat(0.0);
        if has_c2 {
            for blk in blk_start..blk_end {
                let gi = b_off + blk;
                let v1 = c1[usize::from(idx1[gi])];
                let byte = idx2[gi >> 1];
                let i2 = if (gi & 1) == 0 {
                    usize::from(byte & 0x0f)
                } else {
                    usize::from(byte >> 4)
                };
                let v2 = c2[i2];
                let vw = f32x4_add(
                    f32x4(v1[0], v1[1], v1[2], v1[3]),
                    f32x4(v2[0], v2[1], v2[2], v2[3]),
                );
                let c = blk * 4;
                let vx = f32x4(x[c], x[c + 1], x[c + 2], x[c + 3]);
                acc = f32x4_add(acc, f32x4_mul(vw, vx));
            }
        } else {
            for blk in blk_start..blk_end {
                let gi = b_off + blk;
                let v1 = c1[usize::from(idx1[gi])];
                let vw = f32x4(v1[0], v1[1], v1[2], v1[3]);
                let c = blk * 4;
                let vx = f32x4(x[c], x[c + 1], x[c + 2], x[c + 3]);
                acc = f32x4_add(acc, f32x4_mul(vw, vx));
            }
        }
        f32x4_extract_lane::<0>(acc)
            + f32x4_extract_lane::<1>(acc)
            + f32x4_extract_lane::<2>(acc)
            + f32x4_extract_lane::<3>(acc)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut s = [0.0f32; 4];
        if has_c2 {
            for blk in blk_start..blk_end {
                let gi = b_off + blk;
                let v1 = c1[usize::from(idx1[gi])];
                let byte = idx2[gi >> 1];
                let i2 = if (gi & 1) == 0 {
                    usize::from(byte & 0x0f)
                } else {
                    usize::from(byte >> 4)
                };
                let v2 = c2[i2];
                let c = blk * 4;
                s[0] += (v1[0] + v2[0]) * x[c];
                s[1] += (v1[1] + v2[1]) * x[c + 1];
                s[2] += (v1[2] + v2[2]) * x[c + 2];
                s[3] += (v1[3] + v2[3]) * x[c + 3];
            }
        } else {
            for blk in blk_start..blk_end {
                let gi = b_off + blk;
                let v1 = c1[usize::from(idx1[gi])];
                let c = blk * 4;
                s[0] += v1[0] * x[c];
                s[1] += v1[1] * x[c + 1];
                s[2] += v1[2] * x[c + 2];
                s[3] += v1[3] * x[c + 3];
            }
        }
        (s[0] + s[1]) + (s[2] + s[3])
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn decode_vq4_range(
    c1: &[[f32; 4]],
    c2: &[[f32; 4]],
    idx1: &[u8],
    idx2: &[u8],
    b_off: usize,
    blk_start: usize,
    blk_end: usize,
    has_c2: bool,
    scale: f32,
    dst: &mut [f32],
) {
    let n = blk_end - blk_start;
    let (dc, _) = dst[blk_start * 4..blk_end * 4].as_chunks_mut::<4>();
    let i1 = &idx1[b_off + blk_start..b_off + blk_end];

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let vs = f32x4_splat(scale);

    if has_c2 {
        let g0 = b_off + blk_start;
        let mut i = 0usize;
        if (g0 & 1) == 0 {
            let i2 = &idx2[g0 >> 1..(g0 + n + 1) >> 1];
            while i + 2 <= n {
                let byte = i2[i >> 1];
                let a1 = c1[usize::from(i1[i])];
                let a2 = c2[usize::from(byte & 0x0f)];
                let b1 = c1[usize::from(i1[i + 1])];
                let b2 = c2[usize::from(byte >> 4)];
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                {
                    let va = f32x4_mul(
                        f32x4_add(
                            f32x4(a1[0], a1[1], a1[2], a1[3]),
                            f32x4(a2[0], a2[1], a2[2], a2[3]),
                        ),
                        vs,
                    );
                    let vb = f32x4_mul(
                        f32x4_add(
                            f32x4(b1[0], b1[1], b1[2], b1[3]),
                            f32x4(b2[0], b2[1], b2[2], b2[3]),
                        ),
                        vs,
                    );
                    store_v4(&mut dc[i], va);
                    store_v4(&mut dc[i + 1], vb);
                }
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                {
                    dc[i] = [
                        (a1[0] + a2[0]) * scale,
                        (a1[1] + a2[1]) * scale,
                        (a1[2] + a2[2]) * scale,
                        (a1[3] + a2[3]) * scale,
                    ];
                    dc[i + 1] = [
                        (b1[0] + b2[0]) * scale,
                        (b1[1] + b2[1]) * scale,
                        (b1[2] + b2[2]) * scale,
                        (b1[3] + b2[3]) * scale,
                    ];
                }
                i += 2;
            }
        }
        while i < n {
            let gi = g0 + i;
            let a1 = c1[usize::from(i1[i])];
            let byte = idx2[gi >> 1];
            let i2 = if (gi & 1) == 0 {
                usize::from(byte & 0x0f)
            } else {
                usize::from(byte >> 4)
            };
            let a2 = c2[i2];
            dc[i] = [
                (a1[0] + a2[0]) * scale,
                (a1[1] + a2[1]) * scale,
                (a1[2] + a2[2]) * scale,
                (a1[3] + a2[3]) * scale,
            ];
            i += 1;
        }
    } else {
        for (d, &code) in dc.iter_mut().zip(i1.iter()) {
            let a1 = c1[usize::from(code)];
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                store_v4(d, f32x4_mul(f32x4(a1[0], a1[1], a1[2], a1[3]), vs));
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                *d = [a1[0] * scale, a1[1] * scale, a1[2] * scale, a1[3] * scale];
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn decode_vq4_tail(
    c1: &[[f32; 4]],
    c2: &[[f32; 4]],
    idx1: &[u8],
    idx2: &[u8],
    gi: usize,
    has_c2: bool,
    scale: f32,
    dst: &mut [f32],
) {
    let v1 = c1[usize::from(idx1[gi])];
    let w = if has_c2 {
        let byte = idx2[gi >> 1];
        let i2 = if (gi & 1) == 0 {
            usize::from(byte & 0x0f)
        } else {
            usize::from(byte >> 4)
        };
        let v2 = c2[i2];
        [
            (v1[0] + v2[0]) * scale,
            (v1[1] + v2[1]) * scale,
            (v1[2] + v2[2]) * scale,
            (v1[3] + v2[3]) * scale,
        ]
    } else {
        [v1[0] * scale, v1[1] * scale, v1[2] * scale, v1[3] * scale]
    };
    let take = dst.len().min(4);
    dst[..take].copy_from_slice(&w[..take]);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn decode_row_vq4_fast(
    c1: &[[f32; 4]],
    c2: &[[f32; 4]],
    idx1: &[u8],
    idx2: &[u8],
    scales: &[f32],
    r: usize,
    cols: usize,
    row_pad: usize,
    group: usize,
    dst: &mut [f32],
) {
    let blocks_per_row = row_pad / 4;
    let n_groups = row_pad.checked_div(group).unwrap_or(1);
    let s_row = &scales[r * n_groups..(r + 1) * n_groups];
    let b_off = r * blocks_per_row;
    let has_c2 = !c2.is_empty();
    let full_blocks = cols / 4;

    if group == 0 {
        let s = s_row[0];
        if full_blocks > 0 {
            decode_vq4_range(c1, c2, idx1, idx2, b_off, 0, full_blocks, has_c2, s, dst);
        }
        let col0 = full_blocks * 4;
        if col0 < cols {
            decode_vq4_tail(
                c1,
                c2,
                idx1,
                idx2,
                b_off + full_blocks,
                has_c2,
                s,
                &mut dst[col0..cols],
            );
        }
        return;
    }

    let blocks_per_group = group / 4;
    let mut blk = 0usize;
    let mut gi = 0usize;
    while blk < blocks_per_row && blk * 4 < cols {
        let s = s_row[gi];
        let blk_end = (blk + blocks_per_group).min(full_blocks);
        if blk < blk_end {
            decode_vq4_range(c1, c2, idx1, idx2, b_off, blk, blk_end, has_c2, s, dst);
        }
        let next_blk = (blk + blocks_per_group).min(blocks_per_row);
        if blk_end < next_blk && blk_end * 4 < cols {
            let col0 = blk_end * 4;
            decode_vq4_tail(
                c1,
                c2,
                idx1,
                idx2,
                b_off + blk_end,
                has_c2,
                s,
                &mut dst[col0..cols],
            );
        }
        blk = next_blk;
        gi += 1;
    }
}

#[inline]
fn dot_vq4_tail(
    c1: &[[f32; 4]],
    c2: &[[f32; 4]],
    idx1: &[u8],
    idx2: &[u8],
    gi: usize,
    has_c2: bool,
    x_rem: &[f32],
) -> f32 {
    let v1 = c1[usize::from(idx1[gi])];
    let w = if has_c2 {
        let byte = idx2[gi >> 1];
        let i2 = if (gi & 1) == 0 {
            usize::from(byte & 0x0f)
        } else {
            usize::from(byte >> 4)
        };
        let v2 = c2[i2];
        [v1[0] + v2[0], v1[1] + v2[1], v1[2] + v2[2], v1[3] + v2[3]]
    } else {
        v1
    };
    let mut sum = 0.0f32;
    for (l, &xv) in x_rem.iter().enumerate() {
        sum += w[l] * xv;
    }
    sum
}

/// Fused 4-row x 1-frame SIMD128 4D-VQ/4D-RVQ dot product for `group == 0` (zero scratchpad,
/// 4.25 KiB L1-resident codebooks, 2-block branchless nibble unpacking, 4x less `x` bandwidth).
#[inline]
#[allow(clippy::too_many_arguments)]
fn dot4x1_vq4_g0(
    c1: &[[f32; 4]],
    c2: &[[f32; 4]],
    idx1: &[u8],
    idx2: &[u8],
    b0: usize,
    b1: usize,
    b2: usize,
    b3: usize,
    full_blocks: usize,
    has_c2: bool,
    xc: &[[f32; 4]],
) -> [f32; 4] {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let z = f32x4_splat(0.0);
        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
        let i1_0 = &idx1[b0..b0 + full_blocks];
        let i1_1 = &idx1[b1..b1 + full_blocks];
        let i1_2 = &idx1[b2..b2 + full_blocks];
        let i1_3 = &idx1[b3..b3 + full_blocks];
        let m = full_blocks
            .min(xc.len())
            .min(i1_0.len())
            .min(i1_1.len())
            .min(i1_2.len())
            .min(i1_3.len());
        let xc = &xc[..m];
        if has_c2 {
            let mut blk = 0usize;
            if ((b0 | b1 | b2 | b3) & 1) == 0 {
                let i2_0 = &idx2[b0 >> 1..(b0 + m + 1) >> 1];
                let i2_1 = &idx2[b1 >> 1..(b1 + m + 1) >> 1];
                let i2_2 = &idx2[b2 >> 1..(b2 + m + 1) >> 1];
                let i2_3 = &idx2[b3 >> 1..(b3 + m + 1) >> 1];
                while blk + 2 <= m {
                    let xv0 = xc[blk];
                    let vx0 = f32x4(xv0[0], xv0[1], xv0[2], xv0[3]);
                    let xv1 = xc[blk + 1];
                    let vx1 = f32x4(xv1[0], xv1[1], xv1[2], xv1[3]);
                    let bi = blk >> 1;

                    let byte = i2_0[bi];
                    let u = c1[usize::from(i1_0[blk])];
                    let v = c2[usize::from(byte & 0x0f)];
                    let w = f32x4_add(f32x4(u[0], u[1], u[2], u[3]), f32x4(v[0], v[1], v[2], v[3]));
                    a0 = fma_x4(w, vx0, a0);
                    let u = c1[usize::from(i1_0[blk + 1])];
                    let v = c2[usize::from(byte >> 4)];
                    let w = f32x4_add(f32x4(u[0], u[1], u[2], u[3]), f32x4(v[0], v[1], v[2], v[3]));
                    a0 = fma_x4(w, vx1, a0);

                    let byte = i2_1[bi];
                    let u = c1[usize::from(i1_1[blk])];
                    let v = c2[usize::from(byte & 0x0f)];
                    let w = f32x4_add(f32x4(u[0], u[1], u[2], u[3]), f32x4(v[0], v[1], v[2], v[3]));
                    a1 = fma_x4(w, vx0, a1);
                    let u = c1[usize::from(i1_1[blk + 1])];
                    let v = c2[usize::from(byte >> 4)];
                    let w = f32x4_add(f32x4(u[0], u[1], u[2], u[3]), f32x4(v[0], v[1], v[2], v[3]));
                    a1 = fma_x4(w, vx1, a1);

                    let byte = i2_2[bi];
                    let u = c1[usize::from(i1_2[blk])];
                    let v = c2[usize::from(byte & 0x0f)];
                    let w = f32x4_add(f32x4(u[0], u[1], u[2], u[3]), f32x4(v[0], v[1], v[2], v[3]));
                    a2 = fma_x4(w, vx0, a2);
                    let u = c1[usize::from(i1_2[blk + 1])];
                    let v = c2[usize::from(byte >> 4)];
                    let w = f32x4_add(f32x4(u[0], u[1], u[2], u[3]), f32x4(v[0], v[1], v[2], v[3]));
                    a2 = fma_x4(w, vx1, a2);

                    let byte = i2_3[bi];
                    let u = c1[usize::from(i1_3[blk])];
                    let v = c2[usize::from(byte & 0x0f)];
                    let w = f32x4_add(f32x4(u[0], u[1], u[2], u[3]), f32x4(v[0], v[1], v[2], v[3]));
                    a3 = fma_x4(w, vx0, a3);
                    let u = c1[usize::from(i1_3[blk + 1])];
                    let v = c2[usize::from(byte >> 4)];
                    let w = f32x4_add(f32x4(u[0], u[1], u[2], u[3]), f32x4(v[0], v[1], v[2], v[3]));
                    a3 = fma_x4(w, vx1, a3);

                    blk += 2;
                }
            }
            while blk < m {
                let xv = xc[blk];
                let vx = f32x4(xv[0], xv[1], xv[2], xv[3]);
                for (acc, (bi_off, i1_row)) in [
                    (&mut a0, (b0, i1_0)),
                    (&mut a1, (b1, i1_1)),
                    (&mut a2, (b2, i1_2)),
                    (&mut a3, (b3, i1_3)),
                ] {
                    let gi = bi_off + blk;
                    let u = c1[usize::from(i1_row[blk])];
                    let byte = idx2[gi >> 1];
                    let v = c2[if (gi & 1) == 0 {
                        usize::from(byte & 0x0f)
                    } else {
                        usize::from(byte >> 4)
                    }];
                    let w = f32x4_add(f32x4(u[0], u[1], u[2], u[3]), f32x4(v[0], v[1], v[2], v[3]));
                    *acc = f32x4_add(*acc, f32x4_mul(w, vx));
                }
                blk += 1;
            }
        } else {
            for blk in 0..m {
                let xv = xc[blk];
                let vx = f32x4(xv[0], xv[1], xv[2], xv[3]);
                let u = c1[usize::from(i1_0[blk])];
                a0 = f32x4_add(a0, f32x4_mul(f32x4(u[0], u[1], u[2], u[3]), vx));
                let u = c1[usize::from(i1_1[blk])];
                a1 = f32x4_add(a1, f32x4_mul(f32x4(u[0], u[1], u[2], u[3]), vx));
                let u = c1[usize::from(i1_2[blk])];
                a2 = f32x4_add(a2, f32x4_mul(f32x4(u[0], u[1], u[2], u[3]), vx));
                let u = c1[usize::from(i1_3[blk])];
                a3 = f32x4_add(a3, f32x4_mul(f32x4(u[0], u[1], u[2], u[3]), vx));
            }
        }
        let hs = |v| {
            f32x4_extract_lane::<0>(v)
                + f32x4_extract_lane::<1>(v)
                + f32x4_extract_lane::<2>(v)
                + f32x4_extract_lane::<3>(v)
        };
        [hs(a0), hs(a1), hs(a2), hs(a3)]
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut s = [[0.0f32; 4]; 4];
        let offs = [b0, b1, b2, b3];
        for (blk, &xv) in xc.iter().enumerate().take(full_blocks) {
            for (ri, &bo) in offs.iter().enumerate() {
                let gi = bo + blk;
                let u = c1[usize::from(idx1[gi])];
                let w = if has_c2 {
                    let byte = idx2[gi >> 1];
                    let v = c2[if (gi & 1) == 0 {
                        usize::from(byte & 0x0f)
                    } else {
                        usize::from(byte >> 4)
                    }];
                    [u[0] + v[0], u[1] + v[1], u[2] + v[2], u[3] + v[3]]
                } else {
                    u
                };
                for l in 0..4 {
                    s[ri][l] += w[l] * xv[l];
                }
            }
        }
        [
            (s[0][0] + s[0][1]) + (s[0][2] + s[0][3]),
            (s[1][0] + s[1][1]) + (s[1][2] + s[1][3]),
            (s[2][0] + s[2][1]) + (s[2][2] + s[2][3]),
            (s[3][0] + s[3][1]) + (s[3][2] + s[3][3]),
        ]
    }
}

#[allow(clippy::too_many_arguments)]
fn linear_vq4_into(
    x: &[f32],
    t_len: usize,
    cols: usize,
    c1: &[[f32; 4]],
    c2: &[[f32; 4]],
    idx1: &[u8],
    idx2: &[u8],
    scales: &[f32],
    rows: usize,
    row_pad: usize,
    group: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    if t_len == 0 {
        return;
    }
    if t_len == 1 {
        if group == 0 {
            let blocks_per_row = row_pad / 4;
            let full_blocks = cols / 4;
            let has_c2 = !c2.is_empty();
            let (xc, x_rem) = x[..cols].as_chunks::<4>();
            let mut r = 0usize;
            while r + 4 <= rows {
                let mut s = dot4x1_vq4_g0(
                    c1,
                    c2,
                    idx1,
                    idx2,
                    r * blocks_per_row,
                    (r + 1) * blocks_per_row,
                    (r + 2) * blocks_per_row,
                    (r + 3) * blocks_per_row,
                    full_blocks,
                    has_c2,
                    xc,
                );
                if !x_rem.is_empty() {
                    for (dr, sr) in s.iter_mut().enumerate() {
                        *sr += dot_vq4_tail(
                            c1,
                            c2,
                            idx1,
                            idx2,
                            (r + dr) * blocks_per_row + full_blocks,
                            has_c2,
                            x_rem,
                        );
                    }
                }
                for (dr, &sr) in s.iter().enumerate() {
                    let b = bias.map_or(0.0, |bv| bv[r + dr]);
                    out[r + dr] = sr * scales[r + dr] + b;
                }
                r += 4;
            }
            while r < rows {
                let b = bias.map_or(0.0, |bv| bv[r]);
                out[r] = dot_row_vq4(
                    c1,
                    c2,
                    idx1,
                    idx2,
                    scales,
                    r,
                    cols,
                    row_pad,
                    group,
                    &x[..cols],
                ) + b;
                r += 1;
            }
            return;
        }
        let mut w_tile = vec![0.0f32; 4 * cols];
        let mut r = 0usize;
        while r + 4 <= rows {
            let (w01, w23) = w_tile.split_at_mut(2 * cols);
            let (w0, w1) = w01.split_at_mut(cols);
            let (w2, w3) = w23.split_at_mut(cols);
            decode_row_vq4_fast(c1, c2, idx1, idx2, scales, r, cols, row_pad, group, w0);
            decode_row_vq4_fast(c1, c2, idx1, idx2, scales, r + 1, cols, row_pad, group, w1);
            decode_row_vq4_fast(c1, c2, idx1, idx2, scales, r + 2, cols, row_pad, group, w2);
            decode_row_vq4_fast(c1, c2, idx1, idx2, scales, r + 3, cols, row_pad, group, w3);
            let s = dot4x1_f32(w0, w1, w2, w3, &x[..cols]);
            for dr in 0..4 {
                let b = bias.map_or(0.0, |bv| bv[r + dr]);
                out[r + dr] = s[dr] + b;
            }
            r += 4;
        }
        while r < rows {
            let b = bias.map_or(0.0, |bv| bv[r]);
            out[r] = dot_row_vq4(
                c1,
                c2,
                idx1,
                idx2,
                scales,
                r,
                cols,
                row_pad,
                group,
                &x[..cols],
            ) + b;
            r += 1;
        }
        return;
    }

    // Row-outer L1-tiled GEMM: decode 4 4D-VQ/4D-RVQ rows ONCE and sweep across all `t_len`
    // frames with 4x4 SIMD (eliminates 55x-1045x redundant codebook lookups).
    let mut w_tile = vec![0.0f32; 4 * cols];
    let mut r = 0usize;
    while r + 4 <= rows {
        let (w01, w23) = w_tile.split_at_mut(2 * cols);
        let (w0, w1) = w01.split_at_mut(cols);
        let (w2, w3) = w23.split_at_mut(cols);
        decode_row_vq4_fast(c1, c2, idx1, idx2, scales, r, cols, row_pad, group, w0);
        decode_row_vq4_fast(c1, c2, idx1, idx2, scales, r + 1, cols, row_pad, group, w1);
        decode_row_vq4_fast(c1, c2, idx1, idx2, scales, r + 2, cols, row_pad, group, w2);
        decode_row_vq4_fast(c1, c2, idx1, idx2, scales, r + 3, cols, row_pad, group, w3);
        sweep_4rows_f32(w0, w1, w2, w3, x, t_len, cols, r, rows, bias, out);
        r += 4;
    }
    while r < rows {
        let w0 = &mut w_tile[..cols];
        decode_row_vq4_fast(c1, c2, idx1, idx2, scales, r, cols, row_pad, group, w0);
        sweep_1row_f32(w0, x, t_len, cols, r, rows, bias, out);
        r += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_math_parity() {
        for i in -300..=300 {
            let x = (i as f32) * 0.041;
            let (s, c) = sin_cos_fast(x);
            assert!((s - x.sin()).abs() < 2e-6, "sin({x}): {s} vs {}", x.sin());
            assert!((c - x.cos()).abs() < 2e-6, "cos({x}): {c} vs {}", x.cos());
        }
        for i in -120..=120 {
            let x = (i as f32) * 0.1;
            let e = exp_fast(x);
            let er = (e - x.exp()).abs() / x.exp().max(1e-30);
            assert!(er < 2e-6, "exp({x}): rel_err={er}");
            assert!((tanh_fast(x) - x.tanh()).abs() < 2e-6, "tanh({x})");
            let sig_ref = 1.0 / (1.0 + (-x).exp());
            assert!((sigmoid(x) - sig_ref).abs() < 2e-6);
            assert!((silu(x) - x * sig_ref).abs() < 5e-6);
            let sp_ref = x.max(0.0) + (1.0 + (-x.abs()).exp()).ln();
            let sw_ref = 0.25
                * ((4.0 * x - 1.0).max(0.0) + (1.0 + (-(4.0 * x - 1.0).abs()).exp()).ln())
                - 0.08 * x
                - 0.078_315_42;
            assert!((softplus(x) - sp_ref).abs() < 3e-6);
            assert!((swash(x) - sw_ref).abs() < 3e-6);
        }
        for i in 1..=200 {
            let x = (i as f32) * 0.37;
            assert!((ln_fast(x) - x.ln()).abs() < 2e-6, "ln({x})");
            let p = powf_fast(x, 0.85);
            let pr = x.powf(0.85);
            assert!((p - pr).abs() / pr < 5e-6, "powf({x}, 0.85): {p} vs {pr}");
        }
        for i in -200..=200 {
            let x = (i as f64) * 0.13;
            let (s, c) = sin_cos_f64(x);
            assert!((s - x.sin()).abs() < 1e-13);
            assert!((c - x.cos()).abs() < 1e-13);
        }
        for i in 1..=100 {
            let x = (i as f64) * 0.73;
            assert!((ln_f64(x) - x.ln()).abs() < 1e-13);
            assert!(
                (exp_f64((i as f64) * 0.1 - 5.0) - ((i as f64) * 0.1 - 5.0).exp()).abs() < 1e-12
            );
        }
    }

    #[test]
    fn f16_roundtrip() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.5, 0.15, 3.25, -42.5, 0.0005] {
            let h = f32_to_f16(v);
            let d = f16_to_f32(h);
            assert!((d - v).abs() <= v.abs() * 1e-3 + 1e-5, "v={v} d={d}");
        }
    }

    #[test]
    fn quantized_and_transposed_kernels_match_dense_f32() {
        let rows = 6usize;
        let cols = 13usize; // intentionally non-multiple of 4 to test tails
        let t = 5usize;
        let x: Vec<f32> = (0..t * cols)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.13)
            .collect();
        let x_t: Vec<f32> = (0..t * rows)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.21)
            .collect();
        let bias: Vec<f32> = (0..rows).map(|r| r as f32 * 0.1 - 0.2).collect();

        // INT8 group=4
        let group = 4;
        let row_pad = cols.div_ceil(group) * group;
        let q: Vec<i8> = (0..rows * row_pad)
            .map(|i| ((i * 7) % 21) as i8 - 10)
            .collect();
        let scales: Vec<f32> = (0..rows * (row_pad / group))
            .map(|i| 0.02 * ((i % 5) as f32 + 1.0))
            .collect();
        let w_i8 = Weight::Int8 {
            q,
            scales,
            rows,
            cols,
            row_pad,
            group,
        };
        verify_weight_against_dense(&w_i8, &x, &x_t, &bias, t);

        // INT4 group=8
        let group4 = 8;
        let row_pad4 = cols.div_ceil(group4) * group4;
        let mut packed = vec![0u8; (rows * row_pad4).div_ceil(2)];
        for idx in 0..rows * row_pad4 {
            let v = ((idx * 5) % 15) as u8; // 0..14 -> -8..6
            if (idx & 1) == 0 {
                packed[idx >> 1] |= v & 0x0f;
            } else {
                packed[idx >> 1] |= (v & 0x0f) << 4;
            }
        }
        let scales4: Vec<f32> = (0..rows * (row_pad4 / group4))
            .map(|i| 0.05 * ((i % 4) as f32 + 1.0))
            .collect();
        let w_i4 = Weight::Int4 {
            packed,
            scales: scales4,
            rows,
            cols,
            row_pad: row_pad4,
            group: group4,
        };
        verify_weight_against_dense(&w_i4, &x, &x_t, &bias, t);

        // 4D-VQ (per-row, k2=0) and 4D-RVQ (group=8, k2=16)
        let c1: Vec<[f32; 4]> = (0..16)
            .map(|i| {
                [
                    (i as f32) * 0.1 - 0.8,
                    (i as f32) * -0.07 + 0.4,
                    ((i % 5) as f32) * 0.2 - 0.3,
                    ((i % 3) as f32) * 0.15,
                ]
            })
            .collect();
        let c2: Vec<[f32; 4]> = (0..16)
            .map(|i| {
                [
                    (i as f32) * 0.01 - 0.08,
                    (i as f32) * 0.02 - 0.15,
                    (i as f32) * -0.01,
                    0.03,
                ]
            })
            .collect();
        let blocks = rows * (row_pad4 / 4);
        let idx1: Vec<u8> = (0..blocks).map(|i| (i % 16) as u8).collect();
        let mut idx2 = vec![0u8; blocks.div_ceil(2)];
        for i in 0..blocks {
            let v = ((i * 3) % 16) as u8;
            if (i & 1) == 0 {
                idx2[i >> 1] |= v;
            } else {
                idx2[i >> 1] |= v << 4;
            }
        }
        let w_vq = Weight::Vq4 {
            c1: c1.clone(),
            c2: Vec::new(),
            idx1: idx1.clone(),
            idx2: Vec::new(),
            scales: vec![0.5; rows],
            rows,
            cols,
            row_pad: row_pad4,
            group: 0,
        };
        verify_weight_against_dense(&w_vq, &x, &x_t, &bias, t);

        let w_rvq = Weight::Vq4 {
            c1,
            c2,
            idx1,
            idx2,
            scales: (0..rows * (row_pad4 / group4))
                .map(|i| 0.3 + 0.1 * (i % 3) as f32)
                .collect(),
            rows,
            cols,
            row_pad: row_pad4,
            group: group4,
        };
        verify_weight_against_dense(&w_rvq, &x, &x_t, &bias, t);
    }

    #[test]
    fn fastlut_vq4_matches_dense_f32() {
        let rows = 300usize;
        let cols = 68usize;
        let row_pad = 68usize;
        let blocks_per_row = row_pad / 4;
        let c1: Vec<[f32; 4]> = (0..32)
            .map(|i| {
                [
                    (i as f32) * 0.05 - 0.8,
                    (i as f32) * -0.04 + 0.5,
                    ((i % 7) as f32) * 0.12 - 0.3,
                    ((i % 5) as f32) * 0.09 - 0.2,
                ]
            })
            .collect();
        let c2: Vec<[f32; 4]> = (0..16)
            .map(|i| {
                [
                    (i as f32) * 0.01 - 0.07,
                    (i as f32) * -0.01 + 0.06,
                    0.02,
                    -0.015,
                ]
            })
            .collect();
        let total_blocks = rows * blocks_per_row;
        let idx1: Vec<u8> = (0..total_blocks)
            .map(|i| ((i * 13 + 5) % 32) as u8)
            .collect();
        let mut idx2 = vec![0u8; total_blocks.div_ceil(2)];
        for i in 0..total_blocks {
            let v = ((i * 7 + 3) % 16) as u8;
            if (i & 1) == 0 {
                idx2[i >> 1] |= v;
            } else {
                idx2[i >> 1] |= v << 4;
            }
        }
        let scales: Vec<f32> = (0..rows).map(|r| 0.2 + 0.01 * (r % 17) as f32).collect();
        let bias: Vec<f32> = (0..rows).map(|r| -0.5 + 0.003 * r as f32).collect();
        let w = Weight::Vq4 {
            c1,
            c2,
            idx1,
            idx2,
            scales,
            rows,
            cols,
            row_pad,
            group: 0,
        };
        for t in [1usize, 2, 5] {
            let x: Vec<f32> = (0..t * cols)
                .map(|i| ((i % 19) as f32 - 9.0) * 0.07)
                .collect();
            let x_t: Vec<f32> = (0..t * rows)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
                .collect();
            verify_weight_against_dense(&w, &x, &x_t, &bias, t);
        }
    }

    fn verify_weight_against_dense(w: &Weight, x: &[f32], x_t: &[f32], bias: &[f32], t: usize) {
        let rows = w.rows();
        let cols = w.cols();
        let mut dense = vec![0.0f32; rows * cols];
        for r in 0..rows {
            w.decode_row_into(r, &mut dense[r * cols..(r + 1) * cols]);
        }
        let w_f32 = Weight::F32 {
            data: dense,
            rows,
            cols,
        };

        let mut out_q = vec![0.0f32; t * rows];
        let mut out_d = vec![0.0f32; t * rows];
        w.apply_into(x, t, Some(bias), &mut out_q);
        w_f32.apply_into(x, t, Some(bias), &mut out_d);
        for (a, b) in out_q.iter().zip(&out_d) {
            assert!((a - b).abs() < 1e-4, "forward mismatch: {a} vs {b}");
        }

        let mut out_tq = vec![0.0f32; t * cols];
        let mut out_td = vec![0.0f32; t * cols];
        w.apply_transposed_into(x_t, t, &mut out_tq);
        w_f32.apply_transposed_into(x_t, t, &mut out_td);
        for (a, b) in out_tq.iter().zip(&out_td) {
            assert!((a - b).abs() < 1e-4, "transposed mismatch: {a} vs {b}");
        }
    }
}
