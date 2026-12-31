//! Full Zipformer2 v9a causal encoder supporting stock `TZF3`/`TZF4`/`TZF6` (TinyASR `zh`,
//! `en-es-it-pt`, `en-ru-uk`, etc.) and `TZF8` (4D-VQ / 4D-RVQ compressed Zipformer models).
//! Pure Rust, `#![forbid(unsafe_code)]`, zero `libm`, `wasm32::simd128` accelerated.

use crate::fbank::FBANK_BINS;
use crate::format::TzfArchive;
use crate::math::{
    Linear, add_slice_f32, atan_f64, axpy_f32, bypass_inplace_f32, exp_fast, fma_slice_f32,
    gemm_attn_wv, gemm_nt_f32_into, ln_f64, scale_slice_f32, sigmoid_inplace, sin_cos_f64,
    softmax_inplace, sum_sq_diff_f32, swoosh_l_inplace, swoosh_r_inplace, tanh_fast,
};

const FW: usize = 19; // frequency width after the 3 front-end 3x3 convolutions on 80 mel bins

#[inline]
fn add_slice(dst: &mut [f32], src: &[f32]) {
    add_slice_f32(dst, src);
}

fn transpose_2d(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            y[c * rows + r] = x[r * cols + c];
        }
    }
    y
}

fn convert_num_channels(x: &[f32], t: usize, from_d: usize, to_d: usize) -> Vec<f32> {
    if from_d == to_d {
        return x.to_vec();
    }
    let mut y = vec![0.0f32; t * to_d];
    let copy_d = from_d.min(to_d);
    for i in 0..t {
        y[i * to_d..i * to_d + copy_d].copy_from_slice(&x[i * from_d..i * from_d + copy_d]);
    }
    y
}

// --------------------------------------------------------------------------- BiasNorm

#[derive(Debug, Clone)]
struct BiasNorm {
    bias: Vec<f32>,
    scale: f32,
}

impl BiasNorm {
    fn load(ar: &mut TzfArchive<'_>, prefix: &str, dim: usize) -> Result<Self, String> {
        let bias = ar.take_f32_vec(&format!("{prefix}.bias"), dim)?;
        let log_scale = ar.take_scalar(&format!("{prefix}.log_scale"))?;
        Ok(Self {
            bias,
            scale: exp_fast(log_scale),
        })
    }

    fn apply(&self, x: &mut [f32], d: usize) {
        let inv_d = 1.0 / (d as f32);
        for row in x.chunks_exact_mut(d) {
            let sq = sum_sq_diff_f32(row, &self.bias);
            let mult = self.scale / (sq * inv_d).max(1e-12).sqrt();
            scale_slice_f32(row, mult);
        }
    }
}

// --------------------------------------------------------------------------- SimpleDownsample

#[derive(Debug, Clone)]
struct SimpleDownsample {
    ds: usize,
    weights: Vec<f32>, // softmax(bias), len = ds
}

impl SimpleDownsample {
    fn load(ar: &mut TzfArchive<'_>, prefix: &str, ds: usize) -> Result<Self, String> {
        let mut w = ar.take_f32_vec(&format!("{prefix}.bias"), ds)?;
        softmax_inplace(&mut w);
        Ok(Self { ds, weights: w })
    }

    fn forward(&self, x: &[f32], t: usize, d: usize) -> (Vec<f32>, usize) {
        let ds = self.ds;
        if ds <= 1 || t == 0 {
            return (x.to_vec(), t);
        }
        let td = t.div_ceil(ds);
        let mut y = vec![0.0f32; td * d];
        for i in 0..td {
            let dst = &mut y[i * d..(i + 1) * d];
            for (k, &w) in self.weights.iter().enumerate().take(ds) {
                let src_t = (i * ds + k).min(t - 1);
                let src = &x[src_t * d..(src_t + 1) * d];
                axpy_f32(dst, src, w);
            }
        }
        (y, td)
    }
}

// --------------------------------------------------------------------------- Front-end (ZipEmbed)

#[derive(Debug, Clone)]
struct ZipEmbed {
    c0: Linear,
    c1: Linear,
    c2: Linear,
    c0_ch: usize,
    c1_ch: usize,
    c2_ch: usize,
    dw_w: Vec<f32>, // 49 x c2_ch (tap-major)
    dw_b: Vec<f32>, // c2_ch
    pw1: Linear,
    pw2: Linear,
    out: Linear,
    out_norm: BiasNorm,
}

#[allow(clippy::too_many_arguments)]
fn conv3_swoosh_r(
    x: &[f32],
    t: usize,
    f: usize,
    cin: usize,
    lin: &Linear,
    st: usize,
    sf: usize,
    pf: usize,
    pad_t: usize,
) -> (Vec<f32>, usize, usize) {
    let to = (t - 3) / st + 1;
    let fo = (f + 2 * pf - 3) / sf + 1;
    let cout = lin.out_dim();
    let k_dim = cin * 9;
    let mut col = vec![0.0f32; to * fo * k_dim];
    for i in 0..to {
        for j in 0..fo {
            let row = &mut col[(i * fo + j) * k_dim..(i * fo + j + 1) * k_dim];
            for a in 0..3 {
                let tt = i * st + a;
                for b in 0..3 {
                    let ff = (j * sf + b) as isize - (pf as isize);
                    if ff >= 0 && (ff as usize) < f {
                        let s0 = (tt * f + ff as usize) * cin;
                        let tap = a * 3 + b;
                        for ci in 0..cin {
                            row[ci * 9 + tap] = x[s0 + ci];
                        }
                    }
                }
            }
        }
    }
    let mut yb = lin.apply(&col, to * fo);
    swoosh_r_inplace(&mut yb);
    if pad_t == 0 {
        (yb, to, fo)
    } else {
        let mut y = vec![0.0f32; (to + 2 * pad_t) * fo * cout];
        let start = pad_t * fo * cout;
        y[start..start + yb.len()].copy_from_slice(&yb);
        (y, to, fo)
    }
}

impl ZipEmbed {
    fn load(ar: &mut TzfArchive<'_>, d0: usize) -> Result<Self, String> {
        let c0_shape = ar
            .tensor_shape("encoder_embed.conv.0.weight")
            .ok_or_else(|| "zipformer: missing encoder_embed.conv.0.weight".to_string())?
            .to_vec();
        let c1_shape = ar
            .tensor_shape("encoder_embed.conv.4.weight")
            .ok_or_else(|| "zipformer: missing encoder_embed.conv.4.weight".to_string())?
            .to_vec();
        let c2_shape = ar
            .tensor_shape("encoder_embed.conv.7.weight")
            .ok_or_else(|| "zipformer: missing encoder_embed.conv.7.weight".to_string())?
            .to_vec();
        let c0_ch = *c0_shape
            .first()
            .ok_or_else(|| "zipformer: invalid conv.0 shape".to_string())?;
        let c1_ch = *c1_shape
            .first()
            .ok_or_else(|| "zipformer: invalid conv.4 shape".to_string())?;
        let c2_ch = *c2_shape
            .first()
            .ok_or_else(|| "zipformer: invalid conv.7 shape".to_string())?;

        let mut c0 = ar.take_linear("encoder_embed.conv.0", true, Some(c0_ch), Some(9))?;
        let mut c1 = ar.take_linear("encoder_embed.conv.4", true, Some(c1_ch), Some(c0_ch * 9))?;
        let mut c2 = ar.take_linear("encoder_embed.conv.7", true, Some(c2_ch), Some(c1_ch * 9))?;

        let dw_raw = ar.take_f32_vec("encoder_embed.convnext.depthwise_conv.weight", c2_ch * 49)?;
        let dw_w = transpose_2d(&dw_raw, c2_ch, 49);
        let dw_b = ar.take_f32_vec("encoder_embed.convnext.depthwise_conv.bias", c2_ch)?;
        let mut pw1 = ar.take_linear(
            "encoder_embed.convnext.pointwise_conv1",
            true,
            None,
            Some(c2_ch),
        )?;
        let mut pw2 = ar.take_linear(
            "encoder_embed.convnext.pointwise_conv2",
            true,
            Some(c2_ch),
            Some(pw1.out_dim()),
        )?;
        // Pre-unpack tiny front-end conv weights (~0.5 MiB total) so T_BLOCK=64 L2-tiled dense
        // SIMD runs at full bandwidth across 4k-35k feature pixels.
        for lin in [&mut c0, &mut c1, &mut c2, &mut pw1, &mut pw2] {
            if lin.out_dim() * lin.in_dim() <= 100_000 {
                let dummy = crate::math::Weight::F32 {
                    data: Vec::new(),
                    rows: 0,
                    cols: 0,
                };
                let w = core::mem::replace(&mut lin.w, dummy);
                lin.w = w.into_dense_f32();
            }
        }
        let out = ar.take_linear("encoder_embed.out", true, Some(d0), Some(FW * c2_ch))?;
        let out_norm = BiasNorm::load(ar, "encoder_embed.out_norm", d0)?;

        Ok(Self {
            c0,
            c1,
            c2,
            c0_ch,
            c1_ch,
            c2_ch,
            dw_w,
            dw_b,
            pw1,
            pw2,
            out,
            out_norm,
        })
    }

    /// Features `(t x 80)` -> `(tc x d0)` with `tc = (t - 7) / 2` (requires `t >= 9`).
    fn forward(&self, feats: &[f32], t: usize) -> (Vec<f32>, usize) {
        let (x0, t0, f0) = conv3_swoosh_r(feats, t, FBANK_BINS, 1, &self.c0, 1, 1, 1, 0);
        let (x1, t1, f1) = conv3_swoosh_r(&x0, t0, f0, self.c0_ch, &self.c1, 2, 2, 0, 0);
        drop(x0);
        let (rows, tc, _) = conv3_swoosh_r(&x1, t1, f1, self.c1_ch, &self.c2, 1, 2, 0, 3);
        drop(x1);

        let c3 = self.c2_ch;
        let row_len = FW * c3;
        let mut y = vec![0.0f32; tc * row_len];
        for i in 0..tc {
            for f in 0..FW {
                let dst = &mut y[i * row_len + f * c3..i * row_len + (f + 1) * c3];
                dst.copy_from_slice(&self.dw_b);
                let f_lo = 3usize.saturating_sub(f);
                let f_hi = 7.min(FW + 3 - f);
                for dt in 0..7 {
                    let row_t = (i + dt) * row_len;
                    for df in f_lo..f_hi {
                        let ff = f + df - 3;
                        let w_tap = &self.dw_w[(dt * 7 + df) * c3..(dt * 7 + df + 1) * c3];
                        let x_tap = &rows[row_t + ff * c3..row_t + (ff + 1) * c3];
                        fma_slice_f32(dst, w_tap, x_tap);
                    }
                }
            }
        }
        let mut h = self.pw1.apply(&y, tc * FW);
        drop(y);
        swoosh_l_inplace(&mut h);
        let mut z = self.pw2.apply(&h, tc * FW);
        drop(h);
        add_slice(&mut z, &rows[3 * row_len..(3 + tc) * row_len]);
        drop(rows);

        // Permute `(f, c)` -> `(c, f)` to match PyTorch Conv2dSubsampling flattening
        let mut z_cf = vec![0.0f32; tc * row_len];
        for i in 0..tc {
            let src = &z[i * row_len..(i + 1) * row_len];
            let dst = &mut z_cf[i * row_len..(i + 1) * row_len];
            for f in 0..FW {
                for c in 0..c3 {
                    dst[c * FW + f] = src[f * c3 + c];
                }
            }
        }
        drop(z);

        let mut out = self.out.apply(&z_cf, tc);
        self.out_norm.apply(&mut out, self.out.out_dim());
        (out, tc)
    }
    /// Incremental streaming front-end: consumes `win = 2 * chunk + 13` 100 Hz mel frames and
    /// emits `chunk` 50 Hz embeddings bit-identically to offline `ZipEmbed::forward`, reusing the
    /// previous 3 `c2` frames in `prev_c2` (`3 * FW * c2_ch`, initialized to zeros).
    fn forward_chunk(
        &self,
        feats: &[f32],
        nf: usize,
        chunk: usize,
        prev_c2: &mut Vec<f32>,
    ) -> (Vec<f32>, usize) {
        let (x0, t0, f0) = conv3_swoosh_r(feats, nf, FBANK_BINS, 1, &self.c0, 1, 1, 1, 0);
        let (x1, t1, f1) = conv3_swoosh_r(&x0, t0, f0, self.c0_ch, &self.c1, 2, 2, 0, 0);
        drop(x0);
        let (c2_out, t2, _) = conv3_swoosh_r(&x1, t1, f1, self.c1_ch, &self.c2, 1, 2, 0, 0);
        drop(x1);

        let c3 = self.c2_ch;
        let row_len = FW * c3;
        if prev_c2.len() != 3 * row_len {
            prev_c2.clear();
            prev_c2.resize(3 * row_len, 0.0);
        }
        let tc = chunk.min(t2);
        let need_rows = tc + 6;
        let mut rows = vec![0.0f32; need_rows * row_len];
        rows[..3 * row_len].copy_from_slice(prev_c2);
        let copy_t = t2.min(tc + 3);
        rows[3 * row_len..(3 + copy_t) * row_len].copy_from_slice(&c2_out[..copy_t * row_len]);
        // Save last 3 `c2` frames before the next chunk (`rows[tc..tc+3]`)
        prev_c2.copy_from_slice(&rows[tc * row_len..(tc + 3) * row_len]);

        let mut y = vec![0.0f32; tc * row_len];
        for i in 0..tc {
            for f in 0..FW {
                let dst = &mut y[i * row_len + f * c3..i * row_len + (f + 1) * c3];
                dst.copy_from_slice(&self.dw_b);
                let f_lo = 3usize.saturating_sub(f);
                let f_hi = 7.min(FW + 3 - f);
                for dt in 0..7 {
                    let row_t = (i + dt) * row_len;
                    for df in f_lo..f_hi {
                        let ff = f + df - 3;
                        let w_tap = &self.dw_w[(dt * 7 + df) * c3..(dt * 7 + df + 1) * c3];
                        let x_tap = &rows[row_t + ff * c3..row_t + (ff + 1) * c3];
                        fma_slice_f32(dst, w_tap, x_tap);
                    }
                }
            }
        }
        let mut h = self.pw1.apply(&y, tc * FW);
        drop(y);
        swoosh_l_inplace(&mut h);
        let mut z = self.pw2.apply(&h, tc * FW);
        drop(h);
        add_slice(&mut z, &rows[3 * row_len..(3 + tc) * row_len]);
        drop(rows);

        let mut z_cf = vec![0.0f32; tc * row_len];
        for i in 0..tc {
            let src = &z[i * row_len..(i + 1) * row_len];
            let dst = &mut z_cf[i * row_len..(i + 1) * row_len];
            for f in 0..FW {
                for c in 0..c3 {
                    dst[c * FW + f] = src[f * c3 + c];
                }
            }
        }
        drop(z);

        let mut out = self.out.apply(&z_cf, tc);
        self.out_norm.apply(&mut out, self.out.out_dim());
        (out, tc)
    }
}

/// Exact parity with `CompactRelPositionalEncoding` for chunked KV-cache attention:
/// returns `(tk + tq - 1) x pos_dim` covering relative lags `-(tk - 1)..=(tq - 1)`.
fn compact_rel_pos_encoding_range(tk: usize, tq: usize, pos_dim: usize) -> Vec<f32> {
    let n = tk + tq - 1;
    let mut pe = vec![0.0f32; n * pos_dim];
    let cl = (pos_dim as f64).sqrt();
    let ln_cl = ln_f64(cl);
    let ls = (pos_dim as f64) / (2.0 * core::f64::consts::PI);
    let half = pos_dim / 2;

    for row_idx in 0..n {
        let off = (row_idx as isize) - ((tk as isize) - 1);
        let x = off as f64;
        let ax = x.abs();
        let sign = if off < 0 {
            -1.0
        } else if off > 0 {
            1.0
        } else {
            0.0
        };
        let xc = cl * sign * (ln_f64(ax + cl) - ln_cl);
        let xa = atan_f64(xc / ls);
        let dst = &mut pe[row_idx * pos_dim..(row_idx + 1) * pos_dim];
        for k in 0..half {
            let (s, c) = sin_cos_f64(xa * ((k + 1) as f64));
            dst[2 * k] = c as f32;
            dst[2 * k + 1] = s as f32;
        }
        dst[pos_dim - 1] = 1.0;
    }
    pe
}

// --------------------------------------------------------------------------- CompactRelPositionalEncoding

/// Exact parity with `zipformer.py::CompactRelPositionalEncoding(pos_dim, length_factor=1.0)`.
/// Returns `(2 * t - 1) x pos_dim` for relative offsets `-(t - 1)..=(t - 1)`.
fn compact_rel_pos_encoding(t: usize, pos_dim: usize) -> Vec<f32> {
    let n = 2 * t - 1;
    let mut pe = vec![0.0f32; n * pos_dim];
    let cl = (pos_dim as f64).sqrt();
    let ln_cl = ln_f64(cl);
    let ls = (pos_dim as f64) / (2.0 * core::f64::consts::PI);
    let half = pos_dim / 2;

    for row_idx in 0..n {
        let off = (row_idx as isize) - ((t as isize) - 1);
        let x = off as f64;
        let ax = x.abs();
        let sign = if off < 0 {
            -1.0
        } else if off > 0 {
            1.0
        } else {
            0.0
        };
        let xc = cl * sign * (ln_f64(ax + cl) - ln_cl);
        let xa = atan_f64(xc / ls);
        let dst = &mut pe[row_idx * pos_dim..(row_idx + 1) * pos_dim];
        for k in 0..half {
            let (s, c) = sin_cos_f64(xa * ((k + 1) as f64));
            dst[2 * k] = c as f32;
            dst[2 * k + 1] = s as f32;
        }
        dst[pos_dim - 1] = 1.0;
    }
    pe
}

// --------------------------------------------------------------------------- Zipformer2 Blocks

#[derive(Debug, Clone)]
struct ZipFfn {
    in_proj: Linear,
    out_proj: Linear,
}

impl ZipFfn {
    fn load(ar: &mut TzfArchive<'_>, prefix: &str, dim: usize) -> Result<Self, String> {
        let in_proj = ar.take_linear(&format!("{prefix}.in_proj"), true, None, Some(dim))?;
        let out_proj = ar.take_linear(
            &format!("{prefix}.out_proj"),
            true,
            Some(dim),
            Some(in_proj.out_dim()),
        )?;
        Ok(Self { in_proj, out_proj })
    }

    fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut h = self.in_proj.apply(x, t);
        swoosh_l_inplace(&mut h);
        self.out_proj.apply(&h, t)
    }
}

#[derive(Debug, Clone)]
struct ZipAttnWeights {
    in_proj: Linear,
    linear_pos: Linear,
    heads: usize,
    q_dim: usize,
    p_dim: usize,
}

impl ZipAttnWeights {
    fn load(
        ar: &mut TzfArchive<'_>,
        prefix: &str,
        dim: usize,
        pos_dim: usize,
        heads: usize,
        q_dim: usize,
        p_dim: usize,
    ) -> Result<Self, String> {
        let in_proj = ar.take_linear(
            &format!("{prefix}.in_proj"),
            true,
            Some(heads * (2 * q_dim + p_dim)),
            Some(dim),
        )?;
        let linear_pos = ar.take_linear(
            &format!("{prefix}.linear_pos"),
            false,
            Some(heads * p_dim),
            Some(pos_dim),
        )?;
        Ok(Self {
            in_proj,
            linear_pos,
            heads,
            q_dim,
            p_dim,
        })
    }

    /// Returns attention weight matrix `heads x t x t` (row-major).
    fn forward(
        &self,
        x: &[f32],
        t: usize,
        pos_emb: &[f32],
        chunk: usize,
        left_chunks: usize,
    ) -> Vec<f32> {
        let h = self.heads;
        let qd = self.q_dim;
        let pd = self.p_dim;
        let qtot = h * qd;
        let qkp_dim = 2 * qtot + h * pd;
        let qkp = self.in_proj.apply(x, t);

        let mut q = vec![0.0f32; h * t * qd];
        let mut k = vec![0.0f32; h * t * qd];
        let mut p = vec![0.0f32; h * t * pd];
        for i in 0..t {
            let row = &qkp[i * qkp_dim..(i + 1) * qkp_dim];
            for hi in 0..h {
                q[(hi * t + i) * qd..(hi * t + i + 1) * qd]
                    .copy_from_slice(&row[hi * qd..(hi + 1) * qd]);
                k[(hi * t + i) * qd..(hi * t + i + 1) * qd]
                    .copy_from_slice(&row[qtot + hi * qd..qtot + (hi + 1) * qd]);
                p[(hi * t + i) * pd..(hi * t + i + 1) * pd]
                    .copy_from_slice(&row[2 * qtot + hi * pd..2 * qtot + (hi + 1) * pd]);
            }
        }
        drop(qkp);

        let n_lags = 2 * t - 1;
        let pos_proj = self.linear_pos.apply(pos_emb, n_lags); // n_lags x (h * pd)
        let mut pos_h = vec![0.0f32; h * n_lags * pd];
        for lag in 0..n_lags {
            let row = &pos_proj[lag * h * pd..(lag + 1) * h * pd];
            for hi in 0..h {
                pos_h[(hi * n_lags + lag) * pd..(hi * n_lags + lag + 1) * pd]
                    .copy_from_slice(&row[hi * pd..(hi + 1) * pd]);
            }
        }
        drop(pos_proj);

        let mut scores = vec![0.0f32; h * t * t];
        let mut pos_all = vec![0.0f32; t * n_lags];
        for hi in 0..h {
            let qh = &q[hi * t * qd..(hi + 1) * t * qd];
            let kh = &k[hi * t * qd..(hi + 1) * t * qd];
            let sh = &mut scores[hi * t * t..(hi + 1) * t * t];
            gemm_nt_f32_into(qh, t, qd, kh, t, sh);

            // (t x pd) @ (n_lags x pd)^T -> (t x n_lags) using 4x4 SIMD GEMM
            let ph = &p[hi * t * pd..(hi + 1) * t * pd];
            let rph = &pos_h[hi * n_lags * pd..(hi + 1) * n_lags * pd];
            gemm_nt_f32_into(ph, t, pd, rph, n_lags, &mut pos_all);

            // Gather lag = (t - 1) - i + j (exact parity with as_strided in zipformer.py)
            for i in 0..t {
                let srow = &mut sh[i * t..(i + 1) * t];
                let prow = &pos_all[i * n_lags..(i + 1) * n_lags];
                let base_lag = (t - 1) - i;
                for j in 0..t {
                    srow[j] += prow[base_lag + j];
                }
                if let Some(ci) = i.checked_div(chunk) {
                    let lo = ci.saturating_sub(left_chunks) * chunk;
                    let hi_lim = ((ci + 1) * chunk).min(t);
                    for s in &mut srow[..lo] {
                        *s = -1000.0;
                    }
                    for s in &mut srow[hi_lim..] {
                        *s = -1000.0;
                    }
                }
                softmax_inplace(srow);
            }
        }
        scores
    }
    /// Incremental chunked attention weights using per-layer `cached_k` ring buffer
    /// (zero recomputation of past keys). Returns `heads x t x tk` attention probabilities.
    fn forward_chunk(
        &self,
        x: &[f32],
        t: usize,
        pos_emb: &[f32],
        cached_k: &mut Vec<f32>,
        cached_len: usize,
        max_left: usize,
    ) -> (Vec<f32>, usize) {
        let h = self.heads;
        let qd = self.q_dim;
        let pd = self.p_dim;
        let qtot = h * qd;
        let qkp_dim = 2 * qtot + h * pd;
        let qkp = self.in_proj.apply(x, t);

        let tk = cached_len + t;
        let mut q = vec![0.0f32; h * t * qd];
        let mut k_full = vec![0.0f32; h * tk * qd];
        let mut p = vec![0.0f32; h * t * pd];
        for hi in 0..h {
            if cached_len > 0 {
                k_full[hi * tk * qd..(hi * tk + cached_len) * qd]
                    .copy_from_slice(&cached_k[hi * cached_len * qd..(hi + 1) * cached_len * qd]);
            }
        }
        for i in 0..t {
            let row = &qkp[i * qkp_dim..(i + 1) * qkp_dim];
            for hi in 0..h {
                q[(hi * t + i) * qd..(hi * t + i + 1) * qd]
                    .copy_from_slice(&row[hi * qd..(hi + 1) * qd]);
                k_full[(hi * tk + cached_len + i) * qd..(hi * tk + cached_len + i + 1) * qd]
                    .copy_from_slice(&row[qtot + hi * qd..qtot + (hi + 1) * qd]);
                p[(hi * t + i) * pd..(hi * t + i + 1) * pd]
                    .copy_from_slice(&row[2 * qtot + hi * pd..2 * qtot + (hi + 1) * pd]);
            }
        }
        drop(qkp);

        let n_lags = tk + t - 1;
        let pos_proj = self.linear_pos.apply(pos_emb, n_lags);
        let mut pos_h = vec![0.0f32; h * n_lags * pd];
        for lag in 0..n_lags {
            let row = &pos_proj[lag * h * pd..(lag + 1) * h * pd];
            for hi in 0..h {
                pos_h[(hi * n_lags + lag) * pd..(hi * n_lags + lag + 1) * pd]
                    .copy_from_slice(&row[hi * pd..(hi + 1) * pd]);
            }
        }
        drop(pos_proj);

        let mut scores = vec![0.0f32; h * t * tk];
        let mut pos_all = vec![0.0f32; t * n_lags];
        for hi in 0..h {
            let qh = &q[hi * t * qd..(hi + 1) * t * qd];
            let kh = &k_full[hi * tk * qd..(hi + 1) * tk * qd];
            let sh = &mut scores[hi * t * tk..(hi + 1) * t * tk];
            gemm_nt_f32_into(qh, t, qd, kh, tk, sh);

            let ph = &p[hi * t * pd..(hi + 1) * t * pd];
            let rph = &pos_h[hi * n_lags * pd..(hi + 1) * n_lags * pd];
            gemm_nt_f32_into(ph, t, pd, rph, n_lags, &mut pos_all);

            for i in 0..t {
                let srow = &mut sh[i * tk..(i + 1) * tk];
                let prow = &pos_all[i * n_lags..(i + 1) * n_lags];
                let base_lag = (t - 1) - i;
                for j in 0..tk {
                    srow[j] += prow[base_lag + j];
                }
                softmax_inplace(srow);
            }
        }

        // Update cached_k ring buffer (keep last `min(tk, max_left)` frames per head)
        let new_cached = tk.min(max_left);
        let start = tk - new_cached;
        cached_k.resize(h * new_cached * qd, 0.0);
        for hi in 0..h {
            cached_k[hi * new_cached * qd..(hi + 1) * new_cached * qd]
                .copy_from_slice(&k_full[(hi * tk + start) * qd..(hi + 1) * tk * qd]);
        }
        (scores, tk)
    }
}

#[derive(Debug, Clone)]
struct ZipSelfAttn {
    in_proj: Linear,
    out_proj: Linear,
    heads: usize,
    v_dim: usize,
}

impl ZipSelfAttn {
    fn load(
        ar: &mut TzfArchive<'_>,
        prefix: &str,
        dim: usize,
        heads: usize,
        v_dim: usize,
    ) -> Result<Self, String> {
        let in_proj = ar.take_linear(
            &format!("{prefix}.in_proj"),
            true,
            Some(heads * v_dim),
            Some(dim),
        )?;
        let out_proj = ar.take_linear(
            &format!("{prefix}.out_proj"),
            true,
            Some(dim),
            Some(heads * v_dim),
        )?;
        Ok(Self {
            in_proj,
            out_proj,
            heads,
            v_dim,
        })
    }

    fn forward(&self, x: &[f32], t: usize, attn_weights: &[f32]) -> Vec<f32> {
        let h = self.heads;
        let vd = self.v_dim;
        let vtot = h * vd;
        let v = self.in_proj.apply(x, t);

        let mut vh = vec![0.0f32; h * t * vd];
        for i in 0..t {
            let row = &v[i * vtot..(i + 1) * vtot];
            for hi in 0..h {
                vh[(hi * t + i) * vd..(hi * t + i + 1) * vd]
                    .copy_from_slice(&row[hi * vd..(hi + 1) * vd]);
            }
        }
        drop(v);

        let mut out_v = vec![0.0f32; t * vtot];
        for hi in 0..h {
            let wh = &attn_weights[hi * t * t..(hi + 1) * t * t];
            let vslice = &vh[hi * t * vd..(hi + 1) * t * vd];
            let head_out = gemm_attn_wv(wh, t, t, vslice, vd, vd, 0);
            for i in 0..t {
                out_v[i * vtot + hi * vd..i * vtot + (hi + 1) * vd]
                    .copy_from_slice(&head_out[i * vd..(i + 1) * vd]);
            }
        }
        self.out_proj.apply(&out_v, t)
    }

    /// Incremental chunked self-attention using per-layer `cached_v` ring buffer.
    fn forward_chunk(
        &self,
        x: &[f32],
        t: usize,
        attn_weights: &[f32],
        cached_v: &mut Vec<f32>,
        cached_len: usize,
        max_left: usize,
    ) -> Vec<f32> {
        let h = self.heads;
        let vd = self.v_dim;
        let vtot = h * vd;
        let tk = cached_len + t;
        let v = self.in_proj.apply(x, t);

        let mut vh = vec![0.0f32; h * tk * vd];
        for hi in 0..h {
            if cached_len > 0 {
                vh[hi * tk * vd..(hi * tk + cached_len) * vd]
                    .copy_from_slice(&cached_v[hi * cached_len * vd..(hi + 1) * cached_len * vd]);
            }
        }
        for i in 0..t {
            let row = &v[i * vtot..(i + 1) * vtot];
            for hi in 0..h {
                vh[(hi * tk + cached_len + i) * vd..(hi * tk + cached_len + i + 1) * vd]
                    .copy_from_slice(&row[hi * vd..(hi + 1) * vd]);
            }
        }
        drop(v);

        let mut out_v = vec![0.0f32; t * vtot];
        for hi in 0..h {
            let wh = &attn_weights[hi * t * tk..(hi + 1) * t * tk];
            let vslice = &vh[hi * tk * vd..(hi + 1) * tk * vd];
            let head_out = gemm_attn_wv(wh, t, tk, vslice, vd, vd, 0);
            for i in 0..t {
                out_v[i * vtot + hi * vd..i * vtot + (hi + 1) * vd]
                    .copy_from_slice(&head_out[i * vd..(i + 1) * vd]);
            }
        }

        let new_cached = tk.min(max_left);
        let start = tk - new_cached;
        cached_v.resize(h * new_cached * vd, 0.0);
        for hi in 0..h {
            cached_v[hi * new_cached * vd..(hi + 1) * new_cached * vd]
                .copy_from_slice(&vh[(hi * tk + start) * vd..(hi + 1) * tk * vd]);
        }
        self.out_proj.apply(&out_v, t)
    }
}

#[derive(Debug, Clone)]
struct ZipNonlinAttn {
    in_proj: Linear,
    out_proj: Linear,
    hidden: usize,
}

impl ZipNonlinAttn {
    fn load(ar: &mut TzfArchive<'_>, prefix: &str, dim: usize) -> Result<Self, String> {
        let hidden = (3 * dim) / 4;
        let in_proj = ar.take_linear(
            &format!("{prefix}.in_proj"),
            true,
            Some(3 * hidden),
            Some(dim),
        )?;
        let out_proj =
            ar.take_linear(&format!("{prefix}.out_proj"), true, Some(dim), Some(hidden))?;
        Ok(Self {
            in_proj,
            out_proj,
            hidden,
        })
    }

    fn forward(&self, x: &[f32], t: usize, head0_weights: &[f32]) -> Vec<f32> {
        let hc = self.hidden;
        let sxy = self.in_proj.apply(x, t);
        let mut v = vec![0.0f32; t * hc];
        let mut y = vec![0.0f32; t * hc];
        for i in 0..t {
            let row = &sxy[i * 3 * hc..(i + 1) * 3 * hc];
            let s = &row[..hc];
            let xr = &row[hc..2 * hc];
            let yr = &row[2 * hc..3 * hc];
            let vr = &mut v[i * hc..(i + 1) * hc];
            for c in 0..hc {
                vr[c] = xr[c] * tanh_fast(s[c]);
            }
            y[i * hc..(i + 1) * hc].copy_from_slice(yr);
        }
        drop(sxy);

        let mut out = gemm_attn_wv(head0_weights, t, t, &v, hc, hc, 0);
        for (a, &b) in out.iter_mut().zip(&y) {
            *a *= b;
        }
        self.out_proj.apply(&out, t)
    }

    /// Incremental chunked nonlinear attention using per-layer `cached_v` ring buffer.
    fn forward_chunk(
        &self,
        x: &[f32],
        t: usize,
        head0_weights: &[f32],
        cached_v: &mut Vec<f32>,
        cached_len: usize,
        max_left: usize,
    ) -> Vec<f32> {
        let hc = self.hidden;
        let tk = cached_len + t;
        let sxy = self.in_proj.apply(x, t);
        let mut v_full = vec![0.0f32; tk * hc];
        if cached_len > 0 {
            v_full[..cached_len * hc].copy_from_slice(&cached_v[..cached_len * hc]);
        }
        let mut y = vec![0.0f32; t * hc];
        for i in 0..t {
            let row = &sxy[i * 3 * hc..(i + 1) * 3 * hc];
            let s = &row[..hc];
            let xr = &row[hc..2 * hc];
            let yr = &row[2 * hc..3 * hc];
            let vr = &mut v_full[(cached_len + i) * hc..(cached_len + i + 1) * hc];
            for c in 0..hc {
                vr[c] = xr[c] * tanh_fast(s[c]);
            }
            y[i * hc..(i + 1) * hc].copy_from_slice(yr);
        }
        drop(sxy);

        let mut out = gemm_attn_wv(head0_weights, t, tk, &v_full, hc, hc, 0);
        for (a, &b) in out.iter_mut().zip(&y) {
            *a *= b;
        }

        let new_cached = tk.min(max_left);
        let start = tk - new_cached;
        cached_v.resize(new_cached * hc, 0.0);
        cached_v.copy_from_slice(&v_full[start * hc..tk * hc]);
        self.out_proj.apply(&out, t)
    }
}

#[derive(Debug, Clone)]
struct ZipConv {
    in_proj: Linear,
    causal_w: Vec<f32>,    // half_k x dim (tap-major)
    causal_b: Vec<f32>,    // dim
    chunk_w: Vec<f32>,     // k x dim (tap-major)
    chunk_b: Vec<f32>,     // dim
    left_scale: Vec<f32>,  // k x dim (tap-major)
    right_scale: Vec<f32>, // k x dim (tap-major)
    out_proj: Linear,
    dim: usize,
    kernel: usize,
}

impl ZipConv {
    fn load(
        ar: &mut TzfArchive<'_>,
        prefix: &str,
        dim: usize,
        kernel: usize,
    ) -> Result<Self, String> {
        let half_k = kernel / 2 + 1;
        let in_proj =
            ar.take_linear(&format!("{prefix}.in_proj"), true, Some(2 * dim), Some(dim))?;
        let cw_raw = ar.take_f32_vec(
            &format!("{prefix}.depthwise_conv.causal_conv.weight"),
            dim * half_k,
        )?;
        let causal_w = transpose_2d(&cw_raw, dim, half_k);
        let causal_b =
            ar.take_f32_vec(&format!("{prefix}.depthwise_conv.causal_conv.bias"), dim)?;
        let kw_raw = ar.take_f32_vec(
            &format!("{prefix}.depthwise_conv.chunkwise_conv.weight"),
            dim * kernel,
        )?;
        let chunk_w = transpose_2d(&kw_raw, dim, kernel);
        let chunk_b =
            ar.take_f32_vec(&format!("{prefix}.depthwise_conv.chunkwise_conv.bias"), dim)?;
        let chunk_scale = ar.take_f32_vec(
            &format!("{prefix}.depthwise_conv.chunkwise_conv_scale"),
            2 * dim * kernel,
        )?;
        let left_scale = transpose_2d(&chunk_scale[..dim * kernel], dim, kernel);
        let right_scale = transpose_2d(&chunk_scale[dim * kernel..2 * dim * kernel], dim, kernel);
        let out_proj = ar.take_linear(&format!("{prefix}.out_proj"), true, Some(dim), Some(dim))?;
        Ok(Self {
            in_proj,
            causal_w,
            causal_b,
            chunk_w,
            chunk_b,
            left_scale,
            right_scale,
            out_proj,
            dim,
            kernel,
        })
    }

    fn forward(&self, x: &[f32], t: usize, chunk: usize) -> Vec<f32> {
        let d = self.dim;
        let k = self.kernel;
        let left_pad = k / 2;
        let half_k = left_pad + 1;

        let xs = self.in_proj.apply(x, t);
        let mut x_part = vec![0.0f32; t * d];
        let mut gate = vec![0.0f32; t * d];
        for i in 0..t {
            let row = &xs[i * 2 * d..(i + 1) * 2 * d];
            x_part[i * d..(i + 1) * d].copy_from_slice(&row[..d]);
            gate[i * d..(i + 1) * d].copy_from_slice(&row[d..2 * d]);
        }
        drop(xs);
        sigmoid_inplace(&mut gate);
        for (a, &b) in x_part.iter_mut().zip(&gate) {
            *a *= b;
        }
        drop(gate);

        // 1. Causal depthwise conv (kernel = left_pad + 1, left padded with zeros)
        let mut y = vec![0.0f32; t * d];
        for i in 0..t {
            let dst = &mut y[i * d..(i + 1) * d];
            dst.copy_from_slice(&self.causal_b);
            let tap_start = left_pad.saturating_sub(i);
            for tap in tap_start..half_k {
                let ti = i + tap - left_pad;
                let w = &self.causal_w[tap * d..(tap + 1) * d];
                let src = &x_part[ti * d..(ti + 1) * d];
                fma_slice_f32(dst, w, src);
            }
        }

        // 2. Chunkwise depthwise conv with boundary correction scale
        let cs = if chunk == 0 || chunk > t { t } else { chunk };
        let mut cstart = 0usize;
        let mut acc = vec![0.0f32; d];
        while cstart < t {
            let cend = (cstart + cs).min(t);
            let clen = cs; // right-padded to full chunk_size with zeros in ChunkCausalDepthwiseConv1d
            let valid_len = cend - cstart;
            for pos in 0..valid_len {
                let i = cstart + pos;
                acc.copy_from_slice(&self.chunk_b);
                let tap_lo = left_pad.saturating_sub(pos);
                let tap_hi = k.min(valid_len + left_pad - pos);
                for tap in tap_lo..tap_hi {
                    let ti = cstart + pos + tap - left_pad;
                    let w = &self.chunk_w[tap * d..(tap + 1) * d];
                    let src = &x_part[ti * d..(ti + 1) * d];
                    fma_slice_f32(&mut acc, w, src);
                }
                let dst = &mut y[i * d..(i + 1) * d];
                let from_right = clen - 1 - pos;
                match (pos < k, from_right < k) {
                    (false, false) => add_slice_f32(dst, &acc),
                    (true, false) => {
                        let le = &self.left_scale[pos * d..(pos + 1) * d];
                        add_slice_f32(dst, &acc);
                        fma_slice_f32(dst, &acc, le);
                    }
                    (false, true) => {
                        let re = &self.right_scale[(k - 1 - from_right) * d..(k - from_right) * d];
                        add_slice_f32(dst, &acc);
                        fma_slice_f32(dst, &acc, re);
                    }
                    (true, true) => {
                        let le = &self.left_scale[pos * d..(pos + 1) * d];
                        let re = &self.right_scale[(k - 1 - from_right) * d..(k - from_right) * d];
                        for c in 0..d {
                            dst[c] += acc[c] * (1.0 + le[c] + re[c]);
                        }
                    }
                }
            }
            cstart = cend;
        }

        swoosh_r_inplace(&mut y);
        self.out_proj.apply(&y, t)
    }

    /// Incremental chunked causal + chunkwise depthwise conv with persistent `cached_conv`
    /// (`left_pad * d` frames). Exact bit-for-bit parity with offline chunked `ZipConv`.
    fn forward_chunk(&self, x: &[f32], t: usize, cached_conv: &mut Vec<f32>) -> Vec<f32> {
        let d = self.dim;
        let k = self.kernel;
        let left_pad = k / 2;
        let half_k = left_pad + 1;

        if cached_conv.len() != left_pad * d {
            cached_conv.clear();
            cached_conv.resize(left_pad * d, 0.0);
        }

        let xs = self.in_proj.apply(x, t);
        let mut x_ext = vec![0.0f32; (left_pad + t) * d];
        x_ext[..left_pad * d].copy_from_slice(cached_conv);
        let mut gate = vec![0.0f32; t * d];
        for i in 0..t {
            let row = &xs[i * 2 * d..(i + 1) * 2 * d];
            x_ext[(left_pad + i) * d..(left_pad + i + 1) * d].copy_from_slice(&row[..d]);
            gate[i * d..(i + 1) * d].copy_from_slice(&row[d..2 * d]);
        }
        drop(xs);
        sigmoid_inplace(&mut gate);
        for (a, &b) in x_ext[left_pad * d..].iter_mut().zip(&gate) {
            *a *= b;
        }
        drop(gate);
        // Update causal conv state to last `left_pad` frames of `x_ext`
        cached_conv.copy_from_slice(&x_ext[t * d..(left_pad + t) * d]);

        // 1. Causal depthwise conv over `[cached_conv, x_part]`
        let mut y = vec![0.0f32; t * d];
        for i in 0..t {
            let dst = &mut y[i * d..(i + 1) * d];
            dst.copy_from_slice(&self.causal_b);
            for tap in 0..half_k {
                let w = &self.causal_w[tap * d..(tap + 1) * d];
                let src = &x_ext[(i + tap) * d..(i + tap + 1) * d];
                fma_slice_f32(dst, w, src);
            }
        }

        // 2. Chunkwise depthwise conv local to this chunk `0..t`
        let x_part = &x_ext[left_pad * d..];
        let mut acc = vec![0.0f32; d];
        for pos in 0..t {
            acc.copy_from_slice(&self.chunk_b);
            let tap_lo = left_pad.saturating_sub(pos);
            let tap_hi = k.min(t + left_pad - pos);
            for tap in tap_lo..tap_hi {
                let ti = pos + tap - left_pad;
                let w = &self.chunk_w[tap * d..(tap + 1) * d];
                let src = &x_part[ti * d..(ti + 1) * d];
                fma_slice_f32(&mut acc, w, src);
            }
            let dst = &mut y[pos * d..(pos + 1) * d];
            let from_right = t - 1 - pos;
            match (pos < k, from_right < k) {
                (false, false) => add_slice_f32(dst, &acc),
                (true, false) => {
                    let le = &self.left_scale[pos * d..(pos + 1) * d];
                    add_slice_f32(dst, &acc);
                    fma_slice_f32(dst, &acc, le);
                }
                (false, true) => {
                    let re = &self.right_scale[(k - 1 - from_right) * d..(k - from_right) * d];
                    add_slice_f32(dst, &acc);
                    fma_slice_f32(dst, &acc, re);
                }
                (true, true) => {
                    let le = &self.left_scale[pos * d..(pos + 1) * d];
                    let re = &self.right_scale[(k - 1 - from_right) * d..(k - from_right) * d];
                    for c in 0..d {
                        dst[c] += acc[c] * (1.0 + le[c] + re[c]);
                    }
                }
            }
        }

        swoosh_r_inplace(&mut y);
        self.out_proj.apply(&y, t)
    }
}

#[derive(Debug, Clone)]
struct ZipLayerState {
    cached_len: usize,
    cached_k: Vec<f32>,
    cached_v_nonlin: Vec<f32>,
    cached_v1: Vec<f32>,
    cached_v2: Vec<f32>,
    cached_conv1: Vec<f32>,
    cached_conv2: Vec<f32>,
}

impl ZipLayerState {
    fn new() -> Self {
        Self {
            cached_len: 0,
            cached_k: Vec::new(),
            cached_v_nonlin: Vec::new(),
            cached_v1: Vec::new(),
            cached_v2: Vec::new(),
            cached_conv1: Vec::new(),
            cached_conv2: Vec::new(),
        }
    }
}

/// Persistent incremental KV-cache + Causal Conv state for zero-recompute streaming Zipformer2.
#[derive(Debug, Clone)]
pub struct ZipStreamState {
    embed_prev_c2: Vec<f32>,
    stacks: Vec<Vec<ZipLayerState>>,
}

#[derive(Debug, Clone)]
struct ZipLayer {
    attn_weights: ZipAttnWeights,
    ff1: ZipFfn,
    nonlin: ZipNonlinAttn,
    attn1: ZipSelfAttn,
    conv1: ZipConv,
    ff2: ZipFfn,
    bypass_mid: Vec<f32>,
    attn2: ZipSelfAttn,
    conv2: ZipConv,
    ff3: ZipFfn,
    norm: BiasNorm,
    bypass: Vec<f32>,
    dim: usize,
}

impl ZipLayer {
    #[allow(clippy::too_many_arguments)]
    fn load(
        ar: &mut TzfArchive<'_>,
        prefix: &str,
        dim: usize,
        pos_dim: usize,
        heads: usize,
        q_dim: usize,
        p_dim: usize,
        v_dim: usize,
        kernel: usize,
    ) -> Result<Self, String> {
        let attn_weights = ZipAttnWeights::load(
            ar,
            &format!("{prefix}.self_attn_weights"),
            dim,
            pos_dim,
            heads,
            q_dim,
            p_dim,
        )?;
        let ff1 = ZipFfn::load(ar, &format!("{prefix}.feed_forward1"), dim)?;
        let nonlin = ZipNonlinAttn::load(ar, &format!("{prefix}.nonlin_attention"), dim)?;
        let attn1 = ZipSelfAttn::load(ar, &format!("{prefix}.self_attn1"), dim, heads, v_dim)?;
        let conv1 = ZipConv::load(ar, &format!("{prefix}.conv_module1"), dim, kernel)?;
        let ff2 = ZipFfn::load(ar, &format!("{prefix}.feed_forward2"), dim)?;
        let bypass_mid = ar.take_f32_vec(&format!("{prefix}.bypass_mid.bypass_scale"), dim)?;
        let attn2 = ZipSelfAttn::load(ar, &format!("{prefix}.self_attn2"), dim, heads, v_dim)?;
        let conv2 = ZipConv::load(ar, &format!("{prefix}.conv_module2"), dim, kernel)?;
        let ff3 = ZipFfn::load(ar, &format!("{prefix}.feed_forward3"), dim)?;
        let norm = BiasNorm::load(ar, &format!("{prefix}.norm"), dim)?;
        let bypass = ar.take_f32_vec(&format!("{prefix}.bypass.bypass_scale"), dim)?;
        Ok(Self {
            attn_weights,
            ff1,
            nonlin,
            attn1,
            conv1,
            ff2,
            bypass_mid,
            attn2,
            conv2,
            ff3,
            norm,
            bypass,
            dim,
        })
    }

    fn forward(
        &self,
        src: &mut [f32],
        t: usize,
        pos_emb: &[f32],
        chunk: usize,
        left_chunks: usize,
    ) {
        let d = self.dim;
        let orig = src.to_vec();

        let aw = self
            .attn_weights
            .forward(src, t, pos_emb, chunk, left_chunks);

        let f1 = self.ff1.forward(src, t);
        add_slice(src, &f1);

        let na = self.nonlin.forward(src, t, &aw[..t * t]);
        add_slice(src, &na);

        let a1 = self.attn1.forward(src, t, &aw);
        add_slice(src, &a1);

        let c1 = self.conv1.forward(src, t, chunk);
        add_slice(src, &c1);

        let f2 = self.ff2.forward(src, t);
        add_slice(src, &f2);

        // bypass_mid: orig + (src - orig) * bypass_mid
        for i in 0..t {
            bypass_inplace_f32(
                &mut src[i * d..(i + 1) * d],
                &orig[i * d..(i + 1) * d],
                &self.bypass_mid,
            );
        }

        let a2 = self.attn2.forward(src, t, &aw);
        add_slice(src, &a2);

        let c2 = self.conv2.forward(src, t, chunk);
        add_slice(src, &c2);

        let f3 = self.ff3.forward(src, t);
        add_slice(src, &f3);

        self.norm.apply(src, d);

        // bypass: orig + (src - orig) * bypass
        for i in 0..t {
            bypass_inplace_f32(
                &mut src[i * d..(i + 1) * d],
                &orig[i * d..(i + 1) * d],
                &self.bypass,
            );
        }
    }

    fn forward_chunk(
        &self,
        src: &mut [f32],
        t: usize,
        pos_emb: &[f32],
        max_left: usize,
        st: &mut ZipLayerState,
    ) {
        let d = self.dim;
        let orig = src.to_vec();
        let prev_len = st.cached_len;

        let (aw, tk) =
            self.attn_weights
                .forward_chunk(src, t, pos_emb, &mut st.cached_k, prev_len, max_left);

        let f1 = self.ff1.forward(src, t);
        add_slice(src, &f1);

        let na = self.nonlin.forward_chunk(
            src,
            t,
            &aw[..t * tk],
            &mut st.cached_v_nonlin,
            prev_len,
            max_left,
        );
        add_slice(src, &na);

        let a1 = self
            .attn1
            .forward_chunk(src, t, &aw, &mut st.cached_v1, prev_len, max_left);
        add_slice(src, &a1);

        let c1 = self.conv1.forward_chunk(src, t, &mut st.cached_conv1);
        add_slice(src, &c1);

        let f2 = self.ff2.forward(src, t);
        add_slice(src, &f2);

        for i in 0..t {
            bypass_inplace_f32(
                &mut src[i * d..(i + 1) * d],
                &orig[i * d..(i + 1) * d],
                &self.bypass_mid,
            );
        }

        let a2 = self
            .attn2
            .forward_chunk(src, t, &aw, &mut st.cached_v2, prev_len, max_left);
        add_slice(src, &a2);

        let c2 = self.conv2.forward_chunk(src, t, &mut st.cached_conv2);
        add_slice(src, &c2);

        let f3 = self.ff3.forward(src, t);
        add_slice(src, &f3);

        self.norm.apply(src, d);

        for i in 0..t {
            bypass_inplace_f32(
                &mut src[i * d..(i + 1) * d],
                &orig[i * d..(i + 1) * d],
                &self.bypass,
            );
        }
        st.cached_len = tk.min(max_left);
    }
}

#[derive(Debug, Clone)]
struct ZipStack {
    ds: usize,
    dim: usize,
    downsample: Option<SimpleDownsample>,
    layers: Vec<ZipLayer>,
    out_combiner: Option<Vec<f32>>,
}

impl ZipStack {
    fn forward(
        &self,
        x: &[f32],
        t: usize,
        pos_dim: usize,
        chunk: usize,
        left_chunks: usize,
    ) -> Vec<f32> {
        let d = self.dim;
        if self.ds <= 1 {
            let mut h = x.to_vec();
            let pe = compact_rel_pos_encoding(t, pos_dim);
            for lyr in &self.layers {
                lyr.forward(&mut h, t, &pe, chunk, left_chunks);
            }
            return h;
        }

        let (Some(ds_mod), Some(comb)) = (&self.downsample, &self.out_combiner) else {
            return x.to_vec();
        };
        let (mut h, td) = ds_mod.forward(x, t, d);
        let c_ds = if chunk > 0 {
            (chunk / self.ds).max(1)
        } else {
            0
        };
        let pe = compact_rel_pos_encoding(td, pos_dim);
        for lyr in &self.layers {
            lyr.forward(&mut h, td, &pe, c_ds, left_chunks);
        }

        // SimpleUpsample (repeat each frame `ds` times, truncate to `t`) + out_combiner BypassModule
        let mut out = vec![0.0f32; t * d];
        for i in 0..t {
            let src_i = (i / self.ds).min(td.saturating_sub(1));
            let srow = &h[src_i * d..(src_i + 1) * d];
            let orow = &x[i * d..(i + 1) * d];
            let drow = &mut out[i * d..(i + 1) * d];
            for c in 0..d {
                drow[c] = orow[c] + (srow[c] - orow[c]) * comb[c];
            }
        }
        out
    }

    fn forward_chunk(
        &self,
        x: &[f32],
        t: usize,
        pos_dim: usize,
        left_context_50hz: usize,
        layer_states: &mut [ZipLayerState],
    ) -> Vec<f32> {
        let d = self.dim;
        let max_left = (left_context_50hz / self.ds).max(1);
        if self.ds <= 1 {
            let mut h = x.to_vec();
            let cached_len = layer_states.first().map_or(0, |s| s.cached_len);
            let pe = compact_rel_pos_encoding_range(cached_len + t, t, pos_dim);
            for (lyr, st) in self.layers.iter().zip(layer_states.iter_mut()) {
                lyr.forward_chunk(&mut h, t, &pe, max_left, st);
            }
            return h;
        }

        let (Some(ds_mod), Some(comb)) = (&self.downsample, &self.out_combiner) else {
            return x.to_vec();
        };
        let (mut h, td) = ds_mod.forward(x, t, d);
        let cached_len = layer_states.first().map_or(0, |s| s.cached_len);
        let pe = compact_rel_pos_encoding_range(cached_len + td, td, pos_dim);
        for (lyr, st) in self.layers.iter().zip(layer_states.iter_mut()) {
            lyr.forward_chunk(&mut h, td, &pe, max_left, st);
        }

        let mut out = vec![0.0f32; t * d];
        for i in 0..t {
            let src_i = (i / self.ds).min(td.saturating_sub(1));
            let srow = &h[src_i * d..(src_i + 1) * d];
            let orow = &x[i * d..(i + 1) * d];
            let drow = &mut out[i * d..(i + 1) * d];
            for c in 0..d {
                drow[c] = orow[c] + (srow[c] - orow[c]) * comb[c];
            }
        }
        out
    }
}

/// Complete Zipformer2 v9a acoustic encoder.
#[derive(Debug, Clone)]
pub struct ZipEncoder {
    embed: ZipEmbed,
    stacks: Vec<ZipStack>,
    downsample_output: SimpleDownsample,
    pos_dim: usize,
    /// Base 50 Hz embedding dimension (`encoder_dim.0`).
    pub d0: usize,
    /// Output encoder feature dimension (`max(encoder_dim)`).
    pub enc_dim: usize,
    /// Output downsampling factor relative to 50 Hz (`2`).
    pub out_ds: usize,
}

impl ZipEncoder {
    /// Loads a Zipformer2 v9a encoder from a `TZF3`/`TZF4`/`TZF6`/`TZF8` archive.
    pub fn load(ar: &mut TzfArchive<'_>) -> Result<Self, String> {
        let n_stacks = ar.cfg_usize("n_stacks", 1, 16)?;
        let pos_dim = ar.cfg_usize("pos_dim", 4, 512)?;
        let out_ds = ar.cfg_usize_or("output_downsampling_factor", 2, 1, 8)?;
        let d0 = ar.cfg_usize("encoder_dim.0", 8, 2048)?;
        let embed = ZipEmbed::load(ar, d0)?;

        let mut stacks = Vec::with_capacity(n_stacks);
        let mut max_dim = d0;
        for s in 0..n_stacks {
            let ds = ar.cfg_usize(&format!("downsampling_factor.{s}"), 1, 16)?;
            let dim = ar.cfg_usize(&format!("encoder_dim.{s}"), 8, 2048)?;
            max_dim = max_dim.max(dim);
            let n_layers = ar.cfg_usize(&format!("num_encoder_layers.{s}"), 1, 64)?;
            let heads = ar.cfg_usize(&format!("num_heads.{s}"), 1, 32)?;
            let q_dim = ar.cfg_usize(&format!("query_head_dim.{s}"), 4, 256)?;
            let p_dim = ar.cfg_usize(&format!("pos_head_dim.{s}"), 1, 64)?;
            let v_dim = ar.cfg_usize(&format!("value_head_dim.{s}"), 4, 256)?;
            let kernel = ar.cfg_usize(&format!("cnn_module_kernel.{s}"), 3, 127)?;

            let (downsample, layer_root, out_combiner) = if ds > 1 {
                let dsm =
                    SimpleDownsample::load(ar, &format!("encoder.encoders.{s}.downsample"), ds)?;
                let comb = ar.take_f32_vec(
                    &format!("encoder.encoders.{s}.out_combiner.bypass_scale"),
                    dim,
                )?;
                (
                    Some(dsm),
                    format!("encoder.encoders.{s}.encoder"),
                    Some(comb),
                )
            } else {
                (None, format!("encoder.encoders.{s}"), None)
            };

            let mut layers = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                let pref = format!("{layer_root}.layers.{l}");
                layers.push(ZipLayer::load(
                    ar, &pref, dim, pos_dim, heads, q_dim, p_dim, v_dim, kernel,
                )?);
            }
            stacks.push(ZipStack {
                ds,
                dim,
                downsample,
                layers,
                out_combiner,
            });
        }

        let downsample_output = SimpleDownsample::load(ar, "encoder.downsample_output", out_ds)?;
        Ok(Self {
            embed,
            stacks,
            downsample_output,
            pos_dim,
            d0,
            enc_dim: max_dim,
            out_ds,
        })
    }

    /// Runs the Zipformer2 encoder on `(n_frames x 80)` log-mel features and returns
    /// `(enc_frames, num_output_frames)`.
    #[must_use]
    pub fn encode(
        &self,
        feats: &[f32],
        n_frames: usize,
        lang_embed: &[f32],
        chunk_size: usize,
        left_context_frames: usize,
    ) -> (Vec<f32>, usize) {
        if n_frames < 9 {
            return (Vec::new(), 0);
        }
        let (mut x, t) = self.embed.forward(feats, n_frames);
        let d0 = self.d0;
        if lang_embed.len() >= d0 {
            for i in 0..t {
                add_slice(&mut x[i * d0..(i + 1) * d0], &lang_embed[..d0]);
            }
        }

        let left_chunks = left_context_frames
            .checked_div(chunk_size)
            .map_or(0, |v| v.max(1));

        let mut cur_d = d0;
        let mut outputs: Vec<(usize, Vec<f32>)> = Vec::with_capacity(self.stacks.len());
        for st in &self.stacks {
            let inp = convert_num_channels(&x, t, cur_d, st.dim);
            x = st.forward(&inp, t, self.pos_dim, chunk_size, left_chunks);
            cur_d = st.dim;
            outputs.push((st.dim, x.clone()));
        }

        // _get_full_dim_output: concatenate channels from most recent stack that has them
        let out_dim = self.enc_dim;
        let mut full = vec![0.0f32; t * out_dim];
        if let Some((last_d, last_out)) = outputs.last() {
            for i in 0..t {
                full[i * out_dim..i * out_dim + *last_d]
                    .copy_from_slice(&last_out[i * *last_d..(i + 1) * *last_d]);
            }
            let mut filled = *last_d;
            for (d, buf) in outputs.iter().rev().skip(1) {
                if *d > filled {
                    for i in 0..t {
                        full[i * out_dim + filled..i * out_dim + *d]
                            .copy_from_slice(&buf[i * *d + filled..(i + 1) * *d]);
                    }
                    filled = *d;
                }
            }
        }

        self.downsample_output.forward(&full, t, out_dim)
    }

    /// Creates a fresh incremental streaming state (`ZipStreamState`) with zero-initialized
    /// `ZipEmbed` lookback, per-layer KV-caches, and causal conv states.
    #[must_use]
    pub fn new_stream_state(&self) -> ZipStreamState {
        ZipStreamState {
            embed_prev_c2: Vec::new(),
            stacks: self
                .stacks
                .iter()
                .map(|st| (0..st.layers.len()).map(|_| ZipLayerState::new()).collect())
                .collect(),
        }
    }

    /// Processes a single incremental streaming chunk of `win = 2 * chunk + 13` 100 Hz mel frames
    /// with zero recomputation of prior frames, advancing per-layer KV and causal conv caches.
    pub fn encode_chunk(
        &self,
        feats: &[f32],
        n_frames: usize,
        lang_embed: &[f32],
        chunk_size: usize,
        left_context_frames: usize,
        state: &mut ZipStreamState,
    ) -> (Vec<f32>, usize) {
        if n_frames < 9 {
            return (Vec::new(), 0);
        }
        let (mut x, t) =
            self.embed
                .forward_chunk(feats, n_frames, chunk_size, &mut state.embed_prev_c2);
        let d0 = self.d0;
        if lang_embed.len() >= d0 {
            for i in 0..t {
                add_slice(&mut x[i * d0..(i + 1) * d0], &lang_embed[..d0]);
            }
        }

        let mut cur_d = d0;
        let mut outputs: Vec<(usize, Vec<f32>)> = Vec::with_capacity(self.stacks.len());
        for (st, lyr_states) in self.stacks.iter().zip(state.stacks.iter_mut()) {
            let inp = convert_num_channels(&x, t, cur_d, st.dim);
            x = st.forward_chunk(&inp, t, self.pos_dim, left_context_frames, lyr_states);
            cur_d = st.dim;
            outputs.push((st.dim, x.clone()));
        }

        let out_dim = self.enc_dim;
        let mut full = vec![0.0f32; t * out_dim];
        if let Some((last_d, last_out)) = outputs.last() {
            for i in 0..t {
                full[i * out_dim..i * out_dim + *last_d]
                    .copy_from_slice(&last_out[i * *last_d..(i + 1) * *last_d]);
            }
            let mut filled = *last_d;
            for (d, buf) in outputs.iter().rev().skip(1) {
                if *d > filled {
                    for i in 0..t {
                        full[i * out_dim + filled..i * out_dim + *d]
                            .copy_from_slice(&buf[i * *d + filled..(i + 1) * *d]);
                    }
                    filled = *d;
                }
            }
        }

        self.downsample_output.forward(&full, t, out_dim)
    }
}
