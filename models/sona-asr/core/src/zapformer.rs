//! Full Zapformer v10 causal encoder supporting both `TZF7` (stock TinyASR) and `TZF8`
//! (dynamic `encoder_embed` channels `c0/c1/c2`, quantized `proj.weight` + `proj_t`, and
//! 4D-VQ/4D-RVQ weights). Activations are row-major `t x channels`.

use crate::fbank::FBANK_BINS;
use crate::format::TzfArchive;
use crate::math::{
    Linear, Weight, exp_f64, gemm_attn_qk, gemm_attn_wv, gemm_nt_f32, ln_f64, sigmoid_inplace,
    silu_inplace, sin_cos_f64, softmax_inplace, sum_sq, swash_inplace,
};

const FW: usize = 19; // frequency width after the 3 front-end 3x3 convolutions on 80 mel bins
const NUM_FREQS: usize = 64;

#[inline]
fn add_slice(dst: &mut [f32], src: &[f32]) {
    for (a, &b) in dst.iter_mut().zip(src) {
        *a += b;
    }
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

// --------------------------------------------------------------------------- Norms

#[derive(Debug, Clone)]
struct RmsNorm {
    scale: f32,
    eps2: f32,
}

impl RmsNorm {
    fn load(ar: &mut TzfArchive<'_>, prefix: &str) -> Result<Self, String> {
        let scale = ar.take_scalar(&format!("{prefix}.scale"))?;
        let eps = ar.take_scalar(&format!("{prefix}.eps"))?;
        Ok(Self {
            scale,
            eps2: (eps * eps).max(1e-12),
        })
    }

    fn apply(&self, x: &mut [f32], d: usize) {
        let inv_d = 1.0 / (d as f32);
        for row in x.chunks_exact_mut(d) {
            let s = sum_sq(row);
            let mult = self.scale / (s * inv_d + self.eps2).sqrt();
            for v in row.iter_mut() {
                *v *= mult;
            }
        }
    }
}

#[derive(Debug, Clone)]
struct CausalSeqNorm {
    scale: f32,
    offset: f32,
    ballast_frames: f32,
    ballast_sum: f32,
}

impl CausalSeqNorm {
    fn load(ar: &mut TzfArchive<'_>, prefix: &str) -> Result<Self, String> {
        let scale = ar.take_scalar(&format!("{prefix}.scale"))?;
        let offset = ar.take_scalar(&format!("{prefix}.offset"))?;
        let ballast_rms = ar.take_scalar(&format!("{prefix}.ballast_rms"))?;
        let bf_raw = ar.take_scalar(&format!("{prefix}.ballast_frames"))?;
        let ballast_frames = 100.0 * bf_raw.abs();
        let ballast_sum = ballast_frames * ballast_rms * ballast_rms;
        Ok(Self {
            scale,
            offset,
            ballast_frames,
            ballast_sum,
        })
    }

    fn apply(&self, x: &mut [f32], d: usize) {
        let inv_d = 1.0 / (d as f32);
        let mut run = self.ballast_sum;
        for (t, row) in x.chunks_exact_mut(d).enumerate() {
            let s = sum_sq(row);
            run += s * inv_d;
            let len = self.ballast_frames + ((t + 1) as f32);
            let mult = self.scale * (len / run.max(1e-12)).sqrt() + self.offset;
            for v in row.iter_mut() {
                *v *= mult;
            }
        }
    }
}

// --------------------------------------------------------------------------- Front-end (ZapEmbed)

#[derive(Debug, Clone)]
struct ZapEmbed {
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
}

/// 3x3 Conv2d + Swash using PyTorch `(ci, a, b)` im2col column order so `Linear` weights work
/// natively with FP32, INT8, INT4, and 4D-VQ/4D-RVQ without column permutation.
#[allow(clippy::too_many_arguments)]
fn conv3_swash(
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
    swash_inplace(&mut yb);
    if pad_t == 0 {
        (yb, to, fo)
    } else {
        let mut y = vec![0.0f32; (to + 2 * pad_t) * fo * cout];
        let start = pad_t * fo * cout;
        y[start..start + yb.len()].copy_from_slice(&yb);
        (y, to, fo)
    }
}

impl ZapEmbed {
    fn load(ar: &mut TzfArchive<'_>, d0: usize) -> Result<Self, String> {
        let c0_shape = ar
            .tensor_shape("encoder_embed.conv.0.weight")
            .ok_or_else(|| "zapformer: missing encoder_embed.conv.0.weight".to_string())?
            .to_vec();
        let c1_shape = ar
            .tensor_shape("encoder_embed.conv.3.weight")
            .ok_or_else(|| "zapformer: missing encoder_embed.conv.3.weight".to_string())?
            .to_vec();
        let c2_shape = ar
            .tensor_shape("encoder_embed.conv.5.weight")
            .ok_or_else(|| "zapformer: missing encoder_embed.conv.5.weight".to_string())?
            .to_vec();

        let c0_ch = *c0_shape
            .first()
            .ok_or_else(|| "zapformer: invalid conv.0 shape".to_string())?;
        let c1_ch = *c1_shape
            .first()
            .ok_or_else(|| "zapformer: invalid conv.3 shape".to_string())?;
        let c2_ch = *c2_shape
            .first()
            .ok_or_else(|| "zapformer: invalid conv.5 shape".to_string())?;

        let c0 = ar.take_linear("encoder_embed.conv.0", true, Some(c0_ch), Some(9))?;
        let c1 = ar.take_linear("encoder_embed.conv.3", true, Some(c1_ch), Some(c0_ch * 9))?;
        let c2 = ar.take_linear("encoder_embed.conv.5", true, Some(c2_ch), Some(c1_ch * 9))?;

        let dw_raw = ar.take_f32_vec("encoder_embed.convnext.depthwise_conv.weight", c2_ch * 49)?;
        let dw_w = transpose_2d(&dw_raw, c2_ch, 49);
        let dw_b = ar.take_f32_vec("encoder_embed.convnext.depthwise_conv.bias", c2_ch)?;

        let pw1 = ar.take_linear(
            "encoder_embed.convnext.pointwise_conv1",
            true,
            None,
            Some(c2_ch),
        )?;
        let pw2 = ar.take_linear(
            "encoder_embed.convnext.pointwise_conv2",
            true,
            Some(c2_ch),
            Some(pw1.out_dim()),
        )?;
        let out = ar.take_linear("encoder_embed.out", true, Some(d0), Some(FW * c2_ch))?;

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
        })
    }

    /// Features `(t x 80)` -> `(tc x d0)` with `tc = (t - 7) / 2` (requires `t >= 9`).
    fn forward(&self, feats: &[f32], t: usize) -> (Vec<f32>, usize) {
        let (x0, t0, f0) = conv3_swash(feats, t, FBANK_BINS, 1, &self.c0, 1, 1, 1, 0);
        let (x1, t1, f1) = conv3_swash(&x0, t0, f0, self.c0_ch, &self.c1, 2, 2, 0, 0);
        drop(x0);
        let (rows, tc, _) = conv3_swash(&x1, t1, f1, self.c1_ch, &self.c2, 1, 2, 0, 3);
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
                        for c in 0..c3 {
                            dst[c] += w_tap[c] * x_tap[c];
                        }
                    }
                }
            }
        }
        let mut h = self.pw1.apply(&y, tc * FW);
        drop(y);
        swash_inplace(&mut h);
        let mut z = self.pw2.apply(&h, tc * FW);
        drop(h);
        add_slice(&mut z, &rows[3 * row_len..(3 + tc) * row_len]);
        drop(rows);

        // Permute each frame from `(f, c)` to PyTorch's `(c, f)` so `self.out` works natively
        // with FP32, INT8, INT4, and 4D-VQ/4D-RVQ weights.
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
        for v in &mut out {
            *v *= 0.15;
        }
        (out, tc)
    }
}

// --------------------------------------------------------------------------- Relative Positional Basis

/// Triangular angular-frequency basis for relative lags `-(t - 1)..=(t - 1)`.
/// Returns row-major `(2*t - 1) x (2 * NUM_FREQS)` where each row is `[re[0..64], im[0..64]]`.
#[must_use]
pub(crate) fn angular_freq_basis(t: usize) -> Vec<f32> {
    let low = 0.001_f64;
    let lo = ln_f64(low);
    let hi = ln_f64(1.0 + low);
    let mut freqs = [0.0_f64; NUM_FREQS];
    for (k, freq) in freqs.iter_mut().enumerate().skip(1) {
        let a = lo + (hi - lo) * (k as f64) / ((NUM_FREQS - 1) as f64);
        *freq = core::f64::consts::PI * (exp_f64(a) - low);
    }
    let mut wl = [0.0_f64; NUM_FREQS];
    let mut wr = [0.0_f64; NUM_FREQS];
    let mut sf = [0.0_f64; NUM_FREQS];
    for k in 0..NUM_FREQS {
        wl[k] = if k == 0 {
            freqs[1] - freqs[0]
        } else {
            freqs[k] - freqs[k - 1]
        };
        wr[k] = if k + 1 == NUM_FREQS {
            freqs[NUM_FREQS - 1] - freqs[NUM_FREQS - 2]
        } else {
            freqs[k + 1] - freqs[k]
        };
        sf[k] = 0.5 * (wl[k] + wr[k]);
    }

    let n_lags = 2 * t - 1;
    let nf2 = 2 * NUM_FREQS;
    let mut basis = vec![0.0f32; n_lags * nf2];
    let zero_idx = t - 1;
    for k in 0..NUM_FREQS {
        basis[zero_idx * nf2 + k] = 1.0;
    }
    for d in 1..t {
        let dt = d as f64;
        let t2 = dt * dt;
        let pos_off = (zero_idx + d) * nf2;
        let neg_off = (zero_idx - d) * nf2;
        for k in 0..NUM_FREQS {
            let c = freqs[k];
            let (s0, c0) = sin_cos_f64(c * dt);
            let (sr, cr) = sin_cos_f64((c - wr[k]) * dt);
            let (sl, cl) = sin_cos_f64((c + wl[k]) * dt);
            let inv_sf = 1.0 / sf[k];
            let re = (((c0 - cr) / (wr[k] * t2) + (c0 - cl) / (wl[k] * t2)) * inv_sf) as f32;
            let im = (((s0 - sr) / (wr[k] * t2) + (s0 - sl) / (wl[k] * t2)) * inv_sf) as f32;
            basis[pos_off + k] = re;
            basis[pos_off + NUM_FREQS + k] = im;
            basis[neg_off + k] = re;
            basis[neg_off + NUM_FREQS + k] = -im;
        }
    }
    basis
}

// --------------------------------------------------------------------------- Zapformer Blocks

#[derive(Debug, Clone)]
struct ZapFfn {
    in_proj: Linear,
    out_proj: Linear,
}

impl ZapFfn {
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
        silu_inplace(&mut h);
        self.out_proj.apply(&h, t)
    }
}

#[derive(Debug, Clone)]
struct ZapConv {
    in_proj: Linear,
    dw_w: Vec<f32>, // kernel x dim (tap-major)
    wm_w: Vec<f32>, // dim
    out_proj: Linear,
    dim: usize,
    kernel: usize,
}

impl ZapConv {
    fn load(
        ar: &mut TzfArchive<'_>,
        prefix: &str,
        dim: usize,
        kernel: usize,
    ) -> Result<Self, String> {
        let in_proj =
            ar.take_linear(&format!("{prefix}.in_proj"), true, Some(2 * dim), Some(dim))?;
        let dw_raw = ar.take_f32_vec(&format!("{prefix}.depthwise_conv.weight"), dim * kernel)?;
        let dw_w = transpose_2d(&dw_raw, dim, kernel);
        let wm_w = ar.take_f32_vec(&format!("{prefix}.weighted_mean.weights"), dim)?;
        let out_proj = ar.take_linear(&format!("{prefix}.out_proj"), true, Some(dim), Some(dim))?;
        Ok(Self {
            in_proj,
            dw_w,
            wm_w,
            out_proj,
            dim,
            kernel,
        })
    }

    fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        let d = self.dim;
        let k = self.kernel;
        let left_pad = k - 1;

        let xs: Vec<f32> = x.iter().map(|&v| v * 3.0).collect();
        let xy = self.in_proj.apply(&xs, t);
        drop(xs);

        let mut x_part = vec![0.0f32; t * d];
        let mut y_gate = vec![0.0f32; t * d];
        for i in 0..t {
            let src = &xy[i * 2 * d..(i + 1) * 2 * d];
            x_part[i * d..(i + 1) * d].copy_from_slice(&src[..d]);
            y_gate[i * d..(i + 1) * d].copy_from_slice(&src[d..2 * d]);
        }
        drop(xy);
        sigmoid_inplace(&mut y_gate);

        let mut h = vec![0.0f32; t * d];
        let mut cumsum = vec![0.0f32; d];
        for i in 0..t {
            let cur = &x_part[i * d..(i + 1) * d];
            for c in 0..d {
                cumsum[c] += cur[c];
            }
            let inv_n = 1.0 / ((i + 1) as f32);
            let dst = &mut h[i * d..(i + 1) * d];
            let j0 = left_pad.saturating_sub(i);
            for j in j0..k {
                let ti = i + j - left_pad;
                let w_tap = &self.dw_w[j * d..(j + 1) * d];
                let x_tap = &x_part[ti * d..(ti + 1) * d];
                for c in 0..d {
                    dst[c] += w_tap[c] * x_tap[c];
                }
            }
            let yg = &y_gate[i * d..(i + 1) * d];
            for c in 0..d {
                dst[c] = (dst[c] + cumsum[c] * inv_n * self.wm_w[c]) * yg[c];
            }
        }
        drop(x_part);
        drop(y_gate);

        silu_inplace(&mut h);
        self.out_proj.apply(&h, t)
    }
}

#[derive(Debug, Clone)]
struct ZapAttn {
    in_norm: RmsNorm,
    qkp_in_proj: Linear,
    rel_w: Vec<f32>, // (heads * pd) x (2 * NUM_FREQS)
    vg_in_proj: Linear,
    wm_w: Vec<f32>, // heads * vd
    out_proj: Linear,
    heads: usize,
    qd: usize,
    pd: usize,
    vd: usize,
}

impl ZapAttn {
    #[allow(clippy::too_many_arguments)]
    fn load(
        ar: &mut TzfArchive<'_>,
        prefix: &str,
        dim: usize,
        heads: usize,
        qd: usize,
        pd: usize,
        vd: usize,
    ) -> Result<Self, String> {
        let nf2 = 2 * NUM_FREQS;
        let in_norm = RmsNorm::load(ar, &format!("{prefix}.in_norm"))?;
        let qkp_in_proj = ar.take_linear(
            &format!("{prefix}.qkp_in_proj"),
            true,
            Some(heads * (2 * qd + pd)),
            Some(dim),
        )?;
        let rel_w = ar.take_f32_vec(&format!("{prefix}.rel_pos.weight"), heads * pd * nf2)?;
        let vg_in_proj = ar.take_linear(
            &format!("{prefix}.vg_in_proj"),
            true,
            Some(3 * heads * vd),
            Some(dim),
        )?;
        let wm_w = ar.take_f32_vec(&format!("{prefix}.weighted_mean.weights"), heads * vd)?;
        let out_proj = ar.take_linear(
            &format!("{prefix}.out_proj"),
            true,
            Some(dim),
            Some(heads * vd),
        )?;
        Ok(Self {
            in_norm,
            qkp_in_proj,
            rel_w,
            vg_in_proj,
            wm_w,
            out_proj,
            heads,
            qd,
            pd,
            vd,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x_qkp: &[f32],
        x_vg: &[f32],
        t: usize,
        dim: usize,
        basis: &[f32], // (2*t - 1) x (2*NUM_FREQS)
        chunk_s: usize,
        left_chunks: usize,
    ) -> Vec<f32> {
        let (h, qd, pd, vd) = (self.heads, self.qd, self.pd, self.vd);
        let qdim = h * qd;
        let vdim = h * vd;
        let qkp_dim = 2 * qdim + h * pd;
        let n_lags = 2 * t - 1;
        let nf2 = 2 * NUM_FREQS;

        let mut xq = x_qkp.to_vec();
        self.in_norm.apply(&mut xq, dim);
        let qkp = self.qkp_in_proj.apply(&xq, t);
        drop(xq);

        // rwb = rel_w ((h*pd) x nf2) @ basis^T (nf2 x n_lags) -> (h*pd) x n_lags
        let rwb = gemm_nt_f32(&self.rel_w, h * pd, nf2, basis, n_lags);

        let vg = self.vg_in_proj.apply(x_vg, t);
        let mut v_all = vec![0.0f32; t * vdim];
        let mut g_in = vec![0.0f32; t * vdim];
        let mut g_out = vec![0.0f32; t * vdim];
        for i in 0..t {
            let src = &vg[i * 3 * vdim..(i + 1) * 3 * vdim];
            v_all[i * vdim..(i + 1) * vdim].copy_from_slice(&src[..vdim]);
            g_in[i * vdim..(i + 1) * vdim].copy_from_slice(&src[vdim..2 * vdim]);
            g_out[i * vdim..(i + 1) * vdim].copy_from_slice(&src[2 * vdim..3 * vdim]);
        }
        drop(vg);
        sigmoid_inplace(&mut g_in);
        sigmoid_inplace(&mut g_out);
        for (v, &g) in v_all.iter_mut().zip(&g_in) {
            *v *= g;
        }
        drop(g_in);

        let mut wm = vec![0.0f32; t * vdim];
        let mut cumsum = vec![0.0f32; vdim];
        for i in 0..t {
            let vrow = &v_all[i * vdim..(i + 1) * vdim];
            let wrow = &mut wm[i * vdim..(i + 1) * vdim];
            let inv_n = 1.0 / ((i + 1) as f32);
            for c in 0..vdim {
                cumsum[c] += vrow[c];
                wrow[c] = cumsum[c] * inv_n * self.wm_w[c];
            }
        }

        let k_scale = 1.0 / (qd as f32).sqrt();
        let mut out_v = vec![0.0f32; t * vdim];
        let mut qh = vec![0.0f32; t * qd];
        let mut ph = vec![0.0f32; t * pd];

        for hi in 0..h {
            for i in 0..t {
                let row = &qkp[i * qkp_dim..(i + 1) * qkp_dim];
                let qs = &row[hi * qd..(hi + 1) * qd];
                let qdst = &mut qh[i * qd..(i + 1) * qd];
                for c in 0..qd {
                    qdst[c] = qs[c] * k_scale;
                }
                ph[i * pd..(i + 1) * pd]
                    .copy_from_slice(&row[2 * qdim + hi * pd..2 * qdim + (hi + 1) * pd]);
            }

            let mut scores = gemm_attn_qk(&qh, t, &qkp, t, qd, qkp_dim, qdim + hi * qd);

            // rwb_h is (pd x n_lags) -> transpose to (n_lags x pd) for gemm_nt_f32(ph, rwb_h_t)
            let rwb_h = &rwb[hi * pd * n_lags..(hi + 1) * pd * n_lags];
            let rwb_ht = transpose_2d(rwb_h, pd, n_lags);
            let pos_all = gemm_nt_f32(&ph, t, pd, &rwb_ht, n_lags);

            for i in 0..t {
                let srow = &mut scores[i * t..(i + 1) * t];
                let p_off = i * n_lags + (t - 1 - i);
                let prow = &pos_all[p_off..p_off + t];
                let (lo_j, hi_j) = if let Some(tc) = i.checked_div(chunk_s) {
                    let lo_c = tc.saturating_sub(left_chunks);
                    (lo_c * chunk_s, ((tc + 1) * chunk_s).min(t))
                } else {
                    (0, t)
                };
                if lo_j == 0 && hi_j == t {
                    for j in 0..t {
                        srow[j] += prow[j];
                    }
                } else {
                    for j in 0..t {
                        srow[j] = if j < lo_j || j >= hi_j {
                            -1000.0
                        } else {
                            srow[j] + prow[j]
                        };
                    }
                }
                softmax_inplace(srow);
            }

            let oh = gemm_attn_wv(&scores, t, t, &v_all, vd, vdim, hi * vd);
            for i in 0..t {
                out_v[i * vdim + hi * vd..i * vdim + (hi + 1) * vd]
                    .copy_from_slice(&oh[i * vd..(i + 1) * vd]);
            }
        }

        for i in 0..(t * vdim) {
            out_v[i] = (out_v[i] + wm[i]) * g_out[i];
        }
        self.out_proj.apply(&out_v, t)
    }
}

#[derive(Debug, Clone)]
struct ZapLayer {
    ff1: ZapFfn,
    attn: ZapAttn,
    conv: Option<ZapConv>,
    ff2: Option<ZapFfn>,
    norm: CausalSeqNorm,
}

impl ZapLayer {
    fn forward(
        &self,
        src: &mut [f32],
        t: usize,
        dim: usize,
        basis: &[f32],
        chunk_s: usize,
        left_chunks: usize,
    ) {
        let src_orig = src.to_vec();

        let f1 = self.ff1.forward(src, t);
        add_slice(src, &f1);
        drop(f1);

        let sa = self
            .attn
            .forward(&src_orig, src, t, dim, basis, chunk_s, left_chunks);
        add_slice(src, &sa);
        drop(sa);

        if let Some(conv) = &self.conv {
            let cv = conv.forward(src, t);
            add_slice(src, &cv);
            drop(cv);
            if let Some(ff2) = &self.ff2 {
                let f2 = ff2.forward(src, t);
                add_slice(src, &f2);
            }
        }

        for (s, &o) in src.iter_mut().zip(&src_orig) {
            *s = o + 0.25 * (*s - o);
        }
        self.norm.apply(src, dim);
        for v in src.iter_mut() {
            *v = v.clamp(-5.0, 5.0);
        }
    }
}

#[derive(Debug, Clone)]
struct ZapStack {
    ds: usize,
    dim: usize,
    /// Shared projection weight `(dim x (d0 * ds))`: used directly for downsample (`proj`) and
    /// transposed via `Weight::apply_transposed_into` for upsample (`proj_t`) with zero weight copy.
    proj_w: Weight,
    input_scale: f32,
    residual_scales: Vec<f32>,
    layers: Vec<ZapLayer>,
}

impl ZapStack {
    fn forward(
        &self,
        x_full: &mut [f32],
        t_pad: usize,
        d0: usize,
        chunk_size: usize,
        left_chunks: usize,
    ) {
        let t = t_pad / self.ds;
        let full_dim = d0 * self.ds;
        let dim = self.dim;
        let chunk_s = if chunk_size >= self.ds {
            chunk_size / self.ds
        } else {
            0
        };

        let mut src = vec![0.0f32; t * dim];
        self.proj_w.apply_into(x_full, t, None, &mut src);

        let mut bypass = vec![0.0f32; t * dim];
        let r0 = self.residual_scales[0];
        let isc = self.input_scale;
        for i in 0..(t * dim) {
            bypass[i] = r0 * src[i];
            src[i] *= isc;
        }

        let basis = angular_freq_basis(t);
        for (l, layer) in self.layers.iter().enumerate() {
            layer.forward(&mut src, t, dim, &basis, chunk_s, left_chunks);
            let rl = self.residual_scales[l + 1];
            for (b, &s) in bypass.iter_mut().zip(&src) {
                *b += rl * s;
            }
        }
        drop(src);

        let mut delta = vec![0.0f32; t * full_dim];
        self.proj_w.apply_transposed_into(&bypass, t, &mut delta);
        add_slice(x_full, &delta);
    }
}

// --------------------------------------------------------------------------- ZapEncoder

/// Full Zapformer v10 acoustic encoder.
#[derive(Debug, Clone)]
pub struct ZapEncoder {
    embed: ZapEmbed,
    stacks: Vec<ZapStack>,
    out_norm: RmsNorm,
    /// Base 50 Hz embedding dimension (`encoder_dim.0`).
    pub d0: usize,
    /// Output encoder dimension (`d0 * output_downsampling_factor`).
    pub enc_dim: usize,
    ds_max: usize,
    /// Output downsampling factor relative to 50 Hz (typically `2` -> 25 Hz / 40 ms).
    pub out_ds: usize,
}

impl ZapEncoder {
    /// Loads a Zapformer v10 encoder from a parsed `TzfArchive`.
    pub fn load(ar: &mut TzfArchive<'_>) -> Result<Self, String> {
        let ns = ar.cfg_usize("n_stacks", 1, 16)?;
        let d0 = ar.cfg_usize("encoder_dim.0", 4, 4096)?;
        let out_ds = ar.cfg_usize_or("output_downsampling_factor", 2, 1, 16)?;
        let enc_dim = d0
            .checked_mul(out_ds)
            .ok_or_else(|| "zapformer: enc_dim overflow".to_string())?;

        let mut stacks = Vec::with_capacity(ns);
        let mut ds_max = 1usize;
        for s in 0..ns {
            let dim = ar.cfg_usize(&format!("encoder_dim.{s}"), 4, 4096)?;
            let nl = ar.cfg_usize(&format!("num_encoder_layers.{s}"), 1, 64)?;
            let ds = ar.cfg_usize(&format!("downsampling_factor.{s}"), 1, 64)?;
            let heads = ar.cfg_usize(&format!("num_heads.{s}"), 1, 64)?;
            let qd = ar.cfg_usize(&format!("query_head_dim.{s}"), 1, 1024)?;
            let vd = ar.cfg_usize(&format!("value_head_dim.{s}"), 1, 1024)?;
            let pd = ar.cfg_usize(&format!("pos_head_dim.{s}"), 1, 1024)?;
            let kernel = ar.cfg_usize(&format!("cnn_module_kernel.{s}"), 0, 255)?;
            ds_max = ds_max.max(ds);

            let base = format!("encoder.encoders.{s}");
            let full_dim = d0
                .checked_mul(ds)
                .ok_or_else(|| "zapformer: full_dim overflow".to_string())?;
            let proj_w =
                ar.take_weight(&format!("{base}.proj.weight"), Some(dim), Some(full_dim))?;
            let input_scale = ar.take_scalar(&format!("{base}.input_scale"))?;
            let residual_scales = ar.take_f32_vec(&format!("{base}.residual_scales"), nl + 1)?;

            let mut layers = Vec::with_capacity(nl);
            for l in 0..nl {
                let p = format!("{base}.layers.{l}");
                let ff1 = ZapFfn::load(ar, &format!("{p}.feed_forward1"), dim)?;
                let attn = ZapAttn::load(ar, &format!("{p}.self_attn"), dim, heads, qd, pd, vd)?;
                let (conv, ff2) = if kernel > 0 {
                    (
                        Some(ZapConv::load(ar, &format!("{p}.conv_module"), dim, kernel)?),
                        Some(ZapFfn::load(ar, &format!("{p}.feed_forward2"), dim)?),
                    )
                } else {
                    (None, None)
                };
                let norm = CausalSeqNorm::load(ar, &format!("{p}.norm"))?;
                layers.push(ZapLayer {
                    ff1,
                    attn,
                    conv,
                    ff2,
                    norm,
                });
            }

            stacks.push(ZapStack {
                ds,
                dim,
                proj_w,
                input_scale,
                residual_scales,
                layers,
            });
        }

        if !ds_max.is_multiple_of(out_ds) {
            return Err(format!(
                "zapformer: ds_max ({ds_max}) must be a multiple of output_downsampling_factor ({out_ds})"
            ));
        }

        let out_norm = RmsNorm::load(ar, "encoder.out_norm")?;
        let embed = ZapEmbed::load(ar, d0)?;

        Ok(Self {
            embed,
            stacks,
            out_norm,
            d0,
            enc_dim,
            ds_max,
            out_ds,
        })
    }

    /// Encodes fbank features `(t x 80)` into `(t_out x enc_dim)`.
    /// `chunk_size == 0` runs full context; `chunk_size > 0` runs causal chunked streaming with
    /// `left_frames` of left context.
    #[must_use]
    pub fn encode(
        &self,
        feats: &[f32],
        t: usize,
        lang_vec: &[f32],
        chunk_size: usize,
        left_frames: usize,
    ) -> (Vec<f32>, usize) {
        if t < 9 || feats.len() < t * FBANK_BINS || lang_vec.len() != self.d0 {
            return (Vec::new(), 0);
        }
        let (mut e, tc) = self.embed.forward(feats, t);
        if tc == 0 {
            return (Vec::new(), 0);
        }
        let d0 = self.d0;
        for row in e.chunks_exact_mut(d0) {
            add_slice(row, lang_vec);
        }

        let t_pad = tc.div_ceil(self.ds_max) * self.ds_max;
        if t_pad > tc {
            let last = e[(tc - 1) * d0..tc * d0].to_vec();
            e.resize(t_pad * d0, 0.0);
            for i in tc..t_pad {
                e[i * d0..(i + 1) * d0].copy_from_slice(&last);
            }
        }

        let left_chunks = left_frames.checked_div(chunk_size).unwrap_or(0);
        for st in &self.stacks {
            st.forward(&mut e, t_pad, d0, chunk_size, left_chunks);
        }

        let t_out = tc.div_ceil(self.out_ds);
        let enc_dim = self.enc_dim;
        e.truncate(t_out * enc_dim);
        self.out_norm.apply(&mut e, enc_dim);
        (e, t_out)
    }
}
