//! Differentiable Zapformer v10 + Stateless 2-Conv Decoder + TDT Joiner on `tensa-autograd`.
//!
//! Matches every tensor name, shape, activation, causal sequence norm, and weight-tying rule of
//! `sona-asr-core` (`TZF7` & `TZF8`) for zero train-serve drift, with integrated weight-level
//! QAT hooks powered by `FusedGroupQatSteFn` (INT4g64/INT8) and `FusedVq4dQatFn` (2-bit 4D-VQ /
//! 3-bit 4D-RVQ with trainable codebooks `C1` and `C2`).
#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use std::{collections::BTreeMap, sync::Arc};

use rand::{Rng, SeedableRng, rngs::StdRng};
use tensa_audio_train::{AudioTrainError, Result};
use tensa_autograd::{
    Conv1dConfig, Conv2dConfig, FusedDepthwiseConv1dFn, FusedGroupQatSteFn, FusedRelPosSdpaFn,
    FusedSwooshFn, FusedVq4dQatFn, QatScheme, RelPosSdpaConfig, SwooshMode, Variable,
    Vq4dQatConfig, conv1d, conv2d,
};
use tensa_nn::{Conv2d, Linear, Module, Parameter, init, join_prefix};
use tensa_ops::{SharedQatOps, SharedSeqBlockOps, TrainBackend};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::config::{QatMode, ZapformerModelConfig};

const EMBED_FREQ_OUT: usize = 19;

/// Quantization specification attached to an individual 2D weight matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QatSpec {
    /// Keep tensor in full precision FP32.
    #[default]
    None,
    /// Symmetric group-wise integer quantization (`bits` in `{4, 8}`, `group` in `{32, 64, 128}`
    /// or per-row `cols`).
    IntGroup {
        /// Target bit width (`4` or `8`).
        bits: u32,
        /// Group width along columns (or `cols` for per-row).
        group: usize,
    },
    /// 4D Vector Quantization (`k2 == 0`) or 2-stage 4D Residual Vector Quantization (`k2 > 0`).
    Vq4d {
        /// Stage-1 codebook size (`1..=256`).
        k1: usize,
        /// Stage-2 residual codebook size (`0` or `1..=16`).
        k2: usize,
        /// Absmax scaling group width (`0` = per-row, else multiple of `4`).
        group: usize,
    },
}

/// Extracted trained 4D-VQ / 4D-RVQ codebooks (`C1` and optional `C2`) for direct `TZF8` export.
#[derive(Debug, Clone)]
pub struct VqCodebookPair {
    /// Stage-1 codebook centroids `[K1, 4]`.
    pub c1: Vec<[f32; 4]>,
    /// Optional Stage-2 residual codebook centroids `[K2, 4]`.
    pub c2: Vec<[f32; 4]>,
}

/// Single source of truth mapping `(tensor_name, shape, qat_mode)` to [`QatSpec`].
///
/// Shared by both [`ZapformerModel::set_qat_mode`] (training) and `export.rs` (TZF7/TZF8 export)
/// so fake-quantized training weights match exported quantized weights 1:1.
#[must_use]
pub fn classify_tensor_quant(
    full_name: &str,
    shape: &[usize],
    mode: QatMode,
    vq_k1: usize,
    vq_k2: usize,
    vq_group: usize,
) -> QatSpec {
    if mode == QatMode::None || shape.len() != 2 || !full_name.ends_with(".weight") {
        return QatSpec::None;
    }
    if full_name.starts_with("ctc_head.")
        || full_name.starts_with("lang_embed.")
        || full_name.contains("rel_pos.weight")
        || full_name.contains("depthwise_conv")
    {
        return QatSpec::None;
    }
    let rows = shape[0];
    let cols = shape[1];
    if rows < 16 || cols < 16 || !cols.is_multiple_of(4) {
        return QatSpec::None;
    }

    let is_proj = full_name.contains(".proj.weight");
    let is_enc_body = full_name.starts_with("encoder.encoders.") && !is_proj;
    let is_head =
        full_name == "decoder.embedding.weight" || full_name == "joiner.output_linear.weight";
    let is_embed_out = full_name == "encoder_embed.out.weight";
    let is_dec_or_join = full_name.starts_with("decoder.") || full_name.starts_with("joiner.");

    let pick_group = |target: usize| -> usize {
        if target > 0 && cols.is_multiple_of(target) {
            target
        } else if cols.is_multiple_of(64) {
            64
        } else if cols.is_multiple_of(32) {
            32
        } else {
            cols
        }
    };

    match mode {
        QatMode::None => QatSpec::None,
        QatMode::Int4Group64 => {
            if is_proj {
                return QatSpec::None;
            }
            if is_head || is_embed_out {
                return QatSpec::IntGroup {
                    bits: 8,
                    group: pick_group(cols),
                };
            }
            if is_dec_or_join || full_name.starts_with("encoder_embed.") {
                return QatSpec::IntGroup {
                    bits: 8,
                    group: pick_group(64),
                };
            }
            if is_enc_body {
                if cols.is_multiple_of(64) {
                    return QatSpec::IntGroup { bits: 4, group: 64 };
                }
                if cols.is_multiple_of(32) {
                    return QatSpec::IntGroup { bits: 4, group: 32 };
                }
                return QatSpec::IntGroup {
                    bits: 8,
                    group: cols,
                };
            }
            QatSpec::None
        }
        QatMode::Vq4d2Bit | QatMode::Rvq4d3Bit => {
            let k1 = vq_k1.clamp(4, 256);
            let k2 = if mode == QatMode::Rvq4d3Bit {
                vq_k2.clamp(4, 16)
            } else {
                0
            };
            let grp = if vq_group > 0 && vq_group.is_multiple_of(4) && cols.is_multiple_of(vq_group)
            {
                vq_group
            } else {
                0
            };
            if is_enc_body {
                return QatSpec::Vq4d { k1, k2, group: grp };
            }
            if is_proj {
                return QatSpec::IntGroup {
                    bits: 8,
                    group: pick_group(64),
                };
            }
            if is_head || is_embed_out || is_dec_or_join {
                return QatSpec::IntGroup {
                    bits: 4,
                    group: pick_group(64),
                };
            }
            QatSpec::None
        }
    }
}

/// Deterministic 4D K-Means clustering on normalized weight blocks (`[N, 4]`) matching `export_tzf`.
///
/// When `zero_centroid` is `true`, centroid `0` is pinned to `[0.0; 4]`.
#[must_use]
pub fn kmeans_4d(
    blocks: &[[f32; 4]],
    k: usize,
    iters: usize,
    seed: u64,
    zero_centroid: bool,
) -> Vec<[f32; 4]> {
    let k = k.max(1);
    if blocks.is_empty() {
        return vec![[0.0; 4]; k];
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut centroids = vec![[0.0f32; 4]; k];
    let start = usize::from(zero_centroid);
    for c in centroids.iter_mut().skip(start) {
        let idx = rng.random_range(0..blocks.len());
        *c = blocks[idx];
    }

    let mut assign = vec![0usize; blocks.len()];
    let mut sums = vec![[0.0f64; 4]; k];
    let mut counts = vec![0usize; k];

    for _ in 0..iters.max(1) {
        for (bi, b) in blocks.iter().enumerate() {
            let mut best_k = 0usize;
            let mut best_d = f32::INFINITY;
            for (ci, c) in centroids.iter().enumerate() {
                let d0 = b[0] - c[0];
                let d1 = b[1] - c[1];
                let d2 = b[2] - c[2];
                let d3 = b[3] - c[3];
                let dist = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                if dist < best_d {
                    best_d = dist;
                    best_k = ci;
                }
            }
            assign[bi] = best_k;
        }
        sums.fill([0.0; 4]);
        counts.fill(0);
        for (bi, &ci) in assign.iter().enumerate() {
            counts[ci] += 1;
            for d in 0..4 {
                sums[ci][d] += f64::from(blocks[bi][d]);
            }
        }
        for ci in start..k {
            if counts[ci] > 0 {
                let inv = 1.0 / (counts[ci] as f64);
                centroids[ci] = [
                    (sums[ci][0] * inv) as f32,
                    (sums[ci][1] * inv) as f32,
                    (sums[ci][2] * inv) as f32,
                    (sums[ci][3] * inv) as f32,
                ];
            } else {
                let idx = rng.random_range(0..blocks.len());
                centroids[ci] = blocks[idx];
            }
        }
        if zero_centroid {
            centroids[0] = [0.0; 4];
        }
    }
    centroids
}

/// Normalizes a `[rows, cols]` matrix into `[rows * (cols / 4), 4]` blocks scaled by per-row or
/// per-group absmax, returning `(blocks, scales)`.
pub(crate) fn normalize_4d_blocks(
    data: &[f32],
    rows: usize,
    cols: usize,
    group: usize,
) -> (Vec<[f32; 4]>, Vec<f32>) {
    let align = if group > 0 { group } else { 4 };
    let row_pad = cols.div_ceil(align) * align;
    let eff_group = if group > 0 { group } else { row_pad };
    let n_groups = row_pad / eff_group;
    let blocks_per_row = row_pad / 4;
    let mut blocks = Vec::with_capacity(rows * blocks_per_row);
    let mut scales = Vec::with_capacity(rows * n_groups);

    for r in 0..rows {
        let mut row_buf = vec![0.0f32; row_pad];
        row_buf[..cols].copy_from_slice(&data[r * cols..(r + 1) * cols]);
        for g in 0..n_groups {
            let s0 = g * eff_group;
            let s1 = s0 + eff_group;
            let mut amax = 0.0f32;
            for &v in &row_buf[s0..s1] {
                amax = amax.max(v.abs());
            }
            let sc = amax.max(1e-8);
            scales.push(sc);
            let inv = 1.0 / sc;
            for chunk in row_buf[s0..s1].as_chunks::<4>().0 {
                blocks.push([
                    chunk[0] * inv,
                    chunk[1] * inv,
                    chunk[2] * inv,
                    chunk[3] * inv,
                ]);
            }
        }
    }
    (blocks, scales)
}

/// Exact differentiable `Swash` activation matching `sona_asr_core::math::swash`
/// (`0.25 * softplus(4x - 1) - 0.08 * x - 0.07831542 == 0.25 * SwooshR(4x)`).
fn swash<B: PrimBackend + TrainBackend>(
    x: &Variable<B>,
    sb_ops: Option<&Arc<SharedSeqBlockOps<B>>>,
) -> Result<Variable<B>> {
    if let Some(ops) = sb_ops {
        let scaled = x.mul_scalar(4.0)?;
        let sr = FusedSwooshFn::apply(Arc::clone(ops), &scaled, SwooshMode::SwooshR)?;
        return Ok(sr.mul_scalar(0.25)?);
    }
    let inner = x.mul_scalar(4.0)?.sub_scalar(1.0)?.softplus()?;
    let y = inner
        .mul_scalar(0.25)?
        .sub(&x.mul_scalar(0.08)?)?
        .sub_scalar(0.078_315_42)?;
    Ok(y)
}

/// Exact triangular angular-frequency basis matching `sona_asr_core::zapformer::angular_freq_basis`
/// stored in reversed lag order (`row[i + (t - 1) - j] == basis[j - i + (t - 1)]`) for zero-copy
/// consumption by [`FusedRelPosSdpaFn`].
fn angular_freq_basis_rev_host(t: usize, num_freqs: usize) -> Vec<f32> {
    let low = 0.001_f64;
    let lo = low.ln();
    let hi = (1.0 + low).ln();
    let mut freqs = vec![0.0_f64; num_freqs];
    for (k, freq) in freqs.iter_mut().enumerate().skip(1) {
        let a = lo + (hi - lo) * (k as f64) / ((num_freqs - 1) as f64);
        *freq = std::f64::consts::PI * (a.exp() - low);
    }
    let mut wl = vec![0.0_f64; num_freqs];
    let mut wr = vec![0.0_f64; num_freqs];
    let mut sf = vec![0.0_f64; num_freqs];
    for k in 0..num_freqs {
        wl[k] = if k == 0 {
            freqs[1] - freqs[0]
        } else {
            freqs[k] - freqs[k - 1]
        };
        wr[k] = if k + 1 == num_freqs {
            freqs[num_freqs - 1] - freqs[num_freqs - 2]
        } else {
            freqs[k + 1] - freqs[k]
        };
        sf[k] = 0.5 * (wl[k] + wr[k]);
    }

    let n_lags = 2 * t - 1;
    let nf2 = 2 * num_freqs;
    let mut basis = vec![0.0f32; n_lags * nf2];
    let zero_idx = t - 1;
    for k in 0..num_freqs {
        basis[zero_idx * nf2 + k] = 1.0;
    }
    for d in 1..t {
        let dt = d as f64;
        let t2 = dt * dt;
        // Reversed lag order: `i - j = -d` (i.e. `j - i = +d`) lands at `zero_idx - d`.
        let pos_off = (zero_idx - d) * nf2;
        let neg_off = (zero_idx + d) * nf2;
        for k in 0..num_freqs {
            let c = freqs[k];
            let (s0, c0) = (c * dt).sin_cos();
            let (sr, cr) = ((c - wr[k]) * dt).sin_cos();
            let (sl, cl) = ((c + wl[k]) * dt).sin_cos();
            let inv_sf = 1.0 / sf[k];
            let re = (((c0 - cr) / (wr[k] * t2) + (c0 - cl) / (wl[k] * t2)) * inv_sf) as f32;
            let im = (((s0 - sr) / (wr[k] * t2) + (s0 - sl) / (wl[k] * t2)) * inv_sf) as f32;
            basis[pos_off + k] = re;
            basis[pos_off + num_freqs + k] = im;
            basis[neg_off + k] = re;
            basis[neg_off + num_freqs + k] = -im;
        }
    }
    basis
}

// --------------------------------------------------------------------------- QAT Matrix & Linear

/// 2D weight matrix supporting on-device STE INT4/INT8 (`FusedGroupQatSteFn`) and 4D-VQ / 4D-RVQ
/// (`FusedVq4dQatFn`) fake quantization with trainable codebooks `C1` / `C2`.
#[derive(Debug, Clone)]
pub struct QatMatrix<B: PrimBackend> {
    /// Master FP32 weight matrix `[rows, cols]`.
    pub weight: Parameter<B>,
    /// Active QAT specification.
    pub spec: QatSpec,
    /// Optional trainable Stage-1 4D-VQ codebook `[K1, 4]`.
    pub c1: Option<Parameter<B>>,
    /// Optional trainable Stage-2 4D-RVQ residual codebook `[K2, 4]`.
    pub c2: Option<Parameter<B>>,
}

impl<B: PrimBackend> QatMatrix<B> {
    pub(crate) fn new_kaiming(
        dev: &Device<B>,
        rows: usize,
        cols: usize,
        scale: f32,
    ) -> Result<Self> {
        let mut w = init::kaiming_uniform(dev, [rows, cols], 5.0_f32.sqrt())?;
        if (scale - 1.0).abs() > 1e-6 {
            w = w.mul_scalar(scale)?;
        }
        Ok(Self {
            weight: Parameter::new(w),
            spec: QatSpec::None,
            c1: None,
            c2: None,
        })
    }

    pub(crate) fn new_normal(dev: &Device<B>, rows: usize, cols: usize, std: f32) -> Result<Self> {
        let w = Tensor::randn_scaled(dev, [rows, cols], 0.0, std)?;
        Ok(Self {
            weight: Parameter::new(w),
            spec: QatSpec::None,
            c1: None,
            c2: None,
        })
    }

    /// Configures QAT on this matrix, initializing `C1`/`C2` codebooks via 4D k-means when needed.
    pub(crate) fn configure_qat(&mut self, spec: QatSpec, seed: u64) -> Result<()> {
        self.spec = spec;
        match spec {
            QatSpec::Vq4d { k1, k2, group } => {
                let w_data = self.weight.data();
                let dims = w_data.dims().to_vec();
                let dev = w_data.device().clone();
                let host = w_data.to_vec_f32()?;
                let (blocks, _) = normalize_4d_blocks(&host, dims[0], dims[1], group);
                let c1_host = kmeans_4d(&blocks, k1, 8, seed, true);
                let c1_flat: Vec<f32> = c1_host.iter().flatten().copied().collect();
                let c1_t = Tensor::from_slice_f32(&dev, &c1_flat, [k1, 4])?;
                self.c1 = Some(Parameter::new(c1_t));

                if k2 > 0 {
                    let mut residuals = Vec::with_capacity(blocks.len());
                    for b in &blocks {
                        let mut best_c = c1_host[0];
                        let mut best_d = f32::INFINITY;
                        for &c in &c1_host {
                            let d = (b[0] - c[0]).powi(2)
                                + (b[1] - c[1]).powi(2)
                                + (b[2] - c[2]).powi(2)
                                + (b[3] - c[3]).powi(2);
                            if d < best_d {
                                best_d = d;
                                best_c = c;
                            }
                        }
                        residuals.push([
                            b[0] - best_c[0],
                            b[1] - best_c[1],
                            b[2] - best_c[2],
                            b[3] - best_c[3],
                        ]);
                    }
                    let c2_host = kmeans_4d(&residuals, k2, 6, seed ^ 0x9E37_79B9, true);
                    let c2_flat: Vec<f32> = c2_host.iter().flatten().copied().collect();
                    let c2_t = Tensor::from_slice_f32(&dev, &c2_flat, [k2, 4])?;
                    self.c2 = Some(Parameter::new(c2_t));
                } else {
                    self.c2 = None;
                }
            }
            QatSpec::None | QatSpec::IntGroup { .. } => {
                self.c1 = None;
                self.c2 = None;
            }
        }
        Ok(())
    }

    pub(crate) fn collect_codebook_params(
        &self,
        prefix: &str,
        out: &mut BTreeMap<String, Parameter<B>>,
    ) {
        if let Some(ref c1) = self.c1 {
            out.insert(format!("{prefix}.__vq_c1"), c1.clone());
        }
        if let Some(ref c2) = self.c2 {
            out.insert(format!("{prefix}.__vq_c2"), c2.clone());
        }
    }

    pub(crate) fn extract_codebooks(&self) -> Result<Option<VqCodebookPair>> {
        let Some(ref c1) = self.c1 else {
            return Ok(None);
        };
        let c1_raw = c1.data().to_vec_f32()?;
        let c1_vecs: Vec<[f32; 4]> = c1_raw.as_chunks::<4>().0.to_vec();
        let c2_vecs = if let Some(ref c2) = self.c2 {
            let c2_raw = c2.data().to_vec_f32()?;
            c2_raw.as_chunks::<4>().0.to_vec()
        } else {
            Vec::new()
        };
        Ok(Some(VqCodebookPair {
            c1: c1_vecs,
            c2: c2_vecs,
        }))
    }
}

impl<B: PrimBackend + TrainBackend> QatMatrix<B> {
    pub(crate) fn effective_weight(
        &self,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let w = self.weight.var();
        let Some(ops) = qat_ops else {
            return Ok(w);
        };
        match self.spec {
            QatSpec::None => Ok(w),
            QatSpec::IntGroup { bits, group } => {
                let cols = w.dims().get(1).copied().unwrap_or(0);
                let g = if matches!(group, 32 | 64 | 128) && cols.is_multiple_of(group) {
                    Some(group as u32)
                } else {
                    [64usize, 32, 128]
                        .into_iter()
                        .find(|&cand| cols.is_multiple_of(cand))
                        .map(|cand| cand as u32)
                };
                if let Some(gs) = g {
                    Ok(FusedGroupQatSteFn::apply(
                        Arc::clone(ops),
                        &w,
                        bits,
                        gs,
                        QatScheme::Symmetric,
                        true,
                    )?)
                } else {
                    Ok(w)
                }
            }
            QatSpec::Vq4d { group, .. } => {
                let Some(ref c1) = self.c1 else {
                    return Ok(w);
                };
                let c1_v = c1.var();
                let c2_v = self.c2.as_ref().map(Parameter::var);
                Ok(FusedVq4dQatFn::apply(
                    Arc::clone(ops),
                    &w,
                    &c1_v,
                    c2_v.as_ref(),
                    Vq4dQatConfig {
                        group_size: group as u32,
                        zero_centroid: true,
                    },
                )?)
            }
        }
    }
}

/// Linear layer backed by [`QatMatrix`] with optional bias.
#[derive(Debug, Clone)]
pub struct QatLinear<B: PrimBackend> {
    /// Quantization-aware 2D weight matrix `[out_features, in_features]`.
    pub mat: QatMatrix<B>,
    /// Optional bias vector `[out_features]`.
    pub bias: Option<Parameter<B>>,
}

impl<B: PrimBackend> QatLinear<B> {
    pub(crate) fn new(
        dev: &Device<B>,
        in_features: usize,
        out_features: usize,
        use_bias: bool,
        scale: f32,
    ) -> Result<Self> {
        let mat = QatMatrix::new_kaiming(dev, out_features, in_features, scale)?;
        let bias = if use_bias {
            let bound = 0.01 * scale.max(0.05);
            Some(Parameter::new(Tensor::rand_range(
                dev,
                [out_features],
                -bound,
                bound,
            )?))
        } else {
            None
        };
        Ok(Self { mat, bias })
    }

    pub(crate) fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.mat.weight.clone());
        if let Some(ref b) = self.bias {
            out.insert(join_prefix(prefix, "bias"), b.clone());
        }
    }

    pub(crate) fn collect_codebooks(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.mat
            .collect_codebook_params(&join_prefix(prefix, "weight"), out);
    }

    pub(crate) fn extract_codebooks(
        &self,
        prefix: &str,
        out: &mut BTreeMap<String, VqCodebookPair>,
    ) -> Result<()> {
        if let Some(cb) = self.mat.extract_codebooks()? {
            out.insert(join_prefix(prefix, "weight"), cb);
        }
        Ok(())
    }

    pub(crate) fn configure_qat_named(
        &mut self,
        prefix: &str,
        mode: QatMode,
        k1: usize,
        k2: usize,
        group: usize,
        seed: u64,
    ) -> Result<()> {
        let name = join_prefix(prefix, "weight");
        let shape = self.mat.weight.data().dims().to_vec();
        let spec = classify_tensor_quant(&name, &shape, mode, k1, k2, group);
        self.mat.configure_qat(spec, seed)
    }
}

impl<B: PrimBackend + TrainBackend> QatLinear<B> {
    pub(crate) fn forward(
        &self,
        x: &Variable<B>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let w = self.mat.effective_weight(qat_ops)?;
        let b_v = self.bias.as_ref().map(Parameter::var);
        Ok(x.linear(&w, b_v.as_ref())?)
    }
}

// --------------------------------------------------------------------------- Norms

#[derive(Debug, Clone)]
struct ScalarRmsNorm<B: PrimBackend> {
    scale: Parameter<B>,
    eps: Parameter<B>,
}

impl<B: PrimBackend> ScalarRmsNorm<B> {
    fn new(dev: &Device<B>) -> Result<Self> {
        Ok(Self {
            scale: Parameter::new(Tensor::from_slice_f32(dev, &[1.0], [1])?),
            eps: Parameter::with_requires_grad(Tensor::from_slice_f32(dev, &[1e-5], [1])?, false),
        })
    }

    fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let eps_v = self.eps.var();
        let eps2 = eps_v.square()?.clamp(1e-12, 1e6)?;
        let ms = x.square()?.mean_dim(-1, true)?;
        let inv_rms = ms.add(&eps2)?.rsqrt()?;
        Ok(x.mul(&inv_rms)?.mul(&self.scale.var())?)
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "scale"), self.scale.clone());
        out.insert(join_prefix(prefix, "eps"), self.eps.clone());
    }
}

#[derive(Debug, Clone)]
struct CausalSeqNorm<B: PrimBackend> {
    scale: Parameter<B>,
    offset: Parameter<B>,
    ballast_rms: Parameter<B>,
    ballast_frames: Parameter<B>,
}

impl<B: PrimBackend> CausalSeqNorm<B> {
    fn new(dev: &Device<B>) -> Result<Self> {
        Ok(Self {
            scale: Parameter::new(Tensor::from_slice_f32(dev, &[1.0], [1])?),
            offset: Parameter::new(Tensor::from_slice_f32(dev, &[0.0], [1])?),
            ballast_rms: Parameter::new(Tensor::from_slice_f32(dev, &[1.0], [1])?),
            ballast_frames: Parameter::new(Tensor::from_slice_f32(dev, &[0.1], [1])?),
        })
    }

    fn forward(&self, x: &Variable<B>, step_counts: &Variable<B>) -> Result<Variable<B>> {
        let bf = self.ballast_frames.var().abs()?.mul_scalar(100.0)?;
        let bsum = bf.mul(&self.ballast_rms.var().square()?)?;
        let row_ms = x.square()?.mean_dim(-1, true)?;
        let run = row_ms.cumsum(1)?.add(&bsum)?.clamp(1e-12, 1e30)?;
        let len = step_counts.add(&bf)?;
        let mult = len
            .div(&run)?
            .sqrt()?
            .mul(&self.scale.var())?
            .add(&self.offset.var())?;
        Ok(x.mul(&mult)?.clamp(-5.0, 5.0)?)
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "scale"), self.scale.clone());
        out.insert(join_prefix(prefix, "offset"), self.offset.clone());
        out.insert(join_prefix(prefix, "ballast_rms"), self.ballast_rms.clone());
        out.insert(
            join_prefix(prefix, "ballast_frames"),
            self.ballast_frames.clone(),
        );
    }
}

// --------------------------------------------------------------------------- Front-end (ZapEmbed)

#[derive(Debug, Clone)]
struct ZapEmbed<B: PrimBackend> {
    conv0: Conv2d<B>,
    conv3: Conv2d<B>,
    conv5: Conv2d<B>,
    dw: Conv2d<B>,
    pw1: QatLinear<B>,
    pw2: QatLinear<B>,
    out: QatLinear<B>,
    c2_ch: usize,
}

impl<B: PrimBackend> ZapEmbed<B> {
    fn new(dev: &Device<B>, embed_ch: [usize; 3], d0: usize) -> Result<Self> {
        let [c0, c1, c2] = embed_ch;
        let conv0 = Conv2d::new(
            dev,
            1,
            c0,
            (3, 3),
            Conv2dConfig {
                stride: (1, 1),
                padding: (0, 1),
                dilation: (1, 1),
                groups: 1,
            },
            true,
        )?;
        let conv3 = Conv2d::new(
            dev,
            c0,
            c1,
            (3, 3),
            Conv2dConfig {
                stride: (2, 2),
                padding: (0, 0),
                dilation: (1, 1),
                groups: 1,
            },
            true,
        )?;
        let conv5 = Conv2d::new(
            dev,
            c1,
            c2,
            (3, 3),
            Conv2dConfig {
                stride: (1, 2),
                padding: (0, 0),
                dilation: (1, 1),
                groups: 1,
            },
            true,
        )?;
        let dw = Conv2d::new(
            dev,
            c2,
            c2,
            (7, 7),
            Conv2dConfig {
                stride: (1, 1),
                padding: (3, 3),
                dilation: (1, 1),
                groups: c2,
            },
            true,
        )?;
        let pw1 = QatLinear::new(dev, c2, c2 * 2, true, 1.0)?;
        let pw2 = QatLinear::new(dev, c2 * 2, c2, true, 0.2)?;
        let out = QatLinear::new(dev, EMBED_FREQ_OUT * c2, d0, true, 1.0)?;
        Ok(Self {
            conv0,
            conv3,
            conv5,
            dw,
            pw1,
            pw2,
            out,
            c2_ch: c2,
        })
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.conv0
            .named_parameters(&join_prefix(prefix, "conv.0"), out);
        self.conv3
            .named_parameters(&join_prefix(prefix, "conv.3"), out);
        self.conv5
            .named_parameters(&join_prefix(prefix, "conv.5"), out);
        self.dw
            .named_parameters(&join_prefix(prefix, "convnext.depthwise_conv"), out);
        self.pw1
            .named_params(&join_prefix(prefix, "convnext.pointwise_conv1"), out);
        self.pw2
            .named_params(&join_prefix(prefix, "convnext.pointwise_conv2"), out);
        self.out.named_params(&join_prefix(prefix, "out"), out);
    }

    fn collect_codebooks(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.pw1
            .collect_codebooks(&join_prefix(prefix, "convnext.pointwise_conv1"), out);
        self.pw2
            .collect_codebooks(&join_prefix(prefix, "convnext.pointwise_conv2"), out);
        self.out.collect_codebooks(&join_prefix(prefix, "out"), out);
    }

    fn extract_codebooks(
        &self,
        prefix: &str,
        out: &mut BTreeMap<String, VqCodebookPair>,
    ) -> Result<()> {
        self.pw1
            .extract_codebooks(&join_prefix(prefix, "convnext.pointwise_conv1"), out)?;
        self.pw2
            .extract_codebooks(&join_prefix(prefix, "convnext.pointwise_conv2"), out)?;
        self.out
            .extract_codebooks(&join_prefix(prefix, "out"), out)?;
        Ok(())
    }

    fn configure_qat(
        &mut self,
        mode: QatMode,
        k1: usize,
        k2: usize,
        group: usize,
        seed: u64,
    ) -> Result<()> {
        self.pw1.configure_qat_named(
            "encoder_embed.convnext.pointwise_conv1",
            mode,
            k1,
            k2,
            group,
            seed.wrapping_add(1),
        )?;
        self.pw2.configure_qat_named(
            "encoder_embed.convnext.pointwise_conv2",
            mode,
            k1,
            k2,
            group,
            seed.wrapping_add(2),
        )?;
        self.out.configure_qat_named(
            "encoder_embed.out",
            mode,
            k1,
            k2,
            group,
            seed.wrapping_add(3),
        )?;
        Ok(())
    }
}

/// Exact zero-im2col 7x7 depthwise Conv2d (`stride=1, padding=3, groups=C`) on `[B, C, T, F]`
/// lowered into 7 frequency-shifted calls to fused channels-last [`FusedDepthwiseConv1dFn`]
/// along `T`, returning channels-last `[B, T, F, C]` without allocating multi-GB `im2col_3d`
/// buffers.
pub(crate) fn depthwise_conv2d_7x7_fused<B: PrimBackend + TrainBackend>(
    x_bctf: &Variable<B>,
    dw_w: &Variable<B>,
    dw_b: Option<&Variable<B>>,
    sb_ops: &Arc<SharedSeqBlockOps<B>>,
) -> Result<Variable<B>> {
    let dims = x_bctf.dims();
    let (b, c, tc, freq) = (dims[0], dims[1], dims[2], dims[3]);
    let x_bftc = x_bctf.permute(&[0, 3, 2, 1])?; // [B, F, tc, C]
    let mut acc_btc: Option<Variable<B>> = None;
    for kf in 0..7usize {
        let df = kf as isize - 3;
        let x_shifted = if df == 0 {
            x_bftc.clone()
        } else if df < 0 {
            let pad_l = (-df) as usize;
            let pad = Variable::constant(
                init::zeros(x_bctf.device(), [b, pad_l, tc, c])?.to_dtype(x_bftc.dtype())?,
            );
            let body = x_bftc.narrow(1, 0, freq - pad_l)?;
            Variable::cat(&[&pad, &body], 1)?
        } else {
            let pad_r = df as usize;
            let pad = Variable::constant(
                init::zeros(x_bctf.device(), [b, pad_r, tc, c])?.to_dtype(x_bftc.dtype())?,
            );
            let body = x_bftc.narrow(1, pad_r, freq - pad_r)?;
            Variable::cat(&[&body, &pad], 1)?
        };
        let x_btc = x_shifted.reshape([b * freq, tc, c])?;
        let w_ck = dw_w.narrow(3, kf, 1)?.reshape([c, 7])?;
        let term = FusedDepthwiseConv1dFn::apply(
            Arc::clone(sb_ops),
            &x_btc,
            &w_ck,
            if kf == 3 { dw_b } else { None },
            3,
        )?;
        acc_btc = Some(match acc_btc {
            Some(prev) => prev.add(&term)?,
            None => term,
        });
    }
    Ok(acc_btc
        .expect("7 frequency taps")
        .reshape([b, freq, tc, c])?
        .transpose(1, 2)?)
}

impl<B: PrimBackend + TrainBackend> ZapEmbed<B> {
    /// `[B, T, 80] -> [B, (T - 7) / 2, d0]`.
    fn forward(
        &self,
        feats: &Variable<B>,
        sb_ops: Option<&Arc<SharedSeqBlockOps<B>>>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let dims = feats.dims();
        if dims.len() != 3 || dims[2] != sona_asr_core::FBANK_BINS {
            return Err(AudioTrainError::InvalidArg(format!(
                "ZapEmbed expects [B, T, 80], got {dims:?}"
            )));
        }
        let (b, t, f) = (dims[0], dims[1], dims[2]);
        if t < 9 {
            return Err(AudioTrainError::InvalidArg(format!(
                "ZapEmbed requires T >= 9 frames, got {t}"
            )));
        }
        let x = feats.reshape([b, 1, t, f])?;
        let x = swash(&self.conv0.forward(&x)?, sb_ops)?;
        let x = swash(&self.conv3.forward(&x)?, sb_ops)?;
        let x_res = swash(&self.conv5.forward(&x)?, sb_ops)?; // [B, c2, tc, 19]
        let tc = x_res.dims()[2];

        let dw_w = self.dw.weight.var(); // [c2, 1, 7, 7]
        let dw_b = self.dw.bias.as_ref().map(Parameter::var);
        let y_tfc = if let Some(ops) = sb_ops {
            depthwise_conv2d_7x7_fused(&x_res, &dw_w, dw_b.as_ref(), ops)?
        } else {
            let y = conv2d(&x_res, &dw_w, dw_b.as_ref(), self.dw.cfg)?;
            y.permute(&[0, 2, 3, 1])?
        };
        let h = swash(&self.pw1.forward(&y_tfc, qat_ops)?, sb_ops)?;
        let z_tfc = self
            .pw2
            .forward(&h, qat_ops)?
            .add(&x_res.permute(&[0, 2, 3, 1])?)?;

        // Match `zapformer.rs` PyTorch `(c, f)` flatten order before `encoder_embed.out`.
        let z_cf = z_tfc
            .permute(&[0, 1, 3, 2])?
            .reshape([b, tc, self.c2_ch * EMBED_FREQ_OUT])?;
        Ok(self.out.forward(&z_cf, qat_ops)?.mul_scalar(0.15)?)
    }
}

// --------------------------------------------------------------------------- Zapformer Blocks

#[derive(Debug, Clone)]
struct ZapFfn<B: PrimBackend> {
    in_proj: QatLinear<B>,
    out_proj: QatLinear<B>,
}

impl<B: PrimBackend> ZapFfn<B> {
    fn new(dev: &Device<B>, dim: usize, hidden: usize) -> Result<Self> {
        Ok(Self {
            in_proj: QatLinear::new(dev, dim, hidden, true, 1.0)?,
            out_proj: QatLinear::new(dev, hidden, dim, true, 0.25)?,
        })
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.in_proj
            .named_params(&join_prefix(prefix, "in_proj"), out);
        self.out_proj
            .named_params(&join_prefix(prefix, "out_proj"), out);
    }

    fn collect_codebooks(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.in_proj
            .collect_codebooks(&join_prefix(prefix, "in_proj"), out);
        self.out_proj
            .collect_codebooks(&join_prefix(prefix, "out_proj"), out);
    }

    fn extract_codebooks(
        &self,
        prefix: &str,
        out: &mut BTreeMap<String, VqCodebookPair>,
    ) -> Result<()> {
        self.in_proj
            .extract_codebooks(&join_prefix(prefix, "in_proj"), out)?;
        self.out_proj
            .extract_codebooks(&join_prefix(prefix, "out_proj"), out)?;
        Ok(())
    }

    fn configure_qat(
        &mut self,
        prefix: &str,
        mode: QatMode,
        k1: usize,
        k2: usize,
        group: usize,
        seed: u64,
    ) -> Result<()> {
        self.in_proj.configure_qat_named(
            &join_prefix(prefix, "in_proj"),
            mode,
            k1,
            k2,
            group,
            seed,
        )?;
        self.out_proj.configure_qat_named(
            &join_prefix(prefix, "out_proj"),
            mode,
            k1,
            k2,
            group,
            seed.wrapping_add(1),
        )?;
        Ok(())
    }
}

impl<B: PrimBackend + TrainBackend> ZapFfn<B> {
    fn forward(
        &self,
        x: &Variable<B>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let h = self.in_proj.forward(x, qat_ops)?.silu()?;
        self.out_proj.forward(&h, qat_ops)
    }
}

#[derive(Debug, Clone)]
struct ZapConv<B: PrimBackend> {
    in_proj: QatLinear<B>,
    dw_w: Parameter<B>, // [dim, 1, kernel]
    wm_w: Parameter<B>, // [dim]
    out_proj: QatLinear<B>,
    dim: usize,
    kernel: usize,
}

impl<B: PrimBackend> ZapConv<B> {
    fn new(dev: &Device<B>, dim: usize, kernel: usize) -> Result<Self> {
        let dw_w = init::kaiming_uniform(dev, [dim, 1, kernel], 5.0_f32.sqrt())?;
        let wm_w = Tensor::from_slice_f32(dev, &vec![0.1f32; dim], [dim])?;
        Ok(Self {
            in_proj: QatLinear::new(dev, dim, 2 * dim, true, 0.5)?,
            dw_w: Parameter::new(dw_w),
            wm_w: Parameter::new(wm_w),
            out_proj: QatLinear::new(dev, dim, dim, true, 0.25)?,
            dim,
            kernel,
        })
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.in_proj
            .named_params(&join_prefix(prefix, "in_proj"), out);
        out.insert(
            join_prefix(prefix, "depthwise_conv.weight"),
            self.dw_w.clone(),
        );
        out.insert(
            join_prefix(prefix, "weighted_mean.weights"),
            self.wm_w.clone(),
        );
        self.out_proj
            .named_params(&join_prefix(prefix, "out_proj"), out);
    }

    fn collect_codebooks(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.in_proj
            .collect_codebooks(&join_prefix(prefix, "in_proj"), out);
        self.out_proj
            .collect_codebooks(&join_prefix(prefix, "out_proj"), out);
    }

    fn extract_codebooks(
        &self,
        prefix: &str,
        out: &mut BTreeMap<String, VqCodebookPair>,
    ) -> Result<()> {
        self.in_proj
            .extract_codebooks(&join_prefix(prefix, "in_proj"), out)?;
        self.out_proj
            .extract_codebooks(&join_prefix(prefix, "out_proj"), out)?;
        Ok(())
    }

    fn configure_qat(
        &mut self,
        prefix: &str,
        mode: QatMode,
        k1: usize,
        k2: usize,
        group: usize,
        seed: u64,
    ) -> Result<()> {
        self.in_proj.configure_qat_named(
            &join_prefix(prefix, "in_proj"),
            mode,
            k1,
            k2,
            group,
            seed,
        )?;
        self.out_proj.configure_qat_named(
            &join_prefix(prefix, "out_proj"),
            mode,
            k1,
            k2,
            group,
            seed.wrapping_add(1),
        )?;
        Ok(())
    }
}

impl<B: PrimBackend + TrainBackend> ZapConv<B> {
    fn forward(
        &self,
        x: &Variable<B>,
        inv_counts: &Variable<B>,
        sb_ops: Option<&Arc<SharedSeqBlockOps<B>>>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let xy = self.in_proj.forward(&x.mul_scalar(3.0)?, qat_ops)?;
        let x_part = xy.narrow(-1, 0, self.dim)?;
        let y_gate = xy.narrow(-1, self.dim, self.dim)?.sigmoid()?;

        let dw = if let Some(ops) = sb_ops {
            let dw_w_ck = self.dw_w.var().reshape([self.dim, self.kernel])?;
            FusedDepthwiseConv1dFn::apply(
                Arc::clone(ops),
                &x_part,
                &dw_w_ck,
                None,
                self.kernel.saturating_sub(1),
            )?
        } else {
            let x_bdt = x_part.transpose(1, 2)?;
            let x_pad = x_bdt.pad(&[(0, 0), (0, 0), (self.kernel - 1, 0)], 0.0)?;
            let dw_bdt = conv1d(
                &x_pad,
                &self.dw_w.var(),
                None,
                Conv1dConfig {
                    stride: 1,
                    padding: 0,
                    dilation: 1,
                    groups: self.dim,
                },
            )?;
            dw_bdt.transpose(1, 2)?
        };

        let wm_w = self.wm_w.var().reshape([1, 1, self.dim])?;
        let wm = x_part.cumsum(1)?.mul(inv_counts)?.mul(&wm_w)?;
        let h = dw.add(&wm)?.mul(&y_gate)?.silu()?;
        self.out_proj.forward(&h, qat_ops)
    }
}

#[derive(Debug, Clone)]
struct ZapAttn<B: PrimBackend> {
    in_norm: ScalarRmsNorm<B>,
    qkp_in_proj: QatLinear<B>,
    rel_w: Parameter<B>, // [heads * pd, 2 * num_freqs]
    vg_in_proj: QatLinear<B>,
    wm_w: Parameter<B>, // [heads * vd]
    out_proj: QatLinear<B>,
    heads: usize,
    qd: usize,
    pd: usize,
    vd: usize,
}

impl<B: PrimBackend> ZapAttn<B> {
    fn new(
        dev: &Device<B>,
        dim: usize,
        heads: usize,
        qd: usize,
        pd: usize,
        vd: usize,
        num_freqs: usize,
    ) -> Result<Self> {
        let qkp_dim = heads * (2 * qd + pd);
        let vdim = heads * vd;
        let rel_w = Tensor::randn_scaled(dev, [heads * pd, 2 * num_freqs], 0.0, 0.02)?;
        let wm_w = Tensor::from_slice_f32(dev, &vec![0.1f32; vdim], [vdim])?;
        Ok(Self {
            in_norm: ScalarRmsNorm::new(dev)?,
            qkp_in_proj: QatLinear::new(dev, dim, qkp_dim, true, 1.0)?,
            rel_w: Parameter::new(rel_w),
            vg_in_proj: QatLinear::new(dev, dim, 3 * vdim, true, 1.0)?,
            wm_w: Parameter::new(wm_w),
            out_proj: QatLinear::new(dev, vdim, dim, true, 0.25)?,
            heads,
            qd,
            pd,
            vd,
        })
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.in_norm
            .named_params(&join_prefix(prefix, "in_norm"), out);
        self.qkp_in_proj
            .named_params(&join_prefix(prefix, "qkp_in_proj"), out);
        out.insert(join_prefix(prefix, "rel_pos.weight"), self.rel_w.clone());
        self.vg_in_proj
            .named_params(&join_prefix(prefix, "vg_in_proj"), out);
        out.insert(
            join_prefix(prefix, "weighted_mean.weights"),
            self.wm_w.clone(),
        );
        self.out_proj
            .named_params(&join_prefix(prefix, "out_proj"), out);
    }

    fn collect_codebooks(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.qkp_in_proj
            .collect_codebooks(&join_prefix(prefix, "qkp_in_proj"), out);
        self.vg_in_proj
            .collect_codebooks(&join_prefix(prefix, "vg_in_proj"), out);
        self.out_proj
            .collect_codebooks(&join_prefix(prefix, "out_proj"), out);
    }

    fn extract_codebooks(
        &self,
        prefix: &str,
        out: &mut BTreeMap<String, VqCodebookPair>,
    ) -> Result<()> {
        self.qkp_in_proj
            .extract_codebooks(&join_prefix(prefix, "qkp_in_proj"), out)?;
        self.vg_in_proj
            .extract_codebooks(&join_prefix(prefix, "vg_in_proj"), out)?;
        self.out_proj
            .extract_codebooks(&join_prefix(prefix, "out_proj"), out)?;
        Ok(())
    }

    fn configure_qat(
        &mut self,
        prefix: &str,
        mode: QatMode,
        k1: usize,
        k2: usize,
        group: usize,
        seed: u64,
    ) -> Result<()> {
        self.qkp_in_proj.configure_qat_named(
            &join_prefix(prefix, "qkp_in_proj"),
            mode,
            k1,
            k2,
            group,
            seed,
        )?;
        self.vg_in_proj.configure_qat_named(
            &join_prefix(prefix, "vg_in_proj"),
            mode,
            k1,
            k2,
            group,
            seed.wrapping_add(1),
        )?;
        self.out_proj.configure_qat_named(
            &join_prefix(prefix, "out_proj"),
            mode,
            k1,
            k2,
            group,
            seed.wrapping_add(2),
        )?;
        Ok(())
    }
}

impl<B: PrimBackend + TrainBackend> ZapAttn<B> {
    fn forward(
        &self,
        x_qkp: &Variable<B>,
        x_vg: &Variable<B>,
        basis_rev_var: &Variable<B>,
        chunk_s: usize,
        left_chunks: usize,
        inv_counts: &Variable<B>,
        sb_ops: &Arc<SharedSeqBlockOps<B>>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let dims = x_qkp.dims();
        let (b, t) = (dims[0], dims[1]);
        let (h, qd, pd, vd) = (self.heads, self.qd, self.pd, self.vd);
        let qdim = h * qd;
        let vdim = h * vd;
        let n_lags = 2 * t - 1;

        let xq = self.in_norm.forward(x_qkp)?;
        let qkp = self.qkp_in_proj.forward(&xq, qat_ops)?;
        let q = qkp
            .narrow(-1, 0, qdim)?
            .reshape([b, t, h, qd])?
            .transpose(1, 2)?;
        let k = qkp
            .narrow(-1, qdim, qdim)?
            .reshape([b, t, h, qd])?
            .transpose(1, 2)?;
        let p = qkp
            .narrow(-1, 2 * qdim, h * pd)?
            .reshape([b, t, h, pd])?
            .transpose(1, 2)?;

        // Relative positional projection: `r_proj = [H, 2*T - 1, pd]` for O(T) FusedRelPosSdpaFn
        let r_proj = self
            .rel_w
            .var()
            .matmul_transposed(basis_rev_var, false, true)?
            .reshape([h, pd, n_lags])?
            .transpose(1, 2)?;

        let vg = self.vg_in_proj.forward(x_vg, qat_ops)?;
        let v_raw = vg.narrow(-1, 0, vdim)?;
        let g_in = vg.narrow(-1, vdim, vdim)?.sigmoid()?;
        let g_out = vg.narrow(-1, 2 * vdim, vdim)?.sigmoid()?;
        let v_gated = v_raw.mul(&g_in)?;

        let wm_w = self.wm_w.var().reshape([1, 1, vdim])?;
        let wm = v_gated.cumsum(1)?.mul(inv_counts)?.mul(&wm_w)?;

        let v_heads = v_gated.reshape([b, t, h, vd])?.transpose(1, 2)?;
        let out_v = FusedRelPosSdpaFn::apply(
            Arc::clone(sb_ops),
            &q,
            &k,
            &v_heads,
            Some(&p),
            Some(&r_proj),
            RelPosSdpaConfig::chunked(chunk_s, left_chunks),
        )?
        .transpose(1, 2)?
        .reshape([b, t, vdim])?;
        let out_gated = out_v.add(&wm)?.mul(&g_out)?;
        self.out_proj.forward(&out_gated, qat_ops)
    }
}

#[derive(Debug, Clone)]
struct ZapLayer<B: PrimBackend> {
    ff1: ZapFfn<B>,
    attn: ZapAttn<B>,
    conv: Option<ZapConv<B>>,
    ff2: Option<ZapFfn<B>>,
    norm: CausalSeqNorm<B>,
}

impl<B: PrimBackend> ZapLayer<B> {
    fn new(
        dev: &Device<B>,
        dim: usize,
        ffn_hidden: usize,
        heads: usize,
        qd: usize,
        pd: usize,
        vd: usize,
        kernel: usize,
        num_freqs: usize,
    ) -> Result<Self> {
        let ff1 = ZapFfn::new(dev, dim, ffn_hidden)?;
        let attn = ZapAttn::new(dev, dim, heads, qd, pd, vd, num_freqs)?;
        let (conv, ff2) = if kernel > 0 {
            (
                Some(ZapConv::new(dev, dim, kernel)?),
                Some(ZapFfn::new(dev, dim, ffn_hidden)?),
            )
        } else {
            (None, None)
        };
        let norm = CausalSeqNorm::new(dev)?;
        Ok(Self {
            ff1,
            attn,
            conv,
            ff2,
            norm,
        })
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.ff1
            .named_params(&join_prefix(prefix, "feed_forward1"), out);
        self.attn
            .named_params(&join_prefix(prefix, "self_attn"), out);
        if let Some(ref c) = self.conv {
            c.named_params(&join_prefix(prefix, "conv_module"), out);
        }
        if let Some(ref f2) = self.ff2 {
            f2.named_params(&join_prefix(prefix, "feed_forward2"), out);
        }
        self.norm.named_params(&join_prefix(prefix, "norm"), out);
    }

    fn collect_codebooks(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.ff1
            .collect_codebooks(&join_prefix(prefix, "feed_forward1"), out);
        self.attn
            .collect_codebooks(&join_prefix(prefix, "self_attn"), out);
        if let Some(ref c) = self.conv {
            c.collect_codebooks(&join_prefix(prefix, "conv_module"), out);
        }
        if let Some(ref f2) = self.ff2 {
            f2.collect_codebooks(&join_prefix(prefix, "feed_forward2"), out);
        }
    }

    fn extract_codebooks(
        &self,
        prefix: &str,
        out: &mut BTreeMap<String, VqCodebookPair>,
    ) -> Result<()> {
        self.ff1
            .extract_codebooks(&join_prefix(prefix, "feed_forward1"), out)?;
        self.attn
            .extract_codebooks(&join_prefix(prefix, "self_attn"), out)?;
        if let Some(ref c) = self.conv {
            c.extract_codebooks(&join_prefix(prefix, "conv_module"), out)?;
        }
        if let Some(ref f2) = self.ff2 {
            f2.extract_codebooks(&join_prefix(prefix, "feed_forward2"), out)?;
        }
        Ok(())
    }

    fn configure_qat(
        &mut self,
        prefix: &str,
        mode: QatMode,
        k1: usize,
        k2: usize,
        group: usize,
        seed: u64,
    ) -> Result<()> {
        self.ff1.configure_qat(
            &join_prefix(prefix, "feed_forward1"),
            mode,
            k1,
            k2,
            group,
            seed,
        )?;
        self.attn.configure_qat(
            &join_prefix(prefix, "self_attn"),
            mode,
            k1,
            k2,
            group,
            seed.wrapping_add(10),
        )?;
        if let Some(ref mut c) = self.conv {
            c.configure_qat(
                &join_prefix(prefix, "conv_module"),
                mode,
                k1,
                k2,
                group,
                seed.wrapping_add(20),
            )?;
        }
        if let Some(ref mut f2) = self.ff2 {
            f2.configure_qat(
                &join_prefix(prefix, "feed_forward2"),
                mode,
                k1,
                k2,
                group,
                seed.wrapping_add(30),
            )?;
        }
        Ok(())
    }
}

impl<B: PrimBackend + TrainBackend> ZapLayer<B> {
    fn forward(
        &self,
        src: &Variable<B>,
        basis_rev_var: &Variable<B>,
        chunk_s: usize,
        left_chunks: usize,
        step_counts: &Variable<B>,
        inv_counts: &Variable<B>,
        sb_ops: &Arc<SharedSeqBlockOps<B>>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let mut h = src.add(&self.ff1.forward(src, qat_ops)?)?;
        let sa = self.attn.forward(
            src,
            &h,
            basis_rev_var,
            chunk_s,
            left_chunks,
            inv_counts,
            sb_ops,
            qat_ops,
        )?;
        h = h.add(&sa)?;
        if let Some(ref conv) = self.conv {
            let cv = conv.forward(&h, inv_counts, Some(sb_ops), qat_ops)?;
            h = h.add(&cv)?;
            if let Some(ref ff2) = self.ff2 {
                h = h.add(&ff2.forward(&h, qat_ops)?)?;
            }
        }
        let blended = src.add(&h.sub(src)?.mul_scalar(0.25)?)?;
        self.norm.forward(&blended, step_counts)
    }
}

#[derive(Debug, Clone)]
struct ZapStack<B: PrimBackend> {
    ds: usize,
    dim: usize,
    proj: QatMatrix<B>, // [dim, d0 * ds]
    input_scale: Parameter<B>,
    residual_scales: Parameter<B>,
    layers: Vec<ZapLayer<B>>,
    num_freqs: usize,
}

impl<B: PrimBackend> ZapStack<B> {
    fn new(
        dev: &Device<B>,
        d0: usize,
        ds: usize,
        dim: usize,
        nl: usize,
        ffn_mult: usize,
        heads: usize,
        qd: usize,
        pd: usize,
        vd: usize,
        kernel: usize,
        num_freqs: usize,
    ) -> Result<Self> {
        let proj = QatMatrix::new_kaiming(dev, dim, d0 * ds, 0.5)?;
        let input_scale = Parameter::new(Tensor::from_slice_f32(dev, &[1.0], [1])?);
        let init_rs = vec![1.0 / ((nl + 1) as f32); nl + 1];
        let residual_scales = Parameter::new(Tensor::from_slice_f32(dev, &init_rs, [nl + 1])?);
        let mut layers = Vec::with_capacity(nl);
        for _ in 0..nl {
            layers.push(ZapLayer::new(
                dev,
                dim,
                dim * ffn_mult,
                heads,
                qd,
                pd,
                vd,
                kernel,
                num_freqs,
            )?);
        }
        Ok(Self {
            ds,
            dim,
            proj,
            input_scale,
            residual_scales,
            layers,
            num_freqs,
        })
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "proj.weight"), self.proj.weight.clone());
        out.insert(join_prefix(prefix, "input_scale"), self.input_scale.clone());
        out.insert(
            join_prefix(prefix, "residual_scales"),
            self.residual_scales.clone(),
        );
        for (l, layer) in self.layers.iter().enumerate() {
            layer.named_params(&format!("{prefix}.layers.{l}"), out);
        }
    }

    fn collect_codebooks(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.proj
            .collect_codebook_params(&join_prefix(prefix, "proj.weight"), out);
        for (l, layer) in self.layers.iter().enumerate() {
            layer.collect_codebooks(&format!("{prefix}.layers.{l}"), out);
        }
    }

    fn extract_codebooks(
        &self,
        prefix: &str,
        out: &mut BTreeMap<String, VqCodebookPair>,
    ) -> Result<()> {
        if let Some(cb) = self.proj.extract_codebooks()? {
            out.insert(join_prefix(prefix, "proj.weight"), cb);
        }
        for (l, layer) in self.layers.iter().enumerate() {
            layer.extract_codebooks(&format!("{prefix}.layers.{l}"), out)?;
        }
        Ok(())
    }

    fn configure_qat(
        &mut self,
        prefix: &str,
        mode: QatMode,
        k1: usize,
        k2: usize,
        group: usize,
        seed: u64,
    ) -> Result<()> {
        let proj_name = join_prefix(prefix, "proj.weight");
        let proj_shape = self.proj.weight.data().dims().to_vec();
        let proj_spec = classify_tensor_quant(&proj_name, &proj_shape, mode, k1, k2, group);
        self.proj.configure_qat(proj_spec, seed)?;
        for (l, layer) in self.layers.iter_mut().enumerate() {
            layer.configure_qat(
                &format!("{prefix}.layers.{l}"),
                mode,
                k1,
                k2,
                group,
                seed.wrapping_add((l as u64 + 1) * 100),
            )?;
        }
        Ok(())
    }
}

impl<B: PrimBackend + TrainBackend> ZapStack<B> {
    fn forward(
        &self,
        x_full: &Variable<B>,
        chunk_size: usize,
        left_chunks: usize,
        sb_ops: &Arc<SharedSeqBlockOps<B>>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let dims = x_full.dims();
        let (b, t_pad, d0) = (dims[0], dims[1], dims[2]);
        let t = t_pad / self.ds;
        let full_dim = d0 * self.ds;
        let dev = x_full.device();

        let x_grouped = x_full.reshape([b, t, full_dim])?;
        let proj_w = self.proj.effective_weight(qat_ops)?;
        let src0 = x_grouped.linear(&proj_w, None)?; // [B, t, dim]

        let r0 = self.residual_scales.var().narrow(0, 0, 1)?;
        let mut bypass = src0.mul(&r0)?;
        let mut src = src0.mul(&self.input_scale.var())?;

        let n_lags = 2 * t - 1;
        let basis_rev_host = angular_freq_basis_rev_host(t, self.num_freqs);
        let basis_rev_var = Variable::constant(Tensor::from_slice_f32(
            dev,
            &basis_rev_host,
            [n_lags, 2 * self.num_freqs],
        )?);

        let chunk_s = if chunk_size >= self.ds {
            chunk_size / self.ds
        } else {
            0
        };

        let counts_host: Vec<f32> = (1..=t).map(|k| k as f32).collect();
        let inv_host: Vec<f32> = (1..=t).map(|k| 1.0 / (k as f32)).collect();
        let step_counts = Variable::constant(Tensor::from_slice_f32(dev, &counts_host, [1, t, 1])?);
        let inv_counts = Variable::constant(Tensor::from_slice_f32(dev, &inv_host, [1, t, 1])?);

        for (l, layer) in self.layers.iter().enumerate() {
            src = layer.forward(
                &src,
                &basis_rev_var,
                chunk_s,
                left_chunks,
                &step_counts,
                &inv_counts,
                sb_ops,
                qat_ops,
            )?;
            let rl = self.residual_scales.var().narrow(0, l + 1, 1)?;
            bypass = bypass.add(&src.mul(&rl)?)?;
        }

        // Tied upsample: delta = bypass @ proj_w -> [B, t, full_dim] -> [B, t_pad, d0]
        let delta = bypass
            .reshape([b * t, self.dim])?
            .matmul(&proj_w)?
            .reshape([b, t_pad, d0])?;
        Ok(x_full.add(&delta)?)
    }
}

// --------------------------------------------------------------------------- Stateless 2-Conv Decoder

#[derive(Debug, Clone)]
struct DecConv2<B: PrimBackend> {
    k2: usize,
    dw_w: Parameter<B>, // [dec_dim, 1, k2]
    dw_b: Parameter<B>, // [dec_dim]
    lin_in: QatLinear<B>,
    lin_out: QatLinear<B>,
    gate: Parameter<B>, // [1]
}

#[derive(Debug, Clone)]
struct ZapDecoder<B: PrimBackend> {
    embedding: QatMatrix<B>, // [vocab, dec_dim]
    conv_w: Parameter<B>,    // [dec_dim, 4, k1]
    conv2: Option<DecConv2<B>>,
    dec_dim: usize,
    context: usize,
    k1: usize,
}

impl<B: PrimBackend> ZapDecoder<B> {
    fn new(dev: &Device<B>, cfg: &ZapformerModelConfig) -> Result<Self> {
        let dec_dim = cfg.decoder_dim;
        let context = cfg.context_size;
        let k2 = cfg.dec_conv2_k;
        let k1 = if k2 > 1 { context + 1 - k2 } else { context };

        let embedding = QatMatrix::new_normal(dev, cfg.vocab_size, dec_dim, 0.02)?;
        let conv_w = Parameter::new(init::kaiming_uniform(
            dev,
            [dec_dim, 4, k1],
            5.0_f32.sqrt(),
        )?);
        let conv2 = if k2 > 1 {
            let dw_w = Parameter::new(init::kaiming_uniform(
                dev,
                [dec_dim, 1, k2],
                5.0_f32.sqrt(),
            )?);
            let dw_b = Parameter::new(init::zeros(dev, [dec_dim])?);
            let lin_in = QatLinear::new(dev, dec_dim, dec_dim, true, 1.0)?;
            let lin_out = QatLinear::new(dev, dec_dim / 2, dec_dim, false, 0.5)?;
            let gate = Parameter::new(Tensor::from_slice_f32(dev, &[0.5], [1])?);
            Some(DecConv2 {
                k2,
                dw_w,
                dw_b,
                lin_in,
                lin_out,
                gate,
            })
        } else {
            None
        };
        Ok(Self {
            embedding,
            conv_w,
            conv2,
            dec_dim,
            context,
            k1,
        })
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(
            join_prefix(prefix, "embedding.weight"),
            self.embedding.weight.clone(),
        );
        out.insert(join_prefix(prefix, "conv.weight"), self.conv_w.clone());
        if let Some(ref c2) = self.conv2 {
            out.insert(join_prefix(prefix, "conv2_dw.weight"), c2.dw_w.clone());
            out.insert(join_prefix(prefix, "conv2_dw.bias"), c2.dw_b.clone());
            c2.lin_in
                .named_params(&join_prefix(prefix, "conv2_in"), out);
            c2.lin_out
                .named_params(&join_prefix(prefix, "conv2_out"), out);
            out.insert(join_prefix(prefix, "conv2_gate.g"), c2.gate.clone());
        }
    }

    fn collect_codebooks(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.embedding
            .collect_codebook_params(&join_prefix(prefix, "embedding.weight"), out);
        if let Some(ref c2) = self.conv2 {
            c2.lin_in
                .collect_codebooks(&join_prefix(prefix, "conv2_in"), out);
            c2.lin_out
                .collect_codebooks(&join_prefix(prefix, "conv2_out"), out);
        }
    }

    fn extract_codebooks(
        &self,
        prefix: &str,
        out: &mut BTreeMap<String, VqCodebookPair>,
    ) -> Result<()> {
        if let Some(cb) = self.embedding.extract_codebooks()? {
            out.insert(join_prefix(prefix, "embedding.weight"), cb);
        }
        if let Some(ref c2) = self.conv2 {
            c2.lin_in
                .extract_codebooks(&join_prefix(prefix, "conv2_in"), out)?;
            c2.lin_out
                .extract_codebooks(&join_prefix(prefix, "conv2_out"), out)?;
        }
        Ok(())
    }

    fn configure_qat(
        &mut self,
        mode: QatMode,
        k1: usize,
        k2: usize,
        group: usize,
        seed: u64,
    ) -> Result<()> {
        let shape = self.embedding.weight.data().dims().to_vec();
        let spec = classify_tensor_quant("decoder.embedding.weight", &shape, mode, k1, k2, group);
        self.embedding.configure_qat(spec, seed)?;
        if let Some(ref mut c2) = self.conv2 {
            c2.lin_in.configure_qat_named(
                "decoder.conv2_in",
                mode,
                k1,
                k2,
                group,
                seed.wrapping_add(1),
            )?;
            c2.lin_out.configure_qat_named(
                "decoder.conv2_out",
                mode,
                k1,
                k2,
                group,
                seed.wrapping_add(2),
            )?;
        }
        Ok(())
    }
}

impl<B: PrimBackend + TrainBackend> ZapDecoder<B> {
    /// Forward pass for padded target sequence `[B, U + context] -> [B, U + 1, dec_dim]`.
    fn forward(
        &self,
        padded_targets: &Tensor<B>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<(Variable<B>, Variable<B>)> {
        let dims = padded_targets.dims();
        let (b, seq_len) = (dims[0], dims[1]);
        if seq_len < self.context {
            return Err(AudioTrainError::InvalidArg(format!(
                "ZapDecoder padded_targets len ({seq_len}) < context ({})",
                self.context
            )));
        }
        let u_plus_1 = seq_len + 1 - self.context;

        let emb_w = self.embedding.effective_weight(qat_ops)?;
        let flat_idx = padded_targets.reshape([b * seq_len])?;
        let emb = emb_w
            .index_select(0, &flat_idx)?
            .reshape([b, seq_len, self.dec_dim])?
            .transpose(1, 2)?; // [B, dec_dim, U + C]

        let h1 = conv1d(
            &emb,
            &self.conv_w.var(),
            None,
            Conv1dConfig {
                stride: 1,
                padding: 0,
                dilation: 1,
                groups: self.dec_dim / 4,
            },
        )?
        .relu()?; // [B, dec_dim, U + k2] or [B, dec_dim, U + 1]

        let out = if let Some(ref c2) = self.conv2 {
            let dw_b = c2.dw_b.var();
            let dw = conv1d(
                &h1,
                &c2.dw_w.var(),
                Some(&dw_b),
                Conv1dConfig {
                    stride: 1,
                    padding: 0,
                    dilation: 1,
                    groups: self.dec_dim,
                },
            )?
            .transpose(1, 2)?; // [B, U + 1, dec_dim]
            let last_h1 = h1.narrow(2, c2.k2 - 1, u_plus_1)?.transpose(1, 2)?;
            let vg = c2.lin_in.forward(&dw, qat_ops)?;
            let half = self.dec_dim / 2;
            let mid = vg
                .narrow(-1, 0, half)?
                .mul(&vg.narrow(-1, half, half)?.silu()?)?;
            let res = c2.lin_out.forward(&mid, qat_ops)?;
            last_h1.add(&res.mul(&c2.gate.var())?)?
        } else {
            let _ = self.k1;
            h1.transpose(1, 2)?
        };
        Ok((out, emb_w))
    }
}

// --------------------------------------------------------------------------- TDT Joiner

#[derive(Debug, Clone)]
struct ZapJoiner<B: PrimBackend> {
    encoder_proj: QatLinear<B>,
    decoder_proj: QatLinear<B>,
    output_weight: Option<QatMatrix<B>>, // None when tied_output_embed == true
    output_bias: Parameter<B>,           // [vocab]
    duration_linear: Option<QatLinear<B>>,
    tied_output_embed: bool,
}

impl<B: PrimBackend> ZapJoiner<B> {
    fn new(dev: &Device<B>, cfg: &ZapformerModelConfig) -> Result<Self> {
        let enc_dim = cfg.enc_out_dim();
        let dec_dim = cfg.decoder_dim;
        let jdim = cfg.joiner_dim;
        let encoder_proj = QatLinear::new(dev, enc_dim, jdim, true, 1.0)?;
        let decoder_proj = QatLinear::new(dev, dec_dim, jdim, true, 1.0)?;
        let output_weight = if cfg.tied_output_embed {
            None
        } else {
            Some(QatMatrix::new_kaiming(dev, cfg.vocab_size, jdim, 0.5)?)
        };
        // Mild negative blank prior for large tied-embedding vocabularies prevents early
        // all-blank collapse when training from random initialization.
        let mut init_bias = vec![0.0_f32; cfg.vocab_size];
        if cfg.tied_output_embed && cfg.vocab_size >= 512 {
            init_bias[0] = -1.5;
        }
        let output_bias =
            Parameter::new(Tensor::from_slice_f32(dev, &init_bias, [cfg.vocab_size])?);
        let duration_linear = if cfg.num_durations > 0 {
            Some(QatLinear::new(dev, jdim, cfg.num_durations, true, 0.5)?)
        } else {
            None
        };
        Ok(Self {
            encoder_proj,
            decoder_proj,
            output_weight,
            output_bias,
            duration_linear,
            tied_output_embed: cfg.tied_output_embed,
        })
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.encoder_proj
            .named_params(&join_prefix(prefix, "encoder_proj"), out);
        self.decoder_proj
            .named_params(&join_prefix(prefix, "decoder_proj"), out);
        if let Some(ref ow) = self.output_weight {
            out.insert(
                join_prefix(prefix, "output_linear.weight"),
                ow.weight.clone(),
            );
        }
        out.insert(
            join_prefix(prefix, "output_linear.bias"),
            self.output_bias.clone(),
        );
        if let Some(ref dl) = self.duration_linear {
            dl.named_params(&join_prefix(prefix, "duration_linear"), out);
        }
    }

    fn collect_codebooks(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.encoder_proj
            .collect_codebooks(&join_prefix(prefix, "encoder_proj"), out);
        self.decoder_proj
            .collect_codebooks(&join_prefix(prefix, "decoder_proj"), out);
        if let Some(ref ow) = self.output_weight {
            ow.collect_codebook_params(&join_prefix(prefix, "output_linear.weight"), out);
        }
        if let Some(ref dl) = self.duration_linear {
            dl.collect_codebooks(&join_prefix(prefix, "duration_linear"), out);
        }
    }

    fn extract_codebooks(
        &self,
        prefix: &str,
        out: &mut BTreeMap<String, VqCodebookPair>,
    ) -> Result<()> {
        self.encoder_proj
            .extract_codebooks(&join_prefix(prefix, "encoder_proj"), out)?;
        self.decoder_proj
            .extract_codebooks(&join_prefix(prefix, "decoder_proj"), out)?;
        if let Some(ref ow) = self.output_weight
            && let Some(cb) = ow.extract_codebooks()?
        {
            out.insert(join_prefix(prefix, "output_linear.weight"), cb);
        }
        if let Some(ref dl) = self.duration_linear {
            dl.extract_codebooks(&join_prefix(prefix, "duration_linear"), out)?;
        }
        Ok(())
    }

    fn configure_qat(
        &mut self,
        mode: QatMode,
        k1: usize,
        k2: usize,
        group: usize,
        seed: u64,
    ) -> Result<()> {
        self.encoder_proj
            .configure_qat_named("joiner.encoder_proj", mode, k1, k2, group, seed)?;
        self.decoder_proj.configure_qat_named(
            "joiner.decoder_proj",
            mode,
            k1,
            k2,
            group,
            seed.wrapping_add(1),
        )?;
        if let Some(ref mut ow) = self.output_weight {
            let shape = ow.weight.data().dims().to_vec();
            let spec =
                classify_tensor_quant("joiner.output_linear.weight", &shape, mode, k1, k2, group);
            ow.configure_qat(spec, seed.wrapping_add(2))?;
        }
        if let Some(ref mut dl) = self.duration_linear {
            dl.configure_qat_named(
                "joiner.duration_linear",
                mode,
                k1,
                k2,
                group,
                seed.wrapping_add(3),
            )?;
        }
        Ok(())
    }
}

struct JoinerJointParts<B: PrimBackend> {
    joint: Variable<B>,
    out_w: Variable<B>,
    out_b: Variable<B>,
    dur_logits: Option<Variable<B>>,
}

impl<B: PrimBackend + TrainBackend> ZapJoiner<B> {
    /// Computes pre-projection `joint` (`[B, T_out, S, jdim]`), effective output weight `[V, jdim]`,
    /// output bias `[V]`, and optional duration logits `[B, T_out, S, D]` WITHOUT materializing
    /// full `[B, T_out, S, V]` token logits — ready for logit-free [`tensa_autograd::FusedLinearTdtLossFn`].
    fn forward_joint_pruned(
        &self,
        enc_out: &Variable<B>,
        dec_out: &Variable<B>,
        tied_emb_w: &Variable<B>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
        pruned_dp: Option<(&Tensor<B>, usize)>,
    ) -> Result<JoinerJointParts<B>> {
        let ep = self.encoder_proj.forward(enc_out, qat_ops)?; // [B, T_out, jdim]
        let dp = self.decoder_proj.forward(dec_out, qat_ops)?; // [B, U+1, jdim]
        let (b, t_out, jdim) = (ep.dims()[0], ep.dims()[1], ep.dims()[2]);
        let u_plus_1 = dp.dims()[1];

        let joint = if let Some((flat_idx, s_range)) = pruned_dp {
            let dp_flat = dp.reshape([b * u_plus_1, jdim])?;
            let dp_pruned = dp_flat
                .index_select(0, flat_idx)?
                .reshape([b, t_out, s_range, jdim])?;
            ep.reshape([b, t_out, 1, jdim])?.add(&dp_pruned)?.tanh()?
        } else {
            ep.reshape([b, t_out, 1, jdim])?
                .add(&dp.reshape([b, 1, u_plus_1, jdim])?)?
                .tanh()?
        };

        let out_b = self.output_bias.var();
        let out_w = if self.tied_output_embed {
            tied_emb_w.clone()
        } else {
            let ow = self.output_weight.as_ref().ok_or_else(|| {
                AudioTrainError::InvalidArg("missing joiner output_weight".into())
            })?;
            ow.effective_weight(qat_ops)?
        };
        let dur_logits = self
            .duration_linear
            .as_ref()
            .map(|dl| dl.forward(&joint, qat_ops))
            .transpose()?;
        Ok(JoinerJointParts {
            joint,
            out_w,
            out_b,
            dur_logits,
        })
    }

    fn forward_pruned(
        &self,
        enc_out: &Variable<B>,
        dec_out: &Variable<B>,
        tied_emb_w: &Variable<B>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
        pruned_dp: Option<(&Tensor<B>, usize)>,
    ) -> Result<(Variable<B>, Option<Variable<B>>)> {
        let parts = self.forward_joint_pruned(enc_out, dec_out, tied_emb_w, qat_ops, pruned_dp)?;
        let tok_logits = parts.joint.linear(&parts.out_w, Some(&parts.out_b))?;
        Ok((tok_logits, parts.dur_logits))
    }
}

// --------------------------------------------------------------------------- Full ZapformerModel

/// Pre-projection joiner outputs of [`ZapformerModel::forward_joint_pruned`] for logit-free
/// [`tensa_autograd::FusedLinearTdtLossFn`].
#[derive(Debug, Clone)]
pub struct ZapformerJointOutput<B: PrimBackend> {
    /// Encoder output states `[B, T_out, enc_dim]`.
    pub enc_out: Variable<B>,
    /// Pre-projection joint states `[B, T_out, S, joiner_dim]`.
    pub joint: Variable<B>,
    /// Effective output projection weight `[vocab_size, joiner_dim]`.
    pub out_weight: Variable<B>,
    /// Output bias `[vocab_size]`.
    pub out_bias: Variable<B>,
    /// Optional joiner TDT duration logits `[B, T_out, S, num_durations]`.
    pub dur_logits: Option<Variable<B>>,
    /// Optional auxiliary CTC logits `[B, T_out, vocab_size]`.
    pub ctc_logits: Option<Variable<B>>,
}

/// Forward outputs of [`ZapformerModel::forward`].
#[derive(Debug, Clone)]
pub struct ZapformerForwardOutput<B: PrimBackend> {
    /// Encoder output states `[B, T_out, enc_dim]`.
    pub enc_out: Variable<B>,
    /// Joiner token logits `[B, T_out, U + 1, vocab_size]`.
    pub token_logits: Variable<B>,
    /// Optional joiner TDT duration logits `[B, T_out, U + 1, num_durations]`.
    pub dur_logits: Option<Variable<B>>,
    /// Optional auxiliary CTC logits `[B, T_out, vocab_size]`.
    pub ctc_logits: Option<Variable<B>>,
}

/// Complete differentiable Zapformer v10 + Stateless 2-Conv Decoder + TDT Joiner + optional CTC
/// head on `tensa-autograd`.
#[derive(Debug, Clone)]
pub struct ZapformerModel<B: PrimBackend> {
    /// Architectural configuration.
    pub cfg: ZapformerModelConfig,
    /// Active QAT mode.
    pub qat_mode: QatMode,
    embed: ZapEmbed<B>,
    lang_embed: Parameter<B>,
    stacks: Vec<ZapStack<B>>,
    out_norm: ScalarRmsNorm<B>,
    decoder: ZapDecoder<B>,
    joiner: ZapJoiner<B>,
    ctc_head: Option<Linear<B>>,
}

impl<B: PrimBackend> ZapformerModel<B> {
    /// Creates a freshly initialized Zapformer v10 model on `dev`.
    ///
    /// # Errors
    /// Propagates config validation or tensor allocation errors.
    pub fn new(dev: &Device<B>, cfg: ZapformerModelConfig) -> Result<Self> {
        cfg.validate()?;
        let d0 = cfg.d0();
        let embed = ZapEmbed::new(dev, cfg.embed_channels, d0)?;
        let lang_embed = Parameter::new(Tensor::randn_scaled(dev, [cfg.n_langs, d0], 0.0, 0.02)?);

        let mut stacks = Vec::with_capacity(cfg.encoder_dim.len());
        for s in 0..cfg.encoder_dim.len() {
            stacks.push(ZapStack::new(
                dev,
                d0,
                cfg.downsampling_factor[s],
                cfg.encoder_dim[s],
                cfg.num_encoder_layers[s],
                cfg.feedforward_multiple[s],
                cfg.num_heads[s],
                cfg.query_head_dim[s],
                cfg.pos_head_dim[s],
                cfg.value_head_dim[s],
                cfg.cnn_module_kernel[s],
                cfg.num_freqs,
            )?);
        }
        let out_norm = ScalarRmsNorm::new(dev)?;
        let decoder = ZapDecoder::new(dev, &cfg)?;
        let joiner = ZapJoiner::new(dev, &cfg)?;
        let ctc_head = if cfg.use_ctc {
            Some(Linear::new(dev, cfg.enc_out_dim(), cfg.vocab_size, true)?)
        } else {
            None
        };

        Ok(Self {
            cfg,
            qat_mode: QatMode::None,
            embed,
            lang_embed,
            stacks,
            out_norm,
            decoder,
            joiner,
            ctc_head,
        })
    }

    /// Configures weight-level QAT (`None`, `Int4Group64`, `Vq4d2Bit`, `Rvq4d3Bit`), initializing
    /// trainable 4D-VQ / 4D-RVQ codebooks `C1` / `C2` when a VQ mode is selected.
    ///
    /// # Errors
    /// Propagates device read/write errors during codebook initialization.
    pub fn set_qat_mode(
        &mut self,
        mode: QatMode,
        vq_k1: usize,
        vq_k2: usize,
        vq_group: usize,
        seed: u64,
    ) -> Result<()> {
        self.qat_mode = mode;
        self.embed
            .configure_qat(mode, vq_k1, vq_k2, vq_group, seed.wrapping_add(10))?;
        for (s, st) in self.stacks.iter_mut().enumerate() {
            st.configure_qat(
                &format!("encoder.encoders.{s}"),
                mode,
                vq_k1,
                vq_k2,
                vq_group,
                seed.wrapping_add((s as u64 + 1) * 1000),
            )?;
        }
        self.decoder
            .configure_qat(mode, vq_k1, vq_k2, vq_group, seed.wrapping_add(50_000))?;
        self.joiner
            .configure_qat(mode, vq_k1, vq_k2, vq_group, seed.wrapping_add(60_000))?;
        Ok(())
    }

    /// Collects all canonical model state tensors (`encoder_embed.*`, `lang_embed.weight`,
    /// `encoder.*`, `decoder.*`, `joiner.*`, and optional `ctc_head.*`).
    #[must_use]
    pub fn state_tensors(&self) -> BTreeMap<String, Parameter<B>> {
        let mut map = BTreeMap::new();
        self.embed.named_params("encoder_embed", &mut map);
        map.insert("lang_embed.weight".to_owned(), self.lang_embed.clone());
        for (s, st) in self.stacks.iter().enumerate() {
            st.named_params(&format!("encoder.encoders.{s}"), &mut map);
        }
        self.out_norm.named_params("encoder.out_norm", &mut map);
        self.decoder.named_params("decoder", &mut map);
        self.joiner.named_params("joiner", &mut map);
        if let Some(ref ctc) = self.ctc_head {
            ctc.named_parameters("ctc_head", &mut map);
        }
        map
    }

    /// Collects all trainable parameters, including active 4D-VQ / 4D-RVQ codebooks `C1` / `C2`.
    #[must_use]
    pub fn trainable_parameters(&self) -> Vec<Parameter<B>> {
        let mut map = self.state_tensors();
        self.embed.collect_codebooks("encoder_embed", &mut map);
        for (s, st) in self.stacks.iter().enumerate() {
            st.collect_codebooks(&format!("encoder.encoders.{s}"), &mut map);
        }
        self.decoder.collect_codebooks("decoder", &mut map);
        self.joiner.collect_codebooks("joiner", &mut map);
        map.into_values().filter(Parameter::requires_grad).collect()
    }

    /// Extracts trained 4D-VQ / 4D-RVQ codebook pairs keyed by canonical weight tensor name.
    ///
    /// # Errors
    /// Propagates device-to-host read errors.
    pub fn vq_codebooks(&self) -> Result<BTreeMap<String, VqCodebookPair>> {
        let mut out = BTreeMap::new();
        self.embed.extract_codebooks("encoder_embed", &mut out)?;
        for (s, st) in self.stacks.iter().enumerate() {
            st.extract_codebooks(&format!("encoder.encoders.{s}"), &mut out)?;
        }
        self.decoder.extract_codebooks("decoder", &mut out)?;
        self.joiner.extract_codebooks("joiner", &mut out)?;
        Ok(out)
    }

    /// Total number of scalar model parameters (excluding temporary VQ codebooks).
    #[must_use]
    pub fn param_count(&self) -> usize {
        self.state_tensors()
            .values()
            .map(|p| p.data().numel())
            .sum()
    }

    /// Computes output encoder frame count from an input 100 Hz Fbank frame count `t_in`.
    #[must_use]
    pub fn output_frames(&self, t_in: usize) -> usize {
        if t_in < 9 {
            return 0;
        }
        let tc = (t_in - 7) / 2;
        tc.div_ceil(self.cfg.output_downsampling_factor)
    }
}

impl<B: PrimBackend + TrainBackend> ZapformerModel<B> {
    /// Runs the full Zapformer v10 acoustic encoder (`[B, T_in, 80] -> [B, T_out, enc_dim]`)
    /// using cached `tensa 0.20.1` fused `SharedSeqBlockOps` (`FusedRelPosSdpaFn`,
    /// `FusedDepthwiseConv1dFn`, `FusedSwooshFn`).
    ///
    /// # Errors
    /// Propagates backend or shape errors.
    pub fn encode_with_ops(
        &self,
        feats: &Variable<B>,
        lang_idx: usize,
        chunk_size: usize,
        left_frames: usize,
        sb_ops: &Arc<SharedSeqBlockOps<B>>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let mut e = self.embed.forward(feats, Some(sb_ops), qat_ops)?; // [B, tc, d0]
        let (b, tc, d0) = (e.dims()[0], e.dims()[1], e.dims()[2]);
        let l_idx = lang_idx.min(self.cfg.n_langs.saturating_sub(1));
        let lang_vec = self
            .lang_embed
            .var()
            .narrow(0, l_idx, 1)?
            .reshape([1, 1, d0])?;
        e = e.add(&lang_vec)?;

        let ds_max = self.cfg.ds_max();
        let t_pad = tc.div_ceil(ds_max) * ds_max;
        if t_pad > tc {
            let last = e.narrow(1, tc - 1, 1)?;
            let mut parts: Vec<Variable<B>> = Vec::with_capacity(1 + (t_pad - tc));
            parts.push(e);
            for _ in tc..t_pad {
                parts.push(last.clone());
            }
            let refs: Vec<&Variable<B>> = parts.iter().collect();
            e = Variable::cat(&refs, 1)?;
        }

        let left_chunks = left_frames.checked_div(chunk_size).unwrap_or(0);
        for st in &self.stacks {
            e = st.forward(&e, chunk_size, left_chunks, sb_ops, qat_ops)?;
        }

        let out_ds = self.cfg.output_downsampling_factor;
        let t_out = tc.div_ceil(out_ds);
        let e_trim = e.narrow(1, 0, t_out * out_ds)?;
        let e_out = e_trim.reshape([b, t_out, d0 * out_ds])?;
        self.out_norm.forward(&e_out)
    }

    /// Runs the full Zapformer v10 acoustic encoder (`[B, T_in, 80] -> [B, T_out, enc_dim]`).
    ///
    /// # Errors
    /// Propagates backend or shape errors.
    pub fn encode(
        &self,
        feats: &Variable<B>,
        lang_idx: usize,
        chunk_size: usize,
        left_frames: usize,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let sb_ops = Arc::new(feats.device().backend().load_seq_block_ops()?);
        self.encode_with_ops(feats, lang_idx, chunk_size, left_frames, &sb_ops, qat_ops)
    }

    /// Runs the complete encoder + stateless 2-conv decoder + pre-projection pruned joiner
    /// (`[B, T_out, S, joiner_dim]`) for zero-logit [`tensa_autograd::FusedLinearTdtLossFn`].
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    pub fn forward_joint_pruned(
        &self,
        feats: &Variable<B>,
        padded_targets: &Tensor<B>,
        lang_idx: usize,
        chunk_size: usize,
        left_frames: usize,
        sb_ops: &Arc<SharedSeqBlockOps<B>>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
        pruned_dp: Option<(&Tensor<B>, usize)>,
    ) -> Result<ZapformerJointOutput<B>> {
        let enc_out =
            self.encode_with_ops(feats, lang_idx, chunk_size, left_frames, sb_ops, qat_ops)?;
        let (dec_out, emb_w) = self.decoder.forward(padded_targets, qat_ops)?;
        let parts = self
            .joiner
            .forward_joint_pruned(&enc_out, &dec_out, &emb_w, qat_ops, pruned_dp)?;
        let ctc_logits = self
            .ctc_head
            .as_ref()
            .map(|h| h.forward(&enc_out))
            .transpose()?;
        Ok(ZapformerJointOutput {
            enc_out,
            joint: parts.joint,
            out_weight: parts.out_w,
            out_bias: parts.out_b,
            dur_logits: parts.dur_logits,
            ctc_logits,
        })
    }

    /// Runs the complete encoder + stateless 2-conv decoder + TDT joiner (+ optional CTC head).
    ///
    /// `padded_targets` must have shape `[B, max_u + context_size]` where the first `context_size`
    /// columns are blank (`0`).
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    pub fn forward(
        &self,
        feats: &Variable<B>,
        padded_targets: &Tensor<B>,
        lang_idx: usize,
        chunk_size: usize,
        left_frames: usize,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<ZapformerForwardOutput<B>> {
        self.forward_pruned(
            feats,
            padded_targets,
            lang_idx,
            chunk_size,
            left_frames,
            qat_ops,
            None,
        )
    }

    /// Runs the complete encoder + stateless 2-conv decoder + optional pruned TDT joiner.
    ///
    /// When `pruned_dp` is `Some((flat_idx, s_range))`, `flat_idx` must be a 1D `I32`/`U32` tensor
    /// of length `B * T_out * s_range` indexing into flattened `dec_out` (`[B * (U + 1), jdim]`),
    /// reducing joiner activation memory and GEMM FLOPs by `~(U + 1) / s_range` (typically `4x-6x`).
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    pub fn forward_pruned(
        &self,
        feats: &Variable<B>,
        padded_targets: &Tensor<B>,
        lang_idx: usize,
        chunk_size: usize,
        left_frames: usize,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
        pruned_dp: Option<(&Tensor<B>, usize)>,
    ) -> Result<ZapformerForwardOutput<B>> {
        let enc_out = self.encode(feats, lang_idx, chunk_size, left_frames, qat_ops)?;
        let (dec_out, emb_w) = self.decoder.forward(padded_targets, qat_ops)?;
        let (token_logits, dur_logits) = self
            .joiner
            .forward_pruned(&enc_out, &dec_out, &emb_w, qat_ops, pruned_dp)?;
        let ctc_logits = self
            .ctc_head
            .as_ref()
            .map(|h| h.forward(&enc_out))
            .transpose()?;
        Ok(ZapformerForwardOutput {
            enc_out,
            token_logits,
            dur_logits,
            ctc_logits,
        })
    }
}
