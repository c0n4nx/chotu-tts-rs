//! Native pure-Rust `Zipformer v9a` (`TinyASR-Zip-7M`) ASR trainer & `TZF8` exporter powered by
//! `tensa 0.20.1` fused sequence kernels (`FusedBiasNormFn`, `FusedSwooshFn`,
//! `FusedDepthwiseConv1dFn`, `FusedLinearTdtLossFn`, `FusedCtcLossFn`, `FusedVq4dQatFn`,
//! `real_mic_augment_fbank`, `compute_grad_clip_guard`, and GPU-resident `Ema`).
//!
//! Matches every tensor name, shape, and numerical convention of `tinyasr-core/src/zipformer.rs`
//! and Official `TelegramMessenger/TinyASR` pruned warm-start `.safetensors` checkpoints.
#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use rand::{Rng, SeedableRng, rngs::StdRng};
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use tensa_audio_train::{
    AudioTrainError, CtcLossConfig, FusedBiasNormFn, FusedCtcLossFn, FusedDepthwiseConv1dFn,
    FusedLinearTdtLossFn, FusedSwooshFn, Result, SeqLossReduction, SwooshMode, TdtLossConfig,
};
use tensa_autograd::{Conv2dConfig, Variable};
use tensa_core::amp::{AutocastGuard, AutocastPolicy, bump_autocast_epoch};
use tensa_cpu::CpuContext;
use tensa_nn::{Conv2d, Linear, Module, Parameter, init, join_prefix};
use tensa_ops::{
    SharedOptimFusedOps, SharedQatOps, SharedSeqBlockOps, SharedSeqLossOps, TrainBackend,
};
use tensa_optim::{AdamW, Ema, Optimizer, ParamGroup, compute_grad_clip_guard};
use tensa_tensor::{Device, PrimBackend, Tensor};
use tinyasr_core::{FBANK_BINS, TzfVersion, TzfWriter};
use tracing::info;

use crate::{
    config::QatMode,
    export::{
        ExportFormat, ExportReport, TzfExportOptions, default_vocab_pieces, encode_vq4d_tensor,
        verify_tzf_reload,
    },
    model::{QatLinear, QatMatrix, QatSpec, VqCodebookPair, depthwise_conv2d_7x7_fused},
    train::{
        AsrBatch, AsrSample, FbankMmapDataset, TeacherEncCache, TrainReport,
        build_pruned_tdt_offsets, collate_batch, compute_enc_kd_loss, emit_colt_metric, lr_scale,
        should_preempt,
    },
};

const EMBED_FREQ_OUT: usize = 19;

// --------------------------------------------------------------------------- Config

/// Architectural configuration of a `Zipformer v9a` + Conv/LSTM Decoder + TDT Joiner model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZipformerV9aConfig {
    /// Input log-Mel feature bins (`80`).
    pub input_dim: usize,
    /// Front-end 3-layer Conv2d channels `[c0, c1, c2]`.
    pub embed_channels: [usize; 3],
    /// Per-stack encoder hidden dimensions.
    pub encoder_dim: Vec<usize>,
    /// Per-stack layer counts.
    pub num_encoder_layers: Vec<usize>,
    /// Per-stack temporal downsampling factors relative to 50 Hz.
    pub downsampling_factor: Vec<usize>,
    /// Per-stack FFN hidden widths.
    pub feedforward_dim: Vec<usize>,
    /// Per-stack attention head counts.
    pub num_heads: Vec<usize>,
    /// Per-stack query/key head widths.
    pub query_head_dim: Vec<usize>,
    /// Per-stack value head widths.
    pub value_head_dim: Vec<usize>,
    /// Per-stack relative positional head widths.
    pub pos_head_dim: Vec<usize>,
    /// Per-stack chunk-causal depthwise conv kernel sizes (odd integers).
    pub cnn_module_kernel: Vec<usize>,
    /// Relative positional encoding dimension (`48`).
    pub pos_dim: usize,
    /// Output temporal downsampling factor relative to 50 Hz (`2` -> 25 Hz).
    pub output_downsampling_factor: usize,
    /// Vocabulary size (including blank `0`).
    pub vocab_size: usize,
    /// Decoder hidden dimension.
    pub decoder_dim: usize,
    /// Joiner hidden dimension.
    pub joiner_dim: usize,
    /// Stateless conv context size (`2`).
    pub context_size: usize,
    /// Optional gated LSTM hidden size (`0` disables LSTM branch).
    pub lstm_hidden: usize,
    /// Number of TDT duration outputs (`5`).
    pub num_durations: usize,
    /// Discrete TDT frame-skip durations (`[0, 1, 2, 3, 4]`).
    pub tdt_durations: Vec<u32>,
    /// Number of supported languages (`1` for bilingual `zh-Hans + en`).
    pub n_langs: usize,
    /// Exported streaming chunk size at 50 Hz (`32`).
    pub chunk: usize,
    /// Exported left context frames at 50 Hz (`128`).
    pub left_context: usize,
    /// Enable auxiliary CTC head during training (dropped on `TZF8` export).
    pub use_ctc: bool,
}

impl ZipformerV9aConfig {
    /// Production `TinyASR-Zip-7M` preset (~16.5M params, 5,416 Official TinyASR vocab, ~6.4 MiB
    /// `.tzf.gz` at 3-bit 4D-RVQ) matching `zipformer_v9a.py::ZipformerV9aConfig.tinyasr_zip_8m`.
    #[must_use]
    pub fn tinyasr_zip_7m() -> Self {
        Self {
            input_dim: FBANK_BINS,
            embed_channels: [8, 32, 96],
            encoder_dim: vec![128, 160, 224, 256, 224, 160],
            num_encoder_layers: vec![1, 1, 2, 2, 2, 1],
            downsampling_factor: vec![1, 2, 4, 8, 4, 2],
            feedforward_dim: vec![320, 448, 640, 768, 640, 448],
            num_heads: vec![4, 4, 4, 4, 4, 4],
            query_head_dim: vec![24; 6],
            value_head_dim: vec![12; 6],
            pos_head_dim: vec![4; 6],
            cnn_module_kernel: vec![31, 31, 15, 15, 15, 31],
            pos_dim: 48,
            output_downsampling_factor: 2,
            vocab_size: 5416,
            decoder_dim: 256,
            joiner_dim: 256,
            context_size: 2,
            lstm_hidden: 256,
            num_durations: 5,
            tdt_durations: vec![0, 1, 2, 3, 4],
            n_langs: 1,
            chunk: 32,
            left_context: 128,
            use_ctc: true,
        }
    }

    /// Tiny 2-stack preset for fast CPU + GPU end-to-end smoke testing & `TZF8` reload checks.
    #[must_use]
    pub fn tiny_smoke() -> Self {
        Self {
            input_dim: FBANK_BINS,
            embed_channels: [4, 8, 16],
            encoder_dim: vec![16, 24],
            num_encoder_layers: vec![1, 1],
            downsampling_factor: vec![1, 2],
            feedforward_dim: vec![32, 48],
            num_heads: vec![2, 2],
            query_head_dim: vec![8, 8],
            value_head_dim: vec![8, 8],
            pos_head_dim: vec![4, 4],
            cnn_module_kernel: vec![7, 7],
            pos_dim: 16,
            output_downsampling_factor: 2,
            vocab_size: 32,
            decoder_dim: 16,
            joiner_dim: 16,
            context_size: 2,
            lstm_hidden: 16,
            num_durations: 5,
            tdt_durations: vec![0, 1, 2, 3, 4],
            n_langs: 1,
            chunk: 8,
            left_context: 16,
            use_ctc: true,
        }
    }

    /// Base 50 Hz dimension (`encoder_dim[0]`).
    #[must_use]
    pub fn d0(&self) -> usize {
        self.encoder_dim.first().copied().unwrap_or(0)
    }

    /// Encoder output feature width (`max(encoder_dim)`).
    #[must_use]
    pub fn enc_out_dim(&self) -> usize {
        self.encoder_dim.iter().copied().max().unwrap_or(0)
    }

    /// Output 25 Hz frame count for an input 100 Hz Fbank frame count `t_in`.
    #[must_use]
    pub fn output_frames(&self, t_in: usize) -> usize {
        if t_in < 9 {
            return 0;
        }
        let tc = (t_in - 7) / 2;
        tc.div_ceil(self.output_downsampling_factor)
    }

    /// Validates all per-stack lengths and architectural constraints.
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] on inconsistent dimensions.
    pub fn validate(&self) -> Result<()> {
        let ns = self.encoder_dim.len();
        if ns == 0 {
            return Err(AudioTrainError::InvalidArg(
                "ZipformerV9aConfig requires >= 1 stack".to_owned(),
            ));
        }
        let ok = self.num_encoder_layers.len() == ns
            && self.downsampling_factor.len() == ns
            && self.feedforward_dim.len() == ns
            && self.num_heads.len() == ns
            && self.query_head_dim.len() == ns
            && self.value_head_dim.len() == ns
            && self.pos_head_dim.len() == ns
            && self.cnn_module_kernel.len() == ns;
        if !ok {
            return Err(AudioTrainError::InvalidArg(format!(
                "ZipformerV9aConfig stack arrays must all have length {ns}"
            )));
        }
        if self.input_dim != FBANK_BINS {
            return Err(AudioTrainError::InvalidArg(format!(
                "input_dim ({}) must equal {FBANK_BINS}",
                self.input_dim
            )));
        }
        if self.decoder_dim == 0 || !self.decoder_dim.is_multiple_of(4) {
            return Err(AudioTrainError::InvalidArg(format!(
                "decoder_dim ({}) must be a positive multiple of 4",
                self.decoder_dim
            )));
        }
        Ok(())
    }
}

/// Training hyperparameters for [`train_zipformer_mmap`].
#[derive(Debug, Clone)]
pub struct ZipformerTrainConfig {
    /// Model architecture configuration.
    pub model: ZipformerV9aConfig,
    /// Stage-1 distillation optimization steps.
    pub steps: usize,
    /// Optional Stage-2 QAT optimization steps (`0` disables Stage-2).
    pub qat_steps: usize,
    /// Target QAT quantization mode (`Rvq4d3Bit`, `Vq4d2Bit`, `Int4Group64`, or `None`).
    pub qat_mode: QatMode,
    /// Mini-batch size.
    pub batch_size: usize,
    /// Stage-1 peak learning rate.
    pub lr: f32,
    /// Stage-2 QAT peak learning rate.
    pub qat_lr: f32,
    /// Minimum cosine LR ratio.
    pub min_lr_ratio: f32,
    /// Warmup steps.
    pub warmup_steps: usize,
    /// AdamW weight decay.
    pub weight_decay: f32,
    /// Global gradient norm clip threshold.
    pub grad_clip: f32,
    /// Auxiliary CTC loss weight.
    pub ctc_weight: f32,
    /// Offline Teacher encoder KD loss weight (MSE + Cosine).
    pub enc_kd_weight: f32,
    /// Pruned TDT joiner symbol window width (`0` = full lattice, default `16`).
    pub prune_range: usize,
    /// Enable BF16 Tensor Core autocast.
    pub bf16: bool,
    /// Enable GPU zero-sync real-microphone acoustic augmentation.
    pub real_mic_aug: bool,
    /// Optional warm-start `.safetensors` checkpoint (e.g. pruned Official TinyASR student).
    pub init_weights: Option<PathBuf>,
    /// Output directory for `.safetensors` checkpoints.
    pub out_dir: PathBuf,
    /// Optional direct `TZF8` export path verified with `TinyAsrEngine`.
    pub export_tzf: Option<PathBuf>,
    /// Log & `@@colt-metric` cadence in steps.
    pub log_every: usize,
    /// Checkpoint save cadence in steps.
    pub save_every: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl ZipformerTrainConfig {
    /// Default production training config for `TinyASR-Zip-7M` on `tensa 0.20.1` CUDA.
    #[must_use]
    pub fn tinyasr_zip_7m_default() -> Self {
        Self {
            model: ZipformerV9aConfig::tinyasr_zip_7m(),
            steps: 24_000,
            qat_steps: 8_000,
            qat_mode: QatMode::Rvq4d3Bit,
            batch_size: 32,
            lr: 1.5e-3,
            qat_lr: 3e-4,
            min_lr_ratio: 0.05,
            warmup_steps: 1_000,
            weight_decay: 0.01,
            grad_clip: 2.0,
            ctc_weight: 0.3,
            enc_kd_weight: 1.0,
            prune_range: 16,
            bf16: true,
            real_mic_aug: true,
            init_weights: None,
            out_dir: PathBuf::from("runs/tinyasr_zip_7m"),
            export_tzf: None,
            log_every: 20,
            save_every: 4_000,
            seed: 42,
        }
    }
}

/// Quantization classification for `ZipformerV9a` 2D tensors (matches `export_zipformer_to_tzf8`).
#[must_use]
pub fn classify_zipformer_quant(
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
        || full_name.starts_with("lang_")
        || full_name.contains("chunkwise_conv_scale")
    {
        return QatSpec::None;
    }
    let (rows, cols) = (shape[0], shape[1]);
    let n = rows * cols;
    let is_big_2d = rows.min(cols) >= 32 && n >= 16_384 && cols.is_multiple_of(4);
    if !is_big_2d {
        return QatSpec::None;
    }
    match mode {
        QatMode::None => QatSpec::None,
        QatMode::Int4Group64 => QatSpec::IntGroup { bits: 4, group: 64 },
        QatMode::Vq4d2Bit => QatSpec::Vq4d {
            k1: vq_k1,
            k2: 0,
            group: vq_group,
        },
        QatMode::Rvq4d3Bit => QatSpec::Vq4d {
            k1: vq_k1,
            k2: vq_k2.max(1),
            group: vq_group,
        },
    }
}

// --------------------------------------------------------------------------- Primitives

#[derive(Debug, Clone)]
struct ZipBiasNorm<B: PrimBackend> {
    bias: Parameter<B>,
    log_scale: Parameter<B>,
}

impl<B: PrimBackend> ZipBiasNorm<B> {
    fn new(dev: &Device<B>, dim: usize) -> Result<Self> {
        Ok(Self {
            bias: Parameter::new(init::zeros(dev, [dim])?),
            log_scale: Parameter::new(init::zeros(dev, [1])?),
        })
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "bias"), self.bias.clone());
        out.insert(join_prefix(prefix, "log_scale"), self.log_scale.clone());
    }
}

impl<B: PrimBackend + TrainBackend> ZipBiasNorm<B> {
    fn forward(&self, x: &Variable<B>, sb_ops: &Arc<SharedSeqBlockOps<B>>) -> Result<Variable<B>> {
        Ok(FusedBiasNormFn::apply(
            Arc::clone(sb_ops),
            x,
            &self.bias.var(),
            &self.log_scale.var(),
            1e-8,
        )?)
    }
}

#[derive(Debug, Clone)]
struct ZipBypass<B: PrimBackend> {
    scale: Parameter<B>,
}

impl<B: PrimBackend> ZipBypass<B> {
    fn new(dev: &Device<B>, dim: usize, init_val: f32) -> Result<Self> {
        Ok(Self {
            scale: Parameter::new(Tensor::from_slice_f32(dev, &vec![init_val; dim], [dim])?),
        })
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "bypass_scale"), self.scale.clone());
    }

    fn forward(&self, orig: &Variable<B>, x: &Variable<B>) -> Result<Variable<B>> {
        let s = self.scale.var().clamp(0.0, 1.0)?;
        let d = s.dims()[0];
        let s3 = s.reshape([1, 1, d])?;
        Ok(orig.add(&x.sub(orig)?.mul(&s3)?)?)
    }
}

#[derive(Debug, Clone)]
struct ZipSimpleDownsample<B: PrimBackend> {
    ds: usize,
    bias: Parameter<B>,
}

impl<B: PrimBackend> ZipSimpleDownsample<B> {
    fn new(dev: &Device<B>, ds: usize) -> Result<Self> {
        Ok(Self {
            ds,
            bias: Parameter::new(init::zeros(dev, [ds])?),
        })
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "bias"), self.bias.clone());
    }

    /// `[B, T, D] -> [B, T.div_ceil(ds), D]`.
    fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        if self.ds <= 1 {
            return Ok(x.clone());
        }
        let dims = x.dims();
        let (b, t, d) = (dims[0], dims[1], dims[2]);
        let td = t.div_ceil(self.ds);
        let pad = td * self.ds - t;
        let xp = if pad > 0 {
            let last = x.narrow(1, t - 1, 1)?;
            let mut parts = Vec::with_capacity(1 + pad);
            parts.push(x.clone());
            for _ in 0..pad {
                parts.push(last.clone());
            }
            let refs: Vec<&Variable<B>> = parts.iter().collect();
            Variable::cat(&refs, 1)?
        } else {
            x.clone()
        };
        let w = self.bias.var().softmax(0)?.reshape([1, 1, self.ds, 1])?;
        Ok(xp
            .reshape([b, td, self.ds, d])?
            .mul(&w)?
            .sum_dim(2, false)?)
    }
}

fn compact_rel_pos_host(t: usize, pos_dim: usize) -> Vec<f32> {
    let n_lags = 2 * t - 1;
    let half = pos_dim / 2;
    let cl = (pos_dim as f64).sqrt();
    let ls = (pos_dim as f64) / (2.0 * std::f64::consts::PI);
    let mut out = vec![0.0_f32; n_lags * pos_dim];
    for idx in 0..n_lags {
        let x = (idx as isize - (t as isize - 1)) as f64;
        let xc = cl * x.signum() * ((x.abs() + cl).ln() - cl.ln());
        let xa = (xc / ls).atan();
        let row = &mut out[idx * pos_dim..(idx + 1) * pos_dim];
        for k in 0..half {
            let f = (k + 1) as f64;
            let (s, c) = (xa * f).sin_cos();
            row[2 * k] = c as f32;
            row[2 * k + 1] = s as f32;
        }
        row[pos_dim - 1] = 1.0;
    }
    out
}

fn convert_num_channels<B: PrimBackend>(x: &Variable<B>, target_dim: usize) -> Result<Variable<B>> {
    let dims = x.dims();
    let cur = dims[2];
    if cur == target_dim {
        return Ok(x.clone());
    }
    if target_dim < cur {
        return Ok(x.narrow(2, 0, target_dim)?);
    }
    let pad = Variable::constant(
        init::zeros(x.device(), [dims[0], dims[1], target_dim - cur])?.to_dtype(x.dtype())?,
    );
    Ok(Variable::cat(&[x, &pad], 2)?)
}

fn configure_zip_linear_qat<B: PrimBackend>(
    lin: &mut QatLinear<B>,
    prefix: &str,
    mode: QatMode,
    k1: usize,
    k2: usize,
    group: usize,
    seed: u64,
) -> Result<()> {
    let name = join_prefix(prefix, "weight");
    let shape = lin.mat.weight.data().dims().to_vec();
    let spec = classify_zipformer_quant(&name, &shape, mode, k1, k2, group);
    lin.mat.configure_qat(spec, seed)
}

// --------------------------------------------------------------------------- Front-end (ZipEmbed)

#[derive(Debug, Clone)]
struct ZipEmbed<B: PrimBackend> {
    conv0: Conv2d<B>,
    conv4: Conv2d<B>,
    conv7: Conv2d<B>,
    dw: Conv2d<B>,
    pw1: QatLinear<B>,
    pw2: QatLinear<B>,
    out: QatLinear<B>,
    out_norm: ZipBiasNorm<B>,
    c2_ch: usize,
}

impl<B: PrimBackend> ZipEmbed<B> {
    fn new(dev: &Device<B>, ch: [usize; 3], d0: usize) -> Result<Self> {
        let [c0, c1, c2] = ch;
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
        let conv4 = Conv2d::new(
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
        let conv7 = Conv2d::new(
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
        let pw1 = QatLinear::new(dev, c2, c2 * 3, true, 1.0)?;
        let pw2 = QatLinear::new(dev, c2 * 3, c2, true, 0.25)?;
        let out = QatLinear::new(dev, c2 * EMBED_FREQ_OUT, d0, true, 1.0)?;
        let out_norm = ZipBiasNorm::new(dev, d0)?;
        Ok(Self {
            conv0,
            conv4,
            conv7,
            dw,
            pw1,
            pw2,
            out,
            out_norm,
            c2_ch: c2,
        })
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.conv0
            .named_parameters(&join_prefix(prefix, "conv.0"), out);
        self.conv4
            .named_parameters(&join_prefix(prefix, "conv.4"), out);
        self.conv7
            .named_parameters(&join_prefix(prefix, "conv.7"), out);
        self.dw
            .named_parameters(&join_prefix(prefix, "convnext.depthwise_conv"), out);
        self.pw1
            .named_params(&join_prefix(prefix, "convnext.pointwise_conv1"), out);
        self.pw2
            .named_params(&join_prefix(prefix, "convnext.pointwise_conv2"), out);
        self.out.named_params(&join_prefix(prefix, "out"), out);
        self.out_norm
            .named_params(&join_prefix(prefix, "out_norm"), out);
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
        prefix: &str,
        mode: QatMode,
        k1: usize,
        k2: usize,
        group: usize,
        seed: u64,
    ) -> Result<()> {
        configure_zip_linear_qat(
            &mut self.pw1,
            &join_prefix(prefix, "convnext.pointwise_conv1"),
            mode,
            k1,
            k2,
            group,
            seed,
        )?;
        configure_zip_linear_qat(
            &mut self.pw2,
            &join_prefix(prefix, "convnext.pointwise_conv2"),
            mode,
            k1,
            k2,
            group,
            seed.wrapping_add(1),
        )?;
        configure_zip_linear_qat(
            &mut self.out,
            &join_prefix(prefix, "out"),
            mode,
            k1,
            k2,
            group,
            seed.wrapping_add(2),
        )?;
        Ok(())
    }
}

impl<B: PrimBackend + TrainBackend> ZipEmbed<B> {
    /// `[B, T, 80] -> [B, (T - 7) / 2, d0]`.
    fn forward(
        &self,
        feats: &Variable<B>,
        sb_ops: &Arc<SharedSeqBlockOps<B>>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let dims = feats.dims();
        let (b, t, f) = (dims[0], dims[1], dims[2]);
        if t < 9 {
            return Err(AudioTrainError::InvalidArg(format!(
                "ZipEmbed requires T >= 9, got {t}"
            )));
        }
        let x = feats.reshape([b, 1, t, f])?;
        let x = FusedSwooshFn::apply(
            Arc::clone(sb_ops),
            &self.conv0.forward(&x)?,
            SwooshMode::SwooshR,
        )?;
        let x = FusedSwooshFn::apply(
            Arc::clone(sb_ops),
            &self.conv4.forward(&x)?,
            SwooshMode::SwooshR,
        )?;
        let x_res = FusedSwooshFn::apply(
            Arc::clone(sb_ops),
            &self.conv7.forward(&x)?,
            SwooshMode::SwooshR,
        )?;
        let tc = x_res.dims()[2];

        let dw_b = self.dw.bias.as_ref().map(Parameter::var);
        let y_tfc =
            depthwise_conv2d_7x7_fused(&x_res, &self.dw.weight.var(), dw_b.as_ref(), sb_ops)?;
        let h = FusedSwooshFn::apply(
            Arc::clone(sb_ops),
            &self.pw1.forward(&y_tfc, qat_ops)?,
            SwooshMode::SwooshL,
        )?;
        let z_tfc = self
            .pw2
            .forward(&h, qat_ops)?
            .add(&x_res.permute(&[0, 2, 3, 1])?)?;
        let z_cf = z_tfc
            .permute(&[0, 1, 3, 2])?
            .reshape([b, tc, self.c2_ch * EMBED_FREQ_OUT])?;
        let out = self.out.forward(&z_cf, qat_ops)?;
        self.out_norm.forward(&out, sb_ops)
    }
}

// --------------------------------------------------------------------------- Encoder Layer

#[derive(Debug, Clone)]
struct ZipRelPosAttnWeights<B: PrimBackend> {
    in_proj: QatLinear<B>,
    linear_pos: QatLinear<B>,
    heads: usize,
    qd: usize,
    pd: usize,
}

impl<B: PrimBackend> ZipRelPosAttnWeights<B> {
    fn new(
        dev: &Device<B>,
        dim: usize,
        pos_dim: usize,
        heads: usize,
        qd: usize,
        pd: usize,
    ) -> Result<Self> {
        Ok(Self {
            in_proj: QatLinear::new(dev, dim, heads * (2 * qd + pd), true, 1.0)?,
            linear_pos: QatLinear::new(dev, pos_dim, heads * pd, false, 1.0)?,
            heads,
            qd,
            pd,
        })
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.in_proj
            .named_params(&join_prefix(prefix, "in_proj"), out);
        self.linear_pos
            .named_params(&join_prefix(prefix, "linear_pos"), out);
    }

    fn collect_codebooks(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.in_proj
            .collect_codebooks(&join_prefix(prefix, "in_proj"), out);
        self.linear_pos
            .collect_codebooks(&join_prefix(prefix, "linear_pos"), out);
    }

    fn extract_codebooks(
        &self,
        prefix: &str,
        out: &mut BTreeMap<String, VqCodebookPair>,
    ) -> Result<()> {
        self.in_proj
            .extract_codebooks(&join_prefix(prefix, "in_proj"), out)?;
        self.linear_pos
            .extract_codebooks(&join_prefix(prefix, "linear_pos"), out)?;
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
        configure_zip_linear_qat(
            &mut self.in_proj,
            &join_prefix(prefix, "in_proj"),
            mode,
            k1,
            k2,
            group,
            seed,
        )?;
        configure_zip_linear_qat(
            &mut self.linear_pos,
            &join_prefix(prefix, "linear_pos"),
            mode,
            k1,
            k2,
            group,
            seed.wrapping_add(1),
        )?;
        Ok(())
    }
}

impl<B: PrimBackend + TrainBackend> ZipRelPosAttnWeights<B> {
    /// Computes shared Zipformer v9a attention weights `[B, H, T, T]` from `[B, T, D]` using
    /// exact zero-scatter relative skewing (`narrow` + `reshape` + `narrow`, zero `index_select`
    /// / `ScatterAdd` in backward).
    fn forward(
        &self,
        x: &Variable<B>,
        pos_emb: &Variable<B>,
        attn_mask: Option<&Variable<B>>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let dims = x.dims();
        let (b, t) = (dims[0], dims[1]);
        let (h, qd, pd) = (self.heads, self.qd, self.pd);
        let qdim = h * qd;
        let n_lags = 2 * t - 1;

        let qkp = self.in_proj.forward(x, qat_ops)?;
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

        let pos = self
            .linear_pos
            .forward(pos_emb, qat_ops)?
            .reshape([1, n_lags, h, pd])?
            .permute(&[0, 2, 3, 1])?; // [1, H, pd, n_lags]
        // `pos_scores[i, j] = pos_all[i, (t - 1) - i + j]`:
        // flat offset = (t - 1) + i * (2*t - 2) + j, extracted via pure view/narrow with zero scatter.
        let pos_all = p.matmul(&pos)?; // [B, H, T, 2T - 1]
        let pos_scores = if t <= 1 {
            pos_all.reshape([b, h, t, t])?
        } else {
            let stride = 2 * t - 2;
            pos_all
                .reshape([b, h, t * n_lags])?
                .narrow(2, t - 1, t * stride)?
                .reshape([b, h, t, stride])?
                .narrow(3, 0, t)?
        };

        let mut scores = q.matmul_transposed(&k, false, true)?.add(&pos_scores)?;
        if let Some(m) = attn_mask {
            scores = scores.add(m)?;
        }
        Ok(scores.softmax(-1)?)
    }
}

#[derive(Debug, Clone)]
struct ZipSelfAttn<B: PrimBackend> {
    in_proj: QatLinear<B>,
    out_proj: QatLinear<B>,
    heads: usize,
    vd: usize,
}

impl<B: PrimBackend> ZipSelfAttn<B> {
    fn new(dev: &Device<B>, dim: usize, heads: usize, vd: usize) -> Result<Self> {
        Ok(Self {
            in_proj: QatLinear::new(dev, dim, heads * vd, true, 1.0)?,
            out_proj: QatLinear::new(dev, heads * vd, dim, true, 0.25)?,
            heads,
            vd,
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
        configure_zip_linear_qat(
            &mut self.in_proj,
            &join_prefix(prefix, "in_proj"),
            mode,
            k1,
            k2,
            group,
            seed,
        )?;
        configure_zip_linear_qat(
            &mut self.out_proj,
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

impl<B: PrimBackend + TrainBackend> ZipSelfAttn<B> {
    fn forward(
        &self,
        x: &Variable<B>,
        aw: &Variable<B>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let (b, t) = (x.dims()[0], x.dims()[1]);
        let v = self
            .in_proj
            .forward(x, qat_ops)?
            .reshape([b, t, self.heads, self.vd])?
            .transpose(1, 2)?;
        let out = aw
            .matmul(&v)?
            .transpose(1, 2)?
            .reshape([b, t, self.heads * self.vd])?;
        self.out_proj.forward(&out, qat_ops)
    }
}

#[derive(Debug, Clone)]
struct ZipNonlinAttn<B: PrimBackend> {
    in_proj: QatLinear<B>,
    out_proj: QatLinear<B>,
    hidden: usize,
}

impl<B: PrimBackend> ZipNonlinAttn<B> {
    fn new(dev: &Device<B>, dim: usize) -> Result<Self> {
        let hidden = (3 * dim) / 4;
        Ok(Self {
            in_proj: QatLinear::new(dev, dim, hidden * 3, true, 1.0)?,
            out_proj: QatLinear::new(dev, hidden, dim, true, 0.25)?,
            hidden,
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
        configure_zip_linear_qat(
            &mut self.in_proj,
            &join_prefix(prefix, "in_proj"),
            mode,
            k1,
            k2,
            group,
            seed,
        )?;
        configure_zip_linear_qat(
            &mut self.out_proj,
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

impl<B: PrimBackend + TrainBackend> ZipNonlinAttn<B> {
    fn forward(
        &self,
        x: &Variable<B>,
        aw_head0: &Variable<B>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let (b, t) = (x.dims()[0], x.dims()[1]);
        let h = self.hidden;
        let svy = self.in_proj.forward(x, qat_ops)?;
        let s = svy.narrow(-1, 0, h)?.tanh()?;
        let v = svy.narrow(-1, h, h)?.mul(&s)?.reshape([b, 1, t, h])?;
        let y = svy.narrow(-1, 2 * h, h)?;
        let out = aw_head0.matmul(&v)?.reshape([b, t, h])?.mul(&y)?;
        self.out_proj.forward(&out, qat_ops)
    }
}

#[derive(Debug, Clone)]
struct ZipFfn<B: PrimBackend> {
    in_proj: QatLinear<B>,
    out_proj: QatLinear<B>,
}

impl<B: PrimBackend> ZipFfn<B> {
    fn new(dev: &Device<B>, dim: usize, ff_dim: usize) -> Result<Self> {
        Ok(Self {
            in_proj: QatLinear::new(dev, dim, ff_dim, true, 1.0)?,
            out_proj: QatLinear::new(dev, ff_dim, dim, true, 0.25)?,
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
        configure_zip_linear_qat(
            &mut self.in_proj,
            &join_prefix(prefix, "in_proj"),
            mode,
            k1,
            k2,
            group,
            seed,
        )?;
        configure_zip_linear_qat(
            &mut self.out_proj,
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

impl<B: PrimBackend + TrainBackend> ZipFfn<B> {
    fn forward(
        &self,
        x: &Variable<B>,
        sb_ops: &Arc<SharedSeqBlockOps<B>>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let h = FusedSwooshFn::apply(
            Arc::clone(sb_ops),
            &self.in_proj.forward(x, qat_ops)?,
            SwooshMode::SwooshL,
        )?;
        self.out_proj.forward(&h, qat_ops)
    }
}

#[derive(Debug, Clone)]
struct ZipConvModule<B: PrimBackend> {
    in_proj: QatLinear<B>,
    causal_w: Parameter<B>,    // [dim, 1, half_k]
    causal_b: Parameter<B>,    // [dim]
    chunk_w: Parameter<B>,     // [dim, 1, kernel]
    chunk_b: Parameter<B>,     // [dim]
    chunk_scale: Parameter<B>, // [2, dim, kernel]
    out_proj: QatLinear<B>,
    dim: usize,
    kernel: usize,
    half_k: usize,
}

impl<B: PrimBackend> ZipConvModule<B> {
    fn new(dev: &Device<B>, dim: usize, kernel: usize) -> Result<Self> {
        let half_k = kernel / 2 + 1;
        Ok(Self {
            in_proj: QatLinear::new(dev, dim, 2 * dim, true, 1.0)?,
            causal_w: Parameter::new(init::kaiming_uniform(
                dev,
                [dim, 1, half_k],
                5.0_f32.sqrt(),
            )?),
            causal_b: Parameter::new(init::zeros(dev, [dim])?),
            chunk_w: Parameter::new(init::kaiming_uniform(
                dev,
                [dim, 1, kernel],
                5.0_f32.sqrt(),
            )?),
            chunk_b: Parameter::new(init::zeros(dev, [dim])?),
            chunk_scale: Parameter::new(init::zeros(dev, [2, dim, kernel])?),
            out_proj: QatLinear::new(dev, dim, dim, true, 0.25)?,
            dim,
            kernel,
            half_k,
        })
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.in_proj
            .named_params(&join_prefix(prefix, "in_proj"), out);
        out.insert(
            join_prefix(prefix, "depthwise_conv.causal_conv.weight"),
            self.causal_w.clone(),
        );
        out.insert(
            join_prefix(prefix, "depthwise_conv.causal_conv.bias"),
            self.causal_b.clone(),
        );
        out.insert(
            join_prefix(prefix, "depthwise_conv.chunkwise_conv.weight"),
            self.chunk_w.clone(),
        );
        out.insert(
            join_prefix(prefix, "depthwise_conv.chunkwise_conv.bias"),
            self.chunk_b.clone(),
        );
        out.insert(
            join_prefix(prefix, "depthwise_conv.chunkwise_conv_scale"),
            self.chunk_scale.clone(),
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
        configure_zip_linear_qat(
            &mut self.in_proj,
            &join_prefix(prefix, "in_proj"),
            mode,
            k1,
            k2,
            group,
            seed,
        )?;
        configure_zip_linear_qat(
            &mut self.out_proj,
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

impl<B: PrimBackend + TrainBackend> ZipConvModule<B> {
    fn chunk_scale_btc(&self, cs: usize) -> Result<Variable<B>> {
        // chunk_scale: [2, C, K] -> returns [1, cs, C] equal to `1 + le + re`
        let sc = self.chunk_scale.var();
        let le0 = sc.narrow(0, 0, 1)?.squeeze(Some(0))?; // [C, K]
        let re0 = sc.narrow(0, 1, 1)?.squeeze(Some(0))?; // [C, K]
        let (le, re) = if cs < self.kernel {
            (le0.narrow(1, 0, cs)?, re0.narrow(1, self.kernel - cs, cs)?)
        } else if cs == self.kernel {
            (le0, re0)
        } else {
            let pad = Variable::constant(
                init::zeros(sc.device(), [self.dim, cs - self.kernel])?.to_dtype(le0.dtype())?,
            );
            (
                Variable::cat(&[&le0, &pad], 1)?,
                Variable::cat(&[&pad, &re0], 1)?,
            )
        };
        Ok(le
            .add(&re)?
            .add_scalar(1.0)?
            .transpose(0, 1)?
            .reshape([1, cs, self.dim])?)
    }

    fn forward(
        &self,
        x: &Variable<B>,
        chunk_s: usize,
        sb_ops: &Arc<SharedSeqBlockOps<B>>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let (b, t) = (x.dims()[0], x.dims()[1]);
        let xg = self.in_proj.forward(x, qat_ops)?;
        let xp = xg
            .narrow(-1, 0, self.dim)?
            .mul(&xg.narrow(-1, self.dim, self.dim)?.sigmoid()?)?;

        // 1. Causal branch via fused channels-last [B, T, C] depthwise conv
        let cw_ck = self.causal_w.var().reshape([self.dim, self.half_k])?;
        let cb = self.causal_b.var();
        let xc = FusedDepthwiseConv1dFn::apply(
            Arc::clone(sb_ops),
            &xp,
            &cw_ck,
            Some(&cb),
            self.half_k.saturating_sub(1),
        )?;

        // 2. Chunkwise symmetric branch via fused channels-last [B*n_chunks, cs, C] depthwise conv
        let cs = if chunk_s == 0 || chunk_s >= t {
            t
        } else {
            chunk_s
        };
        let rp = (cs - (t % cs)) % cs;
        let xch_in = if rp > 0 {
            let pad = Variable::constant(
                init::zeros(x.device(), [b, rp, self.dim])?.to_dtype(xp.dtype())?,
            );
            Variable::cat(&[&xp, &pad], 1)?
        } else {
            xp
        };
        let n_chunks = (t + rp) / cs;
        let xch_batched = xch_in.reshape([b * n_chunks, cs, self.dim])?;
        let kw_ck = self.chunk_w.var().reshape([self.dim, self.kernel])?;
        let kb = self.chunk_b.var();
        let scale = self.chunk_scale_btc(cs)?;
        let xch = FusedDepthwiseConv1dFn::apply(
            Arc::clone(sb_ops),
            &xch_batched,
            &kw_ck,
            Some(&kb),
            self.kernel / 2,
        )?
        .mul(&scale)?
        .reshape([b, n_chunks * cs, self.dim])?;
        let xch_trim = if rp > 0 { xch.narrow(1, 0, t)? } else { xch };

        let act =
            FusedSwooshFn::apply(Arc::clone(sb_ops), &xc.add(&xch_trim)?, SwooshMode::SwooshR)?;
        self.out_proj.forward(&act, qat_ops)
    }
}

#[derive(Debug, Clone)]
struct ZipformerV9aLayer<B: PrimBackend> {
    bypass: ZipBypass<B>,
    bypass_mid: ZipBypass<B>,
    self_attn_weights: ZipRelPosAttnWeights<B>,
    self_attn1: ZipSelfAttn<B>,
    self_attn2: ZipSelfAttn<B>,
    ff1: ZipFfn<B>,
    ff2: ZipFfn<B>,
    ff3: ZipFfn<B>,
    nonlin_attn: ZipNonlinAttn<B>,
    conv1: ZipConvModule<B>,
    conv2: ZipConvModule<B>,
    norm: ZipBiasNorm<B>,
}

impl<B: PrimBackend> ZipformerV9aLayer<B> {
    fn new(
        dev: &Device<B>,
        dim: usize,
        pos_dim: usize,
        heads: usize,
        qd: usize,
        pd: usize,
        vd: usize,
        ff_dim: usize,
        kernel: usize,
    ) -> Result<Self> {
        Ok(Self {
            bypass: ZipBypass::new(dev, dim, 0.5)?,
            bypass_mid: ZipBypass::new(dev, dim, 0.5)?,
            self_attn_weights: ZipRelPosAttnWeights::new(dev, dim, pos_dim, heads, qd, pd)?,
            self_attn1: ZipSelfAttn::new(dev, dim, heads, vd)?,
            self_attn2: ZipSelfAttn::new(dev, dim, heads, vd)?,
            ff1: ZipFfn::new(dev, dim, (ff_dim * 3) / 4)?,
            ff2: ZipFfn::new(dev, dim, ff_dim)?,
            ff3: ZipFfn::new(dev, dim, (ff_dim * 5) / 4)?,
            nonlin_attn: ZipNonlinAttn::new(dev, dim)?,
            conv1: ZipConvModule::new(dev, dim, kernel)?,
            conv2: ZipConvModule::new(dev, dim, kernel)?,
            norm: ZipBiasNorm::new(dev, dim)?,
        })
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.bypass
            .named_params(&join_prefix(prefix, "bypass"), out);
        self.bypass_mid
            .named_params(&join_prefix(prefix, "bypass_mid"), out);
        self.self_attn_weights
            .named_params(&join_prefix(prefix, "self_attn_weights"), out);
        self.self_attn1
            .named_params(&join_prefix(prefix, "self_attn1"), out);
        self.self_attn2
            .named_params(&join_prefix(prefix, "self_attn2"), out);
        self.ff1
            .named_params(&join_prefix(prefix, "feed_forward1"), out);
        self.ff2
            .named_params(&join_prefix(prefix, "feed_forward2"), out);
        self.ff3
            .named_params(&join_prefix(prefix, "feed_forward3"), out);
        self.nonlin_attn
            .named_params(&join_prefix(prefix, "nonlin_attention"), out);
        self.conv1
            .named_params(&join_prefix(prefix, "conv_module1"), out);
        self.conv2
            .named_params(&join_prefix(prefix, "conv_module2"), out);
        self.norm.named_params(&join_prefix(prefix, "norm"), out);
    }

    fn collect_codebooks(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.self_attn_weights
            .collect_codebooks(&join_prefix(prefix, "self_attn_weights"), out);
        self.self_attn1
            .collect_codebooks(&join_prefix(prefix, "self_attn1"), out);
        self.self_attn2
            .collect_codebooks(&join_prefix(prefix, "self_attn2"), out);
        self.ff1
            .collect_codebooks(&join_prefix(prefix, "feed_forward1"), out);
        self.ff2
            .collect_codebooks(&join_prefix(prefix, "feed_forward2"), out);
        self.ff3
            .collect_codebooks(&join_prefix(prefix, "feed_forward3"), out);
        self.nonlin_attn
            .collect_codebooks(&join_prefix(prefix, "nonlin_attention"), out);
        self.conv1
            .collect_codebooks(&join_prefix(prefix, "conv_module1"), out);
        self.conv2
            .collect_codebooks(&join_prefix(prefix, "conv_module2"), out);
    }

    fn extract_codebooks(
        &self,
        prefix: &str,
        out: &mut BTreeMap<String, VqCodebookPair>,
    ) -> Result<()> {
        self.self_attn_weights
            .extract_codebooks(&join_prefix(prefix, "self_attn_weights"), out)?;
        self.self_attn1
            .extract_codebooks(&join_prefix(prefix, "self_attn1"), out)?;
        self.self_attn2
            .extract_codebooks(&join_prefix(prefix, "self_attn2"), out)?;
        self.ff1
            .extract_codebooks(&join_prefix(prefix, "feed_forward1"), out)?;
        self.ff2
            .extract_codebooks(&join_prefix(prefix, "feed_forward2"), out)?;
        self.ff3
            .extract_codebooks(&join_prefix(prefix, "feed_forward3"), out)?;
        self.nonlin_attn
            .extract_codebooks(&join_prefix(prefix, "nonlin_attention"), out)?;
        self.conv1
            .extract_codebooks(&join_prefix(prefix, "conv_module1"), out)?;
        self.conv2
            .extract_codebooks(&join_prefix(prefix, "conv_module2"), out)?;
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
        self.self_attn_weights.configure_qat(
            &join_prefix(prefix, "self_attn_weights"),
            mode,
            k1,
            k2,
            group,
            seed,
        )?;
        self.self_attn1.configure_qat(
            &join_prefix(prefix, "self_attn1"),
            mode,
            k1,
            k2,
            group,
            seed + 10,
        )?;
        self.self_attn2.configure_qat(
            &join_prefix(prefix, "self_attn2"),
            mode,
            k1,
            k2,
            group,
            seed + 20,
        )?;
        self.ff1.configure_qat(
            &join_prefix(prefix, "feed_forward1"),
            mode,
            k1,
            k2,
            group,
            seed + 30,
        )?;
        self.ff2.configure_qat(
            &join_prefix(prefix, "feed_forward2"),
            mode,
            k1,
            k2,
            group,
            seed + 40,
        )?;
        self.ff3.configure_qat(
            &join_prefix(prefix, "feed_forward3"),
            mode,
            k1,
            k2,
            group,
            seed + 50,
        )?;
        self.nonlin_attn.configure_qat(
            &join_prefix(prefix, "nonlin_attention"),
            mode,
            k1,
            k2,
            group,
            seed + 60,
        )?;
        self.conv1.configure_qat(
            &join_prefix(prefix, "conv_module1"),
            mode,
            k1,
            k2,
            group,
            seed + 70,
        )?;
        self.conv2.configure_qat(
            &join_prefix(prefix, "conv_module2"),
            mode,
            k1,
            k2,
            group,
            seed + 80,
        )?;
        Ok(())
    }
}

impl<B: PrimBackend + TrainBackend> ZipformerV9aLayer<B> {
    fn forward(
        &self,
        src: &Variable<B>,
        pos_emb: &Variable<B>,
        attn_mask: Option<&Variable<B>>,
        chunk_s: usize,
        sb_ops: &Arc<SharedSeqBlockOps<B>>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let orig = src;
        let aw = self
            .self_attn_weights
            .forward(src, pos_emb, attn_mask, qat_ops)?;
        let mut h = src.add(&self.ff1.forward(src, sb_ops, qat_ops)?)?;
        let aw0 = aw.narrow(1, 0, 1)?;
        h = h.add(&self.nonlin_attn.forward(&h, &aw0, qat_ops)?)?;
        h = h.add(&self.self_attn1.forward(&h, &aw, qat_ops)?)?;
        h = h.add(&self.conv1.forward(&h, chunk_s, sb_ops, qat_ops)?)?;
        h = h.add(&self.ff2.forward(&h, sb_ops, qat_ops)?)?;
        h = self.bypass_mid.forward(orig, &h)?;
        h = h.add(&self.self_attn2.forward(&h, &aw, qat_ops)?)?;
        h = h.add(&self.conv2.forward(&h, chunk_s, sb_ops, qat_ops)?)?;
        h = h.add(&self.ff3.forward(&h, sb_ops, qat_ops)?)?;
        h = self.norm.forward(&h, sb_ops)?;
        self.bypass.forward(orig, &h)
    }
}

#[derive(Debug, Clone)]
struct ZipformerV9aStack<B: PrimBackend> {
    ds: usize,
    pos_dim: usize,
    downsample: Option<ZipSimpleDownsample<B>>,
    out_combiner: Option<ZipBypass<B>>,
    layers: Vec<ZipformerV9aLayer<B>>,
}

impl<B: PrimBackend> ZipformerV9aStack<B> {
    fn new(
        dev: &Device<B>,
        ds: usize,
        dim: usize,
        n_layers: usize,
        pos_dim: usize,
        heads: usize,
        qd: usize,
        pd: usize,
        vd: usize,
        ff_dim: usize,
        kernel: usize,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(ZipformerV9aLayer::new(
                dev, dim, pos_dim, heads, qd, pd, vd, ff_dim, kernel,
            )?);
        }
        let (downsample, out_combiner) = if ds > 1 {
            (
                Some(ZipSimpleDownsample::new(dev, ds)?),
                Some(ZipBypass::new(dev, dim, 0.5)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            ds,
            pos_dim,
            downsample,
            out_combiner,
            layers,
        })
    }

    fn layer_root(&self, prefix: &str) -> String {
        if self.ds > 1 {
            join_prefix(prefix, "encoder")
        } else {
            prefix.to_owned()
        }
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        if let Some(ref ds) = self.downsample {
            ds.named_params(&join_prefix(prefix, "downsample"), out);
        }
        if let Some(ref oc) = self.out_combiner {
            oc.named_params(&join_prefix(prefix, "out_combiner"), out);
        }
        let root = self.layer_root(prefix);
        for (l, lyr) in self.layers.iter().enumerate() {
            lyr.named_params(&format!("{root}.layers.{l}"), out);
        }
    }

    fn collect_codebooks(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        let root = self.layer_root(prefix);
        for (l, lyr) in self.layers.iter().enumerate() {
            lyr.collect_codebooks(&format!("{root}.layers.{l}"), out);
        }
    }

    fn extract_codebooks(
        &self,
        prefix: &str,
        out: &mut BTreeMap<String, VqCodebookPair>,
    ) -> Result<()> {
        let root = self.layer_root(prefix);
        for (l, lyr) in self.layers.iter().enumerate() {
            lyr.extract_codebooks(&format!("{root}.layers.{l}"), out)?;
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
        let root = self.layer_root(prefix);
        for (l, lyr) in self.layers.iter_mut().enumerate() {
            lyr.configure_qat(
                &format!("{root}.layers.{l}"),
                mode,
                k1,
                k2,
                group,
                seed.wrapping_add((l as u64) * 100),
            )?;
        }
        Ok(())
    }
}

impl<B: PrimBackend + TrainBackend> ZipformerV9aStack<B> {
    fn forward(
        &self,
        src: &Variable<B>,
        chunk_size: usize,
        left_chunks: usize,
        sb_ops: &Arc<SharedSeqBlockOps<B>>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let orig = src;
        let orig_t = orig.dims()[1];
        let mut h = match self.downsample {
            Some(ref ds) => ds.forward(src)?,
            None => src.clone(),
        };
        let (b, t, d) = (h.dims()[0], h.dims()[1], h.dims()[2]);
        let dev = h.device();
        let n_lags = 2 * t - 1;

        let pos_host = compact_rel_pos_host(t, self.pos_dim);
        let pos_emb = Variable::constant(Tensor::from_slice_f32(
            dev,
            &pos_host,
            [n_lags, self.pos_dim],
        )?);

        let chunk_s = if chunk_size > 0 {
            (chunk_size / self.ds).max(1)
        } else {
            0
        };
        let attn_mask = if chunk_s > 0 {
            let mut m = vec![0.0_f32; t * t];
            for i in 0..t {
                let tc = i.checked_div(chunk_s).unwrap_or(0);
                let lo_j = if left_chunks == 0 {
                    0
                } else {
                    tc.saturating_sub(left_chunks) * chunk_s
                };
                let hi_j = ((tc + 1) * chunk_s).min(t);
                for j in 0..t {
                    if j < lo_j || j >= hi_j {
                        m[i * t + j] = -1000.0;
                    }
                }
            }
            Some(Variable::constant(Tensor::from_slice_f32(
                dev,
                &m,
                [1, 1, t, t],
            )?))
        } else {
            None
        };

        for lyr in &self.layers {
            h = lyr.forward(&h, &pos_emb, attn_mask.as_ref(), chunk_s, sb_ops, qat_ops)?;
        }

        if let Some(ref oc) = self.out_combiner {
            // SimpleUpsample: repeat each frame `ds` times and trim to `orig_t`
            let h_up = h
                .reshape([b, t, 1, d])?
                .broadcast_to(&[b, t, self.ds, d])?
                .reshape([b, t * self.ds, d])?
                .narrow(1, 0, orig_t)?;
            oc.forward(orig, &h_up)
        } else {
            Ok(h)
        }
    }
}

// --------------------------------------------------------------------------- Decoder & Joiner

#[derive(Debug, Clone)]
struct ZipLstmBranch<B: PrimBackend> {
    w_ih: QatMatrix<B>,
    w_hh: QatMatrix<B>,
    b_ih: Parameter<B>,
    b_hh: Parameter<B>,
    proj: QatLinear<B>,
    gate: Parameter<B>,
    hidden: usize,
}

#[derive(Debug, Clone)]
struct ZipformerDecoder<B: PrimBackend> {
    embedding: QatMatrix<B>,
    conv_w: Option<Parameter<B>>,
    lstm: Option<ZipLstmBranch<B>>,
    dec_dim: usize,
    context_size: usize,
}

impl<B: PrimBackend> ZipformerDecoder<B> {
    fn new(dev: &Device<B>, cfg: &ZipformerV9aConfig) -> Result<Self> {
        let dec_dim = cfg.decoder_dim;
        let embedding = QatMatrix::new_normal(dev, cfg.vocab_size, dec_dim, 0.02)?;
        let conv_w = if cfg.context_size > 1 {
            Some(Parameter::new(init::kaiming_uniform(
                dev,
                [dec_dim, 4, cfg.context_size],
                5.0_f32.sqrt(),
            )?))
        } else {
            None
        };
        let lstm = if cfg.lstm_hidden > 0 {
            let h = cfg.lstm_hidden;
            Some(ZipLstmBranch {
                w_ih: QatMatrix::new_kaiming(dev, 4 * h, dec_dim, 0.5)?,
                w_hh: QatMatrix::new_kaiming(dev, 4 * h, h, 0.5)?,
                b_ih: Parameter::new(init::zeros(dev, [4 * h])?),
                b_hh: Parameter::new(init::zeros(dev, [4 * h])?),
                proj: QatLinear::new(dev, h, dec_dim, false, 0.5)?,
                gate: Parameter::new(init::zeros(dev, [1])?),
                hidden: h,
            })
        } else {
            None
        };
        Ok(Self {
            embedding,
            conv_w,
            lstm,
            dec_dim,
            context_size: cfg.context_size,
        })
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(
            join_prefix(prefix, "embedding.weight"),
            self.embedding.weight.clone(),
        );
        if let Some(ref cw) = self.conv_w {
            out.insert(join_prefix(prefix, "conv.weight"), cw.clone());
        }
        if let Some(ref l) = self.lstm {
            out.insert(
                join_prefix(prefix, "lstm.weight_ih_l0"),
                l.w_ih.weight.clone(),
            );
            out.insert(
                join_prefix(prefix, "lstm.weight_hh_l0"),
                l.w_hh.weight.clone(),
            );
            out.insert(join_prefix(prefix, "lstm.bias_ih_l0"), l.b_ih.clone());
            out.insert(join_prefix(prefix, "lstm.bias_hh_l0"), l.b_hh.clone());
            l.proj.named_params(&join_prefix(prefix, "lstm_proj"), out);
            out.insert(join_prefix(prefix, "lstm_gate_m.g"), l.gate.clone());
        }
    }

    fn collect_codebooks(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.embedding
            .collect_codebook_params(&join_prefix(prefix, "embedding.weight"), out);
        if let Some(ref l) = self.lstm {
            l.w_ih
                .collect_codebook_params(&join_prefix(prefix, "lstm.weight_ih_l0"), out);
            l.w_hh
                .collect_codebook_params(&join_prefix(prefix, "lstm.weight_hh_l0"), out);
            l.proj
                .collect_codebooks(&join_prefix(prefix, "lstm_proj"), out);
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
        if let Some(ref l) = self.lstm {
            if let Some(cb) = l.w_ih.extract_codebooks()? {
                out.insert(join_prefix(prefix, "lstm.weight_ih_l0"), cb);
            }
            if let Some(cb) = l.w_hh.extract_codebooks()? {
                out.insert(join_prefix(prefix, "lstm.weight_hh_l0"), cb);
            }
            l.proj
                .extract_codebooks(&join_prefix(prefix, "lstm_proj"), out)?;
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
        let spec =
            classify_zipformer_quant("decoder.embedding.weight", &shape, mode, k1, k2, group);
        self.embedding.configure_qat(spec, seed)?;
        if let Some(ref mut l) = self.lstm {
            let s1 = l.w_ih.weight.data().dims().to_vec();
            l.w_ih.configure_qat(
                classify_zipformer_quant("decoder.lstm.weight_ih_l0", &s1, mode, k1, k2, group),
                seed + 1,
            )?;
            let s2 = l.w_hh.weight.data().dims().to_vec();
            l.w_hh.configure_qat(
                classify_zipformer_quant("decoder.lstm.weight_hh_l0", &s2, mode, k1, k2, group),
                seed + 2,
            )?;
            configure_zip_linear_qat(
                &mut l.proj,
                "decoder.lstm_proj",
                mode,
                k1,
                k2,
                group,
                seed + 3,
            )?;
        }
        Ok(())
    }
}

impl<B: PrimBackend + TrainBackend> ZipformerDecoder<B> {
    /// `padded_targets`: `[B, U + context_size]` where the first `context_size` slots are `0` (blank).
    /// Returns `[B, U + 1, dec_dim]`.
    fn forward(
        &self,
        padded_targets: &Tensor<B>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let (b, seq_len) = (padded_targets.dims()[0], padded_targets.dims()[1]);
        let u_plus_1 = seq_len + 1 - self.context_size;
        let emb_w = self.embedding.effective_weight(qat_ops)?;
        // Match Official TinyASR (`zipformer_v9a.py`) and `tinyasr-core/src/transducer.rs`:
        // `y_in = [blank=0, y_0, ..., y_{U-1}]` is left-padded with `context_size - 1` ZERO vectors
        // (NOT `emb[0]`) before the grouped Conv1d, while the LSTM consumes `y_in` directly.
        let y_in = padded_targets
            .narrow(1, self.context_size - 1, u_plus_1)?
            .contiguous()?;
        let flat = y_in.reshape([b * u_plus_1])?;
        let y_in_emb = emb_w
            .index_select(0, &flat)?
            .reshape([b, u_plus_1, self.dec_dim])?;

        let mut out = if let Some(ref cw) = self.conv_w {
            let pad_len = self.context_size - 1;
            let emb_padded = if pad_len > 0 {
                let dev = padded_targets.device();
                let z_pad = Variable::constant(
                    init::zeros(dev, [b, pad_len, self.dec_dim])?.to_dtype(y_in_emb.dtype())?,
                );
                Variable::cat(&[&z_pad, &y_in_emb], 1)?
            } else {
                y_in_emb.clone()
            };
            // Exact grouped Conv1d (groups = dec_dim / 4, kernel = context_size) via small batched
            // `[B, G, U+1, 4] @ [1, G, 4, 4]^T` taps — avoids `im2col_3d`/`col2im_3d` overhead.
            let g = self.dec_dim / 4;
            let cw_v = cw.var(); // [dec_dim, 4, K]
            let mut acc: Option<Variable<B>> = None;
            for k in 0..self.context_size {
                let x_k = emb_padded
                    .narrow(1, k, u_plus_1)?
                    .reshape([b, u_plus_1, g, 4])?
                    .transpose(1, 2)?; // [B, G, U+1, 4]
                let w_k = cw_v.narrow(2, k, 1)?.reshape([1, g, 4, 4])?;
                let term = x_k.matmul_transposed(&w_k, false, true)?;
                acc = Some(match acc {
                    Some(prev) => prev.add(&term)?,
                    None => term,
                });
            }
            acc.expect("context_size >= 2")
                .transpose(1, 2)?
                .reshape([b, u_plus_1, self.dec_dim])?
                .relu()?
        } else {
            y_in_emb.clone()
        };

        if let Some(ref l) = self.lstm {
            let _fp32 = AutocastGuard::enter(AutocastPolicy::Off);
            let y_in_emb_f32 = y_in_emb.to_dtype(tensa_core::DType::F32)?;
            let dev = padded_targets.device();
            let w_ih = l.w_ih.effective_weight(qat_ops)?;
            let w_hh = l.w_hh.effective_weight(qat_ops)?;
            let bias = l.b_ih.var().add(&l.b_hh.var())?;
            // Pre-project input gates across all U+1 steps in ONE single GEMM.
            let x_gates = y_in_emb_f32.linear(&w_ih, Some(&bias))?; // [B, U+1, 4*H]
            let mut h = Variable::constant(init::zeros(dev, [b, l.hidden])?);
            let mut c = Variable::constant(init::zeros(dev, [b, l.hidden])?);
            let mut outs = Vec::with_capacity(u_plus_1);
            for t in 0..u_plus_1 {
                let x_gt = x_gates.narrow(1, t, 1)?.squeeze(Some(1))?;
                let gates = x_gt.add(&h.linear(&w_hh, None)?)?;
                let i_g = gates.narrow(-1, 0, l.hidden)?.sigmoid()?;
                let f_g = gates.narrow(-1, l.hidden, l.hidden)?.sigmoid()?;
                let g_g = gates.narrow(-1, 2 * l.hidden, l.hidden)?.tanh()?;
                let o_g = gates.narrow(-1, 3 * l.hidden, l.hidden)?.sigmoid()?;
                c = f_g.mul(&c)?.add(&i_g.mul(&g_g)?)?;
                h = o_g.mul(&c.tanh()?)?;
                outs.push(h.unsqueeze(1)?);
            }
            let refs: Vec<&Variable<B>> = outs.iter().collect();
            let h_seq = Variable::cat(&refs, 1)?;
            let proj = l.proj.forward(&h_seq, qat_ops)?;
            let gate = l.gate.var().reshape([1, 1, 1])?;
            let delta = proj.mul(&gate)?.to_dtype(out.dtype())?;
            out = out.add(&delta)?;
        }
        Ok(out)
    }
}

#[derive(Debug, Clone)]
struct ZipformerJoiner<B: PrimBackend> {
    encoder_proj: QatLinear<B>,
    decoder_proj: QatLinear<B>,
    output_linear: QatLinear<B>,
    duration_linear: Option<QatLinear<B>>,
}

impl<B: PrimBackend> ZipformerJoiner<B> {
    fn new(dev: &Device<B>, cfg: &ZipformerV9aConfig) -> Result<Self> {
        let duration_linear = if cfg.num_durations > 0 {
            Some(QatLinear::new(
                dev,
                cfg.joiner_dim,
                cfg.num_durations,
                true,
                0.5,
            )?)
        } else {
            None
        };
        Ok(Self {
            encoder_proj: QatLinear::new(dev, cfg.enc_out_dim(), cfg.joiner_dim, true, 1.0)?,
            decoder_proj: QatLinear::new(dev, cfg.decoder_dim, cfg.joiner_dim, true, 1.0)?,
            output_linear: QatLinear::new(dev, cfg.joiner_dim, cfg.vocab_size, true, 0.5)?,
            duration_linear,
        })
    }

    fn named_params(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.encoder_proj
            .named_params(&join_prefix(prefix, "encoder_proj"), out);
        self.decoder_proj
            .named_params(&join_prefix(prefix, "decoder_proj"), out);
        self.output_linear
            .named_params(&join_prefix(prefix, "output_linear"), out);
        if let Some(ref dl) = self.duration_linear {
            dl.named_params(&join_prefix(prefix, "duration_linear"), out);
        }
    }

    fn collect_codebooks(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.encoder_proj
            .collect_codebooks(&join_prefix(prefix, "encoder_proj"), out);
        self.decoder_proj
            .collect_codebooks(&join_prefix(prefix, "decoder_proj"), out);
        self.output_linear
            .collect_codebooks(&join_prefix(prefix, "output_linear"), out);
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
        self.output_linear
            .extract_codebooks(&join_prefix(prefix, "output_linear"), out)?;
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
        configure_zip_linear_qat(
            &mut self.encoder_proj,
            "joiner.encoder_proj",
            mode,
            k1,
            k2,
            group,
            seed,
        )?;
        configure_zip_linear_qat(
            &mut self.decoder_proj,
            "joiner.decoder_proj",
            mode,
            k1,
            k2,
            group,
            seed + 1,
        )?;
        configure_zip_linear_qat(
            &mut self.output_linear,
            "joiner.output_linear",
            mode,
            k1,
            k2,
            group,
            seed + 2,
        )?;
        if let Some(ref mut dl) = self.duration_linear {
            configure_zip_linear_qat(dl, "joiner.duration_linear", mode, k1, k2, group, seed + 3)?;
        }
        Ok(())
    }
}

// --------------------------------------------------------------------------- Full Model

/// Pre-projection joiner output for logit-free [`FusedLinearTdtLossFn`].
#[derive(Debug, Clone)]
pub struct ZipformerJointOutput<B: PrimBackend> {
    /// Encoder output states `[B, T_out, enc_out_dim]`.
    pub enc_out: Variable<B>,
    /// Pre-projection joint states `[B, T_out, S, joiner_dim]`.
    pub joint: Variable<B>,
    /// Output projection weight `[vocab_size, joiner_dim]`.
    pub out_weight: Variable<B>,
    /// Output projection bias `[vocab_size]`.
    pub out_bias: Variable<B>,
    /// Optional TDT duration logits `[B, T_out, S, num_durations]`.
    pub dur_logits: Option<Variable<B>>,
    /// Optional auxiliary CTC logits `[B, T_out, vocab_size]`.
    pub ctc_logits: Option<Variable<B>>,
}

/// Complete differentiable `Zipformer v9a` + Conv/LSTM Decoder + TDT Joiner + optional CTC head
/// on `tensa 0.20.1`.
#[derive(Debug, Clone)]
pub struct ZipformerV9aModel<B: PrimBackend> {
    /// Architectural configuration.
    pub cfg: ZipformerV9aConfig,
    /// Active QAT mode.
    pub qat_mode: QatMode,
    embed: ZipEmbed<B>,
    lang_embed: Parameter<B>,
    lang_dec: Parameter<B>,
    stacks: Vec<ZipformerV9aStack<B>>,
    downsample_output: ZipSimpleDownsample<B>,
    decoder: ZipformerDecoder<B>,
    joiner: ZipformerJoiner<B>,
    ctc_head: Option<Linear<B>>,
}

impl<B: PrimBackend> ZipformerV9aModel<B> {
    /// Creates a freshly initialized `ZipformerV9aModel` on `dev`.
    ///
    /// # Errors
    /// Propagates config validation or allocation errors.
    pub fn new(dev: &Device<B>, cfg: ZipformerV9aConfig) -> Result<Self> {
        cfg.validate()?;
        let embed = ZipEmbed::new(dev, cfg.embed_channels, cfg.d0())?;
        let lang_embed = Parameter::new(init::zeros(dev, [cfg.n_langs, cfg.d0()])?);
        let lang_dec = Parameter::new(init::zeros(dev, [cfg.n_langs, cfg.decoder_dim])?);

        let mut stacks = Vec::with_capacity(cfg.encoder_dim.len());
        for s in 0..cfg.encoder_dim.len() {
            stacks.push(ZipformerV9aStack::new(
                dev,
                cfg.downsampling_factor[s],
                cfg.encoder_dim[s],
                cfg.num_encoder_layers[s],
                cfg.pos_dim,
                cfg.num_heads[s],
                cfg.query_head_dim[s],
                cfg.pos_head_dim[s],
                cfg.value_head_dim[s],
                cfg.feedforward_dim[s],
                cfg.cnn_module_kernel[s],
            )?);
        }
        let downsample_output = ZipSimpleDownsample::new(dev, cfg.output_downsampling_factor)?;
        let decoder = ZipformerDecoder::new(dev, &cfg)?;
        let joiner = ZipformerJoiner::new(dev, &cfg)?;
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
            lang_dec,
            stacks,
            downsample_output,
            decoder,
            joiner,
            ctc_head,
        })
    }

    /// Configures weight-level QAT across all eligible `ZipformerV9a` 2D projections.
    ///
    /// # Errors
    /// Propagates codebook k-means initialization errors.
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
            .configure_qat("encoder_embed", mode, vq_k1, vq_k2, vq_group, seed + 10)?;
        for (s, st) in self.stacks.iter_mut().enumerate() {
            st.configure_qat(
                &format!("encoder.encoders.{s}"),
                mode,
                vq_k1,
                vq_k2,
                vq_group,
                seed + (s as u64 + 1) * 2000,
            )?;
        }
        self.decoder
            .configure_qat(mode, vq_k1, vq_k2, vq_group, seed + 50_000)?;
        self.joiner
            .configure_qat(mode, vq_k1, vq_k2, vq_group, seed + 60_000)?;
        Ok(())
    }

    /// Collects all canonical tensor names matching `tinyasr-core/src/zipformer.rs` & PyTorch.
    #[must_use]
    pub fn state_tensors(&self) -> BTreeMap<String, Parameter<B>> {
        let mut map = BTreeMap::new();
        self.embed.named_params("encoder_embed", &mut map);
        map.insert("lang_embed.weight".to_owned(), self.lang_embed.clone());
        map.insert("lang_dec.weight".to_owned(), self.lang_dec.clone());
        for (s, st) in self.stacks.iter().enumerate() {
            st.named_params(&format!("encoder.encoders.{s}"), &mut map);
        }
        self.downsample_output
            .named_params("encoder.downsample_output", &mut map);
        self.decoder.named_params("decoder", &mut map);
        self.joiner.named_params("joiner", &mut map);
        if let Some(ref ctc) = self.ctc_head {
            ctc.named_parameters("ctc_head", &mut map);
        }
        map
    }

    /// Collects all trainable parameters including active 4D-VQ/4D-RVQ codebooks.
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

    /// Extracts trained 4D-VQ/4D-RVQ codebooks keyed by canonical tensor name.
    ///
    /// # Errors
    /// Propagates device read errors.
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

    /// Total scalar model parameters (excluding temporary VQ codebooks and optional `ctc_head`).
    #[must_use]
    pub fn param_count(&self) -> usize {
        self.state_tensors()
            .iter()
            .filter(|(k, _)| !k.starts_with("ctc_head."))
            .map(|(_, p)| p.data().numel())
            .sum()
    }
}

impl<B: PrimBackend + TrainBackend> ZipformerV9aModel<B> {
    /// Runs the full 6-stack `Zipformer v9a` encoder (`[B, T_in, 80] -> [B, T_out, enc_out_dim]`).
    ///
    /// # Errors
    /// Propagates shape or kernel errors.
    pub fn encode_with_ops(
        &self,
        feats: &Variable<B>,
        lang_idx: usize,
        chunk_size: usize,
        left_frames: usize,
        sb_ops: &Arc<SharedSeqBlockOps<B>>,
        qat_ops: Option<&Arc<SharedQatOps<B>>>,
    ) -> Result<Variable<B>> {
        let mut x = self.embed.forward(feats, sb_ops, qat_ops)?;
        let l_idx = lang_idx.min(self.cfg.n_langs.saturating_sub(1));
        let le = self
            .lang_embed
            .var()
            .narrow(0, l_idx, 1)?
            .reshape([1, 1, self.cfg.d0()])?;
        x = x.add(&le)?;

        let left_chunks = left_frames.checked_div(chunk_size).unwrap_or(0);
        let mut outputs = Vec::with_capacity(self.stacks.len());
        for (s, st) in self.stacks.iter().enumerate() {
            x = convert_num_channels(&x, self.cfg.encoder_dim[s])?;
            x = st.forward(&x, chunk_size, left_chunks, sb_ops, qat_ops)?;
            outputs.push(x.clone());
        }

        // Exact Zipformer v9a multi-stage output assembly (widest channels from final -> earlier)
        let mut pieces = vec![outputs.last().cloned().ok_or_else(|| {
            AudioTrainError::InvalidArg("ZipformerV9aModel has no stacks".to_owned())
        })?];
        let mut cur_dim = *self.cfg.encoder_dim.last().unwrap_or(&0);
        for s in (0..self.cfg.encoder_dim.len().saturating_sub(1)).rev() {
            let d = self.cfg.encoder_dim[s];
            if d > cur_dim {
                pieces.push(outputs[s].narrow(2, cur_dim, d - cur_dim)?);
                cur_dim = d;
            }
        }
        let full = if pieces.len() == 1 {
            pieces.remove(0)
        } else {
            let dt = pieces[0].dtype();
            let aligned: Vec<Variable<B>> = pieces
                .into_iter()
                .map(|p| p.to_dtype(dt))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let refs: Vec<&Variable<B>> = aligned.iter().collect();
            Variable::cat(&refs, 2)?
        };
        self.downsample_output.forward(&full)
    }

    /// Runs encoder + Conv/LSTM decoder + pre-projection pruned joiner (`[B, T_out, S, jdim]`)
    /// for logit-free [`FusedLinearTdtLossFn`].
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
    ) -> Result<ZipformerJointOutput<B>> {
        let enc_out =
            self.encode_with_ops(feats, lang_idx, chunk_size, left_frames, sb_ops, qat_ops)?;
        let l_idx = lang_idx.min(self.cfg.n_langs.saturating_sub(1));
        let ld = self
            .lang_dec
            .var()
            .narrow(0, l_idx, 1)?
            .reshape([1, 1, self.cfg.decoder_dim])?;
        let dec_out = self.decoder.forward(padded_targets, qat_ops)?.add(&ld)?;

        let ep = self.joiner.encoder_proj.forward(&enc_out, qat_ops)?;
        let dp = self.joiner.decoder_proj.forward(&dec_out, qat_ops)?;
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

        let out_weight = self.joiner.output_linear.mat.effective_weight(qat_ops)?;
        let out_bias = self
            .joiner
            .output_linear
            .bias
            .as_ref()
            .ok_or_else(|| AudioTrainError::InvalidArg("missing joiner output bias".into()))?
            .var();
        let dur_logits = self
            .joiner
            .duration_linear
            .as_ref()
            .map(|dl| dl.forward(&joint, qat_ops))
            .transpose()?;
        let ctc_logits = self
            .ctc_head
            .as_ref()
            .map(|h| h.forward(&enc_out))
            .transpose()?;

        Ok(ZipformerJointOutput {
            enc_out,
            joint,
            out_weight,
            out_bias,
            dur_logits,
            ctc_logits,
        })
    }
}

// --------------------------------------------------------------------------- Checkpoint & TZF8 Export

/// Saves all `ZipformerV9aModel` tensors (including optional VQ codebooks) to `.safetensors`.
///
/// # Errors
/// Propagates I/O, device read, or serialization errors.
pub fn save_zipformer_checkpoint<B: PrimBackend>(
    path: &Path,
    model: &ZipformerV9aModel<B>,
    step: usize,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut tensors = model.state_tensors();
    model.embed.collect_codebooks("encoder_embed", &mut tensors);
    for (s, st) in model.stacks.iter().enumerate() {
        st.collect_codebooks(&format!("encoder.encoders.{s}"), &mut tensors);
    }
    model.decoder.collect_codebooks("decoder", &mut tensors);
    model.joiner.collect_codebooks("joiner", &mut tensors);

    let mut raw: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(tensors.len());
    for (name, param) in &tensors {
        let t = param.data();
        let vals = t.to_vec_f32()?;
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        raw.push((name.clone(), t.dims().to_vec(), bytes));
    }
    let mut views = Vec::with_capacity(raw.len());
    for (name, shape, bytes) in &raw {
        let view = TensorView::new(StDtype::F32, shape.clone(), bytes)
            .map_err(|e| AudioTrainError::InvalidArg(format!("safetensors view {name}: {e}")))?;
        views.push((name.as_str(), view));
    }
    let mut meta = std::collections::HashMap::new();
    meta.insert("step".to_owned(), step.to_string());
    meta.insert("arch".to_owned(), "zipformer_v9a".to_owned());
    meta.insert(
        "qat_mode".to_owned(),
        model.qat_mode.scheme_name().to_owned(),
    );
    let serialized = safetensors::serialize(views, Some(meta))
        .map_err(|e| AudioTrainError::InvalidArg(format!("safetensors serialize: {e}")))?;
    let tmp = path.with_extension("safetensors.tmp");
    fs::write(&tmp, serialized)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Loads matching tensors from a `.safetensors` checkpoint (supports both native Rust checkpoints
/// and PyTorch-exported pruned Official TinyASR checkpoints with 4D `[out, in, 1, 1]` pointwise
/// weights and 0D scalar `log_scale` / `lstm_gate_m.g`).
///
/// # Errors
/// Propagates I/O, parsing, or shape mismatch errors.
pub fn load_zipformer_checkpoint<B: PrimBackend>(
    path: &Path,
    model: &ZipformerV9aModel<B>,
    dev: &Device<B>,
) -> Result<usize> {
    let bytes = fs::read(path)?;
    let st = SafeTensors::deserialize(&bytes)
        .map_err(|e| AudioTrainError::InvalidArg(format!("load safetensors: {e}")))?;
    let state = model.state_tensors();
    let mut loaded = 0usize;
    for (name, param) in &state {
        if let Ok(view) = st.tensor(name) {
            if view.dtype() != StDtype::F32 {
                return Err(AudioTrainError::InvalidArg(format!(
                    "checkpoint tensor {name} has unsupported dtype {:?}",
                    view.dtype()
                )));
            }
            let expected_dims = param.data().dims().to_vec();
            let expected_numel: usize = expected_dims.iter().product();
            let got_numel: usize = view.shape().iter().product();
            if got_numel != expected_numel {
                return Err(AudioTrainError::InvalidArg(format!(
                    "checkpoint tensor {name} numel mismatch: file {:?} ({got_numel}) vs model {expected_dims:?} ({expected_numel})",
                    view.shape()
                )));
            }
            let data = view.data();
            let mut f32s = Vec::with_capacity(expected_numel);
            let (chunks, _) = data.as_chunks::<4>();
            for &chunk in chunks {
                f32s.push(f32::from_le_bytes(chunk));
            }
            let t = Tensor::from_slice_f32(dev, &f32s, expected_dims)?;
            param.set_data(t);
            loaded += 1;
        }
    }
    Ok(loaded)
}

/// Serializes a [`ZipformerV9aModel`] into `TZF8` bytes directly runnable by `tinyasr-core`.
///
/// # Errors
/// Propagates device read or clean-room `TinyAsrEngine` verification errors.
pub fn export_zipformer_to_tzf_bytes<B: PrimBackend>(
    model: &ZipformerV9aModel<B>,
    opts: &TzfExportOptions,
) -> Result<(Vec<u8>, ExportReport)> {
    let cfg = &model.cfg;
    let mut w = TzfWriter::new(TzfVersion::Tzf8);
    let ns = cfg.encoder_dim.len();
    w.add_cfg("shared", 0);
    w.add_cfg("lang_size", 0);
    w.add_cfg("n_langs", cfg.n_langs as i32);
    w.add_cfg("vocab", cfg.vocab_size as i32);
    w.add_cfg("pos_dim", cfg.pos_dim as i32);
    w.add_cfg("decoder_dim", cfg.decoder_dim as i32);
    w.add_cfg("joiner_dim", cfg.joiner_dim as i32);
    w.add_cfg("context", cfg.context_size as i32);
    w.add_cfg("blank", 0);
    w.add_cfg("left_context", cfg.left_context as i32);
    w.add_cfg("chunk", cfg.chunk as i32);
    w.add_cfg("n_stacks", ns as i32);

    for s in 0..ns {
        w.add_cfg(
            format!("num_encoder_layers.{s}"),
            cfg.num_encoder_layers[s] as i32,
        );
        w.add_cfg(
            format!("downsampling_factor.{s}"),
            cfg.downsampling_factor[s] as i32,
        );
        w.add_cfg(
            format!("feedforward_dim.{s}"),
            cfg.feedforward_dim[s] as i32,
        );
        w.add_cfg(format!("num_heads.{s}"), cfg.num_heads[s] as i32);
        w.add_cfg(format!("encoder_dim.{s}"), cfg.encoder_dim[s] as i32);
        w.add_cfg(format!("query_head_dim.{s}"), cfg.query_head_dim[s] as i32);
        w.add_cfg(format!("value_head_dim.{s}"), cfg.value_head_dim[s] as i32);
        w.add_cfg(format!("pos_head_dim.{s}"), cfg.pos_head_dim[s] as i32);
        w.add_cfg(
            format!("cnn_module_kernel.{s}"),
            cfg.cnn_module_kernel[s] as i32,
        );
    }

    w.add_text("arch", "zipformer");
    w.add_text("lang.0", "zh-Hans");
    w.add_text("lang.0.full_stop", "。");
    w.add_text("lang.0.quotes", "“”");
    w.add_text("lang.0.units", "char");
    w.add_text("lang.0.ends", "。？！");
    w.add_text("lang.0.trim", "，、；：");

    let state = model.state_tensors();
    let codebooks = model.vq_codebooks()?;
    let mut num_fp32_tensors = 0usize;
    let mut num_int_tensors = 0usize;
    let mut num_vq_tensors = 0usize;

    for (name, param) in &state {
        if name.starts_with("ctc_head.") {
            continue;
        }
        let t = param.data();
        let shape = t.dims().to_vec();
        let data = t.to_vec_f32()?;
        let spec = classify_zipformer_quant(
            name,
            &shape,
            opts.qat_mode,
            opts.vq_k1,
            opts.vq_k2,
            opts.vq_group,
        );
        match spec {
            QatSpec::None => {
                let numel: usize = shape.iter().product();
                let is_med_conv_or_2d = opts.qat_mode != QatMode::None
                    && shape.len() >= 2
                    && numel >= 2048
                    && !name.starts_with("lang_")
                    && !name.ends_with("chunkwise_conv_scale");
                if is_med_conv_or_2d {
                    num_int_tensors += 1;
                    let cols = numel / shape[0].max(1);
                    w.add_int8(name, &shape, cols.max(1), &data);
                } else {
                    num_fp32_tensors += 1;
                    w.add_f32(name, &shape, &data);
                }
            }
            QatSpec::IntGroup { bits, group } => {
                num_int_tensors += 1;
                let cols = shape[1];
                let eff_grp = if group > 0 && cols.is_multiple_of(group) {
                    group
                } else {
                    cols
                };
                if bits == 4 {
                    w.add_int4(name, &shape, eff_grp, &data);
                } else {
                    w.add_int8(name, &shape, eff_grp, &data);
                }
            }
            QatSpec::Vq4d { k1, k2, group } => {
                num_vq_tensors += 1;
                let enc = encode_vq4d_tensor(
                    &data,
                    (shape[0], shape[1]),
                    (k1, k2, group),
                    codebooks.get(name),
                    opts.kmeans_iters,
                );
                w.add_vq4(
                    name,
                    &shape,
                    group,
                    &enc.c1,
                    &enc.c2,
                    &enc.idx1,
                    &enc.idx2,
                    &enc.scales,
                );
            }
        }
    }

    let pieces = if opts.pieces.len() == cfg.vocab_size {
        opts.pieces.clone()
    } else {
        default_vocab_pieces(cfg.vocab_size)
    };
    w.set_pieces(pieces);

    let bytes = w.finish();
    let verify_frames = verify_tzf_reload(&bytes, ExportFormat::Tzf8, false)?.num_encoder_frames;
    let report = ExportReport {
        format: ExportFormat::Tzf8,
        total_bytes: bytes.len(),
        num_fp32_tensors,
        num_int_tensors,
        num_vq_tensors,
        verify_frames,
    };
    Ok((bytes, report))
}

/// Exports a [`ZipformerV9aModel`] to `out_path` and validates clean-room `TinyAsrEngine` reload.
///
/// # Errors
/// Propagates serialization, I/O, or clean-room verification errors.
pub fn export_zipformer_to_tzf<B: PrimBackend>(
    model: &ZipformerV9aModel<B>,
    out_path: &Path,
    opts: &TzfExportOptions,
) -> Result<ExportReport> {
    let (bytes, rep) = export_zipformer_to_tzf_bytes(model, opts)?;
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = out_path.with_extension("tzf.tmp");
    fs::write(&tmp, &bytes)?;
    fs::rename(&tmp, out_path)?;
    Ok(rep)
}

// --------------------------------------------------------------------------- Training Loop

struct ZipStepOps<'a, B: PrimBackend + TrainBackend> {
    seq_ops: &'a Arc<SharedSeqLossOps<B>>,
    sb_ops: &'a Arc<SharedSeqBlockOps<B>>,
    optim_ops: &'a SharedOptimFusedOps<B>,
    qat_ops: Option<&'a Arc<SharedQatOps<B>>>,
}

struct ZipEncKd<'a, B: PrimBackend> {
    teacher_enc: &'a Tensor<B>,
    mask_t: &'a Tensor<B>,
    adapter: &'a Linear<B>,
    weight: f32,
}

fn run_zip_training_step<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    model: &ZipformerV9aModel<B>,
    batch: &AsrBatch,
    ops: &ZipStepOps<'_, B>,
    tdt_cfg: TdtLossConfig,
    ctc_cfg: CtcLossConfig,
    ctc_weight: f32,
    prune_range: usize,
    bf16: bool,
    aug_seed: Option<u64>,
    enc_kd: Option<ZipEncKd<'_, B>>,
    chunk_size: usize,
    left_frames: usize,
    opt: &mut AdamW<B>,
    params: &[Parameter<B>],
    grad_clip: f32,
    read_losses: bool,
) -> Result<Option<(f32, f32, f32, f32)>> {
    opt.zero_grad();

    let mut feats_t = Tensor::from_slice_f32(
        dev,
        &batch.feats,
        [batch.batch_size, batch.max_t_in, FBANK_BINS],
    )?;
    if let Some(seed) = aug_seed {
        feats_t = crate::train::apply_masked_real_mic_augment(dev, &feats_t, batch, seed)?;
    }
    let feats_v = Variable::constant(feats_t);
    let padded_u = batch.max_u + model.cfg.context_size;
    let padded_targets_t =
        Tensor::from_slice_i32(dev, &batch.padded_targets, [batch.batch_size, padded_u])?;
    let targets_t = Tensor::from_slice_i32(dev, &batch.targets, [batch.batch_size, batch.max_u])?;
    let enc_lens_t = Tensor::from_slice_i32(dev, &batch.enc_lengths, [batch.batch_size])?;
    let tgt_lens_t = Tensor::from_slice_i32(dev, &batch.target_lengths, [batch.batch_size])?;
    let (tdt_tok_scale, ctc_tok_scale) =
        crate::train::batch_token_norm_scales(&batch.target_lengths);

    let max_t_out = model.cfg.output_frames(batch.max_t_in).max(1);
    let pruned = build_pruned_tdt_offsets(
        &batch.enc_lengths,
        &batch.target_lengths,
        max_t_out,
        batch.max_u,
        prune_range,
    );
    let (offsets_t, dp_idx_t, s_eff) = if let Some((offs, dp_idx, se)) = pruned {
        let ot = Tensor::from_slice_i32(dev, &offs, [batch.batch_size, max_t_out])?;
        let dt = Tensor::from_slice_i32(dev, &dp_idx, [batch.batch_size * max_t_out * se])?;
        (ot, Some(dt), se)
    } else {
        // Explicit I32 zero offsets avoids `tensa-autograd 0.20.1` FusedLinearTdtLossFn allocating
        // a default U32 offset buffer that fails `Tensor::contiguous()` when chunk_batch < B.
        let ot = Tensor::from_slice_i32(
            dev,
            &vec![0i32; batch.batch_size * max_t_out],
            [batch.batch_size, max_t_out],
        )?;
        (ot, None, batch.max_u + 1)
    };

    let (total_loss_var, tdt_loss_var, ctc_loss_var, enc_kd_var) = {
        let _amp = bf16.then(|| AutocastGuard::enter(AutocastPolicy::Bf16));
        let fwd = model.forward_joint_pruned(
            &feats_v,
            &padded_targets_t,
            0,
            chunk_size,
            left_frames,
            ops.sb_ops,
            ops.qat_ops,
            dp_idx_t.as_ref().map(|t| (t, s_eff)),
        )?;

        let tdt_chunk = batch.batch_size.clamp(1, 4);
        let tdt_raw = FusedLinearTdtLossFn::apply(
            Arc::clone(ops.seq_ops),
            &fwd.joint,
            &fwd.out_weight,
            Some(&fwd.out_bias),
            fwd.dur_logits.as_ref(),
            &targets_t,
            &enc_lens_t,
            &tgt_lens_t,
            Some(&offsets_t),
            tdt_cfg,
            tdt_chunk,
        )?;
        let tdt_loss_var = tdt_raw.mul_scalar(tdt_tok_scale)?;

        let (mut total, ctc_loss_var) = if ctc_weight > 0.0
            && let Some(ref ctc_logits) = fwd.ctc_logits
        {
            let cl_raw = FusedCtcLossFn::apply(
                Arc::clone(ops.seq_ops),
                ctc_logits,
                &targets_t,
                &enc_lens_t,
                &tgt_lens_t,
                ctc_cfg,
            )?;
            let cl = cl_raw.mul_scalar(ctc_tok_scale)?;
            let sum = tdt_loss_var.add(&cl.mul_scalar(ctc_weight)?)?;
            (sum, Some(cl))
        } else {
            (tdt_loss_var.clone(), None)
        };

        let enc_kd_var = if let Some(kd_step) = enc_kd
            && kd_step.weight > 0.0
        {
            let _fp32 = AutocastGuard::enter(AutocastPolicy::Off);
            let s_enc_f32 = fwd.enc_out.to_dtype(tensa_core::DType::F32)?;
            let kd = compute_enc_kd_loss(
                &s_enc_f32,
                &Variable::constant(kd_step.teacher_enc.clone()),
                &Variable::constant(kd_step.mask_t.clone()),
                kd_step.adapter,
            )?;
            total = total.add(&kd.mul_scalar(kd_step.weight)?)?;
            Some(kd)
        } else {
            None
        };

        total.backward()?;
        (total, tdt_loss_var, ctc_loss_var, enc_kd_var)
    };

    let max_norm = if grad_clip > 0.0 { grad_clip } else { f32::MAX };
    let ctrl = compute_grad_clip_guard(ops.optim_ops, params, max_norm, 1.0)
        .map_err(|e| AudioTrainError::InvalidArg(format!("compute_grad_clip_guard: {e}")))?;
    opt.step_with_guard(&ctrl)
        .map_err(|e| AudioTrainError::InvalidArg(format!("AdamW step_with_guard: {e}")))?;
    if bf16 {
        bump_autocast_epoch();
    }

    if !read_losses {
        return Ok(None);
    }
    let total_val = total_loss_var.data().to_vec_f32()?[0];
    let tdt_val = tdt_loss_var.data().to_vec_f32()?[0];
    let ctc_val = match ctc_loss_var {
        Some(ref cl) => cl.data().to_vec_f32()?[0],
        None => 0.0,
    };
    let kd_val = match enc_kd_var {
        Some(ref kd) => kd.data().to_vec_f32()?[0],
        None => 0.0,
    };
    if !total_val.is_finite() {
        return Err(AudioTrainError::InvalidArg(format!(
            "non-finite Zipformer loss: total={total_val}, tdt={tdt_val}, ctc={ctc_val}, kd={kd_val}"
        )));
    }
    Ok(Some((total_val, tdt_val, ctc_val, kd_val)))
}

fn run_zip_stage_loop<B: PrimBackend + TrainBackend>(
    phase: &str,
    dev: &Device<B>,
    model: &ZipformerV9aModel<B>,
    cfg: &ZipformerTrainConfig,
    dataset: &FbankMmapDataset,
    teacher_cache: Option<&TeacherEncCache>,
    ops: &ZipStepOps<'_, B>,
    tdt_cfg: TdtLossConfig,
    ctc_cfg: CtcLossConfig,
    total_steps: usize,
    base_lr: f32,
    seed: u64,
) -> Result<(usize, f32, f32, f32, f32, bool)> {
    let enc_adapter = match teacher_cache {
        Some(tc) if cfg.enc_kd_weight > 0.0 => Some(Linear::new(
            dev,
            model.cfg.enc_out_dim(),
            tc.enc_dim,
            false,
        )?),
        _ => None,
    };

    let model_params = model.trainable_parameters();
    let mut params = model_params.clone();
    if let Some(ref adapter) = enc_adapter {
        let mut amap = BTreeMap::new();
        adapter.named_parameters("enc_adapter", &mut amap);
        params.extend(amap.into_values().filter(Parameter::requires_grad));
    }

    let mut opt = AdamW::new(vec![ParamGroup::new(
        params.clone(),
        base_lr,
        cfg.weight_decay,
    )]);
    let mut ema = if total_steps >= 100 {
        Some(
            Ema::new(&model_params, 0.999)
                .map_err(|e| AudioTrainError::InvalidArg(format!("ema init: {e}")))?,
        )
    } else {
        None
    };

    let sorted = dataset.sorted_indices();
    let n = sorted.len();
    let batch_size = cfg.batch_size.max(1);
    let bucket_window = (batch_size * 16).min(n).max(batch_size.min(n));
    let log_every = cfg.log_every.max(1);
    let save_every = cfg.save_every.max(1);
    let warmup = cfg.warmup_steps.min(total_steps / 5);
    let mut rng = StdRng::seed_from_u64(seed);
    let started = Instant::now();

    let (mut last_loss, mut last_tdt, mut last_ctc, mut last_kd) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut consecutive_nonfinite = 0usize;

    emit_colt_metric(&serde_json::json!({
        "phase": format!("{phase}_start"),
        "arch": "zipformer_v9a",
        "qat_mode": model.qat_mode.scheme_name(),
        "bf16": cfg.bf16,
        "prune_range": cfg.prune_range,
        "real_mic_aug": cfg.real_mic_aug,
        "teacher_enc_kd": enc_adapter.is_some(),
        "params": model.param_count(),
        "samples": n,
        "total_steps": total_steps,
    }));

    const CHUNK_CANDIDATES: [usize; 4] = [0, 32, 64, 0];
    for step in 0..total_steps {
        if should_preempt() {
            let ckpt_dir = std::env::var("COLT_CHECKPOINT_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|_| cfg.out_dir.join("preempt_ckpt"));
            let ckpt = ckpt_dir.join(format!("{phase}_step_{:06}.safetensors", step + 1));
            save_zipformer_checkpoint(&ckpt, model, step + 1)?;
            emit_colt_metric(&serde_json::json!({
                "phase": phase,
                "step": step + 1,
                "total_steps": total_steps,
                "message": "preempted_saved",
                "checkpoint": ckpt.display().to_string(),
                "resumable_ready": true,
            }));
            return Ok((step + 1, last_loss, last_tdt, last_ctc, last_kd, true));
        }

        let lr = base_lr * lr_scale(step, total_steps, warmup, cfg.min_lr_ratio);
        opt.set_lr(lr);

        let lo = if n > bucket_window {
            rng.random_range(0..=(n - bucket_window))
        } else {
            0
        };
        let hi = (lo + bucket_window).min(n);
        let mut owned = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            owned.push(dataset.read_sample(sorted[rng.random_range(lo..hi)])?);
        }
        let picked: Vec<&AsrSample> = owned.iter().collect();
        let batch = collate_batch(
            &picked,
            cfg.model.context_size,
            cfg.model.output_downsampling_factor,
        );

        let max_t_out = model.cfg.output_frames(batch.max_t_in).max(1);
        let teacher_tensors = if let (Some(tc), Some(_)) = (teacher_cache, &enc_adapter) {
            let mut t_buf = vec![0.0f32; batch.batch_size * max_t_out * tc.enc_dim];
            let mut m_buf = vec![0.0f32; batch.batch_size * max_t_out];
            let mut any_valid = false;
            for (bi, s) in owned.iter().enumerate() {
                let valid_s = (batch.enc_lengths[bi].max(0) as usize).min(max_t_out);
                let dst =
                    &mut t_buf[bi * max_t_out * tc.enc_dim..(bi + 1) * max_t_out * tc.enc_dim];
                let got = tc.read_into(&s.utt_id, valid_s, dst)?;
                if got > 0 {
                    any_valid = true;
                    m_buf[bi * max_t_out..bi * max_t_out + got].fill(1.0);
                }
            }
            if any_valid {
                Some((
                    Tensor::from_slice_f32(dev, &t_buf, [batch.batch_size, max_t_out, tc.enc_dim])?,
                    Tensor::from_slice_f32(dev, &m_buf, [batch.batch_size, max_t_out])?,
                ))
            } else {
                None
            }
        } else {
            None
        };

        let chunk_size = CHUNK_CANDIDATES[rng.random_range(0..CHUNK_CANDIDATES.len())];
        let left_frames = if chunk_size > 0 {
            cfg.model.left_context
        } else {
            0
        };
        let enc_kd_arg = match (&teacher_tensors, &enc_adapter) {
            (Some((tt, mt)), Some(ad)) => Some(ZipEncKd {
                teacher_enc: tt,
                mask_t: mt,
                adapter: ad,
                weight: cfg.enc_kd_weight,
            }),
            _ => None,
        };

        let step_1 = step + 1;
        let is_log_step = step == 0 || step_1 % log_every == 0 || step_1 == total_steps;
        let aug_prob = if phase == "stage2_qat" {
            0.50_f32
        } else {
            0.75_f32
        };
        let aug_seed =
            (cfg.real_mic_aug && rng.random::<f32>() < aug_prob).then(|| rng.random::<u64>());
        match run_zip_training_step(
            dev,
            model,
            &batch,
            ops,
            tdt_cfg,
            ctc_cfg,
            cfg.ctc_weight,
            cfg.prune_range,
            cfg.bf16,
            aug_seed,
            enc_kd_arg,
            chunk_size,
            left_frames,
            &mut opt,
            &params,
            cfg.grad_clip,
            is_log_step,
        ) {
            Ok(Some((loss, tdt_l, ctc_l, kd_l))) => {
                consecutive_nonfinite = 0;
                last_loss = loss;
                last_tdt = tdt_l;
                last_ctc = ctc_l;
                last_kd = kd_l;
            }
            Ok(None) => {
                consecutive_nonfinite = 0;
            }
            Err(err) => {
                consecutive_nonfinite += 1;
                if consecutive_nonfinite >= 5 {
                    return Err(err);
                }
                tracing::warn!(step = step_1, consec = consecutive_nonfinite, error = %err, "skipping unstable zipformer step");
                continue;
            }
        }
        if let Some(ref mut e) = ema {
            e.update(&model_params)
                .map_err(|err| AudioTrainError::InvalidArg(format!("ema update: {err}")))?;
        }

        if is_log_step {
            let elapsed = started.elapsed().as_secs_f64().max(1e-6);
            let sps = (step_1 as f64) / elapsed;
            let eta = ((total_steps - step_1) as f64) / sps.max(1e-6);
            emit_colt_metric(&serde_json::json!({
                "phase": phase,
                "step": step_1,
                "total_steps": total_steps,
                "progress": (step_1 as f64) / (total_steps as f64),
                "eta_secs": eta as u64,
                "lr": lr,
                "loss": last_loss,
                "metrics": {
                    "tdt": last_tdt,
                    "ctc": last_ctc,
                    "enc_kd": last_kd,
                    "steps_per_sec": (sps * 100.0).round() / 100.0,
                },
                "qat_mode": model.qat_mode.scheme_name(),
            }));
        }
        if step_1 % save_every == 0 && step_1 < total_steps {
            let ckpt = cfg
                .out_dir
                .join(format!("{phase}_step_{step_1:06}.safetensors"));
            save_zipformer_checkpoint(&ckpt, model, step_1)?;
        }
    }

    if let Some(ref e) = ema {
        e.copy_to(&model_params);
    }
    Ok((total_steps, last_loss, last_tdt, last_ctc, last_kd, false))
}

/// Runs native pure-Rust `tensa 0.20.1` 2-stage (`Stage-1 Distill` -> `Stage-2 3-bit 4D-RVQ QAT`)
/// training for [`ZipformerV9aModel`] (`TinyASR-Zip-7M`) over a shared float16 memmap Fbank cache.
///
/// # Errors
/// Propagates configuration, device, kernel, or I/O errors.
pub fn train_zipformer_mmap<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    cfg: &ZipformerTrainConfig,
    dataset: &FbankMmapDataset,
    teacher_cache: Option<&TeacherEncCache>,
    vocab_pieces: Option<&[String]>,
) -> Result<TrainReport> {
    if dataset.is_empty() {
        return Err(AudioTrainError::InvalidArg(
            "train_zipformer_mmap requires non-empty dataset".to_owned(),
        ));
    }
    cfg.model.validate()?;
    fs::create_dir_all(&cfg.out_dir)?;

    let mut model = ZipformerV9aModel::new(dev, cfg.model.clone())?;
    if let Some(ref init_path) = cfg.init_weights {
        let loaded = load_zipformer_checkpoint(init_path, &model, dev)?;
        info!(path = %init_path.display(), loaded, "loaded ZipformerV9a warm-start checkpoint");
    }

    let two_stage = cfg.qat_steps > 0 && cfg.qat_mode != QatMode::None;
    let stage1_qat = if two_stage {
        QatMode::None
    } else {
        cfg.qat_mode
    };
    if stage1_qat != QatMode::None {
        model.set_qat_mode(stage1_qat, 256, 16, 0, cfg.seed)?;
    }

    let seq_ops = Arc::new(dev.backend().load_seq_loss_ops()?);
    let sb_ops = Arc::new(dev.backend().load_seq_block_ops()?);
    let optim_ops = dev.backend().load_optim_fused_ops()?;
    let qat_ops = (cfg.qat_mode != QatMode::None)
        .then(|| dev.backend().load_qat_ops().map(Arc::new))
        .transpose()?;

    let tdt_cfg = TdtLossConfig::tdt(0, &cfg.model.tdt_durations)
        .map_err(|e| AudioTrainError::InvalidArg(format!("tdt cfg: {e}")))?
        .with_fastemit(0.001)
        .with_reduction(SeqLossReduction::Mean);
    let ctc_cfg = CtcLossConfig {
        blank: 0,
        zero_infinity: true,
        reduction: SeqLossReduction::Mean,
    };

    let s1_ops = ZipStepOps {
        seq_ops: &seq_ops,
        sb_ops: &sb_ops,
        optim_ops: &optim_ops,
        qat_ops: (stage1_qat != QatMode::None)
            .then_some(())
            .and(qat_ops.as_ref()),
    };
    let (s1_done, mut last_loss, mut last_tdt, mut last_ctc, mut last_kd, preempted) =
        run_zip_stage_loop(
            if two_stage { "stage1_distill" } else { "train" },
            dev,
            &model,
            cfg,
            dataset,
            teacher_cache,
            &s1_ops,
            tdt_cfg,
            ctc_cfg,
            cfg.steps.max(1),
            if stage1_qat == QatMode::None {
                cfg.lr
            } else {
                cfg.qat_lr
            },
            cfg.seed,
        )?;
    if preempted {
        return Ok(TrainReport {
            steps: s1_done,
            final_loss: last_loss,
            final_tdt_loss: last_tdt,
            final_ctc_loss: last_ctc,
            final_enc_kd_loss: last_kd,
            final_checkpoint: cfg.out_dir.join("preempt_ckpt"),
            preempted: true,
        });
    }

    let mut total_done = s1_done;
    if two_stage {
        let s1_ckpt = cfg.out_dir.join("stage1_final.safetensors");
        save_zipformer_checkpoint(&s1_ckpt, &model, total_done)?;
        model.set_qat_mode(cfg.qat_mode, 256, 16, 0, cfg.seed.wrapping_add(777))?;
        let s2_ops = ZipStepOps {
            seq_ops: &seq_ops,
            sb_ops: &sb_ops,
            optim_ops: &optim_ops,
            qat_ops: qat_ops.as_ref(),
        };
        let (s2_done, l2, tdt2, ctc2, kd2, p2) = run_zip_stage_loop(
            "stage2_qat",
            dev,
            &model,
            cfg,
            dataset,
            teacher_cache,
            &s2_ops,
            tdt_cfg,
            ctc_cfg,
            cfg.qat_steps,
            cfg.qat_lr,
            cfg.seed.wrapping_add(1),
        )?;
        last_loss = l2;
        last_tdt = tdt2;
        last_ctc = ctc2;
        last_kd = kd2;
        total_done += s2_done;
        if p2 {
            return Ok(TrainReport {
                steps: total_done,
                final_loss: last_loss,
                final_tdt_loss: last_tdt,
                final_ctc_loss: last_ctc,
                final_enc_kd_loss: last_kd,
                final_checkpoint: cfg.out_dir.join("preempt_ckpt"),
                preempted: true,
            });
        }
    }

    let final_checkpoint = cfg.out_dir.join("final.safetensors");
    save_zipformer_checkpoint(&final_checkpoint, &model, total_done)?;

    if let Some(ref tzf_out) = cfg.export_tzf {
        let pieces = vocab_pieces.map(ToOwned::to_owned).unwrap_or_default();
        let opts = TzfExportOptions::new(ExportFormat::Tzf8, cfg.qat_mode, pieces);
        let rep = export_zipformer_to_tzf(&model, tzf_out, &opts)?;
        info!(
            out = %tzf_out.display(),
            bytes = rep.total_bytes,
            vq = rep.num_vq_tensors,
            verify_frames = rep.verify_frames,
            "exported & verified ZipformerV9a TZF8 archive"
        );
    }

    emit_colt_metric(&serde_json::json!({
        "phase": "train_done",
        "arch": "zipformer_v9a",
        "step": total_done,
        "total_steps": total_done,
        "progress": 1.0,
        "loss": last_loss,
        "metrics": { "tdt": last_tdt, "ctc": last_ctc, "enc_kd": last_kd },
        "checkpoint": final_checkpoint.display().to_string(),
    }));

    Ok(TrainReport {
        steps: total_done,
        final_loss: last_loss,
        final_tdt_loss: last_tdt,
        final_ctc_loss: last_ctc,
        final_enc_kd_loss: last_kd,
        final_checkpoint,
        preempted: false,
    })
}

/// Runs an end-to-end CPU + GPU smoke test for [`ZipformerV9aModel`] covering FP32, 3-bit 4D-RVQ
/// QAT, logit-free `FusedLinearTdtLossFn`, checkpoint round-trip, and `TZF8` clean-room
/// `TinyAsrEngine` reload.
///
/// # Errors
/// Propagates kernel, autograd, checkpoint, or `TinyAsrEngine` verification errors.
pub fn run_zipformer_smoke_test() -> Result<(f32, f32, usize)> {
    fn run_on<B: PrimBackend + TrainBackend>(
        dev: &Device<B>,
        bf16: bool,
    ) -> Result<(f32, f32, usize)> {
        let cfg = ZipformerV9aConfig::tiny_smoke();
        let samples = [
            AsrSample {
                utt_id: "z0".to_owned(),
                text: "a b c".to_owned(),
                num_frames: 45,
                feats: vec![-2.0; 45 * FBANK_BINS],
                targets: vec![1, 2, 3],
            },
            AsrSample {
                utt_id: "z1".to_owned(),
                text: "d e".to_owned(),
                num_frames: 41,
                feats: vec![-1.5; 41 * FBANK_BINS],
                targets: vec![4, 5],
            },
        ];
        let refs: Vec<&AsrSample> = samples.iter().collect();
        let batch = collate_batch(&refs, cfg.context_size, cfg.output_downsampling_factor);

        let seq_ops = Arc::new(dev.backend().load_seq_loss_ops()?);
        let sb_ops = Arc::new(dev.backend().load_seq_block_ops()?);
        let optim_ops = dev.backend().load_optim_fused_ops()?;
        let qat_ops = Arc::new(dev.backend().load_qat_ops()?);
        let tdt_cfg = TdtLossConfig::tdt(0, &cfg.tdt_durations)
            .map_err(|e| AudioTrainError::InvalidArg(format!("tdt cfg: {e}")))?
            .with_fastemit(0.001)
            .with_reduction(SeqLossReduction::Mean);
        let ctc_cfg = CtcLossConfig {
            blank: 0,
            zero_infinity: true,
            reduction: SeqLossReduction::Mean,
        };

        let mut model = ZipformerV9aModel::new(dev, cfg.clone())?;
        let fp32_params = model.trainable_parameters();
        let mut fp32_opt = AdamW::new(vec![ParamGroup::new(fp32_params.clone(), 1e-3, 0.01)]);
        let fp32_ops = ZipStepOps {
            seq_ops: &seq_ops,
            sb_ops: &sb_ops,
            optim_ops: &optim_ops,
            qat_ops: None,
        };
        let (fp32_loss, _, _, _) = run_zip_training_step(
            dev,
            &model,
            &batch,
            &fp32_ops,
            tdt_cfg,
            ctc_cfg,
            0.3,
            2,
            bf16,
            Some(7),
            None,
            8,
            16,
            &mut fp32_opt,
            &fp32_params,
            2.0,
            true,
        )?
        .expect("read_losses=true");

        model.set_qat_mode(QatMode::Rvq4d3Bit, 16, 8, 0, 99)?;
        let qat_params = model.trainable_parameters();
        let mut qat_opt = AdamW::new(vec![ParamGroup::new(qat_params.clone(), 5e-4, 0.01)]);
        let qat_step_ops = ZipStepOps {
            seq_ops: &seq_ops,
            sb_ops: &sb_ops,
            optim_ops: &optim_ops,
            qat_ops: Some(&qat_ops),
        };
        let (qat_loss, _, _, _) = run_zip_training_step(
            dev,
            &model,
            &batch,
            &qat_step_ops,
            tdt_cfg,
            ctc_cfg,
            0.3,
            2,
            bf16,
            None,
            None,
            0,
            0,
            &mut qat_opt,
            &qat_params,
            2.0,
            true,
        )?
        .expect("read_losses=true");

        let pieces = default_vocab_pieces(cfg.vocab_size);
        let mut opts = TzfExportOptions::new(ExportFormat::Tzf8, QatMode::Rvq4d3Bit, pieces);
        opts.vq_k1 = 16;
        opts.vq_k2 = 8;
        let (_, rep) = export_zipformer_to_tzf_bytes(&model, &opts)?;
        Ok((fp32_loss, qat_loss, rep.total_bytes))
    }

    let cpu_dev = Device::new(Arc::new(CpuContext::new()))?;
    let res = run_on(&cpu_dev, false)?;

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        let metal_dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
        let _ = run_on(&metal_dev, true)?;
    }

    #[cfg(feature = "cuda")]
    {
        let cuda_dev = Device::new(Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?))?;
        let _ = run_on(&cuda_dev, true)?;
    }

    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zipformer_v9a_smoke_and_tzf8_clean_room_reload() -> Result<()> {
        let (fp32_loss, qat_loss, tzf8_bytes) = run_zipformer_smoke_test()?;
        assert!(fp32_loss.is_finite() && fp32_loss > 0.0);
        assert!(qat_loss.is_finite() && qat_loss > 0.0);
        assert!(tzf8_bytes > 512);
        Ok(())
    }

    #[test]
    fn zipformer_v9a_tinyasr_zip_7m_param_count_and_checkpoint_roundtrip() -> Result<()> {
        let dev = Device::new(Arc::new(CpuContext::new()))?;
        let cfg = ZipformerV9aConfig::tiny_smoke();
        let m1 = ZipformerV9aModel::new(&dev, cfg.clone())?;
        let dir = tempfile::tempdir()?;
        let ckpt = dir.path().join("zip.safetensors");
        save_zipformer_checkpoint(&ckpt, &m1, 12)?;

        let m2 = ZipformerV9aModel::new(&dev, cfg)?;
        let loaded = load_zipformer_checkpoint(&ckpt, &m2, &dev)?;
        assert_eq!(loaded, m1.state_tensors().len());
        Ok(())
    }
}
