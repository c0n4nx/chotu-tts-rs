//! Configuration structs and recipe loaders for Zapformer v10 + TDT + CTC + 4D-VQ QAT training.
//!
//! Directly deserializes `models/tinyasr/recipes/zapformer_nano_8m.json`,
//! `zapformer_micro_vq_4m.json`, and `zapformer_micro_rvq_4m.json` alongside built-in presets.
#![forbid(unsafe_code)]

use std::{
    fs,
    path::{Path, PathBuf},
};

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use tensa_audio_train::{AudioTrainError, Result};

/// Quantization-Aware Training (QAT) mode applied to eligible 2D weight matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum QatMode {
    /// Full-precision FP32 training with no fake quantization hooks.
    #[default]
    None,
    /// `TZF7` INT4g64 (encoder body) + INT8 (head/embed/joiner) symmetric group STE QAT.
    Int4Group64,
    /// `TZF8` 2-bit 4D-VQ (`K1 = 256`, `K2 = 0`) encoder body + INT4 head/joiner QAT.
    Vq4d2Bit,
    /// `TZF8` 3-bit 4D-RVQ (`K1 = 256`, `K2 = 16`) encoder body + INT4 head/joiner QAT.
    Rvq4d3Bit,
}

impl QatMode {
    /// Parses a recipe scheme string (`"fp32"`, `"none"`, `"int4_g64_int8"`, `"micro_vq2b"`,
    /// `"vq2b_int4head"`, `"micro_rvq3b"`, `"rvq3b_int4head"`).
    #[must_use]
    pub fn from_scheme_str(scheme: &str) -> Self {
        match scheme.trim().to_ascii_lowercase().as_str() {
            "int4_g64_int8" | "int4g64" | "int4" => Self::Int4Group64,
            "micro_vq2b" | "vq2b_int4head" | "vq4d_2bit" | "vq2" => Self::Vq4d2Bit,
            "micro_rvq3b" | "rvq3b_int4head" | "rvq4d_3bit" | "rvq3" => Self::Rvq4d3Bit,
            _ => Self::None,
        }
    }

    /// Returns the canonical quantization scheme identifier shared between QAT and TZF export.
    #[must_use]
    pub const fn scheme_name(self) -> &'static str {
        match self {
            Self::None => "fp32",
            Self::Int4Group64 => "int4_g64_int8",
            Self::Vq4d2Bit => "micro_vq2b",
            Self::Rvq4d3Bit => "micro_rvq3b",
        }
    }

    /// Returns `true` if exporting this QAT mode requires the `TZF8` archive format (`kind = 2`).
    #[must_use]
    pub const fn requires_tzf8(self) -> bool {
        matches!(self, Self::Vq4d2Bit | Self::Rvq4d3Bit)
    }
}

/// Architectural configuration of a Zapformer v10 + Stateless 2-Conv Decoder + TDT Joiner model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZapformerModelConfig {
    /// Input log-Mel feature bins (must be `80` to match `tinyasr_core::FBANK_BINS`).
    #[serde(default = "default_input_dim")]
    pub input_dim: usize,
    /// Dynamic 3-layer convolutional front-end channels `[c0, c1, c2]`.
    #[serde(default = "default_embed_channels")]
    pub embed_channels: [usize; 3],
    /// Per-stack hidden dimensions (`encoder_dim.0` is base 50 Hz `d0`).
    pub encoder_dim: Vec<usize>,
    /// Per-stack layer counts.
    pub num_encoder_layers: Vec<usize>,
    /// Per-stack temporal downsampling factors relative to 50 Hz.
    pub downsampling_factor: Vec<usize>,
    /// Output frame downsampling factor relative to 50 Hz (typically `2` -> 25 Hz / 40 ms).
    #[serde(default = "default_output_ds")]
    pub output_downsampling_factor: usize,
    /// Per-stack attention head counts.
    pub num_heads: Vec<usize>,
    /// Per-stack query/key head widths.
    pub query_head_dim: Vec<usize>,
    /// Per-stack value head widths.
    pub value_head_dim: Vec<usize>,
    /// Per-stack relative positional head widths.
    pub pos_head_dim: Vec<usize>,
    /// Per-stack FFN hidden expansion multiples.
    pub feedforward_multiple: Vec<usize>,
    /// Per-stack causal depthwise conv kernel sizes (`0` disables conv_module & ff2 in that stack).
    pub cnn_module_kernel: Vec<usize>,
    /// Number of angular frequencies in the relative positional basis (`64` in `tinyasr-core`).
    #[serde(default = "default_num_freqs")]
    pub num_freqs: usize,
    /// Whether causal chunked attention is used during training/inference.
    #[serde(default = "default_true")]
    pub causal: bool,
    /// Candidate streaming chunk sizes sampled during causal training (`-1` = full utterance).
    #[serde(default = "default_chunk_sizes")]
    pub chunk_size: Vec<i32>,
    /// Candidate left context sizes in 50 Hz frames (`-1` = full left context).
    #[serde(default = "default_left_contexts")]
    pub left_context_frames: Vec<i32>,
    /// Default chunk size written into the exported `TZF7`/`TZF8` header.
    #[serde(default = "default_export_chunk")]
    pub export_chunk: usize,
    /// Default left-context frames written into the exported `TZF7`/`TZF8` header.
    #[serde(default = "default_export_left_context")]
    pub export_left_context: usize,
    /// Vocabulary size (including blank token at index `0`).
    pub vocab_size: usize,
    /// Number of shared bilingual tokens at the front of the vocab.
    #[serde(default = "default_shared_tokens")]
    pub shared_tokens: usize,
    /// Stateless conv decoder hidden width (must be a multiple of `4`).
    pub decoder_dim: usize,
    /// Joiner projection dimension (must equal `decoder_dim` when `tied_output_embed == true`).
    pub joiner_dim: usize,
    /// Decoder token context length (`context_size`).
    #[serde(default = "default_context_size")]
    pub context_size: usize,
    /// Second gated conv kernel width (`0` or `1` disables `conv2`; `> 1` enables it).
    #[serde(default = "default_dec_conv2_k")]
    pub dec_conv2_k: usize,
    /// Number of TDT duration outputs (`0` for standard RNN-T, `<= 8` for TDT).
    #[serde(default = "default_num_durations")]
    pub num_durations: usize,
    /// Discrete TDT frame-skip durations (e.g. `[0, 1, 2, 3, 4]`).
    #[serde(default = "default_tdt_durations")]
    pub tdt_durations: Vec<u32>,
    /// Tie `joiner.output_linear.weight` directly to `decoder.embedding.weight` (`TZF8`).
    #[serde(default)]
    pub tied_output_embed: bool,
    /// Number of supported language embeddings.
    #[serde(default = "default_n_langs")]
    pub n_langs: usize,
    /// Primary language tag written into `TZF` text metadata.
    #[serde(default = "default_lang_code")]
    pub lang_code: String,
    /// Tokenization unit tag (`"char"`, `"bpe"`, etc.).
    #[serde(default = "default_lang_units")]
    pub lang_units: String,
    /// Language token table policy flag written into `TZF` header.
    #[serde(default = "default_first_block_all")]
    pub first_block_all: i32,
    /// Enable auxiliary CTC head during training (dropped cleanly on TZF export).
    #[serde(default = "default_true")]
    pub use_ctc: bool,
}

impl ZapformerModelConfig {
    /// Base 50 Hz encoder embedding dimension (`encoder_dim[0]`).
    #[must_use]
    pub fn d0(&self) -> usize {
        self.encoder_dim.first().copied().unwrap_or(0)
    }

    /// Output encoder feature dimension (`d0 * output_downsampling_factor`).
    #[must_use]
    pub fn enc_out_dim(&self) -> usize {
        self.d0() * self.output_downsampling_factor
    }

    /// Maximum temporal downsampling factor across all encoder stacks.
    #[must_use]
    pub fn ds_max(&self) -> usize {
        self.downsampling_factor
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .max(1)
    }

    /// Validates all architectural invariants required by both `tensa` kernels and `tinyasr-core`.
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] if any dimension or stack list is inconsistent.
    pub fn validate(&self) -> Result<()> {
        let ns = self.encoder_dim.len();
        if ns == 0 {
            return Err(AudioTrainError::InvalidArg(
                "encoder_dim must have at least 1 stack".to_owned(),
            ));
        }
        let same_len = self.num_encoder_layers.len() == ns
            && self.downsampling_factor.len() == ns
            && self.num_heads.len() == ns
            && self.query_head_dim.len() == ns
            && self.value_head_dim.len() == ns
            && self.pos_head_dim.len() == ns
            && self.feedforward_multiple.len() == ns
            && self.cnn_module_kernel.len() == ns;
        if !same_len {
            return Err(AudioTrainError::InvalidArg(format!(
                "all per-stack arrays must have length {ns}"
            )));
        }
        if self.input_dim != tinyasr_core::FBANK_BINS {
            return Err(AudioTrainError::InvalidArg(format!(
                "input_dim ({}) must equal FBANK_BINS ({})",
                self.input_dim,
                tinyasr_core::FBANK_BINS
            )));
        }
        if self.num_freqs != 64 {
            return Err(AudioTrainError::InvalidArg(format!(
                "num_freqs ({}) must be 64 to match tinyasr-core",
                self.num_freqs
            )));
        }
        if self.output_downsampling_factor == 0
            || !self
                .ds_max()
                .is_multiple_of(self.output_downsampling_factor)
        {
            return Err(AudioTrainError::InvalidArg(format!(
                "ds_max ({}) must be a multiple of output_downsampling_factor ({})",
                self.ds_max(),
                self.output_downsampling_factor
            )));
        }
        if self.decoder_dim == 0 || !self.decoder_dim.is_multiple_of(4) {
            return Err(AudioTrainError::InvalidArg(format!(
                "decoder_dim ({}) must be a positive multiple of 4",
                self.decoder_dim
            )));
        }
        if self.tied_output_embed && self.decoder_dim != self.joiner_dim {
            return Err(AudioTrainError::InvalidArg(format!(
                "tied_output_embed requires decoder_dim ({}) == joiner_dim ({})",
                self.decoder_dim, self.joiner_dim
            )));
        }
        if self.dec_conv2_k > 1 && self.context_size < self.dec_conv2_k {
            return Err(AudioTrainError::InvalidArg(format!(
                "context_size ({}) must be >= dec_conv2_k ({})",
                self.context_size, self.dec_conv2_k
            )));
        }
        if self.num_durations > 0 && self.tdt_durations.len() != self.num_durations {
            return Err(AudioTrainError::InvalidArg(format!(
                "tdt_durations len ({}) must equal num_durations ({})",
                self.tdt_durations.len(),
                self.num_durations
            )));
        }
        Ok(())
    }
}

/// Quantization section deserialized from a JSON recipe file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizationRecipeConfig {
    /// Human-readable recipe quantization scheme (e.g. `"int4_g64_int8"`, `"vq2b_int4head"`).
    #[serde(default = "default_fp32")]
    pub scheme: String,
    /// Optional 4D-VQ scheme override (`"none"`, `"micro_vq2b"`, `"micro_rvq3b"`).
    #[serde(default = "default_none_str")]
    pub vq_scheme: String,
    /// Stage-1 4D-VQ codebook size `K1` (`1..=256`).
    #[serde(default = "default_vq_k1")]
    pub vq_k1: usize,
    /// Stage-2 4D-RVQ codebook size `K2` (`0` = 1-stage 2-bit VQ, `16` = 2-stage 3-bit RVQ).
    #[serde(default)]
    pub vq_k2: usize,
    /// 4D-VQ scaling group (`0` = per-row, else multiple of `4`).
    #[serde(default)]
    pub vq_group: usize,
    /// Encoder body target bit width (`2`, `3`, `4`, `8`, `32`).
    #[serde(default = "default_32")]
    pub encoder_bits: u32,
    /// Encoder body quantization group size.
    #[serde(default)]
    pub encoder_group: usize,
    /// Stack projection bit width.
    #[serde(default = "default_32")]
    pub proj_bits: u32,
    /// Stack projection group size.
    #[serde(default)]
    pub proj_group: usize,
    /// Head (`decoder.embedding` / `joiner.output_linear`) bit width.
    #[serde(default = "default_32")]
    pub head_bits: u32,
    /// Head group size.
    #[serde(default)]
    pub head_group: usize,
    /// Target compressed `.tzf.gz` budget in MiB (informational).
    #[serde(default)]
    pub target_tzf_gz_mib: f32,
}

impl Default for QuantizationRecipeConfig {
    fn default() -> Self {
        Self {
            scheme: "fp32".to_owned(),
            vq_scheme: "none".to_owned(),
            vq_k1: 256,
            vq_k2: 0,
            vq_group: 0,
            encoder_bits: 32,
            encoder_group: 0,
            proj_bits: 32,
            proj_group: 0,
            head_bits: 32,
            head_group: 0,
            target_tzf_gz_mib: 0.0,
        }
    }
}

/// Hyperparameter section deserialized from a JSON recipe file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingRecipeConfig {
    /// Stage 1 base training steps.
    #[serde(default = "default_stage1_steps")]
    pub stage1_steps: usize,
    /// Stage 2 knowledge-distillation steps.
    #[serde(default)]
    pub stage2_kd_steps: usize,
    /// Stage 3 QAT fine-tuning steps.
    #[serde(default)]
    pub stage3_qat_steps: usize,
    /// Mini-batch size.
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    /// Gradient accumulation steps.
    #[serde(default = "default_grad_accum")]
    pub grad_accum: usize,
    /// Base Stage-1 learning rate.
    #[serde(default = "default_base_lr")]
    pub base_lr: f32,
    /// QAT fine-tuning learning rate.
    #[serde(default = "default_qat_lr")]
    pub qat_lr: f32,
    /// AdamW weight decay.
    #[serde(default = "default_weight_decay")]
    pub weight_decay: f32,
    /// Linear warmup steps.
    #[serde(default = "default_warmup_steps")]
    pub warmup_steps: usize,
    /// Global gradient L2 clip norm.
    #[serde(default = "default_grad_clip")]
    pub grad_clip: f32,
    /// Auxiliary CTC loss weight (`0.0` disables CTC loss term).
    #[serde(default = "default_ctc_weight")]
    pub ctc_weight: f32,
    /// TDT FastEmit emission regularization lambda.
    #[serde(default = "default_fastemit")]
    pub tdt_fastemit_lambda: f32,
    /// TDT logit under-normalization penalty `sigma`.
    #[serde(default)]
    pub tdt_sigma: f32,
}

impl Default for TrainingRecipeConfig {
    fn default() -> Self {
        Self {
            stage1_steps: default_stage1_steps(),
            stage2_kd_steps: 0,
            stage3_qat_steps: 0,
            batch_size: default_batch_size(),
            grad_accum: default_grad_accum(),
            base_lr: default_base_lr(),
            qat_lr: default_qat_lr(),
            weight_decay: default_weight_decay(),
            warmup_steps: default_warmup_steps(),
            grad_clip: default_grad_clip(),
            ctc_weight: default_ctc_weight(),
            tdt_fastemit_lambda: default_fastemit(),
            tdt_sigma: 0.0,
        }
    }
}

/// Complete top-level Zapformer ASR training recipe and runtime configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZapformerTrainConfig {
    /// Recipe name (e.g. `"zapformer_nano_8m"`, `"zapformer_micro_vq_4m"`).
    #[serde(default = "default_name")]
    pub name: String,
    /// Target export archive format (`"TZF7"` or `"TZF8"`).
    #[serde(default = "default_format")]
    pub format: String,
    /// Human-readable description.
    #[serde(default)]
    pub description: String,
    /// Zapformer v10 + decoder + joiner architecture config.
    pub model: ZapformerModelConfig,
    /// Quantization specification.
    #[serde(default)]
    pub quantization: QuantizationRecipeConfig,
    /// Training hyperparameters.
    #[serde(default)]
    pub training: TrainingRecipeConfig,
    /// Active QAT mode (defaults from `quantization` when omitted in JSON).
    #[serde(default)]
    pub qat_mode: QatMode,
    /// Effective optimization steps for this run (defaults to `training.stage1_steps` if `0`).
    #[serde(default)]
    pub steps: usize,
    /// Minimum cosine LR ratio (`0.1`).
    #[serde(default = "default_min_lr_ratio")]
    pub min_lr_ratio: f32,
    /// Metric logging interval in steps.
    #[serde(default = "default_log_every")]
    pub log_every: usize,
    /// Checkpoint save interval in steps.
    #[serde(default = "default_save_every")]
    pub save_every: usize,
    /// Deterministic PRNG seed.
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Output directory for `.safetensors` checkpoints and exported `.tzf` binaries.
    #[serde(default = "default_out_dir")]
    pub out_dir: PathBuf,
    /// Optional `.safetensors` checkpoint path to warm-start weights.
    #[serde(default)]
    pub init_weights: Option<PathBuf>,
    /// Pruned TDT joiner symbol window width (`0` = full unpruned lattice, default `16`).
    #[serde(default = "default_prune_range")]
    pub prune_range: usize,
    /// Enable BF16 Tensor Core autocast (`tensa_core::amp::AutocastPolicy::Bf16`).
    #[serde(default)]
    pub bf16: bool,
    /// Enable paired real-mic acoustic augmentation (reverb, colored noise, gain, EQ, SpecAugment).
    #[serde(default)]
    pub real_mic_aug: bool,
    /// Offline Official-Teacher encoder KD loss weight (MSE + Cosine) when `--teacher-enc-cache` is provided.
    #[serde(default = "default_enc_kd_weight")]
    pub enc_kd_weight: f32,
    /// Optional Stage-2 QAT steps run automatically after Stage-1 training (`0` = single-stage).
    #[serde(default)]
    pub qat_steps: usize,
    /// Optional direct `TZF7`/`TZF8` export path written after training finishes.
    #[serde(default)]
    pub export_tzf: Option<PathBuf>,
}

impl ZapformerTrainConfig {
    /// Loads a recipe JSON file (e.g. `models/tinyasr/recipes/zapformer_nano_8m.json`).
    ///
    /// # Errors
    /// Returns [`AudioTrainError`] on I/O, JSON parsing, or config validation failure.
    pub fn from_recipe_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)?;
        Self::from_recipe_json(&raw)
    }

    /// Parses a recipe JSON string and resolves default QAT mode & step count.
    ///
    /// # Errors
    /// Returns [`AudioTrainError`] on JSON parsing or config validation failure.
    pub fn from_recipe_json(raw: &str) -> Result<Self> {
        let mut cfg: Self = serde_json::from_str(raw)
            .map_err(|e| AudioTrainError::InvalidArg(format!("parse recipe JSON: {e}")))?;
        if cfg.qat_mode == QatMode::None {
            let vq_mode = QatMode::from_scheme_str(&cfg.quantization.vq_scheme);
            cfg.qat_mode = if vq_mode != QatMode::None {
                vq_mode
            } else {
                QatMode::from_scheme_str(&cfg.quantization.scheme)
            };
        }
        if cfg.steps == 0 {
            cfg.steps = cfg.training.stage1_steps.max(1);
        }
        cfg.model.validate()?;
        Ok(cfg)
    }

    /// Returns the effective total optimization steps for this run.
    #[must_use]
    pub fn effective_steps(&self) -> usize {
        if self.steps > 0 {
            self.steps
        } else {
            self.training.stage1_steps.max(1)
        }
    }

    /// Returns the effective base learning rate (uses `qat_lr` when QAT is active).
    #[must_use]
    pub fn effective_lr(&self) -> f32 {
        if self.qat_mode == QatMode::None {
            self.training.base_lr
        } else {
            self.training.qat_lr
        }
    }

    /// Tiny fast preset used for Gate-3 CPU & Metal smoke tests (all dimensions aligned for both
    /// `FusedGroupQatSteFn` and `FusedVq4dQatFn`).
    #[must_use]
    pub fn preset_tiny_smoke() -> Self {
        Self {
            name: "zapformer_tiny_smoke".to_owned(),
            format: "TZF8".to_owned(),
            description: "Tiny Zapformer v10 + TDT + CTC smoke-test preset".to_owned(),
            model: ZapformerModelConfig {
                input_dim: 80,
                embed_channels: [4, 8, 16],
                encoder_dim: vec![32],
                num_encoder_layers: vec![1],
                downsampling_factor: vec![2],
                output_downsampling_factor: 2,
                num_heads: vec![2],
                query_head_dim: vec![16],
                value_head_dim: vec![16],
                pos_head_dim: vec![4],
                feedforward_multiple: vec![2],
                cnn_module_kernel: vec![3],
                num_freqs: 64,
                causal: true,
                chunk_size: vec![4, -1],
                left_context_frames: vec![8, -1],
                export_chunk: 4,
                export_left_context: 8,
                vocab_size: 16,
                shared_tokens: 4,
                decoder_dim: 32,
                joiner_dim: 32,
                context_size: 4,
                dec_conv2_k: 2,
                num_durations: 4,
                tdt_durations: vec![0, 1, 2, 3],
                tied_output_embed: false,
                n_langs: 1,
                lang_code: "zh-en".to_owned(),
                lang_units: "char".to_owned(),
                first_block_all: 1,
                use_ctc: true,
            },
            quantization: QuantizationRecipeConfig {
                scheme: "int4_g64_int8".to_owned(),
                vq_scheme: "none".to_owned(),
                vq_k1: 16,
                vq_k2: 0,
                vq_group: 0,
                encoder_bits: 4,
                encoder_group: 64,
                proj_bits: 32,
                proj_group: 0,
                head_bits: 8,
                head_group: 0,
                target_tzf_gz_mib: 0.1,
            },
            training: TrainingRecipeConfig {
                stage1_steps: 4,
                stage2_kd_steps: 0,
                stage3_qat_steps: 2,
                batch_size: 2,
                grad_accum: 1,
                base_lr: 1e-3,
                qat_lr: 5e-4,
                weight_decay: 0.01,
                warmup_steps: 1,
                grad_clip: 2.0,
                ctc_weight: 0.25,
                tdt_fastemit_lambda: 0.001,
                tdt_sigma: 0.0,
            },
            qat_mode: QatMode::None,
            steps: 4,
            min_lr_ratio: 0.1,
            log_every: 1,
            save_every: 4,
            seed: 42,
            out_dir: PathBuf::from("runs/tiny_smoke"),
            init_weights: None,
            prune_range: 16,
            bf16: false,
            real_mic_aug: false,
            enc_kd_weight: 1.0,
            qat_steps: 0,
            export_tzf: None,
        }
    }

    /// Built-in preset matching `models/tinyasr/recipes/zapformer_nano_8m.json` (`TZF7` INT4g64+INT8).
    #[must_use]
    pub fn preset_nano_8m() -> Self {
        Self {
            name: "zapformer_nano_8m".to_owned(),
            format: "TZF7".to_owned(),
            description:
                "Bilingual zh-Hans + en Zapformer-Nano (12.16M params, ~8.3 MiB TZF7 INT4g64+INT8)"
                    .to_owned(),
            model: ZapformerModelConfig {
                input_dim: 80,
                embed_channels: [16, 64, 128],
                encoder_dim: vec![128, 192, 256, 192],
                num_encoder_layers: vec![2, 2, 8, 2],
                downsampling_factor: vec![1, 2, 4, 2],
                output_downsampling_factor: 2,
                num_heads: vec![4, 4, 4, 4],
                query_head_dim: vec![32, 32, 32, 32],
                value_head_dim: vec![32, 32, 32, 32],
                pos_head_dim: vec![4, 4, 4, 4],
                feedforward_multiple: vec![4, 4, 3, 4],
                cnn_module_kernel: vec![31, 31, 0, 31],
                num_freqs: 64,
                causal: true,
                chunk_size: vec![16, 32, 64, -1],
                left_context_frames: vec![64, 128, 256, -1],
                export_chunk: 16,
                export_left_context: 128,
                vocab_size: 4096,
                shared_tokens: 32,
                decoder_dim: 256,
                joiner_dim: 256,
                context_size: 6,
                dec_conv2_k: 4,
                num_durations: 5,
                tdt_durations: vec![0, 1, 2, 3, 4],
                tied_output_embed: false,
                n_langs: 1,
                lang_code: "zh-en".to_owned(),
                lang_units: "char".to_owned(),
                first_block_all: 1,
                use_ctc: true,
            },
            quantization: QuantizationRecipeConfig {
                scheme: "int4_g64_int8".to_owned(),
                vq_scheme: "none".to_owned(),
                vq_k1: 256,
                vq_k2: 0,
                vq_group: 0,
                encoder_bits: 4,
                encoder_group: 64,
                proj_bits: 32,
                proj_group: 0,
                head_bits: 8,
                head_group: 0,
                target_tzf_gz_mib: 8.3,
            },
            training: TrainingRecipeConfig {
                stage1_steps: 60_000,
                stage2_kd_steps: 25_000,
                stage3_qat_steps: 15_000,
                batch_size: 32,
                grad_accum: 2,
                base_lr: 2e-3,
                qat_lr: 3e-4,
                weight_decay: 0.01,
                warmup_steps: 2000,
                grad_clip: 2.0,
                ctc_weight: 0.25,
                tdt_fastemit_lambda: 0.001,
                tdt_sigma: 0.0,
            },
            qat_mode: QatMode::Int4Group64,
            steps: 60_000,
            min_lr_ratio: 0.1,
            log_every: 50,
            save_every: 2000,
            seed: 42,
            out_dir: PathBuf::from("runs/zapformer_nano_8m"),
            init_weights: None,
            prune_range: 16,
            bf16: false,
            real_mic_aug: false,
            enc_kd_weight: 1.0,
            qat_steps: 0,
            export_tzf: None,
        }
    }

    /// Built-in preset matching `models/tinyasr/recipes/zapformer_micro_vq_4m.json` (`TZF8` 2-bit 4D-VQ).
    #[must_use]
    pub fn preset_micro_vq_4m() -> Self {
        Self {
            name: "zapformer_micro_vq_4m".to_owned(),
            format: "TZF8".to_owned(),
            description: "Bilingual zh-Hans + en Zapformer-Micro-VQ (10.37M params, ~4.1 MiB TZF8 2-bit 4D-VQ + Weight Tying)"
                .to_owned(),
            model: ZapformerModelConfig {
                input_dim: 80,
                embed_channels: [16, 32, 64],
                encoder_dim: vec![128, 192, 256, 192],
                num_encoder_layers: vec![2, 2, 8, 2],
                downsampling_factor: vec![1, 2, 4, 2],
                output_downsampling_factor: 2,
                num_heads: vec![4, 4, 4, 4],
                query_head_dim: vec![32, 32, 32, 32],
                value_head_dim: vec![32, 32, 32, 32],
                pos_head_dim: vec![4, 4, 4, 4],
                feedforward_multiple: vec![4, 4, 3, 4],
                cnn_module_kernel: vec![31, 31, 0, 31],
                num_freqs: 64,
                causal: true,
                chunk_size: vec![16, 32, 64, -1],
                left_context_frames: vec![64, 128, 256, -1],
                export_chunk: 16,
                export_left_context: 128,
                vocab_size: 3584,
                shared_tokens: 32,
                decoder_dim: 192,
                joiner_dim: 192,
                context_size: 6,
                dec_conv2_k: 4,
                num_durations: 5,
                tdt_durations: vec![0, 1, 2, 3, 4],
                tied_output_embed: true,
                n_langs: 1,
                lang_code: "zh-en".to_owned(),
                lang_units: "char".to_owned(),
                first_block_all: 1,
                use_ctc: true,
            },
            quantization: QuantizationRecipeConfig {
                scheme: "vq2b_int4head".to_owned(),
                vq_scheme: "micro_vq2b".to_owned(),
                vq_k1: 256,
                vq_k2: 0,
                vq_group: 0,
                encoder_bits: 2,
                encoder_group: 0,
                proj_bits: 8,
                proj_group: 64,
                head_bits: 4,
                head_group: 64,
                target_tzf_gz_mib: 4.1,
            },
            training: TrainingRecipeConfig {
                stage1_steps: 60_000,
                stage2_kd_steps: 30_000,
                stage3_qat_steps: 25_000,
                batch_size: 32,
                grad_accum: 2,
                base_lr: 2e-3,
                qat_lr: 2.5e-4,
                weight_decay: 0.01,
                warmup_steps: 2000,
                grad_clip: 2.0,
                ctc_weight: 0.25,
                tdt_fastemit_lambda: 0.001,
                tdt_sigma: 0.0,
            },
            qat_mode: QatMode::Vq4d2Bit,
            steps: 60_000,
            min_lr_ratio: 0.1,
            log_every: 50,
            save_every: 2000,
            seed: 42,
            out_dir: PathBuf::from("runs/zapformer_micro_vq_4m"),
            init_weights: None,
            prune_range: 16,
            bf16: false,
            real_mic_aug: false,
            enc_kd_weight: 1.0,
            qat_steps: 0,
            export_tzf: None,
        }
    }

    /// Built-in preset matching `models/tinyasr/recipes/zapformer_micro_rvq_4m.json` (`TZF8` 3-bit 4D-RVQ).
    #[must_use]
    pub fn preset_micro_rvq_4m() -> Self {
        Self {
            name: "zapformer_micro_rvq_4m".to_owned(),
            format: "TZF8".to_owned(),
            description: "Bilingual zh-Hans + en Zapformer-Micro-RVQ (7.82M params, ~4.2 MiB TZF8 3-bit 4D-RVQ + Weight Tying)"
                .to_owned(),
            model: ZapformerModelConfig {
                input_dim: 80,
                embed_channels: [16, 32, 64],
                encoder_dim: vec![128, 128, 256, 128],
                num_encoder_layers: vec![2, 2, 7, 2],
                downsampling_factor: vec![1, 2, 4, 2],
                output_downsampling_factor: 2,
                num_heads: vec![4, 4, 4, 4],
                query_head_dim: vec![24, 24, 32, 24],
                value_head_dim: vec![24, 24, 32, 24],
                pos_head_dim: vec![4, 4, 4, 4],
                feedforward_multiple: vec![4, 4, 3, 4],
                cnn_module_kernel: vec![31, 31, 0, 31],
                num_freqs: 64,
                causal: true,
                chunk_size: vec![16, 32, 64, -1],
                left_context_frames: vec![64, 128, 256, -1],
                export_chunk: 16,
                export_left_context: 128,
                vocab_size: 3584,
                shared_tokens: 32,
                decoder_dim: 192,
                joiner_dim: 192,
                context_size: 6,
                dec_conv2_k: 4,
                num_durations: 5,
                tdt_durations: vec![0, 1, 2, 3, 4],
                tied_output_embed: true,
                n_langs: 1,
                lang_code: "zh-en".to_owned(),
                lang_units: "char".to_owned(),
                first_block_all: 1,
                use_ctc: true,
            },
            quantization: QuantizationRecipeConfig {
                scheme: "rvq3b_int4head".to_owned(),
                vq_scheme: "micro_rvq3b".to_owned(),
                vq_k1: 256,
                vq_k2: 16,
                vq_group: 0,
                encoder_bits: 3,
                encoder_group: 0,
                proj_bits: 8,
                proj_group: 64,
                head_bits: 4,
                head_group: 64,
                target_tzf_gz_mib: 4.2,
            },
            training: TrainingRecipeConfig {
                stage1_steps: 60_000,
                stage2_kd_steps: 30_000,
                stage3_qat_steps: 25_000,
                batch_size: 32,
                grad_accum: 2,
                base_lr: 2e-3,
                qat_lr: 2.5e-4,
                weight_decay: 0.01,
                warmup_steps: 2000,
                grad_clip: 2.0,
                ctc_weight: 0.25,
                tdt_fastemit_lambda: 0.001,
                tdt_sigma: 0.0,
            },
            qat_mode: QatMode::Rvq4d3Bit,
            steps: 60_000,
            min_lr_ratio: 0.1,
            log_every: 50,
            save_every: 2000,
            seed: 42,
            out_dir: PathBuf::from("runs/zapformer_micro_rvq_4m"),
            init_weights: None,
            prune_range: 16,
            bf16: false,
            real_mic_aug: false,
            enc_kd_weight: 1.0,
            qat_steps: 0,
            export_tzf: None,
        }
    }

    /// Official 5,416-vocab bilingual `TinyASR-Micro-4M` preset (`~9.8M` params, tied head,
    /// `~4.0 MiB` `TZF8` 3-bit 4D-RVQ) aligned 1:1 with `distill_from_tinyasr.py --student micro4m`.
    #[must_use]
    pub fn preset_micro_4m_bilingual() -> Self {
        Self {
            name: "tinyasr_micro_4m".to_owned(),
            format: "TZF8".to_owned(),
            description: "Bilingual zh-Hans + en TinyASR-Micro-4M (9.8M params, 5416 Official TinyASR vocab, ~4.0 MiB TZF8 3-bit 4D-RVQ + Weight Tying)"
                .to_owned(),
            model: ZapformerModelConfig {
                input_dim: 80,
                embed_channels: [16, 32, 64],
                encoder_dim: vec![128, 160, 224, 160],
                num_encoder_layers: vec![2, 2, 6, 2],
                downsampling_factor: vec![1, 2, 4, 2],
                output_downsampling_factor: 2,
                num_heads: vec![4, 4, 4, 4],
                query_head_dim: vec![32, 32, 32, 32],
                value_head_dim: vec![32, 32, 32, 32],
                pos_head_dim: vec![4, 4, 4, 4],
                feedforward_multiple: vec![4, 4, 3, 4],
                cnn_module_kernel: vec![31, 31, 0, 31],
                num_freqs: 64,
                causal: true,
                chunk_size: vec![16, 32, 64, -1],
                left_context_frames: vec![64, 128, 256, -1],
                export_chunk: 16,
                export_left_context: 128,
                vocab_size: 5416,
                shared_tokens: 0,
                decoder_dim: 192,
                joiner_dim: 192,
                context_size: 6,
                dec_conv2_k: 4,
                num_durations: 5,
                tdt_durations: vec![0, 1, 2, 3, 4],
                tied_output_embed: true,
                n_langs: 1,
                lang_code: "zh-Hans".to_owned(),
                lang_units: "char".to_owned(),
                first_block_all: 1,
                use_ctc: true,
            },
            quantization: QuantizationRecipeConfig {
                scheme: "rvq3b_int4head".to_owned(),
                vq_scheme: "micro_rvq3b".to_owned(),
                vq_k1: 256,
                vq_k2: 16,
                vq_group: 0,
                encoder_bits: 3,
                encoder_group: 0,
                proj_bits: 8,
                proj_group: 64,
                head_bits: 4,
                head_group: 64,
                target_tzf_gz_mib: 4.0,
            },
            training: TrainingRecipeConfig {
                stage1_steps: 30_000,
                stage2_kd_steps: 0,
                stage3_qat_steps: 10_000,
                batch_size: 32,
                grad_accum: 1,
                base_lr: 1.8e-3,
                qat_lr: 3e-4,
                weight_decay: 0.01,
                warmup_steps: 1200,
                grad_clip: 2.0,
                ctc_weight: 0.5,
                tdt_fastemit_lambda: 0.005,
                tdt_sigma: 0.0,
            },
            qat_mode: QatMode::Rvq4d3Bit,
            steps: 30_000,
            min_lr_ratio: 0.05,
            log_every: 20,
            save_every: 5000,
            seed: 42,
            out_dir: PathBuf::from("runs/tinyasr_micro_4m"),
            init_weights: None,
            prune_range: 16,
            bf16: true,
            real_mic_aug: true,
            enc_kd_weight: 1.0,
            qat_steps: 10_000,
            export_tzf: None,
        }
    }
}

fn default_input_dim() -> usize {
    80
}
fn default_embed_channels() -> [usize; 3] {
    [16, 64, 128]
}
fn default_output_ds() -> usize {
    2
}
fn default_num_freqs() -> usize {
    64
}
fn default_true() -> bool {
    true
}
fn default_chunk_sizes() -> Vec<i32> {
    vec![16, 32, 64, -1]
}
fn default_left_contexts() -> Vec<i32> {
    vec![64, 128, 256, -1]
}
fn default_export_chunk() -> usize {
    16
}
fn default_export_left_context() -> usize {
    128
}
fn default_shared_tokens() -> usize {
    32
}
fn default_context_size() -> usize {
    6
}
fn default_dec_conv2_k() -> usize {
    4
}
fn default_num_durations() -> usize {
    5
}
fn default_tdt_durations() -> Vec<u32> {
    vec![0, 1, 2, 3, 4]
}
fn default_n_langs() -> usize {
    1
}
fn default_lang_code() -> String {
    "zh-en".to_owned()
}
fn default_lang_units() -> String {
    "char".to_owned()
}
fn default_first_block_all() -> i32 {
    1
}
fn default_fp32() -> String {
    "fp32".to_owned()
}
fn default_none_str() -> String {
    "none".to_owned()
}
fn default_vq_k1() -> usize {
    256
}
fn default_32() -> u32 {
    32
}
fn default_stage1_steps() -> usize {
    60_000
}
fn default_batch_size() -> usize {
    32
}
fn default_grad_accum() -> usize {
    1
}
fn default_base_lr() -> f32 {
    2e-3
}
fn default_qat_lr() -> f32 {
    3e-4
}
fn default_weight_decay() -> f32 {
    0.01
}
fn default_warmup_steps() -> usize {
    2000
}
fn default_grad_clip() -> f32 {
    2.0
}
fn default_ctc_weight() -> f32 {
    0.25
}
fn default_fastemit() -> f32 {
    0.001
}
fn default_name() -> String {
    "zapformer".to_owned()
}
fn default_format() -> String {
    "TZF7".to_owned()
}
fn default_min_lr_ratio() -> f32 {
    0.1
}
fn default_log_every() -> usize {
    50
}
fn default_save_every() -> usize {
    2000
}
fn default_seed() -> u64 {
    42
}
fn default_out_dir() -> PathBuf {
    PathBuf::from("runs/zapformer")
}
fn default_prune_range() -> usize {
    16
}
fn default_enc_kd_weight() -> f32 {
    1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_all_three_official_recipes() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../recipes");
        let nano = ZapformerTrainConfig::from_recipe_file(&root.join("zapformer_nano_8m.json"))?;
        assert_eq!(nano.format, "TZF7");
        assert_eq!(nano.qat_mode, QatMode::Int4Group64);
        assert_eq!(nano.model.embed_channels, [16, 64, 128]);
        assert!(!nano.model.tied_output_embed);

        let vq = ZapformerTrainConfig::from_recipe_file(&root.join("zapformer_micro_vq_4m.json"))?;
        assert_eq!(vq.format, "TZF8");
        assert_eq!(vq.qat_mode, QatMode::Vq4d2Bit);
        assert_eq!(vq.model.embed_channels, [16, 32, 64]);
        assert!(vq.model.tied_output_embed);

        let rvq =
            ZapformerTrainConfig::from_recipe_file(&root.join("zapformer_micro_rvq_4m.json"))?;
        assert_eq!(rvq.format, "TZF8");
        assert_eq!(rvq.qat_mode, QatMode::Rvq4d3Bit);
        assert_eq!(rvq.quantization.vq_k2, 16);
        assert!(rvq.model.tied_output_embed);
        Ok(())
    }

    #[test]
    fn builtin_presets_validate() -> Result<()> {
        ZapformerTrainConfig::preset_tiny_smoke().model.validate()?;
        ZapformerTrainConfig::preset_nano_8m().model.validate()?;
        ZapformerTrainConfig::preset_micro_vq_4m()
            .model
            .validate()?;
        ZapformerTrainConfig::preset_micro_rvq_4m()
            .model
            .validate()?;
        ZapformerTrainConfig::preset_micro_4m_bilingual()
            .model
            .validate()?;
        Ok(())
    }
}
