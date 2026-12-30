//! Pure-Rust GPU `Sona-ASR` Zapformer v10 + TDT + CTC + 4D-VQ QAT trainer CLI:
//! `smoke-test`, `train`, `export`.
#![forbid(unsafe_code)]

use std::{path::PathBuf, sync::Arc};

use clap::{Parser, Subcommand, ValueEnum};
use sona_asr_train::{
    AsrVocab, ExportFormat, QatMode, TzfExportOptions, ZapformerModel, ZapformerTrainConfig,
    export_model_to_tzf, load_asr_checkpoint, load_manifest_jsonl, run_smoke_test, train_zapformer,
};
use tensa_audio_train::{AudioTrainError, Result};
use tensa_cpu::CpuContext;
use tensa_tensor::Device;
use tracing::info;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum PresetArg {
    TinySmoke,
    Nano8m,
    MicroVq4m,
    MicroRvq4m,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum DeviceArg {
    Auto,
    Cpu,
    #[cfg(target_os = "macos")]
    Metal,
    #[cfg(feature = "cuda")]
    Cuda,
}

#[derive(Debug, Parser)]
#[command(
    name = "sona-asr-train",
    about = "Pure-Rust GPU Zapformer v10 + TDT + CTC + 4D-VQ QAT ASR trainer powered by tensa"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Runs CPU & GPU end-to-end smoke test (FP32, INT4g64 QAT, 4D-VQ/RVQ QAT, TZF7/TZF8 reload).
    SmokeTest,

    /// Trains a Zapformer v10 + TDT + CTC (+ optional QAT) model over a JSONL audio manifest.
    Train {
        /// Optional recipe JSON file (e.g. `models/sona-asr/recipes/zapformer_nano_8m.json`).
        #[arg(long)]
        recipe: Option<PathBuf>,
        /// Built-in preset when `--recipe` is omitted.
        #[arg(long, value_enum, default_value_t = PresetArg::Nano8m)]
        preset: PresetArg,
        /// Input JSONL manifest (`{"audio": "...", "text": "..."}`).
        #[arg(long)]
        manifest: PathBuf,
        /// Vocabulary JSON file (`tokens.json`).
        #[arg(long)]
        vocab: PathBuf,
        /// Output directory for `.safetensors` checkpoints.
        #[arg(long, default_value = "runs/sona_asr")]
        out_dir: PathBuf,
        /// Override total optimization steps.
        #[arg(long)]
        steps: Option<usize>,
        /// Override mini-batch size.
        #[arg(long)]
        batch_size: Option<usize>,
        /// Override learning rate.
        #[arg(long)]
        lr: Option<f32>,
        /// Override QAT mode (`none`, `int4-group64`, `vq4d2-bit`, `rvq4d3-bit`).
        #[arg(long, value_enum)]
        qat: Option<QatMode>,
        /// Optional warm-start `.safetensors` checkpoint.
        #[arg(long)]
        init_weights: Option<PathBuf>,
        /// Compute backend (`auto`, `cpu`, `metal`, `cuda`).
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        /// Log & `@@colt-metric` interval in steps.
        #[arg(long, default_value_t = 10)]
        log_every: usize,
        /// Checkpoint save interval in steps.
        #[arg(long, default_value_t = 500)]
        save_every: usize,
        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },

    /// Exports a trained `.safetensors` checkpoint directly to `TZF7` or `TZF8` and verifies
    /// clean-room reload with `sona-asr-core`.
    Export {
        /// Optional recipe JSON file matching the trained checkpoint.
        #[arg(long)]
        recipe: Option<PathBuf>,
        /// Built-in preset when `--recipe` is omitted.
        #[arg(long, value_enum, default_value_t = PresetArg::Nano8m)]
        preset: PresetArg,
        /// Trained `.safetensors` checkpoint path.
        #[arg(long)]
        weights: PathBuf,
        /// Optional vocabulary JSON file (`tokens.json`).
        #[arg(long)]
        vocab: Option<PathBuf>,
        /// Output `.tzf` archive path.
        #[arg(long)]
        out: PathBuf,
        /// Target binary format (`tzf7` or `tzf8`).
        #[arg(long, value_enum)]
        format: Option<ExportFormat>,
        /// Quantization mode for export (`none`, `int4-group64`, `vq4d2-bit`, `rvq4d3-bit`).
        #[arg(long, value_enum)]
        qat: Option<QatMode>,
        /// Stage-1 4D-VQ codebook size (`1..=256`).
        #[arg(long)]
        vq_k1: Option<usize>,
        /// Stage-2 4D-RVQ codebook size (`0` or `1..=16`).
        #[arg(long)]
        vq_k2: Option<usize>,
        /// 4D-VQ scaling group (`0` = per-row, else multiple of `4`).
        #[arg(long)]
        vq_group: Option<usize>,
    },
}

fn load_config(recipe: Option<&PathBuf>, preset: PresetArg) -> Result<ZapformerTrainConfig> {
    if let Some(path) = recipe {
        ZapformerTrainConfig::from_recipe_file(path)
    } else {
        Ok(match preset {
            PresetArg::TinySmoke => ZapformerTrainConfig::preset_tiny_smoke(),
            PresetArg::Nano8m => ZapformerTrainConfig::preset_nano_8m(),
            PresetArg::MicroVq4m => ZapformerTrainConfig::preset_micro_vq_4m(),
            PresetArg::MicroRvq4m => ZapformerTrainConfig::preset_micro_rvq_4m(),
        })
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::SmokeTest => {
            let rep = run_smoke_test()?;
            info!(
                backends = ?rep.backends,
                fp32_loss = rep.fp32_loss,
                int4_qat_loss = rep.int4_qat_loss,
                vq2_qat_loss = rep.vq2_qat_loss,
                rvq3_qat_loss = rep.rvq3_qat_loss,
                tzf7_bytes = rep.tzf7_bytes,
                tzf8_vq_bytes = rep.tzf8_vq_bytes,
                tzf8_rvq_bytes = rep.tzf8_rvq_bytes,
                "smoke-test passed"
            );
            Ok(())
        }
        Command::Train {
            recipe,
            preset,
            manifest,
            vocab,
            out_dir,
            steps,
            batch_size,
            lr,
            qat,
            init_weights,
            device,
            log_every,
            save_every,
            seed,
        } => {
            let mut cfg = load_config(recipe.as_ref(), preset)?;
            cfg.out_dir = out_dir;
            cfg.log_every = log_every;
            cfg.save_every = save_every;
            cfg.seed = seed;
            cfg.init_weights = init_weights;
            if let Some(s) = steps {
                cfg.steps = s;
            }
            if let Some(bs) = batch_size {
                cfg.training.batch_size = bs;
            }
            if let Some(q) = qat {
                cfg.qat_mode = q;
            }
            if let Some(v) = lr {
                if cfg.qat_mode == QatMode::None {
                    cfg.training.base_lr = v;
                } else {
                    cfg.training.qat_lr = v;
                }
            }

            let vocab_tbl = AsrVocab::from_json_file(&vocab)?;
            if vocab_tbl.len() != cfg.model.vocab_size {
                return Err(AudioTrainError::InvalidArg(format!(
                    "vocab size ({}) does not match model.vocab_size ({})",
                    vocab_tbl.len(),
                    cfg.model.vocab_size
                )));
            }
            let samples = load_manifest_jsonl(&manifest, &vocab_tbl)?;

            let rep = match device {
                DeviceArg::Cpu => {
                    let dev = Device::new(Arc::new(CpuContext::new()))?;
                    train_zapformer(&dev, &cfg, &samples)?
                }
                #[cfg(feature = "cuda")]
                DeviceArg::Cuda | DeviceArg::Auto => {
                    let dev = Device::new(Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?))?;
                    train_zapformer(&dev, &cfg, &samples)?
                }
                #[cfg(all(target_os = "macos", not(feature = "cuda")))]
                DeviceArg::Metal | DeviceArg::Auto => {
                    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
                    train_zapformer(&dev, &cfg, &samples)?
                }
                #[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
                DeviceArg::Auto => {
                    let dev = Device::new(Arc::new(CpuContext::new()))?;
                    train_zapformer(&dev, &cfg, &samples)?
                }
            };
            info!(
                steps = rep.steps,
                final_loss = rep.final_loss,
                checkpoint = %rep.final_checkpoint.display(),
                "training complete"
            );
            Ok(())
        }
        Command::Export {
            recipe,
            preset,
            weights,
            vocab,
            out,
            format,
            qat,
            vq_k1,
            vq_k2,
            vq_group,
        } => {
            let cfg = load_config(recipe.as_ref(), preset)?;
            let dev = Device::new(Arc::new(CpuContext::new()))?;
            let model = ZapformerModel::new(&dev, cfg.model.clone())?;
            let loaded = load_asr_checkpoint(&weights, &model, &dev)?;
            info!(loaded, path = %weights.display(), "loaded checkpoint for export");

            let qat_mode = qat.unwrap_or(cfg.qat_mode);
            let export_fmt = format.unwrap_or_else(|| {
                if cfg.format.eq_ignore_ascii_case("TZF8")
                    || cfg.model.tied_output_embed
                    || qat_mode.requires_tzf8()
                {
                    ExportFormat::Tzf8
                } else {
                    ExportFormat::Tzf7
                }
            });
            let pieces = match vocab {
                Some(ref vp) => AsrVocab::from_json_file(vp)?.pieces,
                None => Vec::new(),
            };
            let mut opts = TzfExportOptions::new(export_fmt, qat_mode, pieces);
            opts.vq_k1 = vq_k1.unwrap_or(cfg.quantization.vq_k1);
            opts.vq_k2 = vq_k2.unwrap_or(cfg.quantization.vq_k2);
            opts.vq_group = vq_group.unwrap_or(cfg.quantization.vq_group);

            let rep = export_model_to_tzf(&model, &out, &opts)?;
            info!(
                out = %out.display(),
                format = ?rep.format,
                total_bytes = rep.total_bytes,
                fp32 = rep.num_fp32_tensors,
                int = rep.num_int_tensors,
                vq = rep.num_vq_tensors,
                verify_frames = rep.verify_frames,
                "export and clean-room reload verification succeeded"
            );
            Ok(())
        }
    }
}

fn main() -> std::process::ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => {
            tracing::error!(error = %err, "sona-asr-train failed");
            std::process::ExitCode::FAILURE
        }
    }
}
