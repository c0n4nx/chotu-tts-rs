//! Pure-Rust GPU `TinyASR` Zapformer v10 + TDT + CTC + 4D-VQ QAT trainer CLI:
//! `smoke-test`, `train`, `export`.
#![forbid(unsafe_code)]

use std::{path::PathBuf, sync::Arc};

use clap::{Parser, Subcommand, ValueEnum};
use tensa_audio_train::{AudioTrainError, Result};
use tensa_cpu::CpuContext;
use tensa_tensor::Device;
use tinyasr_train::{
    AsrVocab, ExportFormat, OfficialPruneScheme, QatMode, TeacherEncCache, TzfExportOptions,
    ZapformerModel, ZapformerTrainConfig, ZipformerTrainConfig, ZipformerV9aConfig,
    ZipformerV9aModel, export_model_to_tzf, export_zipformer_to_tzf, load_asr_checkpoint,
    load_fbank_mmap_dataset, load_manifest_jsonl, load_zipformer_checkpoint,
    prune_official_tinyasr, run_smoke_test, run_zipformer_smoke_test, train_zapformer,
    train_zapformer_mmap, train_zipformer_mmap,
};
use tracing::info;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum PresetArg {
    TinySmoke,
    Nano8m,
    MicroVq4m,
    MicroRvq4m,
    Micro4mBilingual,
    /// Native pure-Rust `Zipformer v9a` (`TinyASR-Zip-7M`, 5,416 vocab, ~6.4 MiB 3-bit 4D-RVQ).
    Zip7m,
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
    name = "tinyasr-train",
    about = "Pure-Rust GPU Zapformer v10 & Zipformer v9a + TDT + CTC + EncKD + 4D-VQ QAT ASR trainer powered by tensa 0.20.1"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Runs CPU & GPU end-to-end smoke test (FP32, INT4g64 QAT, 4D-VQ/RVQ QAT, TZF7/TZF8 reload).
    SmokeTest,

    /// Trains a Zapformer v10 + Pruned TDT + CTC (+ optional Offline Teacher EncKD & Stage-2 QAT)
    /// model over either a JSONL audio manifest or a shared float16 memmap Fbank cache.
    Train {
        /// Optional recipe JSON file (e.g. `models/tinyasr/recipes/zapformer_nano_8m.json`).
        #[arg(long)]
        recipe: Option<PathBuf>,
        /// Built-in preset when `--recipe` is omitted.
        #[arg(long, value_enum, default_value_t = PresetArg::Nano8m)]
        preset: PresetArg,
        /// Input JSONL manifest (`{"audio": "...", "text": "..."}`). Mutually exclusive with `--fbank-cache`.
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Shared float16 memmap Fbank cache directory (`index.json` + `train_fbank.f16`).
        #[arg(long)]
        fbank_cache: Option<PathBuf>,
        /// Optional offline Official-Teacher encoder output cache (`teacher_enc_index.json` + `train_teacher_enc.f16`).
        #[arg(long)]
        teacher_enc_cache: Option<PathBuf>,
        /// Vocabulary JSON file (`tokens.json`).
        #[arg(long)]
        vocab: PathBuf,
        /// Output directory for `.safetensors` checkpoints.
        #[arg(long, default_value = "runs/tinyasr")]
        out_dir: PathBuf,
        /// Override Stage-1 optimization steps.
        #[arg(long)]
        steps: Option<usize>,
        /// Optional Stage-2 QAT steps run automatically after Stage-1 (`0` disables Stage-2).
        #[arg(long)]
        qat_steps: Option<usize>,
        /// Override mini-batch size.
        #[arg(long)]
        batch_size: Option<usize>,
        /// Override Stage-1 learning rate.
        #[arg(long)]
        lr: Option<f32>,
        /// Override Stage-2 QAT learning rate.
        #[arg(long)]
        qat_lr: Option<f32>,
        /// Override QAT mode (`none`, `int4-group64`, `vq4d2-bit`, `rvq4d3-bit`).
        #[arg(long, value_enum)]
        qat: Option<QatMode>,
        /// Pruned TDT joiner symbol window width (`0` = full lattice, default `16`).
        #[arg(long)]
        prune_range: Option<usize>,
        /// Enable BF16 Tensor Core autocast (`tensa_core::amp::AutocastPolicy::Bf16`).
        #[arg(long)]
        bf16: Option<bool>,
        /// Enable real-microphone acoustic augmentation (reverb, colored noise, gain, EQ, SpecAugment).
        #[arg(long)]
        real_mic_aug: Option<bool>,
        /// Offline Teacher encoder KD weight (default `1.0` when `--teacher-enc-cache` is set).
        #[arg(long)]
        enc_kd_weight: Option<f32>,
        /// Optional warm-start `.safetensors` checkpoint.
        #[arg(long)]
        init_weights: Option<PathBuf>,
        /// Optional direct `TZF7`/`TZF8` export path written & clean-room verified after training.
        #[arg(long)]
        export_tzf: Option<PathBuf>,
        /// Compute backend (`auto`, `cpu`, `metal`, `cuda`).
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        /// Log & `@@colt-metric` interval in steps.
        #[arg(long, default_value_t = 20)]
        log_every: usize,
        /// Checkpoint save interval in steps.
        #[arg(long, default_value_t = 2000)]
        save_every: usize,
        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },

    /// Exports a trained `.safetensors` checkpoint directly to `TZF7` or `TZF8` and verifies
    /// clean-room reload with `tinyasr-core`.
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

    /// Prunes & compresses an Official `TelegramMessenger/TinyASR` `zh` checkpoint directory
    /// (`runtime_config.json`, `tokens.json`, `model.dequantized.safetensors`) to `TZF8`.
    PruneOfficial {
        /// Directory containing Official TinyASR `zh` checkpoint files.
        #[arg(long)]
        ckpt_dir: PathBuf,
        /// Output `.tzf` archive path.
        #[arg(long)]
        out: PathBuf,
        /// Compression scheme (`rvq3b`, `mixed23b`, `vq2b`, `int4g64`).
        #[arg(long, value_enum, default_value_t = OfficialPruneScheme::Rvq3b)]
        scheme: OfficialPruneScheme,
        /// 4D K-Means iterations per quantized matrix.
        #[arg(long, default_value_t = 12)]
        kmeans_iters: usize,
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
            PresetArg::Micro4mBilingual | PresetArg::Zip7m => {
                ZapformerTrainConfig::preset_micro_4m_bilingual()
            }
        })
    }
}

fn run() -> Result<bool> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::SmokeTest => {
            let rep = run_smoke_test()?;
            let (zip_fp32, zip_qat, zip_tzf8_bytes) = run_zipformer_smoke_test()?;
            info!(
                backends = ?rep.backends,
                fp32_loss = rep.fp32_loss,
                int4_qat_loss = rep.int4_qat_loss,
                vq2_qat_loss = rep.vq2_qat_loss,
                rvq3_qat_loss = rep.rvq3_qat_loss,
                tzf7_bytes = rep.tzf7_bytes,
                tzf8_vq_bytes = rep.tzf8_vq_bytes,
                tzf8_rvq_bytes = rep.tzf8_rvq_bytes,
                zip_fp32,
                zip_qat,
                zip_tzf8_bytes,
                "smoke-test passed (Zapformer v10 + Zipformer v9a)"
            );
            Ok(false)
        }
        Command::Train {
            recipe,
            preset,
            manifest,
            fbank_cache,
            teacher_enc_cache,
            vocab,
            out_dir,
            steps,
            qat_steps,
            batch_size,
            lr,
            qat_lr,
            qat,
            prune_range,
            bf16,
            real_mic_aug,
            enc_kd_weight,
            init_weights,
            export_tzf,
            device,
            log_every,
            save_every,
            seed,
        } => {
            if recipe.is_none() && preset == PresetArg::Zip7m {
                let cache_dir = fbank_cache.ok_or_else(|| {
                    AudioTrainError::InvalidArg(
                        "--preset zip7m requires --fbank-cache <dir>".to_owned(),
                    )
                })?;
                let mut zcfg = ZipformerTrainConfig::tinyasr_zip_7m_default();
                zcfg.out_dir = out_dir;
                zcfg.log_every = log_every;
                zcfg.save_every = save_every;
                zcfg.seed = seed;
                zcfg.init_weights = init_weights;
                if let Some(s) = steps {
                    zcfg.steps = s;
                }
                if let Some(qs) = qat_steps {
                    zcfg.qat_steps = qs;
                }
                if let Some(bs) = batch_size {
                    zcfg.batch_size = bs;
                }
                if let Some(q) = qat {
                    zcfg.qat_mode = q;
                }
                if let Some(v) = lr {
                    zcfg.lr = v;
                }
                if let Some(v) = qat_lr {
                    zcfg.qat_lr = v;
                }
                if let Some(pr) = prune_range {
                    zcfg.prune_range = pr;
                }
                if let Some(b) = bf16 {
                    zcfg.bf16 = b;
                }
                if let Some(a) = real_mic_aug {
                    zcfg.real_mic_aug = a;
                }
                if let Some(w) = enc_kd_weight {
                    zcfg.enc_kd_weight = w;
                }
                if let Some(out) = export_tzf {
                    zcfg.export_tzf = Some(out);
                }

                let vocab_tbl = AsrVocab::from_json_file(&vocab)?;
                if vocab_tbl.len() != zcfg.model.vocab_size {
                    return Err(AudioTrainError::InvalidArg(format!(
                        "vocab size ({}) does not match zip7m model.vocab_size ({})",
                        vocab_tbl.len(),
                        zcfg.model.vocab_size
                    )));
                }
                let teacher_cache = match teacher_enc_cache {
                    Some(ref dir) => Some(TeacherEncCache::open(dir)?),
                    None => None,
                };
                let ds = load_fbank_mmap_dataset(&cache_dir, &vocab_tbl)?;
                let rep = match device {
                    DeviceArg::Cpu => {
                        let dev = Device::new(Arc::new(CpuContext::new()))?;
                        train_zipformer_mmap(
                            &dev,
                            &zcfg,
                            &ds,
                            teacher_cache.as_ref(),
                            Some(&vocab_tbl.pieces),
                        )?
                    }
                    #[cfg(feature = "cuda")]
                    DeviceArg::Cuda | DeviceArg::Auto => {
                        let dev = Device::new(Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?))?;
                        train_zipformer_mmap(
                            &dev,
                            &zcfg,
                            &ds,
                            teacher_cache.as_ref(),
                            Some(&vocab_tbl.pieces),
                        )?
                    }
                    #[cfg(all(target_os = "macos", feature = "cuda"))]
                    DeviceArg::Metal => {
                        let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
                        train_zipformer_mmap(
                            &dev,
                            &zcfg,
                            &ds,
                            teacher_cache.as_ref(),
                            Some(&vocab_tbl.pieces),
                        )?
                    }
                    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
                    DeviceArg::Metal | DeviceArg::Auto => {
                        let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
                        train_zipformer_mmap(
                            &dev,
                            &zcfg,
                            &ds,
                            teacher_cache.as_ref(),
                            Some(&vocab_tbl.pieces),
                        )?
                    }
                    #[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
                    DeviceArg::Auto => {
                        let dev = Device::new(Arc::new(CpuContext::new()))?;
                        train_zipformer_mmap(
                            &dev,
                            &zcfg,
                            &ds,
                            teacher_cache.as_ref(),
                            Some(&vocab_tbl.pieces),
                        )?
                    }
                };
                info!(
                    arch = "zipformer_v9a",
                    steps = rep.steps,
                    final_loss = rep.final_loss,
                    enc_kd = rep.final_enc_kd_loss,
                    preempted = rep.preempted,
                    checkpoint = %rep.final_checkpoint.display(),
                    "ZipformerV9a training complete"
                );
                return Ok(rep.preempted);
            }

            let mut cfg = load_config(recipe.as_ref(), preset)?;
            cfg.out_dir = out_dir;
            cfg.log_every = log_every;
            cfg.save_every = save_every;
            cfg.seed = seed;
            cfg.init_weights = init_weights;
            if let Some(s) = steps {
                cfg.steps = s;
            }
            if let Some(qs) = qat_steps {
                cfg.qat_steps = qs;
            }
            if let Some(bs) = batch_size {
                cfg.training.batch_size = bs;
            }
            if let Some(q) = qat {
                cfg.qat_mode = q;
            }
            if let Some(v) = lr {
                if cfg.qat_steps > 0 || cfg.qat_mode == QatMode::None {
                    cfg.training.base_lr = v;
                } else {
                    cfg.training.qat_lr = v;
                }
            }
            if let Some(v) = qat_lr {
                cfg.training.qat_lr = v;
            }
            if let Some(pr) = prune_range {
                cfg.prune_range = pr;
            }
            if let Some(b) = bf16 {
                cfg.bf16 = b;
            }
            if let Some(a) = real_mic_aug {
                cfg.real_mic_aug = a;
            }
            if let Some(w) = enc_kd_weight {
                cfg.enc_kd_weight = w;
            }
            if let Some(out) = export_tzf {
                cfg.export_tzf = Some(out);
            }

            let vocab_tbl = AsrVocab::from_json_file(&vocab)?;
            if vocab_tbl.len() != cfg.model.vocab_size {
                return Err(AudioTrainError::InvalidArg(format!(
                    "vocab size ({}) does not match model.vocab_size ({})",
                    vocab_tbl.len(),
                    cfg.model.vocab_size
                )));
            }

            let teacher_cache = match teacher_enc_cache {
                Some(ref dir) => Some(TeacherEncCache::open(dir)?),
                None => None,
            };

            let rep = match (fbank_cache, manifest) {
                (Some(cache_dir), None) => {
                    let ds = load_fbank_mmap_dataset(&cache_dir, &vocab_tbl)?;
                    match device {
                        DeviceArg::Cpu => {
                            let dev = Device::new(Arc::new(CpuContext::new()))?;
                            train_zapformer_mmap(
                                &dev,
                                &cfg,
                                &ds,
                                teacher_cache.as_ref(),
                                Some(&vocab_tbl.pieces),
                            )?
                        }
                        #[cfg(feature = "cuda")]
                        DeviceArg::Cuda | DeviceArg::Auto => {
                            let dev =
                                Device::new(Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?))?;
                            train_zapformer_mmap(
                                &dev,
                                &cfg,
                                &ds,
                                teacher_cache.as_ref(),
                                Some(&vocab_tbl.pieces),
                            )?
                        }
                        #[cfg(all(target_os = "macos", feature = "cuda"))]
                        DeviceArg::Metal => {
                            let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
                            train_zapformer_mmap(
                                &dev,
                                &cfg,
                                &ds,
                                teacher_cache.as_ref(),
                                Some(&vocab_tbl.pieces),
                            )?
                        }
                        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
                        DeviceArg::Metal | DeviceArg::Auto => {
                            let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
                            train_zapformer_mmap(
                                &dev,
                                &cfg,
                                &ds,
                                teacher_cache.as_ref(),
                                Some(&vocab_tbl.pieces),
                            )?
                        }
                        #[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
                        DeviceArg::Auto => {
                            let dev = Device::new(Arc::new(CpuContext::new()))?;
                            train_zapformer_mmap(
                                &dev,
                                &cfg,
                                &ds,
                                teacher_cache.as_ref(),
                                Some(&vocab_tbl.pieces),
                            )?
                        }
                    }
                }
                (None, Some(manifest_path)) => {
                    let samples = load_manifest_jsonl(&manifest_path, &vocab_tbl)?;
                    match device {
                        DeviceArg::Cpu => {
                            let dev = Device::new(Arc::new(CpuContext::new()))?;
                            train_zapformer(&dev, &cfg, &samples)?
                        }
                        #[cfg(feature = "cuda")]
                        DeviceArg::Cuda | DeviceArg::Auto => {
                            let dev =
                                Device::new(Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?))?;
                            train_zapformer(&dev, &cfg, &samples)?
                        }
                        #[cfg(all(target_os = "macos", feature = "cuda"))]
                        DeviceArg::Metal => {
                            let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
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
                    }
                }
                _ => {
                    return Err(AudioTrainError::InvalidArg(
                        "specify exactly one of --manifest <jsonl> or --fbank-cache <dir>"
                            .to_owned(),
                    ));
                }
            };
            info!(
                steps = rep.steps,
                final_loss = rep.final_loss,
                enc_kd = rep.final_enc_kd_loss,
                preempted = rep.preempted,
                checkpoint = %rep.final_checkpoint.display(),
                "training complete"
            );
            Ok(rep.preempted)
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
            if recipe.is_none() && preset == PresetArg::Zip7m {
                let dev = Device::new(Arc::new(CpuContext::new()))?;
                let model = ZipformerV9aModel::new(&dev, ZipformerV9aConfig::tinyasr_zip_7m())?;
                let loaded = load_zipformer_checkpoint(&weights, &model, &dev)?;
                info!(loaded, path = %weights.display(), "loaded ZipformerV9a checkpoint for export");
                let pieces = match vocab {
                    Some(ref vp) => AsrVocab::from_json_file(vp)?.pieces,
                    None => Vec::new(),
                };
                let mut opts = TzfExportOptions::new(
                    ExportFormat::Tzf8,
                    qat.unwrap_or(QatMode::Rvq4d3Bit),
                    pieces,
                );
                if let Some(k1) = vq_k1 {
                    opts.vq_k1 = k1;
                }
                if let Some(k2) = vq_k2 {
                    opts.vq_k2 = k2;
                }
                if let Some(g) = vq_group {
                    opts.vq_group = g;
                }
                let rep = export_zipformer_to_tzf(&model, &out, &opts)?;
                info!(
                    out = %out.display(),
                    total_bytes = rep.total_bytes,
                    fp32 = rep.num_fp32_tensors,
                    int = rep.num_int_tensors,
                    vq = rep.num_vq_tensors,
                    verify_frames = rep.verify_frames,
                    "ZipformerV9a TZF8 export & clean-room reload verification succeeded"
                );
                return Ok(false);
            }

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
            Ok(false)
        }
        Command::PruneOfficial {
            ckpt_dir,
            out,
            scheme,
            kmeans_iters,
        } => {
            let rep = prune_official_tinyasr(&ckpt_dir, &out, scheme, kmeans_iters)?;
            info!(
                out = %out.display(),
                scheme = ?scheme,
                total_bytes = rep.total_bytes,
                fp32 = rep.num_fp32_tensors,
                int = rep.num_int_tensors,
                vq = rep.num_vq_tensors,
                verify_frames = rep.verify_frames,
                "Official TinyASR prune & TZF8 clean-room reload verification succeeded"
            );
            Ok(false)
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
        Ok(false) => std::process::ExitCode::SUCCESS,
        Ok(true) => std::process::ExitCode::from(75),
        Err(err) => {
            tracing::error!(error = %err, "tinyasr-train failed");
            std::process::ExitCode::FAILURE
        }
    }
}
