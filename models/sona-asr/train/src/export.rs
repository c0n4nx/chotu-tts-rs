//! Direct `TZF7` (FP32 / INT4g64+INT8) and `TZF8` (2-bit 4D-VQ / 3-bit 4D-RVQ + tied output
//! embedding + dynamic `encoder_embed` channels) exporter with clean-room `SonaAsrEngine`
//! reload validation.
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, fs, path::Path};

use clap::ValueEnum;
use sona_asr_core::{
    AsrDecodeOptions, AsrResult, SAMPLE_RATE, SonaAsrEngine, TzfVersion, TzfWriter,
};
use tensa_audio_train::{AudioTrainError, Result};
use tensa_tensor::PrimBackend;

use crate::{
    config::QatMode,
    model::{
        QatSpec, VqCodebookPair, ZapformerModel, classify_tensor_quant, kmeans_4d,
        normalize_4d_blocks,
    },
};

/// Output archive format for [`export_model_to_tzf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ExportFormat {
    /// Stock TinyASR-compatible `TZF7` (`FP32`, `INT8`, `INT4g64`).
    Tzf7,
    /// Extended `Sona-ASR` `TZF8` (`kind = 2` 4D-VQ/4D-RVQ, dynamic `encoder_embed`, tied head).
    Tzf8,
}

impl From<ExportFormat> for TzfVersion {
    fn from(value: ExportFormat) -> Self {
        match value {
            ExportFormat::Tzf7 => Self::Tzf7,
            ExportFormat::Tzf8 => Self::Tzf8,
        }
    }
}

/// Options controlling `TZF7` / `TZF8` export quantization and metadata.
#[derive(Debug, Clone)]
pub struct TzfExportOptions {
    /// Archive format (`Tzf7` or `Tzf8`).
    pub format: ExportFormat,
    /// Quantization scheme (`None` = FP32, `Int4Group64`, `Vq4d2Bit`, `Rvq4d3Bit`).
    pub qat_mode: QatMode,
    /// Stage-1 4D-VQ codebook size `K1` (`1..=256`).
    pub vq_k1: usize,
    /// Stage-2 4D-RVQ codebook size `K2` (`0` for 2-bit VQ, `16` for 3-bit RVQ).
    pub vq_k2: usize,
    /// 4D-VQ scaling group (`0` = per-row, else multiple of `4`).
    pub vq_group: usize,
    /// Fallback 4D K-Means iterations when a VQ matrix has no pre-trained QAT codebook.
    pub kmeans_iters: usize,
    /// Vocabulary pieces (`len == vocab_size`, index `0` = `"<blk>"`).
    pub pieces: Vec<String>,
}

impl TzfExportOptions {
    /// Builds default export options matching `format` and `qat_mode` with synthetic fallback pieces
    /// when `pieces` is empty.
    #[must_use]
    pub fn new(format: ExportFormat, qat_mode: QatMode, pieces: Vec<String>) -> Self {
        let vq_k2 = if qat_mode == QatMode::Rvq4d3Bit {
            16
        } else {
            0
        };
        Self {
            format,
            qat_mode,
            vq_k1: 256,
            vq_k2,
            vq_group: 0,
            kmeans_iters: 10,
            pieces,
        }
    }
}

/// Summary returned after exporting and validating a `TZF7` or `TZF8` archive.
#[derive(Debug, Clone)]
pub struct ExportReport {
    /// Archive format written.
    pub format: ExportFormat,
    /// Total serialized byte size.
    pub total_bytes: usize,
    /// Count of FP32 (`kind = 0`) tensors written.
    pub num_fp32_tensors: usize,
    /// Count of INT4/INT8 (`kind = 1`) tensors written.
    pub num_int_tensors: usize,
    /// Count of 4D-VQ/4D-RVQ (`kind = 2`) tensors written.
    pub num_vq_tensors: usize,
    /// Clean-room reload transcription check output.
    pub verify_frames: usize,
}

pub(crate) struct EncodedVq4d {
    pub(crate) c1: Vec<[f32; 4]>,
    pub(crate) c2: Vec<[f32; 4]>,
    pub(crate) idx1: Vec<u8>,
    pub(crate) idx2: Vec<u8>,
    pub(crate) scales: Vec<f32>,
}

pub(crate) fn encode_vq4d_tensor(
    data: &[f32],
    shape: (usize, usize),
    vq: (usize, usize, usize),
    codebook: Option<&VqCodebookPair>,
    kmeans_iters: usize,
) -> EncodedVq4d {
    let (rows, cols) = shape;
    let (k1, k2, group) = vq;
    let (blocks, scales) = normalize_4d_blocks(data, rows, cols, group);
    let c1 = if let Some(cb) = codebook
        && !cb.c1.is_empty()
    {
        cb.c1.clone()
    } else {
        kmeans_4d(&blocks, k1, kmeans_iters, 42, true)
    };

    let mut idx1 = Vec::with_capacity(blocks.len());
    for b in &blocks {
        let mut best_k = 0usize;
        let mut best_d = f32::INFINITY;
        for (ci, c) in c1.iter().enumerate() {
            let d = (b[0] - c[0]).powi(2)
                + (b[1] - c[1]).powi(2)
                + (b[2] - c[2]).powi(2)
                + (b[3] - c[3]).powi(2);
            if d < best_d {
                best_d = d;
                best_k = ci;
            }
        }
        idx1.push(best_k as u8);
    }

    if k2 == 0 {
        return EncodedVq4d {
            c1,
            c2: Vec::new(),
            idx1,
            idx2: Vec::new(),
            scales,
        };
    }

    let mut residuals = Vec::with_capacity(blocks.len());
    for (b, &i1) in blocks.iter().zip(&idx1) {
        let c = c1[i1 as usize];
        residuals.push([b[0] - c[0], b[1] - c[1], b[2] - c[2], b[3] - c[3]]);
    }

    let c2 = if let Some(cb) = codebook
        && !cb.c2.is_empty()
    {
        cb.c2.clone()
    } else {
        kmeans_4d(&residuals, k2, kmeans_iters.max(6), 43, true)
    };

    let mut idx2 = vec![0u8; blocks.len().div_ceil(2)];
    for (bi, r) in residuals.iter().enumerate() {
        let mut best_k = 0usize;
        let mut best_d = f32::INFINITY;
        for (ci, c) in c2.iter().enumerate() {
            let d = (r[0] - c[0]).powi(2)
                + (r[1] - c[1]).powi(2)
                + (r[2] - c[2]).powi(2)
                + (r[3] - c[3]).powi(2);
            if d < best_d {
                best_d = d;
                best_k = ci;
            }
        }
        let nib = (best_k as u8) & 0x0f;
        if (bi & 1) == 0 {
            idx2[bi >> 1] |= nib;
        } else {
            idx2[bi >> 1] |= nib << 4;
        }
    }

    EncodedVq4d {
        c1,
        c2,
        idx1,
        idx2,
        scales,
    }
}

/// Serializes a trained [`ZapformerModel`] into `TZF7` or `TZF8` bytes using
/// [`sona_asr_core::TzfWriter`].
///
/// # Errors
/// Returns [`AudioTrainError`] on incompatible format/config combinations or device read errors.
pub fn export_model_to_tzf_bytes<B: PrimBackend>(
    model: &ZapformerModel<B>,
    opts: &TzfExportOptions,
) -> Result<(Vec<u8>, ExportReport)> {
    let cfg = &model.cfg;
    if cfg.tied_output_embed && opts.format != ExportFormat::Tzf8 {
        return Err(AudioTrainError::InvalidArg(
            "tied_output_embed requires ExportFormat::Tzf8".to_owned(),
        ));
    }
    if opts.qat_mode.requires_tzf8() && opts.format != ExportFormat::Tzf8 {
        return Err(AudioTrainError::InvalidArg(format!(
            "QAT mode {:?} emits kind=2 4D-VQ tensors and requires ExportFormat::Tzf8",
            opts.qat_mode
        )));
    }

    let mut w = TzfWriter::new(TzfVersion::from(opts.format));
    let ns = cfg.encoder_dim.len();
    w.add_cfg("arch", 1);
    w.add_cfg("n_stacks", ns as i32);
    w.add_cfg(
        "output_downsampling_factor",
        cfg.output_downsampling_factor as i32,
    );
    w.add_cfg("left_context", cfg.export_left_context as i32);
    w.add_cfg("chunk", cfg.export_chunk as i32);
    w.add_cfg("context", cfg.context_size as i32);
    w.add_cfg("dec_conv2_k", cfg.dec_conv2_k as i32);
    w.add_cfg("n_langs", cfg.n_langs as i32);
    w.add_cfg("shared", cfg.shared_tokens as i32);
    w.add_cfg(
        "lang_size",
        cfg.vocab_size.saturating_sub(cfg.shared_tokens) as i32,
    );
    w.add_cfg("first_block_all", cfg.first_block_all);

    for s in 0..ns {
        w.add_cfg(format!("encoder_dim.{s}"), cfg.encoder_dim[s] as i32);
        w.add_cfg(
            format!("num_encoder_layers.{s}"),
            cfg.num_encoder_layers[s] as i32,
        );
        w.add_cfg(
            format!("downsampling_factor.{s}"),
            cfg.downsampling_factor[s] as i32,
        );
        w.add_cfg(format!("num_heads.{s}"), cfg.num_heads[s] as i32);
        w.add_cfg(format!("query_head_dim.{s}"), cfg.query_head_dim[s] as i32);
        w.add_cfg(format!("value_head_dim.{s}"), cfg.value_head_dim[s] as i32);
        w.add_cfg(format!("pos_head_dim.{s}"), cfg.pos_head_dim[s] as i32);
        w.add_cfg(
            format!("cnn_module_kernel.{s}"),
            cfg.cnn_module_kernel[s] as i32,
        );
    }

    if opts.format == ExportFormat::Tzf8 {
        w.add_cfg("embed_c1", cfg.embed_channels[0] as i32);
        w.add_cfg("embed_c2", cfg.embed_channels[1] as i32);
        w.add_cfg("embed_c3", cfg.embed_channels[2] as i32);
        if cfg.tied_output_embed {
            w.add_cfg("tied_output_embed", 1);
        }
    }

    w.add_text("arch", "zapformer");
    w.add_text("lang.0", &cfg.lang_code);
    w.add_text("lang.0.units", &cfg.lang_units);
    w.add_text("lang.0.full_stop", "。");
    w.add_text("lang.0.ends", "。？！");
    w.add_text("lang.0.trim", "，、；：");

    let state = model.state_tensors();
    let codebooks: BTreeMap<String, VqCodebookPair> = model.vq_codebooks()?;

    let mut num_fp32_tensors = 0usize;
    let mut num_int_tensors = 0usize;
    let mut num_vq_tensors = 0usize;

    for (name, param) in &state {
        if name.starts_with("ctc_head.") {
            continue;
        }
        if cfg.tied_output_embed && name == "joiner.output_linear.weight" {
            continue;
        }
        let t = param.data();
        let shape = t.dims().to_vec();
        let data = t.to_vec_f32()?;
        let spec = classify_tensor_quant(
            name,
            &shape,
            opts.qat_mode,
            opts.vq_k1,
            opts.vq_k2,
            opts.vq_group,
        );

        match spec {
            QatSpec::None => {
                num_fp32_tensors += 1;
                w.add_f32(name, &shape, &data);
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
    let total_bytes = bytes.len();
    let res = verify_tzf_reload(&bytes, opts.format, cfg.tied_output_embed)?;

    Ok((
        bytes,
        ExportReport {
            format: opts.format,
            total_bytes,
            num_fp32_tensors,
            num_int_tensors,
            num_vq_tensors,
            verify_frames: res.num_encoder_frames,
        },
    ))
}

/// Exports `model` to `out_path` atomically and verifies clean-room reload via [`SonaAsrEngine`].
///
/// # Errors
/// Propagates serialization, filesystem, or clean-room reload validation errors.
pub fn export_model_to_tzf<B: PrimBackend>(
    model: &ZapformerModel<B>,
    out_path: &Path,
    opts: &TzfExportOptions,
) -> Result<ExportReport> {
    let (bytes, report) = export_model_to_tzf_bytes(model, opts)?;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp = out_path.with_extension("tzf.tmp");
    fs::write(&tmp, &bytes)?;
    fs::rename(&tmp, out_path)?;
    Ok(report)
}

/// Validates clean-room reload and greedy transcription of a `TZF7` or `TZF8` binary using
/// `sona_asr_core::SonaAsrEngine::from_bytes`.
///
/// # Errors
/// Returns [`AudioTrainError::InvalidArg`] if archive parsing, metadata assertions, or inference
/// fail.
pub fn verify_tzf_reload(
    bytes: &[u8],
    expected_format: ExportFormat,
    expected_tied: bool,
) -> Result<AsrResult> {
    let engine = SonaAsrEngine::from_bytes(bytes)
        .map_err(|e| AudioTrainError::InvalidArg(format!("SonaAsrEngine::from_bytes: {e}")))?;
    let expected_ver = TzfVersion::from(expected_format);
    if engine.config().version != expected_ver {
        return Err(AudioTrainError::InvalidArg(format!(
            "TZF version mismatch: expected {expected_ver:?}, got {:?}",
            engine.config().version
        )));
    }
    if engine.config().tied_output_embed != expected_tied {
        return Err(AudioTrainError::InvalidArg(format!(
            "tied_output_embed mismatch: expected {expected_tied}, got {}",
            engine.config().tied_output_embed
        )));
    }
    // 0.35s deterministic dual-tone test waveform (35 fbank frames -> >= 7 encoder frames).
    let n_samples = (SAMPLE_RATE as usize * 35) / 100;
    let pcm: Vec<f32> = (0..n_samples)
        .map(|i| {
            let t = (i as f32) / (SAMPLE_RATE as f32);
            0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                + 0.15 * (2.0 * std::f32::consts::PI * 880.0 * t).cos()
        })
        .collect();
    let res = engine.transcribe(&pcm, &AsrDecodeOptions::default());
    if res.num_encoder_frames == 0 {
        return Err(AudioTrainError::InvalidArg(
            "SonaAsrEngine produced 0 encoder frames on reload verification".to_owned(),
        ));
    }
    Ok(res)
}

/// Builds a valid deterministic bilingual piece table of length `vocab_size` (index `0` = `"<blk>"`).
#[must_use]
pub(crate) fn default_vocab_pieces(vocab_size: usize) -> Vec<String> {
    const SEED_PIECES: &[&str] = &[
        "<blk>", "▁你", "▁好", "▁世", "▁界", "▁中", "▁文", "▁语", "▁音", "▁识", "▁别", "▁Rust",
        "▁ASR", "▁hello", "▁world", "。",
    ];
    let mut out = Vec::with_capacity(vocab_size);
    for i in 0..vocab_size {
        if let Some(&s) = SEED_PIECES.get(i) {
            out.push(s.to_owned());
        } else {
            out.push(format!("▁tok{i}"));
        }
    }
    out
}
