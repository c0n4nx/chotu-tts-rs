//! Zapformer v10 + TDT + CTC + 4D-VQ QAT training loop, JSONL/WAV/Fbank data pipeline,
//! CTTP v1 telemetry (`@@colt-metric`), safetensors checkpointing, and built-in CPU + GPU
//! end-to-end `run_smoke_test()`.
#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use std::{
    collections::BTreeMap,
    f32::consts::PI,
    fs,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use rand::{Rng, SeedableRng, rngs::StdRng};
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde::Deserialize;
use sona_asr_core::{FBANK_BINS, Fbank, SAMPLE_RATE};
use tensa_audio_train::{
    AudioTrainError, CtcLossConfig, FusedCtcLossFn, FusedTdtLossFn, Result, SeqLossReduction,
    TdtLossConfig,
};
use tensa_autograd::Variable;
use tensa_cpu::CpuContext;
use tensa_nn::Parameter;
use tensa_ops::{SharedQatOps, SharedSeqLossOps, TrainBackend};
use tensa_optim::{AdamW, Optimizer, ParamGroup, clip_grad_norm};
use tensa_tensor::{Device, PrimBackend, Tensor};
use tracing::info;

use crate::{
    config::{QatMode, ZapformerTrainConfig},
    export::{ExportFormat, TzfExportOptions, default_vocab_pieces, export_model_to_tzf_bytes},
    model::ZapformerModel,
};

// --------------------------------------------------------------------------- Vocab & Manifest

/// Bilingual subword / character vocabulary loaded from `tokens.json`.
#[derive(Debug, Clone)]
pub struct AsrVocab {
    /// Ordered vocabulary pieces (`0` is always blank `"<blk>"`).
    pub pieces: Vec<String>,
    piece_to_id: BTreeMap<String, u32>,
    max_piece_chars: usize,
}

impl AsrVocab {
    /// Constructs a vocabulary from an ordered slice of piece strings.
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] if `pieces` is empty.
    pub fn from_pieces(pieces: Vec<String>) -> Result<Self> {
        if pieces.is_empty() {
            return Err(AudioTrainError::InvalidArg(
                "vocabulary pieces must be non-empty".to_owned(),
            ));
        }
        let mut piece_to_id = BTreeMap::new();
        let mut max_piece_chars = 1usize;
        for (idx, p) in pieces.iter().enumerate() {
            if idx == 0 {
                continue;
            }
            let norm = p.strip_prefix('▁').unwrap_or(p);
            if !norm.is_empty() {
                max_piece_chars = max_piece_chars.max(norm.chars().count());
                piece_to_id.entry(norm.to_owned()).or_insert(idx as u32);
                piece_to_id
                    .entry(norm.to_ascii_lowercase())
                    .or_insert(idx as u32);
            }
            piece_to_id.entry(p.clone()).or_insert(idx as u32);
        }
        Ok(Self {
            pieces,
            piece_to_id,
            max_piece_chars,
        })
    }

    /// Loads a bilingual vocabulary from `tokens.json`.
    ///
    /// Accepts:
    /// - JSON array of strings: `["<blk>", "▁你", ...]`
    /// - JSON object containing `"pieces"` or `"tokens"` string array
    /// - JSON object mapping token string -> integer ID (`{"<blk>": 0, ...}`)
    /// - JSON object mapping integer ID string -> token string (`{"0": "<blk>", ...}`)
    ///
    /// # Errors
    /// Propagates filesystem or JSON schema errors.
    pub fn from_json_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)?;
        let val: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| AudioTrainError::InvalidArg(format!("parse vocab JSON: {e}")))?;

        if let Some(arr) = val.as_array() {
            let pieces: Vec<String> = arr
                .iter()
                .map(|v| {
                    v.as_str().map(ToOwned::to_owned).ok_or_else(|| {
                        AudioTrainError::InvalidArg("vocab item must be string".into())
                    })
                })
                .collect::<Result<_>>()?;
            return Self::from_pieces(pieces);
        }

        if let Some(obj) = val.as_object() {
            for key in ["pieces", "tokens", "vocab"] {
                if let Some(arr) = obj.get(key).and_then(serde_json::Value::as_array) {
                    let pieces: Vec<String> = arr
                        .iter()
                        .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                        .collect();
                    if !pieces.is_empty() {
                        return Self::from_pieces(pieces);
                    }
                }
            }

            // Try `{"<blk>": 0, ...}` or `{"0": "<blk>", ...}`.
            let mut pairs: Vec<(usize, String)> = Vec::with_capacity(obj.len());
            for (k, v) in obj {
                if let Some(id) = v.as_u64() {
                    pairs.push((id as usize, k.clone()));
                } else if let (Ok(id), Some(tok)) = (k.parse::<usize>(), v.as_str()) {
                    pairs.push((id, tok.to_owned()));
                }
            }
            if !pairs.is_empty() {
                let max_id = pairs.iter().map(|(id, _)| *id).max().unwrap_or(0);
                let mut pieces = vec![String::new(); max_id + 1];
                for (id, tok) in pairs {
                    pieces[id] = tok;
                }
                if pieces[0].is_empty() {
                    pieces[0] = "<blk>".to_owned();
                }
                return Self::from_pieces(pieces);
            }
        }

        Err(AudioTrainError::InvalidArg(format!(
            "unsupported tokens.json structure in {}",
            path.display()
        )))
    }

    /// Returns the vocabulary size (including blank `0`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    /// Returns `true` if the vocabulary has zero entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// Encodes bilingual text into non-blank token IDs (`1..vocab_size`) using greedy longest-match
    /// over the piece table with deterministic fallback for unknown characters.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let chars: Vec<char> = text.trim().chars().collect();
        let mut ids = Vec::new();
        let mut i = 0usize;
        let max_valid = (self.pieces.len().saturating_sub(1)).max(1) as u32;
        while i < chars.len() {
            if chars[i].is_whitespace() {
                i += 1;
                continue;
            }
            let max_len = self.max_piece_chars.min(chars.len() - i);
            let mut matched = None;
            for len in (1..=max_len).rev() {
                let slice: String = chars[i..i + len].iter().collect();
                if let Some(&id) = self
                    .piece_to_id
                    .get(&slice)
                    .or_else(|| self.piece_to_id.get(&slice.to_ascii_lowercase()))
                    && id > 0
                {
                    matched = Some((id, len));
                    break;
                }
            }
            if let Some((id, len)) = matched {
                ids.push(id);
                i += len;
            } else {
                // Deterministic non-blank fallback hash into `1..vocab_size` so no sample drops empty.
                let fallback = 1 + ((chars[i] as u32) % max_valid);
                ids.push(fallback);
                i += 1;
            }
        }
        if ids.is_empty() {
            ids.push(1.min(max_valid));
        }
        ids
    }
}

/// Single pre-extracted ASR training utterance (100 Hz 80-bin Kaldi log-Mel Fbank + target IDs).
#[derive(Debug, Clone)]
pub struct AsrSample {
    /// Flattened `[T_fbank, 80]` Kaldi log-Mel filterbank features from `sona_asr_core::Fbank`.
    pub feats: Vec<f32>,
    /// Number of 100 Hz Fbank frames (`feats.len() / 80`).
    pub num_frames: usize,
    /// Non-blank target token IDs (`1..vocab_size`).
    pub targets: Vec<u32>,
    /// Original transcript text.
    pub text: String,
}

/// Collated mini-batch ready for GPU forward + fused TDT/CTC loss.
#[derive(Debug, Clone)]
pub struct AsrBatch {
    /// Batch size `B`.
    pub batch_size: usize,
    /// Padded input 100 Hz Fbank frame length `max_t_in`.
    pub max_t_in: usize,
    /// Flattened `[B, max_t_in, 80]` features.
    pub feats: Vec<f32>,
    /// Padded output encoder frame lengths `[B]` (post-subsampling).
    pub enc_lengths: Vec<i32>,
    /// Maximum target sequence length `max_u`.
    pub max_u: usize,
    /// Padded raw targets `[B, max_u]` (non-blank IDs, zero-padded past `target_lengths[b]`).
    pub targets: Vec<i32>,
    /// Context-prefixed targets `[B, max_u + context_size]` (first `context_size` cols are `0`).
    pub padded_targets: Vec<i32>,
    /// Target sequence lengths `[B]`.
    pub target_lengths: Vec<i32>,
}

#[derive(Debug, Deserialize)]
struct ManifestEntry {
    #[serde(alias = "audio_path", alias = "wav")]
    audio: String,
    text: String,
    #[serde(default)]
    tokens: Option<Vec<u32>>,
}

/// Reads a WAV file into 16 kHz mono `f32` PCM (`[-1.0, 1.0]`).
fn read_wav_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)
        .map_err(|e| AudioTrainError::InvalidArg(format!("open WAV {}: {e}", path.display())))?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels).max(1);
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.map_err(|e| AudioTrainError::InvalidArg(format!("read WAV f32: {e}"))))
            .collect::<Result<_>>()?,
        hound::SampleFormat::Int => {
            let max_val = ((1u64 << spec.bits_per_sample.saturating_sub(1)) as f32).max(1.0);
            reader
                .samples::<i32>()
                .map(|s| {
                    s.map(|v| (v as f32) / max_val)
                        .map_err(|e| AudioTrainError::InvalidArg(format!("read WAV int: {e}")))
                })
                .collect::<Result<_>>()?
        }
    };

    let mono: Vec<f32> = if channels == 1 {
        interleaved
    } else {
        interleaved
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / (channels as f32))
            .collect()
    };

    if spec.sample_rate == SAMPLE_RATE || mono.len() < 2 {
        return Ok(mono);
    }

    // Linear resampling to 16 kHz when source WAV uses a different sample rate.
    let out_len = ((mono.len() as f64) * f64::from(SAMPLE_RATE) / f64::from(spec.sample_rate))
        .round()
        .max(1.0) as usize;
    let ratio = f64::from(spec.sample_rate) / f64::from(SAMPLE_RATE);
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = (pos.floor() as usize).min(mono.len() - 1);
        let frac = (pos - (idx as f64)) as f32;
        let s0 = mono[idx];
        let s1 = mono[(idx + 1).min(mono.len() - 1)];
        resampled.push(s0 + frac * (s1 - s0));
    }
    Ok(resampled)
}

/// Loads a JSONL audio manifest (`{"audio": "...", "text": "..."}`), extracting exact 80-bin
/// Kaldi log-Mel Fbank features via `sona_asr_core::Fbank`.
///
/// # Errors
/// Propagates filesystem, JSON, or WAV decoding errors.
pub fn load_manifest_jsonl(manifest_path: &Path, vocab: &AsrVocab) -> Result<Vec<AsrSample>> {
    let base_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let file = fs::File::open(manifest_path)?;
    let reader = io::BufReader::new(file);
    let fbank = Fbank::new();
    let mut samples = Vec::new();

    for (line_no, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let entry: ManifestEntry = serde_json::from_str(trimmed).map_err(|e| {
            AudioTrainError::InvalidArg(format!(
                "manifest {}:{}: invalid JSON: {e}",
                manifest_path.display(),
                line_no + 1
            ))
        })?;
        let audio_path = {
            let p = PathBuf::from(&entry.audio);
            if p.is_absolute() { p } else { base_dir.join(p) }
        };
        let pcm = read_wav_16k_mono(&audio_path)?;
        let nf = Fbank::num_frames(pcm.len());
        if nf < 11 {
            continue;
        }
        let feats = fbank.frames(&pcm, 0, nf);
        let targets = match entry.tokens {
            Some(toks) if !toks.is_empty() => toks
                .into_iter()
                .map(|t| t.clamp(1, (vocab.len().saturating_sub(1)).max(1) as u32))
                .collect(),
            _ => vocab.encode(&entry.text),
        };
        samples.push(AsrSample {
            feats,
            num_frames: nf,
            targets,
            text: entry.text,
        });
    }

    if samples.is_empty() {
        return Err(AudioTrainError::InvalidArg(format!(
            "manifest {} yielded 0 valid utterances (>= 11 fbank frames)",
            manifest_path.display()
        )));
    }
    Ok(samples)
}

/// Collates a slice of [`AsrSample`] into padded host tensors ready for device upload.
#[must_use]
pub fn collate_batch(samples: &[&AsrSample], context_size: usize, output_ds: usize) -> AsrBatch {
    let b = samples.len();
    let max_t_in = samples
        .iter()
        .map(|s| s.num_frames)
        .max()
        .unwrap_or(11)
        .max(11);
    let max_u = samples
        .iter()
        .map(|s| s.targets.len())
        .max()
        .unwrap_or(1)
        .max(1);

    let mut feats = vec![0.0f32; b * max_t_in * FBANK_BINS];
    let mut enc_lengths = Vec::with_capacity(b);
    let mut targets = vec![0i32; b * max_u];
    let padded_u = max_u + context_size;
    let mut padded_targets = vec![0i32; b * padded_u];
    let mut target_lengths = Vec::with_capacity(b);

    for (bi, s) in samples.iter().enumerate() {
        let nf = s.num_frames.min(max_t_in);
        feats[bi * max_t_in * FBANK_BINS..bi * max_t_in * FBANK_BINS + nf * FBANK_BINS]
            .copy_from_slice(&s.feats[..nf * FBANK_BINS]);
        let tc = (nf.saturating_sub(7)) / 2;
        let t_out = tc.div_ceil(output_ds).max(1);
        enc_lengths.push(t_out as i32);

        let u = s.targets.len().min(max_u);
        target_lengths.push(u as i32);
        for ui in 0..u {
            let tok = s.targets[ui] as i32;
            targets[bi * max_u + ui] = tok;
            padded_targets[bi * padded_u + context_size + ui] = tok;
        }
    }

    AsrBatch {
        batch_size: b,
        max_t_in,
        feats,
        enc_lengths,
        max_u,
        targets,
        padded_targets,
        target_lengths,
    }
}

// --------------------------------------------------------------------------- LR Schedule & Telemetry

/// Linear warmup + cosine decay learning rate multiplier.
#[must_use]
pub fn lr_scale(step: usize, total: usize, warmup: usize, min_ratio: f32) -> f32 {
    if warmup > 0 && step < warmup {
        return ((step + 1) as f32) / (warmup as f32);
    }
    let denom = total.saturating_sub(warmup).max(1) as f32;
    let progress = ((step.saturating_sub(warmup)) as f32 / denom).clamp(0.0, 1.0);
    min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + (PI * progress).cos())
}

/// Emits a flushed CTTP v1 `@@colt-metric <json>` telemetry line to stdout.
pub(crate) fn emit_colt_metric(payload: &serde_json::Value) {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "@@colt-metric {payload}");
    let _ = out.flush();
}

// --------------------------------------------------------------------------- Safetensors Checkpoints

/// Saves [`ZapformerModel`] parameters atomically to `.safetensors` alongside a `.json` config.
///
/// # Errors
/// Propagates serialization or filesystem errors.
pub fn save_asr_checkpoint<B: PrimBackend>(
    path: &Path,
    model: &ZapformerModel<B>,
    step: usize,
) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let state = model.state_tensors();
    let mut raw: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    for (name, param) in &state {
        let t = param.data();
        let dims = t.dims().to_vec();
        let vals = t.to_vec_f32()?;
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        raw.insert(name.clone(), (dims, bytes));
    }

    let views: Vec<(&str, TensorView<'_>)> = raw
        .iter()
        .map(|(k, (shape, bytes))| {
            let v = TensorView::new(StDtype::F32, shape.clone(), bytes)
                .map_err(|e| AudioTrainError::InvalidArg(format!("safetensors view {k}: {e}")))?;
            Ok((k.as_str(), v))
        })
        .collect::<Result<_>>()?;

    let encoded = safetensors::serialize(views, None)
        .map_err(|e| AudioTrainError::InvalidArg(format!("safetensors serialize: {e}")))?;
    let tmp = path.with_extension("safetensors.tmp");
    fs::write(&tmp, encoded)?;
    fs::rename(&tmp, path)?;

    let meta = serde_json::json!({
        "step": step,
        "qat_mode": model.qat_mode,
        "model": model.cfg,
    });
    fs::write(
        path.with_extension("json"),
        serde_json::to_string_pretty(&meta)
            .map_err(|e| AudioTrainError::InvalidArg(format!("serialize meta: {e}")))?,
    )?;
    Ok(())
}

/// Loads matching FP32 tensors from a `.safetensors` checkpoint into `model`.
///
/// # Errors
/// Propagates filesystem, safetensors decoding, or tensor upload errors.
pub fn load_asr_checkpoint<B: PrimBackend>(
    path: &Path,
    model: &ZapformerModel<B>,
    dev: &Device<B>,
) -> Result<usize> {
    let bytes = fs::read(path)?;
    let st = SafeTensors::deserialize(&bytes)
        .map_err(|e| AudioTrainError::InvalidArg(format!("deserialize safetensors: {e}")))?;
    let state = model.state_tensors();
    let mut loaded = 0usize;
    for (name, param) in &state {
        if let Ok(view) = st.tensor(name) {
            let raw = view.data();
            let vals: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let expected_dims = param.data().dims().to_vec();
            let expected_numel: usize = expected_dims.iter().product();
            if vals.len() != expected_numel {
                return Err(AudioTrainError::InvalidArg(format!(
                    "checkpoint tensor {name} size mismatch: file has {}, model expects {expected_numel}",
                    vals.len()
                )));
            }
            let tensor = Tensor::from_slice_f32(dev, &vals, expected_dims)?;
            param.set_data(tensor);
            loaded += 1;
        }
    }
    Ok(loaded)
}

// --------------------------------------------------------------------------- Training Loop

/// Summary returned after [`train_zapformer`] completes.
#[derive(Debug, Clone)]
pub struct TrainReport {
    /// Steps completed.
    pub steps: usize,
    /// Final total loss (TDT + weighted CTC).
    pub final_loss: f32,
    /// Final TDT loss component.
    pub final_tdt_loss: f32,
    /// Final CTC loss component (`0.0` when disabled).
    pub final_ctc_loss: f32,
    /// Path to the final saved `.safetensors` checkpoint.
    pub final_checkpoint: PathBuf,
}

/// Runs a single Zapformer v10 + TDT + CTC forward/backward/AdamW step with cached GPU ops.
fn run_training_step<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    model: &ZapformerModel<B>,
    batch: &AsrBatch,
    seq_ops: &Arc<SharedSeqLossOps<B>>,
    qat_ops: Option<&Arc<SharedQatOps<B>>>,
    tdt_cfg: TdtLossConfig,
    ctc_cfg: CtcLossConfig,
    ctc_weight: f32,
    chunk_size: usize,
    left_frames: usize,
    opt: &mut AdamW<B>,
    params: &[Parameter<B>],
    grad_clip: f32,
) -> Result<(f32, f32, f32)> {
    opt.zero_grad();

    let feats_t = Tensor::from_slice_f32(
        dev,
        &batch.feats,
        [batch.batch_size, batch.max_t_in, FBANK_BINS],
    )?;
    let feats_v = Variable::constant(feats_t);
    let padded_u = batch.max_u + model.cfg.context_size;
    let padded_targets_t =
        Tensor::from_slice_i32(dev, &batch.padded_targets, [batch.batch_size, padded_u])?;
    let targets_t = Tensor::from_slice_i32(dev, &batch.targets, [batch.batch_size, batch.max_u])?;
    let enc_lens_t = Tensor::from_slice_i32(dev, &batch.enc_lengths, [batch.batch_size])?;
    let tgt_lens_t = Tensor::from_slice_i32(dev, &batch.target_lengths, [batch.batch_size])?;

    let fwd = model.forward(
        &feats_v,
        &padded_targets_t,
        0,
        chunk_size,
        left_frames,
        qat_ops,
    )?;

    let tdt_loss_var = FusedTdtLossFn::apply(
        Arc::clone(seq_ops),
        &fwd.token_logits,
        fwd.dur_logits.as_ref(),
        &targets_t,
        &enc_lens_t,
        &tgt_lens_t,
        None,
        tdt_cfg,
    )?;

    let (total_loss_var, ctc_loss_var) = if ctc_weight > 0.0
        && let Some(ref ctc_logits) = fwd.ctc_logits
    {
        let cl = FusedCtcLossFn::apply(
            Arc::clone(seq_ops),
            ctc_logits,
            &targets_t,
            &enc_lens_t,
            &tgt_lens_t,
            ctc_cfg,
        )?;
        let total = tdt_loss_var.add(&cl.mul_scalar(ctc_weight)?)?;
        (total, Some(cl))
    } else {
        (tdt_loss_var.clone(), None)
    };

    total_loss_var.backward()?;
    if grad_clip > 0.0 {
        let _ = clip_grad_norm(params, grad_clip)
            .map_err(|e| AudioTrainError::InvalidArg(format!("clip_grad_norm: {e}")))?;
    }
    opt.step()
        .map_err(|e| AudioTrainError::InvalidArg(format!("AdamW step: {e}")))?;

    let total_val = total_loss_var.data().to_vec_f32()?[0];
    let tdt_val = tdt_loss_var.data().to_vec_f32()?[0];
    let ctc_val = match ctc_loss_var {
        Some(ref cl) => cl.data().to_vec_f32()?[0],
        None => 0.0,
    };
    if !total_val.is_finite() {
        return Err(AudioTrainError::InvalidArg(format!(
            "non-finite training loss: total={total_val}, tdt={tdt_val}, ctc={ctc_val}"
        )));
    }
    Ok((total_val, tdt_val, ctc_val))
}

/// Runs the Zapformer v10 + TDT + CTC (+ optional QAT) training loop over `samples`.
///
/// Emits CTTP v1 `@@colt-metric` JSON lines to stdout on every `cfg.log_every` step and writes
/// periodic + final `.safetensors` checkpoints under `cfg.out_dir`.
///
/// # Errors
/// Propagates configuration, device, kernel, or I/O errors.
pub fn train_zapformer<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    cfg: &ZapformerTrainConfig,
    samples: &[AsrSample],
) -> Result<TrainReport> {
    if samples.is_empty() {
        return Err(AudioTrainError::InvalidArg(
            "train_zapformer requires at least 1 training sample".to_owned(),
        ));
    }
    cfg.model.validate()?;
    fs::create_dir_all(&cfg.out_dir)?;

    let mut model = ZapformerModel::new(dev, cfg.model.clone())?;
    if let Some(ref init_path) = cfg.init_weights {
        let loaded = load_asr_checkpoint(init_path, &model, dev)?;
        info!(path = %init_path.display(), loaded, "loaded warm-start checkpoint");
    }

    if cfg.qat_mode != QatMode::None {
        model.set_qat_mode(
            cfg.qat_mode,
            cfg.quantization.vq_k1,
            cfg.quantization.vq_k2,
            cfg.quantization.vq_group,
            cfg.seed,
        )?;
    }

    let seq_ops = Arc::new(dev.backend().load_seq_loss_ops()?);
    let qat_ops = if cfg.qat_mode != QatMode::None {
        Some(Arc::new(dev.backend().load_qat_ops()?))
    } else {
        None
    };

    let tdt_cfg = if cfg.model.num_durations > 0 {
        TdtLossConfig::tdt(0, &cfg.model.tdt_durations)
            .map_err(|e| AudioTrainError::InvalidArg(format!("tdt config: {e}")))?
            .with_fastemit(cfg.training.tdt_fastemit_lambda)
            .with_sigma(cfg.training.tdt_sigma)
            .with_reduction(SeqLossReduction::Mean)
    } else {
        TdtLossConfig::rnnt(0)
            .with_fastemit(cfg.training.tdt_fastemit_lambda)
            .with_reduction(SeqLossReduction::Mean)
    };
    let ctc_cfg = CtcLossConfig {
        blank: 0,
        zero_infinity: true,
        reduction: SeqLossReduction::Mean,
    };

    let params = model.trainable_parameters();
    let base_lr = cfg.effective_lr();
    let mut opt = AdamW::new(vec![ParamGroup::new(
        params.clone(),
        base_lr,
        cfg.training.weight_decay,
    )]);

    let total_steps = cfg.effective_steps();
    let batch_size = cfg.training.batch_size.max(1);
    let log_every = cfg.log_every.max(1);
    let save_every = cfg.save_every.max(1);
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let started = Instant::now();

    let mut last_loss = 0.0f32;
    let mut last_tdt = 0.0f32;
    let mut last_ctc = 0.0f32;

    emit_colt_metric(&serde_json::json!({
        "phase": "train_start",
        "recipe": cfg.name,
        "qat_mode": cfg.qat_mode.scheme_name(),
        "params": model.param_count(),
        "samples": samples.len(),
        "total_steps": total_steps,
    }));

    for step in 0..total_steps {
        let lr = base_lr
            * lr_scale(
                step,
                total_steps,
                cfg.training.warmup_steps,
                cfg.min_lr_ratio,
            );
        opt.set_lr(lr);

        let mut picked: Vec<&AsrSample> = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            let idx = rng.random_range(0..samples.len());
            picked.push(&samples[idx]);
        }
        let batch = collate_batch(
            &picked,
            cfg.model.context_size,
            cfg.model.output_downsampling_factor,
        );

        let (chunk_size, left_frames) = if cfg.model.causal && !cfg.model.chunk_size.is_empty() {
            let cs = cfg.model.chunk_size[rng.random_range(0..cfg.model.chunk_size.len())];
            let lc = cfg
                .model
                .left_context_frames
                .get(rng.random_range(0..cfg.model.left_context_frames.len().max(1)))
                .copied()
                .unwrap_or(-1);
            if cs <= 0 {
                (0, 0)
            } else {
                (cs as usize, if lc <= 0 { 0 } else { lc as usize })
            }
        } else {
            (0, 0)
        };

        let (loss, tdt_l, ctc_l) = run_training_step(
            dev,
            &model,
            &batch,
            &seq_ops,
            qat_ops.as_ref(),
            tdt_cfg,
            ctc_cfg,
            cfg.training.ctc_weight,
            chunk_size,
            left_frames,
            &mut opt,
            &params,
            cfg.training.grad_clip,
        )?;
        last_loss = loss;
        last_tdt = tdt_l;
        last_ctc = ctc_l;

        let step_1 = step + 1;
        if step == 0 || step_1 % log_every == 0 || step_1 == total_steps {
            let elapsed = started.elapsed().as_secs_f64().max(1e-6);
            let steps_per_sec = (step_1 as f64) / elapsed;
            let eta_sec = ((total_steps - step_1) as f64) / steps_per_sec.max(1e-6);
            emit_colt_metric(&serde_json::json!({
                "phase": "train",
                "step": step_1,
                "total_steps": total_steps,
                "progress": (step_1 as f64) / (total_steps as f64),
                "eta_sec": eta_sec,
                "lr": lr,
                "loss": loss,
                "tdt_loss": tdt_l,
                "ctc_loss": ctc_l,
                "qat_mode": cfg.qat_mode.scheme_name(),
            }));
        }

        if step_1 % save_every == 0 && step_1 < total_steps {
            let ckpt = cfg.out_dir.join(format!("step_{step_1:06}.safetensors"));
            save_asr_checkpoint(&ckpt, &model, step_1)?;
        }
    }

    let final_checkpoint = cfg.out_dir.join("final.safetensors");
    save_asr_checkpoint(&final_checkpoint, &model, total_steps)?;

    emit_colt_metric(&serde_json::json!({
        "phase": "train_done",
        "step": total_steps,
        "total_steps": total_steps,
        "progress": 1.0,
        "loss": last_loss,
        "tdt_loss": last_tdt,
        "ctc_loss": last_ctc,
        "checkpoint": final_checkpoint.display().to_string(),
    }));

    Ok(TrainReport {
        steps: total_steps,
        final_loss: last_loss,
        final_tdt_loss: last_tdt,
        final_ctc_loss: last_ctc,
        final_checkpoint,
    })
}

// --------------------------------------------------------------------------- Built-in Smoke Test

/// Detailed verification summary returned by [`run_smoke_test`].
#[derive(Debug, Clone)]
pub struct SmokeTestReport {
    /// Backends verified (e.g. `["cpu", "metal"]`).
    pub backends: Vec<String>,
    /// Final FP32 loss on last backend.
    pub fp32_loss: f32,
    /// Final INT4g64 QAT loss on last backend.
    pub int4_qat_loss: f32,
    /// Final 2-bit 4D-VQ QAT loss on last backend.
    pub vq2_qat_loss: f32,
    /// Final 3-bit 4D-RVQ QAT loss on last backend.
    pub rvq3_qat_loss: f32,
    /// Exported `TZF7` archive byte length.
    pub tzf7_bytes: usize,
    /// Exported `TZF8` (2-bit 4D-VQ + tied head) archive byte length.
    pub tzf8_vq_bytes: usize,
    /// Exported `TZF8` (3-bit 4D-RVQ + tied head) archive byte length.
    pub tzf8_rvq_bytes: usize,
}

fn synth_smoke_samples(vocab_size: usize) -> Vec<AsrSample> {
    let fbank = Fbank::new();
    let max_tok = (vocab_size.saturating_sub(1)).max(2) as u32;
    (0..2)
        .map(|i| {
            let n_samples = 4800 + i * 800; // 30..35 fbank frames
            let f1 = 360.0 + (i as f32) * 120.0;
            let f2 = 900.0 + (i as f32) * 180.0;
            let pcm: Vec<f32> = (0..n_samples)
                .map(|k| {
                    let t = (k as f32) / (SAMPLE_RATE as f32);
                    0.3 * (2.0 * PI * f1 * t).sin() + 0.15 * (2.0 * PI * f2 * t).cos()
                })
                .collect();
            let nf = Fbank::num_frames(pcm.len());
            let feats = fbank.frames(&pcm, 0, nf);
            let targets = vec![1, (2 + i as u32).min(max_tok), (3 + i as u32).min(max_tok)];
            AsrSample {
                feats,
                num_frames: nf,
                targets,
                text: format!("smoke_{i}"),
            }
        })
        .collect()
}

fn smoke_test_on_device<B: PrimBackend + TrainBackend>(
    backend_name: &str,
    dev: &Device<B>,
) -> Result<(f32, f32, f32, f32, usize, usize, usize)> {
    let cfg = ZapformerTrainConfig::preset_tiny_smoke();
    let samples = synth_smoke_samples(cfg.model.vocab_size);
    let refs: Vec<&AsrSample> = samples.iter().collect();
    let batch = collate_batch(
        &refs,
        cfg.model.context_size,
        cfg.model.output_downsampling_factor,
    );

    let seq_ops = Arc::new(dev.backend().load_seq_loss_ops()?);
    let qat_ops = Arc::new(dev.backend().load_qat_ops()?);
    let tdt_cfg = TdtLossConfig::tdt(0, &cfg.model.tdt_durations)
        .map_err(|e| AudioTrainError::InvalidArg(format!("smoke tdt cfg: {e}")))?
        .with_fastemit(0.001)
        .with_reduction(SeqLossReduction::Mean);
    let ctc_cfg = CtcLossConfig {
        blank: 0,
        zero_infinity: true,
        reduction: SeqLossReduction::Mean,
    };

    // 1. FP32 forward -> TDT + CTC loss -> backward -> AdamW step (untied TZF7 model)
    let mut model = ZapformerModel::new(dev, cfg.model.clone())?;
    let fp32_params = model.trainable_parameters();
    let mut fp32_opt = AdamW::new(vec![ParamGroup::new(fp32_params.clone(), 1e-3, 0.01)]);
    let (fp32_loss, fp32_tdt, fp32_ctc) = run_training_step(
        dev,
        &model,
        &batch,
        &seq_ops,
        None,
        tdt_cfg,
        ctc_cfg,
        0.25,
        4,
        8,
        &mut fp32_opt,
        &fp32_params,
        2.0,
    )?;

    // 2. INT4g64 QAT step (`FusedGroupQatSteFn` + backward + AdamW)
    model.set_qat_mode(QatMode::Int4Group64, 16, 0, 0, 42)?;
    let int4_params = model.trainable_parameters();
    let mut int4_opt = AdamW::new(vec![ParamGroup::new(int4_params.clone(), 5e-4, 0.01)]);
    let (int4_qat_loss, _, _) = run_training_step(
        dev,
        &model,
        &batch,
        &seq_ops,
        Some(&qat_ops),
        tdt_cfg,
        ctc_cfg,
        0.25,
        0,
        0,
        &mut int4_opt,
        &int4_params,
        2.0,
    )?;

    // Export TZF7 (INT4g64 + INT8) & verify clean-room `SonaAsrEngine` reload + transcribe!
    let pieces = default_vocab_pieces(cfg.model.vocab_size);
    let tzf7_opts = TzfExportOptions::new(ExportFormat::Tzf7, QatMode::Int4Group64, pieces.clone());
    let (_, tzf7_rep) = export_model_to_tzf_bytes(&model, &tzf7_opts)?;
    if tzf7_rep.num_int_tensors == 0 {
        return Err(AudioTrainError::InvalidArg(
            "expected quantized INT4/INT8 tensors in TZF7 export".to_owned(),
        ));
    }

    // 3. 2-bit 4D-VQ QAT step (`FusedVq4dQatFn`, `k2 = 0`) + tied output head (`TZF8`)
    let mut tied_cfg = cfg.model.clone();
    tied_cfg.tied_output_embed = true;
    let mut vq_model = ZapformerModel::new(dev, tied_cfg)?;
    vq_model.set_qat_mode(QatMode::Vq4d2Bit, 16, 0, 0, 100)?;
    let vq_params = vq_model.trainable_parameters();
    let mut vq_opt = AdamW::new(vec![ParamGroup::new(vq_params.clone(), 5e-4, 0.01)]);
    let (vq2_qat_loss, _, _) = run_training_step(
        dev,
        &vq_model,
        &batch,
        &seq_ops,
        Some(&qat_ops),
        tdt_cfg,
        ctc_cfg,
        0.25,
        0,
        0,
        &mut vq_opt,
        &vq_params,
        2.0,
    )?;

    let mut tzf8_vq_opts =
        TzfExportOptions::new(ExportFormat::Tzf8, QatMode::Vq4d2Bit, pieces.clone());
    tzf8_vq_opts.vq_k1 = 16;
    let (_, tzf8_vq_rep) = export_model_to_tzf_bytes(&vq_model, &tzf8_vq_opts)?;
    if tzf8_vq_rep.num_vq_tensors == 0 {
        return Err(AudioTrainError::InvalidArg(
            "expected kind=2 4D-VQ tensors in TZF8 export".to_owned(),
        ));
    }

    // 4. 3-bit 4D-RVQ QAT step (`FusedVq4dQatFn`, `k1 = 16, k2 = 8`) + `TZF8` export & reload
    vq_model.set_qat_mode(QatMode::Rvq4d3Bit, 16, 8, 0, 200)?;
    let rvq_params = vq_model.trainable_parameters();
    let mut rvq_opt = AdamW::new(vec![ParamGroup::new(rvq_params.clone(), 5e-4, 0.01)]);
    let (rvq3_qat_loss, _, _) = run_training_step(
        dev,
        &vq_model,
        &batch,
        &seq_ops,
        Some(&qat_ops),
        tdt_cfg,
        ctc_cfg,
        0.25,
        0,
        0,
        &mut rvq_opt,
        &rvq_params,
        2.0,
    )?;

    let mut tzf8_rvq_opts = TzfExportOptions::new(ExportFormat::Tzf8, QatMode::Rvq4d3Bit, pieces);
    tzf8_rvq_opts.vq_k1 = 16;
    tzf8_rvq_opts.vq_k2 = 8;
    let (_, tzf8_rvq_rep) = export_model_to_tzf_bytes(&vq_model, &tzf8_rvq_opts)?;
    if tzf8_rvq_rep.num_vq_tensors == 0 {
        return Err(AudioTrainError::InvalidArg(
            "expected kind=2 4D-RVQ tensors in TZF8 export".to_owned(),
        ));
    }

    emit_colt_metric(&serde_json::json!({
        "phase": "smoke_test_backend",
        "backend": backend_name,
        "fp32_loss": fp32_loss,
        "fp32_tdt": fp32_tdt,
        "fp32_ctc": fp32_ctc,
        "int4_qat_loss": int4_qat_loss,
        "vq2_qat_loss": vq2_qat_loss,
        "rvq3_qat_loss": rvq3_qat_loss,
        "tzf7_bytes": tzf7_rep.total_bytes,
        "tzf8_vq_bytes": tzf8_vq_rep.total_bytes,
        "tzf8_rvq_bytes": tzf8_rvq_rep.total_bytes,
        "verify_frames": tzf8_rvq_rep.verify_frames,
    }));

    Ok((
        fp32_loss,
        int4_qat_loss,
        vq2_qat_loss,
        rvq3_qat_loss,
        tzf7_rep.total_bytes,
        tzf8_vq_rep.total_bytes,
        tzf8_rvq_rep.total_bytes,
    ))
}

/// Runs the built-in end-to-end smoke test across CPU and the default GPU backend (Metal on
/// macOS, CUDA with `--features cuda`):
/// - Forward -> `FusedTdtLossFn` + `FusedCtcLossFn` -> backward -> `AdamW`
/// - INT4g64 QAT (`FusedGroupQatSteFn`)
/// - 2-bit 4D-VQ & 3-bit 4D-RVQ QAT (`FusedVq4dQatFn` with trainable `C1` / `C2`)
/// - `TZF7` & `TZF8` export -> clean-room `SonaAsrEngine::from_bytes` reload & `transcribe()`.
///
/// # Errors
/// Returns [`AudioTrainError`] if any kernel, backward pass, quantization export, or clean-room
/// reload check fails.
pub fn run_smoke_test() -> Result<SmokeTestReport> {
    let mut backends = Vec::new();

    // 1. CPU verification
    let cpu_dev = Device::new(Arc::new(CpuContext::new()))?;
    let cpu_res = smoke_test_on_device("cpu", &cpu_dev)?;
    backends.push("cpu".to_owned());

    // 2. GPU verification (Metal on macOS, CUDA when `--features cuda` is enabled)
    #[cfg(feature = "cuda")]
    let last = {
        let cuda_dev = Device::new(Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?))?;
        let gpu_res = smoke_test_on_device("cuda", &cuda_dev)?;
        backends.push("cuda".to_owned());
        gpu_res
    };
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    let last = {
        let metal_dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
        let gpu_res = smoke_test_on_device("metal", &metal_dev)?;
        backends.push("metal".to_owned());
        gpu_res
    };
    #[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
    let last = cpu_res;
    let _ = cpu_res;

    emit_colt_metric(&serde_json::json!({
        "phase": "smoke_test_done",
        "backends": backends,
        "status": "ok",
    }));

    Ok(SmokeTestReport {
        backends,
        fp32_loss: last.0,
        int4_qat_loss: last.1,
        vq2_qat_loss: last.2,
        rvq3_qat_loss: last.3,
        tzf7_bytes: last.4,
        tzf8_vq_bytes: last.5,
        tzf8_rvq_bytes: last.6,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_wav_vocab_and_checkpoint_roundtrip() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wav_path = dir.path().join("utt0.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&wav_path, spec)
            .map_err(|e| AudioTrainError::InvalidArg(format!("wav create: {e}")))?;
        for i in 0..4800 {
            let t = (i as f32) / (SAMPLE_RATE as f32);
            let s = (0.3 * (2.0 * PI * 440.0 * t).sin() * 32767.0) as i16;
            writer
                .write_sample(s)
                .map_err(|e| AudioTrainError::InvalidArg(format!("wav write: {e}")))?;
        }
        writer
            .finalize()
            .map_err(|e| AudioTrainError::InvalidArg(format!("wav finalize: {e}")))?;

        let vocab_path = dir.path().join("tokens.json");
        let pieces = default_vocab_pieces(16);
        fs::write(
            &vocab_path,
            serde_json::to_string(&pieces)
                .map_err(|e| AudioTrainError::InvalidArg(format!("vocab json: {e}")))?,
        )?;
        let vocab = AsrVocab::from_json_file(&vocab_path)?;
        assert_eq!(vocab.len(), 16);

        let manifest_path = dir.path().join("train.jsonl");
        let entry = serde_json::json!({
            "audio": wav_path.file_name().and_then(|s| s.to_str()).unwrap_or("utt0.wav"),
            "text": "你好 Rust ASR"
        });
        fs::write(&manifest_path, format!("{entry}\n"))?;

        let samples = load_manifest_jsonl(&manifest_path, &vocab)?;
        assert_eq!(samples.len(), 1);
        assert!(samples[0].num_frames >= 25);
        assert!(!samples[0].targets.is_empty());

        let cpu_dev = Device::new(Arc::new(CpuContext::new()))?;
        let mut cfg = ZapformerTrainConfig::preset_tiny_smoke();
        cfg.steps = 2;
        cfg.out_dir = dir.path().join("run");
        let rep = train_zapformer(&cpu_dev, &cfg, &samples)?;
        assert_eq!(rep.steps, 2);
        assert!(rep.final_loss.is_finite());
        assert!(rep.final_checkpoint.exists());

        let reloaded = ZapformerModel::new(&cpu_dev, cfg.model)?;
        let loaded = load_asr_checkpoint(&rep.final_checkpoint, &reloaded, &cpu_dev)?;
        assert!(loaded > 20);
        Ok(())
    }

    #[test]
    fn smoke_test_end_to_end() -> Result<()> {
        let rep = run_smoke_test()?;
        assert!(!rep.backends.is_empty());
        assert!(rep.fp32_loss.is_finite());
        assert!(rep.int4_qat_loss.is_finite());
        assert!(rep.vq2_qat_loss.is_finite());
        assert!(rep.rvq3_qat_loss.is_finite());
        assert!(rep.tzf7_bytes > 0);
        assert!(rep.tzf8_vq_bytes > 0);
        assert!(rep.tzf8_rvq_bytes > 0);
        Ok(())
    }
}
