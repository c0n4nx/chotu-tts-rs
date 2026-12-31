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

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(not(unix))]
use std::{
    io::{Read, Seek, SeekFrom},
    sync::Mutex,
};

use rand::{Rng, SeedableRng, rngs::StdRng};
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde::Deserialize;
use tensa_audio_train::{
    AudioTrainError, CtcLossConfig, FusedCtcLossFn, FusedLinearTdtLossFn, RealMicAugConfig, Result,
    SeqLossReduction, TdtLossConfig, real_mic_augment_fbank,
};
use tensa_autograd::Variable;
use tensa_core::amp::{AutocastGuard, AutocastPolicy, bump_autocast_epoch};
use tensa_cpu::CpuContext;
use tensa_nn::{Linear, Module, Parameter};
use tensa_ops::{
    SharedOptimFusedOps, SharedQatOps, SharedSeqBlockOps, SharedSeqLossOps, TrainBackend,
};
use tensa_optim::{AdamW, Ema, Optimizer, ParamGroup, compute_grad_clip_guard};
use tensa_tensor::{Device, PrimBackend, Tensor};
use tinyasr_core::{FBANK_BINS, Fbank, SAMPLE_RATE};
use tracing::info;

use crate::{
    config::{QatMode, ZapformerTrainConfig},
    export::{
        ExportFormat, TzfExportOptions, default_vocab_pieces, export_model_to_tzf,
        export_model_to_tzf_bytes,
    },
    model::ZapformerModel,
};

/// Kaldi log-Mel floor (`ln(1.1920929e-7)`) used for padding and silence frames.
const FBANK_PAD_VAL: f32 = -15.942_385;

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
    /// Utterance identifier (used to look up optional offline teacher encoder representations).
    pub utt_id: String,
    /// Flattened `[T_fbank, 80]` Kaldi log-Mel filterbank features from `tinyasr_core::Fbank`.
    pub feats: Vec<f32>,
    /// Number of 100 Hz Fbank frames (`feats.len() / 80`).
    pub num_frames: usize,
    /// Non-blank target token IDs (`1..vocab_size`), empty for silence hard negatives.
    pub targets: Vec<u32>,
    /// Original transcript text.
    pub text: String,
}

/// Converts an IEEE-754 half-precision (`binary16`) bit pattern to `f32` without `unsafe`.
#[inline]
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let val = (mant as f32) * (2.0_f32).powi(-24);
            if sign != 0 { -val } else { val }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

#[cfg(unix)]
fn read_file_exact_at(file: &fs::File, offset: u64, buf: &mut [u8]) -> io::Result<()> {
    file.read_exact_at(buf, offset)
}

#[cfg(not(unix))]
fn read_file_exact_at(file: &Mutex<fs::File>, offset: u64, buf: &mut [u8]) -> io::Result<()> {
    let mut fh = file
        .lock()
        .map_err(|_| io::Error::other("file lock poisoned"))?;
    fh.seek(SeekFrom::Start(offset))?;
    fh.read_exact(buf)
}

#[derive(Debug, Clone)]
struct FbankMmapEntry {
    utt_id: String,
    frame_offset: u64,
    num_frames: usize,
    targets: Vec<u32>,
    text: String,
}

/// Page-cached, zero-`unsafe` reader over the flat float16 Fbank cache written by
/// `distill_from_tinyasr.py --prepare-only` (`index.json` + `train_fbank.f16` + optional
/// `train_tokens.json`).
#[derive(Debug)]
pub struct FbankMmapDataset {
    entries: Vec<FbankMmapEntry>,
    sorted_indices: Vec<usize>,
    #[cfg(unix)]
    bin_file: fs::File,
    #[cfg(not(unix))]
    bin_file: Mutex<fs::File>,
}

impl FbankMmapDataset {
    /// Total number of training utterances in the dataset.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the dataset contains zero utterances.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Reads utterance `idx` from the float16 binary cache on demand (served from OS page cache).
    ///
    /// # Errors
    /// Returns [`AudioTrainError`] on out-of-bounds index or I/O failure.
    pub fn read_sample(&self, idx: usize) -> Result<AsrSample> {
        let e = self
            .entries
            .get(idx)
            .ok_or_else(|| AudioTrainError::InvalidArg(format!("dataset index {idx} OOB")))?;
        let n_elems = e.num_frames * FBANK_BINS;
        let byte_off = e.frame_offset * (FBANK_BINS as u64) * 2;
        let mut raw = vec![0u8; n_elems * 2];
        read_file_exact_at(&self.bin_file, byte_off, &mut raw)?;
        let mut feats = Vec::with_capacity(n_elems);
        for &chunk in raw.as_chunks::<2>().0 {
            feats.push(f16_to_f32(u16::from_le_bytes(chunk)));
        }
        Ok(AsrSample {
            utt_id: e.utt_id.clone(),
            feats,
            num_frames: e.num_frames,
            targets: e.targets.clone(),
            text: e.text.clone(),
        })
    }

    /// Returns length-sorted utterance indices for efficient length-bucketed batching.
    #[must_use]
    pub fn sorted_indices(&self) -> &[usize] {
        &self.sorted_indices
    }
}

/// Loads a shared float16 Fbank cache directory (`index.json` + `train_fbank.f16`, plus optional
/// `train_tokens.json` with exact SentencePiece token IDs).
///
/// # Errors
/// Propagates filesystem or JSON schema errors.
pub fn load_fbank_mmap_dataset(cache_dir: &Path, vocab: &AsrVocab) -> Result<FbankMmapDataset> {
    let idx_path = cache_dir.join("index.json");
    let bin_path = cache_dir.join("train_fbank.f16");
    let raw = fs::read_to_string(&idx_path)?;
    let root: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| AudioTrainError::InvalidArg(format!("parse {}: {e}", idx_path.display())))?;
    let train_entries = root
        .get("train")
        .and_then(|v| v.get("entries"))
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| {
            AudioTrainError::InvalidArg(format!(
                "missing train.entries array in {}",
                idx_path.display()
            ))
        })?;

    // Optional pre-encoded exact SentencePiece tokens written by `distill_from_tinyasr.py --prepare-only`.
    let pre_tokens: Option<Vec<Vec<u32>>> = {
        let tok_path = cache_dir.join("train_tokens.json");
        if tok_path.is_file() {
            let traw = fs::read_to_string(&tok_path)?;
            let parsed: Vec<Vec<u32>> = serde_json::from_str(&traw).map_err(|e| {
                AudioTrainError::InvalidArg(format!("parse {}: {e}", tok_path.display()))
            })?;
            if parsed.len() == train_entries.len() {
                info!(
                    path = %tok_path.display(),
                    count = parsed.len(),
                    "loaded exact pre-encoded SentencePiece train_tokens.json"
                );
                Some(parsed)
            } else {
                None
            }
        } else {
            None
        }
    };

    let max_valid = (vocab.len().saturating_sub(1)).max(1) as u32;
    let mut entries = Vec::with_capacity(train_entries.len());
    for (i, row) in train_entries.iter().enumerate() {
        let arr = row.as_array().ok_or_else(|| {
            AudioTrainError::InvalidArg(format!("train.entries[{i}] must be 5-element array"))
        })?;
        if arr.len() < 5 {
            continue;
        }
        let utt_id = arr[0].as_str().unwrap_or("").to_owned();
        let slice_name = arr[1].as_str().unwrap_or("");
        let text = arr[2].as_str().unwrap_or("").to_owned();
        let frame_offset = arr[3].as_u64().unwrap_or(0);
        let num_frames = arr[4].as_u64().unwrap_or(0) as usize;
        if num_frames < 11 {
            continue;
        }
        let is_silence = slice_name == "silence" || text.trim().is_empty();
        let targets = if is_silence {
            Vec::new()
        } else if let Some(ref pt) = pre_tokens {
            pt[i]
                .iter()
                .copied()
                .filter(|&id| id > 0)
                .map(|id| id.min(max_valid))
                .collect()
        } else {
            vocab.encode(&text)
        };
        entries.push(FbankMmapEntry {
            utt_id,
            frame_offset,
            num_frames,
            targets,
            text,
        });
    }

    if entries.is_empty() {
        return Err(AudioTrainError::InvalidArg(format!(
            "fbank cache {} yielded 0 valid training utterances",
            cache_dir.display()
        )));
    }

    let mut sorted_indices: Vec<usize> = (0..entries.len()).collect();
    sorted_indices.sort_by_key(|&i| entries[i].num_frames);

    let bin_file = fs::File::open(&bin_path)?;
    #[cfg(not(unix))]
    let bin_file = Mutex::new(bin_file);

    Ok(FbankMmapDataset {
        entries,
        sorted_indices,
        bin_file,
    })
}

/// Optional offline Official 67.2M Teacher encoder output cache (`teacher_enc_index.json` +
/// `train_teacher_enc.f16`) for zero-teacher-overhead GPU `EncKD` (MSE + Cosine) distillation.
#[derive(Debug)]
pub struct TeacherEncCache {
    /// Teacher output hidden dimension (e.g. `512` for Official `TinyASR zh`).
    pub enc_dim: usize,
    entries: BTreeMap<String, (u64, usize)>,
    #[cfg(unix)]
    bin_file: fs::File,
    #[cfg(not(unix))]
    bin_file: Mutex<fs::File>,
}

impl TeacherEncCache {
    /// Opens an offline teacher encoder cache directory produced by
    /// `distill_from_tinyasr.py --export-teacher-cache`.
    ///
    /// # Errors
    /// Propagates filesystem or JSON schema errors.
    pub fn open(cache_dir: &Path) -> Result<Self> {
        let idx_path = cache_dir.join("teacher_enc_index.json");
        let bin_path = cache_dir.join("train_teacher_enc.f16");
        let raw = fs::read_to_string(&idx_path)?;
        let root: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
            AudioTrainError::InvalidArg(format!("parse {}: {e}", idx_path.display()))
        })?;
        let enc_dim = root
            .get("enc_dim")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| AudioTrainError::InvalidArg("missing enc_dim in teacher index".into()))?
            as usize;
        if enc_dim == 0 {
            return Err(AudioTrainError::InvalidArg(
                "teacher enc_dim must be > 0".into(),
            ));
        }
        let mut entries = BTreeMap::new();
        if let Some(obj) = root.get("entries").and_then(serde_json::Value::as_object) {
            for (utt_id, val) in obj {
                if let Some(arr) = val.as_array()
                    && arr.len() >= 2
                    && let (Some(off), Some(t_out)) = (arr[0].as_u64(), arr[1].as_u64())
                {
                    entries.insert(utt_id.clone(), (off, t_out as usize));
                }
            }
        }
        if entries.is_empty() {
            return Err(AudioTrainError::InvalidArg(format!(
                "teacher encoder cache {} contains 0 entries",
                cache_dir.display()
            )));
        }
        let bin_file = fs::File::open(&bin_path)?;
        #[cfg(not(unix))]
        let bin_file = Mutex::new(bin_file);
        Ok(Self {
            enc_dim,
            entries,
            bin_file,
        })
    }

    /// Reads up to `max_t_out` frames of teacher encoder output for `utt_id` into `dst`
    /// (`[max_t_out, enc_dim]`) and returns the number of frames populated (`0` if absent).
    ///
    /// # Errors
    /// Propagates filesystem read errors.
    pub fn read_into(&self, utt_id: &str, max_t_out: usize, dst: &mut [f32]) -> Result<usize> {
        let Some(&(frame_offset, t_out)) = self.entries.get(utt_id) else {
            return Ok(0);
        };
        let t_copy = t_out.min(max_t_out);
        if t_copy == 0 {
            return Ok(0);
        }
        let n_elems = t_copy * self.enc_dim;
        let byte_off = frame_offset * (self.enc_dim as u64) * 2;
        let mut raw = vec![0u8; n_elems * 2];
        read_file_exact_at(&self.bin_file, byte_off, &mut raw)?;
        for (dst_v, &chunk) in dst[..n_elems].iter_mut().zip(raw.as_chunks::<2>().0) {
            *dst_v = f16_to_f32(u16::from_le_bytes(chunk));
        }
        Ok(t_copy)
    }
}

#[inline]
fn log_add_exp(a: f32, b: f32) -> f32 {
    let m = a.max(b);
    let d = (a - b).abs();
    m + (-d).exp().ln_1p()
}

/// Applies frame-count-preserving real-microphone acoustic augmentation to a single utterance's
/// `[num_frames, 80]` Kaldi log-Mel spectrogram:
/// 1. 4-tap exponential room reverberation smear (`logaddexp` at lags 1, 2, 4, 8)
/// 2. Random gain shift (`-15 dB` to `+11 dB`)
/// 3. Microphone EQ tilt across the 80 Mel bins
/// 4. Power-domain colored background noise (`SNR 5-28 dB`)
/// 5. Kaldi-safe mean-filled SpecAugment (`2` frequency masks, `2` time masks)
pub fn apply_real_mic_augment(
    feats: &mut [f32],
    num_frames: usize,
    is_speech: bool,
    rng: &mut StdRng,
) {
    if num_frames == 0 || feats.len() < num_frames * FBANK_BINS {
        return;
    }
    let slice = &mut feats[..num_frames * FBANK_BINS];
    let mut freq_axis = [0.0f32; FBANK_BINS];
    for (k, v) in freq_axis.iter_mut().enumerate() {
        *v = -1.0 + 2.0 * (k as f32) / ((FBANK_BINS - 1) as f32);
    }

    // 1. Room reverberation smear in log-mel power domain (50% prob)
    if is_speech && num_frames >= 20 && rng.random::<f32>() < 0.50 {
        let decay_ln = rng.random_range(-1.1_f32..-0.35_f32);
        let wet_ln = rng.random_range(-2.6_f32..-0.9_f32);
        let mut rev = slice.to_vec();
        let mut next = vec![FBANK_PAD_VAL; slice.len()];
        for lag in [1usize, 2, 4, 8] {
            if lag < num_frames {
                let shift_delta = decay_ln * (lag as f32);
                for t in 0..num_frames {
                    let row_off = t * FBANK_BINS;
                    if t >= lag {
                        let prev_off = (t - lag) * FBANK_BINS;
                        for f in 0..FBANK_BINS {
                            next[row_off + f] =
                                log_add_exp(rev[row_off + f], rev[prev_off + f] + shift_delta);
                        }
                    } else {
                        next[row_off..row_off + FBANK_BINS]
                            .copy_from_slice(&rev[row_off..row_off + FBANK_BINS]);
                    }
                }
                std::mem::swap(&mut rev, &mut next);
            }
        }
        for (dst, r) in slice.iter_mut().zip(&rev) {
            *dst = log_add_exp(*dst, *r + wet_ln);
        }
    }

    // 2. Random mic gain shift (-15 dB to +11 dB)
    if is_speech && num_frames >= 8 && rng.random::<f32>() < 0.75 {
        let gain = rng.random_range(-3.5_f32..2.5_f32);
        for v in slice.iter_mut() {
            *v = (*v + gain).max(FBANK_PAD_VAL);
        }
    }

    // 3. Microphone EQ tilt across 80 Mel bins
    if is_speech && num_frames >= 8 && rng.random::<f32>() < 0.55 {
        let c1 = rng.random_range(-1.5_f32..1.5_f32);
        let c2 = rng.random_range(-0.6_f32..0.6_f32);
        let mut eq = [0.0f32; FBANK_BINS];
        for k in 0..FBANK_BINS {
            let x = freq_axis[k];
            eq[k] = c1 * x + c2 * (x * x - 0.33);
        }
        for frame in slice.as_chunks_mut::<FBANK_BINS>().0 {
            for (v, &e) in frame.iter_mut().zip(&eq) {
                *v = (*v + e).max(FBANK_PAD_VAL);
            }
        }
    }

    // 4. Power-domain additive colored background noise (SNR 5-28 dB)
    if is_speech && num_frames >= 16 && rng.random::<f32>() < 0.65 {
        let sig_level = slice.iter().copied().sum::<f32>() / (slice.len() as f32);
        let noise_base = (sig_level - rng.random_range(1.2_f32..6.5_f32)).max(FBANK_PAD_VAL);
        let tilt = rng.random_range(-2.2_f32..1.0_f32);
        for frame in slice.as_chunks_mut::<FBANK_BINS>().0 {
            for (k, v) in frame.iter_mut().enumerate() {
                // Fast approximate Gaussian jitter via sum of 3 uniforms
                let jitter =
                    (rng.random::<f32>() + rng.random::<f32>() + rng.random::<f32>() - 1.5) * 1.4;
                let n = (noise_base + tilt * freq_axis[k] + jitter).max(FBANK_PAD_VAL);
                *v = log_add_exp(*v, n);
            }
        }
    }

    // 5. Kaldi-safe mean-filled SpecAugment (NEVER 0.0!)
    if num_frames >= 8 {
        let fill_val = slice.iter().copied().sum::<f32>() / (slice.len() as f32);
        for _ in 0..2 {
            let fw = rng.random_range(0..=14usize.min(FBANK_BINS / 4));
            if fw > 0 {
                let f0 = rng.random_range(0..=(FBANK_BINS - fw));
                for frame in slice.as_chunks_mut::<FBANK_BINS>().0 {
                    frame[f0..f0 + fw].fill(fill_val);
                }
            }
        }
        let max_tw = 25usize.min((num_frames / 6).max(1));
        for _ in 0..2 {
            let tw = rng.random_range(0..=max_tw);
            if tw > 0 {
                let t0 = rng.random_range(0..=(num_frames - tw));
                slice[t0 * FBANK_BINS..(t0 + tw) * FBANK_BINS].fill(fill_val);
            }
        }
    }
}

/// Computes host-side monotonic pruned TDT window offsets (`[B, max_t_out]`) and flattened
/// decoder-projection `index_select` indices (`[B * max_t_out * s_eff]`) with zero GPU syncs.
#[must_use]
pub fn build_pruned_tdt_offsets(
    enc_lengths: &[i32],
    target_lengths: &[i32],
    max_t_out: usize,
    max_u: usize,
    prune_range: usize,
) -> Option<(Vec<i32>, Vec<i32>, usize)> {
    let u_plus_1 = max_u + 1;
    if prune_range == 0 || prune_range >= u_plus_1 {
        return None;
    }
    let b = enc_lengths.len();
    let s_eff = prune_range;
    let mut offsets = vec![0i32; b * max_t_out];
    let mut dp_flat_idx = Vec::with_capacity(b * max_t_out * s_eff);

    for bi in 0..b {
        let t_len = (enc_lengths[bi].max(1) as usize).min(max_t_out);
        let u_len = (target_lengths[bi].max(0) as usize).min(max_u);
        let max_off = (u_len + 1).saturating_sub(s_eff);
        let denom = t_len.saturating_sub(1).max(1) as f32;
        for t in 0..max_t_out {
            let off = if max_off == 0 || t == 0 {
                0usize
            } else if t >= t_len.saturating_sub(1) {
                max_off
            } else {
                (((t as f32) / denom) * (max_off as f32))
                    .round()
                    .clamp(0.0, max_off as f32) as usize
            };
            offsets[bi * max_t_out + t] = off as i32;
            let row_base = bi * u_plus_1;
            for s in 0..s_eff {
                let u = (off + s).min(max_u);
                dp_flat_idx.push((row_base + u) as i32);
            }
        }
    }
    Some((offsets, dp_flat_idx, s_eff))
}

/// Collated mini-batch ready for GPU forward + fused TDT/CTC loss.
#[derive(Debug, Clone)]
pub struct AsrBatch {
    /// Batch size `B`.
    pub batch_size: usize,
    /// Padded input 100 Hz Fbank frame length `max_t_in`.
    pub max_t_in: usize,
    /// Unpadded input 100 Hz Fbank frame lengths `[B]`.
    pub feat_lengths: Vec<i32>,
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
/// Kaldi log-Mel Fbank features via `tinyasr_core::Fbank`.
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
            utt_id: format!("manifest_{line_no}"),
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

    let mut feats = vec![FBANK_PAD_VAL; b * max_t_in * FBANK_BINS];
    let mut feat_lengths = Vec::with_capacity(b);
    let mut enc_lengths = Vec::with_capacity(b);
    let mut targets = vec![0i32; b * max_u];
    let padded_u = max_u + context_size;
    let mut padded_targets = vec![0i32; b * padded_u];
    let mut target_lengths = Vec::with_capacity(b);

    for (bi, s) in samples.iter().enumerate() {
        let nf = s.num_frames.min(max_t_in);
        feat_lengths.push(nf as i32);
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
        feat_lengths,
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

/// Summary returned after [`train_zapformer`] or [`train_zapformer_mmap`] completes.
#[derive(Debug, Clone)]
pub struct TrainReport {
    /// Steps completed.
    pub steps: usize,
    /// Final total loss (TDT + weighted CTC + optional EncKD).
    pub final_loss: f32,
    /// Final TDT loss component.
    pub final_tdt_loss: f32,
    /// Final CTC loss component (`0.0` when disabled).
    pub final_ctc_loss: f32,
    /// Final offline teacher encoder KD loss (`0.0` when disabled).
    pub final_enc_kd_loss: f32,
    /// Path to the final saved `.safetensors` checkpoint.
    pub final_checkpoint: PathBuf,
    /// True if stopped cleanly on `COLT_PREEMPT_FILE` cooperative yield (caller exits `75`).
    pub preempted: bool,
}

pub(crate) fn should_preempt() -> bool {
    std::env::var("COLT_PREEMPT_FILE")
        .ok()
        .is_some_and(|p| !p.is_empty() && Path::new(&p).exists())
}

/// Computes masked MSE + Cosine Encoder KD loss between student `enc_out` (`[B, T_out, D_s]`)
/// and precomputed clean Official Teacher `t_enc` (`[B, T_out, D_t]`).
pub(crate) fn compute_enc_kd_loss<B: PrimBackend>(
    s_enc: &Variable<B>,
    t_enc: &Variable<B>,
    mask_t: &Variable<B>,
    enc_adapter: &Linear<B>,
) -> Result<Variable<B>> {
    let proj = enc_adapter.forward(s_enc)?; // [B, T_out, D_t]
    let d_t = t_enc.dims()[2] as f32;
    let mask_3d = mask_t.unsqueeze(-1)?; // [B, T_out, 1]
    let denom = mask_t.sum_all()?.clamp(1.0, f32::MAX)?;

    let mse_per_frame = proj
        .sub(t_enc)?
        .square()?
        .sum_dim(-1, false)?
        .mul_scalar(1.0 / d_t)?;
    let mse = mse_per_frame.mul(mask_t)?.sum_all()?.div(&denom)?;

    let dot = proj.mul(t_enc)?.sum_dim(-1, false)?;
    let n_s = proj
        .square()?
        .sum_dim(-1, false)?
        .add_scalar(1e-6)?
        .sqrt()?;
    let n_t = t_enc
        .square()?
        .sum_dim(-1, false)?
        .add_scalar(1e-6)?
        .sqrt()?;
    let cos_sim = dot.div(&n_s.mul(&n_t)?)?;
    let cos_loss = cos_sim
        .mul_scalar(-1.0)?
        .add_scalar(1.0)?
        .mul(mask_t)?
        .sum_all()?
        .div(&denom)?;

    let _ = mask_3d;
    Ok(mse.add(&cos_loss)?)
}

struct EncKdStep<'a, B: PrimBackend> {
    teacher_enc: &'a Tensor<B>,
    mask_t: &'a Tensor<B>,
    adapter: &'a Linear<B>,
    weight: f32,
}

struct StepOps<'a, B: PrimBackend + TrainBackend> {
    seq_ops: &'a Arc<SharedSeqLossOps<B>>,
    sb_ops: &'a Arc<SharedSeqBlockOps<B>>,
    optim_ops: &'a SharedOptimFusedOps<B>,
    qat_ops: Option<&'a Arc<SharedQatOps<B>>>,
}

/// Computes zero-sync per-token loss normalization scales `(tdt_scale, ctc_scale)` from
/// `target_lengths` so `FusedLinearTdtLossFn` and `FusedCtcLossFn` (whose `SeqLossReduction::Mean`
/// averages over `batch` while summing over `U` tokens) match PyTorch's per-token loss scale
/// (`~1.0–3.5`) and never drown out `EncKD` (`~0.5–1.0`) or trigger length-dependent gradient spikes.
#[must_use]
pub(crate) fn batch_token_norm_scales(target_lengths: &[i32]) -> (f32, f32) {
    if target_lengths.is_empty() {
        return (1.0, 1.0);
    }
    let n = target_lengths.len() as f32;
    let avg_u_plus_1 = target_lengths
        .iter()
        .map(|&u| (u.max(0) as f32) + 1.0)
        .sum::<f32>()
        / n;
    let avg_u = target_lengths.iter().map(|&u| u.max(1) as f32).sum::<f32>() / n;
    (1.0 / avg_u_plus_1.max(1.0), 1.0 / avg_u.max(1.0))
}

/// Applies GPU-native `real_mic_augment_fbank` while preserving exact `-15.942385` padding frames
/// (`t >= feat_lengths[b]`) and leaving silence hard-negative utterances (`target_lengths[b] == 0`)
/// untouched — preventing tail-frame noise from corrupting causal running norms or silence training.
pub(crate) fn apply_masked_real_mic_augment<B: PrimBackend>(
    dev: &Device<B>,
    clean_feats: &Tensor<B>,
    batch: &AsrBatch,
    seed: u64,
) -> Result<Tensor<B>> {
    let b = batch.batch_size;
    let max_t = batch.max_t_in;
    let mut mask_host = vec![0.0f32; b * max_t];
    let mut any_speech = false;
    for bi in 0..b {
        if batch.target_lengths[bi] <= 0 {
            continue;
        }
        let valid_t = (batch.feat_lengths[bi].max(0) as usize).min(max_t);
        if valid_t > 0 {
            any_speech = true;
            mask_host[bi * max_t..bi * max_t + valid_t].fill(1.0);
        }
    }
    if !any_speech {
        return Ok(clean_feats.clone());
    }
    let aug = real_mic_augment_fbank(clean_feats, &RealMicAugConfig::default(), seed)?;
    let mask = Tensor::from_slice_f32(dev, &mask_host, [b, max_t, 1])?;
    let inv_mask = mask.mul_scalar(-1.0)?.add_scalar(1.0)?;
    Ok(aug.mul(&mask)?.add(&clean_feats.mul(&inv_mask)?)?)
}

/// Runs a single Zapformer v10 + logit-free `FusedLinearTdtLossFn` + `FusedCtcLossFn` + optional
/// Offline EncKD step with cached `tensa 0.20.1` fused ops, zero-sync masked GPU real-mic
/// augmentation, per-token TDT/CTC normalization, zero-sync device gradient clip guard, and
/// optional BF16 Tensor Core autocast.
///
/// When `read_losses` is `false`, performs **zero** GPU-to-CPU host synchronizations for the
/// entire step (returns `None`).
fn run_training_step<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    model: &ZapformerModel<B>,
    batch: &AsrBatch,
    ops: &StepOps<'_, B>,
    tdt_cfg: TdtLossConfig,
    ctc_cfg: CtcLossConfig,
    ctc_weight: f32,
    prune_range: usize,
    bf16: bool,
    aug_seed: Option<u64>,
    enc_kd: Option<EncKdStep<'_, B>>,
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
        feats_t = apply_masked_real_mic_augment(dev, &feats_t, batch, seed)?;
    }
    let feats_v = Variable::constant(feats_t);
    let padded_u = batch.max_u + model.cfg.context_size;
    let padded_targets_t =
        Tensor::from_slice_i32(dev, &batch.padded_targets, [batch.batch_size, padded_u])?;
    let targets_t = Tensor::from_slice_i32(dev, &batch.targets, [batch.batch_size, batch.max_u])?;
    let enc_lens_t = Tensor::from_slice_i32(dev, &batch.enc_lengths, [batch.batch_size])?;
    let tgt_lens_t = Tensor::from_slice_i32(dev, &batch.target_lengths, [batch.batch_size])?;
    let (tdt_tok_scale, ctc_tok_scale) = batch_token_norm_scales(&batch.target_lengths);

    let max_t_out = model.output_frames(batch.max_t_in).max(1);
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
        let _amp_guard = bf16.then(|| AutocastGuard::enter(AutocastPolicy::Bf16));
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

        // Stream 4 utterances at a time through Linear + GPU TDT loss (zero full [B,T,S,V] logits)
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
            // Keep EncKD numerically exact in FP32
            let _fp32_guard = AutocastGuard::enter(AutocastPolicy::Off);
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

    // Zero-sync device-side gradient clipping & non-finite guard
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
            "non-finite training loss: total={total_val}, tdt={tdt_val}, ctc={ctc_val}, enc_kd={kd_val}"
        )));
    }
    Ok(Some((total_val, tdt_val, ctc_val, kd_val)))
}

enum TrainSource<'a> {
    InMemory {
        samples: &'a [AsrSample],
        sorted: Vec<usize>,
    },
    Mmap(&'a FbankMmapDataset),
}

impl TrainSource<'_> {
    fn len(&self) -> usize {
        match self {
            Self::InMemory { samples, .. } => samples.len(),
            Self::Mmap(ds) => ds.len(),
        }
    }

    fn sorted_indices(&self) -> &[usize] {
        match self {
            Self::InMemory { sorted, .. } => sorted,
            Self::Mmap(ds) => ds.sorted_indices(),
        }
    }

    fn sample_batch(&self, batch_size: usize, rng: &mut StdRng) -> Result<Vec<AsrSample>> {
        let sorted = self.sorted_indices();
        let n = sorted.len();
        let bucket_window = (batch_size * 16).min(n).max(batch_size.min(n));
        let lo = if n > bucket_window {
            rng.random_range(0..=(n - bucket_window))
        } else {
            0
        };
        let hi = (lo + bucket_window).min(n);

        let mut out = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            let pick = sorted[rng.random_range(lo..hi)];
            let s = match self {
                Self::InMemory { samples, .. } => samples[pick].clone(),
                Self::Mmap(ds) => ds.read_sample(pick)?,
            };
            out.push(s);
        }
        Ok(out)
    }
}

fn run_stage_loop<B: PrimBackend + TrainBackend>(
    phase: &str,
    dev: &Device<B>,
    model: &ZapformerModel<B>,
    cfg: &ZapformerTrainConfig,
    source: &TrainSource<'_>,
    teacher_cache: Option<&TeacherEncCache>,
    ops: &StepOps<'_, B>,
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
        cfg.training.weight_decay,
    )]);
    // GPU-resident EMA for real training runs (skipped on tiny unit/smoke runs < 100 steps)
    let mut ema = if total_steps >= 100 {
        Some(
            Ema::new(&model_params, 0.999)
                .map_err(|e| AudioTrainError::InvalidArg(format!("ema init: {e}")))?,
        )
    } else {
        None
    };

    let batch_size = cfg.training.batch_size.max(1);
    let log_every = cfg.log_every.max(1);
    let save_every = cfg.save_every.max(1);
    let warmup = cfg.training.warmup_steps.min(total_steps / 5);
    let mut rng = StdRng::seed_from_u64(seed);
    let started = Instant::now();

    let mut last_loss = 0.0f32;
    let mut last_tdt = 0.0f32;
    let mut last_ctc = 0.0f32;
    let mut last_kd = 0.0f32;
    let mut consecutive_nonfinite = 0usize;

    emit_colt_metric(&serde_json::json!({
        "phase": format!("{phase}_start"),
        "recipe": cfg.name,
        "qat_mode": model.qat_mode.scheme_name(),
        "bf16": cfg.bf16,
        "prune_range": cfg.prune_range,
        "real_mic_aug": cfg.real_mic_aug,
        "teacher_enc_kd": enc_adapter.is_some(),
        "params": model.param_count(),
        "samples": source.len(),
        "total_steps": total_steps,
    }));

    for step in 0..total_steps {
        if should_preempt() {
            let ckpt_dir = std::env::var("COLT_CHECKPOINT_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|_| cfg.out_dir.join("preempt_ckpt"));
            let ckpt = ckpt_dir.join(format!("{phase}_step_{:06}.safetensors", step + 1));
            save_asr_checkpoint(&ckpt, model, step + 1)?;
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

        let owned_batch = source.sample_batch(batch_size, &mut rng)?;
        let picked: Vec<&AsrSample> = owned_batch.iter().collect();
        let batch = collate_batch(
            &picked,
            cfg.model.context_size,
            cfg.model.output_downsampling_factor,
        );

        let max_t_out = model.output_frames(batch.max_t_in).max(1);
        let teacher_tensors = if let (Some(tc), Some(_)) = (teacher_cache, &enc_adapter) {
            let mut t_buf = vec![0.0f32; batch.batch_size * max_t_out * tc.enc_dim];
            let mut m_buf = vec![0.0f32; batch.batch_size * max_t_out];
            let mut any_valid = false;
            for (bi, s) in owned_batch.iter().enumerate() {
                let valid_s = (batch.enc_lengths[bi].max(0) as usize).min(max_t_out);
                let dst =
                    &mut t_buf[bi * max_t_out * tc.enc_dim..(bi + 1) * max_t_out * tc.enc_dim];
                let t_got = tc.read_into(&s.utt_id, valid_s, dst)?;
                if t_got > 0 {
                    any_valid = true;
                    m_buf[bi * max_t_out..bi * max_t_out + t_got].fill(1.0);
                }
            }
            if any_valid {
                let tt =
                    Tensor::from_slice_f32(dev, &t_buf, [batch.batch_size, max_t_out, tc.enc_dim])?;
                let mt = Tensor::from_slice_f32(dev, &m_buf, [batch.batch_size, max_t_out])?;
                Some((tt, mt))
            } else {
                None
            }
        } else {
            None
        };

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

        let enc_kd_arg = match (&teacher_tensors, &enc_adapter) {
            (Some((tt, mt)), Some(ad)) => Some(EncKdStep {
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
        let step_res = run_training_step(
            dev,
            model,
            &batch,
            ops,
            tdt_cfg,
            ctc_cfg,
            cfg.training.ctc_weight,
            cfg.prune_range,
            cfg.bf16,
            aug_seed,
            enc_kd_arg,
            chunk_size,
            left_frames,
            &mut opt,
            &params,
            cfg.training.grad_clip,
            is_log_step,
        );
        match step_res {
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
                tracing::warn!(
                    step = step_1,
                    consec = consecutive_nonfinite,
                    error = %err,
                    "skipping unstable training step"
                );
                continue;
            }
        }
        if let Some(ref mut e) = ema {
            e.update(&model_params)
                .map_err(|err| AudioTrainError::InvalidArg(format!("ema update: {err}")))?;
        }

        if is_log_step {
            let elapsed = started.elapsed().as_secs_f64().max(1e-6);
            let steps_per_sec = (step_1 as f64) / elapsed;
            let eta_secs = ((total_steps - step_1) as f64) / steps_per_sec.max(1e-6);
            emit_colt_metric(&serde_json::json!({
                "phase": phase,
                "step": step_1,
                "total_steps": total_steps,
                "progress": (step_1 as f64) / (total_steps as f64),
                "eta_secs": eta_secs as u64,
                "lr": lr,
                "loss": last_loss,
                "metrics": {
                    "tdt": last_tdt,
                    "ctc": last_ctc,
                    "enc_kd": last_kd,
                    "steps_per_sec": (steps_per_sec * 100.0).round() / 100.0,
                },
                "qat_mode": model.qat_mode.scheme_name(),
            }));
        }

        if step_1 % save_every == 0 && step_1 < total_steps {
            let ckpt = cfg
                .out_dir
                .join(format!("{phase}_step_{step_1:06}.safetensors"));
            save_asr_checkpoint(&ckpt, model, step_1)?;
        }
    }

    if let Some(ref e) = ema {
        e.copy_to(&model_params);
    }

    Ok((total_steps, last_loss, last_tdt, last_ctc, last_kd, false))
}

fn train_zapformer_source<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    cfg: &ZapformerTrainConfig,
    source: &TrainSource<'_>,
    teacher_cache: Option<&TeacherEncCache>,
    vocab_pieces: Option<&[String]>,
) -> Result<TrainReport> {
    if source.len() == 0 {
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

    let two_stage = cfg.qat_steps > 0 && cfg.qat_mode != QatMode::None;
    let stage1_qat = if two_stage {
        QatMode::None
    } else {
        cfg.qat_mode
    };
    if stage1_qat != QatMode::None {
        model.set_qat_mode(
            stage1_qat,
            cfg.quantization.vq_k1,
            cfg.quantization.vq_k2,
            cfg.quantization.vq_group,
            cfg.seed,
        )?;
    }

    let seq_ops = Arc::new(dev.backend().load_seq_loss_ops()?);
    let sb_ops = Arc::new(dev.backend().load_seq_block_ops()?);
    let optim_ops = dev.backend().load_optim_fused_ops()?;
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

    let stage1_steps = cfg.effective_steps();
    let stage1_lr = if stage1_qat == QatMode::None {
        cfg.training.base_lr
    } else {
        cfg.training.qat_lr
    };
    let stage1_ops = StepOps {
        seq_ops: &seq_ops,
        sb_ops: &sb_ops,
        optim_ops: &optim_ops,
        qat_ops: if stage1_qat != QatMode::None {
            qat_ops.as_ref()
        } else {
            None
        },
    };
    let (s1_done, mut last_loss, mut last_tdt, mut last_ctc, mut last_kd, preempted) =
        run_stage_loop(
            if two_stage { "stage1_distill" } else { "train" },
            dev,
            &model,
            cfg,
            source,
            teacher_cache,
            &stage1_ops,
            tdt_cfg,
            ctc_cfg,
            stage1_steps,
            stage1_lr,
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
        save_asr_checkpoint(&s1_ckpt, &model, total_done)?;

        model.set_qat_mode(
            cfg.qat_mode,
            cfg.quantization.vq_k1,
            cfg.quantization.vq_k2,
            cfg.quantization.vq_group,
            cfg.seed.wrapping_add(777),
        )?;
        let stage2_ops = StepOps {
            seq_ops: &seq_ops,
            sb_ops: &sb_ops,
            optim_ops: &optim_ops,
            qat_ops: qat_ops.as_ref(),
        };
        let (s2_done, l2, tdt2, ctc2, kd2, preempted2) = run_stage_loop(
            "stage2_qat",
            dev,
            &model,
            cfg,
            source,
            teacher_cache,
            &stage2_ops,
            tdt_cfg,
            ctc_cfg,
            cfg.qat_steps,
            cfg.training.qat_lr,
            cfg.seed.wrapping_add(1),
        )?;
        last_loss = l2;
        last_tdt = tdt2;
        last_ctc = ctc2;
        last_kd = kd2;
        total_done += s2_done;
        if preempted2 {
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
    save_asr_checkpoint(&final_checkpoint, &model, total_done)?;

    if let Some(ref tzf_out) = cfg.export_tzf {
        let fmt = if cfg.format.eq_ignore_ascii_case("TZF8")
            || cfg.model.tied_output_embed
            || cfg.qat_mode.requires_tzf8()
        {
            ExportFormat::Tzf8
        } else {
            ExportFormat::Tzf7
        };
        let pieces = vocab_pieces.map(ToOwned::to_owned).unwrap_or_default();
        let mut opts = TzfExportOptions::new(fmt, cfg.qat_mode, pieces);
        opts.vq_k1 = cfg.quantization.vq_k1;
        opts.vq_k2 = cfg.quantization.vq_k2;
        opts.vq_group = cfg.quantization.vq_group;
        let rep = export_model_to_tzf(&model, tzf_out, &opts)?;
        info!(
            out = %tzf_out.display(),
            bytes = rep.total_bytes,
            vq = rep.num_vq_tensors,
            verify_frames = rep.verify_frames,
            "exported & verified TZF archive directly after tensa training"
        );
    }

    emit_colt_metric(&serde_json::json!({
        "phase": "train_done",
        "step": total_done,
        "total_steps": total_done,
        "progress": 1.0,
        "loss": last_loss,
        "metrics": {
            "tdt": last_tdt,
            "ctc": last_ctc,
            "enc_kd": last_kd,
        },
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

/// Runs the Zapformer v10 + TDT + CTC (+ optional QAT) training loop over in-memory `samples`.
///
/// # Errors
/// Propagates configuration, device, kernel, or I/O errors.
pub fn train_zapformer<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    cfg: &ZapformerTrainConfig,
    samples: &[AsrSample],
) -> Result<TrainReport> {
    let mut sorted: Vec<usize> = (0..samples.len()).collect();
    sorted.sort_by_key(|&i| samples[i].num_frames);
    let src = TrainSource::InMemory { samples, sorted };
    train_zapformer_source(dev, cfg, &src, None, None)
}

/// Runs the Zapformer v10 + Pruned TDT + CTC + optional Offline Official-Teacher `EncKD` +
/// optional Stage-2 3-bit 4D-RVQ QAT training loop directly over a float16 memmap Fbank cache.
///
/// # Errors
/// Propagates configuration, device, kernel, or I/O errors.
pub fn train_zapformer_mmap<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    cfg: &ZapformerTrainConfig,
    dataset: &FbankMmapDataset,
    teacher_cache: Option<&TeacherEncCache>,
    vocab_pieces: Option<&[String]>,
) -> Result<TrainReport> {
    let src = TrainSource::Mmap(dataset);
    train_zapformer_source(dev, cfg, &src, teacher_cache, vocab_pieces)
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
                utt_id: format!("smoke_{i}"),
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
    let sb_ops = Arc::new(dev.backend().load_seq_block_ops()?);
    let optim_ops = dev.backend().load_optim_fused_ops()?;
    let qat_ops = Arc::new(dev.backend().load_qat_ops()?);
    let fp32_step_ops = StepOps {
        seq_ops: &seq_ops,
        sb_ops: &sb_ops,
        optim_ops: &optim_ops,
        qat_ops: None,
    };
    let qat_step_ops = StepOps {
        seq_ops: &seq_ops,
        sb_ops: &sb_ops,
        optim_ops: &optim_ops,
        qat_ops: Some(&qat_ops),
    };
    let tdt_cfg = TdtLossConfig::tdt(0, &cfg.model.tdt_durations)
        .map_err(|e| AudioTrainError::InvalidArg(format!("smoke tdt cfg: {e}")))?
        .with_fastemit(0.001)
        .with_reduction(SeqLossReduction::Mean);
    let ctc_cfg = CtcLossConfig {
        blank: 0,
        zero_infinity: true,
        reduction: SeqLossReduction::Mean,
    };

    // 1. FP32 forward -> logit-free FusedLinearTdtLossFn + FusedCtcLossFn -> backward -> AdamW
    let mut model = ZapformerModel::new(dev, cfg.model.clone())?;
    let fp32_params = model.trainable_parameters();
    let mut fp32_opt = AdamW::new(vec![ParamGroup::new(fp32_params.clone(), 1e-3, 0.01)]);
    let (fp32_loss, fp32_tdt, fp32_ctc, _) = run_training_step(
        dev,
        &model,
        &batch,
        &fp32_step_ops,
        tdt_cfg,
        ctc_cfg,
        0.25,
        2,
        false,
        Some(42),
        None,
        4,
        8,
        &mut fp32_opt,
        &fp32_params,
        2.0,
        true,
    )?
    .expect("smoke read_losses=true");

    // 2. INT4g64 QAT step (`FusedGroupQatSteFn` + backward + AdamW)
    model.set_qat_mode(QatMode::Int4Group64, 16, 0, 0, 42)?;
    let int4_params = model.trainable_parameters();
    let mut int4_opt = AdamW::new(vec![ParamGroup::new(int4_params.clone(), 5e-4, 0.01)]);
    let (int4_qat_loss, _, _, _) = run_training_step(
        dev,
        &model,
        &batch,
        &qat_step_ops,
        tdt_cfg,
        ctc_cfg,
        0.25,
        0,
        false,
        None,
        None,
        0,
        0,
        &mut int4_opt,
        &int4_params,
        2.0,
        true,
    )?
    .expect("smoke read_losses=true");

    // Export TZF7 (INT4g64 + INT8) & verify clean-room `TinyAsrEngine` reload + transcribe!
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
    let (vq2_qat_loss, _, _, _) = run_training_step(
        dev,
        &vq_model,
        &batch,
        &qat_step_ops,
        tdt_cfg,
        ctc_cfg,
        0.25,
        2,
        false,
        None,
        None,
        0,
        0,
        &mut vq_opt,
        &vq_params,
        2.0,
        true,
    )?
    .expect("smoke read_losses=true");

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
    let (rvq3_qat_loss, _, _, _) = run_training_step(
        dev,
        &vq_model,
        &batch,
        &qat_step_ops,
        tdt_cfg,
        ctc_cfg,
        0.25,
        2,
        false,
        None,
        None,
        0,
        0,
        &mut rvq_opt,
        &rvq_params,
        2.0,
        true,
    )?
    .expect("smoke read_losses=true");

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
/// - `TZF7` & `TZF8` export -> clean-room `TinyAsrEngine::from_bytes` reload & `transcribe()`.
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

    #[test]
    fn mmap_fbank_teacher_enckd_pruned_tdt_two_stage_and_tzf_export() -> Result<()> {
        // 1. IEEE-754 half-precision exactness check
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert!((f16_to_f32(0xcbf9) - (-15.945_312_5)).abs() < 1e-2);

        let dir = tempfile::tempdir()?;
        let cache_dir = dir.path().join("fbank_cache");
        let teacher_dir = dir.path().join("teacher_cache");
        fs::create_dir_all(&cache_dir)?;
        fs::create_dir_all(&teacher_dir)?;

        // Write 2 speech + 1 silence utterances into float16 fbank cache + teacher enc cache
        let f32_to_f16 = |x: f32| -> u16 {
            let bits = x.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let mant = (bits >> 13) & 0x03ff;
            if exp <= 0 {
                sign
            } else if exp >= 31 {
                sign | 0x7c00
            } else {
                sign | ((exp as u16) << 10) | (mant as u16)
            }
        };

        let samples = synth_smoke_samples(16);
        let mut fbank_bytes = Vec::new();
        let mut entries = Vec::new();
        let mut train_tokens: Vec<Vec<u32>> = Vec::new();
        let mut frame_off = 0usize;

        let teacher_dim = 48usize;
        let mut t_bytes = Vec::new();
        let mut t_entries = serde_json::Map::new();
        let mut t_off = 0usize;

        for (i, s) in samples.iter().enumerate() {
            for &v in &s.feats {
                fbank_bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
            entries.push(serde_json::json!([
                s.utt_id,
                "zh",
                s.text,
                frame_off,
                s.num_frames
            ]));
            train_tokens.push(s.targets.clone());
            frame_off += s.num_frames;

            let t_out = ((s.num_frames - 7) / 2).div_ceil(2);
            for k in 0..(t_out * teacher_dim) {
                let v = ((i as f32 + 1.0) * 0.1) * ((k % 7) as f32 - 3.0);
                t_bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
            t_entries.insert(s.utt_id.clone(), serde_json::json!([t_off, t_out]));
            t_off += t_out;
        }
        // Silence utterance
        let sil_frames = 25usize;
        for _ in 0..(sil_frames * FBANK_BINS) {
            fbank_bytes.extend_from_slice(&f32_to_f16(FBANK_PAD_VAL).to_le_bytes());
        }
        entries.push(serde_json::json!([
            "sil_0", "silence", "", frame_off, sil_frames
        ]));
        train_tokens.push(Vec::new());
        frame_off += sil_frames;

        fs::write(cache_dir.join("train_fbank.f16"), &fbank_bytes)?;
        fs::write(
            cache_dir.join("index.json"),
            serde_json::to_string(&serde_json::json!({
                "train": { "total_frames": frame_off, "entries": entries },
                "eval": { "total_frames": 0, "entries": [] }
            }))
            .map_err(|e| AudioTrainError::InvalidArg(format!("index json: {e}")))?,
        )?;
        fs::write(
            cache_dir.join("train_tokens.json"),
            serde_json::to_string(&train_tokens)
                .map_err(|e| AudioTrainError::InvalidArg(format!("tokens json: {e}")))?,
        )?;
        fs::write(teacher_dir.join("train_teacher_enc.f16"), &t_bytes)?;
        fs::write(
            teacher_dir.join("teacher_enc_index.json"),
            serde_json::to_string(&serde_json::json!({
                "enc_dim": teacher_dim,
                "total_frames": t_off,
                "entries": t_entries,
            }))
            .map_err(|e| AudioTrainError::InvalidArg(format!("teacher index json: {e}")))?,
        )?;

        let pieces = default_vocab_pieces(16);
        let vocab = AsrVocab::from_pieces(pieces.clone())?;
        let ds = load_fbank_mmap_dataset(&cache_dir, &vocab)?;
        assert_eq!(ds.len(), 3);
        let tc = TeacherEncCache::open(&teacher_dir)?;
        assert_eq!(tc.enc_dim, teacher_dim);

        let dev = Device::new(Arc::new(CpuContext::new()))?;
        let mut cfg = ZapformerTrainConfig::preset_tiny_smoke();
        cfg.model.tied_output_embed = true;
        cfg.qat_mode = QatMode::Rvq4d3Bit;
        cfg.quantization.vq_k1 = 16;
        cfg.quantization.vq_k2 = 8;
        cfg.steps = 2;
        cfg.qat_steps = 1;
        cfg.prune_range = 2;
        cfg.real_mic_aug = true;
        cfg.enc_kd_weight = 1.0;
        cfg.out_dir = dir.path().join("run_mmap");
        let tzf_out = dir.path().join("run_mmap/out.tzf");
        cfg.export_tzf = Some(tzf_out.clone());

        let rep = train_zapformer_mmap(&dev, &cfg, &ds, Some(&tc), Some(&pieces))?;
        assert_eq!(rep.steps, 3);
        assert!(!rep.preempted);
        assert!(rep.final_loss.is_finite());
        assert!(rep.final_enc_kd_loss.is_finite());
        assert!(tzf_out.is_file());

        // Also exercise BF16 autocast + Pruned TDT + EncKD on Metal GPU when on macOS!
        #[cfg(target_os = "macos")]
        {
            let metal_dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
            let mut mcfg = cfg;
            mcfg.bf16 = true;
            mcfg.steps = 1;
            mcfg.qat_steps = 1;
            mcfg.out_dir = dir.path().join("run_mmap_metal_bf16");
            mcfg.export_tzf = None;
            let mrep = train_zapformer_mmap(&metal_dev, &mcfg, &ds, Some(&tc), Some(&pieces))?;
            assert_eq!(mrep.steps, 2);
            assert!(mrep.final_loss.is_finite());
            assert!(mrep.final_enc_kd_loss.is_finite());
        }
        Ok(())
    }

    #[test]
    fn masked_real_mic_augment_preserves_padding_and_silence_and_token_norm() -> Result<()> {
        let dev = Device::new(Arc::new(CpuContext::new()))?;
        let speech = AsrSample {
            utt_id: "sp0".to_owned(),
            feats: vec![-4.0; 24 * FBANK_BINS],
            num_frames: 24,
            targets: vec![1, 2, 3, 4],
            text: "hi".to_owned(),
        };
        let silence = AsrSample {
            utt_id: "sil0".to_owned(),
            feats: vec![-12.5; 32 * FBANK_BINS],
            num_frames: 32,
            targets: Vec::new(),
            text: String::new(),
        };
        let batch = collate_batch(&[&speech, &silence], 2, 2);
        assert_eq!(batch.feat_lengths, vec![24, 32]);

        let (tdt_s, ctc_s) = batch_token_norm_scales(&batch.target_lengths);
        assert!((tdt_s - 1.0 / 3.0).abs() < 1e-6);
        assert!((ctc_s - 1.0 / 2.5).abs() < 1e-6);

        let clean = Tensor::from_slice_f32(&dev, &batch.feats, [2, 32, FBANK_BINS])?;
        let aug = apply_masked_real_mic_augment(&dev, &clean, &batch, 123)?;
        let out = aug.to_vec_f32()?;
        // Speech tail padding frames [24..32) must remain exact FBANK_PAD_VAL
        for t in 24..32 {
            for k in 0..FBANK_BINS {
                let v = out[t * FBANK_BINS + k];
                assert!(
                    (v - FBANK_PAD_VAL).abs() < 1e-5,
                    "padded frame t={t} bin={k} corrupted: {v}"
                );
            }
        }
        // Silence utterance (batch index 1) must remain untouched (-12.5)
        for t in 0..32 {
            for k in 0..FBANK_BINS {
                let v = out[(32 + t) * FBANK_BINS + k];
                assert!(
                    (v - (-12.5)).abs() < 1e-5,
                    "silence frame t={t} bin={k} corrupted: {v}"
                );
            }
        }
        Ok(())
    }
}
