//! Pure-Rust zero-training pruner & `TZF8` compressor for Official `TelegramMessenger/TinyASR`
//! `zh` (`Zipformer v9a`, 67.2M) checkpoints.
//!
//! 1. Drops the dead Traditional Chinese (`zh-Hant`) alias block (7,168 zero rows) and all
//!    Traditional-only (`lang.1.own`) tokens -> 5,416 clean `zh-Hans + inline English BPE + punct`.
//! 2. Compresses large 2D weight matrices with `TZF8` 3-bit 4D-RVQ (`rvq3b`), 2-bit encoder +
//!    3-bit decoder/joiner (`mixed23b`), 2-bit 4D-VQ (`vq2b`), or `int4g64`.
//! 3. Verifies clean-room reload & inference through `tinyasr_core::TinyAsrEngine::from_bytes`.
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

use clap::ValueEnum;
use safetensors::{Dtype as StDtype, SafeTensors};
use tensa_audio_train::{AudioTrainError, Result};
use tinyasr_core::{TzfVersion, TzfWriter};

use crate::export::{ExportFormat, ExportReport, encode_vq4d_tensor, verify_tzf_reload};

/// Quantization scheme for [`prune_official_tinyasr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OfficialPruneScheme {
    /// 3-bit 4D-RVQ (`K1 = 256, K2 = 16`) across all large 2D matrices (~25 MiB `.tzf.gz`, lossless).
    Rvq3b,
    /// 2-bit 4D-VQ (`K1 = 256`) on encoder + 3-bit 4D-RVQ on decoder/joiner (~18.5 MiB `.tzf.gz`).
    Mixed23b,
    /// 2-bit 4D-VQ (`K1 = 256`) across all large 2D matrices (~17.5 MiB `.tzf.gz`).
    Vq2b,
    /// Symmetric group-64 INT4 across all large 2D matrices.
    Int4g64,
}

fn decode_f32_tensor(view: &safetensors::tensor::TensorView<'_>, name: &str) -> Result<Vec<f32>> {
    let raw = view.data();
    match view.dtype() {
        StDtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        StDtype::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| crate::train::f16_to_f32(u16::from_le_bytes(*c)))
            .collect()),
        StDtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
            .collect()),
        other => Err(AudioTrainError::InvalidArg(format!(
            "unsupported dtype {other:?} for tensor {name}"
        ))),
    }
}

/// Prunes and compresses an Official `TelegramMessenger/TinyASR` `zh` checkpoint directory
/// (`runtime_config.json`, `tokens.json`, `model.dequantized.safetensors`) into a verified `TZF8`
/// archive at `out_path`.
///
/// # Errors
/// Returns [`AudioTrainError`] on missing files, malformed JSON/safetensors, or reload failure.
pub fn prune_official_tinyasr(
    ckpt_dir: &Path,
    out_path: &Path,
    scheme: OfficialPruneScheme,
    kmeans_iters: usize,
) -> Result<ExportReport> {
    let rc_raw = fs::read_to_string(ckpt_dir.join("runtime_config.json"))?;
    let rc_root: serde_json::Value = serde_json::from_str(&rc_raw)
        .map_err(|e| AudioTrainError::InvalidArg(format!("parse runtime_config.json: {e}")))?;
    let toks_raw = fs::read_to_string(ckpt_dir.join("tokens.json"))?;
    let toks_full: Vec<String> = serde_json::from_str(&toks_raw)
        .map_err(|e| AudioTrainError::InvalidArg(format!("parse tokens.json: {e}")))?;
    let st_bytes = fs::read(ckpt_dir.join("model.dequantized.safetensors"))?;
    let st = SafeTensors::deserialize(&st_bytes)
        .map_err(|e| AudioTrainError::InvalidArg(format!("deserialize safetensors: {e}")))?;

    let runtime_cfg = rc_root
        .get("runtime_config")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| AudioTrainError::InvalidArg("missing runtime_config object".into()))?;
    let text_cfg = rc_root
        .get("text_config")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| AudioTrainError::InvalidArg("missing text_config object".into()))?;

    let own1: BTreeSet<char> = text_cfg
        .get("lang.1.own")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .chars()
        .collect();

    let active_limit = toks_full.len().min(7200);
    let mut keep_ids = Vec::with_capacity(active_limit);
    let mut pieces = Vec::with_capacity(active_limit);
    for (i, tok) in toks_full[..active_limit].iter().enumerate() {
        if i < 32 || !tok.chars().any(|c| own1.contains(&c)) {
            keep_ids.push(i);
            pieces.push(tok.clone());
        }
    }
    let new_vocab = pieces.len();

    let mut w = TzfWriter::new(TzfVersion::Tzf8);
    let mut cfg_map: BTreeMap<String, i32> = BTreeMap::new();
    for (k, v) in runtime_cfg {
        if let Some(iv) = v.as_i64() {
            cfg_map.insert(k.clone(), iv as i32);
        }
    }
    cfg_map.insert("n_langs".to_owned(), 1);
    cfg_map.insert("shared".to_owned(), 0);
    cfg_map.insert("lang_size".to_owned(), 0);
    cfg_map.insert("vocab".to_owned(), new_vocab as i32);
    for (k, v) in cfg_map {
        w.add_cfg(k, v);
    }

    w.add_text("arch", "zipformer");
    for (k, v) in text_cfg {
        if k.starts_with("lang.1") || k == "lang.0.own" {
            continue;
        }
        if let Some(sv) = v.as_str() {
            w.add_text(k, sv);
        }
    }

    let mut names: Vec<&str> = st.names().into_iter().collect();
    names.sort_unstable();

    let mut num_fp32_tensors = 0usize;
    let mut num_int_tensors = 0usize;
    let mut num_vq_tensors = 0usize;

    for name in names {
        let view = st
            .tensor(name)
            .map_err(|e| AudioTrainError::InvalidArg(format!("read tensor {name}: {e}")))?;
        let mut shape: Vec<usize> = view.shape().to_vec();
        let mut data = decode_f32_tensor(&view, name)?;

        if matches!(
            name,
            "decoder.embedding.weight"
                | "joiner.output_linear.weight"
                | "joiner.output_linear.bias"
        ) {
            let row_stride = if shape.len() >= 2 {
                shape[1..].iter().product()
            } else {
                1
            };
            let mut sliced = Vec::with_capacity(new_vocab * row_stride);
            for &id in &keep_ids {
                sliced.extend_from_slice(&data[id * row_stride..(id + 1) * row_stride]);
            }
            data = sliced;
            shape[0] = new_vocab;
        } else if matches!(name, "lang_embed.weight" | "lang_dec.weight") && shape[0] > 1 {
            let row_stride: usize = shape[1..].iter().product();
            data.truncate(row_stride);
            shape[0] = 1;
        }

        let numel = data.len();
        let is_big_2d = shape.len() == 2
            && shape[0].min(shape[1]) >= 32
            && numel >= 16_384
            && !name.starts_with("lang_");
        let is_conv_2d = shape.len() >= 2
            && !is_big_2d
            && numel >= 2_048
            && !name.starts_with("lang_")
            && !name.ends_with("chunkwise_conv_scale");

        if is_big_2d && scheme != OfficialPruneScheme::Int4g64 {
            let k2 = match scheme {
                OfficialPruneScheme::Rvq3b => 16,
                OfficialPruneScheme::Mixed23b => {
                    if name.starts_with("encoder.") {
                        0
                    } else {
                        16
                    }
                }
                OfficialPruneScheme::Vq2b => 0,
                OfficialPruneScheme::Int4g64 => unreachable!(),
            };
            let enc = encode_vq4d_tensor(
                &data,
                (shape[0], shape[1]),
                (256, k2, 0),
                None,
                kmeans_iters.max(6),
            );
            w.add_vq4(
                name,
                &shape,
                0,
                &enc.c1,
                &enc.c2,
                &enc.idx1,
                &enc.idx2,
                &enc.scales,
            );
            num_vq_tensors += 1;
        } else if (is_big_2d && scheme == OfficialPruneScheme::Int4g64) || is_conv_2d {
            let cols = numel / shape[0].max(1);
            if is_big_2d && scheme == OfficialPruneScheme::Int4g64 {
                let grp = if cols.is_multiple_of(64) { 64 } else { cols };
                w.add_int4(name, &shape, grp, &data);
            } else {
                w.add_int8(name, &shape, cols.max(1), &data);
            }
            num_int_tensors += 1;
        } else {
            w.add_f32(name, &shape, &data);
            num_fp32_tensors += 1;
        }
    }

    w.set_pieces(pieces);
    let bytes = w.finish();
    let total_bytes = bytes.len();
    let verify = verify_tzf_reload(&bytes, ExportFormat::Tzf8, false)?;

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp = out_path.with_extension("tzf.tmp");
    fs::write(&tmp, &bytes)?;
    fs::rename(&tmp, out_path)?;

    Ok(ExportReport {
        format: ExportFormat::Tzf8,
        total_bytes,
        num_fp32_tensors,
        num_int_tensors,
        num_vq_tensors,
        verify_frames: verify.num_encoder_frames,
    })
}
