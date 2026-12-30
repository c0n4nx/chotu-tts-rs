#!/usr/bin/env python3
"""Gate 0-4 compliant bilingual zh-Hans + en Zapformer ASR training, KD, QAT & unblinded eval script.

Supports:
  - Stage 1 (`base`): Pure-PyTorch TDT + auxiliary CTC training with SpecAugment, cosine LR, EMA
  - Stage 2 (`kd`): Teacher-Student encoder hidden + logit distillation (frozen teacher)
  - Stage 3 (`qat`): INT4g64 (Nano TZF7) or 2-bit 4D-VQ / 3-bit 4D-RVQ (Micro TZF8) joint STE QAT
  - Unblinded multi-axis eval on ACTUAL dequantized `.tzf` weights:
      CER zh (raw & punct-aware), WER en, code-switching error rate, PunctRate,
      CJK SpaceLeak rate, Silence hallucination rate, and exact `.tzf.gz` MiB budget
  - CTTP v1 stdout progress reporting (`@@colt-metric <json>` — never overwrites `$COLT_PROGRESS`)
  - Cooperative preemption handling (`COLT_PREEMPT_FILE` / SIGUSR1 -> save & exit 75)
  - Immediate off-VM HuggingFace Hub push (`HF_HUB_DISABLE_XET=1`) BEFORE tail eval
"""

from __future__ import annotations

import os

# Gate 1.8: MUST be set before any huggingface_hub / datasets import
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import copy
import gc
import hashlib
import io
import json
import math
import random
import re
import signal
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from build_zh_en_tokenizer import (  # noqa: E402
    BilingualTokenizer,
    build_bilingual_vocab,
    has_cjk_space_leak,
    has_forbidden_script,
    has_punctuation,
    normalize_zh_en_text,
)
from export_tzf import (  # noqa: E402
    export_model_to_tzf,
    load_model_from_tzf,
    print_size_report,
)
from zapformer_model import (  # noqa: E402
    KaldiFbank,
    ZapformerAsrModel,
    ZapformerConfig,
    attach_qat,
    compute_ctc_guided_offsets,
    compute_ctc_loss,
    compute_kd_loss,
    compute_pruned_offsets,
    export_clean_state_dict,
    load_clean_state_dict,
    tdt_loss,
)

# Cooperative yield flag (set by SIGUSR1 or COLT_PREEMPT_FILE)
_PREEMPT_REQUESTED = False


def _on_preempt_signal(_signum: int, _frame: Any) -> None:
    global _PREEMPT_REQUESTED
    _PREEMPT_REQUESTED = True


def should_preempt() -> bool:
    if _PREEMPT_REQUESTED:
        return True
    pfile = os.environ.get("COLT_PREEMPT_FILE", "")
    return bool(pfile and os.path.exists(pfile))


def emit_colt_metric(payload: Dict[str, Any]) -> None:
    """CTTP v1 structured telemetry line (NEVER overwrite $COLT_PROGRESS directly!)."""
    print(f"@@colt-metric {json.dumps(payload, ensure_ascii=False)}", flush=True)


# ---------------------------------------------------------------------------
# Data Representation & Gate 0 Hygiene Assertions
# ---------------------------------------------------------------------------

@dataclass
class Utterance:
    utt_id: str
    slice_name: str  # "zh", "en", "code_switch", "silence"
    text: str
    fbank: np.ndarray  # (T, 80) float32


def validate_corpus_hygiene(
    train_pool: Sequence[Utterance],
    eval_pool: Sequence[Utterance],
    tokenizer: BilingualTokenizer,
    min_punct_rate: float = 0.5,
    max_oov_rate: float = 0.02,
    require_all_slices: bool = True,
) -> Dict[str, Any]:
    """Gate 0 programmatic startup assertions: fail fast in < 5s on any corpus defect."""
    assert len(train_pool) > 0, "Gate 0 FAIL: train_pool is empty!"
    assert len(eval_pool) > 0, "Gate 0 FAIL: eval_pool is empty!"

    train_slices: Dict[str, int] = {}
    train_text_hashes = set()
    speech_count = 0
    punct_count = 0
    cjk_space_leaks = 0
    forbidden_rows = 0
    total_toks = 0
    unk_toks = 0

    for u in train_pool:
        assert u.fbank.ndim == 2 and u.fbank.shape[1] == 80, f"Invalid fbank shape on {u.utt_id}: {u.fbank.shape}"
        assert u.fbank.shape[0] >= 11, f"Utterance {u.utt_id} too short ({u.fbank.shape[0]} frames < 11)"
        assert np.isfinite(u.fbank).all(), f"NaN/Inf in fbank on {u.utt_id}"
        train_slices[u.slice_name] = train_slices.get(u.slice_name, 0) + 1

        if u.slice_name == "silence":
            assert u.text == "", f"Silence sample {u.utt_id} must have empty text, got {u.text!r}"
        else:
            assert u.text.strip() != "", f"Speech sample {u.utt_id} has empty text!"
            speech_count += 1
            if has_punctuation(u.text):
                punct_count += 1
            if has_cjk_space_leak(u.text):
                cjk_space_leaks += 1
            if has_forbidden_script(u.text):
                forbidden_rows += 1
            train_text_hashes.add(hashlib.sha256(u.text.encode("utf-8")).hexdigest())
            ids = tokenizer.encode(u.text)
            total_toks += len(ids)
            unk_toks += sum(1 for i in ids if i == tokenizer.unk_id)

    # Check train/eval decontamination
    eval_overlap = 0
    for u in eval_pool:
        assert np.isfinite(u.fbank).all(), f"NaN/Inf in eval fbank on {u.utt_id}"
        if u.slice_name != "silence" and u.text:
            h = hashlib.sha256(u.text.encode("utf-8")).hexdigest()
            if h in train_text_hashes:
                eval_overlap += 1

    punct_rate = punct_count / max(1, speech_count)
    oov_rate = unk_toks / max(1, total_toks)

    assert cjk_space_leaks == 0, f"Gate 0 FAIL: {cjk_space_leaks} training rows have CJK space leaks!"
    assert forbidden_rows == 0, f"Gate 0 FAIL: {forbidden_rows} training rows contain Japanese/JIS/Hangul glyphs!"
    assert eval_overlap == 0, f"Gate 0 FAIL: {eval_overlap} eval transcripts leak into train_pool!"
    assert punct_rate >= min_punct_rate, f"Gate 0 FAIL: punct_rate={punct_rate:.3f} < {min_punct_rate:.3f}"
    assert oov_rate <= max_oov_rate, f"Gate 0 FAIL: tokenizer OOV rate={oov_rate:.4f} > {max_oov_rate:.4f}"
    if require_all_slices:
        for req in ("zh", "en", "code_switch", "silence"):
            assert train_slices.get(req, 0) > 0, f"Gate 0 FAIL: missing required multi-task slice `{req}`!"

    stats = {
        "train_total": len(train_pool),
        "eval_total": len(eval_pool),
        "train_slices": train_slices,
        "punct_rate": round(punct_rate, 4),
        "oov_rate": round(oov_rate, 5),
        "cjk_space_leaks": cjk_space_leaks,
        "eval_overlap": eval_overlap,
    }
    print(f"[Gate 0 PASS] Corpus hygiene verified: {json.dumps(stats, ensure_ascii=False)}", flush=True)
    return stats


def _decode_audio_bytes(audio_entry: Dict[str, Any], target_sr: int = 16000) -> np.ndarray:
    """Decode HF Audio(decode=False) dict safely via soundfile without torchcodec."""
    import soundfile as sf  # type: ignore

    raw_bytes = audio_entry.get("bytes")
    if raw_bytes is not None:
        pcm, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    else:
        pcm, sr = sf.read(audio_entry["path"], dtype="float32")
    if pcm.ndim > 1:
        pcm = pcm.mean(axis=1)
    if sr != target_sr:
        # Linear resampling fallback if dataset sample rate differs from 16 kHz
        n_out = int(round(len(pcm) * target_sr / sr))
        x_old = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
    return pcm.astype(np.float32)


def load_hf_bilingual_corpora(
    max_per_slice: int = 2000,
    silence_ratio: float = 0.03,
    seed: int = 42,
    cache_dir: Optional[Path] = None,
    wav_export_dir: Optional[Path] = None,
) -> Tuple[List[Utterance], List[Utterance]]:
    """Load verified Parquet-native HF bilingual datasets via `hf_hub_download` + `pyarrow`.

    Avoids deprecated `datasets` loading scripts and aiohttp streaming teardown hangs.
    Uses:
      - `zh`: `google/fleurs@refs/convert/parquet` (`cmn_hans_cn`, `raw_transcription`) + `carlot/AIShell`
      - `en`: `google/fleurs@refs/convert/parquet` (`en_us`, `raw_transcription`) + `openslr/librispeech_asr`
      - `code_switch`: `CAiRE/ASCEND@refs/convert/parquet` (`main`)
      - `silence`: synthetic hard-negative silence/low-noise replay
    """
    import pyarrow.parquet as pq  # type: ignore
    from huggingface_hub import HfApi, hf_hub_download  # type: ignore

    rng = random.Random(seed)
    fbank = KaldiFbank()
    api = HfApi()
    train_pool: List[Utterance] = []
    eval_pool: List[Utterance] = []

    if wav_export_dir is not None:
        (wav_export_dir / "wavs").mkdir(parents=True, exist_ok=True)
        import soundfile as sf  # type: ignore

    # (slice_name, repo_id, revision, tr_prefix, ev_prefix, text_cols, max_shards_tr, lowercase_if_allcaps)
    sources = [
        ("zh", "google/fleurs", "refs/convert/parquet", "cmn_hans_cn/train/", "cmn_hans_cn/validation/", ("raw_transcription", "transcription"), 4, False),
        ("zh", "carlot/AIShell", "main", "data/train-", "data/validation-", ("transcription", "text"), 35, False),
        ("en", "google/fleurs", "refs/convert/parquet", "en_us/train/", "en_us/validation/", ("raw_transcription", "transcription"), 4, False),
        ("en", "openslr/librispeech_asr", "main", "clean/train.100/", "clean/validation/", ("text",), 16, True),
        ("en", "openslr/librispeech_asr", "main", "clean/train.360/", "clean/validation/", ("text",), 24, True),
        ("code_switch", "CAiRE/ASCEND", "refs/convert/parquet", "main/train/", "main/validation/", ("transcription", "text"), 6, False),
    ]

    slice_counts_tr: Dict[str, int] = {}
    slice_counts_ev: Dict[str, int] = {}
    eval_text_hashes = set()

    # Load eval splits first so we can strictly decontaminate train against eval!
    for pass_name in ("eval", "train"):
        for slice_name, repo_id, rev, tr_pref, ev_pref, text_cols, max_shards, norm_caps in sources:
            counts = slice_counts_ev if pass_name == "eval" else slice_counts_tr
            limit = max(60, max_per_slice // 10) if pass_name == "eval" else max_per_slice
            if counts.get(slice_name, 0) >= limit:
                continue
            prefix = ev_pref if pass_name == "eval" else tr_pref
            target_list = eval_pool if pass_name == "eval" else train_pool
            try:
                all_files = api.list_repo_files(repo_id, repo_type="dataset", revision=rev)
                pq_files = sorted(f for f in all_files if f.startswith(prefix) and f.endswith(".parquet"))
                if not pq_files:
                    # Fallback substring match (handles varying parquet layouts)
                    key = prefix.strip("/").split("/")[-1]
                    pq_files = sorted(f for f in all_files if key in f and f.endswith(".parquet"))
                pq_files = pq_files[: (1 if pass_name == "eval" else max_shards)]
            except Exception as exc:
                print(f"[WARN] Could not list {repo_id}@{rev} ({prefix}): {exc}", flush=True)
                continue

            for pq_rel in pq_files:
                if counts.get(slice_name, 0) >= limit:
                    break
                try:
                    local_pq = hf_hub_download(
                        repo_id=repo_id,
                        filename=pq_rel,
                        repo_type="dataset",
                        revision=rev,
                        cache_dir=str(cache_dir) if cache_dir else None,
                    )
                    table = pq.read_table(local_pq)
                except Exception as exc:
                    print(f"[WARN] Failed reading {repo_id}/{pq_rel}: {exc}", flush=True)
                    continue

                cols = set(table.column_names)
                chosen_col = next((c for c in text_cols if c in cols), None)
                if chosen_col is None or "audio" not in cols:
                    continue

                texts_col = table[chosen_col].to_pylist()
                audios_col = table["audio"].to_pylist()
                need = limit - counts.get(slice_name, 0)
                if need <= 0:
                    break
                # Pre-filter transcripts sequentially (deterministic & fast), then decode+Fbank in parallel
                candidates: List[Tuple[int, str, str, Dict[str, Any]]] = []
                for idx, (raw_val, audio_entry) in enumerate(zip(texts_col, audios_col)):
                    if len(candidates) >= need * 2:
                        break
                    raw_txt = str(raw_val or "").strip()
                    if norm_caps and raw_txt.isupper():
                        raw_txt = raw_txt.lower()
                    norm_txt = normalize_zh_en_text(raw_txt)
                    if not norm_txt or has_forbidden_script(norm_txt):
                        continue
                    h = hashlib.sha256(norm_txt.encode("utf-8")).hexdigest()
                    if pass_name == "train" and h in eval_text_hashes:
                        continue
                    if not isinstance(audio_entry, dict):
                        continue
                    candidates.append((idx, norm_txt, h, audio_entry))

                def _extract_one(item: Tuple[int, str, str, Dict[str, Any]]) -> Optional[Tuple[int, str, str, np.ndarray, np.ndarray]]:
                    idx_i, norm_i, h_i, audio_i = item
                    try:
                        pcm_i = _decode_audio_bytes(audio_i)
                    except Exception:
                        return None
                    if len(pcm_i) < 3200 or len(pcm_i) > 16000 * 12:
                        return None
                    rms_i = float(np.sqrt(np.mean(pcm_i * pcm_i)))
                    if 1e-5 < rms_i < 0.03:
                        # Deterministic per-utterance gain so parallel threads stay reproducible
                        target_rms = 0.06 if pass_name == "eval" else (0.045 + 0.04 * ((idx_i * 2654435761) % 1000) / 1000.0)
                        gain = min(target_rms / rms_i, 0.95 / max(1e-5, float(np.max(np.abs(pcm_i)))))
                        pcm_i = (pcm_i * gain).astype(np.float32)
                    feats_i = fbank(pcm_i)
                    if feats_i.shape[0] < 16 or not np.isfinite(feats_i).all():
                        return None
                    return (idx_i, norm_i, h_i, pcm_i, feats_i.astype(np.float16))

                from concurrent.futures import ThreadPoolExecutor

                n_workers = min(8, max(1, os.cpu_count() or 4))
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    for res in pool.map(_extract_one, candidates):
                        if counts.get(slice_name, 0) >= limit:
                            break
                        if res is None:
                            continue
                        idx, norm_txt, h, pcm, feats = res
                        utt_id = f"{slice_name}_{pass_name}_{counts.get(slice_name, 0)}_{idx}"
                        if wav_export_dir is not None:
                            wav_p = wav_export_dir / "wavs" / f"{utt_id}.wav"
                            sf.write(str(wav_p), pcm, 16000, subtype="PCM_16")
                        target_list.append(
                            Utterance(
                                utt_id=utt_id,
                                slice_name=slice_name,
                                text=norm_txt,
                                fbank=feats,
                            )
                        )
                        if pass_name == "eval":
                            eval_text_hashes.add(h)
                        counts[slice_name] = counts.get(slice_name, 0) + 1
                del table, texts_col, audios_col, candidates
                gc.collect()
            emit_colt_metric({
                "phase": "data",
                "message": f"loaded {repo_id} ({pass_name})",
                "done": sum(counts.values()),
                "total": limit * 3,
                "unit": "utts",
            })

    # Add synthetic hard-negative silence/low-noise replay samples (Gate 0.3 anti-hallucination)
    n_sil_train = max(16, int(len(train_pool) * silence_ratio))
    n_sil_eval = max(10, int(len(eval_pool) * 0.1))
    np_rng = np.random.default_rng(seed)
    for split_tag, target_list, count in [("train", train_pool, n_sil_train), ("eval", eval_pool, n_sil_eval)]:
        for i in range(count):
            dur_samples = int(rng.uniform(0.5, 2.5) * 16000)
            kind = i % 4
            if kind == 0:
                # Digital silence / ultra-quiet floor
                amp = float(rng.choice([0.0, 1e-4, 5e-4]))
                pcm = (np_rng.standard_normal(dur_samples).astype(np.float32) * amp)
            elif kind == 1:
                # Broadband mic hiss (-45 to -28 dBFS)
                amp = float(rng.uniform(1e-3, 1.5e-2))
                pcm = (np_rng.standard_normal(dur_samples).astype(np.float32) * amp)
            elif kind == 2:
                # Pink/brown low-frequency room & laptop fan rumble
                white = np_rng.standard_normal(dur_samples).astype(np.float32)
                brown = np.cumsum(white)
                brown -= brown.mean()
                brown /= max(1e-6, float(np.std(brown)))
                pcm = (brown * float(rng.uniform(2e-3, 2.5e-2))).astype(np.float32)
            else:
                # 50/60 Hz mains hum + gentle room noise
                t_s = np.arange(dur_samples, dtype=np.float32) / 16000.0
                f0 = float(rng.choice([50.0, 60.0]))
                hum = np.sin(2.0 * math.pi * f0 * t_s) + 0.4 * np.sin(4.0 * math.pi * f0 * t_s)
                pcm = (
                    hum * float(rng.uniform(1e-3, 1.2e-2))
                    + np_rng.standard_normal(dur_samples).astype(np.float32) * float(rng.uniform(5e-4, 6e-3))
                ).astype(np.float32)
            feats = fbank(pcm).astype(np.float16)
            utt_id = f"sil_{split_tag}_{i}"
            if wav_export_dir is not None:
                wav_p = wav_export_dir / "wavs" / f"{utt_id}.wav"
                sf.write(str(wav_p), pcm, 16000, subtype="PCM_16")
            target_list.append(Utterance(utt_id=utt_id, slice_name="silence", text="", fbank=feats))

    if wav_export_dir is not None:
        for split_tag, pool in [("train", train_pool), ("eval", eval_pool)]:
            manifest_path = wav_export_dir / f"{split_tag}.jsonl"
            with manifest_path.open("w", encoding="utf-8") as fh:
                for u in pool:
                    wav_p = (wav_export_dir / "wavs" / f"{u.utt_id}.wav").resolve()
                    fh.write(json.dumps({"id": u.utt_id, "slice": u.slice_name, "audio": str(wav_p), "text": u.text}, ensure_ascii=False) + "\n")

    rng.shuffle(train_pool)
    return train_pool, eval_pool


# ---------------------------------------------------------------------------
# SpecAugment, Collation & Precision Helpers
# ---------------------------------------------------------------------------

_FBANK_PAD_VAL = float(math.log(float(np.finfo(np.float32).eps)))


def apply_spec_augment(
    feats: torch.Tensor,
    feat_lens: Optional[torch.Tensor] = None,
    target_lens: Optional[torch.Tensor] = None,
    freq_masks: int = 2,
    time_masks: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Real-mic acoustic augmentation + Kaldi-safe SpecAugment on `(B, T, 80)` log-mel features:
    1. Random leading (0..80 frames = 0..0.8s) & trailing (0..50 frames) silence/room-noise padding
       so CausalSequenceNorm & WeightedMean stay immune to pre-speech browser/mic silence.
    2. Exact power-domain additive colored background noise (`logaddexp(feats, noise_mel)`).
    3. Random gain shift (`-15 dB` to `+11 dB` via additive log-mel offset) & mic EQ tilt.
    4. Mean-filled SpecAugment (NEVER fills with 0.0!).
    """
    b, t, f = feats.shape
    device = feats.device
    lens = feat_lens.clone() if feat_lens is not None else torch.full((b,), t, dtype=torch.long, device=device)

    # 1. Random leading/trailing silence or room-noise padding (on speech utterances)
    lead_pads = [0] * b
    trail_pads = [0] * b
    new_max_t = t
    for i in range(b):
        ti = int(lens[i].item())
        is_speech = target_lens is None or int(target_lens[i].item()) > 0
        if is_speech and ti >= 16 and random.random() < 0.55:
            lp = random.randint(8, 80) if random.random() < 0.85 else 0
            tp = random.randint(5, 50) if random.random() < 0.70 else 0
            lead_pads[i] = lp
            trail_pads[i] = tp
            new_max_t = max(new_max_t, ti + lp + tp)

    x = torch.full((b, new_max_t, f), _FBANK_PAD_VAL, dtype=feats.dtype, device=device)
    freq_axis = torch.linspace(-1.0, 1.0, f, dtype=feats.dtype, device=device)  # (80,)

    for i in range(b):
        ti = int(lens[i].item())
        lp = lead_pads[i]
        tp = trail_pads[i]
        seg = feats[i, :ti, :].clone()
        is_speech = target_lens is None or int(target_lens[i].item()) > 0

        # 2. Random gain shift (log-mel shift == exact waveform amplitude scaling!)
        if is_speech and ti >= 8 and random.random() < 0.75:
            gain_shift = random.uniform(-3.5, 2.5)
            seg = (seg + gain_shift).clamp(min=_FBANK_PAD_VAL)

        # 3. Random microphone EQ tilt across mel bins
        if is_speech and ti >= 8 and random.random() < 0.50:
            slope = random.uniform(-1.5, 1.5)
            curve = random.uniform(-0.6, 0.6)
            eq = slope * freq_axis + curve * (freq_axis * freq_axis - 0.33)
            seg = (seg + eq.unsqueeze(0)).clamp(min=_FBANK_PAD_VAL)

        # Build padded utterance (leading + speech + trailing)
        tot_i = ti + lp + tp
        if lp > 0 or tp > 0:
            if random.random() < 0.70:
                # Realistic colored room/mic ambient noise floor for lead/trail
                base_fl = random.uniform(-12.5, -6.5)
                tilt_fl = random.uniform(-2.0, 0.5)
                room_prof = base_fl + tilt_fl * freq_axis
                if lp > 0:
                    x[i, :lp, :] = (
                        room_prof.unsqueeze(0) + 0.6 * torch.randn((lp, f), dtype=feats.dtype, device=device)
                    ).clamp(min=_FBANK_PAD_VAL)
                if tp > 0:
                    x[i, lp + ti : tot_i, :] = (
                        room_prof.unsqueeze(0) + 0.6 * torch.randn((tp, f), dtype=feats.dtype, device=device)
                    ).clamp(min=_FBANK_PAD_VAL)
        x[i, lp : lp + ti, :] = seg
        lens[i] = tot_i

        # 4. Exact power-domain additive colored background noise (`log(exp(S) + exp(N))`)
        if is_speech and tot_i >= 16 and random.random() < 0.65:
            sig_level = float(seg.mean().item())
            # SNR ~ 6..28 dB in log-power space (10 dB = ln(10) ≈ 2.303)
            snr_ln = random.uniform(1.4, 6.5)
            noise_base = max(_FBANK_PAD_VAL, sig_level - snr_ln)
            noise_tilt = random.uniform(-2.2, 1.0)
            noise_mel = (
                noise_base
                + noise_tilt * freq_axis.unsqueeze(0)
                + 0.7 * torch.randn((tot_i, f), dtype=feats.dtype, device=device)
            ).clamp(min=_FBANK_PAD_VAL)
            x[i, :tot_i, :] = torch.logaddexp(x[i, :tot_i, :], noise_mel)

        # 5. Kaldi-safe SpecAugment (filled with utterance mean, NEVER 0.0)
        if tot_i < 8:
            continue
        fill_val = float(x[i, :tot_i, :].mean().item())
        for _ in range(freq_masks):
            fw = random.randint(0, min(14, f // 4))
            f0 = random.randint(0, max(0, f - fw))
            x[i, :tot_i, f0 : f0 + fw] = fill_val
        for _ in range(time_masks):
            tw = random.randint(0, min(25, max(1, tot_i // 6)))
            t0 = random.randint(0, max(0, tot_i - tw))
            x[i, t0 : t0 + tw, :] = fill_val

    return x, lens


def collate_batch(
    batch: Sequence[Utterance],
    tokenizer: BilingualTokenizer,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_t = max(u.fbank.shape[0] for u in batch)
    # Pad with true Kaldi silence floor (~-15.94), NEVER 0.0 (+5 sigma loud blast!)
    feats = torch.full((len(batch), max_t, 80), _FBANK_PAD_VAL, dtype=torch.float32)
    feat_lens = torch.zeros(len(batch), dtype=torch.long)
    tok_lists: List[List[int]] = []
    for i, u in enumerate(batch):
        t = u.fbank.shape[0]
        feats[i, :t] = torch.from_numpy(np.array(u.fbank, dtype=np.float32, copy=True))
        feat_lens[i] = t
        tok_lists.append([] if u.slice_name == "silence" else tokenizer.encode(u.text))
    max_u = max((len(x) for x in tok_lists), default=0)
    targets = torch.zeros((len(batch), max(1, max_u)), dtype=torch.long)
    target_lens = torch.zeros(len(batch), dtype=torch.long)
    for i, ids in enumerate(tok_lists):
        if ids:
            targets[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        target_lens[i] = len(ids)
    return feats.to(device), feat_lens.to(device), targets.to(device), target_lens.to(device)


def select_amp_config(device: torch.device) -> Tuple[bool, torch.dtype, bool]:
    """Return `(use_amp, amp_dtype, use_grad_scaler)`:
    - Ampere/Hopper/Blackwell (sm >= 8.0): BF16 + TF32, no GradScaler (FP32 exponent range)
    - Turing T4 (sm_75) and older: FP32 (no FP16 overflow in ConvNeXt2d/Zapformer; ~1.5 GiB VRAM for 12M model)
    - CPU / MPS: FP32 (no AMP)
    """
    if device.type != "cuda":
        return False, torch.float32, False
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        return True, torch.bfloat16, False
    torch.backends.cudnn.benchmark = True
    return False, torch.float32, False


def compute_edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            tmp = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = tmp
    return dp[m]


def _tokenize_eval_units(text: str, mode: str, strip_punct: bool = False) -> List[str]:
    s = normalize_zh_en_text(text)
    if strip_punct:
        s = re.sub(r"[,.?!:;…—\-，。？！、；：（）《》“”‘’\"']", "", s)
    if mode == "char":
        return [c for c in s if not c.isspace()]
    if mode == "word":
        return [w for w in s.lower().split() if w]
    # Code-switch mixed units: individual CJK chars + lowercase English words
    return re.findall(r"[\u4E00-\u9FFF]|[a-z0-9']+", s.lower())


# ---------------------------------------------------------------------------
# Unblinded Multi-Axis Evaluator on Actual Quantized `.tzf` Weights (Gate 4.3)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_quantized_tzf(
    tzf_path: Path,
    cfg: ZapformerConfig,
    eval_pool: Sequence[Utterance],
    tokenizer: BilingualTokenizer,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate ACTUAL dequantized `.tzf` weights across all product quality & safety axes."""
    model, _, _ = load_model_from_tzf(tzf_path, cfg)
    model.to(device)
    model.eval()

    zh_edits_raw = zh_len_raw = 0
    zh_edits_nopunct = zh_len_nopunct = 0
    en_edits = en_len = 0
    cs_edits = cs_len = 0
    punct_ref = punct_hit = 0
    space_leaks = speech_total = 0
    sil_total = sil_hallucinations = 0

    for u in eval_pool:
        feats = torch.from_numpy(np.array(u.fbank, dtype=np.float32, copy=True)).unsqueeze(0).to(device)
        flens = torch.tensor([u.fbank.shape[0]], dtype=torch.long, device=device)
        enc_out, enc_lens = model.forward_encoder(feats, flens, chunk_size=-1)
        pred_ids = model.greedy_decode_tdt(enc_out, enc_lens)[0]
        hyp = tokenizer.decode(pred_ids)

        if u.slice_name == "silence":
            sil_total += 1
            if hyp.strip() != "":
                sil_hallucinations += 1
            continue

        speech_total += 1
        if has_cjk_space_leak(hyp):
            space_leaks += 1
        if has_punctuation(u.text):
            punct_ref += 1
            if has_punctuation(hyp):
                punct_hit += 1

        if u.slice_name == "zh":
            r_raw = _tokenize_eval_units(u.text, "char", strip_punct=False)
            h_raw = _tokenize_eval_units(hyp, "char", strip_punct=False)
            zh_edits_raw += compute_edit_distance(r_raw, h_raw)
            zh_len_raw += max(1, len(r_raw))
            r_np = _tokenize_eval_units(u.text, "char", strip_punct=True)
            h_np = _tokenize_eval_units(hyp, "char", strip_punct=True)
            zh_edits_nopunct += compute_edit_distance(r_np, h_np)
            zh_len_nopunct += max(1, len(r_np))
        elif u.slice_name == "en":
            r_w = _tokenize_eval_units(u.text, "word", strip_punct=True)
            h_w = _tokenize_eval_units(hyp, "word", strip_punct=True)
            en_edits += compute_edit_distance(r_w, h_w)
            en_len += max(1, len(r_w))
        else:
            r_cs = _tokenize_eval_units(u.text, "cs", strip_punct=True)
            h_cs = _tokenize_eval_units(hyp, "cs", strip_punct=True)
            cs_edits += compute_edit_distance(r_cs, h_cs)
            cs_len += max(1, len(r_cs))

    gz_path = Path(str(tzf_path) + ".gz")
    gz_mib = (gz_path.stat().st_size / (1024 * 1024)) if gz_path.is_file() else 0.0
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "cer_zh_raw": round(zh_edits_raw / max(1, zh_len_raw), 4),
        "cer_zh_nopunct": round(zh_edits_nopunct / max(1, zh_len_nopunct), 4),
        "wer_en": round(en_edits / max(1, en_len), 4),
        "cs_mer": round(cs_edits / max(1, cs_len), 4),
        "punct_pct": round(100.0 * punct_hit / max(1, punct_ref), 2),
        "space_leak_pct": round(100.0 * space_leaks / max(1, speech_total), 2),
        "silence_hallucination_pct": round(100.0 * sil_hallucinations / max(1, sil_total), 2),
        "tzf_gz_mib": round(gz_mib, 3),
    }


# ---------------------------------------------------------------------------
# Core Training Step & Stage Runner
# ---------------------------------------------------------------------------

def _forward_joint_batch(
    model: ZapformerAsrModel,
    feats: torch.Tensor,
    feat_lens: torch.Tensor,
    targets: torch.Tensor,
    target_lens: torch.Tensor,
    ctc_weight: float,
    fastemit_lambda: float,
    prune_range: int = 16,
) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    enc_out, enc_lens = model.forward_encoder(feats, feat_lens)
    b, t_max, _ = enc_out.shape
    u_max = targets.shape[1]

    # Compute CTC logits first so CTC non-blank posteriors guide TDT pruning across silence/pauses!
    ctc_logits: Optional[torch.Tensor] = None
    loss_ctc: Optional[torch.Tensor] = None
    if model.ctc_head is not None and ctc_weight > 0.0:
        with torch.amp.autocast(device_type=enc_out.device.type, enabled=False):
            ctc_logits = model.ctc_head(enc_out.float())
            loss_ctc = compute_ctc_loss(ctc_logits, enc_lens, targets, target_lens, blank_id=0)

    # Prepend blank_id=0 to targets for decoder input y_in of shape (B, U+1)
    bos = torch.zeros((b, 1), dtype=torch.long, device=targets.device)
    y_in = torch.cat([bos, targets], dim=1)  # (B, U+1)
    dec_out = model.decoder(y_in, need_pad=True)  # (B, U+1, D)

    enc_p = model.joiner.encoder_proj(enc_out)  # (B, T, J)
    dec_p = model.joiner.decoder_proj(dec_out)  # (B, U+1, J)

    # CTC-guided pruning window (S <= 16) tracks leading/trailing silence & speech pauses cleanly!
    s_eff = min(prune_range, u_max + 1)
    offsets = compute_ctc_guided_offsets(ctc_logits, enc_lens, target_lens, t_max, u_max, s_eff, blank_id=0)
    u_idx = offsets.unsqueeze(-1) + torch.arange(s_eff, device=targets.device).view(1, 1, s_eff)  # (B, T, S)
    u_idx_c = u_idx.clamp(min=0, max=u_max)
    j_dim = dec_p.shape[-1]
    dec_pruned = dec_p.gather(1, u_idx_c.view(b, -1, 1).expand(b, t_max * s_eff, j_dim)).view(b, t_max, s_eff, j_dim)
    tok_logits, dur_logits = model.joiner.forward_tdt(enc_p.unsqueeze(2), dec_pruned, project_input=False)

    loss_tdt = tdt_loss(
        tok_logits,
        dur_logits,
        targets,
        enc_lens,
        target_lens,
        durations=model.cfg.tdt_durations,
        blank_id=0,
        fastemit_lambda=fastemit_lambda,
        offsets=offsets,
    )
    loss = loss_tdt
    metrics = {"loss_tdt": float(loss_tdt.detach().item())}

    if loss_ctc is not None:
        loss = loss + ctc_weight * loss_ctc
        metrics["loss_ctc"] = float(loss_ctc.detach().item())

    return loss, metrics, enc_out, enc_lens, ctc_logits


def save_checkpoint_bundle(
    model: ZapformerAsrModel,
    out_dir: Path,
    tag: str,
    cfg: ZapformerConfig,
    recipe: Dict[str, Any],
    tokenizer: BilingualTokenizer,
    export_scheme: str,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Save clean unwrapped `.safetensors` (+ VQ codebooks) and exported `.tzf` + `.tzf.gz`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_sd, vq_cbs = export_clean_state_dict(model, include_vq_codebooks=True)
    st_path = out_dir / f"{tag}.safetensors"
    save_safetensors(clean_sd, str(st_path))
    if vq_cbs:
        torch.save(vq_cbs, st_path.with_suffix(".vq_codebooks.pt"))

    tzf_path = out_dir / f"{tag}.tzf"
    report = export_model_to_tzf(
        state_dict=clean_sd,
        cfg=cfg,
        pieces=tokenizer.pieces,
        out_path=tzf_path,
        fmt=recipe["format"],
        scheme=export_scheme,
        vq_codebooks=vq_cbs,
        write_gzip=True,
    )
    (out_dir / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    tokenizer.save(out_dir / "tokenizer")
    return st_path, tzf_path, report


def push_bundle_to_hf(out_dir: Path, repo_id: str) -> None:
    """Gate 4.1: Immediate off-VM persistence to HuggingFace Hub BEFORE tail evaluation."""
    if not repo_id:
        return
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import HfApi  # type: ignore

    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=repo_id,
        path_in_repo=out_dir.name,
        repo_type="model",
    )
    print(f"[Gate 4.1] Pushed artifacts from {out_dir} -> hf://{repo_id}/{out_dir.name}", flush=True)


def run_stage(
    phase: str,
    model: ZapformerAsrModel,
    train_pool: Sequence[Utterance],
    tokenizer: BilingualTokenizer,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    ctc_weight: float,
    fastemit_lambda: float,
    device: torch.device,
    out_dir: Path,
    teacher: Optional[ZapformerAsrModel] = None,
    kd_hidden_weight: float = 0.5,
    kd_logit_weight: float = 0.3,
    kd_temperature: float = 2.0,
    spec_aug: bool = True,
    log_every: int = 20,
    save_every: int = 500,
    ema_decay: float = 0.0,
    eval_pool: Optional[Sequence[Utterance]] = None,
    eval_every: int = 0,
) -> bool:
    """Run one training stage (`base`, `kd`, or `qat`). Returns False if cooperatively preempted."""
    use_amp, amp_dtype, use_scaler = select_amp_config(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    enc_adapter: Optional[nn.Module] = None
    extra_params: List[nn.Parameter] = []
    if teacher is not None:
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        if teacher.cfg.enc_out_dim != model.cfg.enc_out_dim:
            enc_adapter = nn.Linear(model.cfg.enc_out_dim, teacher.cfg.enc_out_dim, bias=False).to(device)
            extra_params = list(enc_adapter.parameters())

    trainable = [p for p in model.parameters() if p.requires_grad] + extra_params
    # Prevent untied decoder LM head (Nano-8M) from outrunning acoustic encoder (exposure bias):
    # damp decoder/joiner_dec LR by 0.4x when output embedding is untied, and use CTC-first warmup!
    if not model.cfg.tied_output_embed:
        dec_params = [
            p for n, p in model.named_parameters()
            if p.requires_grad and (n.startswith("decoder.") or n.startswith("joiner.decoder_proj."))
        ]
        dec_ids = {id(p) for p in dec_params}
        enc_params = [p for p in model.parameters() if p.requires_grad and id(p) not in dec_ids] + extra_params
        param_groups = [
            {"params": enc_params, "lr": lr},
            {"params": dec_params, "lr": lr * 0.4},
        ]
    else:
        param_groups = [{"params": trainable, "lr": lr}]
    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    warmup = max(1, min(steps // 10, 1500))
    ctc_warmup = min(steps // 5, 3000) if phase == "stage1_base" else 0

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)
    # GPU EMA shadow weights for stable ASR Transducer & QAT convergence
    ema_shadow: Optional[List[torch.Tensor]] = None
    if ema_decay > 0.0:
        ema_shadow = [p.detach().clone() for p in model.parameters() if p.requires_grad]

    # Length-bucketed index pool (eliminates ~60% padding waste on large batches!)
    sorted_pool = sorted(train_pool, key=lambda u: u.fbank.shape[0])
    n_pool = len(sorted_pool)
    bucket_window = max(batch_size * 4, min(n_pool, batch_size * 16))

    # Build a small fixed mid-run validation subset for live CER/WER tracking
    mini_eval: List[Utterance] = []
    if eval_pool and eval_every > 0:
        by_sl: Dict[str, List[Utterance]] = {}
        for u in eval_pool:
            by_sl.setdefault(u.slice_name, []).append(u)
        for sl, cap in [("zh", 20), ("en", 20), ("code_switch", 10), ("silence", 10)]:
            mini_eval.extend(by_sl.get(sl, [])[:cap])

    model.train()
    t0 = time.time()
    rng = random.Random(100 + hash(phase) % 1000)
    consecutive_nonfinite = 0
    skipped_nonfinite = 0

    for step in range(1, steps + 1):
        if should_preempt():
            ckpt_dir = Path(os.environ.get("COLT_CHECKPOINT_DIR", str(out_dir / "preempt_ckpt")))
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            sd, cbs = export_clean_state_dict(model)
            save_safetensors(sd, str(ckpt_dir / f"{phase}_step{step}.safetensors"))
            if cbs:
                torch.save(cbs, ckpt_dir / f"{phase}_step{step}.vq_codebooks.pt")
            emit_colt_metric({"phase": phase, "step": step, "total_steps": steps, "message": "preempted_saved", "resumable_ready": True})
            return False

        # Length-bucketed sampling: pick a random anchor and sample within a nearby length window
        if n_pool <= batch_size:
            batch = [sorted_pool[rng.randrange(n_pool)] for _ in range(batch_size)]
        else:
            lo = rng.randrange(0, max(1, n_pool - bucket_window + 1))
            hi = min(n_pool, lo + bucket_window)
            batch = [sorted_pool[rng.randrange(lo, hi)] for _ in range(batch_size)]
        feats, feat_lens, targets, target_lens = collate_batch(batch, tokenizer, device)
        if spec_aug:
            feats_in, feat_lens_in = apply_spec_augment(feats, feat_lens=feat_lens, target_lens=target_lens)
        else:
            feats_in, feat_lens_in = feats, feat_lens

        optimizer.zero_grad(set_to_none=True)
        # CTC-first warmup: emphasize acoustic encoder alignment in early steps so decoder cannot memorize!
        ctc_w_eff = max(ctc_weight, 1.0) if (ctc_warmup > 0 and step <= ctc_warmup) else ctc_weight
        with torch.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
            loss, m_dict, s_enc, enc_lens, s_ctc = _forward_joint_batch(
                model,
                feats_in,
                feat_lens_in,
                targets,
                target_lens,
                ctc_weight=ctc_w_eff,
                fastemit_lambda=fastemit_lambda,
            )
            if teacher is not None:
                with torch.no_grad():
                    t_enc, _ = teacher.forward_encoder(feats_in, feat_lens_in, chunk_size=-1)
                    t_ctc = teacher.ctc_head(t_enc) if teacher.ctc_head is not None else None
                loss_kd = compute_kd_loss(
                    s_enc,
                    t_enc,
                    enc_lens,
                    student_ctc=s_ctc,
                    teacher_ctc=t_ctc,
                    enc_adapter=enc_adapter,
                    hidden_weight=kd_hidden_weight,
                    logit_weight=kd_logit_weight,
                    temperature=kd_temperature,
                )
                loss = loss + loss_kd
                m_dict["loss_kd"] = float(loss_kd.detach().item())

        if not torch.isfinite(loss):
            consecutive_nonfinite += 1
            skipped_nonfinite += 1
            print(
                f"[WARN] Non-finite loss at {phase} step {step}: {loss.item()} "
                f"(consecutive={consecutive_nonfinite}, total_skipped={skipped_nonfinite})",
                flush=True,
            )
            optimizer.zero_grad(set_to_none=True)
            if use_scaler and scaler.get_scale() > 1.0:
                scaler.update(max(1.0, scaler.get_scale() * 0.5))
            if consecutive_nonfinite >= 5:
                raise AssertionError(f"Non-finite loss {consecutive_nonfinite}x consecutively at {phase} step {step}")
            continue
        consecutive_nonfinite = 0

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            optimizer.step()
        scheduler.step()

        if ema_shadow is not None:
            d_eff = min(ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for s_p, p in zip(ema_shadow, (p for p in model.parameters() if p.requires_grad)):
                    s_p.mul_(d_eff).add_(p.detach(), alpha=1.0 - d_eff)

        if step == 1 or step % log_every == 0 or step == steps:
            elapsed = max(1e-3, time.time() - t0)
            rate = step / elapsed
            eta = int((steps - step) / max(1e-6, rate))
            emit_colt_metric(
                {
                    "phase": phase,
                    "step": step,
                    "total_steps": steps,
                    "loss": round(float(loss.detach().item()), 4),
                    "lr": round(float(scheduler.get_last_lr()[0]), 6),
                    "eta_secs": eta,
                    "metrics": {k: round(v, 4) for k, v in m_dict.items()},
                }
            )

        if mini_eval and eval_every > 0 and step % eval_every == 0 and step < steps:
            model.eval()
            zh_e = zh_l = en_e = en_l = sil_h = sil_n = 0
            with torch.no_grad():
                for u in mini_eval:
                    fx = torch.from_numpy(np.array(u.fbank, dtype=np.float32, copy=True)).unsqueeze(0).to(device)
                    fl = torch.tensor([u.fbank.shape[0]], dtype=torch.long, device=device)
                    eo, el = model.forward_encoder(fx, fl)
                    hyp = tokenizer.decode(model.greedy_decode_tdt(eo, el)[0])
                    if u.slice_name == "silence":
                        sil_n += 1
                        if hyp.strip():
                            sil_h += 1
                    elif u.slice_name == "zh":
                        r = _tokenize_eval_units(u.text, "char", strip_punct=True)
                        h = _tokenize_eval_units(hyp, "char", strip_punct=True)
                        zh_e += compute_edit_distance(r, h)
                        zh_l += max(1, len(r))
                    elif u.slice_name == "en":
                        r = _tokenize_eval_units(u.text, "word", strip_punct=True)
                        h = _tokenize_eval_units(hyp, "word", strip_punct=True)
                        en_e += compute_edit_distance(r, h)
                        en_l += max(1, len(r))
            model.train()
            emit_colt_metric({
                "phase": f"{phase}_eval",
                "step": step,
                "total_steps": steps,
                "metrics": {
                    "cer_zh": round(zh_e / max(1, zh_l), 4),
                    "wer_en": round(en_e / max(1, en_l), 4),
                    "sil_halluc_pct": round(100.0 * sil_h / max(1, sil_n), 1),
                },
            })

        if save_every > 0 and step % save_every == 0 and step < steps:
            ckpt_sd, ckpt_cbs = export_clean_state_dict(model)
            ckpt_path = out_dir / f"{phase}_step{step}.safetensors"
            out_dir.mkdir(parents=True, exist_ok=True)
            save_safetensors(ckpt_sd, str(ckpt_path))
            if ckpt_cbs:
                torch.save(ckpt_cbs, ckpt_path.with_suffix(".vq_codebooks.pt"))

    # Copy GPU EMA weights into model at stage end
    if ema_shadow is not None:
        with torch.no_grad():
            for s_p, p in zip(ema_shadow, (p for p in model.parameters() if p.requires_grad)):
                p.copy_(s_p)
        del ema_shadow

    if enc_adapter is not None:
        del enc_adapter
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return True


# ---------------------------------------------------------------------------
# Gate 3: Mandatory Local CPU/MPS `--smoke-test` (< 10s)
# ---------------------------------------------------------------------------

def _make_synthetic_pool(fbank: KaldiFbank, split: str) -> List[Utterance]:
    rng = np.random.default_rng(123 if split == "train" else 456)
    samples = {
        "train": [
            ("zh", "今天天气很好，我们去散步吧。"),
            ("zh", "语音识别模型运行非常流畅！"),
            ("en", "Hello world, please check the audio model."),
            ("en", "Start the training pipeline now!"),
            ("code_switch", "打开WeChat发一条message给Alex。"),
            ("silence", ""),
        ],
        "eval": [
            ("zh", "明天上午九点开会，请准时参加。"),
            ("en", "Testing the bilingual speech recognizer today."),
            ("code_switch", "我们在Rust里运行Zapformer模型。"),
            ("silence", ""),
        ],
    }[split]
    pool: List[Utterance] = []
    for i, (sl, txt) in enumerate(samples):
        amp = 0.0 if sl == "silence" else 0.2
        pcm = (rng.standard_normal(12000).astype(np.float32) * amp)  # 0.75s -> 75 fbank frames -> 17 enc frames
        pool.append(Utterance(utt_id=f"{split}_{i}", slice_name=sl, text=txt, fbank=fbank(pcm)))
    return pool


def run_smoke_test() -> None:
    t_start = time.time()
    print("[smoke-test] Running train_bilingual_asr.py Gate 0-3 local verification...", flush=True)
    device = torch.device("cpu")
    fbank = KaldiFbank()
    train_pool = _make_synthetic_pool(fbank, "train")
    eval_pool = _make_synthetic_pool(fbank, "eval")
    tok, _ = build_bilingual_vocab(
        vocab_size=256,
        en_bpe_size=64,
        zh_lines=[u.text for u in train_pool + eval_pool if u.text],
        en_lines=[u.text for u in train_pool + eval_pool if u.text],
        prefer_spm=False,
    )

    # 1. Gate 0 positive hygiene check + negative assertions (CJK space leak & overlap MUST fail!)
    validate_corpus_hygiene(train_pool, eval_pool, tok, min_punct_rate=0.5, max_oov_rate=0.1)
    bad_leak = [Utterance("bad1", "zh", "你 好 世界。", train_pool[0].fbank)]
    try:
        validate_corpus_hygiene(bad_leak, eval_pool, tok, require_all_slices=False)
        raise AssertionError("CJK space leak should have failed Gate 0!")
    except AssertionError as e:
        assert "CJK space leak" in str(e)

    bad_overlap = [Utterance("ov1", "zh", eval_pool[0].text, train_pool[0].fbank)]
    try:
        validate_corpus_hygiene(bad_overlap, eval_pool, tok, require_all_slices=False)
        raise AssertionError("Train/eval overlap should have failed Gate 0!")
    except AssertionError as e:
        assert "leak into train_pool" in str(e)

    # 2. Test BOTH Nano (TZF7 untied INT4g64) and Micro (TZF8 tied 2-bit 4D-VQ & 3-bit 4D-RVQ)
    tiny_base_kwargs = dict(
        encoder_dim=(64, 64),
        num_encoder_layers=(1, 1),
        downsampling_factor=(1, 2),
        output_downsampling_factor=2,
        num_heads=(2, 2),
        query_head_dim=(16, 16),
        value_head_dim=(16, 16),
        pos_head_dim=(4, 4),
        feedforward_multiple=(2, 2),
        cnn_module_kernel=(7, 0),
        vocab_size=256,
        decoder_dim=64,
        joiner_dim=64,
        context_size=6,
        dec_conv2_k=4,
        num_durations=5,
        use_ctc=True,
    )
    teacher_cfg = ZapformerConfig(embed_channels=(16, 64, 128), tied_output_embed=False, **tiny_base_kwargs)
    torch.manual_seed(11)
    teacher = ZapformerAsrModel(teacher_cfg).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # 1b. Bit-exact train/inference StatelessDecoder context padding parity check (u=0..7)
    with torch.no_grad():
        seq_ids = [0, 5, 17, 42, 99, 12, 88, 3]
        full_dec = teacher.decoder(torch.tensor([seq_ids], dtype=torch.long, device=device), need_pad=True)
        hist = [0] * teacher_cfg.context_size
        for u_idx, tok_id in enumerate(seq_ids):
            if u_idx > 0:
                hist.append(tok_id)
            step_dec = teacher.decoder(
                torch.tensor([hist[-teacher_cfg.context_size :]], dtype=torch.long, device=device),
                need_pad=False,
            )
            max_diff = float((full_dec[0, u_idx] - step_dec[0, 0]).abs().max().item())
            assert max_diff < 1e-5, f"Decoder train/eval mismatch at u={u_idx}: max_diff={max_diff}"

    test_cases = [
        ("nano_tzf7", "TZF7", (16, 64, 128), False, "int4_g64_int8"),
        ("micro_vq2b", "TZF8", (16, 32, 64), True, "micro_vq2b"),
        ("micro_rvq3b", "TZF8", (16, 32, 64), True, "micro_rvq3b"),
    ]

    with tempfile.TemporaryDirectory() as td:
        for name, fmt, emb_ch, tied, q_scheme in test_cases:
            cfg = ZapformerConfig(embed_channels=emb_ch, tied_output_embed=tied, **tiny_base_kwargs)
            torch.manual_seed(22)
            model = ZapformerAsrModel(cfg).to(device)
            case_dir = Path(td) / name

            # Stage 1: Base TDT + CTC
            ok = run_stage(
                phase=f"{name}:base",
                model=model,
                train_pool=train_pool,
                tokenizer=tok,
                steps=2,
                batch_size=2,
                lr=1e-3,
                weight_decay=0.01,
                grad_clip=2.0,
                ctc_weight=0.25,
                fastemit_lambda=0.001,
                device=device,
                out_dir=case_dir,
                log_every=1,
                save_every=0,
            )
            assert ok
            for sub_name, sub_mod in [
                ("encoder_embed", model.encoder_embed),
                ("encoder", model.encoder),
                ("decoder", model.decoder),
                ("joiner", model.joiner),
            ]:
                assert any(
                    p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
                    for p in sub_mod.parameters()
                ), f"Zero/missing gradient in {sub_name} for {name}"

            # Stage 2: KD with frozen teacher (assert teacher grads remain None!)
            ok = run_stage(
                phase=f"{name}:kd",
                model=model,
                train_pool=train_pool,
                tokenizer=tok,
                steps=1,
                batch_size=2,
                lr=5e-4,
                weight_decay=0.01,
                grad_clip=2.0,
                ctc_weight=0.25,
                fastemit_lambda=0.001,
                device=device,
                out_dir=case_dir,
                teacher=teacher,
                log_every=1,
                save_every=0,
            )
            assert ok
            for sub_name, sub_mod in [
                ("encoder_embed", model.encoder_embed),
                ("encoder", model.encoder),
                ("decoder", model.decoder),
                ("joiner", model.joiner),
            ]:
                assert any(
                    p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
                    for p in sub_mod.parameters()
                ), f"Zero/missing gradient in {sub_name} for {name}"
            assert all(p.grad is None for p in teacher.parameters()), "Frozen teacher received gradients!"

            # Stage 3: QAT attachment + forward/backward/step
            q_stats = attach_qat(model, q_scheme, kmeans_iters=3)
            assert len(q_stats) > 0, f"No layers parametrized for {q_scheme}"
            ok = run_stage(
                phase=f"{name}:qat",
                model=model,
                train_pool=train_pool,
                tokenizer=tok,
                steps=1,
                batch_size=2,
                lr=3e-4,
                weight_decay=0.01,
                grad_clip=2.0,
                ctc_weight=0.25,
                fastemit_lambda=0.001,
                device=device,
                out_dir=case_dir,
                log_every=1,
                save_every=0,
            )
            assert ok
            for sub_name, sub_mod in [
                ("encoder_embed", model.encoder_embed),
                ("encoder", model.encoder),
                ("decoder", model.decoder),
                ("joiner", model.joiner),
            ]:
                assert any(
                    p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
                    for p in sub_mod.parameters()
                ), f"Zero/missing gradient in {sub_name} for {name}"

            # Export clean safetensors + TZF + clean reload + unblinded eval
            recipe_stub = {"name": name, "format": fmt, "model": {}, "quantization": {"scheme": q_scheme}}
            st_path, tzf_path, rep = save_checkpoint_bundle(
                model, case_dir, name, cfg, recipe_stub, tok, export_scheme=q_scheme
            )
            # Verify safetensors reload into fresh unwrapped model (Gate 3.4)
            fresh = ZapformerAsrModel(cfg)
            sd_reloaded = load_safetensors(str(st_path))
            if tied:
                assert "joiner.output_linear.weight" not in sd_reloaded
            load_clean_state_dict(fresh, sd_reloaded, allow_missing_ctc=True)

            # Unblinded multi-axis eval on ACTUAL dequantized TZF weights
            ev = evaluate_quantized_tzf(tzf_path, cfg, eval_pool, tok, device)
            print(f"  [PASS] {name} ({fmt}, {rep['raw_bytes']}B raw) eval={json.dumps(ev)}", flush=True)

    print(f"[smoke-test] train_bilingual_asr.py PASSED in {time.time() - t_start:.2f}s!", flush=True)


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def save_fbank_memmap_cache(
    cache_dir: Path,
    train_pool: Sequence[Utterance],
    eval_pool: Sequence[Utterance],
) -> None:
    """Persist Fbank pools as flat float16 raw binaries + JSON index (zero pickle RAM spike!)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta: Dict[str, Any] = {}
    for split_name, pool in [("train", train_pool), ("eval", eval_pool)]:
        bin_path = cache_dir / f"{split_name}_fbank.f16"
        entries = []
        offset = 0
        with bin_path.open("wb") as fh:
            for u in pool:
                arr = np.ascontiguousarray(u.fbank, dtype=np.float16)
                t_len = int(arr.shape[0])
                fh.write(arr.tobytes())
                entries.append([u.utt_id, u.slice_name, u.text, offset, t_len])
                offset += t_len
        meta[split_name] = {"total_frames": offset, "entries": entries}
    tmp_idx = cache_dir / "index.json.tmp"
    tmp_idx.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    tmp_idx.replace(cache_dir / "index.json")


def load_fbank_memmap_cache(cache_dir: Path) -> Tuple[List[Utterance], List[Utterance]]:
    """Open flat float16 Fbank cache via read-only OS mmap (shared across multi-GPU workers)."""
    meta = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    pools: Dict[str, List[Utterance]] = {}
    for split_name in ("train", "eval"):
        info = meta[split_name]
        total_frames = int(info["total_frames"])
        bin_path = cache_dir / f"{split_name}_fbank.f16"
        mm = np.memmap(str(bin_path), dtype=np.float16, mode="r", shape=(total_frames, 80))
        pools[split_name] = [
            Utterance(utt_id=row[0], slice_name=row[1], text=row[2], fbank=mm[row[3] : row[3] + row[4]])
            for row in info["entries"]
        ]
    return pools["train"], pools["eval"]


def main() -> int:
    signal.signal(signal.SIGUSR1, _on_preempt_signal)
    signal.signal(signal.SIGTERM, _on_preempt_signal)

    ap = argparse.ArgumentParser(description="Train & QAT bilingual zh-Hans + en Zapformer ASR")
    ap.add_argument("--recipe", type=Path, default=_THIS_DIR.parent / "recipes/zapformer_nano_8m.json")
    ap.add_argument("--stage", choices=["base", "kd", "qat", "all"], default="all")
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/asr_run"))
    ap.add_argument("--tokenizer", type=Path, default=None, help="Existing tokenizer dir (built if omitted)")
    ap.add_argument("--resume", type=Path, default=None, help="Checkpoint .safetensors to warm-start from")
    ap.add_argument("--teacher-recipe", type=Path, default=None, help="Teacher recipe JSON for Stage 2 KD")
    ap.add_argument("--teacher-ckpt", type=Path, default=None, help="Teacher .safetensors for Stage 2 KD")
    ap.add_argument("--max-per-slice", type=int, default=2000, help="Max utterances per HF language slice")
    ap.add_argument("--steps-override", type=int, default=0, help="Override stage step count (for ablations)")
    ap.add_argument("--base-steps", type=int, default=0, help="Override stage1 base step count")
    ap.add_argument("--kd-steps", type=int, default=0, help="Override stage2 KD step count")
    ap.add_argument("--qat-steps", type=int, default=0, help="Override stage3 QAT step count")
    ap.add_argument("--ctc-weight", type=float, default=-1.0, help="Override auxiliary CTC loss weight (default recipe)")
    ap.add_argument("--eval-every", type=int, default=5000, help="Mid-run quick eval interval (0 disables)")
    ap.add_argument("--save-every", type=int, default=5000, help="Checkpoint save interval (0 disables)")
    ap.add_argument("--batch-size-override", type=int, default=0, help="Override mini-batch size")
    ap.add_argument("--lr-override", type=float, default=0.0, help="Override stage1 base_lr (e.g. 0.001 for small batch)")
    ap.add_argument("--fbank-cache", type=Path, default=None, help="Cache file (.pt) for precomputed (train_pool, eval_pool) Fbank utterances")
    ap.add_argument("--hf-repo", type=str, default="", help="Optional HF Hub repo for immediate off-VM push")
    ap.add_argument("--export-manifest-dir", type=Path, default=None, help="Export 16kHz WAVs + JSONL + tokens.json for sona-asr-train")
    ap.add_argument("--prepare-only", action="store_true", help="Run data download, tokenizer build, and Gate 0 audit then exit")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-test", action="store_true", help="Run zero-GPU local Gate 0-3 smoke test")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return 0

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    cfg = ZapformerConfig.from_recipe(recipe)
    tr = recipe["training"]
    if args.batch_size_override > 0:
        tr["batch_size"] = args.batch_size_override
    if args.lr_override > 0.0:
        tr["base_lr"] = args.lr_override
    if args.ctc_weight >= 0.0:
        tr["ctc_weight"] = args.ctc_weight
    q_cfg = recipe["quantization"]
    export_scheme = q_cfg["vq_scheme"] if q_cfg.get("vq_scheme", "none") != "none" else q_cfg["scheme"]

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Starting {recipe['name']} ({recipe['format']}, {export_scheme}) on {device}", flush=True)

    # 1. Load real HF bilingual corpora (reusing zero-RAM float16 memmap Fbank cache when present!)
    cache_ready = args.fbank_cache is not None and (args.fbank_cache / "index.json").is_file()
    if cache_ready and args.fbank_cache is not None:
        emit_colt_metric({"phase": "data", "message": f"mmap-loading cached Fbank pools from {args.fbank_cache}", "pct": 10})
        train_pool, eval_pool = load_fbank_memmap_cache(args.fbank_cache)
    else:
        emit_colt_metric({"phase": "data", "message": "loading HF bilingual corpora", "pct": 5})
        train_pool, eval_pool = load_hf_bilingual_corpora(
            max_per_slice=args.max_per_slice,
            silence_ratio=float(tr.get("silence_ratio", 0.03)),
            seed=args.seed,
            wav_export_dir=args.export_manifest_dir,
        )
        if args.fbank_cache is not None:
            save_fbank_memmap_cache(args.fbank_cache, train_pool, eval_pool)

    # 2. Load or build bilingual zh-Hans + en tokenizer
    if args.tokenizer is not None and args.tokenizer.exists():
        tokenizer = BilingualTokenizer.load(args.tokenizer)
    else:
        tokenizer, tok_meta = build_bilingual_vocab(
            vocab_size=cfg.vocab_size,
            en_bpe_size=1024 if cfg.vocab_size >= 4096 else 920,
            zh_lines=[u.text for u in train_pool if u.slice_name in ("zh", "code_switch")],
            en_lines=[u.text for u in train_pool if u.slice_name in ("en", "code_switch")],
        )
        tokenizer.save(args.out_dir / "tokenizer", metadata=tok_meta)
        if args.export_manifest_dir is not None:
            tokenizer.save(args.export_manifest_dir / f"tokenizer_{cfg.vocab_size}", metadata=tok_meta)

    # 3. Gate 0 startup hygiene assertions (fail fast in < 5s)
    # Large corpora mix unpunctuated AISHELL/LibriSpeech with punctuated FLEURS/ASCEND
    validate_corpus_hygiene(train_pool, eval_pool, tokenizer, min_punct_rate=0.08, max_oov_rate=0.05)
    if args.prepare_only:
        emit_colt_metric({"phase": "prepare_done", "pct": 100})
        return 0

    # 4. Build student model (and optional warm-start)
    model = ZapformerAsrModel(cfg).to(device)
    print(f"Model shipped parameters: {model.count_shipped_params() / 1e6:.3f}M", flush=True)
    if args.resume is not None and args.resume.is_file():
        sd_init = load_safetensors(str(args.resume))
        load_clean_state_dict(model, sd_init, allow_missing_ctc=True)
        print(f"Warm-started from {args.resume}", flush=True)

    ema_decay = float(tr.get("ema_decay", 0.999))

    # Stage 1: Base TDT + CTC
    if args.stage in ("base", "all"):
        s1_steps = args.base_steps or args.steps_override or int(tr["stage1_steps"])
        ok = run_stage(
            phase="stage1_base",
            model=model,
            train_pool=train_pool,
            tokenizer=tokenizer,
            steps=s1_steps,
            batch_size=int(tr["batch_size"]),
            lr=float(tr["base_lr"]),
            weight_decay=float(tr["weight_decay"]),
            grad_clip=float(tr["grad_clip"]),
            ctc_weight=float(tr["ctc_weight"]),
            fastemit_lambda=float(tr["tdt_fastemit_lambda"]),
            device=device,
            out_dir=args.out_dir,
            save_every=args.save_every,
            ema_decay=ema_decay,
            eval_pool=eval_pool,
            eval_every=args.eval_every,
        )
        if not ok:
            return 75
        args.out_dir.mkdir(parents=True, exist_ok=True)
        base_sd, _ = export_clean_state_dict(model)
        save_safetensors(base_sd, str(args.out_dir / "stage1_base_final.safetensors"))

    # Stage 2: Teacher-Student KD
    if args.stage in ("kd", "all") and args.teacher_recipe and args.teacher_ckpt:
        t_recipe = json.loads(args.teacher_recipe.read_text(encoding="utf-8"))
        t_cfg = ZapformerConfig.from_recipe(t_recipe)
        teacher = ZapformerAsrModel(t_cfg).to(device)
        load_clean_state_dict(teacher, load_safetensors(str(args.teacher_ckpt)), allow_missing_ctc=True)
        s2_steps = args.kd_steps or args.steps_override or int(tr["stage2_kd_steps"])
        ok = run_stage(
            phase="stage2_kd",
            model=model,
            train_pool=train_pool,
            tokenizer=tokenizer,
            steps=s2_steps,
            batch_size=int(tr["batch_size"]),
            lr=float(tr["kd_lr"]),
            weight_decay=float(tr["weight_decay"]),
            grad_clip=float(tr["grad_clip"]),
            ctc_weight=float(tr["ctc_weight"]),
            fastemit_lambda=float(tr["tdt_fastemit_lambda"]),
            device=device,
            out_dir=args.out_dir,
            teacher=teacher,
            kd_hidden_weight=float(tr["kd_hidden_weight"]),
            kd_logit_weight=float(tr["kd_logit_weight"]),
            kd_temperature=float(tr["kd_temperature"]),
            save_every=args.save_every,
            ema_decay=ema_decay,
            eval_pool=eval_pool,
            eval_every=args.eval_every,
        )
        del teacher
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if not ok:
            return 75

    # Stage 3: QAT
    if args.stage in ("qat", "all"):
        q_stats = attach_qat(model, export_scheme)
        print(f"Attached QAT ({export_scheme}): {json.dumps(q_stats)}", flush=True)
        s3_steps = args.qat_steps or args.steps_override or int(tr["stage3_qat_steps"])
        ok = run_stage(
            phase="stage3_qat",
            model=model,
            train_pool=train_pool,
            tokenizer=tokenizer,
            steps=s3_steps,
            batch_size=int(tr["batch_size"]),
            lr=float(tr["qat_lr"]),
            weight_decay=float(tr["weight_decay"]),
            grad_clip=float(tr["grad_clip"]),
            ctc_weight=float(tr["ctc_weight"]),
            fastemit_lambda=float(tr["tdt_fastemit_lambda"]),
            device=device,
            out_dir=args.out_dir,
            save_every=args.save_every,
            ema_decay=ema_decay,
            eval_pool=eval_pool,
            eval_every=args.eval_every,
        )
        if not ok:
            return 75

    # Export clean weights + TZF7/TZF8 + Immediate HF push (Gate 4.1) BEFORE tail eval!
    _, tzf_path, rep = save_checkpoint_bundle(
        model, args.out_dir, recipe["name"], cfg, recipe, tokenizer, export_scheme=export_scheme
    )
    print_size_report(rep, title=recipe["name"])
    push_bundle_to_hf(args.out_dir, args.hf_repo)

    # Gate 4.3: Unblinded multi-axis eval on ACTUAL dequantized `.tzf` weights
    emit_colt_metric({"phase": "eval", "message": "running unblinded quantized TZF eval"})
    eval_metrics = evaluate_quantized_tzf(tzf_path, cfg, eval_pool, tokenizer, device)
    (args.out_dir / "eval_metrics.json").write_text(json.dumps(eval_metrics, indent=2) + "\n", encoding="utf-8")
    emit_colt_metric({"phase": "done", "pct": 100, "metrics": eval_metrics})
    print(f"[Gate 4.3 Offline Pre-Check] {json.dumps(eval_metrics, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
