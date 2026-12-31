#!/usr/bin/env python3
"""Official-Teacher Denoising Distillation & 3-bit 4D-RVQ QAT for TinyASR (`< 7 MiB` & `< 4.5 MiB`).

Distills directly from the full-precision 67.2M Official `TelegramMessenger/TinyASR` FP32 `zh`
teacher (which natively handles Mandarin, English, code-switching, punctuation, and real noisy
microphones) into two compact pure-Rust WASM SIMD128 students sharing the exact same 5,416
`zh-Hans + 201 en BPE + punct` vocabulary and 25 Hz frame rate:

  1. `zip7m` (`TinyASR-Zip-7M`): Structured-pruned 6-stage Zipformer v9a (~15.4M params, warm-started
     via L2 channel/layer importance from the 67.2M Official Teacher) -> `~6.4 MiB` `.tzf.gz` (3-bit 4D-RVQ).
  2. `micro4m` (`TinyASR-Micro-4M`): Lightweight 4-stage Zapformer v10 (~9.8M params, tied 5,416 vocab)
     -> `~4.0 MiB` `.tzf.gz` (3-bit 4D-RVQ).

Denoising Distillation Signals:
  - Frozen Official FP32/FP16 Teacher receives CLEAN features (with shared leading/trailing silence)
  - Student receives REAL-MIC AUGMENTED features (room reverb RIR smear + 5-28 dB colored noise +
    gain shift + mic EQ tilt + Kaldi-safe SpecAugment)
  - Combined loss: TDT + 0.3*CTC + 1.0*Encoder_KD(MSE+Cosine) + 0.5*Joiner_Tok_KL + 0.2*Joiner_Dur_KL
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import gc
import hashlib
import json
import math
import random
import re
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from build_zh_en_tokenizer import (  # noqa: E402
    has_cjk_space_leak,
    has_forbidden_script,
    has_punctuation,
    normalize_zh_en_text,
)
from export_tzf import export_model_to_tzf, load_model_from_tzf  # noqa: E402
from train_bilingual_asr import (  # noqa: E402
    Utterance,
    _FBANK_PAD_VAL,
    _decode_audio_bytes,
    _tokenize_eval_units,
    compute_edit_distance,
    emit_colt_metric,
    load_fbank_memmap_cache,
    save_fbank_memmap_cache,
    select_amp_config,
    should_preempt,
)
from zapformer_model import (  # noqa: E402
    KaldiFbank,
    ZapformerAsrModel,
    ZapformerConfig,
    attach_qat,
    compute_ctc_guided_offsets,
    compute_ctc_loss,
    export_clean_state_dict,
    tdt_loss,
)
from zipformer_v9a import (  # noqa: E402
    ZipformerV9aConfig,
    ZipformerV9aModel,
    attach_zipformer_qat,
    export_zipformer_clean_sd,
    export_zipformer_to_tzf8,
    prune_zipformer_from_teacher,
)


# ---------------------------------------------------------------------------
# Official TinyASR `zh` Pruned Vocabulary & Tokenizer (5,416 zh-Hans + en BPE + punct)
# ---------------------------------------------------------------------------

class OfficialTinyAsrTokenizer:
    """Exact SentencePiece tokenizer aligned 1-to-1 with Official `TinyASR zh` pruned vocab (5,416)."""

    def __init__(self, pieces: List[str], keep_ids: List[int], sp_model_path: Optional[Path] = None) -> None:
        self.pieces = list(pieces)
        self.keep_ids = list(keep_ids)  # indices into Official 7,200 vocab
        self.piece_to_id: Dict[str, int] = {p: i for i, p in enumerate(self.pieces)}
        self.vocab_size = len(self.pieces)
        self.blank_id = 0
        self.unk_id = 2
        self._sp = None
        if sp_model_path is not None and sp_model_path.is_file():
            import sentencepiece as spm  # type: ignore

            self._sp = spm.SentencePieceProcessor(model_file=str(sp_model_path))

    @classmethod
    def from_official_hf(cls, repo: str = "TelegramMessenger/TinyASR") -> Tuple["OfficialTinyAsrTokenizer", Dict[str, Any], Path]:
        from huggingface_hub import hf_hub_download  # type: ignore

        rc_p = Path(hf_hub_download(repo, "checkpoints/float32/zh/runtime_config.json"))
        tok_p = Path(hf_hub_download(repo, "checkpoints/float32/zh/tokens.json"))
        spm_p = Path(hf_hub_download(repo, "checkpoints/float32/zh/tokenizer/zh/tokenizer.model"))
        st_p = Path(hf_hub_download(repo, "checkpoints/float32/zh/model.dequantized.safetensors"))

        rc_full = json.loads(rc_p.read_text(encoding="utf-8"))
        toks_active: List[str] = json.loads(tok_p.read_text(encoding="utf-8"))[:7200]
        own1 = set(rc_full["text_config"].get("lang.1.own", ""))
        keep_ids = [i for i, t in enumerate(toks_active) if i < 32 or not any(c in own1 for c in t)]
        pieces = [toks_active[i] for i in keep_ids]
        return cls(pieces, keep_ids, sp_model_path=spm_p), rc_full, st_p

    def encode(self, text: str) -> List[int]:
        s = text.strip()
        if not s:
            return []
        if self._sp is not None:
            pcs = self._sp.encode(s, out_type=str)
            ids: List[int] = []
            for p in pcs:
                idx = self.piece_to_id.get(p)
                if idx is None:
                    idx = self.piece_to_id.get(p.lower())
                if idx is None:
                    # Fallback char-by-char if a Traditional/rare piece was pruned
                    for ch in p:
                        ci = self.piece_to_id.get(ch)
                        if ci is not None:
                            ids.append(ci)
                else:
                    ids.append(idx)
            return ids
        # Synthetic smoke-test fallback without SPM binary
        out: List[int] = []
        for ch in s:
            out.append(self.piece_to_id.get(ch, self.unk_id))
        return out

    def decode(self, ids: Sequence[int]) -> str:
        raw = "".join(self.pieces[i] for i in ids if 0 < i < self.vocab_size)
        return raw.replace("▁", " ").strip()

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "tokens.json").write_text(json.dumps(self.pieces, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out_dir / "keep_ids.json").write_text(json.dumps(self.keep_ids) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Real-World Bilingual Corpus Loader (includes LibriSpeech train-other-500!)
# ---------------------------------------------------------------------------

def load_distill_corpora(
    max_per_slice: int = 30000,
    silence_ratio: float = 0.04,
    seed: int = 42,
) -> Tuple[List[Utterance], List[Utterance]]:
    """Load real-mic Mandarin-first bilingual zh/en/code-switch corpora (v2).

    Eliminates the v1 domain shortcut (studio-clean AIShell zh vs noisy LibriSpeech other-500 en)
    by anchoring Mandarin (~65% of corpus) on real crowdsourced laptop/phone microphones
    (`common-voice-21.0 zh-CN`) and real YouTube/podcast conversational speech (`Emilia-ZH`),
    keeping `AIShell` as a small studio anchor and balancing English (`~20%`) + `ASCEND` (`~15%`).
    """
    import pyarrow.parquet as pq  # type: ignore
    from huggingface_hub import HfApi, hf_hub_download  # type: ignore

    fbank = KaldiFbank()
    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    rng = random.Random(seed)
    train_pool: List[Utterance] = []
    eval_pool: List[Utterance] = []

    zh_cv_cap = max(500, int(max_per_slice * 0.80))
    zh_emilia_cap = max(500, int(max_per_slice * 0.95))
    zh_fleurs_cap = max(200, int(max_per_slice * 0.10))
    zh_aishell_cap = max(200, int(max_per_slice * 0.20))
    en_fleurs_cap = max(200, int(max_per_slice * 0.10))
    en_clean_cap = max(300, int(max_per_slice * 0.30))
    en_other_cap = max(200, int(max_per_slice * 0.20))
    cs_cap = max(300, int(max_per_slice * 0.40))

    # (slice_name, repo_id, revision, tr_prefix, ev_prefix, text_cols, max_shards_tr, norm_caps, src_cap_tr)
    sources = [
        ("zh", "keeve101/common-voice-21.0-2025-03-14-zh-CN-split", "main", "data/train-", "data/dev-", ("sentence", "text"), 4, False, zh_cv_cap),
        ("zh", "Closed-TTS/Emilia-ZH", "main", "data/batch_00", "data/batch_099", ("text",), 8, False, zh_emilia_cap),
        ("zh", "google/fleurs", "refs/convert/parquet", "cmn_hans_cn/train/", "cmn_hans_cn/validation/", ("raw_transcription", "transcription"), 4, False, zh_fleurs_cap),
        ("zh", "carlot/AIShell", "main", "data/train-", "data/validation-", ("transcription", "text"), 8, False, zh_aishell_cap),
        ("en", "google/fleurs", "refs/convert/parquet", "en_us/train/", "en_us/validation/", ("raw_transcription", "transcription"), 4, False, en_fleurs_cap),
        ("en", "openslr/librispeech_asr", "main", "clean/train.100/", "clean/validation/", ("text",), 12, True, en_clean_cap),
        ("en", "openslr/librispeech_asr", "main", "other/train.500/", "other/validation/", ("text",), 8, True, en_other_cap),
        ("code_switch", "CAiRE/ASCEND", "refs/convert/parquet", "main/train/", "main/validation/", ("transcription", "text"), 6, False, cs_cap),
    ]

    slice_counts_tr: Dict[str, int] = {}
    slice_counts_ev: Dict[str, int] = {}
    eval_text_hashes = set()

    for pass_name in ("eval", "train"):
        for slice_name, repo_id, rev, tr_pref, ev_pref, text_cols, max_shards, norm_caps, src_cap_tr in sources:
            counts = slice_counts_ev if pass_name == "eval" else slice_counts_tr
            src_limit = max(60, min(250, src_cap_tr // 40)) if pass_name == "eval" else src_cap_tr
            src_got = 0
            prefix = ev_pref if pass_name == "eval" else tr_pref
            target_list = eval_pool if pass_name == "eval" else train_pool
            try:
                all_files = api.list_repo_files(repo_id, repo_type="dataset", revision=rev)
                pq_files = sorted(f for f in all_files if f.startswith(prefix) and f.endswith(".parquet"))
                if not pq_files:
                    key = prefix.strip("/").split("/")[-1]
                    pq_files = sorted(f for f in all_files if key in f and f.endswith(".parquet"))
                pq_files = pq_files[: (1 if pass_name == "eval" else max_shards)]
            except Exception as exc:
                print(f"[WARN] Could not list {repo_id}@{rev} ({prefix}): {exc}", flush=True)
                continue

            for pq_rel in pq_files:
                if src_got >= src_limit:
                    break
                try:
                    local_pq = hf_hub_download(repo_id=repo_id, filename=pq_rel, repo_type="dataset", revision=rev)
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
                need = src_limit - src_got
                if need <= 0:
                    break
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

                def _extract_one(item: Tuple[int, str, str, Dict[str, Any]]) -> Optional[Tuple[int, str, str, np.ndarray]]:
                    idx_i, norm_i, h_i, audio_i = item
                    try:
                        pcm_i = _decode_audio_bytes(audio_i)
                    except Exception:
                        return None
                    if len(pcm_i) < 3200 or len(pcm_i) > 16000 * 11:
                        return None
                    rms_i = float(np.sqrt(np.mean(pcm_i * pcm_i)))
                    if 1e-5 < rms_i < 0.03:
                        target_rms = 0.06 if pass_name == "eval" else (0.045 + 0.04 * ((idx_i * 2654435761) % 1000) / 1000.0)
                        gain = min(target_rms / rms_i, 0.95 / max(1e-5, float(np.max(np.abs(pcm_i)))))
                        pcm_i = (pcm_i * gain).astype(np.float32)
                    feats_i = fbank(pcm_i)
                    if feats_i.shape[0] < 16 or not np.isfinite(feats_i).all():
                        return None
                    return (idx_i, norm_i, h_i, feats_i.astype(np.float16))

                from concurrent.futures import ThreadPoolExecutor

                n_workers = min(8, max(1, os.cpu_count() or 4))
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    for res in pool.map(_extract_one, candidates):
                        if src_got >= src_limit:
                            break
                        if res is None:
                            continue
                        idx, norm_txt, h, feats = res
                        utt_id = f"{slice_name}_{pass_name}_{counts.get(slice_name, 0)}_{idx}"
                        target_list.append(Utterance(utt_id=utt_id, slice_name=slice_name, text=norm_txt, fbank=feats))
                        if pass_name == "eval":
                            eval_text_hashes.add(h)
                        counts[slice_name] = counts.get(slice_name, 0) + 1
                        src_got += 1
                del table, texts_col, audios_col, candidates
                gc.collect()
            emit_colt_metric({
                "phase": "data",
                "message": f"loaded {repo_id} ({pass_name}, +{src_got})",
                "done": sum(counts.values()),
                "total": sum(s[-1] for s in sources) if pass_name == "train" else len(sources) * 150,
                "unit": "utts",
            })

    # Realistic ambient silence/room-hum/fan-noise hard negatives
    n_sil_train = max(16, int(len(train_pool) * silence_ratio))
    n_sil_eval = max(12, int(len(eval_pool) * 0.1))
    np_rng = np.random.default_rng(seed)
    for split_tag, target_list, count in [("train", train_pool, n_sil_train), ("eval", eval_pool, n_sil_eval)]:
        for i in range(count):
            dur = int(rng.uniform(0.5, 2.5) * 16000)
            kind = i % 4
            if kind == 0:
                pcm = np_rng.standard_normal(dur).astype(np.float32) * float(rng.choice([0.0, 1e-4, 5e-4]))
            elif kind == 1:
                pcm = np_rng.standard_normal(dur).astype(np.float32) * float(rng.uniform(1e-3, 1.5e-2))
            elif kind == 2:
                w = np_rng.standard_normal(dur).astype(np.float32)
                b = np.cumsum(w)
                b = (b - b.mean()) / max(1e-6, float(np.std(b)))
                pcm = (b * float(rng.uniform(2e-3, 2.5e-2))).astype(np.float32)
            else:
                ts = np.arange(dur, dtype=np.float32) / 16000.0
                f0 = float(rng.choice([50.0, 60.0]))
                hum = np.sin(2.0 * math.pi * f0 * ts) + 0.4 * np.sin(4.0 * math.pi * f0 * ts)
                pcm = (hum * float(rng.uniform(1e-3, 1.2e-2)) + np_rng.standard_normal(dur).astype(np.float32) * float(rng.uniform(5e-4, 6e-3))).astype(np.float32)
            target_list.append(Utterance(utt_id=f"sil_{split_tag}_{i}", slice_name="silence", text="", fbank=fbank(pcm).astype(np.float16)))

    rng.shuffle(train_pool)
    return train_pool, eval_pool


# ---------------------------------------------------------------------------
# Gate 0: Programmatic Corpus Hygiene Audit
# ---------------------------------------------------------------------------

def validate_distill_hygiene(
    train_pool: Sequence[Utterance],
    eval_pool: Sequence[Utterance],
    tok: OfficialTinyAsrTokenizer,
    require_all_slices: bool = True,
) -> Dict[str, Any]:
    assert len(train_pool) > 0, "Gate 0 FAIL: empty train_pool"
    assert len(eval_pool) > 0, "Gate 0 FAIL: empty eval_pool"
    eval_hashes = {hashlib.sha256(u.text.encode("utf-8")).hexdigest() for u in eval_pool if u.text}
    slices: Dict[str, int] = {}
    space_leaks = 0
    for u in train_pool:
        assert u.fbank.ndim == 2 and u.fbank.shape[1] == 80, f"Gate 0 FAIL: bad fbank shape {u.fbank.shape}"
        assert u.fbank.shape[0] >= 16, f"Gate 0 FAIL: too short {u.utt_id}"
        slices[u.slice_name] = slices.get(u.slice_name, 0) + 1
        if u.text:
            h = hashlib.sha256(u.text.encode("utf-8")).hexdigest()
            assert h not in eval_hashes, f"Gate 0 FAIL: eval leak in train ({u.utt_id})"
            assert not has_forbidden_script(u.text), f"Gate 0 FAIL: forbidden script in {u.utt_id}"
            if has_cjk_space_leak(u.text):
                space_leaks += 1
    assert space_leaks == 0, f"Gate 0 FAIL: {space_leaks} CJK space leaks"
    zh_n = slices.get("zh", 0)
    en_n = slices.get("en", 0)
    zh_punct = sum(1 for u in train_pool if u.slice_name == "zh" and any(p in u.text for p in "，。？！,?!"))
    punct_rate_zh = round(zh_punct / max(1, zh_n), 4)
    if require_all_slices:
        for req in ("zh", "en", "code_switch", "silence"):
            assert slices.get(req, 0) > 0, f"Gate 0 FAIL: missing slice '{req}'"
        assert zh_n >= en_n, f"Gate 0 FAIL: Mandarin slice ({zh_n}) must be >= English ({en_n}) to prevent real-mic language flip"
    stats = {
        "train_total": len(train_pool),
        "eval_total": len(eval_pool),
        "train_slices": slices,
        "zh_punct_rate": punct_rate_zh,
        "vocab": tok.vocab_size,
    }
    print(f"[Gate 0 PASS] Distill corpus hygiene verified: {json.dumps(stats, ensure_ascii=False)}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# Denoising Real-Mic Augmentation (Paired Clean-Teacher / Noisy-Reverb-Student!)
# ---------------------------------------------------------------------------

def apply_paired_real_mic_augment(
    feats: torch.Tensor,
    feat_lens_list: Sequence[int],
    target_lens_list: Sequence[int],
    freq_masks: int = 2,
    time_masks: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(feats_clean_padded, feats_student_aug, new_feat_lens)` with IDENTICAL frame alignment
    and ZERO blocking CUDA `.item()` synchronizations per batch!

    - Both Teacher (`feats_clean_padded`) and Student (`feats_student_aug`) get identical random
      leading/trailing silence padding so output frames `T_S == T_T` align 1-to-1!
    - Student additionally gets real-mic domain shifts:
      1. Simulated room reverberation (exponential power smear `logaddexp(x[t], decay + y[t-1])`)
      2. Exact power-domain colored background noise (`logaddexp(x, noise_mel)` at SNR 5-28 dB)
      3. Random gain shift (`-15 dB` to `+11 dB`) & microphone EQ tilt across 80 mel bins
      4. Kaldi-safe mean-filled SpecAugment
    """
    b, t, f = feats.shape
    device = feats.device

    lead_pads = [0] * b
    trail_pads = [0] * b
    new_lens_list = [0] * b
    new_max_t = t
    for i in range(b):
        ti = int(feat_lens_list[i])
        is_speech = int(target_lens_list[i]) > 0
        if is_speech and ti >= 16 and random.random() < 0.50:
            lp = random.randint(8, 70) if random.random() < 0.85 else 0
            tp = random.randint(5, 45) if random.random() < 0.70 else 0
            lead_pads[i] = lp
            trail_pads[i] = tp
            new_max_t = max(new_max_t, ti + lp + tp)
        new_lens_list[i] = ti + lead_pads[i] + trail_pads[i]

    x_clean = torch.full((b, new_max_t, f), _FBANK_PAD_VAL, dtype=feats.dtype, device=device)
    x_aug = torch.full((b, new_max_t, f), _FBANK_PAD_VAL, dtype=feats.dtype, device=device)
    freq_axis = torch.linspace(-1.0, 1.0, f, dtype=feats.dtype, device=device)

    for i in range(b):
        ti = int(feat_lens_list[i])
        lp, tp = lead_pads[i], trail_pads[i]
        tot_i = new_lens_list[i]
        seg_clean = feats[i, :ti, :]
        x_clean[i, lp : lp + ti, :] = seg_clean

        seg = seg_clean.clone()
        is_speech = int(target_lens_list[i]) > 0

        # 1. Room reverberation smear in log-mel power domain (50% prob, RT60 ~ 0.12-0.40s)
        if is_speech and ti >= 20 and random.random() < 0.50:
            decay_ln = random.uniform(-1.1, -0.35)
            wet_ln = random.uniform(-2.6, -0.9)
            rev = seg.clone()
            for lag in (1, 2, 4, 8):
                if lag < ti:
                    shifted = torch.full_like(seg, _FBANK_PAD_VAL)
                    shifted[lag:] = rev[:-lag] + (decay_ln * lag)
                    rev = torch.logaddexp(rev, shifted)
            seg = torch.logaddexp(seg, rev + wet_ln)

        # 2. Random mic gain shift (-15 dB to +11 dB)
        if is_speech and ti >= 8 and random.random() < 0.75:
            seg = (seg + random.uniform(-3.5, 2.5)).clamp(min=_FBANK_PAD_VAL)

        # 3. Random microphone EQ coloration tilt
        if is_speech and ti >= 8 and random.random() < 0.55:
            eq = random.uniform(-1.5, 1.5) * freq_axis + random.uniform(-0.6, 0.6) * (freq_axis * freq_axis - 0.33)
            seg = (seg + eq.unsqueeze(0)).clamp(min=_FBANK_PAD_VAL)

        # Lead/trail ambient room floor on student input
        if (lp > 0 or tp > 0) and random.random() < 0.70:
            room_prof = random.uniform(-12.5, -6.5) + random.uniform(-2.0, 0.5) * freq_axis
            if lp > 0:
                x_aug[i, :lp, :] = (room_prof.unsqueeze(0) + 0.6 * torch.randn((lp, f), dtype=feats.dtype, device=device)).clamp(min=_FBANK_PAD_VAL)
            if tp > 0:
                x_aug[i, lp + ti : tot_i, :] = (room_prof.unsqueeze(0) + 0.6 * torch.randn((tp, f), dtype=feats.dtype, device=device)).clamp(min=_FBANK_PAD_VAL)
        x_aug[i, lp : lp + ti, :] = seg

        # 4. Power-domain additive colored background noise (SNR 5-28 dB) — pure GPU, zero `.item()`!
        if is_speech and tot_i >= 16 and random.random() < 0.65:
            sig_level = seg.mean()
            noise_base = (sig_level - random.uniform(1.2, 6.5)).clamp(min=_FBANK_PAD_VAL)
            noise_mel = (
                noise_base
                + random.uniform(-2.2, 1.0) * freq_axis.unsqueeze(0)
                + 0.7 * torch.randn((tot_i, f), dtype=feats.dtype, device=device)
            ).clamp(min=_FBANK_PAD_VAL)
            x_aug[i, :tot_i, :] = torch.logaddexp(x_aug[i, :tot_i, :], noise_mel)

        # 5. Kaldi-safe SpecAugment (mean-filled via 0-d GPU tensor, NEVER 0.0 and zero `.item()`!)
        if tot_i >= 8:
            fill_val = x_aug[i, :tot_i, :].mean()
            for _ in range(freq_masks):
                fw = random.randint(0, min(14, f // 4))
                if fw > 0:
                    f0 = random.randint(0, max(0, f - fw))
                    x_aug[i, :tot_i, f0 : f0 + fw] = fill_val
            for _ in range(time_masks):
                tw = random.randint(0, min(25, max(1, tot_i // 6)))
                if tw > 0:
                    t0 = random.randint(0, max(0, tot_i - tw))
                    x_aug[i, t0 : t0 + tw, :] = fill_val

    lens = torch.tensor(new_lens_list, dtype=torch.long, device=device)
    return x_clean, x_aug, lens


def collate_distill_batch(
    batch: Sequence[Utterance],
    tok: OfficialTinyAsrTokenizer,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[int], List[int]]:
    max_t = max(u.fbank.shape[0] for u in batch)
    feats = torch.full((len(batch), max_t, 80), _FBANK_PAD_VAL, dtype=torch.float32)
    feat_lens_list: List[int] = []
    tok_lists: List[List[int]] = []
    for i, u in enumerate(batch):
        t = int(u.fbank.shape[0])
        feats[i, :t] = torch.from_numpy(np.array(u.fbank, dtype=np.float32, copy=True))
        feat_lens_list.append(t)
        tok_lists.append([] if u.slice_name == "silence" else tok.encode(u.text))
    max_u = max((len(x) for x in tok_lists), default=0)
    targets = torch.zeros((len(batch), max(1, max_u)), dtype=torch.long)
    target_lens_list = [len(ids) for ids in tok_lists]
    for i, ids in enumerate(tok_lists):
        if ids:
            targets[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    feat_lens = torch.tensor(feat_lens_list, dtype=torch.long)
    target_lens = torch.tensor(target_lens_list, dtype=torch.long)
    if device.type == "cuda":
        feats = feats.pin_memory().to(device, non_blocking=True)
        feat_lens = feat_lens.pin_memory().to(device, non_blocking=True)
        targets = targets.pin_memory().to(device, non_blocking=True)
        target_lens = target_lens.pin_memory().to(device, non_blocking=True)
    else:
        feats = feats.to(device)
        feat_lens = feat_lens.to(device)
        targets = targets.to(device)
        target_lens = target_lens.to(device)
    return feats, feat_lens, targets, target_lens, feat_lens_list, target_lens_list


def save_tensa_tokenizer_artifacts(
    cache_dir: Path,
    train_pool: Sequence[Utterance],
    tok: OfficialTinyAsrTokenizer,
) -> None:
    """Persist exact Official 5,416 `tokens.json` and pre-encoded `train_tokens.json` inside
    `cache_dir` so pure-Rust `tinyasr-train` (`tensa 0.20.0`) reads bit-exact SPM targets."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok.save(cache_dir)
    encoded: List[List[int]] = [
        [] if u.slice_name == "silence" else tok.encode(u.text) for u in train_pool
    ]
    tmp = cache_dir / "train_tokens.json.tmp"
    tmp.write_text(json.dumps(encoded, separators=(",", ":")), encoding="utf-8")
    tmp.replace(cache_dir / "train_tokens.json")


@torch.no_grad()
def export_teacher_enc_cache(
    teacher: ZipformerV9aModel,
    train_pool: Sequence[Utterance],
    out_dir: Path,
    device: torch.device,
    batch_size: int = 64,
    tok: Optional[OfficialTinyAsrTokenizer] = None,
    fbank_cache_dir: Optional[Path] = None,
    pseudo_label_unpunct: bool = False,
) -> Path:
    """Precompute clean 67.2M Official Teacher encoder outputs (`[t_out, enc_dim]` float16) once
    for downstream pure-Rust `tensa 0.20.1` `EncKD` distillation.

    When `pseudo_label_unpunct=True` and `tok`/`fbank_cache_dir` are provided, also runs the
    frozen Official Teacher TDT decoder on unpunctuated utterances (`AIShell`, `LibriSpeech`,
    `ASCEND`) to upgrade `train_tokens.json` with Official Teacher punctuated targets!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_path = out_dir / "teacher_enc_index.json"
    bin_path = out_dir / "train_teacher_enc.f16"
    teacher.eval()
    teacher_amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8)
        else torch.float16
    )
    teacher_use_amp = device.type == "cuda"

    order = sorted(range(len(train_pool)), key=lambda i: train_pool[i].fbank.shape[0])
    entries: Dict[str, List[int]] = {}
    pseudo_tokens_by_idx: Dict[int, List[int]] = {}
    pseudo_upgraded = 0
    old_to_new: Dict[int, int] = (
        {orig_id: new_id for new_id, orig_id in enumerate(tok.keep_ids)}
        if tok is not None
        else {}
    )
    frame_offset = 0
    t0 = time.time()
    total = len(order)
    tmp_bin = out_dir / "train_teacher_enc.f16.tmp"

    with tmp_bin.open("wb") as fh:
        for start in range(0, total, batch_size):
            batch_idxs = order[start : start + batch_size]
            batch = [train_pool[i] for i in batch_idxs]
            max_t = max(int(u.fbank.shape[0]) for u in batch)
            feats = torch.full((len(batch), max_t, 80), _FBANK_PAD_VAL, dtype=torch.float32)
            lens_list: List[int] = []
            for bi, u in enumerate(batch):
                ti = int(u.fbank.shape[0])
                feats[bi, :ti] = torch.from_numpy(np.array(u.fbank, dtype=np.float32, copy=True))
                lens_list.append(ti)
            feats_d = feats.to(device, non_blocking=(device.type == "cuda"))
            lens_d = torch.tensor(lens_list, dtype=torch.long, device=device)

            with torch.amp.autocast(device.type, enabled=teacher_use_amp, dtype=teacher_amp_dtype):
                t_enc, t_enc_lens = teacher.forward_encoder(feats_d, lens_d, chunk_size=-1)
            t_enc_f16 = t_enc.to(dtype=torch.float16).cpu().numpy()
            t_lens_cpu = t_enc_lens.cpu().tolist()

            if pseudo_label_unpunct and tok is not None:
                need_pl = [
                    bi
                    for bi, u in enumerate(batch)
                    if u.slice_name != "silence"
                    and u.text
                    and not any(p in u.text for p in "，。？！,?!.")
                ]
                if need_pl:
                    sub_idx = torch.tensor(need_pl, dtype=torch.long, device=device)
                    decoded = teacher.greedy_decode_tdt(t_enc.index_select(0, sub_idx), t_enc_lens.index_select(0, sub_idx))
                    for bi, full_ids in zip(need_pl, decoded):
                        mapped = [old_to_new[tid] for tid in full_ids if tid in old_to_new and old_to_new[tid] > 0]
                        if mapped:
                            pseudo_tokens_by_idx[batch_idxs[bi]] = mapped
                            pseudo_upgraded += 1

            for bi, u in enumerate(batch):
                t_out = int(t_lens_cpu[bi])
                if t_out <= 0:
                    continue
                arr = np.ascontiguousarray(t_enc_f16[bi, :t_out, :], dtype=np.float16)
                fh.write(arr.tobytes())
                entries[u.utt_id] = [frame_offset, t_out]
                frame_offset += t_out

            done = min(total, start + batch_size)
            if done == total or (start // batch_size) % 25 == 0:
                elapsed = max(1e-3, time.time() - t0)
                rate = done / elapsed
                emit_colt_metric({
                    "phase": "teacher_cache",
                    "done": done,
                    "total": total,
                    "unit": "utts",
                    "rate": round(rate, 1),
                    "eta_secs": int((total - done) / max(1e-6, rate)),
                    "metrics": {"pseudo_upgraded": pseudo_upgraded},
                })

    tmp_bin.replace(bin_path)
    tmp_idx = out_dir / "teacher_enc_index.json.tmp"
    tmp_idx.write_text(
        json.dumps(
            {
                "enc_dim": int(teacher.cfg.enc_out_dim),
                "total_frames": frame_offset,
                "entries": entries,
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    tmp_idx.replace(idx_path)

    if pseudo_label_unpunct and tok is not None and fbank_cache_dir is not None and pseudo_tokens_by_idx:
        tok.save(fbank_cache_dir)
        encoded: List[List[int]] = []
        for idx, u in enumerate(train_pool):
            if u.slice_name == "silence":
                encoded.append([])
            elif idx in pseudo_tokens_by_idx:
                encoded.append(pseudo_tokens_by_idx[idx])
            else:
                encoded.append(tok.encode(u.text))
        tmp_tok = fbank_cache_dir / "train_tokens.json.tmp"
        tmp_tok.write_text(json.dumps(encoded, separators=(",", ":")), encoding="utf-8")
        tmp_tok.replace(fbank_cache_dir / "train_tokens.json")
        print(f"[teacher-cache] Upgraded {pseudo_upgraded}/{len(train_pool)} unpunctuated targets with Official 67M Teacher pseudo-labels", flush=True)

    print(
        f"[teacher-cache] Exported {len(entries)} utts ({frame_offset} frames, dim={teacher.cfg.enc_out_dim}) "
        f"to {out_dir} in {time.time() - t0:.1f}s",
        flush=True,
    )
    return idx_path


# ---------------------------------------------------------------------------
# Denoising Teacher-Student Distillation Step & Stage Runner
# ---------------------------------------------------------------------------

StudentModel = Union[ZipformerV9aModel, ZapformerAsrModel]


def _student_forward_dec(model: StudentModel, y_in: torch.Tensor) -> torch.Tensor:
    if isinstance(model, ZipformerV9aModel):
        return model.forward_decoder(y_in)
    return model.decoder(y_in, need_pad=True)


def run_distill_stage(
    phase: str,
    student: StudentModel,
    teacher: ZipformerV9aModel,
    teacher_keep_idx: torch.Tensor,
    train_pool: Sequence[Utterance],
    tok: OfficialTinyAsrTokenizer,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    device: torch.device,
    out_dir: Path,
    enc_kd_weight: float = 1.0,
    tok_kd_weight: float = 0.5,
    dur_kd_weight: float = 0.2,
    ctc_weight: float = 0.3,
    temperature: float = 2.0,
    prune_range: int = 12,
    ema_decay: float = 0.999,
    eval_pool: Optional[Sequence[Utterance]] = None,
    eval_every: int = 4000,
    save_every: int = 10000,
    log_every: int = 20,
    spec_aug: bool = True,
    force_cpu_bf16_amp: bool = False,
) -> bool:
    use_amp, amp_dtype, use_scaler = select_amp_config(device)
    if force_cpu_bf16_amp and device.type == "cpu":
        use_amp, amp_dtype, use_scaler = True, torch.bfloat16, False
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    # Run frozen teacher in fp16 on Turing T4 (saves 2x VRAM & 2x speed, zero grad overflow!) or bf16 on Ampere+
    if force_cpu_bf16_amp and device.type == "cpu":
        teacher_use_amp, teacher_amp_dtype = True, torch.bfloat16
    else:
        teacher_amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16
        teacher_use_amp = device.type == "cuda"

    enc_adapter = nn.Linear(student.cfg.enc_out_dim, teacher.cfg.enc_out_dim, bias=False).to(device)
    trainable = [p for p in student.parameters() if p.requires_grad] + list(enc_adapter.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    warmup = max(1, min(steps // 10, 1200))

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)
    ema_shadow = [p.detach().clone() for p in student.parameters() if p.requires_grad] if ema_decay > 0.0 else None

    sorted_pool = sorted(train_pool, key=lambda u: u.fbank.shape[0])
    n_pool = len(sorted_pool)
    bucket_window = max(batch_size * 4, min(n_pool, batch_size * 16))

    mini_eval: List[Utterance] = []
    if eval_pool and eval_every > 0:
        by_sl: Dict[str, List[Utterance]] = {}
        for u in eval_pool:
            by_sl.setdefault(u.slice_name, []).append(u)
        for sl, cap in [("zh", 20), ("en", 20), ("code_switch", 10), ("silence", 10)]:
            mini_eval.extend(by_sl.get(sl, [])[:cap])

    student.train()
    t0 = time.time()
    rng = random.Random(42 + abs(hash(phase)) % 1000)
    consecutive_nonfinite = 0
    keep_idx_dev = teacher_keep_idx.to(device)
    # Map pruned student token IDs -> Official Teacher 7,200 token IDs for teacher decoder input
    # (exact 1-to-1 inverse of keep_idx!)
    for step in range(1, steps + 1):
        if should_preempt():
            ckpt_dir = Path(os.environ.get("COLT_CHECKPOINT_DIR", str(out_dir / "preempt_ckpt")))
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            sd = export_zipformer_clean_sd(student)[0] if isinstance(student, ZipformerV9aModel) else export_clean_state_dict(student)[0]
            save_safetensors(sd, str(ckpt_dir / f"{phase}_step{step}.safetensors"))
            emit_colt_metric({"phase": phase, "step": step, "total_steps": steps, "message": "preempted_saved", "resumable_ready": True})
            return False

        if n_pool <= batch_size:
            batch = [sorted_pool[rng.randrange(n_pool)] for _ in range(batch_size)]
        else:
            lo = rng.randrange(0, max(1, n_pool - bucket_window + 1))
            hi = min(n_pool, lo + bucket_window)
            batch = [sorted_pool[rng.randrange(lo, hi)] for _ in range(batch_size)]

        feats, feat_lens, targets, target_lens, feat_lens_list, target_lens_list = collate_distill_batch(batch, tok, device)
        if spec_aug:
            feats_clean, feats_aug, feat_lens_in = apply_paired_real_mic_augment(feats, feat_lens_list, target_lens_list)
        else:
            feats_clean, feats_aug, feat_lens_in = feats, feats, feat_lens

        b = feats_aug.shape[0]
        u_max = targets.shape[1]
        bos = torch.zeros((b, 1), dtype=torch.long, device=device)
        y_in_s = torch.cat([bos, targets], dim=1)  # (B, U+1) in student [0..5415] space
        # Map student token IDs -> Official Teacher [0..7199] IDs safely with clamp
        y_in_t = keep_idx_dev[y_in_s.clamp(min=0, max=keep_idx_dev.numel() - 1)]

        # 1. Frozen Official Teacher forward on CLEAN audio (zero grad)
        with torch.no_grad():
            with torch.amp.autocast(device.type, enabled=teacher_use_amp, dtype=teacher_amp_dtype):
                t_enc, t_enc_lens = teacher.forward_encoder(feats_clean, feat_lens_in, chunk_size=-1)
                t_dec = teacher.forward_decoder(y_in_t)
                t_ep = teacher.joiner.encoder_proj(t_enc)
                t_dp = teacher.joiner.decoder_proj(t_dec)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
            # 2. Student forward on REAL-MIC AUGMENTED audio (mixed streaming chunk + full utterance)
            s_chunk = rng.choice((-1, 32, 64, -1))
            if isinstance(student, ZipformerV9aModel):
                s_enc, s_enc_lens = student.forward_encoder(
                    feats_aug, feat_lens_in, chunk_size=s_chunk, left_context_frames=(128 if s_chunk > 0 else -1)
                )
            else:
                s_enc, s_enc_lens = student.forward_encoder(feats_aug, feat_lens_in)
            t_max = s_enc.shape[1]
            t_min = min(t_max, t_enc.shape[1])

            # Auxiliary CTC head (also guides pruning window!)
            s_ctc: Optional[torch.Tensor] = None
            loss_ctc = torch.tensor(0.0, device=device)
            if student.ctc_head is not None and ctc_weight > 0.0:
                with torch.amp.autocast(device.type, enabled=False):
                    s_ctc = student.ctc_head(s_enc.float())
                    loss_ctc = compute_ctc_loss(s_ctc, s_enc_lens, targets, target_lens, blank_id=0)

            s_dec = _student_forward_dec(student, y_in_s)
            s_ep = student.joiner.encoder_proj(s_enc)
            s_dp = student.joiner.decoder_proj(s_dec)

            s_eff = min(prune_range, u_max + 1)
            offsets = compute_ctc_guided_offsets(s_ctc, s_enc_lens, target_lens, t_max, u_max, s_eff, blank_id=0)
            u_idx = offsets.unsqueeze(-1) + torch.arange(s_eff, device=device).view(1, 1, s_eff)
            u_idx_c = u_idx.clamp(min=0, max=u_max)
            j_s = s_dp.shape[-1]
            s_dp_pr = s_dp.gather(1, u_idx_c.view(b, -1, 1).expand(b, t_max * s_eff, j_s)).view(b, t_max, s_eff, j_s)
            s_tok, s_dur = student.joiner.forward_tdt(s_ep.unsqueeze(2), s_dp_pr, project_input=False)

            # Ground-truth TDT loss
            loss_tdt = tdt_loss(
                s_tok, s_dur, targets, s_enc_lens, target_lens,
                durations=student.cfg.tdt_durations, blank_id=0, fastemit_lambda=0.001, offsets=offsets,
            )

            # 3. Denoising Encoder Hidden KD (MSE + Cosine against clean Teacher representations!)
            with torch.amp.autocast(device.type, enabled=False):
                se_proj = enc_adapter(s_enc[:, :t_min].float())
                te_ref = t_enc[:, :t_min].detach().float()
                t_ar = torch.arange(t_min, device=device).unsqueeze(0)
                mask_t = (t_ar < s_enc_lens.clamp(max=t_min).unsqueeze(1)).float()  # (B, t_min)
                denom_t = mask_t.sum().clamp(min=1.0)
                mse_h = ((se_proj - te_ref).pow(2).mean(dim=-1) * mask_t).sum() / denom_t
                cos_h = ((1.0 - F.cosine_similarity(se_proj, te_ref, dim=-1, eps=1e-6)) * mask_t).sum() / denom_t
                loss_enc_kd = mse_h + cos_h

                # 4. Exact Same-Vocab Joiner Token & Duration Soft-Logit KL Distillation!
                with torch.no_grad():
                    with torch.amp.autocast(device.type, enabled=teacher_use_amp, dtype=teacher_amp_dtype):
                        j_t = t_dp.shape[-1]
                        u_idx_t = u_idx_c[:, :t_min, :]
                        t_dp_pr = t_dp.gather(1, u_idx_t.reshape(b, -1, 1).expand(b, t_min * s_eff, j_t)).view(b, t_min, s_eff, j_t)
                        t_h = torch.tanh(t_ep[:, :t_min].unsqueeze(2) + t_dp_pr)
                        t_tok_all = teacher.joiner.output_linear(t_h)  # (B, t_min, S, 7200)
                        t_tok = t_tok_all.index_select(-1, keep_idx_dev).float()  # (B, t_min, S, 5416)
                        t_dur = teacher.joiner.duration_linear(t_h).float()  # (B, t_min, S, 5)
                    t_tok_p = F.softmax(t_tok / temperature, dim=-1)
                    t_dur_p = F.softmax(t_dur / temperature, dim=-1)

                valid_ts = (
                    (t_ar.unsqueeze(-1) < s_enc_lens.clamp(max=t_min).view(b, 1, 1))
                    & (u_idx[:, :t_min, :] <= target_lens.view(b, 1, 1))
                ).float()
                denom_ts = valid_ts.sum().clamp(min=1.0)
                s_tok_lp = F.log_softmax(s_tok[:, :t_min].float() / temperature, dim=-1)
                s_dur_lp = F.log_softmax(s_dur[:, :t_min].float() / temperature, dim=-1)
                kl_tok = (F.kl_div(s_tok_lp, t_tok_p, reduction="none").sum(dim=-1) * valid_ts).sum() / denom_ts
                kl_dur = (F.kl_div(s_dur_lp, t_dur_p, reduction="none").sum(dim=-1) * valid_ts).sum() / denom_ts
                t2 = temperature * temperature
                loss_tok_kd = t2 * kl_tok
                loss_dur_kd = t2 * kl_dur

            loss = (
                loss_tdt
                + ctc_weight * loss_ctc
                + enc_kd_weight * loss_enc_kd
                + tok_kd_weight * loss_tok_kd
                + dur_kd_weight * loss_dur_kd
            )

        if not torch.isfinite(loss):
            consecutive_nonfinite += 1
            print(f"[WARN] Non-finite loss at {phase} step {step}: {loss.item()} (consec={consecutive_nonfinite})", flush=True)
            optimizer.zero_grad(set_to_none=True)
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
                for s_p, p in zip(ema_shadow, (p for p in student.parameters() if p.requires_grad)):
                    s_p.mul_(d_eff).add_(p.detach(), alpha=1.0 - d_eff)

        if step == 1 or step % log_every == 0 or step == steps:
            elapsed = max(1e-3, time.time() - t0)
            eta = int((steps - step) / max(1e-6, step / elapsed))
            emit_colt_metric({
                "phase": phase,
                "step": step,
                "total_steps": steps,
                "loss": round(float(loss.detach().item()), 4),
                "lr": round(float(scheduler.get_last_lr()[0]), 6),
                "eta_secs": eta,
                "metrics": {
                    "tdt": round(float(loss_tdt.detach().item()), 4),
                    "ctc": round(float(loss_ctc.detach().item()), 4),
                    "enc_kd": round(float(loss_enc_kd.detach().item()), 4),
                    "tok_kd": round(float(loss_tok_kd.detach().item()), 4),
                    "dur_kd": round(float(loss_dur_kd.detach().item()), 4),
                },
            })

        if mini_eval and eval_every > 0 and step % eval_every == 0 and step < steps:
            student.eval()
            zh_e = zh_l = en_e = en_l = cs_e = cs_l = sil_h = sil_n = 0
            with torch.no_grad():
                for u in mini_eval:
                    fx = torch.from_numpy(np.array(u.fbank, dtype=np.float32, copy=True)).unsqueeze(0).to(device)
                    fl = torch.tensor([u.fbank.shape[0]], dtype=torch.long, device=device)
                    eo, el = student.forward_encoder(fx, fl)
                    hyp = tok.decode(student.greedy_decode_tdt(eo, el)[0])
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
                    else:
                        r = _tokenize_eval_units(u.text, "cs", strip_punct=True)
                        h = _tokenize_eval_units(hyp, "cs", strip_punct=True)
                        cs_e += compute_edit_distance(r, h)
                        cs_l += max(1, len(r))
            student.train()
            emit_colt_metric({
                "phase": f"{phase}_eval",
                "step": step,
                "total_steps": steps,
                "metrics": {
                    "cer_zh": round(zh_e / max(1, zh_l), 4),
                    "wer_en": round(en_e / max(1, en_l), 4),
                    "cs_mer": round(cs_e / max(1, cs_l), 4),
                    "sil_halluc_pct": round(100.0 * sil_h / max(1, sil_n), 1),
                },
            })

        if save_every > 0 and step % save_every == 0 and step < steps:
            out_dir.mkdir(parents=True, exist_ok=True)
            sd = export_zipformer_clean_sd(student)[0] if isinstance(student, ZipformerV9aModel) else export_clean_state_dict(student)[0]
            save_safetensors(sd, str(out_dir / f"{phase}_step{step}.safetensors"))

    if ema_shadow is not None:
        with torch.no_grad():
            for s_p, p in zip(ema_shadow, (p for p in student.parameters() if p.requires_grad)):
                p.copy_(s_p)
        del ema_shadow
    del enc_adapter
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return True


# ---------------------------------------------------------------------------
# Unblinded Multi-Axis Eval + Immediate HF Persistence (Gate 4.1 & 4.3)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_student(
    student: StudentModel,
    eval_pool: Sequence[Utterance],
    tok: OfficialTinyAsrTokenizer,
    device: torch.device,
    tzf_gz_mib: float,
) -> Dict[str, float]:
    student.eval()
    zh_e = zh_l = en_e = en_l = cs_e = cs_l = 0
    punct_ref = punct_hit = space_leaks = speech_total = sil_h = sil_n = 0
    for u in eval_pool:
        fx = torch.from_numpy(np.array(u.fbank, dtype=np.float32, copy=True)).unsqueeze(0).to(device)
        fl = torch.tensor([u.fbank.shape[0]], dtype=torch.long, device=device)
        eo, el = student.forward_encoder(fx, fl)
        hyp = tok.decode(student.greedy_decode_tdt(eo, el)[0])
        if u.slice_name == "silence":
            sil_n += 1
            if hyp.strip():
                sil_h += 1
            continue
        speech_total += 1
        if has_cjk_space_leak(hyp):
            space_leaks += 1
        if has_punctuation(u.text):
            punct_ref += 1
            if has_punctuation(hyp):
                punct_hit += 1
        if u.slice_name == "zh":
            r = _tokenize_eval_units(u.text, "char", strip_punct=True)
            h = _tokenize_eval_units(hyp, "char", strip_punct=True)
            zh_e += compute_edit_distance(r, h)
            zh_l += max(1, len(r))
        elif u.slice_name == "en":
            r = _tokenize_eval_units(u.text, "word", strip_punct=True)
            h = _tokenize_eval_units(hyp, "word", strip_punct=True)
            en_e += compute_edit_distance(r, h)
            en_l += max(1, len(r))
        else:
            r = _tokenize_eval_units(u.text, "cs", strip_punct=True)
            h = _tokenize_eval_units(hyp, "cs", strip_punct=True)
            cs_e += compute_edit_distance(r, h)
            cs_l += max(1, len(r))
    return {
        "cer_zh": round(zh_e / max(1, zh_l), 4),
        "wer_en": round(en_e / max(1, en_l), 4),
        "cs_mer": round(cs_e / max(1, cs_l), 4),
        "punct_pct": round(100.0 * punct_hit / max(1, punct_ref), 2),
        "space_leak_pct": round(100.0 * space_leaks / max(1, speech_total), 2),
        "silence_hallucination_pct": round(100.0 * sil_h / max(1, sil_n), 2),
        "tzf_gz_mib": round(tzf_gz_mib, 3),
    }


def save_and_push_student(
    student: StudentModel,
    tag: str,
    tok: OfficialTinyAsrTokenizer,
    out_dir: Path,
    scheme: str,
    hf_repo: str,
) -> Tuple[Path, Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save(out_dir / "tokenizer")
    tzf_path = out_dir / f"{tag}.tzf"
    st_path = out_dir / f"{tag}.safetensors"
    if isinstance(student, ZipformerV9aModel):
        sd, cbs = export_zipformer_clean_sd(student)
        save_safetensors(sd, str(st_path))
        rep = export_zipformer_to_tzf8(sd, student.cfg, tok.pieces, tzf_path, scheme=scheme, vq_codebooks=cbs, write_gzip=True)
    else:
        sd, cbs = export_clean_state_dict(student, include_vq_codebooks=True)
        save_safetensors(sd, str(st_path))
        rep = export_model_to_tzf(sd, student.cfg, tok.pieces, tzf_path, fmt="TZF8", scheme="micro_rvq3b" if scheme == "rvq3b" else "micro_vq2b", vq_codebooks=cbs, write_gzip=True)
        rep = {"raw_mib": round(tzf_path.stat().st_size / (1024 * 1024), 3), "gz_mib": round(Path(str(tzf_path) + ".gz").stat().st_size / (1024 * 1024), 3), "scheme": scheme}

    if hf_repo:
        from huggingface_hub import HfApi  # type: ignore

        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        api.create_repo(repo_id=hf_repo, repo_type="model", exist_ok=True, private=True)
        api.upload_folder(folder_path=str(out_dir), repo_id=hf_repo, path_in_repo=out_dir.name, repo_type="model")
        print(f"[Gate 4.1] Pushed {out_dir} -> hf://{hf_repo}/{out_dir.name}", flush=True)
    return tzf_path, rep


# ---------------------------------------------------------------------------
# Gate 3: Mandatory Local CPU `--smoke-test` (< 10s)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    t0 = time.time()
    print("[smoke-test] Running distill_from_tinyasr.py Gate 0-3 local verification...", flush=True)
    device = torch.device("cpu")
    fbank = KaldiFbank()

    # Tiny synthetic vocab & Official-like teacher (vocab=128) -> pruned student (vocab=96)
    all_chars = list("今天天气非常好我们一起去公园散步吧明天上午九点开会。，！?Hello world this is a test MacBook")
    pieces_t = ["<blk>", "<sos/eos>", "<unk>", "▁"] + [c for i, c in enumerate(dict.fromkeys(all_chars))]
    while len(pieces_t) < 128:
        pieces_t.append(f"<tok{len(pieces_t)}>")
    keep_ids = list(range(96))
    tok = OfficialTinyAsrTokenizer([pieces_t[i] for i in keep_ids], keep_ids)

    rng = np.random.default_rng(7)
    def _mk(sl: str, txt: str, idx: int) -> Utterance:
        pcm = rng.standard_normal(12000).astype(np.float32) * (0.0 if sl == "silence" else 0.15)
        return Utterance(f"{sl}_{idx}", sl, txt, fbank(pcm).astype(np.float16))

    train_pool = [
        _mk("zh", "今天天气非常好。", 0),
        _mk("en", "Hello world test.", 1),
        _mk("code_switch", "我们用MacBook测试。", 2),
        _mk("silence", "", 3),
    ]
    eval_pool = [
        _mk("zh", "明天上午开会。", 0),
        _mk("en", "This is a test.", 1),
        _mk("code_switch", "去公园散步MacBook。", 2),
        _mk("silence", "", 3),
    ]
    validate_distill_hygiene(train_pool, eval_pool, tok)

    t_cfg = ZipformerV9aConfig(
        embed_channels=(4, 8, 16),
        encoder_dim=(32, 48),
        num_encoder_layers=(2, 2),
        downsampling_factor=(1, 2),
        feedforward_dim=(64, 96),
        num_heads=(2, 4),
        query_head_dim=(8, 8),
        value_head_dim=(8, 8),
        pos_head_dim=(4, 4),
        cnn_module_kernel=(7, 7),
        pos_dim=16,
        vocab_size=128,
        decoder_dim=32,
        joiner_dim=32,
        context_size=2,
        lstm_hidden=32,
        n_langs=2,
    )
    torch.manual_seed(1)
    teacher = ZipformerV9aModel(t_cfg).to(device)
    teacher.eval()
    teacher_sd = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
    keep_t = torch.tensor(keep_ids, dtype=torch.long)

    # Case 1: Structured-pruned Zipformer student (zip7m contract)
    s_zip_cfg = ZipformerV9aConfig(
        embed_channels=(4, 8, 12),
        encoder_dim=(24, 32),
        num_encoder_layers=(1, 1),
        downsampling_factor=(1, 2),
        feedforward_dim=(48, 64),
        num_heads=(2, 2),
        query_head_dim=(8, 8),
        value_head_dim=(8, 8),
        pos_head_dim=(4, 4),
        cnn_module_kernel=(7, 7),
        pos_dim=16,
        vocab_size=96,
        decoder_dim=24,
        joiner_dim=24,
        context_size=2,
        lstm_hidden=24,
        n_langs=1,
        use_ctc=True,
    )
    s_zip = ZipformerV9aModel(s_zip_cfg).to(device)
    prune_zipformer_from_teacher(teacher_sd, t_cfg, s_zip, keep_ids)

    # Case 2: Micro Zapformer student (micro4m contract)
    s_zap_cfg = ZapformerConfig(
        embed_channels=(8, 16, 32),
        encoder_dim=(32, 48),
        num_encoder_layers=(1, 1),
        downsampling_factor=(1, 2),
        num_heads=(2, 2),
        query_head_dim=(8, 8),
        value_head_dim=(8, 8),
        pos_head_dim=(4, 4),
        feedforward_multiple=(2, 2),
        cnn_module_kernel=(7, 0),
        vocab_size=96,
        decoder_dim=32,
        joiner_dim=32,
        context_size=6,
        dec_conv2_k=4,
        tied_output_embed=True,
        use_ctc=True,
    )
    s_zap = ZapformerAsrModel(s_zap_cfg).to(device)

    with tempfile.TemporaryDirectory() as td:
        # Verify ZipformerDecoder nn.LSTM vs manual _run_lstm_seq numerical parity
        dummy_emb = torch.randn(2, 7, t_cfg.decoder_dim)
        with torch.no_grad():
            h_manual = teacher.decoder._run_lstm_seq(dummy_emb)
            h_cudnn, _ = teacher.decoder.lstm(dummy_emb)
            assert float((h_manual - h_cudnn).abs().max()) < 1e-5, "LSTM parity mismatch!"

        # Verify Tensa token artifacts + offline Teacher encoder cache export
        tc_dir = Path(td) / "teacher_cache"
        save_tensa_tokenizer_artifacts(Path(td) / "fbank_cache", train_pool, tok)
        assert (Path(td) / "fbank_cache" / "tokens.json").is_file()
        assert (Path(td) / "fbank_cache" / "train_tokens.json").is_file()
        tc_idx = export_teacher_enc_cache(teacher, train_pool, tc_dir, device, batch_size=2)
        tc_meta = json.loads(tc_idx.read_text(encoding="utf-8"))
        assert tc_meta["enc_dim"] == t_cfg.enc_out_dim
        assert len(tc_meta["entries"]) == len(train_pool)

        for name, stu in [("zip7m", s_zip), ("micro4m", s_zap)]:
            cdir = Path(td) / name
            ok = run_distill_stage(
                phase=f"{name}:distill",
                student=stu,
                teacher=teacher,
                teacher_keep_idx=keep_t,
                train_pool=train_pool,
                tok=tok,
                steps=2,
                batch_size=2,
                lr=1e-3,
                weight_decay=0.01,
                grad_clip=2.0,
                device=device,
                out_dir=cdir,
                eval_pool=eval_pool,
                eval_every=0,
                save_every=0,
                log_every=1,
                force_cpu_bf16_amp=True,
            )
            assert ok
            assert all(p.grad is None for p in teacher.parameters()), "Frozen teacher got gradients!"
            assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in stu.encoder.parameters()), f"No encoder grad for {name}"
            if isinstance(stu, ZipformerV9aModel):
                attach_zipformer_qat(stu, "rvq3b")
            else:
                attach_qat(stu, "micro_rvq3b")
            ok_q = run_distill_stage(
                phase=f"{name}:qat",
                student=stu,
                teacher=teacher,
                teacher_keep_idx=keep_t,
                train_pool=train_pool,
                tok=tok,
                steps=1,
                batch_size=2,
                lr=3e-4,
                weight_decay=0.01,
                grad_clip=2.0,
                device=device,
                out_dir=cdir,
                eval_pool=eval_pool,
                eval_every=0,
                save_every=0,
                log_every=1,
                force_cpu_bf16_amp=True,
            )
            assert ok_q
            tzf_p, rep = save_and_push_student(stu, name, tok, cdir, "rvq3b", hf_repo="")
            assert tzf_p.is_file() and tzf_p.stat().st_size > 1000
            ev = evaluate_student(stu, eval_pool, tok, device, rep["gz_mib"])
            print(f"  [PASS] {name}: rep={rep} eval={ev}", flush=True)

    print(f"[smoke-test] distill_from_tinyasr.py PASSED in {time.time() - t0:.2f}s!", flush=True)


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def build_micro4m_config(vocab_size: int) -> ZapformerConfig:
    """~9.8M tied-head Zapformer v10 -> ~4.0-4.3 MiB at 3-bit 4D-RVQ."""
    return ZapformerConfig(
        input_dim=80,
        embed_channels=(16, 32, 64),
        encoder_dim=(128, 160, 224, 160),
        num_encoder_layers=(2, 2, 6, 2),
        downsampling_factor=(1, 2, 4, 2),
        output_downsampling_factor=2,
        num_heads=(4, 4, 4, 4),
        query_head_dim=(32, 32, 32, 32),
        value_head_dim=(32, 32, 32, 32),
        pos_head_dim=(4, 4, 4, 4),
        feedforward_multiple=(4, 4, 3, 4),
        cnn_module_kernel=(31, 31, 0, 31),
        num_freqs=64,
        causal=True,
        chunk_size=(16, 32, 64, -1),
        left_context_frames=(64, 128, 256, -1),
        export_chunk=16,
        export_left_context=128,
        vocab_size=vocab_size,
        shared_tokens=0,
        decoder_dim=192,
        joiner_dim=192,
        context_size=6,
        dec_conv2_k=4,
        num_durations=5,
        tdt_durations=(0, 1, 2, 3, 4),
        tied_output_embed=True,
        n_langs=1,
        lang_code="zh-Hans",
        lang_units="char",
        first_block_all=1,
        use_ctc=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Official TinyASR-ZH FP32 Teacher Denoising Distillation")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--student", choices=["zip7m", "micro4m"], default="zip7m")
    ap.add_argument("--out-dir", type=Path, default=Path("out/distill_v1_zip7m"))
    ap.add_argument("--fbank-cache", type=Path, default=Path("/tmp/fbank_distill_mmap"))
    ap.add_argument("--export-teacher-cache", type=Path, default=None, help="Optional dir to precompute Official Teacher enc_out float16 cache for tensa")
    ap.add_argument("--teacher-pseudo-labels", action="store_true", help="Upgrade unpunctuated training targets with Official 67M Teacher punctuated TDT pseudo-labels")
    ap.add_argument("--export-zip7m-init", type=Path, default=None, help="Optional path to export L2-pruned Official TinyASR warm-start .safetensors for pure-Rust tensa Zip7M")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--max-per-slice", type=int, default=30000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--distill-steps", type=int, default=30000)
    ap.add_argument("--qat-steps", type=int, default=10000)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--qat-lr", type=float, default=2.5e-4)
    ap.add_argument("--scheme", choices=["rvq3b", "vq2b", "int4g64"], default="rvq3b")
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--save-every", type=int, default=10000)
    ap.add_argument("--hf-repo", type=str, default="mlpupil/tinyasr-bilingual-ckpt")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Official TinyASR zh tokenizer & config
    tok, rc_full, teacher_st_path = OfficialTinyAsrTokenizer.from_official_hf()
    keep_t = torch.tensor(tok.keep_ids, dtype=torch.long)

    # 2. Build or load shared float16 memmap Fbank cache
    if (args.fbank_cache / "index.json").is_file():
        print(f"Loading shared float16 memmap Fbank cache from {args.fbank_cache}", flush=True)
        train_pool, eval_pool = load_fbank_memmap_cache(args.fbank_cache)
    else:
        train_pool, eval_pool = load_distill_corpora(max_per_slice=args.max_per_slice, seed=args.seed)
        save_fbank_memmap_cache(args.fbank_cache, train_pool, eval_pool)
        train_pool, eval_pool = load_fbank_memmap_cache(args.fbank_cache)

    validate_distill_hygiene(train_pool, eval_pool, tok)
    if not (args.fbank_cache / "train_tokens.json").is_file() or not (args.fbank_cache / "tokens.json").is_file():
        save_tensa_tokenizer_artifacts(args.fbank_cache, train_pool, tok)
    if args.prepare_only and args.export_teacher_cache is None:
        print(f"[prepare-only] Ready: train={len(train_pool)} eval={len(eval_pool)} vocab={tok.vocab_size}", flush=True)
        return

    # 3. Load frozen Official 67.2M FP32 TinyASR zh Teacher (strict=True!)
    t_cfg = ZipformerV9aConfig.from_tinyasr_runtime_config(rc_full["runtime_config"], vocab_size=7200, n_langs=16)
    teacher = ZipformerV9aModel(t_cfg)
    teacher_sd = load_safetensors(str(teacher_st_path))
    teacher.load_state_dict(teacher_sd, strict=True)
    teacher.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"Loaded frozen Official TinyASR zh FP32 Teacher ({teacher.count_shipped_params():,} params) on {device}", flush=True)

    if args.export_teacher_cache is not None and not (args.export_teacher_cache / "teacher_enc_index.json").is_file():
        export_teacher_enc_cache(
            teacher,
            train_pool,
            args.export_teacher_cache,
            device,
            batch_size=64,
            tok=tok,
            fbank_cache_dir=args.fbank_cache,
            pseudo_label_unpunct=args.teacher_pseudo_labels,
        )
    if args.export_zip7m_init is not None and not args.export_zip7m_init.is_file():
        s_cfg_init = ZipformerV9aConfig.tinyasr_zip_8m(vocab_size=tok.vocab_size, use_ctc=True)
        s_init = ZipformerV9aModel(s_cfg_init)
        prune_zipformer_from_teacher(teacher_sd, t_cfg, s_init, tok.keep_ids)
        init_sd, _ = export_zipformer_clean_sd(s_init)
        args.export_zip7m_init.parent.mkdir(parents=True, exist_ok=True)
        save_safetensors(init_sd, str(args.export_zip7m_init))
        print(f"[prepare] Exported L2-pruned TinyASR-Zip-7M warm-start checkpoint ({len(init_sd)} tensors) -> {args.export_zip7m_init}", flush=True)
        del s_init, init_sd
    if args.prepare_only:
        print(f"[prepare-only] Fbank + Teacher cache ready: train={len(train_pool)} eval={len(eval_pool)}", flush=True)
        return

    # 4. Build student (structured-pruned warm-start for zip7m, or tied micro4m Zapformer)
    if args.student == "zip7m":
        s_cfg = ZipformerV9aConfig.tinyasr_zip_8m(vocab_size=tok.vocab_size, use_ctc=True)
        student: StudentModel = ZipformerV9aModel(s_cfg, decoder_dropout=0.10)
        prune_zipformer_from_teacher(teacher_sd, t_cfg, student, tok.keep_ids)
        tag = "tinyasr_zip_7m"
    else:
        s_cfg_zap = build_micro4m_config(vocab_size=tok.vocab_size)
        student = ZapformerAsrModel(s_cfg_zap)
        tag = "tinyasr_micro_4m"
    del teacher_sd
    gc.collect()
    student.to(device)
    print(f"Initialized student {tag} ({student.count_shipped_params():,} shipped params) on {device}", flush=True)

    # 5. Stage 1: Denoising Official-Teacher Distillation
    ok = run_distill_stage(
        phase="stage1_distill",
        student=student,
        teacher=teacher,
        teacher_keep_idx=keep_t,
        train_pool=train_pool,
        tok=tok,
        steps=args.distill_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=0.01,
        grad_clip=2.0,
        device=device,
        out_dir=args.out_dir,
        eval_pool=eval_pool,
        eval_every=args.eval_every,
        save_every=args.save_every,
    )
    if not ok:
        sys.exit(75)

    # 6. Stage 2: 3-bit 4D-RVQ / 2-bit 4D-VQ STE QAT Distillation
    if args.qat_steps > 0:
        n_q = attach_zipformer_qat(student, args.scheme) if isinstance(student, ZipformerV9aModel) else attach_qat(student, "micro_rvq3b" if args.scheme == "rvq3b" else "micro_vq2b")
        print(f"Attached {args.scheme} STE QAT to {n_q} tensors", flush=True)
        ok_q = run_distill_stage(
            phase="stage2_qat",
            student=student,
            teacher=teacher,
            teacher_keep_idx=keep_t,
            train_pool=train_pool,
            tok=tok,
            steps=args.qat_steps,
            batch_size=args.batch_size,
            lr=args.qat_lr,
            weight_decay=0.005,
            grad_clip=2.0,
            device=device,
            out_dir=args.out_dir,
            eval_pool=eval_pool,
            eval_every=args.eval_every,
            save_every=args.save_every,
        )
        if not ok_q:
            sys.exit(75)

    # 7. Gate 4.1: Export TZF8 & Push immediately to HF BEFORE tail eval!
    tzf_path, rep = save_and_push_student(student, tag, tok, args.out_dir, args.scheme, hf_repo=args.hf_repo)

    # 8. Gate 4.3: Unblinded multi-axis eval
    ev = evaluate_student(student, eval_pool, tok, device, rep["gz_mib"])
    (args.out_dir / "eval_report.json").write_text(json.dumps({"export": rep, "eval": ev}, indent=2) + "\n", encoding="utf-8")
    emit_colt_metric({"phase": "done", "pct": 100, "metrics": ev})
    print(f"[Gate 4.3 Offline Pre-Check] {json.dumps(ev)}", flush=True)


if __name__ == "__main__":
    main()
