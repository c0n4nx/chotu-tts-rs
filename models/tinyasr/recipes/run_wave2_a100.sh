#!/usr/bin/env bash
# TinyASR Wave 2 Production Training Runner (Colab A100/G4 BF16 + TF32).
#
# Trains on ~50k utterances (~85-100h clean bilingual zh-Hans + en + code-switch + silence):
#   1. TinyASR-Nano-8M (TZF7 INT4g64+INT8, ~8.4 MiB): 30k Base + 8k QAT (bs=48, ctc=0.5, EMA)
#   2. TinyASR-Micro-RVQ-4M (TZF8 3-bit 4D-RVQ + tied head, ~3.68 MiB):
#        10k Base + 20k Teacher KD from Nano-8M (gated on Nano CER < 0.50!) + 10k 3-bit QAT
#
# All telemetry emitted via CTTP v1 `@@colt-metric` on stdout (never overwrites $COLT_PROGRESS).

set -euo pipefail

export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CACHE_ROOT="${TINYASR_WAVE2_CACHE:-/content/.cache/tinyasr-wave2}"
OUT_ROOT="${TINYASR_WAVE2_OUT:-/content/out/tinyasr-wave2}"
HF_REPO="${TINYASR_HF_REPO:-mlpupil/tinyasr-bilingual-ckpt}"
MAX_PER_SLICE="${TINYASR_MAX_PER_SLICE:-20000}"
BATCH_SIZE="${TINYASR_BATCH_SIZE:-48}"
NANO_BASE_STEPS="${TINYASR_NANO_BASE_STEPS:-30000}"
NANO_QAT_STEPS="${TINYASR_NANO_QAT_STEPS:-8000}"
MICRO_BASE_STEPS="${TINYASR_MICRO_BASE_STEPS:-10000}"
MICRO_KD_STEPS="${TINYASR_MICRO_KD_STEPS:-20000}"
MICRO_QAT_STEPS="${TINYASR_MICRO_QAT_STEPS:-10000}"
CTC_WEIGHT="${TINYASR_CTC_WEIGHT:-0.5}"

mkdir -p "$CACHE_ROOT" "$OUT_ROOT"
FBANK_CACHE="$CACHE_ROOT/fbank_${MAX_PER_SLICE}_mmap"

emit_metric() {
  printf '@@colt-metric %s\n' "$1"
}

emit_metric '{"phase":"setup","message":"installing lightweight Python deps & verifying GPU","pct":2}'
python3 -m pip install -q safetensors soundfile sentencepiece huggingface_hub pyarrow

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

# Pre-compile OpenMP C99 Pruned TDT DP accelerator
python3 -c '
import sys; sys.path.insert(0, ".")
from zapformer_model import _get_tdt_c_lib
assert _get_tdt_c_lib() is not None, "C99 Pruned TDT DP failed to compile!"
print("C99 OpenMP Pruned TDT DP accelerator ready!", flush=True)
'

# 1. Build/reuse shared ~50k bilingual Fbank cache (8-thread parallel decode + Gate 0 audit)
if [ ! -f "$FBANK_CACHE/index.json" ]; then
  emit_metric '{"phase":"prepare","message":"downloading Parquet corpora & building 50k Fbank cache","pct":5}'
  python3 train_bilingual_asr.py \
    --recipe zapformer_nano_8m.json \
    --out-dir "$OUT_ROOT/prep" \
    --fbank-cache "$FBANK_CACHE" \
    --max-per-slice "$MAX_PER_SLICE" \
    --prepare-only \
    --seed 42
fi

# 2. Train TinyASR-Nano-8M (TZF7 INT4g64+INT8, ~8.4 MiB)
NANO_DIR="$OUT_ROOT/wave2_nano_8m"
emit_metric '{"phase":"nano_8m","message":"training TinyASR-Nano-8M (30k Base + 8k INT4 QAT, bs=48, BF16)","pct":15}'
python3 train_bilingual_asr.py \
  --recipe zapformer_nano_8m.json \
  --stage all \
  --fbank-cache "$FBANK_CACHE" \
  --out-dir "$NANO_DIR" \
  --max-per-slice "$MAX_PER_SLICE" \
  --batch-size-override "$BATCH_SIZE" \
  --base-steps "$NANO_BASE_STEPS" \
  --qat-steps "$NANO_QAT_STEPS" \
  --ctc-weight "$CTC_WEIGHT" \
  --eval-every 5000 \
  --save-every 10000 \
  --hf-repo "$HF_REPO" \
  --seed 42

# Gate 0.2 Teacher Sanity Check: only enable KD into Micro-RVQ-4M if Nano-8M converged cleanly!
USE_KD=$(python3 -c '
import json, pathlib
p = pathlib.Path("'"$NANO_DIR"'/eval_metrics.json")
if not p.is_file():
    print("0")
else:
    m = json.loads(p.read_text())
    cer = float(m.get("cer_zh_nopunct", 1.0))
    wer = float(m.get("wer_en", 1.0))
    print("1" if (cer < 0.50 and wer < 0.50) else "0")
')

# 3. Train TinyASR-Micro-RVQ-4M (TZF8 3-bit 4D-RVQ + tied head, ~3.68 MiB)
MICRO_DIR="$OUT_ROOT/wave2_micro_rvq_4m"
if [ "$USE_KD" = "1" ] && [ -f "$NANO_DIR/stage1_base_final.safetensors" ]; then
  emit_metric '{"phase":"micro_rvq_4m","message":"training TinyASR-Micro-RVQ-4M with Nano-8M Teacher KD + 3-bit RVQ QAT","pct":60}'
  python3 train_bilingual_asr.py \
    --recipe zapformer_micro_rvq_4m.json \
    --stage all \
    --fbank-cache "$FBANK_CACHE" \
    --out-dir "$MICRO_DIR" \
    --max-per-slice "$MAX_PER_SLICE" \
    --batch-size-override "$BATCH_SIZE" \
    --base-steps "$MICRO_BASE_STEPS" \
    --kd-steps "$MICRO_KD_STEPS" \
    --qat-steps "$MICRO_QAT_STEPS" \
    --ctc-weight "$CTC_WEIGHT" \
    --teacher-recipe zapformer_nano_8m.json \
    --teacher-ckpt "$NANO_DIR/stage1_base_final.safetensors" \
    --eval-every 5000 \
    --save-every 10000 \
    --hf-repo "$HF_REPO" \
    --seed 42
else
  emit_metric '{"phase":"micro_rvq_4m","message":"training TinyASR-Micro-RVQ-4M standalone (30k Base + 10k 3-bit RVQ QAT)","pct":60}'
  python3 train_bilingual_asr.py \
    --recipe zapformer_micro_rvq_4m.json \
    --stage all \
    --fbank-cache "$FBANK_CACHE" \
    --out-dir "$MICRO_DIR" \
    --max-per-slice "$MAX_PER_SLICE" \
    --batch-size-override "$BATCH_SIZE" \
    --base-steps "$((MICRO_BASE_STEPS + MICRO_KD_STEPS))" \
    --qat-steps "$MICRO_QAT_STEPS" \
    --ctc-weight "$CTC_WEIGHT" \
    --eval-every 5000 \
    --save-every 10000 \
    --hf-repo "$HF_REPO" \
    --seed 42
fi

emit_metric '{"phase":"done","message":"Wave 2 TinyASR-Nano-8M & TinyASR-Micro-RVQ-4M finished and pushed to HF","pct":100}'
