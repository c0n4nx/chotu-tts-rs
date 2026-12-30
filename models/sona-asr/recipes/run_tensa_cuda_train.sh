#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1
export PATH="/root/.cargo/bin:/root/.local/bin:$HOME/.cargo/bin:$PATH"
export CARGO_INCREMENTAL=0

MODE="${1:-train}"
WORK_ROOT="${SONA_WORK_ROOT:-/content/.cache/sona-asr-work}"
SRC_DIR="$WORK_ROOT/src"
DATA_DIR="${SONA_DATA_DIR:-/content/.cache/sona-asr-data}"
OUT_DIR="${SONA_OUT_DIR:-/content/out/sona-asr-tensa}"
HF_REPO="${SONA_HF_REPO:-mlpupil/sona-asr-bilingual-ckpt}"
MAX_PER_SLICE="${SONA_MAX_PER_SLICE:-3000}"
NANO_BASE_STEPS="${SONA_NANO_BASE_STEPS:-4000}"
NANO_QAT_STEPS="${SONA_NANO_QAT_STEPS:-1200}"
MICRO_BASE_STEPS="${SONA_MICRO_BASE_STEPS:-4000}"
MICRO_QAT_STEPS="${SONA_MICRO_QAT_STEPS:-1500}"
BATCH_SIZE="${SONA_BATCH_SIZE:-16}"

emit_metric() {
  printf '@@colt-metric %s\n' "$1"
}

mkdir -p "$WORK_ROOT" "$SRC_DIR" "$DATA_DIR" "$OUT_DIR"

# Locate uploaded tarball in current working directory (staged by colt queue)
TARBALL=""
for cand in "./sona-asr-src.tar.gz" "./models/sona-asr/recipes/sona-asr-src.tar.gz" "$WORK_ROOT/sona-asr-src.tar.gz"; do
  if [ -f "$cand" ]; then
    TARBALL="$cand"
    break
  fi
done
if [ -n "$TARBALL" ]; then
  cp -f "$TARBALL" "$WORK_ROOT/sona-asr-src.tar.gz"
  tar -xzf "$WORK_ROOT/sona-asr-src.tar.gz" -C "$SRC_DIR"
fi

if [ "$MODE" = "prepare" ]; then
  emit_metric '{"phase":"prepare","message":"checking python deps & rust toolchain","pct":5}'
  python3 -c "import pyarrow, soundfile, sentencepiece, huggingface_hub, safetensors" 2>/dev/null || \
    python3 -m pip install -q safetensors pyarrow soundfile sentencepiece huggingface_hub
  python3 -c "import torch" 2>/dev/null || python3 -m pip install -q torch

  if ! command -v cargo >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
    export PATH="/root/.cargo/bin:$HOME/.cargo/bin:$PATH"
  fi
  # tensa 0.18.0 requires Rust >= 1.100 (edition 2024)
  if command -v rustup >/dev/null 2>&1; then
    CUR_VER="$(rustc --version 2>/dev/null || true)"
    echo "Current rustc: $CUR_VER"
    if ! rustc --version | grep -qE '1\.(10[0-9]|1[1-9][0-9])'; then
      rustup toolchain install stable --profile minimal
      rustup default stable
    fi
  fi
  rustc --version
  cargo --version

  # 1. Build pure-Rust tensa 0.18.0 CUDA trainer on CPU slot (zero GPU bubble)
  emit_metric '{"phase":"prepare","message":"compiling sona-asr-train --features cuda (tensa 0.18.0)","pct":25}'
  CARGO_TARGET_DIR="$WORK_ROOT/target" \
    cargo build --release --manifest-path "$SRC_DIR/models/sona-asr/train/Cargo.toml" --features cuda

  # 2. Download & Gate-0 audit Parquet bilingual datasets + build 4096 & 3584 tokenizers
  if [ ! -f "$DATA_DIR/train.jsonl" ] || [ ! -f "$DATA_DIR/tokenizer_4096/tokens.json" ]; then
    emit_metric '{"phase":"prepare","message":"preparing Gate-0 bilingual Parquet dataset & 4096 tokenizer","pct":65}'
    python3 "$SRC_DIR/models/sona-asr/python/train_bilingual_asr.py" \
      --recipe "$SRC_DIR/models/sona-asr/recipes/zapformer_nano_8m.json" \
      --max-per-slice "$MAX_PER_SLICE" \
      --export-manifest-dir "$DATA_DIR" \
      --out-dir "$DATA_DIR/prep_4096" \
      --prepare-only
  fi

  if [ ! -f "$DATA_DIR/tokenizer_3584/tokens.json" ]; then
    emit_metric '{"phase":"prepare","message":"building 3584 tokenizer for Micro-VQ","pct":88}'
    python3 -c "
import json, sys
from pathlib import Path
sys.path.insert(0, '$SRC_DIR/models/sona-asr/python')
from build_zh_en_tokenizer import build_bilingual_vocab
rows = [json.loads(l) for l in Path('$DATA_DIR/train.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
zh = [r['text'] for r in rows if r.get('slice') in ('zh', 'code_switch') and r.get('text')]
en = [r['text'] for r in rows if r.get('slice') in ('en', 'code_switch') and r.get('text')]
tok, meta = build_bilingual_vocab(vocab_size=3584, en_bpe_size=920, zh_lines=zh, en_lines=en)
tok.save(Path('$DATA_DIR/tokenizer_3584'), metadata=meta)
print('Saved tokenizer_3584:', meta)
"
  fi

  emit_metric '{"phase":"prepare","message":"prepare complete (binary + bilingual manifest ready)","pct":100}'
  exit 0
fi

# === GPU TRAINING PHASE ===
BIN="$WORK_ROOT/target/release/sona-asr-train"
if [ ! -x "$BIN" ]; then
  emit_metric '{"phase":"compile","message":"building sona-asr-train --features cuda","pct":10}'
  CARGO_TARGET_DIR="$WORK_ROOT/target" \
    cargo build --release --manifest-path "$SRC_DIR/models/sona-asr/train/Cargo.toml" --features cuda
fi

if [ ! -f "$DATA_DIR/train.jsonl" ] || [ ! -f "$DATA_DIR/tokenizer_4096/tokens.json" ]; then
  bash "$0" prepare
fi

# 1. Live NVIDIA CUDA smoke-test (verifies tensa 0.18.0 seq_loss.cu + qat_ste.cu on real GPU!)
emit_metric '{"phase":"cuda_smoke","message":"running tensa 0.18.0 CUDA smoke-test","pct":5}'
"$BIN" smoke-test

# 2. Train Zapformer-Nano-8M (TZF7 INT4g64+INT8, 12.16M params, ~8.4 MiB)
emit_metric '{"phase":"nano_base","message":"training Zapformer-Nano-8M FP32 base on tensa CUDA","pct":15}'
"$BIN" train \
  --recipe "$SRC_DIR/models/sona-asr/recipes/zapformer_nano_8m.json" \
  --manifest "$DATA_DIR/train.jsonl" \
  --vocab "$DATA_DIR/tokenizer_4096/tokens.json" \
  --out-dir "$OUT_DIR/nano_8m_base" \
  --steps "$NANO_BASE_STEPS" \
  --batch-size "$BATCH_SIZE" \
  --qat none \
  --device cuda \
  --log-every 25 \
  --save-every 1000

emit_metric '{"phase":"nano_qat","message":"running Zapformer-Nano-8M INT4g64 QAT on tensa CUDA","pct":45}'
"$BIN" train \
  --recipe "$SRC_DIR/models/sona-asr/recipes/zapformer_nano_8m.json" \
  --manifest "$DATA_DIR/train.jsonl" \
  --vocab "$DATA_DIR/tokenizer_4096/tokens.json" \
  --init-weights "$OUT_DIR/nano_8m_base/final.safetensors" \
  --out-dir "$OUT_DIR/nano_8m_qat" \
  --steps "$NANO_QAT_STEPS" \
  --batch-size "$BATCH_SIZE" \
  --qat int4-group64 \
  --device cuda \
  --log-every 25 \
  --save-every 600

"$BIN" export \
  --recipe "$SRC_DIR/models/sona-asr/recipes/zapformer_nano_8m.json" \
  --weights "$OUT_DIR/nano_8m_qat/final.safetensors" \
  --vocab "$DATA_DIR/tokenizer_4096/tokens.json" \
  --out "$OUT_DIR/sona_asr_nano_8m.tzf" \
  --format tzf7 \
  --qat int4-group64
gzip -9 -k -f "$OUT_DIR/sona_asr_nano_8m.tzf"
ls -lh "$OUT_DIR/sona_asr_nano_8m.tzf" "$OUT_DIR/sona_asr_nano_8m.tzf.gz"

# 3. Train Zapformer-Micro-VQ-4M (TZF8 2-bit 4D-VQ + Weight Tying + C3=64, 10.37M params, ~3.5 MiB)
emit_metric '{"phase":"micro_base","message":"training Zapformer-Micro-VQ-4M FP32 base on tensa CUDA","pct":60}'
"$BIN" train \
  --recipe "$SRC_DIR/models/sona-asr/recipes/zapformer_micro_vq_4m.json" \
  --manifest "$DATA_DIR/train.jsonl" \
  --vocab "$DATA_DIR/tokenizer_3584/tokens.json" \
  --out-dir "$OUT_DIR/micro_vq_4m_base" \
  --steps "$MICRO_BASE_STEPS" \
  --batch-size "$BATCH_SIZE" \
  --qat none \
  --device cuda \
  --log-every 25 \
  --save-every 1000

emit_metric '{"phase":"micro_qat","message":"running Zapformer-Micro-VQ-4M 2-bit 4D-VQ QAT on tensa CUDA","pct":82}'
"$BIN" train \
  --recipe "$SRC_DIR/models/sona-asr/recipes/zapformer_micro_vq_4m.json" \
  --manifest "$DATA_DIR/train.jsonl" \
  --vocab "$DATA_DIR/tokenizer_3584/tokens.json" \
  --init-weights "$OUT_DIR/micro_vq_4m_base/final.safetensors" \
  --out-dir "$OUT_DIR/micro_vq_4m_qat" \
  --steps "$MICRO_QAT_STEPS" \
  --batch-size "$BATCH_SIZE" \
  --qat vq4d2-bit \
  --device cuda \
  --log-every 25 \
  --save-every 600

"$BIN" export \
  --recipe "$SRC_DIR/models/sona-asr/recipes/zapformer_micro_vq_4m.json" \
  --weights "$OUT_DIR/micro_vq_4m_qat/final.safetensors" \
  --vocab "$DATA_DIR/tokenizer_3584/tokens.json" \
  --out "$OUT_DIR/sona_asr_micro_vq_4m.tzf" \
  --format tzf8 \
  --qat vq4d2-bit
gzip -9 -k -f "$OUT_DIR/sona_asr_micro_vq_4m.tzf"
ls -lh "$OUT_DIR/sona_asr_micro_vq_4m.tzf" "$OUT_DIR/sona_asr_micro_vq_4m.tzf.gz"

# 4. Immediate off-VM persistence to HuggingFace Hub (Gate 4.1)
emit_metric '{"phase":"upload","message":"pushing checkpoints & TZF7/TZF8 bundles to HuggingFace","pct":95}'
cp -r "$DATA_DIR/tokenizer_4096" "$OUT_DIR/tokenizer_4096"
cp -r "$DATA_DIR/tokenizer_3584" "$OUT_DIR/tokenizer_3584"
python3 -c "
import os
from huggingface_hub import HfApi
repo = '$HF_REPO'
tok = os.environ.get('HF_TOKEN')
if repo and tok:
    api = HfApi(token=tok)
    api.create_repo(repo, repo_type='model', exist_ok=True)
    api.upload_folder(folder_path='$OUT_DIR', repo_id=repo, path_in_repo='tensa_v018_ablation', repo_type='model')
    print('Uploaded to https://huggingface.co/' + repo)
else:
    print('Skipping HF upload (missing HF_TOKEN or HF_REPO)')
"

emit_metric '{"phase":"done","message":"Nano-8M (TZF7) and Micro-VQ-4M (TZF8) tensa CUDA training complete","pct":100}'
