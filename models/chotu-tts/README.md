# Training & Voice Fine-Tuning Guide (`v13_s2_clean`)

This document explains how our bilingual Mandarin + English `Chotu-TTS v0.3` champion model (`v13_s2_clean`) was trained on **pure-Rust `tensa`** (Apple Silicon Metal & NVIDIA CUDA) and how you can reproduce the run or fine-tune a custom speaker while remaining **100% compatible with upstream `KingNish24/chotu-tts` v0.3**.

## Key Architectural Findings

1. **Zero-Byte `vocab.json` Diff**: All Mandarin IPA symbols (initials, finals, tone contours `→ ↗ ↓ ↘`, neutral tone) already exist inside upstream's 179-token vocabulary (`vocab.json`). No tokenizer or graph changes are required.
2. **Frozen Upstream Vocoder (`v13_s2_clean`) Wins on Clarity**:
   - The upstream 80 Hz DSP `ConvNeXt-FiLM` vocoder already has `95+` perceptual ceiling when fed clean acoustic features (`lf0`, `voicing`, `mcep[48]`, `bap[5]`, `latent[32]`, `energy`).
   - Fine-tuning the vocoder in Stage 3 without detaching `bap` allows Mel loss to inflate `bap[1]` (1–2 kHz aperiodicity) from `~0.35` to `> 0.74`, causing female electric buzz.
   - Deep Stage 2 predictor training (`--w-lf0 2.5 --w-energy 1.5 --w-bap 2.5 --w-env 2.0 --w-denv 1.5 --w-low-mcep 4.0 --w-mcep-delta 2.0 --w-latent-non-teacher 0.15`) paired with the **100% frozen upstream vocoder** eliminates electric buzz completely.
3. **Native `dur_head` Pause & Cadence Calibration**:
   - Freezing the entire predictor except `dur_head` (`3,137` params) and calibrating 800 cosine steps on punctuation tokens fixes rushed Mandarin comma/period pauses (`62 ms -> 238 ms` comma, `188 ms -> 350 ms` period) with zero English drift.

## Public Training Dataset

All synthetic public training data (6,582 clips, 14.71 hours, 10 speakers: 8 original English + `zf_wenjing` & `zm_zheyuan`) is published on Hugging Face:

- Dataset: [`mlpupil/chotu-v03-bilingual-lance`](https://huggingface.co/datasets/mlpupil/chotu-v03-bilingual-lance)
- Pretrained Checkpoints & Exports: [`mlpupil/chotu-v03-bilingual-ckpt`](https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt)

## Reproducing `v13_s2_clean` with `chotu-tts-train`

The standalone Rust GPU trainer lives in [`models/chotu-tts/train/`](./train/) (excluded from the zero-dependency root WASM workspace, reusing `tensa-audio-train` for differentiable Multi-Resolution STFT / Log-Mel losses and GPU acceleration):

1. Build the GPU trainer binary directly inside this repository:

   ```bash
   # Apple Silicon (Metal)
   cargo build --release --manifest-path models/chotu-tts/train/Cargo.toml

   # NVIDIA GPU (CUDA)
   cargo build --release --manifest-path models/chotu-tts/train/Cargo.toml --features cuda
   ```

2. Download the public Lance dataset and warm-start weights:

   ```bash
   hf download mlpupil/chotu-v03-bilingual-lance --repo-type dataset --local-dir ./chotu_v03_bilingual_lance
   ```

3. Run the end-to-end Stage 2 + native `dur_head` calibration + ONNX export orchestration script:

   ```bash
   CHOTU_REPO=/path/to/chotu-tts \
   CHOTU_BIN=./models/chotu-tts/train/target/release/chotu-tts-train \
   DATA_DIR=./chotu_v03_bilingual_lance \
   uv run --with torch --with lance --with soundfile --with numpy --with onnx --with onnxruntime \
     python3 models/chotu-tts/python/run_v13_recipe.py
   ```

4. Convert the resulting `.pt` checkpoint into the `909 KB` `.ctts` binary for our `64 KB` pure-Rust WASM engine:

   ```bash
   uv run --with torch --with numpy \
     python3 models/chotu-tts/python/export_ctts_bin.py \
       --ckpt ./v13_out/export_v13_s2_clean_10spk/chotu_v03_bilingual_v13_s2_clean.pt \
       --out ./chotu_v0_3_stream_i8.ctts
   ```
