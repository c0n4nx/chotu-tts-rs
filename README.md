# tensa-zoo

[中文说明](./README.zh-CN.md) · [Live Site & Studio (GitHub Pages)](https://tyrchen.github.io/tensa-zoo/) · [Tensa Engine](https://github.com/tyrchen/tensa) · [Chotu-TTS Weights (HF)](https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt) · [Public Dataset (HF)](https://huggingface.co/datasets/mlpupil/chotu-v03-bilingual-lance)

**Pure-Rust, zero-Python hub for ultra-compact edge & browser AI models** — built on a shared `#![forbid(unsafe_code)]` WebAssembly SIMD128 runtime ([`crates/tensa-zoo-rt`](./crates/tensa-zoo-rt/)), per-model inference engines & [`tensa`](https://github.com/tyrchen/tensa) GPU trainers ([`models/`](./models/)), and a unified, pluggable, bilingual (`EN` / `zh-CN`) **[Tensa-Zoo Studio](./studio/)** that runs identically on localhost and GitHub Pages.

---

## Models in the Zoo

| Model | Task | Compact Weights | WASM Engine (`simd128`) | Browser Speed | Core / Trainer / SDK |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`chotu-tts`** | Bilingual (`zh-Hans + en`) streaming TTS | **`909 KB`** (`.ctts` INT8) | **`63.6 KB`** (`~27 KB` gz) | **`40–45× RT`** (`<10 ms` TTFA) | [`models/chotu-tts/`](./models/chotu-tts/) |
| **`tinyasr`** | Bilingual (`zh-Hans + en`) streaming ASR | **`25.0 MiB`** (RVQ 3-bit `.tzf.gz`) / **`18.5 MiB`** (Mixed 2/3-bit) | **`167–340 KB`** (`simd128` + `relaxed-simd`) | **`3.3–5.0× RT`** (Live Mic) | [`models/tinyasr/`](./models/tinyasr/) |

---

## Why `tensa-zoo`?

Generic `onnxruntime-web` forces a **`14.5 MB`** WASM runtime download before loading even a sub-1 MB model. `tensa-zoo` compiles dedicated `#![forbid(unsafe_code)]`, zero-dependency, zero-`libm` Rust engines on top of shared `tensa-zoo-rt` primitives:

| Metric | ONNX Runtime Web | `tensa-zoo` (`chotu-tts`) | `tensa-zoo` (`tinyasr`) |
| :--- | :---: | :---: | :---: |
| **WASM Engine Binary** | `14,501 KB` (`14.2 MB`) | **`63.6 KB`** (`228×` smaller) | **`167–340 KB`** (`simd128` + FMA) |
| **Model Weights** | `969 KB – 67+ MB` | **`909.5 KB`** (`.ctts`) / `3.33 MB` FP32 | **`18.5–25.0 MiB`** (`.tzf.gz` 4D-RVQ) |
| **Browser Latency / Speed** | Heavy cold start | **`< 10 ms` TTFA / `40–45× RT`** | **`3.3–5.0× RT`** (live streaming mic) |
| **Training Stack** | Python / PyTorch | **Pure Rust `tensa 0.21`** (Metal & CUDA) | **Pure Rust `tensa 0.21`** (Metal & CUDA) |
| **Safety & Dependencies** | C++ / Emscripten | **`#![forbid(unsafe_code)]`**, **0 runtime crates** | **`#![forbid(unsafe_code)]`**, **0 runtime crates** |

---

## Architecture & Repository Layout

```text
tensa-zoo/
├── Cargo.toml                       # Root Rust workspace: crates/* + models/*/core (excludes models/*/train)
├── Makefile                         # Unified entrypoints: make studio / studio-dev / check / check-train
├── crates/
│   └── tensa-zoo-rt/                # Shared #![forbid(unsafe_code)] Rust & WASM SIMD128 runtime foundation
│       └── src/{math,simd,binary,audio,wasm}.rs
├── models/
│   ├── chotu-tts/                   # Sub-1 MB bilingual streaming TTS
│   │   ├── core/                    # crate: chotu-tts-core (native + 64 KB wasm32+simd128)
│   │   ├── web/                     # npm:   chotu-tts-web (TypeScript SDK + Bun CLEX lexicon packer)
│   │   └── train/                   # crate: chotu-tts-train (standalone tensa 0.21 GPU workspace)
│   └── tinyasr/                     # Bilingual streaming Zipformer v9a & Zapformer v10 + TDT ASR
│       ├── core/                    # crate: tinyasr-core (native + wasm32+simd128 / relaxed-simd)
│       ├── web/                     # npm:   tinyasr-web (TypeScript SDK)
│       ├── train/                   # crate: tinyasr-train (standalone tensa 0.21 GPU trainer & TZF8 pruner)
│       └── recipes/                 # JSON model architecture configs
└── studio/                          # Unified bilingual Landing Page + Pluggable Tensa-Zoo Studio (Vite + React + Tailwind v4)
    ├── serve.ts                     # Pure-Bun static server (local mirror of GitHub Pages)
    ├── public/                      # Shared static assets (data/, models/, samples/, vendor/, workers/)
    └── src/
        ├── pages/                   # LandingPage, StudioShell, CatalogPage, RuntimePage
        └── plugins/                 # ZooModelPlugin contract + registry.ts + per-model workspaces
```

---

## Quick Start

### 1. Run Tensa-Zoo Studio Locally (Zero Python)

```bash
rustup target add wasm32-unknown-unknown

# Build all pure-Rust WASM engines + production Studio bundle and serve on :8787
make studio
# Landing Page → http://127.0.0.1:8787/
# Studio       → http://127.0.0.1:8787/#/studio

# Or run Vite HMR dev server while developing new model plugins
make studio-dev
```

### 2. Use the TypeScript Browser SDKs

```bash
npm install chotu-tts-web   # 64 KB bundled WASM + 909 KB bilingual streaming TTS
```

```ts
import { ChotuTTS } from "chotu-tts-web";

const tts = await ChotuTTS.create({ precision: "i8" });
await tts.speak("我们用纯 Rust 把语音引擎塞进了 64 KB WebAssembly。", { voice: "zf_wenjing" });
```

### 3. Add a New Edge Model (3 Steps)

1. **Core & Trainer**: Create `models/<name>/{core,web,train}` depending on `crates/tensa-zoo-rt` for zero-`libm` math/SIMD/binary/audio primitives and `tensa` for GPU training.
2. **Studio Plugin**: Export a `ZooModelPlugin` in `studio/src/plugins/<name>/index.tsx`.
3. **Register**: Append it to `ZOO_PLUGINS` in [`studio/src/plugins/registry.ts`](./studio/src/plugins/registry.ts) — the Landing Page showcase, Studio sidebar, Model Catalog, and Runtime Inspector update automatically.

### 4. Full Local Verification

```bash
make check        # rustfmt + clippy (native & wasm32) + Web SDKs + Studio build + all unit/WASM tests
make check-train  # clippy + release tests for both pure-Rust tensa GPU trainers
```

---

## Credits & License

- Built as the edge-model companion to [`tyrchen/tensa`](https://github.com/tyrchen/tensa).
- Upstream model acknowledgments live in [NOTICE](./NOTICE).
- Licensed under **MIT + NO CLAUDE License (`MITNC-1.0`)**; see [LICENSE](./LICENSE).
