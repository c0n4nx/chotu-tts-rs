# tensa-zoo

[English](./README.md) · [在线演示与 Studio (GitHub Pages)](https://tyrchen.github.io/tensa-zoo/) · [Tensa 引擎](https://github.com/tyrchen/tensa) · [Chotu-TTS 权重 (HF)](https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt) · [公开训练集 (HF)](https://huggingface.co/datasets/mlpupil/chotu-v03-bilingual-lance)

**端侧与浏览器超轻小模型的纯 Rust 集散地（全栈零 Python）**：底层沉淀共享的 `#![forbid(unsafe_code)]` 纯 Rust / `wasm32 + simd128` 通用运行时（[`crates/tensa-zoo-rt`](./crates/tensa-zoo-rt/)），每个模型垂直维护自己的推理引擎与 [`tensa`](https://github.com/tyrchen/tensa) GPU 训练代码（[`models/`](./models/)），并配套一套统一、可插拔、支持中英文的 **[Tensa-Zoo Studio](./studio/)**——本地运行与 GitHub Pages 静态发布完全同源。

---

## 已收录端侧模型

| 模型 | 任务 | 压缩权重体积 | 纯 Rust WASM 引擎 | 浏览器速度 | 目录 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`chotu-tts`** | 中英双语流式语音合成（TTS） | **`909 KB`**（`.ctts` INT8） | **`63.6 KB`**（gzip `~27 KB`） | **`40–45× RT`**（`<10 ms` 首包） | [`models/chotu-tts/`](./models/chotu-tts/) |
| **`tinyasr`** | 中英双语流式语音识别（ASR） | **`25.0 MiB`**（RVQ 3-bit `.tzf.gz`） / **`18.5 MiB`**（Mixed 2/3-bit） | **`167–340 KB`**（`simd128` + `relaxed-simd`） | **`3.3–5.0× RT`**（实时麦克风） | [`models/tinyasr/`](./models/tinyasr/) |

---

## 为什么做 `tensa-zoo`？

即便是 `< 1 MB` 的极小模型，通过通用 `onnxruntime-web` 部署到浏览器时仍要下载 **`14.5 MB`** 的 WASM 运行时。`tensa-zoo` 在共享的 `tensa-zoo-rt` 零依赖底层之上，为每个模型编译专用、极小、可审计的纯 Rust WebAssembly SIMD 推理核，并用纯 Rust `tensa` 在 Metal / CUDA 上完成训练：

| 指标 | ONNX Runtime Web | `tensa-zoo`（`chotu-tts`） | `tensa-zoo`（`tinyasr`） |
| :--- | :---: | :---: | :---: |
| **WASM 引擎本体** | `14,501 KB` (`14.2 MB`) | **`63.6 KB`**（**缩小 `228×`**） | **`167–340 KB`**（`simd128` + 硬件 FMA） |
| **紧凑模型权重** | `969 KB – 67+ MB` | **`909.5 KB`**（`.ctts`） / `3.33 MB` FP32 | **`18.5–25.0 MiB`**（`.tzf.gz` 4D-RVQ） |
| **浏览器延迟 / 吞吐** | 冷启动重 | **`< 10 ms` 首包 / `40–45× RT`** | **`3.3–5.0× RT`**（边说边出字） |
| **训练技术栈** | Python / PyTorch | **纯 Rust `tensa 0.21`**（Metal & CUDA） | **纯 Rust `tensa 0.21`**（Metal & CUDA） |
| **安全性与依赖** | C++ / Emscripten | **`#![forbid(unsafe_code)]`**、**0 运行时 crate** | **`#![forbid(unsafe_code)]`**、**0 运行时 crate** |

---

## 分层架构与目录结构

```text
tensa-zoo/
├── Cargo.toml                       # 根 Rust workspace：crates/* + models/*/core（排除 models/*/train）
├── Makefile                         # 统一入口：make studio / make studio-dev / make check / make check-train
├── crates/
│   └── tensa-zoo-rt/                # 共享 #![forbid(unsafe_code)] 纯 Rust & WASM SIMD128 通用运行时
│       └── src/{math,simd,binary,audio,wasm}.rs
├── models/
│   ├── chotu-tts/                   # < 1 MB 双语流式 TTS
│   │   ├── core/                    # crate: chotu-tts-core（原生 75× RT + 64 KB wasm32+simd128）
│   │   ├── web/                     # npm:   chotu-tts-web（浏览器 SDK + Bun CLEX 词典打包工具）
│   │   └── train/                   # crate: chotu-tts-train（独立 tensa 0.21 GPU 训练工作区）
│   └── tinyasr/                     # 中英双语流式 Zipformer v9a / Zapformer v10 + TDT ASR
│       ├── core/                    # crate: tinyasr-core（原生 + wasm32+simd128 / relaxed-simd）
│       ├── web/                     # npm:   tinyasr-web（浏览器 SDK）
│       ├── train/                   # crate: tinyasr-train（独立 tensa 0.21 GPU 训练器与 TZF8 裁剪 CLI）
│       └── recipes/                 # JSON 模型架构配置
└── studio/                          # 统一中英文首页 + 可插拔 Tensa-Zoo Studio（Vite + React 19 + Tailwind v4）
    ├── serve.ts                     # 纯 Bun 本地静态服务（与 GitHub Pages 产物完全一致）
    ├── public/                      # 静态资产（data/、models/、samples/、vendor/、workers/）
    └── src/
        ├── pages/                   # LandingPage（双语首页）、StudioShell、CatalogPage、RuntimePage
        └── plugins/                 # ZooModelPlugin 插件契约 + registry.ts + 各模型工作台
```

---

## 快速上手

### 1. 本地一键启动 Tensa-Zoo Studio（零 Python）

```bash
rustup target add wasm32-unknown-unknown

# 编译全部纯 Rust WASM 引擎 + 打包 Studio 并在 :8787 启动本地服务
make studio
# 中英文首页 → http://127.0.0.1:8787/
# 交互 Studio → http://127.0.0.1:8787/#/studio

# 开发新插件时使用 Vite 热更新
make studio-dev
```

### 2. 在业务项目中集成 TypeScript SDK

```bash
npm install chotu-tts-web
```

```ts
import { ChotuTTS } from "chotu-tts-web";

const tts = await ChotuTTS.create({ precision: "i8" });
await tts.speak("我们用纯 Rust 把语音引擎压进了 64 KB WebAssembly。", { voice: "zf_wenjing" });
```

### 3. 三步接入新的端侧小模型

1. **推理与训练**：在 `models/<name>/{core,web,train}` 创建推理引擎（依赖 `crates/tensa-zoo-rt` 复用零 `libm` 数学、SIMD128、二进制读取与音频 DSP）和基于 `tensa` 的 GPU 训练器。
2. **Studio 插件**：在 `studio/src/plugins/<name>/index.tsx` 导出 `ZooModelPlugin` 对象。
3. **单行注册**：在 [`studio/src/plugins/registry.ts`](./studio/src/plugins/registry.ts) 的 `ZOO_PLUGINS` 追加该插件——双语首页模型卡片、Studio 左侧导航、模型目录与 WASM 运行时探针全部自动生效。

### 4. 全仓库本地校验

```bash
make check        # rustfmt + clippy（原生与 wasm32）+ Web SDK + Studio 构建 + 全部单测与 WASM 测试
make check-train  # 两个纯 Rust tensa GPU 训练器的 clippy 与 release 测试
```

---

## 致谢与协议

- 作为 [`tyrchen/tensa`](https://github.com/tyrchen/tensa) 生态的端侧小模型集散地维护。
- 上游模型与第三方依赖致谢见 [NOTICE](./NOTICE)。
- 采用 **MIT + NO CLAUDE License（`MITNC-1.0`）**，详见 [LICENSE](./LICENSE)。
