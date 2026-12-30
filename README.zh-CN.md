# chotu-tts-rs

[English](./README.md) · [在线体验 (GitHub Pages)](https://tyrchen.github.io/chotu-tts-rs/) · [在线体验 (HF Space)](https://huggingface.co/spaces/mlpupil/chotu-tts-bilingual) · [模型权重 (HF)](https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt) · [公开训练集 (HF)](https://huggingface.co/datasets/mlpupil/chotu-v03-bilingual-lance)

**不到 1 MB 的零后端中英双语流式神经 TTS**：由 **`64 KB` 纯 Rust `wasm32 + simd128` 推理引擎**（零 ONNX Runtime、零 `libm`、`#![forbid(unsafe_code)]`）搭配 **`909 KB` 紧凑量化权重**驱动，直接在浏览器本地实现 **10 ms 首包、45× 实时** 的自然语音合成。

严格兼容上游 [`KingNish24/chotu-tts` v0.3](https://github.com/KingNish24/chotu-tts)（`vocab.json` 0 字节差异，10 个外部 `896 B` 音色文件：保留全部 8 个英文原版音色 + 新增 2 个公开中英双语音色 `zf_wenjing` 文静、`zm_zheyuan` 哲远）。

---

## 为什么做 `chotu-tts-rs`？

即便是 `< 1 MB` 的极小语音模型，通过通用 `onnxruntime-web` 部署到浏览器时仍要下载 **`14.5 MB` 的 WASM 运行时**——比模型本身还大 14 倍。`chotu-tts-rs` 用纯 Rust 重写了完整的 Chotu-TTS v0.3 流式预测器、512 点 FFT 与 DSP ConvNeXt-FiLM 声码器，并内建 `4×4` 寄存器分块 `f32x4` SIMD 微内核与零 `libm` 满精度数学库：

| 指标 | ONNX Runtime Web | `chotu-tts-rs`（纯 Rust WASM SIMD） | 提升 |
| :--- | :---: | :---: | :---: |
| **WASM 引擎本体** | `14,501 KB` (`14.2 MB`) | **`63.6 KB`**（gzip 仅 **`~27 KB`**） | **缩小 `228×`** |
| **引擎 JS 胶水** | `76.7 KB` | **`9.5 KB`** | **缩小 `8×`** |
| **模型权重（INT8）** | `969.2 KB` (`int8_min.onnx`) | **`909.5 KB`**（`.ctts`）+ 可选 `3.33 MB` FP32 无损档 | 更小且支持无损切换 |
| **引擎 + 模型首屏总计** | `15.55 MB` | **`0.98 MB`**（**< 1 MB**） | **缩小 `15.8×`** |
| **浏览器延迟 / 吞吐（Chrome）** | `8–10 ms` / `52× RT` | **`9–11 ms` 首包 / `40–45× RT`**（原生 Rust **`75.6× RT`**） | 远超实时流畅播放 |
| **FP32 数值对账（vs PyTorch）** | — | **`corr = 0.999996`**（INT8 对数频谱 `corr = 0.993`） | 零精度退化 |
| **安全性与依赖** | C++ / Emscripten | **`#![forbid(unsafe_code)]`**、**0 运行时 crate**、**0 `libm` 函数** | 极简可审计 |

---

## 仓库收录模型

本仓库现作为超轻端侧小模型（`< 1 MB` 至 `< 10 MB`）的统一训练与纯 Rust 零依赖推理（`wasm32 + simd128` + 原生）集散地，按 `models/<name>/` 垂直组织：

| 模型 | 任务 | 权重体积 | 纯 Rust WASM 引擎 | 浏览器速度 | 目录 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`chotu-tts`** | 中英双语流式语音合成（TTS） | **`909 KB`**（`.ctts` INT8） | **`63.6 KB`**（gzip `~27 KB`） | **`40–45× RT`**（`<10 ms` 首包） | [`models/chotu-tts/`](./models/chotu-tts/) |
| **`sona-asr`** | 中英双语流式语音识别（ASR） | **`3.6 MiB`**（TZF8 VQ/RVQ） / **`8.4 MiB`**（TZF7 INT4） | **`167 KB`**（gzip `68.8 KB`） | **`3.3–5.0× RT`** | [`models/sona-asr/`](./models/sona-asr/) |

---

## 目录结构

```text
chotu-tts-rs/
├── Cargo.toml                  # 根 Rust workspace：members = ["models/*/core"]，exclude = ["models/*/train"]
├── Makefile                    # 统一入口：make check / make check-chotu / make check-sona
├── models/
│   ├── chotu-tts/              # < 1 MB 双语流式 TTS（完整闭环）
│   │   ├── core/               # crate: chotu-tts-core（原生 75× RT + 64 KB wasm32+simd128）
│   │   ├── web/                # npm:   chotu-tts-web
│   │   ├── train/              # crate: chotu-tts-train（独立 tensa GPU workspace）
│   │   └── python/             # G2P 前端、.pt -> .ctts 导出、词典打包、训练辅助脚本
│   └── sona-asr/               # < 4 MiB / < 8.5 MiB 双语流式 Zapformer v10 + TDT ASR
│       ├── core/               # crate: sona-asr-core（原生 + 69 KB gz wasm32+simd128）
│       ├── web/                # npm:   sona-asr-web
│       ├── train/              # crate: sona-asr-train（独立 tensa 0.18 GPU workspace）
│       ├── python/             # PyTorch Zapformer + TDT/CTC + 4D-VQ QAT + TZF7/TZF8 导出
│       └── recipes/            # nano_8m (TZF7)、micro_vq_4m / micro_rvq_4m (TZF8) 与 colt 清单
└── demo/                       # 静态 Web 演示前端（同步驱动 GitHub Pages 与 HF Space）
```

---

## 快速上手

### 1. 浏览器 TypeScript SDK（`chotu-tts-web`）

```bash
npm install chotu-tts-web
```

```ts
import { ChotuTTS } from "chotu-tts-web";

const tts = await ChotuTTS.create({ precision: "i8" }); // 包内自带 64 KB WASM + 909 KB 权重

// 边推理边直放（< 10 ms 首包，内置防削波限幅器）
await tts.speak("我们用 Rust 在浏览器里运行不到 1 MB 的中英双语流式语音合成。", {
  voice: "zf_wenjing",
});

// 或逐片消费 24 kHz Float32 PCM 音频流
for await (const chunk of tts.stream("各位听众晚上好，欢迎收听今天的科技早知道。", { voice: "zm_zheyuan" })) {
  console.log(chunk.chunkIdx, chunk.pcm.length, chunk.ttfaMs);
}
```

### 2. 本地构建 64 KB WASM 并启动演示页

```bash
rustup target add wasm32-unknown-unknown
make build-wasm
make demo
# 访问 http://127.0.0.1:8787
```

### 3. 训练与自定义微调

GPU 训练（Apple Silicon Metal & NVIDIA CUDA）位于各模型独立的 Rust 训练工作区 [`models/chotu-tts/train/`](./models/chotu-tts/train/) 与 [`models/sona-asr/train/`](./models/sona-asr/train/)，底层基于 [`crates.io` 的 `tensa`](https://crates.io/crates/tensa)（`tensa-audio-train`）。详细训练配方与数据集见 [`models/chotu-tts/README.md`](./models/chotu-tts/README.md) 和 [`models/sona-asr/README.md`](./models/sona-asr/README.md)。

---

## 致谢与协议

- 模型架构兼容上游 [`KingNish24/chotu-tts`](https://github.com/KingNish24/chotu-tts) v0.3（Apache-2.0），第三方致谢见 [NOTICE](./NOTICE)。
- 训练框架基于纯 Rust GPU 引擎 [`tyrchen/tensa`](https://github.com/tyrchen/tensa)。
- 采用 **MIT + NO CLAUDE License（`MITNC-1.0`）**，与 `tyrchen/tensa` 一致，详见 [LICENSE](./LICENSE)。
