# TinyASR 纯 Rust 推理、裁剪压缩与 `tensa` GPU 训练

本目录包含面向浏览器与端侧的纯 Rust 中英双语实时语音识别（ASR）引擎（`tinyasr-core`）、TypeScript SDK（`tinyasr-web`）以及纯 Rust `tensa` 训练与官方模型裁剪压缩工具（`tinyasr-train`），**全栈零 Python 依赖**。

## 1. 目录结构

- [`core/`](core/)：纯 Rust 零依赖流式推理核 `tinyasr-core`（支持 `Zipformer v9a` 与 `Zapformer v10`、`TZF7` / `TZF8`、4D-VQ / 4D-RVQ、`wasm32+simd128` 与 `relaxed-simd`）。
- [`web/`](web/)：TypeScript 浏览器 SDK `tinyasr-web`（`TinyASR`、`TinyASRStream`、`resampleTo16k`）。
- [`train/`](train/)：基于 `tensa` 的纯 Rust GPU 训练器（Metal & CUDA）、`TZF7`/`TZF8` 导出器以及官方 `TelegramMessenger/TinyASR` 零训练裁剪压缩 CLI（`tinyasr-train prune-official`）。
- [`recipes/`](recipes/)：JSON 模型架构配置。

## 2. 推荐模型：官方 `TelegramMessenger/TinyASR` `zh` 零训练裁剪压缩

直接复用万小时级预训练的官方 `TelegramMessenger/TinyASR` `zh`（67.2M Zipformer v9a），通过纯 Rust `tinyasr-train prune-official` 裁掉冗余繁体别名块（保留 5,416 简体中文 + 英文 BPE + 标点）并压成 `TZF8`：

- **`rvq3b`（推荐）**：3-bit 4D-RVQ，`~25.0 MiB` `.tzf.gz`，中英与真实麦克风几乎无损。
- **`mixed23b`（轻量）**：编码器 2-bit 4D-VQ + 解码器/联合头 3-bit 4D-RVQ，`~18.5 MiB` `.tzf.gz`。

```bash
cargo run --release --manifest-path models/tinyasr/train/Cargo.toml -- \
  prune-official \
  --ckpt-dir /path/to/TinyASR/checkpoints/float32/zh \
  --scheme rvq3b \
  --out studio/public/models/tinyasr_zh_rvq3b.tzf
```

## 3. 二进制格式规范（TZF7 与 TZF8）

- **Header**：4 字节魔数 `TZF7` 或 `TZF8` → `u32 n_cfg` + `(u16 len, utf8 key, i32 val)` → `u32 n_text` + `(u16 len, utf8 key, u16 len, utf8 val)` → `u32 n_tensors` → `u32 n_pieces`。
- **Tensor `kind`**：
  - `kind = 0`（FP32）：`ndim`, `shape`, `align4`, `<f4` 原始数据。
  - `kind = 1`（INT4 / INT8，TZF7 布局）：`ndim`, `shape`, `u8 bits (4|8)`, `u32 group`, `u8 scale_type (0=f32, 1=f16)`, `align4`, 打包量化码, `align4`, 缩放系数。
  - `kind = 2`（4D-VQ / 4D-RVQ，TZF8 扩展）：`ndim`, `shape`, `u16 k1 (256)`, `u16 k2 (0|16)`, `u32 group (0|128)`, `u8 scale_type (1=f16)`, `align4`, `C1`, `align4`, `[C2, align4]`, `idx1`, `align4`, `[idx2, align4]`, `scales`。

## 4. 本地构建、测试与浏览器 Demo

```bash
# 编译全部 WASM (SIMD128 + Relaxed-SIMD) 并启动 Tensa-Zoo Studio
make studio
# 访问 http://127.0.0.1:8787/#/studio/tinyasr

# 运行 Rust + WASM + TypeScript 全量检查
make check-tinyasr

# 运行纯 Rust GPU 训练器端到端冒烟测试 (CPU + Metal/CUDA)
cargo test --release --manifest-path models/tinyasr/train/Cargo.toml
```
