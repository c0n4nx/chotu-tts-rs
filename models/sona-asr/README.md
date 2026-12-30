# 双语中英 Zapformer ASR 训练、蒸馏、QAT 与 TZF7/TZF8 导出流水线

本目录包含面向 `sona-asr-core`（以及上游 `dkaraush/tinyasr`）的简体中文 + 英文（`zh-Hans + en`）端侧实时语音识别模型全套训练、教师蒸馏、量化感知训练（QAT）与二进制导出脚本。

## 1. 目标架构与体积预算

全部配方采用 **Zapformer v10（因果流式编码器）+ 无状态双卷积解码器（`context=6, dec_conv2_k=4`）+ TDT（Token-and-Duration Transducer, `durations=[0,1,2,3,4]`）Joiner**，无外部 `k2` C++ 编译依赖，可在 CPU / MPS / CUDA 上直接运行。

| 配方 | 格式 | 参数量 | `embed (C1,C2,C3)` | `dims / layers` | 词表 & 解码/联合头 | 量化方案 | 目标 `.tzf.gz` | 兼容性 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [`recipes/zapformer_nano_8m.json`](recipes/zapformer_nano_8m.json) | **TZF7** | **12.16M** | `(16, 64, 128)` | `[128,192,256,192]` / `[2,2,8,2]` | `4096` / `dec=256, join=256`（非绑定） | Encoder INT4g64 + Head/Embed INT8 | **~8.3 MiB** | 100% 兼容上游 `dkaraush/tinyasr` |
| [`recipes/zapformer_micro_vq_4m.json`](recipes/zapformer_micro_vq_4m.json) | **TZF8** | **10.37M** | `(16, 32, 64)` | `[128,192,256,192]` / `[2,2,8,2]` | `3584` / `dec=192, join=192`（**权重绑定**） | Encoder 2-bit 4D-VQ + `proj` INT8 + Head INT4g64 | **~4.1 MiB** | `sona-asr-core` (TZF8) |
| [`recipes/zapformer_micro_rvq_4m.json`](recipes/zapformer_micro_rvq_4m.json) | **TZF8** | **7.82M** | `(16, 32, 64)` | `[128,128,256,128]` / `[2,2,7,2]` | `3584` / `dec=192, join=192`（**权重绑定**） | Encoder 3-bit 4D-RVQ + `proj` INT8 + Head INT4g64 | **~4.2 MiB** | `sona-asr-core` (TZF8) |

> **关键数值对齐契约**：
> - 前端 `encoder_embed` 使用与 `dkaraush/tinyasr/src/zapformer.rs` 完全一致的对称 `(7, 7)` ConvNeXt（`causal=False`）与 `0.15` 输出缩放系数。
> - 编码器堆叠 `encoder.encoders.{s}.proj.weight` 在训练期通过 `OrthogonalLinear` 乘以 `(in_dim ** -0.5) / 0.3`，导出 TZF 时将该系数预乘入权重矩阵，推理期直接做普通矩阵乘（零重复缩放）。
> - `TZF8` 在 `tied_output_embed=1` 时省略 `joiner.output_linear.weight`，加载器直接复用 `decoder.embedding.weight`。

## 2. 二进制格式规范（TZF7 与 TZF8）

- **Header**：4 字节魔数 `TZF7` 或 `TZF8` → `u32 n_cfg` + `(u16 len, utf8 key, i32 val)` → `u32 n_text` + `(u16 len, utf8 key, u16 len, utf8 val)` → `u32 n_tensors` → `u32 n_pieces`。
- **Tensor `kind`**：
  - `kind = 0`（FP32）：`ndim`, `shape`, `align4`, `<f4` 原始数据。
  - `kind = 1`（INT4 / INT8，原版 TZF7 布局）：`ndim`, `shape`, `u8 bits (4|8)`, `u32 group`, `u8 scale_type (0=f32, 1=f16)`, `align4`, 打包量化码（INT4 使用 `(q+8)` 低/高 4-bit nibble）, `align4`, 缩放系数。
  - `kind = 2`（4D-VQ / 4D-RVQ，TZF8 扩展）：`ndim`, `shape`, `u16 k1 (256)`, `u16 k2 (0|16)`, `u32 group (0|128)`, `u8 scale_type (1=f16)`, `align4`, `C1 (k1*4 <f2)`, `align4`, `[C2 (k2*4 <f2), align4]`, `idx1 (u8, 每 4 权重 1 字节)`, `align4`, `[idx2 (打包 4-bit nibble), align4]`, `scales (<f2)`。

## 3. 双语词表与中文规范清洗

[`python/build_zh_en_tokenizer.py`](python/build_zh_en_tokenizer.py) 构建单槽 `zh-Hans + en` 词表：
- `[0..32)` 与 TinyASR `v5tok` 共享块完全逐位一致（`<blk>`, `<sos/eos>`, `<unk>`, `▁`, 英文标点与符号）。
- `[32..vocab)` 严格仅收录 **GB2312 一级规范简体汉字（3,755 字）**、阿拉伯数字、规范中文标点与英文 BPE 子词。
- 强制过滤并拦截任何日文假名（平/片假名）、JIS 兼容表意文字（`U+F900..U+FAFF`）、韩文及 CJK 空格泄漏（如 `"你 好"`）。

## 4. 目录与文件清单

- [`core/`](core/)：纯 Rust 零依赖流式推理核 `sona-asr-core`（原生 + `68.8 KB` gz `wasm32+simd128`）。
- [`web/`](web/)：TypeScript 浏览器 SDK `sona-asr-web`（`SonaASR`、`SonaASRStream`、`resampleTo16k`）。
- [`train/`](train/)：基于 `tensa 0.18` 的纯 Rust GPU 训练器 `sona-asr-train`（Metal & CUDA）。
- [`python/build_zh_en_tokenizer.py`](python/build_zh_en_tokenizer.py)：单槽 `zh-Hans + en` 词表构建与经验 OOV/覆盖率统计。
- [`python/zapformer_model.py`](python/zapformer_model.py)：纯 PyTorch Zapformer v10 + Stateless 2-Conv Decoder + TDT Joiner + Kaldi 80-bin Fbank + C99 加速 Pruned TDT/CTC/KD 损失 + INT4g64 / 4D-VQ / 4D-RVQ STE QAT。
- [`python/export_tzf.py`](python/export_tzf.py)：TZF7 / TZF8 导出器、二进制解析器（`parse_tzf`）、体积/SHA-256 报告及 `--emit-parity-fixture`（为 Rust `sona-asr-core` 生成位级数值对齐测试夹具）。
- [`python/train_bilingual_asr.py`](python/train_bilingual_asr.py)：完整 Gate 0–4 训练脚本（Stage 1 Base TDT+CTC → Stage 2 教师蒸馏 KD → Stage 3 QAT → 即时 HF 推送 → 真实反量化 `.tzf` 多维无盲区评估），内置 CTTP v1（`@@colt-metric`）实时进度回报与优雅抢占存盘（退出码 `75`）。
- [`recipes/colt_ablation.toml`](recipes/colt_ablation.toml)：面向 `colt queue` 的三路消融任务清单（Nano 8 MiB / Micro-VQ 4.1 MiB / Micro-RVQ 4.2 MiB）。

## 5. 本地 Gate 0–3 验证（零 GPU 必跑）

在上传任何脚本至远端 GPU 前，必须在本地依次通过以下全部门禁：

```bash
# Gate 1: 语法与静态 AST 审计
python3 -m py_compile models/sona-asr/python/*.py
python3 ~/.agents/skills/ml-training/scripts/preflight_ml_script.py models/sona-asr/python/*.py

# Gate 3: 零 GPU 本地端到端冒烟测试 (< 10s)
uv run --no-project --with torch --with numpy --with safetensors \
  python3 models/sona-asr/python/build_zh_en_tokenizer.py --smoke-test

uv run --no-project --with torch --with numpy --with safetensors \
  python3 models/sona-asr/python/export_tzf.py --smoke-test

uv run --no-project --with torch --with numpy --with safetensors \
  python3 models/sona-asr/python/train_bilingual_asr.py --smoke-test
```

生成 Rust `sona-asr-core` 数值对齐测试夹具（包含 TZF7 FP32 / INT4 以及 TZF8 2-bit VQ / 3-bit RVQ 权重绑定 4 组模型与 PyTorch 参考张量）：

```bash
uv run --no-project --with torch --with numpy --with safetensors \
  python3 models/sona-asr/python/export_tzf.py --emit-parity-fixture /tmp/sona_asr_parity
```

## 6. `colt` 远端训练与消融提交

确认本地 Gate 1–3 与 Rust 对齐测试全部通过后，使用 `colt queue` 预览并提交三路消融：

```bash
# 1. 预览算力路由与预估 CU 成本（0 CU）
colt queue plan --spec models/sona-asr/recipes/colt_ablation.toml

# 2. 提交 Nano (TZF7) / Micro-VQ (TZF8) / Micro-RVQ (TZF8) 三路消融
colt queue submit --spec models/sona-asr/recipes/colt_ablation.toml \
  --group asr-bilingual-ablation \
  --sweep recipe=zapformer_nano_8m,zapformer_micro_vq_4m,zapformer_micro_rvq_4m \
  --json

# 3. 实时观察 CTTP v1 进度与指标曲线（T + 2~4 分钟必须做早期健康检查）
colt queue top
colt queue compare --group asr-bilingual-ablation
```

> **Gate 5 放行原则**：GPU 端评估报告仅视为离线预检（Offline Pre-Check）；正式发布或切换 `golden_base` 前，必须将产出的 `.tzf.gz` 解包至全新 `/tmp/` 目录，在真实目标硬件上通过 `sona-asr-core` 端到端全量回归矩阵验证（CER / WER / 中英混说 / 标点率 / 零 CJK 空格泄漏 / 静音零幻觉 / 实时率 RTF）。
