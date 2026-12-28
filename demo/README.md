---
title: Chotu-TTS v0.3 Bilingual
emoji: 🎙️
colorFrom: green
colorTo: yellow
sdk: static
app_file: index.html
license: other
license_name: mitnc-1.0
license_link: LICENSE
pinned: false
models:
- mlpupil/chotu-v03-bilingual-ckpt
short_description: 64 KB Rust WASM SIMD + 909 KB Chinese+English streaming TTS
---

# Chotu-TTS v0.3 Bilingual (EN + ZH)

Sub-1 MB bilingual Mandarin Chinese + English streaming neural TTS running **100% locally in your browser** via a custom **63.6 KB pure-Rust `wasm32 + simd128` engine** (zero ONNX Runtime, zero backend, zero GPU).

- **GitHub & Web SDK**: [tyrchen/chotu-tts-rs](https://github.com/tyrchen/chotu-tts-rs)
- **GitHub Pages Mirror**: [tyrchen.github.io/chotu-tts-rs](https://tyrchen.github.io/chotu-tts-rs/)
- **Model (`v13_s2_clean` champion)**: [mlpupil/chotu-v03-bilingual-ckpt](https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt)
- **Public Dataset**: [mlpupil/chotu-v03-bilingual-lance](https://huggingface.co/datasets/mlpupil/chotu-v03-bilingual-lance)
- **Trained with Pure Rust**: [tyrchen/tensa](https://github.com/tyrchen/tensa)
- **License**: MIT + NO CLAUDE License (`MITNC-1.0`) — see [LICENSE](./LICENSE) and [NOTICE](./NOTICE).
