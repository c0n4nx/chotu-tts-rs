# chotu-tts-web

[Live Studio (GitHub Pages)](https://tyrchen.github.io/tensa-zoo/#/studio/chotu-tts) · [GitHub](https://github.com/tyrchen/tensa-zoo) · [HF Space](https://huggingface.co/spaces/mlpupil/chotu-tts-bilingual)

**Sub-1 MB zero-backend Chinese + English streaming neural TTS for browsers** powered by a bundled **`64 KB` pure-Rust `wasm32 + simd128` engine** (zero ONNX Runtime, `< 10 ms` time-to-first-audio, `40–45×` real-time).

## Install

```bash
npm install chotu-tts-web
# or
bun add chotu-tts-web
```

## Quick Start

```ts
import { ChotuTTS, VOICES } from "chotu-tts-web";

const tts = await ChotuTTS.create({ precision: "i8" }); // 64 KB bundled WASM + 909 KB weights

// Stream directly to speakers with built-in peak limiter
await tts.speak("我们用 Rust 在浏览器里运行不到 1 MB 的中英双语流式语音合成。", {
  voice: "zf_wenjing",
});

// Synthesize and download as 24 kHz PCM16 WAV Blob
const { wav, audioSec, ttfaMs, xrt } = await tts.synthesize(
  "Hello from pure Rust WebAssembly SIMD!",
  { voice: "af_heart" },
);

// Or consume incremental 24 kHz Float32 PCM chunks
for await (const chunk of tts.stream("各位听众晚上好。", { voice: "zm_zheyuan" })) {
  console.log(chunk.chunkIdx, chunk.pcm.length, chunk.ttfaMs);
}
```

## Voices (10 Included, `896 B` each)

- Mandarin + English code-switching: `zf_wenjing` (female), `zm_zheyuan` (male)
- American English: `af_heart`, `am_adam`, `af_bella`, `af_nicole`, `am_fenrir`, `am_michael`
- British English: `bf_emma`, `bm_lewis`

## License

MIT + NO CLAUDE License (`MITNC-1.0`) — see `LICENSE` and `NOTICE`.
