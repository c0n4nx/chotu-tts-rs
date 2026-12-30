# sona-asr-web

**Zero-backend Chinese + English streaming neural ASR for browsers** powered by a pure-Rust `wasm32 + simd128` Zapformer v10 + TDT engine (`sona-asr-core`), supporting both `TZF7` (FP32 / INT8 / INT4) and `TZF8` (4D-VQ / 4D-RVQ, dynamic front-end channels, tied output embeddings).

## Install

```bash
npm install sona-asr-web
# or
bun add sona-asr-web
```

## Quick Start

```ts
import { SonaASR, isSimdEnabled, resampleTo16k } from "sona-asr-web";

console.log("WASM SIMD128:", isSimdEnabled());

const asr = await SonaASR.create({
  modelUrl: "/models/sona_asr_bilingual.tzf",
});

// Full-context transcription (auto-resamples from 48 kHz -> 16 kHz)
const result = asr.transcribe(micPcm48k, {
  sampleRate: 48_000,
  language: "zh",
  beamSize: 4,
});
console.log(result.text, result.xrt);

// Causal sliding-window streaming
const stream = asr.createStream({ sampleRate: 16_000, language: "zh" });
for (const chunk of micChunks16k) {
  const partial = stream.accept(chunk);
  console.log("Partial:", partial.text);
}
const finalResult = stream.finish();
console.log("Final:", finalResult.text);

// Standalone resampler helper
const pcm16k = resampleTo16k(micPcm48k, 48_000);
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`).
