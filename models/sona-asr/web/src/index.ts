/** Expected input audio sample rate for Sona-ASR (`16_000` Hz mono PCM). */
export const ASR_SAMPLE_RATE = 16_000;

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/chotu-tts-rs";

/**
 * Minimal valid WebAssembly module containing a `v128.const` instruction used to detect runtime
 * `simd128` support without allocating memory or instantiating a module.
 */
const WASM_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b, 0x03,
  0x02, 0x01, 0x00, 0x0a, 0x16, 0x01, 0x14, 0x00, 0xfd, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0b,
]);

/** Returns `true` if the current JS/WebAssembly runtime supports `wasm32 + simd128`. */
export function isSimdEnabled(): boolean {
  try {
    return typeof WebAssembly !== "undefined" && WebAssembly.validate(WASM_SIMD_PROBE);
  } catch {
    return false;
  }
}

/**
 * Resamples mono `Float32Array` PCM audio from `inputSampleRate` to `16_000` Hz.
 * Applies a lightweight windowed-sinc anti-aliasing filter when downsampling.
 */
export function resampleTo16k(pcm: Float32Array, inputSampleRate: number): Float32Array {
  if (!Number.isFinite(inputSampleRate) || inputSampleRate <= 0) {
    throw new RangeError(`Invalid inputSampleRate: ${inputSampleRate}`);
  }
  if (pcm.length === 0) return new Float32Array(0);
  if (Math.round(inputSampleRate) === ASR_SAMPLE_RATE) {
    return new Float32Array(pcm);
  }

  const ratio = inputSampleRate / ASR_SAMPLE_RATE;
  const outLen = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Float32Array(outLen);

  if (ratio > 1.0) {
    // Downsampling: Hann-windowed sinc filter with cutoff at Nyquist of 16 kHz.
    const cutoff = 1.0 / ratio;
    const halfWidth = Math.min(8, Math.max(2, Math.ceil(2.0 * ratio)));
    for (let i = 0; i < outLen; i++) {
      const center = (i + 0.5) * ratio - 0.5;
      const j0 = Math.max(0, Math.floor(center) - halfWidth);
      const j1 = Math.min(pcm.length - 1, Math.ceil(center) + halfWidth);
      let acc = 0.0;
      let wSum = 0.0;
      for (let j = j0; j <= j1; j++) {
        const d = j - center;
        const x = Math.PI * d * cutoff;
        const sinc = Math.abs(x) < 1e-6 ? 1.0 : Math.sin(x) / x;
        const win = 0.5 + 0.5 * Math.cos((Math.PI * d) / (halfWidth + 1));
        const w = sinc * win;
        acc += pcm[j] * w;
        wSum += w;
      }
      out[i] = wSum > 1e-9 ? acc / wSum : 0.0;
    }
  } else {
    // Upsampling: linear interpolation.
    const lastIdx = pcm.length - 1;
    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio;
      const i0 = Math.min(lastIdx, Math.floor(pos));
      const i1 = Math.min(lastIdx, i0 + 1);
      const frac = pos - i0;
      out[i] = pcm[i0] * (1.0 - frac) + pcm[i1] * frac;
    }
  }

  return out;
}

export interface SonaASROptions {
  /** Pre-loaded `.tzf` (`TZF7` or `TZF8`) model weights (skips `fetch` when provided). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.tzf` (`TZF7` or `TZF8`) weight blob. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `sona_asr_core_bg.wasm`. */
  wasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
  /** Explicit URL to `sona_asr_core.js` (defaults to the bundled package module). */
  wasmJsUrl?: string;
}

export interface AsrModelInfo {
  readonly version: "TZF7" | "TZF8";
  readonly sampleRate: number;
  readonly d0: number;
  readonly encDim: number;
  readonly decDim: number;
  readonly vocabSize: number;
  readonly chunkFrames: number;
  readonly leftContextFrames: number;
  readonly contextSize: number;
  readonly outputDownsamplingFactor: number;
  readonly hasTdt: boolean;
  readonly tiedOutputEmbed: boolean;
  readonly languages: readonly string[];
}

export interface AsrToken {
  readonly id: number;
  readonly piece: string;
  readonly frame: number;
  readonly timeSec: number;
  readonly logp: number;
}

export interface AsrResult {
  readonly text: string;
  readonly tokens: readonly AsrToken[];
  readonly numEncoderFrames: number;
  readonly audioSec: number;
  readonly elapsedMs: number;
  readonly xrt: number;
}

export interface TranscribeOptions {
  /** Input PCM sample rate in Hz (default: `16_000`; auto-resampled when different). */
  sampleRate?: number;
  /** Language code (e.g. `"zh"`, `"en"`) or language index (default: `0`). */
  language?: string | number;
  /** Beam width (`1` = greedy, `> 1` = beam search; default: `1`). */
  beamSize?: number;
  /** Automatically normalize quiet speech (`-60..-30 dBFS`) to `0.06` RMS (default: `true`). */
  autoGain?: boolean;
}

export interface StreamOptions {
  /** Default input PCM sample rate in Hz for `accept()` calls (default: `16_000`). */
  sampleRate?: number;
  /** Language code (e.g. `"zh"`, `"en"`) or language index (default: `0`). */
  language?: string | number;
}

interface WasmAsrEngineHandle {
  modelInfoJson(): string;
  transcribeJson(pcm16k: Float32Array, langIdx: number, beamSize: number): string;
  transcribeJsonWithGain?(
    pcm16k: Float32Array,
    langIdx: number,
    beamSize: number,
    autoGain: boolean,
  ): string;
  streamReset(langIdx: number): void;
  streamAcceptJson(pcm16k: Float32Array): string;
  streamFinishJson(): string;
  free?(): void;
}

interface WasmAsrModuleExports {
  default(opts?: {
    module_or_path?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
  }): Promise<unknown>;
  WasmSonaAsrEngine: {
    new (weights: Uint8Array): WasmAsrEngineHandle;
    isSimdEnabled(): boolean;
    sampleRate(): number;
  };
}

interface RawAsrResultJson {
  text: string;
  numEncoderFrames: number;
  audioSec: number;
  tokens: AsrToken[];
}

function parseResultJson(json: string, elapsedMs: number): AsrResult {
  const raw = JSON.parse(json) as RawAsrResultJson;
  return {
    text: raw.text,
    tokens: raw.tokens,
    numEncoderFrames: raw.numEncoderFrames,
    audioSec: raw.audioSec,
    elapsedMs,
    xrt: raw.audioSec / Math.max(elapsedMs / 1000, 1e-4),
  };
}

/**
 * Stateful streaming ASR session backed by the WASM Zapformer v10 sliding-window recognizer.
 */
export class SonaASRStream {
  private readonly engine: WasmAsrEngineHandle;
  private readonly langIdx: number;
  private readonly defaultSampleRate: number;

  /** @internal */
  constructor(engine: WasmAsrEngineHandle, langIdx: number, defaultSampleRate: number) {
    this.engine = engine;
    this.langIdx = langIdx;
    this.defaultSampleRate = defaultSampleRate;
    this.engine.streamReset(langIdx);
  }

  /** Feeds incremental mono PCM audio and returns the cumulative recognition result. */
  accept(pcm: Float32Array, sampleRate = this.defaultSampleRate): AsrResult {
    const t0 = performance.now();
    const pcm16k = sampleRate === ASR_SAMPLE_RATE ? pcm : resampleTo16k(pcm, sampleRate);
    const json = this.engine.streamAcceptJson(pcm16k);
    return parseResultJson(json, performance.now() - t0);
  }

  /** Flushes trailing audio with silence padding and returns the final transcript. */
  finish(): AsrResult {
    const t0 = performance.now();
    const json = this.engine.streamFinishJson();
    return parseResultJson(json, performance.now() - t0);
  }

  /** Resets the stream to start a new utterance with the same language setting. */
  reset(): void {
    this.engine.streamReset(this.langIdx);
  }
}

/**
 * High-level browser SDK for zero-backend Sona-ASR (Zapformer v10 + TDT, `TZF7` & `TZF8`)
 * powered by the bundled pure-Rust `wasm32 + simd128` engine (`sona-asr-core`).
 */
export class SonaASR {
  private readonly engine: WasmAsrEngineHandle;
  /** Whether the compiled WASM binary has `simd128` enabled. */
  readonly simdEnabled: boolean;
  /** Static metadata extracted from the loaded `TZF7`/`TZF8` weights. */
  readonly info: AsrModelInfo;

  private constructor(engine: WasmAsrEngineHandle, simdEnabled: boolean, info: AsrModelInfo) {
    this.engine = engine;
    this.simdEnabled = simdEnabled;
    this.info = info;
  }

  /** Loads the pure-Rust WASM SIMD engine and `TZF7`/`TZF8` model weights. */
  static async create(opts: SonaASROptions = {}): Promise<SonaASR> {
    const base = (opts.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/$/, "");
    const wasmJsTarget = opts.wasmJsUrl ?? "../wasm/sona_asr_core.js";
    const wasmBinTarget =
      opts.wasmUrl ?? new URL("../wasm/sona_asr_core_bg.wasm", import.meta.url);

    const weightsPromise: Promise<Uint8Array> = opts.modelBytes
      ? Promise.resolve(
          opts.modelBytes instanceof Uint8Array
            ? opts.modelBytes
            : new Uint8Array(opts.modelBytes),
        )
      : (() => {
          const url = opts.modelUrl ?? `${base}/models/sona_asr_bilingual.tzf`;
          return fetch(url).then(async (res) => {
            if (!res.ok) {
              throw new Error(`Failed to fetch ASR model ${url}: ${res.status}`);
            }
            return new Uint8Array(await res.arrayBuffer());
          });
        })();

    const [wasmMod, weights] = await Promise.all([
      import(/* @vite-ignore */ wasmJsTarget) as Promise<WasmAsrModuleExports>,
      weightsPromise,
    ]);

    await wasmMod.default({ module_or_path: wasmBinTarget });
    const engine = new wasmMod.WasmSonaAsrEngine(weights);
    const simd = wasmMod.WasmSonaAsrEngine.isSimdEnabled();
    const info = JSON.parse(engine.modelInfoJson()) as AsrModelInfo;
    return new SonaASR(engine, simd, info);
  }

  private resolveLang(language?: string | number): number {
    if (typeof language === "number") {
      return Math.max(0, Math.min(language, Math.max(0, this.info.languages.length - 1)));
    }
    if (typeof language === "string") {
      const idx = this.info.languages.indexOf(language);
      if (idx >= 0) return idx;
    }
    return 0;
  }

  /** Transcribes a complete mono PCM utterance (auto-resamples to 16 kHz if needed). */
  transcribe(pcm: Float32Array, opts: TranscribeOptions = {}): AsrResult {
    const t0 = performance.now();
    const sr = opts.sampleRate ?? ASR_SAMPLE_RATE;
    const pcm16k = sr === ASR_SAMPLE_RATE ? pcm : resampleTo16k(pcm, sr);
    const langIdx = this.resolveLang(opts.language);
    const beamSize = Math.max(1, opts.beamSize ?? 1);
    const autoGain = opts.autoGain ?? true;
    const json = this.engine.transcribeJsonWithGain
      ? this.engine.transcribeJsonWithGain(pcm16k, langIdx, beamSize, autoGain)
      : this.engine.transcribeJson(pcm16k, langIdx, beamSize);
    return parseResultJson(json, performance.now() - t0);
  }

  /** Starts a stateful causal sliding-window streaming recognizer. */
  createStream(opts: StreamOptions = {}): SonaASRStream {
    const langIdx = this.resolveLang(opts.language);
    const sr = opts.sampleRate ?? ASR_SAMPLE_RATE;
    return new SonaASRStream(this.engine, langIdx, sr);
  }

  /** Releases WASM engine memory. */
  dispose(): void {
    this.engine.free?.();
  }
}
