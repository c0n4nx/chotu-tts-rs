import { BilingualG2P, type ZhPinyinTable } from "./g2p.js";
import { decodeLexicon, isClexBuffer } from "./lexicon.js";
import { StreamingAudioPlayer } from "./player.js";
import { VOICES, type VoiceId, type VoiceInfo } from "./voices.js";
import { SAMPLE_RATE, concatPcm, encodeWav } from "./wav.js";

export { BilingualG2P, StreamingAudioPlayer, VOICES, SAMPLE_RATE, concatPcm, decodeLexicon, encodeWav, isClexBuffer };
export type { G2PResult, ZhPinyinTable } from "./g2p.js";
export type { VoiceId, VoiceInfo } from "./voices.js";

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/chotu-tts-rs";

export interface ChotuTTSOptions {
  /** Model weight precision: `"i8"` (909 KB, default) or `"fp32"` (3.33 MB, bit-exact lossless). */
  precision?: "i8" | "fp32";
  /** Base URL hosting `models/` and `data/` (default: GitHub Pages CDN `https://tyrchen.github.io/chotu-tts-rs`). */
  assetBaseUrl?: string;
  /** Explicit URL to the `.ctts` weight blob. */
  modelUrl?: string;
  /** Explicit URL to the 64 KB `chotu_tts_core_bg.wasm` binary (defaults to the bundled package asset). */
  wasmUrl?: string | URL;
  /** Explicit URL to `chotu_tts_core.js` (defaults to the bundled package module). */
  wasmJsUrl?: string;
  /** Base URL containing `<voice>.bin` (896 B each). */
  voicesBaseUrl?: string;
  /** URL to `vocab.json`. */
  vocabUrl?: string;
  /** URL to `zh_pinyin_ipa.json`. */
  zhTableUrl?: string;
  /** URL to `en_lexicon.clex` (lossless binary) or legacy `en_lexicon.json`. */
  enLexiconUrl?: string;
  /** Streaming chunk commit size in phonemes (default: `8`). */
  chunkSize?: number;
  /** Streaming lookahead tokens (default: `8`). */
  lookahead?: number;
}

export interface StreamOptions {
  voice?: VoiceId;
  signal?: AbortSignal;
}

export interface AudioChunk {
  readonly pcm: Float32Array;
  readonly chunkIdx: number;
  readonly sampleRate: number;
  readonly ttfaMs: number;
  readonly progress: number;
}

export interface SynthesisResult {
  readonly pcm: Float32Array;
  readonly wav: Blob;
  readonly sampleRate: number;
  readonly audioSec: number;
  readonly ttfaMs: number;
  readonly totalMs: number;
  readonly xrt: number;
  readonly ipa: string;
}

interface WasmEngineHandle {
  reset(): void;
  step(phonemeChunk: Uint32Array, voiceVec: Float32Array, commitLen: number): Float32Array;
  free?(): void;
}

interface WasmModuleExports {
  default(opts?: { module_or_path?: string | URL | ArrayBuffer }): Promise<unknown>;
  WasmChotuEngine: {
    new (weights: Uint8Array): WasmEngineHandle;
    isSimdEnabled(): boolean;
  };
}

/**
 * High-level browser SDK for zero-backend Chotu-TTS v0.3 Bilingual powered by the bundled 64 KB
 * pure-Rust `wasm32 + simd128` engine (`chotu-tts-core`).
 */
export class ChotuTTS {
  private readonly engine: WasmEngineHandle;
  private readonly g2p: BilingualG2P;
  private readonly voicesBaseUrl: string;
  private readonly chunkSize: number;
  private readonly lookahead: number;
  private readonly voiceCache = new Map<string, Float32Array>();
  private readonly player = new StreamingAudioPlayer();
  readonly simdEnabled: boolean;

  private constructor(
    engine: WasmEngineHandle,
    g2p: BilingualG2P,
    voicesBaseUrl: string,
    chunkSize: number,
    lookahead: number,
    simdEnabled: boolean,
  ) {
    this.engine = engine;
    this.g2p = g2p;
    this.voicesBaseUrl = voicesBaseUrl.replace(/\/$/, "");
    this.chunkSize = chunkSize;
    this.lookahead = lookahead;
    this.simdEnabled = simdEnabled;
  }

  /** Loads the bundled 64 KB WASM SIMD engine, compact `.ctts` weights, and bilingual G2P lexicons. */
  static async create(opts: ChotuTTSOptions = {}): Promise<ChotuTTS> {
    const precision = opts.precision ?? "i8";
    const base = (opts.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/$/, "");
    const modelUrl =
      opts.modelUrl ??
      `${base}/models/${precision === "fp32" ? "chotu_v0_3_stream_fp32.ctts" : "chotu_v0_3_stream_i8.ctts"}`;
    const voicesBaseUrl = opts.voicesBaseUrl ?? `${base}/models/voices`;
    const vocabUrl = opts.vocabUrl ?? `${base}/models/vocab.json`;
    const zhTableUrl = opts.zhTableUrl ?? `${base}/data/zh_pinyin_ipa.json`;
    const enLexiconUrl = opts.enLexiconUrl ?? `${base}/data/en_lexicon.clex`;

    const wasmJsTarget = opts.wasmJsUrl ?? "../wasm/chotu_tts_core.js";
    const wasmBinTarget =
      opts.wasmUrl ?? new URL("../wasm/chotu_tts_core_bg.wasm", import.meta.url);

    const [wasmMod, modelBuf, vocab, zhTable, enLexBuf] = await Promise.all([
      import(/* @vite-ignore */ wasmJsTarget) as Promise<WasmModuleExports>,
      fetch(modelUrl).then((r) => {
        if (!r.ok) throw new Error(`Failed to fetch model ${modelUrl}: ${r.status}`);
        return r.arrayBuffer();
      }),
      fetch(vocabUrl).then((r) => r.json() as Promise<Record<string, number>>),
      fetch(zhTableUrl).then((r) => r.json() as Promise<ZhPinyinTable>),
      fetch(enLexiconUrl).then((r) => {
        if (!r.ok) throw new Error(`Failed to fetch lexicon ${enLexiconUrl}: ${r.status}`);
        return r.arrayBuffer();
      }),
    ]);

    const enLex = isClexBuffer(enLexBuf)
      ? decodeLexicon(enLexBuf)
      : (JSON.parse(new TextDecoder("utf-8").decode(enLexBuf)) as Record<string, string>);

    await wasmMod.default({ module_or_path: wasmBinTarget });
    const engine = new wasmMod.WasmChotuEngine(new Uint8Array(modelBuf));
    const simd = wasmMod.WasmChotuEngine.isSimdEnabled();
    const g2p = new BilingualG2P(vocab, zhTable, enLex);

    return new ChotuTTS(
      engine,
      g2p,
      voicesBaseUrl,
      opts.chunkSize ?? 8,
      opts.lookahead ?? 8,
      simd,
    );
  }

  private async loadVoice(voice: VoiceId): Promise<Float32Array> {
    const cached = this.voiceCache.get(voice);
    if (cached) return cached;
    const url = `${this.voicesBaseUrl}/${voice}.bin`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Failed to fetch voice ${voice} (${url}): ${res.status}`);
    const vec = new Float32Array(await res.arrayBuffer());
    this.voiceCache.set(voice, vec);
    return vec;
  }

  /** Streams 24 kHz Float32 PCM chunks incrementally with < 10 ms TTFA. */
  async *stream(text: string, opts: StreamOptions = {}): AsyncGenerator<AudioChunk> {
    const voice = opts.voice ?? "zf_wenjing";
    const voiceVec = await this.loadVoice(voice);
    const tStart = performance.now();
    const { ids } = this.g2p.ids(text);
    if (ids.length <= 2) return;

    this.engine.reset();
    let pos = 0;
    let chunkIdx = 0;
    let ttfaMs = 0;
    while (pos < ids.length) {
      if (opts.signal?.aborted) break;
      const commit = Math.min(this.chunkSize, ids.length - pos);
      const end = Math.min(ids.length, pos + commit + this.lookahead);
      const win = Uint32Array.from(ids.slice(pos, end));
      const pcm = this.engine.step(win, voiceVec, commit);
      if (chunkIdx === 0) ttfaMs = performance.now() - tStart;
      pos += commit;
      yield {
        pcm,
        chunkIdx,
        sampleRate: SAMPLE_RATE,
        ttfaMs,
        progress: Math.min(1, pos / ids.length),
      };
      chunkIdx += 1;
    }
  }

  /** Synthesizes the complete utterance and returns PCM, WAV Blob, IPA, and telemetry. */
  async synthesize(text: string, opts: StreamOptions = {}): Promise<SynthesisResult> {
    const tStart = performance.now();
    const { ipa } = this.g2p.ids(text);
    const chunks: Float32Array[] = [];
    let ttfaMs = 0;
    for await (const c of this.stream(text, opts)) {
      if (c.chunkIdx === 0) ttfaMs = c.ttfaMs;
      chunks.push(c.pcm);
    }
    const totalMs = performance.now() - tStart;
    const pcm = concatPcm(chunks);
    const audioSec = pcm.length / SAMPLE_RATE;
    return {
      pcm,
      wav: encodeWav(pcm, SAMPLE_RATE),
      sampleRate: SAMPLE_RATE,
      audioSec,
      ttfaMs,
      totalMs,
      xrt: audioSec / Math.max(totalMs / 1000, 1e-4),
      ipa,
    };
  }

  /** Streams speech directly to the browser speakers via Web Audio with peak protection. */
  async speak(text: string, opts: StreamOptions = {}): Promise<SynthesisResult> {
    this.player.stop();
    const tStart = performance.now();
    const { ipa } = this.g2p.ids(text);
    const chunks: Float32Array[] = [];
    let ttfaMs = 0;
    for await (const c of this.stream(text, opts)) {
      if (c.chunkIdx === 0) ttfaMs = c.ttfaMs;
      this.player.schedule(c.pcm, c.sampleRate);
      chunks.push(c.pcm);
    }
    const totalMs = performance.now() - tStart;
    const pcm = concatPcm(chunks);
    const audioSec = pcm.length / SAMPLE_RATE;
    return {
      pcm,
      wav: encodeWav(pcm, SAMPLE_RATE),
      sampleRate: SAMPLE_RATE,
      audioSec,
      ttfaMs,
      totalMs,
      xrt: audioSec / Math.max(totalMs / 1000, 1e-4),
      ipa,
    };
  }

  /** Stops live Web Audio playback immediately. */
  stop(): void {
    this.player.stop();
  }

  /** Releases Web Audio and WASM engine resources. */
  async dispose(): Promise<void> {
    await this.player.close();
    this.engine.free?.();
  }
}
