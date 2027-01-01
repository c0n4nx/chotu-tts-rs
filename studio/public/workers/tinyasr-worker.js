// Dedicated ES-module Web Worker running pure-Rust WASM SIMD128 / Relaxed-SIMD TinyASR
// off the UI thread (tensa-zoo-rt + tinyasr-core).
import initWasm, { WasmTinyAsrEngine } from "../vendor/tinyasr_core.js";

let wasmReady = false;
let engine = null;

function assetUrl(rel) {
  return new URL(rel, import.meta.url).href;
}

async function ensureWasm() {
  if (wasmReady) return;
  try {
    await initWasm({ module_or_path: assetUrl("../vendor/tinyasr_core_relaxed_bg.wasm") });
  } catch (_) {
    await initWasm({ module_or_path: assetUrl("../vendor/tinyasr_core_bg.wasm") });
  }
  wasmReady = true;
}

async function maybeGunzip(buf) {
  const u8 = new Uint8Array(buf);
  if (u8.length >= 2 && u8[0] === 0x1f && u8[1] === 0x8b) {
    const ds = new DecompressionStream("gzip");
    const stream = new Blob([u8]).stream().pipeThrough(ds);
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }
  return u8;
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  const { id, type } = msg;
  try {
    if (type === "init") {
      await ensureWasm();
      const capabilities = WasmTinyAsrEngine.runtimeCapabilitiesJson
        ? JSON.parse(WasmTinyAsrEngine.runtimeCapabilitiesJson())
        : {
            runtime: "tensa-zoo-rt",
            simd128: WasmTinyAsrEngine.isSimdEnabled(),
            relaxedSimd: WasmTinyAsrEngine.isRelaxedSimdEnabled
              ? WasmTinyAsrEngine.isRelaxedSimdEnabled()
              : false,
          };
      self.postMessage({
        id,
        ok: true,
        simd: WasmTinyAsrEngine.isSimdEnabled(),
        relaxedSimd: WasmTinyAsrEngine.isRelaxedSimdEnabled
          ? WasmTinyAsrEngine.isRelaxedSimdEnabled()
          : false,
        sampleRate: WasmTinyAsrEngine.sampleRate(),
        capabilities,
      });
      return;
    }

    if (type === "loadModel") {
      await ensureWasm();
      const t0 = performance.now();
      const bytes = await maybeGunzip(msg.buffer);
      if (engine) {
        engine.free();
        engine = null;
      }
      engine = new WasmTinyAsrEngine(bytes);
      const info = JSON.parse(engine.modelInfoJson());
      const ms = performance.now() - t0;
      self.postMessage({ id, ok: true, info, byteLength: bytes.length, ms });
      return;
    }

    if (type === "transcribe") {
      if (!engine) throw new Error("ASR engine not loaded");
      const pcm = new Float32Array(msg.pcmBuffer);
      const langIdx = msg.langIdx ?? 0;
      const beam = msg.beam ?? 1;
      const autoGain = msg.autoGain ?? true;
      const t0 = performance.now();
      const json = engine.transcribeJsonWithGain
        ? engine.transcribeJsonWithGain(pcm, langIdx, beam, autoGain)
        : engine.transcribeJson(pcm, langIdx, beam);
      const ms = performance.now() - t0;
      const result = JSON.parse(json);
      self.postMessage({ id, ok: true, result, ms });
      return;
    }

    if (type === "streamReset") {
      if (!engine) throw new Error("ASR engine not loaded");
      engine.streamReset(msg.langIdx ?? 0);
      self.postMessage({ id, ok: true });
      return;
    }

    if (type === "streamAccept") {
      if (!engine) throw new Error("ASR engine not loaded");
      const pcm = new Float32Array(msg.pcmBuffer);
      const t0 = performance.now();
      const result = JSON.parse(engine.streamAcceptJson(pcm));
      const ms = performance.now() - t0;
      self.postMessage({ id, ok: true, result, ms });
      return;
    }

    if (type === "streamFinish") {
      if (!engine) throw new Error("ASR engine not loaded");
      const t0 = performance.now();
      const result = JSON.parse(engine.streamFinishJson());
      const ms = performance.now() - t0;
      self.postMessage({ id, ok: true, result, ms });
      return;
    }

    throw new Error(`Unknown worker command: ${type}`);
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
