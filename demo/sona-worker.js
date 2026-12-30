// Dedicated ES-module Web Worker running pure-Rust WASM SIMD128 Sona-ASR off the UI thread.
import initWasm, { WasmSonaAsrEngine } from "./vendor/sona_asr_core.js";

let wasmReady = false;
let engine = null;

async function ensureWasm() {
  if (wasmReady) return;
  try {
    await initWasm({ module_or_path: "./vendor/sona_asr_core_relaxed_bg.wasm" });
  } catch (_) {
    await initWasm({ module_or_path: "./vendor/sona_asr_core_bg.wasm" });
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
      self.postMessage({
        id,
        ok: true,
        simd: WasmSonaAsrEngine.isSimdEnabled(),
        relaxedSimd: WasmSonaAsrEngine.isRelaxedSimdEnabled
          ? WasmSonaAsrEngine.isRelaxedSimdEnabled()
          : false,
        sampleRate: WasmSonaAsrEngine.sampleRate(),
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
      engine = new WasmSonaAsrEngine(bytes);
      const info = JSON.parse(engine.modelInfoJson());
      const ms = performance.now() - t0;
      self.postMessage({ id, ok: true, info, byteLength: bytes.length, ms });
      return;
    }

    if (type === "transcribe") {
      if (!engine) {
        throw new Error("ASR engine not loaded");
      }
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
