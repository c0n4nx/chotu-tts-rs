// Dedicated Web Worker for zero-backend streaming Chotu-TTS v0.3 Bilingual
// powered by our custom 64 KB pure-Rust wasm32+simd128 engine (tensa-zoo-rt + chotu-tts-core).
import initWasm, { WasmChotuEngine } from "../vendor/chotu_tts_core.js";
import { BilingualG2P, decodeLexicon } from "./g2p.js";

let wasmReady = false;
let g2p = null;
let engines = {};
let activeVariant = null;
let voiceCache = {};
let cancelSeq = 0;

function assetUrl(rel) {
  return new URL(rel, import.meta.url).href;
}

async function ensureInit(variant) {
  if (!wasmReady) {
    postMessage({ type: "status", stage: "loading", text: "Initializing 64 KB pure-Rust WASM SIMD engine..." });
    await initWasm({ module_or_path: assetUrl("../vendor/chotu_tts_core_bg.wasm") });
    wasmReady = true;
  }
  if (!g2p) {
    postMessage({ type: "status", stage: "loading", text: "Loading bilingual G2P lexicons..." });
    const [vocab, zhTable, enLexBuf] = await Promise.all([
      fetch(assetUrl("../models/vocab.json")).then((r) => r.json()),
      fetch(assetUrl("../data/zh_pinyin_ipa.json")).then((r) => r.json()),
      fetch(assetUrl("../data/en_lexicon.clex")).then((r) => {
        if (!r.ok) throw new Error(`Failed to fetch en_lexicon.clex: ${r.status}`);
        return r.arrayBuffer();
      }),
    ]);
    g2p = new BilingualG2P(vocab, zhTable, decodeLexicon(enLexBuf));
  }
  if (!engines[variant]) {
    const isFp32 = variant === "fp32";
    const fname = isFp32 ? "chotu_v0_3_stream_fp32.ctts" : "chotu_v0_3_stream_i8.ctts";
    const sizeLabel = isFp32 ? "3.33 MB + 64 KB WASM" : "0.91 MB + 64 KB WASM";
    postMessage({ type: "status", stage: "loading", text: `Loading ${fname} (${sizeLabel})...` });
    const t0 = performance.now();
    const buf = await fetch(assetUrl(`../models/${fname}`)).then((r) => {
      if (!r.ok) throw new Error(`Failed to fetch ${fname}: ${r.status}`);
      return r.arrayBuffer();
    });
    engines[variant] = new WasmChotuEngine(new Uint8Array(buf));
    const loadMs = performance.now() - t0;
    const simd = WasmChotuEngine.isSimdEnabled();
    const capabilities = WasmChotuEngine.runtimeCapabilitiesJson
      ? JSON.parse(WasmChotuEngine.runtimeCapabilitiesJson())
      : { runtime: "tensa-zoo-rt", simd128: simd, relaxedSimd: false };
    postMessage({ type: "modelReady", variant, loadMs, sizeLabel, simd, capabilities });
  }
  activeVariant = variant;
}

async function getVoice(voiceId) {
  if (!voiceCache[voiceId]) {
    const buf = await fetch(assetUrl(`../models/voices/${voiceId}.bin`)).then((r) => {
      if (!r.ok) throw new Error(`Voice ${voiceId} not found`);
      return r.arrayBuffer();
    });
    voiceCache[voiceId] = new Float32Array(buf);
  }
  return voiceCache[voiceId];
}

function concatFloat32(chunks) {
  let total = 0;
  for (const c of chunks) total += c.length;
  const out = new Float32Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === "init") {
      await ensureInit(msg.variant || "i8");
      const simdTag = WasmChotuEngine.isSimdEnabled() ? "SIMD128" : "scalar";
      postMessage({ type: "status", stage: "ready", text: `Ready — 64 KB Pure-Rust WASM ${simdTag}` });
      return;
    }
    if (msg.type === "cancel") {
      cancelSeq += 1;
      return;
    }
    if (msg.type === "synthesize") {
      const mySeq = ++cancelSeq;
      const variant = msg.variant || activeVariant || "i8";
      await ensureInit(variant);
      const engine = engines[variant];
      const voiceVec = await getVoice(msg.voice || "zf_wenjing");

      const tStart = performance.now();
      const { ipa, ids } = g2p.ids(msg.text || "");
      const g2pMs = performance.now() - tStart;
      if (ids.length <= 2) {
        postMessage({ type: "error", message: "Please enter Chinese or English text to synthesize." });
        return;
      }
      postMessage({ type: "g2p", ipa, tokenCount: ids.length, g2pMs });

      engine.reset();
      const chunkSize = 8;
      const lookahead = 8;
      const n = ids.length;
      let pos = 0;
      let chunkIdx = 0;
      let ttfaMs = 0;
      let totalSamples = 0;

      while (pos < n) {
        if (mySeq !== cancelSeq) {
          postMessage({ type: "cancelled" });
          return;
        }
        const commit = Math.min(chunkSize, n - pos);
        const end = Math.min(n, pos + commit + lookahead);
        const win = Uint32Array.from(ids.slice(pos, end));

        const pcm = engine.step(win, voiceVec, commit);
        if (chunkIdx === 0) ttfaMs = performance.now() - tStart;
        totalSamples += pcm.length;

        const progress = Math.min(1, (pos + commit) / n);
        postMessage(
          { type: "chunk", pcm, chunkIdx, ttfaMs, progress, sampleRate: 24000 },
          [pcm.buffer],
        );
        pos += commit;
        chunkIdx += 1;
      }

      const totalMs = performance.now() - tStart;
      const audioSec = totalSamples / 24000;
      const xrt = audioSec / Math.max(totalMs / 1000, 1e-4);
      postMessage({ type: "done", ttfaMs, totalMs, audioSec, xrt, totalSamples, variant });
      return;
    }
    if (msg.type === "synthesizeFull") {
      const variant = msg.variant || activeVariant || "i8";
      await ensureInit(variant);
      const engine = engines[variant];
      const voiceVec = await getVoice(msg.voice || "zf_wenjing");

      const tStart = performance.now();
      const { ipa, ids } = g2p.ids(msg.text || "");
      if (ids.length <= 2) {
        postMessage({
          type: "fullAudio",
          reqId: msg.reqId,
          pcm: new Float32Array(0),
          audioSec: 0,
          ttfaMs: 0,
          totalMs: 0,
          xrt: 0,
          ipa,
        });
        return;
      }

      engine.reset();
      const chunks = [];
      let pos = 0;
      let ttfaMs = 0;
      const n = ids.length;
      while (pos < n) {
        const commit = Math.min(8, n - pos);
        const end = Math.min(n, pos + commit + 8);
        const win = Uint32Array.from(ids.slice(pos, end));
        const pcm = engine.step(win, voiceVec, commit);
        if (pos === 0) ttfaMs = performance.now() - tStart;
        chunks.push(pcm);
        pos += commit;
      }
      const merged = concatFloat32(chunks);
      const totalMs = performance.now() - tStart;
      const audioSec = merged.length / 24000;
      const xrt = audioSec / Math.max(totalMs / 1000, 1e-4);
      postMessage(
        {
          type: "fullAudio",
          reqId: msg.reqId,
          pcm: merged,
          audioSec,
          ttfaMs,
          totalMs,
          xrt,
          ipa,
        },
        [merged.buffer],
      );
    }
  } catch (err) {
    postMessage({ type: "error", reqId: msg.reqId, message: String(err?.message || err) });
  }
};
