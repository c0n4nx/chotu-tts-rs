/** Shared browser audio & WebAssembly capability helpers used across Studio plugins. */

const WASM_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b, 0x03,
  0x02, 0x01, 0x00, 0x0a, 0x16, 0x01, 0x14, 0x00, 0xfd, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0b,
]);

// Minimal module exercising `f32x4.relaxed_madd` (0xfd 0x05 0x02)
const WASM_RELAXED_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x01, 0x60, 0x03, 0x7b, 0x7b, 0x7b,
  0x01, 0x7b, 0x03, 0x02, 0x01, 0x00, 0x0a, 0x0d, 0x01, 0x0b, 0x00, 0x20, 0x00, 0x20, 0x01, 0x20,
  0x02, 0xfd, 0x85, 0x02, 0x0b,
]);

export interface BrowserCapabilities {
  wasm: boolean;
  simd128: boolean;
  relaxedSimd: boolean;
  workers: boolean;
  audioContext: boolean;
  decompressionStream: boolean;
  crossOriginIsolated: boolean;
  cores: number;
}

export function probeBrowserCapabilities(): BrowserCapabilities {
  const wasm = typeof WebAssembly !== "undefined";
  let simd128 = false;
  let relaxedSimd = false;
  if (wasm) {
    try {
      simd128 = WebAssembly.validate(WASM_SIMD_PROBE);
    } catch {}
    try {
      relaxedSimd = WebAssembly.validate(WASM_RELAXED_SIMD_PROBE);
    } catch {}
  }
  return {
    wasm,
    simd128,
    relaxedSimd,
    workers: typeof Worker !== "undefined",
    audioContext:
      typeof AudioContext !== "undefined" ||
      typeof (window as unknown as { webkitAudioContext?: unknown }).webkitAudioContext !==
        "undefined",
    decompressionStream: typeof DecompressionStream !== "undefined",
    crossOriginIsolated: Boolean(window.crossOriginIsolated),
    cores: navigator.hardwareConcurrency || 1,
  };
}

export function concatFloat32(chunks: Float32Array[]): Float32Array {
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

export function normalizeHeadroom(pcm: Float32Array, ceiling = 0.94): Float32Array {
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) {
    const a = Math.abs(pcm[i]);
    if (a > peak) peak = a;
  }
  if (peak <= ceiling || peak === 0) return pcm;
  const scale = ceiling / peak;
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) out[i] = pcm[i] * scale;
  return out;
}

export function computeRms(pcm: Float32Array): number {
  if (pcm.length === 0) return 0;
  let s2 = 0;
  for (let i = 0; i < pcm.length; i++) s2 += pcm[i] * pcm[i];
  return Math.sqrt(s2 / pcm.length);
}

export function encodeWav(pcm: Float32Array, sampleRate: number): Blob {
  const safe = normalizeHeadroom(pcm, 0.96);
  const numSamples = safe.length;
  const buf = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buf);
  const writeStr = (off: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);
  let off = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, safe[i]));
    view.setInt16(off, s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff), true);
    off += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}

export function resampleTo16k(pcm: Float32Array, inputSampleRate: number): Float32Array {
  const targetRate = 16000;
  if (pcm.length === 0) return new Float32Array(0);
  if (Math.round(inputSampleRate) === targetRate) return new Float32Array(pcm);

  const ratio = inputSampleRate / targetRate;
  const outLen = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Float32Array(outLen);

  if (ratio > 1.0) {
    const cutoff = 1.0 / ratio;
    const halfWidth = Math.min(8, Math.max(2, Math.ceil(2.0 * ratio)));
    for (let i = 0; i < outLen; i++) {
      const center = (i + 0.5) * ratio - 0.5;
      const j0 = Math.max(0, Math.floor(center) - halfWidth);
      const j1 = Math.min(pcm.length - 1, Math.ceil(center) + halfWidth);
      let acc = 0;
      let wSum = 0;
      for (let j = j0; j <= j1; j++) {
        const d = j - center;
        const x = Math.PI * d * cutoff;
        const sinc = Math.abs(x) < 1e-6 ? 1.0 : Math.sin(x) / x;
        const win = 0.5 + 0.5 * Math.cos((Math.PI * d) / (halfWidth + 1));
        const w = sinc * win;
        acc += pcm[j] * w;
        wSum += w;
      }
      out[i] = wSum > 1e-9 ? acc / wSum : 0;
    }
  } else {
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

export function trimSilence(pcm: Float32Array, sampleRate = 16000, padMs = 180): Float32Array {
  if (pcm.length === 0) return pcm;
  const frameLen = Math.max(1, Math.round(sampleRate * 0.02));
  let maxRms = 0;
  const rmsList: number[] = [];
  for (let i = 0; i < pcm.length; i += frameLen) {
    const end = Math.min(pcm.length, i + frameLen);
    let s2 = 0;
    for (let j = i; j < end; j++) s2 += pcm[j] * pcm[j];
    const r = Math.sqrt(s2 / Math.max(1, end - i));
    rmsList.push(r);
    if (r > maxRms) maxRms = r;
  }
  const thresh = Math.max(maxRms * 0.08, 0.0025);
  let first = -1;
  let last = -1;
  for (let k = 0; k < rmsList.length; k++) {
    if (rmsList[k] >= thresh) {
      if (first === -1) first = k;
      last = k;
    }
  }
  if (first === -1) return pcm;
  const padSamples = Math.round((sampleRate * padMs) / 1000);
  const start = Math.max(0, first * frameLen - padSamples);
  const end = Math.min(pcm.length, (last + 1) * frameLen + padSamples);
  return pcm.slice(start, end);
}

export async function decodeAudioBlobTo16k(
  arrayBuffer: ArrayBuffer,
): Promise<{ pcm16k: Float32Array; durationSec: number }> {
  const Ctx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new Ctx();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const channels = decoded.numberOfChannels;
    const len = decoded.length;
    const mono = new Float32Array(len);
    for (let c = 0; c < channels; c++) {
      const data = decoded.getChannelData(c);
      for (let i = 0; i < len; i++) mono[i] += data[i] / channels;
    }
    const pcm16k = resampleTo16k(mono, decoded.sampleRate);
    return { pcm16k, durationSec: pcm16k.length / 16000 };
  } finally {
    await ctx.close();
  }
}
