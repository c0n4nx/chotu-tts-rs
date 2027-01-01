import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { BilingualG2P, VOICES, concatPcm, decodeLexicon, encodeWav, isClexBuffer } from "../src/index.js";

const demoDir = join(import.meta.dir, "../../../../studio/public");
const vocab = JSON.parse(readFileSync(join(demoDir, "models/vocab.json"), "utf8"));
const zhTable = JSON.parse(readFileSync(join(demoDir, "data/zh_pinyin_ipa.json"), "utf8"));
const enLex = JSON.parse(readFileSync(join(demoDir, "data/en_lexicon.json"), "utf8"));
const g2p = new BilingualG2P(vocab, zhTable, enLex);

describe("BilingualG2P", () => {
  test("handles Mandarin tone sandhi and punctuation", () => {
    const { ipa, ids } = g2p.ids("你好，请把桌上的小雨伞摆好，不要淋湿了。");
    expect(ipa).toContain(",");
    expect(ipa).toContain(".");
    // 你(3)+好(3) -> 2+3 sandhi (↗ before ↓)
    expect(ipa.startsWith("ni↗xau↓")).toBe(true);
    expect(ids[0]).toBe(0);
    expect(ids[ids.length - 1]).toBe(0);
    expect(ids.length).toBeGreaterThan(20);
  });

  test("handles Chinese-English code-switching and alphanumeric tech tokens", () => {
    const { ipa, ids } = g2p.ids("我们用 Rust 在苹果 M5 Pro 上实测了 2.2 毫秒。");
    expect(ipa).toContain("ɹˈʌst"); // Rust
    expect(ipa).toContain("ˈɛm"); // M in M5
    expect(ids.length).toBeGreaterThan(30);
  });

  test("handles pure English sentences", () => {
    const { ipa } = g2p.ids("The quick brown fox jumps over the lazy dog.");
    expect(ipa.length).toBeGreaterThan(25);
    expect(ipa.endsWith(".")).toBe(true);
  });

  test("normalizes multiplication expressions like 4×4 in Chinese context", () => {
    const a = g2p.ids("利用 4×4 向量寄存器完成矩阵乘法。");
    const b = g2p.ids("利用四乘四向量寄存器完成矩阵乘法。");
    expect(a.ipa).toBe(b.ipa);
  });

  test("pronounces hyphenated tech names, Runtime, and 轻量 accurately", () => {
    const { ipa } = g2p.ids("针对 Chotu-TTS 优化 ONNX Runtime，实现极致轻量。");
    expect(ipa).toContain("ʧˈOtu tˈitˌiˌɛs");
    expect(ipa).toContain("ɹˈʌntˌIm");
    // 轻量 -> qing1 liang4 (falling tone ↘ on liang, not rising ↗)
    expect(ipa).toContain("lja↘ŋ");
  });
});

describe("WAV & Voices", () => {
  test("exports all 10 bilingual and English voices", () => {
    expect(VOICES.length).toBe(10);
    expect(VOICES.map((v) => v.id)).toContain("zf_wenjing");
    expect(VOICES.map((v) => v.id)).toContain("zm_zheyuan");
  });

  test("concatPcm and encodeWav produce valid 24kHz PCM16 RIFF header", async () => {
    const merged = concatPcm([new Float32Array([0.0, 0.5]), new Float32Array([-0.5, 1.2])]);
    expect(merged.length).toBe(4);
    const wav = encodeWav(merged, 24_000);
    expect(wav.size).toBe(44 + 8);
    const bytes = new Uint8Array(await wav.arrayBuffer());
    expect(String.fromCharCode(...bytes.slice(0, 4))).toBe("RIFF");
    expect(String.fromCharCode(...bytes.slice(8, 12))).toBe("WAVE");
  });
});

describe("CLEX lossless binary lexicon", () => {
  test("decodes en_lexicon.clex bit-identically to all 25,055 JSON entries", () => {
    const clexBytes = readFileSync(join(demoDir, "data/en_lexicon.clex"));
    expect(isClexBuffer(clexBytes)).toBe(true);
    const decoded = decodeLexicon(clexBytes);
    const jsonKeys = Object.keys(enLex);
    expect(Object.keys(decoded).length).toBe(jsonKeys.length);
    for (const k of jsonKeys) {
      expect(decoded[k]).toBe(enLex[k]);
    }
  });

  test("rejects invalid magic and truncated CLEX buffers", () => {
    expect(isClexBuffer(new Uint8Array([0x7b, 0x7d]))).toBe(false);
    expect(() => decodeLexicon(new Uint8Array([0x7b, 0x7d]))).toThrow(/magic/i);
    const clexBytes = readFileSync(join(demoDir, "data/en_lexicon.clex"));
    expect(() => decodeLexicon(clexBytes.subarray(0, 100))).toThrow(/Truncated|Corrupt/i);
  });
});
