#!/usr/bin/env bun
/**
 * Pack studio/public/data/en_lexicon.json into lossless columnar binary format (.clex v1).
 *
 * Binary layout (little-endian):
 *   [0..4]   magic        = "CLEX"
 *   [4..6]   version      = u16 (1)
 *   [6..10]  entry_count  = u32
 *   [10..12] sym_len      = u16 (UTF-8 byte length of unique IPA symbol table)
 *   [12..]   sym_utf8     = sym_len bytes
 *            prefix_lens  = entry_count bytes (u8 common prefix length with previous word)
 *            suffix_lens  = entry_count bytes (u8 suffix byte length)
 *            suffix_bytes = sum(suffix_lens) bytes (UTF-8 word suffixes)
 *            ipa_lens     = entry_count bytes (u8 IPA symbol count per entry)
 *            ipa_ids      = sum(ipa_lens) bytes (u8 indices into sym_utf8 chars)
 */

import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const MAGIC = new Uint8Array([0x43, 0x4c, 0x45, 0x58]); // "CLEX"
const VERSION = 1;
const enc = new TextEncoder();
const dec = new TextDecoder();

export function encodeClex(lexicon: Record<string, string>): Uint8Array {
  const items = Object.entries(lexicon).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  const charSet = new Set<string>();
  for (const [, ipa] of items) {
    for (const ch of ipa) charSet.add(ch);
  }
  const ipaChars = [...charSet].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  if (ipaChars.length > 255) {
    throw new Error(`Symbol table exceeds u8 capacity: ${ipaChars.length}`);
  }
  const c2i = new Map<string, number>();
  ipaChars.forEach((ch, idx) => c2i.set(ch, idx));
  const symUtf8 = enc.encode(ipaChars.join(""));

  const count = items.length;
  const pfxLens = new Uint8Array(count);
  const sufLens = new Uint8Array(count);
  const ipaLens = new Uint8Array(count);
  const sufChunks: Uint8Array[] = [];
  const ipaChunks: number[] = [];
  let totalSuf = 0;

  let prev = new Uint8Array(0);
  for (let idx = 0; idx < count; idx++) {
    const [word, ipa] = items[idx]!;
    const wb = enc.encode(word);
    const lim = Math.min(prev.length, wb.length, 255);
    let p = 0;
    while (p < lim && prev[p] === wb[p]) p++;
    const suf = wb.subarray(p);
    if (suf.length > 255) throw new Error(`Word suffix exceeds u8 length: ${word}`);
    const ipaSyms = [...ipa];
    if (ipaSyms.length > 255) throw new Error(`IPA exceeds u8 length: ${word} -> ${ipa}`);
    pfxLens[idx] = p;
    sufLens[idx] = suf.length;
    sufChunks.push(suf);
    totalSuf += suf.length;
    ipaLens[idx] = ipaSyms.length;
    for (const ch of ipaSyms) ipaChunks.push(c2i.get(ch)!);
    prev = wb;
  }

  const totalLen = 12 + symUtf8.length + count + count + totalSuf + count + ipaChunks.length;
  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);
  out.set(MAGIC, 0);
  dv.setUint16(4, VERSION, true);
  dv.setUint32(6, count, true);
  dv.setUint16(10, symUtf8.length, true);
  let off = 12;
  out.set(symUtf8, off);
  off += symUtf8.length;
  out.set(pfxLens, off);
  off += count;
  out.set(sufLens, off);
  off += count;
  for (const s of sufChunks) {
    out.set(s, off);
    off += s.length;
  }
  out.set(ipaLens, off);
  off += count;
  out.set(ipaChunks, off);
  return out;
}

export function decodeClex(data: Uint8Array): Record<string, string> {
  if (
    data.length < 12 ||
    data[0] !== MAGIC[0] ||
    data[1] !== MAGIC[1] ||
    data[2] !== MAGIC[2] ||
    data[3] !== MAGIC[3]
  ) {
    throw new Error("Invalid CLEX magic");
  }
  const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const version = dv.getUint16(4, true);
  if (version !== VERSION) throw new Error(`Unsupported CLEX version: ${version}`);
  const count = dv.getUint32(6, true);
  const symLen = dv.getUint16(10, true);
  let off = 12;
  const syms = [...dec.decode(data.subarray(off, off + symLen))];
  off += symLen;
  const pfxLens = data.subarray(off, off + count);
  off += count;
  const sufLens = data.subarray(off, off + count);
  off += count;
  let totalSuf = 0;
  for (let i = 0; i < count; i++) totalSuf += sufLens[i]!;
  const sufBytes = data.subarray(off, off + totalSuf);
  off += totalSuf;
  const ipaLens = data.subarray(off, off + count);
  off += count;
  let totalIpa = 0;
  for (let i = 0; i < count; i++) totalIpa += ipaLens[i]!;
  const ipaIds = data.subarray(off, off + totalIpa);
  off += totalIpa;
  if (off !== data.length) {
    throw new Error(`Trailing bytes in CLEX payload: ${data.length - off}`);
  }

  const out: Record<string, string> = {};
  let prev = new Uint8Array(0);
  let sOff = 0;
  let iOff = 0;
  for (let idx = 0; idx < count; idx++) {
    const p = pfxLens[idx]!;
    const sl = sufLens[idx]!;
    const il = ipaLens[idx]!;
    const wb = new Uint8Array(p + sl);
    wb.set(prev.subarray(0, p), 0);
    wb.set(sufBytes.subarray(sOff, sOff + sl), p);
    sOff += sl;
    let ipa = "";
    for (let j = 0; j < il; j++) ipa += syms[ipaIds[iOff + j]!]!;
    iOff += il;
    out[dec.decode(wb)] = ipa;
    prev = wb;
  }
  return out;
}

if (import.meta.main) {
  const root = resolve(import.meta.dir, "../../../..");
  const src = process.argv[2] ? resolve(process.argv[2]) : resolve(root, "studio/public/data/en_lexicon.json");
  const dst = process.argv[3] ? resolve(process.argv[3]) : resolve(root, "studio/public/data/en_lexicon.clex");
  const rawJson = readFileSync(src);
  const lex = JSON.parse(dec.decode(rawJson)) as Record<string, string>;
  const blob = encodeClex(lex);
  const rt = decodeClex(blob);
  const keys = Object.keys(lex);
  if (Object.keys(rt).length !== keys.length) throw new Error("CLEX entry count mismatch!");
  for (const k of keys) {
    if (rt[k] !== lex[k]) throw new Error(`CLEX round-trip mismatch at key ${k}`);
  }
  writeFileSync(dst, blob);
  const gzJson = Bun.gzipSync(rawJson, { level: 9 }).length;
  const gzClex = Bun.gzipSync(blob, { level: 9 }).length;
  console.log(
    `Packed ${keys.length.toLocaleString()} entries -> ${dst} | ` +
      `raw: ${(rawJson.length / 1024).toFixed(1)} KB -> ${(blob.length / 1024).toFixed(1)} KB | ` +
      `gzip: ${(gzJson / 1024).toFixed(1)} KB -> ${(gzClex / 1024).toFixed(1)} KB ` +
      `(-${((gzJson - gzClex) / 1024).toFixed(1)} KB, 100% lossless verified)`,
  );
}
