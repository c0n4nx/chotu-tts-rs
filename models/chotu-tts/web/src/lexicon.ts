const CLEX_MAGIC_0 = 0x43; // 'C'
const CLEX_MAGIC_1 = 0x4c; // 'L'
const CLEX_MAGIC_2 = 0x45; // 'E'
const CLEX_MAGIC_3 = 0x58; // 'X'
const CLEX_VERSION = 1;

/** Returns true when the buffer starts with the `CLEX` binary lexicon magic. */
export function isClexBuffer(input: ArrayBuffer | Uint8Array): boolean {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  return (
    bytes.byteLength >= 12 &&
    bytes[0] === CLEX_MAGIC_0 &&
    bytes[1] === CLEX_MAGIC_1 &&
    bytes[2] === CLEX_MAGIC_2 &&
    bytes[3] === CLEX_MAGIC_3
  );
}

/**
 * Decodes a lossless `.clex` (v1) columnar binary lexicon into a `word -> IPA` map.
 * Fails closed on invalid magic, unsupported version, or truncated/corrupt buffers.
 */
export function decodeLexicon(input: ArrayBuffer | Uint8Array): Record<string, string> {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (!isClexBuffer(bytes)) {
    throw new Error("Invalid CLEX lexicon: missing CLEX magic header");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = view.getUint16(4, true);
  if (version !== CLEX_VERSION) {
    throw new Error(`Unsupported CLEX lexicon version: ${version}`);
  }
  const count = view.getUint32(6, true);
  const symByteLen = view.getUint16(10, true);

  let off = 12;
  if (off + symByteLen > bytes.byteLength) {
    throw new Error("Truncated CLEX lexicon: symbol table out of bounds");
  }
  const td = new TextDecoder("utf-8");
  const syms = [...td.decode(bytes.subarray(off, off + symByteLen))];
  off += symByteLen;

  if (off + count * 2 > bytes.byteLength) {
    throw new Error("Truncated CLEX lexicon: prefix/suffix lengths out of bounds");
  }
  const pfxLens = bytes.subarray(off, off + count);
  off += count;
  const sufLens = bytes.subarray(off, off + count);
  off += count;

  let totalSuf = 0;
  for (let i = 0; i < count; i++) totalSuf += sufLens[i];
  if (off + totalSuf + count > bytes.byteLength) {
    throw new Error("Truncated CLEX lexicon: suffix/IPA lengths out of bounds");
  }
  const sufBytes = bytes.subarray(off, off + totalSuf);
  off += totalSuf;

  const ipaLens = bytes.subarray(off, off + count);
  off += count;

  let totalIpa = 0;
  for (let i = 0; i < count; i++) totalIpa += ipaLens[i];
  if (off + totalIpa !== bytes.byteLength) {
    throw new Error("Corrupt CLEX lexicon: IPA payload length mismatch");
  }
  const ipaIds = bytes.subarray(off, off + totalIpa);

  const out: Record<string, string> = Object.create(null);
  const wordBuf = new Uint8Array(256);
  let prevLen = 0;
  let sOff = 0;
  let iOff = 0;

  for (let idx = 0; idx < count; idx++) {
    const p = pfxLens[idx];
    const sl = sufLens[idx];
    const il = ipaLens[idx];
    if (p > prevLen || p + sl > wordBuf.length) {
      throw new Error(`Corrupt CLEX lexicon entry at index ${idx}`);
    }
    wordBuf.set(sufBytes.subarray(sOff, sOff + sl), p);
    sOff += sl;
    prevLen = p + sl;
    const word = td.decode(wordBuf.subarray(0, prevLen));

    let ipa = "";
    for (let k = 0; k < il; k++) {
      const sym = syms[ipaIds[iOff + k]];
      if (sym === undefined) {
        throw new Error(`Invalid CLEX symbol id at index ${idx}`);
      }
      ipa += sym;
    }
    iOff += il;
    out[word] = ipa;
  }

  return out;
}
