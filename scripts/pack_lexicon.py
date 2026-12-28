#!/usr/bin/env python3
"""Pack demo/data/en_lexicon.json into lossless columnar binary format (.clex v1).

Binary layout (little-endian):
  [0..4]   magic        = b"CLEX"
  [4..6]   version      = u16 (1)
  [6..10]  entry_count  = u32
  [10..12] sym_len      = u16 (UTF-8 byte length of unique IPA symbol table)
  [12..]   sym_utf8     = sym_len bytes
           prefix_lens  = entry_count bytes (u8 common prefix length with previous word)
           suffix_lens  = entry_count bytes (u8 suffix byte length)
           suffix_bytes = sum(suffix_lens) bytes (UTF-8 word suffixes)
           ipa_lens     = entry_count bytes (u8 IPA symbol count per entry)
           ipa_ids      = sum(ipa_lens) bytes (u8 indices into sym_utf8 chars)
"""

from __future__ import annotations

import gzip
import json
import pathlib
import struct
import sys

MAGIC = b"CLEX"
VERSION = 1


def encode_clex(lexicon: dict[str, str]) -> bytes:
    items = sorted(lexicon.items())
    ipa_chars = sorted({ch for _, ipa in items for ch in ipa})
    if len(ipa_chars) > 255:
        raise ValueError(f"Symbol table exceeds u8 capacity: {len(ipa_chars)}")
    c2i = {ch: idx for idx, ch in enumerate(ipa_chars)}
    sym_utf8 = "".join(ipa_chars).encode("utf-8")

    pfx_lens = bytearray()
    suf_lens = bytearray()
    suf_bytes = bytearray()
    ipa_lens = bytearray()
    ipa_ids = bytearray()

    prev = b""
    for word, ipa in items:
        wb = word.encode("utf-8")
        p = 0
        lim = min(len(prev), len(wb), 255)
        while p < lim and prev[p] == wb[p]:
            p += 1
        suf = wb[p:]
        if len(suf) > 255:
            raise ValueError(f"Word suffix exceeds u8 length: {word}")
        if len(ipa) > 255:
            raise ValueError(f"IPA exceeds u8 length: {word} -> {ipa}")
        pfx_lens.append(p)
        suf_lens.append(len(suf))
        suf_bytes.extend(suf)
        ipa_lens.append(len(ipa))
        ipa_ids.extend(c2i[ch] for ch in ipa)
        prev = wb

    header = MAGIC + struct.pack("<HIH", VERSION, len(items), len(sym_utf8))
    return (
        header
        + sym_utf8
        + bytes(pfx_lens)
        + bytes(suf_lens)
        + bytes(suf_bytes)
        + bytes(ipa_lens)
        + bytes(ipa_ids)
    )


def decode_clex(data: bytes) -> dict[str, str]:
    if len(data) < 12 or data[:4] != MAGIC:
        raise ValueError("Invalid CLEX magic")
    version, count, sym_len = struct.unpack_from("<HIH", data, 4)
    if version != VERSION:
        raise ValueError(f"Unsupported CLEX version: {version}")
    off = 12
    syms = list(data[off : off + sym_len].decode("utf-8"))
    off += sym_len
    pfx_lens = data[off : off + count]
    off += count
    suf_lens = data[off : off + count]
    off += count
    total_suf = sum(suf_lens)
    suf_bytes = data[off : off + total_suf]
    off += total_suf
    ipa_lens = data[off : off + count]
    off += count
    total_ipa = sum(ipa_lens)
    ipa_ids = data[off : off + total_ipa]
    off += total_ipa
    if off != len(data):
        raise ValueError(f"Trailing bytes in CLEX payload: {len(data) - off}")

    out: dict[str, str] = {}
    prev = b""
    s_off = 0
    i_off = 0
    for idx in range(count):
        p = pfx_lens[idx]
        sl = suf_lens[idx]
        il = ipa_lens[idx]
        wb = prev[:p] + suf_bytes[s_off : s_off + sl]
        s_off += sl
        ipa = "".join(syms[b] for b in ipa_ids[i_off : i_off + il])
        i_off += il
        out[wb.decode("utf-8")] = ipa
        prev = wb
    return out


def main() -> None:
    root = pathlib.Path(__file__).resolve().parent.parent
    src = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else root / "demo/data/en_lexicon.json"
    dst = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else root / "demo/data/en_lexicon.clex"

    raw_json = src.read_bytes()
    lex = json.loads(raw_json.decode("utf-8"))
    blob = encode_clex(lex)
    roundtrip = decode_clex(blob)
    if roundtrip != lex:
        raise AssertionError("CLEX round-trip mismatch!")

    dst.write_bytes(blob)
    gz_json = len(gzip.compress(raw_json, 9))
    gz_clex = len(gzip.compress(blob, 9))
    print(
        f"Packed {len(lex):,} entries -> {dst} | "
        f"raw: {len(raw_json)/1024:.1f} KB -> {len(blob)/1024:.1f} KB | "
        f"gzip: {gz_json/1024:.1f} KB -> {gz_clex/1024:.1f} KB "
        f"(-{(gz_json - gz_clex)/1024:.1f} KB, 100% lossless verified)"
    )


if __name__ == "__main__":
    main()
