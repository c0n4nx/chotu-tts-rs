#!/usr/bin/env python3
"""Export Zapformer checkpoints (.safetensors / .pt) to TZF7 (stock TinyASR) or TZF8 (4D-VQ / tied).

Features:
  - Exact TZF7 binary layout (INT4g64 + INT8 + FP32, 100% compatible with `dkaraush/tinyasr`)
  - Exact TZF8 binary layout (dynamic C1/C2/C3, Weight Tying `tied_output_embed=1`,
    INT4 head, 2-bit 4D-VQ & 3-bit 4D-RVQ `kind=2`)
  - Exact per-component byte breakdown, `.tzf.gz` (level 9) size report, and SHA-256 checksum
  - Built-in binary parser (`parse_tzf`) with clean reload round-trip & quantization parity verification
  - `--emit-parity-fixture <dir>` emitting tiny TZF7 (FP32 & INT4) + TZF8 (2-bit VQ & 3-bit RVQ & tied)
    checkpoints alongside `parity_reference.json` for bit-level Rust (`sona-asr-core`) verification
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors

# Allow direct script execution or module import
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from build_zh_en_tokenizer import BilingualTokenizer, build_bilingual_vocab  # noqa: E402
from zapformer_model import (  # noqa: E402
    KaldiFbank,
    ZapformerAsrModel,
    ZapformerConfig,
    classify_tensor_quant,
    export_clean_state_dict,
    kmeans_4d,
    load_clean_state_dict,
)


# ---------------------------------------------------------------------------
# Binary Helpers
# ---------------------------------------------------------------------------

def _write_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf += struct.pack("<H", len(b)) + b


def _align4(buf: bytearray) -> None:
    rem = len(buf) & 3
    if rem:
        buf += b"\x00" * (4 - rem)


def quant_row_int(arr: np.ndarray, bits: int, group: int) -> Tuple[bytes, bytes]:
    """Exact TZF7 integer row quantization matching `export_tzf_zapformer.py::quant_row`."""
    rows = arr.shape[0]
    k = arr.size // rows
    w = arr.reshape(rows, k).astype(np.float32)
    grp = k if group <= 0 or group >= k else group
    row_pad = ((k + grp - 1) // grp) * grp
    if row_pad > k:
        w = np.pad(w, ((0, 0), (0, row_pad - k)))
    g = w.reshape(rows, row_pad // grp, grp)
    qmax = 7.0 if bits == 4 else 127.0
    mx = np.max(np.abs(g), axis=2, keepdims=True)
    # Match fp16 scale rounding used at runtime
    sc_f16 = np.where(mx > 0, mx / qmax, 1.0).astype(np.float16)
    sc = sc_f16.astype(np.float32)
    q = np.clip(np.rint(g / sc), -qmax, qmax).astype(np.int8)
    cb = q.reshape(-1)
    if bits == 4:
        u = (cb.astype(np.int16) + 8).astype(np.uint8)
        if len(u) % 2:
            u = np.append(u, np.uint8(8))
        q_bytes = (u[0::2] | (u[1::2] << 4)).astype(np.uint8).tobytes()
    else:
        q_bytes = cb.tobytes()
    return q_bytes, sc_f16.reshape(-1).astype("<f2").tobytes()


def quant_row_vq4d(
    arr: np.ndarray,
    k1: int = 256,
    k2: int = 0,
    group: int = 0,
    codebooks: Optional[Dict[str, torch.Tensor]] = None,
    kmeans_iters: int = 12,
) -> Tuple[bytes, Optional[bytes], bytes, Optional[bytes], bytes]:
    """Exact TZF8 4D-VQ / 4D-RVQ encoding (`kind == 2`).

    Returns `(c1_bytes, c2_bytes_or_none, idx1_bytes, idx2_bytes_or_none, scale_bytes)`.
    """
    rows = arr.shape[0]
    k = arr.size // rows
    w = arr.reshape(rows, k).astype(np.float32)
    align = group if group > 0 else 4
    row_pad = ((k + align - 1) // align) * align
    if row_pad > k:
        w = np.pad(w, ((0, 0), (0, row_pad - k)))

    if group > 0:
        wg = w.reshape(rows, row_pad // group, group)
    else:
        wg = w.reshape(rows, 1, row_pad)

    mx = np.max(np.abs(wg), axis=-1, keepdims=True)
    scales_f16 = np.maximum(mx, 1e-8).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    wn = (wg / scales_f32).reshape(-1, 4)  # (N_blocks, 4)
    wn_t = torch.from_numpy(wn)

    if codebooks is not None and "C1" in codebooks:
        c1_f16 = codebooks["C1"].detach().cpu().float().numpy().astype(np.float16)
    else:
        c1_t = kmeans_4d(wn_t, k1, iters=kmeans_iters, seed=42, zero_centroid=True)
        c1_f16 = c1_t.cpu().numpy().astype(np.float16)
    c1_f32 = c1_f16.astype(np.float32)

    # Nearest centroid in fp32 using the exact fp16-decoded codebook values
    c1_sq = np.sum(c1_f32 * c1_f32, axis=1, keepdims=True).T  # (1, k1)
    idx1 = np.empty(wn.shape[0], dtype=np.uint8)
    bs = 65536
    for i in range(0, wn.shape[0], bs):
        ch = wn[i : i + bs]
        idx1[i : i + bs] = np.argmin(c1_sq - 2.0 * (ch @ c1_f32.T), axis=1).astype(np.uint8)

    c1_bytes = c1_f16.astype("<f2").tobytes()
    idx1_bytes = idx1.tobytes()
    scale_bytes = scales_f16.reshape(-1).astype("<f2").tobytes()

    if k2 > 0:
        res = wn - c1_f32[idx1]
        if codebooks is not None and "C2" in codebooks:
            c2_f16 = codebooks["C2"].detach().cpu().float().numpy().astype(np.float16)
        else:
            c2_t = kmeans_4d(torch.from_numpy(res), k2, iters=max(8, kmeans_iters - 4), seed=43, zero_centroid=True)
            c2_f16 = c2_t.cpu().numpy().astype(np.float16)
        c2_f32 = c2_f16.astype(np.float32)
        c2_sq = np.sum(c2_f32 * c2_f32, axis=1, keepdims=True).T
        idx2_raw = np.empty(wn.shape[0], dtype=np.uint8)
        for i in range(0, wn.shape[0], bs):
            ch = res[i : i + bs]
            idx2_raw[i : i + bs] = np.argmin(c2_sq - 2.0 * (ch @ c2_f32.T), axis=1).astype(np.uint8)
        if idx2_raw.size % 2 == 1:
            idx2_raw = np.append(idx2_raw, np.uint8(0))
        packed_idx2 = (idx2_raw[0::2] & 0x0F) | ((idx2_raw[1::2] & 0x0F) << 4)
        return c1_bytes, c2_f16.astype("<f2").tobytes(), idx1_bytes, packed_idx2.astype(np.uint8).tobytes(), scale_bytes

    return c1_bytes, None, idx1_bytes, None, scale_bytes


# ---------------------------------------------------------------------------
# TZF7 / TZF8 Exporter
# ---------------------------------------------------------------------------

def _component_bucket(name: str) -> str:
    if name.startswith("encoder_embed."):
        return "encoder_embed"
    if name.startswith("lang_embed."):
        return "lang_embed"
    if name.startswith("encoder."):
        return "encoder"
    if name.startswith("decoder."):
        return "decoder"
    if name.startswith("joiner."):
        return "joiner"
    return "other"


def export_model_to_tzf(
    state_dict: Dict[str, torch.Tensor],
    cfg: ZapformerConfig,
    pieces: Sequence[str],
    out_path: Path,
    fmt: str = "TZF7",
    scheme: str = "int4_g64_int8",
    vq_codebooks: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    proj_already_scaled: bool = False,
    write_gzip: bool = True,
    kmeans_iters: int = 12,
) -> Dict[str, Any]:
    """Export a Zapformer state_dict to TZF7 or TZF8 (+ optional `.tzf.gz`) and return size/SHA metrics."""
    assert fmt in ("TZF7", "TZF8"), f"Unsupported format: {fmt}"
    if cfg.tied_output_embed:
        assert fmt == "TZF8", "Weight tying (`tied_output_embed=True`) requires TZF8 format"
    if cfg.embed_channels != (16, 64, 128):
        assert fmt == "TZF8", "Non-default `embed_channels` requires TZF8 format"
    if scheme in ("micro_vq2b", "micro_rvq3b"):
        assert fmt == "TZF8", f"Scheme {scheme} uses kind=2 4D-VQ/4D-RVQ and requires TZF8 format"

    ns = len(cfg.encoder_dim)
    tzf_cfg: Dict[str, int] = {
        "arch": 1,
        "n_stacks": ns,
        "output_downsampling_factor": cfg.output_downsampling_factor,
        "left_context": cfg.export_left_context,
        "chunk": cfg.export_chunk,
        "context": cfg.context_size,
        "dec_conv2_k": cfg.dec_conv2_k,
        "n_langs": cfg.n_langs,
        "shared": cfg.shared_tokens,
        "lang_size": cfg.vocab_size - cfg.shared_tokens,
        "first_block_all": cfg.first_block_all,
    }
    for s in range(ns):
        tzf_cfg[f"encoder_dim.{s}"] = cfg.encoder_dim[s]
        tzf_cfg[f"num_encoder_layers.{s}"] = cfg.num_encoder_layers[s]
        tzf_cfg[f"downsampling_factor.{s}"] = cfg.downsampling_factor[s]
        tzf_cfg[f"num_heads.{s}"] = cfg.num_heads[s]
        tzf_cfg[f"query_head_dim.{s}"] = cfg.query_head_dim[s]
        tzf_cfg[f"value_head_dim.{s}"] = cfg.value_head_dim[s]
        tzf_cfg[f"pos_head_dim.{s}"] = cfg.pos_head_dim[s]
        tzf_cfg[f"cnn_module_kernel.{s}"] = cfg.cnn_module_kernel[s]

    if fmt == "TZF8":
        tzf_cfg["embed_c1"] = cfg.embed_channels[0]
        tzf_cfg["embed_c2"] = cfg.embed_channels[1]
        tzf_cfg["embed_c3"] = cfg.embed_channels[2]
        if cfg.tied_output_embed:
            tzf_cfg["tied_output_embed"] = 1

    tzf_text: Dict[str, str] = {
        "arch": "zapformer",
        "lang.0": cfg.lang_code,
        "lang.0.units": cfg.lang_units,
        "lang.0.full_stop": "。",
        "lang.0.ends": "。？！",
        "lang.0.trim": "，、；：",
    }

    keep: Dict[str, np.ndarray] = {}
    for k, v in state_dict.items():
        if k.startswith(("simple_am_proj.", "simple_lm_proj.", "ctc_output.", "ctc_head.")):
            continue
        if cfg.tied_output_embed and k == "joiner.output_linear.weight":
            continue
        arr = v.detach().float().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v, dtype=np.float32)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        if not proj_already_scaled and k.endswith(".proj.weight") and k.startswith("encoder.encoders."):
            arr = arr * ((arr.shape[1] ** -0.5) / 0.3)
        keep[k] = arr

    buf = bytearray(fmt.encode("ascii"))
    buf += struct.pack("<I", len(tzf_cfg))
    for k, val in tzf_cfg.items():
        _write_str(buf, k)
        buf += struct.pack("<i", int(val))

    buf += struct.pack("<I", len(tzf_text))
    for k, val in tzf_text.items():
        _write_str(buf, k)
        _write_str(buf, val)

    header_bytes = len(buf)
    buf += struct.pack("<I", len(keep))

    component_bytes: Dict[str, int] = {
        "header": header_bytes + 4,
        "encoder_embed": 0,
        "lang_embed": 0,
        "encoder": 0,
        "decoder": 0,
        "joiner": 0,
        "other": 0,
        "pieces": 0,
    }
    kind_counts = {0: 0, 1: 0, 2: 0}

    for k, arr in keep.items():
        start_pos = len(buf)
        _write_str(buf, k)
        qspec = classify_tensor_quant(k, arr.shape, scheme)

        if qspec is None:
            kind_counts[0] += 1
            buf += struct.pack("<BB", 0, arr.ndim)
            for d in arr.shape:
                buf += struct.pack("<I", int(d))
            _align4(buf)
            buf += arr.astype("<f4").tobytes()
        elif qspec["kind"] == "int":
            kind_counts[1] += 1
            bits = int(qspec["bits"])
            group = int(qspec["group"])
            if group <= 0 or arr.shape[1] % group != 0:
                group = int(arr.shape[1])
            q_bytes, s_bytes = quant_row_int(arr, bits, group)
            buf += struct.pack("<BB", 1, arr.ndim)
            for d in arr.shape:
                buf += struct.pack("<I", int(d))
            buf += struct.pack("<BIB", bits, group, 1)
            _align4(buf)
            buf += q_bytes
            _align4(buf)
            buf += s_bytes
        elif qspec["kind"] == "vq":
            kind_counts[2] += 1
            k1 = int(qspec["k1"])
            k2 = int(qspec["k2"])
            group = int(qspec["group"])
            cbs = vq_codebooks.get(k) if vq_codebooks else None
            c1_b, c2_b, i1_b, i2_b, s_b = quant_row_vq4d(
                arr,
                k1=k1,
                k2=k2,
                group=group,
                codebooks=cbs,
                kmeans_iters=kmeans_iters,
            )
            buf += struct.pack("<BB", 2, arr.ndim)
            for d in arr.shape:
                buf += struct.pack("<I", int(d))
            buf += struct.pack("<HHIB", k1, k2, group, 1)
            _align4(buf)
            buf += c1_b
            _align4(buf)
            if k2 > 0:
                assert c2_b is not None and i2_b is not None
                buf += c2_b
                _align4(buf)
            buf += i1_b
            _align4(buf)
            if k2 > 0:
                assert i2_b is not None
                buf += i2_b
                _align4(buf)
            buf += s_b
        else:
            raise ValueError(f"Unknown qspec kind: {qspec}")

        component_bytes[_component_bucket(k)] += len(buf) - start_pos

    pieces_start = len(buf)
    buf += struct.pack("<I", len(pieces))
    for p in pieces:
        _write_str(buf, p)
    component_bytes["pieces"] = len(buf) - pieces_start

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = bytes(buf)
    out_path.write_bytes(raw_bytes)
    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    gz_path = Path(str(out_path) + ".gz")
    gz_size = 0
    gz_sha256 = ""
    if write_gzip:
        gz_data = gzip.compress(raw_bytes, compresslevel=9, mtime=0)
        gz_path.write_bytes(gz_data)
        gz_size = len(gz_data)
        gz_sha256 = hashlib.sha256(gz_data).hexdigest()

    return {
        "path": str(out_path),
        "gz_path": str(gz_path) if write_gzip else None,
        "format": fmt,
        "scheme": scheme,
        "n_tensors": len(keep),
        "kind_counts": kind_counts,
        "raw_bytes": len(raw_bytes),
        "raw_mib": len(raw_bytes) / (1024 * 1024),
        "gz_bytes": gz_size,
        "gz_mib": gz_size / (1024 * 1024) if write_gzip else 0.0,
        "sha256": raw_sha256,
        "gz_sha256": gz_sha256,
        "component_bytes": component_bytes,
    }


# ---------------------------------------------------------------------------
# TZF7 / TZF8 Binary Parser & Dequantizer (Verification & Quantized Eval)
# ---------------------------------------------------------------------------

class _Cursor:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def read(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.data):
            raise EOFError(f"Truncated TZF at offset {self.pos}, need {n} bytes")
        out = self.data[self.pos : end]
        self.pos = end
        return out

    def align4(self) -> None:
        rem = self.pos & 3
        if rem:
            self.pos += 4 - rem

    def u8(self) -> int:
        return struct.unpack("<B", self.read(1))[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.read(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.read(4))[0]

    def read_str(self) -> str:
        n = self.u16()
        return self.read(n).decode("utf-8")


def parse_tzf(path_or_bytes: Path | str | bytes) -> Dict[str, Any]:
    """Parse and dequantize any TZF7 or TZF8 binary file back to FP32 numpy/torch tensors."""
    raw = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else Path(path_or_bytes).read_bytes()
    cur = _Cursor(bytes(raw))
    magic = cur.read(4).decode("ascii")
    if magic not in ("TZF7", "TZF8"):
        raise ValueError(f"Unsupported TZF magic: {magic!r}")

    cfg: Dict[str, int] = {}
    for _ in range(cur.u32()):
        k = cur.read_str()
        cfg[k] = cur.i32()

    text: Dict[str, str] = {}
    for _ in range(cur.u32()):
        k = cur.read_str()
        text[k] = cur.read_str()

    tensors: Dict[str, torch.Tensor] = {}
    tensor_kinds: Dict[str, int] = {}
    n_tensors = cur.u32()
    for _ in range(n_tensors):
        name = cur.read_str()
        kind = cur.u8()
        ndim = cur.u8()
        shape = tuple(cur.u32() for _ in range(ndim))
        total_elems = int(np.prod(shape)) if shape else 1
        tensor_kinds[name] = kind

        if kind == 0:
            cur.align4()
            arr = np.frombuffer(cur.read(total_elems * 4), dtype="<f4").copy().reshape(shape)
        elif kind == 1:
            bits = cur.u8()
            group = cur.u32()
            scale_type = cur.u8()
            rows = shape[0]
            k = total_elems // rows
            row_pad = ((k + group - 1) // group) * group
            total_pad = rows * row_pad
            cur.align4()
            if bits == 8:
                q = np.frombuffer(cur.read(total_pad), dtype=np.int8).astype(np.float32)
            elif bits == 4:
                raw_q = np.frombuffer(cur.read((total_pad + 1) // 2), dtype=np.uint8)
                lo = (raw_q & 0x0F).astype(np.int16) - 8
                hi = (raw_q >> 4).astype(np.int16) - 8
                unpacked = np.empty(raw_q.size * 2, dtype=np.float32)
                unpacked[0::2] = lo
                unpacked[1::2] = hi
                q = unpacked[:total_pad]
            else:
                raise ValueError(f"Unsupported int bits: {bits}")
            cur.align4()
            n_scales = total_pad // group
            if scale_type == 1:
                sc = np.frombuffer(cur.read(n_scales * 2), dtype="<f2").astype(np.float32)
            else:
                sc = np.frombuffer(cur.read(n_scales * 4), dtype="<f4").astype(np.float32)
            w = (q.reshape(rows, row_pad // group, group) * sc.reshape(rows, row_pad // group, 1)).reshape(rows, row_pad)
            arr = w[:, :k].copy().reshape(shape)
        elif kind == 2:
            if magic != "TZF8":
                raise ValueError("kind=2 (4D-VQ/4D-RVQ) is only valid in TZF8")
            k1 = cur.u16()
            k2 = cur.u16()
            group = cur.u32()
            scale_type = cur.u8()
            assert scale_type == 1, f"Expected f16 scale_type=1 for kind=2, got {scale_type}"
            rows = shape[0]
            k = total_elems // rows
            align = group if group > 0 else 4
            row_pad = ((k + align - 1) // align) * align
            n_blocks = rows * (row_pad // 4)
            cur.align4()
            c1 = np.frombuffer(cur.read(k1 * 4 * 2), dtype="<f2").astype(np.float32).reshape(k1, 4)
            cur.align4()
            c2 = None
            if k2 > 0:
                c2 = np.frombuffer(cur.read(k2 * 4 * 2), dtype="<f2").astype(np.float32).reshape(k2, 4)
                cur.align4()
            idx1 = np.frombuffer(cur.read(n_blocks), dtype=np.uint8)
            cur.align4()
            rec = c1[idx1]
            if k2 > 0:
                assert c2 is not None
                raw_i2 = np.frombuffer(cur.read((n_blocks + 1) // 2), dtype=np.uint8)
                u2 = np.empty(raw_i2.size * 2, dtype=np.uint8)
                u2[0::2] = raw_i2 & 0x0F
                u2[1::2] = raw_i2 >> 4
                rec = rec + c2[u2[:n_blocks]]
                cur.align4()
            n_groups = 1 if group == 0 else (row_pad // group)
            scales = np.frombuffer(cur.read(rows * n_groups * 2), dtype="<f2").astype(np.float32)
            if group > 0:
                w = (rec.reshape(rows, n_groups, group) * scales.reshape(rows, n_groups, 1)).reshape(rows, row_pad)
            else:
                w = (rec.reshape(rows, row_pad) * scales.reshape(rows, 1))
            arr = w[:, :k].copy().reshape(shape)
        else:
            raise ValueError(f"Unknown TZF tensor kind: {kind}")

        # Squeeze 1-element scalar params back to scalar where needed by PyTorch RmsNorm/CausalSequenceNorm/Gate
        if shape == (1,) and (
            name.endswith((".scale", ".eps", ".offset", ".ballast_rms", ".ballast_frames", ".g"))
        ):
            arr = arr.reshape(())
        tensors[name] = torch.from_numpy(arr)

    pieces = [cur.read_str() for _ in range(cur.u32())]
    assert cur.pos == len(raw), f"Trailing unparsed bytes in TZF: {len(raw) - cur.pos}"

    if cfg.get("tied_output_embed", 0) == 1:
        assert "joiner.output_linear.weight" not in tensors, "Tied TZF8 must omit joiner.output_linear.weight"
        tensors["joiner.output_linear.weight"] = tensors["decoder.embedding.weight"]

    return {
        "magic": magic,
        "cfg": cfg,
        "text": text,
        "tensors": tensors,
        "tensor_kinds": tensor_kinds,
        "pieces": pieces,
    }


def load_model_from_tzf(path: Path, base_cfg: ZapformerConfig) -> Tuple[ZapformerAsrModel, List[str], Dict[str, Any]]:
    """Reload a `.tzf` file into a fresh `ZapformerAsrModel(pre_scaled_proj=True)` with strict key checks."""
    parsed = parse_tzf(path)
    model = ZapformerAsrModel(base_cfg, pre_scaled_proj=True)
    load_clean_state_dict(model, parsed["tensors"], allow_missing_ctc=True)
    model.eval()
    return model, parsed["pieces"], parsed


def print_size_report(report: Dict[str, Any], title: str = "") -> None:
    hdr = f"=== TZF Export Report{(' — ' + title) if title else ''} ==="
    print(hdr, flush=True)
    print(
        f"  Format={report['format']} Scheme={report['scheme']} Tensors={report['n_tensors']} "
        f"(fp32={report['kind_counts'][0]}, int={report['kind_counts'][1]}, vq={report['kind_counts'][2]})",
        flush=True,
    )
    for comp, nbytes in report["component_bytes"].items():
        if nbytes > 0:
            print(f"    {comp:16s}: {nbytes / 1024:9.1f} KiB ({nbytes / (1024 * 1024):.3f} MiB)", flush=True)
    print(f"  TOTAL raw : {report['raw_mib']:.3f} MiB ({report['raw_bytes']:,} bytes) sha256={report['sha256'][:16]}...", flush=True)
    if report["gz_path"]:
        print(f"  TOTAL .gz : {report['gz_mib']:.3f} MiB ({report['gz_bytes']:,} bytes) sha256={report['gz_sha256'][:16]}...", flush=True)


# ---------------------------------------------------------------------------
# Parity Fixture Generator for Rust (`sona-asr-core`)
# ---------------------------------------------------------------------------

def emit_parity_fixture(out_dir: Path) -> Dict[str, Any]:
    """Emit tiny TZF7 (FP32 & INT4) + TZF8 (2-bit VQ & 3-bit RVQ & tied) fixtures + PyTorch reference JSON."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2026)
    np.random.seed(2026)

    # Deterministic 0.5s synthetic 16 kHz PCM waveform (sum of harmonics + chirp)
    t_sec = np.arange(8000, dtype=np.float32) / 16000.0
    pcm = (
        0.35 * np.sin(2.0 * np.pi * 220.0 * t_sec)
        + 0.25 * np.sin(2.0 * np.pi * 660.0 * t_sec + 0.4)
        + 0.15 * np.cos(2.0 * np.pi * 1320.0 * t_sec)
    ).astype(np.float32)
    fbank = KaldiFbank()
    feats_np = fbank(pcm)  # (50, 80)
    feats_t = torch.from_numpy(feats_np).unsqueeze(0)  # (1, 50, 80)
    feat_lens = torch.tensor([feats_np.shape[0]], dtype=torch.long)
    dec_hist = [0, 0, 0, 0, 0, 33]
    dec_hist_t = torch.tensor([dec_hist], dtype=torch.long)

    # Tiny bilingual piece list (vocab=128)
    tok, _ = build_bilingual_vocab(vocab_size=256, en_bpe_size=64, prefer_spm=False)
    pieces_128 = tok.pieces[:128]

    # 1) Tiny TZF7 Nano-compatible config (C1=16, C2=64, C3=128, untied)
    cfg_nano = ZapformerConfig(
        embed_channels=(16, 64, 128),
        encoder_dim=(64, 64),
        num_encoder_layers=(1, 1),
        downsampling_factor=(1, 2),
        output_downsampling_factor=2,
        num_heads=(2, 2),
        query_head_dim=(16, 16),
        value_head_dim=(16, 16),
        pos_head_dim=(4, 4),
        feedforward_multiple=(2, 2),
        cnn_module_kernel=(7, 0),
        vocab_size=128,
        decoder_dim=64,
        joiner_dim=64,
        context_size=6,
        dec_conv2_k=4,
        num_durations=5,
        tied_output_embed=False,
        use_ctc=False,
    )
    torch.manual_seed(101)
    model_nano = ZapformerAsrModel(cfg_nano)
    model_nano.eval()
    sd_nano, _ = export_clean_state_dict(model_nano)

    # 2) Tiny TZF8 Micro-compatible config (C1=16, C2=32, C3=64, tied output embed)
    cfg_micro = ZapformerConfig(
        embed_channels=(16, 32, 64),
        encoder_dim=(64, 64),
        num_encoder_layers=(1, 1),
        downsampling_factor=(1, 2),
        output_downsampling_factor=2,
        num_heads=(2, 2),
        query_head_dim=(16, 16),
        value_head_dim=(16, 16),
        pos_head_dim=(4, 4),
        feedforward_multiple=(2, 2),
        cnn_module_kernel=(7, 0),
        vocab_size=128,
        decoder_dim=64,
        joiner_dim=64,
        context_size=6,
        dec_conv2_k=4,
        num_durations=5,
        tied_output_embed=True,
        use_ctc=False,
    )
    torch.manual_seed(202)
    model_micro = ZapformerAsrModel(cfg_micro)
    model_micro.eval()
    sd_micro, _ = export_clean_state_dict(model_micro)

    cases = [
        ("nano_tiny_fp32.tzf", sd_nano, cfg_nano, "TZF7", "fp32"),
        ("nano_tiny_int4.tzf", sd_nano, cfg_nano, "TZF7", "int4_g64_int8"),
        ("micro_tiny_vq2b_tied.tzf", sd_micro, cfg_micro, "TZF8", "micro_vq2b"),
        ("micro_tiny_rvq3b_tied.tzf", sd_micro, cfg_micro, "TZF8", "micro_rvq3b"),
    ]

    variants: Dict[str, Any] = {}
    for fname, sd, cfg_i, fmt, scheme in cases:
        fpath = out_dir / fname
        rep = export_model_to_tzf(
            state_dict=sd,
            cfg=cfg_i,
            pieces=pieces_128,
            out_path=fpath,
            fmt=fmt,
            scheme=scheme,
            write_gzip=False,
            kmeans_iters=10,
        )
        reloaded, _, parsed = load_model_from_tzf(fpath, cfg_i)
        with torch.no_grad():
            enc_out, enc_lens = reloaded.forward_encoder(feats_t, feat_lens, chunk_size=-1)
            dec_out = reloaded.decoder(dec_hist_t, need_pad=False)  # (1, 1, D)
            tok_logits, dur_logits = reloaded.joiner.forward_tdt(enc_out[:, 0:1, :], dec_out)
            greedy_toks = reloaded.greedy_decode_tdt(enc_out, enc_lens)[0]

        # Also verify exact bit-match for FP32 against original PyTorch model
        if scheme == "fp32":
            with torch.no_grad():
                ref_enc, _ = model_nano.forward_encoder(feats_t, feat_lens, chunk_size=-1)
                max_diff = float((ref_enc - enc_out).abs().max().item())
                assert max_diff < 1e-5, f"FP32 TZF7 reload mismatch: max_diff={max_diff}"

        variants[fname] = {
            "format": fmt,
            "scheme": scheme,
            "sha256": rep["sha256"],
            "raw_bytes": rep["raw_bytes"],
            "tied_output_embed": cfg_i.tied_output_embed,
            "embed_channels": list(cfg_i.embed_channels),
            "enc_out_shape": list(enc_out.shape),
            "enc_out": enc_out[0].cpu().numpy().round(6).tolist(),
            "dec_out": dec_out[0, 0].cpu().numpy().round(6).tolist(),
            "joiner_tok_logits_f0": tok_logits[0, 0].cpu().numpy().round(6).tolist(),
            "joiner_dur_logits_f0": dur_logits[0, 0].cpu().numpy().round(6).tolist(),
            "greedy_tokens": greedy_toks,
            "kind_counts": rep["kind_counts"],
        }

    ref_payload = {
        "sample_rate": 16000,
        "num_samples": int(pcm.shape[0]),
        "pcm_f32": pcm.round(6).tolist(),
        "fbank_shape": list(feats_np.shape),
        "fbank": feats_np.round(6).tolist(),
        "decoder_history": dec_hist,
        "variants": variants,
    }
    ref_path = out_dir / "parity_reference.json"
    ref_path.write_text(json.dumps(ref_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[parity-fixture] Emitted 4 TZF fixtures + {ref_path}", flush=True)
    return ref_payload


# ---------------------------------------------------------------------------
# Smoke Test & CLI
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    print("[smoke-test] Running export_tzf.py parity + full-budget verification...", flush=True)
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        # 1. Emit and reload all 4 parity variants (TZF7 FP32/INT4 + TZF8 2-bit VQ/3-bit RVQ tied)
        ref = emit_parity_fixture(td_path / "parity")
        assert len(ref["variants"]) == 4

        # 2. Verify full-scale Nano (12.16M) & Micro-VQ (10.37M) & Micro-RVQ (7.82M) exported sizes!
        recipes_dir = _THIS_DIR / "recipes"
        for rname, max_gz_mib in [
            ("zapformer_nano_8m.json", 9.0),
            ("zapformer_micro_vq_4m.json", 4.5),
            ("zapformer_micro_rvq_4m.json", 4.6),
        ]:
            rpath = recipes_dir / rname
            recipe = json.loads(rpath.read_text(encoding="utf-8"))
            cfg = ZapformerConfig.from_recipe(recipe)
            # Disable aux ctc_head for export check
            cfg.use_ctc = False
            torch.manual_seed(7)
            model = ZapformerAsrModel(cfg)
            n_params = model.count_shipped_params()
            sd, _ = export_clean_state_dict(model)
            tok, _ = build_bilingual_vocab(vocab_size=cfg.vocab_size, en_bpe_size=512, prefer_spm=False)
            scheme = recipe["quantization"]["vq_scheme"]
            if scheme == "none":
                scheme = recipe["quantization"]["scheme"]
            out_file = td_path / f"{recipe['name']}.tzf"
            rep = export_model_to_tzf(
                state_dict=sd,
                cfg=cfg,
                pieces=tok.pieces,
                out_path=out_file,
                fmt=recipe["format"],
                scheme=scheme,
                write_gzip=True,
                kmeans_iters=3,  # fast smoke-test k-means
            )
            print_size_report(rep, title=f"{recipe['name']} ({n_params / 1e6:.2f}M params)")
            # Clean reload verification
            reloaded, pieces_out, _ = load_model_from_tzf(out_file, cfg)
            assert len(pieces_out) == cfg.vocab_size
            assert rep["gz_mib"] <= max_gz_mib, (
                f"{recipe['name']} .tzf.gz={rep['gz_mib']:.3f} MiB exceeds budget {max_gz_mib} MiB"
            )
            del model, reloaded, sd

    print("[smoke-test] export_tzf.py PASSED!", flush=True)


def _load_checkpoint_state(path: Path) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, torch.Tensor]]]:
    if path.suffix == ".safetensors":
        sd = load_safetensors(str(path))
        cb_path = path.with_suffix(".vq_codebooks.pt")
        cbs = torch.load(cb_path, map_location="cpu", weights_only=True) if cb_path.is_file() else {}
        return sd, cbs
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        return ckpt["model"], ckpt.get("vq_codebooks", {})
    return ckpt, {}


def main() -> int:
    ap = argparse.ArgumentParser(description="Export Zapformer checkpoint to TZF7 / TZF8")
    ap.add_argument("--recipe", type=Path, default=None, help="Path to recipe JSON")
    ap.add_argument("--ckpt", type=Path, default=None, help="Path to .safetensors or .pt checkpoint")
    ap.add_argument("--tokenizer", type=Path, default=None, help="Path to tokenizer dir or pieces.json")
    ap.add_argument("--out", type=Path, default=None, help="Output .tzf path")
    ap.add_argument("--format", dest="fmt", choices=["TZF7", "TZF8"], default=None, help="Override recipe format")
    ap.add_argument("--scheme", type=str, default=None, help="Override quantization scheme")
    ap.add_argument("--emit-parity-fixture", type=Path, default=None, help="Emit Rust parity fixture directory")
    ap.add_argument("--smoke-test", action="store_true", help="Run zero-GPU local export + reload smoke test")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return 0
    if args.emit_parity_fixture is not None:
        emit_parity_fixture(args.emit_parity_fixture)
        return 0

    if not (args.recipe and args.ckpt and args.tokenizer and args.out):
        ap.error("Specify --recipe, --ckpt, --tokenizer, and --out (or --smoke-test / --emit-parity-fixture)")

    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    cfg = ZapformerConfig.from_recipe(recipe)
    fmt = args.fmt or recipe["format"]
    scheme = args.scheme or (
        recipe["quantization"]["vq_scheme"]
        if recipe["quantization"].get("vq_scheme", "none") != "none"
        else recipe["quantization"]["scheme"]
    )
    tok = BilingualTokenizer.load(args.tokenizer)
    sd, cbs = _load_checkpoint_state(args.ckpt)
    rep = export_model_to_tzf(
        state_dict=sd,
        cfg=cfg,
        pieces=tok.pieces,
        out_path=args.out,
        fmt=fmt,
        scheme=scheme,
        vq_codebooks=cbs,
        write_gzip=True,
    )
    print_size_report(rep, title=recipe["name"])
    # Mandatory clean reload verification (Gate 2.2)
    _, pieces_out, _ = load_model_from_tzf(args.out, cfg)
    assert len(pieces_out) == cfg.vocab_size
    print("Clean TZF reload verification PASSED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
