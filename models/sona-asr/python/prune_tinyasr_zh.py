#!/usr/bin/env python3
"""Prune & compress TelegramMessenger/TinyASR `zh` (Zipformer v9a, 67.2M) into a compact TZF8 archive.

Zero-training compression pipeline:
  1. Drops the dead Traditional Chinese (`zh-Hant`) alias block (7,168 zero rows) and all 1,784
     Traditional-only (`lang.1.own`) tokens -> 5,416 clean `zh-Hans` + inline English BPE + punct tokens.
  2. Compresses large 2D encoder/decoder/joiner matrices with TZF8 3-bit 4D-RVQ (`rvq3b`, k1=256 k2=16,
     ~26 MiB raw / ~21 MiB gzipped, lossless on zh/en/code-switch), 2-bit enc + 3-bit dec/join (`mixed23b`,
     ~20 MiB raw / ~16.5 MiB gzipped), or INT4g64 (`int4g64`).
  3. Writes a `TZF8` binary + `.tzf.gz` directly runnable by `sona-asr-core` (pure-Rust WASM SIMD128).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from zapformer_model import kmeans_4d  # noqa: E402


@torch.no_grad()
def encode_vq4(w: torch.Tensor, k1: int = 256, k2: int = 16, group: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Encode 2D+ weight tensor into TZF8 kind=2 4D-VQ (`k2=0`) or 4D-RVQ (`k2=16`) payloads."""
    rows = w.shape[0]
    x = w.reshape(rows, -1).float()
    cols = x.shape[1]
    align_unit = 4 if group == 0 else group
    pad = (-cols) % align_unit
    if pad:
        x = F.pad(x, (0, pad))
    row_pad = x.shape[1]

    if group == 0:
        scales = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12).half()
        xn = (x / scales.float()).reshape(-1, 4)
        scales_f16 = scales.reshape(-1).cpu().numpy()
    else:
        xg = x.reshape(rows, row_pad // group, group)
        scales = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12).half()
        xn = (xg / scales.float()).reshape(-1, 4)
        scales_f16 = scales.reshape(-1).cpu().numpy()

    c1 = kmeans_4d(xn, k1, iters=15, seed=42, zero_centroid=True).half()
    c1_f = c1.float()
    c1_sq = (c1_f * c1_f).sum(dim=1).unsqueeze(0)
    n_blk = xn.shape[0]
    idx1 = torch.empty(n_blk, dtype=torch.uint8)
    recon = torch.empty_like(xn)
    for s in range(0, n_blk, 65536):
        e = min(n_blk, s + 65536)
        a = (c1_sq - 2.0 * (xn[s:e] @ c1_f.t())).argmin(dim=1)
        idx1[s:e] = a.to(torch.uint8)
        recon[s:e] = c1_f[a]

    if k2 > 0:
        res = xn - recon
        c2 = kmeans_4d(res, k2, iters=12, seed=43, zero_centroid=False).half()
        c2_f = c2.float()
        c2_sq = (c2_f * c2_f).sum(dim=1).unsqueeze(0)
        idx2_u8 = torch.empty(n_blk, dtype=torch.uint8)
        for s in range(0, n_blk, 65536):
            e = min(n_blk, s + 65536)
            a2 = (c2_sq - 2.0 * (res[s:e] @ c2_f.t())).argmin(dim=1)
            idx2_u8[s:e] = a2.to(torch.uint8)
        # Pack two 4-bit residual indices per byte (low nibble first)
        u = idx2_u8.cpu().numpy()
        if len(u) % 2:
            u = np.append(u, np.uint8(0))
        idx2_packed = (u[0::2] | (u[1::2] << 4)).astype(np.uint8)
        c2_np = c2.cpu().numpy().astype(np.float16)
    else:
        c2_np = np.zeros((0, 4), dtype=np.float16)
        idx2_packed = np.zeros((0,), dtype=np.uint8)

    return (
        c1.cpu().numpy().astype(np.float16),
        c2_np,
        idx1.cpu().numpy().astype(np.uint8),
        idx2_packed,
        scales_f16.astype(np.float16),
        group,
    )


def encode_int_quant(w: torch.Tensor, bits: int, group: int) -> Tuple[bytes, bytes, int, int]:
    qmax = float((1 << (bits - 1)) - 1)
    rows = w.shape[0]
    x = w.reshape(rows, -1).float()
    cols = x.shape[1]
    grp = cols if group <= 0 or group >= cols else group
    scale_type = 1 if group > 0 and group < cols else 0
    pad = (-cols) % grp
    if pad:
        x = F.pad(x, (0, pad))
    xg = x.reshape(rows, -1, grp)
    if scale_type == 1:
        s = (xg.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-12).half()
        c = (xg / s.float()).round().clamp(-qmax, qmax).to(torch.int8).reshape(-1).cpu().numpy()
        sb = s.reshape(-1).cpu().numpy().astype(np.float16).tobytes()
    else:
        s = (xg.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-12)
        c = (xg / s).round().clamp(-qmax, qmax).to(torch.int8).reshape(-1).cpu().numpy()
        sb = s.reshape(-1).cpu().numpy().astype(np.float32).tobytes()

    if bits == 4:
        u = (c.astype(np.int16) + 8).astype(np.uint8)
        if len(u) % 2:
            u = np.append(u, np.uint8(0))
        qb = (u[0::2] | (u[1::2] << 4)).astype(np.uint8).tobytes()
    else:
        qb = c.astype(np.int8).tobytes()
    return qb, sb, grp, scale_type


def prune_and_export(out_path: Path, scheme: str = "rvq3b", write_gzip: bool = True) -> Dict[str, float]:
    from huggingface_hub import hf_hub_download  # type: ignore
    from safetensors.torch import load_file  # type: ignore

    t0 = time.time()
    repo = "TelegramMessenger/TinyASR"
    rc_full = json.loads(Path(hf_hub_download(repo, "checkpoints/float32/zh/runtime_config.json")).read_text())
    toks_full: List[str] = json.loads(Path(hf_hub_download(repo, "checkpoints/float32/zh/tokens.json")).read_text())
    sd_orig = load_file(hf_hub_download(repo, "checkpoints/float32/zh/model.dequantized.safetensors"))

    rc = dict(rc_full["runtime_config"])
    text_cfg = dict(rc_full["text_config"])
    own1 = set(text_cfg.get("lang.1.own", ""))

    # Active block 0 is 7,200 tokens (32 shared + 7,168 zh/en); drop Traditional-only (lang.1.own) tokens
    active_toks = toks_full[:7200]
    keep_ids = [i for i, tok in enumerate(active_toks) if i < 32 or not any(ch in own1 for ch in tok)]
    pieces = [active_toks[i] for i in keep_ids]
    keep_t = torch.tensor(keep_ids, dtype=torch.long)
    new_vocab = len(pieces)

    # Single-language zh-Hans + inline English config (eliminates 7,168 dead rows & lang 1)
    cfg: Dict[str, int] = dict(rc)
    cfg["n_langs"] = 1
    cfg["shared"] = 0
    cfg["lang_size"] = 0
    cfg["vocab"] = new_vocab

    text_out: Dict[str, str] = {"arch": "zipformer"}
    for k, v in text_cfg.items():
        if k.startswith("lang.1"):
            continue
        if k == "lang.0.own":
            continue
        text_out[k] = v

    # Slice vocab & language rows cleanly
    tensors: Dict[str, torch.Tensor] = {}
    for k, v in sd_orig.items():
        t = v.float().contiguous()
        if k in ("decoder.embedding.weight", "joiner.output_linear.weight", "joiner.output_linear.bias"):
            t = t[keep_t].contiguous()
        elif k in ("lang_embed.weight", "lang_dec.weight"):
            t = t[:1].contiguous()
        tensors[k] = t

    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbytes = {"f32": 0, "int": 0, "vq": 0}
    with out_path.open("wb") as fh:
        fh.write(b"TZF8")
        fh.write(struct.pack("<I", len(cfg)))
        for k, v in cfg.items():
            kb = k.encode("utf-8")
            fh.write(struct.pack("<H", len(kb)) + kb + struct.pack("<i", int(v)))

        fh.write(struct.pack("<I", len(text_out)))
        for k, v in text_out.items():
            kb, vb = k.encode("utf-8"), v.encode("utf-8")
            fh.write(struct.pack("<H", len(kb)) + kb + struct.pack("<H", len(vb)) + vb)

        fh.write(struct.pack("<I", len(tensors)))
        for k, t in tensors.items():
            kb = k.encode("utf-8")
            n = t.numel()
            is_big_2d = t.ndim == 2 and min(t.shape) >= 32 and n >= 16384 and not k.startswith("lang_")
            is_conv_2d = t.ndim >= 2 and not is_big_2d and n >= 2048 and not k.startswith("lang_") and not k.endswith("chunkwise_conv_scale")

            if is_big_2d and scheme in ("rvq3b", "mixed23b", "vq2b"):
                if scheme == "rvq3b":
                    k2 = 16
                elif scheme == "mixed23b":
                    k2 = 0 if k.startswith("encoder.") else 16
                else:
                    k2 = 0
                c1, c2, idx1, idx2, scales, grp = encode_vq4(t, k1=256, k2=k2, group=0)
                fh.write(struct.pack("<H", len(kb)) + kb + struct.pack("<BB", 2, t.ndim))
                fh.write(struct.pack(f"<{t.ndim}I", *t.shape))
                fh.write(struct.pack("<HHIB", c1.shape[0], c2.shape[0], grp, 1))
                fh.write(b"\0" * (-fh.tell() % 4))
                c1b = c1.tobytes()
                fh.write(c1b)
                fh.write(b"\0" * (-fh.tell() % 4))
                c2b = c2.tobytes() if k2 > 0 else b""
                if c2b:
                    fh.write(c2b)
                    fh.write(b"\0" * (-fh.tell() % 4))
                i1b = idx1.tobytes()
                fh.write(i1b)
                fh.write(b"\0" * (-fh.tell() % 4))
                i2b = idx2.tobytes() if k2 > 0 else b""
                if i2b:
                    fh.write(i2b)
                    fh.write(b"\0" * (-fh.tell() % 4))
                sb = scales.tobytes()
                fh.write(sb)
                nbytes["vq"] += len(c1b) + len(c2b) + len(i1b) + len(i2b) + len(sb)
            elif (is_big_2d and scheme == "int4g64") or is_conv_2d:
                bits, grp_req = (4, 64) if (is_big_2d and scheme == "int4g64") else (8, 0)
                qb, sb, grp, st = encode_int_quant(t, bits, grp_req)
                fh.write(struct.pack("<H", len(kb)) + kb + struct.pack("<BB", 1, t.ndim))
                fh.write(struct.pack(f"<{t.ndim}I", *t.shape))
                fh.write(struct.pack("<BIB", bits, grp, st))
                fh.write(b"\0" * (-fh.tell() % 4))
                fh.write(qb)
                fh.write(b"\0" * (-fh.tell() % 4))
                fh.write(sb)
                nbytes["int"] += len(qb) + len(sb)
            else:
                fh.write(struct.pack("<H", len(kb)) + kb + struct.pack("<BB", 0, t.ndim))
                fh.write(struct.pack(f"<{t.ndim}I", *t.shape))
                fh.write(b"\0" * (-fh.tell() % 4))
                fb = t.numpy().astype(np.float32).tobytes()
                fh.write(fb)
                nbytes["f32"] += len(fb)

        fh.write(struct.pack("<I", len(pieces)))
        for p in pieces:
            pb = p.encode("utf-8")
            fh.write(struct.pack("<H", len(pb)) + pb)

    raw_mib = out_path.stat().st_size / (1024 * 1024)
    gz_mib = 0.0
    if write_gzip:
        gz_path = Path(str(out_path) + ".gz")
        with out_path.open("rb") as src, gzip.open(gz_path, "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)
        gz_mib = gz_path.stat().st_size / (1024 * 1024)

    elapsed = time.time() - t0
    stats = {
        "scheme": scheme,
        "vocab": new_vocab,
        "raw_mib": round(raw_mib, 2),
        "gz_mib": round(gz_mib, 2),
        "f32_mib": round(nbytes["f32"] / (1024 * 1024), 2),
        "int_mib": round(nbytes["int"] / (1024 * 1024), 2),
        "vq_mib": round(nbytes["vq"] / (1024 * 1024), 2),
        "elapsed_s": round(elapsed, 1),
    }
    print(f"[DONE] {out_path}: {json.dumps(stats)}")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Prune & compress TelegramMessenger/TinyASR zh to TZF8")
    ap.add_argument("--out", type=Path, default=Path("demo/models/sona_tinyasr_zh_rvq3b.tzf"))
    ap.add_argument("--scheme", choices=["rvq3b", "mixed23b", "vq2b", "int4g64"], default="rvq3b")
    ap.add_argument("--no-gzip", action="store_true")
    args = ap.parse_args()
    prune_and_export(args.out, scheme=args.scheme, write_gzip=not args.no_gzip)


if __name__ == "__main__":
    main()
