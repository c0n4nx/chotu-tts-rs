"""Standalone streaming ONNX Runtime inference for Chotu-TTS v0.3 Bilingual (EN + ZH).

Zero PyTorch or upstream chotu-tts repo required — only onnxruntime + numpy + soundfile + frontend deps:
  uv run --with onnxruntime --with numpy --with soundfile --with jieba --with uccharan --with "misaki[zh]" \
    python infer_onnx.py --model-dir export_v13_s2_champion_10spk --voice zf_wenjing \
    --text "清晨的阳光透过窗帘洒在书桌上，延迟只有 2.2 毫秒。" --out out.wav
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

from bilingual_frontend import BilingualFrontend


def stream_synth(
    onnx_path: Path,
    toks: list[int],
    voice_vec: np.ndarray,
    chunk_size: int = 8,
    lookahead: int = 8,
    threads: int = 2,
) -> tuple[np.ndarray, float, float]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    fixed = {"phoneme_chunk", "voice_vec", "commit_len"}
    states: dict[str, np.ndarray] = {}
    for inp in sess.get_inputs():
        if inp.name in fixed:
            continue
        shape = [d if isinstance(d, int) else 1 for d in inp.shape]
        dtype = np.int64 if "int64" in inp.type else np.float32
        states[inp.name] = np.zeros(shape, dtype=dtype)

    out_names = [o.name for o in sess.get_outputs()]
    chunks: list[np.ndarray] = []
    ttfa_ms = 0.0
    t0 = time.perf_counter()
    n = len(toks)
    pos = 0
    while pos < n:
        commit = min(chunk_size, n - pos)
        end = min(n, pos + commit + lookahead)
        window = toks[pos:end]
        feeds = {
            "phoneme_chunk": np.array([window], dtype=np.int64),
            "voice_vec": voice_vec.astype(np.float32).reshape(1, -1),
            "commit_len": np.array([commit], dtype=np.int64),
            **states,
        }
        outs = sess.run(out_names, feeds)
        audio = outs[0].reshape(-1)
        if not chunks:
            ttfa_ms = (time.perf_counter() - t0) * 1000.0
        chunks.append(audio)
        for name, val in zip(out_names[1:], outs[1:]):
            in_name = name[4:] if name.startswith("new_") else name.replace("_out", "")
            if in_name in states:
                states[in_name] = val
        pos += commit
    total_ms = (time.perf_counter() - t0) * 1000.0
    wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak > 0.98:
        wav = wav * (0.98 / peak)
    return wav, ttfa_ms, total_ms


def main() -> None:
    ap = argparse.ArgumentParser(description="Chotu-TTS v0.3 Bilingual Streaming ONNX Inference")
    ap.add_argument("--model-dir", type=Path, default=Path("export_v13_s2_champion_10spk"))
    ap.add_argument("--variant", choices=["int8", "int8_min", "fp32"], default="int8")
    ap.add_argument("--voice", default="zf_wenjing")
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", type=Path, default=Path("out.wav"))
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    fe = BilingualFrontend(args.model_dir / "vocab.json")
    ids = fe.ids(args.text, british=args.voice.startswith(("bf_", "bm_")))
    voice_vec = np.fromfile(args.model_dir / "voices" / f"{args.voice}.bin", dtype=np.float32)
    onnx_path = args.model_dir / f"chotu_v0_3_stream_{args.variant}.onnx"
    wav, ttfa_ms, total_ms = stream_synth(onnx_path, ids, voice_vec, threads=args.threads)
    sf.write(args.out, wav, 24000, subtype="PCM_16")
    dur_s = len(wav) / 24000.0
    print(f"Wrote {args.out} ({dur_s:.2f}s @ 24kHz) | TTFA={ttfa_ms:.2f}ms | total={total_ms:.1f}ms ({dur_s*1000/max(total_ms,1e-3):.1f}x RT)")


if __name__ == "__main__":
    main()
