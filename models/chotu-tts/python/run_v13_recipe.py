"""Local Apple M5 Pro (Metal 4.1) Plan B (v13) training + native dur_head calibration + ONNX export.

Optimizations vs v12:
  1. Zero electric buzz: --detach-bap true + --w-bap 3.0 + --w-latent-non-teacher 0.15/0.12.
  2. Sharp MCEP + expressive male F0/energy: Stage 2 (40k steps @ batch=32 == 80k @ batch=16) with
     --w-lf0 2.5 --w-energy 1.5 --w-bap 2.5 --w-env 2.0 --w-denv 1.5 --w-low-mcep 4.0 --w-mcep-delta 2.0.
  3. Clean Stage 3 (6k steps @ batch=16 == 12k @ batch=8) with --detach-bap true + strong predictor anchor.
  4. Native dur_head calibration + streaming ONNX export + 6-dim internal acoustic audit for BOTH
     v13_s2_clean (frozen original vocoder baseline) and v13_s3b_clean (gentle detach-bap polish).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


TENSA_DIR = Path(os.environ.get("TENSA_DIR", "./tensa"))
CHOTU_REPO = Path(os.environ.get("CHOTU_REPO", "./chotu-tts"))
CHOTU_BIN = Path(os.environ.get("CHOTU_BIN", "tensa-chotu-tts"))
DATA_DIR = Path(os.environ.get("DATA_DIR", "./chotu_v03_bilingual_lance"))
V11_LANCE = DATA_DIR / "chotu_v03_10spk_v11.lance"
S2_WARM_CKPT = Path(os.environ.get("S2_WARM_CKPT", "./v11_s2_init.safetensors"))
VOCAB = Path(os.environ.get("VOCAB", "./vocab.json"))
WESPEAKER = Path(os.environ.get("WESPEAKER", "./wespeaker_resnet34.safetensors"))
OUT_ROOT = Path(os.environ.get("OUT_ROOT", "./v13_out"))
VOICES = (
    "af_heart,af_bella,af_nicole,am_adam,am_fenrir,am_michael,"
    "bf_emma,bm_lewis,zf_wenjing,zm_zheyuan"
)


def run_tee(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None, log_path: Path | None = None) -> None:
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                sys.stdout.write(line)
                sys.stdout.flush()
            rc = proc.wait()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)
    else:
        subprocess.run(cmd, cwd=cwd, env=env, check=True)


def wav_bands24(x) -> dict[str, float]:
    import numpy as np

    win = np.hanning(512)
    frames = [np.abs(np.fft.rfft(x[s : s + 512] * win)) + 1e-8 for s in range(0, max(1, len(x) - 512), 240)]
    S = np.stack(frames)
    P = S**2
    tot = P.sum(axis=1) + 1e-12
    act = tot > np.percentile(tot, 25)
    P_act = P[act]
    freqs = np.fft.rfftfreq(512, 1.0 / 24000.0)
    cent = float((P_act @ freqs).sum() / (P_act.sum() + 1e-12))

    def bf_pct(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return float(P_act[:, m].sum() / (P_act.sum() + 1e-12) * 100.0)

    return {
        "cent": cent,
        "b0_500": bf_pct(0, 500),
        "b500_1k": bf_pct(500, 1000),
        "b1_2k": bf_pct(1000, 2000),
        "b2_4k": bf_pct(2000, 4000),
        "b4_8k": bf_pct(4000, 8000),
    }


def calibrate_dur_head_pt(pt_path: Path, lance_path: Path, vocab: dict[str, int]) -> None:
    import lance
    import numpy as np
    import torch

    sys.path.insert(0, str(CHOTU_REPO / "src"))
    from chotu_tts.models.v03.predictor import ChotuV03Predictor

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.perf_counter()
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    pred = ChotuV03Predictor(ck["predictor_config"]).to(device)
    pred.load_state_dict(ck["pred_state_dict"])
    pred.eval()

    comma_ids = {vocab[c] for c in (",", ";", ":") if c in vocab}
    period_ids = {vocab[c] for c in (".", "?", "!") if c in vocab}

    ds = lance.dataset(str(lance_path))
    tbl = ds.to_table(columns=["spk_id", "ids", "durs"])
    spk_col = tbl["spk_id"].to_pylist()
    ids_col = tbl["ids"].to_pylist()
    durs_col = tbl["durs"].to_pylist()

    pad_id = int(ck["predictor_config"].get("pad_id", 178))
    rows = []
    for spk, seq_ids, seq_durs in zip(spk_col, ids_col, durs_col):
        if len(seq_ids) != len(seq_durs) or len(seq_ids) < 3:
            continue
        spk_i = int(spk)
        L = len(seq_ids)
        cal_d, weights = [], []
        for idx, (tok, d) in enumerate(zip(seq_ids, seq_durs)):
            ti = int(tok)
            df = max(1.0, float(d))
            is_tail = idx >= L - 2
            w = 1.0
            if spk_i < 8:
                w = 1.5
            elif spk_i == 8:
                if ti in comma_ids and not is_tail:
                    df = max(df, 14.0)
                    w = 4.0
                elif ti in period_ids and not is_tail:
                    df = max(df, 22.0)
                    w = 4.0
            elif spk_i == 9:
                if ti == 0 or (is_tail and (ti in comma_ids or ti in period_ids)):
                    df = df
                elif ti in comma_ids and not is_tail:
                    df = max(round(df * 1.14), 16.0)
                    w = 5.0
                elif ti in period_ids and not is_tail:
                    df = max(round(df * 1.14), 24.0)
                    w = 5.0
                else:
                    df = max(1.0, round(df * 1.14))
                    w = 1.5
            cal_d.append(np.log(df))
            weights.append(w)
        rows.append((spk_i, [int(x) for x in seq_ids], cal_d, weights))

    enc_list, tgt_list, wt_list = [], [], []
    bs = 64
    with torch.no_grad():
        for s in range(0, len(rows), bs):
            chunk = rows[s : s + bs]
            max_l = max(len(r[1]) for r in chunk)
            ids_t = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=device)
            msk_t = torch.zeros((len(chunk), max_l), dtype=torch.float32, device=device)
            spk_t = torch.tensor([r[0] for r in chunk], dtype=torch.long, device=device)
            for bi, r in enumerate(chunk):
                l = len(r[1])
                ids_t[bi, :l] = torch.tensor(r[1], dtype=torch.long, device=device)
                msk_t[bi, :l] = 1.0
            enc, _ = pred.encode_phonemes(ids_t, spk_t, p_mask=msk_t)
            for bi, r in enumerate(chunk):
                l = len(r[1])
                enc_list.append(enc[bi, :l].detach())
                tgt_list.append(torch.tensor(r[2], dtype=torch.float32, device=device))
                wt_list.append(torch.tensor(r[3], dtype=torch.float32, device=device))

    X = torch.cat(enc_list, dim=0)
    Y = torch.cat(tgt_list, dim=0)
    W = torch.cat(wt_list, dim=0)
    n_tok = X.shape[0]

    trainable = []
    for name, param in pred.named_parameters():
        if "dur_head" in name:
            param.requires_grad_(True)
            trainable.append(param)
        else:
            param.requires_grad_(False)
    n_train_params = sum(p.numel() for p in trainable)
    assert 0 < n_train_params < 25000

    opt = torch.optim.AdamW(trainable, lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=800, eta_min=1e-4)
    pred.dur_head.train()
    gen = torch.Generator(device="cpu").manual_seed(42)
    loss_init, loss_final = 0.0, 0.0
    for step in range(800):
        idx = torch.randint(0, n_tok, (8192,), generator=gen).to(device)
        pred_ld = pred.dur_head(X[idx]).squeeze(-1)
        wb = W[idx]
        loss = (((pred_ld - Y[idx]) ** 2) * wb).sum() / wb.sum().clamp_min(1.0)
        if step == 0:
            loss_init = float(loss.item())
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step == 799:
            loss_final = float(loss.item())

    pred.eval()
    ck["pred_state_dict"] = {k: v.detach().cpu() for k, v in pred.state_dict().items()}
    torch.save(ck, pt_path)
    print(
        f"[DUR-CAL] {pt_path.name}: device={device} tokens={n_tok} params={n_train_params} "
        f"loss {loss_init:.4f} -> {loss_final:.4f} in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


def main() -> None:
    t_start = time.perf_counter()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for req in (CHOTU_BIN, V11_LANCE, S2_WARM_CKPT, VOCAB, WESPEAKER):
        assert req.exists(), f"Missing required input: {req}"

    import numpy as np
    import soundfile as sf
    import torch

    scripts_dir = TENSA_DIR / "models/chotu-tts/scripts"
    sys.path.insert(0, str(scripts_dir))
    sys.path.insert(0, str(CHOTU_REPO))
    sys.path.insert(0, str(CHOTU_REPO / "src"))
    import bilingual_frontend as bf
    from training.export_onnx import run_ort_stream
    from chotu_tts.models.v03.predictor import ChotuV03Predictor

    fe = bf.BilingualFrontend(VOCAB)
    exp_env = dict(os.environ, PYTHONPATH=f"{CHOTU_REPO}:{CHOTU_REPO / 'src'}")
    spk_map = {v: i for i, v in enumerate(VOICES.split(","))}
    showcase = [
        ("01_zh_zf_wenjing_sandhi", "zf_wenjing", "你好，请把桌上的小雨伞摆好，不要淋湿了。"),
        ("02_zh_zm_zheyuan_sandhi", "zm_zheyuan", "这件事情一点也不简单，我们必须仔细检查每一处细节。"),
        ("03_zh_zf_wenjing_prose", "zf_wenjing", "清晨的阳光透过窗帘洒在书桌上，空气中飘散着淡淡的咖啡香气，新的一天充满了希望。"),
        ("04_zh_zm_zheyuan_radio", "zm_zheyuan", "各位听众晚上好，欢迎收听今天的科技早知道。现在为您播报最新行业动态。"),
        ("05_mix_zf_wenjing_tech", "zf_wenjing", "我们用 Rust 在苹果 M5 Pro 上实测了第三季度的新模型，延迟只有 2.2 毫秒，实时率超过四百倍。"),
        ("06_mix_zm_zheyuan_dev", "zm_zheyuan", "请把这份 JSON 配置同步到 GitHub PR 里，顺便把 FP32 权重导出成流式 ONNX 的 INT8 版本。"),
        ("07_en_af_heart", "af_heart", "The quick brown fox jumps over the lazy dog, and streams speech with ultra-low latency."),
        ("08_mix_zf_wenjing_ai", "zf_wenjing", "我们用 Python 和 PyTorch 在 A100 GPU 上训练 LoRA，导出 Safetensors 和 GGUF，部署到 Docker、Kubernetes 和 AWS Lambda。"),
        ("09_mix_zm_zheyuan_ai", "zm_zheyuan", "我们用 Python 和 PyTorch 在 A100 GPU 上训练 LoRA，导出 Safetensors 和 GGUF，部署到 Docker、Kubernetes 和 AWS Lambda。"),
        ("10_en_am_adam", "am_adam", "The quick brown fox jumps over the lazy dog, and streams speech with ultra-low latency."),
    ]
    report_lines: list[str] = []

    def export_and_eval_variant(variant: str, ckpt_path: Path) -> None:
        edir = OUT_ROOT / f"export_{variant}_10spk"
        if edir.exists():
            shutil.rmtree(edir)
        edir.mkdir(parents=True, exist_ok=True)
        pt_out = edir / f"chotu_v03_bilingual_{variant}.pt"
        run_tee([sys.executable, str(scripts_dir / "export_to_upstream_pt.py"), "--safetensors", str(ckpt_path), "--out", str(pt_out)])
        calibrate_dur_head_pt(pt_out, V11_LANCE, fe.vocab)

        ck_v = torch.load(pt_out, map_location="cpu", weights_only=False)
        pred_v = ChotuV03Predictor(ck_v["predictor_config"])
        pred_v.load_state_dict(ck_v["pred_state_dict"])
        pred_v.eval()
        for name, spk, txt in showcase[:4] + [showcase[6], showcase[9]]:
            ids = fe.ids(txt, british=spk.startswith(("bf_", "bm_")))
            with torch.no_grad():
                durs, lf0, voi, mcep, bap, lat, eng = pred_v.infer_single(torch.tensor([ids]), torch.tensor([spk_map[spk]]))
            vm = voi[0].numpy() > 0.5
            bv = [round(float(x), 3) for x in bap[0].numpy()[vm].mean(0)] if vm.any() else [0.0] * 5
            ln = float(np.linalg.norm(lat[0].numpy(), axis=-1).mean())
            dl = float(np.abs(np.diff(lf0[0].numpy()))[vm[:-1] & vm[1:]].mean()) if vm.sum() > 2 else 0.0
            dm = float(np.mean(np.abs(np.diff(mcep[0].numpy(), axis=0))))
            es = float(eng[0].numpy()[vm].std()) if vm.any() else 0.0
            f_line = f"[FORENSIC {variant:14s}] {name:24s}: T={len(lf0[0])*12.5/1000:.2f}s BAP={bv} LAT={ln:.2f} |dlf0|={dl:.4f} |dmcep|={dm:.4f} ENG_std={es:.3f}"
            print(f_line, flush=True)
            report_lines.append(f_line)
        del pred_v, ck_v

        run_tee(
            [
                sys.executable, str(CHOTU_REPO / "training/export_onnx.py"),
                "--ckpt", str(pt_out), "--vocab", str(VOCAB),
                "--out-dir", str(edir), "--prefix", "chotu_v0_3_stream",
            ],
            env=exp_env,
        )
        i8_dir = OUT_ROOT / f"{variant}_int8_samples"
        min_dir = OUT_ROOT / f"{variant}_int8_min_samples"
        for d in (i8_dir, min_dir):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
        for tag, mpath, odir in [
            (f"{variant}_INT8", edir / "chotu_v0_3_stream_int8.onnx", i8_dir),
            (f"{variant}_MIN", edir / "chotu_v0_3_stream_int8_min.onnx", min_dir),
        ]:
            for name, spk, txt in showcase:
                ids = fe.ids(txt, british=spk.startswith(("bf_", "bm_")))
                vvec = np.fromfile(edir / "voices" / f"{spk}.bin", dtype=np.float32)
                wav, ttfa, _, _ = run_ort_stream(mpath, ids, vvec)
                peak = float(np.max(np.abs(wav)))
                if peak > 0.98:
                    wav = wav * (0.98 / peak)
                sf.write(odir / f"{name}.wav", wav, 24000, subtype="PCM_16")
                wb = wav_bands24(wav)
                line = (
                    f"[{tag:20s}] {name:26s}: {len(wav)/24000:.2f}s ttfa={ttfa:.1f}ms "
                    f"cent={wb['cent']:4.0f}Hz <0.5k={wb['b0_500']:4.1f}% F1={wb['b500_1k']:4.1f}% "
                    f"1-2k={wb['b1_2k']:4.1f}% 2-4k={wb['b2_4k']:4.1f}% 4-8k={wb['b4_8k']:4.2f}%"
                )
                print(line, flush=True)
                report_lines.append(line)

    run_dir = OUT_ROOT / "runs_v13"
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Warm-started Deep Stage 2 (10k steps @ batch=32 == +20k steps on top of 36k v11 s2 -> 56k effective steps, ~42 min!)
    run_tee(
        [
            str(CHOTU_BIN), "train",
            "--lance", str(V11_LANCE),
            "--stage", "2", "--steps", "10000", "--batch-size", "32", "--crop-frames", "96",
            "--num-speakers", "10", "--lr", "0.00012", "--balanced-lang", "true", "--unfreeze-all", "true",
            "--w-lf0", "2.5", "--w-energy", "1.5", "--w-bap", "2.5",
            "--w-env", "2.0", "--w-denv", "1.5", "--w-low-mcep", "4.0", "--w-mcep-delta", "2.0",
            "--w-latent-non-teacher", "0.15", "--w-latent-delta", "0.05",
            "--voices", VOICES, "--log-every", "1000", "--eval-every", "5000", "--save-every", "5000",
            "--init-weights", str(S2_WARM_CKPT),
            "--out-dir", str(run_dir / "s2_deep"),
        ],
        log_path=run_dir / "s2_deep.log",
    )
    s2_latest = run_dir / "s2_deep/checkpoints/v03_s2_latest.safetensors"
    export_and_eval_variant("v13_s2_clean", s2_latest)

    # 2. Clean Stage 3 (4k steps @ batch=16 == 8k @ batch=8, ~35 min) with --detach-bap true
    run_tee(
        [
            str(CHOTU_BIN), "train",
            "--lance", str(V11_LANCE),
            "--stage", "3", "--steps", "4000", "--batch-size", "16", "--crop-frames", "64",
            "--num-speakers", "10", "--lr", "0.000045", "--lr-voc-mult", "0.15", "--lr-d", "0.00011",
            "--freeze-vocoder", "false", "--detach-lf0", "true", "--detach-bap", "true",
            "--unfreeze-all", "true", "--balanced-lang", "true",
            "--w-mel", "12.0", "--w-spec", "2.5", "--w-adv", "0.45", "--w-fm", "2.5",
            "--w-wss", "2.0", "--wss-every", "4", "--wespeaker", str(WESPEAKER),
            "--w-pred", "0.85", "--w-lf0", "2.0", "--w-energy", "1.2", "--w-bap", "3.0",
            "--w-env", "0.5", "--w-denv", "0.8", "--w-low-mcep", "1.0", "--w-mcep-delta", "1.0",
            "--w-latent-non-teacher", "0.12", "--w-latent-delta", "0.05",
            "--voices", VOICES, "--log-every", "250", "--eval-every", "2000", "--save-every", "2000",
            "--init-weights", str(s2_latest),
            "--out-dir", str(run_dir / "s3b_clean"),
        ],
        log_path=run_dir / "s3b_clean.log",
    )
    export_and_eval_variant("v13_s3b_clean", run_dir / "s3b_clean/checkpoints/v03_s3_latest.safetensors")

    (OUT_ROOT / "v13_report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"[ALL DONE V13 LOCAL] elapsed={(time.perf_counter()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
