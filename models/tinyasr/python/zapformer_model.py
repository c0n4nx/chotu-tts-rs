#!/usr/bin/env python3
"""Standalone pure-PyTorch Zapformer v10 + Stateless 2-Conv Decoder + TDT Joiner.

Exact architectural and tensor-naming parity with:
  - Upstream `TelegramMessenger/TinyASR` (`train/zapformer_v10/` & `train/export_tzf_zapformer.py`)
  - Stock Rust runtime `dkaraush/tinyasr/src/{zapformer.rs,model.rs,fbank.rs}` (TZF7)
  - Extended `tinyasr-core` Rust runtime (TZF8: dynamic C1/C2/C3, tied output embed, 4D-VQ / 4D-RVQ)

Zero external C++ dependencies (no `k2` / `icefall` / `lhotse` required): includes
exact Kaldi 80-bin Log-Mel Fbank, numerically stable log-space TDT + auxiliary CTC loss,
Teacher-Student KD loss, INT4g64/INT8 STE QAT, and 2-bit 4D-VQ / 3-bit 4D-RVQ STE QAT.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as P
from torch import Tensor


# ---------------------------------------------------------------------------
# Exact Kaldi 80-bin Log-Mel Fbank (bit-compatible with dkaraush/tinyasr/src/fbank.rs)
# ---------------------------------------------------------------------------

def _mel_scale(freq_hz: float) -> float:
    return 1127.0 * math.log(1.0 + freq_hz / 700.0)


class KaldiFbank:
    """Kaldi log-mel filterbank matching `dkaraush/tinyasr/src/fbank.rs` exactly:
    16 kHz mono, 25 ms Povey window (400 samples, pow 0.85), 10 ms hop (160 samples),
    DC offset removal, pre-emphasis 0.97, 512-point power spectrum, 80 mel bins
    [20 Hz, 7600 Hz], `snip_edges=False` mirror padding, no dither.
    """

    BINS = 80
    FRAME_LEN = 400
    FRAME_SHIFT = 160
    FFT_SIZE = 512
    SAMPLE_RATE = 16000

    def __init__(self) -> None:
        idx = np.arange(self.FRAME_LEN, dtype=np.float64)
        self.window = np.power(
            0.5 - 0.5 * np.cos(2.0 * math.pi * idx / (self.FRAME_LEN - 1)),
            0.85,
        ).astype(np.float32)

        lo = _mel_scale(20.0)
        hi = _mel_scale(8000.0 - 400.0)
        delta = (hi - lo) / (self.BINS + 1)
        half = self.FFT_SIZE // 2
        mel_mat = np.zeros((self.BINS, half), dtype=np.float32)
        freqs = np.arange(half, dtype=np.float64) * self.SAMPLE_RATE / self.FFT_SIZE
        mels = 1127.0 * np.log(1.0 + freqs / 700.0)
        for b in range(self.BINS):
            left = lo + b * delta
            center = lo + (b + 1) * delta
            right = lo + (b + 2) * delta
            up = (mels - left) / (center - left)
            down = (right - mels) / (right - center)
            w = np.where((mels > left) & (mels < right), np.where(mels <= center, up, down), 0.0)
            mel_mat[b] = w.astype(np.float32)
        self.mel_mat = mel_mat  # (80, 256)

    @classmethod
    def num_frames(cls, num_samples: int) -> int:
        return (num_samples + cls.FRAME_SHIFT // 2) // cls.FRAME_SHIFT

    def __call__(self, pcm: np.ndarray) -> np.ndarray:
        """Compute (T, 80) float32 log-mel features from 1-D 16 kHz float32 PCM."""
        x = np.asarray(pcm, dtype=np.float32).reshape(-1)
        n = x.shape[0]
        if n == 0:
            return np.zeros((0, self.BINS), dtype=np.float32)
        t = self.num_frames(n)
        out = np.empty((t, self.BINS), dtype=np.float32)
        eps = np.float32(np.finfo(np.float32).eps)
        half_fft = self.FFT_SIZE // 2

        for i in range(t):
            start = i * self.FRAME_SHIFT + (self.FRAME_SHIFT // 2) - (self.FRAME_LEN // 2)
            if start >= 0 and start + self.FRAME_LEN <= n:
                w = x[start : start + self.FRAME_LEN].copy()
            else:
                idxs = np.arange(start, start + self.FRAME_LEN, dtype=np.int64)
                # Kaldi mirror padding past [0, n)
                while True:
                    neg = idxs < 0
                    over = idxs >= n
                    if not (neg.any() or over.any()):
                        break
                    idxs = np.where(neg, -idxs - 1, idxs)
                    idxs = np.where(over, 2 * n - 1 - idxs, idxs)
                w = x[idxs].copy()

            w -= w.mean()
            w_prev = np.empty_like(w)
            w_prev[0] = w[0]
            w_prev[1:] = w[:-1]
            w -= np.float32(0.97) * w_prev
            w *= self.window

            spec = np.fft.rfft(w, n=self.FFT_SIZE)
            # Match fbank.rs: bins 0..256 (excludes Nyquist bin 256)
            power = (spec[:half_fft].real ** 2 + spec[:half_fft].imag ** 2).astype(np.float32)
            energies = self.mel_mat @ power
            out[i] = np.log(np.maximum(energies, eps))
        return out


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ZapformerConfig:
    input_dim: int = 80
    embed_channels: Tuple[int, int, int] = (16, 64, 128)
    encoder_dim: Tuple[int, ...] = (128, 192, 256, 192)
    num_encoder_layers: Tuple[int, ...] = (2, 2, 8, 2)
    downsampling_factor: Tuple[int, ...] = (1, 2, 4, 2)
    output_downsampling_factor: int = 2
    num_heads: Tuple[int, ...] = (4, 4, 4, 4)
    query_head_dim: Tuple[int, ...] = (32, 32, 32, 32)
    value_head_dim: Tuple[int, ...] = (32, 32, 32, 32)
    pos_head_dim: Tuple[int, ...] = (4, 4, 4, 4)
    feedforward_multiple: Tuple[int, ...] = (4, 4, 3, 4)
    cnn_module_kernel: Tuple[int, ...] = (31, 31, 0, 31)
    num_freqs: int = 64
    causal: bool = True
    chunk_size: Tuple[int, ...] = (16, 32, 64, -1)
    left_context_frames: Tuple[int, ...] = (64, 128, 256, -1)
    export_chunk: int = 16
    export_left_context: int = 128
    vocab_size: int = 4096
    shared_tokens: int = 32
    decoder_dim: int = 256
    joiner_dim: int = 256
    context_size: int = 6
    dec_conv2_k: int = 4
    num_durations: int = 5
    tdt_durations: Tuple[int, ...] = (0, 1, 2, 3, 4)
    tied_output_embed: bool = False
    n_langs: int = 1
    lang_code: str = "zh-en"
    lang_units: str = "char"
    first_block_all: int = 1
    use_ctc: bool = True

    @property
    def d0(self) -> int:
        return self.encoder_dim[0]

    @property
    def enc_out_dim(self) -> int:
        return self.encoder_dim[0] * self.output_downsampling_factor

    @classmethod
    def from_recipe(cls, recipe: Dict[str, Any]) -> "ZapformerConfig":
        m = recipe["model"] if "model" in recipe else recipe
        return cls(
            input_dim=int(m.get("input_dim", 80)),
            embed_channels=tuple(int(x) for x in m.get("embed_channels", (16, 64, 128))),
            encoder_dim=tuple(int(x) for x in m["encoder_dim"]),
            num_encoder_layers=tuple(int(x) for x in m["num_encoder_layers"]),
            downsampling_factor=tuple(int(x) for x in m["downsampling_factor"]),
            output_downsampling_factor=int(m.get("output_downsampling_factor", 2)),
            num_heads=tuple(int(x) for x in m["num_heads"]),
            query_head_dim=tuple(int(x) for x in m["query_head_dim"]),
            value_head_dim=tuple(int(x) for x in m["value_head_dim"]),
            pos_head_dim=tuple(int(x) for x in m["pos_head_dim"]),
            feedforward_multiple=tuple(int(x) for x in m["feedforward_multiple"]),
            cnn_module_kernel=tuple(int(x) for x in m["cnn_module_kernel"]),
            num_freqs=int(m.get("num_freqs", 64)),
            causal=bool(m.get("causal", True)),
            chunk_size=tuple(int(x) for x in m.get("chunk_size", (-1,))),
            left_context_frames=tuple(int(x) for x in m.get("left_context_frames", (-1,))),
            export_chunk=int(m.get("export_chunk", 16)),
            export_left_context=int(m.get("export_left_context", 128)),
            vocab_size=int(m["vocab_size"]),
            shared_tokens=int(m.get("shared_tokens", 32)),
            decoder_dim=int(m["decoder_dim"]),
            joiner_dim=int(m["joiner_dim"]),
            context_size=int(m.get("context_size", 6)),
            dec_conv2_k=int(m.get("dec_conv2_k", 4)),
            num_durations=int(m.get("num_durations", 5)),
            tdt_durations=tuple(int(x) for x in m.get("tdt_durations", (0, 1, 2, 3, 4))),
            tied_output_embed=bool(m.get("tied_output_embed", False)),
            n_langs=int(m.get("n_langs", 1)),
            lang_code=str(m.get("lang_code", "zh-en")),
            lang_units=str(m.get("lang_units", "char")),
            first_block_all=int(m.get("first_block_all", 1)),
            use_ctc=bool(m.get("use_ctc", True)),
        )

    @classmethod
    def from_recipe_file(cls, path: Path) -> "ZapformerConfig":
        return cls.from_recipe(json.loads(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# Core Activations, Norms & Linear Layers (exact parity with zapformer.rs)
# ---------------------------------------------------------------------------

def swash(x: Tensor) -> Tensor:
    """Swash(x) = 0.25 * softplus(4*x - 1.0) - 0.08 * x - 0.07831542175 (FP32-safe under FP16 AMP)."""
    xf = x.float()
    y = 0.25 * F.softplus(4.0 * xf - 1.0) - 0.08 * xf - 0.07831542175
    return y.to(x.dtype)


class Swash(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return swash(x)


class AddNoise(nn.Module):
    """Training-only relative Gaussian noise matching zap_subsampling.py."""

    def __init__(self, rel_noise_scale: float = 5.0e-3) -> None:
        super().__init__()
        self.rel_noise_scale = rel_noise_scale

    def forward(self, x: Tensor) -> Tensor:
        if not self.training:
            return x
        noise_scale = ((x * x).mean(dim=(1, 2, 3), keepdim=True) + 3.0e-8).sqrt() * self.rel_noise_scale
        return x + noise_scale * torch.randn_like(x)


def ScaledLinear(in_features: int, out_features: int, bias: bool = True, initial_scale: float = 1.0) -> nn.Linear:
    lin = nn.Linear(in_features, out_features, bias=bias)
    with torch.no_grad():
        lin.weight.mul_(initial_scale)
        if lin.bias is not None:
            nn.init.uniform_(lin.bias, -0.01 * initial_scale, 0.01 * initial_scale)
    return lin


class ActivationAndLinear(nn.Module):
    """SiLU followed by nn.Linear with exact `.weight` and `.bias` parameter names."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        initial_scale: float = 0.5,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        with torch.no_grad():
            self.weight.mul_(initial_scale)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
            nn.init.uniform_(self.bias, -0.01 * initial_scale, 0.01 * initial_scale)
        else:
            self.register_parameter("bias", None)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(F.silu(x), self.weight, self.bias)


class OrthogonalLinear(nn.Linear):
    """Zapformer stack projection `proj.weight`.

    During training/forward, multiplies `self.weight` by `(in_channels ** -0.5) / 0.3`
    unless `pre_scaled=True` (used when loading weights directly from an exported TZF file,
    where `export_tzf.py` has already baked in `(in_channels ** -0.5) / 0.3`).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        weight_rms: float = 0.3,
        bias: bool = False,
        pre_scaled: bool = False,
    ) -> None:
        super().__init__(in_channels, out_channels, bias=bias)
        self.weight_rms = weight_rms
        self.weight_scale = 1.0 if pre_scaled else ((in_channels ** -0.5) / weight_rms)
        self.pre_scaled = pre_scaled
        with torch.no_grad():
            self.weight.copy_(torch.randn(out_channels, in_channels) * weight_rms)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -0.01, 0.01)

    def get_weight(self) -> Tensor:
        return self.weight * self.weight_scale

    def forward(self, x: Tensor, transpose: bool = False) -> Tensor:
        w = self.get_weight()
        if transpose:
            w = w.t()
        return F.linear(x, w, self.bias)


class RmsNorm(nn.Module):
    """Trainable-scale, trainable-eps RMSNorm matching `zapformer.rs::RmsNorm`."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.2))
        self.eps = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: Tensor) -> Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        scale = self.scale.float().clamp(0.05, 1.0) if self.training else self.scale.float()
        eps = self.eps.float().clamp(0.0, 10.0) if self.training else self.eps.float()
        eps2 = (eps * eps).clamp(min=1e-12)
        denom = (xf.pow(2).mean(dim=-1, keepdim=True) + eps2).sqrt()
        return (xf * (scale / denom)).to(orig_dtype)


class CausalSequenceNorm(nn.Module):
    """Causal running RMSNorm with learnable ballast matching `zapformer.rs::CausalSeqNorm`."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))
        self.offset = nn.Parameter(torch.tensor(0.0001))
        self.ballast_rms = nn.Parameter(torch.tensor(0.1))
        self.ballast_frames = nn.Parameter(torch.tensor(0.05))

    def forward(self, x: Tensor) -> Tensor:
        # x: (T, B, C)
        orig_dtype = x.dtype
        xf = x.float()
        scale = self.scale.float().clamp(0.05, 2.0) if self.training else self.scale.float()
        offset = self.offset.float().clamp(0.0, 10.0) if self.training else self.offset.float()
        b_rms = self.ballast_rms.float().clamp(0.0, 10.0) if self.training else self.ballast_rms.float()
        b_frames = (
            self.ballast_frames.float().clamp(0.0, 5.0)
            if self.training
            else self.ballast_frames.float()
        )
        bf = 100.0 * b_frames.abs()
        ballast_sum = bf * (b_rms * b_rms)
        t = xf.shape[0]
        stats = xf.pow(2).mean(dim=2, keepdim=True).cumsum(dim=0) + ballast_sum
        lengths = bf + torch.arange(1, t + 1, dtype=torch.float32, device=xf.device)[:, None, None]
        mult = scale * (lengths / stats.clamp(min=1e-12)).sqrt() + offset
        return (xf * mult).to(orig_dtype)


# ---------------------------------------------------------------------------
# Frontend Subsampling (`encoder_embed`)
# ---------------------------------------------------------------------------

class ConvNeXt2d(nn.Module):
    """Symmetric (7, 7) ConvNeXt block matching `zapformer.rs::ZapEmbed`."""

    def __init__(self, channels: int, hidden_ratio: int = 3, kernel_size: Tuple[int, int] = (7, 7)) -> None:
        super().__init__()
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)
        hidden = channels * hidden_ratio
        self.depthwise_conv = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=padding, groups=channels)
        self.pointwise_conv1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.activation = Swash()
        self.pointwise_conv2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        h = self.depthwise_conv(x)
        h = self.pointwise_conv1(h)
        h = self.activation(h)
        h = self.pointwise_conv2(h)
        return x + h


class ZapConv2dSubsampling(nn.Module):
    """2x time, 4x freq subsampling with exact `conv.0`, `conv.3`, `conv.5`, `convnext`, `out` names."""

    def __init__(
        self,
        in_channels: int = 80,
        out_channels: int = 128,
        embed_channels: Tuple[int, int, int] = (16, 64, 128),
    ) -> None:
        super().__init__()
        c1, c2, c3 = embed_channels
        self.in_channels = in_channels
        self.layer1_channels = c1
        self.layer2_channels = c2
        self.layer3_channels = c3
        self.conv = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=(0, 1)),      # conv.0
            AddNoise(rel_noise_scale=5.0e-3),                     # conv.1 (no params)
            Swash(),                                              # conv.2
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=0),# conv.3
            Swash(),                                              # conv.4
            nn.Conv2d(c2, c3, kernel_size=3, stride=(1, 2)),      # conv.5
            Swash(),                                              # conv.6
        )
        self.convnext = ConvNeXt2d(c3, hidden_ratio=3, kernel_size=(7, 7))
        self.out_width = (((in_channels - 1) // 2) - 1) // 2  # 19 for 80 mel bins
        self.out = ScaledLinear(self.out_width * c3, out_channels)

    def forward(self, x: Tensor, x_lens: Tensor) -> Tuple[Tensor, Tensor]:
        # x: (B, T, 80) -> (B, (T-7)//2, d0)
        h = self.conv(x.unsqueeze(1))
        h = self.convnext(h)
        b, c, t, f = h.shape
        h = h.transpose(1, 2).reshape(b, t, c * f)
        h = self.out(h)
        out_lens = (x_lens - 7) // 2
        return 0.15 * h, out_lens


# ---------------------------------------------------------------------------
# Zapformer Encoder Blocks
# ---------------------------------------------------------------------------

def compute_angular_freq_basis_triangular(freqs: Tensor, t: Tensor) -> Tensor:
    """Triangular angular-frequency basis matching `zapformer.py` and `zapformer.rs`."""
    freqs_d = freqs.to(torch.float64)
    t_d = t.to(torch.float64).unsqueeze(-1)
    c = freqs_d
    w = freqs_d[1:] - freqs_d[:-1]
    w_l = torch.cat((w[:1], w))
    w_r = torch.cat((w, w[-1:]))
    angles = c * t_d
    angles_r = (c - w_r) * t_d
    angles_l = (c + w_l) * t_d
    t2 = t_d * t_d
    sf = 0.5 * (w_r + w_l)
    safe_t2 = torch.where(t_d == 0.0, torch.ones_like(t2), t2)
    re = torch.where(
        t_d == 0.0,
        sf,
        (angles.cos() - angles_r.cos()) / (w_r * safe_t2)
        + (angles.cos() - angles_l.cos()) / (w_l * safe_t2),
    )
    im = torch.where(
        t_d == 0.0,
        torch.zeros_like(sf),
        (angles.sin() - angles_r.sin()) / (w_r * safe_t2)
        + (angles.sin() - angles_l.sin()) / (w_l * safe_t2),
    )
    re = re / sf
    im = im / sf
    return torch.stack((re, im), dim=-1).to(torch.float32)


class AngularFreqBasis(nn.Module):
    def __init__(self, num_freqs: int = 64, low_freq_factor: float = 0.001) -> None:
        super().__init__()
        log_freqs = torch.linspace(math.log(low_freq_factor), math.log(1.0 + low_freq_factor), num_freqs, dtype=torch.float64)
        freqs = math.pi * (log_freqs.exp() - low_freq_factor)
        freqs[0] = 0.0
        self.register_buffer("freqs", freqs, persistent=False)
        self._cached_len = -1
        self._cached_basis: Optional[Tensor] = None

    def forward(self, seq_len: int, device: torch.device) -> Tensor:
        if self._cached_basis is not None and seq_len <= self._cached_len and self._cached_basis.device == device:
            s = self._cached_len
            start = s - seq_len
            end = start + 2 * seq_len - 1
            return self._cached_basis[start:end]
        t = torch.arange(-(seq_len - 1), seq_len, dtype=torch.float64, device=device)
        basis = compute_angular_freq_basis_triangular(self.freqs.to(device), t)
        # (2*T - 1, num_freqs, 2) -> (2*T - 1, 2*num_freqs) as [re[0..F], im[0..F]]
        basis = basis.permute(0, 2, 1).reshape(basis.shape[0], -1).contiguous()
        self._cached_basis = basis
        self._cached_len = seq_len
        return basis


class RelPosScores(nn.Module):
    def __init__(self, num_heads: int, pos_head_dim: int, num_freqs: int = 64) -> None:
        super().__init__()
        w = 0.04 * torch.randn(num_heads, pos_head_dim, 2 * num_freqs)
        for _ in range(10):
            w = (2.0 ** -0.5) * (w + w.roll(1, dims=2))
        self.weight = nn.Parameter(w)
        self.angular_freq_basis = AngularFreqBasis(num_freqs)

    def forward(self, p: Tensor) -> Tensor:
        # p: (B, H, T, pd) -> (B, H, T, T) in FP32 to prevent FP16 score overflow
        b, h, t, _ = p.shape
        pf = p.float()
        basis = self.angular_freq_basis(t, p.device).float()  # (2T-1, 2F)
        rwb = torch.matmul(self.weight.float(), basis.t())    # (H, pd, 2T-1)
        pos_all = torch.matmul(pf, rwb)                       # (B, H, T, 2T-1)
        # Gather lag (t - 1 - i + j) for query i, key j
        pos_weights = pos_all.as_strided(
            (b, h, t, t),
            (
                pos_all.stride(0),
                pos_all.stride(1),
                pos_all.stride(2) - pos_all.stride(3),
                pos_all.stride(3),
            ),
            storage_offset=pos_all.stride(3) * (t - 1),
        )
        return pos_weights


class WeightedMean(nn.Module):
    def __init__(self, num_channels: int, causal: bool = True) -> None:
        super().__init__()
        self.causal = causal
        self.weights = nn.Parameter(0.1 * torch.randn(num_channels))

    def forward(self, x: Tensor) -> Tensor:
        # x: (T, B, C) — accumulate in FP32 so long-sequence cumsum never overflows FP16
        xf = x.float()
        t = xf.shape[0]
        if self.causal:
            num_frames = torch.arange(1, t + 1, dtype=torch.float32, device=xf.device)[:, None, None]
            out = (xf.cumsum(dim=0) / num_frames) * self.weights.float()
        else:
            out = xf.mean(dim=0, keepdim=True) * self.weights.float()
        return out.to(x.dtype)


class FeedforwardModule(nn.Module):
    def __init__(self, embed_dim: int, feedforward_dim: int) -> None:
        super().__init__()
        self.in_proj = ScaledLinear(embed_dim, feedforward_dim)
        self.out_proj = ActivationAndLinear(feedforward_dim, embed_dim, initial_scale=0.5, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_proj(self.in_proj(x))


class MultiheadRelPosGatedSelfAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        query_head_dim: int,
        pos_head_dim: int,
        value_head_dim: int,
        num_freqs: int = 64,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.query_head_dim = query_head_dim
        self.pos_head_dim = pos_head_dim
        self.value_head_dim = value_head_dim
        self.in_norm = RmsNorm()
        in_proj_dim = (2 * query_head_dim + pos_head_dim) * num_heads
        self.qkp_in_proj = ScaledLinear(embed_dim, in_proj_dim, bias=True, initial_scale=0.125)
        self.rel_pos = RelPosScores(num_heads, pos_head_dim, num_freqs=num_freqs)
        self.vg_in_proj = ScaledLinear(embed_dim, 3 * num_heads * value_head_dim, bias=True, initial_scale=0.1)
        self.weighted_mean = WeightedMean(num_heads * value_head_dim, causal=causal)
        self.out_proj = ScaledLinear(num_heads * value_head_dim, embed_dim, bias=True, initial_scale=0.1)

    def forward(
        self,
        x_qkp: Tensor,
        x_vg: Tensor,
        attn_mask: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        t, b, _ = x_qkp.shape
        h = self.num_heads
        qd = self.query_head_dim
        qdim = h * qd

        qkp = self.qkp_in_proj(self.in_norm(x_qkp))
        q = qkp[..., :qdim].reshape(t, b, h, qd).permute(2, 1, 0, 3)
        k = (qkp[..., qdim : 2 * qdim] * (qd ** -0.5)).reshape(t, b, h, qd).permute(2, 1, 3, 0)
        p = qkp[..., 2 * qdim :].reshape(t, b, h, self.pos_head_dim).permute(1, 2, 0, 3)

        scores = torch.matmul(q.float(), k.float()) + self.rel_pos(p).permute(1, 0, 2, 3)  # (H, B, T, T) FP32
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask, -1000.0)
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.unsqueeze(0).unsqueeze(2), -1000.0)
        weights = F.softmax(scores, dim=-1).to(x_vg.dtype)

        vg = self.vg_in_proj(x_vg)
        vdim = vg.shape[-1] // 3
        v = vg[..., :vdim]
        g_in, g_out = vg[..., vdim:].chunk(2, dim=-1)
        v = v * torch.sigmoid(g_in)
        wm = self.weighted_mean(v)

        vh = v.reshape(t, b, h, self.value_head_dim).permute(2, 1, 0, 3)
        out_v = torch.matmul(weights, vh).permute(2, 1, 0, 3).contiguous().reshape(t, b, vdim)
        out_v = (out_v + wm) * torch.sigmoid(g_out)
        return self.out_proj(out_v)


class ConvolutionModule(nn.Module):
    def __init__(self, channels: int, kernel_size: int, causal: bool = True) -> None:
        super().__init__()
        self.causal = causal
        self.left_pad = kernel_size - 1 if causal else 0
        self.in_proj = nn.Linear(channels, 2 * channels)
        self.depthwise_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            groups=channels,
            padding=0 if causal else kernel_size // 2,
            bias=False,
        )
        with torch.no_grad():
            half = kernel_size // 2
            if half > 0:
                self.depthwise_conv.weight[..., :half].mul_(0.1)
                self.depthwise_conv.weight[..., -half:].mul_(0.1)
        self.weighted_mean = WeightedMean(channels, causal=causal)
        self.out_proj = ActivationAndLinear(channels, channels, initial_scale=0.05, bias=True)

    def forward(self, x: Tensor, src_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        xy = self.in_proj(x * 3.0)
        x_part, y_gate = xy.chunk(2, dim=-1)
        y_gate = torch.sigmoid(y_gate)
        if src_key_padding_mask is not None:
            x_part = x_part.masked_fill(src_key_padding_mask.t().unsqueeze(-1), 0.0)
        wm = self.weighted_mean(x_part)
        xc = x_part.permute(1, 2, 0)  # (B, C, T)
        if self.causal:
            xc = F.pad(xc, (self.left_pad, 0))
        xc = self.depthwise_conv(xc).permute(2, 0, 1)  # (T, B, C)
        return self.out_proj((xc + wm) * y_gate)


class ZapformerEncoderLayer(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        query_head_dim: int,
        value_head_dim: int,
        pos_head_dim: int,
        feedforward_multiple: int,
        conv_kernel: int,
        num_freqs: int = 64,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.self_attn = MultiheadRelPosGatedSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            query_head_dim=query_head_dim,
            pos_head_dim=pos_head_dim,
            value_head_dim=value_head_dim,
            num_freqs=num_freqs,
            causal=causal,
        )
        ff_dim = embed_dim * feedforward_multiple
        self.feed_forward1 = FeedforwardModule(embed_dim, ff_dim)
        if conv_kernel > 0:
            self.conv_module = ConvolutionModule(embed_dim, conv_kernel, causal=causal)
            self.feed_forward2 = FeedforwardModule(embed_dim, ff_dim)
        self.norm = CausalSequenceNorm()

    def forward(
        self,
        src: Tensor,
        attn_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        src_orig = src
        src = src + self.feed_forward1(src)
        src = src + self.self_attn(src_orig, src, attn_mask=attn_mask, key_padding_mask=src_key_padding_mask)
        if hasattr(self, "conv_module"):
            src = src + self.conv_module(src, src_key_padding_mask=src_key_padding_mask)
            src = src + self.feed_forward2(src)
        src = src_orig + 0.25 * (src - src_orig)
        src = self.norm(src)
        return src.clamp(-5.0, 5.0)


class ZapformerEncoderStack(nn.Module):
    def __init__(
        self,
        encoder_layer: ZapformerEncoderLayer,
        num_layers: int,
        full_dim: int,
        pre_scaled_proj: bool = False,
    ) -> None:
        super().__init__()
        self.proj = OrthogonalLinear(full_dim, encoder_layer.embed_dim, bias=False, pre_scaled=pre_scaled_proj)
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.residual_scales = nn.Parameter(
            torch.cat([-torch.ones(1), (1.0 / num_layers) * torch.ones(num_layers)], dim=0)
        )
        self.input_scale = nn.Parameter(torch.tensor([1.0]))

    def forward(
        self,
        src: Tensor,
        attn_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        src_orig_full = src
        h = self.proj(src)
        r0 = self.residual_scales[0].clamp(-1.0, -0.5) if self.training else self.residual_scales[0]
        isc = self.input_scale.clamp(0.5, 2.0) if self.training else self.input_scale
        bypass = r0 * h
        h = isc * h
        for i, layer in enumerate(self.layers):
            h = layer(h, attn_mask=attn_mask, src_key_padding_mask=src_key_padding_mask)
            lo = 0.0 if i + 1 < self.num_layers else min(0.5, 1.0 / self.num_layers)
            ri = self.residual_scales[i + 1].clamp(lo, 1.0) if self.training else self.residual_scales[i + 1]
            bypass = bypass + ri * h
        return src_orig_full + self.proj(bypass, transpose=True)


def _downsample_by(x: Tensor, ds: int) -> Tensor:
    if ds == 1:
        return x
    t, b, c = x.shape
    return x.reshape(t // ds, ds, b, c).permute(0, 2, 1, 3).reshape(t // ds, b, ds * c)


def _upsample_by(x: Tensor, ds: int) -> Tensor:
    if ds == 1:
        return x
    t, b, c = x.shape
    return x.reshape(t, b, ds, c // ds).permute(0, 2, 1, 3).reshape(t * ds, b, c // ds)


def _pad_mask(mask: Optional[Tensor], target_len: int) -> Optional[Tensor]:
    if mask is None:
        return None
    if mask.shape[1] >= target_len:
        return mask[:, :target_len]
    pad = torch.ones(mask.shape[0], target_len - mask.shape[1], dtype=torch.bool, device=mask.device)
    return torch.cat([mask, pad], dim=1)


class Zapformer(nn.Module):
    def __init__(self, cfg: ZapformerConfig, pre_scaled_proj: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.downsampling_factor = cfg.downsampling_factor
        self.output_downsampling_factor = cfg.output_downsampling_factor
        self.causal = cfg.causal
        self.chunk_size = cfg.chunk_size
        self.left_context_frames = cfg.left_context_frames
        self._chunk_step = 0

        stacks: List[ZapformerEncoderStack] = []
        d0 = cfg.encoder_dim[0]
        for s in range(len(cfg.encoder_dim)):
            layer = ZapformerEncoderLayer(
                embed_dim=cfg.encoder_dim[s],
                num_heads=cfg.num_heads[s],
                query_head_dim=cfg.query_head_dim[s],
                value_head_dim=cfg.value_head_dim[s],
                pos_head_dim=cfg.pos_head_dim[s],
                feedforward_multiple=cfg.feedforward_multiple[s],
                conv_kernel=cfg.cnn_module_kernel[s],
                num_freqs=cfg.num_freqs,
                causal=cfg.causal,
            )
            stack = ZapformerEncoderStack(
                encoder_layer=layer,
                num_layers=cfg.num_encoder_layers[s],
                full_dim=cfg.downsampling_factor[s] * d0,
                pre_scaled_proj=pre_scaled_proj,
            )
            if cfg.downsampling_factor[s] > 1 and not pre_scaled_proj:
                with torch.no_grad():
                    a, b = stack.proj.weight.chunk(2, dim=1)
                    avg = (a + b) * (0.5 ** 0.5)
                    a.copy_(avg)
                    b.copy_(avg)
            shared_basis = stack.layers[0].self_attn.rel_pos.angular_freq_basis
            for lyr in stack.layers[1:]:
                lyr.self_attn.rel_pos.angular_freq_basis = shared_basis
            stacks.append(stack)

        self.encoders = nn.ModuleList(stacks)
        self.out_norm = RmsNorm()

    def _build_chunk_mask(self, seq_len: int, chunk_size: int, left_chunks: int, device: torch.device) -> Optional[Tensor]:
        if chunk_size <= 0:
            return None
        t = torch.arange(seq_len, dtype=torch.int32, device=device)
        c = torch.div(t, chunk_size, rounding_mode="floor")
        src_c = c.unsqueeze(0)
        tgt_c = c.unsqueeze(1)
        if left_chunks < 0:
            return src_c > tgt_c
        return (src_c > tgt_c) | (src_c < tgt_c - left_chunks)

    def forward(
        self,
        x: Tensor,
        x_lens: Tensor,
        src_key_padding_mask: Optional[Tensor] = None,
        chunk_size: Optional[int] = None,
        left_context_frames: Optional[int] = None,
    ) -> Tuple[Tensor, Tensor]:
        # x: (T, B, d0)
        orig_len = x.shape[0]
        ds_max = max(self.downsampling_factor)
        if ds_max > 1:
            padded_len = ((orig_len + ds_max - 1) // ds_max) * ds_max
            if padded_len > orig_len:
                x = torch.cat([x, x[-1:].expand(padded_len - orig_len, -1, -1)], dim=0)

        if chunk_size is None:
            if self.training and self.causal:
                cs = self.chunk_size[self._chunk_step % len(self.chunk_size)]
                lcf = self.left_context_frames[self._chunk_step % len(self.left_context_frames)]
                self._chunk_step += 1
            else:
                cs, lcf = -1, -1
        else:
            cs = chunk_size
            lcf = -1 if left_context_frames is None else left_context_frames

        left_chunks = -1 if (cs <= 0 or lcf < 0) else max(1, lcf // cs)
        attn_mask = self._build_chunk_mask(x.shape[0], cs, left_chunks, x.device)
        pad_mask = _pad_mask(src_key_padding_mask, x.shape[0])

        for s, stack in enumerate(self.encoders):
            ds = self.downsampling_factor[s]
            x = _downsample_by(x, ds)
            x = stack(
                x,
                attn_mask=None if attn_mask is None else attn_mask[::ds, ::ds],
                src_key_padding_mask=None if pad_mask is None else pad_mask[:, ::ds],
            )
            x = _upsample_by(x, ds)

        od = self.output_downsampling_factor
        x = _downsample_by(x, od)
        t_out = (orig_len + od - 1) // od
        x = x[:t_out]
        if od > 1:
            x_lens = (x_lens + od - 1) // od
        x = self.out_norm(x)
        return x, x_lens


# ---------------------------------------------------------------------------
# Stateless 2-Conv Decoder & TDT Joiner (exact parity with decoder.py / model.rs)
# ---------------------------------------------------------------------------

class Gate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.g = nn.Parameter(torch.zeros(()))


class StatelessDecoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        decoder_dim: int,
        blank_id: int = 0,
        context_size: int = 6,
        dec_conv2_k: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert decoder_dim % 4 == 0, f"decoder_dim must be divisible by 4, got {decoder_dim}"
        self.vocab_size = vocab_size
        self.decoder_dim = decoder_dim
        self.blank_id = blank_id
        self.context_size = context_size
        self.dec_conv2_k = dec_conv2_k
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        k1 = context_size - dec_conv2_k + 1 if dec_conv2_k > 1 else context_size
        assert k1 >= 1, (context_size, dec_conv2_k)
        self.k1 = k1

        self.embedding = nn.Embedding(vocab_size, decoder_dim)
        if context_size > 1:
            self.conv = nn.Conv1d(
                decoder_dim,
                decoder_dim,
                kernel_size=k1,
                padding=0,
                groups=decoder_dim // 4,
                bias=False,
            )
        else:
            self.conv = nn.Identity()
        if dec_conv2_k > 1:
            self.conv2_dw = nn.Conv1d(
                decoder_dim,
                decoder_dim,
                kernel_size=dec_conv2_k,
                padding=0,
                groups=decoder_dim,
                bias=True,
            )
            self.conv2_in = nn.Linear(decoder_dim, decoder_dim, bias=True)
            self.conv2_out = nn.Linear(decoder_dim // 2, decoder_dim, bias=False)
            self.conv2_gate = Gate()

    def forward(self, y: Tensor, need_pad: bool = True) -> Tensor:
        """y: (B, U) int64 -> (B, U, decoder_dim) if need_pad else (B, 1, decoder_dim)."""
        y = y.to(torch.int64)
        if self.context_size > 1 and need_pad:
            # Left-pad token IDs with blank_id BEFORE embedding lookup so u=0..context_size-2
            # match greedy/beam inference (`ctx = [blank_id] * context_size`) bit-for-bit!
            y = F.pad(y, (self.context_size - 1, 0), value=self.blank_id)
        emb = self.embedding(y.clamp(min=0)) * (y >= 0).unsqueeze(-1)
        if self.context_size > 1:
            x = emb.permute(0, 2, 1)  # (B, D, U + context_size - 1) if need_pad else (B, D, context_size)
            if not need_pad:
                assert x.size(-1) == self.context_size, f"Expected {self.context_size} ctx tokens, got {x.size(-1)}"
            h1 = F.relu(self.conv(x))
            if self.dec_conv2_k > 1:
                h1_aligned = h1[:, :, self.dec_conv2_k - 1 :].permute(0, 2, 1)
                c2 = self.conv2_dw(h1).permute(0, 2, 1)
                v, g = self.conv2_in(c2).chunk(2, dim=-1)
                emb = h1_aligned + self.conv2_gate.g * self.conv2_out(v * F.silu(g))
            else:
                emb = h1.permute(0, 2, 1)
        return self.dropout(emb)


class TDTJoiner(nn.Module):
    def __init__(
        self,
        encoder_dim: int,
        decoder_dim: int,
        joiner_dim: int,
        vocab_size: int,
        num_durations: int = 5,
        tied_embedding: Optional[nn.Embedding] = None,
    ) -> None:
        super().__init__()
        self.encoder_proj = ScaledLinear(encoder_dim, joiner_dim, initial_scale=0.25)
        self.decoder_proj = ScaledLinear(decoder_dim, joiner_dim, initial_scale=0.25)
        self.output_linear = nn.Linear(joiner_dim, vocab_size)
        self.tied_output_embed = tied_embedding is not None
        self._tied_embed_ref: List[nn.Embedding] = [tied_embedding] if tied_embedding is not None else []
        if tied_embedding is not None:
            assert joiner_dim == decoder_dim, "Weight tying requires joiner_dim == decoder_dim"
            # Share parameter tensor directly (zero duplicate parameters)
            self.output_linear.weight = tied_embedding.weight
        self.num_durations = num_durations
        if num_durations > 0:
            self.duration_linear = nn.Linear(joiner_dim, num_durations)
            nn.init.normal_(self.duration_linear.weight, std=1e-3)
            nn.init.zeros_(self.duration_linear.bias)

    def project_output(self, h: Tensor) -> Tensor:
        """Apply output projection, reading parametrized tied embedding dynamically during QAT."""
        if self.tied_output_embed:
            w = self._tied_embed_ref[0].weight
            return F.linear(h, w, self.output_linear.bias)
        return self.output_linear(h)

    def forward_tdt(self, enc_out: Tensor, dec_out: Tensor, project_input: bool = True) -> Tuple[Tensor, Tensor]:
        # Run Joiner output heads in FP32 so TDT log-softmax & GradScaler backward never overflow FP16
        with torch.amp.autocast(device_type=enc_out.device.type, enabled=False):
            eo = enc_out.float()
            do = dec_out.float()
            if project_input:
                h = self.encoder_proj(eo) + self.decoder_proj(do)
            else:
                h = eo + do
            h = torch.tanh(h)
            tok_logits = self.project_output(h)
            dur_logits = self.duration_linear(h) if self.num_durations > 0 else torch.empty(0, device=h.device)
        return tok_logits, dur_logits


# ---------------------------------------------------------------------------
# Full Zapformer ASR Model
# ---------------------------------------------------------------------------

def make_pad_mask(lengths: Tensor, max_len: Optional[int] = None) -> Tensor:
    ml = int(lengths.max().item()) if max_len is None else max_len
    return torch.arange(ml, device=lengths.device).unsqueeze(0) >= lengths.unsqueeze(1)


class ZapformerAsrModel(nn.Module):
    def __init__(self, cfg: ZapformerConfig, pre_scaled_proj: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder_embed = ZapConv2dSubsampling(
            in_channels=cfg.input_dim,
            out_channels=cfg.d0,
            embed_channels=cfg.embed_channels,
        )
        self.lang_embed = nn.Embedding(cfg.n_langs, cfg.d0)
        nn.init.zeros_(self.lang_embed.weight)
        self.encoder = Zapformer(cfg, pre_scaled_proj=pre_scaled_proj)
        self.decoder = StatelessDecoder(
            vocab_size=cfg.vocab_size,
            decoder_dim=cfg.decoder_dim,
            blank_id=0,
            context_size=cfg.context_size,
            dec_conv2_k=cfg.dec_conv2_k,
            dropout=0.25 if not cfg.tied_output_embed else 0.10,
        )
        self.joiner = TDTJoiner(
            encoder_dim=cfg.enc_out_dim,
            decoder_dim=cfg.decoder_dim,
            joiner_dim=cfg.joiner_dim,
            vocab_size=cfg.vocab_size,
            num_durations=cfg.num_durations,
            tied_embedding=self.decoder.embedding if cfg.tied_output_embed else None,
        )
        self.use_ctc = cfg.use_ctc
        if cfg.use_ctc:
            self.ctc_head = nn.Linear(cfg.enc_out_dim, cfg.vocab_size)
        else:
            self.ctc_head = None

    def count_shipped_params(self) -> int:
        """Count unique shipped parameters (excluding auxiliary `ctc_head`, counting tied weights once)."""
        seen = set()
        total = 0
        for name, p in self.named_parameters():
            if name.startswith("ctc_head."):
                continue
            pid = p.data_ptr()
            if pid in seen:
                continue
            seen.add(pid)
            total += p.numel()
        return total

    def forward_encoder(
        self,
        feats: Tensor,
        feat_lens: Tensor,
        lang_ids: Optional[Tensor] = None,
        chunk_size: Optional[int] = None,
        left_context_frames: Optional[int] = None,
    ) -> Tuple[Tensor, Tensor]:
        # feats: (B, T_fbank, 80)
        x, x_lens = self.encoder_embed(feats, feat_lens)
        if lang_ids is None:
            lang_ids = torch.zeros(feats.shape[0], dtype=torch.long, device=feats.device)
        x = x + self.lang_embed(lang_ids).unsqueeze(1).to(x.dtype)
        pad_mask = make_pad_mask(x_lens, max_len=x.shape[1]) if x.shape[0] > 1 else None
        x_t, out_lens = self.encoder(
            x.permute(1, 0, 2),
            x_lens,
            src_key_padding_mask=pad_mask,
            chunk_size=chunk_size,
            left_context_frames=left_context_frames,
        )
        return x_t.permute(1, 0, 2).contiguous(), out_lens

    @torch.no_grad()
    def greedy_decode_tdt(
        self,
        enc_out: Tensor,
        enc_lens: Tensor,
        max_symbols_per_step: int = 5,
    ) -> List[List[int]]:
        """Greedy TDT decoding matching `dkaraush/tinyasr/src/model.rs::greedy_tdt`."""
        durations = self.cfg.tdt_durations
        ctx_size = self.cfg.context_size
        b_size = enc_out.shape[0]
        ep = self.joiner.encoder_proj(enc_out)
        results: List[List[int]] = []

        for b in range(b_size):
            t_len = int(enc_lens[b].item())
            hist: List[int] = [0] * ctx_size
            toks: List[int] = []
            t = 0
            syms_on_frame = 0

            def _dec_step(cur_hist: List[int]) -> Tensor:
                ctx_t = torch.tensor([cur_hist[-ctx_size:]], dtype=torch.long, device=enc_out.device)
                dec_y = self.decoder(ctx_t, need_pad=False)  # (1, 1, D)
                return self.joiner.decoder_proj(dec_y[:, 0, :])  # (1, J)

            dec_p = _dec_step(hist)
            while t < t_len:
                h = torch.tanh(ep[b, t : t + 1, :] + dec_p)
                tok_logits = self.joiner.project_output(h)[0]
                tok_id = int(tok_logits.argmax().item())
                if self.joiner.num_durations > 0:
                    dur_logits = self.joiner.duration_linear(h)[0]
                    dur_idx = int(dur_logits.argmax().item())
                    step = durations[dur_idx]
                else:
                    step = 1 if tok_id == 0 else 0

                if tok_id == 0:
                    t += max(1, step)
                    syms_on_frame = 0
                else:
                    toks.append(tok_id)
                    hist.append(tok_id)
                    dec_p = _dec_step(hist)
                    if step > 0:
                        t += step
                        syms_on_frame = 0
                    else:
                        syms_on_frame += 1
                        if syms_on_frame >= max_symbols_per_step:
                            t += 1
                            syms_on_frame = 0
            results.append(toks)
        return results


# ---------------------------------------------------------------------------
# Pure-PyTorch Numerically-Stable TDT Loss, Auxiliary CTC Loss & KD Loss
# ---------------------------------------------------------------------------

def compute_pruned_offsets(
    enc_lens: Tensor,
    target_lens: Tensor,
    t_max: int,
    u_max: int,
    s_range: int,
) -> Tensor:
    """Compute monotonic diagonal pruning window start offsets `(B, T)` for Pruned TDT.

    Guarantees `0 <= u0[b, t] <= max(0, u_len + 1 - s_eff)` where `s_eff = min(s_range, u_max + 1)`,
    and covers `(0, 0)` at `t = 0` and `(t_len - 1, u_len)` at `t = t_len - 1`.
    """
    device = enc_lens.device
    b_size = enc_lens.shape[0]
    s_eff = min(s_range, u_max + 1)
    t_idx = torch.arange(t_max, device=device, dtype=torch.float32).unsqueeze(0)  # (1, T)
    t_den = enc_lens.clamp(min=1).to(torch.float32).unsqueeze(1)  # (B, 1)
    u_num = target_lens.to(torch.float32).unsqueeze(1)  # (B, 1)
    center = torch.floor(t_idx * (u_num / t_den))
    u0 = (center - (s_eff // 2)).to(torch.long)
    max_u0 = (target_lens + 1 - s_eff).clamp(min=0).unsqueeze(1)
    u0 = torch.minimum(torch.maximum(u0, torch.zeros_like(u0)), max_u0)
    # Clamp to valid tensor bounds even for padded frames
    u0 = u0.clamp(min=0, max=max(0, u_max + 1 - s_eff))
    return u0


@torch.no_grad()
def compute_ctc_guided_offsets(
    ctc_logits: Optional[Tensor],
    enc_lens: Tensor,
    target_lens: Tensor,
    t_max: int,
    u_max: int,
    s_range: int,
    blank_id: int = 0,
) -> Tensor:
    """Compute alignment-guided pruning window offsets `(B, T)` using CTC non-blank posterior mass.

    Tracks leading/trailing silence and mid-utterance pauses accurately (unlike a rigid linear
    diagonal), while smoothly falling back to linear alignment in early steps and guaranteeing
    `(0, 0)` and `(t_len - 1, u_len)` reachability.
    """
    if ctc_logits is None or u_max <= 0:
        return compute_pruned_offsets(enc_lens, target_lens, t_max, u_max, s_range)
    device = enc_lens.device
    b_size = enc_lens.shape[0]
    s_eff = min(s_range, u_max + 1)
    if s_eff >= u_max + 1:
        return torch.zeros((b_size, t_max), dtype=torch.long, device=device)

    probs_blank = F.softmax(ctc_logits.detach().float(), dim=-1)[:, :, blank_id]  # (B, T)
    t_idx = torch.arange(t_max, device=device, dtype=torch.long).unsqueeze(0)  # (1, T)
    valid_t = (t_idx < enc_lens.unsqueeze(1)).float()
    # Non-blank activity + small uniform floor (0.06) so early steps remain smoothly connected
    nb = ((1.0 - probs_blank).clamp(0.0, 1.0) + 0.06) * valid_t
    cum_nb = torch.cumsum(nb, dim=1)
    last_idx = (enc_lens - 1).clamp(min=0, max=t_max - 1).unsqueeze(1)
    total_nb = cum_nb.gather(1, last_idx).clamp(min=1e-4)
    u_hat = (cum_nb / total_nb) * target_lens.to(torch.float32).unsqueeze(1)
    u0 = torch.floor(u_hat - (s_eff // 2)).to(torch.long)
    max_u0 = (target_lens + 1 - s_eff).clamp(min=0).unsqueeze(1)
    u0 = torch.minimum(torch.maximum(u0, torch.zeros_like(u0)), max_u0)
    # Guarantee (0, 0) is inside t=0 and (t_len-1, u_len) is inside t=t_len-1
    u0[:, 0] = 0
    end_mask = t_idx >= (enc_lens - 1).clamp(min=0).unsqueeze(1)
    u0 = torch.where(end_mask, max_u0.expand_as(u0), u0)
    return u0.clamp(min=0, max=max(0, u_max + 1 - s_eff))


def _log_add_exp_safe(a: Tensor, b: Tensor) -> Tensor:
    neg_thresh = -1e8
    m = torch.maximum(a, b)
    res = m + torch.log1p(torch.exp(-torch.abs(a - b).clamp(max=80.0)))
    res = torch.where(a <= neg_thresh, b, torch.where(b <= neg_thresh, a, res))
    return res


_TDT_C_LIB: Any = None
_TDT_C_TRIED = False

_TDT_C_SRC = r"""
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline float lae(float a, float b) {
    if (a <= -1e8f) return b;
    if (b <= -1e8f) return a;
    float m = a > b ? a : b;
    float d = fabsf(a - b);
    if (d > 80.0f) return m;
    return m + log1pf(expf(-d));
}

void tdt_pruned_dp_f32(
    int B, int T, int U, int S, int D,
    const float* blank_s,   /* [B, T, S] */
    const float* y_s,       /* [B, T, S] */
    const float* dur_lp,    /* [B, T, S, D] */
    const int* enc_lens,    /* [B] */
    const int* tgt_lens,    /* [B] */
    const int* offsets,     /* [B, T] */
    const int* durations,   /* [D] */
    float* log_z_out,       /* [B] */
    float* occ_blank_d_out, /* [B, T, S, D] */
    float* occ_emit_d_out   /* [B, T, S, D] */
) {
    const float NEG_INF = -1e9f;
    const float NEG_THR = -1e8f;
    const int U1 = U + 1;
    const int T1 = T + 1;
    int z_idx = -1;
    for (int di = 0; di < D; ++di) {
        if (durations[di] == 0) { z_idx = di; break; }
    }

    size_t grid_sz = (size_t)T1 * (size_t)U1;
    size_t tu_sz = (size_t)T * (size_t)U1;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int b = 0; b < B; ++b) {
        int t_len = enc_lens[b];
        int u_len = tgt_lens[b];
        if (t_len > T) t_len = T;
        if (u_len > U) u_len = U;
        if (t_len <= 0) {
            log_z_out[b] = NEG_INF;
            continue;
        }
        float* alpha = (float*)malloc(grid_sz * sizeof(float));
        float* beta  = (float*)malloc(grid_sz * sizeof(float));
        float* b_full = (float*)malloc(tu_sz * sizeof(float));
        float* y_full = (float*)malloc(tu_sz * sizeof(float));
        float* d_full = (float*)malloc(tu_sz * (size_t)D * sizeof(float));
        for (size_t i = 0; i < grid_sz; ++i) { alpha[i] = NEG_INF; beta[i] = NEG_INF; }
        for (size_t i = 0; i < tu_sz; ++i) { b_full[i] = NEG_INF; y_full[i] = NEG_INF; }
        for (size_t i = 0; i < tu_sz * (size_t)D; ++i) d_full[i] = NEG_INF;

        /* Scatter pruned [T, S] into dense [t_len, u_len+1] */
        for (int t = 0; t < t_len; ++t) {
            int u0 = offsets[b * T + t];
            for (int s = 0; s < S; ++s) {
                int u = u0 + s;
                if (u < 0 || u > u_len) continue;
                int s_off = (b * T + t) * S + s;
                int f_off = t * U1 + u;
                b_full[f_off] = blank_s[s_off];
                if (u < u_len) y_full[f_off] = y_s[s_off];
                for (int di = 0; di < D; ++di) {
                    d_full[f_off * D + di] = dur_lp[s_off * D + di];
                }
            }
        }

        /* Forward alpha */
        alpha[0] = 0.0f;
        for (int t = 0; t <= t_len; ++t) {
            float* a_t = alpha + t * U1;
            if (t > 0) {
                for (int di = 0; di < D; ++di) {
                    int d = durations[di];
                    if (d <= 0 || t - d < 0) continue;
                    int pt = t - d;
                    const float* a_pt = alpha + pt * U1;
                    const float* b_pt = b_full + pt * U1;
                    const float* y_pt = y_full + pt * U1;
                    const float* d_pt = d_full + pt * U1 * D;
                    for (int u = 0; u <= u_len; ++u) {
                        float v = a_pt[u] + b_pt[u] + d_pt[u * D + di];
                        a_t[u] = lae(a_t[u], v);
                    }
                    for (int u = 1; u <= u_len; ++u) {
                        float v = a_pt[u - 1] + y_pt[u - 1] + d_pt[(u - 1) * D + di];
                        a_t[u] = lae(a_t[u], v);
                    }
                }
            }
            if (z_idx >= 0 && t < t_len) {
                const float* y_t = y_full + t * U1;
                const float* d_t = d_full + t * U1 * D;
                for (int u = 1; u <= u_len; ++u) {
                    float v = a_t[u - 1] + y_t[u - 1] + d_t[(u - 1) * D + z_idx];
                    a_t[u] = lae(a_t[u], v);
                }
            }
        }

        float log_z = alpha[t_len * U1 + u_len];
        log_z_out[b] = log_z;
        if (log_z <= NEG_THR) {
            free(alpha); free(beta); free(b_full); free(y_full); free(d_full);
            continue;
        }

        /* Backward beta */
        beta[t_len * U1 + u_len] = 0.0f;
        for (int t = t_len - 1; t >= 0; --t) {
            float* b_t = beta + t * U1;
            const float* bl_t = b_full + t * U1;
            const float* y_t = y_full + t * U1;
            const float* d_t = d_full + t * U1 * D;
            for (int di = 0; di < D; ++di) {
                int d = durations[di];
                if (d <= 0 || t + d > t_len) continue;
                const float* b_nt = beta + (t + d) * U1;
                for (int u = 0; u <= u_len; ++u) {
                    float v = bl_t[u] + d_t[u * D + di] + b_nt[u];
                    b_t[u] = lae(b_t[u], v);
                }
                for (int u = 0; u < u_len; ++u) {
                    float v = y_t[u] + d_t[u * D + di] + b_nt[u + 1];
                    b_t[u] = lae(b_t[u], v);
                }
            }
            if (z_idx >= 0) {
                for (int u = u_len - 1; u >= 0; --u) {
                    float v = y_t[u] + d_t[u * D + z_idx] + b_t[u + 1];
                    b_t[u] = lae(b_t[u], v);
                }
            }
        }

        /* Posterior occupancies directly into pruned [B, T, S, D] */
        for (int t = 0; t < t_len; ++t) {
            int u0 = offsets[b * T + t];
            for (int s = 0; s < S; ++s) {
                int u = u0 + s;
                if (u < 0 || u > u_len) continue;
                float a_val = alpha[t * U1 + u];
                if (a_val <= NEG_THR) continue;
                int s_off = (b * T + t) * S + s;
                float bl = blank_s[s_off];
                float yl = (u < u_len) ? y_s[s_off] : NEG_INF;
                for (int di = 0; di < D; ++di) {
                    int d = durations[di];
                    if (t + d > t_len) continue;
                    float dl = dur_lp[s_off * D + di];
                    if (d > 0) {
                        float bn = beta[(t + d) * U1 + u];
                        if (bn > NEG_THR) {
                            float lp = a_val + bl + dl + bn - log_z;
                            if (lp > 20.0f) lp = 20.0f;
                            occ_blank_d_out[s_off * D + di] = expf(lp);
                        }
                    }
                    if (u < u_len) {
                        float bne = beta[(t + d) * U1 + (u + 1)];
                        if (bne > NEG_THR) {
                            float lp = a_val + yl + dl + bne - log_z;
                            if (lp > 20.0f) lp = 20.0f;
                            occ_emit_d_out[s_off * D + di] = expf(lp);
                        }
                    }
                }
            }
        }
        free(alpha); free(beta); free(b_full); free(y_full); free(d_full);
    }
}
"""


def _get_tdt_c_lib() -> Any:
    global _TDT_C_LIB, _TDT_C_TRIED
    if _TDT_C_TRIED:
        return _TDT_C_LIB
    _TDT_C_TRIED = True
    try:
        import ctypes
        import hashlib
        import shutil
        import subprocess
        import tempfile

        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if not cc:
            return None
        key = hashlib.sha256(_TDT_C_SRC.encode("utf-8")).hexdigest()[:16]
        so_path = Path(tempfile.gettempdir()) / f"tinyasr_tdt_dp_{key}.so"
        if not so_path.exists():
            c_path = Path(tempfile.gettempdir()) / f"tinyasr_tdt_dp_{key}.c"
            c_path.write_text(_TDT_C_SRC, encoding="utf-8")
            tmp_so = so_path.with_suffix(".tmp.so")
            # Try OpenMP for multi-core batch parallelism on Linux/A100, fallback cleanly on macOS clang
            res = subprocess.run(
                [cc, "-O3", "-fopenmp", "-shared", "-fPIC", str(c_path), "-lm", "-o", str(tmp_so)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if res.returncode != 0:
                subprocess.run([cc, "-O3", "-shared", "-fPIC", str(c_path), "-lm", "-o", str(tmp_so)], check=True)
            tmp_so.replace(so_path)
        lib = ctypes.CDLL(str(so_path))
        f32_p = ctypes.POINTER(ctypes.c_float)
        i32_p = ctypes.POINTER(ctypes.c_int)
        lib.tdt_pruned_dp_f32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            f32_p, f32_p, f32_p, i32_p, i32_p, i32_p, i32_p,
            f32_p, f32_p, f32_p,
        ]
        lib.tdt_pruned_dp_f32.restype = None
        _TDT_C_LIB = lib
    except Exception:
        _TDT_C_LIB = None
    return _TDT_C_LIB


class _PrunedTdtLossFn(torch.autograd.Function):
    """Memory-efficient vectorized Pruned/Full TDT loss with exact analytical backward DP.

    Operates on pruned `(B, T, S, V)` token logits and `(B, T, S, D)` duration logits
    (only ~160 MiB instead of 14+ GiB unpruned), running batched vector forward/backward DP
    over `(B, T+1, U+1)` with zero Python `B*T*U` autograd tape explosion.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        tok_logits: Tensor,
        dur_logits: Tensor,
        targets: Tensor,
        enc_lens: Tensor,
        target_lens: Tensor,
        offsets: Tensor,
        durations: Tuple[int, ...],
        blank_id: int,
        fastemit_lambda: float,
    ) -> Tensor:
        b_size, t_max, s_range, vocab = tok_logits.shape
        u_max = targets.shape[1]
        num_durs = dur_logits.shape[-1]
        device = tok_logits.device
        neg_inf = -1e9
        neg_thresh = -1e8

        # 1. Exact log-softmax over pruned (B, T, S, V) & (B, T, S, D)
        tok_lp = F.log_softmax(tok_logits.float(), dim=-1)
        dur_lp = F.log_softmax(dur_logits.float(), dim=-1)

        # 2. Extract blank_lp (B, T, S) and target y_lp (B, T, S) inside the pruned window
        s_arange = torch.arange(s_range, device=device, dtype=torch.long).view(1, 1, s_range)
        u_idx = offsets.unsqueeze(-1) + s_arange  # (B, T, S)
        t_arange = torch.arange(t_max, device=device, dtype=torch.long).view(1, t_max, 1)
        valid_t = t_arange < enc_lens.view(b_size, 1, 1)
        valid_u = u_idx <= target_lens.view(b_size, 1, 1)
        valid_y = u_idx < target_lens.view(b_size, 1, 1)

        blank_s = tok_lp[:, :, :, blank_id]  # (B, T, S)
        if u_max > 0:
            u_clamped = u_idx.clamp(min=0, max=u_max - 1)
            tgt_u = targets.clamp(min=0, max=vocab - 1).gather(
                dim=1, index=u_clamped.view(b_size, -1)
            ).view(b_size, t_max, s_range)
            y_s = tok_lp.gather(dim=-1, index=tgt_u.unsqueeze(-1)).squeeze(-1)
            if fastemit_lambda > 0.0:
                y_s = y_s + math.log(1.0 + fastemit_lambda)
        else:
            tgt_u = torch.zeros((b_size, t_max, s_range), dtype=torch.long, device=device)
            y_s = torch.full((b_size, t_max, s_range), neg_inf, dtype=torch.float32, device=device)

        # 3-5. Fast C99 DP path (< 2 ms, zero CUDA kernel-launch overhead) with PyTorch fallback
        c_lib = _get_tdt_c_lib()
        if c_lib is not None:
            import ctypes

            b_np = np.ascontiguousarray(blank_s.detach().cpu().numpy(), dtype=np.float32)
            y_np = np.ascontiguousarray(y_s.detach().cpu().numpy(), dtype=np.float32)
            d_np = np.ascontiguousarray(dur_lp.detach().cpu().numpy(), dtype=np.float32)
            el_np = np.ascontiguousarray(enc_lens.detach().cpu().numpy(), dtype=np.int32)
            tl_np = np.ascontiguousarray(target_lens.detach().cpu().numpy(), dtype=np.int32)
            of_np = np.ascontiguousarray(offsets.detach().cpu().numpy(), dtype=np.int32)
            du_np = np.ascontiguousarray(np.array(durations, dtype=np.int32))
            lz_np = np.full((b_size,), neg_inf, dtype=np.float32)
            ob_np = np.zeros((b_size, t_max, s_range, num_durs), dtype=np.float32)
            oe_np = np.zeros((b_size, t_max, s_range, num_durs), dtype=np.float32)
            f32_p = ctypes.POINTER(ctypes.c_float)
            i32_p = ctypes.POINTER(ctypes.c_int)
            c_lib.tdt_pruned_dp_f32(
                b_size, t_max, u_max, s_range, num_durs,
                b_np.ctypes.data_as(f32_p),
                y_np.ctypes.data_as(f32_p),
                d_np.ctypes.data_as(f32_p),
                el_np.ctypes.data_as(i32_p),
                tl_np.ctypes.data_as(i32_p),
                of_np.ctypes.data_as(i32_p),
                du_np.ctypes.data_as(i32_p),
                lz_np.ctypes.data_as(f32_p),
                ob_np.ctypes.data_as(f32_p),
                oe_np.ctypes.data_as(f32_p),
            )
            log_z = torch.from_numpy(lz_np).to(device)
            valid_b = (enc_lens > 0) & (log_z > neg_thresh)
            occ_blank_d = torch.from_numpy(ob_np).to(device)
            occ_emit_d = torch.from_numpy(oe_np).to(device)
        else:
            # Pure-PyTorch vectorized fallback
            blank_full = torch.full((b_size, t_max, u_max + 1), neg_inf, dtype=torch.float32, device=device)
            y_full = torch.full((b_size, t_max, u_max + 1), neg_inf, dtype=torch.float32, device=device)
            dur_full = torch.full((b_size, t_max, u_max + 1, num_durs), neg_inf, dtype=torch.float32, device=device)

            u_safe = u_idx.clamp(min=0, max=u_max)
            blank_masked = torch.where(valid_t & valid_u, blank_s, torch.full_like(blank_s, neg_inf))
            y_masked = torch.where(valid_t & valid_y, y_s, torch.full_like(y_s, neg_inf))
            dur_masked = torch.where(
                (valid_t & valid_u).unsqueeze(-1),
                dur_lp,
                torch.full_like(dur_lp, neg_inf),
            )
            blank_full.scatter_(2, u_safe, blank_masked)
            y_full.scatter_(2, u_safe, y_masked)
            dur_full.scatter_(2, u_safe.unsqueeze(-1).expand(-1, -1, -1, num_durs), dur_masked)

            nz_durs = [(idx, d) for idx, d in enumerate(durations) if d > 0]
            z_durs = [idx for idx, d in enumerate(durations) if d == 0]
            has_zero_dur = len(z_durs) > 0
            z_d_idx = z_durs[0] if has_zero_dur else -1

            alpha = torch.full((b_size, t_max + 1, u_max + 1), neg_inf, dtype=torch.float32, device=device)
            alpha[:, 0, 0] = 0.0
            emit0 = (y_full[:, :, :u_max] + dur_full[:, :, :u_max, z_d_idx]) if (has_zero_dur and u_max > 0) else None
            skip_blank = [(d, blank_full + dur_full[:, :, :, d_idx]) for d_idx, d in nz_durs]
            skip_emit = [
                (d, y_full[:, :, :u_max] + dur_full[:, :, :u_max, d_idx])
                for d_idx, d in nz_durs
            ] if u_max > 0 else []

            for t in range(t_max + 1):
                cur = alpha[:, t, :].clone()
                if t > 0:
                    for d, sb in skip_blank:
                        pt = t - d
                        if pt >= 0:
                            cur = _log_add_exp_safe(cur, alpha[:, pt, :] + sb[:, pt, :])
                    if u_max > 0:
                        for d, se in skip_emit:
                            pt = t - d
                            if pt >= 0:
                                cur[:, 1:] = _log_add_exp_safe(cur[:, 1:], alpha[:, pt, :-1] + se[:, pt, :])
                if has_zero_dur and t < t_max and u_max > 0 and emit0 is not None:
                    e0_t = emit0[:, t, :]
                    for u in range(1, u_max + 1):
                        cur[:, u] = _log_add_exp_safe(cur[:, u], cur[:, u - 1] + e0_t[:, u - 1])
                alpha[:, t, :] = cur

            b_idx = torch.arange(b_size, device=device)
            log_z = alpha[b_idx, enc_lens, target_lens]
            valid_b = (enc_lens > 0) & (log_z > neg_thresh)

            beta = torch.full((b_size, t_max + 1, u_max + 1), neg_inf, dtype=torch.float32, device=device)
            beta[b_idx, enc_lens, target_lens] = 0.0
            for t in range(t_max - 1, -1, -1):
                cur = beta[:, t, :].clone()
                for d, sb in skip_blank:
                    nt = t + d
                    if nt <= t_max:
                        cur = _log_add_exp_safe(cur, sb[:, t, :] + beta[:, nt, :])
                if u_max > 0:
                    for d, se in skip_emit:
                        nt = t + d
                        if nt <= t_max:
                            cur[:, :-1] = _log_add_exp_safe(cur[:, :-1], se[:, t, :] + beta[:, nt, 1:])
                if has_zero_dur and u_max > 0 and emit0 is not None:
                    e0_t = emit0[:, t, :]
                    for u in range(u_max - 1, -1, -1):
                        cur[:, u] = _log_add_exp_safe(cur[:, u], e0_t[:, u] + cur[:, u + 1])
                active_t = (t < enc_lens).unsqueeze(-1)
                beta[:, t, :] = torch.where(active_t, cur, beta[:, t, :])

            a_s = alpha[:, :t_max, :].gather(2, u_safe)
            u_next = (u_idx + 1).clamp(min=0, max=u_max)
            log_z_3 = log_z.view(b_size, 1, 1)
            occ_blank_d = torch.zeros((b_size, t_max, s_range, num_durs), dtype=torch.float32, device=device)
            occ_emit_d = torch.zeros((b_size, t_max, s_range, num_durs), dtype=torch.float32, device=device)
            valid_cell = valid_t & valid_u & valid_b.view(b_size, 1, 1)
            valid_emit = valid_t & valid_y & valid_b.view(b_size, 1, 1)
            for d_idx, d in enumerate(durations):
                t_next = (t_arange + d).clamp(max=t_max)
                in_t_bound = (t_arange + d) <= enc_lens.view(b_size, 1, 1)
                stride_u = u_max + 1
                beta_flat = beta.view(b_size, (t_max + 1) * stride_u)
                if d > 0:
                    idx_b = (t_next * stride_u + u_safe).view(b_size, -1)
                    b_next = beta_flat.gather(1, idx_b).view(b_size, t_max, s_range)
                    log_p = a_s + blank_s + dur_lp[:, :, :, d_idx] + b_next - log_z_3
                    m_b = valid_cell & in_t_bound & (a_s > neg_thresh) & (b_next > neg_thresh)
                    occ_blank_d[:, :, :, d_idx] = torch.where(m_b, torch.exp(log_p.clamp(max=20.0)), torch.zeros_like(log_p))
                if u_max > 0:
                    idx_e = (t_next * stride_u + u_next).view(b_size, -1)
                    b_next_e = beta_flat.gather(1, idx_e).view(b_size, t_max, s_range)
                    log_p_e = a_s + y_s + dur_lp[:, :, :, d_idx] + b_next_e - log_z_3
                    m_e = valid_emit & in_t_bound & (a_s > neg_thresh) & (b_next_e > neg_thresh)
                    occ_emit_d[:, :, :, d_idx] = torch.where(m_e, torch.exp(log_p_e.clamp(max=20.0)), torch.zeros_like(log_p_e))

        occ_blank = occ_blank_d.sum(dim=-1)  # (B, T, S)
        occ_emit = occ_emit_d.sum(dim=-1)  # (B, T, S)
        occ_total = occ_blank + occ_emit  # (B, T, S)
        occ_dur = occ_blank_d + occ_emit_d  # (B, T, S, D)

        # Normalize per-utterance loss by (u_len + 1) and average over valid utterances
        n_valid = valid_b.sum().clamp(min=1).to(torch.float32)
        utt_scale = torch.where(
            valid_b,
            1.0 / (target_lens.to(torch.float32) + 1.0) / n_valid,
            torch.zeros_like(log_z),
        )  # (B,)
        loss = torch.where(valid_b, -log_z / (target_lens.to(torch.float32) + 1.0), torch.zeros_like(log_z)).sum() / n_valid

        # Exact gradient w.r.t. dur_logits: utt_scale * (occ_total * p_dur - occ_dur)
        s3 = utt_scale.view(b_size, 1, 1)
        grad_dur = s3.unsqueeze(-1) * (occ_total.unsqueeze(-1) * torch.exp(dur_lp) - occ_dur)

        # Save lightweight tensors for backward (we recompute exp(tok_lp) in chunks or reuse tok_lp)
        ctx.save_for_backward(tok_lp, occ_total, occ_blank, occ_emit, tgt_u, s3, grad_dur)
        ctx.blank_id = blank_id
        ctx.tok_dtype = tok_logits.dtype
        ctx.dur_dtype = dur_logits.dtype
        return loss

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tuple[Optional[Tensor], ...]:  # type: ignore[override]
        tok_lp, occ_total, occ_blank, occ_emit, tgt_u, s3, grad_dur = ctx.saved_tensors
        g = grad_output.float()
        # grad_tok_logits = g * s3 * (occ_total * softmax(tok) - occ_blank * e_blank - occ_emit * e_y)
        # Compute in-place on a single float32 buffer to halve peak VRAM!
        grad_tok = torch.exp(tok_lp)
        grad_tok.mul_((g * s3 * occ_total).unsqueeze(-1))
        grad_tok[:, :, :, ctx.blank_id].sub_(g * s3 * occ_blank)
        grad_tok.scatter_add_(-1, tgt_u.unsqueeze(-1), -(g * s3 * occ_emit).unsqueeze(-1))
        return (
            grad_tok.to(ctx.tok_dtype),
            (grad_dur * g).to(ctx.dur_dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def tdt_loss(
    tok_logits: Tensor,
    dur_logits: Tensor,
    targets: Tensor,
    enc_lens: Tensor,
    target_lens: Tensor,
    durations: Sequence[int] = (0, 1, 2, 3, 4),
    blank_id: int = 0,
    fastemit_lambda: float = 0.001,
    offsets: Optional[Tensor] = None,
) -> Tensor:
    """Memory-efficient exact log-space Pruned/Full TDT NLL loss.

    Args:
      tok_logits: (B, T, S, V) unnormalized token logits (full `S = U+1` or pruned `S = s_range`)
      dur_logits: (B, T, S, D) unnormalized duration logits
      targets: (B, U) int64 token IDs
      enc_lens: (B,) valid encoder lengths <= T
      target_lens: (B,) valid target lengths <= U
      offsets: optional (B, T) int64 start label indices (all zeros when unpruned)
    """
    b_size, t_max, _, _ = tok_logits.shape
    if offsets is None:
        offsets = torch.zeros((b_size, t_max), dtype=torch.long, device=tok_logits.device)
    return _PrunedTdtLossFn.apply(
        tok_logits,
        dur_logits,
        targets,
        enc_lens,
        target_lens,
        offsets,
        tuple(int(d) for d in durations),
        int(blank_id),
        float(fastemit_lambda),
    )


def compute_ctc_loss(
    ctc_logits: Tensor,
    enc_lens: Tensor,
    targets: Tensor,
    target_lens: Tensor,
    blank_id: int = 0,
) -> Tensor:
    """Numerically-stable CTC loss supporting empty-target silence samples cleanly."""
    log_probs = F.log_softmax(ctc_logits.float(), dim=-1).permute(1, 0, 2)  # (T, B, V)
    valid = target_lens > 0
    if not valid.any():
        # Silence batch: encourage blank probability on every frame
        return -log_probs[:, :, blank_id].mean()
    lp_v = log_probs[:, valid, :]
    in_lens_v = enc_lens[valid].cpu()
    tgt_lens_v = target_lens[valid].cpu()
    flat_tgts = torch.cat([targets[b, : int(target_lens[b].item())] for b in range(targets.shape[0]) if valid[b]]).cpu()
    ctc = F.ctc_loss(
        lp_v,
        flat_tgts,
        in_lens_v,
        tgt_lens_v,
        blank=blank_id,
        reduction="mean",
        zero_infinity=True,
    )
    if (~valid).any():
        sil_loss = -log_probs[:, ~valid, blank_id].mean()
        ctc = ctc + 0.5 * sil_loss
    return ctc


def compute_kd_loss(
    student_enc: Tensor,
    teacher_enc: Tensor,
    enc_lens: Tensor,
    student_ctc: Optional[Tensor] = None,
    teacher_ctc: Optional[Tensor] = None,
    enc_adapter: Optional[nn.Module] = None,
    hidden_weight: float = 0.5,
    logit_weight: float = 0.3,
    temperature: float = 2.0,
) -> Tensor:
    """Teacher-Student KD loss: masked cosine+MSE encoder distillation + temperature-scaled logit KL."""
    s_enc = enc_adapter(student_enc) if enc_adapter is not None else student_enc
    t_min = min(s_enc.shape[1], teacher_enc.shape[1])
    s_enc = s_enc[:, :t_min].float()
    t_enc = teacher_enc[:, :t_min].detach().float()
    mask = (~make_pad_mask(enc_lens.clamp(max=t_min), max_len=t_min)).float().unsqueeze(-1)
    denom = mask.sum().clamp(min=1.0)

    mse = ((s_enc - t_enc).pow(2) * mask).sum() / (denom * s_enc.shape[-1])
    cos = (1.0 - F.cosine_similarity(s_enc, t_enc, dim=-1, eps=1e-6)) * mask.squeeze(-1)
    loss_h = mse + cos.sum() / denom

    loss = hidden_weight * loss_h
    if student_ctc is not None and teacher_ctc is not None and logit_weight > 0.0:
        v_min = min(student_ctc.shape[-1], teacher_ctc.shape[-1])
        s_lp = F.log_softmax(student_ctc[:, :t_min, :v_min].float() / temperature, dim=-1)
        t_p = F.softmax(teacher_ctc[:, :t_min, :v_min].detach().float() / temperature, dim=-1)
        kl = F.kl_div(s_lp, t_p, reduction="none").sum(dim=-1) * mask.squeeze(-1)
        loss = loss + logit_weight * (temperature * temperature) * (kl.sum() / denom)
    return loss


# ---------------------------------------------------------------------------
# QAT Quantization Parametrizations (Exact Parity with export_tzf.py!)
# ---------------------------------------------------------------------------

def symmetric_fake_quant(w: Tensor, bits: int, group: int) -> Tensor:
    """Symmetric group-wise / per-row fake quantization with fp16 scales matching `export_tzf.py`."""
    if bits >= 16:
        return w
    qmax = float((1 << (bits - 1)) - 1)  # 7 for int4, 127 for int8
    orig_shape = w.shape
    rows = orig_shape[0]
    x = w.reshape(rows, -1).float()
    k = x.shape[1]
    grp = k if group <= 0 or group >= k else group
    pad = (-k) % grp
    if pad:
        x = F.pad(x, (0, pad))
    x = x.reshape(rows, -1, grp)
    mx = x.abs().amax(dim=-1, keepdim=True)
    # Match export_tzf quant_row: scale = max(|g|)/qmax in fp16 (fallback 1.0 when zero)
    sc = torch.where(mx > 0, mx / qmax, torch.ones_like(mx)).half().float()
    q = torch.clamp(torch.round(x / sc), -qmax, qmax)
    y = (q * sc).reshape(rows, -1)[:, :k].reshape(orig_shape)
    return y.to(w.dtype)


class FakeQuantParam(nn.Module):
    """STE parametrization for INT4g64 / INT8 quantization."""

    def __init__(self, bits: int, group: int) -> None:
        super().__init__()
        self.bits = bits
        self.group = group

    def forward(self, w: Tensor) -> Tensor:
        wq = symmetric_fake_quant(w.detach(), self.bits, self.group)
        return w + (wq - w).detach()


@torch.no_grad()
def kmeans_4d(wn: Tensor, k: int, iters: int = 15, seed: int = 42, zero_centroid: bool = True) -> Tensor:
    """Fast k-means on (N, 4) float32 tensor with optional centroid-0 pinned at [0,0,0,0]."""
    n = wn.shape[0]
    gen = torch.Generator(device=wn.device)
    gen.manual_seed(seed)
    n_sub = min(n, 65536)
    sub = wn[torch.randint(0, n, (n_sub,), generator=gen, device=wn.device)]
    idx = torch.randint(0, n_sub, (k,), generator=gen, device=wn.device)
    c = sub[idx].clone()
    if zero_centroid:
        c[0].zero_()
    for _ in range(iters):
        c_sq = (c * c).sum(dim=1).unsqueeze(0)
        dist = c_sq - 2.0 * (sub @ c.t())
        a = dist.argmin(dim=1)
        cn = torch.zeros_like(c)
        cnt = torch.zeros(k, device=wn.device)
        cn.index_add_(0, a, sub)
        cnt.index_add_(0, a, torch.ones_like(a, dtype=torch.float32))
        mask = cnt > 0
        if zero_centroid:
            mask[0] = False
        c[mask] = cn[mask] / cnt[mask].unsqueeze(1)
    return c


class VQ4DParam(nn.Module):
    """Differentiable 4D-VQ (2-bit: k1=256, k2=0) and 4D-RVQ (3-bit: k1=256, k2=16) STE QAT module.

    Uses fp16-rounded codebooks and fp16 scales in forward so STE QAT matches TZF8 inference bit-for-bit.
    """

    def __init__(
        self,
        w_init: Tensor,
        k1: int = 256,
        k2: int = 0,
        group: int = 0,
        refresh_every: int = 2,
        zero_centroid: bool = True,
        skip_init: bool = False,
        kmeans_iters: int = 15,
    ) -> None:
        super().__init__()
        self.k1 = k1
        self.k2 = k2
        self.group = group
        self.refresh_every = refresh_every
        self.zero_centroid = zero_centroid
        self._step = 0

        dev = w_init.device
        if skip_init:
            self.C1 = nn.Parameter(torch.zeros(k1, 4, device=dev))
            self.C2 = nn.Parameter(torch.zeros(k2, 4, device=dev)) if k2 > 0 else None
        else:
            x, s, _, _, _ = self._prep(w_init.float())
            wn = (x / s).reshape(-1, 4)
            c1 = kmeans_4d(wn, k1, iters=kmeans_iters, zero_centroid=zero_centroid)
            self.C1 = nn.Parameter(c1.to(dev))
            if k2 > 0:
                with torch.no_grad():
                    a1 = self._assign(wn, c1)
                    res = wn - c1[a1]
                    c2 = kmeans_4d(res, k2, iters=max(8, kmeans_iters - 5), zero_centroid=zero_centroid)
                self.C2 = nn.Parameter(c2.to(dev))
            else:
                self.C2 = None

        self.register_buffer("_last_a1", torch.empty(0, dtype=torch.uint8), persistent=False)
        self.register_buffer("_last_a2", torch.empty(0, dtype=torch.uint8), persistent=False)

    def _prep(self, w: Tensor) -> Tuple[Tensor, Tensor, torch.Size, int, int]:
        orig_shape = w.shape
        x = w.reshape(orig_shape[0], -1)
        orig_cols = x.shape[1]
        align = self.group if self.group > 0 else 4
        pad = (-orig_cols) % align
        if pad:
            x = F.pad(x, (0, pad))
        if self.group > 0:
            x = x.reshape(orig_shape[0], -1, self.group)
        s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8).half().float()
        return x, s, orig_shape, orig_cols, pad

    @staticmethod
    @torch.no_grad()
    def _assign(wn: Tensor, c: Tensor) -> Tensor:
        n = wn.shape[0]
        c_sq = (c * c).sum(dim=1).unsqueeze(0)
        ct = c.t().contiguous()
        out = torch.empty(n, dtype=torch.long, device=wn.device)
        bs = 65536
        for i in range(0, n, bs):
            ch = wn[i : i + bs]
            out[i : i + bs] = (c_sq - 2.0 * (ch @ ct)).argmin(dim=1)
        return out

    def _effective_codebooks(self) -> Tuple[Tensor, Optional[Tensor]]:
        c1 = self.C1.float()
        if self.zero_centroid:
            c1 = torch.cat([torch.zeros_like(c1[:1]), c1[1:]], dim=0)
        c1_q = c1 + (c1.half().float() - c1).detach()
        if self.C2 is None:
            return c1_q, None
        c2 = self.C2.float()
        if self.zero_centroid:
            c2 = torch.cat([torch.zeros_like(c2[:1]), c2[1:]], dim=0)
        c2_q = c2 + (c2.half().float() - c2).detach()
        return c1_q, c2_q

    def forward(self, w: Tensor) -> Tensor:
        x, s, orig_shape, orig_cols, _ = self._prep(w.float())
        wn = (x / s).reshape(-1, 4)
        c1, c2 = self._effective_codebooks()

        recompute = (
            (not self.training)
            or (self._last_a1.numel() != wn.shape[0])
            or (self._step % self.refresh_every == 0)
        )
        if recompute:
            a1 = self._assign(wn.detach(), c1.detach())
            self._last_a1 = a1.to(torch.uint8)
        else:
            a1 = self._last_a1.long()

        rec = F.embedding(a1, c1)
        if c2 is not None:
            res = (wn - rec).detach()
            if recompute:
                a2 = self._assign(res, c2.detach())
                self._last_a2 = a2.to(torch.uint8)
            else:
                a2 = self._last_a2.long()
            rec = rec + F.embedding(a2, c2)

        if self.training:
            self._step += 1

        w_q = (rec.reshape(x.shape) * s).reshape(orig_shape[0], -1)[:, :orig_cols].reshape(orig_shape)
        w_eff = w_q + (w.float() - w.float().detach())
        return w_eff.to(w.dtype)


def classify_tensor_quant(full_name: str, shape: Sequence[int], scheme: str) -> Optional[Dict[str, Any]]:
    """Single source of truth mapping a tensor name+shape + scheme -> quantization spec.

    Shared by BOTH `attach_qat()` (training) and `export_tzf.py` (export) to guarantee
    100% train <-> runtime quantization parity (ml-training Gate 2.4)!
    """
    if len(shape) != 2 or not full_name.endswith(".weight"):
        return None
    if full_name.startswith(("ctc_head.", "lang_embed.")):
        return None
    if "rel_pos.weight" in full_name or "depthwise_conv" in full_name:
        return None
    rows, cols = int(shape[0]), int(shape[1])
    if rows < 32 or cols % 16 != 0:
        return None

    is_proj = ".proj.weight" in full_name
    is_enc_body = full_name.startswith("encoder.encoders.") and not is_proj
    is_head = full_name in ("decoder.embedding.weight", "joiner.output_linear.weight")
    is_embed_out = full_name == "encoder_embed.out.weight"
    is_dec_or_join = full_name.startswith(("decoder.", "joiner."))

    if scheme == "fp32":
        return None

    if scheme == "int4_g64_int8":
        # Stock TZF7 TinyASR layout
        if is_proj or rows < 64:
            return None
        if is_head or is_embed_out:
            return {"kind": "int", "bits": 8, "group": cols}
        if is_dec_or_join or full_name.startswith("encoder_embed."):
            grp = 64 if cols % 64 == 0 else cols
            return {"kind": "int", "bits": 8, "group": grp}
        if is_enc_body:
            if cols % 64 == 0:
                return {"kind": "int", "bits": 4, "group": 64}
            return {"kind": "int", "bits": 8, "group": cols}
        return None

    if scheme in ("micro_vq2b", "micro_rvq3b"):
        k2 = 0 if scheme == "micro_vq2b" else 16
        if is_enc_body:
            return {"kind": "vq", "k1": 256, "k2": k2, "group": 0}
        if is_proj:
            grp = 64 if cols % 64 == 0 else cols
            return {"kind": "int", "bits": 8, "group": grp}
        if is_head or is_embed_out or is_dec_or_join:
            grp = 64 if cols % 64 == 0 else cols
            return {"kind": "int", "bits": 4, "group": grp}
        return None

    raise ValueError(f"Unknown quantization scheme: {scheme}")


def attach_qat(
    model: ZapformerAsrModel,
    scheme: str,
    kmeans_iters: int = 15,
    skip_init: bool = False,
) -> Dict[str, int]:
    """Attach STE fake-quant / 4D-VQ / 4D-RVQ parametrizations to `model` matching `export_tzf.py`."""
    stats: Dict[str, int] = {}
    if scheme == "fp32":
        return stats
    seen_ptrs = set()
    for mod_name, mod in list(model.named_modules()):
        if mod_name.startswith("ctc_head"):
            continue
        if "weight" not in mod._parameters:
            continue
        w = mod._parameters.get("weight")
        if w is None or P.is_parametrized(mod, "weight"):
            continue
        # Handle tied output_linear.weight == decoder.embedding.weight cleanly:
        # parametrize decoder.embedding.weight once and sync joiner.output_linear!
        ptr = w.data_ptr()
        if ptr in seen_ptrs:
            continue
        full_name = f"{mod_name}.weight" if mod_name else "weight"
        spec = classify_tensor_quant(full_name, tuple(w.shape), scheme)
        if spec is None:
            continue
        seen_ptrs.add(ptr)
        if spec["kind"] == "vq":
            param = VQ4DParam(
                w.data,
                k1=spec["k1"],
                k2=spec["k2"],
                group=spec["group"],
                refresh_every=2,
                zero_centroid=True,
                skip_init=skip_init,
                kmeans_iters=kmeans_iters,
            )
            P.register_parametrization(mod, "weight", param)
            key = f"vq_k1_{spec['k1']}_k2_{spec['k2']}"
        else:
            P.register_parametrization(mod, "weight", FakeQuantParam(spec["bits"], spec["group"]))
            key = f"int{spec['bits']}_g{spec['group']}"
        stats[key] = stats.get(key, 0) + w.numel()
    return stats


def export_clean_state_dict(
    model: ZapformerAsrModel,
    include_vq_codebooks: bool = True,
) -> Tuple[Dict[str, Tensor], Dict[str, Dict[str, Tensor]]]:
    """Extract a clean, unwrapped state dict (no `.parametrizations.`, no `ctc_head.`, no duplicate tied head).

    Returns:
      - `weights`: clean parameter dict ready for `safetensors.torch.save_file` or `export_tzf.py`
      - `vq_codebooks`: mapping `tensor_name -> {"C1": Tensor, "C2": Tensor (optional)}` for trained VQ layers
    """
    weights: Dict[str, Tensor] = {}
    vq_codebooks: Dict[str, Dict[str, Tensor]] = {}
    tied = model.cfg.tied_output_embed

    for mod_name, mod in model.named_modules():
        if mod_name.startswith("ctc_head") or ".parametrizations" in mod_name:
            continue
        # Direct parameters and parametrized weights on this module
        if P.is_parametrized(mod, "weight"):
            full_name = f"{mod_name}.weight" if mod_name else "weight"
            if tied and full_name == "joiner.output_linear.weight":
                continue
            plist = mod.parametrizations.weight
            # Store original master float weight (so re-exporting or resuming QAT has exact master weights)
            orig_w = plist.original.detach().cpu().contiguous()
            weights[full_name] = orig_w
            if include_vq_codebooks:
                for pmod in plist:
                    if isinstance(pmod, VQ4DParam):
                        c1, c2 = pmod._effective_codebooks()
                        entry = {"C1": c1.detach().cpu().contiguous()}
                        if c2 is not None:
                            entry["C2"] = c2.detach().cpu().contiguous()
                        vq_codebooks[full_name] = entry
        for pname, param in mod._parameters.items():
            if param is None:
                continue
            if pname == "weight" and P.is_parametrized(mod, "weight"):
                continue
            full_name = f"{mod_name}.{pname}" if mod_name else pname
            if full_name.startswith("ctc_head."):
                continue
            if tied and full_name == "joiner.output_linear.weight":
                continue
            weights[full_name] = param.detach().cpu().contiguous()

    # Final Gate 1/2 hygiene assertions
    for k in weights:
        assert ".parametrizations." not in k, f"Wrapper leak in exported state_dict: {k}"
        assert "_q_cache" not in k, f"Cache leak in exported state_dict: {k}"
        assert not k.startswith("ctc_head."), f"Training-only ctc_head leaked: {k}"
        if tied:
            assert k != "joiner.output_linear.weight", "Duplicate tied joiner.output_linear.weight leaked!"

    return weights, vq_codebooks


def load_clean_state_dict(
    model: ZapformerAsrModel,
    state_dict: Dict[str, Tensor],
    allow_missing_ctc: bool = True,
) -> None:
    """Strict state-dict loader that handles tied `joiner.output_linear.weight` and optional `ctc_head`."""
    sd = dict(state_dict)
    if model.cfg.tied_output_embed and "joiner.output_linear.weight" not in sd and "decoder.embedding.weight" in sd:
        sd["joiner.output_linear.weight"] = sd["decoder.embedding.weight"]

    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed_missing = set()
    if allow_missing_ctc:
        allowed_missing |= {"ctc_head.weight", "ctc_head.bias"}
    bad_missing = [k for k in missing if k not in allowed_missing]
    assert not unexpected, f"Unexpected keys when loading ZapformerAsrModel: {unexpected}"
    assert not bad_missing, f"Missing required keys when loading ZapformerAsrModel: {bad_missing}"
    # Re-establish weight tying after load_state_dict
    if model.cfg.tied_output_embed:
        model.joiner.output_linear.weight = model.decoder.embedding.weight
