#!/usr/bin/env python3
"""Standalone pure-PyTorch Zipformer v9a + LSTM/Conv Decoder + TDT Joiner (zero k2/icefall).

Exact 100% tensor-name & numerical parity (`strict=True`, 0 missing / 0 unexpected keys) with:
  - `TelegramMessenger/TinyASR` (`checkpoints/float32/zh/model.dequantized.safetensors`, TZF6)
  - `sona-asr-core` pure-Rust WASM SIMD128 `ZipEncoder` + `Transducer` (`TZF3/4/6/8`)

Includes:
  - Structured L2-importance channel & layer pruning (`prune_zipformer_from_teacher`) to warm-start
    a compact `< 8.5 MiB` Zipformer student directly from the 67.2M Official FP32 Teacher.
  - 3-bit 4D-RVQ / 2-bit 4D-VQ / INT4g64 STE QAT parametrization (`attach_zipformer_qat`) and
    direct `TZF8` binary exporter (`export_zipformer_to_tzf8`).
"""

from __future__ import annotations

import copy
import gzip
import json
import math
import shutil
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as P
from torch import Tensor

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from zapformer_model import (  # noqa: E402
    FakeQuantParam,
    VQ4DParam,
    kmeans_4d,
)


# ---------------------------------------------------------------------------
# Pure-PyTorch Zipformer v9a Activations & Norms (exact parity with zipformer.rs)
# ---------------------------------------------------------------------------

def swoosh_r(x: Tensor) -> Tensor:
    xf = x.float()
    return (F.softplus(xf - 1.0) - 0.08 * xf - 0.313261687).to(x.dtype)


def swoosh_l(x: Tensor) -> Tensor:
    xf = x.float()
    return (F.softplus(xf - 4.0) - 0.08 * xf - 0.035).to(x.dtype)


class BiasNorm(nn.Module):
    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.log_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        b = self.bias.float()
        log_s = self.log_scale.float().clamp(-1.5, 1.5) if self.training else self.log_scale.float()
        denom = ((xf - b).pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-12)).sqrt()
        return (xf * (log_s.exp() / denom)).to(x.dtype)


class BypassModule(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.bypass_scale = nn.Parameter(torch.full((embed_dim,), 0.5))

    def forward(self, src_orig: Tensor, src: Tensor) -> Tensor:
        sc = self.bypass_scale.clamp(0.0, 1.0) if self.training else self.bypass_scale
        return src_orig + (src - src_orig) * sc


def convert_num_channels(x: Tensor, num_channels: int) -> Tensor:
    c = x.shape[-1]
    if num_channels <= c:
        return x[..., :num_channels]
    pad = torch.zeros((*x.shape[:-1], num_channels - c), dtype=x.dtype, device=x.device)
    return torch.cat((x, pad), dim=-1)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ZipformerV9aConfig:
    input_dim: int = 80
    embed_channels: Tuple[int, int, int] = (8, 32, 128)
    encoder_dim: Tuple[int, ...] = (192, 256, 384, 512, 384, 256)
    num_encoder_layers: Tuple[int, ...] = (2, 2, 3, 3, 3, 2)
    downsampling_factor: Tuple[int, ...] = (1, 2, 4, 8, 4, 2)
    feedforward_dim: Tuple[int, ...] = (512, 768, 1024, 1536, 1024, 768)
    num_heads: Tuple[int, ...] = (4, 4, 4, 8, 4, 4)
    query_head_dim: Tuple[int, ...] = (32, 32, 32, 32, 32, 32)
    value_head_dim: Tuple[int, ...] = (12, 12, 12, 12, 12, 12)
    pos_head_dim: Tuple[int, ...] = (4, 4, 4, 4, 4, 4)
    cnn_module_kernel: Tuple[int, ...] = (31, 31, 15, 15, 15, 31)
    pos_dim: int = 48
    output_downsampling_factor: int = 2
    vocab_size: int = 7200
    decoder_dim: int = 512
    joiner_dim: int = 512
    context_size: int = 2
    lstm_hidden: int = 512
    num_durations: int = 5
    tdt_durations: Tuple[int, ...] = (0, 1, 2, 3, 4)
    n_langs: int = 16
    chunk: int = 32
    left_context: int = 128
    use_ctc: bool = False

    @property
    def d0(self) -> int:
        return self.encoder_dim[0]

    @property
    def enc_out_dim(self) -> int:
        return max(self.encoder_dim)

    @classmethod
    def from_tinyasr_runtime_config(cls, rc: Dict[str, Any], vocab_size: int = 7200, n_langs: int = 16) -> "ZipformerV9aConfig":
        n_stacks = int(rc["n_stacks"])
        g = lambda k: tuple(int(rc[f"{k}.{i}"]) for i in range(n_stacks))
        return cls(
            input_dim=80,
            embed_channels=(8, 32, 128),
            encoder_dim=g("encoder_dim"),
            num_encoder_layers=g("num_encoder_layers"),
            downsampling_factor=g("downsampling_factor"),
            feedforward_dim=g("feedforward_dim"),
            num_heads=g("num_heads"),
            query_head_dim=g("query_head_dim"),
            value_head_dim=g("value_head_dim"),
            pos_head_dim=g("pos_head_dim"),
            cnn_module_kernel=g("cnn_module_kernel"),
            pos_dim=int(rc["pos_dim"]),
            output_downsampling_factor=2,
            vocab_size=vocab_size,
            decoder_dim=int(rc["decoder_dim"]),
            joiner_dim=int(rc["joiner_dim"]),
            context_size=int(rc["context"]),
            lstm_hidden=int(rc["decoder_dim"]),
            num_durations=5,
            n_langs=n_langs,
            chunk=int(rc.get("chunk", 32)),
            left_context=int(rc.get("left_context", 128)),
        )

    @classmethod
    def sona_zip_8m(cls, vocab_size: int = 5416, use_ctc: bool = True) -> "ZipformerV9aConfig":
        """Compact ~17.5M pruned Zipformer v9a student (~7.5 MiB at 3-bit 4D-RVQ)."""
        return cls(
            input_dim=80,
            embed_channels=(8, 32, 96),
            encoder_dim=(128, 160, 224, 256, 224, 160),
            num_encoder_layers=(1, 1, 2, 2, 2, 1),
            downsampling_factor=(1, 2, 4, 8, 4, 2),
            feedforward_dim=(320, 448, 640, 768, 640, 448),
            num_heads=(4, 4, 4, 4, 4, 4),
            query_head_dim=(24, 24, 24, 24, 24, 24),
            value_head_dim=(12, 12, 12, 12, 12, 12),
            pos_head_dim=(4, 4, 4, 4, 4, 4),
            cnn_module_kernel=(31, 31, 15, 15, 15, 31),
            pos_dim=48,
            output_downsampling_factor=2,
            vocab_size=vocab_size,
            decoder_dim=256,
            joiner_dim=256,
            context_size=2,
            lstm_hidden=256,
            num_durations=5,
            n_langs=1,
            chunk=32,
            left_context=128,
            use_ctc=use_ctc,
        )


# ---------------------------------------------------------------------------
# Frontend Subsampling (`encoder_embed`)
# ---------------------------------------------------------------------------

class ZipConvNeXt(nn.Module):
    def __init__(self, channels: int, hidden_ratio: int = 3, kernel_size: Tuple[int, int] = (7, 7)) -> None:
        super().__init__()
        pad = (kernel_size[0] // 2, kernel_size[1] // 2)
        hidden = channels * hidden_ratio
        self.depthwise_conv = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=pad, groups=channels)
        self.pointwise_conv1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.pointwise_conv2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        h = self.depthwise_conv(x)
        h = swoosh_l(self.pointwise_conv1(h))
        h = self.pointwise_conv2(h)
        return x + h


class _SwooshRMod(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return swoosh_r(x)


class ZipConv2dSubsampling(nn.Module):
    """Exact tensor-name parity (`conv.0`, `conv.4`, `conv.7`, `convnext`, `out`, `out_norm`)."""

    def __init__(self, in_channels: int = 80, out_channels: int = 192, embed_channels: Tuple[int, int, int] = (8, 32, 128)) -> None:
        super().__init__()
        c1, c2, c3 = embed_channels
        self.conv = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=(0, 1)),      # 0
            nn.Identity(),                                        # 1 (ScaleGrad)
            nn.Identity(),                                        # 2 (Balancer)
            _SwooshRMod(),                                        # 3
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=0),# 4
            nn.Identity(),                                        # 5 (Balancer)
            _SwooshRMod(),                                        # 6
            nn.Conv2d(c2, c3, kernel_size=3, stride=(1, 2)),      # 7
            nn.Identity(),                                        # 8 (Balancer)
            _SwooshRMod(),                                        # 9
        )
        self.convnext = ZipConvNeXt(c3, hidden_ratio=3, kernel_size=(7, 7))
        self.out_width = (((in_channels - 1) // 2) - 1) // 2
        self.out = nn.Linear(self.out_width * c3, out_channels)
        self.out_norm = BiasNorm(out_channels)

    def forward(self, x: Tensor, x_lens: Tensor) -> Tuple[Tensor, Tensor]:
        h = self.conv(x.unsqueeze(1))
        h = self.convnext(h)
        b, c, t, f = h.shape
        h = h.transpose(1, 2).reshape(b, t, c * f)
        h = self.out_norm(self.out(h))
        return h, (x_lens - 7) // 2


# ---------------------------------------------------------------------------
# Zipformer v9a Encoder Modules
# ---------------------------------------------------------------------------

class CompactRelPositionalEncoding(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self._cached_len = 0
        self._cached_pe: Optional[Tensor] = None

    def forward(self, t: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        if self._cached_pe is None or t > self._cached_len or self._cached_pe.device != device:
            x = torch.arange(-(t - 1), t, device=device, dtype=torch.float32).unsqueeze(1)
            freqs = 1 + torch.arange(self.embed_dim // 2, device=device, dtype=torch.float32)
            cl = self.embed_dim ** 0.5
            xc = cl * x.sign() * ((x.abs() + cl).log() - math.log(cl))
            ls = self.embed_dim / (2.0 * math.pi)
            xa = (xc / ls).atan()
            pe = torch.zeros(x.shape[0], self.embed_dim, device=device, dtype=torch.float32)
            pe[:, 0::2] = (xa * freqs).cos()
            pe[:, 1::2] = (xa * freqs).sin()
            pe[:, -1] = 1.0
            self._cached_pe = pe
            self._cached_len = t
        mid = self._cached_pe.shape[0] // 2
        return self._cached_pe[mid - (t - 1) : mid + t].unsqueeze(0).to(dtype)


class RelPosAttnWeights(nn.Module):
    def __init__(self, embed_dim: int, pos_dim: int, num_heads: int, query_head_dim: int, pos_head_dim: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.query_head_dim = query_head_dim
        self.pos_head_dim = pos_head_dim
        self.in_proj = nn.Linear(embed_dim, (2 * query_head_dim + pos_head_dim) * num_heads, bias=True)
        self.linear_pos = nn.Linear(pos_dim, num_heads * pos_head_dim, bias=False)

    def forward(
        self,
        x: Tensor,
        pos_emb: Tensor,
        attn_mask: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        t, b, _ = x.shape
        h = self.num_heads
        qd = self.query_head_dim
        pd = self.pos_head_dim
        qdim = h * qd

        qkp = self.in_proj(x)
        q = qkp[..., :qdim].reshape(t, b, h, qd).permute(2, 1, 0, 3)
        k = qkp[..., qdim : 2 * qdim].reshape(t, b, h, qd).permute(2, 1, 3, 0)
        p = qkp[..., 2 * qdim :].reshape(t, b, h, pd).permute(2, 1, 0, 3)

        scores = torch.matmul(q.float(), k.float())
        pos = self.linear_pos(pos_emb).reshape(1, 2 * t - 1, h, pd).permute(2, 0, 3, 1)
        pos_all = torch.matmul(p.float(), pos.float())
        pos_scores = pos_all.as_strided(
            (h, b, t, t),
            (pos_all.stride(0), pos_all.stride(1), pos_all.stride(2) - pos_all.stride(3), pos_all.stride(3)),
            storage_offset=pos_all.stride(3) * (t - 1),
        )
        scores = scores + pos_scores
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask, -1000.0)
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.unsqueeze(0).unsqueeze(2), -1000.0)
        return F.softmax(scores, dim=-1).to(x.dtype)


class ZipSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, value_head_dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(embed_dim, num_heads * value_head_dim, bias=True)
        self.out_proj = nn.Linear(num_heads * value_head_dim, embed_dim, bias=True)

    def forward(self, x: Tensor, attn_weights: Tensor) -> Tensor:
        t, b, _ = x.shape
        h = attn_weights.shape[0]
        v = self.in_proj(x).reshape(t, b, h, -1).permute(2, 1, 0, 3)
        out = torch.matmul(attn_weights, v).permute(2, 1, 0, 3).contiguous().reshape(t, b, -1)
        return self.out_proj(out)


class ZipNonlinAttention(nn.Module):
    def __init__(self, channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.in_proj = nn.Linear(channels, hidden_channels * 3, bias=True)
        self.out_proj = nn.Linear(hidden_channels, channels, bias=True)

    def forward(self, x: Tensor, head0_weights: Tensor) -> Tensor:
        t, b, _ = x.shape
        s, v, y = self.in_proj(x).chunk(3, dim=-1)
        v = (v * torch.tanh(s)).reshape(t, b, 1, self.hidden_channels).permute(2, 1, 0, 3)
        out = torch.matmul(head0_weights, v).permute(2, 1, 0, 3).contiguous().reshape(t, b, self.hidden_channels)
        return self.out_proj(out * y)


class ZipFeedforward(nn.Module):
    def __init__(self, embed_dim: int, ff_dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(embed_dim, ff_dim, bias=True)
        self.out_proj = nn.Linear(ff_dim, embed_dim, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_proj(swoosh_l(self.in_proj(x)))


class ChunkCausalDepthwiseConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        half_k = kernel_size // 2 + 1
        self.causal_conv = nn.Conv1d(channels, channels, kernel_size=half_k, groups=channels, padding=0, bias=True)
        self.chunkwise_conv = nn.Conv1d(channels, channels, kernel_size=kernel_size, groups=channels, padding=kernel_size // 2, bias=True)
        self.chunkwise_conv_scale = nn.Parameter(torch.zeros(2, channels, kernel_size))

    def _chunk_scale(self, chunk_size: int) -> Tensor:
        le, re = self.chunkwise_conv_scale[0], self.chunkwise_conv_scale[1]
        if chunk_size < self.kernel_size:
            le, re = le[:, :chunk_size], re[:, -chunk_size:]
        else:
            pad = torch.zeros(le.shape[0], chunk_size - self.kernel_size, device=le.device, dtype=le.dtype)
            le = torch.cat((le, pad), dim=-1)
            re = torch.cat((pad, re), dim=-1)
        return 1.0 + (le + re)

    def forward(self, x: Tensor, chunk_size: int = -1) -> Tensor:
        b, c, t = x.shape
        lp = self.kernel_size // 2
        cs = t if (chunk_size <= 0 or chunk_size > t) else chunk_size
        rp = (-t) % cs
        xp = F.pad(x, (lp, rp))
        xc = self.causal_conv(xp[..., : lp + t])
        xch = xp[..., lp:]
        n_chunks = xch.shape[2] // cs
        xch = xch.reshape(b, c, n_chunks, cs).permute(0, 2, 1, 3).reshape(b * n_chunks, c, cs)
        xch = self.chunkwise_conv(xch) * self._chunk_scale(cs)
        xch = xch.reshape(b, n_chunks, c, cs).permute(0, 2, 1, 3).reshape(b, c, n_chunks * cs)[..., :t]
        return xc + xch


class ZipConvModule(nn.Module):
    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(channels, 2 * channels, bias=True)
        self.depthwise_conv = ChunkCausalDepthwiseConv1d(channels, kernel_size)
        self.out_proj = nn.Linear(channels, channels, bias=True)

    def forward(self, x: Tensor, chunk_size: int = -1, key_padding_mask: Optional[Tensor] = None) -> Tensor:
        xp, gate = self.in_proj(x).chunk(2, dim=-1)
        xp = xp * torch.sigmoid(gate)
        xc = xp.permute(1, 2, 0)
        if key_padding_mask is not None:
            xc = xc.masked_fill(key_padding_mask.unsqueeze(1), 0.0)
        xc = self.depthwise_conv(xc, chunk_size=chunk_size).permute(2, 0, 1)
        return self.out_proj(swoosh_r(xc))


class ZipformerV9aLayer(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        pos_dim: int,
        num_heads: int,
        query_head_dim: int,
        pos_head_dim: int,
        value_head_dim: int,
        feedforward_dim: int,
        cnn_module_kernel: int,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.bypass = BypassModule(embed_dim)
        self.bypass_mid = BypassModule(embed_dim)
        self.bypass_scale = nn.Parameter(torch.full((embed_dim,), 0.5))
        self.self_attn_weights = RelPosAttnWeights(embed_dim, pos_dim, num_heads, query_head_dim, pos_head_dim)
        self.self_attn1 = ZipSelfAttention(embed_dim, num_heads, value_head_dim)
        self.self_attn2 = ZipSelfAttention(embed_dim, num_heads, value_head_dim)
        self.feed_forward1 = ZipFeedforward(embed_dim, (feedforward_dim * 3) // 4)
        self.feed_forward2 = ZipFeedforward(embed_dim, feedforward_dim)
        self.feed_forward3 = ZipFeedforward(embed_dim, (feedforward_dim * 5) // 4)
        self.nonlin_attention = ZipNonlinAttention(embed_dim, (3 * embed_dim) // 4)
        self.conv_module1 = ZipConvModule(embed_dim, cnn_module_kernel)
        self.conv_module2 = ZipConvModule(embed_dim, cnn_module_kernel)
        self.norm = BiasNorm(embed_dim)

    def forward(
        self,
        src: Tensor,
        pos_emb: Tensor,
        chunk_size: int = -1,
        attn_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        orig = src
        aw = self.self_attn_weights(src, pos_emb, attn_mask=attn_mask, key_padding_mask=src_key_padding_mask)
        src = src + self.feed_forward1(src)
        src = src + self.nonlin_attention(src, aw[0:1])
        src = src + self.self_attn1(src, aw)
        src = src + self.conv_module1(src, chunk_size=chunk_size, key_padding_mask=src_key_padding_mask)
        src = src + self.feed_forward2(src)
        src = self.bypass_mid(orig, src)
        src = src + self.self_attn2(src, aw)
        src = src + self.conv_module2(src, chunk_size=chunk_size, key_padding_mask=src_key_padding_mask)
        src = src + self.feed_forward3(src)
        src = self.norm(src)
        return self.bypass(orig, src)


class SimpleDownsample(nn.Module):
    def __init__(self, downsample: int) -> None:
        super().__init__()
        self.downsample = downsample
        self.bias = nn.Parameter(torch.zeros(downsample))

    def forward(self, src: Tensor) -> Tensor:
        t, b, c = src.shape
        ds = self.downsample
        td = (t + ds - 1) // ds
        pad = td * ds - t
        if pad > 0:
            src = torch.cat((src, src[-1:].expand(pad, b, c)), dim=0)
        w = self.bias.float().softmax(dim=0).to(src.dtype).view(1, ds, 1, 1)
        return (src.reshape(td, ds, b, c) * w).sum(dim=1)


class ZipformerV9aStack(nn.Module):
    def __init__(self, layer: ZipformerV9aLayer, num_layers: int, pos_dim: int) -> None:
        super().__init__()
        self.encoder_pos = CompactRelPositionalEncoding(pos_dim)
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])

    def forward(
        self,
        src: Tensor,
        chunk_size: int = -1,
        attn_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        pe = self.encoder_pos(src.shape[0], src.device, src.dtype)
        out = src
        for lyr in self.layers:
            out = lyr(out, pe, chunk_size=chunk_size, attn_mask=attn_mask, src_key_padding_mask=src_key_padding_mask)
        return out


class DownsampledZipformerV9aStack(nn.Module):
    def __init__(self, encoder: ZipformerV9aStack, dim: int, downsample: int) -> None:
        super().__init__()
        self.downsample_factor = downsample
        self.downsample = SimpleDownsample(downsample)
        self.encoder = encoder
        self.out_combiner = BypassModule(dim)

    def forward(
        self,
        src: Tensor,
        chunk_size: int = -1,
        attn_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        orig = src
        ds = self.downsample_factor
        h = self.downsample(src)
        am = None if attn_mask is None else attn_mask[::ds, ::ds]
        cs = -1 if chunk_size <= 0 else max(1, chunk_size // ds)
        h = self.encoder(h, chunk_size=cs, attn_mask=am, src_key_padding_mask=src_key_padding_mask)
        # SimpleUpsample (repeat each frame ds times, truncate to orig length)
        h = h.unsqueeze(1).expand(-1, ds, -1, -1).reshape(h.shape[0] * ds, h.shape[1], h.shape[2])[: orig.shape[0]]
        return self.out_combiner(orig, h)


class ZipformerV9aEncoder(nn.Module):
    def __init__(self, cfg: ZipformerV9aConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.downsampling_factor = cfg.downsampling_factor
        self.encoder_dim = cfg.encoder_dim
        self.output_downsampling_factor = cfg.output_downsampling_factor
        stacks: List[nn.Module] = []
        for s in range(len(cfg.encoder_dim)):
            lyr = ZipformerV9aLayer(
                embed_dim=cfg.encoder_dim[s],
                pos_dim=cfg.pos_dim,
                num_heads=cfg.num_heads[s],
                query_head_dim=cfg.query_head_dim[s],
                pos_head_dim=cfg.pos_head_dim[s],
                value_head_dim=cfg.value_head_dim[s],
                feedforward_dim=cfg.feedforward_dim[s],
                cnn_module_kernel=cfg.cnn_module_kernel[s],
            )
            st: nn.Module = ZipformerV9aStack(lyr, cfg.num_encoder_layers[s], cfg.pos_dim)
            if cfg.downsampling_factor[s] != 1:
                st = DownsampledZipformerV9aStack(st, cfg.encoder_dim[s], cfg.downsampling_factor[s])
            stacks.append(st)
        self.encoders = nn.ModuleList(stacks)
        self.downsample_output = SimpleDownsample(cfg.output_downsampling_factor)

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
        chunk_size: int = -1,
        left_context_frames: int = -1,
    ) -> Tuple[Tensor, Tensor]:
        left_chunks = -1 if (chunk_size <= 0 or left_context_frames < 0) else max(1, left_context_frames // chunk_size)
        attn_mask = self._build_chunk_mask(x.shape[0], chunk_size, left_chunks, x.device)
        outputs: List[Tensor] = []
        for s, mod in enumerate(self.encoders):
            ds = self.downsampling_factor[s]
            x = convert_num_channels(x, self.encoder_dim[s])
            pm = None if src_key_padding_mask is None else src_key_padding_mask[:, ::ds]
            x = mod(x, chunk_size=chunk_size, attn_mask=attn_mask, src_key_padding_mask=pm)
            outputs.append(x)

        pieces = [outputs[-1]]
        cur_dim = self.encoder_dim[-1]
        for s in range(len(self.encoder_dim) - 2, -1, -1):
            d = self.encoder_dim[s]
            if d > cur_dim:
                pieces.append(outputs[s][..., cur_dim:d])
                cur_dim = d
        full = torch.cat(pieces, dim=-1)
        out = self.downsample_output(full)
        return out, (x_lens + 1) // 2


# ---------------------------------------------------------------------------
# Zipformer v9a Decoder (Conv1d + Optional Gated LSTM) & TDT Joiner
# ---------------------------------------------------------------------------

class _LstmGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.g = nn.Parameter(torch.zeros(()))


class ZipformerDecoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        decoder_dim: int,
        blank_id: int = 0,
        context_size: int = 2,
        lstm_hidden: int = 512,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.decoder_dim = decoder_dim
        self.blank_id = blank_id
        self.context_size = context_size
        self.lstm_hidden = lstm_hidden
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.embedding = nn.Embedding(vocab_size, decoder_dim)
        if context_size > 1:
            self.conv = nn.Conv1d(decoder_dim, decoder_dim, kernel_size=context_size, padding=0, groups=decoder_dim // 4, bias=False)
        else:
            self.conv = nn.Identity()
        if lstm_hidden > 0:
            self.lstm = nn.LSTM(decoder_dim, lstm_hidden, batch_first=True)
            self.lstm_proj = nn.Linear(lstm_hidden, decoder_dim, bias=False)
            self.lstm_gate_m = _LstmGate()

    @property
    def lstm_gate(self) -> Tensor:
        return self.lstm_gate_m.g

    def forward(self, y: Tensor, need_pad: bool = True) -> Tensor:
        """y: (B, U) int64 with y[:, 0] == 0 (blank) -> (B, U, D). Exact parity with decoder.py."""
        y = y.to(torch.int64)
        emb_raw = self.embedding(y.clamp(min=0))
        emb = emb_raw * (y >= 0).unsqueeze(-1)
        if self.context_size > 1:
            x = emb.permute(0, 2, 1)
            if need_pad:
                x = F.pad(x, (self.context_size - 1, 0))
            out = F.relu(self.conv(x)).permute(0, 2, 1)
        else:
            out = emb
        if self.lstm_hidden > 0:
            # Use fused cuDNN LSTM on CUDA (400x fewer kernel launches); keep manual loop on CPU/MPS
            # to avoid macOS mkldnn primitive errors.
            with torch.amp.autocast(device_type=out.device.type, enabled=False):
                if out.device.type == "cuda":
                    h_seq, _ = self.lstm(emb_raw.float())
                else:
                    h_seq = self._run_lstm_seq(emb_raw.float())
                out = out + (self.lstm_gate.float() * self.lstm_proj(h_seq)).to(out.dtype)
        return self.dropout(out)

    def _run_lstm_seq(self, x: Tensor) -> Tensor:
        b, u, _ = x.shape
        hs = self.lstm_hidden
        w_ih = self.lstm.weight_ih_l0.float()
        w_hh = self.lstm.weight_hh_l0.float()
        b_ih = self.lstm.bias_ih_l0.float()
        b_hh = self.lstm.bias_hh_l0.float()
        # Pre-compute input gates for entire sequence in one GEMM: (B, U, 4*H)
        ih_all = F.linear(x, w_ih, b_ih)
        h = torch.zeros((b, hs), dtype=torch.float32, device=x.device)
        c = torch.zeros((b, hs), dtype=torch.float32, device=x.device)
        hs_list: List[Tensor] = []
        for t in range(u):
            gates = ih_all[:, t, :] + F.linear(h, w_hh, b_hh)
            i_g, f_g, g_g, o_g = gates.chunk(4, dim=-1)
            c = torch.sigmoid(f_g) * c + torch.sigmoid(i_g) * torch.tanh(g_g)
            h = torch.sigmoid(o_g) * torch.tanh(c)
            hs_list.append(h)
        return torch.stack(hs_list, dim=1)

    def step_lstm(self, tok_id: Tensor, h: Tensor, c: Tensor) -> Tuple[Tensor, Tensor]:
        x = self.embedding(tok_id.clamp(min=0)).float()
        gates = F.linear(x, self.lstm.weight_ih_l0.float(), self.lstm.bias_ih_l0.float()) + F.linear(
            h.float(), self.lstm.weight_hh_l0.float(), self.lstm.bias_hh_l0.float()
        )
        i_g, f_g, g_g, o_g = gates.chunk(4, dim=-1)
        nc = torch.sigmoid(f_g) * c.float() + torch.sigmoid(i_g) * torch.tanh(g_g)
        nh = torch.sigmoid(o_g) * torch.tanh(nc)
        return nh, nc


class ZipformerJoiner(nn.Module):
    def __init__(self, encoder_dim: int, decoder_dim: int, joiner_dim: int, vocab_size: int, num_durations: int = 5) -> None:
        super().__init__()
        self.encoder_proj = nn.Linear(encoder_dim, joiner_dim, bias=True)
        self.decoder_proj = nn.Linear(decoder_dim, joiner_dim, bias=True)
        self.output_linear = nn.Linear(joiner_dim, vocab_size, bias=True)
        self.num_durations = num_durations
        if num_durations > 0:
            self.duration_linear = nn.Linear(joiner_dim, num_durations, bias=True)

    def forward_tdt(self, enc_out: Tensor, dec_out: Tensor, project_input: bool = True) -> Tuple[Tensor, Tensor]:
        with torch.amp.autocast(device_type=enc_out.device.type, enabled=False):
            eo, do = enc_out.float(), dec_out.float()
            h = (self.encoder_proj(eo) + self.decoder_proj(do)) if project_input else (eo + do)
            h = torch.tanh(h)
            return self.output_linear(h), self.duration_linear(h)


class ZipformerV9aModel(nn.Module):
    def __init__(self, cfg: ZipformerV9aConfig, decoder_dropout: float = 0.0) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder_embed = ZipConv2dSubsampling(cfg.input_dim, cfg.d0, cfg.embed_channels)
        self.lang_embed = nn.Embedding(cfg.n_langs, cfg.d0)
        self.lang_dec = nn.Embedding(cfg.n_langs, cfg.decoder_dim)
        nn.init.zeros_(self.lang_embed.weight)
        nn.init.zeros_(self.lang_dec.weight)
        self.encoder = ZipformerV9aEncoder(cfg)
        self.decoder = ZipformerDecoder(
            vocab_size=cfg.vocab_size,
            decoder_dim=cfg.decoder_dim,
            blank_id=0,
            context_size=cfg.context_size,
            lstm_hidden=cfg.lstm_hidden,
            dropout=decoder_dropout,
        )
        self.joiner = ZipformerJoiner(cfg.enc_out_dim, cfg.decoder_dim, cfg.joiner_dim, cfg.vocab_size, cfg.num_durations)
        self.ctc_head = nn.Linear(cfg.enc_out_dim, cfg.vocab_size) if cfg.use_ctc else None

    def count_shipped_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("ctc_head."))

    def forward_encoder(
        self,
        feats: Tensor,
        feat_lens: Tensor,
        lang_ids: Optional[Tensor] = None,
        chunk_size: int = -1,
        left_context_frames: int = -1,
    ) -> Tuple[Tensor, Tensor]:
        x, xl = self.encoder_embed(feats, feat_lens)
        if lang_ids is None:
            lang_ids = torch.zeros(feats.shape[0], dtype=torch.long, device=feats.device)
        x = x + self.lang_embed(lang_ids).unsqueeze(1).to(x.dtype)
        pad_mask = (
            torch.arange(x.shape[1], device=x.device).unsqueeze(0) >= xl.unsqueeze(1)
            if x.shape[0] > 1
            else None
        )
        eo, el = self.encoder(
            x.permute(1, 0, 2),
            xl,
            src_key_padding_mask=pad_mask,
            chunk_size=chunk_size,
            left_context_frames=left_context_frames,
        )
        return eo.permute(1, 0, 2).contiguous(), el

    def forward_decoder(self, y_in: Tensor, lang_ids: Optional[Tensor] = None) -> Tensor:
        dec_out = self.decoder(y_in, need_pad=True)
        if lang_ids is None:
            lang_ids = torch.zeros(y_in.shape[0], dtype=torch.long, device=y_in.device)
        return dec_out + self.lang_dec(lang_ids).unsqueeze(1).to(dec_out.dtype)

    @torch.no_grad()
    def greedy_decode_tdt(self, enc_out: Tensor, enc_lens: Tensor, lang_id: int = 0, max_sym: int = 5) -> List[List[int]]:
        durs = self.cfg.tdt_durations
        ctx_sz = self.cfg.context_size
        ep = self.joiner.encoder_proj(enc_out.float())
        ld = self.lang_dec.weight[lang_id].float()
        results: List[List[int]] = []
        for b in range(enc_out.shape[0]):
            t_len = int(enc_lens[b].item())
            hist = [-1] * (ctx_sz - 1) + [0]
            if self.decoder.lstm_hidden > 0:
                lh = torch.zeros((1, self.decoder.lstm_hidden), device=enc_out.device)
                lc = torch.zeros((1, self.decoder.lstm_hidden), device=enc_out.device)
                lh, lc = self.decoder.step_lstm(torch.tensor([0], device=enc_out.device), lh, lc)
            else:
                lh = lc = None

            def _dp() -> Tensor:
                ctx = torch.tensor([hist[-ctx_sz:]], dtype=torch.long, device=enc_out.device)
                emb = self.decoder.embedding(ctx.clamp(min=0)).float() * (ctx >= 0).unsqueeze(-1)
                if ctx_sz > 1:
                    c_out = F.relu(self.decoder.conv(emb.permute(0, 2, 1))).permute(0, 2, 1)[:, 0, :]
                else:
                    c_out = emb[:, 0, :]
                if lh is not None:
                    c_out = c_out + self.decoder.lstm_gate.float() * self.decoder.lstm_proj(lh)
                return self.joiner.decoder_proj(c_out + ld)

            dp = _dp()
            toks: List[int] = []
            t, run = 0, 0
            while t < t_len:
                h = torch.tanh(ep[b, t : t + 1] + dp)
                tl = self.joiner.output_linear(h)[0]
                dl = self.joiner.duration_linear(h)[0]
                tid = int(tl.argmax().item())
                if tid == 0:
                    t += durs[int(dl[1:].argmax().item()) + 1]
                    run = 0
                else:
                    step = durs[int(dl.argmax().item())]
                    toks.append(tid)
                    hist.append(tid)
                    if lh is not None and lc is not None:
                        lh, lc = self.decoder.step_lstm(torch.tensor([tid], device=enc_out.device), lh, lc)
                    dp = _dp()
                    if step > 0:
                        t += step
                        run = 0
                    else:
                        run += 1
                        if run >= max_sym:
                            t += 1
                            run = 0
            results.append(toks)
        return results


# ---------------------------------------------------------------------------
# Structured Importance Pruning Warm-Start (67.2M Official Teacher -> ~17.5M Student)
# ---------------------------------------------------------------------------

def _top_idx(vec: Tensor, k: int) -> Tensor:
    """Return sorted top-k channel indices (sorted preserves grouped conv / head alignment)."""
    if k >= vec.numel():
        return torch.arange(vec.numel(), dtype=torch.long)
    idx = torch.topk(vec.float(), k, largest=True).indices
    return torch.sort(idx).values


def _slice_nd(t: Tensor, dim_indices: Sequence[Optional[Tensor]]) -> Tensor:
    out = t
    for axis, idx in enumerate(dim_indices):
        if idx is not None:
            out = out.index_select(axis, idx.to(out.device))
    return out.contiguous()


@torch.no_grad()
def prune_zipformer_from_teacher(
    teacher_sd: Dict[str, Tensor],
    teacher_cfg: ZipformerV9aConfig,
    student: ZipformerV9aModel,
    keep_vocab_ids: Sequence[int],
) -> None:
    """Warm-start a compact `ZipformerV9aModel` by structured L2-importance channel & layer pruning
    from the full-precision Official 67.2M `TinyASR zh` Teacher.
    """
    scfg = student.cfg
    keep_v = torch.tensor(list(keep_vocab_ids), dtype=torch.long)

    # 1. Pick top encoder channels per stack (by output BiasNorm & FFN L2 energy)
    stack_ch: List[Tensor] = []
    for s in range(len(scfg.encoder_dim)):
        t_d = teacher_cfg.encoder_dim[s]
        s_d = scfg.encoder_dim[s]
        pref = f"encoder.encoders.{s}.encoder" if teacher_cfg.downsampling_factor[s] > 1 else f"encoder.encoders.{s}"
        w_ref = teacher_sd[f"{pref}.layers.0.feed_forward2.in_proj.weight"]  # (ff, t_d)
        imp = w_ref.float().norm(dim=0)
        stack_ch.append(_top_idx(imp, s_d))

    # Encoder output channel mapping (from _get_full_dim_output) -> pick top max(scfg.encoder_dim)
    max_td = teacher_cfg.enc_out_dim
    max_sd = scfg.enc_out_dim
    enc_out_imp = teacher_sd["joiner.encoder_proj.weight"].float().norm(dim=0)
    enc_out_idx = _top_idx(enc_out_imp, max_sd)

    # Decoder & joiner dims (keep grouped by 4 for decoder.conv groups=D//4!)
    t_dd = teacher_cfg.decoder_dim
    s_dd = scfg.decoder_dim
    dec_g_imp = teacher_sd["decoder.embedding.weight"].float()[keep_v].norm(dim=0).reshape(t_dd // 4, 4).norm(dim=1)
    top_dg = _top_idx(dec_g_imp, s_dd // 4)
    dec_idx = (top_dg.unsqueeze(1) * 4 + torch.arange(4)).reshape(-1)
    join_idx = _top_idx(teacher_sd["joiner.output_linear.weight"].float()[keep_v].norm(dim=0), scfg.joiner_dim)

    new_sd: Dict[str, Tensor] = {}

    # 2. Frontend Conv2dSubsampling
    c1_idx = _top_idx(teacher_sd["encoder_embed.conv.0.weight"].float().flatten(1).norm(dim=1), scfg.embed_channels[0])
    c2_idx = _top_idx(teacher_sd["encoder_embed.conv.4.weight"].float().flatten(1).norm(dim=1), scfg.embed_channels[1])
    c3_idx = _top_idx(teacher_sd["encoder_embed.conv.7.weight"].float().flatten(1).norm(dim=1), scfg.embed_channels[2])
    pw_idx = _top_idx(teacher_sd["encoder_embed.convnext.pointwise_conv1.weight"].float().flatten(1).norm(dim=1), scfg.embed_channels[2] * 3)
    d0_idx = stack_ch[0]

    new_sd["encoder_embed.conv.0.weight"] = _slice_nd(teacher_sd["encoder_embed.conv.0.weight"], [c1_idx])
    new_sd["encoder_embed.conv.0.bias"] = _slice_nd(teacher_sd["encoder_embed.conv.0.bias"], [c1_idx])
    new_sd["encoder_embed.conv.4.weight"] = _slice_nd(teacher_sd["encoder_embed.conv.4.weight"], [c2_idx, c1_idx])
    new_sd["encoder_embed.conv.4.bias"] = _slice_nd(teacher_sd["encoder_embed.conv.4.bias"], [c2_idx])
    new_sd["encoder_embed.conv.7.weight"] = _slice_nd(teacher_sd["encoder_embed.conv.7.weight"], [c3_idx, c2_idx])
    new_sd["encoder_embed.conv.7.bias"] = _slice_nd(teacher_sd["encoder_embed.conv.7.bias"], [c3_idx])
    new_sd["encoder_embed.convnext.depthwise_conv.weight"] = _slice_nd(teacher_sd["encoder_embed.convnext.depthwise_conv.weight"], [c3_idx])
    new_sd["encoder_embed.convnext.depthwise_conv.bias"] = _slice_nd(teacher_sd["encoder_embed.convnext.depthwise_conv.bias"], [c3_idx])
    new_sd["encoder_embed.convnext.pointwise_conv1.weight"] = _slice_nd(teacher_sd["encoder_embed.convnext.pointwise_conv1.weight"], [pw_idx, c3_idx])
    new_sd["encoder_embed.convnext.pointwise_conv1.bias"] = _slice_nd(teacher_sd["encoder_embed.convnext.pointwise_conv1.bias"], [pw_idx])
    new_sd["encoder_embed.convnext.pointwise_conv2.weight"] = _slice_nd(teacher_sd["encoder_embed.convnext.pointwise_conv2.weight"], [c3_idx, pw_idx])
    new_sd["encoder_embed.convnext.pointwise_conv2.bias"] = _slice_nd(teacher_sd["encoder_embed.convnext.pointwise_conv2.bias"], [c3_idx])
    fw = 19
    cf_idx = (c3_idx.unsqueeze(1) * fw + torch.arange(fw)).reshape(-1)
    new_sd["encoder_embed.out.weight"] = _slice_nd(teacher_sd["encoder_embed.out.weight"], [d0_idx, cf_idx])
    new_sd["encoder_embed.out.bias"] = _slice_nd(teacher_sd["encoder_embed.out.bias"], [d0_idx])
    new_sd["encoder_embed.out_norm.bias"] = _slice_nd(teacher_sd["encoder_embed.out_norm.bias"], [d0_idx])
    new_sd["encoder_embed.out_norm.log_scale"] = teacher_sd["encoder_embed.out_norm.log_scale"].clone()

    # 3. Language embeddings (lang 0 = zh-Hans)
    new_sd["lang_embed.weight"] = _slice_nd(teacher_sd["lang_embed.weight"][: scfg.n_langs], [None, d0_idx])
    new_sd["lang_dec.weight"] = _slice_nd(teacher_sd["lang_dec.weight"][: scfg.n_langs], [None, dec_idx])

    # 4. Encoder stacks (evenly select teacher layers + slice channels/heads/FFNs)
    new_sd["encoder.downsample_output.bias"] = teacher_sd["encoder.downsample_output.bias"].clone()
    for s in range(len(scfg.encoder_dim)):
        ch = stack_ch[s]
        ds = scfg.downsampling_factor[s]
        base = f"encoder.encoders.{s}"
        if ds > 1:
            new_sd[f"{base}.downsample.bias"] = teacher_sd[f"{base}.downsample.bias"].clone()
            new_sd[f"{base}.out_combiner.bypass_scale"] = _slice_nd(teacher_sd[f"{base}.out_combiner.bypass_scale"], [ch])
            lroot = f"{base}.encoder"
        else:
            lroot = base

        t_nl = teacher_cfg.num_encoder_layers[s]
        s_nl = scfg.num_encoder_layers[s]
        # Keep first & last layers evenly spaced
        src_layers = [round(i * (t_nl - 1) / max(1, s_nl - 1)) for i in range(s_nl)] if s_nl > 1 else [0]
        t_h, s_h = teacher_cfg.num_heads[s], scfg.num_heads[s]
        t_qd, s_qd = teacher_cfg.query_head_dim[s], scfg.query_head_dim[s]
        t_pd, s_pd = teacher_cfg.pos_head_dim[s], scfg.pos_head_dim[s]
        t_vd, s_vd = teacher_cfg.value_head_dim[s], scfg.value_head_dim[s]
        s_nhc = (3 * scfg.encoder_dim[s]) // 4
        t_nhc = (3 * teacher_cfg.encoder_dim[s]) // 4

        for sl, tl in enumerate(src_layers):
            tp = f"{lroot}.layers.{tl}"
            sp = f"{lroot}.layers.{sl}"
            new_sd[f"{sp}.bypass.bypass_scale"] = _slice_nd(teacher_sd[f"{tp}.bypass.bypass_scale"], [ch])
            new_sd[f"{sp}.bypass_mid.bypass_scale"] = _slice_nd(teacher_sd[f"{tp}.bypass_mid.bypass_scale"], [ch])
            new_sd[f"{sp}.bypass_scale"] = _slice_nd(teacher_sd[f"{tp}.bypass_scale"], [ch])
            new_sd[f"{sp}.norm.bias"] = _slice_nd(teacher_sd[f"{tp}.norm.bias"], [ch])
            new_sd[f"{sp}.norm.log_scale"] = teacher_sd[f"{tp}.norm.log_scale"].clone()

            # Attention weights: select top s_h heads & top s_qd dims per head
            h_idx = torch.arange(s_h, dtype=torch.long)
            q_sub = torch.cat([torch.arange(h * t_qd, h * t_qd + s_qd) for h in h_idx])
            k_sub = q_sub + t_h * t_qd
            p_sub = torch.cat([torch.arange(2 * t_h * t_qd + h * t_pd, 2 * t_h * t_qd + h * t_pd + s_pd) for h in h_idx])
            qkp_idx = torch.cat([q_sub, k_sub, p_sub])
            lp_idx = torch.cat([torch.arange(h * t_pd, h * t_pd + s_pd) for h in h_idx])
            new_sd[f"{sp}.self_attn_weights.in_proj.weight"] = _slice_nd(teacher_sd[f"{tp}.self_attn_weights.in_proj.weight"], [qkp_idx, ch])
            new_sd[f"{sp}.self_attn_weights.in_proj.bias"] = _slice_nd(teacher_sd[f"{tp}.self_attn_weights.in_proj.bias"], [qkp_idx])
            new_sd[f"{sp}.self_attn_weights.linear_pos.weight"] = _slice_nd(teacher_sd[f"{tp}.self_attn_weights.linear_pos.weight"], [lp_idx, None])

            v_idx = torch.cat([torch.arange(h * t_vd, h * t_vd + s_vd) for h in h_idx])
            for an in ("self_attn1", "self_attn2"):
                new_sd[f"{sp}.{an}.in_proj.weight"] = _slice_nd(teacher_sd[f"{tp}.{an}.in_proj.weight"], [v_idx, ch])
                new_sd[f"{sp}.{an}.in_proj.bias"] = _slice_nd(teacher_sd[f"{tp}.{an}.in_proj.bias"], [v_idx])
                new_sd[f"{sp}.{an}.out_proj.weight"] = _slice_nd(teacher_sd[f"{tp}.{an}.out_proj.weight"], [ch, v_idx])
                new_sd[f"{sp}.{an}.out_proj.bias"] = _slice_nd(teacher_sd[f"{tp}.{an}.out_proj.bias"], [ch])

            # NonlinAttention (3 * hidden)
            na_w = teacher_sd[f"{tp}.nonlin_attention.out_proj.weight"].float()
            na_h = _top_idx(na_w.norm(dim=0), s_nhc)
            na_in_idx = torch.cat([na_h, na_h + t_nhc, na_h + 2 * t_nhc])
            new_sd[f"{sp}.nonlin_attention.in_proj.weight"] = _slice_nd(teacher_sd[f"{tp}.nonlin_attention.in_proj.weight"], [na_in_idx, ch])
            new_sd[f"{sp}.nonlin_attention.in_proj.bias"] = _slice_nd(teacher_sd[f"{tp}.nonlin_attention.in_proj.bias"], [na_in_idx])
            new_sd[f"{sp}.nonlin_attention.out_proj.weight"] = _slice_nd(teacher_sd[f"{tp}.nonlin_attention.out_proj.weight"], [ch, na_h])
            new_sd[f"{sp}.nonlin_attention.out_proj.bias"] = _slice_nd(teacher_sd[f"{tp}.nonlin_attention.out_proj.bias"], [ch])

            # FFNs 1/2/3
            ff_dims = [(scfg.feedforward_dim[s] * 3) // 4, scfg.feedforward_dim[s], (scfg.feedforward_dim[s] * 5) // 4]
            for fn, sff in zip(("feed_forward1", "feed_forward2", "feed_forward3"), ff_dims):
                ff_imp = teacher_sd[f"{tp}.{fn}.out_proj.weight"].float().norm(dim=0)
                f_idx = _top_idx(ff_imp, sff)
                new_sd[f"{sp}.{fn}.in_proj.weight"] = _slice_nd(teacher_sd[f"{tp}.{fn}.in_proj.weight"], [f_idx, ch])
                new_sd[f"{sp}.{fn}.in_proj.bias"] = _slice_nd(teacher_sd[f"{tp}.{fn}.in_proj.bias"], [f_idx])
                new_sd[f"{sp}.{fn}.out_proj.weight"] = _slice_nd(teacher_sd[f"{tp}.{fn}.out_proj.weight"], [ch, f_idx])
                new_sd[f"{sp}.{fn}.out_proj.bias"] = _slice_nd(teacher_sd[f"{tp}.{fn}.out_proj.bias"], [ch])

            # Conv modules 1/2
            c2_in_idx = torch.cat([ch, ch + teacher_cfg.encoder_dim[s]])
            for cn in ("conv_module1", "conv_module2"):
                new_sd[f"{sp}.{cn}.in_proj.weight"] = _slice_nd(teacher_sd[f"{tp}.{cn}.in_proj.weight"], [c2_in_idx, ch])
                new_sd[f"{sp}.{cn}.in_proj.bias"] = _slice_nd(teacher_sd[f"{tp}.{cn}.in_proj.bias"], [c2_in_idx])
                new_sd[f"{sp}.{cn}.depthwise_conv.causal_conv.weight"] = _slice_nd(teacher_sd[f"{tp}.{cn}.depthwise_conv.causal_conv.weight"], [ch])
                new_sd[f"{sp}.{cn}.depthwise_conv.causal_conv.bias"] = _slice_nd(teacher_sd[f"{tp}.{cn}.depthwise_conv.causal_conv.bias"], [ch])
                new_sd[f"{sp}.{cn}.depthwise_conv.chunkwise_conv.weight"] = _slice_nd(teacher_sd[f"{tp}.{cn}.depthwise_conv.chunkwise_conv.weight"], [ch])
                new_sd[f"{sp}.{cn}.depthwise_conv.chunkwise_conv.bias"] = _slice_nd(teacher_sd[f"{tp}.{cn}.depthwise_conv.chunkwise_conv.bias"], [ch])
                new_sd[f"{sp}.{cn}.depthwise_conv.chunkwise_conv_scale"] = _slice_nd(teacher_sd[f"{tp}.{cn}.depthwise_conv.chunkwise_conv_scale"], [None, ch])
                new_sd[f"{sp}.{cn}.out_proj.weight"] = _slice_nd(teacher_sd[f"{tp}.{cn}.out_proj.weight"], [ch, ch])
                new_sd[f"{sp}.{cn}.out_proj.bias"] = _slice_nd(teacher_sd[f"{tp}.{cn}.out_proj.bias"], [ch])

    # 5. Decoder & Joiner (exact vocab slice + grouped channel slice)
    new_sd["decoder.embedding.weight"] = _slice_nd(teacher_sd["decoder.embedding.weight"], [keep_v, dec_idx])
    new_sd["decoder.conv.weight"] = _slice_nd(teacher_sd["decoder.conv.weight"], [dec_idx])
    if scfg.lstm_hidden > 0:
        t_lh = teacher_cfg.lstm_hidden
        s_lh = scfg.lstm_hidden
        lh_idx = _top_idx(teacher_sd["decoder.lstm_proj.weight"].float().norm(dim=0), s_lh)
        g4_idx = torch.cat([lh_idx + k * t_lh for k in range(4)])
        new_sd["decoder.lstm.weight_ih_l0"] = _slice_nd(teacher_sd["decoder.lstm.weight_ih_l0"], [g4_idx, dec_idx])
        new_sd["decoder.lstm.weight_hh_l0"] = _slice_nd(teacher_sd["decoder.lstm.weight_hh_l0"], [g4_idx, lh_idx])
        new_sd["decoder.lstm.bias_ih_l0"] = _slice_nd(teacher_sd["decoder.lstm.bias_ih_l0"], [g4_idx])
        new_sd["decoder.lstm.bias_hh_l0"] = _slice_nd(teacher_sd["decoder.lstm.bias_hh_l0"], [g4_idx])
        new_sd["decoder.lstm_proj.weight"] = _slice_nd(teacher_sd["decoder.lstm_proj.weight"], [dec_idx, lh_idx])
        new_sd["decoder.lstm_gate_m.g"] = teacher_sd["decoder.lstm_gate_m.g"].clone()

    new_sd["joiner.encoder_proj.weight"] = _slice_nd(teacher_sd["joiner.encoder_proj.weight"], [join_idx, enc_out_idx])
    new_sd["joiner.encoder_proj.bias"] = _slice_nd(teacher_sd["joiner.encoder_proj.bias"], [join_idx])
    new_sd["joiner.decoder_proj.weight"] = _slice_nd(teacher_sd["joiner.decoder_proj.weight"], [join_idx, dec_idx])
    new_sd["joiner.decoder_proj.bias"] = _slice_nd(teacher_sd["joiner.decoder_proj.bias"], [join_idx])
    new_sd["joiner.output_linear.weight"] = _slice_nd(teacher_sd["joiner.output_linear.weight"], [keep_v, join_idx])
    new_sd["joiner.output_linear.bias"] = _slice_nd(teacher_sd["joiner.output_linear.bias"], [keep_v])
    new_sd["joiner.duration_linear.weight"] = _slice_nd(teacher_sd["joiner.duration_linear.weight"], [None, join_idx])
    new_sd["joiner.duration_linear.bias"] = teacher_sd["joiner.duration_linear.bias"].clone()

    missing, unexpected = student.load_state_dict(new_sd, strict=False)
    allowed_missing = {"ctc_head.weight", "ctc_head.bias"}
    assert not unexpected, f"Unexpected keys in pruned warm-start: {unexpected}"
    assert all(k in allowed_missing for k in missing), f"Missing keys in pruned warm-start: {missing}"


# ---------------------------------------------------------------------------
# QAT & TZF8 Export for Zipformer v9a
# ---------------------------------------------------------------------------

def attach_zipformer_qat(model: ZipformerV9aModel, scheme: str = "rvq3b") -> int:
    """Attach 3-bit 4D-RVQ (`rvq3b`), 2-bit 4D-VQ (`vq2b`), or INT4g64 STE QAT to big 2D weights."""
    attached = 0
    for name, mod in model.named_modules():
        if name.startswith("ctc_head") or name.startswith("lang_"):
            continue
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            w = mod.weight
            if w.ndim == 2 and min(w.shape) >= 32 and w.numel() >= 16384:
                if scheme == "rvq3b":
                    P.register_parametrization(mod, "weight", VQ4DParam(w.detach(), k1=256, k2=16))
                elif scheme == "vq2b":
                    P.register_parametrization(mod, "weight", VQ4DParam(w.detach(), k1=256, k2=0))
                else:
                    P.register_parametrization(mod, "weight", FakeQuantParam(bits=4, group=64))
                attached += 1
    return attached


def export_zipformer_clean_sd(model: ZipformerV9aModel) -> Tuple[Dict[str, Tensor], Dict[str, Tuple[Tensor, Optional[Tensor]]]]:
    """Extract clean unwrapped float state dict (no `.parametrizations.`, no `ctc_head.`) + VQ codebooks."""
    codebooks: Dict[str, Tuple[Tensor, Optional[Tensor]]] = {}
    for m_name, mod in model.named_modules():
        if m_name.startswith("ctc_head"):
            continue
        if P.is_parametrized(mod, "weight"):
            for param_mod in mod.parametrizations["weight"]:
                if isinstance(param_mod, VQ4DParam):
                    t_key = f"{m_name}.weight"
                    codebooks[t_key] = (
                        param_mod.c1.detach().cpu().half(),
                        param_mod.c2.detach().cpu().half() if param_mod.c2 is not None else None,
                    )
    sd: Dict[str, Tensor] = {}
    for name, mod in model.named_modules():
        if name.startswith("ctc_head"):
            continue
        for p_name, p in mod.named_parameters(recurse=False):
            full = f"{name}.{p_name}" if name else p_name
            if ".parametrizations." in full:
                continue
            if p_name == "weight" and P.is_parametrized(mod, "weight"):
                sd[full] = mod.parametrizations.weight.original.detach().cpu().float().contiguous()
            else:
                sd[full] = p.detach().cpu().float().contiguous()
        if P.is_parametrized(mod, "weight"):
            full = f"{name}.weight" if name else "weight"
            sd[full] = mod.parametrizations.weight.original.detach().cpu().float().contiguous()
    return sd, codebooks


def export_zipformer_to_tzf8(
    state_dict: Dict[str, Tensor],
    cfg: ZipformerV9aConfig,
    pieces: Sequence[str],
    out_path: Path,
    scheme: str = "rvq3b",
    vq_codebooks: Optional[Dict[str, Tuple[Tensor, Optional[Tensor]]]] = None,
    write_gzip: bool = True,
) -> Dict[str, Any]:
    """Serialize a ZipformerV9aModel into TZF8 directly runnable by `sona-asr-core` WASM SIMD128."""
    from prune_tinyasr_zh import encode_int_quant, encode_vq4

    n_stacks = len(cfg.encoder_dim)
    icfg: Dict[str, int] = {
        "shared": 0,
        "lang_size": 0,
        "n_langs": cfg.n_langs,
        "vocab": cfg.vocab_size,
        "pos_dim": cfg.pos_dim,
        "decoder_dim": cfg.decoder_dim,
        "joiner_dim": cfg.joiner_dim,
        "context": cfg.context_size,
        "blank": 0,
        "left_context": cfg.left_context,
        "chunk": cfg.chunk,
        "n_stacks": n_stacks,
    }
    for k, tup in [
        ("num_encoder_layers", cfg.num_encoder_layers),
        ("downsampling_factor", cfg.downsampling_factor),
        ("feedforward_dim", cfg.feedforward_dim),
        ("num_heads", cfg.num_heads),
        ("encoder_dim", cfg.encoder_dim),
        ("query_head_dim", cfg.query_head_dim),
        ("value_head_dim", cfg.value_head_dim),
        ("pos_head_dim", cfg.pos_head_dim),
        ("cnn_module_kernel", cfg.cnn_module_kernel),
    ]:
        for i, val in enumerate(tup):
            icfg[f"{k}.{i}"] = int(val)

    text_cfg = {
        "arch": "zipformer",
        "lang.0": "zh-Hans",
        "lang.0.full_stop": "。",
        "lang.0.quotes": "“”",
        "lang.0.units": "char",
        "lang.0.ends": "。？！",
        "lang.0.trim": "，、；：",
    }

    tensors = {k: v.detach().cpu().float().contiguous() for k, v in state_dict.items() if not k.startswith("ctc_head.")}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(b"TZF8")
        fh.write(struct.pack("<I", len(icfg)))
        for k, v in icfg.items():
            kb = k.encode("utf-8")
            fh.write(struct.pack("<H", len(kb)) + kb + struct.pack("<i", v))
        fh.write(struct.pack("<I", len(text_cfg)))
        for k, v in text_cfg.items():
            kb, vb = k.encode("utf-8"), v.encode("utf-8")
            fh.write(struct.pack("<H", len(kb)) + kb + struct.pack("<H", len(vb)) + vb)

        fh.write(struct.pack("<I", len(tensors)))
        for k, t in tensors.items():
            kb = k.encode("utf-8")
            n = t.numel()
            is_big_2d = t.ndim == 2 and min(t.shape) >= 32 and n >= 16384 and not k.startswith("lang_")
            is_conv_2d = t.ndim >= 2 and not is_big_2d and n >= 2048 and not k.startswith("lang_") and not k.endswith("chunkwise_conv_scale")
            if is_big_2d and scheme in ("rvq3b", "vq2b"):
                k2 = 16 if scheme == "rvq3b" else 0
                c1, c2, idx1, idx2, scales, grp = encode_vq4(t, k1=256, k2=k2, group=0)
                fh.write(struct.pack("<H", len(kb)) + kb + struct.pack("<BB", 2, t.ndim))
                fh.write(struct.pack(f"<{t.ndim}I", *t.shape))
                fh.write(struct.pack("<HHIB", c1.shape[0], c2.shape[0], grp, 1))
                fh.write(b"\0" * (-fh.tell() % 4))
                fh.write(c1.tobytes())
                fh.write(b"\0" * (-fh.tell() % 4))
                if k2 > 0:
                    fh.write(c2.tobytes())
                    fh.write(b"\0" * (-fh.tell() % 4))
                fh.write(idx1.tobytes())
                fh.write(b"\0" * (-fh.tell() % 4))
                if k2 > 0:
                    fh.write(idx2.tobytes())
                    fh.write(b"\0" * (-fh.tell() % 4))
                fh.write(scales.tobytes())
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
            else:
                fh.write(struct.pack("<H", len(kb)) + kb + struct.pack("<BB", 0, t.ndim))
                fh.write(struct.pack(f"<{t.ndim}I", *t.shape))
                fh.write(b"\0" * (-fh.tell() % 4))
                fh.write(t.numpy().astype(np.float32).tobytes())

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
    return {"raw_mib": round(raw_mib, 3), "gz_mib": round(gz_mib, 3), "vocab": len(pieces), "scheme": scheme}
