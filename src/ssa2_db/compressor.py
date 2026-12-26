"""CSA light compressor: 4:1 trainable compression of post-RoPE K/V.

The MVP spec calls for ``nn.Conv1d(hidden, hidden, kernel_size=4, stride=4,
groups=num_heads)``. Qwen2.5-1.5B is GQA: K/V carry 2 KV heads, not 12, so the
equivalent per-KV-head filter is written as an einsum over
[stride, head_dim, head_dim]. Each compressed token is a learned mix of
``stride`` consecutive positions of one KV head. Weights are initialized to
average pooling so frozen-model distillation starts from a sensible
identity-like compressor and refines it.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class CSACompressor(nn.Module):
    """[B, Hkv, L, D] -> ([B, Hkv, Lc_padded, D], real compressed length)."""

    def __init__(self, num_kv_heads: int, head_dim: int, stride: int = 4, gated: bool = False):
        super().__init__()
        if num_kv_heads <= 0 or head_dim <= 0 or stride <= 0:
            raise ValueError("num_kv_heads, head_dim and stride must be positive")
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.stride = stride
        self.gated = gated
        if gated:
            # Per-source-token importance gate inside each stride window; zero
            # init -> sigmoid 0.5, and the mean-gate rescale below keeps the
            # compressor exactly at its averaging initialization.
            self.gate = nn.Linear(head_dim, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        weight = torch.zeros(num_kv_heads, stride, head_dim, head_dim)
        diag = torch.arange(head_dim)
        # Identity / stride per window step = exact average pooling. (The previous
        # init broadcast three index tensors, [S,1,1] x [1,D,1] x [1,1,D], which fills
        # EVERY (i, j) pair: every output channel became the same rank-1 sum over all
        # channels and window positions — the "avg" baseline never started at
        # mean-pooling; audit-3, compressor init.)
        weight[:, :, diag, diag] = 1.0 / stride
        self.weight = nn.Parameter(weight)  # [Hkv, S, Din, Dout]

    def forward(self, x: Tensor) -> tuple[Tensor, int]:
        if x.ndim != 4 or x.shape[1] != self.num_kv_heads or x.shape[-1] != self.head_dim:
            raise ValueError(
                f"expected [batch, {self.num_kv_heads}, length, {self.head_dim}], got {tuple(x.shape)}"
            )
        batch, _, length, _ = x.shape
        pad = (-length) % self.stride
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        windows = x.reshape(batch, self.num_kv_heads, -1, self.stride, self.head_dim)
        if self.gated:
            # fp32 master weights + bf16 activations: cast the input to the gate's
            # dtype (F.linear does not auto-promote on CUDA).
            g = torch.sigmoid(self.gate(windows.to(self.gate.weight.dtype))).to(windows.dtype)
            out = torch.einsum("bhtsc,hsco->bhto", windows * g, self.weight.to(windows.dtype))
            out = out / g.mean(dim=3).squeeze(-1).clamp(min=1e-3).unsqueeze(-1)  # [B,H,T,1]
        else:
            out = torch.einsum("bhtsc,hsco->bhto", windows, self.weight.to(windows.dtype))
        lc_real = -(-length // self.stride)
        return out, lc_real

class SoftmaxCompressor(nn.Module):
    """Two-sided overlapped softmax compression (DeepSeek-V4 CSA, Eqs. 9-12).

    Each compressed token i mixes, per output channel, its own stride window
    (a-branch) AND the previous window (b-branch) under per-channel softmax
    weights over source positions, with learnable intra-window position biases:

        C_i[c] = sum_{j in win_i} S^a_{j,c} (x_j W^a)[c]
               + sum_{j in win_{i-1}} S^b_{j,c} (x_j W^b)[c],
        S^a = softmax_win(x W^aZ + B^a), S^b = softmax_win(x W^bZ + B^b)

    The overlap means block i's b-branch reads block i-1's tail, removing the
    hard compression boundary of plain stride-m pooling. Init is the identity
    of the current averaging compressor: W^a = I, W^b = 0, Z = 0 (uniform
    softmax) so the frozen-model distillation starts exactly at avg-pool.
    """

    def __init__(self, num_kv_heads: int, head_dim: int, stride: int = 4):
        super().__init__()
        if num_kv_heads <= 0 or head_dim <= 0 or stride <= 0:
            raise ValueError("num_kv_heads, head_dim and stride must be positive")
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.stride = stride
        eye = torch.eye(head_dim)
        self.wa = nn.Parameter(eye.unsqueeze(0).expand(num_kv_heads, head_dim, head_dim).clone())
        self.wb = nn.Parameter(torch.zeros(num_kv_heads, head_dim, head_dim))
        self.za = nn.Parameter(torch.zeros(num_kv_heads, head_dim, head_dim))
        self.zb = nn.Parameter(torch.zeros(num_kv_heads, head_dim, head_dim))
        self.ba = nn.Parameter(torch.zeros(stride, head_dim))
        self.bb = nn.Parameter(torch.zeros(stride, head_dim))

    def forward(self, x: Tensor) -> tuple[Tensor, int]:
        if x.ndim != 4 or x.shape[1] != self.num_kv_heads or x.shape[-1] != self.head_dim:
            raise ValueError(
                f"expected [batch, {self.num_kv_heads}, length, {self.head_dim}], got {tuple(x.shape)}"
            )
        batch, _, length, _ = x.shape
        m = self.stride
        pad = (-length) % m
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        windows = x.reshape(batch, self.num_kv_heads, -1, m, self.head_dim)  # [B,H,T,m,D]
        # fp32 master weights + bf16 activations: cast weights per einsum (the
        # master-weight pattern; gradients reach the fp32 params through the cast).
        wa = self.wa.to(windows.dtype); wb = self.wb.to(windows.dtype)
        za = torch.einsum("bhtsc,hoc->bhtso", windows, self.za.to(windows.dtype))
        zb = torch.einsum("bhtsc,hoc->bhtso", windows, self.zb.to(windows.dtype))
        xa = torch.einsum("bhtsc,hoc->bhtso", windows, wa)
        xb = torch.einsum("bhtsc,hoc->bhtso", windows, wb)
        sa = torch.softmax(za + self.ba.to(za.dtype).view(1, 1, 1, m, self.head_dim), dim=3)
        sb = torch.softmax(zb + self.bb.to(zb.dtype).view(1, 1, 1, m, self.head_dim), dim=3)
        out = (sa * xa).sum(3)  # a-branch: own window
        if windows.shape[2] > 1:
            # V4 Eqs 9-12: BOTH the weights S^b and the values C^b of the b-branch
            # come from the previous window (j runs over m(i-1)..mi-1). The old code
            # applied window i's weights to window i-1's values (audit note).
            sb_prev = sb[:, :, :-1]                       # S^b from window i-1's Z^b
            prev = (sb_prev * xb[:, :, :-1]).sum(3)       # C^b from window i-1
            out = out + torch.cat([torch.zeros_like(out[:, :, :1]), prev], dim=2)
        lc_real = -(-length // m)
        return out, lc_real
