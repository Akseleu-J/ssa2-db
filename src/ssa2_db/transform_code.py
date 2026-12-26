"""Quantized linear codes of K/V rows at a fixed number of bits per token (research/PREREG_DB57A.md).

A code is z = (x - mu) E with known per-coordinate variance; coordinate i is stored with bits[i] bits by one uniform
mid-rise quantizer whose step (in units of the coordinate's std) depends on the bit width only. Special cases:
E = I, constant bits        plain K/V quantization (per-channel scale)
E = metric PCA, 16 bits     the fp16 latent of SSA2 (first r coordinates kept, the rest 0 bits)
E = metric PCA, water_fill  transform coding: bits go where they reduce the metric error most
"""

from __future__ import annotations

import torch
from torch import Tensor

MAX_BITS = 8
FP = 16                                                       # a coordinate with 16 bits is stored as is (fp16)


def _q(x: Tensor, b: int, step: float) -> Tensor:
    n = 1 << (b - 1)
    return ((x / step).floor().clamp(-n, n - 1) + 0.5) * step


def step_table(x: Tensor) -> tuple[dict, list]:
    """x: normalized codes (unit variance) of a calibration sample. -> ({b: step}, relative error eps2[0..MAX_BITS]),
    the step of every width chosen by grid search, eps2 made non-increasing and convex enough for water_fill."""
    x = x.float().flatten()
    p = float((x * x).mean())
    steps, eps = {}, [1.0]
    for b in range(1, MAX_BITS + 1):
        grid = [(r * 2 / (1 << b)) for r in (1.0, 1.25, 1.6, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)]
        err = [float(((_q(x, b, s) - x) ** 2).mean()) / p for s in grid]
        i = min(range(len(grid)), key=err.__getitem__)
        steps[b] = grid[i]
        eps.append(min(err[i], eps[-1]))
    return steps, eps


def quantize(z: Tensor, sigma: Tensor, bits: Tensor, steps: dict) -> Tensor:
    """z [T, r] centered codes, sigma [r], bits [r] (0 = dropped, FP = kept) -> dequantized codes."""
    out = torch.zeros_like(z)
    for b in bits.unique().tolist():
        if b == 0:
            continue
        c = (bits == b).nonzero().flatten()
        out[:, c] = z[:, c] if b == FP else _q(z[:, c] / sigma[c], b, steps[b]) * sigma[c]
    return out


def water_fill(var: Tensor, eps: list, budget_bits: int) -> Tensor:
    """Bits per coordinate (0..MAX_BITS) minimizing sum var_i eps2(b_i) with sum b_i <= budget: greedy on the marginal
    gains (the increments are made non-increasing in b, so a prefix of every coordinate's increments is taken)."""
    inc = torch.tensor([eps[b] - eps[b + 1] for b in range(MAX_BITS)], dtype=torch.float64)
    inc = torch.cummin(inc, 0).values.clamp_min(0)
    gain = var.double().clamp_min(0).view(-1, 1) * inc.view(1, -1)
    # ties inside a coordinate: the lower bit first
    order = torch.argsort(gain.flatten() * (1 - 1e-9 * torch.arange(MAX_BITS, dtype=torch.float64).repeat(len(var))), descending=True)
    take = order[:budget_bits]
    return torch.bincount(take // MAX_BITS, minlength=len(var))


def token_minmax(X: Tensor, bits: int, group: int) -> Tensor:
    """Asymmetric min-max quantization per token and group of `group` channels (KIVI's value quantizer; costs two
    fp16 numbers per group)."""
    x = X.view(X.shape[0], -1, group)
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    s = ((hi - lo) / ((1 << bits) - 1)).clamp_min(1e-9)
    return (((x - lo) / s).round() * s + lo).view_as(X)


def allocate(var: Tensor, eps: list, budget_bits: int, widths: tuple = (0, 1, 2, 4, 8)) -> Tensor:
    """water_fill restricted to packable widths: greedy on the gain per bit over the lower convex hull of eps2."""
    hull = [0]
    for b in widths[1:]:
        while len(hull) > 1 and (eps[hull[-2]] - eps[hull[-1]]) * (b - hull[-1]) <= (eps[hull[-1]] - eps[b]) * (hull[-1] - hull[-2]):
            hull.pop()
        hull.append(b)
    slope = torch.tensor([(eps[a] - eps[b]) / (b - a) for a, b in zip(hull, hull[1:])], dtype=torch.float64)
    cost = torch.tensor([b - a for a, b in zip(hull, hull[1:])])
    n, m = len(var), len(slope)
    order = torch.argsort((var.double().clamp_min(0).view(-1, 1) * slope.view(1, -1)).flatten(), descending=True, stable=True)
    c = cost.repeat(n)[order]
    take = torch.zeros(n * m, dtype=torch.long)
    take[order] = (c.cumsum(0) <= budget_bits).long() * c
    return take.view(n, m).sum(1)
