"""Packed quantized codes of far keys / values for RealStore (mode "code", roadmap stage E5-1).

Every side t in "kv" is a linear code z = (x - mu) E with a fixed number of bits per coordinate (transform_code.py), in one
of three layouts:
  raw    E = I: plain quantization with one scale per channel
  layer  one basis per layer (transform coding of each layer on its own)
  all    one basis for all layers (transform coding across layers)
Coordinates of equal width are stored together, packed into bytes. raw / layer codes are read for one layer alone;
an "all" code needs every stored coordinate of a token to rebuild one layer.
"""

from __future__ import annotations

import torch
from torch import Tensor

WIDTHS = (1, 2, 4, 8)


def pack(q: Tensor, b: int) -> Tensor:
    """q [T, n] integers in [0, 2^b) -> uint8 [T, ceil(n b / 8)]."""
    if b == 8:
        return q.to(torch.uint8)
    per = 8 // b
    q = torch.nn.functional.pad(q.to(torch.uint8), (0, -q.shape[1] % per)).view(q.shape[0], -1, per)
    out = q[..., 0].clone()
    for i in range(1, per):
        out |= q[..., i] << (i * b)
    return out


def unpack(p: Tensor, b: int, n: int) -> Tensor:
    if b == 8:
        return p
    sh = torch.arange(0, 8, b, device=p.device, dtype=torch.uint8)
    return ((p.unsqueeze(-1) >> sh) & ((1 << b) - 1)).flatten(1)[:, :n]


def level_table(b: int, device=None, dtype=torch.float32) -> Tensor:
    """[256, 8 / b]: the centered levels q + 0.5 - 2^(b-1) of the coordinates packed in one byte."""
    q = unpack(torch.arange(256, dtype=torch.uint8).view(-1, 1), b, 8 // b)
    return (q.float() + (0.5 - (1 << (b - 1)))).to(device, dtype)


class LinearCode:
    """What is fitted once per model: {t: (mu [DK], E, D, sigma [DK], bits [DK])}, E / D None for raw; for layout "layer"
    E / D are lists of per-layer [KVD, KVD]. steps: quantizer step by width (in units of sigma)."""

    def __init__(self, layout: str, n_layers: int, kvd: int, sides: dict, steps: dict):
        assert layout in ("raw", "layer", "all"), layout
        self.layout, self.NL, self.KVD, self.sides, self.steps = layout, n_layers, kvd, sides, steps
        for t, (_, _, _, _, bits) in sides.items():
            assert set(bits.unique().tolist()) <= {0, *WIDTHS}, "only packable widths"


class PackedCode:
    """The payload tensors of one store of `capacity` tokens. table: unpack by a lookup per byte, else by shifts (the same
    numbers; which one is faster depends on the device)."""

    def __init__(self, lc: LinearCode, capacity: int, device=None, dtype=torch.float16, table: bool = True):
        self.table = table
        self.lc, self.dev, self.dtype = lc, device, dtype
        NL, KVD = lc.NL, lc.KVD
        self.groups = {}                                   # t -> list over groups of [(b, n, encoder, scale, packed, {layer: decoder})]
        self.mu = {}
        bits_total = 0
        self.local = lc.layout != "all"
        for t, (mu, E, D, sigma, bits) in lc.sides.items():
            self.mu[t] = mu.float().to(device)
            gs = []
            for g in range(NL if self.local else 1):
                base = g * KVD if self.local else 0
                gb = bits[base:base + KVD] if self.local else bits
                parts = []
                for b in WIDTHS:
                    c = (gb == b).nonzero().flatten().cpu()
                    if not len(c):
                        continue
                    step = (lc.steps[b] * sigma[base + c].float().cpu()).to(device)      # quantizer step per coordinate
                    enc = None if E is None else (E[g] if self.local else E)[:, c].float().to(device)
                    layers = [g] if self.local else range(NL)
                    dec = {}
                    for l in layers:
                        if E is not None:
                            d = D[g] if self.local else D[:, l * KVD:(l + 1) * KVD]
                            dec[l] = (d[c].float().to(device) * step[:, None]).to(dtype).contiguous()
                    packed = torch.empty(capacity, (len(c) * b + 7) // 8, dtype=torch.uint8, device=device)
                    bits_total += packed.shape[1] * 8
                    parts.append((b, len(c), c.to(device), enc, step, packed, dec))
                gs.append(parts)
            self.groups[t] = gs
        self.bytes_per_token = bits_total // 8
        self.levels = {b: level_table(b, device, dtype) for b in WIDTHS}

    def tensors(self) -> list:
        return [p[5] for gs in self.groups.values() for parts in gs for p in parts]

    def write(self, c0: int, rows: dict):
        for t, X in rows.items():
            X = X.float() - self.mu[t]
            for g, parts in enumerate(self.groups[t]):
                x = X[:, g * self.lc.KVD:(g + 1) * self.lc.KVD] if self.local else X
                for b, n, c, enc, step, packed, _ in parts:
                    z = x[:, c] if enc is None else x @ enc
                    h = 1 << (b - 1)
                    packed[c0:c0 + len(z)] = pack((z / step).floor().clamp(-h, h - 1) + h, b)

    def read(self, t: str, layer: int, tok: Tensor) -> Tensor:
        """Tokens tok [T] -> pre-RoPE rows of one layer [T, KVD] (float32)."""
        return self._read(t, layer if self.local else 0, tok, self.mu[t][layer * self.lc.KVD:(layer + 1) * self.lc.KVD], lambda dec: dec[layer])

    def _levels(self, packed: Tensor, b: int, n: int) -> Tensor:
        if self.table:
            return self.levels[b][packed.int()].flatten(1)[:, :n]
        return unpack(packed, b, n).to(self.dtype) + (0.5 - (1 << (b - 1)))

    def _read(self, t: str, g: int, tok: Tensor, mu: Tensor, pick) -> Tensor:
        out = mu.expand(len(tok), -1).clone()
        for b, n, c, enc, step, packed, dec in self.groups[t][g]:
            z = self._levels(packed[tok], b, n)
            if enc is None:
                out[:, c] += z.float() * step
            else:
                out += (z @ pick(dec)).float()
        return out

    def roundtrip(self, rows: dict) -> dict:
        """Rows {t: [n, NL * KVD]} -> what a store with this code would read back (float32)."""
        n, cap = len(rows["k"]), len(self.tensors()[0])
        out = {t: [] for t in rows}
        for s in range(0, n, cap):
            part = {t: X[s:s + cap] for t, X in rows.items()}
            self.write(0, part)
            tok = torch.arange(len(part["k"]), device=part["k"].device)
            for t in rows:
                if self.local:
                    out[t].append(torch.cat([self.read(t, l, tok) for l in range(self.lc.NL)], 1))
                else:                                                        # all layers with one product
                    out[t].append(self._read(t, 0, tok, self.mu[t], self._all_layers))
        return {t: torch.cat(v) for t, v in out.items()}

    def _all_layers(self, dec: dict) -> Tensor:
        """The decoder of every layer side by side [n, NL * KVD], built once (used by roundtrip only)."""
        if "all" not in dec:
            dec["all"] = torch.cat([dec[l] for l in range(self.lc.NL)], 1)
        return dec["all"]


class CodeFitter:
    """Closed-form codes from the statistics of latent_train.collect: s1 / gram (sums and Gram matrices of the K / V rows,
    float64, CPU), the attention metric (key_metric / value_metric) and calibration rows for the quantizer steps."""

    def __init__(self, s1: dict, gram: dict, ntok: int, metric: dict, n_layers: int, kvd: int, calib: dict, ridge: float = 1e-4):
        from .latent_train import _sym_pow
        from .transform_code import step_table

        self.NL, self.KVD, self.DK = n_layers, kvd, n_layers * kvd
        self.mu, self.sd, self.basis = {}, {}, {}
        for t in "kv":
            m = s1[t] / ntok
            C = gram[t] / ntok - torch.outer(m, m)
            self.mu[t], self.sd[t] = m.float(), torch.diagonal(C).clamp_min(1e-12).sqrt().float()
            Sb, Sib, per = [], [], []
            for l in range(n_layers):
                sl = slice(l * kvd, (l + 1) * kvd)
                M = metric[t][l].double()
                M = M / float((M * C[sl, sl]).sum())                                       # every layer weighs the same
                Sb.append(_sym_pow(M, 0.5, ridge)), Sib.append(_sym_pow(M, -0.5, ridge))
                ev, U = torch.linalg.eigh(Sb[l] @ C[sl, sl] @ Sb[l])
                per.append((Sb[l] @ U, U.T @ Sib[l], ev))
            self.basis[("layer", t)] = ([p[0].float() for p in per], [p[1].float() for p in per], torch.cat([p[2] for p in per]).clamp_min(1e-12))
            S = torch.block_diag(*Sb)
            ev, U = torch.linalg.eigh(S @ C @ S)
            U, ev = U.flip(1), ev.flip(0).clamp_min(1e-12)
            E, D = torch.empty(self.DK, self.DK), torch.empty(self.DK, self.DK)
            for l in range(n_layers):                                                     # S, S^-1 are block diagonal
                sl = slice(l * kvd, (l + 1) * kvd)
                E[sl], D[:, sl] = (Sb[l] @ U[sl]).float(), (U[sl].T @ Sib[l]).float()
            self.basis[("all", t)] = (E, D, ev)
            del S, U, C
        x = {t: calib[t].float() - self.mu[t] for t in "kv"}
        xs = {"raw": [x[t] / self.sd[t] for t in "kv"], "layer": [], "all": []}
        for t in "kv":
            for b in ("layer", "all"):
                E, _, ev = self.basis[(b, t)]
                z = x[t] @ E if b == "all" else torch.cat([x[t][:, l * kvd:(l + 1) * kvd] @ E[l] for l in range(n_layers)], 1)
                top = ev.argsort(descending=True)[: self.DK // 4]
                xs[b].append(z[:, top] / ev[top].sqrt().float())
        self.steps, self.eps = {}, {}
        for b, v in xs.items():
            self.steps[b], self.eps[b] = step_table(torch.cat(v)[:, ::7])
            assert self.eps[b][8] < 0.05, f"{b}: the quantizer steps do not fit the calibration rows (wrong scales?): {self.eps[b]}"

    def make(self, layout: str, bytes_per_token: float) -> LinearCode:
        """Half of the bytes for keys, half for values; raw: the same width everywhere."""
        from .transform_code import allocate

        bits, sides = int(bytes_per_token * 8 // 2), {}
        for t in "kv":
            if layout == "raw":
                assert bits % self.DK == 0, "raw codes have one width"
                sides[t] = (self.mu[t], None, None, self.sd[t], torch.full((self.DK,), bits // self.DK, dtype=torch.long))
            else:
                E, D, ev = self.basis[(layout, t)]
                sides[t] = (self.mu[t], E, D, ev.sqrt().float(), allocate(ev, self.eps[layout], bits))
        return LinearCode(layout, self.NL, self.KVD, sides, self.steps[layout])
