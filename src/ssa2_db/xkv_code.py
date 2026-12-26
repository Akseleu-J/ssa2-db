"""xKV (arXiv 2503.18893, ICML 2026) in our store: the baseline of roadmap stage E6a (research/PREREG_DB61.md).

Per prompt, the pre-RoPE keys and the values of each group of `group` adjacent layers are factorized by one truncated SVD of
their side-by-side rows X_g = [X_l1 | ... | X_lW] (tokens x W*KVD): X_g ~ A_g V_g^T with V_g the top-r right singular vectors.
The store keeps the token coefficients A_g = X_g V_g (store dtype) and the prompt's basis V_g; a layer reads A_g[tok] V_{g,l}^T.
No centering and no quantization, as in xKV's main method. The interface is that of code_store.PackedCode (write / read /
tensors / roundtrip / bytes_per_token), so a RealStore in mode "code" reads it selectively (xKV-SR) and an exact RealStore with
recon=XKVCode holds what it reads back.

Selection of xKV-SR (ShadowKV landmarks) lives in RealStore: summary "mark" (the mean post-RoPE key of a chunk, scored q.m/sqrt d)
with blocks of 8, and `force` blocks (outlier chunks, always read). shadowkv_outliers() finds the outlier chunks.

Diagnostic options (db61d, E-076; the defaults are xKV as in db61): center=True subtracts the prompt's mean row of each group
before the SVD and adds it back on reading (the mean is stored with the basis); coef_dtype sets the dtype of the stored
coefficients A (float32 rules fp16 rounding in or out); a side missing from `ranks` is not coded (roundtrip passes it through,
e.g. xKV on the keys only with exact values); coef_bits=4 quantizes the coefficients of each token in groups of 32 (asymmetric,
fp16 scale and minimum per group of 32: 4 + 1 bits per coefficient), the route of the xKV paper past 8x (its App. D.5 combines
xKV with 4-bit quantization; the exact quantizer there is not known to us). coef_qmode="token" groups the coefficients of a
token; "kivi" (db61e) quantizes the key coefficients per channel over groups of 32 consecutive tokens and the value coefficients
per token, as KIVI (2402.02750) does for keys / values; rows of a written chunk past its last full group of 32 stay exact (KIVI
keeps such a residual in full precision until 32 tokens gather; here they stay exact: single decoded tokens are never quantized).
"""

from __future__ import annotations

import torch
from torch import Tensor


class XKVCode:
    def __init__(self, n_layers: int, kvd: int, ranks: dict, capacity: int, device=None, dtype=torch.float16, group: int = 4,
                 center: bool = False, coef_dtype=None, coef_bits: int = 16, coef_qmode: str = "token"):
        self.NL, self.KVD, self.W, self.ranks = n_layers, kvd, group, dict(ranks)
        self.dev, self.dtype, self.cap, self.center = device, dtype, capacity, center
        self.cdt = coef_dtype or dtype                                    # dtype of the stored coefficients
        assert coef_bits in (4, 16), coef_bits
        self.qbits = coef_bits
        assert coef_qmode in ("token", "kivi"), coef_qmode
        self.qmode = coef_qmode
        self.groups = [list(range(g, min(g + group, n_layers))) for g in range(0, n_layers, group)]
        self.A = {t: [torch.empty(capacity, r, dtype=self.cdt, device=device) for _ in self.groups] for t, r in self.ranks.items()}
        self.V = None                                                     # {t: [V_g [len(g)*KVD, r] float32]}
        self.mu = None                                                    # center: {t: [mu_g [len(g)*KVD] float32]}
        es = torch.finfo(self.cdt).bits // 8          # 4-bit: r / 2 bytes plus a fp16 scale and minimum per 32 coefficients
        self.bytes_per_token = sum(len(self.groups) * (r * es if coef_bits == 16 else r / 2 + 4 * -(-r // 32))
                                   for r in self.ranks.values())

    def _q(self, a: Tensor, t: str = "v") -> Tensor:
        """coef_bits=4: per token, groups of 32 coefficients, 16 levels between the group's min and max (fp16 scale / min);
        qmode "kivi" and t == "k": per coefficient over groups of 32 consecutive tokens."""
        if self.qbits == 16:
            return a
        if self.qmode == "kivi" and t == "k":
            return self._q_tokens(a)
        n, r = a.shape
        pad = -r % 32
        x = torch.nn.functional.pad(a.float(), (0, pad)).view(n, -1, 32)
        lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
        sc = ((hi - lo) / 15).half().float().clamp_min(1e-8)          # clamp after fp16: 1e-8 underflows to 0 in fp16
        lo = lo.half().float()
        q = ((x - lo) / sc).round().clamp(0, 15)
        return (q * sc + lo).view(n, -1)[:, :r].to(a.dtype)

    @staticmethod
    def _q_tokens(a: Tensor) -> Tensor:
        """Per column, groups of 32 consecutive rows, 16 levels, fp16 scale / min; rows past the last full group are exact."""
        out = a.clone()                                                  # rows past the last full group stay exact (residual)
        for s in range(0, len(a) - len(a) % 32, 32):
            x = a[s:s + 32].float()
            lo, hi = x.amin(0, keepdim=True), x.amax(0, keepdim=True)
            sc = ((hi - lo) / 15).half().float().clamp_min(1e-8)
            lo = lo.half().float()
            out[s:s + 32] = (((x - lo) / sc).round().clamp(0, 15) * sc + lo).to(a.dtype)
        return out

    def basis_bytes(self) -> int:
        """Bytes of the prompt's bases (stored with the prompt, store dtype)."""
        es = torch.finfo(self.dtype).bits // 8
        return sum(len(g) * self.KVD * r for t, r in self.ranks.items() for g in self.groups) * es

    def fit(self, rows: dict, chunk: int = 4096):
        """rows {t: [n, NL * KVD]} (any device): the prompt's SVD bases, from the Gram matrix of each group (float64)."""
        self.V, self.dec, self.mu = {}, {}, {}
        for t, r in self.ranks.items():
            X = rows[t]
            Vs, Ms = [], []
            for g in self.groups:
                cols = slice(g[0] * self.KVD, (g[-1] + 1) * self.KVD)
                Gm = torch.zeros(len(g) * self.KVD, len(g) * self.KVD, dtype=torch.float64, device=self.dev)
                m = torch.zeros(len(g) * self.KVD, dtype=torch.float64, device=self.dev)
                if self.center:
                    for s in range(0, len(X), chunk):
                        m += X[s:s + chunk, cols].to(self.dev, torch.float64).sum(0)
                    m /= len(X)
                Ms.append(m.float())
                for s in range(0, len(X), chunk):
                    x = X[s:s + chunk, cols].to(self.dev, torch.float64) - m
                    Gm += x.T @ x
                ev, U = torch.linalg.eigh(Gm)
                Vs.append(U.flip(1)[:, :r].float().contiguous())          # top-r right singular vectors
            self.V[t], self.mu[t] = Vs, Ms
            # per layer: V_{g,l}^T [r, KVD] in store dtype, for reading
            self.dec[t] = {}
            for gi, g in enumerate(self.groups):
                for o, l in enumerate(g):
                    self.dec[t][l] = Vs[gi][o * self.KVD:(o + 1) * self.KVD].T.to(self.dtype).contiguous()

    def tensors(self) -> list:
        return [a for v in self.A.values() for a in v]

    def write(self, c0: int, rows: dict):
        assert self.V is not None, "fit the prompt's bases first"
        for t, X in rows.items():
            for gi, g in enumerate(self.groups):
                cols = slice(g[0] * self.KVD, (g[-1] + 1) * self.KVD)
                self.A[t][gi][c0:c0 + len(X)] = self._q(((X[:, cols].float() - self.mu[t][gi]) @ self.V[t][gi]).to(self.cdt), t)

    def read(self, t: str, layer: int, tok: Tensor) -> Tensor:
        """Tokens tok [T] -> pre-RoPE rows of one layer [T, KVD] (float32)."""
        gi = layer // self.W
        o = (layer - self.groups[gi][0]) * self.KVD
        a = self.A[t][gi][tok]
        dec = self.dec[t][layer] if a.dtype == self.dtype else self.dec[t][layer].to(a.dtype)
        return (a @ dec).float() + self.mu[t][gi][o:o + self.KVD]

    def roundtrip(self, rows: dict) -> dict:
        """Rows {t: [n, NL * KVD]} -> what a store with this code reads back (float32; coefficients in store dtype)."""
        out = {}
        for t, X in rows.items():
            if t not in self.ranks:                                       # side not coded: read back exactly
                out[t] = X.float()
                continue
            parts = []
            for gi, g in enumerate(self.groups):
                cols = slice(g[0] * self.KVD, (g[-1] + 1) * self.KVD)
                V, m = self.V[t][gi], self.mu[t][gi]
                a = self._q(((X[:, cols].float() - m) @ V).to(self.cdt), t)
                parts.append(torch.cat([(a @ self.dec[t][l].to(a.dtype)).float() for l in g], 1) + m)
            out[t] = torch.cat(parts, 1)
        return out


def shadowkv_outliers(keys_rot: Tensor, chunk: int, frac: float) -> Tensor:
    """keys_rot [Hkv, n, D] post-RoPE keys of one layer (n a multiple of chunk) -> bool [Hkv, n // chunk]: the outlier chunks of
    ShadowKV, the `frac` of chunks (per KV head) whose keys are least similar to their landmark (minimum cosine similarity of a
    key with the chunk mean). At least one chunk per head when frac > 0."""
    H, n, D = keys_rot.shape
    kb = keys_rot.float().view(H, n // chunk, chunk, D)
    m = kb.mean(2, keepdim=True)
    cos = torch.nn.functional.cosine_similarity(kb, m.expand_as(kb), dim=-1).amin(-1)          # [H, NC]
    k = max(1, round(frac * cos.shape[1])) if frac > 0 else 0
    out = torch.zeros_like(cos, dtype=torch.bool)
    if k:
        out.scatter_(1, cos.topk(k, dim=1, largest=False).indices, True)
    return out
