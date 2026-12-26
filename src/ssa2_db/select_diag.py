"""Selection diagnostic for SSA2 block summaries (research/PREREG_DB50B.md, phase A).

On the dense (teacher-forced) trajectory of a prompt, for the last P prompt positions of every layer and query head:
which blocks would each summary select (top-K among blocks that are entirely far), and how much of the dense
attention they capture:
  needle capture = sum over (layer, head, query) of dense attention on needle tokens inside selected blocks
                   / dense attention on all far needle tokens          (aggregated as a ratio of sums)
(Until 18.12 the dense logits here summed the keys of all heads, einsum "hpd,kld": the db50b phase A numbers are
wrong, E-062. audit_two_stage_diag.py compares with naive loops.)
  far capture    = mean over (layer, head, query) of the selected share of dense far attention

Summaries: raw (SSA on exact pre-RoPE keys = raw-ssa), rec / lat / quest (latent_store, per basis), and two
references that are not methods: lse_rec (exact block log-sum-exp of post-RoPE logits of the reconstruction: the best
any selector can do with that latent) and oracle (the same on exact keys = top-K blocks by dense mass).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .latent_store import _rope, block_mean_var, lat_scores, latent_block_stats, quest_scores, ssa_scores

METHODS = ("rec", "lat")                 # SSA cumulant summaries; quest is a reference (roadmap section 0: SSA mechanisms)


def needle_token_mask(tok, prompt: str, answers: list[str], n_tokens: int) -> Tensor:
    """Bool [n_tokens]: tokens overlapping any occurrence of an answer string in the prompt."""
    enc = tok(prompt, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    assert len(offs) == n_tokens, (len(offs), n_tokens)
    spans = []
    for a in answers:
        a = str(a).strip()
        i = prompt.find(a)
        while a and i >= 0:
            spans.append((i, i + len(a)))
            i = prompt.find(a, i + 1)
    m = torch.zeros(n_tokens, dtype=torch.bool)
    for j, (s, e) in enumerate(offs):
        if e > s and any(s < se and e > ss for ss, se in spans):
            m[j] = True
    return m


class QKCapture:
    """Forward hooks on q_proj / k_proj of every layer: all pre-RoPE keys, the pre-RoPE queries of the last P positions."""

    def __init__(self, model, P: int):
        self.P, self.k, self.q, self.hs = P, {}, {}, []
        for l, layer in enumerate(model.model.layers):
            a = layer.self_attn
            self.hs.append(a.k_proj.register_forward_hook(lambda m_, i_, o_, l=l: self.k.setdefault(l, []).append(o_[0].detach())))
            self.hs.append(a.q_proj.register_forward_hook(lambda m_, i_, o_, l=l: self._q(l, o_[0].detach())))

    def _q(self, l, x):
        prev = self.q.get(l)
        self.q[l] = (x if prev is None else torch.cat([prev, x], 0))[-self.P:]

    def remove(self):
        for h in self.hs:
            h.remove()

    def tensors(self, l: int, Hkv: int, Hq: int, D: int) -> tuple[Tensor, Tensor]:
        """-> kpre [Hkv, L, D], qpre [Hq, P, D] (float32)."""
        k = torch.cat(self.k[l], 0).float()
        return k.view(-1, Hkv, D).transpose(0, 1), self.q[l].float().view(-1, Hq, D).transpose(0, 1)


def _block_lse(lg: Tensor, NB: int, BLK: int) -> Tensor:
    return torch.logsumexp(lg[..., : NB * BLK].unflatten(-1, (NB, BLK)), dim=-1)


@torch.no_grad()
def selection_capture(cap: QKCapture, cos: Tensor, sin: Tensor, needle: Tensor, bases: dict, NL: int, Hkv: int,
                      Hq: int, D: int, W: int, S: int, BLK: int, K: int) -> dict:
    """cos / sin [L, D] of positions 0..L-1; needle bool [L]; bases {tag: LatentBasis}.
    -> {"raw" | "oracle" | f"{s}_{tag}": {"needle_num", "needle_den", "far_sum", "far_n", "needle_by_layer": [NL x (num, den)]}}"""
    dev = cos.device
    G = Hq // Hkv
    L = cos.shape[0]
    P = cap.q[0].shape[0]
    t = torch.arange(L - P, L, device=dev)                                    # query positions
    j = torch.arange(L, device=dev)
    causal = j.view(1, -1) <= t.view(-1, 1)
    far = causal & (j.view(1, -1) <= (t - W).view(-1, 1)) & (j.view(1, -1) >= S)   # [P, L]
    NB = L // BLK
    elig = ((torch.arange(NB, device=dev) * BLK + BLK - 1).view(1, -1) < (t - W + 1).view(-1, 1))   # [P, NB]
    nd = needle.to(dev)
    out = {}

    def acc(name, l, sc, bm, nm):
        sc = sc.masked_fill(~elig.view(1, P, NB), -torch.inf)
        top = sc.topk(min(K, NB), dim=-1)
        sel = torch.zeros_like(sc, dtype=torch.bool).scatter_(-1, top.indices, torch.isfinite(top.values))
        r = out.setdefault(name, {"needle_num": 0.0, "needle_den": 0.0, "far_sum": 0.0, "far_n": 0,
                                  "needle_by_layer": [[0.0, 0.0] for _ in range(NL)]})
        num, den = float((nm * sel).sum()), float(nm.sum())
        r["needle_num"] += num
        r["needle_den"] += den
        r["needle_by_layer"][l][0] += num
        r["needle_by_layer"][l][1] += den
        fs = bm.sum(-1)
        ok = fs > 0
        r["far_sum"] += float(((bm * sel).sum(-1)[ok] / fs[ok]).sum())
        r["far_n"] += int(ok.sum())

    rows = torch.cat([torch.cat(cap.k[l], 0).float() for l in range(NL)], 1)   # [L, NL*Hkv*D] pre-RoPE keys
    rec = {tag: b.reconstruct("k", rows) for tag, b in bases.items()}
    codes = {tag: b.encode("k", rows) for tag, b in bases.items()}
    del rows
    for l in range(NL):
        kpre, qpre = cap.tensors(l, Hkv, Hq, D)
        kpre, qpre = kpre[:, :L], qpre
        kpost = _rope(kpre, cos, sin)
        qpost = _rope(qpre, cos[L - P:], sin[L - P:])
        lg = torch.einsum("hpd,hld->hpl", qpost, kpost.repeat_interleave(G, 0)) / math.sqrt(D)       # [Hq, P, L]
        a = torch.softmax(lg.masked_fill(~causal.view(1, P, L), -torch.inf), -1)
        af = a * far.view(1, P, L)
        bm = af[..., : NB * BLK].unflatten(-1, (NB, BLK)).sum(-1)                                  # [Hq, P, NB]
        nm = (af * nd.view(1, 1, L))[..., : NB * BLK].unflatten(-1, (NB, BLK)).sum(-1)
        x = qpre.view(1, Hkv, G, P, D)
        mean, var = block_mean_var(kpre[None, :, : NB * BLK], BLK)
        acc("raw", l, ssa_scores(x, mean, var)[0], bm, nm)
        acc("oracle", l, _block_lse(lg.masked_fill(~far.view(1, P, L), -torch.inf), NB, BLK), bm, nm)
        for tag, b in bases.items():
            sl = slice(l * Hkv * D, (l + 1) * Hkv * D)
            kr = rec[tag][:, sl].view(L, Hkv, D).transpose(0, 1)
            mean, var = block_mean_var(kr[None, :, : NB * BLK], BLK)
            acc(f"rec_{tag}", l, ssa_scores(x, mean, var)[0], bm, nm)
            g, qt = b.q_tilde(l, x)
            r_ = b.n * b.width
            mz, vz, xz, nz = latent_block_stats(codes[tag][None, : NB * BLK, g * r_:(g + 1) * r_], BLK)
            acc(f"lat_{tag}", l, lat_scores(qt, mz, vz, D)[0], bm, nm)
            acc(f"quest_{tag}", l, quest_scores(qt, xz, nz, D)[0], bm, nm)
            lr = torch.einsum("hpd,hld->hpl", qpost, _rope(kr, cos, sin).repeat_interleave(G, 0)) / math.sqrt(D)
            acc(f"lse_rec_{tag}", l, _block_lse(lr.masked_fill(~far.view(1, P, L), -torch.inf), NB, BLK), bm, nm)
    return out


def merge(total: dict, part: dict) -> dict:
    for name, r in part.items():
        t = total.setdefault(name, {"needle_num": 0.0, "needle_den": 0.0, "far_sum": 0.0, "far_n": 0,
                                    "needle_by_layer": [[0.0, 0.0] for _ in r["needle_by_layer"]]})
        for k in ("needle_num", "needle_den", "far_sum", "far_n"):
            t[k] += r[k]
        for i, (a, b) in enumerate(r["needle_by_layer"]):
            t["needle_by_layer"][i][0] += a
            t["needle_by_layer"][i][1] += b
    return total


def summarize(total: dict) -> dict:
    return {name: {"needle_capture": r["needle_num"] / r["needle_den"] if r["needle_den"] > 0 else None,
                   "far_capture": r["far_sum"] / r["far_n"] if r["far_n"] else None,
                   "needle_by_layer": [a / b if b > 0 else None for a, b in r["needle_by_layer"]]}
            for name, r in total.items()}


def choose_summary(summary: dict, tag: str = "16x") -> str:
    """The pre-registered choice (PREREG_DB50B section 4): the method summary with the highest needle capture
    for the `tag` basis; ties -> the earlier one in METHODS (rec first)."""
    best, val = None, -1.0
    for s in METHODS:
        v = summary.get(f"{s}_{tag}", {}).get("needle_capture")
        if v is not None and v > val + 1e-12:
            best, val = s, v
    return best or "rec"


# ---------------------------------------------------------------- two-stage selection (research/PREREG_DB53.md)
@torch.no_grad()
def two_stage_capture(rows_k: Tensor, q: dict, cos: Tensor, sin: Tensor, needle: Tensor, basis, NL: int, Hkv: int,
                      Hq: int, D: int, W: int, S: int, BLK: int, K: int, cands: tuple, rows_v: Tensor | None = None, o_in: dict | None = None) -> dict:
    """How much dense attention the first stage (top C blocks by a summary) and the second (top K of them by exact
    mass) keep. rows_k [L, NL*Hkv*D] exact pre-RoPE keys; q {layer: [P, Hq*D]} pre-RoPE queries of the last P positions.
    First-stage summaries: rec / rot (8x reconstruction, before / after RoPE), lat (codes), raw / rawrot (exact keys).
    The second stage ranks by the logits of the keys that arm would read (reconstruction; exact keys for raw*).
    rows_v (exact values) and o_in {layer: [P, Hq*D]} (o_proj inputs of the same pass): the worst relative difference
    between this function's dense attention output and the model's own is returned under "attn_rel_err".
    -> {f"{summary}|{C}": {"wide_needle", "two_needle", "needle", "wide_far", "two_far", "far_n", "union", "union_n",
                           "by_layer": [NL x (wide, two, needle)]}}; needle* are sums of mass, far* sums of shares."""
    dev, G, L = cos.device, Hq // Hkv, cos.shape[0]
    P = q[0].shape[0]
    t = torch.arange(L - P, L, device=dev)
    j = torch.arange(L, device=dev)
    causal = j.view(1, -1) <= t.view(-1, 1)
    far = causal & (j.view(1, -1) <= (t - W).view(-1, 1)) & (j.view(1, -1) >= S)
    NB = L // BLK
    elig = ((torch.arange(NB, device=dev) * BLK + BLK - 1).view(1, -1) < (t - W + 1).view(-1, 1))
    nd = needle.to(dev)
    out, worst = {}, 0.0
    rec = basis.reconstruct("k", rows_k)
    codes = basis.encode("k", rows_k)
    blocks = lambda x: x[..., : NB * BLK].unflatten(-1, (NB, BLK))
    for l in range(NL):
        sl = slice(l * Hkv * D, (l + 1) * Hkv * D)
        qpre = q[l].float().view(P, Hq, D).transpose(0, 1)                                  # [Hq, P, D]
        qpost = _rope(qpre, cos[L - P:], sin[L - P:])
        x, xr = qpre.view(1, Hkv, G, P, D), qpost.view(1, Hkv, G, P, D)
        pre = {"raw": rows_k[:, sl].float().view(L, Hkv, D).transpose(0, 1), "rec": rec[:, sl].view(L, Hkv, D).transpose(0, 1)}
        post = {a: _rope(k, cos, sin) for a, k in pre.items()}
        lg = {a: torch.einsum("hpd,hkd->hpk", qpost.reshape(Hkv, G * P, D), k).reshape(Hq, P, L) / math.sqrt(D) for a, k in post.items()}
        a = torch.softmax(lg["raw"].masked_fill(~causal.view(1, P, L), -torch.inf), -1)
        if rows_v is not None:
            vv = rows_v[:, sl].float().view(L, Hkv, D).transpose(0, 1)
            y = torch.einsum("hpk,hkd->hpd", a.view(Hkv, G * P, L), vv).reshape(Hq, P, D).transpose(0, 1).reshape(P, Hq * D)
            worst = max(worst, float((y - o_in[l].float()).norm() / o_in[l].float().norm()))
        a = a * far.view(1, P, L)
        bm, nm = blocks(a).sum(-1), blocks(a * nd.view(1, 1, L)).sum(-1)                    # [Hq, P, NB]
        lse = {a_: torch.logsumexp(blocks(v.masked_fill(~far.view(1, P, L), -torch.inf)), -1) for a_, v in lg.items()}
        stat = lambda k: block_mean_var(k[None, :, : NB * BLK], BLK)
        g, qt = basis.q_tilde(l, x)
        rg = basis.n * basis.width
        mz, vz, _, _ = latent_block_stats(codes[None, : NB * BLK, g * rg:(g + 1) * rg], BLK)
        first = {"rec": (ssa_scores(x, *stat(pre["rec"]))[0], "rec"), "rot": (ssa_scores(xr, *stat(post["rec"]))[0], "rec"),
                 "lat": (lat_scores(qt, mz, vz, D)[0], "rec"),
                 "raw": (ssa_scores(x, *stat(pre["raw"]))[0], "raw"), "rawrot": (ssa_scores(xr, *stat(post["raw"]))[0], "raw")}
        fs, den = bm.sum(-1), float(nm.sum())
        ok = fs > 0
        for name, (sc, src) in first.items():
            sc = sc.masked_fill(~elig.view(1, P, NB), -torch.inf)
            for C in cands:
                top = sc.topk(min(C, NB), dim=-1)
                wide = torch.zeros_like(sc, dtype=torch.bool).scatter_(-1, top.indices, torch.isfinite(top.values))
                t2 = lse[src].masked_fill(~wide, -torch.inf).topk(min(K, NB), dim=-1)
                two = torch.zeros_like(wide).scatter_(-1, t2.indices, torch.isfinite(t2.values))
                r = out.setdefault(f"{name}|{C}", {"wide_needle": 0.0, "two_needle": 0.0, "needle": 0.0, "wide_far": 0.0,
                                                   "two_far": 0.0, "far_n": 0, "union": 0, "union_n": 0, "by_layer": []})
                w, w2 = float((nm * wide).sum()), float((nm * two).sum())
                r["wide_needle"] += w
                r["two_needle"] += w2
                r["needle"] += den
                r["wide_far"] += float(((bm * wide).sum(-1)[ok] / fs[ok]).sum())
                r["two_far"] += float(((bm * two).sum(-1)[ok] / fs[ok]).sum())
                r["far_n"] += int(ok.sum())
                r["union"] += int(wide.any(0).sum())                       # blocks decoded per decode step (all heads)
                r["union_n"] += P
                r["by_layer"].append([w, w2, den])
    if rows_v is not None:
        out["attn_rel_err"] = worst
    return out


def merge_two_stage(total: dict, part: dict) -> dict:
    for name, r in part.items():
        if name == "attn_rel_err":
            total[name] = max(total.get(name, 0.0), r)
            continue
        if name not in total:
            total[name] = {k: ([list(x) for x in v] if k == "by_layer" else v) for k, v in r.items()}
            continue
        t = total[name]
        for k, v in r.items():
            if k != "by_layer":
                t[k] += v
        t["by_layer"] = [[x + y for x, y in zip(a, b)] for a, b in zip(t["by_layer"], r["by_layer"])]
    return total


def summarize_two_stage(total: dict) -> dict:
    return {n: {"wide_needle": r["wide_needle"] / r["needle"] if r["needle"] > 0 else None,
                "two_needle": r["two_needle"] / r["needle"] if r["needle"] > 0 else None,
                "wide_far": r["wide_far"] / r["far_n"], "two_far": r["two_far"] / r["far_n"],
                "blocks_decoded_per_step": r["union"] / r["union_n"],
                "by_layer": [[a / d if d > 0 else None, b / d if d > 0 else None] for a, b, d in r["by_layer"]]}
            for n, r in total.items() if n != "attn_rel_err"}


def choose_two_stage(summary: dict, K: int = 32, top: int = 256, full: int = 4096, cands: tuple = (64, 128, 256),
                     reach: float = 0.8, gain: float = 0.1, keep: float = 0.95) -> dict:
    """The pre-registered choice (PREREG_DB53 section 4). N2(s, C): two-stage needle capture; `full` >= every block.
    First stage s = rec or rot with the higher N2 at `top` (tie: rec). go: N2(s, top) >= reach * N2(s, full) (the first
    stage finds what the second could pick from all blocks) and N2(s, top) - (rec alone, top K) >= gain (selection is
    a bottleneck at all). C = the smallest candidate number with N2 >= keep * N2(s, top)."""
    v = lambda s, c: summary[f"{s}|{c}"]["two_needle"]
    s = "rot" if v("rot", top) > v("rec", top) + 1e-12 else "rec"
    base, best = summary[f"rec|{K}"]["wide_needle"], v(s, full)
    C = next(c for c in cands if v(s, c) >= keep * v(s, top))
    reach_ok, gain_ok = v(s, top) >= reach * best, v(s, top) - base >= gain
    return {"summary": s, "C": C, "at_top": {a: v(a, top) for a in ("rec", "rot")}, "one_stage_rec": base, "all_blocks": best,
            "reach_ok": reach_ok, "gain_ok": gain_ok, "go": reach_ok and gain_ok}
