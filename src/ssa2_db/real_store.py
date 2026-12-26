"""SSA2 step 3 (roadmap stage E3, research/PREREG_DB51.md): a real KV store for far tokens.

latent_store.py simulates SSA2 on top of the full exact HF cache. Here the store keeps on the device, for far
tokens, only:
  - the codes of the cross-layer latent: z_k, z_v [L, r] (one code per token for all layers of a group),
  - the block summaries used for selection (Arm.summary): rec = per block and layer the mean / per-dim variance of
    the reconstructed pre-RoPE keys; rot = the same on the stored keys after RoPE, scored with the post-RoPE query
    (the geometry attention uses; both modes); lat = per block the mean / per-coordinate variance of z_k; raw = the same as
    rec on exact keys (exact mode only),
and, exactly, the sink and a short buffer of recent tokens (window + current chunk). Every attention call
scores the committed full blocks, takes the top blocks per query head, decompresses only the union of the
selected blocks (codes -> pre-RoPE keys / values of this layer, RoPE at their positions) and runs the exact
softmax over [window | sink | selected far tokens]. Outputs equal latent_store.ssa2_attend with the same arm
(audited: .local-tools/audit/audit_real_store.py).

Modes:
  latent  far tokens as codes of a LatentBasis (SSA2)
  exact   far tokens as exact pre-RoPE rows (the raw-ssa baseline with a real exact cache)
  code    far tokens as packed quantized codes (code_store.PackedCode: plain K/V quantization, per-layer or
          cross-layer transform coding, roadmap stage E5-1); summaries rec / rot
sum8=True keeps the rot summaries in 8 bits: one fp16 scale per (layer, KV head, block) for the mean and the variance.
Summary quest (baseline, Quest 2406.10774): per block the per-dim min / max of the stored keys after RoPE; a block scores
sum_i max(q_i min_i, q_i max_i), the upper bound of its logits. Only Quest's selection rule, with our budget and window.
cache=True (select "ssa"): the blocks read by the last step are kept decoded (store dtype) and only new ones are
decompressed. Committed blocks never change, so the outputs do not depend on what was in the cache; it holds one union per
layer, at most Hq * n_select blocks.
recon=PackedCode (exact mode): far rows are passed through the code before they are stored, i.e. the quality of reading
everything from a code at the cost of an exact store (no memory is saved: for answers only, not for time or memory).
fast=True (select "ssa", chunks of more than one query): the same blocks and the same weights, but the products with the
keys and values of the union are taken in the store dtype and only the selected blocks reach the softmax (_attend_fast);
for the full path on long prompts, where the union of a chunk is most of the store.
prefill_tile=T >= 1 (select "ssa", flat, chunks of more than one query): _attend_prefill, a prefill whose chunk may be longer
than the window. A chunk cannot be read from the code before it is committed (an "all" code needs every layer of a token),
so every query sees exactly the whole chunk up to itself; the committed store is read as in decoding. T consecutive queries
(a tile) share one selection (per query head the top blocks by the largest SSA score of its queries) and one window start
(the tile's first query a: exact zone (a - W, t], far blocks end <= a - W). T = 1 and a chunk <= W: the same blocks and
weights as the plain path. Memory is bounded: scores / gathered keys in pieces of at most prefill_elems entries, the union
of a chunk decoded in parts of prefill_part tokens, merged with an online softmax.
Selection:
  ssa     SSA block selection (top n_select blocks per query head), every block scored ("flat")
  tree    the same SSA score over a tree of summaries (roadmap stage E4, research/PREREG_DB52.md): nodes of
          fanout F over blocks (F blocks, F^2 blocks, ...) carry the mean / per-dim variance of all their tokens,
          composed exactly from the children (equal sizes: mean of means; mean of (var + mean^2) - mean^2).
          A beam search from the coarsest level with at most F * beam nodes keeps `beam` nodes per query head
          and level; the final level scores blocks and takes the top n_select. Blocks / nodes past the last
          complete parent are always candidates. With an unbounded beam the result is the flat selection.
  two     two-stage (research/PREREG_DB53.md): the flat score keeps `cand` blocks per query head; these are
          decompressed and ranked by their exact attention mass (log-sum-exp of the post-RoPE logits of the block's
          far tokens); the top n_select are read. cand = n_select gives the flat selection.
  all     full decompression: every committed far token, decompressed in slices with an online softmax
          (the comparison of the E3 time gate)
keep_exact (latent mode, a diagnostic, not a method): far keys ("k") and / or values ("v") are also kept exactly and
read exactly, so the loss of the other one is measured alone.
A store can also take tokens computed outside it (ingest: a dense prefill's pre-RoPE keys / values).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .latent_store import LatentBasis


class RealStore:
    PDEC = 1 << 15          # far tokens decoded per piece in the prefill tiles (ERR-025)

    def __init__(self, n_layers: int, n_kv: int, head_dim: int, n_q: int, mode: str, basis: LatentBasis | None,
                 summaries: tuple = ("rec",), window: int = 128, sink: int = 4, block: int = 16, n_select: int = 32,
                 capacity: int = 1 << 16, device=None, dtype=torch.float16, rotary=None, slice_tokens: int = 1 << 16,
                 tree: bool = False, fanout: int = 16, beam: int = 32, cand: int = 0,
                 keep_exact: tuple = (), code=None, sum8: bool = False, cache: bool = False, recon=None,
                 fast: bool = False, prefill_tile: int = 0, prefill_elems: int = 1 << 26, prefill_part: int = 1 << 18):
        self.fast, self._top = fast, None
        # chunked prefill of more than one query (roadmap E6, PLAN_E6 s. 4 item 2a): see _attend_prefill
        self.ptile, self.pelems, self.ppart = prefill_tile, prefill_elems, prefill_part
        self.punion = [0, 0, 0]                    # chunks of more than one query: [union blocks decoded, committed blocks, calls]
        self.force = None                          # bool [NL, Hkv, capB]: blocks always read (ShadowKV outliers, xkv_code)
        assert mode in ("latent", "exact", "code"), mode
        assert (code is not None) == (mode == "code"), "a code store needs a PackedCode"
        assert not sum8 or (tuple(summaries) == ("rot",) and not tree), "8-bit summaries: rot, flat selection"
        assert (basis is not None) == (mode == "latent"), "a latent store needs a basis, an exact store none"
        assert all(s in ("rec", "lat", "raw", "rot", "quest", "mark") for s in summaries), summaries
        assert not ({"quest", "mark"} & set(summaries)) or not tree, "quest / mark: flat selection only"
        assert recon is None or mode == "exact", "recon fills an exact store"
        assert mode == "latent" or set(summaries) <= {"raw", "rot", "quest", "mark"}, "an exact store routes on raw / rot summaries"
        assert mode == "exact" or "raw" not in summaries, "a latent store has no exact keys for raw summaries"
        assert mode != "code" or set(summaries) <= {"rec", "rot", "quest", "mark"}, "a code store routes on rec / rot summaries"
        self.code, self.sum8, self.cache, self.recon = code, sum8, cache, recon
        self.hot, self.hits = [None] * n_layers, [0, 0]           # cache: (blocks, keys, values) per layer; [found, read]
        self.NL, self.Hkv, self.D, self.Hq = n_layers, n_kv, head_dim, n_q
        self.G, self.KVD = n_q // n_kv, n_kv * head_dim
        self.DK = n_layers * self.KVD
        self.mode, self.basis, self.summaries = mode, basis, tuple(summaries)
        self.W, self.S, self.BLK, self.K = window, sink, block, n_select
        self.dev, self.dtype, self.rotary, self.slice = device, dtype, rotary, slice_tokens
        self.cap = capacity
        capB = capacity // block
        if mode == "latent":
            self.r = basis.n * basis.width * len(basis.U["k"])
            self.zk = torch.empty(capacity, self.r, dtype=dtype, device=device)
            self.zv = torch.empty(capacity, self.r, dtype=dtype, device=device)
            # per-layer decoders (sv folded in, store dtype: fp16 tensor cores on GPU) and float32 means:
            # x^_l = mu_l + z_g @ Dl
            self.dec, self.mu = {}, {}
            for t in "kv":
                self.dec[t], self.mu[t] = [], []
                for l in range(n_layers):
                    g, o = divmod(l, basis.n)
                    cols = slice(o * self.KVD, (o + 1) * self.KVD)
                    sv = basis.sv[t][l * self.KVD:(l + 1) * self.KVD]
                    self.dec[t].append((basis.decoder(t, g)[:, cols].float() * sv).to(device, dtype).contiguous())
                    self.mu[t].append(basis.mu[t][l * self.KVD:(l + 1) * self.KVD].float().to(device))
        self.exact_t = tuple("kv") if mode == "exact" else tuple(keep_exact)
        if "k" in self.exact_t:
            self.xk = torch.empty(capacity, self.DK, dtype=dtype, device=device)
        if "v" in self.exact_t:
            self.xv = torch.empty(capacity, self.DK, dtype=dtype, device=device)
        if {"rec", "raw"} & set(self.summaries):
            self.bmean = torch.empty(n_layers, n_kv, capB, head_dim, dtype=dtype, device=device)
            self.bvar = torch.empty(n_layers, n_kv, capB, head_dim, dtype=dtype, device=device)
        if {"rot", "mark"} & set(self.summaries):
            self.rmean = torch.empty(n_layers, n_kv, capB, head_dim, dtype=torch.int8 if sum8 else dtype, device=device)
            self.rvar = torch.empty(n_layers, n_kv, capB, head_dim, dtype=torch.uint8 if sum8 else dtype, device=device)
            if sum8:
                self.rscale = torch.empty(2, n_layers, n_kv, capB, dtype=dtype, device=device)
        if "quest" in self.summaries:
            self.qmin = torch.empty(n_layers, n_kv, capB, head_dim, dtype=dtype, device=device)
            self.qmax = torch.empty(n_layers, n_kv, capB, head_dim, dtype=dtype, device=device)
        if "lat" in self.summaries:
            self.zmean = torch.empty(capB, self.r, dtype=dtype, device=device)
            self.zvar = torch.empty(capB, self.r, dtype=dtype, device=device)
        # tree levels 1.. over the blocks (float32): rec / raw [NL, Hkv, N_l, D]; lat [N_l, r]
        self.tree, self.F, self.beam = tree, fanout, beam
        self.cand = cand or n_select               # two-stage: blocks per query head kept by the first stage
        self.lev = {s: {} for s in self.summaries}
        if tree:
            lvl, n_ = 1, capB // fanout
            while n_ >= 1:
                for s in self.summaries:
                    shape = (n_layers, n_kv, n_, head_dim) if s != "lat" else (n_, self.r)
                    self.lev[s][lvl] = (torch.zeros(shape, device=device), torch.zeros(shape, device=device))
                lvl, n_ = lvl + 1, n_ // fanout
        self.n_levels = max((len(v) for v in self.lev.values()), default=0)
        self.scored = [0, 0]                       # [summaries scored per (query head, query), selections]
        self.union = [0, 0, 0]                     # two-stage: [blocks with keys decoded, with values, attention calls]
        self.track_recall = False
        self.recall = [0, 0]                       # [tree-selected blocks also in the flat top-K, flat top-K blocks]
        self.summary = self.summaries[0]
        self.select = "ssa"
        self.committed = 0
        self.npos = torch.empty(0, dtype=torch.long, device=device)            # exact buffer: positions
        self.nk = [torch.empty(n_kv, 0, head_dim, dtype=dtype, device=device) for _ in range(n_layers)]  # pre-RoPE
        self.nv = [torch.empty(n_kv, 0, head_dim, dtype=dtype, device=device) for _ in range(n_layers)]
        self.pending = [None] * n_layers

    # ------------------------------------------------------------ memory accounting
    def far_bytes(self, summary: str | None = None, tokens: int | None = None) -> int:
        """Bytes of the far store (payload + the given summary) for `tokens` committed tokens."""
        L = self.committed if tokens is None else tokens
        es = torch.finfo(self.dtype).bits // 8
        per_tok = self.code.bytes_per_token if self.mode == "code" else (2 * self.r if self.mode == "latent" else 2 * self.DK) * es
        s = summary or self.summary
        per_blk = {"rec": 2 * self.DK, "raw": 2 * self.DK, "rot": 2 * self.DK, "quest": 2 * self.DK, "mark": self.DK,
                   "lat": 2 * self.r if self.mode == "latent" else 0}[s] * es
        if self.mode == "latent":
            per_tok += len(self.exact_t) * self.DK * es
        if self.sum8:
            per_blk = 2 * self.DK + 2 * self.NL * self.Hkv * es
        return L * per_tok + (L // self.BLK) * per_blk

    def exact_bytes(self) -> int:
        es = torch.finfo(self.dtype).bits // 8
        return 2 * self.NL * self.KVD * int(self.npos.numel()) * es

    # ------------------------------------------------------------ helpers
    def _rope(self, x: Tensor, pos: Tensor) -> Tensor:
        """x [Hkv, T, D] pre-RoPE (float) at positions pos [T] -> post-RoPE (float)."""
        cos, sin = self.rotary(x.new_zeros(1, 1, 1, dtype=torch.float32), pos.view(1, -1))
        cos, sin = cos[0].float().to(x.device), sin[0].float().to(x.device)               # [T, D]; rotary may sit on another card
        a, b = x.chunk(2, -1)
        return x * cos + torch.cat((-b, a), -1) * sin

    def _decode(self, t: str, layer: int, tok: Tensor) -> Tensor:
        """Far tokens tok [T] -> pre-RoPE keys (t='k') / values (t='v') of `layer`, float [Hkv, T, D]."""
        if self.mode == "code":
            x = self.code.read(t, layer, tok)
        elif t not in self.exact_t:
            g = layer // self.basis.n
            rg = self.basis.n * self.basis.width
            z = (self.zk if t == "k" else self.zv)[tok, g * rg:(g + 1) * rg]
            x = (z @ self.dec[t][layer]).float() + self.mu[t][layer]
        else:
            x = (self.xk if t == "k" else self.xv)[tok, layer * self.KVD:(layer + 1) * self.KVD].float()
        return x.view(-1, self.Hkv, self.D).transpose(0, 1)

    def _put_rot(self, l: int, b0: int, b1: int, kb: Tensor):
        """Post-RoPE summaries of blocks [b0, b1) of layer l from their keys kb [Hkv, b1 - b0, BLK, D]."""
        m, v = kb.mean(2), kb.var(2, unbiased=False)
        if self.sum8:
            sm = (m.abs().amax(-1) / 127).clamp_min(1e-4).to(self.dtype)
            sv = (v.amax(-1) / 255).clamp_min(1e-4).to(self.dtype)
            self.rscale[0, l, :, b0:b1], self.rscale[1, l, :, b0:b1] = sm, sv
            m = (m / sm.float().unsqueeze(-1)).round().clamp(-127, 127)
            v = (v / sv.float().unsqueeze(-1)).round().clamp(0, 255)
        self.rmean[l, :, b0:b1] = m.to(self.rmean.dtype)
        self.rvar[l, :, b0:b1] = v.to(self.rvar.dtype)

    def _block_stats(self, b0: int, b1: int):
        """Summaries of full blocks [b0, b1) from the stored payload."""
        if b1 <= b0:
            return
        tok = torch.arange(b0 * self.BLK, b1 * self.BLK, device=self.dev)
        pre, rot, quest = bool({"rec", "raw"} & set(self.summaries)), bool({"rot", "mark"} & set(self.summaries)), "quest" in self.summaries
        for l in range(self.NL if pre or rot or quest else 0):
            k = self._decode("k", l, tok)
            if pre:
                kb = k.view(self.Hkv, b1 - b0, self.BLK, self.D)
                self.bmean[l, :, b0:b1] = kb.mean(2).to(self.dtype)
                self.bvar[l, :, b0:b1] = kb.var(2, unbiased=False).to(self.dtype)
            if rot or quest:
                kr = self._rope(k, tok).view(self.Hkv, b1 - b0, self.BLK, self.D)
            if rot:
                self._put_rot(l, b0, b1, kr)
            if quest:
                self.qmin[l, :, b0:b1], self.qmax[l, :, b0:b1] = kr.amin(2).to(self.dtype), kr.amax(2).to(self.dtype)
        if "lat" in self.summaries:
            z = self.zk[tok].float().view(b1 - b0, self.BLK, self.r)
            self.zmean[b0:b1] = z.mean(1).to(self.dtype)
            self.zvar[b0:b1] = z.var(1, unbiased=False).to(self.dtype)
        self._update_levels(b0, b1)

    # ------------------------------------------------------------ tree of summaries (E4)
    def _level(self, s: str, lvl: int):
        """(mean, var) of summary s at level lvl (0 = blocks): rec / raw [NL, Hkv, N, D], lat [N, r]."""
        if lvl == 0:
            if s in ("rot", "mark"):
                return self.rmean, self.rvar
            if s == "quest":
                return self.qmin, self.qmax
            return (self.bmean, self.bvar) if s in ("rec", "raw") else (self.zmean, self.zvar)
        return self.lev[s][lvl]

    def _update_levels(self, b0: int, b1: int):
        """Recompute the tree nodes completed by the new full blocks [b0, b1) (all levels, bottom-up)."""
        if not self.tree or b1 <= b0:
            return
        F = self.F
        for s in self.summaries:
            lo, hi = b0, b1
            for lvl in range(1, len(self.lev[s]) + 1):
                j0, j1 = lo // F, hi // F                      # nodes whose last child lies in [lo, hi)
                if j1 <= j0:
                    break
                cm, cv = self._level(s, lvl - 1)
                pm, pv = self.lev[s][lvl]
                per_node = F * (self.NL * self.Hkv * self.D if s != "lat" else self.r)
                step = max(1, (1 << 24) // per_node)          # nodes per batch: <= 16M floats per temporary
                for a in range(j0, j1, step):
                    b = min(j1, a + step)
                    if s != "lat":
                        m = cm[:, :, a * F:b * F].float().unflatten(2, (b - a, F))
                        v = cv[:, :, a * F:b * F].float().unflatten(2, (b - a, F))
                        mean = m.mean(3)
                        pm[:, :, a:b] = mean
                        pv[:, :, a:b] = ((v + m * m).mean(3) - mean * mean).clamp_min(0)
                    else:
                        m = cm[a * F:b * F].float().unflatten(0, (b - a, F))
                        v = cv[a * F:b * F].float().unflatten(0, (b - a, F))
                        mean = m.mean(1)
                        pm[a:b] = mean
                        pv[a:b] = ((v + m * m).mean(1) - mean * mean).clamp_min(0)
                lo, hi = j0, j1

    def _query_feats(self, layer: int, q: Tensor, t: Tensor):
        """Pre-RoPE queries [Hkv, G, n, D] at positions t [n, 1] -> (query vector in summary coordinates, group
        column slice or None)."""
        if self.summary in ("rot", "quest", "mark"):
            return self._rope(q.flatten(0, 1), t[:, 0]).view(q.shape), None
        if self.summary in ("rec", "raw"):
            return q, None
        g, qt = self.basis.q_tilde(layer, q[None])
        rg = self.basis.n * self.basis.width
        return qt[0], slice(g * rg, (g + 1) * rg)

    def _node_scores(self, layer: int, qf: Tensor, cols, lvl: int, idx: Tensor | None, N: int = 0) -> Tensor:
        """SSA scores of nodes at level lvl: the first N nodes (idx None) -> [Hkv, G, n, N];
        idx [Hkv, G, n, M] -> [Hkv, G, n, M]."""
        D = self.D
        m, v = self._level(self.summary, lvl)
        if self.summary != "lat":
            m, v = m[layer], v[layer]                                                      # [Hkv, cap, D]
            if idx is None:
                m, v = m[:, :N], v[:, :N]
                if self.summary == "mark":                                                 # ShadowKV landmark: q . mean
                    return torch.einsum("hgtd,hnd->hgtn", qf, m.float()) / math.sqrt(D)
                if self.summary == "quest":                                                # min / max of the keys
                    return (torch.einsum("hgtd,hnd->hgtn", qf.clamp(max=0), m.float())
                            + torch.einsum("hgtd,hnd->hgtn", qf.clamp(min=0), v.float())) / math.sqrt(D)
                if self.sum8:                                                              # scales [Hkv, 1, 1, N]
                    sm, sv = (self.rscale[i, layer, :, :N].float()[:, None, None] for i in (0, 1))
                    return (torch.einsum("hgtd,hnd->hgtn", qf, m.float()) * sm / math.sqrt(D)
                            + torch.einsum("hgtd,hnd->hgtn", qf * qf, v.float()) * sv / (2 * D))
                return (torch.einsum("hgtd,hnd->hgtn", qf, m.float()) / math.sqrt(D)
                        + torch.einsum("hgtd,hnd->hgtn", qf * qf, v.float()) / (2 * D))
            h = torch.arange(m.shape[0], device=idx.device).view(-1, 1, 1, 1)
            mm, vv = m[h, idx].float(), v[h, idx].float()                                  # [Hkv, G, n, M, D]
        else:
            m, v = m[:, cols], v[:, cols]                                                  # [cap, rg]
            if idx is None:
                m, v = m[:N], v[:N]
                return (torch.einsum("hgtr,nr->hgtn", qf, m.float()) / math.sqrt(D)
                        + torch.einsum("hgtr,nr->hgtn", qf * qf, v.float()) / (2 * D))
            mm, vv = m[idx].float(), v[idx].float()                                        # [Hkv, G, n, M, rg]
        return ((qf.unsqueeze(-2) * mm).sum(-1) / math.sqrt(D)
                + (qf * qf).unsqueeze(-2).mul(vv).sum(-1) / (2 * D))

    def tree_count(self, NB: int) -> int:
        """Summaries scored per (query head, query) by the tree selection with NB committed blocks."""
        F, M = self.F, self.beam
        sizes = [NB]
        while sizes[-1] // F >= 1 and len(sizes) <= self.n_levels:
            sizes.append(sizes[-1] // F)
        if NB <= F * M or len(sizes) == 1:
            return NB
        s = next((i for i in range(1, len(sizes)) if sizes[i] <= F * M), len(sizes) - 1)
        count, keep = sizes[s], min(M, sizes[s])
        for lvl in range(s - 1, -1, -1):
            c = keep * F + (sizes[lvl] - sizes[lvl + 1] * F)
            count += c
            keep = min(M, c)
        return count

    def _select(self, layer: int, q: Tensor, NB: int, t: Tensor) -> Tensor:
        """Block selection for pre-RoPE queries q [Hkv, G, n, D] at positions t [n, 1] -> bool [Hq, n, NB]
        (select "two": the candidates of the first stage)."""
        Hkv, G, n, _ = q.shape
        W, BLK, K, F, M = self.W, self.BLK, self.K, self.F, self.beam
        dev = q.device
        plain = self.select in ("ssa", "two")
        if self.select == "two":
            K = max(K, self.cand)
        qf, cols = self._query_feats(layer, q, t)
        lim = (t - W + 1).view(1, 1, n, 1)                          # a block is eligible if its end < lim
        flat = None
        if plain or self.track_recall or NB <= F * M or self.n_levels == 0:
            sc = self._node_scores(layer, qf, cols, 0, None, NB)                          # [Hkv, G, n, NB]
            blk_end = torch.arange(NB, device=dev) * BLK + BLK - 1
            sc = sc.masked_fill(~(blk_end.view(1, 1, 1, -1) < lim), -torch.inf)
            top = sc.topk(min(K, NB), dim=-1)
            self._top = top
            flat = torch.zeros(sc.shape, dtype=torch.bool, device=dev).scatter_(-1, top.indices, torch.isfinite(top.values))
            if self.force is not None:                                                    # outlier blocks: always read
                assert not self.fast, "forced blocks need the plain path"
                flat |= self.force[layer, :, :NB].view(Hkv, 1, 1, NB) & (blk_end.view(1, 1, 1, -1) < lim)
            flat = flat.flatten(0, 1)
            if plain or NB <= F * M or self.n_levels == 0:
                self.scored[0] += NB
                self.scored[1] += 1
                return flat
        sizes = [NB]
        while sizes[-1] // F >= 1 and len(sizes) <= self.n_levels:
            sizes.append(sizes[-1] // F)
        s = next((i for i in range(1, len(sizes)) if sizes[i] <= F * M), len(sizes) - 1)
        span = lambda lvl: F ** lvl * BLK                            # tokens per node at a level
        sc = self._node_scores(layer, qf, cols, s, None, sizes[s])                        # [Hkv, G, n, N_s]
        first_end = torch.arange(sizes[s], device=dev) * span(s) + BLK - 1             # end of a node's first block
        sc = sc.masked_fill(~(first_end.view(1, 1, 1, -1) < lim), -torch.inf)
        count = sizes[s]
        idx = sc.topk(min(M, sizes[s]), dim=-1).indices                                 # [Hkv, G, n, m]
        for lvl in range(s - 1, -1, -1):
            child = (idx.unsqueeze(-1) * F + torch.arange(F, device=dev)).flatten(-2)
            rem = torch.arange(sizes[lvl + 1] * F, sizes[lvl], device=dev)
            cand = torch.cat([child, rem.view(1, 1, 1, -1).expand(Hkv, G, n, -1)], -1) if rem.numel() else child
            sc = self._node_scores(layer, qf, cols, lvl, cand)
            sc = sc.masked_fill(~(cand * span(lvl) + BLK - 1 < lim), -torch.inf)
            count += cand.shape[-1]
            if lvl > 0:
                idx = cand.gather(-1, sc.topk(min(M, cand.shape[-1]), dim=-1).indices)
        top = sc.topk(min(K, cand.shape[-1]), dim=-1)
        blocks = cand.gather(-1, top.indices)
        sel = torch.zeros(Hkv, G, n, NB, dtype=torch.bool, device=dev).scatter_(-1, blocks, torch.isfinite(top.values))
        sel = sel.flatten(0, 1)
        self.scored[0] += count
        self.scored[1] += 1
        if flat is not None:
            self.recall[0] += int((sel & flat).sum())
            self.recall[1] += int(flat.sum())
        return sel

    # ------------------------------------------------------------ attention and commit
    def attend(self, layer: int, qpre: Tensor, kpre: Tensor, v: Tensor, pos0: int) -> Tensor:
        """One chunk of one layer: qpre [Hq, n, D], kpre / v [Hkv, n, D] (pre-RoPE, this chunk) -> [n, Hq, D]."""
        Hq, n, D = qpre.shape
        Hkv, G, W, S, BLK = self.Hkv, self.G, self.W, self.S, self.BLK
        dev = qpre.device
        assert pos0 == self.committed, (pos0, self.committed)
        self.pending[layer] = (kpre, v)
        chunk_pos = torch.arange(pos0, pos0 + n, device=dev)
        if layer == 0:
            self.npos = torch.cat([self.npos, chunk_pos])
        self.nk[layer] = torch.cat([self.nk[layer], kpre.to(self.dtype)], 1)
        self.nv[layer] = torch.cat([self.nv[layer], v.to(self.dtype)], 1)
        if self.ptile and n > 1:
            return self._attend_prefill(layer, qpre, pos0)
        t = chunk_pos.view(-1, 1)
        qrope = self._rope(qpre.float(), chunk_pos)                                       # [Hq, n, D]
        qg = qrope.view(Hkv, G, n, D)
        # exact zone: sink + recent window (+ this chunk)
        npos = self.npos.view(1, -1)
        near_ok = (npos <= t) & ((npos > t - W) | (npos < S))                             # [n, m]
        kn = self._rope(self.nk[layer].float(), self.npos)
        ln = torch.einsum("hgtd,hkd->hgtk", qg, kn) / math.sqrt(D)
        ln = ln.masked_fill(~near_ok.view(1, 1, n, -1), -torch.inf)
        vn = self.nv[layer].float()
        hi = pos0 + n - 1 - W + 1                                                         # far tokens: j < hi
        if self.select == "all":
            return self._attend_all(layer, qg, ln, vn, t, min(hi, self.committed))
        NB = self.committed // BLK
        lf = vf = None
        if NB > 0 and self.K > 0:
            with torch.no_grad():
                sel = self._select(layer, qpre.float().view(Hkv, G, n, D), NB, t)         # [Hq, n, NB]
            ub = sel.any(1).any(0).nonzero().flatten()                                    # union of selected blocks
            if n > 1:
                self.punion = [self.punion[0] + ub.numel(), self.punion[1] + NB, self.punion[2] + 1]
            if ub.numel() and self.fast and n > 1 and self.select == "ssa":
                return self._attend_fast(layer, qg, ln, vn, ub, NB)
            if ub.numel():
                tok = (ub.view(-1, 1) * BLK + torch.arange(BLK, device=dev)).flatten()     # [U*BLK]
                far_ok = sel[..., ub].repeat_interleave(BLK, -1)                          # [Hq, n, U*BLK]
                far_ok = far_ok & ((tok.view(1, -1) >= S) & (tok.view(1, -1) <= t - W)).view(1, n, -1)
                hot = self.cache and self.select == "ssa"
                if hot:
                    kf, vf = self._read_blocks(layer, ub)
                else:
                    kf = self._rope(self._decode("k", layer, tok), tok)
                lf = torch.einsum("hgtd,hkd->hgtk", qg, kf) / math.sqrt(D)
                lf = lf.masked_fill(~far_ok.view(Hkv, G, n, -1), -torch.inf)
                if self.select == "two":                                                  # second stage: exact mass
                    mass = torch.logsumexp(lf.unflatten(-1, (-1, BLK)), -1)               # [Hkv, G, n, U]
                    top = mass.topk(min(self.K, mass.shape[-1]), dim=-1)
                    keep = torch.zeros(mass.shape, dtype=torch.bool, device=dev).scatter_(
                        -1, top.indices, torch.isfinite(top.values))
                    lf = lf.masked_fill(~keep.repeat_interleave(BLK, -1), -torch.inf)
                    cols = keep.flatten(0, 2).any(0).repeat_interleave(BLK)               # values: only what is read
                    self.union = [self.union[0] + ub.numel(), self.union[1] + int(cols.sum()) // BLK, self.union[2] + 1]
                    lf, tok = lf[..., cols], tok[cols]
                if not hot:
                    vf = self._decode("v", layer, tok)
        if lf is None:
            w = torch.softmax(ln, -1)
            out = torch.einsum("hgtk,hkd->hgtd", w, vn)
        else:
            w = torch.softmax(torch.cat([ln, lf], -1), -1)
            m = ln.shape[-1]
            out = torch.einsum("hgtk,hkd->hgtd", w[..., :m], vn) + torch.einsum("hgtk,hkd->hgtd", w[..., m:], vf)
        return out.reshape(Hq, n, D).transpose(0, 1)

    def _attend_fast(self, layer: int, qg: Tensor, ln: Tensor, vn: Tensor, ub: Tensor, NB: int) -> Tensor:
        """Attention over the exact zone (logits ln, values vn) and the selected blocks (self._top of the last selection;
        ub is their union): far logits and far outputs are products in the store dtype, the softmax is float32."""
        Hkv, G, n, D = qg.shape
        BLK, U, dt, dev = self.BLK, len(ub), self.dtype, qg.device
        tok = (ub.view(-1, 1) * BLK + torch.arange(BLK, device=dev)).flatten()
        kf, vf = (torch.empty(Hkv, len(tok), D, dtype=dt, device=dev) for _ in "kv")
        for s in range(0, len(tok), 1 << 15):
            p = tok[s:s + (1 << 15)]
            kf[:, s:s + len(p)] = self._rope(self._decode("k", layer, p), p).to(dt)
            vf[:, s:s + len(p)] = self._decode("v", layer, p).to(dt)
        ids, ok = self._top.indices, torch.isfinite(self._top.values)                     # [Hkv, G, n, K]
        at = torch.zeros(NB, dtype=torch.long, device=dev)
        at[ub] = torch.arange(U, device=dev)
        at = at[ids].unsqueeze(-1).expand(-1, -1, -1, -1, BLK)                           # places in the union (0 if not ok)
        lf = torch.matmul((qg / math.sqrt(D)).to(dt).flatten(1, 2), kf.transpose(1, 2)).view(Hkv, G, n, U, BLK)
        lf = lf.gather(3, at).float()                                                     # [Hkv, G, n, K, BLK]
        ok = ok.unsqueeze(-1) & (ids.unsqueeze(-1) * BLK + torch.arange(BLK, device=dev) >= self.S)
        w = torch.softmax(torch.cat([ln, lf.masked_fill(~ok, -torch.inf).flatten(-2)], -1), -1)
        m = ln.shape[-1]
        wf = torch.zeros(Hkv, G, n, U, BLK, dtype=dt, device=dev)
        wf.scatter_add_(3, at, w[..., m:].unflatten(-1, (-1, BLK)).to(dt))              # add: places of not-ok blocks repeat
        out = torch.einsum("hgtk,hkd->hgtd", w[..., :m], vn) + torch.matmul(wf.view(Hkv, G * n, -1), vf).view(Hkv, G, n, D).float()
        return out.reshape(Hkv * G, n, D).transpose(0, 1)

    def _prefill_select(self, layer: int, qp: Tensor, pos: Tensor, NB: int):
        """Tile selection for pre-RoPE queries qp [Hkv, G, n, D] at positions pos [n]: per tile of T queries and query
        head the top-K committed blocks by the largest SSA score of the tile's queries; a block is eligible if it ends at
        or before a - W (a: the tile's first position). -> (ids [Hkv, G, nt, K'], ok [Hkv, G, nt, K'])."""
        Hkv, G, n, D = qp.shape
        T, W, BLK = self.ptile, self.W, self.BLK
        nt = -(-n // T)
        dev = qp.device
        blk_end = torch.arange(NB, device=dev) * BLK + BLK - 1
        per = max(1, self.pelems // (Hkv * G * NB))                                    # tiles per piece
        ids, oks = [], []
        for a in range(0, nt, per):
            b = min(nt, a + per)
            acc = None
            for j in range(T):
                qi = torch.arange(a, b, device=dev) * T + j
                valid = qi < n
                qi = qi.clamp(max=n - 1)
                qf, cols = self._query_feats(layer, qp[:, :, qi], pos[qi].view(-1, 1))
                sc = self._node_scores(layer, qf, cols, 0, None, NB)                    # [Hkv, G, b - a, NB]
                sc = sc.masked_fill(~valid.view(1, 1, -1, 1), -torch.inf)
                acc = sc if acc is None else torch.maximum(acc, sc)
            anchor = pos[torch.arange(a, b, device=dev) * T]
            acc = acc.masked_fill(~(blk_end.view(1, 1, 1, -1) <= (anchor - W).view(1, 1, -1, 1)), -torch.inf)
            top = acc.topk(min(self.K, NB), dim=-1)
            ids.append(top.indices)
            oks.append(torch.isfinite(top.values))
        self.scored[0] += NB
        self.scored[1] += 1
        return torch.cat(ids, 2), torch.cat(oks, 2)

    def _attend_prefill(self, layer: int, qpre: Tensor, pos0: int) -> Tensor:
        """A chunk of n queries (pre-RoPE qpre [Hq, n, D]; its keys / values are already in the exact buffer) -> [n, Hq, D].
        Exact zone of a query at t in a tile starting at a: sink, (a - W, t] and the chunk up to t; far: the selected
        committed blocks of its tile. Products in the store dtype, softmax float32 (online over the far parts)."""
        assert self.select == "ssa" and not self.tree and self.force is None, "prefill tiles: flat SSA selection"
        Hq, n, D = qpre.shape
        Hkv, G, W, S, BLK, T = self.Hkv, self.G, self.W, self.S, self.BLK, self.ptile
        assert S <= BLK, "sink tokens lie in block 0"
        dev, dt = qpre.device, self.dtype
        sq = 1 / math.sqrt(D)
        pos = torch.arange(pos0, pos0 + n, device=dev)
        anchor = pos0 + torch.arange(n, device=dev) // T * T
        qg = self._rope(qpre.float(), pos).view(Hkv, G, n, D)
        NB = self.committed // BLK
        # exact zone: one pass, queries in pieces
        kn = self._rope(self.nk[layer].float(), self.npos).to(dt)                        # [Hkv, m, D]
        vn = self.nv[layer].to(dt)
        m_ = kn.shape[1]
        mx = torch.empty(Hkv, G, n, 1, device=dev)
        den, num = torch.empty_like(mx), torch.empty(Hkv, G, n, D, device=dev)
        per = max(1, self.pelems // (Hkv * G * m_))
        for s in range(0, n, per):
            e_ = min(n, s + per)
            t_, a_ = pos[s:e_].view(-1, 1), anchor[s:e_].view(-1, 1)
            ok = (self.npos <= t_) & ((self.npos > a_ - W) | (self.npos < S) | (self.npos >= pos0))   # [q, m]
            lg = torch.matmul((qg[:, :, s:e_] * sq).to(dt).flatten(1, 2), kn.transpose(1, 2)).view(Hkv, G, e_ - s, m_).float()
            lg = lg.masked_fill(~ok.view(1, 1, e_ - s, m_), -torch.inf)
            mx[:, :, s:e_] = lg.amax(-1, keepdim=True)                                    # finite: a query sees itself
            w = torch.exp(lg - mx[:, :, s:e_])
            den[:, :, s:e_] = w.sum(-1, keepdim=True)
            num[:, :, s:e_] = torch.matmul(w.to(dt).flatten(1, 2), vn).view(Hkv, G, e_ - s, D).float()
        if NB > 0 and self.K > 0:
            with torch.no_grad():
                ids, ok = self._prefill_select(layer, qpre.float().view(Hkv, G, n, D), pos, NB)   # [Hkv, G, nt, K']
            ub = ids[ok].unique()                                                          # sorted union
            self.punion = [self.punion[0] + len(ub), self.punion[1] + NB, self.punion[2] + 1]
            nt, Kp = ids.shape[2], ids.shape[3]
            pad = nt * T - n
            qt = torch.nn.functional.pad(qg * sq, (0, 0, 0, pad)).view(Hkv, G, nt, T, D).to(dt)
            loc = torch.full((NB,), -1, dtype=torch.long, device=dev)
            loc[ub] = torch.arange(len(ub), device=dev)
            in_blk = torch.arange(BLK, device=dev)
            mxp = torch.nn.functional.pad(mx, (0, 0, 0, pad)).view(Hkv, G, nt, T, 1)
            denp = torch.nn.functional.pad(den, (0, 0, 0, pad), value=1.0).view(Hkv, G, nt, T, 1)
            nump = torch.nn.functional.pad(num, (0, 0, 0, pad)).view(Hkv, G, nt, T, D)
            hidx = torch.arange(Hkv, device=dev).view(-1, 1, 1, 1)
            pb_n = max(1, self.ppart // BLK)                                               # union blocks per part
            per = max(1, self.pelems // (Hkv * G * Kp * BLK * max(T, D)))                  # tiles per piece
            for p0 in range(0, len(ub), pb_n):
                pb = ub[p0:p0 + pb_n]
                tok = (pb.view(-1, 1) * BLK + torch.arange(BLK, device=dev)).flatten()
                kf, vf = (torch.empty(Hkv, len(tok), D, dtype=dt, device=dev) for _ in "kv")
                for s in range(0, len(tok), self.PDEC):                                   # bounded float32 / unpack temporaries
                    p = tok[s:s + self.PDEC]
                    kf[:, s:s + len(p)] = self._rope(self._decode("k", layer, p), p).to(dt)
                    vf[:, s:s + len(p)] = self._decode("v", layer, p).to(dt)
                kf, vf = kf.view(Hkv, len(pb), BLK * D), vf.view(Hkv, len(pb), BLK * D)
                for a in range(0, nt, per):
                    b = min(nt, a + per)
                    sel = loc[ids[:, :, a:b]] - p0                                         # place in this part
                    inpart = ok[:, :, a:b] & (sel >= 0) & (sel < len(pb))
                    sel = sel.clamp(0, len(pb) - 1)
                    kb = kf[hidx, sel].view(Hkv, G, b - a, Kp * BLK, D)
                    lg = torch.matmul(qt[:, :, a:b], kb.transpose(-1, -2)).float()        # [Hkv, G, tiles, T, K' BLK]
                    m2 = (inpart.unsqueeze(-1) & ((ids[:, :, a:b] > 0).unsqueeze(-1) | (in_blk >= S))).flatten(-2)
                    lg = lg.masked_fill(~m2.unsqueeze(3), -torch.inf)
                    mo = mxp[:, :, a:b]
                    mn = torch.maximum(mo, lg.amax(-1, keepdim=True))                     # finite: mo is
                    w = torch.exp(lg - mn)
                    sc = torch.exp(mo - mn)
                    vb = vf[hidx, sel].view(Hkv, G, b - a, Kp * BLK, D)
                    denp[:, :, a:b] = denp[:, :, a:b] * sc + w.sum(-1, keepdim=True)
                    nump[:, :, a:b] = nump[:, :, a:b] * sc + torch.matmul(w.to(dt), vb).float()
                    mxp[:, :, a:b] = mn
            num, den = nump.view(Hkv, G, nt * T, D)[:, :, :n], denp.view(Hkv, G, nt * T, 1)[:, :, :n]
        out = num / den
        return out.reshape(Hq, n, D).transpose(0, 1)

    def _read_blocks(self, layer: int, ub: Tensor):
        """Keys after RoPE and values of the blocks ub (sorted) [Hkv, len(ub) * BLK, D]; only the blocks that the last
        read of this layer did not leave in the cache are decompressed."""
        U, BLK = len(ub), self.BLK
        old = self.hot[layer]
        hit = torch.zeros(U, dtype=torch.bool, device=ub.device)
        if old is not None:
            at = torch.searchsorted(old[0], ub).clamp(max=len(old[0]) - 1)
            hit = old[0][at] == ub
        new = (~hit).nonzero().flatten()
        kv = [torch.empty(self.Hkv, U, BLK, self.D, dtype=self.dtype, device=ub.device) for _ in "kv"]
        if len(new) < U:
            src, dst = at[hit], hit.nonzero().flatten()
            for x, o in zip(kv, old[1:]):
                x[:, dst] = o[:, src]
        if len(new):
            tok = (ub[new].view(-1, 1) * BLK + torch.arange(BLK, device=ub.device)).flatten()
            kv[0][:, new] = self._rope(self._decode("k", layer, tok), tok).view(self.Hkv, -1, BLK, self.D).to(self.dtype)
            kv[1][:, new] = self._decode("v", layer, tok).reshape(self.Hkv, -1, BLK, self.D).to(self.dtype)
        self.hot[layer] = (ub, *kv) if U <= self.Hq * self.K else None
        self.hits[0] += U - len(new)
        self.hits[1] += U
        return tuple(x.flatten(1, 2).float() for x in kv)

    def _attend_all(self, layer, qg, ln, vn, t, hi):
        """Full decompression of far tokens [S, hi) in slices, merged with an online softmax."""
        Hkv, G, n, D = qg.shape
        mx = ln.amax(-1, keepdim=True)
        mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
        e = torch.exp(ln - mx)
        den, num = e.sum(-1, keepdim=True), torch.einsum("hgtk,hkd->hgtd", e, vn)
        for s0 in range(self.S, hi, self.slice):
            tok = torch.arange(s0, min(hi, s0 + self.slice), device=qg.device)
            kf = self._rope(self._decode("k", layer, tok), tok)
            vf = self._decode("v", layer, tok)
            lf = torch.einsum("hgtd,hkd->hgtk", qg, kf) / math.sqrt(D)
            lf = lf.masked_fill(~(tok.view(1, -1) <= t - self.W).view(1, 1, n, -1), -torch.inf)
            m2 = torch.maximum(mx, lf.amax(-1, keepdim=True))
            m2 = torch.where(torch.isfinite(m2), m2, torch.zeros_like(m2))
            sc = torch.exp(mx - m2)
            ef = torch.exp(lf - m2)
            den = den * sc + ef.sum(-1, keepdim=True)
            num = num * sc + torch.einsum("hgtk,hkd->hgtd", ef, vf)
            mx = m2
        out = num / den
        return out.reshape(Hkv * G, n, D).transpose(0, 1)

    def commit(self):
        """After a chunk passed every layer: write its payload, finish block summaries, trim the exact buffer."""
        if self.pending[0] is None:
            return
        n = self.pending[0][0].shape[1]
        c0 = self.committed
        assert c0 + n <= self.cap, "store capacity exceeded"
        rows = {t: torch.cat([p[i].transpose(0, 1).reshape(n, self.KVD) for p in self.pending], dim=1)
                for i, t in enumerate("kv")}                                              # [n, NL*KVD] layer-major
        if self.recon is not None:
            rows = self.recon.roundtrip(rows)
        if self.mode == "latent":
            self.zk[c0:c0 + n] = self.basis.encode("k", rows["k"]).to(self.dtype)
            self.zv[c0:c0 + n] = self.basis.encode("v", rows["v"]).to(self.dtype)
        if self.mode == "code":
            self.code.write(c0, rows)
        for t in self.exact_t:
            (self.xk if t == "k" else self.xv)[c0:c0 + n] = rows[t].to(self.dtype)
        self.committed = c0 + n
        self._block_stats(c0 // self.BLK, self.committed // self.BLK)
        self.pending = [None] * self.NL
        keep = (self.npos < self.S) | (self.npos > self.committed - self.W)
        self.npos = self.npos[keep]
        self.nk = [x[:, keep] for x in self.nk]
        self.nv = [x[:, keep] for x in self.nv]

    # ------------------------------------------------------------ long contexts without a long prefill
    def tile_to(self, L: int):
        """Extend a store of L0 committed tokens (L0 a multiple of the block) to L tokens by repeating its far
        payload and summaries; the exact buffer (recent tokens) moves to the end. A device-memory and step-time
        fixture: the content of the repeated part is not a real long text."""
        L0 = self.committed
        assert L0 % self.BLK == 0 and L <= self.cap and L >= L0, (L0, L, self.cap)
        pay = ([self.zk, self.zv] if self.mode == "latent" else []) + [self.xk if t == "k" else self.xv for t in self.exact_t]
        pay += self.code.tensors() if self.mode == "code" else []
        for a in range(L0, L, 1 << 15):                              # in parts: no copy of the whole payload in memory
            b = min(L, a + (1 << 15))
            src = torch.arange(a, b, device=self.dev) % L0
            for x in pay:
                x[a:b] = x[src]
        self.hot = [None] * self.NL
        assert "quest" not in self.summaries, "tile_to does not rebuild quest summaries"
        NB0, NB = L0 // self.BLK, L // self.BLK
        bsrc = torch.arange(NB0, NB, device=self.dev) % NB0
        if {"rec", "raw"} & set(self.summaries):
            self.bmean[:, :, NB0:NB] = self.bmean[:, :, bsrc]
            self.bvar[:, :, NB0:NB] = self.bvar[:, :, bsrc]
        if {"rot", "mark"} & set(self.summaries):                     # depends on absolute positions: recompute
            for l in range(self.NL):
                for b0 in range(NB0, NB, 4096):
                    b1 = min(NB, b0 + 4096)
                    tok = torch.arange(b0 * self.BLK, b1 * self.BLK, device=self.dev)
                    self._put_rot(l, b0, b1, self._rope(self._decode("k", l, tok), tok).view(self.Hkv, b1 - b0, self.BLK, self.D))
        if "lat" in self.summaries:
            self.zmean[NB0:NB] = self.zmean[bsrc]
            self.zvar[NB0:NB] = self.zvar[bsrc]
        recent = self.npos >= self.S
        self.npos = torch.where(recent, self.npos + (L - L0), self.npos)
        self.committed = L
        self._update_levels(0, NB)

    # ------------------------------------------------------------ tokens from outside, state for paired arms
    def ingest(self, rows_k: Tensor, rows_v: Tensor):
        """Append n tokens computed outside the store (e.g. a dense prefill) at positions [committed, committed + n):
        rows [n, NL * KVD] pre-RoPE keys / values, layer-major. Same payload, summaries and exact buffer as if the
        tokens had passed attend + commit."""
        n = rows_k.shape[0]
        rows_k, rows_v = rows_k.to(self.dev), rows_v.to(self.dev)              # two GPUs: rows from any layer's card
        pos = torch.arange(self.committed, self.committed + n, device=self.dev)
        self.npos = torch.cat([self.npos, pos])
        for l in range(self.NL):
            k = rows_k[:, l * self.KVD:(l + 1) * self.KVD].reshape(n, self.Hkv, self.D).transpose(0, 1)
            v = rows_v[:, l * self.KVD:(l + 1) * self.KVD].reshape(n, self.Hkv, self.D).transpose(0, 1)
            self.nk[l] = torch.cat([self.nk[l], k.to(self.dtype)], 1)
            self.nv[l] = torch.cat([self.nv[l], v.to(self.dtype)], 1)
            self.pending[l] = (k, v)
        self.commit()

    def reset(self):
        """Empty the store (keeps the allocations)."""
        self.hot = [None] * self.NL
        self.committed = 0
        self.npos = self.npos[:0]
        self.nk = [x[:, :0] for x in self.nk]
        self.nv = [x[:, :0] for x in self.nv]
        self.pending = [None] * self.NL

    def snapshot(self) -> dict:
        """The state an arm may change: everything past `committed` is rewritten before it is read."""
        return {"committed": self.committed, "npos": self.npos.clone(), "nk": [x.clone() for x in self.nk],
                "nv": [x.clone() for x in self.nv]}

    def restore(self, snap: dict):
        self.hot = [None] * self.NL
        self.committed, self.npos = snap["committed"], snap["npos"].clone()
        self.nk, self.nv = [x.clone() for x in snap["nk"]], [x.clone() for x in snap["nv"]]
        self.pending = [None] * self.NL


BOUNDED_SDPA_ELEMS = 1 << 26          # score entries per SDPA call (fp32 worst case: 256 MiB per score tensor)


def blocked_sdpa(orig, query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False,
                 max_elems: int = BOUNDED_SDPA_ELEMS):
    """torch's scaled_dot_product_attention in blocks of query rows and of heads (one key/value-head group at a time), so
    no call builds more than max_elems scores: the math kernel (T4 has no flash kernel, a mask or GQA sends SDPA there)
    materialises [H, n, L] scores in fp32, which ran Qwen2.5-7B out of memory on cuda:1 (db62 v5, research/ERRORS.md
    ERR-019). Rows and heads of attention are independent, so the result is the same up to rounding. is_causal keeps
    SDPA's meaning (top-left: query row i sees keys 0..i)."""
    B, H, n, D = query.shape
    L, Hk = key.shape[-2], key.shape[1]
    if dropout_p or H * n * L <= max_elems:
        return orig(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale,
                    enable_gqa=enable_gqa)
    G = H // Hk                                                   # query heads per key/value head (1 without GQA)
    hb = G if Hk != H else min(H, 8, max(1, max_elems // L))   # heads per call
    qb = max(1, min(n, max_elems // (hb * L)))
    out = query.new_empty(B, H, n, value.shape[-1])
    for s in range(0, n, qb):
        e = min(n, s + qb)
        m = None
        if attn_mask is not None:
            m = attn_mask if attn_mask.shape[-2] == 1 else attn_mask[..., s:e, :]
        elif is_causal:
            m = torch.arange(s, e, device=query.device)[:, None] >= torch.arange(L, device=query.device)[None, :]
        for h0 in range(0, H, hb):
            h1 = min(H, h0 + hb)
            if Hk != H:                                           # GQA: this group's single key/value head, broadcast
                g = h0 // G
                k_, v_ = key[:, g:g + 1].expand(B, h1 - h0, L, D), value[:, g:g + 1].expand(B, h1 - h0, L, value.shape[-1])
            else:
                k_, v_ = key[:, h0:h1], value[:, h0:h1]
            mh = m if m is None or m.dim() < 3 or m.shape[-3] == 1 else m[..., h0:h1, :, :]
            out[:, h0:h1, s:e] = orig(query[:, h0:h1, s:e], k_, v_, attn_mask=mh, dropout_p=0.0, is_causal=False, scale=scale)
    return out


class bounded_sdpa:
    """Context: torch.nn.functional.scaled_dot_product_attention -> blocked_sdpa (HF's SDPA attention looks it up at
    each call). For the unpatched HF model on long inputs: dense prefill, the HF reference of the checks."""

    def __init__(self, max_elems: int = BOUNDED_SDPA_ELEMS):
        self.max_elems = max_elems

    def __enter__(self):
        import torch.nn.functional as F

        self.orig = F.scaled_dot_product_attention
        if getattr(self.orig, "_bounded", False):                 # nested: keep the outer one
            self.orig = None
            return self
        orig, me = self.orig, self.max_elems

        def f(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
            return blocked_sdpa(orig, query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa, me)

        f._bounded = True
        F.scaled_dot_product_attention = f
        return self

    def __exit__(self, *exc):
        import torch.nn.functional as F

        if self.orig is not None:
            F.scaled_dot_product_attention = self.orig
        return False


@torch.no_grad()
def dense_prefill_ingest(model, ids: Tensor, stores: list, chunk: int = 2048, keep_cache: bool = False):
    """Dense prefill of ids [1, P] with an unpatched HF model (its own cache, SDPA), in chunks; the pre-RoPE keys /
    values of every chunk (k_proj / v_proj outputs) are ingested into each store. The cache is dropped at the end, or
    returned (keep_cache). Layers may sit on several GPUs (device_map): rows are gathered on the stores' device."""
    from transformers import DynamicCache

    layers = model.model.layers
    cap = {}
    hooks = []
    for i, layer in enumerate(layers):
        hooks.append(layer.self_attn.k_proj.register_forward_hook(lambda m, a, o, i=i: cap.__setitem__(("k", i), o[0])))
        hooks.append(layer.self_attn.v_proj.register_forward_hook(lambda m, a, o, i=i: cap.__setitem__(("v", i), o[0])))
    cache = DynamicCache()
    try:
        for s in range(0, ids.shape[1], chunk):
            with bounded_sdpa():                                  # a chunk against a long cache: [H, chunk, L] scores
                model(input_ids=ids[:, s:s + chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
            dev = next((st.dev for st in stores if getattr(st, "dev", None) is not None), cap[("k", 0)].device)
            rk = torch.cat([cap[("k", i)].to(dev) for i in range(len(layers))], 1)
            rv = torch.cat([cap[("v", i)].to(dev) for i in range(len(layers))], 1)
            cap.clear()
            for st in stores:
                st.ingest(rk, rv)
    finally:
        for h in hooks:
            h.remove()
    return cache if keep_cache else None


def convert_qwen_to_real_store(model):
    """Patch every Qwen2 attention to RealStore.attend. The store is model.rstore (swap it to change arms).
    Two GPUs (roadmap E6b, research/PLAN_SCALE.md): the layers may be spread over cards (device_map), the store stays
    on one device (st.dev); each layer sends its chunk's q / k / v there and takes the output back. A one-sequence
    forward runs the layers one after another, so this moves only [H, n, D] per layer and loses no parallelism."""
    from types import MethodType

    for p in model.parameters():
        p.requires_grad_(False)
    for layer in model.model.layers:
        attn = layer.self_attn

        def forward(this, hidden_states, position_embeddings, attention_mask=None, past_key_values=None,
                    cache_position=None, **kwargs):
            st = this.rstore_owner.rstore
            B, n = hidden_states.shape[:2]
            assert B == 1, "the real store holds one sequence"
            shape = (n, -1, this.head_dim)
            qpre = this.q_proj(hidden_states[0]).view(shape).transpose(0, 1)
            kpre = this.k_proj(hidden_states[0]).view(shape).transpose(0, 1)
            v = this.v_proj(hidden_states[0]).view(shape).transpose(0, 1)
            if st.dev is not None and qpre.device != torch.device(st.dev):
                qpre, kpre, v = qpre.to(st.dev), kpre.to(st.dev), v.to(st.dev)
            out = st.attend(this.layer_idx, qpre, kpre, v, st.committed)
            out = out.to(hidden_states.device, hidden_states.dtype)
            return this.o_proj(out.reshape(1, n, -1)), None

        attn.forward = MethodType(forward, attn)
        object.__setattr__(attn, "rstore_owner", model)          # a plain reference, not a child module (no cycle)
    model.config.use_cache = False
    return model


@torch.no_grad()
def store_forward(model, ids: Tensor) -> Tensor:
    """One chunk through the patched model at the store's position; commits it. -> last logits [V] (float)."""
    st = model.rstore
    n = ids.shape[1]
    pos = torch.arange(st.committed, st.committed + n, device=ids.device).view(1, -1)
    # The patched attention masks by itself: hand the model a ready (empty) mask mapping so transformers never
    # builds a [n, n] mask from an offset cache_position (5.20 indexes past it on the second chunk, E-059).
    no_mask = {t: None for t in set(getattr(model.config, "layer_types", None) or ())} | {
        "full_attention": None, "sliding_attention": None}
    out = model(input_ids=ids, attention_mask=no_mask, position_ids=pos, cache_position=pos[0], use_cache=False,
                logits_to_keep=1)
    st.commit()
    return out.logits[0, -1].float()


@torch.no_grad()
def store_run(model, ids: Tensor, chunk: int, tokens_to_generate: int = 0, eos: int | None = None):
    """Chunked prefill + greedy decoding through the real store (model.rstore). -> (tokens, last prefill logits)."""
    assert chunk <= model.rstore.W or model.rstore.ptile, "a chunk longer than the window needs prefill tiles"
    last = None
    for s in range(0, ids.shape[1], chunk):
        last = store_forward(model, ids[:, s:s + chunk])
    toks, nxt = [], int(last.argmax())
    first = last
    for _ in range(tokens_to_generate):
        toks.append(nxt)
        if eos is not None and nxt == eos:
            break
        last = store_forward(model, torch.tensor([[nxt]], device=ids.device))
        nxt = int(last.argmax())
    return toks, first
