"""Per-query block-sparse attention with a block-shared candidate pool (roadmap step B).

Every query token selects its own `n_select` raw key blocks (`block` tokens each) by a cheap
causal score of ITS OWN query vector against per-block key summaries (mean and ||std|| of the
raw keys, as in UNIQUE 2605.27740), and attends exactly to:

    sliding local window (last `window` keys, incl. itself) | `sink` first tokens | its blocks

(db34: this beats an equal-budget window at 4K/16K/32K on PG-19). To keep the work rectangular,
the queries of one query block (`query_block` tokens) share a CANDIDATE POOL whose K/V are
gathered once; every query is masked to the blocks IT chose:
  pool_cap=None  pool = union of the block's own choices -> exactly per-query selection
                 (tested against a dense masked reference), data-dependent pool size;
  pool_cap=P     causal fixed-size pool = the P blocks most chosen by the PREVIOUS query block
                 + the blocks that become eligible inside this block (ADIndex-style anchor bank);
                 each query then takes its top-K inside the pool. `ideal_recall` reports how many
                 of the unconstrained top-K the pool contained.

Decoding (KV cache): a new token at position t takes ITS OWN top-K over every eligible block
of the cache (the pool is a batching device of the prefill; for a single query the exact
per-query choice is cheap), i.e. the semantics of pool_cap=None. n_select=0 gives the
window + sink baseline (StreamingLLM-style, true positions) for prefill and decode.

Causality: block j is a candidate for query t only if it ends before t's window starts, its
summary uses keys of block j only, and the score uses only q_t, so nothing depends on keys or
queries after t. Selection is non-differentiable; gathered K/V keep their gradients; a learned
scorer is trained separately (block-mass distillation, db32).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class PQConfig:
    window: int = 128          # sliding local window, raw keys (incl. the query itself)
    sink: int = 4              # first tokens always attended
    block: int = 64            # raw tokens per selectable block
    n_select: int = 8          # blocks per query (and per head if per_head); 0 = window + sink only
    query_block: int = 64      # queries sharing one candidate pool
    pool_cap: int | None = 16  # pool size in blocks; None = union (exact per-query selection)
    per_head: bool = False     # select per query head (else per KV group: max over its heads)
    qb_chunk: int = 16         # query blocks processed together (memory knob)
    pool_decay: float = 0.0    # causal pool: votes of older query blocks, weight decay**age (0 = previous only)
    first_query: bool = False  # causal pool: also the choice of the block's first query (earlier than its peers)
    sub: int = 1               # summaries per block: >1 scores sub-blocks of block//sub tokens, a block takes its best

    def __post_init__(self):
        for name in ("window", "block", "query_block", "qb_chunk"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.n_select < 0:
            raise ValueError("n_select must be >= 0")
        if self.sink < 0 or (self.pool_cap is not None and self.pool_cap <= 0):
            raise ValueError("sink must be >= 0 and pool_cap positive or None")
        if not 0.0 <= self.pool_decay < 1.0:
            raise ValueError("pool_decay must be in [0, 1)")
        if self.sub < 1 or self.block % self.sub:
            raise ValueError("sub must be positive and divide block")


def block_stats(k: Tensor, block: int) -> tuple[Tensor, Tensor]:
    """Mean [B,Hkv,NBk,D] and ||std|| [B,Hkv,NBk] of raw keys per block (L padded to a multiple of block)."""
    B, H, L, D = k.shape
    kb = k.float().view(B, H, L // block, block, D)
    return kb.mean(3), kb.std(3, unbiased=False).norm(dim=-1)


def minmax_stats(k: Tensor, block: int) -> tuple[Tensor, Tensor]:
    """Channel-wise max and min of raw keys per block, each [B,Hkv,NBk,D] (Quest page summaries)."""
    B, H, L, D = k.shape
    kb = k.float().view(B, H, L // block, block, D)
    return kb.amax(3), kb.amin(3)


def summarize(scorer: nn.Module, k: Tensor, block: int) -> tuple[Tensor, Tensor]:
    """Per-block key summaries in the form the scorer asks for (default: mean and ||std||, as UNIQUE)."""
    return minmax_stats(k, block) if getattr(scorer, "summary", "meanstd") == "minmax" else block_stats(k, block)


def score_blocks(scorer: nn.Module, x: Tensor, mean: Tensor, std: Tensor, per_head: bool, sub: int) -> Tensor:
    """Score per BLOCK. With sub > 1, mean/std describe the sub-blocks (sub consecutive ones per block)."""
    sc = scorer(x, mean, std, per_head)
    return sc if sub == 1 else sc.view(*sc.shape[:-1], -1, sub).amax(-1)


class UniqueScorer(nn.Module):
    """UNIQUE Eq.3/6: q.mean + lam ||q|| ||std||; max over the GQA group unless per_head. No parameters."""

    def __init__(self, lam: float = 0.5):
        super().__init__()
        self.lam = lam

    def forward(self, x: Tensor, mean: Tensor, std: Tensor, per_head: bool = False) -> Tensor:
        # x [B,Hkv,G,n,D], mean [B,Hkv,NBk,D], std [B,Hkv,NBk] -> [B,Hkv,n,NBk] or [B,Hkv*G,n,NBk]
        sc = torch.einsum("bhgtd,bhnd->bhgtn", x, mean) + self.lam * x.norm(dim=-1, keepdim=True) * std[:, :, None, None]
        return sc.flatten(1, 2) if per_head else sc.max(dim=2).values


class QuestScorer(nn.Module):
    """Quest (2406.10774) block bound: sum_d max(q_d * kmax_d, q_d * kmin_d), an upper bound of q.k over the block.

    Takes channel-wise (max, min) summaries in place of (mean, std); no parameters. Written as two matmuls:
    max(q kmax, q kmin) = relu(q) kmax - relu(-q) kmin.
    """

    summary = "minmax"

    def forward(self, x: Tensor, kmax: Tensor, kmin: Tensor, per_head: bool = False) -> Tensor:
        # x [B,Hkv,G,n,D], kmax/kmin [B,Hkv,NBk,D] -> [B,Hkv,n,NBk] or [B,Hkv*G,n,NBk]
        sc = torch.einsum("bhgtd,bhnd->bhgtn", x.clamp(min=0), kmax) - torch.einsum("bhgtd,bhnd->bhgtn", (-x).clamp(min=0), kmin)
        return sc.flatten(1, 2) if per_head else sc.max(dim=2).values


class BlockScorer(nn.Module):
    """Learned scorer (db32, state-dict compatible). Starts exactly as UNIQUE: W_q = W_k = I, lam 0.5, tau 1."""

    def __init__(self, hkv: int, d: int):
        super().__init__()
        self.d = d
        self.wq = nn.Parameter(torch.eye(d).repeat(hkv, 1, 1))
        self.wk = nn.Parameter(torch.eye(d).repeat(hkv, 1, 1))
        self.lam = nn.Parameter(torch.tensor(0.5))
        self.log_tau = nn.Parameter(torch.zeros(()))

    def forward(self, x: Tensor, mean: Tensor, std: Tensor, per_head: bool = False) -> Tensor:
        qp = torch.einsum("bhgtd,hde->bhgte", x.float(), self.wq)
        kp = torch.einsum("bhnd,hde->bhne", mean, self.wk)
        sc = torch.einsum("bhgte,bhne->bhgtn", qp, kp) + self.lam * qp.norm(dim=-1, keepdim=True) * std[:, :, None, None]
        sc = sc.flatten(1, 2) if per_head else sc.max(dim=2).values
        return sc / math.sqrt(self.d) / self.log_tau.exp()


def _window_sink_attention(q: Tensor, k: Tensor, v: Tensor, cfg: PQConfig, pos0: int = 0,
                           chunk: int = 256) -> Tensor:
    """Window + sink only. q [B,Hq,n,D] at absolute positions pos0.., k/v [B,Hkv,Lk,D] -> [B,n,Hq,D]."""
    B, Hq, n, D = q.shape
    Hkv = k.shape[1]
    G, W, S = Hq // Hkv, cfg.window, cfg.sink
    outs = []
    for s0 in range(0, n, chunk):
        s1 = min(s0 + chunk, n)
        t = torch.arange(pos0 + s0, pos0 + s1, device=q.device)
        lo = max(0, pos0 + s0 - W + 1)
        kidx = torch.cat([torch.arange(min(S, lo), device=q.device), torch.arange(lo, pos0 + s1, device=q.device)])
        m = (kidx.view(1, -1) <= t.view(-1, 1)) & ((kidx.view(1, -1) > t.view(-1, 1) - W) | (kidx.view(1, -1) < S))
        kg, vg = k[:, :, kidx].float(), v[:, :, kidx].float()
        qg = q[:, :, s0:s1].float().view(B, Hkv, G, s1 - s0, D)
        lg = torch.einsum("bhgtd,bhkd->bhgtk", qg, kg) / math.sqrt(D)
        w = torch.softmax(lg.masked_fill(~m, -torch.inf), dim=-1)
        outs.append(torch.einsum("bhgtk,bhkd->bhgtd", w, vg).reshape(B, Hq, s1 - s0, D))
    return torch.cat(outs, dim=2).to(q.dtype).transpose(1, 2).contiguous()


def per_query_decode(q: Tensor, k: Tensor, v: Tensor, cfg: PQConfig, scorer: nn.Module, pos0: int) -> Tensor:
    """New queries at absolute positions pos0..pos0+n-1 against the whole cache k/v [B,Hkv,pos0+n,D].

    Each query takes its own top-K over all eligible blocks (pool_cap=None semantics). -> [B,n,Hq,D]
    """
    if cfg.n_select == 0:
        return _window_sink_attention(q, k, v, cfg, pos0)
    B, Hq, n, D = q.shape
    Hkv, Lk = k.shape[1], k.shape[2]
    G, BLK, W, S = Hq // Hkv, cfg.block, cfg.window, cfg.sink
    NB = Lk // BLK                                                              # complete blocks only
    t = torch.arange(pos0, pos0 + n, device=q.device)
    kpos = torch.arange(Lk, device=q.device)
    keep = (kpos.view(1, -1) <= t.view(-1, 1)) & ((kpos.view(1, -1) > t.view(-1, 1) - W)
                                                  | (kpos.view(1, -1) < S))     # [n,Lk]
    keep = keep.view(1, 1, n, Lk).expand(B, Hq, n, Lk)
    if NB > 0:
        with torch.no_grad():
            mean, std = summarize(scorer, k[:, :, : NB * BLK], BLK // cfg.sub)
            x = q.float().view(B, Hkv, G, n, D)
            sc = score_blocks(scorer, x, mean, std, cfg.per_head, cfg.sub)       # [B,Hs,n,NB]
            blk_end = torch.arange(NB, device=q.device) * BLK + BLK - 1
            elig = blk_end.view(1, -1) < (t.view(-1, 1) - W + 1)
            sc = sc.masked_fill(~elig, -torch.inf)
            top = sc.topk(min(cfg.n_select, NB), dim=-1)
            ch = torch.zeros(sc.shape, dtype=torch.bool, device=q.device).scatter_(-1, top.indices, torch.isfinite(top.values))
            if not cfg.per_head:
                ch = ch.repeat_interleave(G, dim=1)
            km = ch.repeat_interleave(BLK, dim=-1)                               # [B,Hq,n,NB*BLK]
            km = km & (kpos[: NB * BLK] >= S).view(1, 1, 1, -1)
        keep = keep.clone()
        keep[..., : NB * BLK] |= km
    # grouped (no GQA expansion of the cache: it is read once per KV head)
    qg = q.float().view(B, Hkv, G, n, D)
    lg = torch.einsum("bhgnd,bhkd->bhgnk", qg, k.float()) / math.sqrt(D)
    w = torch.softmax(lg.masked_fill(~keep.view(B, Hkv, G, n, Lk), -torch.inf), dim=-1)
    out = torch.einsum("bhgnk,bhkd->bhgnd", w, v.float()).reshape(B, Hq, n, D)
    return out.to(q.dtype).transpose(1, 2).contiguous()


def per_query_attention(q: Tensor, k: Tensor, v: Tensor, cfg: PQConfig, scorer: nn.Module,
                        stats: dict | None = None) -> Tensor:
    """q [B,Hq,L,D], k/v [B,Hkv,L,D] (post-RoPE, causal prefill from position 0) -> [B,L,Hq,D]."""
    if cfg.n_select == 0:
        return _window_sink_attention(q, k, v, cfg, 0)
    B, Hq, L, D = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    W, S, BLK, K, QB = cfg.window, cfg.sink, cfg.block, cfg.n_select, cfg.query_block
    unit = math.lcm(BLK, QB)
    Lp = -(-L // unit) * unit
    if Lp != L:
        q, k, v = (F.pad(t, (0, 0, 0, Lp - L)) for t in (q, k, v))
    dev = q.device
    NBk, NQB = Lp // BLK, Lp // QB
    with torch.no_grad():
        mean, std = summarize(scorer, k, BLK // cfg.sub)
    blk_end = torch.arange(NBk, device=dev) * BLK + BLK - 1
    scale = 1.0 / math.sqrt(D)
    win_len = W + QB - 1                                    # union of the block's sliding windows
    outs, kept, total = [], 0.0, 0.0
    kept_ideal, total_ideal, carry = 0.0, 0.0, None
    Hs = Hq if cfg.per_head else Hkv                        # heads that own a selection
    for c0 in range(0, NQB, cfg.qb_chunk):
        c1 = min(c0 + cfg.qb_chunk, NQB)
        nqb, qs, qe = c1 - c0, c0 * QB, c1 * QB
        qpos = torch.arange(qs, qe, device=dev)                                     # [n]
        with torch.no_grad():
            x = q[:, :, qs:qe].float().view(B, Hkv, G, qe - qs, D)
            sc = score_blocks(scorer, x, mean, std, cfg.per_head, cfg.sub)          # [B,Hs,n,NBk]
            elig = blk_end.view(1, -1) < (qpos.view(-1, 1) - W + 1)
            sc = sc.masked_fill(~elig, -torch.inf)
            top = sc.topk(min(K, NBk), dim=-1)
            ideal, ideal_ok = top.indices, torch.isfinite(top.values)               # unconstrained choice [B,Hs,n,K]

            def votes(s_, o_):                                                      # -> [B,Hkv,nqb,NBk]
                s_q = s_.view(B, Hs, nqb, -1)
                o_q = o_.view(B, Hs, nqb, -1).float()
                if cfg.per_head:
                    s_q = s_q.view(B, Hkv, G, nqb, -1).transpose(2, 3).reshape(B, Hkv, nqb, -1)
                    o_q = o_q.view(B, Hkv, G, nqb, -1).transpose(2, 3).reshape(B, Hkv, nqb, -1)
                return torch.zeros(B, Hkv, nqb, NBk, device=dev).scatter_add_(-1, s_q, o_q)

            counts = votes(ideal, ideal_ok)
            if cfg.pool_cap is None:
                # union of the block's own choices: every query keeps exactly its top-K (causal,
                # because a query is masked to its own blocks; the pool size is data dependent)
                sel, ok = ideal, ideal_ok
                P = max(1, int((counts > 0).sum(-1).max()))
                pool_cnt, pool = counts.topk(P, dim=-1)
            elif cfg.pool_cap >= NBk:
                sel, ok = ideal, ideal_ok
                pool = torch.arange(NBk, device=dev).expand(B, Hkv, nqb, NBk)
                pool_cnt = torch.ones(B, Hkv, nqb, NBk, device=dev)
            else:
                # CAUSAL fixed-size pool: the blocks most chosen by the PREVIOUS query block (all its
                # queries precede this block) plus the blocks that become eligible within this block.
                # A pool built from this block's own votes would let later queries evict earlier
                # queries' blocks (a leak caught by audit P2).
                P = cfg.pool_cap
                prev_list, ema = [], carry if carry is not None else torch.zeros_like(counts[:, :, :1])
                for b in range(nqb):                                               # ema covers blocks < b only
                    prev_list.append(ema)
                    ema = counts[:, :, b: b + 1] + cfg.pool_decay * ema
                prev, carry = torch.cat(prev_list, dim=2), ema
                if cfg.first_query:                                                # its choice counts as a full block
                    fi = ideal.view(B, Hs, nqb, QB, -1)[:, :, :, 0]                # [B,Hs,nqb,K]
                    fo = ideal_ok.view(B, Hs, nqb, QB, -1)[:, :, :, 0].float() * QB
                    if cfg.per_head:
                        fi = fi.view(B, Hkv, G, nqb, -1).transpose(2, 3).reshape(B, Hkv, nqb, -1)
                        fo = fo.view(B, Hkv, G, nqb, -1).transpose(2, 3).reshape(B, Hkv, nqb, -1)
                    prev = prev.scatter_add(-1, fi, fo)
                bs_ = torch.arange(c0, c1, device=dev) * QB
                for t_edge in (bs_, bs_ + QB - 1):                                 # newest eligible blocks
                    j = torch.div(t_edge - W + 1, BLK, rounding_mode="floor") - 1
                    jv = j.clamp(min=0).view(1, 1, nqb, 1).expand(B, Hkv, nqb, 1)
                    prev = prev.scatter_add(-1, jv, (j >= 0).float().view(1, 1, nqb, 1).expand(B, Hkv, nqb, 1) * 1e6)
                pool_cnt, pool = prev.topk(P, dim=-1)
                in_pool = torch.zeros(B, Hkv, nqb, NBk, dtype=torch.bool, device=dev)
                in_pool.scatter_(-1, pool, pool_cnt > 0)
                ip = in_pool.repeat_interleave(G, dim=1) if cfg.per_head else in_pool
                ip = ip.unsqueeze(3).expand(B, Hs, nqb, QB, NBk).reshape(B, Hs, qe - qs, NBk)
                top = sc.masked_fill(~ip, -torch.inf).topk(min(K, NBk), dim=-1)    # each query: its top-K in the pool
                sel, ok = top.indices, torch.isfinite(top.values)
                recall_hit = ip.gather(-1, ideal) & ideal_ok
                kept_ideal += float(recall_hit.sum())
                total_ideal += float(ideal_ok.sum())
            pool_ok = pool_cnt > 0
            # does query t (head h) own pool slot p?
            sel_b = sel.view(B, Hs, nqb, QB, -1)
            if cfg.per_head:
                pool_h = pool.repeat_interleave(G, dim=1)
                pool_ok_h = pool_ok.repeat_interleave(G, dim=1)
            else:
                pool_h, pool_ok_h = pool, pool_ok
            owns = ((pool_h.unsqueeze(3).unsqueeze(-1) == sel_b.unsqueeze(4))
                    & ok.view(B, Hs, nqb, QB, 1, -1)).any(-1) & pool_ok_h.unsqueeze(3)  # [B,Hs,nqb,QB,P]
            kept += float(owns.sum())
            total += float(ok.sum())
            # support positions: window union | sink | pool keys
            bstart = torch.arange(c0, c1, device=dev) * QB
            win_pos = (bstart.view(-1, 1) - W + 1 + torch.arange(win_len, device=dev)).view(1, 1, nqb, win_len)
            sink_pos = torch.arange(S, device=dev).view(1, 1, 1, S).expand(1, 1, nqb, S)
            pool_pos = (pool.unsqueeze(-1) * BLK + torch.arange(BLK, device=dev)).flatten(-2)   # [B,Hkv,nqb,P*BLK]
            pos = torch.cat([win_pos.expand(B, Hkv, -1, -1), sink_pos.expand(B, Hkv, -1, -1), pool_pos], dim=-1)
            KT = pos.shape[-1]
            t = qpos.view(1, 1, nqb, QB, 1)
            pk = pos.unsqueeze(3)                                                    # [B,Hkv,nqb,1,KT]
            in_range = (pk >= 0) & (pk < L) & (pk <= t)
            win_m = (pk > t - W)
            win_m[..., win_len:] = False
            sink_m = (pk < S) & (pk <= t - W)
            sink_m[..., :win_len] = False
            sink_m[..., win_len + S:] = False
            base = in_range & (win_m | sink_m)                                       # [B,Hkv,nqb,QB,KT]
            own = owns.unsqueeze(-1).expand(*owns.shape, BLK).flatten(-2)            # [B,Hs,nqb,QB,P*BLK]
            pool_m = (pk[..., win_len + S:] >= S) & in_range[..., win_len + S:]
            if cfg.per_head:
                base = base.repeat_interleave(G, dim=1)
                pool_m = pool_m.repeat_interleave(G, dim=1)
            pool_m = pool_m & own
            mask = torch.cat([base[..., :win_len + S], pool_m], dim=-1)              # [B,Hs',nqb,QB,KT]
            if not cfg.per_head:
                mask = mask.unsqueeze(2).expand(B, Hkv, G, nqb, QB, KT)
            else:
                mask = mask.view(B, Hkv, G, nqb, QB, KT)
            gidx = pos.clamp(0, Lp - 1).reshape(B, Hkv, -1)
        kg = k.gather(2, gidx.unsqueeze(-1).expand(-1, -1, -1, D)).view(B, Hkv, nqb, KT, D)
        vg = v.gather(2, gidx.unsqueeze(-1).expand(-1, -1, -1, D)).view(B, Hkv, nqb, KT, D)
        qg = q[:, :, qs:qe].view(B, Hkv, G, nqb, QB, D)
        logits = torch.einsum("bhgqmd,bhqkd->bhgqmk", qg.float(), kg.float()) * scale
        logits = logits.masked_fill(~mask, -torch.inf)
        w = torch.softmax(logits, dim=-1)
        outs.append(torch.einsum("bhgqmk,bhqkd->bhgqmd", w, vg.float()).reshape(B, Hq, qe - qs, D))
    out = torch.cat(outs, dim=2)[:, :, :L]
    if stats is not None:
        stats["coverage"] = kept / max(total, 1.0)              # selected blocks actually in the pool (1.0 by design)
        # fraction of each query's UNCONSTRAINED top-K that the causal pool contains (1.0 if uncapped)
        stats["ideal_recall"] = kept_ideal / total_ideal if total_ideal else 1.0
        stats["support_keys"] = int(KT)
    return out.to(q.dtype).transpose(1, 2).contiguous()


def convert_qwen_to_per_query(model, cfg: PQConfig, scorers: nn.ModuleList | None = None):
    """Patch every Qwen2 attention to per-query block attention. Backbone frozen; scorers trainable.

    scorers: one module per layer (UniqueScorer by default). With a KV cache (generate), the
    prefill uses the pool and every later token per_query_decode (its own top-K of the cache).
    """
    from types import MethodType
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    layers = model.model.layers
    if scorers is None:
        scorers = nn.ModuleList([UniqueScorer() for _ in layers])
    model.pq_scorers = scorers
    for p in model.parameters():
        p.requires_grad_(False)
    for p in scorers.parameters():
        p.requires_grad_(True)

    for i, layer in enumerate(layers):
        attn = layer.self_attn
        attn.pq_cfg, attn.pq_scorer = cfg, scorers[i]
        attn.pq_stats = {}

        def forward(this, hidden_states, position_embeddings, attention_mask=None,
                    past_key_values=None, cache_position=None, **kwargs):
            if past_key_values is None:                       # older transformers name the cache past_key_value
                past_key_values = kwargs.get("past_key_value")
            shape = (*hidden_states.shape[:-1], -1, this.head_dim)
            q = this.q_proj(hidden_states).view(shape).transpose(1, 2)
            k = this.k_proj(hidden_states).view(shape).transpose(1, 2)
            v = this.v_proj(hidden_states).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
            pos0 = 0
            if past_key_values is not None:
                pos0 = past_key_values.get_seq_length(this.layer_idx)
                k, v = past_key_values.update(k, v, this.layer_idx, {"cache_position": cache_position})
            if pos0 == 0:
                out = per_query_attention(q, k, v, this.pq_cfg, this.pq_scorer, this.pq_stats)
            else:
                out = per_query_decode(q, k, v, this.pq_cfg, this.pq_scorer, pos0)
                this.pq_stats["decode_steps"] = this.pq_stats.get("decode_steps", 0) + 1
            return this.o_proj(out.reshape(*hidden_states.shape[:-1], -1)), None

        attn.forward = MethodType(forward, attn)
    model.config.use_cache = False
    return model
