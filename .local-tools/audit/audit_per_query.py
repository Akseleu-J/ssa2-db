"""Checks for src/ssa2_db/per_query.py (roadmap step B). CPU, synthetic tensors + tiny Qwen2.

P1  pool_cap=None equals a dense MASKED reference (each query: window | sink | its own top-k
    blocks by the same scorer), shared-per-group and per-head selection
P2  causality: perturbing tokens >= p leaves outputs < p unchanged (capped pool)
P3  L <= window: equals dense causal attention exactly
P4  capped pool: coverage in (0, 1], finite outputs; cap >= union -> coverage 1 and P1 output
P5  through the Qwen wrapper (tiny random Qwen2): window covering the input equals the teacher
Usage: python .local-tools/audit/audit_per_query.py src      (exit 1 on failure)
"""
import copy
import math
import sys
import types

import torch

SRC = sys.argv[1]
pkg = types.ModuleType("ssa2_db")
pkg.__path__ = [SRC + "/ssa2_db"]
sys.modules["ssa2_db"] = pkg
from ssa2_db.per_query import PQConfig, UniqueScorer, BlockScorer, per_query_attention, per_query_decode, convert_qwen_to_per_query  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"{name:70s} {'OK' if cond else 'FAIL'} {detail}")
    if not cond:
        FAILS.append(name)


def reference(q, k, v, cfg, scorer):
    """Dense masked attention, selection per query computed directly (no pool)."""
    B, Hq, L, D = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    BLK, W, S = cfg.block, cfg.window, cfg.sink
    NBk = L // BLK
    kb = k.float().view(B, Hkv, NBk, BLK, D)
    mean, std = kb.mean(3), kb.std(3, unbiased=False).norm(dim=-1)
    x = q.float().view(B, Hkv, G, L, D)
    sc = scorer(x, mean, std, cfg.per_head)                                   # [B,Hs,L,NBk]
    pos = torch.arange(L)
    blk_end = torch.arange(NBk) * BLK + BLK - 1
    elig = blk_end.view(1, -1) < (pos.view(-1, 1) - W + 1)
    sc = sc.masked_fill(~elig, -torch.inf)
    top = sc.topk(min(cfg.n_select, NBk), dim=-1)
    chosen = torch.zeros(*sc.shape, dtype=torch.bool).scatter_(-1, top.indices, torch.isfinite(top.values))
    if not cfg.per_head:
        chosen = chosen.repeat_interleave(G, dim=1)
    keymask = chosen.repeat_interleave(BLK, dim=-1)                           # [B,Hq,L,L]
    causal = pos.view(1, -1) <= pos.view(-1, 1)
    base = causal & ((pos.view(1, -1) > pos.view(-1, 1) - W) | (pos.view(1, -1) < S))
    mask = base | keymask
    ke, ve = k.repeat_interleave(G, 1).float(), v.repeat_interleave(G, 1).float()
    s = (q.float() @ ke.transpose(-1, -2)) / math.sqrt(D)
    s = s.masked_fill(~mask, -torch.inf)
    return (s.softmax(-1) @ ve).transpose(1, 2)


torch.manual_seed(0)
B, Hq, Hkv, L, D = 1, 4, 2, 1024, 16
q, k, v = torch.randn(B, Hq, L, D), torch.randn(B, Hkv, L, D), torch.randn(B, Hkv, L, D)
for per_head in (False, True):
    cfg = PQConfig(window=128, sink=4, block=64, n_select=4, query_block=64, pool_cap=None, per_head=per_head, qb_chunk=4)
    st = {}
    out = per_query_attention(q, k, v, cfg, UniqueScorer(), st)
    ref = reference(q, k, v, cfg, UniqueScorer())
    d = float((out - ref).abs().max())
    check(f"P1 uncapped == masked reference (per_head={per_head})", d < 1e-4, f"max|d| {d:.2e}, coverage {st['coverage']:.3f}")
    check(f"P4 uncapped coverage == 1 (per_head={per_head})", abs(st["coverage"] - 1) < 1e-9)

# learned scorer at init must equal UNIQUE scaled (same ranking -> same output)
cfg = PQConfig(n_select=4, pool_cap=None, qb_chunk=4)
d = float((per_query_attention(q, k, v, cfg, BlockScorer(Hkv, D)) - per_query_attention(q, k, v, cfg, UniqueScorer())).abs().max())
check("P1b learned scorer at init == UNIQUE", d < 1e-5, f"max|d| {d:.2e}")

# capped pool
for cap in (2, 4, 8, 12):
    cfg = PQConfig(n_select=4, pool_cap=cap, qb_chunk=4)
    st = {}
    out = per_query_attention(q, k, v, cfg, UniqueScorer(), st)
    check(f"P4 cap={cap}: finite, selected blocks all in pool, recall in (0,1]",
          bool(torch.isfinite(out).all()) and abs(st["coverage"] - 1) < 1e-9 and 0 < st["ideal_recall"] <= 1,
          f"ideal recall {st['ideal_recall']:.3f}, support {st['support_keys']} keys")
cfg64 = PQConfig(n_select=4, pool_cap=10 ** 6, qb_chunk=4)   # cap >= #blocks -> all blocks
d = float((per_query_attention(q, k, v, cfg64, UniqueScorer()) - reference(q, k, v, PQConfig(n_select=4, pool_cap=None), UniqueScorer())).abs().max())
check("P4 cap >= #blocks == masked reference", d < 1e-4, f"max|d| {d:.2e}")

# causality
for per_head in (False, True):
    cfg = PQConfig(n_select=4, pool_cap=8, per_head=per_head, qb_chunk=4)
    ref = per_query_attention(q, k, v, cfg, UniqueScorer())
    for p in (300, 517, 1000):
        q2, k2, v2 = q.clone(), k.clone(), v.clone()
        q2[:, :, p:] = torch.randn_like(q2[:, :, p:]); k2[:, :, p:] = torch.randn_like(k2[:, :, p:]); v2[:, :, p:] = torch.randn_like(v2[:, :, p:])
        d = float((per_query_attention(q2, k2, v2, cfg, UniqueScorer())[:, :p] - ref[:, :p]).abs().max())
        check(f"P2 causal, perturb >= {p} (per_head={per_head})", d < 1e-6, f"max|d| earlier {d:.2e}")

# causal pool variants (db40): causality at every perturbation point, defaults unchanged, recall in range
VARIANTS = {"decay": dict(pool_decay=0.5), "first": dict(first_query=True), "both": dict(pool_decay=0.5, first_query=True),
            "qb32": dict(query_block=32), "qb32_both": dict(query_block=32, pool_decay=0.5, first_query=True)}
for vn, kw in VARIANTS.items():
    for per_head in (False, True):
        cfg = PQConfig(n_select=4, pool_cap=4, per_head=per_head, qb_chunk=3, **kw)
        st = {}
        ref = per_query_attention(q, k, v, cfg, UniqueScorer(), st)
        worst = 0.0
        for p in (300, 449, 517, 576, 1000):
            q2, k2, v2 = q.clone(), k.clone(), v.clone()
            q2[:, :, p:] = torch.randn_like(q2[:, :, p:]); k2[:, :, p:] = torch.randn_like(k2[:, :, p:]); v2[:, :, p:] = torch.randn_like(v2[:, :, p:])
            worst = max(worst, float((per_query_attention(q2, k2, v2, cfg, UniqueScorer())[:, :p] - ref[:, :p]).abs().max()))
        check(f"P6 causal, pool variant {vn} (per_head={per_head})", worst < 1e-6 and 0 < st["ideal_recall"] <= 1,
              f"max|d| {worst:.2e}, ideal recall {st['ideal_recall']:.3f}")
        c2 = PQConfig(n_select=4, pool_cap=4, per_head=per_head, qb_chunk=7, **kw)
        d = float((per_query_attention(q, k, v, c2, UniqueScorer()) - ref).abs().max())
        check(f"P6b chunk size does not change the result, {vn} (per_head={per_head})", d < 1e-5, f"max|d| {d:.2e}")
# every query's first-query path really enters the pool: query 0 of each block must hold its own ideal choice (cap large enough)
cfg = PQConfig(n_select=4, pool_cap=12, per_head=True, first_query=True, qb_chunk=4)
st = {}; per_query_attention(q, k, v, cfg, UniqueScorer(), st)
st0 = {}; per_query_attention(q, k, v, PQConfig(n_select=4, pool_cap=12, per_head=True, qb_chunk=4), UniqueScorer(), st0)
check("P7 first_query changes the pool", st["ideal_recall"] != st0["ideal_recall"], f"{st0['ideal_recall']:.3f} -> {st['ideal_recall']:.3f}")

# decode (KV cache): each new token = its own top-K over the cache == pool_cap=None prefill at that position
for per_head in (False, True):
    cfg_u = PQConfig(n_select=4, pool_cap=None, per_head=per_head, qb_chunk=4)
    ref = per_query_attention(q, k, v, cfg_u, UniqueScorer())                        # [B,L,Hq,D]
    worst = 0.0
    for p0, n_new in ((130, 1), (191, 1), (192, 3), (700, 1), (955, 5), (1023, 1)):
        got = per_query_decode(q[:, :, p0:p0 + n_new], k[:, :, :p0 + n_new], v[:, :, :p0 + n_new], cfg_u, UniqueScorer(), p0)
        worst = max(worst, float((got - ref[:, p0:p0 + n_new]).abs().max()))
    check(f"D1 decode == uncapped prefill at the same positions (per_head={per_head})", worst < 1e-5, f"max|d| {worst:.2e}")
    # a capped-pool config decodes with the same exact per-query rule
    cfg_c = PQConfig(n_select=4, pool_cap=4, per_head=per_head, qb_chunk=4)
    got = per_query_decode(q[:, :, 700:701], k[:, :, :701], v[:, :, :701], cfg_c, UniqueScorer(), 700)
    d = float((got - ref[:, 700:701]).abs().max())
    check(f"D1b capped-pool config decodes like the uncapped rule (per_head={per_head})", d < 1e-5, f"max|d| {d:.2e}")

# window + sink only (n_select = 0): prefill == masked reference, decode == prefill
cfg_w = PQConfig(window=128, sink=4, n_select=0)
pos = torch.arange(L)
base = (pos.view(1, -1) <= pos.view(-1, 1)) & ((pos.view(1, -1) > pos.view(-1, 1) - 128) | (pos.view(1, -1) < 4))
ke_, ve_ = k.repeat_interleave(2, 1), v.repeat_interleave(2, 1)
sw = ((q @ ke_.transpose(-1, -2)) / math.sqrt(D)).masked_fill(~base, -torch.inf)
ref_w = (sw.softmax(-1) @ ve_).transpose(1, 2)
got_w = per_query_attention(q, k, v, cfg_w, UniqueScorer())
d = float((got_w - ref_w).abs().max())
check("D2 window+sink prefill == masked reference", d < 1e-5, f"max|d| {d:.2e}")
worst = 0.0
for p0, n_new in ((5, 1), (127, 2), (600, 4), (1023, 1)):
    got = per_query_decode(q[:, :, p0:p0 + n_new], k[:, :, :p0 + n_new], v[:, :, :p0 + n_new], cfg_w, UniqueScorer(), p0)
    worst = max(worst, float((got - ref_w[:, p0:p0 + n_new]).abs().max()))
check("D2b window+sink decode == prefill", worst < 1e-5, f"max|d| {worst:.2e}")

# sub-block summaries (db45): a block's score is the best UNIQUE score of its `sub` sub-blocks
class SubReference(torch.nn.Module):
    """Independent loop: ignores the block summaries and recomputes every sub-block from the keys."""

    def __init__(self, keys, block, sub):
        super().__init__()
        self.keys, self.block, self.sub = keys, block, sub

    def forward(self, x, mean, std, per_head=False):
        B_, H_, L_, D_ = self.keys.shape
        w_ = self.block // self.sub
        per_sub = []
        for j in range(self.sub):
            part = self.keys.view(B_, H_, L_ // self.block, self.block, D_)[:, :, :, j * w_:(j + 1) * w_]
            per_sub.append(UniqueScorer()(x, part.mean(3), part.std(3, unbiased=False).norm(dim=-1), per_head))
        return torch.stack(per_sub).amax(0)


for per_head in (False, True):
    cfg = PQConfig(n_select=4, pool_cap=None, per_head=per_head, qb_chunk=4, sub=4)
    out = per_query_attention(q, k, v, cfg, UniqueScorer())
    d = float((out - reference(q, k, v, PQConfig(n_select=4, pool_cap=None, per_head=per_head), SubReference(k, 64, 4))).abs().max())
    check(f"P8 sub=4 uncapped == masked reference (per_head={per_head})", d < 1e-4, f"max|d| {d:.2e}")
    d0 = float((out - per_query_attention(q, k, v, PQConfig(n_select=4, pool_cap=None, per_head=per_head, qb_chunk=4), UniqueScorer())).abs().max())
    check(f"P8b sub=4 changes the selection (per_head={per_head})", d0 > 1e-3, f"max|d| {d0:.2e}")
    worst = 0.0
    for p0, n_new in ((130, 1), (192, 3), (700, 1), (1023, 1)):
        got = per_query_decode(q[:, :, p0:p0 + n_new], k[:, :, :p0 + n_new], v[:, :, :p0 + n_new], cfg, UniqueScorer(), p0)
        worst = max(worst, float((got - out[:, p0:p0 + n_new]).abs().max()))
    check(f"P8c sub=4 decode == uncapped prefill (per_head={per_head})", worst < 1e-5, f"max|d| {worst:.2e}")
    cfg = PQConfig(n_select=4, pool_cap=8, per_head=per_head, qb_chunk=4, sub=4)
    ref = per_query_attention(q, k, v, cfg, UniqueScorer())
    worst = 0.0
    for p in (300, 517, 1000):
        q2, k2, v2 = q.clone(), k.clone(), v.clone()
        q2[:, :, p:] = torch.randn_like(q2[:, :, p:]); k2[:, :, p:] = torch.randn_like(k2[:, :, p:]); v2[:, :, p:] = torch.randn_like(v2[:, :, p:])
        worst = max(worst, float((per_query_attention(q2, k2, v2, cfg, UniqueScorer())[:, :p] - ref[:, :p]).abs().max()))
    check(f"P8d sub=4 causal with a capped pool (per_head={per_head})", worst < 1e-6, f"max|d| {worst:.2e}")

# small blocks with the same token budget (db46 control: block 16, 4x as many blocks)
for per_head in (False, True):
    cfg = PQConfig(block=16, n_select=16, pool_cap=None, per_head=per_head, qb_chunk=4)
    out = per_query_attention(q, k, v, cfg, UniqueScorer())
    d = float((out - reference(q, k, v, cfg, UniqueScorer())).abs().max())
    check(f"P9 block=16 uncapped == masked reference (per_head={per_head})", d < 1e-4, f"max|d| {d:.2e}")
    worst = 0.0
    for p0, n_new in ((130, 1), (192, 3), (700, 1), (1023, 1)):
        got = per_query_decode(q[:, :, p0:p0 + n_new], k[:, :, :p0 + n_new], v[:, :, :p0 + n_new], cfg, UniqueScorer(), p0)
        worst = max(worst, float((got - out[:, p0:p0 + n_new]).abs().max()))
    check(f"P9b block=16 decode == uncapped prefill (per_head={per_head})", worst < 1e-5, f"max|d| {worst:.2e}")

# Quest block bound (db47): independent brute-force scorer vs the two-matmul QuestScorer
class QuestBrute(torch.nn.Module):
    """Ignores the passed summaries; per block takes the channel-wise max/min of the raw keys and sums max(q kmax, q kmin)."""

    def __init__(self, keys, block):
        super().__init__()
        self.keys, self.block = keys, block

    def forward(self, x, mean, std, per_head=False):
        B_, H_, L_, D_ = self.keys.shape
        kb = self.keys.float().view(B_, H_, L_ // self.block, self.block, D_)
        kmax, kmin = kb.max(3).values, kb.min(3).values                              # [B,H,NB,D]
        sc = torch.maximum(x[:, :, :, :, None, :] * kmax[:, :, None, None], x[:, :, :, :, None, :] * kmin[:, :, None, None]).sum(-1)
        return sc.flatten(1, 2) if per_head else sc.max(dim=2).values


from ssa2_db.per_query import QuestScorer, minmax_stats  # noqa: E402

for blk in (16, 64):
    kmax_, kmin_ = minmax_stats(k, blk)
    x_ = q.float().view(B, Hkv, Hq // Hkv, L, D)
    sc_ = QuestScorer()(x_, kmax_, kmin_, True)                                       # [B,Hq,L,NB]
    d = float((sc_ - QuestBrute(k, blk)(x_, None, None, True)).abs().max())
    check(f"P10 QuestScorer == brute force (block={blk})", d < 1e-4, f"max|d| {d:.2e}")
    true_max = torch.einsum("bhgtd,bhnjd->bhgtnj", x_, k.float().view(B, Hkv, L // blk, blk, D)).amax(-1).flatten(1, 2)
    check(f"P10b Quest score is an upper bound of the block's best q.k (block={blk})", bool((sc_ >= true_max - 1e-4).all()))

for per_head in (False, True):
    cfg = PQConfig(block=16, n_select=16, pool_cap=None, per_head=per_head, qb_chunk=4)
    out = per_query_attention(q, k, v, cfg, QuestScorer())
    d = float((out - reference(q, k, v, cfg, QuestBrute(k, 16))).abs().max())
    check(f"P10c Quest block=16 uncapped == masked reference (per_head={per_head})", d < 1e-4, f"max|d| {d:.2e}")
    d0 = float((out - per_query_attention(q, k, v, cfg, UniqueScorer())).abs().max())
    check(f"P10d Quest selection differs from UNIQUE (per_head={per_head})", d0 > 1e-3, f"max|d| {d0:.2e}")
    worst = 0.0
    for p0, n_new in ((130, 1), (192, 3), (700, 1), (1023, 1)):
        got = per_query_decode(q[:, :, p0:p0 + n_new], k[:, :, :p0 + n_new], v[:, :, :p0 + n_new], cfg, QuestScorer(), p0)
        worst = max(worst, float((got - out[:, p0:p0 + n_new]).abs().max()))
    check(f"P10e Quest decode == uncapped prefill (per_head={per_head})", worst < 1e-5, f"max|d| {worst:.2e}")

# L <= window -> dense
Ls = 96
qs_, ks_, vs_ = q[:, :, :Ls], k[:, :, :Ls], v[:, :, :Ls]
ke, ve = ks_.repeat_interleave(2, 1), vs_.repeat_interleave(2, 1)
s = (qs_ @ ke.transpose(-1, -2)) / math.sqrt(D)
s = s.masked_fill(~torch.tril(torch.ones(Ls, Ls, dtype=torch.bool)), -torch.inf)
dense = (s.softmax(-1) @ ve).transpose(1, 2)
d = float((per_query_attention(qs_, ks_, vs_, PQConfig(window=128), UniqueScorer()) - dense).abs().max())
check("P3 L <= window equals dense", d < 1e-5, f"max|d| {d:.2e}")

# Qwen wrapper
try:
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cm = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192)
    t = Qwen2ForCausalLM(cm).eval()
    x = torch.randint(0, 512, (1, 192))
    with torch.no_grad():
        ref = t(input_ids=x).logits
        st_ = convert_qwen_to_per_query(copy.deepcopy(t), PQConfig(window=256)).eval()
        got = st_(input_ids=x).logits
    d = float((got - ref).abs().max())
    check("P5 Qwen wrapper, window covers input == teacher", d < 1e-4, f"max|d| {d:.2e}")
    with torch.no_grad():
        st2 = convert_qwen_to_per_query(copy.deepcopy(t), PQConfig(window=128, n_select=2, pool_cap=4)).eval()
        y = st2(input_ids=torch.randint(0, 512, (1, 1024))).logits
    check("P5b Qwen wrapper sparse forward finite", bool(torch.isfinite(y).all()),
          f"coverage layer0 {st2.model.layers[0].self_attn.pq_stats['coverage']:.3f}")
    # KV-cache path: prefill the prompt, then feed tokens one by one through the cache; logits at
    # every position must equal one full forward without cache (tokens are not compared: a tiny
    # random model has near-tied logits and argmax flips at 1e-7)
    from transformers import DynamicCache
    seq = torch.randint(0, 512, (1, 460))
    n_prompt = 430
    for name_, cfg_g in (("uncapped per-head", PQConfig(window=128, n_select=2, pool_cap=None, per_head=True, qb_chunk=4)),
                         ("capped pool P4 + decode", PQConfig(window=128, n_select=2, pool_cap=4, per_head=True, qb_chunk=4)),
                         ("window+sink", PQConfig(window=128, n_select=0))):
        m_ = convert_qwen_to_per_query(copy.deepcopy(t), cfg_g).eval()
        with torch.no_grad():
            full = m_(input_ids=seq, use_cache=False).logits
            cache = DynamicCache()
            step = [m_(input_ids=seq[:, :n_prompt], past_key_values=cache, use_cache=True).logits[:, -1]]
            for j in range(n_prompt, seq.shape[1] - 1):
                step.append(m_(input_ids=seq[:, j:j + 1], past_key_values=cache, use_cache=True).logits[:, -1])
            step = torch.stack(step, dim=1)
        if cfg_g.pool_cap is None or cfg_g.n_select == 0:
            d = float((step - full[:, n_prompt - 1: -1]).abs().max())
            check(f"D3 cache steps == full forward logits ({name_})", d < 1e-4, f"max|d| {d:.2e}")
        else:
            # capped pool: prompt positions use the pool, decode positions the exact rule; the first
            # step logit (end of prompt) must equal the prefill; later ones must be finite
            d0 = float((step[:, 0] - full[:, n_prompt - 1]).abs().max())
            check(f"D3b capped pool: prefill logit via cache == full forward, decode finite ({name_})",
                  d0 < 1e-4 and bool(torch.isfinite(step).all()), f"max|d| first {d0:.2e}")
        del m_
    m_ = convert_qwen_to_per_query(copy.deepcopy(t), PQConfig(window=4096)).eval()
    with torch.no_grad():
        cache = DynamicCache()
        a_ = [m_(input_ids=seq[:, :200], past_key_values=cache, use_cache=True).logits[:, -1]]
        a_ += [m_(input_ids=seq[:, j:j + 1], past_key_values=cache, use_cache=True).logits[:, -1] for j in range(200, 210)]
        cache_t = DynamicCache()
        b_ = [t(input_ids=seq[:, :200], past_key_values=cache_t, use_cache=True).logits[:, -1]]
        b_ += [t(input_ids=seq[:, j:j + 1], past_key_values=cache_t, use_cache=True).logits[:, -1] for j in range(200, 210)]
    d = float((torch.stack(a_) - torch.stack(b_)).abs().max())
    check("D4 window covering everything: cached steps == teacher cached steps", d < 1e-4, f"max|d| {d:.2e}")
    with torch.no_grad():
        gen = m_.generate(seq[:, :200], max_new_tokens=4, do_sample=False, use_cache=True, pad_token_id=0)
    check("D4b generate() runs through the wrapper", gen.shape[1] == 204)
    # D5: a multi-token chunk (the "tail") through the cache takes the exact per-query path and must
    # equal the full forward without cache for the exact rule (uncapped pool) and for window+sink
    for name_, cfg_g in (("uncapped per-head", PQConfig(window=128, n_select=2, pool_cap=None, per_head=True, qb_chunk=4)),
                         ("window+sink", PQConfig(window=128, n_select=0))):
        m_ = convert_qwen_to_per_query(copy.deepcopy(t), cfg_g).eval()
        with torch.no_grad():
            full = m_(input_ids=seq, use_cache=False).logits
            cache = DynamicCache()
            m_(input_ids=seq[:, :380], past_key_values=cache, use_cache=True)
            steps0 = m_.model.layers[0].self_attn.pq_stats.get("decode_steps", 0)
            tail = m_(input_ids=seq[:, 380:460], past_key_values=cache, use_cache=True).logits       # 80 tokens in one call
            steps1 = m_.model.layers[0].self_attn.pq_stats.get("decode_steps", 0)
        d = float((tail - full[:, 380:460]).abs().max())
        check(f"D5 80-token chunk through the cache == full forward ({name_})", d < 1e-4 and steps1 == steps0 + 1,
              f"max|d| {d:.2e}, exact path calls {steps1 - steps0}")
        del m_
except Exception as e:
    FAILS.append(f"P5 raised {type(e).__name__}: {e}")
    print("P5 RAISED", type(e).__name__, str(e)[:200])

print("\nFAILED:", FAILS) if FAILS else print("\nall per-query checks passed")
sys.exit(1 if FAILS else 0)
