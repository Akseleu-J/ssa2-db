"""Checks for src/ssa2_db/latent_store.py (SSA2 step 1, db49). CPU, synthetic tensors + tiny random Qwen2.

L1  full-rank basis reconstructs exactly; narrowed basis == basis fitted at that width
L2  ssa_scores == brute-force second-cumulant formula; unique_scores == per_query.UniqueScorer (per head)
L3  dense arm (all + raw) through chunks == HF forward of the unpatched model
L4  raw UNIQUE arm == per_query (pool_cap=None, per head, block 16) on the same model and config
L5  full-rank latent: latent arms == their raw counterparts
L6  latent arms never read exact far keys / values: poisoning them leaves logits bit-identical
L7  chunk-size invariance (chunks 8 vs 32) for every arm
L8  decoding through the cache == prefill of the extended sequence (logits)
L9  codes: encode(X) @ decoder * sv + mu == reconstruct (PCA groups, general linear maps)
L10 q~ identity: q.x^_lh == q~.z + q.mu_lh for every layer / kv head (PCA n=2 with scales, general maps)
L11 lat_scores == brute force from explicit block codes; quest_scores >= block max of q~.z, == it for block 1
L12 arms with lat / quest summaries: poison, chunk invariance, decode == prefill; raw summary + full rank == ssa
Usage: python .local-tools/audit/audit_latent_store.py src      (exit 1 on failure)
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
from ssa2_db.latent_store import (Arm, LatentBasis, convert_qwen_to_ssa2, lat_scores, latent_block_stats,  # noqa: E402
                                  quest_scores, run_chunked, set_arm, ssa_scores, unique_scores)
from ssa2_db.per_query import PQConfig, UniqueScorer, convert_qwen_to_per_query  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"{name:72s} {'OK' if cond else 'FAIL'} {detail}")
    if not cond:
        FAILS.append(name)


torch.manual_seed(0)
# ---- L1
NL, KVD, T = 4, 8, 300
X = {t: torch.randn(T, NL * KVD, dtype=torch.float64) * 3 + 1 for t in "kv"}
s1 = {t: X[t].sum(0) for t in "kv"}
gram = {t: X[t].T @ X[t] for t in "kv"}
full = LatentBasis.fit(s1, gram, T, NL, KVD, n=1, width=KVD)
d = max(float((full.reconstruct(t, X[t].float()) - X[t].float()).abs().max()) for t in "kv")
check("L1 full-rank basis reconstructs exactly", d < 1e-4, f"max|d| {d:.1e}")
b4 = LatentBasis.fit(s1, gram, T, NL, KVD, n=2, width=4)
b2a, b2b = b4.narrowed(2), LatentBasis.fit(s1, gram, T, NL, KVD, n=2, width=2)
d = float((b2a.reconstruct("k", X["k"].float()) - b2b.reconstruct("k", X["k"].float())).abs().max())
check("L1 narrowed basis == basis fitted at that width", d < 1e-4, f"max|d| {d:.1e}")
check("L1 energy grows with width", b2b.energy("k", X["k"]) <= b4.energy("k", X["k"]) + 1e-9)

# ---- L2
B, Hkv, G, n, NB, D, BLK = 1, 2, 3, 5, 6, 8, 4
x = torch.randn(B, Hkv, G, n, D)
k = torch.randn(B, Hkv, NB * BLK, D)
kb = k.view(B, Hkv, NB, BLK, D)
mean, var = kb.mean(3), kb.var(3, unbiased=False)
got = ssa_scores(x, mean, var)
ref = torch.empty(B, Hkv * G, n, NB)
for h in range(Hkv):
    for g in range(G):
        for i in range(n):
            for c in range(NB):
                qv = x[0, h, g, i]
                ref[0, h * G + g, i, c] = qv @ mean[0, h, c] / math.sqrt(D) + sum(
                    float(qv[j] ** 2 * var[0, h, c, j]) for j in range(D)) / (2 * D)
check("L2 ssa_scores == brute force", float((got - ref).abs().max()) < 1e-4)
std = kb.std(3, unbiased=False).norm(dim=-1)
d = float((unique_scores(x, mean, std) - UniqueScorer()(x, mean, std, per_head=True)).abs().max())
check("L2 unique_scores == per_query.UniqueScorer(per_head)", d < 1e-6, f"max|d| {d:.1e}")

# ---- tiny Qwen2
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

cm = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192)
teacher = Qwen2ForCausalLM(cm).eval()
HD = 64 // 4
KVD_M, NL_M = 2 * HD, 4
W, S, BLKM, KS = 32, 4, 16, 4
ARMS = {"dense": Arm("dense", "all", "raw", W, S, BLKM, KS), "unique": Arm("unique", "unique", "raw", W, S, BLKM, KS),
        "ssa": Arm("ssa", "ssa", "raw", W, S, BLKM, KS), "latfull": Arm("latfull", "all", "latent", W, S, BLKM, KS),
        "ssa2": Arm("ssa2", "ssa", "latent", W, S, BLKM, KS)}
student = convert_qwen_to_ssa2(copy.deepcopy(teacher), ARMS["dense"]).eval()


def kv_rows(ids):
    cap = {}
    hs = []
    for l, layer in enumerate(teacher.model.layers):
        for nm, mod in (("k", layer.self_attn.k_proj), ("v", layer.self_attn.v_proj)):
            hs.append(mod.register_forward_hook(lambda m_, i_, o_, nm=nm, l=l: cap.__setitem__((nm, l), o_[0].double())))
    with torch.no_grad():
        teacher(input_ids=ids)
    for h in hs:
        h.remove()
    return {t: torch.cat([cap[(t, l)] for l in range(NL_M)], 1) for t in "kv"}


cal = kv_rows(torch.randint(0, 512, (1, 400)))
s1 = {t: cal[t].sum(0) for t in "kv"}
gram = {t: cal[t].T @ cal[t] for t in "kv"}
basis_full = LatentBasis.fit(s1, gram, 400, NL_M, KVD_M, n=1, width=KVD_M)
basis_low = LatentBasis.fit(s1, gram, 400, NL_M, KVD_M, n=4, width=4)


def logits(arm, ids, basis, chunk=W, poison=False):
    set_arm(student, ARMS[arm])
    return run_chunked(student, ids, basis, chunk, poison=poison, return_logits=True)[1]


ids = torch.randint(0, 512, (1, 230))
with torch.no_grad():
    ref = teacher(input_ids=ids).logits[:, -1]
d = float((logits("dense", ids, None) - ref).abs().max())
check("L3 dense arm through chunks == HF forward", d < 1e-4, f"max|d| {d:.1e}")

pq = convert_qwen_to_per_query(copy.deepcopy(teacher), PQConfig(window=W, sink=S, block=BLKM, n_select=KS, pool_cap=None,
                                                                 per_head=True, query_block=16, qb_chunk=2)).eval()
with torch.no_grad():
    ref_pq = pq(input_ids=ids, use_cache=False).logits[:, -1]
d = float((logits("unique", ids, None) - ref_pq).abs().max())
check("L4 raw UNIQUE arm == per_query (pool_cap=None, per head)", d < 1e-4, f"max|d| {d:.1e}")
d_sel = float((logits("unique", ids, None) - ref).abs().max())
check("L4 selection is active (differs from dense)", d_sel > 1e-4, f"max|d| {d_sel:.1e}")

for lat, raw in (("latfull", "dense"), ("ssa2", "ssa")):
    d = float((logits(lat, ids, basis_full) - logits(raw, ids, None)).abs().max())
    check(f"L5 full-rank latent: {lat} == {raw}", d < 1e-3, f"max|d| {d:.1e}")
d = float((logits("ssa2", ids, basis_low) - logits("ssa", ids, None)).abs().max())
check("L5 low-rank latent changes the output", d > 1e-4, f"max|d| {d:.1e}")

for lat in ("latfull", "ssa2"):
    a, b = logits(lat, ids, basis_low), logits(lat, ids, basis_low, poison=True)
    check(f"L6 {lat}: poisoned exact far cache -> identical logits", bool(torch.equal(a, b)),
          f"max|d| {float((a - b).abs().max()):.1e}")

for arm in ARMS:
    bas = basis_low if ARMS[arm].source == "latent" else None
    d = float((logits(arm, ids, bas, chunk=8) - logits(arm, ids, bas, chunk=32)).abs().max())
    check(f"L7 chunk 8 == chunk 32 ({arm})", d < 1e-4, f"max|d| {d:.1e}")

for arm in ("unique", "ssa2"):
    bas = basis_low if ARMS[arm].source == "latent" else None
    set_arm(student, ARMS[arm])
    toks, _ = run_chunked(student, ids, bas, W, tokens_to_generate=4)
    ext = torch.cat([ids, torch.tensor([toks[:3]])], dim=1)
    _, last = run_chunked(student, ext, bas, W, return_logits=True)
    check(f"L8 decode == prefill of extended sequence ({arm})", int(last.argmax()) == toks[3],
          f"next {int(last.argmax())} vs generated {toks[3]}")

# ---- L9-L11 (latent-coordinate summaries, research/PREREG_DB50B.md)
torch.manual_seed(1)
NL9, KVD9, D9 = 4, 8, 4                                     # 2 kv heads of dim 4
X9 = torch.randn(50, NL9 * KVD9, dtype=torch.float64) * 2 + 0.5
S9 = X9.sum(0)
G9 = X9.T @ X9
pca2 = LatentBasis.fit({"k": S9, "v": S9}, {"k": G9, "v": G9}, 50, NL9, KVD9, n=2, width=3)
r9 = 4 * 3
gen = LatentBasis.from_maps(NL9, KVD9, NL9, 3, {t: torch.randn(NL9 * KVD9) for t in "kv"},
                            {t: [torch.randn(NL9 * KVD9, r9)] for t in "kv"}, {t: [torch.randn(r9, NL9 * KVD9)] for t in "kv"})
for nm, b in (("PCA n=2", pca2), ("general maps", gen)):
    Xf = X9.float()
    z = b.encode("k", Xf)
    rr = b.n * b.width
    rec = torch.cat([z[:, g * rr:(g + 1) * rr] @ b.decoder("k", g) for g in range(len(b.U["k"]))], 1) * b.sv["k"] + b.mu["k"]
    d = float((rec - b.reconstruct("k", Xf)).abs().max())
    check(f"L9 encode @ decoder == reconstruct ({nm})", d < 1e-4, f"max|d| {d:.1e}")
    xr = b.reconstruct("k", Xf)
    worst = 0.0
    for l in range(NL9):
        q = torch.randn(1, 2, 3, 5, D9)                          # [B,Hkv,G,n,D]
        g, qt = b.q_tilde(l, q)
        zg = z[:, g * rr:(g + 1) * rr]                            # [T, r]
        for h in range(2):
            sl = slice(l * KVD9 + h * D9, l * KVD9 + (h + 1) * D9)
            lhs = torch.einsum("gtd,kd->gtk", q[0, h], xr[:, sl])
            rhs = torch.einsum("gtr,kr->gtk", qt[0, h], zg) + (q[0, h] @ b.mu["k"][sl]).unsqueeze(-1)
            worst = max(worst, float((lhs - rhs).abs().max()))
    check(f"L10 q.x^ == q~.z + q.mu for every layer / head ({nm})", worst < 1e-3, f"max|d| {worst:.1e}")

zz = torch.randn(1, 6 * 4, 5)                                   # B=1, 6 blocks of 4, r=5
qt = torch.randn(1, 2, 3, 2, 5)
mean, var, mx, mn = latent_block_stats(zz, 4)
got = lat_scores(qt, mean, var, 16)
zb = zz.view(1, 6, 4, 5)
ref = torch.empty_like(got)
qmax = torch.empty_like(got)
for h in range(2):
    for gq in range(3):
        for i in range(2):
            for c in range(6):
                qv = qt[0, h, gq, i]
                lz = zb[0, c] @ qv                                   # q~.z per token
                ref[0, h * 3 + gq, i, c] = float(qv @ zb[0, c].mean(0)) / 4 + float((qv ** 2 * zb[0, c].var(0, unbiased=False)).sum()) / 32
                qmax[0, h * 3 + gq, i, c] = float(lz.max()) / 4
check("L11 lat_scores == brute force", float((got - ref).abs().max()) < 1e-4)
qs = quest_scores(qt, mx, mn, 16)
check("L11 quest_scores >= block max of q~.z", bool((qs >= qmax - 1e-5).all()))
m1, _, x1, n1 = latent_block_stats(zz, 1)
q1 = quest_scores(qt, x1, n1, 16)
ex = torch.einsum("bhgtr,bnr->bhgtn", qt, zz).flatten(1, 2) / 4
check("L11 quest_scores == q~.z for block 1", float((q1 - ex).abs().max()) < 1e-4)

# ---- L12 arms with latent-coordinate summaries on the tiny model
for nm in ("lat", "quest", "rawsel"):
    ARMS[nm] = Arm(nm, "ssa", "latent", W, S, BLKM, KS, summary={"rawsel": "raw"}.get(nm, nm))
d = float((logits("rawsel", ids, basis_full) - logits("ssa", ids, None)).abs().max())
check("L12 raw summary + full-rank latent == raw ssa", d < 1e-3, f"max|d| {d:.1e}")
outs = {nm: logits(nm, ids, basis_low) for nm in ("ssa2", "lat", "quest")}
check("L12 lat / quest / rec summaries differ", len({tuple(o.flatten()[:32].tolist()) for o in outs.values()}) == 3)
for nm in ("lat", "quest"):
    a, b = outs[nm], logits(nm, ids, basis_low, poison=True)
    check(f"L12 {nm}: poisoned exact far cache (incl. pre-RoPE keys) -> identical", bool(torch.equal(a, b)),
          f"max|d| {float((a - b).abs().max()):.1e}")
    d = float((logits(nm, ids, basis_low, chunk=8) - logits(nm, ids, basis_low, chunk=32)).abs().max())
    check(f"L12 chunk 8 == chunk 32 ({nm})", d < 1e-4, f"max|d| {d:.1e}")
    set_arm(student, ARMS[nm])
    toks, _ = run_chunked(student, ids, basis_low, W, tokens_to_generate=4)
    ext = torch.cat([ids, torch.tensor([toks[:3]])], dim=1)
    _, last = run_chunked(student, ext, basis_low, W, return_logits=True)
    check(f"L12 decode == prefill of extended sequence ({nm})", int(last.argmax()) == toks[3])
a, b = logits("rawsel", ids, basis_low), logits("rawsel", ids, basis_low, poison=True)
check("L12 rawsel reads exact keys only for selection (poison of K/V payload -> identical)", bool(torch.equal(a, b)))

print("\nFAILED:" if FAILS else "\nALL OK", FAILS if FAILS else "")
sys.exit(1 if FAILS else 0)
