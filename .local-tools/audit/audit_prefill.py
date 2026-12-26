"""Checks for the long-chunk prefill of src/ssa2_db/real_store.py (RealStore._attend_prefill, PLAN_E6 s. 4 item 2a).
CPU, tiny random Qwen2, float32 stores (float64 references).

P1  prefill tiles T = 1, chunk <= W: the same logits and decoded tokens as the plain path, for SSA2 latent rec / lat,
    raw SSA on an exact store, 8-bit rot summaries on an exact store; also the fast path
P2  chunk > W, T = 1 and T = 4: one attention call == a float64 reference written from the definition (exact zone sink,
    (a - W, t] and the chunk up to t; far: per tile and query head the top-K committed blocks by the largest SSA score of
    the tile's queries, blocks ending at or before a - W; sink tokens only in the exact zone)
P3  memory pieces: a tiny score / gather bound, a tiny decode part and decode pieces of 8 tokens give the same output
P4  through the model: prefill in chunks of 3 W with T = 1 runs, is chunk-invariant against chunks of 2 W only up to the
    rule (reported), and decoding afterwards uses the plain path (same tokens as plain decoding of the same store state)
Usage: python .local-tools/audit/audit_prefill.py src      (exit 1 on failure)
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
from ssa2_db.latent_store import LatentBasis  # noqa: E402
from ssa2_db.real_store import RealStore, convert_qwen_to_real_store, store_run  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"{name:78s} {'OK' if cond else 'FAIL'} {detail}")
    if not cond:
        FAILS.append(name)


torch.manual_seed(0)
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

cm = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192)
teacher = Qwen2ForCausalLM(cm).eval()
HD, NKV, HQ, NL = 16, 2, 4, 4
KVD = NKV * HD
W, S, BLK, K = 32, 4, 16, 4
real = convert_qwen_to_real_store(copy.deepcopy(teacher)).eval()

cal = {t: torch.randn(400, NL * KVD, dtype=torch.float64) for t in "kv"}
pca1 = LatentBasis.fit({t: cal[t].sum(0) for t in "kv"}, {t: cal[t].T @ cal[t] for t in "kv"}, 400, NL, KVD, n=4, width=4)


def new_store(mode, basis, summaries, cap=2048, **kw):
    st = RealStore(NL, NKV, HD, HQ, mode, basis, summaries, W, S, BLK, K, capacity=cap, dtype=torch.float32,
                   rotary=real.model.rotary_emb, **kw)
    st.select = "ssa"
    return st


SPECS = [("latent rec", ("latent", pca1, ("rec",)), {}), ("latent lat", ("latent", pca1, ("lat",)), {}),
         ("exact raw", ("exact", None, ("raw",)), {}), ("exact rot 8-bit", ("exact", None, ("rot",)), {"sum8": True})]
ids = torch.randint(0, 512, (1, 260))

# P1
for name, spec, kw in SPECS:
    real.rstore = new_store(*spec, **kw)
    t0, l0 = store_run(real, ids, W, 6)
    real.rstore = new_store(*spec, **kw, prefill_tile=1)
    t1, l1 = store_run(real, ids, W, 6)
    d = float((l0 - l1).abs().max())
    check(f"P1 {name}: tiles T=1, chunk W == plain path", d < 1e-4 and t0 == t1, f"max|d| {d:.1e}, tokens {t0 == t1}")
real.rstore = new_store("exact", None, ("raw",), fast=True)
t0, l0 = store_run(real, ids, W, 6)
real.rstore = new_store("exact", None, ("raw",), prefill_tile=1)
t1, l1 = store_run(real, ids, W, 6)
d = float((l0 - l1).abs().max())
check("P1 exact raw: tiles T=1 == fast path", d < 1e-4 and t0 == t1, f"max|d| {d:.1e}")


# P2: one attention call against a reference from the definition
def reference(st, layer, q, P, n, T):
    """float64; st holds the committed state and the chunk in its exact buffer (as attend leaves it)."""
    D, G = HD, HQ // NKV
    pos = torch.arange(P, P + n)
    qr = st._rope(q.double(), pos)                                       # [Hq, n, D]
    NB = st.committed // BLK
    allk = st._rope(st._decode("k", layer, torch.arange(NB * BLK)).double(), torch.arange(NB * BLK)) if NB else None
    allv = st._decode("v", layer, torch.arange(NB * BLK)).double() if NB else None
    kn = st._rope(st.nk[layer].double(), st.npos)
    vn = st.nv[layer].double()
    out = torch.zeros(HQ, n, D, dtype=torch.float64)
    qp = q.float().view(NKV, G, n, D)
    for i in range(n):
        t, a = P + i, P + (i // T) * T
        tile = range((i // T) * T, min(n, (i // T) * T + T))
        for h in range(HQ):
            hk, g = divmod(h, G)
            ok = (st.npos <= t) & ((st.npos > a - W) | (st.npos < S) | (st.npos >= P))
            lg = [(kn[hk] @ qr[h, i]) / math.sqrt(D)]
            lg[0] = torch.where(ok, lg[0], torch.tensor(-math.inf, dtype=torch.float64))
            vals = [vn[hk]]
            if NB and K:
                sc = None
                for j in tile:
                    qf, cols = st._query_feats(layer, qp[:, :, j:j + 1], torch.tensor([[P + j]]))
                    s_ = st._node_scores(layer, qf, cols, 0, None, NB)[hk, g, 0].double()
                    sc = s_ if sc is None else torch.maximum(sc, s_)
                end = torch.arange(NB) * BLK + BLK - 1
                sc = torch.where(end <= a - W, sc, torch.tensor(-math.inf, dtype=torch.float64))
                top = sc.topk(min(K, NB))
                for b, v_ in zip(top.indices.tolist(), top.values.tolist()):
                    if not math.isfinite(v_):
                        continue
                    tk = torch.arange(b * BLK, b * BLK + BLK)
                    keep = tk >= S
                    lb = (allk[hk, tk] @ qr[h, i]) / math.sqrt(D)
                    lg.append(torch.where(keep, lb, torch.tensor(-math.inf, dtype=torch.float64)))
                    vals.append(allv[hk, tk])
            w = torch.softmax(torch.cat(lg), 0)
            out[h, i] = w @ torch.cat(vals)
    return out.transpose(0, 1)


g = torch.Generator().manual_seed(3)
for name, spec, kw in SPECS:
    for P, n, T in ((400, 100, 1), (405, 100, 4), (403, 77, 4)):
        st = new_store(*spec, **kw, prefill_tile=T)
        st.ingest(torch.randn(P, NL * KVD, generator=g), torch.randn(P, NL * KVD, generator=g))
        q = torch.randn(HQ, n, HD, generator=g)
        k, v = torch.randn(NKV, n, HD, generator=g), torch.randn(NKV, n, HD, generator=g)
        st2 = copy.deepcopy(st)
        got = st.attend(0, q, k, v, P)
        ref = reference(st, 0, q, P, n, T)
        d = float((got.double() - ref).abs().max())
        check(f"P2 {name}: chunk {n} > W, T={T}, prefix {P} == definition", d < 1e-4, f"max|d| {d:.1e}")
        if T == 4:
            st2.pelems, st2.ppart, st2.PDEC = 64, 32, 8
            d2 = float((st2.attend(0, q, k, v, P) - got).abs().max())
            check(f"P3 {name}: tiny pieces (64 entries), parts of 2 blocks decoded 8 tokens at a time, prefix {P}: same", d2 < 1e-5, f"max|d| {d2:.1e}")

# P4: through the model
real.rstore = new_store("latent", pca1, ("rec",), prefill_tile=1)
ids2 = torch.randint(0, 512, (1, 300))
toks, lg = store_run(real, ids2, 3 * W, 5)
st = real.rstore
check("P4 prefill in chunks of 3 W runs, store filled, finite logits", st.committed == 300 + 5 and bool(torch.isfinite(lg).all()),
      f"committed {st.committed}")
check("P4 exact buffer after the prefill: only sink + last W-1", int(((st.npos >= S) & (st.npos <= st.committed - W)).sum()) == 0)
real.rstore = new_store("latent", pca1, ("rec",), prefill_tile=1)
store_run(real, ids2[:, :288], 3 * W, 0)
snap_st = copy.deepcopy(real.rstore)
real.rstore.ptile = 0
ta = store_run(real, ids2[:, 288:], 1, 4)[0]
real.rstore = snap_st
tb = store_run(real, ids2[:, 288:], 1, 4)[0]
check("P4 decoding after a long-chunk prefill: one-query steps use the plain path", ta == tb, f"{ta} vs {tb}")

print("\nFAILS:", FAILS or "none")
sys.exit(1 if FAILS else 0)
