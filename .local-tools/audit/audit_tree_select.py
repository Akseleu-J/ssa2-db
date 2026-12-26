"""Checks for the tree selection and the dense-prefill ingest of src/ssa2_db/real_store.py (roadmap E4,
research/PREREG_DB52.md). CPU, tiny random Qwen2, float32; small fanout / beam so that several levels are used.

T1  node summaries == mean / per-dim variance of all tokens under the node, computed directly (rec, lat, raw)
T2  tree with an unbounded beam == flat selection (selected blocks and logits / tokens; rec, lat, raw)
T3  tree with a small beam == a naive reference beam search (loops over heads / queries; selected blocks)
T4  levels built incrementally (odd chunks, decoding) == levels rebuilt from the final block summaries
T5  tile_to: levels == levels rebuilt; tree decoding after tiling runs
T6  tree_count(NB) == summaries scored by _select at that NB; flat counts NB
T7  dense prefill + ingest, then the tail through the exact store with full attention == HF dense forward on
    the whole prompt (logits, greedy tokens); ingested exact payload == payload of the store's own prefill
T8  snapshot / restore isolates arms: A, B, A again gives A's logits exactly
T9  recall tracking: unbounded beam -> recall 1.0; a small beam -> recall in (0, 1]
Usage: python .local-tools/audit/audit_tree_select.py src      (exit 1 on failure)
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
from ssa2_db.real_store import RealStore, convert_qwen_to_real_store, dense_prefill_ingest, store_run  # noqa: E402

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
G = HQ // NKV
KVD = NKV * HD
W, S, BLK, K = 32, 4, 16, 4
F_, M_ = 4, 2                                  # fanout 4, beam 2: tree used once NB > 8 blocks
real = convert_qwen_to_real_store(copy.deepcopy(teacher)).eval()


def kv_rows(ids):
    cap, hs = {}, []
    for l, layer in enumerate(teacher.model.layers):
        for nm, mod in (("k", layer.self_attn.k_proj), ("v", layer.self_attn.v_proj)):
            hs.append(mod.register_forward_hook(lambda m_, i_, o_, nm=nm, l=l: cap.__setitem__((nm, l), o_[0].double())))
    with torch.no_grad():
        teacher(input_ids=ids)
    for h in hs:
        h.remove()
    return {t: torch.cat([cap[(t, l)] for l in range(NL)], 1) for t in "kv"}


cal = kv_rows(torch.randint(0, 512, (1, 400)))
pca = LatentBasis.fit({t: cal[t].sum(0) for t in "kv"}, {t: cal[t].T @ cal[t] for t in "kv"}, 400, NL, KVD, n=4, width=4)


def new_store(mode, summaries, select="ssa", cap=2048, beam=M_, tree=True):
    st = RealStore(NL, NKV, HD, HQ, mode, pca if mode == "latent" else None, summaries, W, S, BLK, K, capacity=cap,
                   dtype=torch.float32, rotary=real.model.rotary_emb, tree=tree, fanout=F_, beam=beam)
    st.select = select
    return st


def run(st, ids, chunk=W, gen=0):
    real.rstore = st
    return store_run(real, ids, chunk, gen)


ids = torch.randint(0, 512, (1, 1100))          # 68 blocks: levels 17, 4, 1 at fanout 4

# ---- T1 node summaries
for mode, summ in (("latent", "rec"), ("latent", "lat"), ("exact", "raw")):
    st = new_store(mode, (summ,))
    run(st, ids)
    NB = st.committed // BLK
    d = 0.0
    for lvl in (1, 2):
        span = F_ ** lvl * BLK
        for j in range(NB // F_ ** lvl):
            tok = torch.arange(j * span, (j + 1) * span)
            pm, pv = st.lev[summ][lvl]
            if summ in ("rec", "raw"):
                for l in range(NL):
                    x = st._decode("k", l, tok)                                       # [Hkv, T, D]
                    d = max(d, float((pm[l, :, j] - x.mean(1)).abs().max()), float((pv[l, :, j] - x.var(1, unbiased=False)).abs().max()))
            else:
                z = st.zk[tok].float()
                d = max(d, float((pm[j] - z.mean(0)).abs().max()), float((pv[j] - z.var(0, unbiased=False)).abs().max()))
    check(f"T1 node summaries == direct token statistics ({summ}, levels 1-2)", d < 1e-4, f"max|d| {d:.1e}")

# ---- T2 unbounded beam == flat
for mode, summ in (("latent", "rec"), ("latent", "lat"), ("exact", "raw")):
    tf, lf = run(new_store(mode, (summ,), "ssa"), ids, gen=6)
    tt, lt = run(new_store(mode, (summ,), "tree", beam=10 ** 6), ids, gen=6)
    d = float((lf - lt).abs().max())
    check(f"T2 tree with unbounded beam == flat ({summ}): logits, tokens", d < 1e-5 and tf == tt, f"max|d| {d:.1e} {tf == tt}")
    st = new_store(mode, (summ,), "tree", beam=10 ** 6)
    run(st, ids)
    NB = st.committed // BLK
    q = torch.randn(NKV, G, 3, HD)
    t = torch.tensor([[NB * BLK + 5], [NB * BLK + 40], [700]])
    a = st._select(0, q, NB, t)
    st.select = "ssa"
    b = st._select(0, q, NB, t)
    check(f"T2 tree with unbounded beam == flat ({summ}): selected blocks", bool((a == b).all()), f"{int((a != b).sum())} differ")

# ---- T3 small beam == naive reference beam search


def ref_select(st, layer, q, NB, t):
    """Reference: per query head and query, explicit loops; node statistics from the tokens directly."""
    summ, span0 = st.summary, BLK
    sizes = [NB]
    while sizes[-1] // F_ >= 1 and len(sizes) <= st.n_levels:
        sizes.append(sizes[-1] // F_)
    s = next((i for i in range(1, len(sizes)) if sizes[i] <= F_ * M_), len(sizes) - 1)
    qf, cols = st._query_feats(layer, q, t)

    def node_stats(lvl, j, h):
        tok = torch.arange(j * F_ ** lvl * span0, (j + 1) * F_ ** lvl * span0)
        if summ in ("rec", "raw"):
            x = st._decode("k", layer, tok)[h]
        else:
            x = st.zk[tok].float()[:, cols]
        return x.mean(0), x.var(0, unbiased=False)

    def score(qv, lvl, j, h):
        m, v = node_stats(lvl, j, h)
        return float(qv @ m / math.sqrt(HD) + (qv * qv) @ v / (2 * HD))

    out = torch.zeros(HQ, q.shape[2], NB, dtype=torch.bool)
    for h in range(NKV):
        for g in range(G):
            for i in range(q.shape[2]):
                qv, lim = qf[h, g, i], int(t[i]) - W + 1
                ok = lambda lvl, j: j * F_ ** lvl * span0 + BLK - 1 < lim
                cand = list(range(sizes[s]))
                lvl = s
                while True:
                    sc = [score(qv, lvl, j, h) if ok(lvl, j) else -math.inf for j in cand]
                    if lvl == 0:
                        order = sorted(range(len(cand)), key=lambda x: -sc[x])[:K]
                        for o in order:
                            if sc[o] > -math.inf:
                                out[h * G + g, i, cand[o]] = True
                        break
                    keep = [cand[o] for o in sorted(range(len(cand)), key=lambda x: -sc[x])[:M_]]
                    lvl -= 1
                    cand = [c * F_ + f for c in keep for f in range(F_)] + list(range(sizes[lvl + 1] * F_, sizes[lvl]))
    return out


for mode, summ in (("latent", "rec"), ("latent", "lat"), ("exact", "raw")):
    st = new_store(mode, (summ,), "tree")
    run(st, ids)
    NB = st.committed // BLK
    q = torch.randn(NKV, G, 4, HD)
    t = torch.tensor([[NB * BLK + 3], [NB * BLK + 60], [800], [400]])
    a = st._select(1, q, NB, t)
    b = ref_select(st, 1, q, NB, t)
    check(f"T3 tree (fanout 4, beam 2) == naive reference beam search ({summ})", bool((a == b).all()), f"{int((a != b).sum())} differ")

# ---- T4 incremental levels == rebuilt
for mode, summs in (("latent", ("rec", "lat")), ("exact", ("raw",))):
    st = new_store(mode, summs, "tree")
    run(st, ids[:, :1037], chunk=23, gen=25)
    NB = st.committed // BLK
    ref = copy.deepcopy(st)
    for s_ in summs:
        for lvl in ref.lev[s_]:
            for x in ref.lev[s_][lvl]:
                x.zero_()
    ref._update_levels(0, NB)
    d = 0.0
    for s_ in summs:
        for lvl, (pm, pv) in st.lev[s_].items():
            n_ = NB // F_ ** lvl
            if n_ == 0:
                continue
            sl = (slice(None), slice(None), slice(0, n_)) if s_ in ("rec", "raw") else (slice(0, n_),)
            d = max(d, float((pm[sl] - ref.lev[s_][lvl][0][sl]).abs().max()),
                    float((pv[sl] - ref.lev[s_][lvl][1][sl]).abs().max()))
    check(f"T4 incremental levels == rebuilt ({mode}, chunks of 23 + 25 decoded)", d < 1e-6, f"max|d| {d:.1e}")

# ---- T5 tiling
st = new_store("latent", ("rec", "lat"), "tree", cap=8192)
run(st, ids[:, :320])
st.commit()
st.tile_to(4096)
ref = copy.deepcopy(st)
NB = st.committed // BLK
for s_ in ("rec", "lat"):
    for lvl in ref.lev[s_]:
        for x in ref.lev[s_][lvl]:
            x.zero_()
ref._update_levels(0, NB)
d = max(float((st.lev[s_][lvl][i] - ref.lev[s_][lvl][i]).abs().max()) for s_ in ("rec", "lat") for lvl in st.lev[s_] for i in (0, 1))
check("T5 tiled levels == rebuilt", d < 1e-6, f"max|d| {d:.1e}")
real.rstore = st
toks = store_run(real, torch.tensor([[7]]), 1, 5)[0]
check("T5 tree decoding after tile_to runs", len(toks) == 5 and st.committed == 4096 + 6, f"committed {st.committed}")

# ---- T6 counts
st = new_store("latent", ("rec",), "tree", cap=8192)
run(st, ids[:, :320])
st.commit()
st.tile_to(4096)
q = torch.randn(NKV, G, 1, HD)
for NB in (5, 8, 9, 40, 68, 256):
    st.scored = [0, 0]
    st._select(0, q, NB, torch.tensor([[NB * BLK + W]]))
    check(f"T6 tree_count({NB}) == scored by _select", st.scored[0] == st.tree_count(NB), f"{st.scored[0]} vs {st.tree_count(NB)}")
st.select = "ssa"
st.scored = [0, 0]
st._select(0, q, 256, torch.tensor([[256 * BLK + W]]))
check("T6 flat scores every block", st.scored[0] == 256, str(st.scored))

# ---- T7 dense prefill + ingest
P = 900
full = ids[:, :1000]
with torch.no_grad():
    hf = teacher(input_ids=full)
    hf_tok = teacher.generate(full, max_new_tokens=6, do_sample=False, pad_token_id=0)[0, 1000:].tolist()
st = new_store("exact", ("raw",), "all")
dense_prefill_ingest(teacher, full[:, :P], [st], chunk=128)
tk, lg = run(st, full[:, P:], gen=6)
d = float((lg - hf.logits[0, -1]).abs().max())
check("T7 ingest + exact full attention on the tail == HF dense forward (last logits)", d < 1e-4, f"max|d| {d:.1e}")
check("T7 ingest + exact full attention: greedy tokens == HF generate", tk == hf_tok, f"{tk} vs {hf_tok}")
st2 = new_store("exact", ("raw",), "all")
run(st2, full[:, :P])
st3 = new_store("exact", ("raw",), "all")
dense_prefill_ingest(teacher, full[:, :P], [st3], chunk=128)
d = float((st2.xk[:P] - st3.xk[:P]).abs().max())
check("T7 ingested exact payload == payload of the store's own full-attention prefill", d < 1e-4, f"max|d| {d:.1e}")
check("T7 exact buffer after ingest: sink + last W-1", bool(((st3.npos < S) | (st3.npos > P - W)).all()) and st3.npos.numel() == S + W - 1,
      str(st3.npos.tolist()[:6]))
lt = new_store("latent", ("rec", "lat"), "tree")
ref_lt = new_store("latent", ("rec", "lat"), "tree")
dense_prefill_ingest(teacher, full[:, :P], [lt], chunk=128)
r_ = kv_rows(full[:, :P])                              # the same rows in one piece (dense model, no cache)
ref_lt.ingest(r_["k"].float(), r_["v"].float())
d = max(float((lt.zk[:P] - ref_lt.zk[:P]).abs().max()), float((lt.lev["rec"][1][0] - ref_lt.lev["rec"][1][0]).abs().max()))
check("T7 chunked ingest == one-shot ingest (latent codes, level-1 summaries)", d < 1e-4, f"max|d| {d:.1e}")

# ---- T8 snapshot / restore
st = new_store("latent", ("rec", "lat"), "tree")
dense_prefill_ingest(teacher, full[:, :P], [st], chunk=128)
snap = st.snapshot()
outs = []
for sel, summ in (("tree", "rec"), ("ssa", "lat"), ("tree", "rec")):
    st.restore(snap)
    st.select, st.summary = sel, summ
    outs.append(run(st, full[:, P:], gen=5))
d = float((outs[0][1] - outs[2][1]).abs().max())
check("T8 snapshot / restore: A, B, A again -> identical", d == 0.0 and outs[0][0] == outs[2][0], f"max|d| {d:.1e}")
check("T8 arms differ (B != A)", float((outs[0][1] - outs[1][1]).abs().max()) > 0)

# ---- T9 recall tracking
rs = {}
for beam in (M_, 4, 8):
    st = new_store("latent", ("rec",), "tree", beam=beam)
    st.track_recall = True
    run(st, ids, gen=4)
    rs[beam] = st.recall[0] / max(st.recall[1], 1)
    check(f"T9 recall of the flat top-K (beam {beam}) in (0, 1]", 0.0 < rs[beam] <= 1.0 and st.recall[1] > 0,
          f"{rs[beam]:.3f} of {st.recall[1]}")
check("T9 recall grows with the beam (2 -> 8)", rs[8] >= rs[M_], str({k: round(v, 3) for k, v in rs.items()}))
st = new_store("latent", ("rec",), "tree", beam=10 ** 6)
st.track_recall = True
run(st, ids, gen=4)
check("T9 unbounded beam takes the flat path (nothing to track)", st.recall == [0, 0], str(st.recall))

print("\nFAILS:", FAILS or "none")
sys.exit(1 if FAILS else 0)
