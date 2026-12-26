"""Checks for src/ssa2_db/real_store.py (roadmap E3, research/PREREG_DB51.md). CPU, tiny random Qwen2, float32.

The real store must give the outputs of the simulation in latent_store.py (already audited L1-L12, S1-S5)
while holding only codes + summaries for far tokens.

R1  real store == latent_store.run_chunked (last prefill logits) for: SSA2 rec summary, SSA2 lat summary,
    full decompression (lat-full), raw SSA on an exact store; PCA basis (1 group), PCA with 2 groups (lat),
    general linear maps (decoder != encoder^T)
R2  greedy decoding through the store == decoding through the simulation (tokens)
R3  chunk-size invariance of the real store (8 vs 32)
R4  no exact far token is kept: after every commit the exact buffer holds only sink + last W-1 positions
R5  full decompression in slices of 8 tokens (online softmax) == one slice
R6  tile_to: summaries of the repeated part == summaries recomputed from the repeated payload; decoding runs
R7  far_bytes == bytes of the stored payload + summaries
R8  blocked_sdpa == torch SDPA (bool / float / per-head mask, causal, GQA) with each call under the score bound;
    HF attention really goes through bounded_sdpa (calls counted), logits and dense_prefill_ingest payload unchanged
Usage: python .local-tools/audit/audit_real_store.py src      (exit 1 on failure)
"""
import copy
import sys
import types

import torch

SRC = sys.argv[1]
pkg = types.ModuleType("ssa2_db")
pkg.__path__ = [SRC + "/ssa2_db"]
sys.modules["ssa2_db"] = pkg
from ssa2_db.latent_store import Arm, LatentBasis, convert_qwen_to_ssa2, run_chunked, set_arm  # noqa: E402
from ssa2_db.real_store import (RealStore, blocked_sdpa, bounded_sdpa, convert_qwen_to_real_store,  # noqa: E402
                                dense_prefill_ingest, store_run)

FAILS = []


def check(name, cond, detail=""):
    print(f"{name:74s} {'OK' if cond else 'FAIL'} {detail}")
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

sim = convert_qwen_to_ssa2(copy.deepcopy(teacher), Arm("x", "all", "raw", W, S, BLK, K)).eval()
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
s1 = {t: cal[t].sum(0) for t in "kv"}
gram = {t: cal[t].T @ cal[t] for t in "kv"}
pca1 = LatentBasis.fit(s1, gram, 400, NL, KVD, n=4, width=4)              # one group, r = 16
pca2 = LatentBasis.fit(s1, gram, 400, NL, KVD, n=2, width=4)              # two groups
g_ = torch.Generator().manual_seed(1)
enc = {t: [torch.randn(NL * KVD, 16, generator=g_) * 0.2] for t in "kv"}
dec = {t: [torch.randn(16, NL * KVD, generator=g_) * 0.2] for t in "kv"}
gen = LatentBasis.from_maps(NL, KVD, NL, 4, {t: s1[t].float() / 400 for t in "kv"}, enc, dec)


def new_store(mode, basis, summaries, select="ssa", cap=1024, slice_tokens=1 << 16):
    st = RealStore(NL, NKV, HD, HQ, mode, basis, summaries, W, S, BLK, K, capacity=cap, dtype=torch.float32,
                   rotary=real.model.rotary_emb, slice_tokens=slice_tokens)
    st.select = select
    return st


def real_logits(st, ids, chunk=W, gen_=0):
    real.rstore = st
    return store_run(real, ids, chunk, gen_)


def sim_logits(arm, ids, basis, gen_=0):
    set_arm(sim, arm)
    return run_chunked(sim, ids, basis, W, gen_, return_logits=True)


ids = torch.randint(0, 512, (1, 230))
cases = [
    ("SSA2 rec, PCA", Arm("a", "ssa", "latent", W, S, BLK, K, "rec"), pca1, ("latent", pca1, ("rec",), "ssa")),
    ("SSA2 lat, PCA", Arm("b", "ssa", "latent", W, S, BLK, K, "lat"), pca1, ("latent", pca1, ("lat",), "ssa")),
    ("SSA2 lat, PCA 2 groups", Arm("c", "ssa", "latent", W, S, BLK, K, "lat"), pca2, ("latent", pca2, ("lat",), "ssa")),
    ("SSA2 rec, general maps", Arm("d", "ssa", "latent", W, S, BLK, K, "rec"), gen, ("latent", gen, ("rec",), "ssa")),
    ("lat-full (full decompression), PCA", Arm("e", "all", "latent", W, S, BLK, K), pca1, ("latent", pca1, ("rec",), "all")),
    ("raw SSA on an exact store", Arm("f", "ssa", "raw", W, S, BLK, K), None, ("exact", None, ("raw",), "ssa")),
]
for name, arm, basis, spec in cases:
    st = new_store(*spec)
    toks_r, lr = real_logits(st, ids, gen_=5)
    toks_s, ls = sim_logits(arm, ids, basis, gen_=5)
    d = float((lr - ls[0]).abs().max())
    check(f"R1 {name}: real store == simulation", d < 1e-4, f"max|d| {d:.1e}")
    check(f"R2 {name}: decoded tokens equal", toks_r == toks_s, f"{toks_r} vs {toks_s}")

for spec in (("latent", pca1, ("rec",), "ssa"), ("latent", pca1, ("lat",), "ssa"), ("exact", None, ("raw",), "ssa")):
    a = real_logits(new_store(*spec), ids, chunk=8)[1]
    b = real_logits(new_store(*spec), ids, chunk=32)[1]
    d = float((a - b).abs().max())
    check(f"R3 chunk 8 == chunk 32 ({spec[0]}, {spec[2][0]})", d < 1e-4, f"max|d| {d:.1e}")

# R4: watch the exact buffer after every commit
st = new_store("latent", pca1, ("rec",))
bad = []
orig = st.commit


def watched():
    orig()
    p = st.npos
    if not bool(((p < S) | (p > st.committed - W)).all()) or p.numel() > S + W - 1:
        bad.append((st.committed, p.tolist()))


st.commit = watched
real_logits(st, ids, gen_=40)
check("R4 exact buffer holds only sink + last W-1 positions after every commit", not bad, str(bad[:1]))

a = real_logits(new_store("latent", pca1, ("rec",), "all", slice_tokens=8), ids)[1]
b = real_logits(new_store("latent", pca1, ("rec",), "all"), ids)[1]
d = float((a - b).abs().max())
check("R5 full decompression in slices of 8 == one slice", d < 1e-5, f"max|d| {d:.1e}")

# R6: tiling
ids2 = torch.randint(0, 512, (1, 160))
st = new_store("latent", pca1, ("rec", "lat"), cap=2048)
real_logits(st, ids2)
st.commit()
L0 = st.committed - st.committed % BLK
assert L0 == 160, L0
st.tile_to(1000 - 1000 % BLK)
ref = copy.deepcopy(st)
NB = st.committed // BLK
ref._block_stats(0, NB)
d = max(float((st.bmean[:, :, :NB] - ref.bmean[:, :, :NB]).abs().max()), float((st.bvar[:, :, :NB] - ref.bvar[:, :, :NB]).abs().max()),
        float((st.zmean[:NB] - ref.zmean[:NB]).abs().max()), float((st.zvar[:NB] - ref.zvar[:NB]).abs().max()))
check("R6 tiled summaries == summaries recomputed from the tiled payload", d < 1e-5, f"max|d| {d:.1e}")
real.rstore = st
toks = store_run(real, torch.tensor([[7]]), 1, 6)[0]
check("R6 decoding after tile_to runs (positions continue, finite)", len(toks) == 6 and st.committed == 992 + 1 + 6,
      f"committed {st.committed}")

st = new_store("latent", pca1, ("rec",))
real_logits(st, ids)
L_ = st.committed
got = L_ * 2 * st.r * 4 + (L_ // BLK) * 2 * NL * KVD * 4
check("R7 far_bytes (latent, rec) == payload + summaries", st.far_bytes("rec") == got, f"{st.far_bytes('rec')} vs {got}")
st = new_store("exact", None, ("raw",))
real_logits(st, ids)
got = L_ * 2 * NL * KVD * 4 + (L_ // BLK) * 2 * NL * KVD * 4
check("R7 far_bytes (exact, raw) == payload + summaries", st.far_bytes("raw") == got, f"{st.far_bytes('raw')} vs {got}")

# R8: the memory bound of the HF attention (db62 v5 OOM, research/ERRORS.md ERR-019)
import torch.nn.functional as F_  # noqa: E402

_orig, _shapes = F_.scaled_dot_product_attention, []


def _count(*a, **k):
    _shapes.append(tuple(a[0].shape[1:3]) + (a[1].shape[-2],))
    return _orig(*a, **k)


worst, over = 0.0, 0
for H_, Hk_, n_, L_ in [(28, 4, 64, 300), (28, 28, 64, 300), (12, 2, 300, 300), (8, 8, 1, 500)]:
    q_, k_, v_ = torch.randn(1, H_, n_, 16), torch.randn(1, Hk_, L_, 16), torch.randn(1, Hk_, L_, 16)
    kr_, vr_ = k_.repeat_interleave(H_ // Hk_, 1), v_.repeat_interleave(H_ // Hk_, 1)
    bm_ = (torch.arange(n_)[:, None] + (L_ - n_) >= torch.arange(L_)[None, :])[None, None]
    cases = [dict(attn_mask=bm_), dict(attn_mask=torch.zeros(1, 1, n_, L_).masked_fill(~bm_, float("-inf"))),
             dict(attn_mask=bm_.expand(1, H_, n_, L_).clone()), dict()] + ([dict(is_causal=True)] if n_ == L_ else [])
    for kw_ in cases:
        ref_ = _orig(q_, kr_, vr_, **kw_)
        for gqa_ in ([False, True] if Hk_ != H_ and kw_.get("attn_mask") is None or (Hk_ != H_ and kw_["attn_mask"].shape[1] == 1)
                     else [False]):
            _shapes.clear()
            got_ = blocked_sdpa(_count, q_, k_ if gqa_ else kr_, v_ if gqa_ else vr_, enable_gqa=gqa_, max_elems=2400, **kw_)
            worst = max(worst, float((got_ - ref_).abs().max()))
            over += sum(h * n * L > 2400 for h, n, L in _shapes)
check("R8 blocked_sdpa == torch SDPA (masks, causal, GQA), every call under the bound", worst < 1e-5 and over == 0,
      f"max|d| {worst:.1e}, calls over the bound {over}")
tS = copy.deepcopy(teacher)
tS.config._attn_implementation = "sdpa"
idsS = torch.randint(0, 512, (1, 96))
with torch.no_grad():
    l0 = tS(input_ids=idsS).logits[0, -1]
    F_.scaled_dot_product_attention = _count
    _shapes.clear()
    try:
        with bounded_sdpa(64):
            l1 = tS(input_ids=idsS).logits[0, -1]
    finally:
        F_.scaled_dot_product_attention = _orig
n_calls = len(_shapes)
dS = float((l0 - l1).abs().max())
check("R8 HF attention goes through bounded_sdpa: logits unchanged, blocked calls", dS < 1e-5 and n_calls > NL,
      f"max|d| {dS:.1e}, {n_calls} SDPA calls for {NL} layers")
s0, s1 = new_store("exact", None, ("raw",), cap=256), new_store("exact", None, ("raw",), cap=256)
dense_prefill_ingest(tS, idsS, [s0], chunk=32)
import ssa2_db.real_store as rs_  # noqa: E402
_bound = rs_.BOUNDED_SDPA_ELEMS
try:
    rs_.bounded_sdpa.__init__.__defaults__ = (64,)
    dense_prefill_ingest(tS, idsS, [s1], chunk=32)
finally:
    rs_.bounded_sdpa.__init__.__defaults__ = (_bound,)
dP = float((s0.xk[:96] - s1.xk[:96]).abs().max())
check("R8 dense_prefill_ingest with a tiny bound: same payload, SDPA restored", dP < 1e-5 and F_.scaled_dot_product_attention is _orig,
      f"max|d| {dP:.1e}")

print("\nFAILS:", FAILS or "none")
sys.exit(1 if FAILS else 0)
