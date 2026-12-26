"""Audit of xkv_code.py and of the RealStore parts it needs (roadmap stage E6a, research/PREREG_DB61.md):
X1 full rank reads back the rows; X2 write / read == roundtrip, bytes; X3 truncation == the SVD of the group (layers not a multiple
of the group too); X4 a code store with XKVCode == an exact store fed with the roundtrip rows (landmark selection, blocks of 8);
X5 landmark scores == q . mean / sqrt d by hand, forced blocks are read, bytes of "mark"; X6 outliers == brute force; X7 a full-rank
xKV fill store == the exact store; X8 diagnostic options (db61d): centered code == the SVD of the centered rows plus the mean,
write / read == roundtrip with centering and float32 coefficients, float32 coefficients remove the fp16 rounding of large
uncentered coefficients, a side without a rank is passed through; X9 4-bit coefficients (db61d); X10 KIVI-style 4-bit (db61e).

Usage: python audit_xkv.py SRC_DIR   (SRC_DIR holds the ssa2_db package)"""
import copy
import math
import sys
import types

import torch

SRC = sys.argv[1]
pkg = types.ModuleType("ssa2_db")
pkg.__path__ = [SRC + "/ssa2_db"]
sys.modules["ssa2_db"] = pkg
from ssa2_db.real_store import RealStore, convert_qwen_to_real_store, dense_prefill_ingest, store_run  # noqa: E402
from ssa2_db.xkv_code import XKVCode, shadowkv_outliers  # noqa: E402
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"{name:80s} {'OK' if cond else 'FAIL'} {detail}", flush=True)
    if not cond:
        FAILS.append(name)


torch.manual_seed(3)
torch.set_grad_enabled(False)
NL, NKV, G, HD = 3, 2, 2, 16
HQ, KVD = NKV * G, NKV * HD
teacher = Qwen2ForCausalLM(Qwen2Config(vocab_size=256, hidden_size=HQ * HD, intermediate_size=96, num_hidden_layers=NL, num_attention_heads=HQ,
                                       num_key_value_heads=NKV, max_position_embeddings=4096, tie_word_embeddings=False)).eval()
for lay in teacher.model.layers:
    for nm, f in (("q", 10), ("k", 10), ("v", 5), ("o", 5)):
        getattr(lay.self_attn, nm + "_proj").weight *= f
real = convert_qwen_to_real_store(copy.deepcopy(teacher)).eval()
L, TAIL, GEN = 520, 56, 6
ids = torch.randint(0, 256, (1, L))
P = L - TAIL


class Rows:
    def __init__(self):
        self.k, self.v = [], []

    def ingest(self, k, v):
        self.k.append(k.float())
        self.v.append(v.float())


rows_ = Rows()
dense_prefill_ingest(teacher, ids[:, :P], [rows_], 128)
X = {"k": torch.cat(rows_.k), "v": torch.cat(rows_.v)}

# X1 / X2 / X3
for group in (2, 3):
    full = {t: min(group, NL) * KVD for t in "kv"}
    c = XKVCode(NL, KVD, full, 600, dtype=torch.float32, group=group)
    c.fit(X)
    rt = c.roundtrip(X)
    d = max(float((rt[t] - X[t]).abs().max() / X[t].abs().max()) for t in "kv")
    check(f"X1 group {group}: full rank reads back the rows", d < 1e-4, f"rel {d:.1e}")
    ranks = {"k": 5, "v": 7}
    c = XKVCode(NL, KVD, ranks, 600, dtype=torch.float32, group=group)
    c.fit(X)
    c.write(3, X)
    tok = torch.tensor([3, 10, 99, 3 + P - 1])
    rt = c.roundtrip(X)
    d = max(float((c.read(t, l, tok) - rt[t][tok - 3, l * KVD:(l + 1) * KVD]).abs().max()) for t in "kv" for l in range(NL))
    ng = math.ceil(NL / group)
    check(f"X2 group {group}: write / read == roundtrip; bytes", d < 1e-4 and c.bytes_per_token == ng * 12 * 4
          and sum(a.shape[1] for a in c.tensors()) * 4 == c.bytes_per_token, f"max|d| {d:.1e}, {c.bytes_per_token} B")
    dd = 0.0
    for t, r in ranks.items():
        for gi, g in enumerate(c.groups):
            cols = slice(g[0] * KVD, (g[-1] + 1) * KVD)
            x = X[t][:, cols].double()
            _, _, Vh = torch.linalg.svd(x, full_matrices=False)
            ref = x @ Vh[:r].T @ Vh[:r]
            dd = max(dd, float((rt[t][:, cols] - ref).abs().max() / x.abs().max()))
    check(f"X3 group {group}: truncation == SVD of the group ({[len(g) for g in c.groups]} layers)", dd < 1e-3, f"rel {dd:.1e}")

# X6 outliers
kr = torch.randn(NKV, 64, HD)
kr[1, 8:16] *= torch.linspace(-3, 3, 8).view(-1, 1)
got = shadowkv_outliers(kr, 8, 0.25)
kb = kr.view(NKV, 8, 8, HD)
mc = kb.mean(2, keepdim=True)
cos = (kb * mc).sum(-1) / (kb.norm(dim=-1) * mc.norm(dim=-1)).clamp_min(1e-12)
ref = torch.zeros(NKV, 8, dtype=torch.bool)
for h in range(NKV):
    ref[h, cos[h].amin(-1).argsort()[:2]] = True
check("X6 outliers: the least similar chunks per head", bool((got == ref).all()) and int(got.sum()) == 4, f"{got.int().tolist()}")

# X4 / X5 / X7 on the model
kw = dict(window=32, sink=4, block=8, n_select=6, capacity=L + GEN + 64, dtype=torch.float32, rotary=real.model.rotary_emb)
ranks = {"k": 9, "v": 13}
code = XKVCode(NL, KVD, ranks, kw["capacity"], dtype=torch.float32, group=2)
code.fit(X)
cs = RealStore(NL, NKV, HD, HQ, "code", None, ("mark",), code=code, cache=True, **kw)
ex = RealStore(NL, NKV, HD, HQ, "exact", None, ("mark",), recon=code, **kw)   # far rows through the code, recent rows exact
cs.ingest(X["k"], X["v"])
ex.ingest(X["k"], X["v"])
for st in (cs, ex):
    st.select, st.summary = "ssa", "mark"
outs = {}
for nm, st in (("code", cs), ("exact", ex)):
    real.rstore = st
    outs[nm] = store_run(real, ids[:, P:], 32, GEN)
d = float((outs["code"][1] - outs["exact"][1]).abs().max())
check("X4 code store with XKVCode == exact store fed with the roundtrip", d < 1e-3 and outs["code"][0] == outs["exact"][0], f"max|d| {d:.1e}")
# X5: landmark scores by hand at one layer, forced blocks, bytes
NB = ex.committed // 8
q = torch.randn(NKV, G, 1, HD)
t = torch.tensor([[ex.committed + 3]])
ex.summary = "mark"
qf, _ = ex._query_feats(1, q, t)
sc = ex._node_scores(1, qf, None, 0, None, NB)
tok = torch.arange(NB * 8)
kr_ = ex._rope(ex._decode("k", 1, tok), tok).view(NKV, NB, 8, HD).mean(2)
ref = torch.einsum("hgtd,hnd->hgtn", qf, kr_) / math.sqrt(HD)
d5 = float((sc - ref).abs().max())
ex.force = torch.zeros(NL, NKV, ex.cap // 8, dtype=torch.bool)
ex.force[1, 0, 2] = True
sel = ex._select(1, q, NB, t)
plain = sel[:G, 0, 2].all()
ex.force = None
check("X5 landmark score == q . mean / sqrt d; a forced block is read; bytes of mark", d5 < 1e-4 and bool(plain)
      and ex.far_bytes("mark", 64) == 64 * 2 * NL * KVD * 4 + 8 * NL * KVD * 4, f"max|d| {d5:.1e}")
# X7 full rank fill store == exact store
full = XKVCode(NL, KVD, {t: 2 * KVD for t in "kv"}, kw["capacity"], dtype=torch.float32, group=2)
full.fit(X)
kw16 = {**kw, "block": 16}
a = RealStore(NL, NKV, HD, HQ, "exact", None, ("rot",), recon=full, **kw16)
b = RealStore(NL, NKV, HD, HQ, "exact", None, ("rot",), **kw16)
for st in (a, b):
    st.ingest(X["k"], X["v"])
    st.select, st.summary = "ssa", "rot"
o = {}
for nm, st in (("full", a), ("exact", b)):
    real.rstore = st
    o[nm] = store_run(real, ids[:, P:], 32, GEN)
d7 = float((o["full"][1] - o["exact"][1]).abs().max())
check("X7 full-rank xKV fill store == exact store", d7 < 1e-3 and o["full"][0] == o["exact"][0], f"max|d| {d7:.1e}")
real.rstore = None
# X8 diagnostic options
Y = {t: X[t] + 300.0 * torch.randn(1, NL * KVD) for t in "kv"}                       # rows with a large common offset (Qwen keys)
r8 = 5
cc = XKVCode(NL, KVD, {t: r8 for t in "kv"}, kw["capacity"], dtype=torch.float32, group=2, center=True)
cc.fit(Y)
ref8 = []
for g in cc.groups:
    cols = slice(g[0] * KVD, (g[-1] + 1) * KVD)
    y = Y["k"][:, cols].double()
    m = y.mean(0)
    U, S_, Vh = torch.linalg.svd(y - m, full_matrices=False)
    ref8.append((U[:, :r8] * S_[:r8]) @ Vh[:r8] + m)
d8a = float((cc.roundtrip(Y)["k"].double() - torch.cat(ref8, 1)).abs().max() / torch.cat(ref8, 1).abs().max())
cc.write(0, Y)
tok8 = torch.arange(len(Y["k"]))
rt = cc.roundtrip(Y)
d8b = max(float((cc.read(t, l, tok8) - rt[t][:, l * KVD:(l + 1) * KVD]).abs().max()) for t in "kv" for l in range(NL))
c16 = XKVCode(NL, KVD, {t: 2 * KVD for t in "kv"}, kw["capacity"], dtype=torch.float16, group=2)
c32 = XKVCode(NL, KVD, {t: 2 * KVD for t in "kv"}, kw["capacity"], dtype=torch.float16, group=2, coef_dtype=torch.float32)
c16.fit(Y)
c32.fit(Y)
e16 = float((c16.roundtrip(Y)["k"] - Y["k"]).norm() / (Y["k"] - Y["k"].mean(0)).norm())
e32 = float((c32.roundtrip(Y)["k"] - Y["k"]).norm() / (Y["k"] - Y["k"].mean(0)).norm())
ko = XKVCode(NL, KVD, {"k": r8}, kw["capacity"], dtype=torch.float32, group=2)
ko.fit(Y)
pv = ko.roundtrip(Y)
check("X8 centered SVD == reference; centered write/read == roundtrip; fp32 coefficients; side passthrough",
      d8a < 1e-4 and d8b < 1e-3 and e32 < e16 and torch.equal(pv["v"], Y["v"].float()) and c32.bytes_per_token == 2 * c16.bytes_per_token,
      f"svd {d8a:.1e}, read {d8b:.1e}, centered err fp16 coef {e16:.1e} vs fp32 {e32:.1e}")
# X9 4-bit coefficients: per token and group of 32, error within half a step of the group, bytes
q4 = XKVCode(NL, KVD, {"k": 40, "v": 40}, kw["capacity"], dtype=torch.float32, group=2, coef_bits=4)
q4.fit(X)
a9 = (X["k"][:, :2 * KVD].float() - q4.mu["k"][0]) @ q4.V["k"][0]
aq = q4._q(a9)
pad = torch.nn.functional.pad(a9, (0, 24)).view(len(a9), -1, 32)
step = ((pad.amax(-1) - pad.amin(-1)) / 15).repeat_interleave(32, -1)[:, :40]
ok9 = bool(((aq - a9).abs() <= step / 2 + 1e-3 * step.clamp_min(1e-6) + 1e-4).all())
lev = len(torch.unique(((aq[:, :32] - aq[:, :32].amin(1, keepdim=True)) / step[:, :1]).round()[0]))
check("X9 4-bit coefficients: error <= half step per group of 32, <= 16 levels, bytes", ok9 and lev <= 16
      and q4.bytes_per_token == 2 * len(q4.groups) * (40 / 2 + 4 * 2), f"levels {lev}, bytes {q4.bytes_per_token}")
# X10 KIVI-style 4-bit: key coefficients per channel over 32 tokens (error <= half step), values per token, 1 row exact
kv4 = XKVCode(NL, KVD, {"k": 40, "v": 40}, kw["capacity"], dtype=torch.float32, group=2, coef_bits=4, coef_qmode="kivi")
kv4.fit(X)
ak = (X["k"][:64, :2 * KVD].float() - kv4.mu["k"][0]) @ kv4.V["k"][0]
qk = kv4._q(ak, "k")
stp = torch.cat([((ak[s:s + 32].amax(0) - ak[s:s + 32].amin(0)) / 15).expand(32, -1) for s in (0, 32)])
ok10 = bool(((qk - ak).abs() <= stp / 2 + 1e-3 * stp + 1e-4).all())
one = kv4._q(ak[:1], "k")
same_v = torch.equal(kv4._q(ak, "v"), q4._q(ak))
check("X10 KIVI 4-bit: keys per channel over 32 tokens, values per token, a single row exact", ok10 and bool((one - ak[:1]).abs().max() < 1e-3)
      and same_v, f"key err/step max {float(((qk - ak).abs() / stp.clamp_min(1e-9)).max()):.2f}")
print("AUDIT XKV:", "OK" if not FAILS else FAILS)
sys.exit(1 if FAILS else 0)
