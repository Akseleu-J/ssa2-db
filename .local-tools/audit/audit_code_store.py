"""Audit of code_store.py and of RealStore mode "code" / sum8: C1 pack round trip, C2 PackedCode.read == the unpacked
quantizer of transform_code for all layouts, C3 bytes, C4 allocate vs brute force, C5 a store with a given code == a
reference exact store fed with the code's reconstruction (selection, values, decoding), C6 8-bit summaries close to fp."""
import copy
import itertools
import sys
import types

import torch

SRC = sys.argv[1]
pkg = types.ModuleType("ssa2_db")
pkg.__path__ = [SRC + "/ssa2_db"]
sys.modules["ssa2_db"] = pkg
from ssa2_db.code_store import LinearCode, PackedCode, pack, unpack  # noqa: E402
from ssa2_db.real_store import RealStore, convert_qwen_to_real_store, dense_prefill_ingest, store_run  # noqa: E402
from ssa2_db.transform_code import allocate, quantize, step_table  # noqa: E402
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

FAILS = []
PART, _, ONLY = (sys.argv[2] if len(sys.argv) > 2 else "").partition(":")   # one part, e.g. C10 or C10:raw (for parallel runs); the rest always runs


def part_of(part, seq):
    return [x for x in seq if ONLY in ("", x if isinstance(x, str) else x[0])] if PART in ("", part) else []




def check(name, cond, detail=""):
    print(f"{name:80s} {'OK' if cond else 'FAIL'} {detail}", flush=True)
    if not cond:
        FAILS.append(name)


torch.manual_seed(1)
torch.set_grad_enabled(False)
for b, n in itertools.product((1, 2, 4, 8), (1, 7, 16, 33)):
    q = torch.randint(0, 1 << b, (50, n))
    p = pack(q, b)
    if not (bool((unpack(p, b, n) == q).all()) and p.shape[1] == (n * b + 7) // 8):
        FAILS.append(f"C1 {b} {n}")
check("C1 pack / unpack round trip", not FAILS)
NL, NKV, G, HD = 3, 2, 2, 16
HQ, KVD = NKV * G, NKV * HD
DK = NL * KVD
teacher = Qwen2ForCausalLM(Qwen2Config(vocab_size=256, hidden_size=HQ * HD, intermediate_size=96, num_hidden_layers=NL, num_attention_heads=HQ,
                                       num_key_value_heads=NKV, max_position_embeddings=4096, tie_word_embeddings=False)).eval()
for lay in teacher.model.layers:
    for nm, f in (("q", 10), ("k", 10), ("v", 5), ("o", 5)):
        getattr(lay.self_attn, nm + "_proj").weight *= f
cap, hs = {}, []
for l, lay in enumerate(teacher.model.layers):
    for nm in "kv":
        hs.append(getattr(lay.self_attn, nm + "_proj").register_forward_hook(lambda m, a, o, nm=nm, l=l: cap.__setitem__((nm, l), o[0].double())))
teacher(input_ids=torch.randint(0, 256, (1, 700)))
[h.remove() for h in hs]
X = {t: torch.cat([cap[(t, l)] for l in range(NL)], 1) for t in "kv"}
steps, eps = step_table(torch.randn(100_000))
var = torch.tensor([7.0, 2.5, 1.0, 0.2], dtype=torch.float64)
for B in (4, 7, 12):
    a = allocate(var, eps, B).tolist()
    best = min(sum(float(v) * eps[k] for v, k in zip(var, c)) for c in itertools.product((0, 1, 2, 4, 8), repeat=4) if sum(c) <= B)
    got = sum(float(v) * eps[k] for v, k in zip(var, a))
    check(f"C4 allocate B={B}: within budget, near the optimum", sum(a) <= B and got <= best * 1.35, f"{a} {got:.3f} {best:.3f}")


def fit(layout, budget):
    sides = {}
    for t in "kv":
        mu = X[t].mean(0)
        x = X[t] - mu
        if layout == "raw":
            sg = x.std(0)
            sides[t] = (mu, None, None, sg, torch.full((DK,), budget // DK, dtype=torch.long))
        elif layout == "layer":
            U = [torch.linalg.eigh(x[:, l * KVD:(l + 1) * KVD].T @ x[:, l * KVD:(l + 1) * KVD] / len(x)) for l in range(NL)]
            ev = torch.cat([u[0] for u in U]).clamp_min(1e-9)
            sides[t] = (mu, [u[1] for u in U], [u[1].T for u in U], ev.sqrt(), allocate(ev, eps, budget))
        else:
            ev, U = torch.linalg.eigh(x.T @ x / len(x))
            ev = ev.clamp_min(1e-9)
            sides[t] = (mu, U, U.T, ev.sqrt(), allocate(ev, eps, budget))
    return LinearCode(layout, NL, KVD, sides, steps)


def slow(lc, t, rows):
    """The same code without packing, through transform_code.quantize."""
    mu, E, D, sg, bits = lc.sides[t]
    x = rows.double() - mu
    if E is None:
        return mu + quantize(x, sg, bits, steps)
    if lc.layout == "layer":
        E, D = torch.block_diag(*E), torch.block_diag(*D)
    return mu + quantize(x @ E, sg, bits, steps) @ D


real = convert_qwen_to_real_store(copy.deepcopy(teacher)).eval()
L, TAIL, GEN, L2 = 533, 64, 6, 1024
ids = torch.randint(0, 256, (1, L))
kw = dict(window=32, sink=4, block=16, n_select=5, capacity=L + GEN + 64, dtype=torch.float32, rotary=real.model.rotary_emb)


class CodedExact(RealStore):
    """Reference: an exact store whose far rows are replaced by the unpacked code's reconstruction."""

    def commit(self):
        if self.pending[0] is None:
            return
        n = self.pending[0][0].shape[1]
        rows = {t: torch.cat([p[i].transpose(0, 1).reshape(n, KVD) for p in self.pending], 1) for i, t in enumerate("kv")}
        rec = {t: slow(self.lc, t, rows[t]).float() for t in "kv"}
        self.pending = [tuple(rec[t][:, l * KVD:(l + 1) * KVD].reshape(n, NKV, HD).transpose(0, 1) for t in "kv") for l in range(NL)]
        super().commit()


for layout, budget in part_of("C2", (("raw", 4 * DK), ("raw", 2 * DK), ("layer", 2 * DK), ("all", 2 * DK))):
    lc = fit(layout, budget)
    pc = PackedCode(lc, 200, dtype=torch.float32)
    rows = {t: X[t][:150].float() for t in "kv"}
    pc.write(10, rows)
    tok = torch.tensor([10, 13, 77, 159])
    d = max(float((pc.read(t, l, tok) - slow(lc, t, rows[t][tok - 10])[:, l * KVD:(l + 1) * KVD]).abs().max()) for t in "kv" for l in range(NL))
    sc = max(float(X[t].abs().max()) for t in "kv")
    check(f"C2 {layout} {budget // DK}b: packed read == unpacked code", d < 2e-4 * sc, f"max|d| {d:.1e} of {sc:.1f}")
    want = sum(int(lc.sides[t][4].sum()) for t in "kv") / 8
    check(f"C3 {layout}: bytes per token", want <= pc.bytes_per_token <= want + 8 * NL * 2 and sum(p.shape[1] for p in pc.tensors()) == pc.bytes_per_token,
          f"{pc.bytes_per_token} vs {want}")
    st = RealStore(NL, NKV, HD, HQ, "code", None, ("rot",), code=PackedCode(lc, kw["capacity"], dtype=torch.float32), **kw)
    rf = CodedExact(NL, NKV, HD, HQ, "exact", None, ("rot",), **kw)
    rf.lc = lc
    out = {}
    for sel in ("ssa", "all"):
        for nm, s_ in (("code", st), ("ref", rf)):
            s_.reset()
            dense_prefill_ingest(teacher, ids[:, :L - TAIL], [s_], 100)
            s_.select, real.rstore = sel, s_
            out[(sel, nm)] = store_run(real, ids[:, L - TAIL:], 32, GEN)
        a, b = out[(sel, "code")], out[(sel, "ref")]
        d = float((a[1] - b[1]).abs().max())
        check(f"C5 {layout} {budget // DK}b {sel}: store == reference store", d < 5e-3 and a[0] == b[0], f"max|d| {d:.1e}")
    check(f"C5 {layout}: selection matters", float((out[("ssa", "code")][1] - out[("all", "code")][1]).abs().max()) > 1e-2)
    s8 = RealStore(NL, NKV, HD, HQ, "code", None, ("rot",), code=PackedCode(lc, kw["capacity"], dtype=torch.float32), sum8=True, **kw)
    dense_prefill_ingest(teacher, ids[:, :L - TAIL], [s8], 100)
    st.reset()
    dense_prefill_ingest(teacher, ids[:, :L - TAIL], [st], 100)
    NB = s8.committed // 16
    q = torch.randn(NKV, G, 5, HD) * 3
    a, b = (s_._node_scores(1, q, None, 0, None, NB) for s_ in (s8, st))
    d = float((a - b).abs().max() / b.std())
    ra = sum(len(set(x.tolist()) & set(y.tolist())) for x, y in zip(a.topk(5).indices.view(-1, 5), b.topk(5).indices.view(-1, 5))) / a.topk(5).indices.numel()
    check(f"C6 {layout}: 8-bit summaries give the same scores", d < 0.05 and ra > 0.9, f"max|d| / std {d:.3f}, top-5 overlap {ra:.2f}")
    for s_ in (s8, st):                                                     # tiling covers the packed payload
        pass
    big = RealStore(NL, NKV, HD, HQ, "code", None, ("rot",), code=PackedCode(lc, L2 + 32, dtype=torch.float32), sum8=True, **{**kw, "capacity": L2 + 32})
    dense_prefill_ingest(teacher, ids[:, :256], [big], 100)
    big.tile_to(L2)
    check(f"C7 {layout}: tile_to repeats the payload", all(bool((p[256:512] == p[:256]).all()) for p in big.code.tensors()) and big.far_bytes("rot", L2) > 0)
# C10 decoded-block cache, C11 reconstruction store, C12 Quest selection (roadmap stage E5-2)
for layout in part_of("C10", ("raw", "layer", "all")):
    lc = fit(layout, 2 * DK)
    mk = lambda cap=kw["capacity"], **k: RealStore(NL, NKV, HD, HQ, "code", None, ("rot",), code=PackedCode(lc, cap, dtype=torch.float32), **{**kw, "capacity": cap, **k})
    st, hot = mk(), mk(cache=True)
    out = []
    for s_ in (st, hot):
        dense_prefill_ingest(teacher, ids[:, :L - TAIL], [s_], 100)
        sn = s_.snapshot()
        real.rstore = s_
        one = store_run(real, ids[:, L - TAIL:], 32, 30)
        s_.restore(sn)
        assert all(h is None for h in s_.hot)
        out.append((one, store_run(real, ids[:, L - TAIL:].flip(1), 1, 30)))                # another text after restore, token by token
    d = max(float((a[1] - b[1]).abs().max()) for a, b in zip(*out))
    check(f"C10 {layout}: cache of decoded blocks gives the same run", d < 1e-5 and all(a[0] == b[0] for a, b in zip(*out)), f"max|d| {d:.1e}")
    check(f"C10 {layout}: the cache is used and bounded", 0 < hot.hits[0] < hot.hits[1] and all(h is None or len(h[0]) <= HQ * 5 for h in hot.hot), hot.hits)
    big = mk(L2 + 32, cache=True)
    dense_prefill_ingest(teacher, ids[:, :256], [big], 100)
    real.rstore = big
    store_run(real, ids[:, :16], 16, 4)
    big.reset()
    dense_prefill_ingest(teacher, ids[:, :256], [big], 100)
    big.hot = [1] * NL
    big.tile_to(L2)
    check(f"C10 {layout}: tile_to empties the cache", all(h is None for h in big.hot))
    rc = RealStore(NL, NKV, HD, HQ, "exact", None, ("rot",), recon=PackedCode(lc, 70, dtype=torch.float32), **kw)
    out = []
    for s_ in (st, rc):
        for sel in ("all", "ssa"):
            s_.reset()
            dense_prefill_ingest(teacher, ids[:, :L - TAIL], [s_], 100)
            s_.select, real.rstore = sel, s_
            out.append(store_run(real, ids[:, L - TAIL:], 32, GEN))
    d = max(float((out[i][1] - out[i + 2][1]).abs().max()) for i in (0, 1))
    check(f"C11 {layout}: exact store filled through the code == code store", d < 1e-4 and all(out[i][0] == out[i + 2][0] for i in (0, 1)), f"max|d| {d:.1e}")
# C13 the fast full path == the reference path; C14 unpacking by shifts == by the table (roadmap stage E5-3)
for layout in part_of("C13", ("raw", "all")):
    lc = fit(layout, 2 * DK)
    code_ = lambda **k: RealStore(NL, NKV, HD, HQ, "code", None, ("rot",), code=PackedCode(lc, kw["capacity"], dtype=torch.float32, table=k.pop("table", True)), sum8=True, **kw, **k)
    rec_ = lambda **k: RealStore(NL, NKV, HD, HQ, "exact", None, ("rot",), recon=PackedCode(lc, 70, dtype=torch.float32), sum8=True, **kw, **k)
    runs = {}
    for nm, s_ in (("code", code_()), ("code-shift", code_(table=False)), ("code-fast", code_(fast=True)), ("recon", rec_()), ("recon-fast", rec_(fast=True))):
        real.rstore, calls = s_, [0]
        if s_.fast:
            f_ = s_._attend_fast
            s_._attend_fast = lambda *a, f_=f_, calls=calls: (calls.__setitem__(0, calls[0] + 1), f_(*a))[1]
        runs[nm] = store_run(real, ids[:, :L], 32, GEN)                                     # the whole text through the store
        assert s_.committed == L + GEN and (calls[0] > 0) == s_.fast, (nm, calls)
        runs[nm + " payload"] = [p[:L] for p in (s_.code.tensors() if s_.mode == "code" else [s_.xk, s_.xv])]
    same = lambda a, b: (float((runs[a][1] - runs[b][1]).abs().max()), runs[a][0] == runs[b][0])
    for a, b, tag in (("code-shift", "code", "C14"), ("code-fast", "code", "C13"), ("recon-fast", "recon", "C13"), ("recon-fast", "code", "C13")):
        d, eq = same(a, b)
        check(f"{tag} {layout}: the full path with {a} == {b}", d < 1e-3 and eq, f"max|d| {d:.1e}")
    d = max(float((x - y).abs().max() / y.abs().max()) for x, y in zip(runs["recon-fast payload"], runs["recon payload"]))
    check(f"C13 {layout}: every stored key and value is the same", d < 1e-4, f"rel {d:.1e}")
    x_ = {t: X[t][:90].float() for t in "kv"}
    pc = PackedCode(lc, 90, dtype=torch.float32)
    pc.write(0, x_)
    one = {t: torch.cat([pc.read(t, l, torch.arange(90)) for l in range(NL)], 1) for t in "kv"}
    rt = PackedCode(lc, 40, dtype=torch.float32).roundtrip(x_)
    check(f"C13 {layout}: roundtrip == read layer by layer", max(float((rt[t] - one[t]).abs().max() / one[t].abs().max()) for t in "kv") < 1e-5)
# the fast path on exact keys with a budget that covers every block == the reference path; the only gap to HF is the
# block that is partly inside the window (not eligible in either path)
ref = teacher(input_ids=ids[:, :L]).logits[0, -1].float()
for summ in part_of("C13", ("rot", "quest")):
    r_ = []
    for fast in (False, True):
        ex = RealStore(NL, NKV, HD, HQ, "exact", None, ("rot", "quest"), fast=fast, **{**kw, "n_select": 10 ** 6})
        ex.summary, real.rstore = summ, ex
        r_.append(store_run(real, ids[:, :L], 32, 0)[1])
    d = float((r_[0] - r_[1]).abs().max())
    check(f"C13 fast path reading every block ({summ}) == the reference path", d < 1e-4, f"max|d| {d:.1e}; to HF {float((r_[0] - ref).abs().max()):.1e} / {float((r_[1] - ref).abs().max()):.1e}")
cache_ = dense_prefill_ingest(teacher, ids[:, :L - 1], [], 100, keep_cache=True)
d = float((teacher(input_ids=ids[:, L - 1:L], past_key_values=cache_, use_cache=True).logits[0, -1].float() - ref).abs().max())
check("C13 dense prefill keeps the HF cache on request", d < 2e-3 and dense_prefill_ingest(teacher, ids[:, :64], [], 32) is None, f"max|d| {d:.1e}")
if PART not in ("", "rest"):                                   # C12, C8, C9 are the part "rest"
    print("FAILED: " + "; ".join(FAILS) if FAILS else "ALL OK")
    sys.exit(bool(FAILS))
qs = RealStore(NL, NKV, HD, HQ, "exact", None, ("rot", "quest"), **kw)
dense_prefill_ingest(teacher, ids[:, :L - TAIL], [qs], 100)
NB, n_ = qs.committed // 16, 5
q, t_ = torch.randn(NKV, G, n_, HD) * 3, torch.arange(qs.committed + 40, qs.committed + 40 + n_).view(-1, 1)
qs.summary = "quest"
qr = qs._rope(q.flatten(0, 1), t_[:, 0]).view(q.shape)
sc = qs._node_scores(1, qr, None, 0, None, NB)
kr = qs._rope(qs.xk[:NB * 16, KVD:2 * KVD].float().view(-1, NKV, HD).transpose(0, 1), torch.arange(NB * 16)).view(NKV, NB, 16, HD)
ref = torch.maximum(qr.unsqueeze(-2) * kr.amin(2)[:, None, None], qr.unsqueeze(-2) * kr.amax(2)[:, None, None]).sum(-1) / HD ** 0.5
lg = torch.einsum("hgtd,hnbd->hgtnb", qr, kr).amax(-1) / HD ** 0.5
check("C12 quest score == sum max(q min, q max), an upper bound of the block's logits", float((sc - ref).abs().max()) < 1e-4 and bool((sc >= lg - 1e-4).all()))
sel = qs._select(1, q, NB, t_)
best = ref.flatten(0, 1).topk(5, -1).indices
check("C12 quest reads the top blocks of its own score", bool(torch.zeros_like(sel).scatter_(-1, best, True).eq(sel).all()))
real.rstore, out = qs, []
for summ in ("quest", "rot"):
    qs.reset()
    dense_prefill_ingest(teacher, ids[:, :L - TAIL], [qs], 100)
    qs.summary = summ
    out.append(store_run(real, ids[:, L - TAIL:], 32, 2)[1])
check("C12 quest and SSA select differently", float((out[0] - out[1]).abs().max()) > 1e-3)
qs.reset()
dense_prefill_ingest(teacher, ids[:, :L - TAIL], [qs], 100)
sn = qs.snapshot()
qs.K = 0
far0 = store_run(real, ids[:, L - TAIL:], 32, 0)[1]
qs.restore(sn)
qs.xk[:] = 7.0                                                              # with K = 0 nothing far may be read
check("C12 K = 0 reads only the window and the sink", torch.equal(far0, store_run(real, ids[:, L - TAIL:], 32, 0)[1]))
# C8 the fitter: bases reconstruct, budgets hold, more bytes -> less error, a code from it runs through PackedCode
from ssa2_db.code_store import CodeFitter  # noqa: E402

met = {t: [torch.eye(KVD, dtype=torch.float64) for _ in range(NL)] for t in "kv"}
ft = CodeFitter({t: X[t].sum(0) for t in "kv"}, {t: X[t].T @ X[t] for t in "kv"}, len(X["k"]), met, NL, KVD, {t: X[t][::3] for t in "kv"})
for lay in ("layer", "all"):
    E, D, ev = ft.basis[(lay, "k")]
    if lay == "layer":
        E, D = torch.block_diag(*E), torch.block_diag(*D)
    z = (X["k"].float() - ft.mu["k"]) @ E
    check(f"C8 {lay}: E D = I and the variances are the eigenvalues", float((E @ D - torch.eye(DK)).abs().max()) < 1e-3
          and float((z.var(0, unbiased=False) / ev - 1).abs().max()) < 1e-2)
for lay, bs in (("raw", (2 * DK / 2, 2 * DK / 4)), ("layer", (DK, DK / 2, DK / 4)), ("all", (DK, DK / 2, DK / 4))):
    err = []
    for B in bs:
        pc = PackedCode(ft.make(lay, B), 700, dtype=torch.float32)
        pc.write(0, {t: X[t].float() for t in "kv"})
        e = sum(float(((pc.read(t, l, torch.arange(700)) - X[t][:, l * KVD:(l + 1) * KVD]) ** 2).sum() / ((X[t] - X[t].mean(0))[:, l * KVD:(l + 1) * KVD] ** 2).sum()) for t in "kv" for l in range(NL))
        err.append(e / (2 * NL))
    check(f"C8 {lay}: error grows as bytes shrink", all(a < b for a, b in zip(err, err[1:])), [round(e, 4) for e in err])
# C9 db57b lost the variance of near-constant channels with a large mean: the sums of collect() must keep it
from ssa2_db.latent_train import add_gram  # noqa: E402

Y = [torch.cat([X["k"][i * 350:(i + 1) * 350].float(), 300 + 0.01 * torch.randn(350, 8)], 1) for i in range(2)]
Y[0][0, -8:] -= 1.4
g9, s9, naive = torch.zeros(DK + 8, DK + 8, dtype=torch.float64), torch.zeros(DK + 8, dtype=torch.float64), torch.zeros(DK + 8, dtype=torch.float64)
for y in Y:
    add_gram(y, g9, s9)
    naive += (y * y).sum(0).double()
Yd = torch.cat(Y).double()
v9, n9 = Yd.var(0, unbiased=False), len(Yd)
check("C9 variance of channels with a large mean survives the float32 sums", float((torch.diagonal(g9 / n9 - torch.outer(s9 / n9, s9 / n9)) / v9 - 1).abs().max()) < 1e-2,
      f"plain float32 sums: max rel error {float(((naive / n9 - (s9 / n9) ** 2) / v9 - 1).abs().max()):.2g}")
check("C9 add_gram == the float64 Gram matrix", float((g9 - Yd.T @ Yd).abs().max() / g9.abs().max()) < 1e-9)
try:
    C0 = {t: X[t].T @ X[t] for t in "kv"}
    # channel 0 of the keys gets zero variance, as if rounded away
    C0["k"][0, :] = C0["k"][:, 0] = X["k"][:, 0].sum() * X["k"].sum(0) / len(X["k"])
    CodeFitter({t: X[t].sum(0) for t in "kv"}, C0, len(X["k"]), met, NL, KVD, {t: X[t][::3] for t in "kv"})
    check("C9 a lost scale is refused", False)
except AssertionError as e:
    check("C9 a lost scale is refused", "do not fit" in str(e))
print("FAILED: " + "; ".join(FAILS) if FAILS else "ALL OK")
sys.exit(bool(FAILS))
