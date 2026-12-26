"""select_diag.two_stage_capture (PREREG_DB53 phase A) against the audited selection_capture and a naive loop.

E1  top-K by raw / rec / lat alone == selection_capture (same needle and far capture)
E2  two stages with every block as a candidate == lse_rec (reconstruction) / oracle (exact keys) of selection_capture
E3  rot and rec with C < NB == naive loops over layers, heads, queries, blocks (wide, two, far share, blocks decoded)
E4  choose_two_stage on synthetic tables follows the written rule
E5  the dense attention behind every number == the attention output of a real Qwen2 forward
Usage: python .local-tools/audit/audit_two_stage_diag.py src      (exit 1 on failure)
"""
import math
import sys
import types

import torch

pkg = types.ModuleType("ssa2_db")
pkg.__path__ = [sys.argv[1] + "/ssa2_db"]
sys.modules["ssa2_db"] = pkg
from ssa2_db.latent_store import LatentBasis  # noqa: E402
from ssa2_db.select_diag import (choose_two_stage, merge_two_stage, selection_capture, summarize, summarize_two_stage,  # noqa: E402
                                 two_stage_capture)

FAILS = []


def check(n, c, d=""):
    print(f"{n:80s} {'OK' if c else 'FAIL'} {d}")
    FAILS.extend([] if c else [n])


torch.manual_seed(0)
NL, Hkv, G, D, W, S, BLK, K, L, P = 2, 2, 2, 16, 32, 4, 8, 3, 331, 5
Hq, KVD = Hkv * G, Hkv * D
rows = torch.randn(L, NL * KVD)
rows[96:104] += 1.5
q = {l: torch.randn(P, Hq * D) * 2.5 for l in range(NL)}
inv = 1.0 / (10000 ** (torch.arange(0, D, 2) / D))
ang = torch.arange(L).view(-1, 1) * inv
cos, sin = torch.cat([ang, ang], -1).cos(), torch.cat([ang, ang], -1).sin()
needle = torch.zeros(L, dtype=torch.bool)
needle[97:102] = needle[200:203] = True
X = rows.double()
basis = LatentBasis.fit({t: X.sum(0) for t in "kv"}, {t: X.T @ X for t in "kv"}, L, NL, KVD, n=NL, width=8)
NB = L // BLK
A = (NL, Hkv, Hq, D, W, S, BLK, K)
raw_part = two_stage_capture(rows, q, cos, sin, needle, basis, *A, (K, 9, NB))
got = summarize_two_stage(raw_part)
cap = types.SimpleNamespace(P=P, q=q, k={l: [rows[:, l * KVD:(l + 1) * KVD]] for l in range(NL)})
cap.tensors = lambda l, hkv, hq, d: (cap.k[l][0].view(L, hkv, d).transpose(0, 1), q[l].view(P, hq, d).transpose(0, 1))
ref = summarize(selection_capture(cap, cos, sin, needle, {"b": basis}, NL, Hkv, Hq, D, W, S, BLK, K))
eq = lambda a, b: abs(a - b) < 1e-5
for s, r in (("raw", "raw"), ("rec", "rec_b"), ("lat", "lat_b")):
    g = got[f"{s}|{K}"]
    check(f"E1 {s} alone == selection_capture", eq(g["wide_needle"], ref[r]["needle_capture"]) and eq(g["two_needle"], g["wide_needle"])
          and eq(g["wide_far"], ref[r]["far_capture"]), f"{g['wide_needle']:.4f} {ref[r]['needle_capture']:.4f}")
for s, r in (("rec", "lse_rec_b"), ("rot", "lse_rec_b"), ("lat", "lse_rec_b"), ("raw", "oracle"), ("rawrot", "oracle")):
    g = got[f"{s}|{NB}"]
    check(f"E2 {s}, every block a candidate == {r}", eq(g["two_needle"], ref[r]["needle_capture"]) and eq(g["two_far"], ref[r]["far_capture"]),
          f"{g['two_needle']:.4f} {ref[r]['needle_capture']:.4f}")

rec = basis.reconstruct("k", rows)


def rope(x, p):
    a, b = x[: D // 2], x[D // 2:]
    c, s = torch.cos(p * inv), torch.sin(p * inv)
    return torch.cat([a * c - b * s, b * c + a * s])


for name in ("rec", "rot"):
    num = [0.0, 0.0, 0.0, 0.0, 0.0]
    n_ok = union = 0
    for l in range(NL):
        for i in range(P):
            t, dec = L - P + i, set()
            for h in range(Hq):
                qv, kv = q[l][i, h * D:(h + 1) * D], h // G
                at = lambda M, j: M[j, l * KVD + kv * D: l * KVD + (kv + 1) * D]
                qr = rope(qv, t)
                w = torch.softmax(torch.stack([qr @ rope(at(rows, j), j) for j in range(t + 1)]) / math.sqrt(D), 0)
                el = [b for b in range(NB) if b * BLK + BLK - 1 <= t - W]
                sc, ms = {}, {}
                for b in el:
                    ks = torch.stack([rope(at(rec, j), j) if name == "rot" else at(rec, j) for j in range(b * BLK, b * BLK + BLK)])
                    u = qr if name == "rot" else qv
                    sc[b] = float(u @ ks.mean(0) / math.sqrt(D) + (u * u) @ ks.var(0, unbiased=False) / (2 * D))
                    js = [j for j in range(b * BLK, b * BLK + BLK) if j >= S]
                    ms[b] = float(torch.logsumexp(torch.stack([qr @ rope(at(rec, j), j) for j in js]) / math.sqrt(D), 0))
                wide = sorted(el, key=lambda b: -sc[b])[:9]
                two = sorted(wide, key=lambda b: -ms[b])[:K]
                dec |= set(wide)
                mass = lambda bs, f: sum(float(w[j]) for b in bs for j in range(b * BLK, b * BLK + BLK) if j >= S and (not f or needle[j]))
                far = mass(range(el[-1] + 1), False) + sum(float(w[j]) for j in range((el[-1] + 1) * BLK, min(t - W + 1, NB * BLK)))
                num[0] += mass(wide, True)
                num[1] += mass(two, True)
                num[2] += mass(el, True)
                num[3] += mass(wide, False) / far
                num[4] += mass(two, False) / far
                n_ok += 1
            union += len(dec)
    g = got[f"{name}|9"]
    want = [num[0] / num[2], num[1] / num[2], num[3] / n_ok, num[4] / n_ok, union / (NL * P)]
    have = [g["wide_needle"], g["two_needle"], g["wide_far"], g["two_far"], g["blocks_decoded_per_step"]]
    check(f"E3 {name}: naive loops agree", all(abs(a - b) < 1e-4 for a, b in zip(want, have)), str([round(x, 4) for x in have]))
m = summarize_two_stage(merge_two_stage(merge_two_stage({}, raw_part), raw_part))
check("E3 merging a part with itself keeps every share", all(eq(m[k]["two_needle"], got[k]["two_needle"]) for k in got))


def tab(rec_, rot_, one, full):
    d_ = {f"{s}|{c}": {"two_needle": v} for s, vs in (("rec", rec_), ("rot", rot_)) for c, v in zip((64, 128, 256), vs)}
    return d_ | {"rec|32": {"wide_needle": one}, "rec|4096": {"two_needle": full}, "rot|4096": {"two_needle": full}}


pick = lambda *a_: tuple(choose_two_stage(tab(*a_))[k] for k in ("summary", "C", "reach_ok", "gain_ok", "go"))
cases = {"rot wins, C 128": (pick((.3, .4, .5), (.5, .79, .8), .2, .9), ("rot", 128, True, True, True)),
         "out of reach": (pick((.3, .4, .5), (.1, .2, .5), .2, .9), ("rec", 256, False, True, False)),
         "no gain: selection is fine already": (pick((.9, .9, .9), (.1, .2, .3), .85, .95), ("rec", 64, True, False, False))}
for n_, (g_, w_) in cases.items():
    check(f"E4 rule: {n_}", g_ == w_, str(g_))
# E5: the dense attention of the diagnostic == the model's own attention output (this catches the db50b defect)
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

mdl = Qwen2ForCausalLM(Qwen2Config(vocab_size=99, hidden_size=Hq * D, intermediate_size=64, num_hidden_layers=NL, num_attention_heads=Hq,
                                   num_key_value_heads=Hkv)).eval()
c_, hs = {}, []
for l, lay in enumerate(mdl.model.layers):
    for nm in "qkv":
        hs.append(getattr(lay.self_attn, nm + "_proj").register_forward_hook(lambda m_, a_, o_, k_=(nm, l): c_.__setitem__(k_, o_[0])))
    hs.append(lay.self_attn.o_proj.register_forward_hook(lambda m_, a_, o_, l=l: c_.__setitem__(("o", l), a_[0][0])))
with torch.no_grad():
    mdl(input_ids=torch.randint(0, 99, (1, L)))
    cs, sn = mdl.model.rotary_emb(torch.zeros(1, L, D), torch.arange(L)[None])
kv = {t_: torch.cat([c_[(t_, l)] for l in range(NL)], 1) for t_ in "kv"}
r5 = two_stage_capture(kv["k"], {l: c_[("q", l)][-P:] for l in range(NL)}, cs[0], sn[0], needle, basis, *A, (K, 9), kv["v"],
                       {l: c_[("o", l)][-P:] for l in range(NL)})
check("E5 dense attention output == o_proj input of the model", r5["attn_rel_err"] < 1e-5, f"{r5['attn_rel_err']:.1e}")
print("FAILED: " + "; ".join(FAILS) if FAILS else "ALL OK")
sys.exit(bool(FAILS))
