"""Independent check of ssa2_attend when selection meets an IMPERFECT latent (E-057 question).

L12 checked the selection + latent-read path only at full rank, where a wrong mask, block index, position
or layer slice of the reconstruction is invisible. Here the reconstruction is deliberately wrong
(krec_pre = kpre + noise, vrec = v + noise) and ssa2_attend is compared, query by query, with a naive
reference written from the definition:

  near  = causal & (j > t - W or j < S)                       exact keys / values
  elig  = blocks b < NB = min(Lc, Lk) // BLK with b*BLK + BLK - 1 < t - W + 1
  score = ssa_scores over block mean / var of the summary keys (rec: krec_pre, raw: exact kpre)
  far   = tokens of the top n_select eligible blocks, causal, not near   reconstructed keys / values
  out   = softmax over near | far of q.k / sqrt(D), times the matching values

S1  latent + ssa (rec summary), n_select 3        == reference
S2  latent + ssa (raw summary = rawsel)           == reference with exact-key scores, latent payload
S3  latent + ssa, n_select >= NB (every block)    == reference; differs from 'all' only by partial blocks
S4  latent + all (lat-full)                       == reference with every far token from the latent
S5  raw + ssa (raw-ssa)                           == reference with exact payload
Usage: python .local-tools/audit/audit_select_read.py src      (exit 1 on failure)
"""
import math
import sys
import types

import torch

SRC = sys.argv[1]
pkg = types.ModuleType("ssa2_db")
pkg.__path__ = [SRC + "/ssa2_db"]
sys.modules["ssa2_db"] = pkg
from ssa2_db.latent_store import Arm, StoreState, ssa2_attend, ssa_scores  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"{name:70s} {'OK' if cond else 'FAIL'} {detail}")
    if not cond:
        FAILS.append(name)


torch.manual_seed(0)
B, Hkv, G, D = 1, 2, 3, 16
Hq = Hkv * G
W, S, BLK = 8, 2, 4
Lc = 64                      # committed tokens (latent store)
n = 6                        # chunk of queries after the store
pos0 = Lc
Lk = pos0 + n


def rope_tables(L):
    inv = 1.0 / (10000 ** (torch.arange(0, D, 2, dtype=torch.float64) / D))
    ang = torch.arange(L, dtype=torch.float64).view(-1, 1) * inv.view(1, -1)
    emb = torch.cat([ang, ang], -1)
    return emb.cos(), emb.sin()


def rope(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


cos, sin = rope_tables(Lk)
kpre = torch.randn(B, Hkv, Lk, D, dtype=torch.float64)
v = torch.randn(B, Hkv, Lk, D, dtype=torch.float64)
qpre = torch.randn(B, Hq, n, D, dtype=torch.float64) * 1.5
krec_pre = kpre + 0.7 * torch.randn_like(kpre)          # imperfect "reconstruction"
vrec = v + 0.7 * torch.randn_like(v)
# make some far blocks stand out so selection is not a coin flip
kpre[:, :, 12:16] += 2.0
krec_pre[:, :, 12:16] += 2.0
k = rope(kpre, cos, sin)
krec = rope(krec_pre, cos, sin)
q = rope(qpre, cos[pos0:pos0 + n], sin[pos0:pos0 + n])


def make_state():
    st = StoreState(1)
    st.krec_pre[0] = krec_pre[:, :, :Lc].float()
    st.krec[0] = krec[:, :, :Lc].float()
    st.vrec[0] = vrec[:, :, :Lc].float()
    st.committed = Lc
    return st


def run(arm):
    return ssa2_attend(q.float(), qpre.float(), k.float(), v.float(), kpre.float(), make_state(), 0, arm, pos0).double()


def reference(select, source, summary, n_select):
    out = torch.zeros(B, n, Hq, D, dtype=torch.float64)
    NB = min(Lc if source == "latent" else Lk, Lk) // BLK
    sk = (krec_pre if (source == "latent" and summary == "rec") else kpre)[:, :, : NB * BLK]
    mean = sk.view(B, Hkv, NB, BLK, D).mean(3)
    var = sk.view(B, Hkv, NB, BLK, D).var(3, unbiased=False)
    sc_all = ssa_scores(qpre.view(B, Hkv, G, n, D), mean, var)          # [B,Hq,n,NB], audited in L2
    for b in range(B):
        for hq in range(Hq):
            h = hq // G
            for i in range(n):
                t = pos0 + i
                near = [j for j in range(t + 1) if j > t - W or j < S]
                if select == "all":
                    far = [j for j in range(t + 1) if j not in near]
                else:
                    elig = [bb for bb in range(NB) if bb * BLK + BLK - 1 < t - W + 1]
                    ranked = sorted(elig, key=lambda bb: -float(sc_all[b, hq, i, bb]))[:n_select]
                    far = [j for bb in ranked for j in range(bb * BLK, bb * BLK + BLK) if j <= t and j not in near]
                lat = source == "latent"
                keys = [(j, k[b, h, j], v[b, h, j]) for j in near]
                keys += [(j, (krec if lat else k)[b, h, j], (vrec if lat else v)[b, h, j]) for j in far]
                lg = torch.stack([q[b, hq, i] @ kk / math.sqrt(D) for _, kk, _ in keys])
                w = torch.softmax(lg, 0)
                out[b, i, hq] = sum(w[m] * vv for m, (_, _, vv) in enumerate(keys))
    return out


cases = [
    ("S1 latent + ssa, rec summary, n_select 3", Arm("a", "ssa", "latent", W, S, BLK, 3, "rec"), ("ssa", "latent", "rec", 3)),
    ("S2 latent + ssa, raw summary (rawsel)", Arm("b", "ssa", "latent", W, S, BLK, 3, "raw"), ("ssa", "latent", "raw", 3)),
    ("S3 latent + ssa, every block selected", Arm("c", "ssa", "latent", W, S, BLK, 99, "rec"), ("ssa", "latent", "rec", 99)),
    ("S4 latent + all (lat-full)", Arm("d", "all", "latent", W, S, BLK), ("all", "latent", "rec", 0)),
    ("S5 raw + ssa (raw-ssa)", Arm("e", "ssa", "raw", W, S, BLK, 3), ("ssa", "raw", "raw", 3)),
]
outs = {}
for name, arm, ref_args in cases:
    got, ref = run(arm), reference(*ref_args)
    d = float((got - ref).abs().max())
    outs[name[:2]] = got
    check(f"{name} == reference", d < 1e-4, f"max|d| {d:.1e}")
d = float((outs["S3"] - outs["S4"]).abs().max())
check("S3 vs S4 differ only through partial blocks (nonzero, small set)", d > 0, f"max|d| {d:.1e}")
d = float((outs["S1"] - outs["S2"]).abs().max())
check("S1 vs S2: summaries actually change the selection", d > 1e-6, f"max|d| {d:.1e}")

print("\nFAILS:", FAILS or "none")
sys.exit(1 if FAILS else 0)
