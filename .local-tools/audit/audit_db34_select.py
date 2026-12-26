"""E-039 check (hypothesis 3, code bug): does db34's per-query selection pick what it should?

Runs the exact `_select` from the composed db34 notebook on synthetic tensors with a known
answer: probabilities concentrated on chosen blocks for each query. oracle_q must return
exactly the top-8 eligible blocks by summed group mass, never a block inside the window,
and the key mask built from it must cover exactly those blocks.
Usage: python .local-tools/audit/audit_db34_select.py
"""
import json
import math
import pathlib
import sys
import types

import torch

nb = json.load(open(pathlib.Path(__file__).resolve().parents[1] / "kaggle" / "db34" / "db34.ipynb", encoding="utf-8"))
src = "".join(next(c for c in nb["cells"] if c["id"] == "t34-models")["source"])
head = src.split("NL = len(teacher.model.layers)")[0]                 # constants + BlockScorer
sel = src[src.index("def _select("): src.index("def _masked_forward(")]
g = {"torch": torch, "math": math, "glob": __import__("glob"), "types": types}
exec(head, g)
g.update(HKV=2, HD=16, MODE={"name": "oracle_q", "carry": {}})
exec(sel, g)

torch.manual_seed(0)
B, Hq, L = 1, 12, 4096
G, BLK, NBk = Hq // 2, g["BLK"], L // g["BLK"]
qs, qe = 2048, 2048 + 256
n = qe - qs
fails = []

# probs: each query puts mass on 8 random eligible blocks (different per KV head), rest uniform-small
probs = torch.full((B, Hq, n, L), 1e-6)
truth = torch.zeros(B, 2, n, NBk, dtype=torch.bool)
for t in range(n):
    qpos = qs + t
    elig = [j for j in range(NBk) if j * BLK + BLK - 1 < qpos - g["WIN"] + 1]
    for h in range(2):
        pick = torch.tensor(elig)[torch.randperm(len(elig))[:8]]
        truth[0, h, t, pick] = True
        for b in pick.tolist():
            probs[0, h * G:(h + 1) * G, t, b * BLK:(b + 1) * BLK] += torch.rand(G, 1) + 0.5
    probs[0, :, t, qpos + 1:] = 0
probs = probs / probs.sum(-1, keepdim=True)
q = torch.randn(B, Hq, L, 16)
k = torch.randn(B, 2, L, 16)
chosen = g["_select"]("oracle_q", 0, q, k, probs, qs, qe, torch.arange(L))
d = int((chosen != truth).sum())
print(f"oracle_q picks the planted blocks: mismatches {d} of {truth.numel()} (must be 0)")
if d:
    fails.append("oracle_q selection")

# never inside the window
blk_end = torch.arange(NBk) * BLK + BLK - 1
win_start = torch.arange(qs, qe) - g["WIN"] + 1
bad = (chosen[0] & (blk_end.view(1, 1, -1) >= win_start.view(1, -1, 1))).sum()
print(f"blocks selected inside the window: {int(bad)} (must be 0)")
if bad:
    fails.append("window overlap")

# mask expansion: repeat_interleave(BLK) over blocks and over heads keeps the head order kv*G+g
keep = chosen.repeat_interleave(BLK, dim=-1).repeat_interleave(G, dim=1)
ok_heads = all(torch.equal(keep[0, h * G + gg], keep[0, h * G]) for h in range(2) for gg in range(G))
covered = int(keep[0, 0, 0].sum()) == 8 * BLK
print(f"mask: heads of a group share the KV head's blocks {ok_heads}; query 0 covers 8 x 64 keys {covered}")
if not (ok_heads and covered):
    fails.append("mask expansion")
print("FAIL:", fails) if fails else print("selection code behaves as specified")
sys.exit(1 if fails else 0)
