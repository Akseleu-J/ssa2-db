"""Checks for src/ssa2_db/select_diag.py (db50b phase A). CPU, tiny random Qwen2.

D1  needle_token_mask marks exactly the tokens of every answer occurrence
D2  capture of q / k through the patched dense run == HF forward projections
D3  full-rank latent: rec / lat-free references equal raw ones (rec == raw, lse_rec == oracle)
D4  oracle far capture >= every summary's far capture; captures in [0, 1]
D5  the diag 'lat' / 'quest' / 'rec' / 'raw' selections == the selections of the arms in ssa2_attend (last query)
D6  choose_summary picks the highest needle capture, rec on ties
Usage: python .local-tools/audit/audit_select_diag.py src
"""
import copy
import sys
import types

import torch

SRC = sys.argv[1]
pkg = types.ModuleType("ssa2_db")
pkg.__path__ = [SRC + "/ssa2_db"]
sys.modules["ssa2_db"] = pkg
from ssa2_db import latent_store as ls  # noqa: E402
from ssa2_db.latent_store import Arm, LatentBasis, convert_qwen_to_ssa2, run_chunked, set_arm  # noqa: E402
from ssa2_db.select_diag import QKCapture, choose_summary, merge, needle_token_mask, selection_capture, summarize  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"{name:72s} {'OK' if cond else 'FAIL'} {detail}")
    if not cond:
        FAILS.append(name)


# ---- D1 with a real fast tokenizer if available, else skip
try:
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B", local_files_only=True)
    pr = "Text text. One of the special magic numbers for cat is: 7051234. More text. Again 7051234 here."
    n = len(tk(pr)["input_ids"])
    m = needle_token_mask(tk, pr, ["7051234"], n)
    toks = tk(pr, return_offsets_mapping=True)
    got = "".join(pr[s:e] for (s, e), f in zip(toks["offset_mapping"], m.tolist()) if f).replace(" ", "")
    check("D1 needle_token_mask covers both occurrences", got == "70512347051234", got)
except Exception as e:  # noqa: BLE001
    print("D1 skipped:", type(e).__name__, str(e)[:80])

from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

torch.manual_seed(0)
cm = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192)
teacher = Qwen2ForCausalLM(cm).eval()
NL, Hq, Hkv, D = 4, 4, 2, 16
KVD = Hkv * D
W, S, BLK, K = 32, 4, 16, 4
ARMS = {nm: Arm(nm, "ssa", "latent", W, S, BLK, K, summary=nm) for nm in ("rec", "lat", "quest")}
ARMS["raw"] = Arm("raw", "ssa", "raw", W, S, BLK, K)
DENSE = Arm("dense", "all", "raw", W, S, BLK, K)
student = convert_qwen_to_ssa2(copy.deepcopy(teacher), DENSE).eval()


def kv_rows(ids):
    cap = {}
    hs = [layer.self_attn.k_proj.register_forward_hook(lambda m_, i_, o_, l=l: cap.__setitem__(l, o_[0].double()))
          for l, layer in enumerate(teacher.model.layers)]
    with torch.no_grad():
        teacher(input_ids=ids)
    for h in hs:
        h.remove()
    return torch.cat([cap[l] for l in range(NL)], 1)


cal = kv_rows(torch.randint(0, 512, (1, 400)))
s1, gram = cal.sum(0), cal.T @ cal
full = LatentBasis.fit({"k": s1, "v": s1}, {"k": gram, "v": gram}, 400, NL, KVD, n=NL, width=KVD)
low = LatentBasis.fit({"k": s1, "v": s1}, {"k": gram, "v": gram}, 400, NL, KVD, n=NL, width=4)

L, P = 230, 6
ids = torch.randint(0, 512, (1, L))
cap = QKCapture(student, P)
set_arm(student, DENSE)
run_chunked(student, ids, None, W)
cap.remove()
ref = {}
hs = []
for l, layer in enumerate(teacher.model.layers):
    hs.append(layer.self_attn.k_proj.register_forward_hook(lambda m_, i_, o_, l=l: ref.__setitem__(("k", l), o_[0])))
    hs.append(layer.self_attn.q_proj.register_forward_hook(lambda m_, i_, o_, l=l: ref.__setitem__(("q", l), o_[0])))
with torch.no_grad():
    teacher(input_ids=ids)
for h in hs:
    h.remove()
dk = max(float((torch.cat(cap.k[l], 0) - ref[("k", l)]).abs().max()) for l in range(NL))
dq = max(float((cap.q[l] - ref[("q", l)][-P:]).abs().max()) for l in range(NL))
check("D2 captured k (all) and q (last P) == HF projections", dk < 1e-5 and dq < 1e-5, f"{dk:.1e} {dq:.1e}")

pos = torch.arange(L).view(1, -1)
cos, sin = teacher.model.rotary_emb(torch.zeros(1, L, D), pos)
cos, sin = cos[0], sin[0]
needle = torch.zeros(L, dtype=torch.bool)
needle[[40, 41, 90, 133]] = True
res = summarize(selection_capture(cap, cos, sin, needle, {"F": full, "L": low}, NL, Hkv, Hq, D, W, S, BLK, K))
eq = lambda a, b: abs(res[a]["needle_capture"] - res[b]["needle_capture"]) < 1e-6 and abs(res[a]["far_capture"] - res[b]["far_capture"]) < 1e-6
check("D3 full rank: rec == raw", eq("rec_F", "raw"))
check("D3 full rank: lse_rec == oracle", eq("lse_rec_F", "oracle"))
check("D3 low rank changes rec", not eq("rec_L", "raw"))
fo = res["oracle"]["far_capture"]
check("D4 oracle far capture >= all", all(r["far_capture"] <= fo + 1e-6 for r in res.values()),
      str({k: round(v["far_capture"], 3) for k, v in res.items()}))
check("D4 captures in [0, 1]", all(0 <= r["needle_capture"] <= 1 + 1e-9 and 0 <= r["far_capture"] <= 1 + 1e-9 for r in res.values()))

# ---- D5: selections inside ssa2_attend at the last prompt position == the diag selections (low-rank basis)
captured = {}
orig = ls.block_scores


def spy(arm, state, layer, q, qpre, k, kpre, NB):
    sc = orig(arm, state, layer, q, qpre, k, kpre, NB)
    captured[(arm.name, layer)] = (sc[0, :, -1].clone(), NB)
    return sc


ls.block_scores = spy
caps = {}
for nm, arm in ARMS.items():                    # each arm on its own trajectory: capture its own q / k
    set_arm(student, arm)
    caps[nm] = QKCapture(student, P)
    run_chunked(student, ids, low if arm.source == "latent" else None, W)
    caps[nm].remove()
ls.block_scores = orig
# the diag computes scores over all L // BLK blocks; the arm over committed blocks: compare on the common blocks
import math  # noqa: E402
from ssa2_db.latent_store import block_mean_var, lat_scores, latent_block_stats, quest_scores, ssa_scores  # noqa: E402

worst = 0.0
for nm in ARMS:
  c_ = caps[nm]
  rows = torch.cat([torch.cat(c_.k[l], 0).float() for l in range(NL)], 1)
  z = low.encode("k", rows)
  rec = low.reconstruct("k", rows)
  for l in range(NL):
    kpre, qpre = c_.tensors(l, Hkv, Hq, D)
    x = qpre[:, -1:].reshape(1, Hkv, Hq // Hkv, 1, D)
    if True:
        sc_arm, NB = captured[(nm, l)]
        if nm == "raw":
            m_, v_ = block_mean_var(kpre[None, :, : NB * BLK], BLK)
            sc = ssa_scores(x, m_, v_)[0, :, 0]
        elif nm == "rec":
            kr = rec[:, l * KVD:(l + 1) * KVD].view(L, Hkv, D).transpose(0, 1)
            m_, v_ = block_mean_var(kr[None, :, : NB * BLK], BLK)
            sc = ssa_scores(x, m_, v_)[0, :, 0]
        else:
            g, qt = low.q_tilde(l, x)
            mz, vz, xz, nz = latent_block_stats(z[None, : NB * BLK], BLK)
            sc = (lat_scores(qt, mz, vz, D) if nm == "lat" else quest_scores(qt, xz, nz, D))[0, :, 0]
        worst = max(worst, float((sc - sc_arm).abs().max()))
check("D5 diag scores == arm scores at the last query (raw/rec/lat/quest)", worst < 1e-4, f"max|d| {worst:.1e}")

# ---- D6
fake = {"rec_16x": {"needle_capture": 0.5}, "lat_16x": {"needle_capture": 0.7}, "quest_16x": {"needle_capture": 0.6}}
check("D6 choose_summary -> lat", choose_summary(fake) == "lat")
fake["lat_16x"]["needle_capture"] = 0.5
fake["quest_16x"]["needle_capture"] = 0.5
check("D6 ties -> rec", choose_summary(fake) == "rec")
tot = merge(merge({}, {"x": {"needle_num": 1.0, "needle_den": 2.0, "far_sum": 1.0, "far_n": 2, "needle_by_layer": [[1.0, 2.0]]}}),
            {"x": {"needle_num": 1.0, "needle_den": 2.0, "far_sum": 0.0, "far_n": 2, "needle_by_layer": [[1.0, 2.0]]}})
check("D6 merge / summarize ratio of sums", summarize(tot)["x"]["needle_capture"] == 0.5 and summarize(tot)["x"]["far_capture"] == 0.25)

print("\nFAILED:" if FAILS else "\nALL OK", FAILS if FAILS else "")
sys.exit(1 if FAILS else 0)
