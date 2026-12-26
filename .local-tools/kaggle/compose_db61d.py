"""Compose the db61d kernel: why xKV collapsed in db61a (research/DIAG_DB61D.md, E-076). Diagnostic, not a gate.

Same model (Qwen2.5-1.5B), same RULER prompts (seed 56, 32K), the first 6 prompts of each of the 4 NIAH tasks (24, paired with
db61a). Every arm reads the whole prompt through the code (select all), so only the code differs:
  all16-all     our code (reference)              xkv16      xKV 16x as in db61a (fp16, uncentered): must repeat db61a
  xkv16-f32     xKV 16x, coefficients and bases in float32 (fp16 rounding out)
  xkv16-c       xKV 16x, centered (prompt mean per group subtracted, stored with the basis), fp16
  xkv16-cf32    centered and float32 (the best case of truncated SVD at 16x)
  xkv16-k       xKV 16x on the keys only, exact values        xkv16-v    on the values only, exact keys
  xkv8, xkv4, xkv2   xKV at 8x, 4x, 2x (fp16, uncentered, as in db61a)    xkv-full   full rank in fp16 (the path db61a never checked)
  xkv16-q4      xKV with 4-bit coefficients at 16x bytes (ranks 160 / 240): the paper's own route past 8x (independent review)
Numbers (first 2 prompts per task): per code and side the relative error over all tokens, the error relative to the centered rows
(tokens >= 4), per layer, and on the needle tokens (the digits of the answers in the prompt).

Usage: python compose_db61d.py [--smoke] [--owner ACCOUNT] [--t-limit HOURS]
"""
import json
import re
import sys

import compose_db42 as c42
import compose_db45 as c45
import compose_db52 as c52
import compose_db53b as b53
import compose_db58 as b58
import compose_db61 as d61
import db59_inputs as inp
from kernel_common import BOOT, HERE, LONG_TEXT, PIN, cell, preamble, write_kernel

sub = d61.sub
PER_DIAG, NUM_DIAG = 6, 2
DB61A = d61.b60.c50.LOGS / "db61a-20261223T081446Z" / "db61_results.json"

S = d61.SETUP61
i, j = S.index("ARMS53 = {"), S.index("OUT_FRAC = 0.003")
S = S[:i] + '''ARMS53 = {"all16-all": ("all16-fill", "all", "rot", K_, False), "xkv16": ("xkv16-fill", "all", "rot", K_, False),
          "xkv16-f32": ("xkv16f32-fill", "all", "rot", K_, False), "xkv16-c": ("xkv16c-fill", "all", "rot", K_, False),
          "xkv16-cf32": ("xkv16cf32-fill", "all", "rot", K_, False), "xkv16-k": ("xkv16k-fill", "all", "rot", K_, False),
          "xkv16-v": ("xkv16v-fill", "all", "rot", K_, False), "xkv8": ("xkv8-fill", "all", "rot", K_, False),
          "xkv4": ("xkv4-fill", "all", "rot", K_, False), "xkv2": ("xkv2-fill", "all", "rot", K_, False),
          "xkv-full": ("xkvfull-fill", "all", "rot", K_, False), "xkv16-q4": ("xkv16q4-fill", "all", "rot", K_, False)}
NUM16 = KVD // 2                                              # fp16 numbers per token and group of 4 layers at 16x (= all16's bytes)
_r = lambda m: {"k": round(m * NUM16 / 2.5), "v": m * NUM16 - round(m * NUM16 / 2.5)}     # keys : values = 1 : 1.5 (xKV)
XKV_RANKS = {"xkv16": _r(1), "xkv16f32": _r(1), "xkv16c": _r(1), "xkv16cf32": _r(1), "xkv16k": {"k": _r(1)["k"]},
             "xkv16v": {"v": _r(1)["v"]}, "xkv8": _r(2), "xkv4": _r(4), "xkv2": _r(8), "xkvfull": {"k": 4 * KVD, "v": 4 * KVD},
             "xkv16q4": {"k": 160, "v": 240}}                 # 4-bit: (80 + 5*4) + (120 + 8*4) = 252 B <= 256 B per group (16x)
XKV_OPT = {"xkv16f32": dict(dtype=torch.float32), "xkv16c": dict(center=True), "xkv16cf32": dict(center=True, dtype=torch.float32),
           "xkv16q4": dict(coef_bits=4)}
assert KVD != 256 or XKV_RANKS["xkv16q4"] == {"k": 160, "v": 240}, "4-bit ranks are set for 2 KV heads x 128 (Qwen2.5-1.5B)"
''' + S[j:]
S = sub(S, ('            XKV[nm] = XKVCode(NL, KVD, r, CAP_XKV, DEVICE, STORE_DTYPE, group=4)',
            '            o_ = dict(XKV_OPT.get(nm, {}))\n'
            '            XKV[nm] = XKVCode(NL, KVD, r, CAP_XKV, DEVICE, o_.pop("dtype", STORE_DTYPE), group=4, **o_)'))
SETUP61D = S

PRE = r'''
class Rows:
    """Dense prefill rows kept on the CPU."""

    def __init__(self):
        self.k, self.v = [], []

    def ingest(self, k, v):
        self.k.append(k.cpu())
        self.v.append(v.cpu())


USED = [u for u in USED if u[2]["index"] < %d]                 # the first %d prompts of each task (paired with db61a)
assert len(USED) == 4 * %d, len(USED)
NUM_DIAG = %d


def needle_pos(ids, P, refs):
    """Positions of the answers' digits in the prefix (Qwen splits numbers into single digits)."""
    seq, out = ids[0, :P].tolist(), []
    for ref in refs:
        pat = tok(str(ref), add_special_tokens=False).input_ids
        for s in range(len(seq) - len(pat) + 1):
            if seq[s:s + len(pat)] == pat:
                out += list(range(s, s + len(pat)))
    return sorted(set(out))


@torch.no_grad()
def code_numbers(rows, needle):
    """Per code and side: rel (all tokens), rel_c (error / centered rows, tokens >= 4), per layer rel_c, needle rel_c."""
    codes = {nm: XKV[nm] for nm in XKV}
    codes["all16"] = PackedCode(CODES["all16"], 4096, DEVICE, STORE_DTYPE)
    n = len(rows["k"])
    out = {}
    for nm, c in codes.items():
        rec_ = {}
        for t in "kv":
            X = rows[t]
            mu = X[4:].float().mean(0).to(DEVICE)
            e2 = torch.zeros(NL, device=DEVICE, dtype=torch.float64)
            c2 = torch.zeros(NL, device=DEVICE, dtype=torch.float64)
            tot_e, tot_x, ne, nc = 0.0, 0.0, 0.0, 0.0
            nd = torch.tensor(needle, dtype=torch.long)
            for s in range(0, n, 2048):
                x = X[s:s + 2048].float().to(DEVICE)
                h = c.roundtrip({t: x, ("v" if t == "k" else "k"): x})[t]
                d = (h - x) ** 2
                tot_e += float(d.sum())
                tot_x += float((x ** 2).sum())
                lo = max(0, 4 - s)
                e2 += d[lo:].view(-1, NL, KVD).sum((0, 2)).double()
                c2 += ((x[lo:] - mu) ** 2).view(-1, NL, KVD).sum((0, 2)).double()
                sel = nd[(nd >= s) & (nd < s + len(x))] - s
                if len(sel):
                    ne += float(d[sel.to(DEVICE)].sum())
                    nc += float(((x[sel.to(DEVICE)] - mu) ** 2).sum())
            rec_[t] = {"rel": tot_e / tot_x, "rel_c": float(e2.sum() / c2.sum()), "rel_c_layer": (e2 / c2).tolist(),
                       "needle_rel_c": ne / nc if nc else None, "needle_tokens": len(needle)}
        out[nm] = rec_
    del codes["all16"]
    return out
''' % (PER_DIAG, PER_DIAG, PER_DIAG, NUM_DIAG)

RUN = d61.RUN61
RUN = sub(RUN, ('''    rec["xkv_fit_sec"] = time.time() - t1
''', '''    rec["xkv_fit_sec"] = time.time() - t1
    if rec["index"] < NUM_DIAG:
        rec["needle_pos"] = needle_pos(ids, P, rec["refs"])
        rec["numbers"] = code_numbers(rows, rec["needle_pos"])
        print("numbers:", {nm: {t: round(v[t]["rel_c"], 4) for t in v} for nm, v in rec["numbers"].items()}, flush=True)
'''))

ANALYSIS = sub(d61.b54._A, ("MIN_PAIRS, GAIN, TIME_RATIO, LAT_LOSS = 40, 0.10, 1.10, 0.10", "MIN_PAIRS = 0")) + r'''
rows, ALL_ARMS = RESULTS["samples"], ["exact-all", *ARMS53]
PAIRS = [(a, "xkv16") for a in ARMS53 if a != "xkv16"] + [("exact-all", a) for a in ARMS53] + [("all16-all", "xkv16-cf32")]
AN = {"mean_score": {a: mean_(a, rows) for a in ALL_ARMS},
      "per_task": {t: {a: mean_(a, [r for r in rows if r["task"] == t]) for a in ALL_ARMS} for t in NIAH},
      "pairs": {f"{a} - {b}": cmp_(a, b) for a, b in PAIRS},
      "code_bytes_per_token": {**{nm: XKV[nm].bytes_per_token for nm in XKV},
                               "all16": sum(float(CODES["all16"].sides[t][4].sum()) for t in "kv") / 8}}
num = [r["numbers"] for r in rows if "numbers" in r]
if num:
    AN["numbers_mean"] = {nm: {t: {k: float(np.mean([x[nm][t][k] for x in num if x[nm][t][k] is not None] or [np.nan]))
                                   for k in ("rel", "rel_c", "needle_rel_c")} for t in "kv"} for nm in num[0]}
    AN["numbers_layer_mean"] = {nm: {t: np.mean([x[nm][t]["rel_c_layer"] for x in num], 0).tolist() for t in "kv"} for nm in num[0]}
same = {}
for r in rows:
    o = DB61A_SCORES.get(r["sha256_input"])
    if o is None:
        continue
    for a, b in (("exact-all", "exact-all"), ("all16-all", "all16-all"), ("xkv16", "xkv-all")):
        if "score" in r.get(a, {}):
            same.setdefault(a, []).append(abs(r[a]["score"] - o[b]) < 1e-9)
AN["paired_with_db61a"] = sum(r["sha256_input"] in DB61A_SCORES for r in rows)
AN["repeats_db61a"] = {a: f"{sum(v)}/{len(v)}" for a, v in same.items()}
RESULTS["analysis"] = AN
save_results()
print("NIAH mean score:", {a: (round(v, 3) if v is not None else None) for a, v in AN["mean_score"].items()})
for name, q_ in AN["pairs"].items():
    if "mean" in q_:
        print(f"  {name}: {q_['mean']:+.3f} CI [{q_['ci95'][0]:+.3f}, {q_['ci95'][1]:+.3f}] n={q_['n']}")
print("numbers (mean rel_c / needle):", {nm: {t: (round(v[t]["rel_c"], 4), round(v[t]["needle_rel_c"], 4)) for t in v}
                                         for nm, v in AN.get("numbers_mean", {}).items()})
print("paired with db61a:", AN["paired_with_db61a"], "| same scores:", AN["repeats_db61a"])
'''.rstrip()


def reference_cell():
    r = json.loads(DB61A.read_text(encoding="utf-8"))
    sc = {s["sha256_input"]: {a: s[a]["score"] for a in ("exact-all", "all16-all", "xkv-all") if "score" in s.get(a, {})}
          for s in r["samples"]}
    return d61.reference_cell() + f"\nDB61A_SCORES = {sc!r}"


VERIFY = sub(b53.SMOKE_VERIFY, ("    for arm in ARMS53:", '    for arm in ["exact-all", *ARMS53]:'),
             ('for a in ("ssa2-flat", "ssa2-rot"):', "for a in []:"),
             ('if not RESULTS["analysis"]["verdict"].startswith("not applicable"):\n    bad.append("a rule fired on the smoke data")\n',
              'if set(RESULTS["analysis"]["mean_score"]) != {"exact-all", *ARMS53}:      # diagnostic: no rule, no verdict\n'
              '    bad.append("analysis arms")\n'),
             ("bad = []\n", '''bad = []
if not CHK["xkv"]["full_rank_vs_exact_kl"] < 1e-6:
    bad.append(f"xkv {CHK['xkv']}")
if any(r.get("store_errors") for r in RESULTS["samples"]):
    bad.append("store errors")
if not any("numbers" in r for r in RESULTS["samples"]):
    bad.append("no numbers")
'''))
KERNEL = [("setup", SETUP61D), ("pre", PRE), ("run", RUN), ("analysis", ANALYSIS)]


def main():
    smoke = "--smoke" in sys.argv
    owner = sys.argv[sys.argv.index("--owner") + 1] if "--owner" in sys.argv else b53.OWNER
    lengths, blocks = ([4096], 2) if smoke else ([d61.LENGTH], d61.PER_TASK)
    setup = inp.embed_essays(c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA})
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {b58.NIAH!r}\n", setup, count=1, flags=re.S)
    assert n == 1
    setup = sub(setup, ('"--random_seed", "42"', f'"--random_seed", "{d61.SEED}"'))
    cells = [cell("t61d-title", "markdown", "# SSA2 db61d — диагностика: почему xKV упал в db61a (Qwen2.5-1.5B, RULER 32K)" + (" — SMOKE на CPU" if smoke else "")),
             cell("t61d-pin", "code", PIN), cell("t61d-boot", "code", BOOT), cell("t61d-pre0", "code", preamble("db61d-diag", "db61d_results.json") + "\n" + LONG_TEXT),
             cell("t61d-ref", "code", reference_cell() + ("" if smoke else "\n" + c45.GPU_CHECK)), cell("t61d-ruler", "code", setup)]
    if smoke:
        cells += [cell("t61d-smoke-model", "code", c45.SMOKE_MODEL)]
    t_limit = float(sys.argv[sys.argv.index("--t-limit") + 1]) if "--t-limit" in sys.argv else 4.0
    kernel = [(n_, (f"T_LIMIT_S = {t_limit} * 3600\n" + s_) if n_ == "run" and not smoke else s_) for n_, s_ in KERNEL]
    if smoke:                                                 # 2 prompts per task in the smoke: keep them all
        kernel = [(n_, s_.replace(f'u[2]["index"] < {PER_DIAG}]', 'u[2]["index"] < 2]').replace(f"len(USED) == 4 * {PER_DIAG}", "len(USED) == 4 * 2"))
                  for n_, s_ in kernel]
    cells += [cell(f"t61d-{n_}", "code", s) for n_, s in kernel]
    if smoke:
        d61.b59.AUDITS[:] = d61.AUDITS
        cells += [cell("t61d-smoke-verify", "code", VERIFY), cell("t61d-audits", "code", d61.b59.audit_cell())]
    name = "db61dsmoke" if smoke else "db61d"
    slug = "ssa2-db-61d-xkv-diag-qwen15b" + ("-smoke-v1" if smoke else "-v1")
    write_kernel(name, cells, owner, slug, [], kernel_sources=[c52.ESSAYS_KERNEL] if smoke else [], enable_gpu=not smoke)
    if not smoke:
        f = HERE / name / "kernel-metadata.json"
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
