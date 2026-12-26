"""Compose the db66 kernel (amendment 13, step A2 of research/PLAN_NEXT.md, research/PREREG_DB66.md): does SSA2 need the
NIAH-like records in its calibration text?

Qwen2.5-1.5B, one T4, the setup of db60 (dense prefix, the checks). Two codes are fitted in the same kernel, on the same 24
PG-19 books (8192 tokens each):
  all16     the code of the paper: 12 books + 12 books with inserted key-value records and questions (mixed text)
  all16pg   PG-19 only: the same 24 books without records
The first 12 books are shared: their statistics are accumulated once and copied, then each code takes its own 12 books.
  RULER   seed 62, 32K, 4 NIAH tasks x 24 = 96 prompts (tasks interleaved)
  arms    exact-all (exact store, read all), ssa2 (all16 + selection), ssa2-pg (all16pg + selection),
          all16-all / all16pg-all (each code read in full)
No bench. The kernel needs no private outputs of other kernels (db59_inputs.py).

Usage: python compose_db66.py [--smoke] [--owner ACCOUNT] [--t-limit HOURS]
"""
import json
import re
import sys

import compose_db42 as c42
import compose_db45 as c45
import compose_db52 as c52
import compose_db53b as b53
import compose_db58 as b58
import compose_db59 as b59
import compose_db60 as b60
import compose_db61 as d61
import compose_db62 as d62
import db59_inputs as inp
from kernel_common import BOOT, HERE, LONG_TEXT, PIN, cell, preamble, write_kernel

SLUG, SEED = "ssa2-db-66-pg19-calibration", 62
LENGTH, PER_TASK, MIN_PAIRS = 32768, 24, 84
sub = b60.sub

S = b60.SETUP60
S = sub(S, ('''    if i in (0, FIT["n_plain"]):                                # rows for the quantizer steps: one book, one mixed
        CALIB = globals().get("CALIB", []) + [(d_[0].k[::16], d_[0].v[::16])]
    del d_
''', '''    if i in (0, FIT["n_plain"]):                                # rows for the quantizer steps: one book, one mixed
        CALIB = globals().get("CALIB", []) + [(d_[0].k[::16], d_[0].v[::16])]
    del d_
    if i == FIT["n_plain"] - 1:          # db66: the PG-19-only fit shares the plain books, then takes the same books without records
        S1P, GRP, QQP, NTRP = {t: x.clone() for t, x in S1.items()}, {t: x.clone() for t, x in GR.items()}, QQ.clone(), NTR
for i in range(FIT["n_plain"], _n):                           # db66: the 12 books of the mixed text, without the records
    d_, n_ = collect(teacher, FIT_IDS[i:i + 1], FIT["n_q"], FIT["q_lo"], 0, QQP, GRP, S1P)
    NTRP += n_
    if i == FIT["n_plain"]:
        CALIBP = [CALIB[0], (d_[0].k[::16], d_[0].v[::16])]
    del d_
MET_P = {"k": key_metric(teacher, QQP.cpu(), NTRP, W_, FIT["max_dist"]), "v": value_metric(teacher)}
s1p, grp = {t: S1P[t].cpu() for t in "kv"}, {t: GRP[t].cpu() for t in "kv"}
del GRP, S1P, QQP
free_memory()
'''),
        ("CODES = {a: FITTER.make(lay, 4 * DK / f) for a, (lay, f) in {'int4': ('raw', 4), 'layer16': ('layer', 16), 'all16': ('all', 16)}.items()}",
         "FITTER_P = CodeFitter(s1p, grp, NTRP, MET_P, NL, KVD, {t: torch.cat([c[j] for c in CALIBP]) for j, t in enumerate(\"kv\")})\n"
         "CODES = {\"all16\": FITTER.make(\"all\", 4 * DK / 16), \"all16pg\": FITTER_P.make(\"all\", 4 * DK / 16)}   # db66: same layout and bytes\n"
         "RESULTS[\"fit_pg\"] = {\"tokens\": NTRP, \"books\": _n, \"records\": False}\n"
         "RESULTS[\"eps2_pg\"] = FITTER_P.eps\n"
         "del FITTER_P, grp, CALIBP"))
i, j = S.index("ARMS53 = {"), S.index('RESULTS["arms"] = {a: f"store {m}, select')
S = S[:i] + '''ARMS53 = {"exact-all": ("exact", "all", "rot", K_, False), "ssa2": ("all16-s8", "ssa", "rot", KREAD, False),
          "ssa2-pg": ("all16pg-s8", "ssa", "rot", KREAD, False), "all16-all": ("all16-recon", "all", "rot", K_, False),
          "all16pg-all": ("all16pg-recon", "all", "rot", K_, False)}           # db66: the paper code against the PG-19-only code
''' + S[j:]
SETUP66 = S

ANALYSIS66 = d62.ANALYSIS62[:d62.ANALYSIS62.index("MIN_PAIRS, TOTAL_LOSS")] + f'''
# ---- db66 (PREREG_DB66 s. 5)
MIN_PAIRS, TOTAL_LOSS = {MIN_PAIRS}, 0.15
rows = [r for r in RESULTS["samples"] if r["task"] in NIAH]


def cmp_(a, b):
    rr = [r for r in rows if "score" in r.get(a, {{}}) and "score" in r.get(b, {{}})]
    if len(rr) < 2:
        return {{"n": len(rr)}}
    d = np.array([r[a]["score"] - r[b]["score"] for r in rr])
    return {{"mean": float(d.mean()), "ci95": boot_ci(d, [r["task"] for r in rr]), "n": len(rr),
            "up": int((d > 0).sum()), "down": int((d < 0).sum()), "same": int((d == 0).sum())}}


mean_ = lambda a, rr: float(np.mean([r[a]["score"] for r in rr if "score" in r.get(a, {{}})])) if any("score" in r.get(a, {{}}) for r in rr) else None
PAIRS = [("exact-all", "ssa2-pg"), ("exact-all", "ssa2"), ("ssa2", "ssa2-pg"), ("all16-all", "all16pg-all"), ("exact-all", "all16pg-all")]
AN = {{"mean_score": {{a: mean_(a, rows) for a in ARMS53}},
      "per_task": {{t: {{a: mean_(a, [r for r in rows if r["task"] == t]) for a in ARMS53}} for t in NIAH}},
      "pairs": {{f"{{a}} - {{b}}": cmp_(a, b) for a, b in PAIRS}}, "codes": RESULTS["codes"]}}
lp = AN["pairs"]["exact-all - ssa2-pg"]
if lp.get("n", 0) < MIN_PAIRS:
    AN["verdict"] = f"not applicable ({{lp.get('n', 0)}} pairs < {{MIN_PAIRS}}) -> author decides"
elif lp["ci95"][1] <= TOTAL_LOSS:
    AN["verdict"] = "SSA2 within 0.15 with a PG-19-only calibration"
else:
    AN["verdict"] = "SSA2 with a PG-19-only calibration exceeds 0.15 -> limitation, author decides"
RESULTS["analysis"] = AN
save_results()
print("mean score:", {{a: (round(v, 3) if v is not None else None) for a, v in AN["mean_score"].items()}})
for k_, q_ in AN["pairs"].items():
    if "mean" in q_:
        print(f"  {{k_}}: {{q_['mean']:+.3f}} CI [{{q_['ci95'][0]:+.3f}}, {{q_['ci95'][1]:+.3f}}] n={{q_['n']}} up/down/same {{q_['up']}}/{{q_['down']}}/{{q_['same']}}")
print("FINAL VERDICT:", AN["verdict"])
'''

VERIFY66 = '''bad = []
if set(RESULTS["analysis"]["mean_score"]) != set(ARMS53) or set(CODES) != {"all16", "all16pg"}:
    bad.append("analysis arms / codes")
if RESULTS["codes"]["all16"]["bytes"] != RESULTS["codes"]["all16pg"]["bytes"] or RESULTS["fit_pg"]["tokens"] != RESULTS["fit"]["tokens"]:
    bad.append(f"codes not equal in bytes / tokens: {RESULTS['codes']} {RESULTS['fit_pg']} {RESULTS['fit']['tokens']}")
if any(v["kl"] > 1e-6 or v["tokens_equal"] != B53["gen_check"] for v in CHK["full_paths"].values() if isinstance(v, dict)):
    bad.append(f"full paths {CHK['full_paths']}")
if not CHK['full_path_vs_hf_kl'] < 1e-6 or max(v for a in CODES for v in CHK['code_paths'][a].values()) > 1e-6:
    bad.append('paths')
if len(RESULTS["samples"]) != len(USED):
    bad.append(f"samples {len(RESULTS['samples'])}")
for s_ in RESULTS["samples"]:
    for arm in ARMS53:
        if not 0.0 <= (s_.get(arm, {}).get("score", -1)) <= 1.0:
            bad.append(f"{s_['task']} {arm}: {s_.get(arm)}")
if not RESULTS["analysis"]["verdict"].startswith("not applicable"):
    bad.append("a rule fired on the smoke data")
if not (CHK["ingest_tail_vs_hf"]["kl"] < 1e-6 and CHK["ingest_tail_vs_hf"]["tokens_equal"] == B53["gen_check"] and CHK["rot_summary_rel_err"] < 1e-4):
    bad.append(f"checks {CHK}")
print("SMOKE:", "OK" if not bad else bad)
RESULTS["smoke_verdict"] = "OK" if not bad else bad
save_results()
assert not bad, bad
'''


def main():
    smoke = "--smoke" in sys.argv
    arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    owner, t_limit = arg("--owner", b53.OWNER), arg("--t-limit", 10.5)
    lengths, blocks = ([4096], 2) if smoke else ([LENGTH], PER_TASK)
    setup = inp.embed_essays(c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA})
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {b58.NIAH!r}\n", setup, count=1, flags=re.S)
    assert n == 1
    setup = sub(setup, ('"--random_seed", "42"', f'"--random_seed", "{SEED}"'))
    run = (f"T_LIMIT_S = {t_limit} * 3600                               # set by compose_db66 --t-limit\n" + b58.RUN58) if not smoke else b58.RUN58
    cells = [cell("t66-title", "markdown", "# SSA2 db66 — калибровка только на PG-19: Qwen2.5-1.5B, RULER 32K" + (" — SMOKE на CPU" if smoke else "")),
             cell("t66-pin", "code", PIN), cell("t66-boot", "code", BOOT), cell("t66-pre", "code", preamble("db66-pg19-calibration", "db66_results.json") + "\n" + LONG_TEXT),
             cell("t66-ref", "code", d62.reference_cell() + ("" if smoke else "\n" + c45.GPU_CHECK)), cell("t66-ruler", "code", setup)]
    if smoke:
        cells += [cell("t66-same", "code", inp.same_prompts([LENGTH], PER_TASK, SEED)), cell("t66-smoke-model", "code", c45.SMOKE_MODEL)]
    cells += [cell("t66-setup", "code", SETUP66), cell("t66-run", "code", run), cell("t66-analysis", "code", ANALYSIS66)]
    if smoke:
        b59.AUDITS[:] = d61.AUDITS
        cells += [cell("t66-smoke-verify", "code", VERIFY66), cell("t66-audits", "code", b59.audit_cell())]
    name = "db66smoke" if smoke else "db66"
    write_kernel(name, cells, owner, SLUG + ("-smoke-v1" if smoke else "-v1"), [], kernel_sources=[c52.ESSAYS_KERNEL] if smoke else [], enable_gpu=not smoke)
    nb = HERE / name / f"{name}.ipynb"
    assert nb.stat().st_size < 1_000_000, f"{nb.name}: {nb.stat().st_size} bytes (ERR-027)"
    if not smoke:
        f = HERE / name / "kernel-metadata.json"
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
