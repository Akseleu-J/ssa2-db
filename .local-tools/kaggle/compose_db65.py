"""Compose the db65 kernel (amendment 13, step A1 of research/PLAN_NEXT.md, research/PREREG_DB65.md): SSA2 beyond NIAH on
Qwen2.5-7B-Instruct-1M (2 x T4), 32K, dense prefix: the recipe of db62 unchanged, on three RULER task families
  vt    variable tracking (multi-hop tracing)
  cwe   common words extraction (aggregation)
  qa_1  SQuAD 2.0 question answering (as in RULER's download script; sha256 pinned in db58)
  RULER   seed 61, 32 prompts per task (96); a task whose exact model scores below 0.5 on its first 12 prompts is stopped (db58)
  arms    exact-all, exact-ssa (selection on exact keys), ssa2, all16-all (the code read in full)
No bench. The kernel needs no private outputs of other kernels (db59_inputs.py).

Usage: python compose_db65.py [--smoke] [--owner ACCOUNT] [--t-limit HOURS]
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
import compose_db61 as d61
import compose_db62 as d62
import db59_inputs as inp
from kernel_common import BOOT, HERE, LONG_TEXT, PIN, cell, preamble, write_kernel

SLUG, SEED, MODEL = "ssa2-db-65-qwen7b-beyond-niah", 61, d62.MODEL
LENGTH, PER_TASK, MIN_PAIRS = 32768, 32, 48
TASKS65 = ["vt", "cwe", "qa_1"]
sub = d62.sub

S = d62.SETUP62
S = sub(S, ("{'layer16': ('layer', 16), 'all16': ('all', 16)}", "{'all16': ('all', 16)}"),
        (f"KREAD, NIAH = 128, {b58.NIAH!r}", "KREAD, NIAH = 128, []                # db65: no NIAH task; every task has the stop rule of db58"))
i, j = S.index("ARMS53 = {"), S.index('RESULTS["arms"] = {a: f"store {m}, select')
S = S[:i] + '''ARMS53 = {"exact-all": ("exact", "all", "rot", K_, False), "exact-ssa": ("exact", "ssa", "rot", KREAD, False),
          "ssa2": ("all16-s8", "ssa", "rot", KREAD, False), "all16-all": ("all16-recon", "all", "rot", K_, False)}
''' + S[j:]
SETUP65 = S

ANALYSIS65 = d62.ANALYSIS62[:d62.ANALYSIS62.index("MIN_PAIRS, TOTAL_LOSS")] + f'''
# ---- db65 (PREREG_DB65 s. 5)
MIN_PAIRS, TOTAL_LOSS, EXACT_MIN = {MIN_PAIRS}, 0.15, 0.5
ALL_ = RESULTS["samples"]
mean_ = lambda a, rr: float(np.mean([r[a]["score"] for r in rr if "score" in r.get(a, {{}})])) if any("score" in r.get(a, {{}}) for r in rr) else None
per_task = {{t: {{a: mean_(a, [r for r in ALL_ if r["task"] == t]) for a in ARMS53}} for t in TASKS}}
eligible = [t for t in TASKS if t not in RESULTS.get("stopped_tasks", {{}}) and (per_task[t]["exact-all"] or 0) >= EXACT_MIN]


def cmp_(a, b, rr):
    rr = [r for r in rr if "score" in r.get(a, {{}}) and "score" in r.get(b, {{}})]
    if len(rr) < 2:
        return {{"n": len(rr)}}
    d = np.array([r[a]["score"] - r[b]["score"] for r in rr])
    return {{"mean": float(d.mean()), "ci95": boot_ci(d, [r["task"] for r in rr]), "n": len(rr),
            "up": int((d > 0).sum()), "down": int((d < 0).sum()), "same": int((d == 0).sum())}}


rows = [r for r in ALL_ if r["task"] in eligible]
PAIRS = [("exact-all", "ssa2"), ("exact-all", "exact-ssa"), ("exact-ssa", "ssa2"), ("exact-all", "all16-all")]
AN = {{"per_task": per_task, "eligible": eligible, "stopped_tasks": RESULTS.get("stopped_tasks", {{}}),
      "mean_score": {{a: mean_(a, rows) for a in ARMS53}},
      "pairs": {{f"{{a}} - {{b}}": cmp_(a, b, rows) for a, b in PAIRS}},
      "pairs_per_task": {{t: {{f"{{a}} - {{b}}": cmp_(a, b, [r for r in ALL_ if r["task"] == t]) for a, b in PAIRS}} for t in TASKS}}}}
lp = AN["pairs"]["exact-all - ssa2"]
if lp.get("n", 0) < MIN_PAIRS:
    AN["verdict"] = f"not applicable ({{lp.get('n', 0)}} pairs on tasks the exact model can do < {{MIN_PAIRS}}) -> author decides"
elif lp["ci95"][1] <= TOTAL_LOSS:
    AN["verdict"] = "SSA2 within 0.15 beyond NIAH (tasks: " + ", ".join(eligible) + ")"
else:
    AN["verdict"] = "SSA2 exceeds 0.15 beyond NIAH -> limitation, author decides"
RESULTS["analysis"] = AN
save_results()
print("per task:", {{t: {{a: (round(v, 3) if v is not None else None) for a, v in d.items()}} for t, d in per_task.items()}})
print("eligible:", eligible, "stopped:", AN["stopped_tasks"])
for k_, q_ in AN["pairs"].items():
    if "mean" in q_:
        print(f"  {{k_}}: {{q_['mean']:+.3f}} CI [{{q_['ci95'][0]:+.3f}}, {{q_['ci95'][1]:+.3f}}] n={{q_['n']}} up/down/same {{q_['up']}}/{{q_['down']}}/{{q_['same']}}")
print("FINAL VERDICT:", AN["verdict"])
'''

VERIFY65 = '''bad = []
if set(TASKS) != set(%r) or NIAH:
    bad.append(f"tasks {TASKS} {NIAH}")
if not RESULTS.get("squad_sha256"):
    bad.append("squad not recorded")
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
''' % (TASKS65,)


def main():
    smoke = "--smoke" in sys.argv
    arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    owner, t_limit = arg("--owner", b53.OWNER), arg("--t-limit", 10.5)
    lengths, blocks = ([4096], 2) if smoke else ([LENGTH], PER_TASK)
    setup = inp.embed_essays(c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA})
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {TASKS65!r}\n", setup, count=1, flags=re.S)
    assert n == 1
    setup = sub(setup, ('"--random_seed", "42"', f'"--random_seed", "{SEED}"'), ('MODEL = "Qwen/Qwen2.5-1.5B"', f'MODEL = "{MODEL}"'),
                ("_lfs_left = [", f'''_sq = f"{{RULER_DIR}}/scripts/data/synthetic/json/squad.json"      # qa_1: SQuAD 2.0 dev, as in RULER's download script
if not os.path.exists(_sq):
    open(_sq, "wb").write(urllib.request.urlopen("{b58.SQUAD_URL}").read())
RESULTS["squad_sha256"] = hashlib.sha256(open(_sq, "rb").read()).hexdigest()
assert RESULTS["squad_sha256"] == "{b58.SQUAD_SHA}", RESULTS["squad_sha256"]          # pinned in db58
_lfs_left = ['''))
    two = d62.AUDIT_DIR.joinpath("audit_two_gpu.py").read_text(encoding="utf-8")
    gpu_check = c45.GPU_CHECK + '\nassert torch.cuda.device_count() >= 2, "db65 needs the two T4 of GPU T4 x2"\nRESULTS["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]\n'
    run = (f"T_LIMIT_S = {t_limit} * 3600                               # set by compose_db65 --t-limit\n" + d62.RUN62) if not smoke else d62.RUN62
    cells = [cell("t65-title", "markdown", f"# SSA2 db65 — за пределами NIAH: {MODEL} на двух T4, RULER 32K (VT, CWE, QA)" + (" — SMOKE на CPU" if smoke else "")),
             cell("t65-pin", "code", 'import os\nos.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")\n' + PIN),
             cell("t65-boot", "code", BOOT), cell("t65-pre", "code", preamble("db65-beyond-niah", "db65_results.json") + "\n" + LONG_TEXT),
             cell("t65-ref", "code", d62.reference_cell() + ("" if smoke else "\n" + gpu_check + f"\nAUDIT_TWO_GPU = {two!r}\n" + d62.AUDIT2)),
             cell("t65-ruler", "code", setup)]
    if smoke:
        cells += [cell("t65-same", "code", inp.same_prompts([LENGTH], PER_TASK, SEED)), cell("t65-smoke-model", "code", c45.SMOKE_MODEL)]
    cells += [cell("t65-setup", "code", SETUP65), cell("t65-chat", "code", d62.CHAT), cell("t65-run", "code", run),
              cell("t65-analysis", "code", ANALYSIS65)]
    if smoke:
        b59.AUDITS[:] = d61.AUDITS + [("audit_two_gpu.py", [])]
        cells += [cell("t65-smoke-verify", "code", VERIFY65), cell("t65-audits", "code", b59.audit_cell())]
    name = "db65smoke" if smoke else "db65"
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
