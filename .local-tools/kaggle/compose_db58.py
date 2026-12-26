"""Compose the db58 kernel (roadmap stage E5-2, research/PREREG_DB58.md): the main table on Qwen2.5-1.5B with confidence intervals.

SSA2 = code all16 (one basis for 28 layers, 1792 bytes per token) + 8-bit post-RoPE summaries + 128 blocks per query head.
  RULER   seed 53, 32K, dense prefix: 4 NIAH tasks x 40 (the rule), then vt and qa_1 x 40 (described; stopped after 12 prompts
          if the exact model scores below 0.5)
  bench   decode-step time and peak memory at 32K / 1M, with and without the cache of decoded blocks

Usage: python compose_db58.py [--smoke]
"""
import hashlib
import json
import re
import sys

import compose_db42 as c42
import compose_db45 as c45
import compose_db50 as c50
import compose_db52 as c52
import compose_db53b as b53
import compose_db54 as b54
import compose_db57b as b57
from kernel_common import BOOT, HERE, LONG_TEXT, PIN, cell, preamble, write_kernel

SLUG, SEED = "ssa2-db-58-main-table", 53
DB57A = c50.LOGS / "db57a-20261220T073227Z" / "db57a_results.json"
DB57B = c50.LOGS / "db57b-20261220T152650Z" / "db57b_results.json"
SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
SQUAD_SHA = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"                                             # set from the smoke run; empty = recorded, not checked
NIAH, EXTRA = list(c45.SEL_TASKS), ["vt", "qa_1"]
sub = b54.sub


def reference_cell():
    b = json.loads(DB57B.read_text(encoding="utf-8"))
    seen = sorted({s["sha256_input"] for s in b["samples"]})
    assert len(seen) == 48
    files = {f: hashlib.sha256((c50.SRC / f).read_bytes()).hexdigest() for f in b57.FILES}
    ref = {"int4": {n: json.loads(DB57A.read_text(encoding="utf-8"))["table"]["raw-ch-4"][n] for n in ("books", "mixed")},
           "all16": b["layer_loss"]["all16"], "layer16": b["layer_loss"]["layer16"]}
    return (re.sub(r"REPO_SHA = \{.*?\}", f"REPO_SHA = {files!r}", b57.reference_cell())
            + f"\nSEED52_SHA = set({seen!r})\nCODE_LAYER_LOSS = {ref!r}      # int4: db57a, the others: db57b")


CODES = {"int4": ("raw", 4), "layer16": ("layer", 16), "all16": ("all", 16)}
ARMS = '''KREAD, NIAH = 128, %r
# arm -> (store, selection, summary, blocks per query head, whole prompt through the store)
ARMS53 = {"exact-all": ("exact", "all", "rot", K_, False), "exact-ssa": ("exact", "ssa", "rot", KREAD, False),
          "exact-quest": ("exact", "ssa", "quest", KREAD, False), "ssa2": ("all16-s8", "ssa", "rot", KREAD, False),
          "layer16-ssa": ("layer16-s8", "ssa", "rot", KREAD, False), "int4-ssa": ("int4-s8", "ssa", "rot", KREAD, False),
          "all16-all": ("all16-recon", "all", "rot", K_, False), "int4-all": ("int4-recon", "all", "rot", K_, False),
          "window": ("exact", "ssa", "rot", 0, False)}
''' % (NIAH,)

S = b57.SETUP57
S = sub(S, (repr(b57.CODES), repr(CODES)),
        ("SEED50_SHA | SEED51_SHA)", "SEED50_SHA | SEED51_SHA | SEED52_SHA)"),
        ("assert CHK[\"fit_val_overlap\"] == 0 and CHK[\"layer_loss_fullrank\"] < 1e-3, CHK\n",
         '''assert CHK["fit_val_overlap"] == 0 and CHK["layer_loss_fullrank"] < 1e-3, CHK
if not SMOKE:                                                # the codes are the ones of db57a / db57b: stop here otherwise (E-069)
    CHK["code_layer_loss_rel"] = {a: max(abs(RESULTS["layer_loss"][a][n] / v - 1) for n, v in r.items()) for a, r in CODE_LAYER_LOSS.items()}
    save_results()
    assert CHK["code_layer_loss_rel"]["int4"] < 0.10 and max(CHK["code_layer_loss_rel"].values()) < 0.10, CHK
'''))
i, j = S.index("KREAD = 128"), S.index('RESULTS["arms"] = {a: f"store {m}, select')
S = S[:i] + ARMS + S[j:]
i, j = S.index("    torch.save({a: {"), S.index("def arm_store(")
S = S[:i] + "del MAPS55\nfree_memory()\n\n\n" + S[j:]
i, j = S.index("def arm_store("), S.index("def new_store(")
S = S[:i] + '''def arm_store(name, cap):
    """exact | <code>-s8 (8-bit summaries) | <code>-recon (an exact store filled through the code: what reading everything
    from the code answers); "-nocache": decoded blocks are not kept between steps."""
    base, cache = name.removesuffix("-nocache"), not name.endswith("-nocache")
    kw = dict(capacity=cap, device=DEVICE, dtype=STORE_DTYPE, rotary=real.model.rotary_emb)
    if base.endswith("-s8"):
        return RealStore(NL, NKV, HD, HQ, "code", None, ("rot",), W_, S_, BLK_, K_, code=PackedCode(CODES[base[:-3]], cap, DEVICE, STORE_DTYPE),
                         sum8=True, cache=cache, **kw)
    if base.endswith("-recon"):
        return RealStore(NL, NKV, HD, HQ, "exact", None, ("rot",), W_, S_, BLK_, K_,
                         recon=PackedCode(CODES[base[:-6]], B53["prefill_chunk"], DEVICE, STORE_DTYPE), **kw)
    assert base == "exact", name
    return RealStore(NL, NKV, HD, HQ, "exact", None, ("rot", "quest"), W_, S_, BLK_, K_, cache=cache, **kw)


''' + S[j:]
S = sub(S, ('    name, st.select, _, st.K, _ = ARMS53[arm]\n    st.summary = "rot"                                       # "all" reads everything: no summary is used\n'
            '    assert (st.mode == "exact") == (name == "exact"), (st.mode, arm)\n',
            '    name, st.select, st.summary, st.K, _ = ARMS53[arm]\n    assert (st.mode == "code") == name.endswith("-s8"), (st.mode, arm)\n    st.hits = [0, 0]\n'),
        ('USED = [(L_, t, SAMPLES[(L_, t)][i]) for L_ in LENGTHS for i in range(N_PER_TASK) for t in TASKS]      # tasks interleaved\n',
         'USED = [(L_, t, SAMPLES[(L_, t)][i]) for L_ in LENGTHS for i in range(N_PER_TASK) for t in NIAH]        # the rule first\n'
         'USED += [(L_, t, SAMPLES[(L_, t)][i]) for L_ in LENGTHS for t in TASKS if t not in NIAH for i in range(N_PER_TASK)]\n'),
        ('real.rstore = None\ndel st_, lt_, sn_\n', '''# on the real model: the cache of decoded blocks changes nothing; the store filled through a code == reading that code
CHK["code_paths"] = {}
for a in CODES:
    lg_ = {}
    for nm in (f"{a}-s8", f"{a}-s8-nocache", f"{a}-recon"):
        cs = arm_store(nm, B53["check_len"] + 64)
        dense_prefill_ingest(teacher, CK[:, :P_ck], [cs], B53["prefill_chunk"])
        sn2 = cs.snapshot()
        for sel in ("ssa", "all"):
            cs.restore(sn2)
            cs.select, cs.K, real.rstore = sel, 32, cs
            store_run(real, CK[:, P_ck:P_ck + CHUNK], CHUNK, 0)
            lg_[(nm, sel)] = store_run(real, CK[:, P_ck + CHUNK:P_ck + CHUNK + 24], 1, 0)[1]
        hits_ = cs.hits
        if nm == f"{a}-s8":
            CHK["code_paths"][a + " cache hits"] = cs.hits
        del cs
    CHK["code_paths"][a] = {"cache_kl": kl(lg_[(f"{a}-s8-nocache", "ssa")][None], lg_[(f"{a}-s8", "ssa")][None]),
                            "recon_kl": kl(lg_[(f"{a}-s8", "all")][None], lg_[(f"{a}-recon", "all")][None])}
real.rstore = None
del st_, lt_, sn_, sn2
'''),
        ('assert CHK["prompts"] == len(USED)', 'assert all(v < 1e-3 for a in CODES for v in CHK["code_paths"][a].values()), CHK\nassert CHK["prompts"] == len(USED)'))
S = S.replace("        hits_ = cs.hits\n", "")
SETUP58 = S

BSTORE = {"ssa2": "all16-s8", "ssa2-nocache": "all16-s8-nocache", "layer16-ssa": "layer16-s8", "int4-ssa": "int4-s8"}
BENCH58 = sub(b57.BENCH57, (f"for a in {b57.BARMS!r}}}", f"for a in {list(BSTORE)!r}}}"), ("arm_store(ARMS53[arm][0],", f"arm_store({BSTORE!r}[arm],"),
              ("timed_steps(configure(lb, arm))\n", 'timed_steps(configure(lb, arm.removesuffix("-nocache")))\n                rec[arm]["hit_rate"] = lb.hits[0] / max(lb.hits[1], 1)\n'))

RUN58 = sub(b57.RUN57, ("8 * 3600), 10 * 3600", "9 * 3600), 10 * 3600"),
            ('"sec": time.time() - t1, "steps": len(toks)}', '"sec": time.time() - t1, "steps": len(toks), "hits": list(st.hits)}'),
            ("    rec = {\"L\": L_,", '''    first = [r["exact-all"]["score"] for r in REC if r["task"] == t and "score" in r.get("exact-all", {})][:12]
    if t not in NIAH and len(first) == 12 and np.mean(first) < 0.5:            # the exact model cannot do the task: nothing to compare
        RESULTS.setdefault("stopped_tasks", {})[t] = float(np.mean(first))
        continue
    rec = {"L": L_,'''))

ANALYSIS58 = sub(b54._A, ("MIN_PAIRS, GAIN, TIME_RATIO, LAT_LOSS = 40, 0.10, 1.10, 0.10", "MIN_PAIRS, TOTAL_LOSS = 140, 0.15")) + r'''ALL_ = RESULTS["samples"]
rows = [r for r in ALL_ if r["task"] in NIAH]                                   # the rule and the tests: NIAH only
PAIRS = [("exact-all", "ssa2"), ("exact-all", "exact-ssa"), ("exact-all", "all16-all"), ("all16-all", "ssa2"), ("exact-ssa", "ssa2"), ("exact-all", "int4-all"),
         ("ssa2", "int4-ssa"), ("ssa2", "layer16-ssa"), ("exact-ssa", "exact-quest"), ("ssa2", "window")]
HYP = [("ssa2", "layer16-ssa"), ("exact-ssa", "exact-quest"), ("ssa2", "window")]      # tested, Holm over the three
AN = {"mean_score": {a: mean_(a, rows) for a in ARMS53},
      "per_task": {t: {a: mean_(a, [r for r in ALL_ if r["task"] == t]) for a in ARMS53} for t in TASKS},
      "n_per_task": {t: sum("score" in r.get("ssa2", {}) for r in ALL_ if r["task"] == t) for t in TASKS},
      "pairs": {f"{a} - {b}": cmp_(a, b) for a, b in PAIRS},
      "sec_per_arm": {a: float(np.mean([r[a]["sec"] for r in rows if "sec" in r.get(a, {})] or [np.nan])) for a in ARMS53},
      "hit_rate": {a: sum(r[a]["hits"][0] for r in rows if "hits" in r.get(a, {})) / max(1, sum(r[a]["hits"][1] for r in rows if "hits" in r.get(a, {}))) for a in ARMS53}}
p_ = {}
for a, b in HYP:
    d_ = [r[a]["score"] - r[b]["score"] for r in rows if "score" in r.get(a, {}) and "score" in r.get(b, {})]
    p_[f"{a} - {b}"] = perm_test(d_)[1] if len(d_) > 1 else 1.0
AN["tests"] = {"p": p_, "holm_rejects": holm(p_)}
for t in [t for t in TASKS if t not in NIAH]:                                    # described, outside the rule
    rows = [r for r in ALL_ if r["task"] == t]
    AN.setdefault("extra", {})[t] = {f"{a} - {b}": cmp_(a, b) for a, b in PAIRS}
p1 = AN["pairs"]["exact-all - ssa2"]
complete = p1["n"] >= MIN_PAIRS
ok = complete and p1["ci95"][1] <= TOTAL_LOSS
AN["gates"] = {"complete": complete, "upper_ci_loss": p1.get("ci95", [None, None])[1], "ok": bool(ok)}
verdict = "not applicable (incomplete data) -> author decides" if not complete else "SSA2 within 0.15 -> E5-3" if ok else "upper CI bound above 0.15 -> author decides"
AN["verdict"] = verdict
RESULTS["analysis"] = AN
save_results()
print("NIAH mean score:", {a: (round(v, 3) if v is not None else None) for a, v in AN["mean_score"].items()})
for t in AN.get("extra", {}):
    print(t, "n", AN["n_per_task"][t], {a: (round(v, 3) if v is not None else None) for a, v in AN["per_task"][t].items()})
for name, q_ in AN["pairs"].items():
    if "mean" in q_:
        print(f"  {name}: {q_['mean']:+.3f} CI [{q_['ci95'][0]:+.3f}, {q_['ci95'][1]:+.3f}] n={q_['n']}")
print("tests:", AN["tests"], "| cache hit rate:", {a: round(v, 2) for a, v in AN["hit_rate"].items()})
print("VERDICT:", verdict)
'''.rstrip()
VERIFY58 = sub(b53.SMOKE_VERIFY, ('for a in ("ssa2-flat", "ssa2-rot"):', f"for a in {list(BSTORE)!r}:"),
               ("bad = []\n", "bad = []\nif set(RESULTS['layer_loss']) != {'lat8', 'lat4', *CODES} or not CHK['full_path_vs_hf_kl'] < 1e-6 "
                              "or max(v for a in CODES for v in CHK['code_paths'][a].values()) > 1e-6:\n    bad.append('layer loss / paths')\n"))
KERNEL = [("setup", SETUP58), ("bench", BENCH58), ("run", RUN58), ("analysis", ANALYSIS58)]
b54.AUDITS["db58"] = b54.AUDITS["db57b"]


def main():
    smoke = "--smoke" in sys.argv
    lengths, blocks = ([4096], 2) if smoke else ([32768], 40)
    setup = c52.pin_essays(c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA})
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {NIAH + EXTRA!r}\n", setup, count=1, flags=re.S)
    assert n == 1
    setup = sub(setup, ('"--random_seed", "42"', f'"--random_seed", "{SEED}"'),
                ("_lfs_left = [", f'''_sq = f"{{RULER_DIR}}/scripts/data/synthetic/json/squad.json"      # qa_1: SQuAD 2.0 dev, as in RULER's download script
if not os.path.exists(_sq):
    open(_sq, "wb").write(urllib.request.urlopen("{SQUAD_URL}").read())
RESULTS["squad_sha256"] = hashlib.sha256(open(_sq, "rb").read()).hexdigest()
assert "{SQUAD_SHA}" in ("", RESULTS["squad_sha256"]), RESULTS["squad_sha256"]
_lfs_left = ['''))
    cells = [cell("t58-title", "markdown", "# SSA2 db58 — главная таблица: Qwen2.5-1.5B, RULER 32K" + (" — SMOKE на CPU" if smoke else "")),
             cell("t58-pin", "code", PIN), cell("t58-boot", "code", BOOT), cell("t58-pre", "code", preamble("db58-main-table", "db58_results.json") + "\n" + LONG_TEXT),
             cell("t58-ref", "code", reference_cell() + ("" if smoke else "\n" + c45.GPU_CHECK)), cell("t58-ruler", "code", setup)]
    if smoke:
        cells.append(cell("t58-smoke-model", "code", c45.SMOKE_MODEL))
    cells += [cell(f"t58-{n_}", "code", s) for n_, s in KERNEL]
    if smoke:
        cells += [cell("t58-smoke-verify", "code", VERIFY58), cell("t58-audits", "code", b54.audit_cell("db58"))]
    name = "db58smoke" if smoke else "db58"
    write_kernel(name, cells, b53.OWNER, SLUG + ("-smoke-v1" if smoke else "-v1"), [], kernel_sources=[c52.ESSAYS_KERNEL, b53.MAPS_KERNEL], enable_gpu=not smoke)
    if not smoke:
        assert SQUAD_SHA, "pin SQUAD_SHA from the smoke run first"
        f = HERE / name / "kernel-metadata.json"
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
