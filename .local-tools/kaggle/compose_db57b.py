"""Compose the db57b kernel (roadmap stage E5-1, research/PREREG_DB57B.md): which K/V code loses the least on answers at
equal bytes, and may the block summaries be stored in 8 bits.

  RULER   seed 52, 4 NIAH tasks x 12, 32K, dense prefix; codes read in full (no selection) and with 128 blocks
  bench   decode-step time and peak memory at 32K / 1M for the codes with selection

Usage: python compose_db57b.py [--smoke]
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
import compose_db56 as b56
from kernel_common import BOOT, HERE, LONG_TEXT, PIN, cell, preamble, write_kernel

SLUG, SEED = "ssa2-db-57b-code-on-answers", 52
DB56 = c50.LOGS / "db56-20261220T041120Z" / "db56_results.json"
FILES = ("latent_store.py", "real_store.py", "latent_train.py", "mixed_text.py", "transform_code.py", "code_store.py")
sub = b54.sub


def reference_cell():
    seen = sorted({s["sha256_input"] for s in json.loads(DB56.read_text(encoding="utf-8"))["samples"]})
    assert len(seen) == 48
    files = {f: hashlib.sha256((c50.SRC / f).read_bytes()).hexdigest() for f in FILES}
    return re.sub(r"REPO_SHA = \{.*?\}", f"REPO_SHA = {files!r}", b56.reference_cell()) + f"\nSEED51_SHA = set({seen!r})"


# code -> (layout, bytes per token as a fraction of fp16 K/V); arms in the order of PREREG_DB57B section 3
CODES = {"int4": ("raw", 4), "int2": ("raw", 8), "layer8": ("layer", 8), "layer16": ("layer", 16), "all8": ("all", 8), "all16": ("all", 16), "all32": ("all", 32)}
SSA_CODES = ("int4", "all8", "all16")
NO_RULE = ("all32",)      # described only: rule P3 of db57a left it out

S = b56.SETUP56
S = sub(S, ("    NTR += collect(teacher, TRAIN_IDS[i:i + 1], FIT[\"n_q\"], FIT[\"q_lo\"], 0, QQ, GR, S1)[1]\n",
            "    d_, n_ = collect(teacher, TRAIN_IDS[i:i + 1], FIT[\"n_q\"], FIT[\"q_lo\"], 0, QQ, GR, S1)\n    NTR += n_\n"
            "    if i in (0, FIT[\"n_plain\"]):                                # rows for the quantizer steps: one book, one mixed\n"
            "        CALIB = globals().get(\"CALIB\", []) + [(d_[0].k[::16], d_[0].v[::16])]\n    del d_\n"),
        ("del grc\n", f'''FITTER = CodeFitter(s1c, grc, NTR, MET_, NL, KVD, {{t: torch.cat([c[j] for c in CALIB]) for j, t in enumerate("kv")}})
del grc, CALIB
CODES = {{a: FITTER.make(lay, 4 * DK / f) for a, (lay, f) in {CODES!r}.items()}}
RESULTS["codes"] = {{a: {{"layout": c.layout, "bytes": sum(float(c.sides[t][4].sum()) for t in "kv") / 8,
                         "dirs": {{t: int((c.sides[t][4] > 0).sum()) for t in "kv"}}}} for a, c in CODES.items()}}
RESULTS["eps2"], RESULTS["steps"] = FITTER.eps, FITTER.steps
del FITTER
print("codes:", RESULTS["codes"], f"({{time.time() - T0_FIT:.0f}}s)", flush=True)
'''),
        ("from ssa2_db.mixed_text import mix_records\n", "from ssa2_db.mixed_text import mix_records\nfrom ssa2_db.code_store import CodeFitter, PackedCode\n"
         "from ssa2_db.latent_train import layer_outputs\n"),
        ("assert CHK[\"fit_val_overlap\"] == 0 and", '''
# the layer error of every code on the same held-out text, through the packed payload the store uses
for a, c in CODES.items():
    pc = PackedCode(c, FIT["T"], DEVICE, STORE_DTYPE)
    RESULTS["layer_loss"][a] = {}
    for n, data in VAL_.items():
        e = []
        for d in data:
            K_r, V_r, q_r = d.k.to(DEVICE).float(), d.v.to(DEVICE).float(), d.q.to(DEVICE)
            pc.write(0, {"k": K_r, "v": V_r})
            every = torch.arange(FIT["T"], device=DEVICE)
            for l in range(NL):
                sk, sq = slice(l * KVD, (l + 1) * KVD), slice(l * HQ * HD, (l + 1) * HQ * HD)
                y = layer_outputs(C_, l, K_r[:, sk], V_r[:, sk], q_r[:, sq], d.pos)
                yh = layer_outputs(C_, l, K_r[:, sk], V_r[:, sk], q_r[:, sq], d.pos, pc.read("k", l, every), pc.read("v", l, every))
                e.append(float(((yh - y) ** 2).sum() / (y ** 2).sum()))
        RESULTS["layer_loss"][a][n] = float(np.mean(e))
    del pc, K_r, V_r, q_r
    free_memory()
print("layer loss with codes:", {a: {n: round(x, 5) for n, x in v.items()} for a, v in RESULTS["layer_loss"].items()}, flush=True)
assert CHK["fit_val_overlap"] == 0 and'''),
        ("| SEED50_SHA)", "| SEED50_SHA | SEED51_SHA)"), (', OUT_JSON.parent / "db56_maps_fp16.pt")', ', OUT_JSON.parent / "db57b_maps_fp16.pt")'))
i, j = S.index("KREAD = 128"), S.index('RESULTS["arms"] = {a: f"store {m}, select')
S = S[:i] + f'''KREAD = 128
# arm -> (store, selection, summary, blocks per query head, whole prompt through the store)
ARMS53 = {{"exact-all": ("exact", "all", "raw", K_, False), "lat4-all": ("lat4", "all", "rot", K_, False),
          **{{f"{{a}}-all": (a, "all", "rot", K_, False) for a in CODES}},
          "exact-ssa": ("exact", "ssa", "rot", KREAD, False), "lat4-ssa": ("lat4", "ssa", "rot", KREAD, False),
          **{{f"{{a}}-ssa{{s}}": (a + s, "ssa", "rot", KREAD, False) for a in {SSA_CODES!r} for s in ("", "-s8")}}}}
''' + S[j:]
i, j = S.index("def arm_store("), S.index("def new_store(")
S = S[:i] + '''def arm_store(name, cap):
    """The store of an arm with the one summary its selection uses; "-s8": the summaries in 8 bits."""
    base, s8 = name.removesuffix("-s8"), name.endswith("-s8")
    kw = dict(capacity=cap, device=DEVICE, dtype=STORE_DTYPE, rotary=real.model.rotary_emb)
    if base in CODES:
        return RealStore(NL, NKV, HD, HQ, "code", None, ("rot",), W_, S_, BLK_, K_, code=PackedCode(CODES[base], cap, DEVICE, STORE_DTYPE), sum8=s8, **kw)
    return RealStore(NL, NKV, HD, HQ, "exact" if base == "exact" else "latent", None if base == "exact" else MAPS55[base][0], ("rot",), W_, S_, BLK_, K_, sum8=s8, **kw)


''' + S[j:]
SETUP57 = sub(S, ("bench_lengths=(32768, 524288, 1048576)", "bench_lengths=(32768, 1048576)"))

BARMS = [f"{a}-ssa-s8" for a in SSA_CODES]
BENCH57 = sub(b56.BENCH56, ('for a in ("ssa2-4x", "ssa2-8x")}', f"for a in {BARMS!r}}}"))

R = b56.RUN56
i = R.index("for rec, (L_, t, s_) in zip(REC, USED):")
RUN57 = sub(R[:i] + R[R.index("del STORES\n"):], ('STORES = {n: arm_store(n, CAP) for n in ("exact", "lat8", "lat4")}', "STORES = {n: arm_store(n, CAP) for n in dict.fromkeys(v[0] for v in ARMS53.values())}"),
            ('for arm in [a for a in ARMS53 if not ARMS53[a][4]] + ["ssa2-4x-full"]:      # the full path last: it overwrites its store', "for arm in ARMS53:"),
            ('+ f" (full path {rec[\'ssa2-4x-full\'].get(\'sec\', 0):.0f}s, {time.time() - T0_FIT:.0f}s)"', '+ f" ({time.time() - T0_FIT:.0f}s)"'))

ANALYSIS57 = sub(b54._A, ("MIN_PAIRS, GAIN, TIME_RATIO, LAT_LOSS = 40, 0.10, 1.10, 0.10", "MIN_PAIRS, CODE_LOSS, SUM_LOSS = 40, 0.05, 0.03")) + r'''AN = {"mean_score": {a: mean_(a, rows) for a in ARMS53},
      "per_task": {t: {a: mean_(a, [r for r in rows if r["task"] == t]) for a in ARMS53} for t in TASKS},
      "code loss (exact-all - code read in full)": {a: cmp_("exact-all", f"{a}-all") for a in ["lat4", *CODES]},
      "secondary": {f"{a} - {b}": cmp_(a, b) for a, b in [("lat4-all", "int4-all"), ("layer8-all", "int2-all"), ("layer8-all", "all8-all"), ("layer16-all", "all16-all"),
                                                          ("exact-all", "exact-ssa"), ("exact-all", "lat4-ssa")] + [("exact-all", f"{a}-ssa-s8") for a in SSA_]},
      "sec_per_arm": {a: float(np.mean([r[a]["sec"] for r in rows if "sec" in r.get(a, {})] or [np.nan])) for a in ARMS53}}
loss_ = AN["code loss (exact-all - code read in full)"]
# 8-bit summaries: the mean over the codes of the paired difference, prompt by prompt
full_ = [r for r in rows if all("score" in r.get(f"{a}-ssa{s}", {}) for a in SSA_ for s in ("", "-s8"))]
d_ = np.array([np.mean([r[f"{a}-ssa"]["score"] - r[f"{a}-ssa-s8"]["score"] for a in SSA_]) for r in full_])
AN["summary loss (fp16 - int8)"] = {"n": len(full_)} if len(full_) < 2 else {"mean": float(d_.mean()), "ci95": boot_ci(d_, [r["task"] for r in full_]), "n": len(full_)}
sl_ = AN["summary loss (fp16 - int8)"]
RULE_ = [a for a in CODES if a not in NO_RULE_]
complete = sl_["n"] >= MIN_PAIRS and all(loss_[a]["n"] >= MIN_PAIRS for a in RULE_)
ok_ = [a for a in RULE_ if complete and loss_[a]["mean"] <= CODE_LOSS]
bytes_ = {a: round(RESULTS["codes"][a]["bytes"]) for a in CODES}
least = min((bytes_[a] for a in ok_), default=None)
pick = min((a for a in ok_ if bytes_[a] <= 1.02 * least), key=lambda a: loss_[a]["mean"]) if ok_ else None      # equal bytes: the smaller loss, then the simpler code
AN["gates"] = {"complete": complete, "within_0.05": ok_, "bytes": bytes_, "summary_int8_ok": bool(complete and sl_["mean"] <= SUM_LOSS)}
AN["pick"] = pick
verdict = ("not applicable (incomplete data) -> author decides" if not complete else
           f"code = {pick}, summaries {'int8' if AN['gates']['summary_int8_ok'] else 'fp16'} -> E5-2, E5-4" if pick else "no code within 0.05 -> author decides")
AN["verdict"] = verdict
RESULTS["analysis"] = AN
save_results()
print("mean score:", {a: (round(v, 3) if v is not None else None) for a, v in AN["mean_score"].items()})
for name, q_ in [(f"exact-all - {a}-all", v) for a, v in loss_.items()] + list(AN["secondary"].items()) + [("summaries fp16 - int8", sl_)]:
    if "mean" in q_:
        print(f"  {name}: {q_['mean']:+.3f} CI [{q_['ci95'][0]:+.3f}, {q_['ci95'][1]:+.3f}] n={q_['n']}")
print("gates:", AN["gates"])
print("VERDICT:", verdict)
'''.rstrip()
ANALYSIS57 = f"SSA_, NO_RULE_ = {SSA_CODES!r}, {NO_RULE!r}\n" + ANALYSIS57
VERIFY57 = sub(b53.SMOKE_VERIFY, ('for a in ("ssa2-flat", "ssa2-rot"):', f"for a in {BARMS!r}:"),
               ("bad = []\n", "bad = []\nif set(RESULTS['layer_loss']) != {'lat8', 'lat4', *CODES} or not CHK['full_path_vs_hf_kl'] < 1e-6:\n    bad.append('layer loss / full path')\n"))
KERNEL = [("setup", SETUP57), ("bench", BENCH57), ("run", RUN57), ("analysis", ANALYSIS57)]
b54.AUDITS["db57b"] = [("audit_code_store.py", []), ("audit_ingest_sparse.py", []), ("audit_real_store.py", []), ("audit_latent_train.py", [])]


def main():
    smoke = "--smoke" in sys.argv
    lengths, blocks = ([4096], 2) if smoke else ([32768], 12)
    setup = c52.pin_essays(c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA})
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {c45.SEL_TASKS!r}\n", setup, count=1, flags=re.S)
    assert n == 1
    setup = sub(setup, ('"--random_seed", "42"', f'"--random_seed", "{SEED}"'))
    cells = [cell("t57b-title", "markdown", "# SSA2 db57b — код K/V на ответах при равных байтах; сводки в int8" + (" — SMOKE на CPU" if smoke else "")),
             cell("t57b-pin", "code", PIN), cell("t57b-boot", "code", BOOT), cell("t57b-pre", "code", preamble("db57b-code-on-answers", "db57b_results.json") + "\n" + LONG_TEXT),
             cell("t57b-ref", "code", reference_cell() + ("" if smoke else "\n" + c45.GPU_CHECK)), cell("t57b-ruler", "code", setup)]
    if smoke:
        cells.append(cell("t57b-smoke-model", "code", c45.SMOKE_MODEL))
    cells += [cell(f"t57b-{n_}", "code", s) for n_, s in KERNEL]
    if smoke:
        cells += [cell("t57b-smoke-verify", "code", VERIFY57), cell("t57b-audits", "code", b54.audit_cell("db57b"))]
    name = "db57bsmoke" if smoke else "db57b"
    write_kernel(name, cells, b53.OWNER, SLUG + ("-smoke-v1" if smoke else "-v1"), [], kernel_sources=[c52.ESSAYS_KERNEL, b53.MAPS_KERNEL], enable_gpu=not smoke)
    if not smoke:
        f = HERE / name / "kernel-metadata.json"
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
