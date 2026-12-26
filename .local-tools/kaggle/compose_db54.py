"""Compose the db54 and db55 kernels (roadmap amendment 5), both built from the audited db53b cells.

db54 (research/PREREG_DB54.md)  how many blocks to read: post-RoPE summary, 32 / 64 / 128 / 256 blocks per query head,
                                latent 8x (db51 maps) and exact keys; RULER 32K seed 49; step time at 32K and 1M
db55 (research/PREREG_DB55.md)  what the latent loses without any selection: fitting text (books / books + records),
                                split between keys and values, compression 8x / 5.3x / 4x; RULER 32K seed 50

Usage: python compose_db54.py {db54|db55} [--smoke]
"""
import json
import re
import sys

import compose_db42 as c42
import compose_db45 as c45
import compose_db50 as c50
import compose_db52 as c52
import compose_db53b as b53
from kernel_common import BOOT, HERE, LONG_TEXT, PIN, cell, preamble, write_kernel

OWNER = b53.OWNER
DB53B = c50.LOGS / "db53b-20261219T064009Z" / "db53b_results.json"
SLUGS = {"db54": "ssa2-db-54-read-budget", "db55": "ssa2-db-55-latent-capacity"}
SEEDS = {"db54": 49, "db55": 50}
FILES = {"db54": ("latent_store.py", "real_store.py"), "db55": ("latent_store.py", "real_store.py", "latent_train.py", "mixed_text.py")}


def sub(s, *pairs):
    for a, b in pairs:
        assert s.count(a) == 1, (s.count(a), a)
        s = s.replace(a, b)
    return s


def reference_cell(which):
    import hashlib
    base = b53.reference_cell()
    seed48 = sorted({s["sha256_input"] for s in json.loads(DB53B.read_text(encoding="utf-8"))["samples"]})
    assert len(seed48) == 48
    files = {f: hashlib.sha256((c50.SRC / f).read_bytes()).hexdigest() for f in FILES[which]}
    base = re.sub(r"REPO_SHA = \{.*?\}", f"REPO_SHA = {files!r}", base)
    return base + f"\nSEED48_SHA = set({seed48!r})"


_OVER = ('(SEED43_SHA | SEED44_SHA | SEED45_SHA | SEED46_SHA | SEED47_SHA)', '(SEED43_SHA | SEED44_SHA | SEED45_SHA | SEED46_SHA | SEED47_SHA | SEED48_SHA)')
_NAME = ('CHK["prompts_overlap_seeds_43_47"] = ', 'CHK["prompts_overlap_old_seeds"] = ')
_NAME2 = ('CHK["prompts_overlap_seeds_43_47"] == 0', 'CHK["prompts_overlap_old_seeds"] == 0')
_i, _j = b53.SETUP.index('ARMS53 = {'), b53.SETUP.index('def new_store(')
_ARMS_OLD = b53.SETUP[_i:_j]

# ------------------------------------------------------------------ db54
BUDGETS = (32, 64, 128, 256)
SETUP54 = sub(b53.SETUP, _OVER, _NAME, _NAME2, (_ARMS_OLD, f'''BUDGETS = {BUDGETS}
ARMS53 = {{**{{f"ssa2-rot-{{k}}": ("latent", "ssa", "rot", k) for k in BUDGETS}}, "lat-all": ("latent", "all", "rot", K_),
          **{{f"raw-rot-{{k}}": ("exact", "ssa", "rot", k) for k in (32, 128, 256)}}, "exact-all": ("exact", "all", "raw", K_)}}
RESULTS["arms"] = {{a: f"store {{m}}, select {{s}}, summary {{u}}, {{k}} blocks" for a, (m, s, u, k) in ARMS53.items()}}


'''), ('mode, st.select, st.summary = ARMS53[arm]', 'mode, st.select, st.summary, st.K = ARMS53[arm]'))
# only the summaries in use
SETUP54 = sub(SETUP54, ('st_, lt_ = new_store("exact", B53["check_len"] + 64), new_store("latent", B53["check_len"] + 64)',
                        'st_, lt_ = new_store("exact", B53["check_len"] + 64), new_store("latent", B53["check_len"] + 64, ("rec", "rot"))'))
_bi = b53.BENCH.index("try:\n    for L in B53"); _bj = b53.BENCH.index('except torch.OutOfMemoryError as e:')
BENCH54 = b53.BENCH[:_bi] + r'''BARMS = [f"ssa2-rot-{k}" for k in BUDGETS]
try:
    for L in B53["bench_lengths"]:
        BENCH[str(L)] = {a: {"times_s": []} for a in BARMS}
    lb = new_store("latent", max(B53["bench_lengths"]) + B53["warmup"] + B53["steps"] + 8, ("rot",))
    dense_prefill_ingest(teacher, BOOK, [lb], B53["prefill_chunk"])
    lb_snap = lb.snapshot()
    for L in B53["bench_lengths"]:
        lb.restore(lb_snap)
        lb.tile_to(L)
        full = lb.snapshot()
        for _ in range(B53["repeats"]):
            for arm in BARMS:                                 # the same 1M store, budgets interleaved
                lb.restore(full)
                free_memory()
                ts, pk = timed_steps(configure(lb, arm))
                BENCH[str(L)][arm]["times_s"] += ts
                BENCH[str(L)][arm]["peak_bytes"] = pk
    for L, rec in BENCH.items():
        for v in rec.values():
            v["median_s"] = float(np.median(v["times_s"]))
        print(f"[bench] L={L}:", {a: f"{v['median_s'] * 1e3:.1f} ms" for a, v in rec.items()}, f"({time.time() - T0_FIT:.0f}s)", flush=True)
''' + b53.BENCH[_bj:]
RUN54 = sub(b53.RUN, ("for arm, (mode, sel, summ) in ARMS53.items():", "for arm, (mode, *_) in ARMS53.items():"))
_A = b53.ANALYSIS[:b53.ANALYSIS.index("AN = {")]
ANALYSIS54 = sub(_A, ("MIN_PAIRS, GAIN, TIME_RATIO, LAT_LOSS = 40, 0.10, 1.10, 0.10", "MIN_PAIRS, TOL, TIME_RATIO = 40, 0.05, 1.5")) + r'''AN = {"mean_score": {a: mean_(a, rows) for a in ARMS53},
      "per_task": {t: {a: mean_(a, [r for r in rows if r["task"] == t]) for a in ARMS53} for t in TASKS},
      "selection loss (lat-all - ssa2-rot-K)": {str(k): cmp_("lat-all", f"ssa2-rot-{k}") for k in BUDGETS},
      "secondary": {f"{a} - {b}": cmp_(a, b) for a, b in (("ssa2-rot-64", "ssa2-rot-32"), ("ssa2-rot-128", "ssa2-rot-32"), ("ssa2-rot-256", "ssa2-rot-32"),
                                                          ("exact-all", "lat-all"), ("exact-all", "raw-rot-32"), ("exact-all", "raw-rot-128"), ("exact-all", "raw-rot-256"))},
      "sec_per_arm": {a: float(np.mean([r[a]["sec"] for r in rows if "sec" in r.get(a, {})] or [np.nan])) for a in ARMS53}}
loss_ = AN["selection loss (lat-all - ssa2-rot-K)"]
top = RESULTS.get("bench", {}).get(str(max(B53["bench_lengths"])), {})
ms = {k: top.get(f"ssa2-rot-{k}", {}).get("median_s") for k in BUDGETS}
complete = all(loss_[str(k)]["n"] >= MIN_PAIRS for k in BUDGETS) and all(ms.values())
ok_q = {k: loss_[str(k)].get("mean", 1.0) <= TOL for k in BUDGETS}
ok_t = {k: bool(ms[k]) and bool(ms[32]) and ms[k] <= TIME_RATIO * ms[32] for k in BUDGETS}
good = [k for k in BUDGETS if ok_q[k] and ok_t[k]]
AN["gates"] = {"complete": complete, "quality_ok": ok_q, "time_ok": ok_t, "ms_at_max_length": {k: (v or 0) * 1e3 for k, v in ms.items()}}
if not complete:
    verdict = "not applicable (incomplete data) -> author decides"
elif good:
    verdict = f"read budget = {good[0]} blocks"
elif any(ok_q.values()):
    verdict = "enough blocks exist but the step at 1M is more than 1.5x slower -> author decides"
else:
    verdict = "no budget up to 256 comes within 0.05 of reading everything -> author decides"
AN["verdict"], AN["budget"] = verdict, (good[0] if complete and good else None)
RESULTS["analysis"] = AN
save_results()
print("mean score:", {a: (round(v, 3) if v is not None else None) for a, v in AN["mean_score"].items()})
for name, q_ in [(f"lat-all - ssa2-rot-{k}", v) for k, v in loss_.items()] + list(AN["secondary"].items()):
    if "mean" in q_:
        print(f"  {name}: {q_['mean']:+.3f} CI [{q_['ci95'][0]:+.3f}, {q_['ci95'][1]:+.3f}] n={q_['n']} up/down/same {q_['up']}/{q_['down']}/{q_['same']}")
print("gates:", AN["gates"])
print("VERDICT:", verdict)
'''.rstrip()
VERIFY54 = sub(b53.SMOKE_VERIFY, ('for a in ("ssa2-flat", "ssa2-rot"):', 'for a in BARMS:'))

# ------------------------------------------------------------------ db55
_fi = b53.SETUP.index("# ---- the trained 8x maps of db51"); _fj = b53.SETUP.index("real = convert_qwen_to_real_store(")
FIT55 = r'''
from ssa2_db.latent_train import Consts, LinearMaps, collect, fit_metric, key_metric, val_loss, value_metric
from ssa2_db.mixed_text import mix_records

# ---- closed-form maps fitted on books + records (PREREG_DB55 section 2); the db51 maps (books only, trained) are the baseline
FIT = dict(T=8192, n_plain=12, n_mixed=12, n_val=2, seed=55, n_q=128, q_lo=1024, max_dist=32768) if not SMOKE else \
    dict(T=1024, n_plain=2, n_mixed=2, n_val=1, seed=55, n_q=32, q_lo=256, max_dist=4096)
t1 = time.time()
_n = FIT["n_plain"] + FIT["n_mixed"]
_src = globals().get("FIT_STUB") or long_text_blocks(tok, FIT["T"], _n + 2 * FIT["n_val"])
FIT_IDS, FIT_SRC = _src
assert FIT_IDS.shape == (_n + 2 * FIT["n_val"], FIT["T"]) and FIT_SRC.startswith("pg19-test") and "wikitext" not in FIT_SRC, FIT_SRC
MIXED, MIX_STATS = mix_records(tok, FIT_IDS[FIT["n_plain"]:_n], FIT["seed"])
VAL_MIXED, _ = mix_records(tok, FIT_IDS[_n + FIT["n_val"]:], FIT["seed"] + 1)
TRAIN_IDS, VAL_SETS = torch.cat([FIT_IDS[: FIT["n_plain"]], MIXED]), {"books": FIT_IDS[_n:_n + FIT["n_val"]], "mixed": VAL_MIXED}
_h = lambda x: {hashlib.sha256(b.numpy().tobytes()).hexdigest() for b in x}
CHK["fit_val_overlap"] = len(_h(TRAIN_IDS) & (_h(VAL_SETS["books"]) | _h(VAL_MIXED)))
DK = NL * KVD
S1 = {t: torch.zeros(DK, dtype=torch.float64, device=DEVICE) for t in "kv"}
GR = {t: torch.zeros(DK, DK, dtype=torch.float64, device=DEVICE) for t in "kv"}
QQ = torch.zeros(NL, HQ, HD, HD, dtype=torch.float64, device=DEVICE)
NTR = 0
for i in range(len(TRAIN_IDS)):                              # one block at a time: the rows are not kept
    NTR += collect(teacher, TRAIN_IDS[i:i + 1], FIT["n_q"], FIT["q_lo"], 0, QQ, GR, S1)[1]
MET_ = {"k": key_metric(teacher, QQ.cpu(), NTR, W_, FIT["max_dist"]), "v": value_metric(teacher)}
s1c, grc = {t: S1[t].cpu() for t in "kv"}, {t: GR[t].cpu() for t in "kv"}
del GR
free_memory()
U_ = KVD // 16                                               # width unit: 16 for Qwen2.5-1.5B
WIDE = fit_metric(s1c, grc, NTR, MET_, NL, KVD, [U_, 2 * U_, 3 * U_, 4 * U_, KVD], device=DEVICE)
del grc


def split_basis(wk, wv):
    """Keys with wk and values with wv directions per layer; the narrower one is padded with zero columns."""
    w = max(wk, wv)
    pad = lambda m, n, dim: F.pad(m, (0, n - m.shape[1]) if dim == 1 else (0, 0, 0, n - m.shape[0]))
    b = {"k": WIDE[wk], "v": WIDE[wv]}
    return LatentBasis.from_maps(NL, KVD, NL, w, {t: b[t].mu[t] for t in "kv"}, {t: [pad(b[t].U[t][0], NL * w, 1)] for t in "kv"},
                                 {t: [pad(b[t].dec[t][0], NL * w, 0)] for t in "kv"}, DEVICE)


# arm -> (basis, sides read exactly, payload compression 2*KVD / (wk + wv))
MAPS55 = {"lat8-books": (B8, (), 8.0), "lat8-mixed": (split_basis(2 * U_, 2 * U_), (), 8.0), "lat8-k1v3": (split_basis(U_, 3 * U_), (), 8.0),
          "lat8-k3v1": (split_basis(3 * U_, U_), (), 8.0), "lat5-mixed": (split_basis(3 * U_, 3 * U_), (), 16 / 3), "lat4-mixed": (split_basis(4 * U_, 4 * U_), (), 4.0),
          "keys-only": (split_basis(2 * U_, 2 * U_), ("v",), None), "values-only": (split_basis(2 * U_, 2 * U_), ("k",), None)}
C_ = Consts(teacher, FIT["T"], W_, S_)
VAL_ = {n: collect(teacher, ids_, FIT["n_q"], FIT["q_lo"], 1)[0] for n, ids_ in VAL_SETS.items()}
RESULTS["layer_loss"] = {a: {n: val_loss(LinearMaps(b).to(DEVICE), C_, v) for n, v in VAL_.items()} for a, (b, ex, _) in MAPS55.items() if not ex}
CHK["layer_loss_fullrank"] = val_loss(LinearMaps(WIDE[KVD]).to(DEVICE), C_, VAL_["mixed"][:1])
RESULTS["fit"] = dict(FIT, tokens=NTR, source=FIT_SRC, mixed=MIX_STATS, sec=time.time() - t1)
print("layer loss:", {a: {n: round(x, 4) for n, x in v.items()} for a, v in RESULTS["layer_loss"].items()}, f"({time.time() - T0_FIT:.0f}s)", flush=True)
assert CHK["fit_val_overlap"] == 0 and CHK["layer_loss_fullrank"] < 1e-3, CHK
del WIDE, VAL_, C_, QQ, S1
free_memory()
save_results()
'''.strip()
SETUP55 = sub(b53.SETUP[:_fj] + FIT55 + "\n" + b53.SETUP[_fj:], _OVER, _NAME, _NAME2, (_ARMS_OLD, '''ARMS53 = {"exact-all": ("exact-all", "all", "raw"), **{a: (a, "all", "lat") for a in MAPS55}}
RESULTS["arms"] = {a: ("exact keys and values" if a == "exact-all" else f"latent, payload compression {MAPS55[a][2]}, exact side {MAPS55[a][1]}") for a in ARMS53}


'''), ('    mode, st.select, st.summary = ARMS53[arm]\n    assert st.mode == mode, (st.mode, arm)\n',
       '    _, st.select, st.summary = ARMS53[arm]\n    assert st.mode == ("exact" if arm == "exact-all" else "latent"), (st.mode, arm)\n'),
    ('CHK["selection_paths"] = {}\n', '''bt_ = RealStore(NL, NKV, HD, HQ, "latent", B8, ("lat",), W_, S_, BLK_, K_, capacity=B53["check_len"] + 64, device=DEVICE, dtype=STORE_DTYPE,
                rotary=real.model.rotary_emb, keep_exact=("k", "v"))
dense_prefill_ingest(teacher, CK[:, :P_ck], [bt_], B53["prefill_chunk"])
bt_.select, bt_.summary, real.rstore = "all", "lat", bt_
CHK["keep_exact_both_equals_exact_kl"] = kl(lr_[None], store_run(real, CK[:, P_ck:], CHUNK, 0)[1][None])
assert CHK["keep_exact_both_equals_exact_kl"] < 1e-3, CHK
del bt_
CHK["selection_paths"] = {}
'''))
RUN55 = sub(b53.RUN, ('STORES = {"latent": new_store("latent", CAP), "exact": new_store("exact", CAP)}', '''STORES = {"exact-all": RealStore(NL, NKV, HD, HQ, "exact", None, ("raw",), W_, S_, BLK_, K_, capacity=CAP, device=DEVICE, dtype=STORE_DTYPE,
                                 rotary=real.model.rotary_emb)}
for a_, (b_, ex_, _) in MAPS55.items():
    STORES[a_] = RealStore(NL, NKV, HD, HQ, "latent", b_, ("lat",), W_, S_, BLK_, K_, capacity=CAP, device=DEVICE, dtype=STORE_DTYPE,
                           rotary=real.model.rotary_emb, keep_exact=ex_)
free_memory()'''))
ANALYSIS55 = sub(_A, ("MIN_PAIRS, GAIN, TIME_RATIO, LAT_LOSS = 40, 0.10, 1.10, 0.10", "MIN_PAIRS, LAT_LOSS = 40, 0.10")) + r'''AN = {"mean_score": {a: mean_(a, rows) for a in ARMS53},
      "per_task": {t: {a: mean_(a, [r for r in rows if r["task"] == t]) for a in ARMS53} for t in TASKS},
      "latent loss (exact-all - arm)": {a: cmp_("exact-all", a) for a in MAPS55},
      "secondary": {f"{a} - {b}": cmp_(a, b) for a, b in (("lat8-mixed", "lat8-books"), ("lat8-k1v3", "lat8-mixed"), ("lat8-k3v1", "lat8-mixed"),
                                                          ("lat5-mixed", "lat8-mixed"), ("lat4-mixed", "lat8-mixed"))},
      "layer_loss": RESULTS.get("layer_loss"),
      "sec_per_arm": {a: float(np.mean([r[a]["sec"] for r in rows if "sec" in r.get(a, {})] or [np.nan])) for a in ARMS53}}
loss_ = AN["latent loss (exact-all - arm)"]
METHODS = ["lat8-books", "lat8-mixed", "lat8-k1v3", "lat8-k3v1", "lat5-mixed", "lat4-mixed"]
complete = all(loss_[a]["n"] >= MIN_PAIRS for a in METHODS)
pick = None
if complete:
    best8 = min(METHODS[:4], key=lambda a: loss_[a]["mean"])              # ties: the earlier one
    pick = next((a for a in (best8, "lat5-mixed", "lat4-mixed") if loss_[a]["mean"] <= LAT_LOSS), None)
AN["gates"] = {"complete": complete, "within_0.10": {a: loss_[a].get("mean", 1.0) <= LAT_LOSS for a in METHODS}}
AN["pick"] = pick
if not complete:
    verdict = "not applicable (incomplete data) -> author decides"
elif pick:
    verdict = f"latent = {pick} (payload {MAPS55[pick][2]:.1f}x); to be confirmed on new prompts"
else:
    verdict = "no linear latent down to 4x stays within 0.10 -> author decides"
AN["verdict"] = verdict
RESULTS["analysis"] = AN
save_results()
print("mean score:", {a: (round(v, 3) if v is not None else None) for a, v in AN["mean_score"].items()})
for name, q_ in [(f"exact-all - {a}", v) for a, v in loss_.items()] + list(AN["secondary"].items()):
    if "mean" in q_:
        print(f"  {name}: {q_['mean']:+.3f} CI [{q_['ci95'][0]:+.3f}, {q_['ci95'][1]:+.3f}] n={q_['n']} up/down/same {q_['up']}/{q_['down']}/{q_['same']}")
print("gates:", AN["gates"])
print("VERDICT:", verdict)
'''.rstrip()
_vi, _vj = b53.SMOKE_VERIFY.index('for L in B53["bench_lengths"]:'), b53.SMOKE_VERIFY.index('if not RESULTS["analysis"]')
VERIFY55 = b53.SMOKE_VERIFY[:_vi] + '''print("--- sample of the mixed fitting text:", tok.decode(MIXED[0][:900])[-2500:], MIX_STATS)
assert MIXED.shape == (FIT["n_mixed"], FIT["T"]) and bool((mix_records(tok, FIT_IDS[FIT["n_plain"]:_n], FIT["seed"])[0] == MIXED).all())
if set(RESULTS["layer_loss"]) != {a for a in MAPS55 if not MAPS55[a][1]} or RESULTS["fit"]["mixed"]["questions"] < 1:
    bad.append(f"fit {RESULTS['fit']}")
''' + b53.SMOKE_VERIFY[_vj:]

KERNELS = {"db54": [("setup", SETUP54), ("bench", BENCH54), ("run", RUN54), ("analysis", ANALYSIS54)],
           "db55": [("setup", SETUP55), ("run", RUN55), ("analysis", ANALYSIS55)]}
VERIFY = {"db54": VERIFY54, "db55": VERIFY55}
TITLES = {"db54": "сколько блоков читать (сводка после RoPE)", "db55": "что теряет латент без выбора: данные, делёж K/V, степень сжатия"}


# the repo's audits, run on Kaggle CPU in the smoke kernels (the owner's laptop has too little memory for them)
AUDITS = {"db54": [("audit_ingest_sparse.py", []), ("audit_real_store.py", []), ("audit_tree_select.py", [])],
          "db55": [("audit_ingest_sparse.py", ["--keep"]), ("audit_two_stage_diag.py", []), ("audit_latent_train.py", [])]}


def audit_cell(which):
    src = {n: (HERE.parent / "audit" / n).read_text(encoding="utf-8") for n, _ in AUDITS[which]}
    return f"""import subprocess, sys, pathlib
AUDIT_SRC = {src!r}
AUDIT_RUNS = {AUDITS[which]!r}
RESULTS["audits"] = {{}}
for n_, a_ in AUDIT_RUNS:
    pathlib.Path("/tmp/" + n_).write_text(AUDIT_SRC[n_], encoding="utf-8")
    r_ = subprocess.run([sys.executable, "/tmp/" + n_, "/content", *a_], capture_output=True, text=True)
    print(r_.stdout[-6000:], r_.stderr[-1500:], flush=True)
    RESULTS["audits"][n_] = {{"exit": r_.returncode, "ok": r_.stdout.count(" OK"), "last": r_.stdout.strip().splitlines()[-1:]}}
save_results()
assert all(v["exit"] == 0 for v in RESULTS["audits"].values()), RESULTS["audits"]"""


def main():
    which, smoke = sys.argv[1], "--smoke" in sys.argv
    lengths, blocks = ([4096], 2) if smoke else ([32768], 12)
    setup = c52.pin_essays(c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA})
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {c45.SEL_TASKS!r}\n", setup, count=1, flags=re.S)
    assert n == 1
    setup = sub(setup, ('"--random_seed", "42"', f'"--random_seed", "{SEEDS[which]}"'))
    p = "t" + which[2:]
    cells = [cell(f"{p}-title", "markdown", f"# SSA2 {which} — {TITLES[which]}; RULER 32K" + (" — SMOKE на CPU" if smoke else "")),
             cell(f"{p}-pin", "code", PIN), cell(f"{p}-boot", "code", BOOT),
             cell(f"{p}-pre", "code", preamble(SLUGS[which][5:], f"{which}_results.json") + "\n" + LONG_TEXT),
             cell(f"{p}-ref", "code", reference_cell(which) + ("" if smoke else "\n" + c45.GPU_CHECK)), cell(f"{p}-ruler", "code", setup)]
    if smoke:
        cells.append(cell(f"{p}-smoke-model", "code", c45.SMOKE_MODEL))
    cells += [cell(f"{p}-{n_}", "code", s) for n_, s in KERNELS[which]]
    if smoke:
        cells.append(cell(f"{p}-smoke-verify", "code", VERIFY[which]))
        cells.append(cell(f"{p}-audits", "code", audit_cell(which)))
    name = which + ("smoke" if smoke else "")
    write_kernel(name, cells, OWNER, SLUGS[which] + ("-smoke-v1" if smoke else "-v1"), [], kernel_sources=[c52.ESSAYS_KERNEL, b53.MAPS_KERNEL],
                 enable_gpu=not smoke)
    if not smoke:
        f = HERE / name / "kernel-metadata.json"
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
