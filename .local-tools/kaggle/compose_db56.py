"""Compose the db56 kernel (research/PREREG_DB56.md): confirmation of the pair chosen in db54 / db55 on new prompts.

SSA2 = latent 4x (maps fitted on books + records, as lat4-mixed of db55) + post-RoPE summaries + 128 blocks per head.
  bench   decode-step time and peak memory at 32K / 512K / 1M (4x; 8x for reference)
  RULER   seed 51, 4 NIAH tasks x 12, 32K
          dense prefix : exact-all, lat4-all, ssa2-4x, ssa2-8x, raw-128
          full path    : ssa2-4x-full (the whole prompt through the store); raw-128-full in a second pass, while time remains

Usage: python compose_db56.py [--smoke]
"""
import json
import re
import sys

import compose_db42 as c42
import compose_db45 as c45
import compose_db50 as c50
import compose_db52 as c52
import compose_db53b as b53
import compose_db54 as b54
from kernel_common import BOOT, HERE, LONG_TEXT, PIN, cell, preamble, write_kernel

SLUG, SEED = "ssa2-db-56-confirm-full-path", 51
PRIOR = {"SEED49_SHA": "db54-20261219T132602Z/db54_results.json", "SEED50_SHA": "db55-20261219T132800Z/db55_results.json"}
sub = b54.sub


def reference_cell():
    out = b54.reference_cell("db55")
    for name, f in PRIOR.items():
        seen = sorted({s["sha256_input"] for s in json.loads((c50.LOGS / f).read_text(encoding="utf-8"))["samples"]})
        assert len(seen) == 48
        out += f"\n{name} = set({seen!r})"
    ll = json.loads((c50.LOGS / PRIOR["SEED50_SHA"]).read_text(encoding="utf-8"))["layer_loss"]
    return out + f"\nDB55_LAYER_LOSS = { {'lat8': ll['lat8-mixed'], 'lat4': ll['lat4-mixed']}!r}"


S = b54.SETUP55
i, j = S.index("# arm -> (basis, sides read exactly"), S.index("C_ = Consts(teacher")
S = S[:i] + '''# store -> (basis, sides read exactly, payload compression)
MAPS55 = {"lat8": (split_basis(2 * U_, 2 * U_), (), 8.0), "lat4": (split_basis(4 * U_, 4 * U_), (), 4.0)}
''' + S[j:]
i, j = S.index('ARMS53 = {"exact-all"'), S.index("def new_store(")
S = S[:i] + '''KREAD = 128
# arm -> (store, selection, summary, blocks per query head, whole prompt through the store)
ARMS53 = {"exact-all": ("exact", "all", "raw", K_, False), "lat4-all": ("lat4", "all", "rot", K_, False),
          "ssa2-4x": ("lat4", "ssa", "rot", KREAD, False), "ssa2-8x": ("lat8", "ssa", "rot", KREAD, False),
          "raw-128": ("exact", "ssa", "rot", KREAD, False),
          "ssa2-4x-full": ("lat4", "ssa", "rot", KREAD, True), "raw-128-full": ("exact", "ssa", "rot", KREAD, True)}
RESULTS["arms"] = {a: f"store {m}, select {s}, summary {u}, {k} blocks, {'whole prompt through the store' if f else 'dense prefix'}"
                   for a, (m, s, u, k, f) in ARMS53.items()}
if not SMOKE:                                                # the same maps as db55 (they were not saved there)
    CHK["layer_loss_vs_db55_rel"] = max(abs(RESULTS["layer_loss"][a][n] / DB55_LAYER_LOSS[a][n] - 1) for a in MAPS55 for n in ("books", "mixed"))
    assert CHK["layer_loss_vs_db55_rel"] < 0.05, CHK
    torch.save({a: {"n": b.n, "width": b.width, "mu": {t: b.mu[t].cpu() for t in "kv"}, "enc": {t: [x.half().cpu() for x in b.U[t]] for t in "kv"},
                    "dec": {t: [x.half().cpu() for x in b.dec[t]] for t in "kv"}} for a, (b, _, _) in MAPS55.items()}, OUT_JSON.parent / "db56_maps_fp16.pt")


def arm_store(name, cap):
    """The store of an arm with the one summary its selection uses."""
    return RealStore(NL, NKV, HD, HQ, "exact" if name == "exact" else "latent", None if name == "exact" else MAPS55[name][0], ("rot",),
                     W_, S_, BLK_, K_, capacity=cap, device=DEVICE, dtype=STORE_DTYPE, rotary=real.model.rotary_emb)


''' + S[j:]
S = sub(S, ('    _, st.select, st.summary = ARMS53[arm]\n    assert st.mode == ("exact" if arm == "exact-all" else "latent"), (st.mode, arm)\n',
            '    name, st.select, _, st.K, _ = ARMS53[arm]\n    st.summary = "rot"                                       # "all" reads everything: no summary is used\n'
            '    assert (st.mode == "exact") == (name == "exact"), (st.mode, arm)\n'),
        ('| SEED48_SHA)', '| SEED48_SHA | SEED49_SHA | SEED50_SHA)'),
        ("real.rstore = configure(st_, \"exact-all\")\n", "st_.select, st_.summary, real.rstore = \"all\", \"raw\", st_\n"),
        ('CHK["selection_paths"] = {}\n', '''# the full path with everything read: the whole text through the store in chunks == HF
st_.reset()
st_.select, real.rstore = "all", st_
CHK["full_path_vs_hf_kl"] = kl(hf_last[None], store_run(real, CK, CHUNK, 0)[1][None])
assert CHK["full_path_vs_hf_kl"] < 1e-3, CHK
st_.reset()
dense_prefill_ingest(teacher, CK[:, :P_ck], [st_], B53["prefill_chunk"])
sn_["exact"] = st_.snapshot()
CHK["selection_paths"] = {}
'''),
        ('bench_lengths=(32768, 1048576)', 'bench_lengths=(32768, 524288, 1048576)'))
SETUP56 = S
_b = b53.BENCH.index("try:\n    for L in B53")
BENCH56 = b53.BENCH[:_b] + r'''class Rows:
    """Dense prefill rows kept on the CPU: the prefill's memory is free before the large store is allocated."""

    def __init__(self):
        self.k, self.v = [], []

    def ingest(self, k, v):
        self.k.append(k.cpu())
        self.v.append(v.cpu())


book_rows = Rows()
dense_prefill_ingest(teacher, BOOK, [book_rows], B53["prefill_chunk"])
free_memory()
for L in B53["bench_lengths"]:
    rec = BENCH.setdefault(str(L), {a: {"times_s": []} for a in ("ssa2-4x", "ssa2-8x")})
    for _ in range(B53["repeats"]):
        for arm in rec:
            lb = None
            try:
                free_memory()
                lb = arm_store(ARMS53[arm][0], L + B53["warmup"] + B53["steps"] + 8)
                for k_, v_ in zip(book_rows.k, book_rows.v):
                    lb.ingest(k_.to(DEVICE), v_.to(DEVICE))
                lb.tile_to(L)
                free_memory()
                ts, pk = timed_steps(configure(lb, arm))
                rec[arm]["times_s"] += ts
                rec[arm]["peak_bytes"] = max(pk or 0, rec[arm].get("peak_bytes", 0))
                rec[arm]["store_bytes"] = lb.far_bytes("rot", L)
            except torch.OutOfMemoryError as e:
                rec[arm]["error"] = f"OOM: {str(e)[:160]}"
            real.rstore = lb = None
            free_memory()
    for v in rec.values():
        v["median_s"] = float(np.median(v["times_s"])) if v["times_s"] and "error" not in v else None
    print(f"[bench] L={L}:", {a: (f"{v['median_s'] * 1e3:.1f} ms, peak {v['peak_bytes'] / 2**30:.2f} GiB, store {v['store_bytes'] / 2**30:.2f} GiB"
                                  if v["median_s"] else v.get("error")) for a, v in rec.items()}, f"({time.time() - T0_FIT:.0f}s)", flush=True)
    save_results()
del book_rows
free_memory()
'''.rstrip()

RUN56 = r'''
# ---- RULER: pass 1 = the dense-prefix arms and the full SSA2 path of every prompt; pass 2 = the full path on exact keys
T_LIMIT, T_LIMIT2 = globals().get("T_LIMIT_S", 8 * 3600), 10 * 3600
REC = RESULTS.setdefault("samples", [])
RESULTS["time_limit_hit"], oom_prefill = False, 0
CAP = max(LENGTHS) + max(TOKENS_TO_GENERATE.values()) + 2 * CHUNK
STORES = {n: arm_store(n, CAP) for n in ("exact", "lat8", "lat4")}
if CUDA:
    torch.cuda.reset_peak_memory_stats()


def answer(rec, arm, s_, ids, P, snaps):
    name, _, _, _, full = ARMS53[arm]
    st, t1 = STORES[name], time.time()
    try:
        if full:
            st.reset()
        else:
            st.restore(snaps[name])
        real.rstore = configure(st, arm)
        toks, _ = store_run(real, ids if full else ids[:, P:], CHUNK, TOKENS_TO_GENERATE[rec["task"]], tok.eos_token_id)
        pred = postprocess_pred(tok.decode(toks, skip_special_tokens=True))[:300]
        rec[arm] = {"score": METRIC[rec["task"]]([pred], [s_["outputs"]]) / 100.0, "pred": pred, "sec": time.time() - t1, "steps": len(toks)}
    except torch.OutOfMemoryError:
        free_memory()
        rec[arm] = {"error": "OOM"}
    except Exception as e:
        traceback.print_exc()
        rec[arm] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    finally:
        real.rstore = None


for L_, t, s_ in USED:
    if time.time() - T0_FIT > T_LIMIT or oom_prefill >= 2:
        RESULTS["time_limit_hit"] = True
        break
    rec = {"L": L_, "task": t, "index": s_["index"], "refs": s_["outputs"], "sha256_input": sha_of(s_)}
    REC.append(rec)
    ids = tok(prompt_of(s_), return_tensors="pt").input_ids.to(DEVICE)
    P = ids.shape[1] - TAIL
    rec["n_tokens"], rec["prefix_tokens"] = int(ids.shape[1]), int(P)
    try:
        t1 = time.time()
        for st in STORES.values():
            st.reset()
        dense_prefill_ingest(teacher, ids[:, :P], list(STORES.values()), B53["prefill_chunk"])
        free_memory()
        snaps = {m: st.snapshot() for m, st in STORES.items()}
        rec["prefill_sec"] = time.time() - t1
    except torch.OutOfMemoryError:
        oom_prefill += 1
        rec["error"] = "OOM in the dense prefill"
        free_memory()
        save_results()
        continue
    for arm in [a for a in ARMS53 if not ARMS53[a][4]] + ["ssa2-4x-full"]:      # the full path last: it overwrites its store
        answer(rec, arm, s_, ids, P, snaps)
    del snaps
    RESULTS["peak_bytes_run"] = torch.cuda.max_memory_allocated() if CUDA else None
    save_results()
    print(f"{t} #{s_['index']}: " + " | ".join(f"{a} {rec[a].get('score', float('nan')):.2f}" for a in ARMS53 if a in rec)
          + f" (full path {rec['ssa2-4x-full'].get('sec', 0):.0f}s, {time.time() - T0_FIT:.0f}s)", flush=True)
for rec, (L_, t, s_) in zip(REC, USED):
    if time.time() - T0_FIT > T_LIMIT2:
        RESULTS["time_limit_hit"] = True
        break
    ids = tok(prompt_of(s_), return_tensors="pt").input_ids.to(DEVICE)
    answer(rec, "raw-128-full", s_, ids, None, None)
    save_results()
    print(f"[pass 2] {t} #{s_['index']}: raw-128-full {rec['raw-128-full'].get('score', float('nan')):.2f} ({time.time() - T0_FIT:.0f}s)", flush=True)
del STORES
free_memory()
RESULTS["total_sec"] = time.time() - T0_FIT
save_results()
'''.strip()

ANALYSIS56 = sub(b54._A, ("MIN_PAIRS, GAIN, TIME_RATIO, LAT_LOSS = 40, 0.10, 1.10, 0.10", "MIN_PAIRS, TOTAL_LOSS, STEP_S, PATH_LOSS = 40, 0.15, 0.25, 0.10")) + r'''AN = {"mean_score": {a: mean_(a, rows) for a in ARMS53},
      "per_task": {t: {a: mean_(a, [r for r in rows if r["task"] == t]) for a in ARMS53} for t in TASKS},
      "primary": {"exact-all - ssa2-4x": cmp_("exact-all", "ssa2-4x"), "ssa2-4x - ssa2-4x-full": cmp_("ssa2-4x", "ssa2-4x-full")},
      "secondary": {f"{a} - {b}": cmp_(a, b) for a, b in (("exact-all", "lat4-all"), ("lat4-all", "ssa2-4x"), ("ssa2-4x", "ssa2-8x"), ("exact-all", "raw-128"),
                                                          ("raw-128", "raw-128-full"), ("raw-128-full", "ssa2-4x-full"), ("exact-all", "ssa2-4x-full"))},
      "sec_per_arm": {a: float(np.mean([r[a]["sec"] for r in rows if "sec" in r.get(a, {})] or [np.nan])) for a in ARMS53}}
p1, p3 = AN["primary"]["exact-all - ssa2-4x"], AN["primary"]["ssa2-4x - ssa2-4x-full"]
top = RESULTS.get("bench", {}).get(str(max(B53["bench_lengths"])), {}).get("ssa2-4x", {})
measured = bool(top.get("median_s")) or "error" in top
complete = p1["n"] >= MIN_PAIRS and p3["n"] >= MIN_PAIRS and measured
g1 = complete and p1["mean"] <= TOTAL_LOSS
g2 = complete and "error" not in top and top["median_s"] <= STEP_S
g3 = complete and p3["mean"] <= PATH_LOSS
AN["gates"] = {"complete": complete, "G1_quality": bool(g1), "G2_1M_on_T4": bool(g2), "G3_full_path": bool(g3), "step_ms_1M": (top.get("median_s") or 0) * 1e3,
               "peak_gib_1M": (top.get("peak_bytes") or 0) / 2**30, "error_1M": top.get("error")}
if not complete:
    verdict = "not applicable (incomplete data) -> author decides"
elif g1 and g2 and g3:
    verdict = "confirmed -> E5"
else:
    verdict = "not confirmed: " + ", ".join(n for n, ok in (("quality", g1), ("1M on T4", g2), ("full path", g3)) if not ok) + " -> author decides"
AN["verdict"] = verdict
RESULTS["analysis"] = AN
save_results()
print("mean score:", {a: (round(v, 3) if v is not None else None) for a, v in AN["mean_score"].items()})
for name, q_ in [*AN["primary"].items(), *AN["secondary"].items()]:
    if "mean" in q_:
        print(f"  {name}: {q_['mean']:+.3f} CI [{q_['ci95'][0]:+.3f}, {q_['ci95'][1]:+.3f}] n={q_['n']} up/down/same {q_['up']}/{q_['down']}/{q_['same']}")
print("gates:", AN["gates"])
print("VERDICT:", verdict)
'''.rstrip()
VERIFY56 = sub(b53.SMOKE_VERIFY, ('for a in ("ssa2-flat", "ssa2-rot"):', 'for a in ("ssa2-4x", "ssa2-8x"):'),
               ("bad = []\n", "bad = []\nif not (OUT_JSON.parent / 'db56_results.json').exists() or not CHK['full_path_vs_hf_kl'] < 1e-6:\n    bad.append('full path')\n"))
KERNEL = [("setup", SETUP56), ("bench", BENCH56), ("run", RUN56), ("analysis", ANALYSIS56)]
b54.AUDITS["db56"] = [("audit_ingest_sparse.py", []), ("audit_real_store.py", []), ("audit_tree_select.py", []), ("audit_latent_train.py", [])]


def main():
    smoke = "--smoke" in sys.argv
    lengths, blocks = ([4096], 2) if smoke else ([32768], 12)
    setup = c52.pin_essays(c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA})
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {c45.SEL_TASKS!r}\n", setup, count=1, flags=re.S)
    assert n == 1
    setup = sub(setup, ('"--random_seed", "42"', f'"--random_seed", "{SEED}"'))
    cells = [cell("t56-title", "markdown", "# SSA2 db56 — подтверждение: латент 4× + 128 блоков, полный путь, 1M" + (" — SMOKE на CPU" if smoke else "")),
             cell("t56-pin", "code", PIN), cell("t56-boot", "code", BOOT), cell("t56-pre", "code", preamble("db56-confirm", "db56_results.json") + "\n" + LONG_TEXT),
             cell("t56-ref", "code", reference_cell() + ("" if smoke else "\n" + c45.GPU_CHECK)), cell("t56-ruler", "code", setup)]
    if smoke:
        cells.append(cell("t56-smoke-model", "code", c45.SMOKE_MODEL))
    cells += [cell(f"t56-{n_}", "code", s) for n_, s in KERNEL]
    if smoke:
        cells += [cell("t56-smoke-verify", "code", VERIFY56), cell("t56-audits", "code", b54.audit_cell("db56"))]
    name = "db56smoke" if smoke else "db56"
    write_kernel(name, cells, b53.OWNER, SLUG + ("-smoke-v1" if smoke else "-v1"), [], kernel_sources=[c52.ESSAYS_KERNEL, b53.MAPS_KERNEL], enable_gpu=not smoke)
    if not smoke:
        f = HERE / name / "kernel-metadata.json"
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
