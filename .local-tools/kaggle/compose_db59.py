"""Compose the db59 kernel (roadmap stage E5-3, research/PREREG_DB59.md): longer prompts, the whole prompt through the store.

  RULER   seed 54, 64K and 128K, 4 NIAH tasks x 6 per length; then the same at 32K while time remains
          exact-all (dense HF), exact-ssa / exact-quest / window / ssa2 / all16-all after a dense prefix, ssa2-full (full path)
  code    one prompt per length through the packed code store: the same answer as the filled store, prefill time and memory
  bench   decode-step time at 32K / 128K / 1M: unpacking by a table against shifts, with and without the block cache

The kernel needs no private outputs of other kernels (db59_inputs.py). The trained db51 maps only served the checks of the latent
mode; the closed-form 8x maps take their place.

Usage: python compose_db59.py [--smoke] [--owner ACCOUNT]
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
import compose_db57b as b57
import compose_db58 as b58
import db59_inputs as inp
from kernel_common import BOOT, HERE, LONG_TEXT, PIN, cell, preamble, write_kernel

SLUG, SEED = "ssa2-db-59-long-prompts", 54
DB58 = c50.LOGS / "db58-20261221T112411Z" / "db58_results.json"
LENGTHS, PER_TASK, ANCHOR = [65536, 131072, 32768], 6, 32768
sub = b54.sub


def reference_cell():
    seen = sorted({s["sha256_input"] for s in json.loads(DB58.read_text(encoding="utf-8"))["samples"]})
    assert len(seen) == 212
    return b58.reference_cell() + f"\nSEED53_SHA = set({seen!r})"


S = b58.SETUP58
S = sub(S, (repr(b58.CODES), repr({"all16": ("all", 16)})), ("SEED51_SHA | SEED52_SHA)", "SEED51_SHA | SEED52_SHA | SEED53_SHA)"),
        ("for a, r in CODE_LAYER_LOSS.items()}\n", "for a, r in CODE_LAYER_LOSS.items() if a in CODES}\n"),
        ('assert CHK["code_layer_loss_rel"]["int4"] < 0.10 and max(', "assert max("),
        ("bench_lengths=(32768, 1048576)", "bench_lengths=(32768, 131072, 1048576)"), ("bench_lengths=(1024, 4096)", "bench_lengths=(1024, 2048, 4096)"))
i, j = S.index("KREAD, NIAH = 128,"), S.index('RESULTS["arms"] = {a: f"store {m}, select')
S = S[:i] + f'''KREAD, NIAH = 128, {b58.NIAH!r}
# arm -> (store, selection, summary, blocks per query head, whole prompt through the store); exact-all is the dense HF model
ARMS53 = {{"exact-ssa": ("exact", "ssa", "rot", KREAD, False), "exact-quest": ("exact", "ssa", "quest", KREAD, False),
          "window": ("exact", "ssa", "rot", 0, False), "all16-all": ("all16-fill", "all", "rot", K_, False),
          "ssa2": ("all16-fill", "ssa", "rot", KREAD, False), "ssa2-full": ("all16-fill", "ssa", "rot", KREAD, True)}}
''' + S[j:]
S = sub(S, ("for a, (m, s, u, k, f) in ARMS53.items()}\n", 'for a, (m, s, u, k, f) in ARMS53.items()}\nRESULTS["arms"] = {"exact-all": "the unpatched HF model with its own dense cache", **RESULTS["arms"]}\n'))
i, j = S.index("def arm_store("), S.index("def new_store(")
S = S[:i] + '''def arm_store(name, cap):
    """exact | all16-s8 (packed code, 8-bit summaries) | all16-fill (an exact store filled through the code, 8-bit summaries: the
    answers of all16-s8 at the reading speed of an exact store) | all16-recon (the same with fp16 summaries, for the check of db58).
    "-nocache": decoded blocks are not kept between steps; "-shift": unpacking by shifts; "-slow": the reference full path."""
    base, *opt = name.split("-")
    kind = opt[0] if opt else ""
    kw = dict(capacity=cap, device=DEVICE, dtype=STORE_DTYPE, rotary=real.model.rotary_emb, cache="nocache" not in opt, fast="slow" not in opt)
    if kind == "s8":
        return RealStore(NL, NKV, HD, HQ, "code", None, ("rot",), W_, S_, BLK_, K_, sum8=True,
                         code=PackedCode(CODES[base], cap, DEVICE, STORE_DTYPE, table="shift" not in opt), **kw)
    if kind in ("fill", "recon"):
        return RealStore(NL, NKV, HD, HQ, "exact", None, ("rot",), W_, S_, BLK_, K_, sum8=kind == "fill",
                         recon=PackedCode(CODES[base], B53["prefill_chunk"], DEVICE, STORE_DTYPE), **kw)
    assert base == "exact", name
    return RealStore(NL, NKV, HD, HQ, "exact", None, ("rot", "quest"), W_, S_, BLK_, K_, **kw)


''' + S[j:]
FULL_CHECK = '''# the full path of this kernel on the real model: fast == reference, filled store == packed store, shifts == table
CHK["full_paths"], fl_ = {}, {}
for nm in ("all16-s8-slow", "all16-s8", "all16-s8-shift", "all16-fill", "exact-slow", "exact"):
    cs = arm_store(nm, B53["check_len"] + 64)
    cs.select, cs.summary, cs.K, real.rstore = "ssa", "rot", 32, cs
    t1 = time.time()
    fl_[nm] = store_run(real, CK, CHUNK, B53["gen_check"])
    CHK["full_paths"][nm + " sec"] = time.time() - t1
    del cs
for a, b in (("all16-s8", "all16-s8-slow"), ("all16-s8-shift", "all16-s8"), ("all16-fill", "all16-s8-slow"), ("exact", "exact-slow")):
    CHK["full_paths"][f"{a} vs {b}"] = {"kl": kl(fl_[b][1][None], fl_[a][1][None]), "tokens_equal": sum(int(x == y) for x, y in zip(fl_[a][0], fl_[b][0]))}
real.rstore = None
'''
S = sub(S, ("real.rstore = None\ndel st_, lt_, sn_, sn2\n", FULL_CHECK + "del st_, lt_, sn_, sn2\n"),
        ('assert all(v < 1e-3 for a in CODES for v in CHK["code_paths"][a].values()), CHK\n',
         'assert all(v < 1e-3 for a in CODES for v in CHK["code_paths"][a].values()), CHK\n'
         'assert all(v["kl"] < 1e-2 for v in CHK["full_paths"].values() if isinstance(v, dict)), CHK\n'))
i, j = S.index("USED = [(L_, t, SAMPLES"), S.index("_sh = {sha_of(s_)")
S = S[:i] + '''MAIN = [L_ for L_ in LENGTHS if L_ != ANCHOR]
USED = [(L_, t, SAMPLES[(L_, t)][i]) for i in range(N_PER_TASK) for t in NIAH for L_ in MAIN]             # the curve first
USED += [(ANCHOR, t, SAMPLES[(ANCHOR, t)][i]) for i in range(N_PER_TASK) for t in NIAH]                   # then the anchor
''' + S[j:]
i, j = S.index("# ---- the trained 8x maps of db51"), S.index("from ssa2_db.latent_train import Consts")
S = S[:i] + S[j:]
S = sub(S, ("del MAPS55\n", 'B8 = MAPS55["lat8"][0]                                       # the latent mode is only checked here, not measured\ndel MAPS55\n'))
SETUP59 = S

BSTORE = {"ssa2": "all16-s8", "ssa2-shift": "all16-s8-shift", "ssa2-nocache": "all16-s8-nocache", "ssa2-nocache-shift": "all16-s8-nocache-shift"}
BENCH59 = sub(b58.BENCH58, (f"for a in {list(b58.BSTORE)!r}}}", f"for a in {list(BSTORE)!r}}}"), (f"arm_store({b58.BSTORE!r}[arm],", f"arm_store({BSTORE!r}[arm],"),
              ('configure(lb, arm.removesuffix("-nocache"))', 'configure(lb, "ssa2")'))
SETUP59 = sub(SETUP59, ('    assert (st.mode == "code") == name.endswith("-s8"), (st.mode, arm)\n', '    assert (st.mode == "code") <= name.startswith("all16"), (st.mode, arm)\n'))

RUN59 = r'''
# ---- RULER: the prompts one by one; every store is built when its arms run (two of them do not fit next to the HF cache at 128K)
T_MAIN, T_LAST = globals().get("T_LIMIT_S", 9.0 * 3600), 10.0 * 3600                # the last prompt starts before / everything ends by
REC = RESULTS.setdefault("samples", [])
RESULTS["time_limit_hit"] = False
DENSE_CHUNK = 512 if not SMOKE else 128                                            # SDPA scratch memory grows with chunk x length


def dense_answer(ids, P, n, chunk):
    """The unpatched model: dense prefill of the prefix (its keys / values kept on the CPU), the tail, greedy decoding."""
    rows_ = Rows()
    cache = dense_prefill_ingest(teacher, ids[:, :P], [rows_], chunk, keep_cache=True)
    lg = teacher(input_ids=ids[:, P:], past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
    toks = []
    for _ in range(n):
        toks.append(int(lg.argmax()))
        if toks[-1] == tok.eos_token_id:
            break
        lg = teacher(input_ids=torch.tensor([[toks[-1]]], device=DEVICE), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
    return toks, rows_


def scored(toks, t, s_, t1, **kw):
    pred = postprocess_pred(tok.decode(toks, skip_special_tokens=True))[:300]
    return {"score": METRIC[t]([pred], [s_["outputs"]]) / 100.0, "pred": pred, "sec": time.time() - t1, "steps": len(toks), **kw}


def guarded(rec, arm, f):
    """One arm; a failure is recorded and the other arms go on."""
    if CUDA:
        torch.cuda.reset_peak_memory_stats()
    try:
        rec[arm] = f()
        rec[arm]["peak_bytes"] = torch.cuda.max_memory_allocated() if CUDA else None
    except Exception as e:
        rec[arm] = {"error": "OOM" if isinstance(e, torch.OutOfMemoryError) else f"{type(e).__name__}: {str(e)[:200]}"}
        traceback.print_exc()
    real.rstore = None
    free_memory()


def full_path(st, arm, ids, t, s_):
    """The whole prompt through the store, then the answer; the prefill is timed on its own."""
    st.reset()
    real.rstore, t1 = configure(st, arm), time.time()
    n_ = (ids.shape[1] - 1) // CHUNK * CHUNK
    for s in range(0, n_, CHUNK):
        store_forward(real, ids[:, s:s + CHUNK])
    if CUDA:
        torch.cuda.synchronize()
    pre = time.time() - t1
    st.hits = [0, 0]
    toks, _ = store_run(real, ids[:, n_:], CHUNK, TOKENS_TO_GENERATE[t], tok.eos_token_id)
    return scored(toks, t, s_, t1, prefill_sec=pre, hits=list(st.hits))


def dense_prefix_arm(st, snap, arm, ids, P, t, s_):
    t1 = time.time()
    st.restore(snap)
    real.rstore = configure(st, arm)
    toks, _ = store_run(real, ids[:, P:], CHUNK, TOKENS_TO_GENERATE[t], tok.eos_token_id)
    return scored(toks, t, s_, t1, hits=list(st.hits))


def one_prompt(rec, L_, t, s_, ids, P):
    cap, box = int(ids.shape[1]) + TOKENS_TO_GENERATE[t] + 2 * CHUNK, {}

    def dense():
        for chunk in (DENSE_CHUNK, DENSE_CHUNK // 4):                              # once more with less scratch memory if it does not fit
            t1 = time.time()
            try:
                toks, box["rows"] = dense_answer(ids, P, TOKENS_TO_GENERATE[t], chunk)
                return scored(toks, t, s_, t1, chunk=chunk)
            except torch.OutOfMemoryError:
                if chunk != DENSE_CHUNK:
                    raise
            free_memory()                                                          # outside the except block: its traceback holds the tensors

    guarded(rec, "exact-all", dense)
    for name in dict.fromkeys(v[0] for v in ARMS53.values()):
        st = snap = None
        try:
            st = arm_store(name, cap)
            for k_, v_ in zip(box["rows"].k, box["rows"].v):
                st.ingest(k_.to(DEVICE), v_.to(DEVICE))
            snap = st.snapshot()
        except Exception as e:                                                     # the full path needs no dense prefix
            traceback.print_exc()
            rec.setdefault("store_errors", {})[name] = f"{type(e).__name__}: {str(e)[:200]}"
        for arm in [a for a, v in ARMS53.items() if v[0] == name]:                 # the full path last: it overwrites the store
            if st is not None and (snap is not None or ARMS53[arm][4]):
                guarded(rec, arm, (lambda: full_path(st, arm, ids, t, s_)) if ARMS53[arm][4] else (lambda: dense_prefix_arm(st, snap, arm, ids, P, t, s_)))
        del st, snap
        free_memory()


def code_prompt(L_):
    """The first prompt of a length through the packed code store: the answer must be the one of the filled store."""
    rec = next((r for r in REC if r["L"] == L_ and "score" in r.get("ssa2-full", {})), None)
    if rec is None or time.time() - T0_FIT > T_LAST - 0.75 * 3600:
        return
    s_ = next(x for l, t, x in USED if l == L_ and t == rec["task"] and x["index"] == rec["index"])
    ids = tok(prompt_of(s_), return_tensors="pt").input_ids.to(DEVICE)
    st = arm_store("all16-s8" + UNPACK, int(ids.shape[1]) + TOKENS_TO_GENERATE[rec["task"]] + 2 * CHUNK)
    guarded(rec, "ssa2-full-code", lambda: full_path(st, "ssa2-full", ids, rec["task"], s_))
    r_ = rec["ssa2-full-code"]
    r_["store_bytes"] = st.far_bytes("rot")
    r_["same_answer"] = r_.get("pred") == rec["ssa2-full"]["pred"]
    print(f"[code store] L={L_}: score {r_.get('score')} same answer {r_['same_answer']}, prefill {r_.get('prefill_sec', 0):.0f}s "
          f"(filled store {rec['ssa2-full']['prefill_sec']:.0f}s), peak {(r_.get('peak_bytes') or 0) / 2**30:.2f} GiB ({time.time() - T0_FIT:.0f}s)", flush=True)


_b = BENCH[str(max(B53["bench_lengths"]))]
UNPACK = "-shift" if (_b["ssa2-nocache-shift"]["median_s"] or 9e9) < (_b["ssa2-nocache"]["median_s"] or 9e9) else ""       # the faster one of the bench
RESULTS["unpack_choice"] = UNPACK or "table"
coded = set()
for L_, t, s_ in USED:
    if L_ == ANCHOR and not coded:                                                # the curve is complete: the packed store, then the anchor
        for l_ in MAIN:
            coded.add(l_)
            code_prompt(l_)
            save_results()
    if time.time() - T0_FIT > T_MAIN:
        RESULTS["time_limit_hit"] = True
        break
    rec = {"L": L_, "task": t, "index": s_["index"], "refs": s_["outputs"], "sha256_input": sha_of(s_)}
    REC.append(rec)
    ids = tok(prompt_of(s_), return_tensors="pt").input_ids.to(DEVICE)
    P = ids.shape[1] - TAIL
    rec["n_tokens"], rec["prefix_tokens"] = int(ids.shape[1]), int(P)
    one_prompt(rec, L_, t, s_, ids, P)
    save_results()
    print(f"{L_ // 1024}K {t} #{s_['index']}: " + " | ".join(f"{a} {rec[a]['score']:.2f}" if "score" in rec.get(a, {}) else f"{a} {rec.get(a, {}).get('error', 'none')[:40]}"
                                                          for a in ["exact-all", *ARMS53])
          + f" (dense {rec['exact-all'].get('sec', 0):.0f}s, full path {rec.get('ssa2-full', {}).get('sec', 0):.0f}s, {time.time() - T0_FIT:.0f}s)", flush=True)
free_memory()
RESULTS["total_sec"] = time.time() - T0_FIT
save_results()
'''.strip()

ANALYSIS59 = sub(b54._A, ("MIN_PAIRS, GAIN, TIME_RATIO, LAT_LOSS = 40, 0.10, 1.10, 0.10", "MIN_PAIRS = 20")) + r'''ALL_, ALL_ARMS = RESULTS["samples"], ["exact-all", *ARMS53]
PAIRS = [("exact-all", "ssa2-full"), ("exact-all", "ssa2"), ("ssa2", "ssa2-full"), ("exact-all", "exact-ssa"), ("exact-all", "all16-all"), ("exact-ssa", "ssa2"),
         ("exact-ssa", "exact-quest"), ("ssa2-full", "window")]
AN = {"by_length": {}}
for L_ in sorted(LENGTHS):
    rows = [r for r in ALL_ if r["L"] == L_]
    AN["by_length"][str(L_)] = {
        "n": sum("score" in r.get("exact-all", {}) and "score" in r.get("ssa2-full", {}) for r in rows),
        "mean_score": {a: mean_(a, rows) for a in ALL_ARMS}, "per_task": {t: {a: mean_(a, [r for r in rows if r["task"] == t]) for a in ALL_ARMS} for t in NIAH},
        "pairs": {f"{a} - {b}": cmp_(a, b) for a, b in PAIRS},
        "sec": {a: float(np.mean([r[a]["sec"] for r in rows if "sec" in r.get(a, {})] or [np.nan])) for a in ALL_ARMS},
        "peak_bytes": {a: max([r[a].get("peak_bytes") or 0 for r in rows if a in r] or [0]) for a in ALL_ARMS}}
CURVE = {L_: AN["by_length"][str(L_)]["pairs"]["exact-all - ssa2-full"] for L_ in sorted(LENGTHS)}
complete = all(CURVE[L_]["n"] >= MIN_PAIRS for L_ in MAIN)
AN["gates"] = {"complete": complete, "n": {str(L_): CURVE[L_]["n"] for L_ in CURVE}}
AN["verdict"] = verdict = "curve measured (described) -> E5-4, then E6" if complete else "not applicable (incomplete data) -> author decides"
RESULTS["analysis"] = AN
save_results()
for L_, v in AN["by_length"].items():
    print(f"L={L_} n={v['n']}:", {a: (round(x, 3) if x is not None else None) for a, x in v["mean_score"].items()})
    for name, q_ in v["pairs"].items():
        if "mean" in q_:
            print(f"  {name}: {q_['mean']:+.3f} CI [{q_['ci95'][0]:+.3f}, {q_['ci95'][1]:+.3f}] n={q_['n']}")
print("VERDICT:", verdict)
'''.rstrip()
VERIFY59 = sub(b53.SMOKE_VERIFY, ("    for arm in ARMS53:", '    for arm in ["exact-all", *ARMS53]:'), ('for a in ("ssa2-flat", "ssa2-rot"):', f"for a in {list(BSTORE)!r}:"),
               ("bad = []\n", '''bad = []
if set(RESULTS['layer_loss']) != {'lat8', 'lat4', *CODES} or not CHK['full_path_vs_hf_kl'] < 1e-6 or max(v for a in CODES for v in CHK['code_paths'][a].values()) > 1e-6:
    bad.append('layer loss / paths')
if any(v["kl"] > 1e-6 or v["tokens_equal"] != B53["gen_check"] for v in CHK["full_paths"].values() if isinstance(v, dict)):
    bad.append(f"full paths {CHK['full_paths']}")
codes_ = [r["ssa2-full-code"] for r in RESULTS["samples"] if "ssa2-full-code" in r]
if len(codes_) != len(MAIN) or not all(c.get("same_answer") for c in codes_):
    bad.append(f"code store {codes_}")
'''))
KERNEL = [("setup", SETUP59), ("bench", BENCH59), ("run", RUN59), ("analysis", ANALYSIS59)]
AUDITS = [("audit_code_store.py", [p]) for p in ("C2", "C10", "C13", "rest")] + [(f"audit_{n}.py", []) for n in ("ingest_sparse", "real_store", "latent_train")]


def audit_cell():
    """The audits, all at the same time (they do not depend on each other)."""
    src = {n: (HERE.parent / "audit" / n).read_text(encoding="utf-8") for n in dict.fromkeys(n for n, _ in AUDITS)}
    return f"""import subprocess, sys, pathlib
AUDIT_SRC = {src!r}
AUDIT_RUNS = {AUDITS!r}
for n_, x_ in AUDIT_SRC.items():
    pathlib.Path("/tmp/" + n_).write_text(x_, encoding="utf-8")
RESULTS["audits"], procs = {{}}, []
for i_, (n_, a_) in enumerate(AUDIT_RUNS):
    out_ = open(f"/tmp/audit_{{i_}}.txt", "w+")
    procs.append((" ".join([n_, *a_]), out_, subprocess.Popen([sys.executable, "/tmp/" + n_, "/content", *a_], stdout=out_, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="1"))))
for n_, out_, p_ in procs:
    code_ = p_.wait()
    out_.seek(0)
    txt_ = out_.read()
    print("=====", n_, "exit", code_, "\\n", txt_[-6000:], flush=True)
    RESULTS["audits"][n_] = {{"exit": code_, "ok": txt_.count(" OK"), "last": txt_.strip().splitlines()[-1:]}}
save_results()
assert all(v["exit"] == 0 for v in RESULTS["audits"].values()), RESULTS["audits"]"""


def main():
    smoke = "--smoke" in sys.argv
    owner = sys.argv[sys.argv.index("--owner") + 1] if "--owner" in sys.argv else b53.OWNER
    lengths, blocks, anchor = ([6144, 8192, 4096], 1, 4096) if smoke else (LENGTHS, PER_TASK, ANCHOR)
    setup = inp.embed_essays(c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA})
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {b58.NIAH!r}\nANCHOR = {anchor}\n", setup, count=1, flags=re.S)
    assert n == 1
    setup = sub(setup, ('"--random_seed", "42"', f'"--random_seed", "{SEED}"'))
    cells = [cell("t59-title", "markdown", "# SSA2 db59 — длина 64K и 128K, весь промпт через хранилище" + (" — SMOKE на CPU" if smoke else "")),
             cell("t59-pin", "code", PIN), cell("t59-boot", "code", BOOT), cell("t59-pre", "code", preamble("db59-long-prompts", "db59_results.json") + "\n" + LONG_TEXT),
             cell("t59-ref", "code", reference_cell() + ("" if smoke else "\n" + c45.GPU_CHECK)), cell("t59-ruler", "code", setup)]
    if smoke:
        cells += [cell("t59-same", "code", inp.same_prompts(LENGTHS, PER_TASK, SEED)), cell("t59-smoke-model", "code", c45.SMOKE_MODEL)]
    cells += [cell(f"t59-{n_}", "code", s) for n_, s in KERNEL]
    if smoke:
        cells += [cell("t59-smoke-verify", "code", VERIFY59), cell("t59-audits", "code", audit_cell())]
    name = "db59smoke" if smoke else "db59"
    write_kernel(name, cells, owner, SLUG + ("-smoke-v1" if smoke else "-v1"), [], kernel_sources=[c52.ESSAYS_KERNEL] if smoke else [], enable_gpu=not smoke)
    if not smoke:
        f = HERE / name / "kernel-metadata.json"
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
