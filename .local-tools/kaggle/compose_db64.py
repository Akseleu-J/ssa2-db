"""Compose the db64 kernels (roadmap stage E6v, criterion (3), research/PREREG_DB64.md): SSA2 alone beyond the length where
exact-all fits the two cards, on Qwen2.5-7B-Instruct-1M (2 x T4), the whole prompt through the all16 store with the long-chunk
prefill of db63 (C4096-T16, the pick of db63a2 under PREREG_DB63A s. 5).

The setup of db62 (two cards, layers 0-3 on cuda:0 as in the db63a2 speed run, audit_two_gpu, the full fit of the all16 code
with 8-bit post-RoPE summaries, the checks); one arm, no dense prefill (it does not fit beyond 64K, PREREG_DB63 s. 2).
  RULER   seed 60, 4 NIAH tasks; the haystack is the first HAY64 words of the pinned essays (130K words covered 128K only; 512K
          needs ~430K words at 1.22 tokens per word). That does not fit Kaggle's 1 MB source limit next to the kernel, so a CPU
          kernel of the same account (--hay, slug HAY_SLUG) embeds it and writes it out; db64 attaches it and checks its sha256.
          The smoke checks that the prompts from it equal those from the full file. Two parts, each in its own session
          (the 10.5 h limit, PREREG_DB64 s. 6):
            a  128K x 2 per task + 256K x 2 per task (16 prompts)
            b  512K x 1 per task (4 prompts)
          RULER makes N_GEN = 2 samples per task and length in every part and in the smoke: the same prompts everywhere.
  rehearsal  before the ladder: the store at the longest length of the part (BOOK prefix tiled, a fixture) and one prefill
             chunk at its end: peak memory per card and the time per token against the db63a2 fit
  ladder  lengths ascending, tasks interleaved; before each prompt its predicted time must fit the time left, else it is
          skipped and recorded: the db63a2 fit times max(FACTOR_MIN, 1.1 x the largest measured / fit ratio of the prompts so
          far, or of the rehearsal before the first), plus the decoding margin; an OOM stops the ladder at that length
  per prompt  score, prefill time, decoding time per step, peak memory per card (allocated and reserved), union of the tiles

Usage: python compose_db64.py (--hay | --part a | --part b | --smoke) [--owner ACCOUNT] [--t-limit HOURS]
       (--hay first, on the account of the run: its output is a kernel source of the others)
"""
import hashlib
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

SLUG, SEED, MODEL = "ssa2-db-64-qwen7b-long", 60, d62.MODEL
HAY_SLUG, HAY64, HAY_FILE = "ssa2-db-64-haystack-v1", 450_000, "PaulGrahamEssays_db64.json"
N_GEN = 2                                                         # RULER samples per task and length (all parts, smoke)
PARTS = {"a": {131072: 2, 262144: 2}, "b": {524288: 1}}           # prompts per task and length
SMOKE_LEN = {4096: 1, 8192: 1}
FIT_A, FIT_B = 0.0047529065920521385, 3.38055003495846e-08        # db63a2, C4096-T16: s per token at L = a + b L (E-084)
DECODE_MARGIN_S, FACTOR_MIN = 600, 1.0                            # PREREG_DB64 s. 6
sub = d62.sub


def check_size(name):
    """Kaggle refuses a kernel source of 1 MB or more (ERR-027): check before the push."""
    f = HERE / name / f"{name}.ipynb"
    n = f.stat().st_size
    assert n < 1_000_000, f"{f.name}: {n} bytes, Kaggle takes less than 1 MB"
    print(f"{f.name}: {n} bytes (< 1 MB)")


def hay64():
    """(the first HAY64 words of the pinned essays as they stand in the file, their sha256): db59_inputs.haystack with HAY64."""
    old, inp.HAY_WORDS = inp.HAY_WORDS, HAY64
    try:
        return inp.haystack()
    finally:
        inp.HAY_WORDS = old


def attach_haystack(setup, owner):
    """The db42 setup cell with the haystack of the HAY_SLUG kernel output instead of a download (cf. db59_inputs.embed_essays)."""
    text, sha = hay64()
    old = '    _jd = f"{RULER_DIR}/scripts/data/synthetic/json"\n'
    new = old + f'''    _hf = glob.glob("/kaggle/input/**/{HAY_FILE}", recursive=True)
    assert _hf, "the db64 haystack is not attached: kernel {owner}/{HAY_SLUG}"
    _hay = json.load(open(_hf[0], encoding="utf-8"))["text"]
    assert hashlib.sha256(_hay.encode("utf-8")).hexdigest() == "{sha}", "not the db64 haystack"
    json.dump({{"text": _hay}}, open(f"{{_jd}}/PaulGrahamEssays.json", "w"))
    RESULTS["haystack"] = {{"words": {HAY64}, "sha256": "{sha}", "of_file": "{c52.ESSAYS_SHA}", "from": _hf[0]}}
'''
    tail = 'print("RULER", RESULTS["ruler"])\n'
    return sub(setup, (old, new), (tail, tail + f'assert RESULTS["ruler"]["essays_chars"] == {len(text)}, "not the db64 haystack"\n'))


def hay_kernel(owner):
    import base64
    import lzma
    import os
    text, sha = hay64()
    preset = int(os.environ.get("SSA2_LZMA_PRESET", 9))       # ERR-026 (the sha256 below checks the text)
    blob = base64.b85encode(lzma.compress(text.encode("utf-8"), preset=preset | lzma.PRESET_EXTREME)).decode("ascii")
    src = (f'import base64, hashlib, json, lzma\n_hay = lzma.decompress(base64.b85decode("{blob}")).decode("utf-8")\n'
           f'assert hashlib.sha256(_hay.encode("utf-8")).hexdigest() == "{sha}"\n'
           f'json.dump({{"text": _hay}}, open("/kaggle/working/{HAY_FILE}", "w", encoding="utf-8"))\n'
           f'print("db64 haystack: {HAY64} words of the pinned essays, sha256 {sha}")\n')
    cells = [cell("t64h-title", "markdown", f"# SSA2 db64 — стог RULER: первые {HAY64} слов закреплённых эссе (источник для db64)"),
             cell("t64h-write", "code", src)]
    write_kernel("db64hay", cells, owner, HAY_SLUG, [], kernel_sources=[], enable_gpu=False)
    check_size("db64hay")


S = d62.SETUP62
i, j = S.index("ARMS53 = {"), S.index('RESULTS["arms"] = {a: f"store {m}, select')
S = S[:i] + '''ARMS53 = {"ssa2": ("all16-s8", "ssa", "rot", KREAD, True)}   # db64: the whole prompt through the store (long-chunk prefill)
''' + S[j:]
SETUP64 = S

RUN64 = r'''
# ---- db64 (PREREG_DB64): SSA2 alone beyond exact-all; the whole prompt through the store (long-chunk prefill)
T_LIMIT = globals().get("T_LIMIT_S", 9 * 3600)
REC = RESULTS.setdefault("samples", [])
RESULTS["time_limit_hit"], RESULTS["skipped_budget"], RESULTS["skipped_after_oom"] = False, [], []
RESULTS["per_length"] = {str(L_): n_ for L_, n_ in PER_LEN.items()}
ARM = "ssa2"
CAP = max(LENGTHS) + max(TOKENS_TO_GENERATE.values()) + 2 * PCHUNK
NDEV = torch.cuda.device_count() if CUDA else 0
st = arm_store(ARMS53[ARM][0], CAP)


def sync():
    for d_ in range(NDEV):
        torch.cuda.synchronize(d_)


def reset_peaks():
    for d_ in range(NDEV):
        torch.cuda.reset_peak_memory_stats(d_)


def peaks():
    return {"allocated": [torch.cuda.max_memory_allocated(d_) for d_ in range(NDEV)],
            "reserved": [torch.cuda.max_memory_reserved(d_) for d_ in range(NDEV)]} if CUDA else None


def fit_sec(L):                                   # db63a2 fit (C4096-T16): prefill time to L = a L + b L^2 / 2
    return FIT_A * L + FIT_B * L * L / 2


def run_timed(ids, C, n_gen, eos):
    """store_run (real_store.py) with the prefill and each decoding step timed apart: the same calls in the same order."""
    sync()
    t1 = time.perf_counter()
    last = None
    for s in range(0, ids.shape[1], C):
        last = store_forward(real, ids[:, s:s + C])
    sync()
    pre = time.perf_counter() - t1
    toks, nxt, steps = [], int(last.argmax()), []
    first = last
    for _ in range(n_gen):
        toks.append(nxt)
        if eos is not None and nxt == eos:
            break
        t1 = time.perf_counter()
        last = store_forward(real, torch.tensor([[nxt]], device=ids.device))
        nxt = int(last.argmax())
        steps.append(time.perf_counter() - t1)
    return toks, first, pre, steps


def arm_on(st):
    st.reset()
    configure(st, ARM)
    st.ptile, st.punion = PTILE, [0, 0, 0]
    real.rstore = st
    return st


# rehearsal at the longest length (fixture: the BOOK prefix tiled), one prefill chunk at its end: memory and speed
LM, FACTOR, OBS = max(LENGTHS), FACTOR_MIN, []          # OBS: measured / fit prefill time of the prompts done
n0 = (BOOK.shape[1] // 2) // BLK_ * BLK_
c0 = min(PCHUNK, BOOK.shape[1] - n0)
try:
    reset_peaks()
    arm_on(st)
    real.rstore = None
    dense_prefill_ingest(teacher, BOOK[:, :n0], [st], B53["prefill_chunk"])
    st.tile_to(LM - c0)
    real.rstore = st
    sync()
    t1 = time.perf_counter()
    lg_ = store_forward(real, BOOK[:, n0:n0 + c0])
    sync()
    sec_ = time.perf_counter() - t1
    assert bool(torch.isfinite(lg_).all()), "non-finite logits in the rehearsal"
    r_fit = FIT_A + FIT_B * LM
    RATIO0 = (sec_ / c0) / r_fit
    FACTOR = max(FACTOR_MIN, 1.1 * RATIO0)
    RESULTS["rehearsal_max"] = {"L": LM, "tokens": c0, "sec": sec_, "s_per_tok": sec_ / c0, "fit_s_per_tok": r_fit, "factor": FACTOR,
                                "peak": peaks(), "union_frac": st.punion[0] / max(st.punion[1], 1)}
    del lg_
except torch.OutOfMemoryError as e:
    RESULTS["rehearsal_max"] = {"L": LM, "error": f"OOM: {str(e)[:160]}", "peak": peaks()}
finally:
    real.rstore = None
    st.ptile = 0
    st.hot = [None] * len(st.hot)
    st.reset()
    free_memory()
print("rehearsal at the longest length:", RESULTS["rehearsal_max"], flush=True)
save_results()

USED64 = [(L_, t, SAMPLES[(L_, t)][i]) for L_ in LENGTHS for i in range(PER_LEN[L_]) for t in NIAH]
RESULTS["planned"] = {str(L_): PER_LEN[L_] * len(NIAH) for L_ in LENGTHS}
stop_len = None
for L_, t, s_ in USED64:
    key_ = {"L": L_, "task": t, "index": s_["index"]}
    if stop_len is not None and L_ >= stop_len:
        RESULTS["skipped_after_oom"].append(key_)
        continue
    left, need = T_LIMIT - (time.time() - T0_FIT), FACTOR * fit_sec(L_) + DECODE_MARGIN_S
    if need > left:
        RESULTS["time_limit_hit"] = True
        RESULTS["skipped_budget"].append(dict(key_, need_s=need, left_s=left, factor=FACTOR))
        continue
    rec = {"L": L_, "task": t, "index": s_["index"], "refs": s_["outputs"], "sha256_input": sha_of(s_)}
    REC.append(rec)
    ids = tok(chat_of(s_), return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    rec["n_tokens"] = int(ids.shape[1])
    t1 = time.time()
    try:
        reset_peaks()
        arm_on(st)
        toks, _, pre, steps = run_timed(ids, PCHUNK, TOKENS_TO_GENERATE[t], tok.eos_token_id)
        pred = postprocess_pred(tok.decode(toks, skip_special_tokens=True))[:300]
        rec[ARM] = {"score": METRIC[t]([pred], [s_["outputs"]]) / 100.0, "pred": pred, "sec": time.time() - t1, "prefill_sec": pre,
                    "fit_prefill_sec": fit_sec(rec["n_tokens"]), "decode_steps": len(steps),
                    "decode_s_per_step": float(np.mean(steps)) if steps else None, "hits": list(st.hits),
                    "union_frac": st.punion[0] / max(st.punion[1], 1), "peak": peaks(), "factor_before": FACTOR}
        OBS.append(pre / rec[ARM]["fit_prefill_sec"])
        FACTOR = max(FACTOR_MIN, 1.1 * max(OBS))
    except torch.OutOfMemoryError as e:
        rec[ARM] = {"error": f"OOM: {str(e)[:160]}", "peak": peaks(), "sec": time.time() - t1}
        stop_len = L_
    except Exception as e:
        traceback.print_exc()
        rec[ARM] = {"error": f"{type(e).__name__}: {str(e)[:200]}", "sec": time.time() - t1}
    finally:
        real.rstore = None
        st.ptile = 0
        st.hot = [None] * len(st.hot)
        free_memory()
    del ids
    save_results()
    r_ = rec[ARM]
    print(f"{L_ // 1024}K {t} #{s_['index']}: " + (f"score {r_['score']:.2f}, prefill {r_['prefill_sec']:.0f}s (fit {r_['fit_prefill_sec']:.0f}s), "
          f"decode {(r_['decode_s_per_step'] or 0):.2f} s/step" if "error" not in r_ else r_["error"]) + f" ({time.time() - T0_FIT:.0f}s)", flush=True)
    if "error" in r_ and len(REC) >= 2 and "error" in REC[-2].get(ARM, {}):      # fail fast (ERR-007): two prompts in a row
        RESULTS["stopped_repeated_error"] = True
        save_results()
        print("stopped: two prompts in a row failed", flush=True)
        break
del st
free_memory()
RESULTS["total_sec"] = time.time() - T0_FIT
save_results()
'''

ANALYSIS64 = r'''
# ---- analysis (PREREG_DB64 s. 5): per length, descriptive; criterion (3) at the longest complete length of this part
import json
GB30 = 30 * 10**9                                 # roadmap E6v (3): the peak within 2 x 15 GB
rng_ = np.random.default_rng(0)
AN = {"per_length": {}, "part": PART}


def _m(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


for L_ in LENGTHS:
    rs = [r for r in RESULTS["samples"] if r["L"] == L_]
    ok = [r for r in rs if "score" in r.get(ARM, {})]
    sc = np.array([r[ARM]["score"] for r in ok], dtype=float)
    ci = None
    if len(sc) >= 2:
        bs = rng_.choice(sc, (10000, len(sc))).mean(1)
        ci = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
    pk = [r[ARM]["peak"] for r in ok if r[ARM].get("peak")]
    AN["per_length"][str(L_)] = {
        "planned": PER_LEN[L_] * len(NIAH), "done": len(ok), "errors": len(rs) - len(ok),
        "mean_score": float(sc.mean()) if len(sc) else None, "ci95_bootstrap": ci,
        "by_task": {t: _m([r[ARM]["score"] for r in ok if r["task"] == t]) for t in NIAH},
        "prefill_sec": _m([r[ARM]["prefill_sec"] for r in ok]), "fit_prefill_sec": _m([r[ARM]["fit_prefill_sec"] for r in ok]),
        "prefill_s_per_ktok": _m([1000 * r[ARM]["prefill_sec"] / r["n_tokens"] for r in ok]),
        "decode_s_per_step": _m([r[ARM]["decode_s_per_step"] for r in ok]),
        "union_frac": _m([r[ARM]["union_frac"] for r in ok]),
        "peak_allocated_per_card": [max(p["allocated"][d_] for p in pk) for d_ in range(len(pk[0]["allocated"]))] if pk else None,
        "peak_reserved_per_card": [max(p["reserved"][d_] for p in pk) for d_ in range(len(pk[0]["reserved"]))] if pk else None}
complete = [L_ for L_ in LENGTHS if AN["per_length"][str(L_)]["done"] == AN["per_length"][str(L_)]["planned"]]
AN["complete_lengths"] = complete
AN["longest_complete"] = Lc = max(complete) if complete else None
if SMOKE:
    AN["verdict"] = "not applicable (smoke: random model)"
elif Lc is None:
    AN["verdict"] = "no length of this part complete -> author decides"
else:
    v_ = AN["per_length"][str(Lc)]
    res_ = v_["peak_reserved_per_card"] or []
    AN["criterion3"] = {"L": Lc, "score": v_["mean_score"], "score_ok": v_["mean_score"] >= 0.5,
                        "peak_reserved_per_card": res_, "memory_ok": bool(res_) and sum(res_) <= GB30}
    c3 = AN["criterion3"]
    AN["verdict"] = (f"criterion (3) of this part at {Lc}: score {v_['mean_score']:.3f} "
                     + ("met" if c3["score_ok"] and c3["memory_ok"] else "not met") + " (PREREG_DB64 s. 5: the decision joins both parts)")
RESULTS["analysis"] = AN
save_results()
print("PER LENGTH:", json.dumps(AN["per_length"], indent=1), flush=True)
print("FINAL VERDICT:", AN["verdict"], flush=True)
'''

VERIFY64 = r'''
bad = []
if set(RESULTS["analysis"]["per_length"]) != {str(L_) for L_ in LENGTHS}:
    bad.append("analysis lengths")
if len(RESULTS["samples"]) != len(USED64) or RESULTS["skipped_budget"] or RESULTS["skipped_after_oom"]:
    bad.append(f"samples {len(RESULTS['samples'])} of {len(USED64)}")
for s_ in RESULTS["samples"]:
    r_ = s_.get(ARM, {})
    if not (0.0 <= r_.get("score", -1) <= 1.0 and r_.get("prefill_sec", 0) > 0 and r_.get("decode_steps", 0) >= 1 and 0.0 < r_.get("union_frac", 0) <= 1.0):
        bad.append(f"{s_['L']} {s_['task']}: {r_}")
if "sec" not in RESULTS.get("rehearsal_max", {}):
    bad.append(f"rehearsal {RESULTS.get('rehearsal_max')}")
# run_timed is store_run: the same tokens and the same first logits on a smoke prompt
s0_ = USED64[0][2]
ids0 = tok(chat_of(s0_), return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
outs_ = []
for timed in (True, False):
    st2 = arm_store(ARMS53[ARM][0], ids0.shape[1] + 2 * PCHUNK + 64)
    arm_on(st2)
    outs_.append(run_timed(ids0, PCHUNK, 8, None)[:2] if timed else store_run(real, ids0, PCHUNK, 8, None))
    real.rstore = None
    del st2
RESULTS["run_timed_vs_store_run"] = {"tokens_equal": outs_[0][0] == outs_[1][0], "kl": kl(outs_[1][1][None], outs_[0][1][None])}
if not (RESULTS["run_timed_vs_store_run"]["tokens_equal"] and RESULTS["run_timed_vs_store_run"]["kl"] < 1e-9):
    bad.append(f"run_timed {RESULTS['run_timed_vs_store_run']}")
if any(v["kl"] > 1e-6 or v["tokens_equal"] != B53["gen_check"] for v in CHK["full_paths"].values() if isinstance(v, dict)):
    bad.append(f"full paths {CHK['full_paths']}")
if set(RESULTS['layer_loss']) != {'lat8', 'lat4', *CODES} or not CHK['full_path_vs_hf_kl'] < 1e-6 or max(v for a in CODES for v in CHK['code_paths'][a].values()) > 1e-6:
    bad.append('layer loss / paths')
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
    if "--hay" in sys.argv:
        return hay_kernel(owner)
    part = "smoke" if smoke else arg("--part", "")
    assert part in ("smoke", *PARTS), "--hay | --part a | --part b | --smoke"
    per_len = SMOKE_LEN if smoke else PARTS[part]
    setup = attach_haystack(c42.SETUP_TMPL % {"lengths": sorted(per_len), "blocks": N_GEN, "boot_sha": c42.BOOT_SHA}, owner)
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {b58.NIAH!r}\n", setup, count=1, flags=re.S)
    assert n == 1
    setup = sub(setup, ('"--random_seed", "42"', f'"--random_seed", "{SEED}"'), ('MODEL = "Qwen/Qwen2.5-1.5B"', f'MODEL = "{MODEL}"'))
    consts = (f"PART, PER_LEN = {part!r}, {per_len!r}                       # prompts per task and length (PREREG_DB64 s. 3)\n"
              f"PCHUNK, PTILE = {1024 if smoke else 4096}, 16                 # the prefill pick (PREREG_DB63 s. 4, E-084)\n"
              f"FIT_A, FIT_B, DECODE_MARGIN_S, FACTOR_MIN = {FIT_A!r}, {FIT_B!r}, {DECODE_MARGIN_S}, {FACTOR_MIN}   # PREREG_DB64 s. 6\n")
    two = d62.AUDIT_DIR.joinpath("audit_two_gpu.py").read_text(encoding="utf-8")
    gpu_check = c45.GPU_CHECK + '\nassert torch.cuda.device_count() >= 2, "db64 needs the two T4 of GPU T4 x2"\nRESULTS["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]\n'
    title = f"# SSA2 db64{'' if smoke else part} — SSA2 за пределом exact-all: {MODEL} на двух T4, RULER {', '.join(f'{L // 1024}K' for L in sorted(per_len))}, настоящий префилл"
    cells = [cell("t64-title", "markdown", title + (" — SMOKE на CPU" if smoke else "")),
             cell("t64-pin", "code", 'import os\nos.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")\n' + PIN),
             cell("t64-boot", "code", BOOT), cell("t64-pre", "code", preamble("db64-long", "db64_results.json") + "\n" + LONG_TEXT),
             cell("t64-ref", "code", d62.reference_cell() + ("" if smoke else "\n" + gpu_check + f"\nAUDIT_TWO_GPU = {two!r}\n" + d62.AUDIT2)),
             cell("t64-ruler", "code", setup)]
    if smoke:
        real_lengths = sorted(L for p in PARTS.values() for L in p)
        cells += [cell("t64-same", "code", inp.same_prompts(real_lengths, N_GEN, SEED)), cell("t64-smoke-model", "code", c45.SMOKE_MODEL)]
    run = (f"T_LIMIT_S = {t_limit} * 3600                               # set by compose_db64 --t-limit\n" + RUN64) if not smoke else RUN64
    cells += [cell("t64-setup", "code", SETUP64), cell("t64-chat", "code", d62.CHAT), cell("t64-consts", "code", consts),
              cell("t64-run", "code", run), cell("t64-analysis", "code", ANALYSIS64)]
    if smoke:
        b59.AUDITS[:] = d61.AUDITS + [("audit_two_gpu.py", []), ("audit_prefill.py", [])]
        cells += [cell("t64-smoke-verify", "code", VERIFY64), cell("t64-audits", "code", b59.audit_cell())]
    name = "db64smoke" if smoke else f"db64{part}"
    write_kernel(name, cells, owner, SLUG + ("-smoke-v1" if smoke else f"-{part}-v1"), [],
                 kernel_sources=([c52.ESSAYS_KERNEL] if smoke else []) + [f"{owner}/{HAY_SLUG}"], enable_gpu=not smoke)
    check_size(name)
    if not smoke:
        f = HERE / name / "kernel-metadata.json"
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"                # Kaggle CLI: 'NvidiaTeslaT4' is GPU T4 x2
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
