"""Compose the db61 kernels (roadmap stage E6a, amendment 7, research/PREREG_DB61.md): SSA2 against xKV-SR at equal code bytes.

  RULER   seed 56, 32K, dense prefix: 4 NIAH tasks x 24 = 96 prompts per model; exact-all is the unpatched HF model
  arms    ssa2 (our code + our selection), xkv-sr (xKV 16x + ShadowKV landmarks), xkv-sr-8x, xkv-ours (xKV 16x + our selection),
          ssa2-landmark (our code + landmarks), xkv-all, all16-all
  bench   decode step at 32K / 1M: ssa2 (shifts / table, with and without the block cache) and xkv-sr (code store)
One kernel per model (--model 1.5b | 3b). The kernels need no private outputs of other kernels (db59_inputs.py).

Usage: python compose_db61.py --model 1.5b|3b [--smoke] [--owner ACCOUNT] [--t-limit HOURS]
"""
import json
import re
import sys

import compose_db42 as c42
import compose_db45 as c45
import compose_db52 as c52
import compose_db53b as b53
import compose_db54 as b54
import compose_db58 as b58
import compose_db59 as b59
import compose_db60 as b60
import db59_inputs as inp
from kernel_common import BOOT, HERE, LONG_TEXT, PIN, cell, preamble, write_kernel

SEED, LENGTH, PER_TASK, MIN_PAIRS = 56, 32768, 24, 84
MODELS = {"1.5b": "Qwen/Qwen2.5-1.5B", "3b": "Qwen/Qwen2.5-3B"}
DB60 = b60.c50.LOGS / "db60-20261223T021748Z" / "db60_results.json"
sub = b54.sub


def reference_cell():
    seen = sorted({s["sha256_input"] for s in json.loads(DB60.read_text(encoding="utf-8"))["samples"]})
    assert len(seen) == 96
    return b60.reference_cell() + f"\nSEED55_SHA = set({seen!r})"


S = b60.SETUP60
S = sub(S, ("{'int4': ('raw', 4), 'layer16': ('layer', 16), 'all16': ('all', 16)}", "{'all16': ('all', 16)}"),
        ("SEED53_SHA | SEED54_SHA)", "SEED53_SHA | SEED54_SHA | SEED55_SHA)"),
        ("from ssa2_db.real_store import RealStore,", "from ssa2_db.xkv_code import XKVCode, shadowkv_outliers\nfrom ssa2_db.real_store import RealStore,"))
i, j = S.index("KREAD, NIAH = 128,"), S.index('RESULTS["arms"] = {a: f"store {m}, select')
S = S[:i] + f'''KREAD, NIAH = 128, {b58.NIAH!r}
# arm -> (store, selection, summary, blocks per query head, whole prompt through the store); exact-all is the dense HF model.
# Landmark arms read 256 chunks of 8 tokens per head: the same 2048 tokens as 128 blocks of 16.
ARMS53 = {{"ssa2": ("all16-s8", "ssa", "rot", KREAD, False), "xkv-sr": ("xkv16-mark", "ssa", "mark", 2 * KREAD, False),
          "xkv-sr-8x": ("xkv8-mark", "ssa", "mark", 2 * KREAD, False), "xkv-ours": ("xkv16-fill", "ssa", "rot", KREAD, False),
          "ssa2-landmark": ("all16-mark", "ssa", "mark", 2 * KREAD, False), "xkv-all": ("xkv16-fill", "all", "rot", K_, False),
          "all16-all": ("all16-fill", "all", "rot", K_, False)}}
NUM16 = KVD // 2                                              # fp16 numbers per token and group of 4 layers at 16x (= all16's bytes)
XKV_RANKS = {{"xkv16": {{"k": round(NUM16 / 2.5), "v": NUM16 - round(NUM16 / 2.5)}},        # keys : values = 1 : 1.5 (xKV)
             "xkv8": {{"k": round(2 * NUM16 / 2.5), "v": 2 * NUM16 - round(2 * NUM16 / 2.5)}}}}
OUT_FRAC = 0.003                                              # ShadowKV outlier chunks (0.2-0.3 %)
''' + S[j:]
S = sub(S, ("for a, (m, s, u, k, f) in ARMS53.items()}\n",
            'for a, (m, s, u, k, f) in ARMS53.items()}\nRESULTS["arms"] = {"exact-all": "the unpatched HF model with its own dense cache", **RESULTS["arms"]}\n'
            'RESULTS["xkv_ranks"] = XKV_RANKS\n'))
i, j = S.index("def arm_store("), S.index("def new_store(")
S = S[:i] + '''XKV = {}                                                      # name -> XKVCode, fitted on each prompt (fit_xkv)


def arm_store(name, cap):
    """exact | all16-s8 (packed code, 8-bit summaries) | all16-fill / xkv16-fill (an exact store filled through the code, 8-bit
    summaries) | all16-recon (fp16 summaries, the check of db58) | <code>-mark (an exact store filled through the code, ShadowKV
    landmarks: blocks of 8, mean post-RoPE key; outliers and exact-key landmarks are set by mark_prefix) | xkv16-code (a code
    store with xKV, landmarks: the bench). "-nocache", "-shift", "-slow" as in db59."""
    base, *opt = name.split("-")
    kind = opt[0] if opt else ""
    kw = dict(capacity=cap, device=DEVICE, dtype=STORE_DTYPE, rotary=real.model.rotary_emb, cache="nocache" not in opt,
              fast="slow" not in opt and kind not in ("mark", "code"))
    code = (lambda: XKV[base]) if base.startswith("xkv") else (lambda: PackedCode(CODES[base], B53["prefill_chunk"], DEVICE, STORE_DTYPE))
    if kind == "s8":
        return RealStore(NL, NKV, HD, HQ, "code", None, ("rot",), W_, S_, BLK_, K_, sum8=True,
                         code=PackedCode(CODES[base], cap, DEVICE, STORE_DTYPE, table="shift" not in opt), **kw)
    if kind == "code":
        return RealStore(NL, NKV, HD, HQ, "code", None, ("mark",), W_, S_, BLK_ // 2, K_, code=XKV[base], **kw)
    if kind in ("fill", "recon"):
        return RealStore(NL, NKV, HD, HQ, "exact", None, ("rot",), W_, S_, BLK_, K_, sum8=kind == "fill", recon=code(), **kw)
    if kind == "mark":
        st = RealStore(NL, NKV, HD, HQ, "exact", None, ("mark",), W_, S_, BLK_ // 2, K_, **kw)
        st.code_ = code()                                        # set as recon by mark_prefix, after the prefix
        return st
    assert base == "exact", name
    return RealStore(NL, NKV, HD, HQ, "exact", None, ("rot", "quest"), W_, S_, BLK_, K_, **kw)


def fit_xkv(rows):
    """The prompt's xKV bases (SVD of each group of 4 layers) from its prefix rows {k, v} [P, DK]."""
    for nm, r in XKV_RANKS.items():
        if nm not in XKV:
            XKV[nm] = XKVCode(NL, KVD, r, CAP_XKV, DEVICE, STORE_DTYPE, group=4)
        XKV[nm].fit(rows)


def mark_prefix(st, rows, chunk=2048):
    """xKV-SR / ShadowKV on an exact store: landmarks from the exact post-RoPE keys, then the far payload replaced by the code's
    reconstruction except the outlier chunks (kept exact and always read); later tokens go through the code (recon)."""
    st.recon = None
    for s in range(0, len(rows["k"]), chunk):
        st.ingest(rows["k"][s:s + chunk].to(DEVICE), rows["v"][s:s + chunk].to(DEVICE))
    n = st.committed
    nb = n // st.BLK
    force = torch.zeros(NL, NKV, st.cap // st.BLK, dtype=torch.bool, device=DEVICE)
    pos = torch.arange(nb * st.BLK, device=DEVICE)
    for l in range(NL):
        k = st._decode("k", l, pos)                              # the exact keys of the prefix (nothing replaced yet)
        force[l, :, :nb] = shadowkv_outliers(st._rope(k, pos), st.BLK, OUT_FRAC)
    tm = torch.zeros(n, NL, NKV, dtype=torch.bool, device=DEVICE)       # per token: kept exact in (layer, KV head)
    tm[:nb * st.BLK] = force[:, :, :nb].repeat_interleave(st.BLK, -1).permute(2, 0, 1)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        part = {t: rows[t][s:e].to(DEVICE) for t in "kv"}
        hat = st.code_.roundtrip(part)
        keep = tm[s:e].repeat_interleave(HD, -1).reshape(e - s, DK)      # columns: layer-major, then KV head, then dim
        for t, buf in (("k", st.xk), ("v", st.xv)):
            buf[s:e] = torch.where(keep, part[t].float(), hat[t]).to(buf.dtype)
    st.force, st.recon = force, st.code_
    st.hot = [None] * NL
    return int(force.sum())


''' + S[j:]
S = sub(S, ("from ssa2_db.real_store import RealStore,", "from ssa2_db.code_store import PackedCode\nfrom ssa2_db.real_store import RealStore,"))
S = sub(S, ("real.rstore = None\ndel st_, lt_, sn_, sn2\n", b59.FULL_CHECK + "del st_, lt_, sn_, sn2\n"),
        ('assert all(v < 1e-3 for a in CODES for v in CHK["code_paths"][a].values()), CHK\n',
         'assert all(v < 1e-3 for a in CODES for v in CHK["code_paths"][a].values()), CHK\n'
         'assert all(v["kl"] < 1e-2 for v in CHK["full_paths"].values() if isinstance(v, dict)), CHK\n'))
S = sub(S, ('CHK = RESULTS.setdefault("checks", {})\n', 'CHK = RESULTS.setdefault("checks", {})\nCAP_XKV = 40960 if not SMOKE else 8192\n'))
SETUP61 = S

XKV_CHECK = r'''
# xKV on the real model: at full rank a fill store reads back the exact rows (the answers of the exact store)
_ck = {t: [] for t in "kv"}


class _Grab:
    def ingest(self, k, v):
        _ck["k"].append(k.float())
        _ck["v"].append(v.float())


dense_prefill_ingest(teacher, CK[:, :P_ck], [_Grab()], B53["prefill_chunk"])
_rows = {t: torch.cat(v) for t, v in _ck.items()}
_full = XKVCode(NL, KVD, {"k": 4 * KVD, "v": 4 * KVD}, B53["check_len"] + 64, DEVICE, torch.float32, group=4)
_full.fit(_rows)
_lg = {}
for nm, rc in (("full", _full), ("exact", None)):
    cs = RealStore(NL, NKV, HD, HQ, "exact", None, ("rot",), W_, S_, BLK_, K_, capacity=B53["check_len"] + 64, device=DEVICE, dtype=STORE_DTYPE,
                   rotary=real.model.rotary_emb, recon=rc)
    dense_prefill_ingest(teacher, CK[:, :P_ck], [cs], B53["prefill_chunk"])
    cs.select, cs.summary, cs.K, real.rstore = "all", "rot", 32, cs
    _lg[nm] = store_run(real, CK[:, P_ck:], CHUNK, 1)[1]
    del cs
real.rstore = None
fit_xkv(_rows)
_err = {nm: float(sum(((XKV[nm].roundtrip({t: _rows[t][:512].to(DEVICE)})[t] - _rows[t][:512].to(DEVICE)) ** 2).sum() for t in "kv")
                  / sum((_rows[t][:512].to(DEVICE) ** 2).sum() for t in "kv")) for nm in XKV}
CHK["xkv"] = {"full_rank_vs_exact_kl": kl(_lg["exact"][None], _lg["full"][None]), "rel_err_on_prompt": _err,
              "bytes_per_token": {nm: XKV[nm].bytes_per_token for nm in XKV}}
save_results()
print("xKV checks:", CHK["xkv"], flush=True)
assert CHK["xkv"]["full_rank_vs_exact_kl"] < 1e-3, CHK["xkv"]
del _ck, _rows, _full, _lg
free_memory()
'''
SETUP61 = sub(SETUP61, ('assert CHK["prompts"] == len(USED)', XKV_CHECK.strip() + '\nassert CHK["prompts"] == len(USED)'))

BENCH61 = sub(b59.BENCH59, ("del book_rows\n", '''# xKV-SR on the bench: a code store with xKV (bases fitted on the bench text), landmarks, block cache; outliers are left out
XKV.clear()                                                   # a bench-sized xKV 16x; the run makes its own again
XKV["xkv16"] = XKVCode(NL, KVD, XKV_RANKS["xkv16"], max(B53["bench_lengths"]) + 64, DEVICE, STORE_DTYPE, group=4)
XKV["xkv16"].fit({t: torch.cat(getattr(book_rows, t)) for t in "kv"})
for L in B53["bench_lengths"]:
    rec = BENCH[str(L)].setdefault("xkv-sr", {"times_s": []})
    for _ in range(B53["repeats"]):
        lb = None
        try:
            free_memory()
            lb = arm_store("xkv16-code", L + B53["warmup"] + B53["steps"] + 8)
            for k_, v_ in zip(book_rows.k, book_rows.v):
                lb.ingest(k_.to(DEVICE), v_.to(DEVICE))
            lb.tile_to(L)
            free_memory()
            lb.select, lb.summary, lb.K, lb.hits = "ssa", "mark", 2 * KREAD, [0, 0]
            ts, pk = timed_steps(lb)
            rec["hit_rate"] = lb.hits[0] / max(lb.hits[1], 1)
            rec["times_s"] += ts
            rec["peak_bytes"] = max(pk or 0, rec.get("peak_bytes", 0))
            rec["store_bytes"] = lb.far_bytes("mark", L)
        except torch.OutOfMemoryError as e:
            rec["error"] = f"OOM: {str(e)[:160]}"
        real.rstore = lb = None
        free_memory()
    rec["median_s"] = float(np.median(rec["times_s"])) if rec["times_s"] and "error" not in rec else None
    print(f"[bench] L={L} xkv-sr:", f"{rec['median_s'] * 1e3:.1f} ms, peak {rec['peak_bytes'] / 2**30:.2f} GiB" if rec["median_s"] else rec.get("error"), flush=True)
    save_results()
XKV.clear()
del book_rows
'''))

RUN61 = r'''
# ---- RULER: per prompt the dense HF answer (its rows kept on the CPU), the prompt's xKV bases, then every store in turn
T_MAIN = globals().get("T_LIMIT_S", 9.0 * 3600)
REC = RESULTS.setdefault("samples", [])
RESULTS["time_limit_hit"] = False
DENSE_CHUNK = 512 if not SMOKE else 128


def dense_answer(ids, P, n, chunk):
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


def one_prompt(rec, t, s_, ids, P):
    cap, box = int(ids.shape[1]) + TOKENS_TO_GENERATE[t] + 2 * CHUNK, {}

    def dense():
        t1 = time.time()
        toks, box["rows"] = dense_answer(ids, P, TOKENS_TO_GENERATE[t], DENSE_CHUNK)
        return scored(toks, t, s_, t1)

    guarded(rec, "exact-all", dense)
    rows = {"k": torch.cat(box["rows"].k), "v": torch.cat(box["rows"].v)}
    t1 = time.time()
    fit_xkv(rows)
    rec["xkv_fit_sec"] = time.time() - t1
    for name in dict.fromkeys(v[0] for v in ARMS53.values()):
        st = snap = None
        try:
            st = arm_store(name, cap)
            if name.endswith("-mark"):
                rec.setdefault("outliers", {})[name] = mark_prefix(st, rows)
            else:
                for s in range(0, P, 2048):
                    st.ingest(rows["k"][s:s + 2048].to(DEVICE), rows["v"][s:s + 2048].to(DEVICE))
            snap = st.snapshot()
        except Exception as e:
            traceback.print_exc()
            rec.setdefault("store_errors", {})[name] = f"{type(e).__name__}: {str(e)[:200]}"
        for arm in [a for a, v in ARMS53.items() if v[0] == name]:
            if snap is not None:
                def run_arm(st=st, snap=snap, arm=arm):
                    t2 = time.time()
                    st.restore(snap)
                    real.rstore = configure(st, arm)
                    toks, _ = store_run(real, ids[:, P:], CHUNK, TOKENS_TO_GENERATE[t], tok.eos_token_id)
                    return scored(toks, t, s_, t2, hits=list(st.hits))
                guarded(rec, arm, run_arm)
        del st, snap
        free_memory()
    del rows, box


for L_, t, s_ in USED:
    if time.time() - T0_FIT > T_MAIN:
        RESULTS["time_limit_hit"] = True
        break
    rec = {"L": L_, "task": t, "index": s_["index"], "refs": s_["outputs"], "sha256_input": sha_of(s_)}
    REC.append(rec)
    ids = tok(prompt_of(s_), return_tensors="pt").input_ids.to(DEVICE)
    P = ids.shape[1] - TAIL
    rec["n_tokens"], rec["prefix_tokens"] = int(ids.shape[1]), int(P)
    one_prompt(rec, t, s_, ids, P)
    save_results()
    print(f"{t} #{s_['index']}: " + " | ".join(f"{a} {rec[a]['score']:.2f}" if "score" in rec.get(a, {}) else f"{a} {rec.get(a, {}).get('error', 'none')[:40]}"
                                              for a in ["exact-all", *ARMS53]) + f" ({time.time() - T0_FIT:.0f}s)", flush=True)
free_memory()
RESULTS["total_sec"] = time.time() - T0_FIT
save_results()
'''.strip()

ANALYSIS61 = sub(b54._A, ("MIN_PAIRS, GAIN, TIME_RATIO, LAT_LOSS = 40, 0.10, 1.10, 0.10", f"MIN_PAIRS, MARGIN = {MIN_PAIRS}, 0.05")) + r'''
ALL_, ALL_ARMS = RESULTS["samples"], ["exact-all", *ARMS53]
rows = ALL_
PAIRS = [("ssa2", "xkv-sr"), ("ssa2", "xkv-ours"), ("xkv-ours", "xkv-sr"), ("ssa2", "xkv-sr-8x"), ("ssa2", "ssa2-landmark"),
         ("exact-all", "ssa2"), ("exact-all", "xkv-sr"), ("exact-all", "xkv-all"), ("exact-all", "all16-all"), ("ssa2", "all16-all")]
HYP = [("ssa2", "xkv-ours"), ("xkv-ours", "xkv-sr")]                               # tested, Holm over the two
ES = torch.finfo(STORE_DTYPE).bits // 8
XB = lambda nm: sum(XKV_RANKS[nm].values()) * -(-NL // 4) * ES     # xKV code bytes per token
CODE16 = sum(float(CODES["all16"].sides[t][4].sum()) for t in "kv") / 8
MEM = {"ssa2": CODE16 + 2 * DK / BLK_ + 2 * NL * NKV * ES / BLK_,
       "xkv-sr": XB("xkv16") + DK * ES / (BLK_ // 2) + OUT_FRAC * 2 * DK * ES,
       "xkv-sr-8x": XB("xkv8") + DK * ES / (BLK_ // 2) + OUT_FRAC * 2 * DK * ES,
       "xkv-ours": XB("xkv16") + 2 * DK / BLK_ + 2 * NL * NKV * ES / BLK_,
       "ssa2-landmark": CODE16 + DK * ES / (BLK_ // 2) + OUT_FRAC * 2 * DK * ES}
AN = {"mean_score": {a: mean_(a, rows) for a in ALL_ARMS},
      "per_task": {t: {a: mean_(a, [r for r in rows if r["task"] == t]) for a in ALL_ARMS} for t in NIAH},
      "pairs": {f"{a} - {b}": cmp_(a, b) for a, b in PAIRS},
      "sec_per_arm": {a: float(np.mean([r[a]["sec"] for r in rows if "sec" in r.get(a, {})] or [np.nan])) for a in ALL_ARMS},
      "bytes_per_token": MEM, "basis_bytes_per_prompt": {nm: XKV[nm].basis_bytes() for nm in XKV} if XKV else None,
      "xkv_fit_sec": float(np.mean([r["xkv_fit_sec"] for r in rows if "xkv_fit_sec" in r] or [np.nan]))}
p_ = {}
for a, b in HYP:
    d_ = [r[a]["score"] - r[b]["score"] for r in rows if "score" in r.get(a, {}) and "score" in r.get(b, {})]
    p_[f"{a} - {b}"] = perm_test(d_)[1] if len(d_) > 1 else 1.0
AN["tests"] = {"p": p_, "holm_rejects": holm(p_)}
p1 = AN["pairs"]["ssa2 - xkv-sr"]
complete = p1["n"] >= MIN_PAIRS
lo = p1.get("ci95", [None, None])[0]
AN["gates"] = {"complete": complete, "lower_ci": lo}
AN["verdict"] = verdict = ("not applicable (incomplete data) -> author decides" if not complete else
                           "SSA2 better than xKV-SR" if lo > 0 else "SSA2 not worse than xKV-SR within 0.05" if lo > -MARGIN else "xKV-SR better")
RESULTS["analysis"] = AN
save_results()
print("NIAH mean score:", {a: (round(v, 3) if v is not None else None) for a, v in AN["mean_score"].items()})
for name, q_ in AN["pairs"].items():
    if "mean" in q_:
        print(f"  {name}: {q_['mean']:+.3f} CI [{q_['ci95'][0]:+.3f}, {q_['ci95'][1]:+.3f}] n={q_['n']}")
print("bytes per token:", {a: round(v) for a, v in MEM.items()}, "| tests:", AN["tests"])
print("VERDICT (this model):", verdict)
'''.rstrip()

VERIFY61 = sub(b53.SMOKE_VERIFY, ("    for arm in ARMS53:", '    for arm in ["exact-all", *ARMS53]:'), ('for a in ("ssa2-flat", "ssa2-rot"):', f"for a in {list(b59.BSTORE) + ['xkv-sr']!r}:"),
               ("bad = []\n", '''bad = []
if any(v["kl"] > 1e-6 or v["tokens_equal"] != B53["gen_check"] for v in CHK["full_paths"].values() if isinstance(v, dict)):
    bad.append(f"full paths {CHK['full_paths']}")
if not CHK["xkv"]["full_rank_vs_exact_kl"] < 1e-6:
    bad.append(f"xkv {CHK['xkv']}")
if any(r.get("store_errors") for r in RESULTS["samples"]):
    bad.append("store errors")
'''))
KERNEL = [("setup", SETUP61), ("bench", BENCH61), ("run", RUN61), ("analysis", ANALYSIS61)]
AUDITS = b59.AUDITS + [("audit_xkv.py", [])]


def audit_cell():
    b59.AUDITS[:] = AUDITS
    return b59.audit_cell()


def main():
    smoke = "--smoke" in sys.argv
    model = sys.argv[sys.argv.index("--model") + 1]
    owner = sys.argv[sys.argv.index("--owner") + 1] if "--owner" in sys.argv else b53.OWNER
    lengths, blocks = ([4096], 2) if smoke else ([LENGTH], PER_TASK)
    setup = inp.embed_essays(c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA})
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {b58.NIAH!r}\n", setup, count=1, flags=re.S)
    assert n == 1
    setup = sub(setup, ('"--random_seed", "42"', f'"--random_seed", "{SEED}"'), ('MODEL = "Qwen/Qwen2.5-1.5B"', f'MODEL = "{MODELS[model]}"'))
    tag = {"1.5b": "a", "3b": "b"}[model]
    cells = [cell("t61-title", "markdown", f"# SSA2 db61{tag} — SSA2 против xKV-SR при равных байтах кода: {MODELS[model]}, RULER 32K" + (" — SMOKE на CPU" if smoke else "")),
             cell("t61-pin", "code", PIN), cell("t61-boot", "code", BOOT), cell("t61-pre", "code", preamble(f"db61{tag}-xkv", "db61_results.json") + "\n" + LONG_TEXT),
             cell("t61-ref", "code", reference_cell() + ("" if smoke else "\n" + c45.GPU_CHECK)), cell("t61-ruler", "code", setup)]
    if smoke:
        cells += [cell("t61-same", "code", inp.same_prompts([LENGTH], PER_TASK, SEED)), cell("t61-smoke-model", "code", c45.SMOKE_MODEL)]
    t_limit = float(sys.argv[sys.argv.index("--t-limit") + 1]) if "--t-limit" in sys.argv else 9.0      # hours: the last prompt starts before
    kernel = [(n_, (f"T_LIMIT_S = {t_limit} * 3600                               # set by compose_db61 --t-limit (quota of the account)\n" + s_)
               if n_ == "run" and not smoke else s_) for n_, s_ in KERNEL]
    cells += [cell(f"t61-{n_}", "code", s) for n_, s in kernel]
    if smoke:
        cells += [cell("t61-smoke-verify", "code", VERIFY61), cell("t61-audits", "code", audit_cell())]
    name = f"db61{tag}smoke" if smoke else f"db61{tag}"
    slug = f"ssa2-db-61{tag}-xkv-" + {"a": "qwen15b", "b": "qwen3b"}[tag]
    write_kernel(name, cells, owner, slug + ("-smoke-v1" if smoke else "-v1"), [], kernel_sources=[c52.ESSAYS_KERNEL] if smoke else [], enable_gpu=not smoke)
    if not smoke:
        f = HERE / name / "kernel-metadata.json"
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
