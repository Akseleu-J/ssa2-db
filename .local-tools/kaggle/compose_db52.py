"""Compose the db52 kernel: roadmap stage E4 (research/PREREG_DB52.md) - sublinear (tree) SSA selection over the
summaries of the real SSA2 store.

The same fitted latent maps as db50 / db50b / db51 (only the trained 8x is trained here), then
  bench    cost gate: a dense 32K PG-19 prefill ingested into the latent store, tiled to 32K / 128K / 512K / 1M;
           per length the decode-step time and the summaries scored per selection, flat vs tree (rec; lat secondary)
  RULER    quality gate: seed 47, 4 NIAH tasks x 12, 32K and 128K. Per prompt a dense prefill (HF, SDPA) of all but
           the last 256 tokens is ingested into a latent 8x store and an exact store; then every arm runs the tail
           (the question) and the greedy answer through its store from the same snapshot (paired):
           ssa2-flat / ssa2-tree (primary, rec), raw-flat / raw-tree, lat-flat / lat-tree, exact-all (ceiling)
Gates (roadmap E4): G1 flat - tree <= 0.05 at 32K and at 128K (>= 40 pairs each); G2 summaries scored per selection
at 1M <= 4x those at 32K, and the tree decode step at 1M not slower than flat.

Usage: python compose_db52.py [--owner X] [--smoke]
"""
import hashlib
import json
import re

import compose_db42 as c42
import compose_db45 as c45
import compose_db50 as c50
from kernel_common import BOOT, HERE, LONG_TEXT, PIN, cell, compose_args, preamble, write_kernel

SLUG = "ssa2-db-52-tree-select-v1"
PREAMBLE = preamble("db52-tree-select", "db52_results.json")
FILES = ("latent_store.py", "latent_train.py", "real_store.py")
DB50B = c50.LOGS / "db50b-20261216T170253Z" / "db50b_results.json"
SEED = 47


def reference_cell():
    base = c50.reference_cell().rsplit("\nREPO_SHA", 1)[0]                 # SEED43_SHA, SEED44_SHA
    db50 = json.loads((c50.LOGS / "db50-20261215T122225Z" / "db50_results.json").read_text(encoding="utf-8"))
    seed45 = sorted({s["sha256_input"] for s in db50["samples"]})
    r50b = json.loads(DB50B.read_text(encoding="utf-8"))
    seed46 = sorted({s["sha256_input"] for s in r50b["samples"]} | {p["sha256_input"] for p in r50b["diag"]["per_prompt"]})
    assert len(seed45) == 48 and len(seed46) == 56, (len(seed45), len(seed46))
    files = {f: hashlib.sha256((c50.SRC / f).read_bytes()).hexdigest() for f in FILES}
    return base + f"\nSEED45_SHA = set({seed45!r})\nSEED46_SHA = set({seed46!r})\nREPO_SHA = {files!r}"


# the db50 fit cell, training only the 8x maps (db51 trained the same 8x; 16x is not used in E4)
FIT_PART = c50.MODELS.split("\nARMS = {")[0]
_TRAIN_LOOP = 'TRAINED, RESULTS["training"] = {}, {}\nfor tag, w in (("16x", W16), ("8x", W8)):'
assert FIT_PART.count(_TRAIN_LOOP) == 1
FIT_PART = FIT_PART.replace(_TRAIN_LOOP, 'TRAINED, RESULTS["training"] = {}, {}\nfor tag, w in (("8x", W8),):')
_LE = 'for t in ("16x", "8x"))'
assert FIT_PART.count(_LE) == 1
FIT_PART = FIT_PART.replace(_LE, 'for t in ("8x",))')
assert "TRAINED[tag] = m_.to_basis(DEVICE)" in FIT_PART and "ARMS" not in FIT_PART

SETUP = r'''
from ssa2_db.real_store import RealStore, convert_qwen_to_real_store, dense_prefill_ingest, store_forward, store_run

# fit checks (computed in the fit cell, PREREG_DB52 section 6)
assert CHK["fit_books_distinct"] and CHK["train_val_overlap"] == 0, CHK
assert CHK["loss_oracle_rel"] < (2e-2 if RESULTS["dtype"] == "torch.float16" else 1e-3), CHK
assert CHK["loss_fullrank"] < 1e-4, CHK
assert CHK["val_trained_le_pca"], CHK
del MET
gc.collect()

B52 = (dict(bench_lengths=(32768, 131072, 524288, 1048576), base_len=32768, warmup=3, steps=16, tail=256,
            prefill_chunk=2048, check_len=4096, gen_check=8, fanout=16, beam=32, slice_tokens=65536) if not SMOKE else
       dict(bench_lengths=(1024, 4096), base_len=1024, warmup=1, steps=3, tail=256,
            prefill_chunk=512, check_len=1024, gen_check=4, fanout=16, beam=4, slice_tokens=256))
RESULTS["config"] = B52
CUDA = torch.cuda.is_available()
STORE_DTYPE = torch.float16 if CUDA else torch.float32
B8 = TRAINED["8x"]
TAIL = B52["tail"]
ARMS52 = {"ssa2-flat": ("latent", "ssa", "rec"), "ssa2-tree": ("latent", "tree", "rec"),
          "raw-flat": ("exact", "ssa", "raw"), "raw-tree": ("exact", "tree", "raw"),
          "lat-flat": ("latent", "ssa", "lat"), "lat-tree": ("latent", "tree", "lat"),
          "exact-all": ("exact", "all", "raw")}
PRIMARY = ["ssa2-flat", "ssa2-tree"]
RESULTS["arms"] = {a: f"store {m}, select {s}, summary {u}" + (f", latent 8x width {B8.width}" if m == "latent" else "")
                   + (f", tree fanout {B52['fanout']} beam {B52['beam']}" if s == "tree" else "")
                   for a, (m, s, u) in ARMS52.items()}
memo_ = {id(p_): p_ for p_ in teacher.parameters()}
real = convert_qwen_to_real_store(copy.deepcopy(teacher, memo_)).eval()      # shares the teacher's parameters


def new_store(mode, cap):
    kw = dict(capacity=cap, device=DEVICE, dtype=STORE_DTYPE, rotary=real.model.rotary_emb, slice_tokens=B52["slice_tokens"],
              tree=True, fanout=B52["fanout"], beam=B52["beam"])
    if mode == "latent":
        return RealStore(NL, NKV, HD, HQ, "latent", B8, ("rec", "lat"), W_, S_, BLK_, K_, **kw)
    return RealStore(NL, NKV, HD, HQ, "exact", None, ("raw",), W_, S_, BLK_, K_, **kw)


def configure(st, arm):
    mode, sel, summ = ARMS52[arm]
    assert st.mode == mode, (st.mode, arm)
    st.select, st.summary = sel, summ
    st.track_recall = sel == "tree"
    st.recall, st.scored = [0, 0], [0, 0]
    return st


def kl(a, b):
    la, lb = F.log_softmax(a.float(), -1), F.log_softmax(b.float(), -1)
    return float((la.exp() * (la - lb)).sum(-1).mean())


def sha_of(row):
    return hashlib.sha256(prompt_of(row).encode("utf-8")).hexdigest()


def free_memory():
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()


# ---- C1: dense prefill + ingest, tail through the exact store with full attention == HF dense (PREREG_DB52 s. 6)
T0_CHK = time.time()
CK = FIT_IDS[FIT["n_train"]][: B52["check_len"]][None].to(DEVICE)
P_ck = CK.shape[1] - TAIL
with torch.no_grad():
    hf_last = teacher(input_ids=CK, use_cache=False, logits_to_keep=1).logits[0, -1]
    hf_toks = teacher.generate(CK, max_new_tokens=B52["gen_check"], do_sample=False, min_new_tokens=B52["gen_check"],
                               pad_token_id=tok.eos_token_id)[0, CK.shape[1]:].tolist()
st_ = new_store("exact", B52["check_len"] + B52["gen_check"] + 64)
dense_prefill_ingest(teacher, CK[:, :P_ck], [st_], B52["prefill_chunk"])
configure(st_, "exact-all")
real.rstore = st_
tr_, lr_ = store_run(real, CK[:, P_ck:], CHUNK, B52["gen_check"])
real.rstore = None
CHK["ingest_tail_vs_hf"] = {"kl": kl(hf_last[None], lr_[None]), "tokens_equal": int(sum(int(a == b) for a, b in zip(hf_toks, tr_))),
                            "tokens": len(hf_toks),
                            "exact_buffer_ok": bool(((st_.npos < S_) | (st_.npos > st_.committed - W_)).all())}
# C2: tree selection runs on the device and scores exactly tree_count summaries
lt_ = new_store("latent", B52["check_len"] + 64)
dense_prefill_ingest(teacher, CK, [lt_], B52["prefill_chunk"])
configure(lt_, "ssa2-tree")
NB_ = lt_.committed // BLK_
_q = torch.randn(NKV, HQ // NKV, 1, HD, device=DEVICE)
lt_.scored = [0, 0]
_ = lt_._select(NL - 1, _q, NB_, torch.tensor([[lt_.committed]], device=DEVICE))
CHK["tree_count_matches"] = {"scored": lt_.scored[0], "formula": lt_.tree_count(NB_), "NB": NB_}
del st_, lt_
free_memory()
CHK["real_forward_is_store"] = all(l.self_attn.forward.__func__.__qualname__ == "convert_qwen_to_real_store.<locals>.forward"
                                   for l in real.model.layers)
CHK["files_match_repo"] = {f: RESULTS["ssa2_db_files_sha256"].get(f) == h for f, h in REPO_SHA.items()}
# prompts: fresh seed, distinct, none seen in seeds 43-46
USED = [(L_, t, s_) for L_ in LENGTHS for t in TASKS for s_ in SAMPLES[(L_, t)]]
_sh = [sha_of(s_) for _, _, s_ in USED]
CHK["prompts"] = len(set(_sh))
CHK["prompts_overlap_seeds_43_46"] = len(set(_sh) & (SEED43_SHA | SEED44_SHA | SEED45_SHA | SEED46_SHA))
RESULTS["check_sec"] = time.time() - T0_CHK
print("checks:", CHK, flush=True)
save_results()
assert CHK["ingest_tail_vs_hf"]["kl"] < 1e-3 and CHK["ingest_tail_vs_hf"]["exact_buffer_ok"], CHK
assert CHK["tree_count_matches"]["scored"] == CHK["tree_count_matches"]["formula"], CHK
assert CHK["real_forward_is_store"], CHK
if not SMOKE:
    assert all(CHK["files_match_repo"].values()), CHK
    assert CHK["prompts"] == 96 and CHK["prompts_overlap_seeds_43_46"] == 0, CHK
'''.strip()

BENCH = r'''
# ---- G2 cost bench (PREREG_DB52 section 5): dense 32K PG-19 prefill -> latent store, tiled to each length
BENCH = RESULTS.setdefault("bench", {})
T0_BENCH = time.time()
MARGIN = B52["warmup"] + B52["steps"] + 8
LMAX = max(B52["bench_lengths"])
TOK0 = int(tok(" the")["input_ids"][-1])


def timed_steps(st):
    real.rstore = st
    nxt, times, expect = TOK0, [], []
    if CUDA:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    for i in range(B52["warmup"] + B52["steps"]):
        if i == B52["warmup"]:
            st.scored = [0, 0]
        if i >= B52["warmup"]:
            nb_ = st.committed // BLK_
            expect.append(st.tree_count(nb_) if st.select == "tree" else nb_)
        t1 = time.perf_counter()
        lg = store_forward(real, torch.tensor([[nxt]], device=DEVICE))
        if CUDA:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t1
        nxt = int(lg.argmax())
        if not bool(torch.isfinite(lg).all()):
            raise RuntimeError("non-finite logits")
        if i >= B52["warmup"]:
            times.append(dt)
    real.rstore = None
    return {"median_s": float(np.median(times)), "min_s": float(min(times)), "times_s": times,
            "scored_per_selection": st.scored[0] / max(st.scored[1], 1), "count_formula": float(np.mean(expect)),
            "peak_bytes": torch.cuda.max_memory_allocated() if CUDA else None}


BASE_IDS, BASE_SRC = long_text_blocks(tok, B52["base_len"], 1)
BASE_IDS = BASE_IDS[:1, : B52["base_len"]].to(DEVICE)
RESULTS["bench_base"] = {"source": BASE_SRC, "tokens": int(BASE_IDS.shape[1])}
lb = new_store("latent", LMAX + MARGIN)
t1 = time.time()
dense_prefill_ingest(teacher, BASE_IDS, [lb], B52["prefill_chunk"])
RESULTS["bench_base"]["prefill_ingest_s"] = time.time() - t1
lb_snap = lb.snapshot()
for L in B52["bench_lengths"]:
    rec = BENCH.setdefault(str(L), {})
    for arm in ("ssa2-flat", "ssa2-tree", "lat-flat", "lat-tree"):
        try:
            free_memory()
            lb.restore(lb_snap)
            lb.tile_to(L)
            configure(lb, arm)
            rec[arm] = timed_steps(lb)
        except torch.OutOfMemoryError:
            real.rstore = None
            rec[arm] = {"error": "OOM"}
        print(f"[bench] L={L} {arm}: " + (f"{rec[arm]['median_s'] * 1e3:.1f} ms/step, scored/selection "
                                          f"{rec[arm]['scored_per_selection']:.0f}" if "median_s" in rec[arm]
                                          else rec[arm]["error"]) + f" ({time.time() - T0_FIT:.0f}s)", flush=True)
        save_results()
del lb, lb_snap
free_memory()
RESULTS["bench_sec"] = time.time() - T0_BENCH
save_results()
'''.strip()

RUN = r'''
# ---- G1 quality: RULER, paired arms from one dense-prefix snapshot per prompt (PREREG_DB52 section 4)
T_LIMIT = globals().get("T_LIMIT_S", 10.8 * 3600)            # no new prompt after this, measured from T0_FIT
REC = RESULTS.setdefault("samples", [])
RESULTS["time_limit_hit"] = False
GEN_MAX = max(TOKENS_TO_GENERATE.values())
CAP = max(LENGTHS) + GEN_MAX + 2 * CHUNK
lat_st, ex_st = new_store("latent", CAP), new_store("exact", CAP)
for L_, t, s_ in USED:
    if time.time() - T0_FIT > T_LIMIT:
        RESULTS["time_limit_hit"] = True
        break
    rec = {"L": L_, "task": t, "index": s_["index"], "refs": s_["outputs"], "sha256_input": sha_of(s_)}
    REC.append(rec)
    ids = tok(prompt_of(s_), return_tensors="pt").input_ids.to(DEVICE)
    P = ids.shape[1] - TAIL
    rec["n_tokens"], rec["prefix_tokens"] = int(ids.shape[1]), int(P)
    try:
        t1 = time.time()
        lat_st.reset()
        ex_st.reset()
        dense_prefill_ingest(teacher, ids[:, :P], [lat_st, ex_st], B52["prefill_chunk"])
        free_memory()
        snaps = {"latent": lat_st.snapshot(), "exact": ex_st.snapshot()}
        rec["prefill_sec"] = time.time() - t1
    except torch.OutOfMemoryError:
        free_memory()
        rec["error"] = "OOM in the dense prefill"
        save_results()
        continue
    for arm, (mode, sel, summ) in ARMS52.items():
        st = lat_st if mode == "latent" else ex_st
        t1 = time.time()
        try:
            st.restore(snaps[mode])
            configure(st, arm)
            real.rstore = st
            toks, _ = store_run(real, ids[:, P:], CHUNK, TOKENS_TO_GENERATE[t], tok.eos_token_id)
            pred = postprocess_pred(tok.decode(toks, skip_special_tokens=True))[:300]
            rec[arm] = {"score": METRIC[t]([pred], [s_["outputs"]]) / 100.0, "pred": pred, "sec": time.time() - t1,
                        "recall": (st.recall[0] / st.recall[1]) if sel == "tree" and st.recall[1] else None}
        except torch.OutOfMemoryError:
            free_memory()
            rec[arm] = {"error": "OOM"}
        except Exception as e:
            traceback.print_exc()
            rec[arm] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        finally:
            real.rstore = None
    del snaps
    save_results()
    print(f"L={L_} {t} #{s_['index']}: " + " | ".join(f"{a} {rec[a].get('score', float('nan')):.2f}" for a in ARMS52)
          + f" (prefill {rec['prefill_sec']:.0f}s, {time.time() - T0_FIT:.0f}s)", flush=True)
del lat_st, ex_st
free_memory()
print(f"total {time.time() - T0_FIT:.0f}s ->", OUT_JSON)
'''.strip()

ANALYSIS = c45._STATS + r'''
MIN_PAIRS, TOL, FLOOR = 40, 0.05, 0.2
AN = {"quality": {}, "secondary": {}, "mean_score": {}, "per_task": {}, "sec_per_arm": {}, "recall": {}, "cost": {}}


def cmp_(a, b, L):
    rr = [r for r in RESULTS["samples"] if r["L"] == L and "score" in r.get(a, {}) and "score" in r.get(b, {})]
    if len(rr) < 2:
        return {"n": len(rr)}
    d = np.array([r[a]["score"] - r[b]["score"] for r in rr])
    return {"mean": float(d.mean()), "ci95": boot_ci(d, [r["task"] for r in rr]), "n": len(rr),
            "up": int((d > 0).sum()), "down": int((d < 0).sum()), "same": int((d == 0).sum())}


for L in LENGTHS:
    sl = str(L)
    rows = [r for r in RESULTS["samples"] if r["L"] == L]
    AN["mean_score"][sl] = {a: (float(np.mean([r[a]["score"] for r in rows if "score" in r.get(a, {})]))
                                if any("score" in r.get(a, {}) for r in rows) else None) for a in ARMS52}
    AN["quality"][sl] = cmp_("ssa2-flat", "ssa2-tree", L)
    AN["secondary"][sl] = {"raw-flat - raw-tree": cmp_("raw-flat", "raw-tree", L), "lat-flat - lat-tree": cmp_("lat-flat", "lat-tree", L),
                           "exact-all - ssa2-flat": cmp_("exact-all", "ssa2-flat", L), "raw-flat - ssa2-flat": cmp_("raw-flat", "ssa2-flat", L)}
    AN["per_task"][sl] = {t: {a: float(np.mean([r[a]["score"] for r in rows if r["task"] == t and "score" in r.get(a, {})] or [np.nan]))
                              for a in ARMS52} for t in TASKS}
    AN["sec_per_arm"][sl] = {a: float(np.mean([r[a]["sec"] for r in rows if "sec" in r.get(a, {})] or [np.nan])) for a in ARMS52}
    AN["sec_per_arm"][sl]["dense_prefill"] = float(np.mean([r["prefill_sec"] for r in rows if "prefill_sec" in r] or [np.nan]))
    AN["recall"][sl] = {a: float(np.mean([r[a]["recall"] for r in rows if r.get(a, {}).get("recall") is not None] or [np.nan]))
                        for a in ("ssa2-tree", "raw-tree", "lat-tree")}
Ls = [str(L) for L in LENGTHS]
complete = {L: AN["quality"][L].get("n", 0) >= MIN_PAIRS for L in Ls}
g1 = {L: (AN["quality"][L]["mean"] <= TOL) if complete[L] else None for L in Ls}
ceiling_top = AN["mean_score"][Ls[-1]].get("exact-all")
floor_hit = ceiling_top is not None and ceiling_top < FLOOR
# G2 from the bench (rec arms)
bl = [str(L) for L in B52["bench_lengths"]]
bt0, bt1 = RESULTS["bench"][bl[0]].get("ssa2-tree", {}), RESULTS["bench"][bl[-1]].get("ssa2-tree", {})
bf1 = RESULTS["bench"][bl[-1]].get("ssa2-flat", {})
cnt_ratio = (bt1["scored_per_selection"] / bt0["scored_per_selection"]) if ("median_s" in bt0 and "median_s" in bt1) else None
g2a = cnt_ratio is not None and cnt_ratio <= 4.0
g2b = ("median_s" in bt1 and "median_s" in bf1) and bt1["median_s"] <= bf1["median_s"]
AN["cost"] = {"count_ratio_max_vs_min_length": cnt_ratio, "length_ratio": int(bl[-1]) / int(bl[0]),
              "per_length": {L: {a: ({"ms": v["median_s"] * 1e3, "scored": v["scored_per_selection"], "formula": v.get("count_formula")}
                                     if "median_s" in v else v) for a, v in RESULTS["bench"][L].items()} for L in bl},
              "G2a_count": g2a, "G2b_time": bool(g2b)}
AN["gates"] = {"G1_per_length": g1, "complete_pairs": complete, "dense_ceiling_at_max_length": ceiling_top,
               "floor_hit": floor_hit, "G2a_count": g2a, "G2b_time": bool(g2b)}
if not all(complete.values()):
    verdict = "not applicable (incomplete data) -> author decides"
elif floor_hit:
    verdict = "not applicable at the longest length (dense ceiling below 0.2) -> author decides"
elif all(g1.values()) and g2a and g2b:
    verdict = "E4 passes: tree within 0.05 of flat at every length and selection cost sublinear -> E5"
else:
    verdict = "E4 fails -> flat selection + amendment (roadmap E4 row)"
AN["verdict"] = verdict
RESULTS["analysis"] = AN
save_results()
for L in Ls:
    print(f"L={L}: mean score", {a: (round(v, 3) if v is not None else None) for a, v in AN["mean_score"][L].items()})
    q_ = AN["quality"][L]
    if "mean" in q_:
        print(f"  flat - tree: {q_['mean']:+.3f} CI [{q_['ci95'][0]:+.3f}, {q_['ci95'][1]:+.3f}] n={q_['n']} up/down/same {q_['up']}/{q_['down']}/{q_['same']}")
    print("  recall of the flat top-32:", {a: round(v, 3) for a, v in AN["recall"][L].items()})
print("cost:", {L: {a: (round(v["ms"], 1), round(v["scored"])) if "ms" in v else v for a, v in AN["cost"]["per_length"][L].items()} for L in bl})
print("gates:", AN["gates"])
print("VERDICT:", verdict)
'''.rstrip()

SMOKE_VERIFY = r'''
bad = []
S_ = RESULTS["samples"]
if len(S_) != len(LENGTHS) * len(TASKS) * N_PER_TASK:
    bad.append(f"samples {len(S_)}")
for s_ in S_:
    for arm in ARMS52:
        sc = s_.get(arm, {}).get("score")
        if sc is None or not 0.0 <= sc <= 1.0:
            bad.append(f"score {s_['L']} {s_['task']} {arm}: {s_.get(arm)}")
        tree_used = s_["prefix_tokens"] > B52["fanout"] * B52["beam"] * BLK_          # else the tree is the flat path
        if ARMS52[arm][1] == "tree" and tree_used and not (s_.get(arm, {}).get("recall") or 0) > 0:
            bad.append(f"recall {s_['L']} {s_['task']} {arm}: {s_.get(arm)}")
if not any(s_["prefix_tokens"] > B52["fanout"] * B52["beam"] * BLK_ for s_ in S_):
    bad.append("no prompt long enough to use the tree")
for L in [str(x) for x in B52["bench_lengths"]]:
    for a in ("ssa2-flat", "ssa2-tree", "lat-flat", "lat-tree"):
        r = RESULTS["bench"].get(L, {}).get(a, {})
        if not (r.get("median_s") is not None and len(r.get("times_s", [])) == B52["steps"]):
            bad.append(f"bench {L} {a}: {r}")
        elif ARMS52[a][1] == "tree" and abs(r["scored_per_selection"] - r["count_formula"]) > 0.02 * r["count_formula"]:
            bad.append(f"bench count {L} {a}: {r['scored_per_selection']} vs {r['count_formula']}")
tr = RESULTS["training"].get("8x", {})
if not tr.get("curve") or tr.get("val_best") is None:
    bad.append("training 8x")
if not RESULTS["analysis"]["verdict"].startswith("not applicable (incomplete"):
    bad.append("a rule fired on the smoke data")
c_ = RESULTS["checks"]["ingest_tail_vs_hf"]
if not (c_["kl"] < 1e-6 and c_["tokens_equal"] == c_["tokens"]):
    bad.append(f"ingest check {c_}")
print("SMOKE:", "OK" if not bad else bad, "| checks:", RESULTS["checks"])
RESULTS["smoke_verdict"] = "OK" if not bad else bad
save_results()
assert not bad, bad
'''.strip()

OUTRO = r"""## Как читать

Ворота Э4 — `research/PREREG_DB52.md` (раздел 7). G1: ssa2-flat − ssa2-tree ≤ 0.05 на 32K и на 128K (≥ 40 пар на длину).
G2: сводок на выбор при 1M не больше 4× от 32K (длина ×32), и шаг дерева на 1M не медленнее плоского.
`RESULTS["analysis"]["recall"]`: доля блоков плоского выбора, которые нашло дерево."""


# The RULER haystack (Paul Graham essays) is downloaded at run time from paulgraham.com / GitHub; on 17.12 part of the
# downloads failed (HTTP 500) and gave a different file (db52 smoke v1 log). db42-db50b all used sha256 8d31e1b6....
# Embedding it does not fit Kaggle's 1 MB source limit; instead the output of the db50b kernel (same account, private)
# is attached as a kernel source: its RULER folder holds that exact file. It is copied in and its hash asserted.
ESSAYS_SHA = "8d31e1b660e0f2180bcca6d238e18f77921df9d158611582b860da1762b6d3dd"
ESSAYS_KERNEL = "account-3/ssa2-db-50b-latent-routing-v1"
ESSAYS_LOCAL = c50.LOGS / "db50b-20261216T170253Z" / "RULER" / "scripts" / "data" / "synthetic" / "json" / "PaulGrahamEssays.json"


def pin_essays(setup: str) -> str:
    assert hashlib.sha256(ESSAYS_LOCAL.read_bytes()).hexdigest() == ESSAYS_SHA, "db50b output does not hold the pinned essays"
    old = '    _jd = f"{RULER_DIR}/scripts/data/synthetic/json"\n'
    assert setup.count(old) == 1, "essays block not found in the db42 setup cell"
    new = old + ('    import shutil as _sh\n'
                 '    _ess = [p for p in glob.glob(globals().get("ESSAYS_INPUT", "/kaggle/input") + "/**/PaulGrahamEssays.json", recursive=True)\n'
                 f'            if hashlib.sha256(open(p, "rb").read()).hexdigest() == "{ESSAYS_SHA}"]\n'
                 f'    assert _ess, "pinned RULER essays (sha256 {ESSAYS_SHA[:16]}) not found: attach kernel {ESSAYS_KERNEL}"\n'
                 '    _sh.copyfile(_ess[0], f"{_jd}/PaulGrahamEssays.json")     # pinned haystack: no download\n'
                 '    RESULTS["ruler_essays_from"] = _ess[0]\n')
    setup = setup.replace(old, new)
    tail = 'print("RULER", RESULTS["ruler"])\n'
    assert setup.count(tail) == 1
    return setup.replace(tail, tail + f'assert RESULTS["ruler"]["essays_sha256"] == "{ESSAYS_SHA}", "RULER haystack is not the pinned file"\n')


def main():
    args = compose_args(SLUG, extra=[(("--smoke",), {"action": "store_true", "help": "CPU smoke: 4K / 8K, tiny model"})])
    lengths, blocks = ([4096, 8192], 2) if args.smoke else ([32768, 131072], 12)
    setup = pin_essays(c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA})
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {c45.SEL_TASKS!r}\n", setup, count=1, flags=re.S)
    assert n == 1, "TASKS list not found in the db42 setup cell"
    assert setup.count('"--random_seed", "42"') == 1, "seed argument not found in the db42 setup cell"
    setup = setup.replace('"--random_seed", "42"', f'"--random_seed", "{SEED}"')
    slug = "ssa2-db-52-tree-select-smoke-v1" if args.smoke and args.slug == SLUG else args.slug
    cells = [
        cell("t52-title", "markdown", "# SSA2 db52 — сублинейный выбор SSA (дерево сводок) в настоящем хранилище; RULER 32K/128K"
             + (" — SMOKE на CPU" if args.smoke else "")),
        cell("t52-pin", "code", PIN),
        cell("t52-boot", "code", BOOT),
        cell("t52-pre", "code", PREAMBLE + "\n" + LONG_TEXT),
        cell("t52-ref", "code", reference_cell() + ("" if args.smoke else "\n" + c45.GPU_CHECK)),
        cell("t52-ruler", "code", setup),
    ]
    if args.smoke:
        cells.append(cell("t52-smoke-model", "code", c45.SMOKE_MODEL))
    cells += [cell("t52-fit", "code", FIT_PART), cell("t52-setup", "code", SETUP), cell("t52-bench", "code", BENCH),
              cell("t52-run", "code", RUN), cell("t52-analysis", "code", ANALYSIS)]
    if args.smoke:
        cells.append(cell("t52-smoke-verify", "code", SMOKE_VERIFY))
    cells.append(cell("t52-outro", "markdown", OUTRO))
    name = "db52smoke" if args.smoke else "db52"
    assert args.owner == ESSAYS_KERNEL.split("/")[0], "the pinned essays come from a private kernel of this account"
    write_kernel(name, cells, args.owner, slug, [args.ckpt_dataset], kernel_sources=[ESSAYS_KERNEL], enable_gpu=not args.smoke)
    if not args.smoke:
        meta = json.loads((HERE / name / "kernel-metadata.json").read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"
        (HERE / name / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
