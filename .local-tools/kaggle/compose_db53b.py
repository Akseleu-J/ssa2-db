"""Compose the db53b kernel (GPU): roadmap stage E4b after amendment 4 (research/PREREG_DB53B.md) - block summaries
of keys after RoPE ("rot") instead of before RoPE ("rec") in the flat SSA selection of the real SSA2 store.

No training: the 8x maps trained in db51 come from that kernel's output (pinned sha256).
  bench  decode-step time, rec vs rot, 32K and 1M (PG-19 32K dense prefill, tiled)
  RULER  seed 48, 4 NIAH tasks x 12, 32K; from one dense prefix per prompt (all but the last 256 tokens):
         ssa2-flat, ssa2-rot (primary), two-rot-64, lat-all, raw-flat, raw-rot, exact-all

Usage: python compose_db53b.py [--smoke]
"""
import hashlib
import json
import re

import compose_db42 as c42
import compose_db45 as c45
import compose_db50 as c50
import compose_db52 as c52
from kernel_common import BOOT, HERE, LONG_TEXT, PIN, cell, compose_args, preamble, write_kernel

SLUG = "ssa2-db-53b-post-rope-summary-v1"
OWNER = "account-3"
MAPS_KERNEL = f"{OWNER}/ssa2-db-51-real-store-v1"
MAPS_LOCAL = c50.LOGS / "db51-20261217T160439Z" / "db51_maps_fp16.pt"
DB52 = c50.LOGS / "db52-20261218T102131Z" / "db52_results.json"
FILES = ("latent_store.py", "real_store.py")
SEED = 48


def reference_cell():
    base = c52.reference_cell().rsplit("\nREPO_SHA", 1)[0]                    # SEED43_SHA .. SEED46_SHA
    seed47 = sorted({s["sha256_input"] for s in json.loads(DB52.read_text(encoding="utf-8"))["samples"]})
    assert len(seed47) == 96
    files = {f: hashlib.sha256((c50.SRC / f).read_bytes()).hexdigest() for f in FILES}
    maps = hashlib.sha256(MAPS_LOCAL.read_bytes()).hexdigest()
    return base + f"\nSEED47_SHA = set({seed47!r})\nREPO_SHA = {files!r}\nMAPS_SHA = {maps!r}"


SETUP = r'''
import copy, gc, hashlib
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from ssa2_db.latent_store import LatentBasis
from ssa2_db.real_store import RealStore, convert_qwen_to_real_store, dense_prefill_ingest, store_forward, store_run

SMOKE = globals().get("SMOKE", False)
T0_FIT = time.time()
torch.set_grad_enabled(False)
if "teacher" not in globals():
    tok = AutoTokenizer.from_pretrained(MODEL)
    teacher = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, attn_implementation="sdpa").to(DEVICE).eval()
for p_ in teacher.parameters():
    p_.requires_grad_(False)
cfg_ = teacher.config
NL, NKV, HQ = cfg_.num_hidden_layers, cfg_.num_key_value_heads, cfg_.num_attention_heads
HD = getattr(cfg_, "head_dim", None) or cfg_.hidden_size // HQ
KVD = NKV * HD
W_, S_, BLK_, K_, CHUNK, CAND = 128, 4, 16, 32, 128, 64
CUDA = torch.cuda.is_available()
STORE_DTYPE = torch.float16 if CUDA else torch.float32
RESULTS["dtype"] = str(next(teacher.parameters()).dtype)
CHK = RESULTS.setdefault("checks", {})
B53 = (dict(bench_lengths=(32768, 1048576), base_len=32768, warmup=3, steps=16, repeats=2, tail=256, prefill_chunk=2048,
            check_len=4096, gen_check=8) if not SMOKE else
       dict(bench_lengths=(1024, 4096), base_len=1024, warmup=1, steps=3, repeats=2, tail=256, prefill_chunk=512,
            check_len=1024, gen_check=4))
RESULTS["config"] = dict(B53, cand=CAND)
TAIL = B53["tail"]
BOOKS, BOOKS_SRC = globals().get("BOOKS_STUB") or long_text_blocks(tok, B53["base_len"], 1)
assert BOOKS_SRC.startswith("pg19-test") and "wikitext" not in BOOKS_SRC, BOOKS_SRC
BOOK = BOOKS[:1].to(DEVICE)


def free_memory():
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()


# ---- the trained 8x maps of db51 (pinned file)
_maps = [p for p in sorted(glob.glob(globals().get("ESSAYS_INPUT", "/kaggle/input") + "/**/db51_maps_fp16.pt", recursive=True))
         if hashlib.sha256(open(p, "rb").read()).hexdigest() == MAPS_SHA]
assert _maps, "the pinned db51 maps are not attached"
m8 = torch.load(_maps[0], map_location="cpu", weights_only=True)["8x"]
assert all(bool((m8["sv"][t] == 1).all()) for t in "kv") and tuple(m8["enc"]["k"][0].shape) == (7168, 896), "unexpected maps"
if SMOKE:                                                  # they fit Qwen2.5-1.5B only: a PCA latent for the tiny model
    cap_ = {}
    hs_ = [getattr(l.self_attn, n + "_proj").register_forward_hook(lambda m, a, o, n=n, i=i: cap_.__setitem__((n, i), o[0].double()))
           for i, l in enumerate(teacher.model.layers) for n in "kv"]
    teacher(input_ids=BOOK, logits_to_keep=1)
    [h.remove() for h in hs_]
    X_ = {t: torch.cat([cap_[(t, i)] for i in range(NL)], 1) for t in "kv"}
    B8 = LatentBasis.fit({t: X_[t].sum(0) for t in "kv"}, {t: X_[t].T @ X_[t] for t in "kv"}, BOOK.shape[1], NL, KVD, n=NL, width=4)
else:
    B8 = LatentBasis.from_maps(NL, KVD, m8["n"], m8["width"], m8["mu"], m8["enc"], m8["dec"], DEVICE)
del m8
real = convert_qwen_to_real_store(copy.deepcopy(teacher, {id(p_): p_ for p_ in teacher.parameters()})).eval()
ARMS53 = {"ssa2-flat": ("latent", "ssa", "rec"), "ssa2-rot": ("latent", "ssa", "rot"), "two-rot-64": ("latent", "two", "rot"),
          "lat-all": ("latent", "all", "rec"), "raw-flat": ("exact", "ssa", "raw"), "raw-rot": ("exact", "ssa", "rot"),
          "exact-all": ("exact", "all", "raw")}
RESULTS["arms"] = {a: f"store {m}, select {s}, summary {u}" for a, (m, s, u) in ARMS53.items()}


def new_store(mode, cap, summaries=None):
    return RealStore(NL, NKV, HD, HQ, mode, B8 if mode == "latent" else None,
                     summaries or (("rec", "rot") if mode == "latent" else ("raw", "rot")),
                     W_, S_, BLK_, K_, capacity=cap, device=DEVICE, dtype=STORE_DTYPE, rotary=real.model.rotary_emb, cand=CAND)


def configure(st, arm):
    mode, st.select, st.summary = ARMS53[arm]
    assert st.mode == mode, (st.mode, arm)
    st.scored, st.union = [0, 0], [0, 0, 0]
    return st


def kl(a, b):
    la, lb = F.log_softmax(a.float(), -1), F.log_softmax(b.float(), -1)
    return float((la.exp() * (la - lb)).sum(-1).mean())


def sha_of(row):
    return hashlib.sha256(prompt_of(row).encode("utf-8")).hexdigest()


# ---- checks (PREREG_DB53B section 5)
CK = BOOK[:, : B53["check_len"]]
P_ck = CK.shape[1] - TAIL
hf_last = teacher(input_ids=CK, use_cache=False, logits_to_keep=1).logits[0, -1]
hf_toks = teacher.generate(CK, attention_mask=torch.ones_like(CK), max_new_tokens=B53["gen_check"], min_new_tokens=B53["gen_check"],
                           do_sample=False, pad_token_id=tok.eos_token_id)[0, CK.shape[1]:].tolist()
st_, lt_ = new_store("exact", B53["check_len"] + 64), new_store("latent", B53["check_len"] + 64)
dense_prefill_ingest(teacher, CK[:, :P_ck], [st_, lt_], B53["prefill_chunk"])
sn_ = {"exact": st_.snapshot(), "latent": lt_.snapshot()}
real.rstore = configure(st_, "exact-all")
tr_, lr_ = store_run(real, CK[:, P_ck:], CHUNK, B53["gen_check"])
CHK["ingest_tail_vs_hf"] = {"kl": kl(hf_last[None], lr_[None]), "tokens_equal": sum(int(a == b) for a, b in zip(hf_toks, tr_)), "tokens": len(hf_toks)}


def tail_logits(st, mode, sel, summ, K, cand):
    """Last tail logits from the shared prefix with a given selection."""
    old = st.K, st.cand
    st.restore(sn_[mode])
    st.select, st.summary, st.K, st.cand = sel, summ, K, cand
    real.rstore = st
    out = store_run(real, CK[:, P_ck:], CHUNK, 0)[1]
    st.K, st.cand = old
    return out


CHK["selection_paths"] = {}
for mode, st in (("exact", st_), ("latent", lt_)):
    # cand = K is the flat selection; with every block selected the summary does not matter; rec and rot do select differently
    r1, r2 = tail_logits(st, mode, "ssa", "rot", K_, K_), tail_logits(st, mode, "two", "rot", K_, K_)
    a1, a2 = tail_logits(st, mode, "ssa", "rot", 10**6, 10**6), tail_logits(st, mode, "ssa", "raw" if mode == "exact" else "rec", 10**6, 10**6)
    r0 = tail_logits(st, mode, "ssa", "raw" if mode == "exact" else "rec", 8, 8)
    r3 = tail_logits(st, mode, "ssa", "rot", 8, 8)
    CHK["selection_paths"][mode] = {"two_equals_flat_kl": kl(r1[None], r2[None]), "all_blocks_kl": kl(a1[None], a2[None]),
                                    "rot_vs_pre_max_logit_diff": float((r0 - r3).abs().max())}
# stored post-RoPE summaries == mean / variance of the rotated keys of the block, computed here from the stored exact keys
# with HF's rotary tables (the keys themselves are covered by the exact-all check above)
cs_, sn2_ = teacher.model.rotary_emb(torch.zeros(1, 1, 1, device=DEVICE), torch.arange(P_ck, device=DEVICE)[None])
worst = 0.0
for l in (0, NL // 2, NL - 1):
    k_ = st_.xk[:P_ck, l * KVD:(l + 1) * KVD].float()
    k_ = k_.view(-1, NKV, HD).transpose(0, 1)
    a_, b_ = k_.chunk(2, -1)
    kr_ = (k_ * cs_[0].float() + torch.cat((-b_, a_), -1) * sn2_[0].float())[:, : (P_ck // BLK_) * BLK_].unflatten(1, (-1, BLK_))
    nb_ = P_ck // BLK_
    for got, want in ((st_.rmean[l, :, :nb_], kr_.mean(2)), (st_.rvar[l, :, :nb_], kr_.var(2, unbiased=False))):
        worst = max(worst, float((got.float() - want).norm() / want.norm()))
CHK["rot_summary_rel_err"] = worst
real.rstore = None
del st_, lt_, sn_
free_memory()
CHK["real_forward_is_store"] = all(l.self_attn.forward.__func__.__qualname__ == "convert_qwen_to_real_store.<locals>.forward" for l in real.model.layers)
CHK["files_match_repo"] = {f: RESULTS["ssa2_db_files_sha256"].get(f) == h for f, h in REPO_SHA.items()}
USED = [(L_, t, SAMPLES[(L_, t)][i]) for L_ in LENGTHS for i in range(N_PER_TASK) for t in TASKS]      # tasks interleaved
_sh = {sha_of(s_) for _, _, s_ in USED}
CHK["prompts"] = len(_sh)
CHK["prompts_overlap_seeds_43_47"] = len(_sh & (SEED43_SHA | SEED44_SHA | SEED45_SHA | SEED46_SHA | SEED47_SHA))
print("checks:", CHK, flush=True)
save_results()
assert CHK["ingest_tail_vs_hf"]["kl"] < 1e-3, CHK
assert all(v["two_equals_flat_kl"] < 1e-3 and v["all_blocks_kl"] < 1e-3 and v["rot_vs_pre_max_logit_diff"] > 0 for v in CHK["selection_paths"].values()), CHK
assert CHK["rot_summary_rel_err"] < 2e-2 and CHK["real_forward_is_store"] and all(CHK["files_match_repo"].values()), CHK
assert CHK["prompts"] == len(USED) and CHK["prompts_overlap_seeds_43_47"] == 0, CHK
'''.strip()

BENCH = r'''
# ---- G2: decode-step time, rec vs rot (PREREG_DB53B section 4); arms interleaved, `repeats` rounds
BENCH = RESULTS.setdefault("bench", {})
TOK0 = int(tok(" the")["input_ids"][-1])


def timed_steps(st):
    real.rstore = st
    nxt, times = TOK0, []
    if CUDA:
        torch.cuda.reset_peak_memory_stats()
    for i in range(B53["warmup"] + B53["steps"]):
        if CUDA:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        lg = store_forward(real, torch.tensor([[nxt]], device=DEVICE))
        if CUDA:
            torch.cuda.synchronize()
        if i >= B53["warmup"]:
            times.append(time.perf_counter() - t1)
        nxt = int(lg.argmax())
        assert bool(torch.isfinite(lg).all()), "non-finite logits"
    real.rstore = None
    return times, torch.cuda.max_memory_allocated() if CUDA else None


try:
    for L in B53["bench_lengths"]:
        BENCH[str(L)] = {a: {"times_s": []} for a in ("ssa2-flat", "ssa2-rot")}
    for _ in range(B53["repeats"]):
        for arm in ("ssa2-flat", "ssa2-rot"):           # one store at a time, holding only its own summary (as in use; db51 peak 9.1 GiB)
            lb = new_store("latent", max(B53["bench_lengths"]) + B53["warmup"] + B53["steps"] + 8, (ARMS53[arm][2],))
            dense_prefill_ingest(teacher, BOOK, [lb], B53["prefill_chunk"])
            lb_snap = lb.snapshot()
            for L in B53["bench_lengths"]:
                lb.restore(lb_snap)
                lb.tile_to(L)
                free_memory()
                ts, pk = timed_steps(configure(lb, arm))
                BENCH[str(L)][arm]["times_s"] += ts
                BENCH[str(L)][arm]["peak_bytes"] = pk
            lb = lb_snap = None
            free_memory()
            save_results()
    for L, rec in BENCH.items():
        for v in rec.values():
            v["median_s"] = float(np.median(v["times_s"]))
        print(f"[bench] L={L}:", {a: f"{v['median_s'] * 1e3:.1f} ms" for a, v in rec.items()}, f"({time.time() - T0_FIT:.0f}s)", flush=True)
except torch.OutOfMemoryError as e:
    RESULTS["bench_error"] = f"OOM: {str(e)[:200]}"
    print("bench OOM", flush=True)
real.rstore = lb = lb_snap = None
free_memory()
save_results()
'''.strip()

RUN = r'''
# ---- G1: RULER, paired arms from one dense prefix per prompt (PREREG_DB53B section 3)
T_LIMIT = globals().get("T_LIMIT_S", 5 * 3600)
REC = RESULTS.setdefault("samples", [])
RESULTS["time_limit_hit"], oom_prefill = False, 0
CAP = max(LENGTHS) + max(TOKENS_TO_GENERATE.values()) + 2 * CHUNK
STORES = {"latent": new_store("latent", CAP), "exact": new_store("exact", CAP)}
if CUDA:
    torch.cuda.reset_peak_memory_stats()
for L_, t, s_ in USED:
    if time.time() - T0_FIT > T_LIMIT or oom_prefill >= 2:             # db52 spent 2.5 h repeating the same OOM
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
    for arm, (mode, sel, summ) in ARMS53.items():
        st, t1 = STORES[mode], time.time()
        try:
            st.restore(snaps[mode])
            real.rstore = configure(st, arm)
            toks, _ = store_run(real, ids[:, P:], CHUNK, TOKENS_TO_GENERATE[t], tok.eos_token_id)
            pred = postprocess_pred(tok.decode(toks, skip_special_tokens=True))[:300]
            rec[arm] = {"score": METRIC[t]([pred], [s_["outputs"]]) / 100.0, "pred": pred, "sec": time.time() - t1, "steps": len(toks)}
        except torch.OutOfMemoryError:
            free_memory()
            rec[arm] = {"error": "OOM"}
        except Exception as e:
            traceback.print_exc()
            rec[arm] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        finally:
            real.rstore = None
    del snaps
    RESULTS["peak_bytes_run"] = torch.cuda.max_memory_allocated() if CUDA else None
    save_results()
    print(f"{t} #{s_['index']}: " + " | ".join(f"{a} {rec[a].get('score', float('nan')):.2f}" for a in ARMS53)
          + f" (prefill {rec['prefill_sec']:.0f}s, {time.time() - T0_FIT:.0f}s)", flush=True)
del STORES
free_memory()
RESULTS["total_sec"] = time.time() - T0_FIT
save_results()
'''.strip()

ANALYSIS = c45._STATS + r'''
MIN_PAIRS, GAIN, TIME_RATIO, LAT_LOSS = 40, 0.10, 1.10, 0.10
rows = RESULTS["samples"]


def cmp_(a, b):
    rr = [r for r in rows if "score" in r.get(a, {}) and "score" in r.get(b, {})]
    if len(rr) < 2:
        return {"n": len(rr)}
    d = np.array([r[a]["score"] - r[b]["score"] for r in rr])
    return {"mean": float(d.mean()), "ci95": boot_ci(d, [r["task"] for r in rr]), "n": len(rr),
            "up": int((d > 0).sum()), "down": int((d < 0).sum()), "same": int((d == 0).sum())}


def mean_(a, rr):
    v = [r[a]["score"] for r in rr if "score" in r.get(a, {})]
    return float(np.mean(v)) if v else None


AN = {"mean_score": {a: mean_(a, rows) for a in ARMS53},
      "per_task": {t: {a: mean_(a, [r for r in rows if r["task"] == t]) for a in ARMS53} for t in TASKS},
      "primary ssa2-rot - ssa2-flat": cmp_("ssa2-rot", "ssa2-flat"),
      "latent loss exact-all - lat-all": cmp_("exact-all", "lat-all"),
      "secondary": {f"{a} - {b}": cmp_(a, b) for a, b in (("lat-all", "ssa2-rot"), ("two-rot-64", "ssa2-rot"), ("raw-rot", "raw-flat"),
                                                          ("raw-rot", "ssa2-rot"), ("exact-all", "raw-rot"), ("exact-all", "ssa2-rot"))},
      "sec_per_arm": {a: float(np.mean([r[a]["sec"] for r in rows if "sec" in r.get(a, {})] or [np.nan])) for a in ARMS53}}
p_, l_ = AN["primary ssa2-rot - ssa2-flat"], AN["latent loss exact-all - lat-all"]
top = RESULTS.get("bench", {}).get(str(max(B53["bench_lengths"])), {})
ratio = (top["ssa2-rot"]["median_s"] / top["ssa2-flat"]["median_s"]) if all("median_s" in top.get(a, {}) for a in ("ssa2-flat", "ssa2-rot")) else None
complete = p_["n"] >= MIN_PAIRS and l_["n"] >= MIN_PAIRS
g1 = complete and p_["mean"] >= GAIN and p_["ci95"][0] > 0
g2 = ratio is not None and ratio <= TIME_RATIO
AN["gates"] = {"complete": complete, "G1_gain": bool(g1), "G2_time": bool(g2), "time_ratio_at_max_length": ratio}
if not complete or ratio is None:
    verdict = "not applicable (incomplete data) -> author decides"
elif not (g1 and g2):
    verdict = "rot does not replace rec -> author decides"
elif l_["mean"] <= LAT_LOSS:
    verdict = "rot replaces rec; latent loss <= 0.10 -> E5"
else:
    verdict = "rot replaces rec; the latent loses more than 0.10 without any selection -> author decides (latent before E5)"
AN["verdict"] = verdict
RESULTS["analysis"] = AN
save_results()
print("mean score:", {a: (round(v, 3) if v is not None else None) for a, v in AN["mean_score"].items()})
for name, q_ in (("ssa2-rot - ssa2-flat", p_), ("exact-all - lat-all", l_), *AN["secondary"].items()):
    if "mean" in q_:
        print(f"  {name}: {q_['mean']:+.3f} CI [{q_['ci95'][0]:+.3f}, {q_['ci95'][1]:+.3f}] n={q_['n']} up/down/same {q_['up']}/{q_['down']}/{q_['same']}")
print("gates:", AN["gates"])
print("VERDICT:", verdict)
'''.rstrip()

SMOKE_VERIFY = r'''
bad = []
if len(RESULTS["samples"]) != len(USED):
    bad.append(f"samples {len(RESULTS['samples'])}")
for s_ in RESULTS["samples"]:
    for arm in ARMS53:
        if not 0.0 <= (s_.get(arm, {}).get("score", -1)) <= 1.0:
            bad.append(f"{s_['task']} {arm}: {s_.get(arm)}")
for L in B53["bench_lengths"]:
    for a in ("ssa2-flat", "ssa2-rot"):
        if len(RESULTS["bench"][str(L)][a]["times_s"]) != B53["steps"] * B53["repeats"]:
            bad.append(f"bench {L} {a}")
if not RESULTS["analysis"]["verdict"].startswith("not applicable"):
    bad.append("a rule fired on the smoke data")
if not (CHK["ingest_tail_vs_hf"]["kl"] < 1e-6 and CHK["ingest_tail_vs_hf"]["tokens_equal"] == B53["gen_check"] and CHK["rot_summary_rel_err"] < 1e-4):
    bad.append(f"checks {CHK}")
print("SMOKE:", "OK" if not bad else bad)
RESULTS["smoke_verdict"] = "OK" if not bad else bad
save_results()
assert not bad, bad
'''.strip()


def main():
    args = compose_args(SLUG, extra=[(("--smoke",), {"action": "store_true", "help": "CPU smoke: 4K, tiny model"})])
    args.owner = OWNER                                        # the attached outputs are private to this account
    lengths, blocks = ([4096], 2) if args.smoke else ([32768], 12)
    setup = c52.pin_essays(c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA})
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {c45.SEL_TASKS!r}\n", setup, count=1, flags=re.S)
    assert n == 1 and setup.count('"--random_seed", "42"') == 1
    setup = setup.replace('"--random_seed", "42"', f'"--random_seed", "{SEED}"')
    slug = "ssa2-db-53b-post-rope-summary-smoke-v1" if args.smoke and args.slug == SLUG else args.slug
    cells = [cell("t53b-title", "markdown", "# SSA2 db53b — сводка блоков после RoPE против сводки до RoPE; RULER 32K" + (" — SMOKE на CPU" if args.smoke else "")),
             cell("t53b-pin", "code", PIN), cell("t53b-boot", "code", BOOT),
             cell("t53b-pre", "code", preamble("db53b-post-rope-summary", "db53b_results.json") + "\n" + LONG_TEXT),
             cell("t53b-ref", "code", reference_cell() + ("" if args.smoke else "\n" + c45.GPU_CHECK)), cell("t53b-ruler", "code", setup)]
    if args.smoke:
        cells.append(cell("t53b-smoke-model", "code", c45.SMOKE_MODEL))
    cells += [cell("t53b-setup", "code", SETUP), cell("t53b-bench", "code", BENCH), cell("t53b-run", "code", RUN), cell("t53b-analysis", "code", ANALYSIS)]
    if args.smoke:
        cells.append(cell("t53b-smoke-verify", "code", SMOKE_VERIFY))
    name = "db53bsmoke" if args.smoke else "db53b"
    write_kernel(name, cells, args.owner, slug, [], kernel_sources=[c52.ESSAYS_KERNEL, MAPS_KERNEL], enable_gpu=not args.smoke)
    if not args.smoke:
        meta = json.loads((HERE / name / "kernel-metadata.json").read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"
        (HERE / name / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
