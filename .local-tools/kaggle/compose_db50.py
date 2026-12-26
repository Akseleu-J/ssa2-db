"""Compose the db50 kernel: linear maps of the cross-layer latent fitted to attention (closed-form metric PCA, then
layer-local distillation on the frozen model), then SSA2 with the trained latent on RULER 32K
(research/PREREG_DB50.md, roadmap stage E2, attempt 1).

Fit on PG-19 (books 1-24 train, 25-28 held out). RULER seed 45 (fresh), 4 NIAH tasks x 12, 32K only.
Pass 1 (primary): raw-ssa, ssa2-16T, ssa2-8T. Pass 2: lat-full16T. Pass 3: ssa2-16P (PCA, db49 on new prompts).

Usage: python compose_db50.py [--owner X] [--smoke]
"""
import hashlib
import json
import re

import compose_db42 as c42
import compose_db45 as c45
from kernel_common import BOOT, HERE, LONG_TEXT, PIN, cell, compose_args, preamble, write_kernel

SLUG = "ssa2-db-50-trained-latent-v1"
PREAMBLE = preamble("db50-trained-latent", "db50_results.json")
SRC = HERE.parents[1] / "src" / "ssa2_db"
LOGS = HERE.parents[1] / "logs" / "db_mvp" / "kaggle"
DB45 = LOGS / "db45-20261208T161922Z" / "db45_results.json"
DB49 = LOGS / "db49-20261213T152345Z" / "db49_results.json"
FILES = ("per_query.py", "latent_store.py", "latent_train.py")


def reference_cell():
    seed43 = sorted({s["sha256_input"] for s in json.loads(DB45.read_text(encoding="utf-8"))["samples"]})
    seed44 = sorted({s["sha256_input"] for s in json.loads(DB49.read_text(encoding="utf-8"))["samples"]})
    assert len(seed43) == 96 and len(seed44) == 72
    files = {f: hashlib.sha256((SRC / f).read_bytes()).hexdigest() for f in FILES}
    return f"SEED43_SHA = set({seed43!r})\nSEED44_SHA = set({seed44!r})\nREPO_SHA = {files!r}"


MODELS = r'''
import copy, gc, hashlib
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from ssa2_db.latent_store import Arm, LatentBasis, convert_qwen_to_ssa2, run_chunked, set_arm
from ssa2_db.latent_train import (Consts, LinearMaps, collect, fit_metric, key_metric, layer_outputs, train_maps,
                                  val_loss, value_metric)

SMOKE = globals().get("SMOKE", False)
T0_FIT = time.time()
if "teacher" not in globals():
    tok = AutoTokenizer.from_pretrained(MODEL)
    teacher = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, attn_implementation="sdpa").to(DEVICE).eval()
for p_ in teacher.parameters():
    p_.requires_grad_(False)
cfg_ = teacher.config
NL, NKV, HQ = cfg_.num_hidden_layers, cfg_.num_key_value_heads, cfg_.num_attention_heads
HD = getattr(cfg_, "head_dim", None) or cfg_.hidden_size // HQ
KVD, DK = NKV * HD, cfg_.num_hidden_layers * NKV * HD
W_, S_, BLK_, K_, CHUNK = 128, 4, 16, 32, 128
RESULTS["dtype"] = str(next(teacher.parameters()).dtype)
FIT = (dict(T=8192, n_train=24, n_val=4, n_q=256, q_lo=1024, steps=1500, sweep=150, lrs=(3e-3, 1e-2, 3e-2),
            nq_step=128, eval_every=250, cap_s=1800, max_dist=32768) if not SMOKE else
       dict(T=1024, n_train=3, n_val=1, n_q=64, q_lo=256, steps=12, sweep=3, lrs=(1e-2, 3e-2),
            nq_step=32, eval_every=6, cap_s=600, max_dist=4096))
RESULTS["fit_config"] = FIT
CHK = RESULTS.setdefault("checks", {})

# ---- data for the fits: PG-19 books, the first n_train for fitting, the rest held out (PREREG_DB50 section 2)
if "FIT_IDS" not in globals():
    FIT_IDS, FIT_SRC = long_text_blocks(tok, FIT["T"], FIT["n_train"] + FIT["n_val"])
assert FIT_IDS.shape == (FIT["n_train"] + FIT["n_val"], FIT["T"]), FIT_IDS.shape
assert FIT_SRC.startswith("pg19-test") and "wikitext" not in FIT_SRC, FIT_SRC
_bs = [hashlib.sha256(b.numpy().tobytes()).hexdigest() for b in FIT_IDS]
CHK["fit_books_distinct"] = len(set(_bs)) == len(_bs)
CHK["train_val_overlap"] = len(set(_bs[:FIT["n_train"]]) & set(_bs[FIT["n_train"]:]))
S1 = {t: torch.zeros(DK, dtype=torch.float64, device=DEVICE) for t in "kv"}
GR = {t: torch.zeros(DK, DK, dtype=torch.float64, device=DEVICE) for t in "kv"}
QQ = torch.zeros(NL, HQ, HD, HD, dtype=torch.float64, device=DEVICE)
TRAIN, NTR = collect(teacher, FIT_IDS[:FIT["n_train"]], FIT["n_q"], FIT["q_lo"], 0, QQ, GR, S1)
VAL, _ = collect(teacher, FIT_IDS[FIT["n_train"]:], FIT["n_q"], FIT["q_lo"], 1)
s1c, grc = {t: S1[t].cpu() for t in "kv"}, {t: GR[t].cpu() for t in "kv"}
del GR
torch.cuda.empty_cache() if torch.cuda.is_available() else None
t1 = time.time()
W8, W16 = KVD // 8, KVD // 16
PCA8 = LatentBasis.fit(s1c, grc, NTR, NL, KVD, n=NL, width=W8, device=DEVICE)
PCA16 = PCA8.narrowed(W16)
METRIC_M = {"k": key_metric(teacher, QQ.cpu(), NTR, W_, FIT["max_dist"]), "v": value_metric(teacher)}
MET = fit_metric(s1c, grc, NTR, METRIC_M, NL, KVD, [W16, W8, KVD], device=DEVICE)
del grc, METRIC_M
gc.collect()
RESULTS["fit"] = {"tokens": NTR, "source": FIT_SRC, "collect_and_fit_sec": time.time() - T0_FIT, "fit_sec": time.time() - t1}
C_ = Consts(teacher, FIT["T"], W_, S_)

# ---- loss oracle (check 6): the loss code's layer output == the model's own o_proj output on a held-out book
_cap = {}
_hs = [layer.self_attn.o_proj.register_forward_hook(lambda m_, i_, o_, l=l: _cap.__setitem__(l, o_[0]))
       for l, layer in enumerate(teacher.model.layers)]
with torch.no_grad():
    teacher.model(input_ids=FIT_IDS[FIT["n_train"]][None].to(DEVICE), use_cache=False)
for h_ in _hs:
    h_.remove()
_rel = 0.0
_v0 = VAL[0]
with torch.no_grad():
    for l in range(NL):
        sl, sq = slice(l * KVD, (l + 1) * KVD), slice(l * HQ * HD, (l + 1) * HQ * HD)
        y_ = layer_outputs(C_, l, _v0.k[:, sl].to(DEVICE), _v0.v[:, sl].to(DEVICE), _v0.q[:, sq].to(DEVICE), _v0.pos)
        ref_ = _cap[l][_v0.pos.to(DEVICE)].float()
        _rel = max(_rel, float((y_ - ref_).norm() / ref_.norm()))
_cap.clear()
CHK["loss_oracle_rel"] = _rel
CHK["loss_fullrank"] = val_loss(LinearMaps(MET[KVD]), C_, VAL[:1])

# ---- held-out loss of the closed-form maps, then training (PREREG_DB50 section 3)
VALTAB = {}
for tag, w in (("16x", W16), ("8x", W8)):
    VALTAB[f"pca_{tag}"] = val_loss(LinearMaps(PCA16 if tag == "16x" else PCA8), C_, VAL)
    VALTAB[f"metric_{tag}"] = val_loss(LinearMaps(MET[w]), C_, VAL)
print("held-out loss before training:", {k: round(v, 4) for k, v in VALTAB.items()}, flush=True)
TRAINED, RESULTS["training"] = {}, {}
for tag, w in (("16x", W16), ("8x", W8)):
    start = "pca" if VALTAB[f"pca_{tag}"] <= VALTAB[f"metric_{tag}"] else "metric"
    init = (PCA16 if tag == "16x" else PCA8) if start == "pca" else MET[w]
    print(f"training {tag} from {start}", flush=True)
    m_, rec_ = train_maps(init, C_, TRAIN, VAL, FIT["steps"], FIT["lrs"], FIT["sweep"], FIT["nq_step"], FIT["eval_every"],
                          FIT["cap_s"], seed=0, log=lambda s: print(s, flush=True))
    rec_["start"] = start
    TRAINED[tag] = m_.to_basis(DEVICE)
    VALTAB[f"trained_{tag}"] = rec_["val_best"]
    RESULTS["training"][tag] = rec_
    del m_
    save_results()
RESULTS["val_loss"] = VALTAB
CHK["val_trained_le_pca"] = all(VALTAB[f"trained_{t}"] <= VALTAB[f"pca_{t}"] + 1e-9 for t in ("16x", "8x"))
del TRAIN, VAL, _v0
gc.collect()
torch.cuda.empty_cache() if torch.cuda.is_available() else None
print("held-out loss:", {k: round(v, 4) for k, v in VALTAB.items()}, f"| fit+train {time.time() - T0_FIT:.0f}s", flush=True)

ARMS = {"raw-ssa": (Arm("raw-ssa", "ssa", "raw", W_, S_, BLK_, K_), None),
        "ssa2-16T": (Arm("ssa2-16T", "ssa", "latent", W_, S_, BLK_, K_), TRAINED["16x"]),
        "ssa2-8T": (Arm("ssa2-8T", "ssa", "latent", W_, S_, BLK_, K_), TRAINED["8x"]),
        "lat-full16T": (Arm("lat-full16T", "all", "latent", W_, S_, BLK_, K_), TRAINED["16x"]),
        "ssa2-16P": (Arm("ssa2-16P", "ssa", "latent", W_, S_, BLK_, K_), PCA16)}
PASSES = [["raw-ssa", "ssa2-16T", "ssa2-8T"], ["lat-full16T"], ["ssa2-16P"]]
PRIMARY = PASSES[0]
RESULTS["arms"] = {a: repr(v[0]) + (f" latent width {v[1].width}" if v[1] is not None else "") for a, v in ARMS.items()}
DENSE = Arm("dense", "all", "raw", W_, S_, BLK_, K_)
LATFULL = Arm("lat-full", "all", "latent", W_, S_, BLK_, K_)


def shared_copy():
    """A copy of the teacher's modules sharing its parameters (a fresh memo every time, PREREG_DB49 amendment 1)."""
    return copy.deepcopy(teacher, {id(p_): p_ for p_ in teacher.parameters()})


student = convert_qwen_to_ssa2(shared_copy(), DENSE).eval()
SSA2_FORWARD = "convert_qwen_to_ssa2.<locals>.forward"


def run_arm(ids, arm, tg=0, basis="default", poison=False, logits=False):
    a, b = (DENSE, None) if arm == "dense" else ARMS[arm]
    set_arm(student, a)
    return run_chunked(student, ids, b if basis == "default" else basis, CHUNK, tg, tok.eos_token_id, poison, logits)


def sha_of(row):
    return hashlib.sha256(prompt_of(row).encode("utf-8")).hexdigest()


def answer(row, task, arm):
    ids = tok(prompt_of(row), return_tensors="pt").input_ids.to(DEVICE)
    toks, _ = run_arm(ids, arm, TOKENS_TO_GENERATE[task])
    return postprocess_pred(tok.decode(toks, skip_special_tokens=True))[:300], int(ids.shape[1])


def kl(a, b):
    la, lb = F.log_softmax(a.float(), -1), F.log_softmax(b.float(), -1)
    return float((la.exp() * (la - lb)).sum(-1).mean())


# ---- checks before evaluation (PREREG_DB50 section 7)
USED = [(L_, t, SAMPLES[(L_, t)][i]) for i in range(N_PER_TASK) for t in TASKS for L_ in LENGTHS]
_sh = [sha_of(s_) for _, _, s_ in USED]
CHK["prompts"] = len(set(_sh))
CHK["prompts_overlap_seed43"] = len(set(_sh) & SEED43_SHA)
CHK["prompts_overlap_seed44"] = len(set(_sh) & SEED44_SHA)
_ids = tok(prompt_of(USED[0][2]), return_tensors="pt").input_ids[:, :4096].to(DEVICE)
with torch.no_grad():
    _dense = run_arm(_ids, "dense", logits=True)[1]
    CHK["chunked_dense_vs_hf_kl"] = kl(teacher(input_ids=_ids, use_cache=False, logits_to_keep=1).logits[:, -1], _dense)
    set_arm(student, LATFULL)
    _full = run_chunked(student, _ids, MET[KVD], CHUNK, 0, None, False, True)[1]
    CHK["fullwidth_metric_latent_vs_dense_kl"] = kl(_dense, _full)
    _a = run_arm(_ids, "ssa2-16T", logits=True)[1]
    _b = run_arm(_ids, "ssa2-16T", poison=True, logits=True)[1]
    CHK["poisoned_far_cache_max_diff"] = float((_a - _b).abs().max())
    _o = {a: run_arm(_ids, a, logits=True)[1] for a in ARMS}
    CHK["kl_vs_dense_4096"] = {a: kl(_dense, v) for a, v in _o.items()}
    _need = ["raw-ssa", "ssa2-16T", "ssa2-8T", "lat-full16T"]       # ssa2-16P equals ssa2-16T if training kept PCA
    CHK["arms_distinct"] = len({tuple(_o[a].flatten()[:64].tolist()) for a in _need}) == len(_need)
    CHK["ssa2_16P_equals_16T"] = bool(torch.equal(_o["ssa2-16P"], _o["ssa2-16T"]))
    CHK["student_forward_is_ssa2"] = all(l.self_attn.forward.__func__.__qualname__ == SSA2_FORWARD for l in student.model.layers)
    del _o, _full
del MET
torch.cuda.empty_cache() if torch.cuda.is_available() else None
CHK["files_match_repo"] = {f: RESULTS["ssa2_db_files_sha256"].get(f) == h for f, h in REPO_SHA.items()}
print("checks:", CHK, flush=True)
save_results()
assert CHK["fit_books_distinct"] and CHK["train_val_overlap"] == 0, CHK
assert CHK["loss_oracle_rel"] < (2e-2 if RESULTS["dtype"] == "torch.float16" else 1e-3), CHK
assert CHK["loss_fullrank"] < 1e-4, CHK
assert CHK["val_trained_le_pca"], CHK
assert CHK["chunked_dense_vs_hf_kl"] < 1e-3, CHK
assert CHK["fullwidth_metric_latent_vs_dense_kl"] < 1e-3, CHK
assert CHK["poisoned_far_cache_max_diff"] == 0.0, CHK
assert CHK["student_forward_is_ssa2"] and CHK["arms_distinct"], CHK
if not SMOKE:
    assert CHK["prompts"] == 48 and CHK["prompts_overlap_seed43"] == 0 and CHK["prompts_overlap_seed44"] == 0, CHK
    assert all(CHK["files_match_repo"].values()), CHK
'''.strip()

RUN = r'''
T_PRIMARY = globals().get("T_PRIMARY_S", 11.0 * 3600)       # measured from the start of the fit (T0_FIT)
T_SECONDARY = globals().get("T_SECONDARY_S", 10.8 * 3600)
REC = RESULTS.setdefault("samples", [])
BY_SHA = {}
RESULTS["time_limit_hit"] = {}
for p_i, arms in enumerate(PASSES):
    limit = T_PRIMARY if p_i == 0 else T_SECONDARY
    for L_, t, s_ in USED:
        if time.time() - T0_FIT > limit:
            RESULTS["time_limit_hit"][str(p_i + 1)] = True
            break
        key = sha_of(s_)
        if key not in BY_SHA:
            BY_SHA[key] = {"L": L_, "task": t, "index": s_["index"], "refs": s_["outputs"], "sha256_input": key}
            REC.append(BY_SHA[key])
        rec = BY_SHA[key]
        for arm in arms:
            t1 = time.time()
            try:
                pred, rec["n_tokens"] = answer(s_, t, arm)
                rec[arm] = {"score": METRIC[t]([pred], [s_["outputs"]]) / 100.0, "pred": pred, "sec": time.time() - t1}
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                rec[arm] = {"error": "OOM"}
            except Exception as e:
                traceback.print_exc()
                rec[arm] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        save_results()
        print(f"[pass {p_i + 1}] L={L_} {t} #{s_['index']}: "
              + " | ".join(f"{a} {rec[a].get('score', float('nan')):.2f}" for a in arms) + f" ({time.time() - T0_FIT:.0f}s)", flush=True)
print(f"total {time.time() - T0_FIT:.0f}s ->", OUT_JSON)
'''.strip()

ANALYSIS = c45._STATS + r'''
MIN_PAIRS, TOL = 40, 0.05
LMAX = str(max(LENGTHS))
AN = {"val_loss": RESULTS["val_loss"], "primary": {}, "secondary": {}, "per_task": {}, "sec_per_arm": {}, "mean_score": {}}
rows = [r for r in RESULTS["samples"] if r["L"] == max(LENGTHS) and all("score" in r.get(a, {}) for a in PRIMARY)]


def cmp_(a, b):
    rr = [r for r in RESULTS["samples"] if "score" in r.get(a, {}) and "score" in r.get(b, {})]
    if len(rr) < 2:
        return {"n": len(rr)}
    d = np.array([r[a]["score"] - r[b]["score"] for r in rr])
    return {"mean": float(d.mean()), "ci95": boot_ci(d, [r["task"] for r in rr]), "n": len(rr),
            "up": int((d > 0).sum()), "down": int((d < 0).sum()), "same": int((d == 0).sum())}


for a in ARMS:
    v = [r[a]["score"] for r in RESULTS["samples"] if "score" in r.get(a, {})]
    AN["mean_score"][a] = {"mean": float(np.mean(v)) if v else None, "n": len(v)}
    s_ = [r[a]["sec"] for r in RESULTS["samples"] if "sec" in r.get(a, {})]
    AN["sec_per_arm"][a] = float(np.mean(s_)) if s_ else None
AN["primary"] = {"D16T raw-ssa - ssa2-16T": cmp_("raw-ssa", "ssa2-16T"), "D8T raw-ssa - ssa2-8T": cmp_("raw-ssa", "ssa2-8T"),
                 "complete_primary": len(rows), "rules_apply": len(rows) >= MIN_PAIRS}
AN["secondary"] = {"raw-ssa - lat-full16T": cmp_("raw-ssa", "lat-full16T"), "ssa2-16T - ssa2-16P": cmp_("ssa2-16T", "ssa2-16P"),
                   "raw-ssa - ssa2-16P": cmp_("raw-ssa", "ssa2-16P")}
AN["per_task"] = {t: {a: float(np.mean([r[a]["score"] for r in RESULTS["samples"] if r["task"] == t and "score" in r.get(a, {})] or [np.nan]))
                      for a in ARMS} for t in TASKS}
verdict = "not applicable (incomplete data)"
if AN["primary"]["rules_apply"]:
    d16, d8 = AN["primary"]["D16T raw-ssa - ssa2-16T"]["mean"], AN["primary"]["D8T raw-ssa - ssa2-8T"]["mean"]
    if d16 <= TOL:
        verdict = "16x passes: trained 16x latent within 0.05 of raw SSA at 32K -> E3 with 16x"
    elif d8 <= TOL:
        verdict = "only 8x passes -> E2 attempt 2 for 16x (fallback: E3 with trained 8x)"
    else:
        verdict = "neither passes -> E2 attempt 2"
AN["verdict"] = verdict
RESULTS["analysis"] = AN
save_results()
print("held-out loss:", {k: round(v, 4) for k, v in AN["val_loss"].items()})
print("mean score:", {a: (round(v["mean"], 3) if v["mean"] is not None else None, v["n"]) for a, v in AN["mean_score"].items()})
print("sec/prompt:", {a: (round(v, 1) if v else None) for a, v in AN["sec_per_arm"].items()})
for name, r in list(AN["primary"].items())[:2] + list(AN["secondary"].items()):
    if "mean" in r:
        print(f"  {name:28s}: {r['mean']:+.3f} CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] n={r['n']} up/down/same {r['up']}/{r['down']}/{r['same']}")
print("complete primary pairs:", AN["primary"]["complete_primary"])
print("VERDICT:", verdict)
'''.rstrip()

SMOKE_VERIFY = r'''
bad = []
S_ = RESULTS["samples"]
if len(S_) != len(LENGTHS) * len(TASKS) * N_PER_TASK:
    bad.append(f"samples {len(S_)}")
for s_ in S_:
    for arm in ARMS:
        sc = s_.get(arm, {}).get("score")
        if sc is None or not 0.0 <= sc <= 1.0:
            bad.append(f"score {s_['task']} {arm}: {s_.get(arm)}")
for tag in ("16x", "8x"):
    tr = RESULTS["training"].get(tag, {})
    if not tr.get("curve") or tr.get("val_best") is None or tr["val_best"] > tr["val_init"] + 1e-12:
        bad.append(f"training {tag}: {tr}")
if RESULTS["analysis"]["verdict"] != "not applicable (incomplete data)":
    bad.append("a rule fired on the smoke data")
print("SMOKE:", "OK" if not bad else bad, "| checks:", RESULTS["checks"])
RESULTS["smoke_verdict"] = "OK" if not bad else bad
save_results()
assert not bad, bad
'''.strip()

OUTRO = r"""## Как читать

Правило — `research/PREREG_DB50.md` (раздел 5): D16T = raw-ssa − ssa2-16T и D8T = raw-ssa − ssa2-8T на 32K, проход 1."""


def main():
    args = compose_args(SLUG, extra=[(("--smoke",), {"action": "store_true", "help": "CPU smoke: 4096 x 2, tiny model"})])
    lengths, blocks = ([4096], 2) if args.smoke else ([32768], 12)
    setup = c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA}
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {c45.SEL_TASKS!r}\n", setup, count=1, flags=re.S)
    assert n == 1, "TASKS list not found in the db42 setup cell"
    assert setup.count('"--random_seed", "42"') == 1, "seed argument not found in the db42 setup cell"
    setup = setup.replace('"--random_seed", "42"', '"--random_seed", "45"')
    slug = "ssa2-db-50-trained-latent-smoke-v1" if args.smoke and args.slug == SLUG else args.slug
    cells = [
        cell("t50-title", "markdown", "# SSA2 db50 — латент, подогнанный под внимание; SSA2 на RULER 32K"
             + (" — SMOKE на CPU" if args.smoke else "")),
        cell("t50-pin", "code", PIN),
        cell("t50-boot", "code", BOOT),
        cell("t50-pre", "code", PREAMBLE + "\n" + LONG_TEXT),
        cell("t50-ref", "code", reference_cell() + ("" if args.smoke else "\n" + c45.GPU_CHECK)),
        cell("t50-ruler", "code", setup),
    ]
    if args.smoke:
        cells.append(cell("t50-smoke-model", "code", c45.SMOKE_MODEL))
    cells += [cell("t50-models", "code", MODELS), cell("t50-run", "code", RUN), cell("t50-analysis", "code", ANALYSIS)]
    if args.smoke:
        cells.append(cell("t50-smoke-verify", "code", SMOKE_VERIFY))
    cells.append(cell("t50-outro", "markdown", OUTRO))
    name = "db50smoke" if args.smoke else "db50"
    write_kernel(name, cells, args.owner, slug, [args.ckpt_dataset], enable_gpu=not args.smoke)
    if not args.smoke:
        meta = json.loads((HERE / name / "kernel-metadata.json").read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"
        (HERE / name / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
