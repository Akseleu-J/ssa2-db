"""Compose the db45 kernel: does the sub-block scorer (PQConfig.sub=4) help RULER generation?
(research/PREREG_DB45.md)

Fresh RULER samples (seed 43; db42-db44 used 42) of niah_single_2, niah_multikey_1, niah_multiquery,
niah_multivalue at 16K/32K, 12 per cell. Arms (own greedy loop of db43, fp16, 644 keys per query):
U-unique / U-sub16 (exact per-query selection in prefill) and P-unique / P-sub16 (causal pool P=32).

Usage: python compose_db45.py [--owner X] [--smoke]
"""
import hashlib
import json
import re

import compose_db42 as c42
import compose_db43 as c43
from kernel_common import BOOT, HERE, PIN, cell, compose_args, preamble, write_kernel

SLUG = "ssa2-db-45-subblock-scorer-v1"
PREAMBLE = preamble("db45-subblock-scorer", "db45_results.json")
SEL_TASKS = c43.SEL_TASKS
LENGTHS = [16384, 32768]
N_PER_CELL = 12
LOGS = HERE.parents[1] / "logs" / "db_mvp" / "kaggle"
DB42B = LOGS / "db42b-20261206T044126Z" / "db42b_results.json"
DB43 = LOGS / "db43-20261206T110647Z" / "db43_results.json"
DEV_KEY = (16384, "niah_single_2", 0)


def reference_cell():
    """Embed the development prompt hashes (db42) and the db43 answers of one development sample."""
    r42, r43 = (json.loads(p.read_text(encoding="utf-8")) for p in (DB42B, DB43))
    shas = sorted({s["sha256_input"] for s in r42["samples"] if s["task"] in SEL_TASKS and s["L"] in LENGTHS})
    assert len(shas) == len(SEL_TASKS) * len(LENGTHS) * 10, f"expected 80 development hashes, got {len(shas)}"
    dev = next(s for s in r43["samples"] if (s["L"], s["task"], s["index"]) == DEV_KEY)
    ref = {"sha256_input": dev["sha256_input"], "U-unique": dev["union_prefill"]["pred"], "P-unique": dev["method_loop"]["pred"]}
    assert ref["sha256_input"] in shas
    src = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (DB42B, DB43)}
    return (f"DEV_SHAS = set({shas!r})\nDEV_REF = {ref!r}\nDEV_KEY = {DEV_KEY!r}\n"
            f"RESULTS['ref_source'] = {src!r}")


GPU_CHECK = r'''
assert torch.cuda.is_available(), "no GPU was assigned"
RESULTS["gpu"] = torch.cuda.get_device_name(0)
print("GPU:", RESULTS["gpu"])
'''.strip()

MODELS = r'''
import copy
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from ssa2_db.per_query import PQConfig, UniqueScorer, convert_qwen_to_per_query

SMOKE = globals().get("SMOKE", False)
if "teacher" not in globals():
    tok = AutoTokenizer.from_pretrained(MODEL)
    teacher = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, attn_implementation="sdpa").to(DEVICE).eval()
for p_ in teacher.parameters():
    p_.requires_grad_(False)
NL = len(teacher.model.layers)
RESULTS["dtype"] = str(next(teacher.parameters()).dtype)
ARM_CFG = {
    "U-unique": PQConfig(pool_cap=None, per_head=True, qb_chunk=4),
    "U-sub16": PQConfig(pool_cap=None, per_head=True, qb_chunk=4, sub=4),
    "P-unique": PQConfig(pool_cap=32, per_head=True),
    "P-sub16": PQConfig(pool_cap=32, per_head=True, sub=4),
}
ARMS = list(ARM_CFG)
RESULTS["arms"] = {a: repr(c) for a, c in ARM_CFG.items()}
student = convert_qwen_to_per_query(teacher, ARM_CFG["U-unique"], nn.ModuleList([UniqueScorer() for _ in range(NL)])).eval()


def set_cfg(cfg):
    for l in student.model.layers:
        l.self_attn.pq_cfg, l.self_attn.pq_stats = cfg, {}


@torch.no_grad()
def prefill(ids, arm):
    set_cfg(ARM_CFG[arm])
    cache = DynamicCache()
    out = student(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return out.logits[:, -1], cache


@torch.no_grad()
def greedy(ids, tg, arm):
    logits, cache = prefill(ids, arm)
    nxt = logits.argmax(-1, keepdim=True)
    toks = []
    for _ in range(tg):
        t_ = int(nxt)
        toks.append(t_)
        if t_ == tok.eos_token_id:
            break
        nxt = student(input_ids=nxt, past_key_values=cache, use_cache=True).logits[:, -1].argmax(-1, keepdim=True)
    del cache
    return tok.decode(toks, skip_special_tokens=True)


# ---- checks before evaluation (PREREG_DB45 section 6)
def sha_of(row):
    return hashlib.sha256(prompt_of(row).encode("utf-8")).hexdigest()


USED = [(L_, t, SAMPLES[(L_, t)][i]) for i in range(N_PER_TASK) for t in TASKS for L_ in LENGTHS]   # balanced order
shas_ = [sha_of(s_) for _, _, s_ in USED]
assert len(set(shas_)) == len(shas_), "duplicate prompts in the fresh set"
assert not (set(shas_) & DEV_SHAS), "a fresh prompt coincides with a development prompt"
CHK = RESULTS.setdefault("checks", {})
CHK["fresh_prompts"] = len(shas_)

_L, _t, _i = DEV_KEY                                              # one development sample: seed 42, as db42/db43
_dir = f"{DATA_DIR}/dev"
_shim = globals().get("PREPARE_SHIM")
_cmd = [sys.executable] + ([_shim] if _shim else []) + ["prepare.py", "--save_dir", _dir, "--benchmark", "synthetic",
        "--task", _t, "--tokenizer_path", globals().get("TOKENIZER_PATH", MODEL), "--tokenizer_type", "hf",
        "--max_seq_length", str(_L), "--model_template_type", "base", "--num_samples", "10", "--random_seed", "42"]
_r = subprocess.run(_cmd, cwd=f"{RULER_DIR}/scripts/data", env=_env, capture_output=True, text=True)
_dev = [json.loads(l) for l in open(f"{_dir}/{_t}/validation.jsonl", encoding="utf-8")][_i]
assert sha_of(_dev) == DEV_REF["sha256_input"], "development sample differs from db43"
CHK["dev_prompt_identical_to_db43"] = True
_ids = tok(prompt_of(_dev), return_tensors="pt").input_ids.to(DEVICE)
for _a in ("U-unique", "P-unique"):
    _pred = postprocess_pred(greedy(_ids, TOKENS_TO_GENERATE[_t], _a))[:300]
    CHK[f"dev_{_a}"] = {"pred": _pred[:80], "db43": DEV_REF[_a][:80], "same_start": _pred[:40] == DEV_REF[_a][:40]}
_a_logits, _c = prefill(_ids, "U-unique")
del _c
_b_logits, _c = prefill(_ids, "U-sub16")
del _c
CHK["sub16_vs_unique_logit_diff"] = float((_a_logits - _b_logits).abs().max())
del _a_logits, _b_logits
print("checks:", CHK)
save_results()
assert CHK["sub16_vs_unique_logit_diff"] > 1e-6, "sub16 did not change anything: PQConfig.sub is not active"
if not SMOKE:
    assert CHK["dev_U-unique"]["same_start"] and CHK["dev_P-unique"]["same_start"], "control arms do not reproduce db43"
'''.strip()

RUN = r'''
T_LIMIT = globals().get("T_LIMIT_S", 6.0 * 3600)
t0_ = time.time()
REC = RESULTS.setdefault("samples", [])
for L_, t, s_ in USED:
    if time.time() - t0_ > T_LIMIT:
        RESULTS["time_limit_hit"] = True
        break
    ids = tok(prompt_of(s_), return_tensors="pt").input_ids.to(DEVICE)
    rec = {"L": L_, "task": t, "index": s_["index"], "n_tokens": int(ids.shape[1]), "refs": s_["outputs"],
           "sha256_input": sha_of(s_)}
    for arm in ARMS:
        t1 = time.time()
        try:
            pred = postprocess_pred(greedy(ids, TOKENS_TO_GENERATE[t], arm))
            rec[arm] = {"score": METRIC[t]([pred], [s_["outputs"]]) / 100.0, "pred": pred[:300], "sec": time.time() - t1}
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            rec[arm] = {"error": "OOM"}
        except Exception as e:
            traceback.print_exc()
            rec[arm] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    REC.append(rec)
    save_results()
    print(f"[{len(REC)}/{len(USED)}] L={L_} {t} #{s_['index']}: "
          + " | ".join(f"{a} {rec[a].get('score', float('nan')):.2f}" for a in ARMS) + f" ({time.time() - t0_:.0f}s)", flush=True)
print(f"total {time.time() - t0_:.0f}s ->", OUT_JSON)
'''.strip()

_STATS = c42.ANALYSIS.split("AN = {")[0]                  # imports, perm_test, boot_ci, holm of db42

ANALYSIS = _STATS + r'''
MIN_PAIRS, EFFECT, TOL = 40, 0.10, 0.05
AN = {"per_length": {}, "primary": {}, "secondary": {}, "per_task": {}}
for L_ in LENGTHS:
    rows = [r for r in RESULTS["samples"] if r["L"] == L_ and all("score" in r.get(a, {}) for a in ARMS)]
    AN["per_length"][str(L_)] = {"expected": len(TASKS) * N_PER_TASK, "seen": sum(1 for r in RESULTS["samples"] if r["L"] == L_),
                                 "complete": len(rows),
                                 "mean_score": {a: float(np.mean([r[a]["score"] for r in rows])) for a in ARMS} if rows else None}
    if len(rows) < 2:
        continue
    g = [r["task"] for r in rows]
    s = {a: np.array([r[a]["score"] for r in rows]) for a in ARMS}
    for key, pre in (("primary", "U"), ("secondary", "P")):
        d = s[f"{pre}-sub16"] - s[f"{pre}-unique"]
        out = {"mean": float(d.mean()), "ci95": boot_ci(d, g), "n": len(rows),
               "up": int((d > 0).sum()), "down": int((d < 0).sum()), "same": int((d == 0).sum())}
        if key == "primary":
            out["p"] = perm_test(d)[1]
            out["rules_apply"] = len(rows) >= MIN_PAIRS
        AN[key][str(L_)] = out
    AN["per_task"][str(L_)] = {t: {a: float(np.mean([r[a]["score"] for r in rows if r["task"] == t])) for a in ARMS}
                               for t in TASKS if any(r["task"] == t for r in rows)}
P1 = AN["primary"]
rej = holm({L_: r["p"] for L_, r in P1.items()})
for L_, r in P1.items():
    r["holm_reject"] = rej[L_]
Ls = [str(L_) for L_ in LENGTHS]
verdict = "undecided"
if len(Ls) == 2 and all(L_ in P1 for L_ in Ls):        # the rules need both lengths (the smoke has one)
    for a_, b_ in (Ls, Ls[::-1]):
        if P1[a_]["rules_apply"] and P1[a_]["holm_reject"] and P1[a_]["mean"] >= EFFECT and P1[b_]["mean"] >= -TOL:
            verdict = "R1 (sub16 helps)"
    if verdict == "undecided" and all(P1[L_]["rules_apply"] and P1[L_]["ci95"][1] < EFFECT for L_ in Ls):
        verdict = "R0 (no useful help)"
AN["verdict"] = verdict
RESULTS["analysis"] = AN
save_results()
for L_, pl in AN["per_length"].items():
    print(f"\n=== L={L_}: {pl['complete']}/{pl['expected']} complete | " +
          " | ".join(f"{a} {v:.3f}" for a, v in (pl["mean_score"] or {}).items()))
    for key in ("primary", "secondary"):
        r = AN[key].get(L_)
        if r:
            print(f"  {key:9s}: {r['mean']:+.3f} CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] n={r['n']}"
                  + (f" p={r['p']:.4f} holm={r['holm_reject']}" if "p" in r else "") + f" | up/down/same {r['up']}/{r['down']}/{r['same']}")
print("\nVERDICT:", verdict)
'''.rstrip()

SMOKE_MODEL = c43.SMOKE_MODEL.replace("max_position_embeddings=8192", "max_position_embeddings=40960")

SMOKE_VERIFY = r'''
S_ = RESULTS["samples"]
bad = []
if len(S_) != len(LENGTHS) * len(TASKS) * N_PER_TASK:
    bad.append(f"samples {len(S_)}")
for s_ in S_:
    for a in ARMS:
        sc = s_[a].get("score")
        if sc is None or not 0.0 <= sc <= 1.0:
            bad.append(f"score {a} {s_['task']}: {s_[a]}")
for L_ in LENGTHS:
    for key in ("primary", "secondary"):
        if str(L_) not in RESULTS["analysis"][key]:
            bad.append(f"no {key} analysis at {L_}")
if RESULTS["analysis"]["verdict"] != "undecided":
    bad.append("a rule fired on the smoke data")
print("SMOKE:", "OK" if not bad else bad, "| checks:", RESULTS["checks"])
RESULTS["smoke_verdict"] = "OK" if not bad else bad
save_results()
assert not bad, bad
'''.strip()

OUTRO = r"""## Как читать

Правила — `research/PREREG_DB45.md` (раздел 7): первичное сравнение U-sub16 − U-unique, вторичное P-sub16 − P-unique."""


def main():
    args = compose_args(SLUG, extra=[(("--smoke",), {"action": "store_true", "help": "CPU smoke: 4096 x 2, tiny model"})])
    lengths, blocks = ([4096], 2) if args.smoke else (LENGTHS, N_PER_CELL)
    setup = c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA}
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {SEL_TASKS!r}\n", setup, count=1, flags=re.S)
    assert n == 1, "TASKS list not found in the db42 setup cell"
    assert setup.count('"--random_seed", "42"') == 1, "seed argument not found in the db42 setup cell"
    setup = setup.replace('"--random_seed", "42"', '"--random_seed", "43"')
    slug = "ssa2-db-45-subblock-scorer-smoke-v1" if args.smoke and args.slug == SLUG else args.slug
    cells = [
        cell("t45-title", "markdown", "# SSA2-DB db45 — скорер по подблокам (sub16) против UNIQUE, свежий RULER"
             + (" — SMOKE на CPU" if args.smoke else "")),
        cell("t45-pin", "code", PIN),
        cell("t45-boot", "code", BOOT),
        cell("t45-pre", "code", PREAMBLE),
        cell("t45-ref", "code", reference_cell() + ("" if args.smoke else "\n" + GPU_CHECK)),
        cell("t45-ruler", "code", setup),
    ]
    if args.smoke:
        cells.append(cell("t45-smoke-model", "code", SMOKE_MODEL))
    cells += [cell("t45-models", "code", MODELS), cell("t45-run", "code", RUN), cell("t45-analysis", "code", ANALYSIS)]
    if args.smoke:
        cells.append(cell("t45-smoke-verify", "code", SMOKE_VERIFY))
    cells.append(cell("t45-outro", "markdown", OUTRO))
    name = "db45smoke" if args.smoke else "db45"
    meta = write_kernel(name, cells, args.owner, slug, [args.ckpt_dataset], enable_gpu=not args.smoke)
    if not args.smoke:
        meta["machine_shape"] = "NvidiaTeslaT4"
        (HERE / name / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
