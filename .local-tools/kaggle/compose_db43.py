"""Compose the db43 kernel: EXPLORATORY diagnosis of the RULER misses (research/PREREG_DB43.md).

H-tail: the question at the end of a RULER prompt is processed in prefill, where the candidate pool
of a 64-query block is built from the PREVIOUS block's votes (which have not seen the question).
Samples: the db42 prompts (same generator, seed 42; SHA-256 checked against db42b results) of
niah_single_2, niah_multikey_1, niah_multiquery, niah_multivalue at 8K/16K/32K, first 6 indices.
Arms (own greedy loop, fp16, KV cache, 644 keys per query):
  method_loop    prefill through the causal pool base_P32 (control, same loop as the other arms)
  tail_exact     prefill of prompt[:-256] through the pool, the last 256 tokens in ONE call through
                 the cache with exact per-query selection (the decode rule), then decode
  union_prefill  the whole prefill with pool_cap=None (exact per-query selection) = upper bound

Usage: python compose_db43.py [--owner X] [--smoke]
"""
import re

import compose_db42 as c42
from kernel_common import BOOT, PIN, cell, compose_args, preamble, write_kernel

PREAMBLE = preamble("db43-tail-diagnosis", "db43_results.json")
SEL_TASKS = ["niah_single_2", "niah_multikey_1", "niah_multiquery", "niah_multivalue"]

MODELS = r'''
import copy
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from ssa2_db.per_query import PQConfig, UniqueScorer, convert_qwen_to_per_query

SMOKE = globals().get("SMOKE", False)
N_USE, TAIL = (1 if SMOKE else 6), 256
if "teacher" not in globals():
    tok = AutoTokenizer.from_pretrained(MODEL)
    teacher = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, attn_implementation="sdpa").to(DEVICE).eval()
for p_ in teacher.parameters():
    p_.requires_grad_(False)
NL = len(teacher.model.layers)
RESULTS["dtype"] = str(next(teacher.parameters()).dtype)
ARM_CFG = {
    "method_loop": PQConfig(pool_cap=32, per_head=True),
    "tail_exact": PQConfig(pool_cap=32, per_head=True),
    "union_prefill": PQConfig(pool_cap=None, per_head=True, qb_chunk=4),
}
ARMS = list(ARM_CFG)
RESULTS["arms"] = {a: repr(c) for a, c in ARM_CFG.items()}
RESULTS["tail_tokens"] = TAIL
memo = {id(p_): p_ for p_ in teacher.parameters()}
student = convert_qwen_to_per_query(copy.deepcopy(teacher, memo), ARM_CFG["method_loop"],
                                    nn.ModuleList([UniqueScorer() for _ in range(NL)])).eval()


def set_cfg(cfg):
    for l in student.model.layers:
        l.self_attn.pq_cfg, l.self_attn.pq_stats = cfg, {}


@torch.no_grad()
def prefill(ids, arm_or_cfg, tail):
    """Returns (logits of the last prompt token, cache). tail > 0: prompt[:-tail] by the pool, the tail by the exact rule."""
    set_cfg(ARM_CFG[arm_or_cfg] if isinstance(arm_or_cfg, str) else arm_or_cfg)
    cache = DynamicCache()
    if tail:
        student(input_ids=ids[:, :-tail], past_key_values=cache, use_cache=True, logits_to_keep=1)
        out = student(input_ids=ids[:, -tail:], past_key_values=cache, use_cache=True, logits_to_keep=1)
    else:
        out = student(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return out.logits[:, -1], cache


@torch.no_grad()
def greedy(ids, tg, arm):
    logits, cache = prefill(ids, arm, TAIL if arm == "tail_exact" else 0)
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


def kl_last(a, b):
    la, lb = F.log_softmax(a.float(), -1), F.log_softmax(b.float(), -1)
    return float((la.exp() * (la - lb)).sum(-1).mean())


# ---- reference scores of db42 (method, dense) for the same samples + prompt identity
REF = {}
for _h in glob.glob(f"{globals().get('CKPT_ROOT', '/kaggle/input')}/**/db42b_results.json", recursive=True):
    _r = json.load(open(_h))
    if _r.get("kernel") == "db42b-dense-rerun":
        REF = {(s["L"], s["task"], s["index"]): s for s in _r["samples"]}
        RESULTS["ref_source"] = _h
if not SMOKE:
    assert REF, "db42b results not found (kernel source ssa2-db-42b-dense-rerun-v1)"
USED = [(L_, t, s_) for L_ in LENGTHS for t in TASKS for s_ in SAMPLES[(L_, t)][:N_USE]]
n_same = 0
for L_, t, s_ in USED:
    if REF:
        assert hashlib.sha256(prompt_of(s_).encode("utf-8")).hexdigest() == REF[(L_, t, s_["index"])]["sha256_input"], \
            f"prompt differs from db42: {t} L={L_} #{s_['index']}"
        n_same += 1
RESULTS["prompts_identical_to_db42"] = n_same
RESULTS["n_used"] = len(USED)

# ---- checks before evaluation (PREREG_DB43 section 4)
CHK = RESULTS.setdefault("checks", {})
with torch.no_grad():
    _s0 = min(USED, key=lambda u: len(prompt_of(u[2])))[2]
    _ids = tok(prompt_of(_s0), return_tensors="pt").input_ids.to(DEVICE)
    _exact = PQConfig(window=2 ** 20, sink=0, n_select=0)             # exact full causal attention
    set_cfg(_exact)
    _full = student(input_ids=_ids, use_cache=False, logits_to_keep=1).logits[:, -1]
    _split, _c = prefill(_ids, _exact, TAIL)
    CHK["split_vs_full_kl"] = kl_last(_full, _split)
    del _full, _split, _c
    _g, _c = prefill(_ids, "tail_exact", TAIL)
    CHK["tail_exact_path_calls_layer0"] = student.model.layers[0].self_attn.pq_stats.get("decode_steps", 0)
    del _g, _c
    # RULER words the question "What is the special magic ..." for single-answer tasks and
    # "What are all the special magic ..." otherwise; the whole question must lie in the tail
    _Q = re.compile(r"What (?:is|are all) the special magic \w+ for .*? mentioned in the provided text\?", re.S)
    CHK["tail_contains_question"] = all(
        _Q.search(tok.decode(tok(prompt_of(s_), return_tensors="pt").input_ids[0, -TAIL:])) is not None
        for _, _, s_ in USED)
print("checks:", CHK)
assert CHK["split_vs_full_kl"] < 0.01, "prefill + tail through the cache differs from the full forward"
assert CHK["tail_exact_path_calls_layer0"] >= 1, "the tail did not take the exact per-query path"
assert CHK["tail_contains_question"], "the last 256 tokens do not contain the question for some sample"
save_results()
'''.strip()

RUN = r'''
T_LIMIT = globals().get("T_LIMIT_S", 5.0 * 3600)
t0_ = time.time()
REC = RESULTS.setdefault("samples", [])
done = {(r["L"], r["task"], r["index"]) for r in REC}
for L_, t, s_ in USED:
    if (L_, t, s_["index"]) in done or time.time() - t0_ > T_LIMIT:
        continue
    ids = tok(prompt_of(s_), return_tensors="pt").input_ids.to(DEVICE)
    rec = {"L": L_, "task": t, "index": s_["index"], "n_tokens": int(ids.shape[1]), "refs": s_["outputs"],
           "sha256_input": hashlib.sha256(prompt_of(s_).encode("utf-8")).hexdigest()}
    ref = REF.get((L_, t, s_["index"]))
    if ref:
        rec["db42"] = {a: {"score": ref[a]["score"]} for a in ("method", "dense") if "score" in ref.get(a, {})}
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
    print(f"L={L_} {t} #{s_['index']}: " + " | ".join(f"{a} {rec[a].get('score', float('nan')):.2f}" for a in ARMS)
          + (f" | db42 method {rec['db42']['method']['score']:.2f}" if ref and "method" in rec.get("db42", {}) else "")
          + f" ({time.time() - t0_:.0f}s)", flush=True)
print(f"total {time.time() - t0_:.0f}s ->", OUT_JSON)
'''.strip()

ANALYSIS = r'''
import numpy as np

B_BOOT = 10000


def boot_ci(d, groups):
    d, groups = np.asarray(d, dtype=float), np.asarray(groups)
    rng = np.random.default_rng(0)
    idx = {g: np.where(groups == g)[0] for g in np.unique(groups)}
    m = np.empty(B_BOOT)
    for b in range(B_BOOT):
        m[b] = np.concatenate([d[rng.choice(ix, size=ix.size, replace=True)] for ix in idx.values()]).mean()
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


AN = {"per_length": {}, "paired": {}, "per_task": {}}
for L_ in LENGTHS:
    rows = [r for r in RESULTS["samples"] if r["L"] == L_ and all("score" in r.get(a, {}) for a in ARMS)]
    AN["per_length"][str(L_)] = {"seen": sum(1 for r in RESULTS["samples"] if r["L"] == L_), "complete": len(rows),
        "mean_score": {a: float(np.mean([r[a]["score"] for r in rows])) for a in ARMS} if rows else None}
    if not rows:
        continue
    g = [r["task"] for r in rows]
    s = {a: np.array([r[a]["score"] for r in rows]) for a in ARMS}
    P = AN["paired"].setdefault(str(L_), {})
    for a in ("tail_exact", "union_prefill"):
        d = s[a] - s["method_loop"]
        P[f"{a} - method_loop"] = {"mean": float(d.mean()), "ci95": boot_ci(d, g), "n": len(rows)}
    if all("db42" in r and {"method", "dense"} <= set(r["db42"]) for r in rows):
        for a in ARMS:
            ref = np.array([r["db42"]["dense"]["score"] for r in rows])
            P[f"{a} - dense(db42)"] = {"mean": float((s[a] - ref).mean()), "ci95": boot_ci(s[a] - ref, g), "n": len(rows)}
        mref = np.array([r["db42"]["method"]["score"] for r in rows])
        d = s["method_loop"] - mref
        P["method_loop - method(db42, HF generate)"] = {"mean": float(d.mean()), "ci95": boot_ci(d, g), "n": len(rows)}
        AN["per_length"][str(L_)]["mean_score"]["method(db42)"] = float(mref.mean())
        AN["per_length"][str(L_)]["mean_score"]["dense(db42)"] = float(np.mean([r["db42"]["dense"]["score"] for r in rows]))
    AN["per_task"][str(L_)] = {t: {a: float(np.mean([r[a]["score"] for r in rows if r["task"] == t])) for a in ARMS}
                               for t in TASKS if any(r["task"] == t for r in rows)}
RESULTS["analysis"] = AN
save_results()
for L_, pl in AN["per_length"].items():
    print(f"\n=== L={L_}: {pl['complete']}/{pl['seen']} complete | mean " +
          " | ".join(f"{a} {v:.3f}" for a, v in (pl["mean_score"] or {}).items()))
    for k, r in AN["paired"].get(L_, {}).items():
        print(f"  {k:42s}: {r['mean']:+.3f} CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] (n={r['n']})")
    for t, v in AN["per_task"].get(L_, {}).items():
        print(f"    {t:16s}: " + " | ".join(f"{a} {x:.2f}" for a, x in v.items()))
'''.strip()

SMOKE_MODEL = r'''
# SMOKE VARIANT (CPU, no GPU quota): tiny random Qwen2 with the real tokenizer; scores meaningless.
SMOKE = True
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
tok = AutoTokenizer.from_pretrained(MODEL)
torch.manual_seed(0)
teacher = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192)).to(DEVICE).eval()
RESULTS["smoke"] = "tiny random Qwen2 + real tokenizer, CPU; scores meaningless"
'''.strip()

SMOKE_VERIFY = r'''
S_ = RESULTS["samples"]
bad = []
if len(S_) != len(LENGTHS) * len(TASKS) * N_USE:
    bad.append(f"samples {len(S_)}")
for s_ in S_:
    for a in ARMS:
        sc = s_[a].get("score")
        if sc is None or not 0.0 <= sc <= 1.0:
            bad.append(f"score {a} {s_['task']}: {s_[a]}")
for L_ in LENGTHS:
    if "tail_exact - method_loop" not in RESULTS["analysis"]["paired"].get(str(L_), {}):
        bad.append(f"no paired analysis at {L_}")
print("tail path calls (layer 0):", RESULTS["checks"]["tail_exact_path_calls_layer0"], "| split KL", RESULTS["checks"]["split_vs_full_kl"])
print("SMOKE:", "OK" if not bad else bad)
RESULTS["smoke_verdict"] = "OK" if not bad else bad
save_results()
assert not bad, bad
'''.strip()

OUTRO = r"""## Как читать

Правила — `research/PREREG_DB43.md` (разделы 5–6). Разведка: без тестов значимости; решение о следующем шаге по D1–D3."""


def main():
    args = compose_args("ssa2-db-43-tail-diagnosis-v1", extra=[
        (("--smoke",), {"action": "store_true", "help": "CPU smoke variant: 4096 x 2 samples, tiny model"}),
    ])
    lengths, blocks = ([4096], 2) if args.smoke else ([8192, 16384, 32768], 10)
    setup = c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA}
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {SEL_TASKS!r}\n", setup, count=1, flags=re.S)
    assert n == 1, "TASKS list not found in the db42 setup cell"
    if args.smoke:
        slug = "ssa2-db-43-tail-diagnosis-smoke-v1" if args.slug == "ssa2-db-43-tail-diagnosis-v1" else args.slug
    else:
        slug = args.slug
    cells = [
        cell("t43-title", "markdown", "# SSA2-DB db43 — диагностика промахов RULER: пул в хвосте промпта (разведка)"
             + (" — SMOKE на CPU" if args.smoke else "")),
        cell("t43-pin", "code", PIN),
        cell("t43-boot", "code", BOOT),
        cell("t43-pre", "code", PREAMBLE),
        cell("t43-ruler", "code", setup),
    ]
    if args.smoke:
        cells.append(cell("t43-smoke-model", "code", SMOKE_MODEL))
    cells += [cell("t43-models", "code", MODELS), cell("t43-run", "code", RUN), cell("t43-analysis", "code", ANALYSIS)]
    if args.smoke:
        cells.append(cell("t43-smoke-verify", "code", SMOKE_VERIFY))
    cells.append(cell("t43-outro", "markdown", OUTRO))
    write_kernel("db43smoke" if args.smoke else "db43", cells, args.owner, slug, [args.ckpt_dataset],
                 kernel_sources=[] if args.smoke else [f"{args.owner}/ssa2-db-42b-dense-rerun-v1"],
                 enable_gpu=not args.smoke)


if __name__ == "__main__":
    main()
