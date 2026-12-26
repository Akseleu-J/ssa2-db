"""Compose the db42 kernel: RULER synthetic tasks with generation (research/PREREG_DB42.md).

Data: official NVIDIA RULER (pinned commit), scripts/data/prepare.py, base template, HF tokenizer of
Qwen2.5-1.5B, seed 42, 11 synthetic tasks (no QA), 10 samples per task, 4K/8K/16K/32K.
Arms (fp16 weights, same inputs): dense (HF SDPA + KV cache), method (base_P32 prefill + per-query
decode), w640+sink and w1152+sink (window + sink, true positions). Greedy generation with RULER's
tokens_to_generate; RULER postprocess_pred + string_match_all (imported from the RULER repo).
Analysis: T1 method - w640 sign-flip permutation test (Holm over lengths); T2 method - dense and
T3 method - w1152 as task-stratified bootstrap 95% CIs.

Usage: python compose_db42.py [--owner X] [--lengths 4096,8192,16384,32768] [--blocks 10]
"""
import hashlib

from kernel_common import BOOT, PIN, cell, compose_args, preamble, write_kernel

BOOT_SHA = hashlib.sha256(BOOT.encode("utf-8")).hexdigest()
PREAMBLE = preamble("db42-ruler", "db42_results.json")

SETUP_TMPL = r'''
import subprocess, hashlib, glob, os, sys, json, time
LENGTHS, N_PER_TASK = %(lengths)s, %(blocks)d
RULER_COMMIT = "db43f92ff634bbce1c33d1fb15858aec4bba509a"
MODEL = "Qwen/Qwen2.5-1.5B"
TASKS = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2",
         "niah_multikey_3", "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe"]
RESULTS["boot_sha256"] = "%(boot_sha)s"
RESULTS["ssa2_db_files_sha256"] = {os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest()
                                   for f in sorted(glob.glob("/content/ssa2_db/*.py"))}
RULER_DIR = globals().get("RULER_DIR", "/kaggle/working/RULER")
DATA_DIR = globals().get("DATA_DIR", "/kaggle/working/ruler_data")
if not globals().get("SKIP_NET_SETUP", False):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wonderwords==2.2.0", "nltk==3.9.1",
                    "html2text==2024.2.26", "beautifulsoup4==4.12.3", "tenacity==9.0.0"], check=True)
    import nltk
    for _r in ("punkt", "punkt_tab"):
        nltk.download(_r, quiet=True)
    if not os.path.isdir(RULER_DIR):
        subprocess.run(["git", "clone", "-q", "https://github.com/NVIDIA/RULER.git", RULER_DIR], check=True)
    subprocess.run(["git", "-C", RULER_DIR, "checkout", "-q", RULER_COMMIT], check=True)
    # Git LFS objects (english_words.json): no git-lfs on Kaggle -> fetch the pinned media and
    # verify it against the pointer's sha256 and size
    import urllib.request
    for _p in glob.glob(f"{RULER_DIR}/**/*.json*", recursive=True):
        _head_ = open(_p, "rb").read(200)
        if not _head_.startswith(b"version https://git-lfs"):
            continue
        _ptr = dict(l.split(" ", 1) for l in open(_p, encoding="utf-8").read().splitlines() if " " in l)
        _oid, _size = _ptr["oid"].split(":", 1)[1].strip(), int(_ptr["size"])
        _rel = os.path.relpath(_p, RULER_DIR).replace(os.sep, "/")
        _blob = urllib.request.urlopen(f"https://media.githubusercontent.com/media/NVIDIA/RULER/{RULER_COMMIT}/{_rel}").read()
        assert len(_blob) == _size and hashlib.sha256(_blob).hexdigest() == _oid, f"LFS object mismatch: {_rel}"
        open(_p, "wb").write(_blob)
        RESULTS.setdefault("ruler_lfs", {})[_rel] = _oid
        print("LFS object fetched and verified:", _rel, _oid[:16])
    _jd = f"{RULER_DIR}/scripts/data/synthetic/json"
    if not os.path.exists(f"{_jd}/PaulGrahamEssays.json"):
        subprocess.run([sys.executable, "download_paulgraham_essay.py"], cwd=_jd, check=True)
_lfs_left = [f for f in glob.glob(f"{RULER_DIR}/**/*.json*", recursive=True)
             if open(f, "rb").read(40).startswith(b"version https://git-lfs")]
assert not _lfs_left, f"unresolved Git LFS pointers: {_lfs_left}"
_head = subprocess.run(["git", "-C", RULER_DIR, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
assert _head == RULER_COMMIT, f"RULER at {_head}, expected {RULER_COMMIT}"
_essay = f"{RULER_DIR}/scripts/data/synthetic/json/PaulGrahamEssays.json"
RESULTS["ruler"] = {"commit": _head, "essays_sha256": hashlib.sha256(open(_essay, "rb").read()).hexdigest(),
                    "essays_chars": len(json.load(open(_essay))["text"])}
print("RULER", RESULTS["ruler"])

import yaml, importlib.util
_cfg = yaml.safe_load(open(f"{RULER_DIR}/scripts/synthetic.yaml"))
_spec = importlib.util.spec_from_file_location("ruler_data_constants", f"{RULER_DIR}/scripts/data/synthetic/constants.py")
_dc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_dc)
_spec = importlib.util.spec_from_file_location("ruler_eval_constants", f"{RULER_DIR}/scripts/eval/synthetic/constants.py")
_ec = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_ec)
TOKENS_TO_GENERATE = {t: _dc.TASKS[_cfg[t]["task"]]["tokens_to_generate"] for t in TASKS}
METRIC = {t: _ec.TASKS[_cfg[t]["task"]]["metric_fn"] for t in TASKS}


def postprocess_pred(predict_str):                 # RULER scripts/eval/evaluate.py, verbatim logic
    predict_str = predict_str.strip()
    np_pattern = re.compile(r"[\x00-\x1f]")
    return np_pattern.sub("\n", predict_str).strip()


import re
from transformers import AutoTokenizer as _AT
_tok_check = _AT.from_pretrained(globals().get("TOKENIZER_PATH", MODEL))
tok_check = lambda s_: _tok_check(s_)["input_ids"]
def prompt_of(row):                               # RULER scripts/pred/call_api.py: input + answer_prefix
    return row["input"] + row.get("answer_prefix", "")


_env = dict(os.environ, PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
SAMPLES = {}
for L_ in LENGTHS:
    for t in TASKS:
        out = f"{DATA_DIR}/{L_}"
        _shim = globals().get("PREPARE_SHIM")             # local Windows smoke only (cmd.exe cuts multi-line args)
        cmd = [sys.executable] + ([_shim] if _shim else []) + ["prepare.py", "--save_dir", out, "--benchmark", "synthetic", "--task", t,
               "--tokenizer_path", globals().get("TOKENIZER_PATH", MODEL), "--tokenizer_type", "hf",
               "--max_seq_length", str(L_), "--model_template_type", "base", "--num_samples", str(N_PER_TASK),
               "--random_seed", "42"]
        r_ = subprocess.run(cmd, cwd=f"{RULER_DIR}/scripts/data", env=_env, capture_output=True, text=True)
        _f = f"{out}/{t}/validation.jsonl"
        if r_.returncode != 0 or not os.path.exists(_f):  # prepare.py prints child errors and still exits 0
            print(r_.stdout[-3000:], r_.stderr[-3000:])
            raise RuntimeError(f"RULER prepare failed: {t} L={L_}")
        rows = [json.loads(l) for l in open(_f, encoding="utf-8")]
        assert len(rows) == N_PER_TASK, (t, L_, len(rows))
        for _r in rows:                                   # no silently truncated or unformatted input
            _n = len(tok_check(prompt_of(_r)))
            _tg = TOKENS_TO_GENERATE[t]
            assert 0.7 * (L_ - _tg) <= _n <= L_, f"{t} L={L_}: input has {_n} tokens"
            assert "{context}" not in _r["input"] and "{query}" not in _r["input"], f"{t}: unformatted template"
        SAMPLES[(L_, t)] = rows
print("RULER samples:", {f"{L_}/{t}": len(v) for (L_, t), v in SAMPLES.items()})
'''

MODELS = r'''
import copy, types
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from ssa2_db.per_query import PQConfig, UniqueScorer, convert_qwen_to_per_query

if "teacher" not in globals():
    tok = AutoTokenizer.from_pretrained(MODEL)
    teacher = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, attn_implementation="sdpa").to(DEVICE).eval()
for p_ in teacher.parameters():
    p_.requires_grad_(False)
NL = len(teacher.model.layers)
ARM_CFG = {   # frozen method = base_P32 (PREREG_DB41 section 2 / PREREG_DB42 section 3)
    "method": PQConfig(pool_cap=32, per_head=True),
    "w640+sink": PQConfig(window=640, sink=4, n_select=0),
    "w1152+sink": PQConfig(window=1152, sink=4, n_select=0),
}
ARMS = ["dense"] + list(ARM_CFG)
memo = {id(p_): p_ for p_ in teacher.parameters()}
student = convert_qwen_to_per_query(copy.deepcopy(teacher, memo), ARM_CFG["method"], nn.ModuleList([UniqueScorer() for _ in range(NL)]))
student.eval()
RESULTS["method_config"] = repr(ARM_CFG["method"])
RESULTS["arms"] = {a: repr(c) for a, c in ARM_CFG.items()}
RESULTS["dtype"] = str(next(teacher.parameters()).dtype)


def set_arm(cfg):
    for l in student.model.layers:
        l.self_attn.pq_cfg, l.self_attn.pq_stats = cfg, {}


def generate(arm, ids, tg):
    gc = GenerationConfig(do_sample=False, max_new_tokens=tg, eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id)
    m = teacher if arm == "dense" else student
    if arm != "dense":
        set_arm(ARM_CFG[arm])
    out = m.generate(ids, generation_config=gc, use_cache=True)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def kl_last(a, b):
    la, lb = F.log_softmax(a.float(), -1), F.log_softmax(b.float(), -1)
    return float((la.exp() * (la - lb)).sum(-1).mean())


# ---- checks before evaluation (PREREG_DB42 section 4)
CHK = RESULTS.setdefault("checks", {})
_s4 = SAMPLES[(LENGTHS[0], "niah_single_2")][0]
_ids4 = tok(prompt_of(_s4), return_tensors="pt").input_ids.to(DEVICE)
with torch.no_grad():
    _ld = teacher(input_ids=_ids4, use_cache=False, logits_to_keep=64).logits[0]
    if not globals().get("SKIP_FP32_CHECK", False):
        _t32 = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32, attn_implementation="sdpa").to(DEVICE).eval()
        CHK["fp32_vs_fp16_kl"] = kl_last(_t32(input_ids=_ids4, use_cache=False, logits_to_keep=64).logits[0], _ld)
        del _t32
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    set_arm(PQConfig(window=_ids4.shape[1] + 64))
    CHK["method_fullwindow_vs_dense_kl"] = kl_last(_ld, student(input_ids=_ids4, use_cache=False, logits_to_keep=64).logits[0])
    _sL = SAMPLES[(LENGTHS[-1], "niah_single_1")][0]
    _idsL = tok(prompt_of(_sL), return_tensors="pt").input_ids.to(DEVICE)
    CHK["dense_finite_at_max_length"] = bool(torch.isfinite(teacher(input_ids=_idsL, use_cache=False, logits_to_keep=1).logits).all())
    _p = generate("method", _ids4, 4)
    CHK["method_decode_steps_layer0"] = student.model.layers[0].self_attn.pq_stats.get("decode_steps", 0)
_toy = [(METRIC["niah_multivalue"](["The numbers are 123, 456"], [["123", "456"]]), 100.0),
        (METRIC["niah_multivalue"](["only 123"], [["123", "456"]]), 50.0),
        (METRIC["vt"](["X1 X2"], [["x1", "x3"]]), 50.0)]
CHK["metric_toy"] = [a for a, _ in _toy]
print("checks:", CHK)
assert CHK.get("fp32_vs_fp16_kl", 0.0) < 0.01, "fp16 differs from fp32"
assert CHK["method_fullwindow_vs_dense_kl"] < 0.01, "method with a full window differs from dense"
assert CHK["dense_finite_at_max_length"], "non-finite dense logits at the longest length"
assert CHK["method_decode_steps_layer0"] >= 3, "decode path of the method was not used"
assert all(abs(a - b) < 1e-9 for a, b in _toy), "RULER metric toy check failed"
del _ld, _ids4, _idsL
save_results()
'''.strip()

RUN = r'''
T_LIMIT = globals().get("T_LIMIT_S", 11.0 * 3600)
t0_ = time.time()
REC = RESULTS.setdefault("samples", [])
done = {(r["L"], r["task"], r["index"]) for r in REC}
stop = False
for L_ in LENGTHS:
    for t in TASKS:
        for s_ in SAMPLES[(L_, t)]:
            if (L_, t, s_["index"]) in done:
                continue
            if time.time() - t0_ > T_LIMIT:
                stop = True
                break
            ids = tok(prompt_of(s_), return_tensors="pt").input_ids.to(DEVICE)
            rec = {"L": L_, "task": t, "index": s_["index"], "n_tokens": int(ids.shape[1]), "refs": s_["outputs"],
                   "sha256_input": hashlib.sha256(prompt_of(s_).encode("utf-8")).hexdigest(),
                   "answer_prefix": s_.get("answer_prefix", "")[:200]}
            for arm in ARMS:
                t1 = time.time()
                try:
                    with torch.no_grad():
                        pred = postprocess_pred(generate(arm, ids, TOKENS_TO_GENERATE[t]))
                    rec[arm] = {"score": METRIC[t]([pred], [s_["outputs"]]) / 100.0, "pred": pred[:300],
                                "sec": time.time() - t1}
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    rec[arm] = {"error": "OOM"}
                except Exception as e:
                    traceback.print_exc()
                    rec[arm] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            REC.append(rec)
            save_results()
        if stop:
            break
        print(f"L={L_} {t}: " + " | ".join(
            f"{a} {sum(r[a].get('score', 0) for r in REC if r['L'] == L_ and r['task'] == t) / max(1, sum(1 for r in REC if r['L'] == L_ and r['task'] == t)):.2f}"
            for a in ARMS) + f" ({time.time() - t0_:.0f}s)", flush=True)
    if stop:
        break
RESULTS["stopped_by_time_limit"] = stop
save_results()
print(f"total {time.time() - t0_:.0f}s ->", OUT_JSON)
'''.strip()

ANALYSIS = r'''
import numpy as np

ALPHA, B_PERM, B_BOOT = 0.05, 10000, 10000


def perm_test(d):
    d = np.asarray(d, dtype=float)
    obs = d.mean()
    rng = np.random.default_rng(0)
    flips = rng.choice(np.array([-1.0, 1.0]), size=(B_PERM, d.size))
    pm = (flips * d).mean(axis=1)
    return float(obs), float((np.sum(np.abs(pm) >= abs(obs) - 1e-12) + 1) / (B_PERM + 1))


def boot_ci(d, groups):
    d, groups = np.asarray(d, dtype=float), np.asarray(groups)
    rng = np.random.default_rng(0)
    idx = {g: np.where(groups == g)[0] for g in np.unique(groups)}
    means = np.empty(B_BOOT)
    for b in range(B_BOOT):
        means[b] = np.concatenate([d[rng.choice(ix, size=ix.size, replace=True)] for ix in idx.values()]).mean()
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def holm(pvals):
    order = sorted(pvals, key=lambda k: pvals[k])
    rej, m, stop_ = {}, len(order), False
    for j, k in enumerate(order):
        stop_ = stop_ or pvals[k] > ALPHA / (m - j)
        rej[k] = not stop_
    return rej


AN = {"per_length": {}, "T1": {}, "T2": {}, "T3": {}, "per_task": {}}
for L_ in LENGTHS:
    rows = [r for r in RESULTS["samples"] if r["L"] == L_ and all("score" in r.get(a, {}) for a in ARMS)]
    n_all = sum(1 for r in RESULTS["samples"] if r["L"] == L_)
    AN["per_length"][str(L_)] = {"expected": len(TASKS) * N_PER_TASK, "seen": n_all, "complete": len(rows),
                                 "mean_score": {a: float(np.mean([r[a]["score"] for r in rows])) if rows else None for a in ARMS}}
    if len(rows) < 2:
        continue
    g = [r["task"] for r in rows]
    s = {a: np.array([r[a]["score"] for r in rows]) for a in ARMS}
    obs, p = perm_test(s["method"] - s["w640+sink"])
    AN["T1"][str(L_)] = {"mean": obs, "p": p, "ci95": boot_ci(s["method"] - s["w640+sink"], g), "n": len(rows)}
    for H, other in (("T2", "dense"), ("T3", "w1152+sink")):
        d = s["method"] - s[other]
        ci = boot_ci(d, g)
        AN[H][str(L_)] = {"mean": float(d.mean()), "ci95": ci, "n": len(rows), "excludes_zero": ci[0] > 0 or ci[1] < 0}
    AN["per_task"][str(L_)] = {t: {a: float(np.mean([r[a]["score"] for r in rows if r["task"] == t])) for a in ARMS}
                               for t in TASKS if any(r["task"] == t for r in rows)}
rej = holm({L_: r["p"] for L_, r in AN["T1"].items()})
for L_, r in AN["T1"].items():
    r["holm_reject"] = rej[L_]
    r["confirmed"] = bool(rej[L_] and r["mean"] > 0)
RESULTS["analysis"] = AN
save_results()
for L_, pl in AN["per_length"].items():
    print(f"\n=== RULER L={L_}: {pl['complete']}/{pl['expected']} complete samples | mean score " +
          " | ".join(f"{a} {v:.3f}" for a, v in pl["mean_score"].items() if v is not None))
    if L_ in AN["T1"]:
        r = AN["T1"][L_]
        print(f"  T1 method - w640+sink: {r['mean']:+.3f} (perm p {r['p']:.4f}, CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]) "
              f"| Holm reject {r['holm_reject']} | confirmed {r['confirmed']}")
        for H, nm in (("T2", "method - dense"), ("T3", "method - w1152+sink")):
            r = AN[H][L_]
            print(f"  {H} {nm}: {r['mean']:+.3f} CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] excludes 0: {r['excludes_zero']}")
'''.strip()

OUTRO = r"""## Как читать

Правила — `research/PREREG_DB42.md` (раздел 5). Вердикт выносит отдельный оценщик по `db42_results.json`."""


SMOKE_MODEL = r'''
# SMOKE VARIANT (CPU, no GPU quota): tiny random Qwen2 with the real tokenizer; scores meaningless.
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
tok = AutoTokenizer.from_pretrained(MODEL)
torch.manual_seed(0)
teacher = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192)).to(DEVICE).eval()
SKIP_FP32_CHECK = True
RESULTS["smoke"] = "tiny random Qwen2 + real tokenizer, CPU; scores meaningless"
'''.strip()

SMOKE_VERIFY = r'''
S_ = RESULTS["samples"]
bad = []
if len(S_) != len(LENGTHS) * len(TASKS) * N_PER_TASK:
    bad.append(f"samples {len(S_)}")
for s_ in S_:
    if not s_["answer_prefix"]:
        bad.append(f"no answer_prefix {s_['task']}")
    for a in ARMS:
        sc = s_[a].get("score")
        if sc is None or not 0.0 <= sc <= 1.0:
            bad.append(f"score {a} {s_['task']}: {s_[a]}")
        elif len(s_[a]["pred"]) < 300:
            ref = sum(1.0 if x.lower() in s_[a]["pred"].lower() else 0.0 for x in s_["refs"]) / len(s_["refs"])
            if abs(ref - sc) > 1e-9:
                bad.append(f"metric mismatch {a} {s_['task']}")
for L_ in LENGTHS:
    if str(L_) not in RESULTS["analysis"]["T1"]:
        bad.append(f"no T1 at {L_}")
print("token lengths:", sorted({(s_["task"], s_["n_tokens"]) for s_ in S_})[:30])
print("SMOKE:", "OK" if not bad else bad)
RESULTS["smoke_verdict"] = "OK" if not bad else bad
save_results()
assert not bad, bad
'''.strip()


def main():
    args = compose_args("ssa2-db-42-ruler-v1", extra=[
        (("--lengths",), {"default": "4096,8192,16384,32768"}),
        (("--blocks",), {"type": int, "default": 10}),
        (("--smoke",), {"action": "store_true", "help": "CPU smoke variant: 4096 x 2 samples, tiny model"}),
    ])
    if args.smoke:
        args.lengths, args.blocks = "4096", 2
        if args.slug == "ssa2-db-42-ruler-v1":
            args.slug = "ssa2-db-42-ruler-smoke-v1"
    setup = SETUP_TMPL % {"lengths": [int(x) for x in args.lengths.split(",")], "blocks": args.blocks, "boot_sha": BOOT_SHA}
    cells = [
        cell("t42-title", "markdown", "# SSA2-DB db42 — RULER (синтетические задачи, генерация)"
             + (" — SMOKE на CPU (маленькая случайная модель)" if args.smoke else "")),
        cell("t42-pin", "code", PIN),
        cell("t42-boot", "code", BOOT),
        cell("t42-pre", "code", PREAMBLE),
        cell("t42-ruler", "code", setup),
    ]
    if args.smoke:
        cells.append(cell("t42-smoke-model", "code", SMOKE_MODEL))
    cells += [
        cell("t42-models", "code", MODELS),
        cell("t42-run", "code", RUN),
        cell("t42-analysis", "code", ANALYSIS),
    ]
    if args.smoke:
        cells.append(cell("t42-smoke-verify", "code", SMOKE_VERIFY))
    cells.append(cell("t42-outro", "markdown", OUTRO))
    write_kernel("db42smoke" if args.smoke else "db42", cells, args.owner, args.slug, [args.ckpt_dataset],
                 enable_gpu=not args.smoke)


if __name__ == "__main__":
    main()
