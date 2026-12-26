"""Inputs of db59 / db60 that need no private kernel outputs (the kernel must run on any account).

The RULER haystack: niah.py takes the first words of the pinned essays only, so the first HAY_WORDS words (enough for 128K) are
embedded in the notebook. SAME_PROMPTS (smoke run) checks that the real prompts equal those made from the full essay file."""
import base64
import hashlib
import json
import lzma
import re

import compose_db52 as c52
import compose_db54 as b54

HAY_WORDS = 130_000


def haystack():
    """(the first HAY_WORDS words of the pinned essays as they stand in the file, their sha256)"""
    raw = c52.ESSAYS_LOCAL.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == c52.ESSAYS_SHA
    text = json.loads(raw)["text"]
    cut = [m.end() for m, _ in zip(re.finditer(r"\S+\s+", text), range(HAY_WORDS))][-1]
    return text[:cut], hashlib.sha256(text[:cut].encode("utf-8")).hexdigest()


def embed_essays(setup):
    """The db42 setup cell with the embedded haystack instead of a download."""
    text, sha = haystack()
    import os                                                 # ERR-026: preset 9 needs ~0.7 GB; low-memory hosts may set
    preset = int(os.environ.get("SSA2_LZMA_PRESET", 9))        # SSA2_LZMA_PRESET (same text: the sha256 below checks it)
    blob = base64.b85encode(lzma.compress(text.encode("utf-8"), preset=preset | lzma.PRESET_EXTREME)).decode("ascii")
    old = '    _jd = f"{RULER_DIR}/scripts/data/synthetic/json"\n'
    tail = 'print("RULER", RESULTS["ruler"])\n'
    return b54.sub(setup, (old, old + f'''    import base64, lzma
    _hay = lzma.decompress(base64.b85decode("{blob}")).decode("utf-8")
    assert hashlib.sha256(_hay.encode("utf-8")).hexdigest() == "{sha}"
    json.dump({{"text": _hay}}, open(f"{{_jd}}/PaulGrahamEssays.json", "w"))
    RESULTS["haystack"] = {{"words": {HAY_WORDS}, "sha256": "{sha}", "of_file": "{c52.ESSAYS_SHA}"}}
'''), (tail, tail + f'assert RESULTS["ruler"]["essays_chars"] == {len(text)}, "not the embedded haystack"\n'))


SAME_PROMPTS = r'''
# the real prompts of the GPU run, from the embedded words and from the full essay file: they must be the same
import shutil
from concurrent.futures import ThreadPoolExecutor
_full = [p for p in glob.glob("/kaggle/input/**/PaulGrahamEssays.json", recursive=True) if hashlib.sha256(open(p, "rb").read()).hexdigest() == RESULTS["haystack"]["of_file"]]
assert _full, "the full essay file is not attached"
FULL_DIR, SAME_LENGTHS, SAME_N, SAME_SEED = "/tmp/RULER_full", @LENGTHS@, @N@, @SEED@
shutil.copytree(RULER_DIR, FULL_DIR, dirs_exist_ok=True)
shutil.copyfile(_full[0], f"{FULL_DIR}/scripts/data/synthetic/json/PaulGrahamEssays.json")


def _prompts(job):
    root, L_, t = job
    out = f"/tmp/same/{'full' if root == FULL_DIR else 'embedded'}/{L_}"
    r_ = subprocess.run([sys.executable, "prepare.py", "--save_dir", out, "--benchmark", "synthetic", "--task", t, "--tokenizer_path", MODEL, "--tokenizer_type", "hf",
                         "--max_seq_length", str(L_), "--model_template_type", "base", "--num_samples", str(SAME_N), "--random_seed", str(SAME_SEED)],
                        cwd=f"{root}/scripts/data", env=_env, capture_output=True, text=True)
    f = f"{out}/{t}/validation.jsonl"
    assert os.path.exists(f), r_.stdout[-2000:] + r_.stderr[-2000:]
    return [json.loads(l) for l in open(f, encoding="utf-8")]


_jobs = [(root, L_, t) for L_ in SAME_LENGTHS for t in TASKS for root in (RULER_DIR, FULL_DIR)]
with ThreadPoolExecutor(4) as ex_:
    _res = dict(zip(_jobs, ex_.map(_prompts, _jobs)))
_emb = {(L_, t): _res[(RULER_DIR, L_, t)] for L_ in SAME_LENGTHS for t in TASKS}
_sh = [hashlib.sha256(prompt_of(r).encode("utf-8")).hexdigest() for rows in _emb.values() for r in rows]
_old = set().union(*[v for k, v in globals().items() if re.fullmatch(r"SEED\d+_SHA", k)])
RESULTS["same_prompts"] = {"prompts": len(_sh), "distinct": len(set(_sh)), "overlap_old_seeds": len(set(_sh) & _old), "old_seeds": len(_old),
                           "equal": all(rows == _res[(FULL_DIR, *k)] for k, rows in _emb.items()),
                           "max_tokens": {str(k): max(len(tok_check(prompt_of(r))) for r in rows) for k, rows in _emb.items()}}
save_results()
print("same prompts:", RESULTS["same_prompts"], flush=True)
assert RESULTS["same_prompts"]["equal"] and RESULTS["same_prompts"]["distinct"] == len(_sh) == len(_emb) * SAME_N and RESULTS["same_prompts"]["overlap_old_seeds"] == 0
'''.strip()


def same_prompts(lengths, n, seed):
    return SAME_PROMPTS.replace("@LENGTHS@", repr(lengths)).replace("@N@", str(n)).replace("@SEED@", str(seed))
