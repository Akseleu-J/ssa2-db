"""Compose the db60 kernel (roadmap stage E5-4, research/PREREG_DB60.md): the main table of db58 on a second model, Qwen2.5-3B.

Nothing is tuned for the new model: the same recipe fits the codes (all16, layer16, int4) on the pinned PG-19 text inside the kernel,
the same 128 blocks per query head, block 16, window 128, sink 4, 8-bit post-RoPE summaries.
  RULER   seed 55, 32K, dense prefix: 4 NIAH tasks x 24 = 96 prompts, the arms of db58
  bench   decode-step time and peak memory at 32K / 1M: unpacking by a table against shifts, with and without the block cache

The kernel needs no private outputs of other kernels (db59_inputs.py), so it can run on any account.

Usage: python compose_db60.py [--smoke] [--owner ACCOUNT]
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
import compose_db58 as b58
import compose_db59 as b59
import db59_inputs as inp
from kernel_common import BOOT, HERE, LONG_TEXT, PIN, cell, preamble, write_kernel

SLUG, SEED, MODEL = "ssa2-db-60-second-model", 55, "Qwen/Qwen2.5-3B"
DB59 = c50.LOGS / "db59-20261222T015147Z" / "db59_results.json"
LENGTH, PER_TASK, MIN_PAIRS = 32768, 24, 84                     # 84 of 96 = the share of db58 (140 of 160)
sub = b54.sub


def reference_cell():
    seen = sorted({s["sha256_input"] for s in json.loads(DB59.read_text(encoding="utf-8"))["samples"]})
    assert len(seen) == 48
    return b59.reference_cell() + f"\nSEED54_SHA = set({seen!r})"


def between(s, a, b):
    i, j = s.index(a), s.index(b)
    return s[i:j]


S = b58.SETUP58
S, n = re.subn(r"if not SMOKE:  +# the codes are the ones of db57a / db57b: stop here otherwise \(E-069\)\n(    .*\n){3}", "", S)
assert n == 1                                                   # another model: the layer losses of db57a / db57b are no reference
S, n = re.subn(r"if not SMOKE:  +# the same maps as db55 \(they were not saved there\)\n(    .*\n){2}", "", S)
assert n == 1                                                   # nor those of the db55 maps (v1 stopped there: 0.55 off on Qwen2.5-3B)
assert "DB55_LAYER_LOSS[" not in S and "CODE_LAYER_LOSS[" not in S and "CODE_LAYER_LOSS.items" not in S
S = sub(S, ("SEED51_SHA | SEED52_SHA)", "SEED51_SHA | SEED52_SHA | SEED53_SHA | SEED54_SHA)"))
S = S.replace(between(S, "def arm_store(", "def new_store("), between(b59.SETUP59, "def arm_store(", "def new_store("))
S = sub(S, ("real.rstore = None\ndel st_, lt_, sn_, sn2\n", b59.FULL_CHECK + "del st_, lt_, sn_, sn2\n"),
        ('assert all(v < 1e-3 for a in CODES for v in CHK["code_paths"][a].values()), CHK\n',
         'assert all(v < 1e-3 for a in CODES for v in CHK["code_paths"][a].values()), CHK\n'
         'assert all(v["kl"] < 1e-2 for v in CHK["full_paths"].values() if isinstance(v, dict)), CHK\n'))
i, j = S.index("# ---- the trained 8x maps of db51"), S.index("from ssa2_db.latent_train import Consts")
S = S[:i] + S[j:]
S = sub(S, ("del MAPS55\n", 'B8 = MAPS55["lat8"][0]                                       # the latent mode is only checked here, not measured\ndel MAPS55\n'))
SETUP60 = S

ANALYSIS60 = sub(b58.ANALYSIS58, ("MIN_PAIRS, TOTAL_LOSS = 140, 0.15", f"MIN_PAIRS, TOTAL_LOSS = {MIN_PAIRS}, 0.15"),
                 ('"SSA2 within 0.15 -> E5-3"', '"SSA2 within 0.15 -> E6"'))
VERIFY60 = sub(b58.VERIFY58, (f"for a in {list(b58.BSTORE)!r}:", f"for a in {list(b59.BSTORE)!r}:"),
               ("bad = []\n", '''bad = []
if any(v["kl"] > 1e-6 or v["tokens_equal"] != B53["gen_check"] for v in CHK["full_paths"].values() if isinstance(v, dict)):
    bad.append(f"full paths {CHK['full_paths']}")
'''))
KERNEL = [("setup", SETUP60), ("bench", b59.BENCH59), ("run", b58.RUN58), ("analysis", ANALYSIS60)]


def main():
    smoke = "--smoke" in sys.argv
    owner = sys.argv[sys.argv.index("--owner") + 1] if "--owner" in sys.argv else b53.OWNER
    lengths, blocks = ([4096], 2) if smoke else ([LENGTH], PER_TASK)
    setup = inp.embed_essays(c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA})
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {b58.NIAH!r}\n", setup, count=1, flags=re.S)
    assert n == 1
    setup = sub(setup, ('"--random_seed", "42"', f'"--random_seed", "{SEED}"'), ('MODEL = "Qwen/Qwen2.5-1.5B"', f'MODEL = "{MODEL}"'))
    cells = [cell("t60-title", "markdown", "# SSA2 db60 — вторая модель: Qwen2.5-3B, RULER 32K" + (" — SMOKE на CPU" if smoke else "")),
             cell("t60-pin", "code", PIN), cell("t60-boot", "code", BOOT), cell("t60-pre", "code", preamble("db60-second-model", "db60_results.json") + "\n" + LONG_TEXT),
             cell("t60-ref", "code", reference_cell() + ("" if smoke else "\n" + c45.GPU_CHECK)), cell("t60-ruler", "code", setup)]
    if smoke:
        cells += [cell("t60-same", "code", inp.same_prompts([LENGTH], PER_TASK, SEED)), cell("t60-smoke-model", "code", c45.SMOKE_MODEL)]
    cells += [cell(f"t60-{n_}", "code", s) for n_, s in KERNEL]
    if smoke:
        cells += [cell("t60-smoke-verify", "code", VERIFY60), cell("t60-audits", "code", b59.audit_cell())]
    name = "db60smoke" if smoke else "db60"
    write_kernel(name, cells, owner, SLUG + ("-smoke-v1" if smoke else "-v1"), [], kernel_sources=[c52.ESSAYS_KERNEL] if smoke else [], enable_gpu=not smoke)
    if not smoke:
        f = HERE / name / "kernel-metadata.json"
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
