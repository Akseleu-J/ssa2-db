"""Compose the db63 kernel (roadmap stage E6v, amendments 9-11, research/PREREG_DB63.md): the length scale on
Qwen2.5-7B-Instruct-1M (2 x T4), criteria (1) and (2) at the longest length where exact-all fits the two cards (64K).

The setup of db62 (two cards, audit_two_gpu, the full fit of the all16 code with 8-bit post-RoPE summaries, the checks), with
two more layers on cuda:0 (the HF cache of a 64K dense prefill does not fit cuda:1 next to 24 layers) and a memory rehearsal at
the longest length (the dense prefill plus a placeholder of the exact store on cuda:0).
  RULER  seed 59, 64K: 4 NIAH tasks x 12 = 48 prompts (tasks interleaved), arms
           exact-all   dense HF prefill of the prefix, the exact store read in full (the model)
           ssa2-dense  the same dense prefix ingested into the all16 store, SSA2 for the tail and the answer (the db62 path)
           ssa2        the whole prompt through the all16 store: long-chunk prefill (chunk PCHUNK, tile PTILE, the pick of
                       db63a / db63a2 under PREREG_DB63A s. 5), then the SSA2 decode (the real path)
  no bench (db62 has the decode step at 32K / 1M); lengths beyond exact-all are db64

Usage: python compose_db63.py [--smoke] [--owner ACCOUNT] [--t-limit HOURS] [--chunk C] [--tile T]
"""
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

SLUG, SEED, MODEL = "ssa2-db-63-qwen7b-1m-length", 59, d62.MODEL
LENGTH, PER_TASK, MIN_PAIRS, LAYERS0 = 65536, 12, 40, 6
sub = d62.sub

S = d62.SETUP62
i, j = S.index("ARMS53 = {"), S.index('RESULTS["arms"] = {a: f"store {m}, select')
S = S[:i] + '''ARMS53 = {"exact-all": ("exact", "all", "rot", K_, False), "ssa2-dense": ("all16-s8", "ssa", "rot", KREAD, False),
          "ssa2": ("all16-s8", "ssa", "rot", KREAD, True)}       # ssa2: the whole prompt through the store (long-chunk prefill)
''' + S[j:]
S = sub(S, ('**{f"model.layers.{i}": 0 if i < 4 else 1 for i in range(NL62)}}',
            f'**{{f"model.layers.{{i}}": 0 if i < {LAYERS0} else 1 for i in range(NL62)}}}}   # db63: 64K HF cache on cuda:1'),
        ('            ids_ = torch.randint(0, 1000, (1, 32768), device="cuda:0")\n',
         '            ids_ = torch.randint(0, 1000, (1, max(LENGTHS)), device="cuda:0")    # db63: the longest length\n'
         '            pad_ = torch.empty(max(LENGTHS) * 57344, dtype=torch.uint8, device="cuda:0")   # the exact store there\n'),
        ('            del ids_\n', '            del ids_, pad_\n'))
SETUP63 = S

RUN63 = sub(d62.RUN62,
            ('        real.rstore = configure(st, arm)\n        toks, _ = store_run(real, ids if full else ids[:, P:], CHUNK, ',
             '        real.rstore = configure(st, arm)\n'
             '        st.ptile, st.punion = (PTILE if full else 0), [0, 0, 0]                # db63: long-chunk prefill on the full path\n'
             '        toks, _ = store_run(real, ids if full else ids[:, P:], PCHUNK if full else CHUNK, '),
            ('"hits": list(st.hits)}', '"hits": list(st.hits), "union_frac": st.punion[0] / max(st.punion[1], 1)}'),
            ('    finally:\n        real.rstore = None\n', '    finally:\n        real.rstore = None\n        st.ptile = 0\n'))

ANALYSIS63 = sub(d62.ANALYSIS62, (
    '''PAIRS = [("exact-all", "ssa2"), ("exact-all", "exact-ssa"), ("exact-all", "all16-all"), ("all16-all", "ssa2"), ("exact-ssa", "ssa2"),
         ("ssa2", "layer16-ssa"), ("ssa2", "window")]
HYP = [("ssa2", "layer16-ssa"), ("ssa2", "window")]                                  # tested, Holm over the two''',
    '''PAIRS = [("exact-all", "ssa2"), ("exact-all", "ssa2-dense"), ("ssa2-dense", "ssa2")]
HYP = []                                                                             # db63: no tests, the gate and the scale rule'''),
    ("MIN_PAIRS, TOTAL_LOSS = 84, 0.15", f"MIN_PAIRS, TOTAL_LOSS = {MIN_PAIRS}, 0.15")) + '''
AN["prefill"] = {"chunk": PCHUNK, "tile": PTILE,
                 "sec_ssa2_full": float(np.mean([r["ssa2"]["sec"] for r in rows if "sec" in r.get("ssa2", {})] or [np.nan])),
                 "sec_dense_prefill": float(np.mean([r["prefill_sec"] for r in rows if "prefill_sec" in r] or [np.nan])),
                 "union_frac_ssa2": float(np.mean([r["ssa2"]["union_frac"] for r in rows if "union_frac" in r.get("ssa2", {})] or [np.nan])),
                 "peak_bytes_run": RESULTS.get("peak_bytes_run")}
_ea = AN["mean_score"].get("exact-all")
AN["exact_all_ok"] = bool(_ea is not None and _ea >= 0.5)                     # PLAN_SCALE: else the length is not compared
if not AN["exact_all_ok"] and not AN["verdict"].startswith("not applicable"):
    AN["verdict"] = "exact-all below 0.5 at this length: not compared -> author decides"
    AN["gates"]["ok"] = AN["scale_rule"]["scales"] = False
RESULTS["analysis"] = AN
save_results()
print("PREFILL:", AN["prefill"])
print("FINAL VERDICT:", AN["verdict"], "| scale rule:", AN["scale_rule"])
'''

VERIFY63 = sub(d62.VERIFY62, ('''for L in B53["bench_lengths"]:
    for a in ['ssa2', 'ssa2-shift', 'ssa2-nocache', 'ssa2-nocache-shift']:
        if len(RESULTS["bench"][str(L)][a]["times_s"]) != B53["steps"] * B53["repeats"]:
            bad.append(f"bench {L} {a}")
''', '''if not all(0.0 < s_["ssa2"].get("union_frac", 0) <= 1.0 for s_ in RESULTS["samples"]):
    bad.append("ssa2 union")
'''))


def main():
    smoke = "--smoke" in sys.argv
    arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    owner, t_limit, chunk, tile = arg("--owner", b53.OWNER), arg("--t-limit", 10.5), arg("--chunk", 4096), arg("--tile", 16)
    lengths, blocks = ([4096], 2) if smoke else ([LENGTH], PER_TASK)
    setup = inp.embed_essays(c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA})
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {b58.NIAH!r}\n", setup, count=1, flags=re.S)
    assert n == 1
    setup = sub(setup, ('"--random_seed", "42"', f'"--random_seed", "{SEED}"'), ('MODEL = "Qwen/Qwen2.5-1.5B"', f'MODEL = "{MODEL}"'))
    consts = f"PCHUNK, PTILE = {chunk if not smoke else 1024}, {tile}                 # the prefill pick (PREREG_DB63 s. 4)\n"
    two = d62.AUDIT_DIR.joinpath("audit_two_gpu.py").read_text(encoding="utf-8")
    gpu_check = c45.GPU_CHECK + '\nassert torch.cuda.device_count() >= 2, "db63 needs the two T4 of GPU T4 x2"\nRESULTS["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]\n'
    cells = [cell("t63-title", "markdown", f"# SSA2 db63 — масштаб по длине: {MODEL} на двух T4, RULER 64K, настоящий префилл" + (" — SMOKE на CPU" if smoke else "")),
             cell("t63-pin", "code", 'import os\nos.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")\n' + PIN),
             cell("t63-boot", "code", BOOT), cell("t63-pre", "code", preamble("db63-length", "db63_results.json") + "\n" + LONG_TEXT),
             cell("t63-ref", "code", d62.reference_cell() + ("" if smoke else "\n" + gpu_check + f"\nAUDIT_TWO_GPU = {two!r}\n" + d62.AUDIT2)),
             cell("t63-ruler", "code", setup)]
    if smoke:
        cells += [cell("t63-same", "code", inp.same_prompts([LENGTH], PER_TASK, SEED)), cell("t63-smoke-model", "code", c45.SMOKE_MODEL)]
    run = (f"T_LIMIT_S = {t_limit} * 3600                               # set by compose_db63 --t-limit\n" + RUN63) if not smoke else RUN63
    cells += [cell("t63-setup", "code", SETUP63), cell("t63-chat", "code", d62.CHAT), cell("t63-consts", "code", consts),
              cell("t63-run", "code", run), cell("t63-analysis", "code", ANALYSIS63)]
    if smoke:
        b59.AUDITS[:] = d61.AUDITS + [("audit_two_gpu.py", []), ("audit_prefill.py", [])]
        cells += [cell("t63-smoke-verify", "code", VERIFY63), cell("t63-audits", "code", b59.audit_cell())]
    name = "db63smoke" if smoke else "db63"
    write_kernel(name, cells, owner, SLUG + ("-smoke-v1" if smoke else "-v1"), [], kernel_sources=[c52.ESSAYS_KERNEL] if smoke else [], enable_gpu=not smoke)
    if not smoke:
        f = HERE / name / "kernel-metadata.json"
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"                # Kaggle CLI: 'NvidiaTeslaT4' is GPU T4 x2
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
