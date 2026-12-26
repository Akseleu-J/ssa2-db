"""Compose the db63a2 kernel (research/PREREG_DB63A2.md, ERR-025): the db63a speed bench again, with the far-block decode of
the long-chunk prefill in bounded pieces (2^15 tokens into fp16 buffers), so that 1M fits on cuda:0.

The db63a kernel with three changes:
  - the tiled variants only (T >= 16): plain and C1024-T1 need more than 2.5 h per prompt beyond 256K in db63a (12.3 h and
    6.8 h at 512K), so they cannot change the pick; their db63a reach (256K) stands
  - lengths 64K, 256K, 512K, 1M; the free memory of cuda:0 before each measurement; the traceback of an OOM
  - no agreement run: the db63a agreement (32K, run db63a-20261224T151345Z) is embedded. At 32K the union of the selected
    blocks has at most 2048 blocks = 32768 tokens, one decode piece, so the new code computes exactly what db63a computed

Usage: python compose_db63a2.py [--smoke] [--owner ACCOUNT]
"""
import json
import sys
from pathlib import Path

import compose_db63a as a63

SRC_RUN = "db63a-20261224T151345Z"
SRC_JSON = Path(__file__).resolve().parents[2] / "logs" / "db_mvp" / "kaggle" / SRC_RUN / "db63a_results.json"
a63.SLUG = "ssa2-db-63a2-prefill-speed"
a63.VARIANTS[:] = [("C1024-T16", 1024, 16), ("C1024-T64", 1024, 64), ("C4096-T16", 4096, 16), ("C4096-T64", 4096, 64)]
sub = a63.sub

qa = json.loads(SRC_JSON.read_text(encoding="utf-8"))["prefill_agreement"]
assert [r["task"] for r in qa] == a63.Q_TASKS and all("error" not in r[n] for r in qa for n in ("plain", "C1024-T16", "C4096-T16", "C4096-T64"))

a63.PREFILL = sub(
    a63.PREFILL,
    ('RESULTS["prefill_variants"] = VARIANTS\n',
     'RESULTS["prefill_variants"] = VARIANTS\n'
     f'RESULTS["agreement_source"] = {SRC_RUN!r}\n'
     f'QA[:] = json.loads({json.dumps(qa)!r})   # db63a agreement at 32K (PREREG_DB63A2 s. 4)\n'),
    ('            rec[name] = timed_prefill(variant(configure(lb, "ssa2"), T), NEW, C, CAP_S)\n',
     '            free0 = torch.cuda.mem_get_info(0)[0] if CUDA else None\n'
     '            rec[name] = timed_prefill(variant(configure(lb, "ssa2"), T), NEW, C, CAP_S)\n'
     '            rec[name]["free_before"] = free0\n'),
    ('        except torch.OutOfMemoryError as e:\n            rec[name] = {"error": f"OOM: {str(e)[:160]}"}\n',
     '        except torch.OutOfMemoryError as e:\n            traceback.print_exc()\n'
     '            rec[name] = {"error": f"OOM: {str(e)[:300]}", "free_before": free0}\n'),
    ('            lb = arm_store(', '            free0 = None\n            lb = arm_store('),
    ('# agreement at 32K: the whole prompt through the store, plain prefill first\nfor t in Q_TASKS:',
     '# agreement: reused from db63a (QA above), not run again\nfor t in []:'),
)
a63.ANALYSIS = sub(a63.ANALYSIS, ("# ---- PREREG_DB63A s. 5", "# ---- PREREG_DB63A s. 5 (PREREG_DB63A2 s. 5)"))

_main = a63.main


def main():
    import kernel_common
    orig = kernel_common.write_kernel

    def write_kernel(name, cells, *a, **k):
        name = name.replace("db63a", "db63a2")
        for c in cells:
            src = "".join(c["source"]) if isinstance(c.get("source"), list) else c.get("source", "")
            if "PB_LENGTHS, NEW_TOK, CAP_S, TARGETS = (65536, 262144, 1048576)" in src:
                src = src.replace("(65536, 262144, 1048576)", "(65536, 262144, 524288, 1048576)")
            src = src.replace("# SSA2 db63a —", "# SSA2 db63a2 —").replace("db63a needs the two T4", "db63a2 needs the two T4")
            c["source"] = src.splitlines(keepends=True)
        return orig(name, cells, *a, **k)

    a63.write_kernel = write_kernel
    _main()
    if "--smoke" not in sys.argv:                                     # a63.main sets the shape of its own folder name
        f = kernel_common.HERE / "db63a2" / "kernel-metadata.json"
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    a63.write_kernel = orig


if __name__ == "__main__":
    main()
