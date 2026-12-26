"""Compose the db63a kernel (PLAN_E6 s. 4 item 2a, amendment 10, research/PREREG_DB63A.md): the speed of the long-chunk prefill
through the store on Qwen2.5-7B-Instruct-1M (2 x T4), before PREREG_DB63.

The setup of db62 (two cards, audit_two_gpu, the all16 code with 8-bit post-RoPE summaries, the checks) with a smaller fit
(3 + 3 books instead of 12 + 12: the code serves the timing only, it is not the code of any table).
  speed     the 32K store of a real book tiled to L in {64K, 256K, 1M} (fixture positions, real code and summaries); the next
            4096 tokens through the store with each prefill variant (chunk C, tile T); time per token, peak memory, union size;
            each measurement stops after CAP_S seconds
  agreement (all 4 NIAH tasks are generated, as the db62 setup expects) 2 RULER prompts (seed 58, 32K), the whole prompt through the store with the plain prefill (C = 128, the SSA2
            rule) and with the long-chunk variants: answer, score, KL of the last prefill logits to the plain one, prefill time
  analysis  per variant the time per token a + b L (least squares over the lengths), the prefill time to L = a L + b L^2 / 2;
            the rule of PREREG_DB63A s. 5 picks the variant and the largest length for db63

Usage: python compose_db63a.py [--smoke] [--owner ACCOUNT]
"""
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
from kernel_common import BOOT, LONG_TEXT, PIN, cell, preamble, write_kernel

SLUG, SEED = "ssa2-db-63a-prefill-speed", 58
sub = d62.sub
VARIANTS = [("plain", 128, 0), ("C1024-T1", 1024, 1), ("C1024-T16", 1024, 16), ("C1024-T64", 1024, 64),
            ("C4096-T16", 4096, 16), ("C4096-T64", 4096, 64)]
Q_TASKS = ["niah_multikey_1", "niah_multivalue"]
BUDGET_H, KL_MAX = 2.5, 0.1                                     # PREREG_DB63A s. 5

SETUP = sub(d62.SETUP62, ("FIT = dict(T=8192, n_plain=12, n_mixed=12,", "FIT = dict(T=8192, n_plain=3, n_mixed=3,   # db63a: timing only\n   "))

PREFILL = r'''
# ---- db63a (PREREG_DB63A): prefill speed through the store and agreement with the plain prefill
T_LIMIT = globals().get("T_LIMIT_S", 3 * 3600)
PB = RESULTS.setdefault("prefill_bench", {})
QA = RESULTS.setdefault("prefill_agreement", [])
RESULTS["prefill_variants"] = VARIANTS
RESULTS["time_limit_hit"] = False


class Rows:
    def __init__(self):
        self.k, self.v = [], []

    def ingest(self, k, v):
        self.k.append(k.cpu())
        self.v.append(v.cpu())


def variant(st, T):
    st.ptile, st.punion = T, [0, 0, 0]
    return st


def sync():
    if CUDA:
        torch.cuda.synchronize()


def timed_prefill(st, ids, C, cap_s):
    """Chunks of C tokens of ids through the store, timed one by one; stops after cap_s seconds."""
    real.rstore, times, done = st, [], 0
    if CUDA:
        torch.cuda.reset_peak_memory_stats()
    for s in range(0, ids.shape[1], C):
        sync()
        t1 = time.perf_counter()
        lg = store_forward(real, ids[:, s:s + C])
        sync()
        times.append(time.perf_counter() - t1)
        done += min(C, ids.shape[1] - s)
        assert bool(torch.isfinite(lg).all()), "non-finite logits"
        if sum(times) > cap_s:
            break
    real.rstore = None
    u = st.punion
    return {"tokens": done, "sec": sum(times), "sec_per_ktok": 1000 * sum(times) / done, "chunk_s": [round(x, 4) for x in times[:64]],
            "peak_bytes": torch.cuda.max_memory_allocated() if CUDA else None,
            "union_frac": u[0] / max(u[1], 1), "union_blocks_per_call": u[0] / max(u[2], 1)}


book_rows = Rows()
dense_prefill_ingest(teacher, BOOK, [book_rows], B53["prefill_chunk"])
free_memory()
NEW = BOOK[:, :NEW_TOK]
for L in PB_LENGTHS:
    rec = PB.setdefault(str(L), {})
    for name, C, T in VARIANTS:
        if time.time() - T0_FIT > T_LIMIT:
            RESULTS["time_limit_hit"] = True
            break
        lb = None
        try:
            free_memory()
            lb = arm_store("all16-s8-shift", L + NEW_TOK + 8)
            for k_, v_ in zip(book_rows.k, book_rows.v):
                lb.ingest(k_.to(DEVICE), v_.to(DEVICE))
            if L > lb.committed:
                lb.tile_to(L)
            free_memory()
            rec[name] = timed_prefill(variant(configure(lb, "ssa2"), T), NEW, C, CAP_S)
        except torch.OutOfMemoryError as e:
            rec[name] = {"error": f"OOM: {str(e)[:160]}"}
        except Exception as e:
            traceback.print_exc()
            rec[name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        real.rstore = lb = None
        free_memory()
        r_ = rec[name]
        print(f"[prefill] L={L} {name}: " + (f"{r_['sec_per_ktok']:.2f} s / 1K tokens ({r_['tokens']} tokens), peak {(r_['peak_bytes'] or 0) / 2**30:.2f} GiB, "
                                              f"union {r_['union_frac']:.3f} of the store" if "error" not in r_ else r_["error"]) + f" ({time.time() - T0_FIT:.0f}s)", flush=True)
        save_results()
del book_rows
free_memory()

# agreement at 32K: the whole prompt through the store, plain prefill first
for t in Q_TASKS:
    if time.time() - T0_FIT > T_LIMIT:
        RESULTS["time_limit_hit"] = True
        break
    s_ = SAMPLES[(LENGTHS[0], t)][0]
    ids = tok(chat_of(s_), return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    rec = {"task": t, "index": s_["index"], "refs": s_["outputs"], "sha256_input": sha_of(s_), "n_tokens": int(ids.shape[1])}
    QA.append(rec)
    first = {}
    for name, C, T in VARIANTS:
        if name not in Q_VARIANTS:
            continue
        st = None
        try:
            free_memory()
            st = variant(configure(arm_store("all16-s8-shift", ids.shape[1] + TOKENS_TO_GENERATE[t] + 2 * C), "ssa2"), T)
            real.rstore = st
            sync()
            t1 = time.time()
            n_ = (ids.shape[1] - 1) // C * C
            for s in range(0, n_, C):
                store_forward(real, ids[:, s:s + C])
            toks, lg = store_run(real, ids[:, n_:], C, TOKENS_TO_GENERATE[t], tok.eos_token_id)
            sync()
            pred = postprocess_pred(tok.decode(toks, skip_special_tokens=True))[:300]
            first[name] = (lg, toks)
            rec[name] = {"score": METRIC[t]([pred], [s_["outputs"]]) / 100.0, "pred": pred, "sec": time.time() - t1, "union_frac": st.punion[0] / max(st.punion[1], 1)}
            if name != "plain" and "plain" in first:
                rec[name]["kl_to_plain"] = kl(first["plain"][0][None], lg[None])
                rec[name]["tokens_equal_plain"] = sum(int(a == b) for a, b in zip(first["plain"][1], toks))
        except torch.OutOfMemoryError:
            rec[name] = {"error": "OOM"}
        except Exception as e:
            traceback.print_exc()
            rec[name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        finally:
            real.rstore = None
            st = None
            free_memory()
        save_results()
    print(f"[agreement] {t} #{s_['index']}: " + " | ".join(f"{a} {v.get('score', float('nan')):.2f} ({v.get('sec', 0):.0f}s, kl {v.get('kl_to_plain', 0):.3g})"
                                                         if "error" not in v else f"{a} {v['error'][:40]}" for a, v in rec.items() if isinstance(v, dict)), flush=True)
RESULTS["total_sec"] = time.time() - T0_FIT
save_results()
'''

ANALYSIS = r'''
# ---- PREREG_DB63A s. 5: time to prefill L tokens per variant, the pick for db63
AN = {"fit": {}, "hours": {}, "eligible": {}}
for name, C, T in VARIANTS:
    pts = [(int(L), PB[L][name]["sec_per_ktok"] / 1000) for L in PB if "sec_per_ktok" in PB[L].get(name, {})]
    if len(pts) >= 2:
        X = np.array([[1.0, L] for L, _ in pts]); y = np.array([r for _, r in pts])
        a_, b_ = np.linalg.lstsq(X, y, rcond=None)[0]
        b_ = max(b_, 0.0)
        AN["fit"][name] = {"a": float(a_), "b": float(b_), "points": pts}
        AN["hours"][name] = {str(L): float((a_ * L + b_ * L * L / 2) / 3600) for L in TARGETS}
    okL = sorted(int(L) for L in PB if "sec_per_ktok" in PB[L].get(name, {}))
    bad = sorted(int(L) for L in PB if "error" in PB[L].get(name, {}))
    reach = max([L for L in okL if not any(b <= L for b in bad)], default=0)       # largest measured length with no failure up to it
    AN.setdefault("reach", {})[name] = reach
    agree = [r[name] for r in QA if isinstance(r.get(name), dict)]
    ok_q = name == "plain" or (len(agree) == len(Q_TASKS) and all("error" not in v and v.get("kl_to_plain", 9) <= KL_MAX
                                                                  and v["score"] >= r.get("plain", {}).get("score", 9) for v, r in zip(agree, QA)))
    AN["eligible"][name] = bool(reach > 0 and ok_q and name in AN["hours"] and (name in Q_VARIANTS or name == "plain"))
pick = None
for L in sorted(TARGETS, reverse=True):
    cand = [(T, C, n) for n, C, T in VARIANTS if AN["eligible"][n] and L <= AN["reach"][n] and AN["hours"][n][str(L)] <= BUDGET_H]
    if cand:
        T, C, n = min(cand)
        pick = {"variant": n, "chunk": C, "tile": T, "max_length": L, "hours": AN["hours"][n][str(L)]}
        break
AN["pick"] = pick
AN["verdict"] = (f"db63 with {pick['variant']} up to {pick['max_length']} tokens ({pick['hours']:.2f} h per prefill)" if pick
                 else "no variant prefills 128K within the budget -> author decides")
RESULTS["analysis"] = AN
save_results()
for n in AN["hours"]:
    print(n, "eligible" if AN["eligible"][n] else "not eligible", {L: round(h, 2) for L, h in AN["hours"][n].items()})
print("VERDICT:", AN["verdict"])
'''


def main():
    smoke = "--smoke" in sys.argv
    owner = sys.argv[sys.argv.index("--owner") + 1] if "--owner" in sys.argv else b53.OWNER
    lengths, blocks = ([4096], 2) if smoke else ([32768], 1)
    setup = inp.embed_essays(c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA})
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {b58.NIAH!r}\n", setup, count=1, flags=re.S)
    assert n == 1
    setup = sub(setup, ('"--random_seed", "42"', f'"--random_seed", "{SEED}"'), ('MODEL = "Qwen/Qwen2.5-1.5B"', f'MODEL = "{d62.MODEL}"'))
    consts = (f"VARIANTS, Q_TASKS, BUDGET_H, KL_MAX = {VARIANTS!r}, {Q_TASKS!r}, {BUDGET_H}, {KL_MAX}\n"
              f"Q_VARIANTS = {['plain', 'C1024-T1', 'C1024-T16', 'C4096-T16', 'C4096-T64']!r}\n"
              + ("PB_LENGTHS, NEW_TOK, CAP_S, TARGETS = (4096, 8192), 1024, 60, (131072, 262144, 524288, 1048576)\n" if smoke else
                 "PB_LENGTHS, NEW_TOK, CAP_S, TARGETS = (65536, 262144, 1048576), 4096, 150, (131072, 262144, 524288, 1048576)\n"))
    two = d62.AUDIT_DIR.joinpath("audit_two_gpu.py").read_text(encoding="utf-8")
    gpu_check = c45.GPU_CHECK + '\nassert torch.cuda.device_count() >= 2, "db63a needs the two T4 of GPU T4 x2"\nRESULTS["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]\n'
    cells = [cell("t63a-title", "markdown", f"# SSA2 db63a — скорость префилла через хранилище: {d62.MODEL} на двух T4" + (" — SMOKE на CPU" if smoke else "")),
             cell("t63a-pin", "code", 'import os\nos.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")\n' + PIN),
             cell("t63a-boot", "code", BOOT), cell("t63a-pre", "code", preamble("db63a-prefill", "db63a_results.json") + "\n" + LONG_TEXT),
             cell("t63a-ref", "code", d62.reference_cell() + ("" if smoke else "\n" + gpu_check + f"\nAUDIT_TWO_GPU = {two!r}\n" + d62.AUDIT2)),
             cell("t63a-ruler", "code", setup)]
    if smoke:
        cells += [cell("t63a-smoke-model", "code", c45.SMOKE_MODEL)]
    cells += [cell("t63a-setup", "code", SETUP), cell("t63a-chat", "code", d62.CHAT), cell("t63a-consts", "code", consts),
              cell("t63a-prefill", "code", PREFILL), cell("t63a-analysis", "code", ANALYSIS)]
    if smoke:
        b59.AUDITS[:] = d61.AUDITS + [("audit_two_gpu.py", []), ("audit_prefill.py", [])]
        cells += [cell("t63a-audits", "code", b59.audit_cell())]
    name = "db63asmoke" if smoke else "db63a"
    write_kernel(name, cells, owner, SLUG + ("-smoke-v1" if smoke else "-v1"), [], kernel_sources=[c52.ESSAYS_KERNEL] if smoke else [], enable_gpu=not smoke)
    if not smoke:
        import json
        from kernel_common import HERE
        f = HERE / name / "kernel-metadata.json"
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
