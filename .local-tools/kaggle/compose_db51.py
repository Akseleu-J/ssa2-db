"""Compose the db51 kernel: roadmap stage E3 (research/PREREG_DB51.md) - a real SSA2 store on a T4.

The same fitted and trained latent maps as db50 / db50b (metric PCA + layer-local distillation, PG-19), then
  checks   the real store (src/ssa2_db/real_store.py: codes + block summaries for far tokens, exact sink + window)
           gives the outputs of the audited simulation (latent_store.py) on a held-out PG-19 book, 4096 tokens:
           ssa2-8T (rec summary), ssa2-8T-lat, full-dec-8T, raw-ssa (exact store)
  bench    a 32K PG-19 prefill into the store, then the far store tiled to 32K / 128K / 512K / 1M tokens;
           per length: median decode-step time and peak device memory of ssa2-8T, ssa2-8T-lat, full-dec-8T
           (full decompression in slices, the E3 time comparison) and raw-ssa on an exact store (while it fits)
Gates (roadmap E3): G1 ssa2-8T decodes with 1M tokens on the T4; G2 its step is not slower than full-dec-8T at
every measured length.

Usage: python compose_db51.py [--owner X] [--smoke]
"""
import hashlib
import json

import compose_db45 as c45
import compose_db50 as c50
from kernel_common import BOOT, HERE, LONG_TEXT, PIN, cell, compose_args, preamble, write_kernel

SLUG = "ssa2-db-51-real-store-v1"
PREAMBLE = preamble("db51-real-store", "db51_results.json")
FILES = ("latent_store.py", "latent_train.py", "real_store.py")


def reference_cell():
    files = {f: hashlib.sha256((c50.SRC / f).read_bytes()).hexdigest() for f in FILES}
    return f"REPO_SHA = {files!r}"


MODEL_CELL = f'''
import glob, hashlib, os
MODEL = "Qwen/Qwen2.5-1.5B"
# db51 has no RULER setup cell (which hashes the files in db50 / db50b): hash the booted ssa2_db here (E-059)
RESULTS["boot_sha256"] = "{hashlib.sha256(BOOT.encode("utf-8")).hexdigest()}"
RESULTS["ssa2_db_files_sha256"] = {{os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest()
                                   for f in sorted(glob.glob(globals().get("SSA2_DIR", "/content/ssa2_db") + "/*.py"))}}
assert RESULTS["ssa2_db_files_sha256"], "no ssa2_db files found to hash"
'''

FIT_PART = c50.MODELS.split("\nARMS = {")[0]
assert "TRAINED[tag] = m_.to_basis(DEVICE)" in FIT_PART and "ARMS" not in FIT_PART

BENCH = r'''
from ssa2_db.real_store import RealStore, convert_qwen_to_real_store, store_forward, store_run

# fit checks (computed in the fit cell, PREREG_DB51 section 5)
assert CHK["fit_books_distinct"] and CHK["train_val_overlap"] == 0, CHK
assert CHK["loss_oracle_rel"] < (2e-2 if RESULTS["dtype"] == "torch.float16" else 1e-3), CHK
assert CHK["loss_fullrank"] < 1e-4, CHK
assert CHK["val_trained_le_pca"], CHK
del MET
gc.collect()

B51 = (dict(check_len=4096, gen_check=8, base_len=32768, lengths=(32768, 131072, 524288, 1048576), warmup=3, steps=16,
            slice_tokens=65536) if not SMOKE else
       dict(check_len=512, gen_check=4, base_len=1024, lengths=(1024, 4096), warmup=1, steps=3, slice_tokens=256))
RESULTS["bench_config"] = B51
CUDA = torch.cuda.is_available()
STORE_DTYPE = torch.float16 if CUDA else torch.float32
ES = torch.finfo(STORE_DTYPE).bits // 8
if CUDA:
    RESULTS["device_total_bytes"] = torch.cuda.mem_get_info()[1]
DENSE = Arm("dense", "all", "raw", W_, S_, BLK_, K_)
SIM_ARMS = {"ssa2-8T": Arm("ssa2-8T", "ssa", "latent", W_, S_, BLK_, K_, summary="rec"),
            "ssa2-8T-lat": Arm("ssa2-8T-lat", "ssa", "latent", W_, S_, BLK_, K_, summary="lat"),
            "full-dec-8T": Arm("full-dec-8T", "all", "latent", W_, S_, BLK_, K_),
            "raw-ssa": Arm("raw-ssa", "ssa", "raw", W_, S_, BLK_, K_)}
REAL = {"ssa2-8T": ("latent", "ssa", "rec"), "ssa2-8T-lat": ("latent", "ssa", "lat"),
        "full-dec-8T": ("latent", "all", "rec"), "raw-ssa": ("exact", "ssa", "raw")}
RESULTS["arms"] = {a: repr(v) + (" latent width %d (8x)" % TRAINED["8x"].width if v.source == "latent" else "")
                   for a, v in SIM_ARMS.items()}
B8 = TRAINED["8x"]

# the trained maps, for later stages (fp16)
MAPS = {tag: {"n": b.n, "width": b.width, "mu": {t: b.mu[t].half().cpu() for t in "kv"},
              "sv": {t: b.sv[t].half().cpu() for t in "kv"}, "enc": {t: [u.half().cpu() for u in b.U[t]] for t in "kv"},
              "dec": ({t: [d.half().cpu() for d in b.dec[t]] for t in "kv"} if b.dec is not None else None)}
        for tag, b in TRAINED.items()}
torch.save(MAPS, OUT_JSON.parent / "db51_maps_fp16.pt")
del MAPS


def shared_copy():
    """A copy of the teacher's modules sharing its parameters (a fresh memo every time, PREREG_DB49 amendment 1)."""
    return copy.deepcopy(teacher, {id(p_): p_ for p_ in teacher.parameters()})


sim = convert_qwen_to_ssa2(shared_copy(), DENSE).eval()
real = convert_qwen_to_real_store(shared_copy()).eval()


def new_store(mode, cap):
    if mode == "latent":
        return RealStore(NL, NKV, HD, HQ, "latent", B8, ("rec", "lat"), W_, S_, BLK_, K_, capacity=cap, device=DEVICE,
                         dtype=STORE_DTYPE, rotary=real.model.rotary_emb, slice_tokens=B51["slice_tokens"])
    return RealStore(NL, NKV, HD, HQ, "exact", None, ("raw",), W_, S_, BLK_, K_, capacity=cap, device=DEVICE,
                     dtype=STORE_DTYPE, rotary=real.model.rotary_emb, slice_tokens=B51["slice_tokens"])


def configure(st, arm):
    mode, sel, summ = REAL[arm]
    assert st.mode == mode, (st.mode, arm)
    st.select, st.summary = sel, summ
    return st


def kl(a, b):
    la, lb = F.log_softmax(a.float(), -1), F.log_softmax(b.float(), -1)
    return float((la.exp() * (la - lb)).sum(-1).mean())


def free_memory():
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()


# ---- C1: the real store == the audited simulation, held-out PG-19 book (PREREG_DB51 section 5)
T0_BENCH = time.time()
CK_IDS = FIT_IDS[FIT["n_train"]][: B51["check_len"]][None].to(DEVICE)
EQ = {}
with torch.no_grad():
    set_arm(sim, DENSE)
    _dense = run_chunked(sim, CK_IDS, None, CHUNK, 0, None, False, True)[1]
    CHK["chunked_dense_vs_hf_kl"] = kl(teacher(input_ids=CK_IDS, use_cache=False, logits_to_keep=1).logits[:, -1], _dense)
    for a_, arm_ in SIM_ARMS.items():
        set_arm(sim, arm_)
        ts, ls = run_chunked(sim, CK_IDS, B8 if arm_.source == "latent" else None, CHUNK, B51["gen_check"], None, False, True)
        st_ = configure(new_store(REAL[a_][0], B51["check_len"] + B51["gen_check"] + 8), a_)
        real.rstore = st_
        tr, lr = store_run(real, CK_IDS, CHUNK, B51["gen_check"])
        real.rstore = None
        EQ[a_] = {"kl_sim_vs_real": kl(ls, lr[None]), "kl_dense_vs_real": kl(_dense, lr[None]),
                  "tokens_equal": int(sum(int(x == y) for x, y in zip(ts, tr))), "tokens": len(ts),
                  "exact_buffer_ok": bool(((st_.npos < S_) | (st_.npos > st_.committed - W_)).all())
                                     and int(st_.npos.numel()) <= S_ + W_ - 1}
        del st_
        free_memory()
CHK["store_equals_simulation"] = EQ
CHK["real_forward_is_store"] = all(l.self_attn.forward.__func__.__qualname__ == "convert_qwen_to_real_store.<locals>.forward"
                                   for l in real.model.layers)
CHK["files_match_repo"] = {f: RESULTS["ssa2_db_files_sha256"].get(f) == h for f, h in REPO_SHA.items()}
RESULTS["check_sec"] = time.time() - T0_BENCH
print("checks:", CHK, flush=True)
save_results()
assert CHK["chunked_dense_vs_hf_kl"] < 1e-3, CHK
assert all(v["kl_sim_vs_real"] < 1e-3 and v["exact_buffer_ok"] for v in EQ.values()), EQ
assert CHK["real_forward_is_store"], CHK
if not SMOKE:
    assert all(CHK["files_match_repo"].values()), CHK

# ---- bench (PREREG_DB51 section 4)
BENCH = RESULTS.setdefault("bench", {})
MARGIN = B51["warmup"] + B51["steps"] + 8
LMAX = max(B51["lengths"])
TOK0 = int(tok(" the")["input_ids"][-1])


def snapshot(st):
    return {"committed": st.committed, "npos": st.npos.clone(), "nk": [x.clone() for x in st.nk], "nv": [x.clone() for x in st.nv]}


def restore(st, snap):
    st.committed, st.npos = snap["committed"], snap["npos"].clone()
    st.nk, st.nv = [x.clone() for x in snap["nk"]], [x.clone() for x in snap["nv"]]
    st.pending = [None] * st.NL


def timed_steps(st):
    real.rstore = st
    nxt, times = TOK0, []
    if CUDA:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    for i in range(B51["warmup"] + B51["steps"]):
        t1 = time.perf_counter()
        lg = store_forward(real, torch.tensor([[nxt]], device=DEVICE))
        if CUDA:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t1
        nxt = int(lg.argmax())
        if not bool(torch.isfinite(lg).all()):
            raise RuntimeError("non-finite logits")
        if i >= B51["warmup"]:
            times.append(dt)
    real.rstore = None
    return {"median_s": float(np.median(times)), "min_s": float(min(times)), "times_s": times,
            "peak_bytes": torch.cuda.max_memory_allocated() if CUDA else None}


def sizes(L, mode, r):
    """Far-store bytes at L tokens: payload, rec / raw summary, lat summary (PREREG_DB51 section 4)."""
    per_tok = 2 * (r if mode == "latent" else NL * KVD) * ES
    return {"payload": L * per_tok, "summary_rec": (L // BLK_) * 2 * NL * KVD * ES,
            "summary_lat": (L // BLK_) * 2 * r * ES if mode == "latent" else None,
            "exact_kv_equiv": L * 2 * NL * KVD * ES}


BASE_IDS, BASE_SRC = long_text_blocks(tok, B51["base_len"], 1)
BASE_IDS = BASE_IDS[:1, : B51["base_len"]].to(DEVICE)
RESULTS["base"] = {"source": BASE_SRC, "tokens": int(BASE_IDS.shape[1])}
R8 = B8.n * B8.width * len(B8.U["k"])

# exact store (raw-ssa): its own 32K base, then every length while it fits
t1 = time.time()
exb = configure(new_store("exact", B51["base_len"] + MARGIN), "raw-ssa")
real.rstore = exb
store_run(real, BASE_IDS, CHUNK, 0)
real.rstore = None
RESULTS["base"]["exact_prefill_s"] = time.time() - t1
ex_snap, NB0 = snapshot(exb), exb.committed // BLK_
for L in B51["lengths"]:
    rec = BENCH.setdefault(str(L), {})
    st = None
    try:
        free_memory()
        st = configure(new_store("exact", L + MARGIN), "raw-ssa")
        b0 = ex_snap["committed"]
        st.xk[:b0], st.xv[:b0] = exb.xk[:b0], exb.xv[:b0]
        st.bmean[:, :, :NB0], st.bvar[:, :, :NB0] = exb.bmean[:, :, :NB0], exb.bvar[:, :, :NB0]
        restore(st, ex_snap)
        st.tile_to(L)
        rec["raw-ssa"] = timed_steps(st)
    except torch.OutOfMemoryError:
        real.rstore = None
        rec["raw-ssa"] = {"error": "OOM"}
    rec["raw-ssa"].update(sizes(L, "exact", R8))
    st = None
    free_memory()
    print(f"[bench] L={L} raw-ssa: " + (f"{rec['raw-ssa']['median_s'] * 1e3:.1f} ms/step" if "median_s" in rec["raw-ssa"]
                                        else rec["raw-ssa"]["error"]) + f" ({time.time() - T0_FIT:.0f}s)", flush=True)
    save_results()
del exb, ex_snap
free_memory()

# latent store (8x): one allocation for the longest length, a real 32K prefill, then tiled per length
t1 = time.time()
lb = configure(new_store("latent", LMAX + MARGIN), "ssa2-8T")
real.rstore = lb
store_run(real, BASE_IDS, CHUNK, 0)
real.rstore = None
RESULTS["base"]["latent_prefill_s"] = time.time() - t1
lb_snap = snapshot(lb)
for L in B51["lengths"]:
    rec = BENCH.setdefault(str(L), {})
    for arm in ("ssa2-8T", "ssa2-8T-lat", "full-dec-8T"):
        try:
            free_memory()
            restore(lb, lb_snap)
            lb.tile_to(L)
            configure(lb, arm)
            rec[arm] = timed_steps(lb)
        except torch.OutOfMemoryError:
            real.rstore = None
            rec[arm] = {"error": "OOM"}
        rec[arm].update(sizes(L, "latent", R8))
        print(f"[bench] L={L} {arm}: " + (f"{rec[arm]['median_s'] * 1e3:.1f} ms/step, peak "
                                          f"{(rec[arm]['peak_bytes'] or 0) / 2**30:.2f} GiB" if "median_s" in rec[arm]
                                          else rec[arm]["error"]) + f" ({time.time() - T0_FIT:.0f}s)", flush=True)
        save_results()
RESULTS["bench_sec"] = time.time() - T0_BENCH
save_results()
'''.strip()

ANALYSIS = r'''
AN = {"gates": {}, "per_length": {}, "bytes_per_token": {}}
LS = [str(L) for L in B51["lengths"]]
L1M = str(max(B51["lengths"]))
for L in LS:
    row = {}
    for a in ("ssa2-8T", "ssa2-8T-lat", "full-dec-8T", "raw-ssa"):
        r = BENCH[L].get(a, {})
        row[a] = {"ms": r["median_s"] * 1e3 if "median_s" in r else None, "error": r.get("error"),
                  "peak_gib": r["peak_bytes"] / 2**30 if r.get("peak_bytes") else None}
    AN["per_length"][L] = row
a1 = BENCH[L1M].get("ssa2-8T", {})
g1 = "median_s" in a1
g2 = {}
for L in LS:
    s_, f_ = BENCH[L].get("ssa2-8T", {}), BENCH[L].get("full-dec-8T", {})
    g2[L] = (s_["median_s"] <= f_["median_s"]) if ("median_s" in s_ and "median_s" in f_) else None
AN["gates"] = {"G1_1M_fits": g1, "G2_not_slower_than_full_dec": g2, "G2_all": all(v is True for v in g2.values())}
L_ = int(L1M)
sz = BENCH[L1M]["ssa2-8T"]
AN["bytes_per_token"] = {"exact_kv": sz["exact_kv_equiv"] / L_,
                         "ssa2-8T (codes + rec summary)": (sz["payload"] + sz["summary_rec"]) / L_,
                         "ssa2-8T-lat (codes + lat summary)": (sz["payload"] + sz["summary_lat"]) / L_,
                         "codes only": sz["payload"] / L_}
AN["compression_vs_exact_kv"] = {k: AN["bytes_per_token"]["exact_kv"] / v for k, v in AN["bytes_per_token"].items() if k != "exact_kv"}
AN["verdict"] = ("E3 passes: 1M tokens fit and the SSA2 step is not slower than full decompression -> E4"
                 if g1 and AN["gates"]["G2_all"] else "E3 fails -> bottleneck analysis, amendment (roadmap E3 row)")
RESULTS["analysis"] = AN
save_results()
for L in LS:
    print(f"L={L:>8}: " + " | ".join(f"{a} " + (f"{v['ms']:.1f} ms" if v["ms"] is not None else str(v["error"]))
                                      for a, v in AN["per_length"][L].items()))
print("bytes/token:", {k: round(v) for k, v in AN["bytes_per_token"].items()})
print("compression vs exact KV:", {k: round(v, 2) for k, v in AN["compression_vs_exact_kv"].items()})
print("gates:", AN["gates"])
print("VERDICT:", AN["verdict"])
'''.strip()

SMOKE_VERIFY = r'''
bad = []
for L in [str(x) for x in B51["lengths"]]:
    for a in ("ssa2-8T", "ssa2-8T-lat", "full-dec-8T", "raw-ssa"):
        r = RESULTS["bench"].get(L, {}).get(a, {})
        if not (r.get("median_s") is not None and r["median_s"] > 0 and len(r.get("times_s", [])) == B51["steps"]):
            bad.append(f"bench {L} {a}: {r}")
for a, v in RESULTS["checks"]["store_equals_simulation"].items():
    if not (v["kl_sim_vs_real"] < 1e-6 and v["tokens_equal"] == v["tokens"] and v["exact_buffer_ok"]):
        bad.append(f"store vs simulation {a}: {v}")
for tag in ("16x", "8x"):
    tr = RESULTS["training"].get(tag, {})
    if not tr.get("curve") or tr.get("val_best") is None:
        bad.append(f"training {tag}")
if not (OUT_JSON.parent / "db51_maps_fp16.pt").exists():
    bad.append("maps file missing")
if "verdict" not in RESULTS.get("analysis", {}):
    bad.append("no verdict")
print("SMOKE:", "OK" if not bad else bad, "| checks:", RESULTS["checks"])
RESULTS["smoke_verdict"] = "OK" if not bad else bad
save_results()
assert not bad, bad
'''.strip()

OUTRO = r"""## Как читать

Ворота Э3 — `research/PREREG_DB51.md` (раздел 6): G1 — ssa2-8T декодирует с 1M токенов на T4 без нехватки памяти;
G2 — медианное время шага ssa2-8T не больше, чем у полной распаковки (full-dec-8T), на каждой длине.
`RESULTS["checks"]["store_equals_simulation"]`: настоящее хранилище против проверенной симуляции на 4096 токенах."""


def main():
    args = compose_args(SLUG, extra=[(("--smoke",), {"action": "store_true", "help": "CPU smoke: tiny model, short lengths"})])
    slug = "ssa2-db-51-real-store-smoke-v1" if args.smoke and args.slug == SLUG else args.slug
    cells = [
        cell("t51-title", "markdown", "# SSA2 db51 — настоящее хранилище SSA2: память и время шага до 1M токенов на T4"
             + (" — SMOKE на CPU" if args.smoke else "")),
        cell("t51-pin", "code", PIN),
        cell("t51-boot", "code", BOOT),
        cell("t51-pre", "code", PREAMBLE + "\n" + LONG_TEXT),
        cell("t51-ref", "code", reference_cell() + ("" if args.smoke else "\n" + c45.GPU_CHECK)),
        cell("t51-model", "code", MODEL_CELL),
    ]
    if args.smoke:
        cells.append(cell("t51-smoke-model", "code", c45.SMOKE_MODEL))
    cells += [cell("t51-fit", "code", FIT_PART), cell("t51-bench", "code", BENCH), cell("t51-analysis", "code", ANALYSIS)]
    if args.smoke:
        cells.append(cell("t51-smoke-verify", "code", SMOKE_VERIFY))
    cells.append(cell("t51-outro", "markdown", OUTRO))
    name = "db51smoke" if args.smoke else "db51"
    write_kernel(name, cells, args.owner, slug, [args.ckpt_dataset], enable_gpu=not args.smoke)
    if not args.smoke:
        meta = json.loads((HERE / name / "kernel-metadata.json").read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"
        (HERE / name / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
