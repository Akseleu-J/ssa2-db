"""Compose the db62 kernel (roadmap stage E6b, amendments 8-9, research/PREREG_DB62.md): the main table on Qwen2.5-7B-Instruct-1M.

The model does not fit one T4 in fp16 (15.2 GB): its layers are spread over the two T4 of Kaggle's "NvidiaTeslaT4" accelerator
(GPU T4 x2) by accelerate (device_map, max_memory), the store stays on cuda:0 (real_store: each layer sends q / k / v there).
Nothing is tuned for the model: the recipe of db58 / db60 (codes fitted on the pinned PG-19 + mixed text inside the kernel, 128
blocks per query head, block 16, window 128, sink 4, 8-bit post-RoPE summaries). The instruct model gets RULER's input in its chat
template (user turn), then the answer prefix.
  first   audit_two_gpu.py on the two real cards (G3-G6), the run stops on a FAIL
  RULER   seed 57, 32K, dense prefix: 4 NIAH tasks x 24 = 96 prompts; arms exact-all, exact-ssa, ssa2, layer16-ssa, all16-all, window
  bench   decode step and peak memory at 32K / 1M (1M: the 32K store repeated, a fixture), table / shifts, with / without block cache

Usage: python compose_db62.py [--smoke] [--owner ACCOUNT] [--t-limit HOURS]
"""
import json
import pathlib
import re
import sys

import compose_db42 as c42
import compose_db45 as c45
import compose_db52 as c52
import compose_db53b as b53
import compose_db58 as b58
import compose_db59 as b59
import compose_db60 as b60
import compose_db61 as d61
import db59_inputs as inp
from kernel_common import BOOT, HERE, LONG_TEXT, PIN, cell, preamble, write_kernel

SLUG, SEED, MODEL = "ssa2-db-62-qwen7b-1m", 57, "Qwen/Qwen2.5-7B-Instruct-1M"
DB61A = d61.b60.c50.LOGS / "db61a-20261223T081446Z" / "db61_results.json"
LENGTH, PER_TASK, MIN_PAIRS = 32768, 24, 84
LOSS_15B = 0.125                                                # upper CI of the SSA2 loss on Qwen2.5-1.5B (E-070): the scale rule
sub = b60.sub
AUDIT_DIR = pathlib.Path(__file__).resolve().parents[1] / "audit"


def reference_cell():
    seen = sorted({s["sha256_input"] for s in json.loads(DB61A.read_text(encoding="utf-8"))["samples"]})
    assert len(seen) == 96
    return d61.reference_cell() + f"\nSEED56_SHA = set({seen!r})"


S = b60.SETUP60
S = sub(S, ("{'int4': ('raw', 4), 'layer16': ('layer', 16), 'all16': ('all', 16)}", "{'layer16': ('layer', 16), 'all16': ('all', 16)}"),
        ("SEED51_SHA | SEED52_SHA | SEED53_SHA | SEED54_SHA)", "SEED51_SHA | SEED52_SHA | SEED53_SHA | SEED54_SHA | SEED55_SHA | SEED56_SHA)"),
        ('    teacher = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, attn_implementation="sdpa").to(DEVICE).eval()',
         '    TWO_GPU = torch.cuda.is_available() and torch.cuda.device_count() >= 2   # CUDA is defined later in the setup\n'
         '    if TWO_GPU:                                              # 7B in fp16 on 2 x T4: fewer layers on cuda:0 (it holds the store)\n'
         '        MAX_MEMORY = {0: "5GiB", 1: "14GiB"}\n'
         '        teacher = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, attn_implementation="sdpa",\n'
         '                                                       device_map="auto", max_memory=MAX_MEMORY).eval()\n'
         '        RESULTS["device_map"] = {k: str(v) for k, v in teacher.hf_device_map.items()}\n'
         '        print("device map:", sorted(set(RESULTS["device_map"].values())), flush=True)\n'
         '    else:\n'
         '        teacher = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, attn_implementation="sdpa").to(DEVICE).eval()'))
i, j = S.index("ARMS53 = {"), S.index('RESULTS["arms"] = {a: f"store {m}, select')
S = S[:i] + '''ARMS53 = {"exact-all": ("exact", "all", "rot", K_, False), "exact-ssa": ("exact", "ssa", "rot", KREAD, False),
          "ssa2": ("all16-s8", "ssa", "rot", KREAD, False), "layer16-ssa": ("layer16-s8", "ssa", "rot", KREAD, False),
          "all16-all": ("all16-recon", "all", "rot", K_, False), "window": ("exact", "ssa", "rot", 0, False)}
''' + S[j:]
S = sub(S, ('MAX_MEMORY = {0: "5GiB", 1: "14GiB"}', 'MAX_MEMORY = {0: "4GiB", 1: "14GiB"}   # db62 v4: 5 GiB left too little room on cuda:0'),
        ("WIDE = fit_metric(s1c, grc, NTR, MET_, NL, KVD, [U_, 2 * U_, 3 * U_, 4 * U_, KVD], device=DEVICE)\n",
         "WIDE = fit_metric(s1c, grc, NTR, MET_, NL, KVD, [U_, 2 * U_, 3 * U_, 4 * U_, KVD], device=DEVICE)\n"
         "for b_ in WIDE.values():                                   # the bases wait on the CPU (7B: 5.3 GB in fp32; db62 v4 OOM)\n"
         "    b_.mu, b_.sv = {t: x.cpu() for t, x in b_.mu.items()}, {t: x.cpu() for t, x in b_.sv.items()}\n"
         "    b_.U = {t: [x.cpu() for x in v] for t, v in b_.U.items()}\n"
         "    b_.dec = None if b_.dec is None else {t: [x.cpu() for x in v] for t, v in b_.dec.items()}\n"
         "free_memory()\n"),
        ('print("layer loss with codes:", ',
         'RESULTS["mem_after_fit"] = [torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())] if CUDA else None\n'
         'print("layer loss with codes:", '))
S = sub(S, ("cs_, sn2_ = teacher.model.rotary_emb(torch.zeros(1, 1, 1, device=DEVICE), torch.arange(P_ck, device=DEVICE)[None])",
            "cs_, sn2_ = teacher.model.rotary_emb(torch.zeros(1, 1, 1, device=DEVICE), torch.arange(P_ck, device=DEVICE)[None])\n"
            "cs_, sn2_ = cs_.to(DEVICE), sn2_.to(DEVICE)               # on 2 cards the rotary module may sit on cuda:1 (db62 v3)"))
S = sub(S, ('MAX_MEMORY = {0: "4GiB", 1: "14GiB"}   # db62 v4: 5 GiB left too little room on cuda:0\n'
            '        teacher = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, attn_implementation="sdpa",\n'
            '                                                       device_map="auto", max_memory=MAX_MEMORY).eval()\n',
            '# db62 v5 OOM on cuda:1 (ERR-019): the map of v5 (embed + layers 0-3 on cuda:0, auto at 4 GiB) with lm_head moved to\n'
            '        # cuda:0 (1 GiB off cuda:1, which holds the HF cache of the dense prefill)\n'
            '        from transformers import AutoConfig\n'
            '        NL62 = AutoConfig.from_pretrained(MODEL).num_hidden_layers\n'
            '        DMAP62 = {"model.embed_tokens": 0, "lm_head": 0, "model.norm": 1, "model.rotary_emb": 1,\n'
            '                  **{f"model.layers.{i}": 0 if i < 4 else 1 for i in range(NL62)}}\n'
            '        teacher = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, attn_implementation="sdpa",\n'
            '                                                       device_map=DMAP62).eval()\n'),
        ('        print("device map:", sorted(set(RESULTS["device_map"].values())), flush=True)\n',
         '        print("device map:", sorted(set(RESULTS["device_map"].values())), flush=True)\n'
         '        with torch.no_grad():                                # memory rehearsal before the fit (ERR-018 / ERR-019): the HF\n'
         '            for i_ in range(2):                              # dense prefill at 32K and the 4K generate check, on cuda:1\n'
         '                torch.cuda.reset_peak_memory_stats(i_)\n'
         '            ids_ = torch.randint(0, 1000, (1, 32768), device="cuda:0")\n'
         '            dense_prefill_ingest(teacher, ids_, [], 2048)\n'
         '            with bounded_sdpa():\n'
         '                teacher.generate(ids_[:, :4096], attention_mask=torch.ones_like(ids_[:, :4096]), max_new_tokens=8,\n'
         '                                 min_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)\n'
         '            RESULTS["mem_rehearsal"] = [torch.cuda.max_memory_allocated(i_) for i_ in range(2)]\n'
         '            print("memory rehearsal (peak bytes per card):", RESULTS["mem_rehearsal"], flush=True)\n'
         '            del ids_\n'
         '            gc.collect()\n'
         '            torch.cuda.empty_cache()\n'),
        ("from ssa2_db.real_store import RealStore, convert_qwen_to_real_store, dense_prefill_ingest, store_forward, store_run",
         "from ssa2_db.real_store import RealStore, bounded_sdpa, convert_qwen_to_real_store, dense_prefill_ingest, store_forward, store_run"),
        ('hf_last = teacher(input_ids=CK, use_cache=False, logits_to_keep=1).logits[0, -1]\n'
         'hf_toks = teacher.generate(CK, attention_mask=torch.ones_like(CK), max_new_tokens=B53["gen_check"], min_new_tokens=B53["gen_check"],\n'
         '                           do_sample=False, pad_token_id=tok.eos_token_id)[0, CK.shape[1]:].tolist()\n',
         'with bounded_sdpa():                                         # [H, n, L] scores in blocks (db62 v5 OOM, ERR-019)\n'
         '    hf_last = teacher(input_ids=CK, use_cache=False, logits_to_keep=1).logits[0, -1]\n'
         '    hf_toks = teacher.generate(CK, attention_mask=torch.ones_like(CK), max_new_tokens=B53["gen_check"], min_new_tokens=B53["gen_check"],\n'
         '                               do_sample=False, pad_token_id=tok.eos_token_id)[0, CK.shape[1]:].tolist()\n'))
S = sub(S, ('    hf_toks = teacher.generate(CK, attention_mask=torch.ones_like(CK), max_new_tokens=B53["gen_check"], min_new_tokens=B53["gen_check"],\n'
            '                               do_sample=False, pad_token_id=tok.eos_token_id)[0, CK.shape[1]:].tolist()\n',
            '    g_ = teacher.generate(CK, attention_mask=torch.ones_like(CK), max_new_tokens=B53["gen_check"], min_new_tokens=B53["gen_check"],\n'
            '                          do_sample=False, pad_token_id=tok.eos_token_id, output_scores=True, return_dict_in_generate=True)\n'
            '    hf_toks = g_.sequences[0, CK.shape[1]:].tolist()\n'
            '    CHK["hf_gen_top2_margin"] = [float(x[0].float().topk(2).values.diff().abs()) for x in g_.scores]   # db62 v6: 5/8 tokens\n'
            '    del g_\n'),
        ('CHK["ingest_tail_vs_hf"] = {"kl": kl(hf_last[None], lr_[None]), "tokens_equal": sum(int(a == b) for a, b in zip(hf_toks, tr_)), "tokens": len(hf_toks)}\n',
         'CHK["ingest_tail_vs_hf"] = {"kl": kl(hf_last[None], lr_[None]), "tokens_equal": sum(int(a == b) for a, b in zip(hf_toks, tr_)), "tokens": len(hf_toks)}\n'
         'CHK["ingest_tail_tokens"] = {"hf": hf_toks, "store": tr_}\n'))
SETUP62 = S

CHAT = r'''
def chat_of(row):
    """The instruct model's chat template around RULER's input (user turn), then the answer prefix (RULER's qwen template does
    the same); prompt_of (input + answer prefix) stays the identity of a prompt (hashes)."""
    msgs = [{"role": "user", "content": row["input"]}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + row.get("answer_prefix", "")


print("chat template sample:", repr(chat_of(SAMPLES[(LENGTHS[0], TASKS[0])][0])[-200:]), flush=True)
'''

RUN62 = sub(b58.RUN58, ('    RESULTS["peak_bytes_run"] = torch.cuda.max_memory_allocated() if CUDA else None\n',
                        '    bad_ = {a for a in ARMS53 if "error" in rec.get(a, {})}           # fail fast (research/ERRORS.md, ERR-007):\n'
                        '    if bad_ and len(REC) >= 2 and bad_ & {a for a in ARMS53 if "error" in REC[-2].get(a, {})}:   # same arm, 2 prompts\n'
                        '        RESULTS["stopped_repeated_error"] = sorted(bad_)\n'
                        '        save_results()\n'
                        '        print("stopped: the same arm failed on two prompts in a row:", sorted(bad_), flush=True)\n'
                        '        break\n'
                        '    RESULTS["peak_bytes_run"] = torch.cuda.max_memory_allocated() if CUDA else None\n'),
            ('    ids = tok(prompt_of(s_), return_tensors="pt").input_ids.to(DEVICE)',
                        '    ids = tok(chat_of(s_), return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)'),
            ('    finally:\n        real.rstore = None\n',
             '    finally:\n        real.rstore = None\n'
             '        st.hot = [None] * len(st.hot)              # the decoded-block cache of this arm (7B: ~1.7 GiB per store; db62 v6 OOM, ERR-021)\n'),
            ('T_LIMIT, T_LIMIT2 = globals().get("T_LIMIT_S", 9 * 3600), 10 * 3600',
             'T_LIMIT, T_LIMIT2 = globals().get("T_LIMIT_S", 9 * 3600), globals().get("T_LIMIT_S", 9 * 3600) + 1800'))

ANALYSIS62 = sub(b60.ANALYSIS60, (
    '''PAIRS = [("exact-all", "ssa2"), ("exact-all", "exact-ssa"), ("exact-all", "all16-all"), ("all16-all", "ssa2"), ("exact-ssa", "ssa2"), ("exact-all", "int4-all"),
         ("ssa2", "int4-ssa"), ("ssa2", "layer16-ssa"), ("exact-ssa", "exact-quest"), ("ssa2", "window")]
HYP = [("ssa2", "layer16-ssa"), ("exact-ssa", "exact-quest"), ("ssa2", "window")]      # tested, Holm over the three''',
    '''PAIRS = [("exact-all", "ssa2"), ("exact-all", "exact-ssa"), ("exact-all", "all16-all"), ("all16-all", "ssa2"), ("exact-ssa", "ssa2"),
         ("ssa2", "layer16-ssa"), ("ssa2", "window")]
HYP = [("ssa2", "layer16-ssa"), ("ssa2", "window")]                                  # tested, Holm over the two'''),
    ('"SSA2 within 0.15 -> E6"', '"SSA2 within 0.15 -> E6v"')) + f'''
_hi = AN["pairs"]["exact-all - ssa2"].get("ci95", [None, None])[1]
AN["scale_rule"] = {{"loss_upper_7b": _hi, "loss_upper_15b": {LOSS_15B},
                     "scales": (_hi is not None and AN["pairs"]["exact-all - ssa2"]["n"] >= MIN_PAIRS and _hi <= {LOSS_15B})}}
RESULTS["analysis"] = AN
save_results()
print("SCALE RULE (amendment 9, criterion 2):", AN["scale_rule"])
'''

AUDIT2 = r'''
# ---- first: RealStore on the two real cards (audit_two_gpu.py G3-G6); stop the run on a FAIL
import subprocess, pathlib
pathlib.Path("/tmp/audit_two_gpu.py").write_text(AUDIT_TWO_GPU, encoding="utf-8")
_p = subprocess.run([sys.executable, "/tmp/audit_two_gpu.py", "/content"], capture_output=True, text=True)
print(_p.stdout[-6000:], _p.stderr[-3000:], flush=True)
RESULTS["audit_two_gpu"] = {"exit": _p.returncode, "ok": _p.stdout.count(" OK"), "skip": _p.stdout.count("SKIP"), "last": _p.stdout.strip().splitlines()[-1:]}
save_results()
assert _p.returncode == 0 and RESULTS["audit_two_gpu"]["skip"] == 0, RESULTS["audit_two_gpu"]
'''

VERIFY62 = sub(b60.VERIFY60, ("bad = []\n", '''bad = []
if set(RESULTS["analysis"]["mean_score"]) != set(ARMS53):
    bad.append("analysis arms")
'''))
KERNEL = [("setup", SETUP62), ("chat", CHAT), ("bench", b59.BENCH59), ("run", RUN62), ("analysis", ANALYSIS62)]


def main():
    smoke = "--smoke" in sys.argv
    owner = sys.argv[sys.argv.index("--owner") + 1] if "--owner" in sys.argv else b53.OWNER
    lengths, blocks = ([4096], 2) if smoke else ([LENGTH], PER_TASK)
    setup = inp.embed_essays(c42.SETUP_TMPL % {"lengths": lengths, "blocks": blocks, "boot_sha": c42.BOOT_SHA})
    setup, n = re.subn(r"TASKS = \[.*?\]\n", f"TASKS = {b58.NIAH!r}\n", setup, count=1, flags=re.S)
    assert n == 1
    setup = sub(setup, ('"--random_seed", "42"', f'"--random_seed", "{SEED}"'), ('MODEL = "Qwen/Qwen2.5-1.5B"', f'MODEL = "{MODEL}"'))
    two = AUDIT_DIR.joinpath("audit_two_gpu.py").read_text(encoding="utf-8")
    gpu_check = c45.GPU_CHECK + '\nassert torch.cuda.device_count() >= 2, "db62 needs the two T4 of GPU T4 x2"\nRESULTS["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]\n'
    cells = [cell("t62-title", "markdown", f"# SSA2 db62 — масштаб: {MODEL} на двух T4, RULER 32K" + (" — SMOKE на CPU" if smoke else "")),
             cell("t62-pin", "code", 'import os\nos.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # db62: less fragmentation\n' + PIN), cell("t62-boot", "code", BOOT), cell("t62-pre", "code", preamble("db62-qwen7b", "db62_results.json") + "\n" + LONG_TEXT),
             cell("t62-ref", "code", reference_cell() + ("" if smoke else "\n" + gpu_check + f"\nAUDIT_TWO_GPU = {two!r}\n" + AUDIT2)),
             cell("t62-ruler", "code", setup)]
    if smoke:
        cells += [cell("t62-same", "code", inp.same_prompts([LENGTH], PER_TASK, SEED)), cell("t62-smoke-model", "code", c45.SMOKE_MODEL)]
    t_limit = float(sys.argv[sys.argv.index("--t-limit") + 1]) if "--t-limit" in sys.argv else 10.5
    kernel = [(n_, (f"T_LIMIT_S = {t_limit} * 3600                               # set by compose_db62 --t-limit\n" + s_)
               if n_ == "run" and not smoke else s_) for n_, s_ in KERNEL]
    cells += [cell(f"t62-{n_}", "code", s) for n_, s in kernel]
    if smoke:
        b59.AUDITS[:] = d61.AUDITS + [("audit_two_gpu.py", [])]
        cells += [cell("t62-smoke-verify", "code", VERIFY62), cell("t62-audits", "code", b59.audit_cell())]
    name = "db62smoke" if smoke else "db62"
    write_kernel(name, cells, owner, SLUG + ("-smoke-v1" if smoke else "-v1"), [], kernel_sources=[c52.ESSAYS_KERNEL] if smoke else [], enable_gpu=not smoke)
    if not smoke:
        f = HERE / name / "kernel-metadata.json"
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"                # Kaggle CLI: 'NvidiaTeslaT4' is GPU T4 x2
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
