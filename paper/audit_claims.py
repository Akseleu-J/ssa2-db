"""Audit of the numbers in the text of the SSA2 paper (stage E6-5).

Every measured number in paper/main.tex outside the generated tables is checked against the result files:
  CHECKS     (literal as written in the text, value computed from the JSON and formatted the same way, source)
             -> MISMATCH if the computed literal differs, MISSING if the literal is no longer in the text
  coverage   every decimal number and every number with a thin-space group in the text must be covered by a check or by
             WHITELIST (a design constant, a pre-registered threshold, a number of another paper, a software version),
             each with its reason -> UNCOVERED otherwise
Tables are audited by paper/make_tables.py --check.

Usage: python paper/audit_claims.py      (exit 1 on any MISMATCH, MISSING or UNCOVERED)
"""
import glob
import json
import pathlib
import re
import statistics
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_tables as mt                                         # noqa: E402

for run_, folder_ in {"db51": "db51-20261217T160439Z", "db61a": "db61a-20261223T081446Z", "db61b": "db61b-20261223T090641Z"}.items():
    mt.SOURCES[run_] = folder_
    mt.R[run_], mt.SHA[run_] = mt.load(run_)
R, GIB = mt.R, mt.GIB
A = {r: R[r].get("analysis", {}) for r in R}


def f(x, d=3):
    return f"{x:.{d}f}"


def sg(x, d=3):                                                  # signed as in the text: $+0.081$ / $-0.005$
    return f"$+{x:.{d}f}$" if x > 0 else (f"$-{-x:.{d}f}$" if x < 0 else f"{0:.{d}f}")


def lo_hi(p, d=3):
    g = lambda v: f"$-{-v:.{d}f}$" if v < 0 else f"{v:.{d}f}"
    return f"[{g(p['ci95'][0])}, {g(p['ci95'][1])}]"


def pair(run, key, d=3, neg=False):
    p = dict(A[run]["pairs"][key])
    if neg:
        p = {"mean": -p["mean"], "ci95": [-p["ci95"][1], -p["ci95"][0]]}
    return f"{sg(p['mean'], d)} {lo_hi(p, d)}"


def pair_t(run, task, key):
    p = A[run]["pairs_per_task"][task][key]
    return f"{sg(p['mean'])} {lo_hi(p)}"


def ms(run, arm, d=3):
    return f(A[run]["mean_score"][arm], d)


def med(run, L, arm):
    return statistics.median(R[run]["bench"][str(L)][arm]["times_s"])


def vt_mean(arm):
    x = [s[arm]["score"] for s in R["db58"]["samples"] if s["task"] == "vt" and "score" in s.get(arm, {})]
    return f(float(np.mean(x)))



def union_frac(run, L):
    """decoded union of blocks per layer and call, over the store, mean over NIAH answers (tail chunks included)"""
    fr = [s["ssa2"]["hits"][1] / (L * (s["ssa2"]["steps"] + 2)) * 16 / s["n_tokens"] for s in R[run]["samples"]
          if s["task"].startswith("niah") and "hits" in s.get("ssa2", {})]
    return float(np.mean(fr))


def needles_512k():
    """(needles within 262144 tokens of the end, all needles, min and max distance in K of those, all missed?) at 512K,
    from paper/results/db64b_needles.json (written by paper/derive_needles.py from the saved RULER prompts)"""
    D = json.loads((mt.RESULTS / "db64b_needles.json").read_text(encoding="utf-8"))
    assert D["results_sha256"] == mt.SHA["db64b"], "db64b_needles.json is not from this result file"
    ns = [n for p in D["prompts"] for n in p["needles"]]
    near = [n["distance_tokens"] / 1024 for n in ns if n["distance_tokens"] < 262144]
    return len(near), len(ns), int(min(near)), int(max(near)), not any(n["found"] for n in ns)


BL = A["db59"]["by_length"]
P64 = {L: v for run in ("db64a", "db64b") for L, v in A[run]["per_length"].items()}
CODE = {r: R[r]["codes"]["all16"]["bytes"] for r in ("db58", "db60", "db62")}
EX = mt.EXACT_BYTES
X61E = [A["db61e"]["pairs"][f"all16-all - {a}"]["mean"] for a in ("xkv16-q4kivi", "xkv16-q4c", "xkv16-q4ckivi")]
Q61E = [A["db61e"]["mean_score"][a] for a in ("xkv16-q4kivi", "xkv16-q4c", "xkv16-q4ckivi")]
summ3 = R["db60"]["bench"]["1048576"]["ssa2-shift"]["store_bytes"] - CODE["db60"] * 2 ** 20    # 3B summaries at 1M

CHECKS = [
    # abstract and introduction
    ("$+0.081$ [0.037, 0.125]", pair("db58", "exact-all - ssa2"), "db58 pairs"),
    ("(160 prompts)", f"({A['db58']['pairs']['exact-all - ssa2']['n']} prompts)", "db58 n"),
    ("$-0.005$ [$-0.021$, 0.010]", pair("db60", "exact-all - ssa2"), "db60 pairs"),
    ("(96 prompts)", f"({A['db60']['pairs']['exact-all - ssa2']['n']} prompts)", "db60 n"),
    ("by 0.17 and 0.22", f"by {f(A['db58']['pairs']['ssa2 - layer16-ssa']['mean'], 2)} and {f(A['db60']['pairs']['ssa2 - layer16-ssa']['mean'], 2)}", "db58 / db60 pairs"),
    ("0.21--0.23 below our code", f"{f(min(X61E), 2)}--{f(max(X61E), 2)} below our code", "db61e pairs"),
    ("$+0.008$ [$-0.003$, 0.018] at\n32K", f"{pair('db62', 'exact-all - ssa2')} at\n32K", "db62 pairs"),
    ("$+0.062$ [0.021, 0.120] at 64K", f"{pair('db63', 'exact-all - ssa2')} at 64K", "db63 pairs"),
    ("it is 28\\,KiB per token", f"it is {EX['db58'] // 1024}\\,KiB per token", "2 L H_kv d fp16"),
    ("million tokens need 28\\,GiB", f"million tokens need {EX['db58'] * 2 ** 20 // GIB}\\,GiB", "calc"),
    ("for Qwen2.5-3B, 36\\,GiB", f"for Qwen2.5-3B, {EX['db60'] * 2 ** 20 // GIB}\\,GiB", "calc"),
    ("28\\,672 bytes in fp16 for Qwen2.5-1.5B", f"{mt.nbytes(EX['db58'])} bytes in fp16 for Qwen2.5-1.5B", "calc"),
    ("36\\,864 for Qwen2.5-3B", f"{mt.nbytes(EX['db60'])} for Qwen2.5-3B", "calc"),
    ("1792 bytes per token for Qwen2.5-1.5B and 2304 for Qwen2.5-3B", f"{CODE['db58']:.0f} bytes per token for Qwen2.5-1.5B and {CODE['db60']:.0f} for Qwen2.5-3B", "codes"),
    ("(196\\,608 tokens)", f"({mt.nbytes(24 * 8192)} tokens)", "FIT: 24 x 8192"),
    ("57\\,344 bytes per token in the exact cache", f"{mt.nbytes(EX['db62'])} bytes per token in the exact cache", "calc"),
    ("the 7B code takes 3\\,584 bytes per token", f"the 7B code takes {mt.nbytes(CODE['db62'])} bytes per token", "db62 codes"),
    # 32K results
    ("0.125 for 1.5B and 0.010 for 3B", f"{f(A['db58']['pairs']['exact-all - ssa2']['ci95'][1])} for 1.5B and {f(A['db60']['pairs']['exact-all - ssa2']['ci95'][1])} for 3B", "upper bounds"),
    ("128 exact blocks loses 0.077", f"128 exact blocks loses {f(A['db58']['pairs']['exact-all - exact-ssa']['mean'])}", "db58 pairs"),
    ("code adds 0.005", f"code adds {f(A['db58']['pairs']['exact-ssa - ssa2']['mean'])}", "db58 pairs"),
    ("The 3B exact cache scores 0.940", f"The 3B exact cache scores {ms('db60', 'exact-all')}", "db60"),
    ("SSA2 scores 0.850 against 0.885", f"SSA2 scores {vt_mean('ssa2')} against {vt_mean('exact-all')}", "db58 samples vt"),
    ("by 0.172 and 0.216", f"by {f(A['db58']['pairs']['ssa2 - layer16-ssa']['mean'])} and {f(A['db60']['pairs']['ssa2 - layer16-ssa']['mean'])}", "pairs"),
    ("($p=10^{-4}$ on both", "($p=10^{-4}$ on both" if max(A[r]["tests"]["p"]["ssa2 - layer16-ssa"] for r in ("db58", "db60")) < 1.5e-4 else "p differs", "tests"),
    ("tie on 1.5B (0.000)", f"tie on 1.5B ({f(A['db58']['pairs']['exact-ssa - exact-quest']['mean'])})", "db58 pairs"),
    ("($+0.034$, $p=0.005$)", f"({sg(A['db60']['pairs']['exact-ssa - exact-quest']['mean'])}, $p={A['db60']['tests']['p']['exact-ssa - exact-quest']:.3f}$)", "db60"),
    ("(0.958 vs.\\ 0.844)", f"({f(A['db60']['per_task']['niah_multivalue']['exact-ssa'])} vs.\\ {f(A['db60']['per_task']['niah_multivalue']['exact-quest'])})", "db60 per_task"),
    ("score 0.055 (1.5B) and 0.057 (3B)", f"score {ms('db61a', 'xkv-sr')} (1.5B) and {ms('db61b', 'xkv-sr')} (3B)", "db61a / db61b"),
    ("against 0.807 and 0.945 for SSA2", f"against {ms('db61a', 'ssa2')} and {ms('db61b', 'ssa2')} for SSA2", "db61a / db61b"),
    ("$+0.753$ [0.682, 0.820] and $+0.888$\n[0.839, 0.932]", f"{pair('db61a', 'ssa2 - xkv-sr')} and {pair('db61b', 'ssa2 - xkv-sr').replace(' [', chr(10) + '[', 1)}", "pairs"),
    ("At 8$\\times$ xKV-SR scores 0.206 and 0.234", f"At 8$\\times$ xKV-SR scores {ms('db61a', 'xkv-sr-8x')} and {ms('db61b', 'xkv-sr-8x')}", "db61a / db61b"),
    ("it reaches 0.56--0.58, still 0.21--0.23", f"it reaches {f(min(Q61E), 2)}--{f(max(Q61E), 2)}, still {f(min(X61E), 2)}--{f(max(X61E), 2)}", "db61e"),
    # 7B at 32K
    ("the exact cache scores 0.995 and SSA2 0.987", f"the exact cache scores {ms('db62', 'exact-all')} and SSA2 {ms('db62', 'ssa2')}", "db62"),
    ("The loss is $+0.008$ [$-0.003$, 0.018]", f"The loss is {pair('db62', 'exact-all - ssa2')}", "db62"),
    ("loses the same 0.008", f"loses the same {f(A['db62']['pairs']['exact-all - exact-ssa']['mean'])}", "db62"),
    ("adds 0.000 [$-0.010$, 0.010]", f"adds {pair('db62', 'exact-ssa - ssa2')}", "db62"),
    ("Reading the whole code scores 0.992, a per-layer basis of equal size 0.971, and the window\nalone 0.013",
     f"Reading the whole code scores {ms('db62', 'all16-all')}, a per-layer basis of equal size {ms('db62', 'layer16-ssa')}, and the window\nalone {ms('db62', 'window')}", "db62"),
    ("($+0.016$ [0.000, 0.034])", f"({pair('db62', 'ssa2 - layer16-ssa')})", "db62"),
    # one million tokens
    ("takes 2.64\\,GiB for 1.5B and 3.39\\,GiB for 3B", f"takes {R['db59']['bench']['1048576']['ssa2-shift']['store_bytes'] / GIB:.2f}\\,GiB for 1.5B and {R['db60']['bench']['1048576']['ssa2-shift']['store_bytes'] / GIB:.2f}\\,GiB for 3B", "bench"),
    ("10.6$\\times$ less than the exact cache", f"{EX['db58'] * 2 ** 20 / R['db59']['bench']['1048576']['ssa2-shift']['store_bytes']:.1f}$\\times$ less than the exact cache", "db59"),
    ("(1.5B: 0.53\\,s without it, 0.28\\,s with it", f"(1.5B: {med('db58', 1048576, 'ssa2-nocache'):.2f}\\,s without it, {med('db58', 1048576, 'ssa2'):.2f}\\,s with it", "db58 bench"),
    ("64\\% of the blocks", f"{R['db58']['bench']['1048576']['ssa2']['hit_rate'] * 100:.0f}\\% of the blocks", "db58 bench hit_rate"),
    ("74--80\\% on the RULER answers", f"{A['db58']['hit_rate']['ssa2'] * 100:.0f}--{A['db60']['hit_rate']['ssa2'] * 100:.0f}\\% on the RULER answers", "hit_rate"),
    ("(3B: 0.42 vs.\\ 0.48\\,s)", f"(3B: {med('db60', 1048576, 'ssa2-shift'):.2f} vs.\\ {med('db60', 1048576, 'ssa2'):.2f}\\,s)", "db60 bench"),
    ("(0.20\\,s)", f"({med('db58', 1048576, 'int4-ssa'):.2f}\\,s)", "db58 bench"),
    ("(7.9\\,GiB)", f"({R['db58']['bench']['1048576']['int4-ssa']['store_bytes'] / GIB:.1f}\\,GiB)", "db58 bench"),
    ("it would need about 10.1\\,GiB", f"it would need about {(R['db60']['codes']['int4']['bytes'] * 2 ** 20 + summ3) / GIB:.1f}\\,GiB", "calc: int4 code + 3B summaries"),
    ("took 6.84\\,s at one million\ntokens against 0.16\\,s", f"took {med('db51', 1048576, 'full-dec-8T'):.2f}\\,s at one million\ntokens against {med('db51', 1048576, 'ssa2-8T'):.2f}\\,s", "db51 bench"),
    # longer prompts
    ("drops to 0.417\nand 0.135, against 0.872", f"drops to {f(BL['65536']['mean_score']['exact-all'])}\nand {f(BL['131072']['mean_score']['exact-all'])}, against {ms('db58', 'exact-all')}", "db59 by_length"),
    ("$-0.010$ [$-0.156$, 0.135] and $+0.052$ [$-0.042$, 0.167]",
     f"{sg(BL['65536']['pairs']['exact-all - ssa2-full']['mean'])} {lo_hi(BL['65536']['pairs']['exact-all - ssa2-full'])} and "
     f"{sg(BL['131072']['pairs']['exact-all - ssa2-full']['mean'])} {lo_hi(BL['131072']['pairs']['exact-all - ssa2-full'])}", "db59"),
    ("differs by 0.062 [$-0.062$, 0.198]", f"differs by {f(BL['65536']['pairs']['ssa2 - ssa2-full']['mean'])} {lo_hi(BL['65536']['pairs']['ssa2 - ssa2-full'])}", "db59"),
    ("on 48 fresh prompts, the exact model scores 0.958", f"on {A['db63']['pairs']['exact-all - ssa2']['n']} fresh prompts, the exact model scores {ms('db63', 'exact-all')}", "db63"),
    ("SSA2 with the dense prefix scores 0.974\nand SSA2 with the whole prompt written through the store 0.896",
     f"SSA2 with the dense prefix scores {ms('db63', 'ssa2-dense')}\nand SSA2 with the whole prompt written through the store {ms('db63', 'ssa2')}", "db63"),
    ("The loss of the real path is $+0.062$ [0.021, 0.120]", f"The loss of the real path is {pair('db63', 'exact-all - ssa2')}", "db63"),
    ("At 512K it finds none of the needles in 4 prompts", "At 512K it finds none of the needles in 4 prompts" if P64["524288"]["mean_score"] == 0 and P64["524288"]["done"] == 4 else "512K differs", "db64b"),
    # limitations
    ("on 8 prompts per\nlength", f"on {P64['262144']['done']} prompts per\nlength", "db64a"),
    ("main source of the loss at 64K\n(0.078)", f"main source of the loss at 64K\n({f(A['db63']['pairs']['ssa2-dense - ssa2']['mean'])})", "db63"),
    ("39 minutes for a 256K prompt", f"{P64['262144']['prefill_sec'] / 60:.0f} minutes for a 256K prompt", "db64a"),
    # after the independent review (E-089)
    ("rank-truncated xKV loses retrieval (0.05 and 0.06,", f"rank-truncated xKV loses retrieval ({f(A['db61a']['mean_score']['xkv-sr'], 2)} and {f(A['db61b']['mean_score']['xkv-sr'], 2)},", "db61a / db61b"),
    ("Without a reference, SSA2 scores 0.875 at 128K and 0.562 at 256K (8 prompts each)",
     f"Without a reference, SSA2 scores {f(P64['131072']['mean_score'])} at 128K and {f(P64['262144']['mean_score'])} at 256K ({P64['131072']['done']} prompts each)", "db64a"),
    ("peak memory 6.5 and 10.8\\,GiB, 0.26 and 0.42\\,s per step",
     f"peak memory {R['db59']['bench']['1048576']['ssa2-shift']['peak_bytes'] / GIB:.1f} and {R['db60']['bench']['1048576']['ssa2-shift']['peak_bytes'] / GIB:.1f}\\,GiB, "
     f"{med('db59', 1048576, 'ssa2-shift'):.2f} and {med('db60', 1048576, 'ssa2-shift'):.2f}\\,s per step", "db59 / db60 bench"),
    ("next to the 1.5B and 3B weights: 10.6$\\times$ smaller", f"next to the 1.5B and 3B weights: {EX['db58'] * 2 ** 20 / R['db59']['bench']['1048576']['ssa2-shift']['store_bytes']:.1f}$\\times$ smaller", "db59 store"),
    ("Our code at 1\\,792 bytes has a lower key error than xKV at 7\\,168 bytes and a similar value error",
     f"Our code at {mt.nbytes(A['db61d']['code_bytes_per_token']['all16'])} bytes has a "
     + ("lower" if A['db61d']['numbers_mean']['all16']['k']['rel_c'] < A['db61d']['numbers_mean']['xkv4']['k']['rel_c'] else "HIGHER")
     + f" key error than xKV at {mt.nbytes(A['db61d']['code_bytes_per_token']['xkv4'])} bytes and a "
     + ("similar" if abs(A['db61d']['numbers_mean']['all16']['v']['rel_c'] - A['db61d']['numbers_mean']['xkv4']['v']['rel_c']) < 0.01 else "DIFFERENT") + " value error", "db61d numbers_mean"),
    ("scores 0.797 and 0.927 (SSA2 $-$ landmarks: $+0.010$ [$-0.034$, 0.052] and $+0.018$ [0.003, 0.036])",
     f"scores {ms('db61a', 'ssa2-landmark')} and {ms('db61b', 'ssa2-landmark')} (SSA2 $-$ landmarks: {pair('db61a', 'ssa2 - ssa2-landmark')} and {pair('db61b', 'ssa2 - ssa2-landmark')})", "db61a / db61b"),
    ("is significant on both models ($p=10^{-4}$, Holm)", "is significant on both models ($p=10^{-4}$, Holm)"
     if all(A[r]["tests"]["p"]["ssa2 - xkv-ours"] < 1.5e-4 and A[r]["tests"]["holm_rejects"]["ssa2 - xkv-ours"] for r in ("db61a", "db61b")) else "db61 code test differs", "db61 tests"),
    ("finds no difference ($p=1$)", "finds no difference ($p=1$)" if all(A[r]["tests"]["p"]["xkv-ours - xkv-sr"] == 1.0 for r in ("db61a", "db61b")) else "db61 selection test differs", "db61 tests"),
    ("covers 26--33\\% of the store per layer and call", f"covers {min(union_frac(r, n) for r, n in (('db58', 28), ('db60', 36), ('db62', 28))) * 100:.0f}--"
     f"{max(union_frac(r, n) for r, n in (('db58', 28), ('db60', 36), ('db62', 28))) * 100:.0f}\\% of the store per layer and call", "hits of db58 / db60 / db62"),
    ("which at $2^{20}$ tokens is 2.3--5.5\\% of the store", f"which at $2^{{20}}$ tokens is {12 * 128 * 16 / 2 ** 20 * 100:.1f}--{28 * 128 * 16 / 2 ** 20 * 100:.1f}\\% of the store", "H_q = 12 (1.5B) .. 28 (7B)"),
    ("5 of the 10 answer needles there lie within 262\\,144 tokens of the question, between 15K and 214K tokens, and are missed as well",
     "{} of the {} answer needles there lie within 262\\,144 tokens of the question, between {}K and {}K tokens, and are missed {}".format(*needles_512k()[:4], "as well" if needles_512k()[4] else "NOT ALL"), "db64b ruler_data"),
    # beyond NIAH (db65) and the calibration ablation (db66), E-099
    ("beyond NIAH (variable tracking, common words, SQuAD QA) it is $+0.022$ [$-0.012$, 0.056]",
     f"beyond NIAH (variable tracking, common words, SQuAD QA) it is {pair('db65', 'exact-all - ssa2')}", "db65"),
    ("without the inserted records, gives $+0.115$ [0.060, 0.177], above the bound", f"without the inserted records, gives {pair('db66', 'exact-all - ssa2-pg')}, above the bound", "db66"),
    ("loses $+0.022$ [$-0.012$, 0.056] against the exact cache", f"loses {pair('db65', 'exact-all - ssa2')} against the exact cache", "db65"),
    ("all three qualify", "all three qualify" if A["db65"]["eligible"] == ["vt", "cwe", "qa_1"] else "eligible differs", "db65"),
    ("loss is on common-word extraction, $+0.078$ [$-0.003$, 0.166]", f"loss is on common-word extraction, {pair_t('db65', 'cwe', 'exact-all - ssa2')}", "db65 per task"),
    ("Selection on the exact cache loses $+0.002$ [$-0.032$, 0.033], and the code under selection $+0.020$ [$-0.012$, 0.055]",
     f"Selection on the exact cache loses {pair('db65', 'exact-all - exact-ssa')}, and the code under selection {pair('db65', 'exact-ssa - ssa2')}", "db65"),
    ("With the PG-19-only code the loss is $+0.115$ [0.060, 0.177]", f"With the PG-19-only code the loss is {pair('db66', 'exact-all - ssa2-pg')}", "db66"),
    ("With the code of the paper it is $+0.078$ [0.023, 0.141] on the same prompts", f"With the code of the paper it is {pair('db66', 'exact-all - ssa2')} on the same prompts", "db66"),
    ("$+0.036$ [$-0.021$, 0.094] under selection and $+0.021$ [$-0.013$, 0.052] read in full",
     f"{pair('db66', 'ssa2 - ssa2-pg')} under selection and {pair('db66', 'all16-all - all16pg-all')} read in full", "db66"),
    ("(equal bytes and tokens)", "(equal bytes and tokens)" if R["db66"]["codes"]["all16"]["bytes"] == R["db66"]["codes"]["all16pg"]["bytes"]
     and R["db66"]["fit_pg"]["tokens"] == R["db66"]["fit"]["tokens"] else "codes differ", "db66 codes"),
    ("384 for 7B beyond NIAH and 480 for the calibration ablation", f"{4 * len(R['db65']['samples'])} for 7B beyond NIAH and {5 * len(R['db66']['samples'])} for the calibration ablation", "db65 / db66 samples x arms"),
    ("(0.130 against 0.850 for SSA2)", f"({vt_mean('layer16-ssa')} against {vt_mean('ssa2')} for SSA2)", "db58 samples vt"),
    ("On a real 7B store at 512K the step is 1.07\\,s", f"On a real 7B store at 512K the step is {P64['524288']['decode_s_per_step']:.2f}\\,s", "db64b"),
    ("Decoding shows no measurable loss: with the dense prefix, $-0.016$ [$-0.068$, 0.021]",
     f"Decoding shows no measurable loss: with the dense prefix, {pair('db63', 'exact-all - ssa2-dense')}", "db63"),
    ("writing the prompt through the store, $+0.078$ [0.026, 0.146]", f"writing the prompt through the store, {pair('db63', 'ssa2-dense - ssa2')}", "db63"),
    ("At 128K and 256K SSA2 scores 0.875 [0.75, 0.97] and 0.562 [0.31, 0.81] (8 prompts each)",
     f"At 128K and 256K SSA2 scores {f(P64['131072']['mean_score'])} [{f(P64['131072']['ci95_bootstrap'][0], 2)}, {f(P64['131072']['ci95_bootstrap'][1], 2)}] and "
     f"{f(P64['262144']['mean_score'])} [{f(P64['262144']['ci95_bootstrap'][0], 2)}, {f(P64['262144']['ci95_bootstrap'][1], 2)}] ({P64['131072']['done']} prompts each)", "db64a per_length"),
    ("on the point estimate (0.56)", f"on the point estimate ({f(P64['262144']['mean_score'], 2)})", "db64a"),
    ("it scores 0.875 at 128K and 0.56 at 256K on 8 prompts each", f"it scores {f(P64['131072']['mean_score'])} at 128K and {f(P64['262144']['mean_score'], 2)} at 256K on {P64['131072']['done']} prompts each", "db64a"),
]

WHITELIST = {   # number as in the text -> reason it is not a measurement of ours
    "0.15": "pre-registered bound (PREREG_DB58 / DB63)", "0.125": "the 1.5B upper bound, checked above as a measurement",
    "1.6": "PiedPiper's reported slowdown", "2.3": "PiedPiper's reported slowdown", "2.11": "PyTorch version", "4.57.1": "transformers version",
    "2.5": "pre-registered prefill budget (PREREG_DB63A s. 5)", "0.1": "pre-registered KL bound (PREREG_DB63A s. 5)",
    "0.5": "pre-registered comparability bound", "262\\,144": "model configuration (dual_chunk_attention_config)",
    "1.5": "model name", "3.1": "model name (Llama-3.1)", "2.0": "dataset version (SQuAD 2.0)", "1908": "rescored answers, E-070", "864": "rescored answers, E-072", "1\\,764": "in a generated table",
    "14\\,336": "in a generated table", "5.8": "fp16 weights of Qwen2.5-3B (3.09B parameters x 2 B)",
}


def norm(s):
    return re.sub(r"\s+", " ", s)


def text_body():
    t = (mt.ROOT / "paper" / "main.tex").read_text(encoding="utf-8").replace("\r\n", "\n")
    t = t[t.index("\\begin{abstract}"):t.index("\\begin{thebibliography}")]
    t = "\n".join(re.split(r"(?<!\\)%", line)[0] for line in t.splitlines())     # comments; \% stays
    return norm(t)


def tokens(s):
    s = re.sub(r"\\(label|ref|cite|input|includegraphics|eqref)(\[[^]]*\])?\{[^}]*\}", "", s)
    s = re.sub(r"Qwen2\.5-\d+(\.\d+)?B(-Instruct-1M)?", "", s)
    return set(re.findall(r"\d+(?:\\,\d{3})+|\d+\.\d+(?:\.\d+)?", s))


def main():
    body = text_body()
    bad = 0
    for lit, got, src in CHECKS:
        lit, got = norm(lit), norm(got)
        if got != lit:
            print(f"MISMATCH  text {lit!r} vs computed {got!r}  ({src})")
            bad += 1
        elif lit not in body:
            print(f"MISSING   {lit!r} not in the text  ({src})")
            bad += 1
    covered = set().union(*(tokens(lit) for lit, _, _ in CHECKS)) | set(WHITELIST)
    unc = sorted(tokens(body) - covered)
    for u in unc:
        print(f"UNCOVERED {u}")
    print(f"{len(CHECKS)} checks, {len(CHECKS) - bad} OK; {len(unc)} uncovered numbers; sources: "
          + ", ".join(f"{r} {mt.SHA[r][:8]}" for r in sorted(mt.SOURCES)))
    sys.exit(1 if bad or unc else 0)


if __name__ == "__main__":
    main()
