"""Compose the db61e kernel: xKV + 4-bit coefficients at 16x bytes with a fairer quantizer (E-077 follow-up, research/DIAG_DB61D.md).

db61d's xkv16-q4 (per-token groups of 32, uncentered) quantized the key coefficients badly (centered key error 0.608): the first
coefficient (Qwen's key offset) stretches each group's range. Here, on the same 24 prompts (paired with db61a / db61d):
  all16-all       our code (reference)
  xkv16-q4        as in db61d (repeat)
  xkv16-q4kivi    KIVI-style: key coefficients per channel over groups of 32 tokens, value coefficients per token
  xkv16-q4c       centered (prompt mean per group subtracted before the SVD), per-token groups
  xkv16-q4ckivi   centered and KIVI-style
All at ranks 160 / 240 (252 B per group of 4 layers and token <= 256 B = 16x). Everything is read through the code (select all).

Usage: python compose_db61e.py [--smoke] [--owner ACCOUNT] [--t-limit HOURS]
"""
import json
import sys

import compose_db61d as d

sub = d.sub
S = d.SETUP61D
i, j = S.index("ARMS53 = {"), S.index("OUT_FRAC = 0.003")
S = S[:i] + '''ARMS53 = {"all16-all": ("all16-fill", "all", "rot", K_, False), "xkv16-q4": ("xkv16q4-fill", "all", "rot", K_, False),
          "xkv16-q4kivi": ("xkv16q4k-fill", "all", "rot", K_, False), "xkv16-q4c": ("xkv16q4c-fill", "all", "rot", K_, False),
          "xkv16-q4ckivi": ("xkv16q4ck-fill", "all", "rot", K_, False)}
Q4 = {"k": 160, "v": 240}                                     # 4-bit: (80 + 5*4) + (120 + 8*4) = 252 B <= 256 B per group (16x)
XKV_RANKS = {nm: dict(Q4) for nm in ("xkv16q4", "xkv16q4k", "xkv16q4c", "xkv16q4ck")}
XKV_OPT = {"xkv16q4": dict(coef_bits=4), "xkv16q4k": dict(coef_bits=4, coef_qmode="kivi"),
           "xkv16q4c": dict(coef_bits=4, center=True), "xkv16q4ck": dict(coef_bits=4, coef_qmode="kivi", center=True)}
assert KVD != 256 or all(r == Q4 for r in XKV_RANKS.values()), "4-bit ranks are set for 2 KV heads x 128 (Qwen2.5-1.5B)"
''' + S[j:]
SETUP61E = S
PAIRS_E = '''PAIRS = [(a, "xkv16-q4") for a in ARMS53 if a != "xkv16-q4"] + [("all16-all", a) for a in ARMS53 if a != "all16-all"] + [("exact-all", a) for a in ARMS53]'''
ANALYSIS = d.ANALYSIS.replace(
    '''PAIRS = [(a, "xkv16") for a in ARMS53 if a != "xkv16"] + [("exact-all", a) for a in ARMS53] + [("all16-all", "xkv16-cf32")]''', PAIRS_E)
assert PAIRS_E in ANALYSIS
ANALYSIS = ANALYSIS.replace('(("exact-all", "exact-all"), ("all16-all", "all16-all"), ("xkv16", "xkv-all"))',
                            '(("exact-all", "exact-all"), ("all16-all", "all16-all"))')


def main():
    d.SETUP61D = SETUP61E
    d.ANALYSIS = ANALYSIS
    d.KERNEL[:] = [("setup", SETUP61E), ("pre", d.PRE), ("run", d.RUN), ("analysis", ANALYSIS)]
    smoke = "--smoke" in sys.argv
    orig = d.write_kernel

    def write_kernel(name, cells, owner, slug, *a, **k):
        name = name.replace("db61d", "db61e")
        slug = slug.replace("61d-xkv-diag", "61e-xkv-int4")
        for c in cells:
            if c.get("cell_type") == "markdown":
                c["source"] = ["# SSA2 db61e — xKV + int4 при 16×: справедливый квантователь (KIVI, центрирование), Qwen2.5-1.5B, RULER 32K"
                               + (" — SMOKE на CPU" if smoke else "")]
            c["id"] = c.get("id", "").replace("t61d", "t61e")
            src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            if "db61d_results.json" in src or '"db61d-diag"' in src:
                src = src.replace("db61d_results.json", "db61e_results.json").replace('"db61d-diag"', '"db61e-int4"')
                c["source"] = src
        return orig(name, cells, owner, slug, *a, **k)

    d.write_kernel = write_kernel
    d.main()
    if not smoke:
        f = d.HERE / "db61e" / "kernel-metadata.json"
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["machine_shape"] = "NvidiaTeslaT4"
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
