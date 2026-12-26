"""Figures of the SSA2 paper from the result files (stage E6-4).

length_7b.pdf: RULER NIAH score against context length on Qwen2.5-7B-Instruct-1M (two T4s), per arm, with 95% bootstrap
intervals over prompts (10^4 resamples, seed 0) computed here from the stored per-prompt scores.

Usage: python paper/make_figures.py
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_tables as mt                                         # noqa: E402  (same SOURCES, same sha256 checks)

import matplotlib                                                # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402

OUT = mt.ROOT / "paper" / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"            # categorical slots 1-3 (validated all-pairs on white)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DCA_LIMIT = 262144                                               # dual_chunk_attention_config of the model (E-086)


def scores(run, arm, length=None):
    return np.array([s[arm]["score"] for s in mt.R[run]["samples"]
                     if "score" in s.get(arm, {}) and (length is None or s["L"] == length) and s.get("task", "").startswith("niah")])


def mean_ci(x, seed=0):
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, (10000, len(x))).mean(1)
    return x.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def series():
    real = [(65536, scores("db63", "ssa2"))]
    for run in ("db64a", "db64b"):
        for L in sorted(int(k) for k in mt.R[run]["analysis"]["per_length"]):
            real.append((L, scores(run, "ssa2", L)))
    exact = [(32768, scores("db62", "exact-all")), (65536, scores("db63", "exact-all"))]
    dense = [(32768, scores("db62", "ssa2")), (65536, scores("db63", "ssa2-dense"))]
    return [("SSA2, whole prompt through the store", BLUE, "o", real),
            ("exact cache (reference)", ORANGE, "s", exact),
            ("SSA2, dense prefix", AQUA, "D", dense)]


def length_7b():
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.axvline(DCA_LIMIT, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(DCA_LIMIT * 1.06, 1.0, "model range\nwithout DCA", color=INK2, fontsize=6.5, va="top")
    for (label, color, marker, pts), dodge in zip(series(), (1.0, 0.95, 1.05)):   # dodge: overlapping points at 32K / 64K
        xs = [L * dodge for L, _ in pts]
        m = [mean_ci(x) for _, x in pts]
        y = [v[0] for v in m]
        err = np.array([[v[0] - v[1] for v in m], [v[2] - v[0] for v in m]])
        ax.errorbar(xs, y, yerr=err, color=color, lw=2, marker=marker, ms=4.5, mec="white", mew=1, capsize=2, elinewidth=1,
                    label=label, zorder=3)
    ax.set_xscale("log", base=2)
    ticks = [32768, 65536, 131072, 262144, 524288]
    ax.set_xticks(ticks, [f"{t // 1024}K" for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel("context length (tokens)")
    ax.set_ylabel("RULER NIAH score")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=6.5, loc="lower left", bbox_to_anchor=(0.0, 0.08), labelcolor=INK)
    fig.tight_layout(pad=0.3)
    OUT.mkdir(exist_ok=True)
    f = OUT / "length_7b.pdf"
    fig.savefig(f, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / "length_7b.png", dpi=200)
    print(f.relative_to(mt.ROOT))


if __name__ == "__main__":
    length_7b()
