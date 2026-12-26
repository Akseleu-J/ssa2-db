"""Audit of ssa2_db/transform_code.py: T1 quantizer error near the known Gaussian optimum, T2 water_fill against brute
force, T3 budget respected and bits form a prefix, T4 special cases (fp, dropped), T5 token_minmax bounds."""
import itertools
import pathlib
import sys

root = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / "src"), str(root)]
import torch

from ssa2_db.transform_code import MAX_BITS, quantize, step_table, token_minmax, water_fill

torch.manual_seed(0)
bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print(name, "OK" if ok else "FAIL", info)


x = torch.randn(200_000)
steps, eps = step_table(x)
max_ref = {1: 0.3634, 2: 0.1188, 3: 0.03744, 4: 0.01154}      # optimal uniform quantizers of a Gaussian (Max 1960)
check("T1 error vs Max 1960", all(r * 0.97 <= eps[b] <= r * 1.12 for b, r in max_ref.items()), [round(e, 5) for e in eps])
var = torch.tensor([9.0, 2.0, 0.7, 0.05], dtype=torch.float64)
for B in (3, 6, 9):
    b = water_fill(var, eps, B)
    got = sum(float(v) * eps[k] for v, k in zip(var, b.tolist()))
    best = min(sum(float(v) * eps[k] for v, k in zip(var, c)) for c in itertools.product(range(MAX_BITS + 1), repeat=4) if sum(c) <= B)
    check(f"T2 water_fill vs brute force B={B}", got <= best * 1.0001 and int(b.sum()) <= B, (b.tolist(), got, best))
v = torch.rand(5000, dtype=torch.float64) ** 4
b = water_fill(v, eps, 12345)
o = v.argsort(descending=True)
check("T3 budget used and monotone in variance", int(b.sum()) == 12345 and bool((b[o].diff() <= 0).all()))
z = torch.randn(500, 6) * torch.tensor([3.0, 1, 1, 1, 2, 5])
s = z.std(0)
q = quantize(z, s, torch.tensor([16, 0, 8, 2, 2, 4]), steps)
check("T4 fp kept, 0 bits dropped", bool((q[:, 0] == z[:, 0]).all()) and bool((q[:, 1] == 0).all()))
check("T4 levels", len(q[:, 3].unique()) <= 4 and len(q[:, 5].unique()) <= 16)
X = torch.randn(64, 256) * 7 + 3
r = token_minmax(X, 4, 128)
g = X.view(64, 2, 128)
check("T5 min-max error <= half a step", bool(((r - X).view(64, 2, 128).abs() <= (g.amax(-1, True) - g.amin(-1, True)) / 30 + 1e-4).all()))
print("ALL OK" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
